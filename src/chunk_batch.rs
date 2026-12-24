// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ethan Poag.
//! Chunk-level 16×16 + halo padded-tile batch evaluator (`ChunkTerrainGrid`).
//!
//! Evaluates a full 16×16 Minecraft chunk plus its `±4`-block cardinal halo in flat,
//! L1-resident SoA arrays with **zero heap allocations** in the hot loop:
//! - Hoists `KeenisErosion` `FineTileEntry` lookups from `256–2,000+` per chunk down to
//!   at most **5** tile lookups (`1` interior + `4` border strips).
//! - Computes [`TerrainGeom`], [`snow_band::column_coverage_eroded`], [`ColumnContext`],
//!   and [`surface_model::surface_cell_final`] directly from the padded `24×24` L1 height grid
//!   with **zero redundant `hydro.sample_column` / `delta_h_at_with_hydro` calls**.
//! - Tracks chunk-level `[min_h, max_h]` coarse bounds to skip `snow_band` across entire
//!   lowland/mid-elevation chunks in O(1).
//! - Preserves **0-ULP bit-exact parity** with the scalar per-column APIs across all
//!   terrain archetypes and chunk borders.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::cast_lossless,
    clippy::cast_possible_wrap,
    clippy::needless_range_loop
)]

use crate::erosion_cnn::KeenisErosion;
use crate::hydro::HydroColumn;
use crate::karst::{ColumnContext, water_safety_from_edt};
use crate::snow_band::{
    ASPECT_SNOWLINE_SHIFT, GULLY_SNOW_SHIFT, SNOW_LINE, SNOWLINE_NOISE_AMP, TerrainGeom,
    snow_coverage_geom,
};
use crate::surface_model::{FieldColumn, surface_cell};

/// Chunk width/depth in blocks.
pub const CHUNK_SIDE: usize = 16;
/// Cardinal halo radius in blocks (`±12` covers multiscale `(4, 12)` `final_geom(..., 4)`,
/// `karst` 4-block slope, and `surface_cell_final` corners at `x = cx + 16` / `z = cz + 16`).
pub const HALO: usize = 12;
/// Padded grid stride (`16 + 2 * 12 = 40`).
pub const PADDED_SIDE: usize = CHUNK_SIDE + 2 * HALO;
const PADDED_LEN: usize = PADDED_SIDE * PADDED_SIDE;
const STRIP_LEN: usize = HALO * CHUNK_SIDE;

/// Maximum combined downward snowline shift in `snow_coverage_geom` (`48 + 95 + 150 = 293`).
const MAX_SNOWLINE_DROP: f32 =
    2.0 * SNOWLINE_NOISE_AMP + ASPECT_SNOWLINE_SHIFT + GULLY_SNOW_SHIFT;

#[inline]
const fn p_idx(dx: i32, dz: i32) -> usize {
    ((dz + HALO as i32) as usize) * PADDED_SIDE + ((dx + HALO as i32) as usize)
}

#[inline]
const fn c_idx(dx: usize, dz: usize) -> usize {
    dz * CHUNK_SIDE + dx
}

/// Reusable, zero-allocation chunk-level SoA terrain grid (`16×16` interior + `±4` halo).
///
/// Construct once per worker thread via [`ChunkTerrainGrid::new`] (or `Box::new`) and call
/// [`ChunkTerrainGrid::populate`] for each chunk `(cx, cz)` (multiples of 16).
pub struct ChunkTerrainGrid {
    cx: i32,
    cz: i32,
    /// Full `HydroColumn` for the `16×16` chunk interior (`dz * 16 + dx`).
    hc: [HydroColumn; CHUNK_SIDE * CHUNK_SIDE],
    /// Combined CNN + 1b micro-relief `delta_h` for the `16×16` chunk interior.
    delta_h: [f32; CHUNK_SIDE * CHUNK_SIDE],
    /// Final post-hydro, post-CNN surface height (`hc.base.height + delta_h`) for the
    /// `16×16` interior plus the 4 cardinal `±4` halo strips (`24×24` padded indexing).
    final_h: [f32; PADDED_LEN],
    /// `hc.base.mountain` on `[0..=16] × [0..=16]` (for `surface_cell_final` corners).
    mountain_17: [f32; 17 * 17],
    /// `hc.base.coast` on `[0..=16] × [0..=16]` (for `surface_cell_final` corners).
    coast_17: [f32; 17 * 17],
    /// Smooth 2D EDT `hydro_safety_quart` on `[0..=4] × [0..=4]` quart corners covering the chunk.
    hs_quart: [f32; 5 * 5],
    /// Coarse chunk-level minimum final height across the `16×16` interior.
    min_h: f32,
    /// Coarse chunk-level maximum final height across the `16×16` interior.
    max_h: f32,
    /// `true` iff any column in the `16×16` chunk could have non-zero snow coverage at
    /// `temp_offset == 0.0`.
    any_snow_possible: bool,
}

impl Default for ChunkTerrainGrid {
    fn default() -> Self {
        Self::new()
    }
}

impl ChunkTerrainGrid {
    /// Allocate a reusable grid (call once per worker thread, then reuse via [`Self::populate`]).
    #[must_use]
    pub fn new() -> Self {
        Self {
            cx: 0,
            cz: 0,
            hc: [HydroColumn::default(); CHUNK_SIDE * CHUNK_SIDE],
            delta_h: [0.0; CHUNK_SIDE * CHUNK_SIDE],
            final_h: [0.0; PADDED_LEN],
            mountain_17: [0.0; 17 * 17],
            coast_17: [0.0; 17 * 17],
            hs_quart: [0.0; 5 * 5],
            min_h: 0.0,
            max_h: 0.0,
            any_snow_possible: false,
        }
    }

    /// World block origin `(cx, cz)` of the currently populated chunk.
    #[must_use]
    #[inline]
    pub const fn origin(&self) -> (i32, i32) {
        (self.cx, self.cz)
    }

    /// Coarse chunk-level `[min_h, max_h]` across the `16×16` interior.
    #[must_use]
    #[inline]
    pub const fn height_bounds(&self) -> (f32, f32) {
        (self.min_h, self.max_h)
    }

    /// `false` guarantees every column in the chunk has exact `0.0` alpine snow coverage
    /// (at `temp_offset == 0.0`).
    #[must_use]
    #[inline]
    pub const fn any_snow_possible(&self) -> bool {
        self.any_snow_possible
    }

    /// Populate the entire `16×16` chunk `(cx, cz)` and its `±4` cardinal halo strips in one
    /// batched pass with zero heap allocations.
    ///
    /// `cx` and `cz` must be multiples of 16 (standard Minecraft chunk block origins).
    pub fn populate(&mut self, cx: i32, cz: i32, erosion: &KeenisErosion) {
        debug_assert!(cx.rem_euclid(16) == 0 && cz.rem_euclid(16) == 0);
        self.cx = cx;
        self.cz = cz;
        let hydro = erosion.hydro();

        // 1. Batch-sample 16x16 interior hydro columns via HydroChunkPlan + O(1) dry + 4-col AVX2.
        hydro.sample_chunk_16x16(cx, cz, &mut self.hc);
        for dz in 0..CHUNK_SIDE {
            let row = dz * CHUNK_SIDE;
            let row17 = dz * 17;
            for dx in 0..CHUNK_SIDE {
                let hc = self.hc[row + dx];
                self.mountain_17[row17 + dx] = hc.base.mountain;
                self.coast_17[row17 + dx] = hc.base.coast;
            }
        }

        // 1b. Populate 5x5 quart corners of the smooth 2D EDT hydro_safety field for karst_context.
        let qx0 = cx.div_euclid(4);
        let qz0 = cz.div_euclid(4);
        for qdz in 0..5usize {
            for qdx in 0..5usize {
                self.hs_quart[qdz * 5 + qdx] =
                    erosion.hydro_safety_quart(qx0 + qdx as i32, qz0 + qdz as i32);
            }
        }

        // 2. Batch-evaluate 16x16 interior erosion 1b residual via `eval_chunk_16x16_soa`.
        erosion.eval_chunk_16x16_with_hydro(cx, cz, &self.hc, &mut self.delta_h);
        let mut min_h = f32::INFINITY;
        let mut max_h = f32::NEG_INFINITY;
        for dz in 0..CHUNK_SIDE {
            let row = dz * CHUNK_SIDE;
            for dx in 0..CHUNK_SIDE {
                let ci = row + dx;
                let h = self.hc[ci].base.height + self.delta_h[ci];
                self.final_h[p_idx(dx as i32, dz as i32)] = h;
                if h < min_h {
                    min_h = h;
                }
                if h > max_h {
                    max_h = h;
                }
            }
        }
        self.min_h = min_h;
        self.max_h = max_h;
        // Floor of max_h is the highest possible integer `y` passed to `column_coverage_eroded`.
        self.any_snow_possible = max_h.floor() > SNOW_LINE - MAX_SNOWLINE_DROP - 1.0;

        // 3. Populate the 4 cardinal ±12 halo strips (12*16 = 192 cols each, each inside 1 FineTile8x8).
        //    Check `EROSION_TL.final_height` first in a single TLS borrow: in row-major chunk streaming,
        //    both West and North strips are 100% cache hits (0 hydro / 0 erosion calls!).
        let mut strip_hc = [HydroColumn::default(); STRIP_LEN];
        let mut strip_h = [0.0f32; STRIP_LEN];

        // West strip: x in [cx-12 .. cx), z in [cz .. cz+16)
        if erosion.load_final_height_strip(cx - HALO as i32, cz, HALO, CHUNK_SIDE, &mut strip_h) {
            for dz in 0..CHUNK_SIDE {
                for dx in 0..HALO {
                    self.final_h[p_idx(dx as i32 - HALO as i32, dz as i32)] =
                        strip_h[dz * HALO + dx];
                }
            }
        } else {
            hydro.sample_rect_strided(
                cx - HALO as i32,
                cz,
                1,
                HALO,
                CHUNK_SIDE,
                &mut strip_hc,
            );
            erosion.eval_rect_1b_batch(
                cx - HALO as i32,
                cz,
                HALO,
                CHUNK_SIDE,
                |dx, dz| strip_hc[dz * HALO + dx],
                |dx, dz, dh| {
                    let h = strip_hc[dz * HALO + dx].base.height + dh;
                    self.final_h[p_idx(dx as i32 - HALO as i32, dz as i32)] = h;
                },
            );
        }

        // East strip: x in [cx+16 .. cx+28), z in [cz .. cz+16)
        hydro.sample_rect_strided(
            cx + CHUNK_SIDE as i32,
            cz,
            1,
            HALO,
            CHUNK_SIDE,
            &mut strip_hc,
        );
        for dz in 0..CHUNK_SIDE {
            let hc = strip_hc[dz * HALO];
            let idx17 = dz * 17 + 16;
            self.mountain_17[idx17] = hc.base.mountain;
            self.coast_17[idx17] = hc.base.coast;
        }
        erosion.eval_rect_1b_batch(
            cx + CHUNK_SIDE as i32,
            cz,
            HALO,
            CHUNK_SIDE,
            |dx, dz| strip_hc[dz * HALO + dx],
            |dx, dz, dh| {
                let h = strip_hc[dz * HALO + dx].base.height + dh;
                self.final_h[p_idx(CHUNK_SIDE as i32 + dx as i32, dz as i32)] = h;
            },
        );

        // North strip: x in [cx .. cx+16), z in [cz-12 .. cz)
        if erosion.load_final_height_strip(cx, cz - HALO as i32, CHUNK_SIDE, HALO, &mut strip_h) {
            for dz in 0..HALO {
                for dx in 0..CHUNK_SIDE {
                    self.final_h[p_idx(dx as i32, dz as i32 - HALO as i32)] =
                        strip_h[dz * CHUNK_SIDE + dx];
                }
            }
        } else {
            hydro.sample_rect_strided(
                cx,
                cz - HALO as i32,
                1,
                CHUNK_SIDE,
                HALO,
                &mut strip_hc,
            );
            erosion.eval_rect_1b_batch(
                cx,
                cz - HALO as i32,
                CHUNK_SIDE,
                HALO,
                |dx, dz| strip_hc[dz * CHUNK_SIDE + dx],
                |dx, dz, dh| {
                    let h = strip_hc[dz * CHUNK_SIDE + dx].base.height + dh;
                    self.final_h[p_idx(dx as i32, dz as i32 - HALO as i32)] = h;
                },
            );
        }

        // South strip: x in [cx .. cx+16), z in [cz+16 .. cz+28)
        hydro.sample_rect_strided(
            cx,
            cz + CHUNK_SIDE as i32,
            1,
            CHUNK_SIDE,
            HALO,
            &mut strip_hc,
        );
        for dx in 0..CHUNK_SIDE {
            let hc = strip_hc[dx];
            let idx17 = 16 * 17 + dx;
            self.mountain_17[idx17] = hc.base.mountain;
            self.coast_17[idx17] = hc.base.coast;
        }
        erosion.eval_rect_1b_batch(
            cx,
            cz + CHUNK_SIDE as i32,
            CHUNK_SIDE,
            HALO,
            |dx, dz| strip_hc[dz * CHUNK_SIDE + dx],
            |dx, dz, dh| {
                let h = strip_hc[dz * CHUNK_SIDE + dx].base.height + dh;
                self.final_h[p_idx(dx as i32, CHUNK_SIDE as i32 + dz as i32)] = h;
            },
        );

        // SE corner (cx+16, cz+16) needed for `surface_cell(12, 12)`
        let se_hc = hydro.sample_column(f64::from(cx + 16), f64::from(cz + 16));
        let se_dh = erosion.delta_h_at_with_hydro(cx + 16, cz + 16, &se_hc);
        self.final_h[p_idx(16, 16)] = se_hc.base.height + se_dh;
        self.mountain_17[16 * 17 + 16] = se_hc.base.mountain;
        self.coast_17[16 * 17 + 16] = se_hc.base.coast;
    }

    /// Pre-sampled [`HydroColumn`] for interior column `(dx, dz)` (`0..16`).
    #[must_use]
    #[inline]
    pub fn hydro(&self, dx: usize, dz: usize) -> &HydroColumn {
        &self.hc[c_idx(dx, dz)]
    }

    /// Pre-sampled `delta_h` for interior column `(dx, dz)` (`0..16`).
    #[must_use]
    #[inline]
    pub fn delta_h(&self, dx: usize, dz: usize) -> f32 {
        self.delta_h[c_idx(dx, dz)]
    }

    /// Final post-hydro, post-CNN surface height at `(dx, dz)` (`dx, dz ∈ -4..20` on cardinal strips).
    #[must_use]
    #[inline]
    pub fn final_height(&self, dx: usize, dz: usize) -> f32 {
        self.final_h[p_idx(dx as i32, dz as i32)]
    }

    /// Bit-exact equivalent of `snow_band::final_geom(erosion, cx + dx, cz + dz, 4)` (multiscale
    /// `(4, 12)` stencil) computed directly from the L1-resident padded height grid (zero TLS
    /// borrows, zero redundant lookups).
    #[must_use]
    #[inline]
    pub fn geom(&self, dx: usize, dz: usize) -> TerrainGeom {
        let ix = dx as i32;
        let iz = dz as i32;
        let hc = self.final_h[p_idx(ix, iz)];

        let sf = 4.0f32;
        let fxp = self.final_h[p_idx(ix + 4, iz)];
        let fxm = self.final_h[p_idx(ix - 4, iz)];
        let fzp = self.final_h[p_idx(ix, iz + 4)];
        let fzm = self.final_h[p_idx(ix, iz - 4)];
        let fgx = (fxp - fxm) / (2.0 * sf);
        let fgz = (fzp - fzm) / (2.0 * sf);
        let slope = fgx.hypot(fgz);
        let fnorm = (1.0 + fgx * fgx + fgz * fgz).sqrt();
        let faspect = (-fgz / fnorm).clamp(-1.0, 1.0);
        let fcurv = (0.25 * (fxp + fxm + fzp + fzm) - hc) / sf;

        let sc = 12.0f32;
        let cxp = self.final_h[p_idx(ix + 12, iz)];
        let cxm = self.final_h[p_idx(ix - 12, iz)];
        let czp = self.final_h[p_idx(ix, iz + 12)];
        let czm = self.final_h[p_idx(ix, iz - 12)];
        let cgx = (cxp - cxm) / (2.0 * sc);
        let cgz = (czp - czm) / (2.0 * sc);
        let cnorm = (1.0 + cgx * cgx + cgz * cgz).sqrt();
        let caspect = (-cgz / cnorm).clamp(-1.0, 1.0);
        let ccurv = (0.25 * (cxp + cxm + czp + czm) - hc) / sc;

        TerrainGeom {
            slope,
            aspect: (0.35 * faspect + 0.65 * caspect).clamp(-1.0, 1.0),
            curvature: 0.40 * fcurv + 0.60 * ccurv,
        }
    }

    /// Bit-exact equivalent of `snow_band::column_coverage_eroded(erosion, cx + dx, cz + dz, y)`.
    #[must_use]
    #[inline]
    pub fn snow_coverage(&self, dx: usize, dz: usize, y: i32) -> f32 {
        if !self.any_snow_possible {
            return 0.0;
        }
        let h = y as f32;
        if h <= SNOW_LINE - MAX_SNOWLINE_DROP - 1.0 {
            return 0.0;
        }
        let g = self.geom(dx, dz);
        snow_coverage_geom(h, g, self.cx + dx as i32, self.cz + dz as i32, 0.0)
    }

    /// Bit-exact equivalent of `snow_band::column_coverage_eroded_climate(erosion, cx + dx, cz + dz, y, temp_offset)`.
    #[must_use]
    #[inline]
    pub fn snow_coverage_climate(&self, dx: usize, dz: usize, y: i32, temp_offset: f32) -> f32 {
        let h = y as f32;
        if h - temp_offset <= SNOW_LINE - MAX_SNOWLINE_DROP - 1.0 {
            return 0.0;
        }
        let g = self.geom(dx, dz);
        snow_coverage_geom(h, g, self.cx + dx as i32, self.cz + dz as i32, temp_offset)
    }

    /// Bit-exact equivalent of `karst::column_context_from_erosion(erosion, cx + dx, cz + dz, river_buffer)`
    /// computed directly from the L1-resident padded height grid.
    #[must_use]
    #[inline]
    pub fn karst_context(&self, dx: usize, dz: usize, _river_buffer: f32) -> ColumnContext {
        let hc = &self.hc[c_idx(dx, dz)];
        let qdx = dx >> 2;
        let qdz = dz >> 2;
        let fx = (dx & 3) as f32 * 0.25;
        let fz = (dz & 3) as f32 * 0.25;
        let h00 = self.hs_quart[qdz * 5 + qdx];
        let h10 = self.hs_quart[qdz * 5 + qdx + 1];
        let h01 = self.hs_quart[(qdz + 1) * 5 + qdx];
        let h11 = self.hs_quart[(qdz + 1) * 5 + qdx + 1];
        let hx0 = h00 + (h10 - h00) * fx;
        let hx1 = h01 + (h11 - h01) * fx;
        let hs_edt = (hx0 + (hx1 - hx0) * fz).clamp(0.0, 1.0);
        let ws = water_safety_from_edt(hc, hs_edt);
        let ix = dx as i32;
        let iz = dz as i32;
        let h = self.final_h[p_idx(ix, iz)];
        if ws <= 0.0 {
            return ColumnContext {
                height: h,
                mountain: hc.base.mountain,
                coast: hc.base.coast,
                slope: 0.0,
                water_safety: 0.0,
            };
        }
        let h_px = self.final_h[p_idx(ix + 4, iz)];
        let h_mx = self.final_h[p_idx(ix - 4, iz)];
        let h_pz = self.final_h[p_idx(ix, iz + 4)];
        let h_mz = self.final_h[p_idx(ix, iz - 4)];
        let dhdx = (h_px - h_mx) * (1.0 / 8.0);
        let dhdz = (h_pz - h_mz) * (1.0 / 8.0);
        let slope = (dhdx * dhdx + dhdz * dhdz).sqrt();
        ColumnContext {
            height: h,
            mountain: hc.base.mountain,
            coast: hc.base.coast,
            slope,
            water_safety: ws,
        }
    }

    /// Bit-exact equivalent of `surface_model::surface_cell_final(cx + cx4, cz + cz4, erosion, rough)`
    /// for any quart-aligned sub-cell `cx4, cz4 ∈ {0, 4, 8, 12}` in this chunk.
    #[inline]
    pub fn surface_cell(
        &self,
        cx4: usize,
        cz4: usize,
        rough: impl FnMut(i32, i32, i32) -> f64,
    ) -> [[Option<i32>; 4]; 4] {
        debug_assert!(cx4 <= 12 && cz4 <= 12 && cx4 % 4 == 0 && cz4 % 4 == 0);
        let base_cx = self.cx;
        let base_cz = self.cz;
        surface_cell(
            base_cx + cx4 as i32,
            base_cz + cz4 as i32,
            |wx, wz| -> FieldColumn {
                let lx = (wx - base_cx) as usize;
                let lz = (wz - base_cz) as usize;
                let idx17 = lz * 17 + lx;
                (
                    f64::from(self.final_h[p_idx(lx as i32, lz as i32)]),
                    f64::from(self.mountain_17[idx17]),
                    f64::from(self.coast_17[idx17]),
                )
            },
            rough,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::karst::{KarstField, column_context_from_erosion};
    use crate::snow_band;
    use crate::surface_model;

    #[test]
    fn chunk_batch_bit_exact_and_zero_border_seams() {
        let seed = 42069u64;
        let erosion = KeenisErosion::new(seed);
        let karst = KarstField::new(seed);
        let rbuf = karst.params().sinkhole_river_buffer;
        let mut grid = ChunkTerrainGrid::new();

        // Test adjacent chunk pairs across plains, alpine, gorge, coastline, karst, wetland
        // so both interior parity and shared-border seam-freedom are exhaustively verified.
        let test_chunks = [
            (0, 0),
            (16, 0),
            (0, 16),
            (3008, -3008),
            (3024, -3008),
            (-3328, 7776),
            (-7008, 4992),
            (96, 192),
        ];
        for &(cx, cz) in &test_chunks {
            grid.populate(cx, cz, &erosion);
            for dz in 0..16 {
                for dx in 0..16 {
                    let x = cx + dx as i32;
                    let z = cz + dz as i32;
                    let hc_ref = erosion.hydro().sample_column(f64::from(x), f64::from(z));
                    assert_eq!(grid.hydro(dx, dz).to_bits(), hc_ref.to_bits());

                    let dh_ref = erosion.delta_h_at_with_hydro(x, z, &hc_ref);
                    assert_eq!(grid.delta_h(dx, dz).to_bits(), dh_ref.to_bits());

                    let fh_ref = surface_model::final_height_at(&erosion, x, z);
                    assert_eq!(grid.final_height(dx, dz).to_bits(), fh_ref.to_bits());

                    let g_ref = snow_band::final_geom(&erosion, x, z, 4);
                    let g_bat = grid.geom(dx, dz);
                    assert_eq!(g_bat.slope.to_bits(), g_ref.slope.to_bits());
                    assert_eq!(g_bat.aspect.to_bits(), g_ref.aspect.to_bits());
                    assert_eq!(g_bat.curvature.to_bits(), g_ref.curvature.to_bits());

                    let y = fh_ref.floor() as i32;
                    let cov_ref = snow_band::column_coverage_eroded(&erosion, x, z, y);
                    assert_eq!(grid.snow_coverage(dx, dz, y).to_bits(), cov_ref.to_bits());

                    let ctx_ref = column_context_from_erosion(&erosion, x, z, rbuf);
                    let ctx_bat = grid.karst_context(dx, dz, rbuf);
                    assert_eq!(ctx_bat.height.to_bits(), ctx_ref.height.to_bits());
                    assert_eq!(ctx_bat.slope.to_bits(), ctx_ref.slope.to_bits());
                    assert_eq!(
                        ctx_bat.water_safety.to_bits(),
                        ctx_ref.water_safety.to_bits()
                    );
                }
            }
            for cz4 in (0..16).step_by(4) {
                for cx4 in (0..16).step_by(4) {
                    let c_ref = surface_model::surface_cell_final(
                        cx + cx4 as i32,
                        cz + cz4 as i32,
                        &erosion,
                        |x, y, z| ((x ^ y ^ z) & 15) as f64 * 0.01,
                    );
                    let c_bat = grid.surface_cell(cx4, cz4, |x, y, z| {
                        ((x ^ y ^ z) & 15) as f64 * 0.01
                    });
                    assert_eq!(c_bat, c_ref);
                }
            }
        }
    }
}
