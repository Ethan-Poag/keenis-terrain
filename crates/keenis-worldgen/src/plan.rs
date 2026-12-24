//! TLS-pooled per-chunk Keenis terrain plan shared across `step_to_noise`, `RiverCarvePass`,
//! `build_surface`, `keenis_trees`, and `keenis_seaweed`.
//!
//! Populates `HydroColumn`, post-hydro/CNN `final_h`, `TerrainGeom`, `ColumnKarstPrep`,
//! `center_river_plan`, and `ModelTops` at most once per chunk, eliminating redundant per-stage
//! `sample_column` / `final_geom` / `karst_column_context` / `river_column` work while keeping
//! 0-ULP bit-exact parity.

use std::cell::RefCell;
use std::ops::{Deref, DerefMut};
use std::sync::Arc;

use keenis_terrain::hydro::HydroColumn;
use keenis_terrain::karst::{
    ColumnContext, ColumnKarstPrep, column_context_from_erosion_with_hydro,
};
use keenis_terrain::snow_band::{self, TerrainGeom};
use keenis_terrain::snow_tiers;
use keenis_terrain::{KarstField, KeenisErosion, KeenisHydro};

use crate::rivers::ChunkPlan;

/// Blocks of margin around a chunk in [`ModelTops`] (the relief stencil's reach).
pub const TOPS_MARGIN: usize = 4;
/// Side of the margin-extended model tops array.
pub const TOPS_SIDE: usize = 16 + 2 * TOPS_MARGIN;

/// Model tops of a chunk and a [`TOPS_MARGIN`]-block margin, indexed `[local_z + 4][local_x + 4]`.
pub type ModelTops = [[i32; TOPS_SIDE]; TOPS_SIDE];

/// The world's terrain models a [`KeenisChunkPlan`] is populated from.
pub trait PlanSource {
    /// The hydro model.
    fn hydro(&self) -> &KeenisHydro;
    /// The post-hydro erosion model (built over the same hydro model as [`Self::hydro`]; its
    /// shared final-height tiles supply `final_h` and the `ensure_geom` pad).
    fn erosion(&self) -> &KeenisErosion;
    /// The 3D karst evaluator.
    fn karst(&self) -> &KarstField;
    /// The pre-hydro field height at world column `(x, z)`.
    fn field_height(&self, x: i32, z: i32) -> f32;
}

const MAX_POOLED_PLANS: usize = 4;
const PAD: i32 = 12;
const PAD_SIDE: usize = 16 + 2 * PAD as usize; // 40

/// Alpine snow lower bound (`SNOW_LINE - MAX_SNOWLINE_DROP - 1.0 = 886.0`).
const SNOW_MIN_Y_F32: f32 = 886.0;

thread_local! {
    static TLS_PLAN_POOL: RefCell<Vec<Box<KeenisChunkPlan>>> = const { RefCell::new(Vec::new()) };
}

/// RAII wrapper around a TLS-pooled `Box<KeenisChunkPlan>` that automatically recycles the
/// buffer back to TLS on `Drop`, without requiring `ProtoChunk` itself to implement `Drop`.
pub struct PooledKeenisPlan(Option<Box<KeenisChunkPlan>>);

impl PooledKeenisPlan {
    pub fn acquire_and_populate(chunk_x: i32, chunk_z: i32, keenis: &impl PlanSource) -> Self {
        Self(Some(KeenisChunkPlan::acquire_and_populate(
            chunk_x, chunk_z, keenis,
        )))
    }
}

impl Deref for PooledKeenisPlan {
    type Target = KeenisChunkPlan;
    #[inline]
    #[expect(clippy::unreachable, reason = "the plan is only taken in `drop`")]
    fn deref(&self) -> &Self::Target {
        self.0.as_deref().unwrap_or_else(|| unreachable!("live plan"))
    }
}

impl DerefMut for PooledKeenisPlan {
    #[inline]
    #[expect(clippy::unreachable, reason = "the plan is only taken in `drop`")]
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.0
            .as_deref_mut()
            .unwrap_or_else(|| unreachable!("live plan"))
    }
}

impl Drop for PooledKeenisPlan {
    fn drop(&mut self) {
        if let Some(plan) = self.0.take() {
            KeenisChunkPlan::recycle(plan);
        }
    }
}

/// Cached per-chunk Keenis terrain data reused across generation stages.
pub struct KeenisChunkPlan {
    pub chunk_x: i32,
    pub chunk_z: i32,
    /// `HydroColumn` for all 256 columns, indexed `lz * 16 + lx`.
    pub hydro: [HydroColumn; 256],
    /// Post-hydro, post-CNN final surface height `hc.base.height + delta_h`, indexed `lz * 16 + lx`.
    pub final_h: [f32; 256],
    /// Two-scale `(4, 12)` `TerrainGeom` for all 256 columns, indexed `lz * 16 + lx`.
    pub geom: [TerrainGeom; 256],
    pub geom_ready: bool,
    /// Pre-hydro `field_height` for all 256 columns (populated in `ensure_geom`).
    field_h: [f32; 256],
    /// Per-column karst `(ColumnContext, y_lo, y_hi)` for active cliff columns.
    pub karst_cols: [Option<(ColumnContext, i32, i32)>; 256],
    /// Index into `karst_preps` for each column, or `u16::MAX` if no karst applies.
    pub karst_prep_idx: [u16; 256],
    pub karst_preps: Vec<ColumnKarstPrep>,
    pub karst_y_min: i32,
    pub karst_y_max: i32,
    pub min_final_h: f32,
    pub max_final_h: f32,
    pub any_alpine_snow: bool,
    /// Cached center chunk river plan (populated by `RiverCarvePass` or `build_surface`).
    pub center_river_plan: Option<Arc<ChunkPlan>>,
    /// Cached `ModelTops` (24×24 with 4-block margin), reused across `build_surface`,
    /// `keenis_trees`, and `keenis_seaweed`.
    pub model_tops: Option<ModelTops>,
}

impl KeenisChunkPlan {
    fn new_empty() -> Self {
        Self {
            chunk_x: i32::MIN,
            chunk_z: i32::MIN,
            hydro: [HydroColumn::default(); 256],
            final_h: [0.0; 256],
            geom: [TerrainGeom {
                slope: 0.0,
                aspect: 0.0,
                curvature: 0.0,
            }; 256],
            geom_ready: false,
            field_h: [0.0; 256],
            karst_cols: [None; 256],
            karst_prep_idx: [u16::MAX; 256],
            karst_preps: Vec::new(),
            karst_y_min: i32::MAX,
            karst_y_max: i32::MIN,
            min_final_h: f32::INFINITY,
            max_final_h: f32::NEG_INFINITY,
            any_alpine_snow: false,
            center_river_plan: None,
            model_tops: None,
        }
    }

    /// Acquires a pooled `KeenisChunkPlan` from TLS (or allocates one) and populates its
    /// `hydro`, `final_h`, and karst context for chunk `(chunk_x, chunk_z)`.
    pub fn acquire_and_populate(
        chunk_x: i32,
        chunk_z: i32,
        keenis: &impl PlanSource,
    ) -> Box<Self> {
        let mut plan = TLS_PLAN_POOL.with(|pool| {
            pool.borrow_mut()
                .pop()
                .unwrap_or_else(|| Box::new(Self::new_empty()))
        });
        plan.populate(chunk_x, chunk_z, keenis);
        plan
    }

    /// Returns a `KeenisChunkPlan` to the TLS pool for reuse by the next chunk on this thread.
    pub fn recycle(mut plan: Box<Self>) {
        plan.center_river_plan = None;
        plan.model_tops = None;
        plan.karst_preps.clear();
        TLS_PLAN_POOL.with(|pool| {
            let mut pool = pool.borrow_mut();
            if pool.len() < MAX_POOLED_PLANS {
                pool.push(plan);
            }
        });
    }

    fn populate(&mut self, chunk_x: i32, chunk_z: i32, keenis: &impl PlanSource) {
        let _stage_timer =
            keenis_terrain::stage_timers::scope(keenis_terrain::stage_timers::Stage::PlanPopulate);
        self.chunk_x = chunk_x;
        self.chunk_z = chunk_z;
        self.geom_ready = false;
        self.karst_cols.fill(None);
        self.karst_prep_idx.fill(u16::MAX);
        self.karst_preps.clear();
        self.karst_y_min = i32::MAX;
        self.karst_y_max = i32::MIN;
        self.center_river_plan = None;
        self.model_tops = None;

        let start_x = chunk_x * 16;
        let start_z = chunk_z * 16;
        let hydro = keenis.hydro();
        let erosion = keenis.erosion();

        // Single batched 16×16 hydro evaluation (0-ULP identical to 256× sample_column).
        hydro.sample_chunk_16x16(start_x, start_z, &mut self.hydro);

        // Final heights from the shared 64×64 final-height tiles (0-ULP identical to
        // `hc.base.height + erosion.delta_h_at_with_hydro(wx, wz, hc)` per column).
        erosion.final_heights_rect(start_x, start_z, 16, 16, &mut self.final_h, 16);
        let mut min_h = f32::INFINITY;
        let mut max_h = f32::NEG_INFINITY;
        for &h in &self.final_h {
            if h < min_h {
                min_h = h;
            }
            if h > max_h {
                max_h = h;
            }
        }
        self.min_final_h = min_h;
        self.max_final_h = max_h;
        self.any_alpine_snow = max_h >= 870.0;

        // Populate 3D karst context only on land chunks that can exceed SEA_LEVEL + 5.
        if max_h >= 58.0 {
            let karst = keenis.karst();
            let p = karst.params();
            let river_buffer = p.sinkhole_river_buffer;
            let karst_min_slope = p.alcove_min_slope.min(p.overhang_min_slope);
            let karst_max_below = p.alcove_max_below.max(p.overhang_max_below);

            for lz in 0..16usize {
                let wz = start_z + lz as i32;
                let row = lz * 16;
                for lx in 0..16usize {
                    let wx = start_x + lx as i32;
                    let idx = row + lx;
                    let hc = &self.hydro[idx];
                    if hc.has_water() || hc.base.height <= keenis_terrain::SHORE_LEVEL as f32 + 4.0 {
                        continue;
                    }
                    let ctx = column_context_from_erosion_with_hydro(
                        erosion,
                        wx,
                        wz,
                        hc,
                        river_buffer,
                    );
                    if ctx.water_safety <= 0.0 || ctx.slope <= karst_min_slope {
                        continue;
                    }
                    let y_lo = ((ctx.height - karst_max_below).floor() as i32)
                        .max(keenis_terrain::SEA_LEVEL as i32 + 5);
                    let y_hi = (ctx.height - 2.0).ceil() as i32;
                    if y_lo <= y_hi {
                        self.karst_cols[idx] = Some((ctx, y_lo, y_hi));
                        if let Some(prep) = karst.prepare_column(wx, wz, &ctx) {
                            let prep_idx = self.karst_preps.len() as u16;
                            self.karst_preps.push(prep);
                            self.karst_prep_idx[idx] = prep_idx;
                        }
                        if y_lo < self.karst_y_min {
                            self.karst_y_min = y_lo;
                        }
                        if y_hi > self.karst_y_max {
                            self.karst_y_max = y_hi;
                        }
                    }
                }
            }
        }
    }

    /// Computes two-scale `(4, 12)` `TerrainGeom` for all 256 columns once using a cross stencil
    /// (256 cached interior heights + 4 outer `16×12` strips, skipping the four `12×12` corners).
    /// The strips are read from the shared 64×64 final-height tiles of `keenis.erosion()`.
    /// 0-ULP bit-identical to calling `snow_band::final_geom(erosion, x, z, 4)` per column.
    #[expect(
        clippy::nonminimal_bool,
        reason = "`!(m > 0.0)` keeps NaN handling identical to the field model"
    )]
    pub fn ensure_geom(&mut self, keenis: &impl PlanSource) {
        if self.geom_ready {
            return;
        }
        let _stage_timer =
            keenis_terrain::stage_timers::scope(keenis_terrain::stage_timers::Stage::EnsureGeom);
        let start_x = self.chunk_x * 16;
        let start_z = self.chunk_z * 16;
        let erosion = keenis.erosion();

        let mut h_pad = [0.0f32; PAD_SIDE * PAD_SIDE];

        // Copy already-computed 16×16 interior heights.
        for lz in 0..16usize {
            let dst_row = (lz + PAD as usize) * PAD_SIDE + PAD as usize;
            let src_row = lz * 16;
            h_pad[dst_row..dst_row + 16].copy_from_slice(&self.final_h[src_row..src_row + 16]);
        }

        let pad = PAD as usize;
        // North strip: lx in 0..16, lz in -12..0
        erosion.final_heights_rect(start_x, start_z - PAD, 16, pad, &mut h_pad[pad..], PAD_SIDE);
        // South strip: lx in 0..16, lz in 16..28
        erosion.final_heights_rect(
            start_x,
            start_z + 16,
            16,
            pad,
            &mut h_pad[(pad + 16) * PAD_SIDE + pad..],
            PAD_SIDE,
        );
        // West strip: lx in -12..0, lz in 0..16
        erosion.final_heights_rect(
            start_x - PAD,
            start_z,
            pad,
            16,
            &mut h_pad[pad * PAD_SIDE..],
            PAD_SIDE,
        );
        // East strip: lx in 16..28, lz in 0..16
        erosion.final_heights_rect(
            start_x + 16,
            start_z,
            pad,
            16,
            &mut h_pad[pad * PAD_SIDE + pad + 16..],
            PAD_SIDE,
        );

        let step = snow_band::SLOPE_STEP as i32;
        let coarse = step * 3;
        for lz in 0..16usize {
            let wz = start_z + lz as i32;
            let row = lz * 16;
            for lx in 0..16usize {
                let wx = start_x + lx as i32;
                self.geom[row + lx] = snow_band::height_geom_multiscale(
                    |px, pz| {
                        let ix = (px - start_x + PAD) as usize;
                        let iz = (pz - start_z + PAD) as usize;
                        h_pad[iz * PAD_SIDE + ix]
                    },
                    wx,
                    wz,
                    step,
                    coarse,
                );
            }
        }
        for lz in 0..16usize {
            let wz = start_z + lz as i32;
            let row = lz * 16;
            for lx in 0..16usize {
                let wx = start_x + lx as i32;
                let idx = row + lx;
                let hc = &self.hydro[idx];
                self.field_h[idx] = if !hc.river_distance.is_finite()
                    && !(hc.base.mountain > 0.0
                        && hc.base.height > keenis_terrain::SEA_LEVEL as f32)
                {
                    hc.base.height
                } else {
                    keenis.field_height(wx, wz)
                };
            }
        }
        self.geom_ready = true;
    }

    /// Returns cached pre-hydro `field_height` for local column `(lx, lz)`.
    #[inline]
    pub const fn field_height(&self, _keenis: &impl PlanSource, lx: usize, lz: usize) -> f32 {
        self.field_h[lz * 16 + lx]
    }

    /// Exact alpine snow test using cached `TerrainGeom` (0-ULP identical to
    /// `snow_band::column_snows_eroded`).
    #[inline]
    #[must_use]
    pub fn column_snows(&self, lx: usize, lz: usize, wx: i32, y: i32, wz: i32) -> bool {
        let h = y as f32;
        if h <= SNOW_MIN_Y_F32 {
            return false;
        }
        let g = self.geom[lz * 16 + lx];
        snow_tiers::cell_snows(snow_band::snow_coverage_geom(h, g, wx, wz, 0.0), wx, wz, 1)
    }

    /// Returns the precomputed `ColumnKarstPrep` for local column `(lx, lz)`, if karst is active.
    #[inline]
    #[must_use]
    pub fn karst_prep(&self, lx: usize, lz: usize) -> Option<&ColumnKarstPrep> {
        let idx = self.karst_prep_idx[lz * 16 + lx];
        if idx == u16::MAX {
            None
        } else {
            Some(&self.karst_preps[idx as usize])
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::host::Noise3;
    use crate::surface::KeenisSurface;
    use keenis_terrain::FINAL_HEIGHT_TILE_SIDE;

    struct ZeroNoise;
    impl Noise3 for ZeroNoise {
        fn sample(&self, _x: f64, _y: f64, _z: f64) -> f32 {
            0.0
        }
    }

    fn surface() -> KeenisSurface {
        KeenisSurface::new(42069, Arc::new(ZeroNoise))
    }

    fn eval_final(keenis: &impl PlanSource, wx: i32, wz: i32) -> f32 {
        let hc = keenis.hydro().sample_column(f64::from(wx), f64::from(wz));
        hc.base.height + keenis.erosion().delta_h_at_with_hydro(wx, wz, &hc)
    }

    /// Chunks around tile borders (incl. negative coordinates), spawn, rivers, and alpine ranges.
    const CHUNKS: [(i32, i32); 12] = [
        (0, 0),
        (-1, -1),
        (3, 3),
        (4, -4),
        (-4, 3),
        (-5, -5),
        (-208, 485),
        (-207, 487),
        (39, -10),
        (152, 151),
        (23, 150),
        (36, -51),
    ];

    #[test]
    fn final_height_tiles_match_eval_final_bit_exact() {
        let s = surface();
        let erosion = s.erosion();
        let side = FINAL_HEIGHT_TILE_SIDE as i32;
        for (tx, tz) in [(0, 0), (-1, -1), (-52, 121), (38, 37), (9, -3)] {
            let tile = erosion.final_height_tile(tx, tz);
            for z in tz * side..(tz + 1) * side {
                for x in tx * side..(tx + 1) * side {
                    let want = eval_final(&s, x, z);
                    assert_eq!(
                        tile.at(x, z).to_bits(),
                        want.to_bits(),
                        "tile ({tx}, {tz}) column ({x}, {z})"
                    );
                    assert_eq!(erosion.final_height_tiled(x, z).to_bits(), want.to_bits());
                }
            }
        }
        // Rectangles straddling tile corners.
        let mut out = [0.0f32; 40 * 40];
        for (x0, z0) in [(-20, -20), (44, 50), (-3340, 7740)] {
            erosion.final_heights_rect(x0, z0, 40, 40, &mut out, 40);
            for dz in 0..40 {
                for dx in 0..40 {
                    let (x, z) = (x0 + dx, z0 + dz);
                    assert_eq!(
                        out[(dz * 40 + dx) as usize].to_bits(),
                        eval_final(&s, x, z).to_bits(),
                        "rect column ({x}, {z})"
                    );
                }
            }
        }
        // Plan populate reads its interior from the tiles.
        for (cx, cz) in CHUNKS {
            let plan = KeenisChunkPlan::acquire_and_populate(cx, cz, &s);
            let mut min_h = f32::INFINITY;
            let mut max_h = f32::NEG_INFINITY;
            for lz in 0..16 {
                for lx in 0..16 {
                    let want = eval_final(&s, cx * 16 + lx, cz * 16 + lz);
                    let got = plan.final_h[(lz * 16 + lx) as usize];
                    assert_eq!(got.to_bits(), want.to_bits(), "chunk ({cx}, {cz}) ({lx}, {lz})");
                    min_h = min_h.min(want);
                    max_h = max_h.max(want);
                }
            }
            assert_eq!(plan.min_final_h.to_bits(), min_h.to_bits());
            assert_eq!(plan.max_final_h.to_bits(), max_h.to_bits());
            KeenisChunkPlan::recycle(plan);
        }
    }

    #[test]
    fn ensure_geom_from_tiles_is_bit_exact() {
        let s = surface();
        let erosion = s.erosion();
        let step = snow_band::SLOPE_STEP as i32;
        for (cx, cz) in CHUNKS {
            // Cold tiles for each chunk, so the pad is computed fresh as well as reused.
            erosion.clear_shared_caches();
            let mut plan = KeenisChunkPlan::acquire_and_populate(cx, cz, &s);
            plan.ensure_geom(&s);
            assert!(plan.geom_ready);
            for lz in 0..16 {
                for lx in 0..16 {
                    let (wx, wz) = (cx * 16 + lx, cz * 16 + lz);
                    // Scalar reference: the pre-tile `ensure_geom` stencil over `eval_final`.
                    let want = snow_band::height_geom_multiscale(
                        |px, pz| eval_final(&s, px, pz),
                        wx,
                        wz,
                        step,
                        step * 3,
                    );
                    let got = plan.geom[(lz * 16 + lx) as usize];
                    let ctx = format!("chunk ({cx}, {cz}) column ({lx}, {lz})");
                    assert_eq!(got.slope.to_bits(), want.slope.to_bits(), "slope {ctx}");
                    assert_eq!(got.aspect.to_bits(), want.aspect.to_bits(), "aspect {ctx}");
                    assert_eq!(
                        got.curvature.to_bits(),
                        want.curvature.to_bits(),
                        "curvature {ctx}"
                    );
                    let fg = snow_band::final_geom(erosion, wx, wz, step);
                    assert_eq!(got.slope.to_bits(), fg.slope.to_bits(), "final_geom {ctx}");
                    assert_eq!(got.aspect.to_bits(), fg.aspect.to_bits(), "final_geom {ctx}");
                    assert_eq!(
                        got.curvature.to_bits(),
                        fg.curvature.to_bits(),
                        "final_geom {ctx}"
                    );
                }
            }
            // Warm re-run on a recycled plan gives the same result.
            let first = plan.geom;
            KeenisChunkPlan::recycle(plan);
            let mut again = KeenisChunkPlan::acquire_and_populate(cx, cz, &s);
            again.ensure_geom(&s);
            for (a, b) in first.iter().zip(again.geom.iter()) {
                assert_eq!(a.slope.to_bits(), b.slope.to_bits());
                assert_eq!(a.aspect.to_bits(), b.aspect.to_bits());
                assert_eq!(a.curvature.to_bits(), b.curvature.to_bits());
            }
            KeenisChunkPlan::recycle(again);
        }
    }
}
