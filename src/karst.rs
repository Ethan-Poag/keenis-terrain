// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ethan Poag.
//! Surface karst sinkholes (dolines), cliffside cave alcoves, and subtle natural
//! rock-shelter / overhang 3D density modulation hooks.
//!
//! Designed as a strictly additive, seam-free layer on top of [`crate::hydro::KeenisHydro`]
//! and [`crate::erosion_cnn::KeenisErosion`] that preserves:
//! - Exact `0.0` modification on ocean, beach, river, lake, and shoreline-buffer columns.
//! - Zero chunk or macro-tile seams (bounded `3x3` jittered lattice stencils with C² quintic
//!   boundary falloff, plus continuous 3D value noise).
//! - Top-surface height invariance on flat and gently sloping terrain for 3D cliff alcoves
//!   and overhang hooks (strict roof-thickness preservation band `b >= roof_min`).
//! - Bit-exact cross-platform determinism (zero libm transcendentals; uses [`crate::hash`]).

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::cast_lossless,
    clippy::cast_possible_wrap,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::too_many_lines,
    clippy::float_cmp
)]

use std::f32::consts::TAU;

use crate::blocks::Block;
use crate::erosion_cnn::{self, KeenisErosion};
use crate::field::SEA_LEVEL;
use crate::hash::{det_cos, det_sin, hash3, mix64, unit, value2};
use crate::hydro::{HydroColumn, SHORE_LEVEL};

/// Version of the karst sinkhole, cliff alcove, and overhang modulation contract.
pub const KARST_VERSION: u32 = 2;

const SALT_PROVINCE_WARP_X: u64 = 0x4b41_5253_5401;
const SALT_PROVINCE_WARP_Z: u64 = 0x4b41_5253_5402;
const SALT_PROVINCE_BASE: u64 = 0x4b41_5253_5403;
const SALT_PROVINCE_DETAIL: u64 = 0x4b41_5253_5404;
const SALT_SINKHOLE: u64 = 0x4b41_5253_5410;
const SALT_ALCOVE: u64 = 0x4b41_5253_5420;
const SALT_ALCOVE_NOISE: u64 = 0x4b41_5253_5421;
const SALT_OVERHANG_PATCH: u64 = 0x4b41_5253_5430;
const SALT_OVERHANG_WARP: u64 = 0x4b41_5253_5431;
const SALT_BLOCK_PAINT: u64 = 0x4b41_5253_5440;

/// Minimum roof thickness (`H - y`) enforced for 3D alcove and overhang undercuts so that
/// `4x8x4` trilinear density interpolation (`CELL_Y = 8`) always leaves at least one untouched
/// grid plane above any cavity across all `H mod 8` phases (fixes `D1-P0-2`).
const TRILINEAR_SAFE_ROOF_MIN: f32 = 8.5;
/// Minimum alcove half-height (> `CELL_Y / 2 = 4.0`) so alcoves never Nyquist-alias out on `CELL_Y = 8`.
const TRILINEAR_SAFE_ALCOVE_HALF_H: f32 = 4.5;
/// Minimum vertical clearance above [`SEA_LEVEL`] for 3D alcove/overhang carving so `CELL_Y = 8`
/// trilinear interpolation never bleeds negative density down into sea-level cells (`y <= 72` is `0.0`).
const TRILINEAR_SAFE_MIN_Y_OFFSET: i32 = 12;
/// Minimum alcove mid-plane elevation above [`SEA_LEVEL`].
const TRILINEAR_SAFE_ALCOVE_Y_MID_OFFSET: f32 = 16.0;
/// Minimum vertical bedding period for differential-erosion overhangs (`>= 4 * CELL_Y` to avoid Nyquist aliasing).
const TRILINEAR_SAFE_OVERHANG_BED_PERIOD: f32 = 32.0;
/// Minimum depth reach for overhang undercuts once `TRILINEAR_SAFE_ROOF_MIN` is applied.
const TRILINEAR_SAFE_OVERHANG_MAX_BELOW: f32 = 28.0;

/// Tunable parameters for surface karst sinkholes, cliffside cave alcoves, and
/// differential-erosion rock-shelter overhangs.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KarstParams {
    /// Macro limestone/carbonate province noise wavelength in blocks.
    pub province_wavelength: f64,
    /// Secondary karst province detail wavelength in blocks.
    pub province_detail_wl: f64,
    /// Lower smoothstep threshold for karst province activation in `[0, 1]`.
    pub province_lo: f32,
    /// Upper smoothstep threshold for karst province activation in `[0, 1]`.
    pub province_hi: f32,

    /// Jittered lattice cell size for surface sinkholes (dolines) in blocks.
    pub sinkhole_cell: f64,
    /// Base per-cell sinkhole spawn probability at full karst province intensity.
    pub sinkhole_chance: f32,
    /// Minimum outer radius of a sinkhole in blocks.
    pub sinkhole_min_radius: f32,
    /// Maximum outer radius of a sinkhole in blocks (must be `< 0.22 * sinkhole_cell`).
    pub sinkhole_max_radius: f32,
    /// Minimum bowl depth in blocks.
    pub sinkhole_min_depth: f32,
    /// Maximum bowl depth in blocks.
    pub sinkhole_max_depth: f32,
    /// Maximum local terrain slope (blocks/block) where sinkholes can form.
    pub sinkhole_max_slope: f32,
    /// Minimum surface elevation for sinkholes (well above [`SEA_LEVEL`]).
    pub sinkhole_min_elev: f32,
    /// Maximum surface elevation for sinkholes (sedimentary cover below alpine core).
    pub sinkhole_max_elev: f32,
    /// Minimum horizontal clearance outside `river_half_width` where sinkholes stay exact `0.0`.
    pub sinkhole_river_buffer: f32,

    /// Jittered lattice cell size for cliffside cave alcoves in blocks.
    pub alcove_cell: f64,
    /// Per-cell alcove probability inside full karst provinces.
    pub alcove_chance_karst: f32,
    /// Per-cell alcove probability on non-karst sedimentary cliffs.
    pub alcove_chance_rock: f32,
    /// Minimum cliff slope (blocks/block) for alcove activation.
    pub alcove_min_slope: f32,
    /// Cliff slope at which alcove modulation reaches full strength.
    pub alcove_full_slope: f32,
    /// Minimum horizontal alcove radius in blocks.
    pub alcove_min_radius: f32,
    /// Maximum horizontal alcove radius in blocks (must be `< 0.24 * alcove_cell`).
    pub alcove_max_radius: f32,
    /// Minimum alcove arch half-height in blocks (full opening `2 * half_height`).
    pub alcove_min_half_height: f32,
    /// Maximum alcove arch half-height in blocks.
    pub alcove_max_half_height: f32,
    /// Vertical spacing between horizontal alcove levels in blocks.
    pub alcove_level_spacing: f32,
    /// Minimum rock roof thickness `H - y` above an alcove (preserves top surface).
    pub alcove_roof_min: f32,
    /// Maximum depth `H - y` below local surface where alcoves carve.
    pub alcove_max_below: f32,
    /// Peak negative density delta at an alcove core (in `surface_model` density units).
    pub alcove_strength: f32,

    /// Horizontal patch wavelength for differential-erosion overhangs in blocks.
    pub overhang_wavelength: f64,
    /// Vertical bedding period for differential erosion in blocks.
    pub overhang_bed_period: f32,
    /// Minimum cliff slope for rock-shelter overhang modulation.
    pub overhang_min_slope: f32,
    /// Cliff slope for full overhang modulation.
    pub overhang_full_slope: f32,
    /// Peak negative density delta for recessed rock-shelter undercuts.
    pub overhang_undercut_max: f32,
    /// Peak positive density delta for subtle caprock overhang brows.
    pub overhang_lip_max: f32,
    /// Minimum rock roof thickness `H - y` above recessed rock shelters.
    pub overhang_roof_min: f32,
    /// Maximum depth `H - y` below local surface for overhang modulation.
    pub overhang_max_below: f32,
}

impl Default for KarstParams {
    fn default() -> Self {
        Self {
            province_wavelength: 2400.0,
            province_detail_wl: 900.0,
            province_lo: 0.36,
            province_hi: 0.68,

            sinkhole_cell: 96.0,
            sinkhole_chance: 0.32,
            sinkhole_min_radius: 8.0,
            sinkhole_max_radius: 19.0,
            sinkhole_min_depth: 4.5,
            sinkhole_max_depth: 13.0,
            sinkhole_max_slope: 0.38,
            sinkhole_min_elev: 74.0,
            sinkhole_max_elev: 780.0,
            sinkhole_river_buffer: 24.0,

            alcove_cell: 64.0,
            alcove_chance_karst: 0.45,
            alcove_chance_rock: 0.16,
            alcove_min_slope: 0.55,
            alcove_full_slope: 1.15,
            alcove_min_radius: 5.5,
            alcove_max_radius: 12.0,
            alcove_min_half_height: 2.2,
            alcove_max_half_height: 4.2,
            alcove_level_spacing: 24.0,
            alcove_roof_min: 3.5,
            alcove_max_below: 28.0,
            alcove_strength: 0.38,

            overhang_wavelength: 96.0,
            overhang_bed_period: 18.0,
            overhang_min_slope: 0.65,
            overhang_full_slope: 1.25,
            overhang_undercut_max: 0.16,
            overhang_lip_max: 0.08,
            overhang_roof_min: 4.0,
            overhang_max_below: 24.0,
        }
    }
}

/// FNV-1a fingerprint of [`KARST_VERSION`] and all [`KarstParams`] fields.
#[must_use]
pub fn karst_params_hash(params: &KarstParams) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mut fold = |bytes: &[u8]| {
        for &b in bytes {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
    };
    fold(&KARST_VERSION.to_le_bytes());
    for f in [
        params.province_wavelength,
        params.province_detail_wl,
        params.sinkhole_cell,
        params.alcove_cell,
        params.overhang_wavelength,
    ] {
        fold(&f.to_bits().to_le_bytes());
    }
    for f in [
        params.province_lo,
        params.province_hi,
        params.sinkhole_chance,
        params.sinkhole_min_radius,
        params.sinkhole_max_radius,
        params.sinkhole_min_depth,
        params.sinkhole_max_depth,
        params.sinkhole_max_slope,
        params.sinkhole_min_elev,
        params.sinkhole_max_elev,
        params.sinkhole_river_buffer,
        params.alcove_chance_karst,
        params.alcove_chance_rock,
        params.alcove_min_slope,
        params.alcove_full_slope,
        params.alcove_min_radius,
        params.alcove_max_radius,
        params.alcove_min_half_height,
        params.alcove_max_half_height,
        params.alcove_level_spacing,
        params.alcove_roof_min,
        params.alcove_max_below,
        params.alcove_strength,
        params.overhang_bed_period,
        params.overhang_min_slope,
        params.overhang_full_slope,
        params.overhang_undercut_max,
        params.overhang_lip_max,
        params.overhang_roof_min,
        params.overhang_max_below,
    ] {
        fold(&f.to_bits().to_le_bytes());
    }
    h
}

/// Column-level terrain context passed to karst sinkhole, alcove, and overhang evaluators.
#[derive(Clone, Copy, Debug)]
pub struct ColumnContext {
    /// Post-hydro, post-CNN surface height `H(x, z)`.
    pub height: f32,
    /// Mountain mask in `[0, 1]`.
    pub mountain: f32,
    /// Coast mask in `[0, 1]`.
    pub coast: f32,
    /// Local terrain slope magnitude `|∇H|` in blocks/block.
    pub slope: f32,
    /// Water/river/lake/beach safety in `[0, 1]`. Must be exact `0.0` on any water or buffer column.
    pub water_safety: f32,
}

/// Diagnostic breakdown of karst features at a column or 3D point.
#[derive(Clone, Copy, Debug, Default)]
pub struct KarstSample {
    /// Regional limestone/karst province intensity in `[0, 1]`.
    pub province: f32,
    /// Surface height depression from karst sinkholes (`<= 0.0`, exact `0.0` outside sinkholes).
    pub sinkhole_delta_h: f32,
    /// 3D density delta from cliffside cave alcoves (`<= 0.0`).
    pub alcove_delta_d: f32,
    /// 3D density delta from differential-erosion overhangs / rock shelters (`-` undercut, `+` brow).
    pub overhang_delta_d: f32,
}

impl KarstSample {
    /// Total 3D density delta (`alcove_delta_d + overhang_delta_d`).
    #[must_use]
    #[inline]
    pub fn total_density_delta(&self) -> f32 {
        self.alcove_delta_d + self.overhang_delta_d
    }
}

/// Deterministic karst, cliff-alcove, and rock-shelter evaluator keyed by terrain seed.
#[derive(Clone, Copy, Debug)]
pub struct KarstField {
    seed: u64,
    params: KarstParams,
}

/// Quintic C² smoothstep on `[edge0, edge1]`.
#[must_use]
#[inline]
pub fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    if edge1 <= edge0 {
        return if x >= edge1 { 1.0 } else { 0.0 };
    }
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
}

#[inline]
fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

/// 3D quintic value noise in `[-1, 1]` using [`hash3`] (no libm).
#[inline]
fn value3(seed: u64, salt: u64, x: f32, y: f32, z: f32) -> f32 {
    let (xf, yf, zf) = (x.floor(), y.floor(), z.floor());
    let (xi, yi, zi) = (xf as i32, yf as i32, zf as i32);
    let fade = |t: f32| t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
    let (u, v, w) = (fade(x - xf), fade(y - yf), fade(z - zf));
    let c = |dx: i32, dy: i32, dz: i32| {
        unit(hash3(
            seed,
            salt,
            xi.wrapping_add(dx),
            yi.wrapping_add(dy),
            zi.wrapping_add(dz),
        )) * 2.0
            - 1.0
    };
    let x00 = lerp(c(0, 0, 0), c(1, 0, 0), u);
    let x10 = lerp(c(0, 1, 0), c(1, 1, 0), u);
    let x01 = lerp(c(0, 0, 1), c(1, 0, 1), u);
    let x11 = lerp(c(0, 1, 1), c(1, 1, 1), u);
    let y0 = lerp(x00, x10, v);
    let y1 = lerp(x01, x11, v);
    lerp(y0, y1, w)
}

/// Exact water/river/lake/beach safety mask in `[0, 1]`.
///
/// Returns exact `0.0` whenever the column has water, sits at or near [`SHORE_LEVEL`],
/// fails [`erosion_cnn::hydro_safety`], or lies within `river_buffer` blocks of a river's bank.
#[must_use]
#[inline]
pub fn water_safety_from_hydro(hc: &HydroColumn, river_buffer: f32) -> f32 {
    if hc.has_water() || hc.base.height <= SHORE_LEVEL as f32 + 4.0 {
        return 0.0;
    }
    let hs = erosion_cnn::hydro_safety(hc);
    if hs <= 0.0 {
        return 0.0;
    }
    let river_gate = if hc.river_distance.is_finite() {
        let margin = hc.river_distance - hc.river_half_width;
        if margin <= river_buffer {
            return 0.0;
        }
        smoothstep(river_buffer, river_buffer + 24.0, margin)
    } else {
        1.0
    };
    let coast_gate = 1.0 - smoothstep(0.15, 0.45, hc.base.coast);
    if coast_gate <= 0.0 {
        return 0.0;
    }
    let shore_gate = smoothstep(
        SHORE_LEVEL as f32 + 4.0,
        SHORE_LEVEL as f32 + 12.0,
        hc.base.height,
    );
    hs * river_gate * coast_gate * shore_gate
}

/// Smooth 1-block bilinear interpolation of [`KeenisErosion::hydro_safety_quart`] (the
/// continuous 2D EDT distance-to-water field). Never snaps discontinuously at channel
/// `c.reach` and keeps dry wetland peat-hummock islets safely at `0.0`.
#[inline]
fn hydro_safety_smooth(erosion: &KeenisErosion, x: i32, z: i32) -> f32 {
    let qx = x.div_euclid(4);
    let qz = z.div_euclid(4);
    let fx = x.rem_euclid(4) as f32 * 0.25;
    let fz = z.rem_euclid(4) as f32 * 0.25;
    let h00 = erosion.hydro_safety_quart(qx, qz);
    let h10 = erosion.hydro_safety_quart(qx + 1, qz);
    let h01 = erosion.hydro_safety_quart(qx, qz + 1);
    let h11 = erosion.hydro_safety_quart(qx + 1, qz + 1);
    let hx0 = h00 + (h10 - h00) * fx;
    let hx1 = h01 + (h11 - h01) * fx;
    (hx0 + (hx1 - hx0) * fz).clamp(0.0, 1.0)
}

/// Combine a smooth 2D EDT `hs_edt` sample with `hc`'s water/coast/shore gates.
#[inline]
pub(crate) fn water_safety_from_edt(hc: &HydroColumn, hs_edt: f32) -> f32 {
    if hc.has_water() || hc.base.height <= SHORE_LEVEL as f32 + 4.0 {
        return 0.0;
    }
    let coast_gate = 1.0 - smoothstep(0.15, 0.45, hc.base.coast);
    let shore_gate = smoothstep(
        SHORE_LEVEL as f32 + 4.0,
        SHORE_LEVEL as f32 + 12.0,
        hc.base.height,
    );
    (hs_edt * coast_gate * shore_gate).clamp(0.0, 1.0)
}

/// Build a [`ColumnContext`] at integer block `(x, z)` from [`KeenisErosion`] (post-hydro,
/// post-CNN heights and exact water safety), reusing a pre-sampled [`HydroColumn`] at `(x, z)`.
#[must_use]
#[inline]
pub fn column_context_from_erosion_with_hydro(
    erosion: &KeenisErosion,
    x: i32,
    z: i32,
    hc: &HydroColumn,
    _river_buffer: f32,
) -> ColumnContext {
    let ws = if hc.has_water() || hc.base.height <= SHORE_LEVEL as f32 + 4.0 {
        0.0
    } else {
        water_safety_from_edt(hc, hydro_safety_smooth(erosion, x, z))
    };
    let h = hc.base.height + erosion.delta_h_at_with_hydro(x, z, hc);
    if ws <= 0.0 {
        return ColumnContext {
            height: h,
            mountain: hc.base.mountain,
            coast: hc.base.coast,
            slope: 0.0,
            water_safety: 0.0,
        };
    }

    // 4-block central difference matches the 4x8x4 surface_model quart cell grid cleanly,
    // routed through the L1-resident `final_height_at_cached` rolling window.
    let h_px = erosion.final_height_at_cached(x + 4, z);
    let h_mx = erosion.final_height_at_cached(x - 4, z);
    let h_pz = erosion.final_height_at_cached(x, z + 4);
    let h_mz = erosion.final_height_at_cached(x, z - 4);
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

/// Build a [`ColumnContext`] at integer block `(x, z)` from [`KeenisErosion`] (post-hydro,
/// post-CNN heights and exact water safety).
#[must_use]
#[inline]
pub fn column_context_from_erosion(
    erosion: &KeenisErosion,
    x: i32,
    z: i32,
    river_buffer: f32,
) -> ColumnContext {
    let hc = erosion.hydro().sample_column(f64::from(x), f64::from(z));
    column_context_from_erosion_with_hydro(erosion, x, z, &hc, river_buffer)
}

impl KarstField {
    /// Construct a karst evaluator with default [`KarstParams`].
    #[must_use]
    pub fn new(seed: u64) -> Self {
        Self {
            seed,
            params: KarstParams::default(),
        }
    }

    /// Construct a karst evaluator with custom [`KarstParams`].
    #[must_use]
    pub fn with_params(seed: u64, params: KarstParams) -> Self {
        Self { seed, params }
    }

    /// Terrain seed used by this evaluator.
    #[must_use]
    #[inline]
    pub const fn seed(&self) -> u64 {
        self.seed
    }

    /// Parameters used by this evaluator.
    #[must_use]
    #[inline]
    pub const fn params(&self) -> &KarstParams {
        &self.params
    }

    /// Regional limestone/karst lithology province intensity in `[0, 1]`.
    #[must_use]
    #[inline]
    pub fn province(&self, x: f64, z: f64) -> f32 {
        let p = &self.params;
        let wx = f64::from(value2(self.seed, SALT_PROVINCE_WARP_X, x / 1800.0, z / 1800.0)) * 160.0;
        let wz = f64::from(value2(self.seed, SALT_PROVINCE_WARP_Z, x / 1800.0, z / 1800.0)) * 160.0;
        let xw = x + wx;
        let zw = z + wz;
        let n0 = value2(
            self.seed,
            SALT_PROVINCE_BASE,
            xw / p.province_wavelength,
            zw / p.province_wavelength,
        );
        let n1 = value2(
            self.seed,
            SALT_PROVINCE_DETAIL,
            xw / p.province_detail_wl,
            zw / p.province_detail_wl,
        );
        let raw = 0.5 + 0.5 * (0.72 * n0 + 0.28 * n1);
        smoothstep(p.province_lo, p.province_hi, raw)
    }

    /// Surface height depression (`<= 0.0`) from karst sinkholes (dolines) at `(x, z)`.
    ///
    /// Guaranteed exact `0.0` wherever `ctx.water_safety <= 0.0`, outside karst provinces,
    /// on steep cliff faces, or below `sinkhole_min_elev`.
    #[must_use]
    #[inline]
    pub fn sinkhole_delta_h(&self, x: f64, z: f64, ctx: &ColumnContext) -> f32 {
        let p = &self.params;
        if ctx.water_safety <= 0.0
            || ctx.height <= p.sinkhole_min_elev
            || ctx.height >= p.sinkhole_max_elev
            || ctx.slope >= p.sinkhole_max_slope
        {
            return 0.0;
        }
        let elev_gate = smoothstep(p.sinkhole_min_elev, p.sinkhole_min_elev + 18.0, ctx.height)
            * (1.0 - smoothstep(p.sinkhole_max_elev - 120.0, p.sinkhole_max_elev, ctx.height));
        let slope_gate = 1.0 - smoothstep(0.22, p.sinkhole_max_slope, ctx.slope);
        let gate = elev_gate * slope_gate * ctx.water_safety;
        if gate <= 0.0 {
            return 0.0;
        }

        let cell = p.sinkhole_cell;
        let i0 = (x / cell).floor() as i32;
        let j0 = (z / cell).floor() as i32;
        let mut total_depth = 0.0f32;

        for dj in -1..=1 {
            let cj = j0.wrapping_add(dj);
            for di in -1..=1 {
                let ci = i0.wrapping_add(di);
                let h0 = hash3(self.seed, SALT_SINKHOLE, ci, 0, cj);
                let jx = 0.22 + 0.56 * unit(mix64(h0 ^ 0x11));
                let jz = 0.22 + 0.56 * unit(mix64(h0 ^ 0x22));
                let cx = (f64::from(ci) + f64::from(jx)) * cell;
                let cz = (f64::from(cj) + f64::from(jz)) * cell;

                let dx = (x - cx) as f32;
                let dz = (z - cz) as f32;
                let r_max = p.sinkhole_max_radius * 1.12;
                if dx * dx + dz * dz >= r_max * r_max {
                    continue;
                }

                let prov = self.province(cx, cz);
                if prov <= 0.0 {
                    continue;
                }
                let roll = unit(mix64(h0 ^ 0x33));
                if roll >= p.sinkhole_chance * prov {
                    continue;
                }

                let radius = lerp(
                    p.sinkhole_min_radius,
                    p.sinkhole_max_radius,
                    unit(mix64(h0 ^ 0x44)),
                );
                let minor = lerp(0.76, 1.0, unit(mix64(h0 ^ 0x55)));
                let theta = unit(mix64(h0 ^ 0x66)) * TAU;
                let ct = det_cos(theta);
                let st = det_sin(theta);
                let lx = dx * ct + dz * st;
                let lz = (-dx * st + dz * ct) / minor;
                let r_sq = lx * lx + lz * lz;
                let r_ell = r_sq.sqrt();

                // Organic 2nd/3rd-harmonic rim wobble (libm-free via angle identities).
                let wobble = if r_ell > 1e-4 {
                    let c = lx / r_ell;
                    let s = lz / r_ell;
                    let c2 = c * c - s * s;
                    let s2 = 2.0 * c * s;
                    let c3 = 4.0 * c * c * c - 3.0 * c;
                    let s3 = 3.0 * s - 4.0 * s * s * s;
                    let p1 = unit(mix64(h0 ^ 0x77)) * TAU;
                    let p2 = unit(mix64(h0 ^ 0x88)) * TAU;
                    let w2 = c2 * det_cos(p1) - s2 * det_sin(p1);
                    let w3 = c3 * det_cos(p2) + s3 * det_sin(p2);
                    1.0 + 0.06 * w2 + 0.04 * w3
                } else {
                    1.0
                };

                let r_eff = radius * wobble;
                if r_ell >= r_eff {
                    continue;
                }

                let u = r_ell / r_eff;
                // Flat walkable doline floor for u <= 0.22, C² smooth walls rising to u = 1.0.
                let wall_t = smoothstep(0.22, 1.0, u);
                let bowl = 1.0 - smoothstep(0.0, 1.0, wall_t);
                // Subtle mid-wall limestone bench for natural Minecraft traversal.
                let bench = 0.06 * det_sin(bowl * TAU) * (1.0 - smoothstep(0.82, 1.0, u));
                let profile = (bowl + bench).clamp(0.0, 1.0);

                let depth = lerp(
                    p.sinkhole_min_depth,
                    p.sinkhole_max_depth,
                    unit(mix64(h0 ^ 0x99)),
                ) * (0.65 + 0.35 * prov);
                total_depth = (total_depth + depth * profile).min(p.sinkhole_max_depth * 1.15);
            }
        }

        if total_depth <= 0.0 {
            return 0.0;
        }
        let max_safe_drop = (ctx.height - (SEA_LEVEL as f32 + 6.0)).max(0.0);
        -(total_depth * gate).min(max_safe_drop)
    }

    /// 3D density delta (`<= 0.0`) for cliffside cave alcoves / portals at `(x, y, z)`.
    ///
    /// Strictly `0.0` on flat/gentle terrain (`slope <= alcove_min_slope`), near water/rivers,
    /// below `SEA_LEVEL + 4`, and within `alcove_roof_min` blocks of the top surface (so top
    /// surface heights on non-cliff terrain remain 100% invariant).
    #[must_use]
    #[inline]
    pub fn alcove_density_delta(&self, x: i32, y: i32, z: i32, ctx: &ColumnContext) -> f32 {
        let p = &self.params;
        if ctx.water_safety <= 0.0
            || ctx.slope <= p.alcove_min_slope
            || y <= SEA_LEVEL as i32 + TRILINEAR_SAFE_MIN_Y_OFFSET
        {
            return 0.0;
        }
        let roof_min = p.alcove_roof_min.max(TRILINEAR_SAFE_ROOF_MIN);
        let b = ctx.height - y as f32;
        if b <= roof_min || b >= p.alcove_max_below {
            return 0.0;
        }

        let cliff_gate = smoothstep(p.alcove_min_slope, p.alcove_full_slope, ctx.slope);
        let roof_gate = smoothstep(roof_min, roof_min + 2.0, b);
        let deep_gate = 1.0 - smoothstep(p.alcove_max_below - 6.0, p.alcove_max_below, b);
        let gate = cliff_gate * roof_gate * deep_gate * ctx.water_safety;
        if gate <= 0.0 {
            return 0.0;
        }

        let xf = f64::from(x);
        let zf = f64::from(z);
        let yf = y as f32;
        let cell = p.alcove_cell;
        let i0 = (xf / cell).floor() as i32;
        let j0 = (zf / cell).floor() as i32;
        let mut max_carve = 0.0f32;

        for dj in -1..=1 {
            let cj = j0.wrapping_add(dj);
            for di in -1..=1 {
                let ci = i0.wrapping_add(di);
                let h0 = hash3(self.seed, SALT_ALCOVE, ci, 0, cj);
                let jx = 0.24 + 0.52 * unit(mix64(h0 ^ 0x11));
                let jz = 0.24 + 0.52 * unit(mix64(h0 ^ 0x22));
                let cx = (f64::from(ci) + f64::from(jx)) * cell;
                let cz = (f64::from(cj) + f64::from(jz)) * cell;

                let dx = (xf - cx) as f32;
                let dz = (zf - cz) as f32;
                let r_sq = dx * dx + dz * dz;
                if r_sq >= p.alcove_max_radius * p.alcove_max_radius {
                    continue;
                }

                let prov = self.province(cx, cz);
                let chance = lerp(p.alcove_chance_rock, p.alcove_chance_karst, prov);
                if unit(mix64(h0 ^ 0x33)) >= chance {
                    continue;
                }

                // Horizontal level selection aligned to `CELL_Y = 8` planes so alcoves never
                // Nyquist-alias out on the 4x8x4 density lattice, with flat floor & arched vault.
                let phase = ((unit(mix64(h0 ^ 0x44)) * p.alcove_level_spacing) / 8.0).round() * 8.0;
                let band_idx = ((yf - phase) / p.alcove_level_spacing).round();
                let y_mid = band_idx * p.alcove_level_spacing + phase;
                // Keep alcove floors safely above sea level (zero CELL_Y bleed into sea-level cells).
                if y_mid < SEA_LEVEL as f32 + TRILINEAR_SAFE_ALCOVE_Y_MID_OFFSET {
                    continue;
                }

                let half_h = lerp(
                    p.alcove_min_half_height,
                    p.alcove_max_half_height,
                    unit(mix64(h0 ^ 0x55)),
                )
                .max(TRILINEAR_SAFE_ALCOVE_HALF_H);
                let dy = yf - y_mid;
                if dy.abs() >= half_h {
                    continue;
                }

                let radius = lerp(
                    p.alcove_min_radius,
                    p.alcove_max_radius,
                    unit(mix64(h0 ^ 0x66)),
                );
                let r = r_sq.sqrt();
                if r >= radius {
                    continue;
                }

                let v = dy / half_h; // in (-1, 1)
                // Flat walkable floor (v < 0) + parabolic arched vault ceiling (v >= 0).
                let (arch_width, vert_profile) = if v < 0.0 {
                    let w = 1.0 - 0.15 * v * v;
                    let vp = 1.0 - smoothstep(0.60, 1.0, -v);
                    (w, vp)
                } else {
                    let w = (1.0 - 0.58 * v * v).max(0.18);
                    let vp = 1.0 - smoothstep(0.0, 1.0, v);
                    (w, vp)
                };

                let u_xz = r / (radius * arch_width);
                if u_xz >= 1.0 {
                    continue;
                }
                let radial = 1.0 - smoothstep(0.0, 1.0, u_xz);
                let weather =
                    1.0 + 0.14 * value3(self.seed, SALT_ALCOVE_NOISE, xf as f32 * 0.2, yf * 0.25, zf as f32 * 0.2);
                let carve = (radial * vert_profile * weather).clamp(0.0, 1.15);
                if carve > max_carve {
                    max_carve = carve;
                }
            }
        }

        if max_carve <= 0.0 {
            return 0.0;
        }
        -(max_carve * p.alcove_strength * gate)
    }

    /// 3D density delta for subtle differential-erosion overhangs and rock shelters on steep
    /// cliff faces (`-` recessed rock shelter, `+` subtle caprock overhang lip).
    ///
    /// Strictly `0.0` on gentle/moderate slopes, near water, or within `2.0` blocks of the top
    /// surface (and `0.0` for undercuts within `overhang_roof_min` blocks of the top surface).
    #[must_use]
    #[inline]
    pub fn overhang_density_delta(&self, x: i32, y: i32, z: i32, ctx: &ColumnContext) -> f32 {
        let p = &self.params;
        if ctx.water_safety <= 0.0
            || ctx.slope <= p.overhang_min_slope
            || y <= SEA_LEVEL as i32 + TRILINEAR_SAFE_MIN_Y_OFFSET
        {
            return 0.0;
        }
        let max_below = p.overhang_max_below.max(TRILINEAR_SAFE_OVERHANG_MAX_BELOW);
        let b = ctx.height - y as f32;
        if b <= 2.0 || b >= max_below {
            return 0.0;
        }

        let xf = f64::from(x);
        let zf = f64::from(z);
        let patch_raw = 0.5
            + 0.5
                * value2(
                    self.seed,
                    SALT_OVERHANG_PATCH,
                    xf / p.overhang_wavelength,
                    zf / p.overhang_wavelength,
                );
        let prov = self.province(xf, zf);
        let patch_lo = lerp(0.42, 0.28, prov);
        let patch = smoothstep(patch_lo, patch_lo + 0.34, patch_raw);
        if patch <= 0.0 {
            return 0.0;
        }

        let y_sea_gate = smoothstep(
            SEA_LEVEL as f32 + TRILINEAR_SAFE_MIN_Y_OFFSET as f32,
            SEA_LEVEL as f32 + TRILINEAR_SAFE_MIN_Y_OFFSET as f32 + 6.0,
            y as f32,
        );
        let cliff_gate = smoothstep(p.overhang_min_slope, p.overhang_full_slope, ctx.slope);
        let bed_warp = 12.0 * value2(self.seed, SALT_OVERHANG_WARP, xf / 140.0, zf / 140.0);
        let bed_period = p.overhang_bed_period.max(TRILINEAR_SAFE_OVERHANG_BED_PERIOD);
        let phase = (y as f32 + bed_warp) * (TAU / bed_period);
        let wave = det_sin(phase);

        if wave < 0.0 {
            let roof_min = p.overhang_roof_min.max(TRILINEAR_SAFE_ROOF_MIN);
            if b <= roof_min {
                return 0.0;
            }
            let roof_gate = smoothstep(roof_min, roof_min + 3.0, b);
            let deep_gate = 1.0 - smoothstep(max_below - 5.0, max_below, b);
            let strength = (-wave) * p.overhang_undercut_max;
            -(strength * cliff_gate * patch * roof_gate * deep_gate * y_sea_gate * ctx.water_safety)
        } else {
            // Subtle caprock brow only on sheer rock walls with solid backing.
            let lip_slope = smoothstep(0.85, 1.40, ctx.slope);
            if lip_slope <= 0.0 || b >= 12.0 {
                return 0.0;
            }
            let band = smoothstep(2.0, 4.5, b) * (1.0 - smoothstep(8.0, 12.0, b));
            wave * p.overhang_lip_max * lip_slope * patch * band * y_sea_gate * ctx.water_safety
        }
    }

    /// Combined 3D density delta (`alcove_density_delta + overhang_density_delta`) for
    /// [`crate::surface_model::surface_y_with_mod`] and chunk density generators.
    #[must_use]
    #[inline]
    pub fn density_delta_3d(&self, x: i32, y: i32, z: i32, ctx: &ColumnContext) -> f32 {
        self.alcove_density_delta(x, y, z, ctx) + self.overhang_density_delta(x, y, z, ctx)
    }

    /// Precompute all `y`-invariant 2D karst state (overhang patch/warp + active 3×3 alcove
    /// candidates) once per `(x, z)` column. Returns `None` when the column is guaranteed to
    /// produce exact `0.0` for every `y`, allowing callers to skip the entire 3D karst loop.
    #[must_use]
    #[inline]
    pub fn prepare_column(
        &self,
        x: i32,
        z: i32,
        ctx: &ColumnContext,
    ) -> Option<ColumnKarstPrep> {
        let p = &self.params;
        if ctx.water_safety <= 0.0 {
            return None;
        }
        let can_alcove = ctx.slope > p.alcove_min_slope;
        let can_overhang = ctx.slope > p.overhang_min_slope;
        if !can_alcove && !can_overhang {
            return None;
        }
        let xf = f64::from(x);
        let zf = f64::from(z);

        // 1. Overhang 2D invariants
        let mut oh_active = false;
        let mut oh_patch = 0.0f32;
        let mut oh_cliff_gate = 0.0f32;
        let mut oh_bed_warp = 0.0f32;
        let mut oh_lip_slope = 0.0f32;
        if can_overhang {
            let patch_raw = 0.5
                + 0.5
                    * value2(
                        self.seed,
                        SALT_OVERHANG_PATCH,
                        xf / p.overhang_wavelength,
                        zf / p.overhang_wavelength,
                    );
            let prov = self.province(xf, zf);
            let patch_lo = lerp(0.42, 0.28, prov);
            let patch = smoothstep(patch_lo, patch_lo + 0.34, patch_raw);
            if patch > 0.0 {
                oh_active = true;
                oh_patch = patch;
                oh_cliff_gate = smoothstep(p.overhang_min_slope, p.overhang_full_slope, ctx.slope);
                oh_bed_warp = 12.0 * value2(self.seed, SALT_OVERHANG_WARP, xf / 140.0, zf / 140.0);
                oh_lip_slope = smoothstep(0.85, 1.40, ctx.slope);
            }
        }

        // 2. Alcove 3x3 cell candidates (all y-invariant!)
        let mut alcoves = [AlcovePrep::EMPTY; 9];
        let mut alcove_len = 0u8;
        let alcove_cliff_gate = if can_alcove {
            smoothstep(p.alcove_min_slope, p.alcove_full_slope, ctx.slope)
        } else {
            0.0
        };
        if alcove_cliff_gate > 0.0 {
            let cell = p.alcove_cell;
            let i0 = (xf / cell).floor() as i32;
            let j0 = (zf / cell).floor() as i32;
            let max_r2 = p.alcove_max_radius * p.alcove_max_radius;
            for dj in -1..=1 {
                let cj = j0.wrapping_add(dj);
                for di in -1..=1 {
                    let ci = i0.wrapping_add(di);
                    let h0 = hash3(self.seed, SALT_ALCOVE, ci, 0, cj);
                    let jx = 0.24 + 0.52 * unit(mix64(h0 ^ 0x11));
                    let jz = 0.24 + 0.52 * unit(mix64(h0 ^ 0x22));
                    let cx = (f64::from(ci) + f64::from(jx)) * cell;
                    let cz = (f64::from(cj) + f64::from(jz)) * cell;
                    let dx = (xf - cx) as f32;
                    let dz = (zf - cz) as f32;
                    let r_sq = dx * dx + dz * dz;
                    if r_sq >= max_r2 {
                        continue;
                    }
                    let prov = self.province(cx, cz);
                    let chance = lerp(p.alcove_chance_rock, p.alcove_chance_karst, prov);
                    if unit(mix64(h0 ^ 0x33)) >= chance {
                        continue;
                    }
                    let radius = lerp(
                        p.alcove_min_radius,
                        p.alcove_max_radius,
                        unit(mix64(h0 ^ 0x66)),
                    );
                    let r = r_sq.sqrt();
                    if r >= radius {
                        continue;
                    }
                    let phase = ((unit(mix64(h0 ^ 0x44)) * p.alcove_level_spacing) / 8.0).round() * 8.0;
                    let half_h = lerp(
                        p.alcove_min_half_height,
                        p.alcove_max_half_height,
                        unit(mix64(h0 ^ 0x55)),
                    )
                    .max(TRILINEAR_SAFE_ALCOVE_HALF_H);
                    alcoves[alcove_len as usize] = AlcovePrep {
                        r,
                        radius,
                        phase,
                        half_h,
                    };
                    alcove_len += 1;
                }
            }
        }

        if !oh_active && alcove_len == 0 {
            return None;
        }

        Some(ColumnKarstPrep {
            seed: self.seed,
            params: self.params,
            x,
            z,
            height: ctx.height,
            water_safety: ctx.water_safety,
            oh_active,
            oh_patch,
            oh_cliff_gate,
            oh_bed_warp,
            oh_lip_slope,
            alcove_cliff_gate,
            alcoves,
            alcove_len,
        })
    }

    /// Fast alcove ceiling block selection (single `hash3`, bit-exact with [`Self::surface_block_hint`]
    /// when the caller has already verified `alcove_density_delta(x, y - 1, z, ctx) < -0.04`).
    #[must_use]
    #[inline]
    pub fn alcove_ceiling_block(&self, x: i32, y: i32, z: i32) -> Block {
        let r = unit(hash3(self.seed, SALT_BLOCK_PAINT, x, y, z));
        if r < 0.45 {
            Block::DripstoneBlock
        } else if r < 0.72 {
            Block::Stone
        } else {
            Block::Tuff
        }
    }

    /// Full diagnostic sample at `(x, y, z)` combining province, sinkhole depression,
    /// cliff alcove carving, and differential-erosion overhang modulation.
    #[must_use]
    #[inline]
    pub fn sample_3d(&self, x: i32, y: i32, z: i32, ctx: &ColumnContext) -> KarstSample {
        let xf = f64::from(x);
        let zf = f64::from(z);
        KarstSample {
            province: self.province(xf, zf),
            sinkhole_delta_h: self.sinkhole_delta_h(xf, zf, ctx),
            alcove_delta_d: self.alcove_density_delta(x, y, z, ctx),
            overhang_delta_d: self.overhang_density_delta(x, y, z, ctx),
        }
    }

    /// Optional limestone/karst surface block override hint for sinkhole floors, karst
    /// limestone walls, and cave-alcove/overhang ceilings.
    ///
    /// Returns `None` outside active karst features so callers fall back cleanly to
    /// [`crate::surface_rules::SurfaceRules::top_block`].
    #[must_use]
    #[inline]
    pub fn surface_block_hint(
        &self,
        x: i32,
        y: i32,
        z: i32,
        ctx: &ColumnContext,
        ceiling: bool,
    ) -> Option<Block> {
        if ctx.water_safety <= 0.0 {
            return None;
        }
        let xf = f64::from(x);
        let zf = f64::from(z);
        let prov = self.province(xf, zf);
        let r = unit(hash3(self.seed, SALT_BLOCK_PAINT, x, y, z));

        if ceiling {
            let alcove = self.alcove_density_delta(x, y - 1, z, ctx);
            if alcove < -0.04 || prov > 0.35 {
                return Some(if r < 0.45 {
                    Block::DripstoneBlock
                } else if r < 0.72 {
                    Block::Stone
                } else {
                    Block::Tuff
                });
            }
            return None;
        }

        let sink = self.sinkhole_delta_h(xf, zf, ctx);
        if sink <= -2.5 && ctx.slope < 0.32 {
            // Damp mossy/clay doline floor.
            return Some(if r < 0.55 {
                Block::MossBlock
            } else if r < 0.80 {
                Block::Clay
            } else {
                Block::Gravel
            });
        }
        if sink <= -0.8 || (prov > 0.50 && ctx.slope >= 0.48) {
            // Weathered pale limestone exposure (calcite / dripstone / stone).
            let band = 0.5 + 0.5 * det_sin(y as f32 * 0.45 + 3.0 * value2(self.seed, SALT_BLOCK_PAINT, xf / 32.0, zf / 32.0));
            return Some(if band > 0.65 {
                Block::Calcite
            } else if band > 0.35 {
                Block::DripstoneBlock
            } else {
                Block::Stone
            });
        }
        None
    }
}

/// Post-hydro, post-CNN, post-karst-sinkhole surface height at integer block `(x, z)`.
///
/// Outside karst sinkholes (and on every ocean, beach, river, and lake column), this is
/// bit-identical to [`crate::surface_model::final_height_at`].
#[derive(Clone, Copy)]
struct AlcovePrep {
    r: f32,
    radius: f32,
    phase: f32,
    half_h: f32,
}

impl AlcovePrep {
    const EMPTY: Self = Self {
        r: 0.0,
        radius: 1.0,
        phase: 0.0,
        half_h: 1.0,
    };
}

/// Precomputed `y`-invariant 2D karst column state produced by [`KarstField::prepare_column`].
///
/// Evaluating [`Self::density_delta_3d`] across a vertical column is bit-identical to
/// [`KarstField::density_delta_3d`] while avoiding redundant 2D noise and 3×3 alcove searches.
#[derive(Clone, Copy)]
pub struct ColumnKarstPrep {
    seed: u64,
    params: KarstParams,
    x: i32,
    z: i32,
    height: f32,
    water_safety: f32,
    oh_active: bool,
    oh_patch: f32,
    oh_cliff_gate: f32,
    oh_bed_warp: f32,
    oh_lip_slope: f32,
    alcove_cliff_gate: f32,
    alcoves: [AlcovePrep; 9],
    alcove_len: u8,
}

impl ColumnKarstPrep {
    /// Bit-exact equivalent of [`KarstField::alcove_density_delta`] at `y`.
    #[must_use]
    #[inline]
    pub fn alcove_density_delta(&self, y: i32) -> f32 {
        if self.alcove_len == 0 || y <= SEA_LEVEL as i32 + TRILINEAR_SAFE_MIN_Y_OFFSET {
            return 0.0;
        }
        let p = &self.params;
        let roof_min = p.alcove_roof_min.max(TRILINEAR_SAFE_ROOF_MIN);
        let b = self.height - y as f32;
        if b <= roof_min || b >= p.alcove_max_below {
            return 0.0;
        }
        let roof_gate = smoothstep(roof_min, roof_min + 2.0, b);
        let deep_gate = 1.0 - smoothstep(p.alcove_max_below - 6.0, p.alcove_max_below, b);
        let gate = self.alcove_cliff_gate * roof_gate * deep_gate * self.water_safety;
        if gate <= 0.0 {
            return 0.0;
        }
        let yf = y as f32;
        let xf32 = f64::from(self.x) as f32;
        let zf32 = f64::from(self.z) as f32;
        let mut max_carve = 0.0f32;
        for idx in 0..(self.alcove_len as usize) {
            let a = self.alcoves[idx];
            let band_idx = ((yf - a.phase) / p.alcove_level_spacing).round();
            let y_mid = band_idx * p.alcove_level_spacing + a.phase;
            if y_mid < SEA_LEVEL as f32 + TRILINEAR_SAFE_ALCOVE_Y_MID_OFFSET {
                continue;
            }
            let dy = yf - y_mid;
            if dy.abs() >= a.half_h {
                continue;
            }
            let v = dy / a.half_h;
            let (arch_width, vert_profile) = if v < 0.0 {
                let w = 1.0 - 0.15 * v * v;
                let vp = 1.0 - smoothstep(0.60, 1.0, -v);
                (w, vp)
            } else {
                let w = (1.0 - 0.58 * v * v).max(0.18);
                let vp = 1.0 - smoothstep(0.0, 1.0, v);
                (w, vp)
            };
            let u_xz = a.r / (a.radius * arch_width);
            if u_xz >= 1.0 {
                continue;
            }
            let radial = 1.0 - smoothstep(0.0, 1.0, u_xz);
            let weather =
                1.0 + 0.14 * value3(self.seed, SALT_ALCOVE_NOISE, xf32 * 0.2, yf * 0.25, zf32 * 0.2);
            let carve = (radial * vert_profile * weather).clamp(0.0, 1.15);
            if carve > max_carve {
                max_carve = carve;
            }
        }
        if max_carve <= 0.0 {
            return 0.0;
        }
        -(max_carve * p.alcove_strength * gate)
    }

    /// Bit-exact equivalent of [`KarstField::overhang_density_delta`] at `y`.
    #[must_use]
    #[inline]
    pub fn overhang_density_delta(&self, y: i32) -> f32 {
        if !self.oh_active || y <= SEA_LEVEL as i32 + TRILINEAR_SAFE_MIN_Y_OFFSET {
            return 0.0;
        }
        let p = &self.params;
        let max_below = p.overhang_max_below.max(TRILINEAR_SAFE_OVERHANG_MAX_BELOW);
        let b = self.height - y as f32;
        if b <= 2.0 || b >= max_below {
            return 0.0;
        }
        let y_sea_gate = smoothstep(
            SEA_LEVEL as f32 + TRILINEAR_SAFE_MIN_Y_OFFSET as f32,
            SEA_LEVEL as f32 + TRILINEAR_SAFE_MIN_Y_OFFSET as f32 + 6.0,
            y as f32,
        );
        let bed_period = p.overhang_bed_period.max(TRILINEAR_SAFE_OVERHANG_BED_PERIOD);
        let phase = (y as f32 + self.oh_bed_warp) * (TAU / bed_period);
        let wave = det_sin(phase);
        if wave < 0.0 {
            let roof_min = p.overhang_roof_min.max(TRILINEAR_SAFE_ROOF_MIN);
            if b <= roof_min {
                return 0.0;
            }
            let roof_gate = smoothstep(roof_min, roof_min + 3.0, b);
            let deep_gate = 1.0 - smoothstep(max_below - 5.0, max_below, b);
            let strength = (-wave) * p.overhang_undercut_max;
            -(strength
                * self.oh_cliff_gate
                * self.oh_patch
                * roof_gate
                * deep_gate
                * y_sea_gate
                * self.water_safety)
        } else {
            if self.oh_lip_slope <= 0.0 || b >= 12.0 {
                return 0.0;
            }
            let band = smoothstep(2.0, 4.5, b) * (1.0 - smoothstep(8.0, 12.0, b));
            wave * p.overhang_lip_max
                * self.oh_lip_slope
                * self.oh_patch
                * band
                * y_sea_gate
                * self.water_safety
        }
    }

    /// Bit-exact equivalent of [`KarstField::density_delta_3d`] at `y`.
    #[must_use]
    #[inline]
    pub fn density_delta_3d(&self, y: i32) -> f32 {
        self.alcove_density_delta(y) + self.overhang_density_delta(y)
    }

    /// Tight inclusive active Y bounds `(y_lo, y_hi)` where `density_delta_3d(y)` can be non-zero.
    /// `y_lo > y_hi` guarantees exact `0.0` for all `y`.
    #[must_use]
    #[inline]
    pub fn active_y_bounds(&self) -> (i32, i32) {
        let p = &self.params;
        let mut y_lo = i32::MAX;
        let mut y_hi = i32::MIN;
        if self.alcove_len > 0 {
            let lo = (SEA_LEVEL as i32 + 5).max((self.height - p.alcove_max_below).floor() as i32);
            let hi = (self.height - p.alcove_roof_min).ceil() as i32;
            if lo <= hi {
                y_lo = y_lo.min(lo);
                y_hi = y_hi.max(hi);
            }
        }
        if self.oh_active {
            let max_below = p.overhang_max_below.max(TRILINEAR_SAFE_OVERHANG_MAX_BELOW);
            let lo = (SEA_LEVEL as i32 + 7).max((self.height - max_below).floor() as i32);
            let hi = (self.height - 2.0).ceil() as i32;
            if lo <= hi {
                y_lo = y_lo.min(lo);
                y_hi = y_hi.max(hi);
            }
        }
        (y_lo, y_hi)
    }
}

/// Per-chunk karst plan built once from the chunk's `16×16` interior `(HydroColumn, eroded_h)`
/// in a `24×24` padded height grid, evaluating ONLY the needed `±4` halo heights for interior
/// columns with `water_safety > 0.0` (0 extra interior lookups; 0 halo lookups on wet/ocean chunks).
pub struct ChunkKarstPlan {
    pub ctx: [ColumnContext; 256],
    pub sinkhole_dh: [f32; 256],
    pub prep: [Option<ColumnKarstPrep>; 256],
    pub any_3d_karst: bool,
    pub chunk_y_lo: i32,
    pub chunk_y_hi: i32,
}

impl ChunkKarstPlan {
    /// Bit-exact O(1) per-Y 3D karst density delta for chunk-local `(dx, dz)` (`0..16`) and world `y`.
    #[must_use]
    #[inline]
    pub fn density_delta_3d(&self, dx: usize, dz: usize, y: i32) -> f32 {
        if !self.any_3d_karst || y < self.chunk_y_lo || y > self.chunk_y_hi {
            return 0.0;
        }
        match &self.prep[(dz << 4) | dx] {
            Some(p) => p.density_delta_3d(y),
            None => 0.0,
        }
    }
}

impl KarstField {
    /// Build a [`ChunkKarstPlan`] reusing the chunk's already-computed `16×16` interior
    /// `interior_hc` and post-CNN `interior_h` in a `24×24` padded grid (`[x0-4..x0+20) × [z0-4..z0+20)`).
    /// Lazily evaluates ONLY the `±4` halo heights needed by interior columns with `water_safety > 0.0`.
    #[must_use]
    pub fn build_chunk_plan(
        &self,
        chunk_x0: i32,
        chunk_z0: i32,
        interior_hc: &[HydroColumn; 256],
        interior_h: &[f32; 256],
        erosion: &KeenisErosion,
    ) -> ChunkKarstPlan {
        const PAD: usize = 24;
        let mut h_grid = [f32::NAN; PAD * PAD];
        for dz in 0..16 {
            let src = dz * 16;
            let dst = (dz + 4) * PAD + 4;
            h_grid[dst..dst + 16].copy_from_slice(&interior_h[src..src + 16]);
        }

        let qx0 = chunk_x0.div_euclid(4);
        let qz0 = chunk_z0.div_euclid(4);
        let mut hs_quart = [0.0f32; 5 * 5];
        for qdz in 0..5usize {
            for qdx in 0..5usize {
                hs_quart[qdz * 5 + qdx] =
                    erosion.hydro_safety_quart(qx0 + qdx as i32, qz0 + qdz as i32);
            }
        }
        let mut ctx = [ColumnContext {
            height: 0.0,
            mountain: 0.0,
            coast: 0.0,
            slope: 0.0,
            water_safety: 0.0,
        }; 256];
        let mut sinkhole_dh = [0.0f32; 256];
        let mut prep: [Option<ColumnKarstPrep>; 256] = [None; 256];
        let mut any_3d_karst = false;
        let mut chunk_y_lo = i32::MAX;
        let mut chunk_y_hi = i32::MIN;

        let mut get_h = |gx: usize, gz: usize| -> f32 {
            let idx = gz * PAD + gx;
            let v = h_grid[idx];
            if !v.is_nan() {
                return v;
            }
            let wx = chunk_x0 + gx as i32 - 4;
            let wz = chunk_z0 + gz as i32 - 4;
            let h = erosion.final_height_at_cached(wx, wz);
            h_grid[idx] = h;
            h
        };

        for dz in 0..16 {
            let z = chunk_z0 + dz as i32;
            let gz = dz + 4;
            for dx in 0..16 {
                let x = chunk_x0 + dx as i32;
                let gx = dx + 4;
                let ci = (dz << 4) | dx;
                let hc = &interior_hc[ci];
                let h = interior_h[ci];
                let qx = dx >> 2;
                let qz = dz >> 2;
                let fx = (dx & 3) as f32 * 0.25;
                let fz = (dz & 3) as f32 * 0.25;
                let h00 = hs_quart[qz * 5 + qx];
                let h10 = hs_quart[qz * 5 + qx + 1];
                let h01 = hs_quart[(qz + 1) * 5 + qx];
                let h11 = hs_quart[(qz + 1) * 5 + qx + 1];
                let h0 = h00 + (h10 - h00) * fx;
                let h1 = h01 + (h11 - h01) * fx;
                let hs_edt = h0 + (h1 - h0) * fz;
                let ws = water_safety_from_edt(hc, hs_edt);
                let c = if ws <= 0.0 {
                    ColumnContext {
                        height: h,
                        mountain: hc.base.mountain,
                        coast: hc.base.coast,
                        slope: 0.0,
                        water_safety: 0.0,
                    }
                } else {
                    let h_px = get_h(gx + 4, gz);
                    let h_mx = get_h(gx - 4, gz);
                    let h_pz = get_h(gx, gz + 4);
                    let h_mz = get_h(gx, gz - 4);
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
                };
                ctx[ci] = c;
                if ws > 0.0 {
                    sinkhole_dh[ci] = self.sinkhole_delta_h(f64::from(x), f64::from(z), &c);
                    if let Some(p) = self.prepare_column(x, z, &c) {
                        let (ylo, yhi) = p.active_y_bounds();
                        if ylo <= yhi {
                            any_3d_karst = true;
                            chunk_y_lo = chunk_y_lo.min(ylo);
                            chunk_y_hi = chunk_y_hi.max(yhi);
                        }
                        prep[ci] = Some(p);
                    }
                }
            }
        }

        ChunkKarstPlan {
            ctx,
            sinkhole_dh,
            prep,
            any_3d_karst,
            chunk_y_lo,
            chunk_y_hi,
        }
    }
}

#[must_use]
#[inline]
pub fn final_height_with_karst(
    erosion: &KeenisErosion,
    karst: &KarstField,
    x: i32,
    z: i32,
) -> f32 {
    let ctx = column_context_from_erosion(erosion, x, z, karst.params().sinkhole_river_buffer);
    ctx.height + karst.sinkhole_delta_h(f64::from(x), f64::from(z), &ctx)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::field::Column;
    use crate::hydro::{NO_LEVEL, NO_WATER};
    use crate::seeds::terrain_seed;
    use crate::surface_model::column_cavities;

    fn make_hydro_column(
        height: f32,
        coast: f32,
        river_water_y: f32,
        river_is_lake: bool,
        river_half_width: f32,
        river_distance: f32,
    ) -> HydroColumn {
        HydroColumn {
            base: Column {
                height,
                coast,
                ..Column::default()
            },
            river_water_y,
            river_is_lake,
            river_is_split: false,
            river_flux: if river_half_width > 0.0 { 16.0 } else { 0.0 },
            river_half_width,
            river_distance,
            river_level: if river_half_width > 0.0 { 0 } else { NO_LEVEL },
            river_bend_lat: 0.0,
            braid_activity: 0.0,
            is_waterfall_lip: false,
        }
    }

    #[test]
    fn karst_params_hash_is_stable_and_sensitive() {
        macro_rules! check_f64 {
            ($base:expr, $h0:expr, $($field:ident),+ $(,)?) => {
                $(
                    {
                        let mut p = $base;
                        p.$field += 1.0;
                        assert_ne!(
                            karst_params_hash(&p),
                            $h0,
                            "hash did not change when {} changed",
                            stringify!($field)
                        );
                    }
                )+
            };
        }

        macro_rules! check_f32 {
            ($base:expr, $h0:expr, $($field:ident),+ $(,)?) => {
                $(
                    {
                        let mut p = $base;
                        p.$field += 0.01;
                        assert_ne!(
                            karst_params_hash(&p),
                            $h0,
                            "hash did not change when {} changed",
                            stringify!($field)
                        );
                    }
                )+
            };
        }

        let base = KarstParams::default();
        let h0 = karst_params_hash(&base);
        assert_ne!(h0, 0);
        assert_eq!(h0, karst_params_hash(&KarstParams::default()));

        check_f64!(
            base,
            h0,
            province_wavelength,
            province_detail_wl,
            sinkhole_cell,
            alcove_cell,
            overhang_wavelength,
        );
        check_f32!(
            base,
            h0,
            province_lo,
            province_hi,
            sinkhole_chance,
            sinkhole_min_radius,
            sinkhole_max_radius,
            sinkhole_min_depth,
            sinkhole_max_depth,
            sinkhole_max_slope,
            sinkhole_min_elev,
            sinkhole_max_elev,
            sinkhole_river_buffer,
            alcove_chance_karst,
            alcove_chance_rock,
            alcove_min_slope,
            alcove_full_slope,
            alcove_min_radius,
            alcove_max_radius,
            alcove_min_half_height,
            alcove_max_half_height,
            alcove_level_spacing,
            alcove_roof_min,
            alcove_max_below,
            alcove_strength,
            overhang_bed_period,
            overhang_min_slope,
            overhang_full_slope,
            overhang_undercut_max,
            overhang_lip_max,
            overhang_roof_min,
            overhang_max_below,
        );
    }

    #[test]
    fn water_safety_exact_zero_on_ocean_river_lake_and_buffer() {
        let seed = terrain_seed(42069);
        let karst = KarstField::new(seed);
        let buf = karst.params().sinkhole_river_buffer;

        // Synthetic HydroColumn checks: ocean, shore, coast, river, river bank buffer, lake.
        let synthetic_zero_cases = [
            (
                "ocean",
                make_hydro_column(50.0, 0.0, NO_WATER, false, 0.0, f32::INFINITY),
            ),
            (
                "shore",
                make_hydro_column(65.0, 0.0, NO_WATER, false, 0.0, f32::INFINITY),
            ),
            (
                "coast_band",
                make_hydro_column(110.0, 0.5, NO_WATER, false, 0.0, f32::INFINITY),
            ),
            (
                "river",
                make_hydro_column(100.0, 0.0, 102.0, false, 8.0, 3.0),
            ),
            (
                "river_bank_inside_buffer",
                make_hydro_column(120.0, 0.0, NO_WATER, false, 10.0, 10.0 + buf),
            ),
            (
                "river_bank_near",
                make_hydro_column(120.0, 0.0, NO_WATER, false, 10.0, 18.0),
            ),
            (
                "lake",
                make_hydro_column(96.0, 0.0, 99.0, true, 36.0, 12.0),
            ),
        ];

        for (label, hc) in synthetic_zero_cases {
            let ws = water_safety_from_hydro(&hc, buf);
            assert_eq!(ws, 0.0, "expected exact 0.0 water_safety for {label}");
            let ctx = ColumnContext {
                height: hc.base.height.max(120.0),
                mountain: 0.5,
                coast: hc.base.coast,
                slope: 1.4,
                water_safety: ws,
            };
            assert_eq!(karst.sinkhole_delta_h(32.0, 32.0, &ctx), 0.0, "{label}");
            assert_eq!(karst.alcove_density_delta(32, 110, 32, &ctx), 0.0, "{label}");
            assert_eq!(
                karst.overhang_density_delta(32, 110, 32, &ctx),
                0.0,
                "{label}"
            );
        }

        // Dry inland control must be strictly positive.
        let dry = make_hydro_column(140.0, 0.0, NO_WATER, false, 0.0, f32::INFINITY);
        assert!(water_safety_from_hydro(&dry, buf) > 0.0);

        // Real KeenisErosion scan over ocean, river, and lake columns.
        let erosion = KeenisErosion::new(seed);
        let hydro = erosion.hydro();
        let mut ocean_pts = Vec::new();
        let mut river_pts = Vec::new();
        let mut lake_pts = Vec::new();

        // Coarse scan for ocean & lakes, plus finer local scan for rivers.
        for gx in -24..=24 {
            for gz in -24..=24 {
                if ocean_pts.len() >= 8 && river_pts.len() >= 8 && lake_pts.len() >= 4 {
                    break;
                }
                let x = gx * 256;
                let z = gz * 256;
                let hc = hydro.sample_column(f64::from(x), f64::from(z));
                if hc.base.height <= SHORE_LEVEL as f32 && ocean_pts.len() < 8 {
                    ocean_pts.push((x, z));
                } else if hc.has_water() && hc.river_is_lake && lake_pts.len() < 4 {
                    lake_pts.push((x, z));
                } else if hc.has_water() && !hc.river_is_lake && river_pts.len() < 8 {
                    river_pts.push((x, z));
                }
            }
        }
        if river_pts.len() < 8 {
            for gx in 0..64 {
                for gz in 0..64 {
                    if river_pts.len() >= 8 {
                        break;
                    }
                    let x = gx * 32;
                    let z = gz * 32;
                    let hc = hydro.sample_column(f64::from(x), f64::from(z));
                    if hc.has_water() && !hc.river_is_lake {
                        river_pts.push((x, z));
                    }
                }
            }
        }

        assert!(!ocean_pts.is_empty(), "expected to find ocean columns");
        assert!(!river_pts.is_empty(), "expected to find river columns");

        for (x, z) in ocean_pts.into_iter().chain(river_pts).chain(lake_pts) {
            let ctx = column_context_from_erosion(&erosion, x, z, buf);
            assert_eq!(
                ctx.water_safety, 0.0,
                "expected exact 0.0 water_safety at ({x}, {z})"
            );
            assert_eq!(
                karst.sinkhole_delta_h(f64::from(x), f64::from(z), &ctx),
                0.0,
                "sinkhole non-zero on water at ({x}, {z})"
            );
            let h_i = ctx.height as i32;
            for dy in [6, 10, 14] {
                let y = h_i - dy;
                assert_eq!(
                    karst.alcove_density_delta(x, y, z, &ctx),
                    0.0,
                    "alcove non-zero on water at ({x}, {y}, {z})"
                );
                assert_eq!(
                    karst.overhang_density_delta(x, y, z, &ctx),
                    0.0,
                    "overhang non-zero on water at ({x}, {y}, {z})"
                );
            }
        }
    }

    #[test]
    fn sinkhole_zero_seams_across_cell_and_chunk_boundaries() {
        let karst = KarstField::new(terrain_seed(42069));
        let p = *karst.params();
        let flat_ctx = ColumnContext {
            height: 120.0,
            mountain: 0.1,
            coast: 0.0,
            slope: 0.05,
            water_safety: 1.0,
        };

        // Locate an active sinkhole cell and a non-karst cell.
        let mut active_center = None;
        let mut non_karst_pt = None;
        for ci in -20..=20 {
            for cj in -20..=20 {
                let x = (f64::from(ci) + 0.5) * p.sinkhole_cell;
                let z = (f64::from(cj) + 0.5) * p.sinkhole_cell;
                if active_center.is_none() {
                    // Probe inside the cell on a small grid to hit the jittered doline center.
                    for ox in [-24.0, 0.0, 24.0] {
                        for oz in [-24.0, 0.0, 24.0] {
                            let d = karst.sinkhole_delta_h(x + ox, z + oz, &flat_ctx);
                            if d < -2.0 {
                                active_center = Some((ci, cj, x + ox, z + oz));
                                break;
                            }
                        }
                        if active_center.is_some() {
                            break;
                        }
                    }
                }
                if non_karst_pt.is_none() {
                    let mut all_zero_prov = true;
                    for di in -1..=1 {
                        for dj in -1..=1 {
                            let nx = (f64::from(ci + di) + 0.5) * p.sinkhole_cell;
                            let nz = (f64::from(cj + dj) + 0.5) * p.sinkhole_cell;
                            if karst.province(nx, nz) > 0.0 {
                                all_zero_prov = false;
                            }
                        }
                    }
                    if all_zero_prov && karst.province(x, z) == 0.0 {
                        non_karst_pt = Some((x, z));
                    }
                }
                if active_center.is_some() && non_karst_pt.is_some() {
                    break;
                }
            }
        }

        let (aci, acj, ax, az) = active_center.expect("expected at least one active sinkhole");
        let (nkx, nkz) = non_karst_pt.expect("expected at least one non-karst region");

        // Outside karst provinces, sinkhole_delta_h is exact 0.0.
        assert_eq!(karst.sinkhole_delta_h(nkx, nkz, &flat_ctx), 0.0);

        // On steep slopes (>= sinkhole_max_slope), sinkhole_delta_h is exact 0.0.
        for slope in [p.sinkhole_max_slope, 0.5, 1.2] {
            let steep_ctx = ColumnContext { slope, ..flat_ctx };
            assert_eq!(karst.sinkhole_delta_h(ax, az, &steep_ctx), 0.0);
        }

        // Floor never drops below SEA_LEVEL + 6.0 and delta is always <= 0.0.
        for h in [75.0_f32, 78.0, 82.0, 120.0] {
            let low_ctx = ColumnContext {
                height: h,
                ..flat_ctx
            };
            let d = karst.sinkhole_delta_h(ax, az, &low_ctx);
            assert!(d <= 0.0, "sinkhole delta must be <= 0.0, got {d}");
            assert!(
                h + d >= SEA_LEVEL as f32 + 6.0 - 1e-4,
                "floor {} dropped below SEA_LEVEL + 6.0",
                h + d
            );
        }

        // Continuity across lattice cell boundaries (x = k*96, z = k*96) and chunk boundaries (x = k*16)
        // in both positive and negative coordinates, plus around the active sinkhole.
        let cell_i = p.sinkhole_cell as i32;
        let x_boundaries = [
            -2 * cell_i,
            -cell_i,
            -32,
            -16,
            0,
            16,
            32,
            cell_i,
            2 * cell_i,
            aci * cell_i,
            (aci + 1) * cell_i,
        ];
        let z_samples = [
            -cell_i,
            -16,
            0,
            16,
            cell_i,
            acj * cell_i,
            az.round() as i32,
        ];

        for &bx in &x_boundaries {
            for &z in &z_samples {
                let d_minus = karst.sinkhole_delta_h(f64::from(bx) - 1.0, f64::from(z), &flat_ctx);
                let d_at = karst.sinkhole_delta_h(f64::from(bx), f64::from(z), &flat_ctx);
                let d_plus = karst.sinkhole_delta_h(f64::from(bx) + 1.0, f64::from(z), &flat_ctx);
                assert!(d_minus <= 0.0 && d_at <= 0.0 && d_plus <= 0.0);
                assert!(
                    (d_at - d_minus).abs() < 4.5 && (d_plus - d_at).abs() < 4.5,
                    "step jump across x={bx} at z={z}: {d_minus} -> {d_at} -> {d_plus}"
                );
                let eps_l = karst.sinkhole_delta_h(f64::from(bx) - 0.01, f64::from(z), &flat_ctx);
                let eps_r = karst.sinkhole_delta_h(f64::from(bx) + 0.01, f64::from(z), &flat_ctx);
                assert!(
                    (eps_r - eps_l).abs() < 0.2,
                    "seam discontinuity across x={bx} at z={z}: {eps_l} vs {eps_r}"
                );
            }
        }

        let z_boundaries = [
            -2 * cell_i,
            -cell_i,
            -16,
            0,
            16,
            cell_i,
            2 * cell_i,
            acj * cell_i,
            (acj + 1) * cell_i,
        ];
        for &bz in &z_boundaries {
            let x = ax.round() as i32;
            let d_minus = karst.sinkhole_delta_h(f64::from(x), f64::from(bz) - 1.0, &flat_ctx);
            let d_at = karst.sinkhole_delta_h(f64::from(x), f64::from(bz), &flat_ctx);
            let d_plus = karst.sinkhole_delta_h(f64::from(x), f64::from(bz) + 1.0, &flat_ctx);
            assert!(d_minus <= 0.0 && d_at <= 0.0 && d_plus <= 0.0);
            assert!(
                (d_at - d_minus).abs() < 4.5 && (d_plus - d_at).abs() < 4.5,
                "step jump across z={bz} at x={x}: {d_minus} -> {d_at} -> {d_plus}"
            );
            let eps_l = karst.sinkhole_delta_h(f64::from(x), f64::from(bz) - 0.01, &flat_ctx);
            let eps_r = karst.sinkhole_delta_h(f64::from(x), f64::from(bz) + 0.01, &flat_ctx);
            assert!(
                (eps_r - eps_l).abs() < 0.2,
                "seam discontinuity across z={bz} at x={x}: {eps_l} vs {eps_r}"
            );
        }
    }

    #[test]
    fn alcove_and_overhang_preserve_top_surface_on_flat_and_gentle_terrain() {
        let karst = KarstField::new(terrain_seed(42069));
        let p = *karst.params();

        // Flat and gentle slopes (<= 0.55): both alcove and overhang are exact 0.0 everywhere.
        for slope in [0.0_f32, 0.15, 0.35, 0.55] {
            let ctx = ColumnContext {
                height: 140.0,
                mountain: 0.3,
                coast: 0.0,
                slope,
                water_safety: 1.0,
            };
            for x in (-128..=128).step_by(16) {
                for z in (-128..=128).step_by(16) {
                    for y in (72..=144).step_by(4) {
                        assert_eq!(
                            karst.alcove_density_delta(x, y, z, &ctx),
                            0.0,
                            "alcove non-zero on gentle slope {slope} at ({x},{y},{z})"
                        );
                        assert_eq!(
                            karst.overhang_density_delta(x, y, z, &ctx),
                            0.0,
                            "overhang non-zero on gentle slope {slope} at ({x},{y},{z})"
                        );
                    }
                }
            }
        }

        // Even on steep cliffs, all y within alcove_roof_min of H must have exact 0.0 alcove delta,
        // and overhang must never carve negative density within overhang_roof_min of H (and is exact
        // 0.0 within 2.0 blocks of H).
        let steep_ctx = ColumnContext {
            height: 140.0,
            mountain: 0.8,
            coast: 0.0,
            slope: 1.5,
            water_safety: 1.0,
        };
        let roof_y_min = (steep_ctx.height - p.alcove_roof_min).ceil() as i32;
        for x in (-128..=128).step_by(16) {
            for z in (-128..=128).step_by(16) {
                for y in roof_y_min..=146 {
                    assert_eq!(
                        karst.alcove_density_delta(x, y, z, &steep_ctx),
                        0.0,
                        "alcove modified roof band at ({x},{y},{z})"
                    );
                }
                for y in 138..=146 {
                    assert_eq!(
                        karst.overhang_density_delta(x, y, z, &steep_ctx),
                        0.0,
                        "overhang modified top 2 blocks at ({x},{y},{z})"
                    );
                }
            }
        }
    }

    #[test]
    fn alcove_carves_real_3d_cavity_with_solid_roof_on_steep_cliff() {
        let karst = KarstField::new(terrain_seed(42069));
        let mut found_cavity = None;

        // Scan quart-aligned coordinates for an active alcove cell on a synthetic steep cliff
        // H(x) = 130.0 - 1.5 * (x - bx), slope = 1.5.
        'search: for bx in (0..512).step_by(4) {
            for bz in (0..512).step_by(4) {
                let probe_ctx = ColumnContext {
                    height: 130.0,
                    mountain: 0.7,
                    coast: 0.0,
                    slope: 1.5,
                    water_safety: 1.0,
                };
                let strong_at_corner = [112, 120]
                    .iter()
                    .any(|&y| karst.alcove_density_delta(bx, y, bz, &probe_ctx) < -0.25);
                if !strong_at_corner {
                    continue;
                }

                let cliff_h = move |x: i32| 130.0_f32 - 1.5 * (x - bx) as f32;
                let (top_opt, cavities) = column_cavities(
                    bx,
                    bz,
                    80,
                    150,
                    |cx, _cz| (f64::from(cliff_h(cx)), 0.7, 0.0),
                    |_, _, _| 0.0,
                    |cx, cy, cz| {
                        let ctx = ColumnContext {
                            height: cliff_h(cx),
                            mountain: 0.7,
                            coast: 0.0,
                            slope: 1.5,
                            water_safety: 1.0,
                        };
                        karst.alcove_density_delta(cx, cy, cz, &ctx)
                    },
                );
                if let Some(top_y) = top_opt {
                    for cav in cavities {
                        if cav.air_height >= 3
                            && cav.floor_y.is_some_and(|f| cav.ceiling_y > f)
                            && top_y - cav.ceiling_y >= 2
                        {
                            found_cavity = Some((bx, bz, top_y, cav));
                            break 'search;
                        }
                    }
                }
            }
        }

        let (bx, bz, top_y, cav) =
            found_cavity.expect("expected alcove to carve a real 3D cavity with solid roof");
        assert!(cav.air_height >= 3, "cavity too short at ({bx},{bz})");
        assert!(
            cav.floor_y.is_some_and(|f| cav.ceiling_y > f),
            "invalid floor/ceiling at ({bx},{bz}): {cav:?}"
        );
        assert!(
            top_y - cav.ceiling_y >= 2,
            "roof too thin at ({bx},{bz}): top={top_y}, ceiling={}",
            cav.ceiling_y
        );
    }

    #[test]
    fn overhang_creates_subtle_differential_erosion_on_steep_cliff() {
        let karst = KarstField::new(terrain_seed(42069));
        let p = *karst.params();
        let ctx = ColumnContext {
            height: 140.0,
            mountain: 0.6,
            coast: 0.0,
            slope: 1.4,
            water_safety: 1.0,
        };

        let mut min_delta = 0.0_f32;
        let mut max_delta = 0.0_f32;

        for x in (0..512).step_by(16) {
            for z in (0..512).step_by(16) {
                for y in 114..=142 {
                    let d = karst.overhang_density_delta(x, y, z, &ctx);
                    let b = ctx.height - y as f32;
                    if b <= 2.0 {
                        assert_eq!(d, 0.0, "expected exact 0.0 at b={b} ({x},{y},{z})");
                    }
                    assert!(
                        d >= -p.overhang_undercut_max - 1e-6,
                        "undercut {d} exceeded bound -{}",
                        p.overhang_undercut_max
                    );
                    assert!(
                        d <= p.overhang_lip_max + 1e-6,
                        "lip {d} exceeded bound {}",
                        p.overhang_lip_max
                    );
                    min_delta = min_delta.min(d);
                    max_delta = max_delta.max(d);
                }
            }
        }

        assert!(
            min_delta < -0.01,
            "expected negative undercut on steep cliff, got min={min_delta}"
        );
        assert!(
            max_delta > 0.005,
            "expected positive caprock lip on steep cliff, got max={max_delta}"
        );
    }

    #[test]
    fn surface_block_hint_returns_karst_blocks_and_none_on_water() {
        let karst = KarstField::new(terrain_seed(42069));
        let p = *karst.params();
        let flat_ctx = ColumnContext {
            height: 120.0,
            mountain: 0.1,
            coast: 0.0,
            slope: 0.05,
            water_safety: 1.0,
        };

        // 1. Find a deep sinkhole floor point (sink <= -2.5).
        let mut sink_pt = None;
        'find_sink: for ci in -20..=20 {
            for cj in -20..=20 {
                let bx = (f64::from(ci) + 0.5) * p.sinkhole_cell;
                let bz = (f64::from(cj) + 0.5) * p.sinkhole_cell;
                for ox in [-24.0, -8.0, 8.0, 24.0] {
                    for oz in [-24.0, -8.0, 8.0, 24.0] {
                        let x = (bx + ox).round() as i32;
                        let z = (bz + oz).round() as i32;
                        if karst.sinkhole_delta_h(f64::from(x), f64::from(z), &flat_ctx) <= -2.5 {
                            sink_pt = Some((x, z));
                            break 'find_sink;
                        }
                    }
                }
            }
        }
        let (sx, sz) = sink_pt.expect("expected a deep sinkhole floor point");

        // Water safety 0.0 must always return None (both floor and ceiling).
        let water_ctx = ColumnContext {
            water_safety: 0.0,
            slope: 0.9,
            ..flat_ctx
        };
        assert_eq!(karst.surface_block_hint(sx, 110, sz, &water_ctx, false), None);
        assert_eq!(karst.surface_block_hint(sx, 110, sz, &water_ctx, true), None);

        // Sinkhole floor yields MossBlock / Clay / Gravel.
        let mut saw_moss = false;
        let mut saw_clay = false;
        let mut saw_gravel = false;
        for y in 90..130 {
            let b = karst
                .surface_block_hint(sx, y, sz, &flat_ctx, false)
                .expect("expected sinkhole floor block hint");
            match b {
                Block::MossBlock => saw_moss = true,
                Block::Clay => saw_clay = true,
                Block::Gravel => saw_gravel = true,
                other => panic!("unexpected sinkhole floor block: {other:?}"),
            }
        }
        assert!(saw_moss && saw_clay && saw_gravel);

        // 2. Karst cliff (prov > 0.50, slope >= 0.48) yields Calcite / DripstoneBlock / Stone.
        let mut cliff_pt = None;
        'find_cliff: for gx in -16..=16 {
            for gz in -16..=16 {
                let x = gx * 256;
                let z = gz * 256;
                if karst.province(f64::from(x), f64::from(z)) > 0.55 {
                    cliff_pt = Some((x, z));
                    break 'find_cliff;
                }
            }
        }
        let (cx, cz) = cliff_pt.expect("expected a karst province cliff point");
        let cliff_ctx = ColumnContext {
            height: 140.0,
            mountain: 0.6,
            coast: 0.0,
            slope: 0.9,
            water_safety: 1.0,
        };
        let mut saw_calcite = false;
        let mut saw_drip = false;
        let mut saw_stone = false;
        for y in 100..136 {
            let b = karst
                .surface_block_hint(cx, y, cz, &cliff_ctx, false)
                .expect("expected karst cliff block hint");
            match b {
                Block::Calcite => saw_calcite = true,
                Block::DripstoneBlock => saw_drip = true,
                Block::Stone => saw_stone = true,
                other => panic!("unexpected karst cliff block: {other:?}"),
            }
        }
        assert!(saw_calcite && saw_drip && saw_stone);

        // 3. Alcove/karst ceiling yields DripstoneBlock / Stone / Tuff.
        let mut saw_ceil_drip = false;
        let mut saw_ceil_stone = false;
        let mut saw_ceil_tuff = false;
        for y in 100..140 {
            let b = karst
                .surface_block_hint(cx, y, cz, &cliff_ctx, true)
                .expect("expected karst ceiling block hint");
            match b {
                Block::DripstoneBlock => saw_ceil_drip = true,
                Block::Stone => saw_ceil_stone = true,
                Block::Tuff => saw_ceil_tuff = true,
                other => panic!("unexpected alcove ceiling block: {other:?}"),
            }
        }
        assert!(saw_ceil_drip && saw_ceil_stone && saw_ceil_tuff);
    }

    #[test]
    fn determinism_across_eval_order() {
        let seed = terrain_seed(42069);
        let karst_a = KarstField::new(seed);
        let karst_b = KarstField::new(seed);

        let queries: Vec<(i32, i32, i32, ColumnContext)> = (0..64)
            .map(|i| {
                let x = (i - 32) * 37;
                let z = (i * 53 - 900) * 3;
                let y = 90 + (i % 35);
                let slope = match i % 4 {
                    0 => 0.05,
                    1 => 0.30,
                    2 => 0.85,
                    _ => 1.45,
                };
                let ctx = ColumnContext {
                    height: 130.0 + (i % 17) as f32,
                    mountain: (i % 5) as f32 * 0.2,
                    coast: 0.0,
                    slope,
                    water_safety: if i % 11 == 0 { 0.0 } else { 1.0 },
                };
                (x, y, z, ctx)
            })
            .collect();

        let to_bits = |s: KarstSample| {
            [
                s.province.to_bits(),
                s.sinkhole_delta_h.to_bits(),
                s.alcove_delta_d.to_bits(),
                s.overhang_delta_d.to_bits(),
            ]
        };

        let fwd: Vec<[u32; 4]> = queries
            .iter()
            .map(|&(x, y, z, ctx)| to_bits(karst_a.sample_3d(x, y, z, &ctx)))
            .collect();

        let mut rev: Vec<[u32; 4]> = queries
            .iter()
            .rev()
            .map(|&(x, y, z, ctx)| to_bits(karst_b.sample_3d(x, y, z, &ctx)))
            .collect();
        rev.reverse();

        assert_eq!(fwd, rev);
    }

    #[test]
    fn prepare_column_matches_density_delta_3d_bit_exact() {
        let karst = KarstField::new(42069);
        for &(x, z, slope, height, ws) in &[
            (120, -340, 1.25f32, 320.0f32, 1.0f32),
            (3012, -3004, 1.65, 980.0, 1.0),
            (-3320, 7780, 0.92, 240.0, 0.75),
            (0, 0, 0.15, 110.0, 1.0),
            (4096, 16, 1.45, 510.0, 0.0),
        ] {
            let ctx = ColumnContext {
                height,
                mountain: 0.7,
                coast: 0.0,
                slope,
                water_safety: ws,
            };
            let prep = karst.prepare_column(x, z, &ctx);
            let y_top = height.floor() as i32;
            for y in (y_top - 48)..=(y_top + 4) {
                let ref_dd = karst.density_delta_3d(x, y, z, &ctx);
                let got_dd = prep.map_or(0.0, |p| p.density_delta_3d(y));
                assert_eq!(
                    got_dd.to_bits(),
                    ref_dd.to_bits(),
                    "prepare_column mismatch at ({x},{y},{z}) slope={slope}"
                );
            }
        }
    }

    #[test]
    fn chunk_karst_plan_matches_scalar_bit_exact() {
        let seed = 42069u64;
        let erosion = KeenisErosion::new(seed);
        let karst = KarstField::new(seed);
        let rbuf = karst.params().sinkhole_river_buffer;

        for &(cx, cz) in &[(3008, -3008), (-3328, 7776), (4096, 16), (0, 0)] {
            let mut interior_hc = [HydroColumn::default(); 256];
            let mut interior_h = [0.0f32; 256];
            erosion.hydro().sample_chunk_16x16(cx, cz, &mut interior_hc);
            for dz in 0..16 {
                for dx in 0..16 {
                    let ci = (dz << 4) | dx;
                    let dh = erosion.delta_h_at_with_hydro(
                        cx + dx as i32,
                        cz + dz as i32,
                        &interior_hc[ci],
                    );
                    interior_h[ci] = interior_hc[ci].base.height + dh;
                }
            }
            let plan = karst.build_chunk_plan(cx, cz, &interior_hc, &interior_h, &erosion);
            for dz in 0..16 {
                for dx in 0..16 {
                    let ci = (dz << 4) | dx;
                    let x = cx + dx as i32;
                    let z = cz + dz as i32;
                    let ref_ctx = column_context_from_erosion(&erosion, x, z, rbuf);
                    let got_ctx = plan.ctx[ci];
                    assert_eq!(got_ctx.height.to_bits(), ref_ctx.height.to_bits());
                    assert_eq!(got_ctx.slope.to_bits(), ref_ctx.slope.to_bits());
                    assert_eq!(got_ctx.water_safety.to_bits(), ref_ctx.water_safety.to_bits());

                    let ref_sink = karst.sinkhole_delta_h(f64::from(x), f64::from(z), &ref_ctx);
                    assert_eq!(plan.sinkhole_dh[ci].to_bits(), ref_sink.to_bits());

                    let y_surf = (ref_ctx.height + ref_sink).floor() as i32;
                    for dy in -32..4 {
                        let y = y_surf + dy;
                        let ref_dd = karst.density_delta_3d(x, y, z, &ref_ctx);
                        let got_dd = plan.density_delta_3d(dx, dz, y);
                        assert_eq!(
                            got_dd.to_bits(),
                            ref_dd.to_bits(),
                            "ChunkKarstPlan mismatch at ({x},{y},{z})"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn water_safety_smooth_across_small_stream_reach() {
        // Wave-2 D1-P0-1: column_context_from_erosion must not snap water_safety 0.0 -> 1.0
        // across channel c.reach on real streams.
        let erosion = KeenisErosion::new(42);
        let hydro = erosion.hydro();
        let buf = KarstParams::default().sinkhole_river_buffer;
        let mut transitions_checked = 0usize;
        let mut max_step = 0.0f32;
        'search: for gx in -16..=16 {
            for gz in -16..=16 {
                let cx = gx * 64;
                let cz = gz * 64;
                let hc = hydro.sample_column(f64::from(cx), f64::from(cz));
                if !hc.has_water() || hc.river_is_lake || hc.river_half_width > 12.0 {
                    continue;
                }
                let mut prev = column_context_from_erosion(&erosion, cx, cz, buf).water_safety;
                assert_eq!(prev, 0.0);
                for dx in 1..=64 {
                    let cur = column_context_from_erosion(&erosion, cx + dx, cz, buf).water_safety;
                    let step = (cur - prev).abs();
                    max_step = max_step.max(step);
                    assert!(
                        step < 0.25,
                        "water_safety cliff jump {prev:.3} -> {cur:.3} at ({}, {cz})",
                        cx + dx
                    );
                    prev = cur;
                }
                transitions_checked += 1;
                if transitions_checked >= 8 {
                    break 'search;
                }
            }
        }
        assert!(
            transitions_checked > 0,
            "expected at least one narrow river transect"
        );
        assert!(max_step < 0.25, "max 1b water_safety step = {max_step:.4}");
    }

    #[test]
    fn trilinear_4x8x4_roof_integrity_across_all_y_mod_8_phases() {
        // Wave-2 D1-P0-2: sweeping cliff height H across ALL `H mod 8` phases (step 0.5) must
        // NEVER collapse/vaporize the cliff roof under 4x8x4 trilinear density interpolation,
        // and must never bleed cavities into sea-level cells (y <= SEA_LEVEL + 4).
        use crate::surface_model::{surface_y, surface_y_with_mod};

        let karst = KarstField::new(terrain_seed(42069));

        // Locate an active alcove column on a steep cliff so we stress real negative density deltas.
        let mut active_col = None;
        'find: for bx in (0..512).step_by(4) {
            for bz in (0..512).step_by(4) {
                let probe_ctx = ColumnContext {
                    height: 140.0,
                    mountain: 0.7,
                    coast: 0.0,
                    slope: 1.5,
                    water_safety: 1.0,
                };
                for y in (112..=128).step_by(8) {
                    if karst.alcove_density_delta(bx, y, bz, &probe_ctx) < -0.25 {
                        active_col = Some((bx, bz));
                        break 'find;
                    }
                }
            }
        }
        let (bx, bz) = active_col.expect("expected an active alcove column");

        let mut carved_cavities = 0usize;
        // Sweep H in [80.0, 200.0] by 0.5 -> covers 16 distinct `H mod 8` phases x 15 cells.
        for step_idx in 0..=240 {
            let h_base = 80.0_f32 + step_idx as f32 * 0.5;
            let base_top = surface_y(
                bx,
                bz,
                |_, _| (f64::from(h_base), 0.7, 0.0),
                |_, _, _| 0.0,
            )
            .expect("base cliff must have a surface");

            let mod_top = surface_y_with_mod(
                bx,
                bz,
                |_, _| (f64::from(h_base), 0.7, 0.0),
                |_, _, _| 0.0,
                |cx, cy, cz| {
                    let ctx = ColumnContext {
                        height: h_base,
                        mountain: 0.7,
                        coast: 0.0,
                        slope: 1.5,
                        water_safety: 1.0,
                    };
                    karst.density_delta_3d(cx, cy, cz, &ctx)
                },
            )
            .expect("karst cliff must have a surface");

            assert!(
                base_top - mod_top <= 0,
                "D1-P0-2 roof collapse at H={h_base} (H%8={:.1}): base_top={base_top}, mod_top={mod_top}",
                h_base % 8.0
            );

            // Also verify cavities stay strictly above SEA_LEVEL + 4 and keep a solid roof.
            let (top_opt, cavities) = column_cavities(
                bx,
                bz,
                SEA_LEVEL as i32,
                (h_base as i32) + 8,
                |_, _| (f64::from(h_base), 0.7, 0.0),
                |_, _, _| 0.0,
                |cx, cy, cz| {
                    let ctx = ColumnContext {
                        height: h_base,
                        mountain: 0.7,
                        coast: 0.0,
                        slope: 1.5,
                        water_safety: 1.0,
                    };
                    karst.density_delta_3d(cx, cy, cz, &ctx)
                },
            );
            let top_y = top_opt.expect("solid top");
            assert_eq!(top_y, mod_top);
            for cav in cavities {
                carved_cavities += 1;
                if let Some(floor_y) = cav.floor_y {
                    assert!(
                        floor_y > SEA_LEVEL as i32 + 4,
                        "karst cavity bled toward sea level at H={h_base}: {cav:?}"
                    );
                }
                assert!(
                    top_y - cav.ceiling_y >= 2,
                    "roof too thin at H={h_base} (H%8={:.1}): top={top_y}, cav={cav:?}",
                    h_base % 8.0
                );
            }
        }
        assert!(
            carved_cavities > 0,
            "expected at least one carved alcove cavity across H=[80,200] sweep"
        );
    }
}
