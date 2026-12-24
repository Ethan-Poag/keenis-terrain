// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ethan Poag.
//! Hydro v2.2 True Priority-Flood Depression Lakes & Alluvial Oxbows.
//!
//! - [`LakeMaskPatch`]: Exact flooded depression contour (`f18_h < spill_z`) extracted from
//!   Barnes Priority-Flood (L1 `4 m` for standard lakes `<= 200 m`, L0 `64 m` refined onto
//!   `4 m` for mega-lakes `> 200 m`), with exact spill-point saddle `(spill_x, spill_z_coord)`.
//!   High-altitude basins (`spill_z > sea_level + 80.0`) are flagged `is_glacial_tarn = true`
//!   so alpine cirque depressions automatically receive glacial-tarn turquoise/gravel surface rules.
//! - `LakeKind::Oxbow`: Floodplain meander-cutoff crescentic oxbow lakes with deep outer
//!   cut-banks, shallow inner point-bars, tapered clay-plug horns, and continuous aging.
//!
//! Hard invariants:
//! - Exact flat lake surface: `water_y == spill_z` (`max_lake_spread == 0.00000 m`).
//! - Natural terrain-following 1 m shorelines (`f18_h < spill_z - 0.05` inside connected basin
//!   mask) with zero vertical quarry walls, zero concentric bathtub rings, and zero perched lakes.
//! - Subtle interior littoral smoothing (`<= 1.0 m` deepening strictly where `f18_h < spill_z - 0.5`).
//! - Zero modification outside the wet basin footprint (`alpha == 0.0`, `bed_y == f18_h`).

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::cast_lossless
)]

use std::f64::consts::{PI, TAU};

use crate::hash::{mix64, unit};

/// Minimum vertical recess (blocks) between the lowest surrounding dry rim and oxbow water surface.
pub const LAKE_RIM_CLEARANCE: f32 = 0.30;

/// Shoreline wetness threshold below `spill_z` for exact 1 m Priority-Flood lake evaluation.
pub const LAKE_MASK_WET_EPS: f32 = 0.05;

/// Minimum water depth enforced on wet `LakeMaskPatch` columns so every wet shoreline column
/// clears `safety::WET_EPS` (`0.15 m`) cleanly without leaving dry shoreline artifacts.
const LAKE_MASK_MIN_WET_DEPTH: f32 = 0.20;

/// Maximum subtle interior littoral deepening (blocks), applied strictly where `f18_h < spill_z - 0.5`.
pub const LAKE_LITTORAL_MAX_DEEPEN: f32 = 1.0;

/// Maximum gentle funnel deepening (blocks) approaching the spill-point saddle so lakes taper
/// organically into outgoing streams without an abrupt shallow-to-trench Q-tip step.
pub const LAKE_OUTLET_FUNNEL_MAX_DEEPEN: f32 = 0.95;

/// Maximum amplitude (blocks) of multi-octave world-space 2D bathymetry noise added to interior
/// lakebed depths so underwater integer-Y contours never form artificial concentric bullseye rings.
/// Smoothly fades to `0.0` at the exact shoreline (`nat_depth -> LAKE_MASK_WET_EPS`).
pub const LAKE_BED_NOISE_AMP: f32 = 1.10;

/// Smooth deterministic 2D value noise in `[0.0, 1.0]` for organic lake outlet mouth flaring and
/// lakebed bathymetry perturbation.
#[inline]
fn lake_noise_2d(x: f64, z: f64, id: u64, salt: u64) -> f64 {
    let ix = x.floor() as i32;
    let iz = z.floor() as i32;
    let fx = x - f64::from(ix);
    let fz = z - f64::from(iz);
    let ux = fx * fx * (3.0 - 2.0 * fx);
    let uz = fz * fz * (3.0 - 2.0 * fz);
    let n00 = cell_rand(ix, iz, id, salt);
    let n10 = cell_rand(ix + 1, iz, id, salt);
    let n01 = cell_rand(ix, iz + 1, id, salt);
    let n11 = cell_rand(ix + 1, iz + 1, id, salt);
    let nx0 = n00 + (n10 - n00) * ux;
    let nx1 = n01 + (n11 - n01) * ux;
    nx0 + (nx1 - nx0) * uz
}

/// Multi-octave world-space 2D lakebed bathymetry perturbation in `[-LAKE_BED_NOISE_AMP, +LAKE_BED_NOISE_AMP]`
/// (meters), breaking up quantized integer-Y concentric rings underwater while keeping shorelines exact.
#[inline]
fn lakebed_bathymetry_noise(wx: f64, wz: f64, id: u64) -> f32 {
    let n0 = lake_noise_2d(wx * 0.065, wz * 0.065, id, 937);
    let n1 = lake_noise_2d(wx * 0.145 + 17.3, wz * 0.145 - 29.1, id, 953);
    let n2 = lake_noise_2d(wx * 0.28 - 41.7, wz * 0.28 + 13.9, id, 971);
    let combined = n0 * 0.55 + n1 * 0.30 + n2 * 0.15;
    // Value noise weighted sum clusters near 0.5; stretch so shoals/deeps regularly span ±0.8..1.1m
    (((combined - 0.5) * 2.9) as f32).clamp(-LAKE_BED_NOISE_AMP, LAKE_BED_NOISE_AMP)
}

/// Computes the organic lake-to-stream outlet mouth flare factor in `[0.0, 1.0]` near
/// `(patch.spill_x, patch.spill_z_coord)`. Returns `0.0` outside the flare radius.
#[inline]
fn outlet_mouth_flare(patch: &LakeMaskPatch, wx: f64, wz: f64) -> f32 {
    if !patch.spill_x.is_finite() || !patch.spill_z_coord.is_finite() {
        return 0.0;
    }
    let flare_r = (f64::from(patch.area_m2).max(1.0).sqrt() * 0.22).clamp(11.0, 22.0);
    let max_r = flare_r * 1.20;
    let dx = wx - patch.spill_x;
    let dz = wz - patch.spill_z_coord;
    let d2 = dx * dx + dz * dz;
    if d2 >= max_r * max_r {
        return 0.0;
    }
    let d = d2.sqrt();
    // Perturb effective radius with gentle multi-octave noise lobes so the flared outlet bay
    // transitions organically into the outgoing stream without a sharp Q-tip pinch.
    let n0 = lake_noise_2d(wx * 0.075, wz * 0.075, patch.id, 911);
    let n1 = lake_noise_2d(wx * 0.165 + 23.1, wz * 0.165 - 17.7, patch.id, 919);
    let n = n0 * 0.65 + n1 * 0.35;
    let eff_r = flare_r * (0.80 + 0.40 * n);
    if d >= eff_r {
        return 0.0;
    }
    smoothstep(eff_r, 0.0, d) as f32
}

pub use crate::hydro_v21::{LakeBasinSpec, LakeKind, LakeSample};

/// Compact `4 m` Priority-Flood depression lake mask patch indexed by `BvhPrimitive::LakeMask`.
///
/// Stores the exact flooded depression footprint (`f18_h < spill_z`) extracted during Barnes
/// Priority-Flood together with the exact spill-point saddle `(spill_x, spill_z_coord)` where
/// the outgoing river begins.
#[derive(Clone, Debug)]
pub struct LakeMaskPatch {
    /// Deterministic world-coordinate lake identifier.
    pub id: u64,
    /// Exact flat Priority-Flood spill-point elevation (`water_y`).
    pub spill_z: f32,
    /// Lowest natural F18 elevation inside the flooded depression.
    pub min_elev: f32,
    /// World X coordinate of the exact spill-point saddle (outlet node).
    pub spill_x: f64,
    /// World Z coordinate of the exact spill-point saddle (outlet node).
    pub spill_z_coord: f64,
    /// Flooded depression area in square meters (`wet_cells * stride^2`).
    pub area_m2: f32,
    /// High-altitude alpine cirque lake (`spill_z > sea_level + 80.0`) receiving glacial-tarn
    /// turquoise/gravel surface rules automatically.
    pub is_glacial_tarn: bool,
    /// Global grid X index of local column `0` (`wx = (gx0 + c) * stride_m`).
    pub gx0: i64,
    /// Global grid Z index of local row `0` (`wz = (gz0 + r) * stride_m`).
    pub gz0: i64,
    /// Patch width in `stride_m` grid cells.
    pub width: u16,
    /// Patch height in `stride_m` grid cells.
    pub height: u16,
    /// Grid spacing in world blocks (typically `4.0 m`).
    pub stride_m: f32,
    /// Row-major (`r * width + c`) flat `spill_z` for flooded basin cells, `f32::NAN` when dry.
    pub mask_spill_z: Vec<f32>,
}

impl LakeMaskPatch {
    /// Returns the world-space `(min_x, min_z, max_x, max_z)` bounding box of this patch.
    #[inline]
    #[must_use]
    pub fn world_bounds(&self) -> (f64, f64, f64, f64) {
        let s = f64::from(self.stride_m);
        let min_x = (self.gx0 as f64) * s;
        let min_z = (self.gz0 as f64) * s;
        let max_x = ((self.gx0 + i64::from(self.width.saturating_sub(1))) as f64) * s;
        let max_z = ((self.gz0 + i64::from(self.height.saturating_sub(1))) as f64) * s;
        (min_x, min_z, max_x, max_z)
    }

    /// Returns `true` if the `4 m` grid quad containing `(wx, wz)` touches at least one flooded
    /// cell of this Priority-Flood basin.
    ///
    /// By the D8 Priority-Flood rim barrier theorem, every non-flooded corner of a `2×2` quad
    /// containing a flooded cell has `elev >= spill_z` (never a downhill outside cell), so
    /// combining this quad test with `f18_h < spill_z - 0.05` yields exact 1 m terrain-following
    /// shorelines with zero 4 m blockiness and zero leaks across rims.
    #[inline]
    #[must_use]
    pub fn contains_in_quad(&self, wx: f64, wz: f64) -> bool {
        let w = usize::from(self.width);
        let h = usize::from(self.height);
        if w == 0 || h == 0 {
            return false;
        }
        let s = f64::from(self.stride_m);
        let fx = wx / s - self.gx0 as f64;
        let fz = wz / s - self.gz0 as f64;
        if fx < -1.0 || fz < -1.0 || fx > w as f64 || fz > h as f64 {
            return false;
        }
        let c0 = fx.floor() as isize;
        let r0 = fz.floor() as isize;
        for dr in 0..=1isize {
            let rr = r0 + dr;
            if rr < 0 || rr >= h as isize {
                continue;
            }
            let row = (rr as usize) * w;
            for dc in 0..=1isize {
                let cc = c0 + dc;
                if cc < 0 || cc >= w as isize {
                    continue;
                }
                if self.mask_spill_z[row + (cc as usize)].is_finite() {
                    return true;
                }
            }
        }
        false
    }

    /// Returns `true` if `(wx, wz)` lies within `margin_m` of any flooded cell in this patch.
    #[must_use]
    pub fn is_near_wet(&self, wx: f64, wz: f64, margin_m: f64) -> bool {
        let (min_x, min_z, max_x, max_z) = self.world_bounds();
        if wx < min_x - margin_m
            || wx > max_x + margin_m
            || wz < min_z - margin_m
            || wz > max_z + margin_m
        {
            return false;
        }
        let w = usize::from(self.width);
        let h = usize::from(self.height);
        let s = f64::from(self.stride_m);
        let rad = (margin_m / s).ceil() as isize;
        let cx = (wx / s).round() as i64 - self.gx0;
        let cz = (wz / s).round() as i64 - self.gz0;
        let r_lo = (cz - rad as i64).max(0) as usize;
        let r_hi = (cz + rad as i64).min((h - 1) as i64) as usize;
        let c_lo = (cx - rad as i64).max(0) as usize;
        let c_hi = (cx + rad as i64).min((w - 1) as i64) as usize;
        let m2 = margin_m * margin_m;
        for r in r_lo..=r_hi {
            let row = r * w;
            let cz_w = (self.gz0 + r as i64) as f64 * s;
            let dz = wz - cz_w;
            for c in c_lo..=c_hi {
                if self.mask_spill_z[row + c].is_finite() {
                    let cx_w = (self.gx0 + c as i64) as f64 * s;
                    let dx = wx - cx_w;
                    if dx * dx + dz * dz <= m2 {
                        return true;
                    }
                }
            }
        }
        false
    }
}

#[inline]
fn smoothstep(edge0: f64, edge1: f64, x: f64) -> f64 {
    let denom = edge1 - edge0;
    if denom.abs() < 1e-12 {
        return if x >= edge1 { 1.0 } else { 0.0 };
    }
    let t = ((x - edge0) / denom).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn smoothstep_f32(edge0: f32, edge1: f32, x: f32) -> f32 {
    let denom = edge1 - edge0;
    if denom.abs() < 1e-6 {
        return if x >= edge1 { 1.0 } else { 0.0 };
    }
    let t = ((x - edge0) / denom).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn cell_rand(ix: i32, iz: i32, seed: u64, salt: u64) -> f64 {
    let xz = u64::from(ix as u32) | (u64::from(iz as u32) << 32);
    let s = mix64(seed ^ salt.wrapping_mul(0x9e37_79b9_7f4a_7c15));
    f64::from(unit(mix64(s ^ mix64(xz))))
}

#[inline]
fn spec_rand(spec: &LakeBasinSpec, salt: u64) -> f64 {
    let h = mix64(
        spec.seed
            ^ spec.id.wrapping_mul(0x517c_c1b7_2722_0a95)
            ^ salt.wrapping_mul(0x9e37_79b9_7f4a_7c15),
    );
    f64::from(unit(h))
}

/// Evaluates a single `1 m` world column `(wx, wz)` against an exact Priority-Flood
/// [`LakeMaskPatch`].
///
/// Guarantees:
/// - Wet iff `(wx, wz)` lies inside the connected basin mask AND `f18_h < spill_z - 0.05`.
/// - Exact flat water surface: `water_y == patch.spill_z` (`max_lake_spread == 0.00000 m`).
/// - Natural terrain-following shoreline: zero modification on dry shores (`bed_y == f18_h`),
///   zero vertical quarry walls, zero concentric stepped bathtub rings.
/// - Subtle interior littoral smoothing: `<= 1.0 m` deepening strictly where `f18_h < spill_z - 0.5`
///   to prevent shallow 1-block mud flats while keeping shorelines 100% natural.
#[must_use]
pub fn eval_lake_mask_column(
    patch: &LakeMaskPatch,
    wx: f64,
    wz: f64,
    f18_h: f32,
) -> LakeSample {
    let dry = LakeSample {
        bed_y: f18_h,
        water_y: f18_h,
        is_wet: false,
        alpha: 0.0,
    };

    let spill_z = patch.spill_z;
    if !spill_z.is_finite() || f18_h >= spill_z - LAKE_MASK_WET_EPS {
        return dry;
    }
    if !patch.contains_in_quad(wx, wz) {
        return dry;
    }

    let nat_depth = spill_z - f18_h; // strictly > 0.05
    // Subtle interior littoral deepening (<= 1.0 m strictly where f18_h < spill_z - 0.5)
    let interior_deepen = if nat_depth > 0.5 {
        smoothstep_f32(0.5, 2.5, nat_depth) * LAKE_LITTORAL_MAX_DEEPEN
    } else {
        0.0
    };
    // Organic noise-perturbed funnel deepening approaching the spill-point saddle so the lake
    // transitions smoothly into the outgoing stream rather than pinching into a Q-tip step.
    let mouth_t = outlet_mouth_flare(patch, wx, wz);
    let mouth_deepen = mouth_t * smoothstep_f32(0.05, 0.35, nat_depth) * LAKE_OUTLET_FUNNEL_MAX_DEEPEN;
    let total_deepen = (interior_deepen + mouth_deepen).min(LAKE_LITTORAL_MAX_DEEPEN + 0.15);
    // Multi-octave world-space bathymetry perturbation (±0.8..1.1 m), fading smoothly to 0 at
    // the exact shoreline (`nat_depth -> LAKE_MASK_WET_EPS`) so underwater integer-Y contours
    // look organically irregular instead of concentric bullseye rings.
    let bed_fade = smoothstep_f32(LAKE_MASK_WET_EPS, 1.8, nat_depth);
    let bed_pert = lakebed_bathymetry_noise(wx, wz, patch.id) * bed_fade;
    let bed_y = (f18_h - total_deepen + bed_pert)
        .min(f18_h)
        .min(spill_z - LAKE_MASK_MIN_WET_DEPTH);
    let alpha = ((nat_depth + mouth_deepen * 0.5) / 2.0).clamp(1e-4, 1.0);

    LakeSample {
        bed_y,
        water_y: spill_z,
        is_wet: true,
        alpha,
    }
}

/// Evaluate a single world column `(wx, wz)` against a `LakeBasinSpec`.
///
/// Only [`LakeKind::Oxbow`] (meander-cutoff crescentic oxbow lakes along wide alluvial
/// floodplains) is evaluated analytically. Priority-Flood depression lakes and alpine cirque
/// tarns are evaluated exclusively via [`eval_lake_mask_column`] (`BvhPrimitive::LakeMask`).
#[must_use]
pub fn eval_lake_column(
    spec: &LakeBasinSpec,
    wx: f64,
    wz: f64,
    f18_h: f32,
    min_rim_y: f32,
) -> LakeSample {
    let dry = LakeSample {
        bed_y: f18_h,
        water_y: f18_h,
        is_wet: false,
        alpha: 0.0,
    };

    if spec.kind != LakeKind::Oxbow {
        return dry;
    }

    let rx = spec.radius_x.max(1.0);
    let rz = spec.radius_z.max(1.0);
    let dx = wx - spec.cx;
    let dz = wz - spec.cz;

    // Flat water surface locked strictly below the lowest surrounding dry rim.
    let water_y = spec.spill_y.min(min_rim_y - LAKE_RIM_CLEARANCE);
    let max_depth = spec.max_depth.max(0.8);

    // Crescentic horseshoe arc: radius_x = bend radius R, radius_z = channel half-width.
    let r_center = rx;
    let half_w = if rz < rx * 0.6 {
        rz
    } else {
        (rx * 0.25).max(4.0)
    };
    // Generous radial bound (never clips on an axis-aligned box).
    let bound = r_center * 1.50 + half_w * 2.0 + 8.0;
    if dx * dx + dz * dz > bound * bound {
        return dry;
    }

    let ang = spec_rand(spec, 804) * TAU;
    let age = spec_rand(spec, 807) * 0.85; // 0 = young open oxbow, 0.85 = aging marsh
    let (ca, sa) = (ang.cos(), ang.sin());
    let u = dx * ca + dz * sa;
    let v = -dx * sa + dz * ca;

    let ue = u / 1.15;
    let rad = (ue * ue + v * v).sqrt();
    let theta = v.atan2(ue);
    let arc_half = 0.62 * PI;

    // Clamped-arc capsule SDF gives smoothly rounded elliptical tips at both crescent ends
    // (never razor-sharp needle horns or abrupt angular cutoffs).
    let theta_clamped = theta.clamp(-arc_half, arc_half);
    let arc_px = r_center * theta_clamped.cos();
    let arc_pz = r_center * theta_clamped.sin();
    let dist_arc = (ue - arc_px).hypot(v - arc_pz);

    // Smoothly taper width toward the rounded elliptical ends (min 48% of half_w at cap).
    let end_frac = (theta_clamped.abs() / arc_half).clamp(0.0, 1.0);
    let tip_taper = smoothstep(1.0, 0.22, end_frac);
    let local_hw = half_w * (0.48 + 0.52 * tip_taper);
    if dist_arc >= local_hw {
        return dry;
    }

    // Asymmetric cross-section: asym = 0 at inner point-bar, 1 at outer cut-bank.
    let dr_signed = (rad - r_center).clamp(-local_hw, local_hw);
    let asym = ((dr_signed + local_hw) / (2.0 * local_hw).max(1.0)).clamp(0.0, 1.0);
    let cross_t = (1.0 - (dist_arc / local_hw).powi(2)).max(0.0);
    let cut_profile = (PI * asym).sin().max(0.0).powf(0.75) * (0.65 + 0.55 * asym);
    let cap_depth_t = 0.35 + 0.65 * tip_taper;
    let aged_max_depth = f64::from(max_depth) * (1.0 - 0.45 * age);
    let depth = (aged_max_depth * cut_profile * cross_t.sqrt() * cap_depth_t).max(0.45) as f32;

    let bed_y = f18_h.min(water_y - depth);
    let alpha = (cross_t * (0.45 + 0.55 * tip_taper)).clamp(1e-4, 1.0) as f32;
    LakeSample {
        bed_y,
        water_y,
        is_wet: bed_y < water_y - 0.05,
        alpha,
    }
}

/// Deprecated Phase-1 stub retained solely for untouched legacy `tier0_voronoi.rs` compilation.
///
/// The `280 m` grid-stamped glacial tarn detector is deleted in Phase 2: alpine cirque
/// depressions fill naturally via Barnes Priority-Flood and automatically receive glacial-tarn
/// surface rules when `spill_z > sea_level + 80.0`.
#[doc(hidden)]
#[must_use]
pub fn detect_glacial_tarns_in_region<F>(
    _x_min: f64,
    _x_max: f64,
    _z_min: f64,
    _z_max: f64,
    _sea_level: f32,
    _seed: u64,
    _sample_terrain: F,
) -> Vec<LakeBasinSpec>
where
    F: Fn(f64, f64) -> (f32, f32, f32),
{
    Vec::new()
}

/// Deterministically detect floodplain meander-cutoff oxbow lakes flanking a river reach.
///
/// `sample_floodplain(wx, wz)` returns `(f18_elev, hand, slope)`.
/// Candidates lie on low-gradient alluvial floodplains (`HAND < 4.5`, `slope < 0.045`).
#[must_use]
pub fn detect_oxbows_along_reach<F>(
    x0: f64,
    z0: f64,
    x1: f64,
    z1: f64,
    sea_level: f32,
    seed: u64,
    sample_floodplain: F,
) -> Vec<LakeBasinSpec>
where
    F: Fn(f64, f64) -> (f32, f32, f32),
{
    let dx = x1 - x0;
    let dz = z1 - z0;
    let len = dx.hypot(dz);
    if len < 40.0 {
        return Vec::new();
    }
    let ux = dx / len;
    let uz = dz / len;
    let tx = -uz;
    let tz = ux;

    let step_m = 180.0;
    let n_steps = ((len / step_m).floor() as usize).max(1);
    let mut out = Vec::new();

    for i in 0..n_steps {
        let frac = (i as f64 + 0.5) / (n_steps as f64);
        let mx = x0 + dx * frac;
        let mz = z0 + dz * frac;

        let ix = (mx / 220.0).floor() as i32;
        let iz = (mz / 220.0).floor() as i32;
        let p = cell_rand(ix, iz, seed, 801);
        if p > 0.72 {
            continue;
        }

        let side = if cell_rand(ix, iz, seed, 802) < 0.5 {
            -1.0
        } else {
            1.0
        };
        let lateral = 28.0 + 36.0 * cell_rand(ix, iz, seed, 803);
        let cx = mx + tx * side * lateral;
        let cz = mz + tz * side * lateral;

        let (elev, hand, slope) = sample_floodplain(cx, cz);
        if hand > 4.5 || slope > 0.045 || elev < sea_level + 1.2 || elev > sea_level + 30.0 {
            continue;
        }

        let bend_r = 32.0 + 20.0 * cell_rand(ix, iz, seed, 805);
        let half_w = 8.0 + 4.0 * cell_rand(ix, iz, seed, 806);
        let age = cell_rand(ix, iz, seed, 807);

        let mut min_rim = elev;
        for k in 0..16 {
            let theta = (f64::from(k) / 16.0) * TAU;
            let rx = cx + theta.cos() * (bend_r + half_w * 1.2);
            let rz = cz + theta.sin() * (bend_r + half_w * 1.2);
            let (re, _, _) = sample_floodplain(rx, rz);
            min_rim = min_rim.min(re);
        }
        let spill_y = (min_rim - LAKE_RIM_CLEARANCE).max(sea_level + 0.15);
        if spill_y > min_rim - LAKE_RIM_CLEARANCE + 1e-4 {
            continue;
        }

        let id = mix64(
            seed ^ (u64::from(ix as u32) | (u64::from(iz as u32) << 32)) ^ 0x4f58_424f_5700_0001,
        );
        out.push(LakeBasinSpec {
            id,
            cx,
            cz,
            radius_x: bend_r,
            radius_z: half_w,
            spill_y,
            max_depth: (3.4 - 1.8 * age) as f32,
            kind: LakeKind::Oxbow,
            seed,
        });
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_oxbow() -> LakeBasinSpec {
        LakeBasinSpec {
            id: 42,
            cx: 100.0,
            cz: 200.0,
            radius_x: 40.0,
            radius_z: 10.0,
            spill_y: 120.0,
            max_depth: 3.4,
            kind: LakeKind::Oxbow,
            seed: 1337,
        }
    }

    #[test]
    fn lake_mask_follows_exact_terrain_shoreline_flat_and_zero_quarry_walls() {
        // Synthetic non-elliptical L-shaped cove depression with an island in the middle!
        // Terrain is naturally below spill_z = 90.0 inside the two arms, rises above 90.0 on the
        // rim AND on the central island.
        let spill_z = 90.0f32;
        let terrain = |wx: f64, wz: f64| -> f32 {
            // Arm A centered at (100, 100) [60..140 x 80..120], Arm B centered at (120, 130) [100..140 x 100..160]
            let d_a = ((wx - 100.0) / 36.0).hypot((wz - 100.0) / 18.0);
            let d_b = ((wx - 122.0) / 18.0).hypot((wz - 132.0) / 30.0);
            let d_basin = d_a.min(d_b);
            // Small island bump at (92, 100)
            let d_isl = (wx - 92.0).hypot(wz - 100.0);
            let island = 5.5 * (-d_isl * d_isl / 36.0).exp();
            let base = f64::from(spill_z) - 4.0 * (1.0 - d_basin) + island;
            base as f32
        };

        // Build exact 4 m LakeMaskPatch from the terrain field
        let gx0 = 12i64; // x = 48
        let gz0 = 15i64; // z = 60
        let w = 32usize;
        let h = 32usize;
        let mut mask = vec![f32::NAN; w * h];
        let mut wet_cells = 0usize;
        let mut min_elev = f32::INFINITY;
        for r in 0..h {
            let wz = (gz0 + r as i64) as f64 * 4.0;
            for c in 0..w {
                let wx = (gx0 + c as i64) as f64 * 4.0;
                let e = terrain(wx, wz);
                if e < spill_z {
                    mask[r * w + c] = spill_z;
                    wet_cells += 1;
                    min_elev = min_elev.min(e);
                }
            }
        }
        let patch = LakeMaskPatch {
            id: 777,
            spill_z,
            min_elev,
            spill_x: 122.0,
            spill_z_coord: 162.0,
            area_m2: (wet_cells as f32) * 16.0,
            is_glacial_tarn: false,
            gx0,
            gz0,
            width: w as u16,
            height: h as u16,
            stride_m: 4.0,
            mask_spill_z: mask,
        };

        let mut min_wy = f32::INFINITY;
        let mut max_wy = f32::NEG_INFINITY;
        let mut wet_1m = 0usize;
        let mut island_dry = 0usize;

        for iz in 60..=180 {
            for ix in 48..=172 {
                let wx = f64::from(ix);
                let wz = f64::from(iz);
                let h_f18 = terrain(wx, wz);
                let s = eval_lake_mask_column(&patch, wx, wz, h_f18);
                if s.is_wet {
                    wet_1m += 1;
                    min_wy = min_wy.min(s.water_y);
                    max_wy = max_wy.max(s.water_y);
                    assert_eq!(s.water_y, spill_z);
                    assert!(h_f18 < spill_z - LAKE_MASK_WET_EPS);
                    assert!(s.bed_y <= spill_z - LAKE_MASK_MIN_WET_DEPTH + 1e-5);
                    // Littoral + outlet funnel + bathymetry noise never exceeds bounded deepening
                    assert!(
                        h_f18 - s.bed_y <= LAKE_LITTORAL_MAX_DEEPEN + LAKE_BED_NOISE_AMP + 0.16,
                        "excessive deepening at ({ix},{iz}): f18={h_f18} bed={}",
                        s.bed_y
                    );
                } else {
                    // Dry shore & island remain 100% unmodified (zero quarry walls / bathtub rings!)
                    assert_eq!(s.bed_y.to_bits(), h_f18.to_bits());
                    assert_eq!(s.alpha, 0.0);
                    if (wx - 92.0).hypot(wz - 100.0) < 4.0 && h_f18 > spill_z {
                        island_dry += 1;
                    }
                }
            }
        }

        assert!(wet_1m > 500, "expected substantial flooded lake area, got {wet_1m}");
        assert!(island_dry >= 5, "expected dry emergent island inside lake, got {island_dry}");
        assert_eq!(max_wy - min_wy, 0.0, "lake surface must be bit-exact flat");
    }

    #[test]
    fn oxbow_flat_surface_zero_perched_and_asymmetric_cutbank() {
        let spec = test_oxbow();
        let min_rim_y = 72.0_f32;
        let mut min_wy = f32::INFINITY;
        let mut max_wy = f32::NEG_INFINITY;
        let mut wet_count = 0usize;

        for dz in -80..=80 {
            for dx in -80..=80 {
                let wx = spec.cx + f64::from(dx);
                let wz = spec.cz + f64::from(dz);
                let f18_h = min_rim_y + 1.0;
                let s = eval_lake_column(&spec, wx, wz, f18_h, min_rim_y);
                if s.is_wet {
                    wet_count += 1;
                    min_wy = min_wy.min(s.water_y);
                    max_wy = max_wy.max(s.water_y);
                    assert!(s.water_y <= min_rim_y - LAKE_RIM_CLEARANCE + 1e-5);
                    assert!(s.bed_y < s.water_y);
                } else {
                    assert_eq!(s.bed_y, f18_h);
                    assert_eq!(s.alpha, 0.0);
                }
            }
        }
        assert!(wet_count > 100);
        assert_eq!(max_wy - min_wy, 0.0);

        // Asymmetric cut-bank vs point-bar check
        let ang = spec_rand(&spec, 804) * TAU;
        let (ca, sa) = (ang.cos(), ang.sin());
        let r_inner = spec.radius_x - spec.radius_z * 0.5;
        let r_outer = spec.radius_x + spec.radius_z * 0.5;
        let s_in = eval_lake_column(
            &spec,
            spec.cx + r_inner * 1.15 * ca,
            spec.cz + r_inner * 1.15 * sa,
            min_rim_y + 0.5,
            min_rim_y,
        );
        let s_out = eval_lake_column(
            &spec,
            spec.cx + r_outer * 1.15 * ca,
            spec.cz + r_outer * 1.15 * sa,
            min_rim_y + 0.5,
            min_rim_y,
        );
        assert!(s_in.is_wet && s_out.is_wet);
        let depth_in = s_in.water_y - s_in.bed_y;
        let depth_out = s_out.water_y - s_out.bed_y;
        assert!(
            depth_out > depth_in + 0.25,
            "outer cut-bank ({depth_out:.2}) should be deeper than inner point-bar ({depth_in:.2})"
        );
    }

    #[test]
    fn analytical_spilltree_and_tarn_are_deleted_while_oxbow_detector_works() {
        let tarns = detect_glacial_tarns_in_region(0.0, 1200.0, 0.0, 1200.0, 62.0, 42069, |_, _| {
            (155.0, 0.08, 0.75)
        });
        assert!(tarns.is_empty(), "grid-stamped glacial tarns must be deleted");

        let legacy_spill = LakeBasinSpec {
            kind: LakeKind::SpillTree,
            ..test_oxbow()
        };
        let s = eval_lake_column(&legacy_spill, 100.0, 200.0, 100.0, 120.0);
        assert!(!s.is_wet && s.alpha == 0.0 && s.bed_y == 100.0);

        let oxbows = detect_oxbows_along_reach(0.0, 0.0, 1200.0, 400.0, 62.0, 42069, |_, _| {
            (68.0, 2.0, 0.015)
        });
        assert!(!oxbows.is_empty(), "expected oxbows along flat floodplain reach");
        for o in &oxbows {
            assert_eq!(o.kind, LakeKind::Oxbow);
            assert!(o.spill_y <= 68.0 - LAKE_RIM_CLEARANCE + 1e-4);
        }
    }

    #[test]
    fn lake_mask_outlet_flares_organically_at_spill_saddle() {
        let spill_z = 120.0f32;
        let gx0 = 0i64;
        let gz0 = 0i64;
        let w = 24usize;
        let h = 24usize;
        let mut mask = vec![f32::NAN; w * h];
        let mut wet_cells = 0usize;
        // Circular basin centered at (48, 48), radius 24, with spill saddle at (48, 72)
        for r in 0..h {
            let wz = r as f64 * 4.0;
            for c in 0..w {
                let wx = c as f64 * 4.0;
                if (wx - 48.0).hypot(wz - 48.0) <= 24.0 {
                    mask[r * w + c] = spill_z;
                    wet_cells += 1;
                }
            }
        }
        let patch = LakeMaskPatch {
            id: 12345,
            spill_z,
            min_elev: spill_z - 5.0,
            spill_x: 48.0,
            spill_z_coord: 72.0,
            area_m2: (wet_cells as f32) * 16.0,
            is_glacial_tarn: false,
            gx0,
            gz0,
            width: w as u16,
            height: h as u16,
            stride_m: 4.0,
            mask_spill_z: mask,
        };
        // Near the saddle (48, 70) where natural terrain sits shallowly below spill_z (-0.35m),
        // the organic outlet funnel smoothly deepens the approach while keeping water_y bit-exact.
        let s_mouth = eval_lake_mask_column(&patch, 48.0, 70.0, spill_z - 0.35);
        let s_far = eval_lake_mask_column(&patch, 48.0, 26.0, spill_z - 0.35);
        assert!(s_mouth.is_wet && s_far.is_wet);
        assert_eq!(s_mouth.water_y, spill_z);
        assert_eq!(s_far.water_y, spill_z);
        assert!(
            s_mouth.bed_y < s_far.bed_y - 0.15,
            "outlet funnel ({:.2}) should smoothly deepen relative to non-outlet shore ({:.2})",
            s_mouth.bed_y,
            s_far.bed_y
        );

        // Above spill_z, shorelines remain strictly dry everywhere (zero leaks / zero quarry walls).
        let s_dry = eval_lake_mask_column(&patch, 48.0, 72.0, spill_z + 0.25);
        assert!(!s_dry.is_wet);
        assert_eq!(s_dry.bed_y, spill_z + 0.25);
    }

    #[test]
    fn lake_mask_bathymetry_breaks_concentric_integer_rings_with_exact_shoreline() {
        let spill_z = 200.0f32;
        let w = 24usize;
        let h = 24usize;
        let mut mask = vec![f32::NAN; w * h];
        let mut wet_cells = 0usize;
        for r in 0..h {
            let wz = r as f64 * 4.0;
            for c in 0..w {
                let wx = c as f64 * 4.0;
                if (wx - 48.0).hypot(wz - 48.0) <= 32.0 {
                    mask[r * w + c] = spill_z;
                    wet_cells += 1;
                }
            }
        }
        let patch = LakeMaskPatch {
            id: 99887,
            spill_z,
            min_elev: spill_z - 5.0,
            spill_x: 48.0,
            spill_z_coord: 80.0,
            area_m2: (wet_cells as f32) * 16.0,
            is_glacial_tarn: false,
            gx0: 0,
            gz0: 0,
            width: w as u16,
            height: h as u16,
            stride_m: 4.0,
            mask_spill_z: mask,
        };

        // Sample a constant-radius ring (r = 16 m, constant f18_h = spill_z - 2.2) around the center:
        // without bathymetry perturbation every point would quantize to the same integer Y;
        // with multi-octave perturbation it spans multiple integer Y beds organically.
        let mut min_iy = i32::MAX;
        let mut max_iy = i32::MIN;
        for k in 0..36 {
            let a = (f64::from(k) / 36.0) * TAU;
            let wx = 48.0 + 16.0 * a.cos();
            let wz = 48.0 + 16.0 * a.sin();
            let s = eval_lake_mask_column(&patch, wx, wz, spill_z - 2.2);
            assert!(s.is_wet);
            assert_eq!(s.water_y, spill_z);
            let iy = s.bed_y.floor() as i32;
            min_iy = min_iy.min(iy);
            max_iy = max_iy.max(iy);
        }
        assert!(
            max_iy - min_iy >= 1,
            "constant-radius lakebed ring should vary across integer Y contours, got [{min_iy}, {max_iy}]"
        );

        // Right at the dry shoreline boundary, bed_y is completely untouched.
        let s_shore = eval_lake_mask_column(&patch, 48.0 + 32.0, 48.0, spill_z);
        assert!(!s_shore.is_wet);
        assert_eq!(s_shore.bed_y, spill_z);
    }
}
