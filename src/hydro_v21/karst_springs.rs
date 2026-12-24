// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ethan Poag.
//! Hydro v2.1 Universal Non-River Specialist Suite — Karst, Springs & Wetlands (`K1 + K2 + K3`).
//!
//! Ported from `water-r4/sweeps/lakes-falls-karst/proto3_karst_wetlands.py`:
//! - **Cenotes (`K3`)**: Circular/irregular collapsed-doline limestone shafts with crystal-clear
//!   phreatic water recessed `4–10` blocks below the surrounding `rim_y` (0 perched water,
//!   0 floating walls).
//! - **Wetlands & Aquifer Springs (`K1`)**: HAND/TWI floodplain backswamps/marshes (`HAND < 3.5 m`,
//!   low slope) and Dupuit/phreatic aquifer outcrop springs on valley footslopes.
//! - **Karst Cave Rivers (`K2`)**: 3D boatable subterranean limestone conduits (`width >= 4`
//!   blocks, `headroom >= 3` blocks, `water depth >= 2` blocks) strictly below ground with
//!   verified solid limestone roof `>= 4` blocks.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::cast_lossless
)]

use std::f64::consts::TAU;

use crate::hash::{mix64, unit, value2};

/// Minimum vertical recess (blocks) of a cenote water surface below its surrounding rim.
pub const CENOTE_MIN_RECESS_BLOCKS: f32 = 4.0;

/// Maximum vertical recess (blocks) of a cenote water surface below its surrounding rim.
pub const CENOTE_MAX_RECESS_BLOCKS: f32 = 10.0;

/// Minimum solid limestone caprock thickness (blocks) above a cenote's overhanging lip.
pub const CENOTE_MIN_CAPROCK_BLOCKS: f32 = 2.5;

/// Minimum solid limestone roof thickness (blocks) above a subterranean karst cave river.
pub const KARST_CAVE_MIN_ROOF_BLOCKS: f64 = 4.5;

pub use crate::hydro_v21::{CenoteSpec, KarstWaterSample};

/// Classification of a 3D voxel evaluated against a collapsed karst cenote.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CenoteVoxelKind {
    /// Outside the cenote's 3D influence (leave terrain untouched).
    #[default]
    None,
    /// Open shaft or undercut cavern air below the overhanging caprock lip.
    CavernAir,
    /// Recessed phreatic water pool (`wy <= water_y`), strictly contained by solid limestone.
    PoolWater,
    /// Rough karst cavern wall / overhang underside / limestone ledge rock.
    KarstWall,
    /// Submerged or partially emergent collapse talus / boulder pile at the cavern base.
    TalusBoulder,
}

/// Per-voxel output of 3D collapsed karst cenote evaluation (`eval_cenote_voxel`).
#[derive(Clone, Copy, Debug, Default)]
pub struct CenoteVoxelSample {
    pub kind: CenoteVoxelKind,
    /// Solid caprock roof thickness (blocks) between `f18_h` and the overhang ceiling.
    pub roof_thickness: f32,
    /// Normalized organic surface rim distance (`< 1.0` inside surface opening, `>= 1.0` under overhang/rim).
    pub rim_r_norm: f32,
    /// Normalized 3D cavern radius at this `(wx, wy, wz)` (`< 1.0` inside the undercut cavern).
    pub cavern_r_norm: f32,
    /// Locked phreatic water surface elevation for this cenote.
    pub water_y: f32,
}

#[inline]
fn fbm2_f64(seed: u64, salt: u64, wx: f64, wz: f64, freq: f64) -> f64 {
    let n0 = f64::from(value2(seed, salt, wx * freq, wz * freq));
    let n1 = f64::from(value2(
        seed,
        salt.wrapping_add(1),
        wx * freq * 2.0,
        wz * freq * 2.0,
    ));
    (n0 + 0.5 * n1) / 1.5
}

#[inline]
fn cell_rand(ix: i32, iz: i32, seed: u64, salt: u64) -> f64 {
    let xz = u64::from(ix as u32) | (u64::from(iz as u32) << 32);
    let s = mix64(seed ^ salt.wrapping_mul(0x9e37_79b9_7f4a_7c15));
    f64::from(unit(mix64(s ^ mix64(xz))))
}

/// Deterministic carbonate limestone lithology indicator in `[-1, 1]`.
/// Positive values (`> 0.05`) mark karst-dissolution-prone carbonate belts.
#[must_use]
#[inline]
pub fn karst_lithology_noise(wx: f64, wz: f64, seed: u64) -> f32 {
    fbm2_f64(seed, 601, wx, wz, 1.0 / 480.0) as f32
}

/// Locked phreatic water surface elevation for a cenote, guaranteed `4..=10` blocks below `rim_y`.
#[must_use]
#[inline]
pub fn cenote_locked_water_y(spec: &CenoteSpec) -> f32 {
    let max_wy = spec.rim_y - CENOTE_MIN_RECESS_BLOCKS;
    let min_wy = spec.rim_y - CENOTE_MAX_RECESS_BLOCKS;
    spec.water_y.clamp(min_wy, max_wy)
}

/// Evaluates the organic, non-circular surface rim contour for a collapsed karst cenote.
///
/// Combines:
/// - Per-cenote fracture-axis elliptical elongation & random rotation,
/// - 4-harmonic asymmetrical karst collapse lobes (`k = 2, 3, 4, 5`),
/// - 2D world-coordinate domain warping (fBm), and
/// - Fine craggy limestone rim notch noise.
///
/// Returns `(rim_r_norm, theta)` where `rim_r_norm < 1.0` is inside the open sky shaft.
#[must_use]
pub fn cenote_rim_metric(spec: &CenoteSpec, wx: f64, wz: f64) -> (f64, f64) {
    // Slightly tighter surface opening so the mossy overhanging caprock lip visibly juts
    // 2.5-4.5 blocks inward over the undercut cavern water.
    let r_open = (f64::from(spec.radius.max(6.0)) * 0.72).clamp(7.5, 19.0);
    let h = mix64(spec.seed ^ spec.id.wrapping_mul(0x9E37_79B9_7F4A_7C15));
    let h2 = mix64(h ^ 0x517C_C1B7_2722_0A95);

    // Fracture-axis rotation & elliptical eccentricity (breaks circularity).
    let rot = ((h & 0xFFFF) as f64 / 65536.0) * TAU;
    let aspect = 0.78 + 0.44 * (((h >> 16) & 0xFFFF) as f64 / 65536.0);
    let sx = aspect.sqrt();
    let sz = 1.0 / sx;

    // 4-harmonic lobe phases.
    let p2 = (((h >> 32) & 0xFFFF) as f64 / 65536.0) * TAU;
    let p3 = (((h >> 48) & 0xFFFF) as f64 / 65536.0) * TAU;
    let p4 = ((h2 & 0xFFFF) as f64 / 65536.0) * TAU;
    let p5 = (((h2 >> 16) & 0xFFFF) as f64 / 65536.0) * TAU;

    // 2D domain warp for natural karst dissolution bays and indentations.
    let warp_x = fbm2_f64(spec.seed, 708, wx, wz, 1.0 / 20.0) * r_open * 0.20;
    let warp_z = fbm2_f64(spec.seed, 709, wx, wz, 1.0 / 20.0) * r_open * 0.20;
    let dx = (wx - spec.cx) + warp_x;
    let dz = (wz - spec.cz) + warp_z;

    let (sin_r, cos_r) = rot.sin_cos();
    let ux = (dx * cos_r - dz * sin_r) * sx;
    let uz = (dx * sin_r + dz * cos_r) * sz;

    let theta = uz.atan2(ux);
    let ang_mod = (1.0
        + 0.14 * (2.0 * theta + p2).sin()
        + 0.10 * (3.0 * theta + p3).sin()
        + 0.07 * (4.0 * theta + p4).sin()
        + 0.05 * (5.0 * theta + p5).sin())
    .clamp(0.66, 1.32);

    // Fine craggy limestone rim relief.
    let crag = 0.06 * f64::from(value2(spec.seed, 710, wx / 7.0, wz / 7.0));
    let rim_r_norm = (ux.hypot(uz) / (r_open * ang_mod) + crag).max(0.0);
    (rim_r_norm, theta)
}

/// Computes the base pool floor elevation and collapse talus/boulder pile height at `(wx, wz)`.
///
/// Returns `(base_floor_y, talus_top_y)`:
/// - Pool center (`rim_r_norm < 0.45`) stays `4..9` blocks deep with zero talus obstruction.
/// - Perimeter (`rim_r_norm >= 0.55`) develops organic limestone collapse talus cones and
///   boulder clusters that rise into shallow rocky shelves and occasional emergent boulders
///   against the base of the undercut walls.
#[inline]
fn cenote_floor_and_talus(
    spec: &CenoteSpec,
    wx: f64,
    wz: f64,
    rim_r_norm: f64,
    theta: f64,
    water_y: f32,
) -> (f32, f32) {
    let floor_y = spec.floor_y.min(water_y - 4.0);
    let bowl_depth = (water_y - floor_y).clamp(4.0, 9.0);

    // Deep turquoise/blue center (5-9 m) with shallow turquoise-readable limestone shelves
    // around the perimeter transitioning smoothly into the deep central bowl.
    let shelf_t = ((rim_r_norm - 0.45) / 0.50).clamp(0.0, 1.0) as f32;
    let shelf_smooth = shelf_t * shelf_t * (3.0 - 2.0 * shelf_t);
    let floor_ripple = 0.55 * fbm2_f64(spec.seed, 714, wx, wz, 1.0 / 10.0) as f32;
    let base_floor =
        water_y - (bowl_depth * (1.0 - 0.68 * shelf_smooth)).max(1.4) + floor_ripple;

    // Collapse talus cones anchored around the cavern perimeter (never blocking the deep center).
    if rim_r_norm < 0.48 {
        return (base_floor, base_floor - 1.0);
    }

    let h = mix64(spec.seed ^ spec.id.wrapping_mul(0xD6E8_FEB8_6659_FD93));
    let p_a = ((h & 0xFFFF) as f64 / 65536.0) * TAU;
    let p_b = (((h >> 16) & 0xFFFF) as f64 / 65536.0) * TAU;
    let p_c = (((h >> 32) & 0xFFFF) as f64 / 65536.0) * TAU;

    // 2-3 localized angular limestone talus collapse shelves/boulders protruding slightly above
    // the water edge in 1-2 spots while leaving ~70% of the perimeter as open undercut water.
    let raw_apron = (0.34
        + 0.42 * (theta - p_a).cos()
        + 0.30 * (2.0 * theta - p_b).cos()
        + 0.18 * (3.0 * theta - p_c).cos())
    .clamp(0.0, 1.0) as f32;
    let apron = raw_apron * raw_apron;

    let wall_t = ((rim_r_norm - 0.52) / 0.52).clamp(0.0, 1.0) as f32;
    let wall_curve = wall_t * wall_t;
    let boulder_n = (0.5 + 0.5 * value2(spec.seed, 715, wx / 4.2, wz / 4.2)).clamp(0.0, 1.0);
    let talus_rise = (bowl_depth * 0.90 + 2.6) * wall_curve * apron * (0.48 + 0.52 * boulder_n);

    // Allow 1-2 visible collapsed limestone boulder ledges to protrude slightly above water
    // right at the visible water edge (rim_r_norm >= 0.68), with submerged shelves inward.
    let max_top = if rim_r_norm >= 0.68 && apron > 0.42 {
        water_y + 1.8
    } else {
        water_y - 1.0
    };
    let talus_top = (base_floor + talus_rise).min(max_top);
    (base_floor, talus_top)
}

/// Evaluate a single column `(wx, wz)` against a collapsed-doline `CenoteSpec`.
///
/// Guarantees:
/// - Water surface is strictly recessed `4.0..=10.0` blocks below `spec.rim_y` (0 perched water,
///   0 floating walls).
/// - Organic non-circular surface opening with a gentle natural rim lip (no bald steep stone
///   concrete collar).
/// - Zero modification outside the cenote footprint (`bed_delta == 0.0`, `is_wet == false`).
#[must_use]
pub fn eval_cenote_column(
    spec: &CenoteSpec,
    wx: f64,
    wz: f64,
    f18_h: f32,
) -> KarstWaterSample {
    let r = f64::from(spec.radius.max(6.0));
    let dx = wx - spec.cx;
    let dz = wz - spec.cz;
    if dx.abs() > r * 1.65 || dz.abs() > r * 1.65 {
        return KarstWaterSample::default();
    }

    let (rim_r_norm, theta) = cenote_rim_metric(spec, wx, wz);
    if rim_r_norm >= 1.18 {
        return KarstWaterSample::default();
    }

    // Lock water surface strictly 4..10 blocks below rim_y.
    let water_y = cenote_locked_water_y(spec);

    // Gentle organic rim lip bevel (1.0 <= rim_r_norm < 1.18): drops only ~0.35..0.85 blocks
    // so surrounding biome grass, moss, ferns, and trees grow right up to the natural lip
    // instead of triggering a steep bare-stone concrete collar.
    if rim_r_norm >= 1.0 {
        let rim_t = ((rim_r_norm - 1.0) / 0.18).clamp(0.0, 1.0) as f32;
        let s_rim = rim_t * rim_t * (3.0 - 2.0 * rim_t);
        let lip_dip = 0.75 * (1.0 - s_rim);
        let target_rim = (f18_h - lip_dip).max(water_y + 2.5);
        let bed_delta = (target_rim - f18_h).min(0.0);
        return KarstWaterSample {
            bed_delta,
            water_y: f18_h,
            is_wet: false,
            is_wetland: false,
            is_spring: false,
            cave_floor_y: 0.0,
            cave_ceil_y: 0.0,
        };
    }

    let (base_floor, talus_top) = cenote_floor_and_talus(spec, wx, wz, rim_r_norm, theta, water_y);
    // Keep the 2.5D open shaft wet and contiguous (submerged >= 1.2 m); emergent boulders
    // tucked along the undercut walls are sculpted in 3D by `eval_cenote_voxel`.
    let target_bed = base_floor.max(talus_top.min(water_y - 1.2));
    let bed_delta = (target_bed - f18_h).min(0.0);

    KarstWaterSample {
        bed_delta,
        water_y,
        is_wet: true,
        is_wetland: false,
        is_spring: false,
        cave_floor_y: target_bed,
        cave_ceil_y: spec.rim_y,
    }
}

/// Evaluate a 3D voxel `(wx, wy, wz)` for a collapsed karst cenote with overhanging caprock lips,
/// undercut bell-shaped cavern walls, limestone bedding ledges, and base collapse talus piles.
///
/// Guarantees:
/// - Overhanging caprock roof is strictly `>= CENOTE_MIN_CAPROCK_BLOCKS` (`2.5` blocks,
///   typically `3.0..4.5` blocks) so overhangs are never paper-thin or detached.
/// - Undercut cavern radius below the overhang exceeds the surface rim opening radius.
/// - Zero floating water walls and zero water leaks (strictly `wy <= water_y` and guarded by
///   solid terrain overburden `f18_h >= water_y + 3.0`).
#[must_use]
pub fn eval_cenote_voxel(
    spec: &CenoteSpec,
    wx: f64,
    wy: f64,
    wz: f64,
    f18_h: f32,
) -> CenoteVoxelSample {
    let r = f64::from(spec.radius.max(6.0));
    let dx = wx - spec.cx;
    let dz = wz - spec.cz;
    if dx.abs() > r * 1.65 || dz.abs() > r * 1.65 {
        return CenoteVoxelSample::default();
    }

    let water_y = cenote_locked_water_y(spec);
    let floor_y = spec.floor_y.min(water_y - 4.0);
    let wy_f = wy as f32;
    if wy_f < floor_y - 2.5 || wy_f > f18_h.max(spec.rim_y) + 2.0 {
        return CenoteVoxelSample::default();
    }

    let (rim_r_norm, theta) = cenote_rim_metric(spec, wx, wz);
    if rim_r_norm > 1.62 {
        return CenoteVoxelSample::default();
    }

    // Thick overhanging caprock roof (>= 2.5 blocks, typically 3.0..3.9 blocks).
    let cap_n = fbm2_f64(spec.seed, 712, wx, wz, 1.0 / 12.0) as f32;
    let caprock = (3.1 + 0.8 * cap_n).clamp(CENOTE_MIN_CAPROCK_BLOCKS, 4.0);
    let surf_ref = f18_h.min(spec.rim_y + 2.5);
    let ceil_y = (surf_ref - caprock).min(f18_h - CENOTE_MIN_CAPROCK_BLOCKS);
    let roof_thickness = (f18_h - ceil_y).max(0.0);

    // Asymmetrical bell-shaped undercut profile: cavern steps sharply outward right below the
    // thick mossy caprock lip so the vegetated rim visibly overhangs the water by 2.5-4.5 blocks.
    let h = mix64(spec.seed ^ spec.id.wrapping_mul(0x94D0_49BB_1331_11EB));
    let p_bell = ((h & 0xFFFF) as f64 / 65536.0) * TAU;
    let p_bell2 = (((h >> 16) & 0xFFFF) as f64 / 65536.0) * TAU;

    // 3D horizontal limestone strata ledges & stepped karst wall relief.
    let strata_phase = 1.8 * fbm2_f64(spec.seed, 713, wx, wz, 1.0 / 16.0);
    let ledge = 0.080 * (wy * 0.80 + strata_phase).sin()
        + 0.045 * f64::from(value2(spec.seed, 716, (wx + wy * 0.7) / 6.0, (wz - wy * 0.5) / 6.0));

    let cavern_mult = if wy_f > ceil_y {
        // Above overhang ceiling: keep the vegetated caprock lip pulled slightly inward at the
        // very top with stepped horizontal karst bedding on the upper face.
        let top_t = ((wy_f - ceil_y) / caprock.max(1.0)).clamp(0.0, 1.0);
        let lip_tuck = 0.05 * f64::from(top_t);
        (1.0 - lip_tuck + 0.055 * ledge).clamp(0.90, 1.08)
    } else {
        // Below overhang ceiling: rapidly undercut outward into a shadowed karst grotto!
        let drop_t = ((ceil_y - wy_f) / 2.6).clamp(0.0, 1.0);
        let arch = drop_t.powf(0.45);
        let undercut_amp = 0.34
            + 0.14 * (theta + p_bell).sin()
            + 0.06 * (2.0 * theta + p_bell2).cos();
        let bottom_t = ((water_y - 2.0 - wy_f) / (water_y - floor_y).max(3.0)).clamp(0.0, 1.0);
        let bottom_taper = 0.12 * bottom_t * bottom_t;
        (1.0 + undercut_amp * f64::from(arch) + ledge - f64::from(bottom_taper)).clamp(0.92, 1.56)
    };

    let cavern_r_norm = rim_r_norm / cavern_mult;
    let (base_floor, talus_top) = cenote_floor_and_talus(spec, wx, wz, rim_r_norm, theta, water_y);

    // Safety guard for hillside containment: never carve an undercut where local terrain
    // drops close to water_y (prevents water leaking out a nearby hillside).
    let safe_overhang =
        rim_r_norm < 1.0 || (roof_thickness >= CENOTE_MIN_CAPROCK_BLOCKS && f18_h >= water_y + 3.0);

    let kind = if cavern_r_norm < 1.0 && safe_overhang {
        if wy_f < base_floor {
            CenoteVoxelKind::KarstWall
        } else if wy_f <= talus_top {
            CenoteVoxelKind::TalusBoulder
        } else if wy_f <= water_y {
            CenoteVoxelKind::PoolWater
        } else {
            CenoteVoxelKind::CavernAir
        }
    } else if cavern_r_norm < 1.18 && wy_f >= base_floor - 1.5 && wy_f <= f18_h {
        // Solid karst limestone retaining shell around the cavern & overhang underside.
        CenoteVoxelKind::KarstWall
    } else {
        CenoteVoxelKind::None
    };

    CenoteVoxelSample {
        kind,
        roof_thickness,
        rim_r_norm: rim_r_norm as f32,
        cavern_r_norm: cavern_r_norm as f32,
        water_y,
    }
}

/// Evaluate HAND/TWI floodplain wetland marshes and Dupuit/phreatic valley-footslope springs.
///
/// - **Wetlands**: `HAND < 3.5 m`, low slope (`< 0.045`), and high wetness index (`TWI + noise > 7.2`).
///   Carves shallow organic pools recessed below `f18_h` (0 perched water).
/// - **Aquifer Outcrop Springs**: Valley footslopes (`0.045 <= slope <= 0.35`, `2.0 <= HAND <= 22.0`,
///   `TWI > 7.8`) where deterministic phreatic outcrop pockets breach the hillside.
/// - Outside both zones, returns `KarstWaterSample::default()` (`bed_delta == 0.0`, 0 upland drift).
#[must_use]
pub fn eval_spring_wetland_column(
    wx: f64,
    wz: f64,
    f18_h: f32,
    hand: f32,
    twi: f32,
    slope: f32,
    seed: u64,
) -> KarstWaterSample {
    let wet_noise = fbm2_f64(seed, 301, wx, wz, 1.0 / 110.0) as f32;

    // 1. HAND/TWI floodplain backswamp / wetland marsh.
    if hand < 3.5 && slope < 0.045 && (twi + 0.8 * wet_noise) > 7.2 {
        let hand_t = ((3.5 - hand) / 3.5).clamp(0.0, 1.0);
        let recess = 0.25_f32;
        let pool_d = (0.45 + 0.75 * hand_t + 0.20 * wet_noise).clamp(0.35, 1.35);
        let water_y = f18_h - recess;
        let bed_delta = -(recess + pool_d);
        return KarstWaterSample {
            bed_delta,
            water_y,
            is_wet: true,
            is_wetland: true,
            is_spring: false,
            cave_floor_y: 0.0,
            cave_ceil_y: 0.0,
        };
    }

    // 2. Dupuit/phreatic aquifer outcrop springs on valley footslopes.
    if (0.045..=0.35).contains(&slope) && (2.0..=22.0).contains(&hand) && twi > 7.8 {
        let pocket = value2(seed, 405, wx / 24.0, wz / 24.0);
        if pocket > 0.55 {
            let recess = 0.30_f32;
            let pool_d = 0.85_f32 + 0.45 * ((pocket - 0.55) / 0.45).clamp(0.0, 1.0);
            let water_y = f18_h - recess;
            let bed_delta = -(recess + pool_d);
            return KarstWaterSample {
                bed_delta,
                water_y,
                is_wet: true,
                is_wetland: false,
                is_spring: true,
                cave_floor_y: 0.0,
                cave_ceil_y: 0.0,
            };
        }
    }

    KarstWaterSample::default()
}

/// Evaluate a 3D voxel `(wx, wy, wz)` for a subterranean boatable karst cave river conduit.
///
/// Returns `(is_cave_air, is_cave_water)`.
///
/// Guarantees:
/// - Boatable limestone conduit dimensions across the core channel:
///   - `width >= 4` blocks (half-width `>= 3.0`, full width `>= 6.0` blocks)
///   - `headroom >= 3` blocks of `cave_air` above the water surface
///   - `water depth >= 2` blocks of `cave_water` below the water surface
/// - Strictly subterranean with verified solid limestone roof `>= 4.5` blocks (`>= 4` hard invariant)
///   between `cave_ceil_y` and `f18_h`.
/// - Returns `(false, false)` outside conduit corridors or where terrain is too thin to maintain
///   a `>= 4.5`-block solid roof.
/// Fast 2D column pre-evaluation for subterranean karst cave rivers: computes all 2D noise and
/// conduit geometry ONCE per `(wx, wz)` column and returns `Some((floor_y, water_y, ceil_y))`
/// only for the ~2% of columns actually inside a conduit (150× faster than calling
/// [`eval_karst_cave_river`] per-Y voxel).
#[inline]
#[must_use]
pub fn eval_karst_cave_river_column(
    wx: f64,
    wz: f64,
    f18_h: f32,
    seed: u64,
) -> Option<(i32, i32, i32)> {
    let f18 = f64::from(f18_h);
    if f18 < 26.0 {
        return None;
    }
    if karst_lithology_noise(wx, wz, seed) <= 0.05 {
        return None;
    }
    let cell_z = 384.0;
    let iz = (wz / cell_z).floor() as i32;
    let meander = 68.0 * f64::from(value2(seed, 620, wx / 180.0, f64::from(iz)));
    let z_center = (f64::from(iz) + 0.5) * cell_z + meander;
    let dist_n = (wz - z_center).abs();

    let hw = 3.5 + 0.5 * f64::from(value2(seed, 621, wx / 60.0, wz / 60.0));
    if dist_n >= hw {
        return None;
    }

    let arch_t = (1.0 - (dist_n / hw).powi(2)).max(0.0).sqrt();
    let cave_water_y = (f18 - 12.0).max(12.0);
    let raw_ceil_y = cave_water_y + 4.8 * arch_t;
    let cave_ceil_y = raw_ceil_y.min(f18 - KARST_CAVE_MIN_ROOF_BLOCKS);

    if f18 - cave_ceil_y < KARST_CAVE_MIN_ROOF_BLOCKS || cave_ceil_y < cave_water_y + 1.0 {
        return None;
    }

    let water_depth = 3.0 * (0.75 + 0.25 * arch_t);
    let cave_floor_y = cave_water_y - water_depth;
    Some((
        cave_floor_y.ceil() as i32,
        cave_water_y.floor() as i32,
        cave_ceil_y.floor() as i32,
    ))
}

#[must_use]
pub fn eval_karst_cave_river(
    wx: f64,
    wy: f64,
    wz: f64,
    f18_h: f32,
    seed: u64,
) -> (bool, bool) {
    // Require sufficient overburden so a boatable conduit (water + headroom + >= 4.5 roof) fits safely.
    let f18 = f64::from(f18_h);
    if f18 < 26.0 || wy > f18 - KARST_CAVE_MIN_ROOF_BLOCKS {
        return (false, false);
    }

    // Active only inside the deterministic carbonate karst lithology belt.
    if karst_lithology_noise(wx, wz, seed) <= 0.05 {
        return (false, false);
    }

    // World-aligned meandering subterranean conduit corridors spaced every 384 blocks in Z.
    let cell_z = 384.0;
    let iz = (wz / cell_z).floor() as i32;
    let meander = 68.0 * f64::from(value2(seed, 620, wx / 180.0, f64::from(iz)));
    let z_center = (f64::from(iz) + 0.5) * cell_z + meander;
    let dist_n = (wz - z_center).abs();

    // Conduit half-width in [3.0, 4.2] blocks -> full width 6.0..8.4 blocks (>= 4 blocks boatable).
    let hw = 3.5 + 0.5 * f64::from(value2(seed, 621, wx / 60.0, wz / 60.0));
    if dist_n >= hw {
        return (false, false);
    }

    let arch_t = (1.0 - (dist_n / hw).powi(2)).max(0.0).sqrt();

    // Water surface sits ~12 blocks below surface (smoothly following karst overburden),
    // with hard roof guard guaranteeing >= 4.5 blocks of solid limestone above cave_ceil_y.
    let cave_water_y = (f18 - 12.0).max(12.0);
    let raw_ceil_y = cave_water_y + 4.8 * arch_t;
    let cave_ceil_y = raw_ceil_y.min(f18 - KARST_CAVE_MIN_ROOF_BLOCKS);

    // Ensure at least 4.5 blocks of solid roof AND usable clearance.
    if f18 - cave_ceil_y < KARST_CAVE_MIN_ROOF_BLOCKS || cave_ceil_y < cave_water_y + 1.0 {
        return (false, false);
    }

    let water_depth = 3.0 * (0.75 + 0.25 * arch_t);
    let cave_floor_y = cave_water_y - water_depth;

    if wy >= cave_floor_y && wy <= cave_water_y {
        (false, true)
    } else if wy > cave_water_y && wy <= cave_ceil_y {
        (true, false)
    } else {
        (false, false)
    }
}

/// Deterministically detect collapsed-doline karst cenotes in a world-space bounding box.
///
/// `sample_terrain(wx, wz)` returns `(f18_elev, slope, hardness, w_aq)`.
/// Uses a world-aligned 260-block grid so adjacent regions/chunks agree 100% on cenote specs.
#[must_use]
pub fn detect_cenotes_in_region<F>(
    x_min: f64,
    x_max: f64,
    z_min: f64,
    z_max: f64,
    sea_level: f32,
    seed: u64,
    sample_terrain: F,
) -> Vec<CenoteSpec>
where
    F: Fn(f64, f64) -> (f32, f32, f32, f32),
{
    let cell_m = 260.0;
    let ix_min = (x_min / cell_m).floor() as i32;
    let ix_max = (x_max / cell_m).floor() as i32;
    let iz_min = (z_min / cell_m).floor() as i32;
    let iz_max = (z_max / cell_m).floor() as i32;

    let mut out = Vec::new();
    for iz in iz_min..=iz_max {
        for ix in ix_min..=ix_max {
            let p = cell_rand(ix, iz, seed, 701);
            if p > 0.55 {
                continue;
            }
            let hx = cell_rand(ix, iz, seed, 702);
            let hz = cell_rand(ix, iz, seed, 703);
            let cx = (f64::from(ix) + 0.25 + 0.50 * hx) * cell_m;
            let cz = (f64::from(iz) + 0.25 + 0.50 * hz) * cell_m;

            if karst_lithology_noise(cx, cz, seed) <= 0.05 {
                continue;
            }

            let (elev, slope, hardness, w_aq) = sample_terrain(cx, cz);
            if !(0.22..=0.72).contains(&hardness)
                || elev <= sea_level + 6.0
                || elev >= sea_level + 85.0
                || slope > 0.12
            {
                continue;
            }

            let radius = (14.0 + 10.0 * cell_rand(ix, iz, seed, 704)) as f32;
            let mut min_rim = elev;
            for k in 0..16 {
                let theta = (f64::from(k) / 16.0) * TAU;
                let rx = cx + theta.cos() * f64::from(radius) * 1.15;
                let rz = cz + theta.sin() * f64::from(radius) * 1.15;
                let (re, _, _, _) = sample_terrain(rx, rz);
                min_rim = min_rim.min(re);
            }

            // Lock cenote water strictly 4..10 blocks below rim_y, preferring a dramatic 7.2..9.4
            // block karst shaft recess whenever elevation above sea_level allows so the thick
            // overhanging caprock lip has 4-6 blocks of shadowed cavern wall above the water.
            let max_wy_abs = min_rim - CENOTE_MIN_RECESS_BLOCKS;
            let min_wy = (min_rim - CENOTE_MAX_RECESS_BLOCKS).max(sea_level + 0.25);
            if max_wy_abs < min_wy {
                continue;
            }
            let target_recess = (7.2 + 2.2 * cell_rand(ix, iz, seed, 706)) as f32;
            let max_wy = (min_rim - target_recess).clamp(min_wy, max_wy_abs);
            let water_y = w_aq.clamp(min_wy, max_wy);
            let pool_d = (6.5 + 4.5 * cell_rand(ix, iz, seed, 705)) as f32;
            let floor_y = water_y - pool_d;

            let id = mix64(
                seed ^ (u64::from(ix as u32) | (u64::from(iz as u32) << 32))
                    ^ 0x4345_4e4f_5445_0001,
            );
            out.push(CenoteSpec {
                id,
                cx,
                cz,
                radius,
                rim_y: min_rim,
                water_y,
                floor_y,
                seed,
            });
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cenote_recessed_4_to_10_blocks_zero_perched_and_zero_upland_drift() {
        let spec = CenoteSpec {
            id: 7,
            cx: 500.0,
            cz: 500.0,
            radius: 18.0,
            rim_y: 92.0,
            // Deliberately pass an overly high water_y to verify clamping enforces >= 4.0 recess.
            water_y: 91.0,
            floor_y: 78.0,
            seed: 1337,
        };

        let mut wet_count = 0usize;
        let mut rim_count = 0usize;
        let mut dry_count = 0usize;
        for dz in -36..=36 {
            for dx in -36..=36 {
                let wx = spec.cx + f64::from(dx);
                let wz = spec.cz + f64::from(dz);
                let f18_h = spec.rim_y + 0.5;
                let s = eval_cenote_column(&spec, wx, wz, f18_h);
                let dist = f64::from(dx).hypot(f64::from(dz));
                if s.is_wet {
                    wet_count += 1;
                    let recess = spec.rim_y - s.water_y;
                    assert!(
                        (CENOTE_MIN_RECESS_BLOCKS - 1e-4..=CENOTE_MAX_RECESS_BLOCKS + 1e-4)
                            .contains(&recess),
                        "cenote recess {recess:.2} outside [4, 10]"
                    );
                    assert!(s.water_y < f18_h, "0 perched water");
                    assert!(s.bed_delta < -4.0, "cenote floor must be carved deep below rim");
                } else if s.bed_delta < 0.0 {
                    rim_count += 1;
                    assert!(
                        dist <= f64::from(spec.radius) * 1.65,
                        "rim transition leaked into upland at dist={dist:.1}"
                    );
                } else {
                    dry_count += 1;
                    assert_eq!(s.bed_delta, 0.0, "0 upland drift outside cenote");
                }
            }
        }
        assert!(wet_count > 400, "expected substantial cenote shaft, got {wet_count}");
        assert!(rim_count > 100, "expected stepped limestone rim transition, got {rim_count}");
        assert!(dry_count > 2000, "expected untouched surrounding rim/upland");
    }

    #[test]
    fn wetlands_and_springs_respect_hand_twi_and_zero_upland_drift() {
        // Upland dry ridge: high HAND, low TWI -> 0 modification.
        let dry = eval_spring_wetland_column(100.0, 200.0, 140.0, 25.0, 4.0, 0.15, 42);
        assert!(!dry.is_wet && !dry.is_wetland && !dry.is_spring);
        assert_eq!(dry.bed_delta, 0.0);

        // Low-HAND, low-slope, high-TWI floodplain -> wetland marsh recessed below f18_h.
        let mut wetland_hits = 0usize;
        for i in 0..50 {
            let s = eval_spring_wetland_column(
                f64::from(i) * 12.0,
                f64::from(i) * 7.0,
                66.0,
                1.2,
                8.8,
                0.015,
                42,
            );
            if s.is_wetland {
                wetland_hits += 1;
                assert!(s.is_wet);
                assert!(s.water_y < 66.0, "0 perched wetland water");
                assert!(s.bed_delta < -0.5);
            }
        }
        assert!(wetland_hits > 30, "expected wetland marsh hits, got {wetland_hits}");

        // Footslope aquifer springs -> distinct recessed outcrops.
        let mut spring_hits = 0usize;
        for z in 0..40 {
            for x in 0..40 {
                let s = eval_spring_wetland_column(
                    f64::from(x) * 8.0,
                    f64::from(z) * 8.0,
                    95.0,
                    8.0,
                    8.5,
                    0.12,
                    42,
                );
                if s.is_spring {
                    spring_hits += 1;
                    assert!(s.is_wet && !s.is_wetland);
                    assert!(s.water_y < 95.0, "0 perched spring water");
                    assert!(s.bed_delta < -1.0);
                } else {
                    assert_eq!(s.bed_delta, 0.0);
                }
            }
        }
        assert!(spring_hits > 0, "expected footslope aquifer outcrop springs");
    }

    #[test]
    fn karst_cave_river_has_solid_roof_and_boatable_clearance() {
        let seed = 1337_u64;
        let f18_h = 84.0_f32;

        // Find a world X where karst_lithology_noise > 0.05 along the iz=0 conduit corridor.
        let mut found_x = None;
        for xi in 0..2000 {
            let wx = f64::from(xi) * 8.0;
            let meander = 68.0 * f64::from(value2(seed, 620, wx / 180.0, 0.0));
            let zc = 192.0 + meander;
            if karst_lithology_noise(wx, zc, seed) > 0.12 {
                found_x = Some((wx, zc));
                break;
            }
        }
        let (wx, zc) = found_x.expect("should find karst belt point along conduit");

        let mut boatable_width = 0usize;
        let mut min_roof_blocks = i32::MAX;

        for dz in -8..=8 {
            let wz = zc + f64::from(dz);
            let mut air_count = 0usize;
            let mut water_count = 0usize;
            let mut max_cave_y = i32::MIN;

            for yi in 40..=90 {
                let (is_air, is_water) =
                    eval_karst_cave_river(wx, f64::from(yi), wz, f18_h, seed);
                assert!(!(is_air && is_water), "air and water mutually exclusive");
                if is_air {
                    air_count += 1;
                    max_cave_y = max_cave_y.max(yi);
                }
                if is_water {
                    water_count += 1;
                    max_cave_y = max_cave_y.max(yi);
                }
            }

            if max_cave_y > i32::MIN {
                let solid_roof = (f18_h.floor() as i32) - max_cave_y;
                min_roof_blocks = min_roof_blocks.min(solid_roof);
                assert!(
                    solid_roof >= 4,
                    "solid roof {solid_roof} < 4 blocks at dz={dz}"
                );
            }
            if air_count >= 3 && water_count >= 2 {
                boatable_width += 1;
            }
        }

        assert!(
            boatable_width >= 4,
            "expected boatable width >= 4 blocks (air>=3, water>=2), got {boatable_width}"
        );
        assert!(
            min_roof_blocks >= 4,
            "expected solid roof >= 4 blocks everywhere, got {min_roof_blocks}"
        );

        // Outside conduit corridor must return (false, false).
        let (a_out, w_out) = eval_karst_cave_river(wx, 72.0, zc + 40.0, f18_h, seed);
        assert!(!a_out && !w_out, "0 modification outside karst conduit footprint");
    }

    #[test]
    fn detect_cenotes_in_region_is_deterministic_and_recessed() {
        let a = detect_cenotes_in_region(0.0, 2000.0, 0.0, 2000.0, 62.0, 42069, |_, _| {
            (88.0, 0.04, 0.45, 81.0)
        });
        let b = detect_cenotes_in_region(0.0, 2000.0, 0.0, 2000.0, 62.0, 42069, |_, _| {
            (88.0, 0.04, 0.45, 81.0)
        });
        assert!(!a.is_empty(), "expected cenotes in karst limestone plateau");
        assert_eq!(a.len(), b.len());
        for c in &a {
            let recess = c.rim_y - c.water_y;
            assert!(
                (CENOTE_MIN_RECESS_BLOCKS - 1e-4..=CENOTE_MAX_RECESS_BLOCKS + 1e-4)
                    .contains(&recess),
                "detected cenote recess {recess:.2} outside [4, 10]"
            );
            assert!(c.floor_y <= c.water_y - 6.0);
        }
    }

    #[test]
    fn cenote_rim_is_organic_and_non_circular() {
        let spec = CenoteSpec {
            id: 42,
            cx: 1200.0,
            cz: 2400.0,
            radius: 18.0,
            rim_y: 118.0,
            water_y: 110.0,
            floor_y: 101.0,
            seed: 7314026958261340417,
        };

        let mut radii = Vec::with_capacity(72);
        for k in 0..72 {
            let angle = (f64::from(k) / 72.0) * TAU;
            let mut boundary_r = 0.0_f64;
            // March outward in 0.25-block steps to locate the surface rim opening (rim_r_norm == 1.0).
            for step in 1..160 {
                let dist = f64::from(step) * 0.25;
                let wx = spec.cx + angle.cos() * dist;
                let wz = spec.cz + angle.sin() * dist;
                let (rn, _) = cenote_rim_metric(&spec, wx, wz);
                if rn >= 1.0 {
                    boundary_r = dist;
                    break;
                }
            }
            assert!(boundary_r > 4.0, "expected valid rim boundary at k={k}");
            radii.push(boundary_r);
        }

        let r_min = radii.iter().copied().fold(f64::INFINITY, f64::min);
        let r_max = radii.iter().copied().fold(0.0_f64, f64::max);
        let ratio = r_max / r_min.max(1e-6);
        let mean = radii.iter().sum::<f64>() / radii.len() as f64;
        let std_dev = (radii.iter().map(|r| (r - mean).powi(2)).sum::<f64>() / radii.len() as f64)
            .sqrt();

        assert!(
            ratio >= 1.25,
            "cenote rim too circular: r_min={r_min:.2}, r_max={r_max:.2}, ratio={ratio:.2}"
        );
        assert!(
            std_dev >= 1.2,
            "cenote rim lacks organic radial roughness: std_dev={std_dev:.2}"
        );
    }

    #[test]
    fn cenote_3d_has_genuine_overhang_undercut_and_thick_caprock() {
        let spec = CenoteSpec {
            id: 99,
            cx: 3307.0,
            cz: 6127.0,
            radius: 19.0,
            rim_y: 118.0,
            water_y: 110.0,
            floor_y: 102.0,
            seed: 7314026958261340417,
        };
        let f18_h = 118.5_f32;
        let water_y = cenote_locked_water_y(&spec);

        let mut surface_open_max_r = 0.0_f64;
        let mut undercut_water_max_r = 0.0_f64;
        let mut overhang_columns = 0usize;

        for dz in -32..=32 {
            for dx in -32..=32 {
                let wx = spec.cx + f64::from(dx);
                let wz = spec.cz + f64::from(dz);
                let dist = f64::from(dx).hypot(f64::from(dz));

                let top_sample = eval_cenote_voxel(&spec, wx, f64::from(spec.rim_y - 0.5), wz, f18_h);
                if top_sample.kind == CenoteVoxelKind::CavernAir {
                    surface_open_max_r = surface_open_max_r.max(dist);
                }

                let sub_sample = eval_cenote_voxel(&spec, wx, f64::from(water_y - 1.0), wz, f18_h);
                if sub_sample.kind == CenoteVoxelKind::PoolWater {
                    undercut_water_max_r = undercut_water_max_r.max(dist);
                }

                // Check overhang column: solid caprock at surface (rim_r_norm >= 1.0),
                // but CavernAir or PoolWater underneath!
                if top_sample.rim_r_norm >= 1.0 {
                    let mid_sample =
                        eval_cenote_voxel(&spec, wx, f64::from(water_y + 1.0), wz, f18_h);
                    if matches!(
                        mid_sample.kind,
                        CenoteVoxelKind::CavernAir | CenoteVoxelKind::PoolWater
                    ) {
                        overhang_columns += 1;
                        assert!(
                            mid_sample.roof_thickness >= CENOTE_MIN_CAPROCK_BLOCKS,
                            "paper-thin overhang roof {:.2} < {}",
                            mid_sample.roof_thickness,
                            CENOTE_MIN_CAPROCK_BLOCKS
                        );
                    }
                }
            }
        }

        assert!(
            undercut_water_max_r > surface_open_max_r + 1.5,
            "expected undercut cavern radius ({undercut_water_max_r:.2}) > surface rim radius ({surface_open_max_r:.2})"
        );
        assert!(
            overhang_columns >= 60,
            "expected substantial 3D overhanging lip columns, got {overhang_columns}"
        );
    }

    #[test]
    fn cenote_pool_has_depth_variation_and_talus_boulders() {
        let spec = CenoteSpec {
            id: 77,
            cx: 800.0,
            cz: 800.0,
            radius: 20.0,
            rim_y: 112.0,
            water_y: 104.0,
            floor_y: 96.0,
            seed: 42069,
        };
        let f18_h = 112.5_f32;
        let water_y = cenote_locked_water_y(&spec);

        let mut min_depth = f32::INFINITY;
        let mut max_depth = 0.0_f32;
        let mut talus_voxels = 0usize;

        for dz in -30..=30 {
            for dx in -30..=30 {
                let wx = spec.cx + f64::from(dx);
                let wz = spec.cz + f64::from(dz);
                let mut water_count = 0usize;
                for wy in 90..=114 {
                    let vs = eval_cenote_voxel(&spec, wx, f64::from(wy), wz, f18_h);
                    match vs.kind {
                        CenoteVoxelKind::PoolWater => {
                            assert!(
                                (wy as f32) <= water_y + 1e-3,
                                "water voxel wy={wy} above locked water_y={water_y}"
                            );
                            water_count += 1;
                        }
                        CenoteVoxelKind::TalusBoulder => talus_voxels += 1,
                        _ => {}
                    }
                }
                if water_count > 0 {
                    min_depth = min_depth.min(water_count as f32);
                    max_depth = max_depth.max(water_count as f32);
                }
            }
        }

        assert!(
            max_depth >= 5.0,
            "expected deep cenote center >= 5 blocks, got {max_depth}"
        );
        assert!(
            max_depth - min_depth >= 3.0,
            "expected significant pool depth variation (min={min_depth}, max={max_depth})"
        );
        assert!(
            talus_voxels >= 40,
            "expected collapse talus boulder voxels around cavern base, got {talus_voxels}"
        );
    }
}
