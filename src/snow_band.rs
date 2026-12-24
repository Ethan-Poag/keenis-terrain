// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ethan Poag.
//! The alpine snow band of a Keenis world (`keenis:snow_tiers` surface condition).
//!
//! A top block is snow when [`cell_snows`] says so at the coverage [`snow_coverage`] /
//! [`snow_coverage_at`] gives for the column's real height and its **true final post-CNN
//! post-hydro eroded slope** (symmetric centered L2 gradient), with a `width == 1` cell, so
//! the far terrain and the real chunks agree block for block.

#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]

use crate::erosion_cnn::KeenisErosion;
use crate::field::KeenisField;
use crate::snow_tiers::{cell_snows, snowline_noise};
use crate::surface_model::final_height_at;

/// Height where patchy snow starts on gentle slopes.
pub const SNOW_LINE: f32 = 1180.0;
/// Summit snow line where snow caps slopes up to the elevation-adaptive steep limit.
pub const SNOW_FULL: f32 = 1500.0;
/// Height step per block above which snow stops sticking between [`SNOW_LINE`] and
/// [`SNOW_FULL`].
pub const SNOW_GENTLE_SLOPE: f32 = 0.5;
/// Slope above which no snow sticks at [`SNOW_LINE`] (`~37°`).
pub const STEEP_SLOPE: f32 = 0.75;
/// Maximum slope that can hold consolidated alpine firn on high peaks (`45°`).
/// Sheer cliffs steeper than this (`slope > 1.0`) NEVER hold snow at any elevation.
pub const STEEP_SLOPE_HIGH: f32 = 1.00;
/// Elevation at which the steep-slope limit reaches [`STEEP_SLOPE_HIGH`].
pub const STEEP_HIGH_Y: f32 = 1700.0;
/// Amplitude (in blocks per unit sigma) of world-space snowline elevation wander from
/// [`crate::snow_tiers::snowline_noise`] (clamped to `±2.0 * SNOWLINE_NOISE_AMP` = `±48` blocks).
pub const SNOWLINE_NOISE_AMP: f32 = 24.0;
/// Half-amplitude (in blocks) of solar-aspect snowline elevation shift: shady north-facing
/// slopes (`aspect < 0`) hold snow lower while sunny south-facing slopes (`aspect > 0`) melt
/// higher. At 45° slope (`|aspect| ≈ 0.707`), N-vs-S snowline differs by ~134 blocks.
pub const ASPECT_SNOWLINE_SHIFT: f32 = 95.0;
/// Solar-aspect adjustment to the steep-slope holding limit: north-facing slopes hold
/// consolidated snow slightly steeper (`+ASPECT_STEEP_BONUS`), south-facing slopes shed earlier.
pub const ASPECT_STEEP_BONUS: f32 = 0.06;
/// Dimensionless curvature `(mean_neighbors - center) / step` below which wind scouring begins
/// on sharp convex ridge crests.
pub const RIDGE_CURV_START: f32 = -0.10;
/// Dimensionless curvature at/below which sharp exposed ridge crests are completely scoured
/// to bare rock.
pub const RIDGE_CURV_BARE: f32 = -0.45;
/// Maximum upward snowline shift (in blocks) from wind scouring on sharp convex ridge crests.
pub const RIDGE_SCOUR_SHIFT: f32 = 160.0;
/// Dimensionless curvature cap for concave gully/cirque snow drift accumulation.
pub const GULLY_CURV_CAP: f32 = 0.60;
/// Maximum downward snowline shift (in blocks) in deep concave gullies and cirques.
pub const GULLY_SNOW_SHIFT: f32 = 150.0;
/// Maximum extra steep-slope tolerance in sheltered concave alpine couloirs/gullies.
pub const GULLY_STEEP_BONUS: f32 = 0.08;
/// Absolute upper bound on steep-slope holding limit even in shady concave couloirs;
/// sheer cliffs steeper than this NEVER hold snow at any elevation.
pub const STEEP_SLOPE_MAX: f32 = 1.08;
/// Slope stencil step in blocks: `step.max(4)` for a one-block column.
pub const SLOPE_STEP: f64 = 4.0;

/// Local terrain geometry at a column from a symmetric 5-point stencil:
/// slope magnitude, solar aspect (north/south orientation), and dimensionless curvature
/// (convex ridge crest vs concave gully/cirque).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct TerrainGeom {
    /// Symmetric centered L2 gradient `sqrt((dh/dx)^2 + (dh/dz)^2)` (`>= 0`).
    pub slope: f32,
    /// Solar aspect in `[-1.0, 1.0]`: `n_z = -gz / sqrt(1 + gx^2 + gz^2)` where `-Z` is North
    /// and `+Z` is South. Positive = sunny south-facing slope (warmer, higher snowline),
    /// negative = shady north-facing slope (colder, lower snowline), `0.0` = flat or pure E/W.
    pub aspect: f32,
    /// Dimensionless local curvature `(mean_neighbors - center) / step`:
    /// negative = convex ridge crest / peak (wind-scoured),
    /// positive = concave gully / cirque / hollow (snow-trapping),
    /// `0.0` = planar slope or flat ground.
    pub curvature: f32,
}

impl TerrainGeom {
    /// Physically-grounded local moisture bias in `[-1.0, 1.0]` derived from solar aspect and
    /// topographic curvature:
    /// - Positive: shady north-facing slopes (`aspect < 0`) and concave hollows/swales
    ///   (`curvature > 0`) that retain moisture.
    /// - Negative: sunny south-facing slopes (`aspect > 0`) and convex spurs/knolls
    ///   (`curvature < 0`) that shed water and dry out faster.
    /// - Exactly `0.0` on flat or neutral planar E/W terrain (`aspect == 0 && curvature == 0`).
    #[must_use]
    #[inline]
    pub fn moisture_bias(self) -> f32 {
        let aspect_term = -self.aspect.clamp(-1.0, 1.0) * 0.45;
        let curv_term = (self.curvature / 0.35).clamp(-1.0, 1.0) * 0.55;
        (aspect_term + curv_term).clamp(-1.0, 1.0)
    }

    /// Physically-grounded rock-outcrop exposure score in `[0.0, 1.0]` combining local
    /// steepness and convex nose/spur curvature (where topsoil thins and bedrock pokes through).
    ///
    /// Returns `0.0` on flat or gentle non-convex ground (`slope <= 0.35 && curvature >= -0.06`).
    #[must_use]
    #[inline]
    pub fn outcrop_exposure(self) -> f32 {
        let slope_t = ((self.slope - 0.35) / 0.75).clamp(0.0, 1.0);
        let convex_t = ((-self.curvature - 0.06) / 0.30).clamp(0.0, 1.0);
        (0.65 * slope_t + 0.35 * convex_t).clamp(0.0, 1.0)
    }
}

/// Elevation-adaptive steep-slope limit: rises smoothly from [`STEEP_SLOPE`] (`0.75` at
/// `y <= SNOW_LINE`) to [`STEEP_SLOPE_HIGH`] (`1.00` at `y >= STEEP_HIGH_Y`), so high cold
/// alpine peaks hold snow on `37°–45°` snowfields while sheer `>45°` eroded cliffs stay
/// cleanly bare rock.
#[must_use]
#[inline]
pub fn steep_limit_at(height: f32) -> f32 {
    let t = ((height - SNOW_LINE) / (STEEP_HIGH_Y - SNOW_LINE)).clamp(0.0, 1.0);
    STEEP_SLOPE + t * (STEEP_SLOPE_HIGH - STEEP_SLOPE)
}

/// Fractional alpine-snow coverage `0..=1` for a column of `height` and `slope`.
///
/// A ramp, not a step: on gentle slopes (`<= SNOW_GENTLE_SLOPE`) it runs from [`SNOW_LINE`] to
/// [`SNOW_FULL`], so the midpoint at 1340 is coverage 0.5. As the slope rises toward
/// [`steep_limit_at(height)`] the ramp's start climbs toward [`SNOW_FULL`]. Steeper than that,
/// snow does not stick (`0.0`).
#[must_use]
#[inline]
pub fn snow_coverage(height: f32, slope: f32) -> f32 {
    let steep_limit = steep_limit_at(height);
    if slope > steep_limit {
        return 0.0;
    }
    let span = steep_limit - SNOW_GENTLE_SLOPE;
    let t = if span <= 0.0 {
        0.0
    } else {
        ((slope - SNOW_GENTLE_SLOPE) / span).clamp(0.0, 1.0)
    };
    let lo = SNOW_LINE + t * (SNOW_FULL - SNOW_LINE);
    let hi = SNOW_FULL;
    if hi <= lo {
        if height >= lo { 1.0 } else { 0.0 }
    } else {
        ((height - lo) / (hi - lo)).clamp(0.0, 1.0)
    }
}

/// Maximum downward snowline shift from `snowline_noise` (`2.0 * SNOWLINE_NOISE_AMP = 48.0`).
const MAX_WANDER: f32 = 2.0 * SNOWLINE_NOISE_AMP;
/// Maximum combined downward snowline shift in [`snow_coverage_geom`]:
/// `wander (48) + aspect (95) + gully (150) = 293.0` blocks.
/// Any column with `height <= SNOW_LINE - MAX_SNOWLINE_DROP` (`887.0`) at `temp_offset == 0.0`
/// is guaranteed `0.0` coverage regardless of geometry or `snowline_noise`.
const MAX_SNOWLINE_DROP: f32 = MAX_WANDER + ASPECT_SNOWLINE_SHIFT + GULLY_SNOW_SHIFT;

#[inline]
fn snow_ramp_bounds(slope: f32, steep_limit: f32) -> (f32, f32) {
    let span = steep_limit - SNOW_GENTLE_SLOPE;
    let t = if span <= 0.0 {
        0.0
    } else {
        ((slope - SNOW_GENTLE_SLOPE) / span).clamp(0.0, 1.0)
    };
    let lo = SNOW_LINE + t * (SNOW_FULL - SNOW_LINE);
    let hi = (lo + 48.0).max(SNOW_FULL);
    (lo, hi)
}

/// Shared smooth elevation + steep-edge snow ramp used by [`snow_coverage_at`] and
/// [`snow_coverage_geom`]. Preserves a minimum 48-block vertical transition band and feathers
/// smoothly over the final `0.06` of slope before `steep_limit` to prevent hard binary steps
/// on 38–45° rock faces.
#[inline]
fn snow_ramp(eff_height: f32, slope: f32, steep_limit: f32) -> f32 {
    let (lo, hi) = snow_ramp_bounds(slope, steep_limit);
    let elev_cov = ((eff_height - lo) / (hi - lo)).clamp(0.0, 1.0);
    let slope_fade = ((steep_limit - slope) / 0.06).clamp(0.0, 1.0);
    elev_cov * slope_fade
}

/// Fractional alpine-snow coverage `0..=1` at world column `(x, z)` with natural multi-scale
/// elevation wander ([`snowline_noise`]) and optional climate offset `temp_offset` (in blocks:
/// positive = warmer/higher snowline, negative = colder/lower snowline).
///
/// Uses the true `height` for [`steep_limit_at`] so sheer cliffs (`slope > STEEP_SLOPE_HIGH`)
/// are strictly `0.0` everywhere.
#[must_use]
#[inline]
pub fn snow_coverage_at(height: f32, slope: f32, x: i32, z: i32, temp_offset: f32) -> f32 {
    let steep_limit = steep_limit_at(height);
    if slope > steep_limit {
        return 0.0;
    }
    let (lo, hi) = snow_ramp_bounds(slope, steep_limit);
    let eff_no_wander = height - temp_offset;
    if eff_no_wander + MAX_WANDER < lo - 1.0 {
        return 0.0;
    }
    if eff_no_wander - MAX_WANDER > hi + 1.0 {
        return ((steep_limit - slope) / 0.06).clamp(0.0, 1.0);
    }
    let wander = snowline_noise(f64::from(x), f64::from(z)) * SNOWLINE_NOISE_AMP;
    let eff_height = height - wander - temp_offset;
    snow_ramp(eff_height, slope, steep_limit)
}

/// Fractional alpine-snow coverage `0..=1` at world column `(x, z)` incorporating:
/// - **Aspect-based snowlines**: shady north-facing slopes (`geom.aspect < 0`) hold snow lower;
///   sunny south-facing slopes (`geom.aspect > 0`) melt higher.
/// - **Wind-scoured ridge crests**: sharp convex crests (`geom.curvature < RIDGE_CURV_START`)
///   lose snow to wind scour and expose bare rock.
/// - **Concave gully/cirque accumulation**: concave hollows (`geom.curvature > 0`) trap
///   wind-drifted snow lower and on slightly steeper couloir walls.
/// - **Multi-scale snowline elevation wander** ([`snowline_noise`]) and optional climate
///   `temp_offset` (in blocks: positive = warmer/higher snowline, negative = colder/lower).
///
/// Reduces identically to [`snow_coverage_at`] when `geom.aspect == 0.0` and `geom.curvature == 0.0`.
#[must_use]
#[inline]
pub fn snow_coverage_geom(height: f32, geom: TerrainGeom, x: i32, z: i32, temp_offset: f32) -> f32 {
    let aspect = geom.aspect.clamp(-1.0, 1.0);
    let gully_t = (geom.curvature / GULLY_CURV_CAP).clamp(0.0, 1.0);
    let ridge_scour_t = ((RIDGE_CURV_START - geom.curvature)
        / (RIDGE_CURV_START - RIDGE_CURV_BARE))
        .clamp(0.0, 1.0);
    let steep_limit = (steep_limit_at(height) - aspect * ASPECT_STEEP_BONUS
        + gully_t * GULLY_STEEP_BONUS
        - ridge_scour_t * 0.35)
        .clamp(0.25, STEEP_SLOPE_MAX);
    if geom.slope > steep_limit || ridge_scour_t >= 1.0 {
        return 0.0;
    }

    let aspect_shift = aspect * ASPECT_SNOWLINE_SHIFT;
    let gully_shift = -gully_t * GULLY_SNOW_SHIFT;
    let ridge_shift = ridge_scour_t * RIDGE_SCOUR_SHIFT;
    let (lo, hi) = snow_ramp_bounds(geom.slope, steep_limit);
    let eff_no_wander = height - temp_offset - aspect_shift - gully_shift - ridge_shift;
    if eff_no_wander + MAX_WANDER < lo - 1.0 {
        return 0.0;
    }
    let scour_keep = 1.0 - ridge_scour_t * ridge_scour_t;
    if eff_no_wander - MAX_WANDER > hi + 1.0 {
        let slope_fade = ((steep_limit - geom.slope) / 0.06).clamp(0.0, 1.0);
        return (slope_fade * scour_keep).clamp(0.0, 1.0);
    }
    let wander = snowline_noise(f64::from(x), f64::from(z)) * SNOWLINE_NOISE_AMP;
    let eff_height = height - wander - temp_offset - aspect_shift - gully_shift - ridge_shift;
    let base = snow_ramp(eff_height, geom.slope, steep_limit);
    (base * scour_keep).clamp(0.0, 1.0)
}

/// Symmetric centered L2 gradient `sqrt((dh/dx)^2 + (dh/dz)^2)` of an arbitrary height function
/// at integer block `(x, z)` over `±step` blocks. Zero directional bias.
#[must_use]
#[inline]
pub fn height_slope(mut height_at: impl FnMut(i32, i32) -> f32, x: i32, z: i32, step: i32) -> f32 {
    let step = step.max(1);
    let hx = height_at(x + step, z) - height_at(x - step, z);
    let hz = height_at(x, z + step) - height_at(x, z - step);
    hx.hypot(hz) / (2.0 * step as f32)
}

/// Symmetric 5-point [`TerrainGeom`] (slope, solar aspect, and dimensionless curvature) of an
/// arbitrary height function at integer block `(x, z)` over `±step` blocks.
///
/// Zero directional bias, zero chunk/tile seams, and exact `0.0` curvature on planar slopes.
#[must_use]
#[inline]
pub fn height_geom(
    mut height_at: impl FnMut(i32, i32) -> f32,
    x: i32,
    z: i32,
    step: i32,
) -> TerrainGeom {
    let step = step.max(1);
    let s = step as f32;
    let hc = height_at(x, z);
    let hxp = height_at(x + step, z);
    let hxm = height_at(x - step, z);
    let hzp = height_at(x, z + step);
    let hzm = height_at(x, z - step);
    let gx = (hxp - hxm) / (2.0 * s);
    let gz = (hzp - hzm) / (2.0 * s);
    let slope = gx.hypot(gz);
    // Outward unit normal is (-gx, 1, -gz) / sqrt(1 + gx^2 + gz^2).
    // In Minecraft (-Z = North, +Z = South), its South component is -gz / norm:
    //   south-facing slope (gz < 0) => aspect > 0 (sunny/warm, higher snowline)
    //   north-facing slope (gz > 0) => aspect < 0 (shady/cold, lower snowline)
    let norm = (1.0 + gx * gx + gz * gz).sqrt();
    let aspect = (-gz / norm).clamp(-1.0, 1.0);
    let mean_nbr = 0.25 * (hxp + hxm + hzp + hzm);
    let curvature = (mean_nbr - hc) / s;
    TerrainGeom {
        slope,
        aspect,
        curvature,
    }
}

/// Symmetric centered L2 gradient of the raw macro field at `(x, z)` over `±step` blocks.
///
/// `_here` is retained for signature compatibility; centered differencing does not depend on
/// the centre sample and eliminates the old one-sided `+x/+z` directional bias.
///
/// Prefer [`eroded_slope`] or [`final_slope`] whenever [`KeenisErosion`] is available.
#[must_use]
#[inline]
pub fn slope(field: &KeenisField, x: f64, z: f64, step: f64, _here: f32) -> f32 {
    let hx = field.sample_column(x + step, z).height - field.sample_column(x - step, z).height;
    let hz = field.sample_column(x, z + step).height - field.sample_column(x, z - step).height;
    hx.hypot(hz) / (2.0 * step as f32)
}

/// Symmetric centered L2 gradient of the CNN-eroded height (`eroded_height_at`) at `(x, z)`
/// over `±step` blocks.
#[must_use]
#[inline]
pub fn eroded_slope(erosion: &KeenisErosion, x: i32, z: i32, step: i32) -> f32 {
    height_slope(|px, pz| erosion.eroded_height_at(px, pz), x, z, step)
}

/// Symmetric centered L2 gradient of the true final post-hydro, post-CNN height
/// ([`final_height_at`]) at `(x, z)` over `±step` blocks.
#[must_use]
#[inline]
pub fn final_slope(erosion: &KeenisErosion, x: i32, z: i32, step: i32) -> f32 {
    height_slope(|px, pz| final_height_at(erosion, px, pz), x, z, step)
}

/// Symmetric [`TerrainGeom`] (slope, solar aspect, curvature) of the raw macro field at
/// `(x, z)` over `±step` blocks.
#[must_use]
#[inline]
pub fn field_geom(field: &KeenisField, x: i32, z: i32, step: i32) -> TerrainGeom {
    height_geom(
        |px, pz| field.sample_column(f64::from(px), f64::from(pz)).height,
        x,
        z,
        step,
    )
}

/// Two-scale symmetric [`TerrainGeom`] blending a fine `±fine_step` stencil (crisp cliff slope,
/// knife-edge aretes, narrow couloirs) with a coarse `±coarse_step` stencil (micro-relief-free
/// solar aspect, broad wind-scoured crests, and 40–100b glacial cirque bowls).
///
/// Exact on planar slopes, zero directional bias, and zero chunk/tile seams.
#[must_use]
#[inline]
pub fn height_geom_multiscale(
    mut height_at: impl FnMut(i32, i32) -> f32,
    x: i32,
    z: i32,
    fine_step: i32,
    coarse_step: i32,
) -> TerrainGeom {
    let f = fine_step.max(1);
    let c = coarse_step.max(f);
    let hc = height_at(x, z);

    let sf = f as f32;
    let fxp = height_at(x + f, z);
    let fxm = height_at(x - f, z);
    let fzp = height_at(x, z + f);
    let fzm = height_at(x, z - f);
    let fgx = (fxp - fxm) / (2.0 * sf);
    let fgz = (fzp - fzm) / (2.0 * sf);
    let slope = fgx.hypot(fgz);
    let fnorm = (1.0 + fgx * fgx + fgz * fgz).sqrt();
    let faspect = (-fgz / fnorm).clamp(-1.0, 1.0);
    let fcurv = (0.25 * (fxp + fxm + fzp + fzm) - hc) / sf;

    if c == f {
        return TerrainGeom {
            slope,
            aspect: faspect,
            curvature: fcurv,
        };
    }

    let sc = c as f32;
    let cxp = height_at(x + c, z);
    let cxm = height_at(x - c, z);
    let czp = height_at(x, z + c);
    let czm = height_at(x, z - c);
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

/// Symmetric [`TerrainGeom`] (slope, solar aspect, curvature) of the CNN-eroded height
/// (`eroded_height_at`) at `(x, z)` using a two-scale `(step, 3*step)` stencil.
#[must_use]
#[inline]
pub fn eroded_geom(erosion: &KeenisErosion, x: i32, z: i32, step: i32) -> TerrainGeom {
    let f = step.max(1);
    height_geom_multiscale(|px, pz| erosion.eroded_height_at(px, pz), x, z, f, f * 3)
}

/// Symmetric [`TerrainGeom`] (slope, solar aspect, curvature) of the true final post-hydro,
/// post-CNN height ([`final_height_at`]) at `(x, z)` using a two-scale `(step, 3*step)` stencil.
#[must_use]
#[inline]
pub fn final_geom(erosion: &KeenisErosion, x: i32, z: i32, step: i32) -> TerrainGeom {
    let f = step.max(1);
    height_geom_multiscale(|px, pz| final_height_at(erosion, px, pz), x, z, f, f * 3)
}

/// Alpine coverage at column `(x, z)` for a top block at `height` using the **true final
/// post-hydro, post-CNN eroded geometry** (slope, solar aspect, ridge/gully curvature) and
/// natural snowline elevation wander.
#[must_use]
#[inline]
pub fn column_coverage_eroded(erosion: &KeenisErosion, x: i32, z: i32, height: i32) -> f32 {
    let h = height as f32;
    if h <= SNOW_LINE - MAX_SNOWLINE_DROP - 1.0 {
        return 0.0;
    }
    let g = final_geom(erosion, x, z, SLOPE_STEP as i32);
    snow_coverage_geom(h, g, x, z, 0.0)
}

/// Like [`column_coverage_eroded`], with an additional climate `temp_offset` (in blocks:
/// positive = warmer/higher snowline, negative = colder/lower snowline).
#[must_use]
#[inline]
pub fn column_coverage_eroded_climate(
    erosion: &KeenisErosion,
    x: i32,
    z: i32,
    height: i32,
    temp_offset: f32,
) -> f32 {
    let h = height as f32;
    if h - temp_offset <= SNOW_LINE - MAX_SNOWLINE_DROP - 1.0 {
        return 0.0;
    }
    let g = final_geom(erosion, x, z, SLOPE_STEP as i32);
    snow_coverage_geom(h, g, x, z, temp_offset)
}

/// Whether the top block at `(x, height, z)` is alpine snow, evaluated on the true final
/// post-hydro, post-CNN eroded slope.
#[must_use]
#[inline]
pub fn column_snows_eroded(erosion: &KeenisErosion, x: i32, z: i32, height: i32) -> bool {
    cell_snows(column_coverage_eroded(erosion, x, z, height), x, z, 1)
}

/// Like [`column_snows_eroded`], with a climate `temp_offset` (in blocks).
#[must_use]
#[inline]
pub fn column_snows_eroded_climate(
    erosion: &KeenisErosion,
    x: i32,
    z: i32,
    height: i32,
    temp_offset: f32,
) -> bool {
    cell_snows(
        column_coverage_eroded_climate(erosion, x, z, height, temp_offset),
        x,
        z,
        1,
    )
}

/// Alpine coverage at column (`x`, `z`) for a top block at `height` using the raw macro field
/// geometry (symmetric centered slope, solar aspect, and ridge/gully curvature).
///
/// Prefer [`column_coverage_eroded`] whenever [`KeenisErosion`] is available so snow respects
/// CNN-eroded and hydro-carved cliffs, ridges, and gullies.
#[must_use]
#[inline]
pub fn column_coverage(field: &KeenisField, x: i32, z: i32, height: i32) -> f32 {
    let g = field_geom(field, x, z, SLOPE_STEP as i32);
    snow_coverage_geom(height as f32, g, x, z, 0.0)
}

/// Whether the top block at (`x`, `height`, `z`) is alpine snow (raw macro field slope).
///
/// Prefer [`column_snows_eroded`] whenever [`KeenisErosion`] is available.
#[must_use]
#[inline]
pub fn column_snows(field: &KeenisField, x: i32, z: i32, height: i32) -> bool {
    cell_snows(column_coverage(field, x, z, height), x, z, 1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn coverage_ramp() {
        // The ramp itself: gentle slopes go 0 at 1180, 0.5 at 1340, 1 at 1500.
        assert_eq!(snow_coverage(1180.0, 0.25), 0.0);
        assert!((snow_coverage(1340.0, 0.25) - 0.5).abs() < 1e-5);
        assert_eq!(snow_coverage(1500.0, 0.25), 1.0);
        assert_eq!(snow_coverage(1179.0, 0.25), 0.0);
        // Sheer >45 deg cliffs NEVER hold snow at any elevation.
        assert_eq!(snow_coverage(1600.0, 1.05), 0.0);
        assert_eq!(snow_coverage(1850.0, 1.01), 0.0);
        // Elevation-adaptive steep limit: 0.85 is bare rock at low snowline, snow on high peaks.
        assert_eq!(snow_coverage(1250.0, 0.85), 0.0);
        assert!(snow_coverage(1650.0, 0.85) > 0.5);
    }

    #[test]
    fn slope_is_symmetric() {
        // A linear ramp in +x and -x must produce identical slopes.
        let s_pos = height_slope(|x, _| 100.0 + 0.8 * x as f32, 0, 0, 4);
        let s_neg = height_slope(|x, _| 100.0 - 0.8 * x as f32, 0, 0, 4);
        assert!((s_pos - 0.8).abs() < 1e-5);
        assert!((s_pos - s_neg).abs() < 1e-6);
        // Diagonal 45 deg ramp gives L2 norm sqrt(0.6^2 + 0.8^2) = 1.0.
        let s_diag = height_slope(|x, z| 100.0 + 0.6 * x as f32 + 0.8 * z as f32, 0, 0, 4);
        assert!((s_diag - 1.0).abs() < 1e-5);
    }

    #[test]
    fn column_snows_matches_its_parts() {
        let f = KeenisField::new(42069);
        for &(x, z) in &[(0, 0), (100, 200), (-7000, 5000), (3000, -3000)] {
            for h in [100, 1200, 1340, 1600] {
                let c = column_coverage(&f, x, z, h);
                assert_eq!(column_snows(&f, x, z, h), cell_snows(c, x, z, 1));
                assert!((0.0..=1.0).contains(&c));
            }
        }
    }

    #[test]
    fn snow_coverage_geom_matches_snow_coverage_at_on_neutral_geom() {
        for &(x, z) in &[(0, 0), (512, -768), (-3000, 4200)] {
            for &h in &[1100.0, 1250.0, 1340.0, 1480.0, 1650.0] {
                for &s in &[0.0, 0.3, 0.6, 0.85, 1.1] {
                    let g = TerrainGeom {
                        slope: s,
                        aspect: 0.0,
                        curvature: 0.0,
                    };
                    let a = snow_coverage_at(h, s, x, z, 0.0);
                    let b = snow_coverage_geom(h, g, x, z, 0.0);
                    assert_eq!(a.to_bits(), b.to_bits(), "({x},{z}) h={h} s={s}");
                }
            }
        }
    }

    #[test]
    fn aspect_snowline_north_lower_than_south() {
        // Planar slopes of gradient 0.6 in all 4 cardinal directions.
        // North-facing drops toward -Z => dh/dz = +0.6 => aspect < 0 (shady/cold).
        let north = height_geom(|_, z| 1320.0 + 0.6 * z as f32, 0, 0, 4);
        // South-facing drops toward +Z => dh/dz = -0.6 => aspect > 0 (sunny/warm).
        let south = height_geom(|_, z| 1320.0 - 0.6 * z as f32, 0, 0, 4);
        let east = height_geom(|x, _| 1320.0 - 0.6 * x as f32, 0, 0, 4);
        let west = height_geom(|x, _| 1320.0 + 0.6 * x as f32, 0, 0, 4);

        for g in [north, south, east, west] {
            assert!((g.slope - 0.6).abs() < 1e-5, "slope={}", g.slope);
            assert!(g.curvature.abs() < 1e-5, "curv={}", g.curvature);
        }
        assert!(north.aspect < -0.5, "north aspect={}", north.aspect);
        assert!(south.aspect > 0.5, "south aspect={}", south.aspect);
        assert!((north.aspect + south.aspect).abs() < 1e-6);
        assert!(east.aspect.abs() < 1e-6);
        assert!(west.aspect.abs() < 1e-6);

        let cov_n = snow_coverage_geom(1340.0, north, 0, 0, 0.0);
        let cov_e = snow_coverage_geom(1340.0, east, 0, 0, 0.0);
        let cov_s = snow_coverage_geom(1340.0, south, 0, 0, 0.0);
        assert!(
            cov_n > cov_e + 0.10 && cov_e > cov_s + 0.10,
            "expected N > E > S snow coverage, got N={cov_n:.3} E={cov_e:.3} S={cov_s:.3}"
        );
    }

    #[test]
    fn ridge_crest_wind_scour_exposes_rock() {
        // Knife-edge ridge crest along X: h = 1600 - 0.9 * |z|.
        let sharp_ridge = height_geom(|_, z| 1600.0 - 0.9 * (z as f32).abs(), 0, 0, 4);
        assert!(
            sharp_ridge.curvature <= RIDGE_CURV_BARE + 1e-5,
            "curv={}",
            sharp_ridge.curvature
        );
        assert_eq!(
            snow_coverage_geom(1600.0, sharp_ridge, 0, 0, 0.0),
            0.0,
            "sharp ridge crest must be wind-scoured to bare rock"
        );

        // Sharp peak/horn: h = 1800 - 0.7 * (|x| + |z|).
        let horn = height_geom(
            |x, z| 1800.0 - 0.7 * ((x as f32).abs() + (z as f32).abs()),
            0,
            0,
            4,
        );
        assert_eq!(snow_coverage_geom(1800.0, horn, 0, 0, 0.0), 0.0);

        // Gentle broad dome: not scoured.
        let dome = height_geom(|_, z| 1600.0 - 0.05 * (z as f32).abs(), 0, 0, 4);
        assert!(dome.curvature > RIDGE_CURV_START);
        assert_eq!(snow_coverage_geom(1600.0, dome, 0, 0, 0.0), 1.0);
    }

    #[test]
    fn concave_gully_and_cirque_accumulate_snow() {
        let flat = TerrainGeom {
            slope: 0.0,
            aspect: 0.0,
            curvature: 0.0,
        };
        // Concave gully floor: h = 1140 + 0.6 * |x| => curvature = +0.30.
        let gully = height_geom(|x, _| 1140.0 + 0.6 * (x as f32).abs(), 0, 0, 4);
        assert!(gully.curvature > 0.25, "gully curv={}", gully.curvature);
        // Concave cirque bowl: h = 1140 + 0.45 * (|x| + |z|) => curvature = +0.45.
        let cirque = height_geom(
            |x, z| 1140.0 + 0.45 * ((x as f32).abs() + (z as f32).abs()),
            0,
            0,
            4,
        );
        assert!(cirque.curvature > gully.curvature);

        let c_flat = snow_coverage_geom(1160.0, flat, 0, 0, 0.0);
        let c_gully = snow_coverage_geom(1160.0, gully, 0, 0, 0.0);
        let c_cirque = snow_coverage_geom(1160.0, cirque, 0, 0, 0.0);
        assert!(
            c_cirque > c_gully && c_gully > c_flat,
            "expected cirque > gully > flat, got cirque={c_cirque:.3} gully={c_gully:.3} flat={c_flat:.3}"
        );

        // Sheer vertical cliff NEVER holds snow even in a shady north-facing concave couloir.
        let sheer = TerrainGeom {
            slope: 1.20,
            aspect: -0.9,
            curvature: 0.6,
        };
        assert_eq!(snow_coverage_geom(1850.0, sheer, 0, 0, 0.0), 0.0);
    }

    #[test]
    fn final_geom_is_finite_and_seam_free_across_chunk_borders() {
        let erosion = KeenisErosion::new(crate::seeds::terrain_seed(42069));
        // Walk across chunk/macro-tile borders (x = 14..19, 62..67) in mountain territory.
        for x in [14, 15, 16, 17, 62, 63, 64, 65] {
            let g = final_geom(&erosion, x, 3000, SLOPE_STEP as i32);
            assert!(g.slope.is_finite() && g.slope >= 0.0);
            assert!(g.aspect.is_finite() && (-1.0..=1.0).contains(&g.aspect));
            assert!(g.curvature.is_finite());
            let h = final_height_at(&erosion, x, 3000).floor() as i32;
            let cov = column_coverage_eroded(&erosion, x, 3000, h);
            assert!((0.0..=1.0).contains(&cov));
        }
    }

    #[test]
    fn fast_path_matches_snow_ramp_near_steep_limit() {
        // Reference un-short-circuited evaluation of `snow_coverage_at` and `snow_coverage_geom`.
        for h_i in (800..=2200).step_by(25) {
            let height = h_i as f32;
            let base_lim = steep_limit_at(height);
            for s_idx in 0..=20 {
                let slope = (base_lim - 0.08 + 0.005 * s_idx as f32).max(0.0);
                for &(x, z) in &[(0, 0), (1234, -5678), (3008, -3008)] {
                    let got = snow_coverage_at(height, slope, x, z, 0.0);
                    let expected = if slope > base_lim {
                        0.0
                    } else {
                        let wander = snowline_noise(f64::from(x), f64::from(z)) * SNOWLINE_NOISE_AMP;
                        let eff_height = height - wander;
                        snow_ramp(eff_height, slope, base_lim)
                    };
                    assert_eq!(
                        got.to_bits(),
                        expected.to_bits(),
                        "snow_coverage_at mismatch at h={height} slope={slope} ({x},{z})"
                    );

                    let geom = TerrainGeom {
                        slope,
                        aspect: -0.4,
                        curvature: 0.12,
                    };
                    let got_g = snow_coverage_geom(height, geom, x, z, 0.0);
                    let aspect = geom.aspect.clamp(-1.0, 1.0);
                    let gully_t = (geom.curvature / GULLY_CURV_CAP).clamp(0.0, 1.0);
                    let ridge_scour_t = ((RIDGE_CURV_START - geom.curvature)
                        / (RIDGE_CURV_START - RIDGE_CURV_BARE))
                        .clamp(0.0, 1.0);
                    let lim_g = (steep_limit_at(height) - aspect * ASPECT_STEEP_BONUS
                        + gully_t * GULLY_STEEP_BONUS
                        - ridge_scour_t * 0.35)
                        .clamp(0.25, STEEP_SLOPE_MAX);
                    let expected_g = if geom.slope > lim_g || ridge_scour_t >= 1.0 {
                        0.0
                    } else {
                        let wander = snowline_noise(f64::from(x), f64::from(z)) * SNOWLINE_NOISE_AMP;
                        let eff_h = height
                            - wander
                            - aspect * ASPECT_SNOWLINE_SHIFT
                            - (-gully_t * GULLY_SNOW_SHIFT)
                            - ridge_scour_t * RIDGE_SCOUR_SHIFT;
                        let base = snow_ramp(eff_h, geom.slope, lim_g);
                        (base * (1.0 - ridge_scour_t * ridge_scour_t)).clamp(0.0, 1.0)
                    };
                    assert_eq!(
                        got_g.to_bits(),
                        expected_g.to_bits(),
                        "snow_coverage_geom mismatch at h={height} slope={slope} ({x},{z})"
                    );
                }
            }
        }
    }

    #[test]
    fn terrain_geom_moisture_and_exposure_are_physically_ordered() {
        let flat = TerrainGeom::default();
        assert_eq!(flat.moisture_bias(), 0.0);
        assert_eq!(flat.outcrop_exposure(), 0.0);

        let north_hollow = TerrainGeom {
            slope: 0.35,
            aspect: -0.6,
            curvature: 0.25,
        };
        let south_spur = TerrainGeom {
            slope: 0.85,
            aspect: 0.6,
            curvature: -0.30,
        };
        assert!(north_hollow.moisture_bias() > 0.5);
        assert!(south_spur.moisture_bias() < -0.5);
        assert!(south_spur.outcrop_exposure() > 0.65);
        assert!(north_hollow.outcrop_exposure() < 0.05);
    }

    #[test]
    fn multiscale_geom_captures_cirques_and_suppresses_micro_bump_scour() {
        let planar = height_geom_multiscale(|x, z| 1300.0 + 0.3 * x as f32 - 0.5 * z as f32, 0, 0, 4, 12);
        let fine = height_geom(|x, z| 1300.0 + 0.3 * x as f32 - 0.5 * z as f32, 0, 0, 4);
        assert!((planar.slope - fine.slope).abs() < 1e-5);
        assert!((planar.aspect - fine.aspect).abs() < 1e-5);
        assert!(planar.curvature.abs() < 1e-5);

        let cirque_fine = height_geom(|x, z| 1180.0 + 0.004 * (x * x + z * z) as f32, 0, 0, 4);
        let cirque_ms =
            height_geom_multiscale(|x, z| 1180.0 + 0.004 * (x * x + z * z) as f32, 0, 0, 4, 12);
        assert!(
            cirque_ms.curvature > 2.0 * cirque_fine.curvature,
            "expected multiscale cirque curv > 2x fine: ms={} fine={}",
            cirque_ms.curvature,
            cirque_fine.curvature
        );

        let bump_fn = |x: i32, z: i32| if x == 0 && z == 0 { 1450.8 } else { 1450.0 };
        let bump_fine = height_geom(bump_fn, 0, 0, 4);
        let bump_ms = height_geom_multiscale(bump_fn, 0, 0, 4, 12);
        assert!(bump_fine.curvature < RIDGE_CURV_START);
        assert!(
            bump_ms.curvature > bump_fine.curvature * 0.65,
            "expected multiscale to damp isolated micro-bump: ms={} fine={}",
            bump_ms.curvature,
            bump_fine.curvature
        );

        let lim = steep_limit_at(1600.0);
        let c_mid = snow_coverage_at(1600.0, lim - 0.05, 0, 0, 0.0);
        let c_near = snow_coverage_at(1600.0, lim - 0.01, 0, 0, 0.0);
        let c_over = snow_coverage_at(1600.0, lim + 0.01, 0, 0, 0.0);
        assert!(c_mid > c_near && c_near > 0.0 && c_over == 0.0);
    }
}
