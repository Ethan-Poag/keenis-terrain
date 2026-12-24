// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ethan Poag.
//! World-coordinate Kinoshita meanders and abandoned oxbow cutoffs (Hydro v2.1).
//!
//! Pure deterministic evaluation from world coordinates `(wx, wz)` and reach seed so that
//! adjacent super-tiles and chunks agree to `0.000 m` on meander centerlines.
//!
//! Uses [`crate::hash::det_sin`] and [`crate::hash::value2`] (no libm transcendentals) for
//! cross-platform x86/ARM64 bit-exact parity.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::cast_lossless
)]

use crate::hash::{det_sin, mix64, unit, value2};

/// Default Kinoshita meander wavelength in meters (`winner-v2`: ~195 m, `lambda/W ~ 10-16`).
pub const KINOSHITA_WAVELENGTH_M: f64 = 195.0;

/// Third-harmonic Kinoshita asymmetry skew amplitude (`+0.24 * sin(3 * theta + 0.45)`).
pub const KINOSHITA_SKEW_AMP: f64 = 0.24;

/// Third-harmonic Kinoshita phase lag in radians.
pub const KINOSHITA_SKEW_PHASE: f64 = 0.45;

/// Steep-reach slope threshold above which meander amplitude tapers strictly to 0.
pub const ALPINE_SLOPE_CUTOFF: f64 = 0.08;

pub use crate::hydro_v21::MeanderReachSpec;

/// Deterministic abandoned crescentic oxbow lake along a meandering reach.
#[derive(Clone, Copy, Debug)]
pub struct OxbowCutoff {
    /// World X center of the oxbow crescent.
    pub center_x: f64,
    /// World Z center of the oxbow crescent.
    pub center_z: f64,
    /// Arc radius in blocks/meters.
    pub radius: f64,
    /// Outward-pointing orientation angle in radians.
    pub angle_rad: f64,
    /// Peak channel half-width of the crescent in blocks/meters.
    pub half_width: f64,
    /// Channel depth below oxbow water surface.
    pub depth: f32,
    /// Lateral side (`+1.0` or `-1.0`) relative to reach normal.
    pub side: f64,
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

/// 2-octave deterministic world-coordinate fBm in `[-1, 1]` using `crate::hash::value2`.
#[inline]
fn world_fbm2(seed: u64, salt: u64, wx: f64, wz: f64, freq: f64) -> f64 {
    let v0 = f64::from(value2(seed, salt, wx * freq, wz * freq));
    let v1 = f64::from(value2(
        seed,
        salt.wrapping_add(1),
        wx * freq * 2.0,
        wz * freq * 2.0,
    ));
    (v0 + 0.5 * v1) / 1.5
}

/// Deterministic `[0, 1)` hash from integer cell `(gx, gz)`, salt, and world seed.
#[inline]
fn world_cell_rand(gx: i64, gz: i64, salt: u64, seed: u64) -> f64 {
    let mut h = seed ^ salt.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    h = mix64(h ^ (gx as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9));
    h = mix64(h ^ (gz as u64).wrapping_mul(0x94D0_49BB_1331_11EB));
    f64::from(unit(h))
}

/// Endpoint-pinned (`mob(0) = mob(1) = 0`), world-coordinate Kinoshita asymmetric meander offset.
///
/// Returns `(dx, dz)` lateral displacement in world meters.
/// - Returns `(0.0, 0.0)` identically at `s_frac <= 0.0` or `s_frac >= 1.0`.
/// - Tapers strictly to `(0.0, 0.0)` for steep alpine reaches (`spec.slope >= 0.08`).
/// - Clamps lateral displacement to valley-floor width so surrounding uplands are untouched.
/// - Pure deterministic function of `(spec, s_frac, wx, wz)` so adjacent chunks/super-tiles
///   agree to `0.000 m`.
#[must_use]
pub fn kinoshita_offset(spec: &MeanderReachSpec, s_frac: f64, wx: f64, wz: f64) -> (f64, f64) {
    if !(s_frac > 0.0 && s_frac < 1.0) {
        return (0.0, 0.0);
    }

    let slope = spec.slope.abs();
    if slope >= ALPINE_SLOPE_CUTOFF {
        return (0.0, 0.0);
    }

    let rdx = spec.x1 - spec.x0;
    let rdz = spec.z1 - spec.z0;
    let reach_len = (rdx * rdx + rdz * rdz).sqrt();
    if reach_len < 1e-6 || spec.width <= 0.0 {
        return (0.0, 0.0);
    }

    // Unit tangent along reach and perpendicular normal.
    let tx = rdx / reach_len;
    let tz = rdz / reach_len;
    let nx = -tz;
    let nz = tx;

    // Endpoint-pinned mobility envelope: mob(0) = mob(1) = 0, C1 smooth, flat ~1.0 in interior.
    let mob = smoothstep(0.0, 0.12, s_frac) * smoothstep(0.0, 0.12, 1.0 - s_frac);

    // Slope taper: full amplitude on lowland alluvial reaches (<= 0.025), 0 at >= 0.08.
    let slope_taper = 1.0 - smoothstep(0.025, ALPINE_SLOPE_CUTOFF, slope);

    // Pure world-coordinate projection along reach direction so wavelength is ~195 m
    // regardless of reach heading and 100% invariant to tile/chunk boundaries.
    let world_proj = wx * tx + wz * tz;
    let n_mod = world_fbm2(spec.seed, 551, wx, wz, 1.0 / 340.0);
    let theta_k = (std::f64::consts::TAU / KINOSHITA_WAVELENGTH_M) * world_proj + 0.45 * n_mod;

    // Kinoshita asymmetric meander wave: sin(theta) + 0.24 * sin(3 * theta + 0.45).
    let s1 = f64::from(det_sin(theta_k as f32));
    let s3 = f64::from(det_sin((3.0 * theta_k + KINOSHITA_SKEW_PHASE) as f32));
    let kinoshita_wave = s1 + KINOSHITA_SKEW_AMP * s3;

    // Amplitude scaled from channel width and clamped strictly to valley-floor corridor half-width
    // so uplands remain untouched. Target lowland sinuosity in [1.20, 1.65] (Earth ~ 1.35).
    let raw_amp = (1.85 * spec.width).clamp(18.0, 42.0);
    let max_valley_lat = (spec.width * 2.5).max(20.0);
    let lat_unclamped = raw_amp * mob * slope_taper * kinoshita_wave;
    let lat = lat_unclamped.clamp(-max_valley_lat, max_valley_lat);

    (nx * lat, nz * lat)
}

/// Applies continuous chain-level Kinoshita meanders along a river polyline (no per-44m
/// Voronoi-edge pinning!).
///
/// - Smooths chain tangents with a 1D Gaussian pass along the polyline.
/// - Evaluates continuous world-coordinate Kinoshita phase (`lam = 195 m`,
///   `sin(theta) + 0.24 * sin(3 * theta + 0.45)`) with amplitude `38..68 m` tapered by
///   discharge, slope `[0.04, 0.14]`, endpoint proximity, delta apices, and valley walls.
/// - Gaussian-smooths `lat_offset` along the chain so transitions are C^2 smooth.
#[allow(clippy::too_many_arguments)]
pub fn apply_chain_kinoshita_meanders<F>(
    fx: &mut [f64],
    fz: &mut [f64],
    fwz: &[f64],
    fq: &[f64],
    fsl: &[f64],
    freg: &[crate::hydro_v21::tier0_voronoi::ReachKind],
    q_thresh: f64,
    seed: u64,
    delta_apices: &[(f64, f64)],
    sample_fn: &F,
) where
    F: Fn(f64, f64) -> (f64, f64, f64),
{
    use crate::hydro_v21::tier0_voronoi::ReachKind;

    let m = fx.len();
    if m < 5 {
        return;
    }

    // 1. Compute cumulative arc length and raw tangents along chain
    let mut arc = vec![0.0f64; m];
    for i in 1..m {
        arc[i] = arc[i - 1] + (fx[i] - fx[i - 1]).hypot(fz[i] - fz[i - 1]);
    }
    let total_len = arc[m - 1];
    if total_len < 45.0 {
        return;
    }

    let mut ux = vec![0.0f64; m];
    let mut uz = vec![0.0f64; m];
    for i in 0..m {
        let i0 = i.saturating_sub(1);
        let i1 = (i + 1).min(m - 1);
        let dx = fx[i1] - fx[i0];
        let dz = fz[i1] - fz[i0];
        let d = dx.hypot(dz).max(1e-6);
        ux[i] = dx / d;
        uz[i] = dz / d;
    }

    // 2. 1D Gaussian smooth tangents (3 passes of [1, 4, 6, 4, 1] / 16)
    let smooth_1d = |arr: &mut [f64], passes: usize| {
        let n = arr.len();
        let mut tmp = vec![0.0f64; n];
        for _ in 0..passes {
            for i in 0..n {
                let im2 = i.saturating_sub(2);
                let im1 = i.saturating_sub(1);
                let ip1 = (i + 1).min(n - 1);
                let ip2 = (i + 2).min(n - 1);
                tmp[i] = (arr[im2] + 4.0 * arr[im1] + 6.0 * arr[i] + 4.0 * arr[ip1] + arr[ip2])
                    / 16.0;
            }
            arr.copy_from_slice(&tmp);
        }
    };
    smooth_1d(&mut ux, 3);
    smooth_1d(&mut uz, 3);

    // 3. Evaluate continuous world-coordinate Kinoshita lateral offset + valley-wall damping
    let mut lat = vec![0.0f64; m];
    let mut nx_arr = vec![0.0f64; m];
    let mut nz_arr = vec![0.0f64; m];

    for i in 0..m {
        let d = ux[i].hypot(uz[i]).max(1e-6);
        let tx = ux[i] / d;
        let tz = uz[i] / d;
        let nx = -tz;
        let nz = tx;
        nx_arr[i] = nx;
        nz_arr[i] = nz;

        // Suppress meanders inside braids, waterfalls, lakes, and steep alpine gorges;
        // allow gentle meandering on non-delta CoastalMouths (still tapered to 0 near
        // delta_apices via delta_w) so flat coastal reaches never lock onto axis-aligned
        // Voronoi lattice rows.
        let reg_w = match freg[i] {
            ReachKind::Meander => 1.0,
            ReachKind::CoastalMouth => {
                // Pin CoastalMouth meandering smoothly to 0 at 512 m L1 tile borders so
                // short coastal chains crossing an L1 border always meet with 0.000 m seam error.
                let dx512 = (fx[i] - (fx[i] / 512.0).round() * 512.0).abs();
                let dz512 = (fz[i] - (fz[i] / 512.0).round() * 512.0).abs();
                0.60 * smoothstep(8.0, 48.0, dx512.min(dz512))
            }
            ReachKind::AlpineGorge
            | ReachKind::Braided
            | ReachKind::Waterfall
            | ReachKind::Lake
            | ReachKind::None => 0.0,
        };
        if reg_w <= 0.0 {
            continue;
        }

        // Smooth endpoint mobility taper (first/last 42 m of chain so confluences, lake outlets
        // & mouths pin cleanly while medium-length savanna/desert/outlet streams still wind)
        let d_start = arc[i];
        let d_end = total_len - arc[i];
        let mob = smoothstep(0.0, 42.0, d_start) * smoothstep(0.0, 42.0, d_end);
        if mob <= 1e-4 {
            continue;
        }

        // Taper near delta apices so feeder throat enters straight
        let mut delta_w = 1.0f64;
        for &(ax, az) in delta_apices {
            let da = (fx[i] - ax).hypot(fz[i] - az);
            if da < 200.0 {
                delta_w = delta_w.min(smoothstep(50.0, 200.0, da));
            }
        }
        if delta_w <= 1e-4 {
            continue;
        }

        // Slope taper: full amplitude for slope <= 0.025, smoothly zeroed by slope >= 0.055
        // so steep mountain slopes never meander laterally off valley floors.
        let slope_taper = 1.0 - smoothstep(0.025, 0.055, fsl[i].abs());
        if slope_taper <= 1e-4 {
            continue;
        }

        // Discharge-scaled amplitude capped to [26, 42] m for natural Earth sinuosity (1.30..1.65)
        // without pretzel self-crossings or cross-channel collisions.
        let q_log = ((fq[i] / q_thresh.max(1.0)).max(1.0)).log10();
        let amp = (26.0 + 12.0 * q_log).clamp(26.0, 42.0);

        // Pure world-coordinate Kinoshita phase (lam = 195 m) with ZERO lever-arm (wx * tx + wz * tz)
        // amplification so adjacent super-tiles agree smoothly across tile boundaries (e.g. z = 6144)
        // even when chains are truncated differently at the far halo edge.
        let wx = fx[i];
        let wz = fz[i];
        let n_mod = world_fbm2(seed, 551, wx, wz, 1.0 / 340.0);
        let theta_x = (std::f64::consts::TAU / KINOSHITA_WAVELENGTH_M) * wx + 0.45 * n_mod;
        let theta_z = (std::f64::consts::TAU / KINOSHITA_WAVELENGTH_M) * wz + 0.45 * n_mod;
        let wx_wave = f64::from(det_sin(theta_x as f32))
            + KINOSHITA_SKEW_AMP
                * f64::from(det_sin((3.0 * theta_x + KINOSHITA_SKEW_PHASE) as f32));
        let wz_wave = f64::from(det_sin(theta_z as f32))
            + KINOSHITA_SKEW_AMP
                * f64::from(det_sin((3.0 * theta_z + KINOSHITA_SKEW_PHASE) as f32));
        let wave = tx * tx * wx_wave + tz * tz * wz_wave;

        let mut offset = amp * mob * delta_w * slope_taper * reg_w * wave;

        // Valley-floor containment (2 iterations):
        // 1) Pull meander back if displaced point hits high valley wall (cand_h > fwz + 10 m).
        // 2) Strictly damp meander if displaced point drops below valley floor (cand_h < fwz - 1.0 m)
        //    so a river NEVER swings out over a lower drop-off to form a raised aqueduct.
        for _ in 0..2 {
            if offset.abs() <= 0.5 {
                break;
            }
            let (cand_h, _, _) = sample_fn(wx + nx * offset, wz + nz * offset);
            let wall_excess = (cand_h - (fwz[i] + 10.0)).max(0.0);
            if wall_excess > 0.0 {
                let wall_damp = 1.0 / (1.0 + (wall_excess / 8.0).powi(2));
                offset *= wall_damp;
            }
            let drop_excess = ((fwz[i] - 0.35) - cand_h).max(0.0);
            if drop_excess > 0.0 {
                let drop_damp = 1.0 / (1.0 + (drop_excess / 0.65).powi(2));
                offset *= drop_damp;
            }
        }
        lat[i] = offset;
    }

    // 4. Gaussian-smooth lat_offset along chain and pin exact endpoints to 0
    smooth_1d(&mut lat, 3);
    lat[0] = 0.0;
    lat[m - 1] = 0.0;

    // 5. Anti-folding / anti-pretzel guard: ensure adjacent displaced segments never fold back
    // over themselves: dot(p[i+1] - p[i], tangent_base) >= 0.25 * step.
    for _ in 0..4 {
        let mut any_folded = false;
        for i in 0..(m - 1) {
            let bdx = fx[i + 1] - fx[i];
            let bdz = fz[i + 1] - fz[i];
            let step = bdx.hypot(bdz);
            if step < 1e-4 {
                continue;
            }
            let btx = bdx / step;
            let btz = bdz / step;
            let p0x = fx[i] + nx_arr[i] * lat[i];
            let p0z = fz[i] + nz_arr[i] * lat[i];
            let p1x = fx[i + 1] + nx_arr[i + 1] * lat[i + 1];
            let p1z = fz[i + 1] + nz_arr[i + 1] * lat[i + 1];
            let proj = (p1x - p0x) * btx + (p1z - p0z) * btz;
            if proj < 0.25 * step {
                lat[i] *= 0.6;
                lat[i + 1] *= 0.6;
                any_folded = true;
            }
        }
        if !any_folded {
            break;
        }
        smooth_1d(&mut lat, 1);
        lat[0] = 0.0;
        lat[m - 1] = 0.0;
    }

    for i in 0..m {
        fx[i] += nx_arr[i] * lat[i];
        fz[i] += nz_arr[i] * lat[i];
    }
}

/// Computes the arc-length sinuosity (`arc_length / straight_length`) of a Kinoshita-meandered
/// reach by evaluating `samples` evenly spaced points along `s_frac in [0, 1]`.
#[must_use]
pub fn meander_sinuosity(spec: &MeanderReachSpec, samples: usize) -> f64 {
    let rdx = spec.x1 - spec.x0;
    let rdz = spec.z1 - spec.z0;
    let straight_len = (rdx * rdx + rdz * rdz).sqrt();
    if straight_len < 1e-6 || samples < 2 {
        return 1.0;
    }

    let n = samples.max(2);
    let mut arc_len = 0.0f64;
    let mut prev_x = spec.x0;
    let mut prev_z = spec.z0;

    for i in 1..=n {
        let s = (i as f64) / (n as f64);
        let base_x = spec.x0 + rdx * s;
        let base_z = spec.z0 + rdz * s;
        let (ox, oz) = kinoshita_offset(spec, s, base_x, base_z);
        let cx = base_x + ox;
        let cz = base_z + oz;
        let seg_dx = cx - prev_x;
        let seg_dz = cz - prev_z;
        arc_len += (seg_dx * seg_dx + seg_dz * seg_dz).sqrt();
        prev_x = cx;
        prev_z = cz;
    }

    arc_len / straight_len
}

/// Deterministically generates abandoned crescentic oxbow lakes along a low-slope alluvial reach.
///
/// Uses world-hashed 440 m grid cells (matching `winner-v2`) so oxbow placement is invariant
/// to super-tile/chunk boundaries and never overlaps steep alpine reaches.
#[must_use]
pub fn oxbow_cutoffs_for_reach(spec: &MeanderReachSpec) -> Vec<OxbowCutoff> {
    let mut out = Vec::new();
    let slope = spec.slope.abs();
    if slope >= 0.025 || spec.width < 8.0 {
        return out;
    }

    let rdx = spec.x1 - spec.x0;
    let rdz = spec.z1 - spec.z0;
    let reach_len = (rdx * rdx + rdz * rdz).sqrt();
    if reach_len < 220.0 {
        return out;
    }

    let tx = rdx / reach_len;
    let tz = rdz / reach_len;
    let nx = -tz;
    let nz = tx;

    const OX_CELL: f64 = 440.0;
    let steps = ((reach_len / 40.0).ceil() as usize).max(6);
    let mut seen_cells: Vec<(i64, i64)> = Vec::new();

    for i in 1..steps {
        let s = (i as f64) / (steps as f64);
        if !(0.12..=0.88).contains(&s) {
            continue;
        }
        let bx = spec.x0 + rdx * s;
        let bz = spec.z0 + rdz * s;
        let (ox, oz) = kinoshita_offset(spec, s, bx, bz);
        let mx = bx + ox;
        let mz = bz + oz;

        let gx = (mx / OX_CELL).floor() as i64;
        let gz = (mz / OX_CELL).floor() as i64;
        if seen_cells.contains(&(gx, gz)) {
            continue;
        }
        seen_cells.push((gx, gz));

        // 34% world-hashed spawn probability per 440 m floodplain cell (matches winner-v2).
        if world_cell_rand(gx, gz, 401, spec.seed) > 0.34 {
            continue;
        }

        let side = if world_cell_rand(gx, gz, 402, spec.seed) >= 0.5 {
            1.0
        } else {
            -1.0
        };
        let lat_mag = (ox * ox + oz * oz).sqrt();
        let ox_dist = (lat_mag + spec.width * 0.65 + 26.0).min(spec.width * 2.4 + 34.0);
        let center_x = bx + nx * side * ox_dist;
        let center_z = bz + nz * side * ox_dist;
        let radius = (spec.width * 1.15 + 12.0).clamp(22.0, 38.0);
        let angle_rad = (nz * side).atan2(nx * side);
        let half_width = (spec.width * 0.30).clamp(4.2, 8.5);

        out.push(OxbowCutoff {
            center_x,
            center_z,
            radius,
            angle_rad,
            half_width,
            depth: 2.4,
            side,
        });
    }

    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lowland_spec(seed: u64) -> MeanderReachSpec {
        MeanderReachSpec {
            x0: 120.0,
            z0: 80.0,
            x1: 320.0,
            z1: 1280.0,
            width: 20.0,
            slope: 0.004,
            seed,
        }
    }

    #[test]
    fn endpoint_pinning_exact_zero() {
        let spec = lowland_spec(1337);
        assert_eq!(kinoshita_offset(&spec, 0.0, spec.x0, spec.z0), (0.0, 0.0));
        assert_eq!(kinoshita_offset(&spec, 1.0, spec.x1, spec.z1), (0.0, 0.0));
        assert_eq!(kinoshita_offset(&spec, -0.1, spec.x0, spec.z0), (0.0, 0.0));
        assert_eq!(kinoshita_offset(&spec, 1.1, spec.x1, spec.z1), (0.0, 0.0));
    }

    #[test]
    fn lowland_alluvial_sinuosity_in_earth_band() {
        for &(seed, dx, dz, width) in &[
            (1337u64, 200.0, 1200.0, 20.0),
            (2026, 1000.0, 0.0, 18.0),
            (42069, 700.0, 700.0, 22.0),
            (7777, -300.0, 1100.0, 24.0),
        ] {
            let spec = MeanderReachSpec {
                x0: 100.0,
                z0: 100.0,
                x1: 100.0 + dx,
                z1: 100.0 + dz,
                width,
                slope: 0.005,
                seed,
            };
            let sinuosity = meander_sinuosity(&spec, 256);
            eprintln!("MEANDER SINUOSITY: seed={seed} width={width} sinuosity={sinuosity:.4}");
            assert!(
                (1.20..=1.65).contains(&sinuosity),
                "seed={seed} width={width} sinuosity={sinuosity:.4} outside [1.20, 1.65]"
            );
        }
    }

    #[test]
    fn steep_alpine_reaches_taper_to_zero() {
        let mut spec = lowland_spec(1337);
        spec.slope = 0.081;
        for i in 0..=20 {
            let s = i as f64 / 20.0;
            let wx = spec.x0 + (spec.x1 - spec.x0) * s;
            let wz = spec.z0 + (spec.z1 - spec.z0) * s;
            assert_eq!(kinoshita_offset(&spec, s, wx, wz), (0.0, 0.0));
        }
        assert!((meander_sinuosity(&spec, 128) - 1.0).abs() < 1e-12);

        // Monotonic taper between 0.025 and 0.08
        let mut s_low = lowland_spec(1337);
        s_low.slope = 0.01;
        let mut s_mid = lowland_spec(1337);
        s_mid.slope = 0.05;
        let mut s_steep = lowland_spec(1337);
        s_steep.slope = 0.09;
        let sin_low = meander_sinuosity(&s_low, 128);
        let sin_mid = meander_sinuosity(&s_mid, 128);
        let sin_steep = meander_sinuosity(&s_steep, 128);
        assert!(sin_low > sin_mid && sin_mid > sin_steep);
        assert!((sin_steep - 1.0).abs() < 1e-12);
    }

    #[test]
    fn world_coord_determinism_zero_seam_diff() {
        let spec = lowland_spec(9001);
        for i in 1..64 {
            let s = i as f64 / 64.0;
            let wx = spec.x0 + (spec.x1 - spec.x0) * s;
            let wz = spec.z0 + (spec.z1 - spec.z0) * s;
            let a = kinoshita_offset(&spec, s, wx, wz);
            let b = kinoshita_offset(&spec, s, wx, wz);
            assert_eq!(a.0.to_bits(), b.0.to_bits());
            assert_eq!(a.1.to_bits(), b.1.to_bits());
        }
    }

    #[test]
    fn oxbow_cutoffs_deterministic_and_lowland_only() {
        let long_spec = MeanderReachSpec {
            x0: 0.0,
            z0: 0.0,
            x1: 0.0,
            z1: 4000.0,
            width: 22.0,
            slope: 0.004,
            seed: 1337,
        };
        let ox1 = oxbow_cutoffs_for_reach(&long_spec);
        let ox2 = oxbow_cutoffs_for_reach(&long_spec);
        assert_eq!(ox1.len(), ox2.len());
        assert!(!ox1.is_empty(), "expected at least one oxbow on a 4 km lowland reach");

        let mut steep = long_spec;
        steep.slope = 0.09;
        assert!(oxbow_cutoffs_for_reach(&steep).is_empty());
    }
}
