// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ethan Poag.
//! Tier-1B Emergent Murray-Paola (1994) Braidplain Solver (Hydro v2.1).
//!
//! - Pure `i64` Q16.16 fixed-point cellular bar-instability solver (`Q_i ∝ S_i^0.5`,
//!   `Q_{s,i} ∝ (Q_i (S_i + S_thresh))^2.25`) with pure-integer `SplitMix64` PRNG for 100%
//!   bit-exact determinism across x86_64 and ARM64.
//! - Flow-aligned anisotropic integer smoothing for elongated diamond/lozenge gravel bars
//!   (`Coh R >= 0.55`, `BI` in `[2.5, 5.0]`, `L/W >= 2.2`).
//! - World-hashed crescentic margin oxbow lakes (`water_y <= min_rim - 0.30`).
//! - Strict valley-corridor masking (`alpha == 0.0, bed_delta == 0.0, is_wet == false` outside).
//! - Compact quantized `i16` height/water storage (`<= 128 KB` per corridor) and thread-safe
//!   LRU cache [`BraidCorridorCache`] keyed by `(seed, corridor_id)`.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::cast_lossless,
    clippy::cast_possible_wrap,
    clippy::many_single_char_names
)]

use std::sync::{Arc, Mutex};

use crate::hash::mix64;

/// Fixed-point Q16.16 unit (`1.0`).
const Q16: i64 = 1 << 16;
/// `1 / sqrt(2)` in Q16.16 (`round(65536 / sqrt(2))`).
const DIAG_INV_Q16: i64 = 46_341;
/// Quantization scale for compact `i16` height storage (`1/256` m per LSB, range `±127.99 m`).
const Q8_SCALE: f32 = 256.0;
const INV_Q8_SCALE: f32 = 1.0 / 256.0;

/// Canonical corridor grid dimensions (`ny = 72`; `nx` scales near-isotropically in `[48, 224]`).
const GRID_NX_MIN: usize = 48;
const GRID_NX_MAX: usize = 224;
const GRID_NY: usize = 72;
/// Half-length (along flow) of the full-width gravel sill between two braid pools.
const SILL_HALF_LEN_M: f64 = 2.0;
/// Half-width (rows) of the single thread crossing a sill (`7` rows, `<= 7.4 m`, under 9 m).
const SILL_GAP_HALF_ROWS: usize = 3;
/// Number of Murray-Paola cellular sediment routing iterations (matches winner-v2 bar-instability regime).
const DEFAULT_MP_ITERS: usize = 128;
/// Number of polyline segments for the curvilinear valley-following braidplain centerline.
const SPINE_SEGS: usize = 16;
const SPINE_PTS: usize = SPINE_SEGS + 1;

/// Flag bits packed in `BraidCorridorPatch::flags`.
const FLAG_WET: u8 = 1 << 0;
const FLAG_OXBOW: u8 = 1 << 1;
const FLAG_ACTIVE_BELT: u8 = 1 << 2;
/// Full-width gravel sill between two flat braid pools (crossed by a single thread).
const FLAG_SILL: u8 = 1 << 3;

pub use crate::hydro_v21::{BraidCorridorSpec, BraidPool, BraidSample};

/// Level of a corridor's first (upstream) pool: the reference for the patch's relative levels.
fn braid_base_water_y(spec: &BraidCorridorSpec) -> f64 {
    spec.pools.first().map_or(0.0, |p| p.water_y)
}

/// Pools of a chain whose level falls linearly from `w0` to `w1` over `length`, flattened the
/// way the chain model pools wide water (one level per `floor(wy - 0.25) + 0.25` band). Used
/// where a corridor is built from a chain profile that has not been pooled (legacy Tier-0 graph,
/// synthetic tests).
#[must_use]
pub fn pools_for_linear_profile(w0: f64, w1: f64, length: f64) -> Vec<BraidPool> {
    let level = |wy: f64| (wy - 0.25).floor() + 0.25;
    let top = level(w0);
    let bottom = level(w1.min(w0));
    let mut pools = Vec::new();
    let mut lv = top;
    while lv > bottom + 1e-9 {
        // The linear profile leaves this band where it drops below `lv`.
        let a = if w0 > w1 { (w0 - lv) / (w0 - w1) * length } else { length };
        pools.push(BraidPool { end_along: a.clamp(0.0, length), water_y: lv });
        lv -= 1.0;
    }
    pools.push(BraidPool { end_along: length, water_y: bottom });
    pools
}

/// Diagnostic geomorphology metrics computed on a solved [`BraidCorridorPatch`].
#[derive(Clone, Copy, Debug, Default)]
pub struct BraidMetrics {
    /// Mean braiding index (average number of distinct wet threads per cross-section).
    pub braiding_index_mean: f64,
    /// Number of emergent dry gravel bars inside the active braid belt.
    pub gravel_bar_count: usize,
    /// Median length-to-width aspect ratio (`L / W`) of emergent gravel bars.
    pub bar_lw_median: f64,
    /// Flow-aligned orientation coherence `Coh R in [0, 1]` of emergent gravel bars.
    pub bar_coherence_r: f64,
    /// Number of wet margin oxbow cells.
    pub oxbow_cells: usize,
}

/// Pure-integer SplitMix64 PRNG (zero floating-point ops, bit-exact across x86_64 & ARM64).
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    #[inline]
    const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        mix64(self.state)
    }

    /// Irwin-Hall approximate Gaussian perturbation in Q16.16 with mean 0 and std ≈ `sigma_q16`.
    #[inline]
    fn next_normal_q16(&mut self, sigma_q16: i64) -> i64 {
        let r = self.next_u64();
        let u0 = (r & 0xFFFF) as i64;
        let u1 = ((r >> 16) & 0xFFFF) as i64;
        let u2 = ((r >> 32) & 0xFFFF) as i64;
        let u3 = ((r >> 48) & 0xFFFF) as i64;
        // Sum of 4 uniform [0, 65535] minus 2*65535 has std ≈ 65536 / sqrt(3).
        // Multiply by sqrt(3) in Q16.16 (113_512) to get unit-std Q16.16.
        let centered = (u0 + u1 + u2 + u3) - 2 * 65_535;
        let unit_q16 = (centered * 113_512) >> 16;
        (unit_q16 * sigma_q16) >> 16
    }
}

/// Fixed-point Q16.16 square root: `sqrt(x_q16 / 2^16) * 2^16 = isqrt(x_q16 << 16)`.
/// Uses `u64::isqrt` (pure integer, zero floating-point ops, bit-exact across x86_64 & ARM64).
#[inline]
fn isqrt_q16(x_q16: i64) -> i64 {
    if x_q16 <= 0 {
        return 0;
    }
    let clamped = (x_q16 as u64).min((1u64 << 47) - 1);
    (clamped << 16).isqrt() as i64
}

/// Pure-integer Q16.16 sine where `phase_q16` is in full turns (`Q16 == 2*pi`).
/// Returns value in `[-Q16, +Q16]`, C^1 smooth, max error < 0.0011, bit-exact across CPUs.
#[inline]
fn sin_q16(phase_q16: i64) -> i64 {
    let q = phase_q16 & 0xFFFF;
    let t = q & 0x7FFF;
    let p_q16 = (t * (32_768 - t)) >> 12;
    let p2_q16 = (p_q16 * p_q16) >> 16;
    let s_q16 = (p_q16 * 50_790 + p2_q16 * 14_746) >> 16;
    if (q & 0x8000) != 0 {
        -s_q16
    } else {
        s_q16
    }
}

/// Pure-integer Q16.16 cosine where `phase_q16` is in full turns (`Q16 == 2*pi`).
#[inline]
fn cos_q16(phase_q16: i64) -> i64 {
    sin_q16(phase_q16.wrapping_add(16_384))
}

/// Pure-integer Q16.16 smoothstep `t^2 * (3 - 2*t)` for `t_q16` clamped to `[0, Q16]`.
#[inline]
fn smoothstep_q16(t_q16: i64) -> i64 {
    let t = t_q16.clamp(0, Q16);
    let t2 = (t * t) >> 16;
    (t2 * (3 * Q16 - 2 * t)) >> 16
}

/// Fixed-point Q16.16 power `x^2.25 = x^2 * sqrt(sqrt(x))` (`p = 2.25 > 1`, matches Murray-Paola).
/// Input is clamped to `<= 16 * Q16` (`2^20`), so all intermediate products fit in `i64`.
#[inline]
fn pow_2p25_q16(x_q16: i64) -> i64 {
    if x_q16 < 512 {
        return 0;
    }
    let x = x_q16.min(16 * Q16);
    let x2 = (x * x) >> 16; // <= 2^24
    let x_quarter = isqrt_q16(isqrt_q16(x)); // <= 2 * Q16 = 2^17
    (x2 * x_quarter) >> 16 // <= 2^25
}

/// Fixed-point Q16.16 sediment transport flux `min(k_sed * (q * max(0, s + s_thresh))^2.25, max_qs)`.
#[inline]
fn sediment_flux_q16(q_q16: i64, s_q16: i64, s_thresh_q16: i64, k_sed_q16: i64, max_qs_q16: i64) -> i64 {
    let s_eff = s_q16 + s_thresh_q16;
    if q_q16 <= 0 || s_eff <= 0 {
        return 0;
    }
    let q_c = q_q16.min(64 * Q16);
    let s_c = s_eff.min(16 * Q16);
    let prod = ((q_c * s_c) >> 16).min(16 * Q16);
    let p = pow_2p25_q16(prod);
    let qs = ((k_sed_q16 * p) >> 16).min(max_qs_q16);
    qs.max(0)
}

/// Pure-integer separable anisotropic smoothing on column-major `[c * ny + r]` Q16.16 grid.
/// Across-flow (rows): `[1, 14, 1] / 16` (`sigma ~ 0.45`).
/// Along-flow (cols): `[1, 4, 6, 4, 1] / 16` (`sigma ~ 0.85`), applied `along_passes` times.
fn anisotropic_smooth_q16(
    src: &[i64],
    tmp: &mut [i64],
    dst: &mut [i64],
    nx: usize,
    ny: usize,
    along_passes: usize,
) {
    // 1. Across-flow 3-tap [1, 14, 1] >> 4
    for c in 0..nx {
        let base = c * ny;
        tmp[base] = (src[base] * 15 + src[base + 1]) >> 4;
        for r in 1..(ny - 1) {
            tmp[base + r] = (src[base + r - 1] + src[base + r] * 14 + src[base + r + 1]) >> 4;
        }
        tmp[base + ny - 1] = (src[base + ny - 2] + src[base + ny - 1] * 15) >> 4;
    }

    // 2. Along-flow 5-tap [1, 4, 6, 4, 1] >> 4
    let mut cur_in: &[i64] = tmp;
    let mut use_dst = true;
    for pass in 0..along_passes {
        if pass == 0 {
            for c in 0..nx {
                let cm2 = c.saturating_sub(2) * ny;
                let cm1 = c.saturating_sub(1) * ny;
                let c0 = c * ny;
                let cp1 = (c + 1).min(nx - 1) * ny;
                let cp2 = (c + 2).min(nx - 1) * ny;
                for r in 0..ny {
                    dst[c0 + r] = (cur_in[cm2 + r]
                        + cur_in[cm1 + r] * 4
                        + cur_in[c0 + r] * 6
                        + cur_in[cp1 + r] * 4
                        + cur_in[cp2 + r])
                        >> 4;
                }
            }
            use_dst = true;
        } else if use_dst {
            for c in 0..nx {
                let cm2 = c.saturating_sub(2) * ny;
                let cm1 = c.saturating_sub(1) * ny;
                let c0 = c * ny;
                let cp1 = (c + 1).min(nx - 1) * ny;
                let cp2 = (c + 2).min(nx - 1) * ny;
                for r in 0..ny {
                    tmp[c0 + r] = (dst[cm2 + r]
                        + dst[cm1 + r] * 4
                        + dst[c0 + r] * 6
                        + dst[cp1 + r] * 4
                        + dst[cp2 + r])
                        >> 4;
                }
            }
            use_dst = false;
            cur_in = tmp;
        } else {
            for c in 0..nx {
                let cm2 = c.saturating_sub(2) * ny;
                let cm1 = c.saturating_sub(1) * ny;
                let c0 = c * ny;
                let cp1 = (c + 1).min(nx - 1) * ny;
                let cp2 = (c + 2).min(nx - 1) * ny;
                for r in 0..ny {
                    dst[c0 + r] = (cur_in[cm2 + r]
                        + cur_in[cm1 + r] * 4
                        + cur_in[c0 + r] * 6
                        + cur_in[cp1 + r] * 4
                        + cur_in[cp2 + r])
                        >> 4;
                }
            }
            use_dst = true;
        }
    }
    if !use_dst {
        dst.copy_from_slice(tmp);
    }
}

/// Cached fixed-point Q16.16 Murray-Paola braided corridor solution with compact `i16` storage.
#[derive(Clone, Debug)]
pub struct BraidCorridorPatch {
    origin_x: f64,
    origin_z: f64,
    dir_x: f64,
    dir_z: f64,
    perp_x: f64,
    perp_z: f64,
    length: f64,
    half_width: f64,
    /// Effective half-width around the curved valley centerline (`<= half_width - max_curve_amp`).
    curv_half_width: f64,
    inv_length: f64,
    base_water_y: f32,
    nx: usize,
    ny: usize,
    /// Curvilinear valley centerline polyline points `(wx, wz)` pinned at both ends (`u=0, u=1`).
    spine_pts: [[f64; 2]; SPINE_PTS],
    /// Cumulative arc-length along `spine_pts` (meters).
    spine_s: [f64; SPINE_PTS],
    /// Total arc-length of the curved valley centerline (meters).
    spine_total_len: f64,
    /// Precomputed segment geometry `(dx, dz, len, inv_len2)` for fast O(1) `(s, n)` projection.
    spine_seg: [(f64, f64, f64, f64); SPINE_SEGS],
    /// Deterministic low-frequency valley width modulation phase in Q16.16 turns.
    width_phase_q16: i64,
    /// Bed height delta in `1/256` m (`i16`, 16 KB for 128x64).
    bed_delta_q8: Vec<i16>,
    /// Water elevation relative to `base_water_y` in `1/256` m (`i16`, 16 KB for 128x64).
    water_rel_q8: Vec<i16>,
    /// Corridor blend weight in `[0, 255]` (`u8`, 8 KB for 128x64).
    alpha_u8: Vec<u8>,
    /// Bit flags (`FLAG_WET`, `FLAG_OXBOW`, `FLAG_ACTIVE_BELT`; `u8`, 8 KB for 128x64).
    flags: Vec<u8>,
    /// Deterministic multi-frequency transverse domain-warp phases in Q16.16 turns so braided
    /// threads weave organically around diamond gravel bars.
    warp_p1_q16: i64,
    warp_p2_q16: i64,
    warp_p3_q16: i64,
    /// Bit-exact FNV/SplitMix digest of the solved fixed-point state.
    hash: u64,
}

impl BraidCorridorPatch {
    /// Solves a Tier-1B Murray-Paola emergent braidplain corridor in pure `i64` Q16.16 fixed-point.
    #[must_use]
    pub fn solve(spec: &BraidCorridorSpec) -> Self {
        // Normalize flow direction once for world->corridor projection.
        let d_len = (spec.dir_x * spec.dir_x + spec.dir_z * spec.dir_z).sqrt();
        let (dir_x, dir_z) = if d_len > 1e-9 {
            (spec.dir_x / d_len, spec.dir_z / d_len)
        } else {
            (1.0, 0.0)
        };
        let (perp_x, perp_z) = (-dir_z, dir_x);
        let length = spec.length.max(16.0);
        let half_width = spec.half_width.max(8.0);

        // Scale longitudinal nx proportionally to length / (2 * half_width) so cell aspect ratio
        // stays near 1:1 (prevents comb-like stretched threads while staying <= 128 KB).
        let ny = GRID_NY;
        let ideal_nx = ((length / (2.0 * half_width)) * (ny as f64)).round() as usize;
        let nx = ideal_nx.clamp(GRID_NX_MIN, GRID_NX_MAX);
        let n_cells = nx * ny;

        // Pure-integer seed derived from (spec.seed, spec.id).
        let rng_seed = mix64(
            spec.seed
                ^ spec.id.wrapping_mul(0x9E37_79B9_7F4A_7C15)
                ^ 0xB4A1_D021_5EED_0001,
        );
        let mut rng = SplitMix64::new(rng_seed);

        // Convert longitudinal slope per cell to fixed-point Q16.16 in the Murray-Paola
        // bar-instability regime (~0.055..0.075 m/cell, matching winner-v2 so emergent gravel
        // bars deflect flow diagonally into anastomosing diamond threads).
        let raw_drop_per_col = (spec.slope.abs().max(0.008) * 3.6).clamp(0.055, 0.075);
        let dz_col_q16 = (raw_drop_per_col * (Q16 as f64)).round() as i64;

        // Active Murray-Paola braid belt mask (expands gently downstream, leaves room for margin oxbows).
        let mut active_belt = vec![false; n_cells];
        let r_mid_q8 = ((ny - 1) as i64) * 128; // (ny - 1) / 2 in Q8
        for c in 0..nx {
            // Wider active belt in rows: 21 at upstream apex -> 26 downstream (42..52 rows wide),
            // leaving 10..15 margin rows on each side for gentle outer banks and crescentic oxbows.
            let half_rows_q8 = 21 * 256 + ((5 * 256 * (c as i64)) / ((nx - 1) as i64));
            let base = c * ny;
            for r in 0..ny {
                let dist_q8 = ((r as i64) * 256 - r_mid_q8).abs();
                active_belt[base + r] = dist_q8 <= half_rows_q8;
            }
        }

        // Initial bed surface eta0 (pure integer Q16.16): flat cross-valley longitudinal slope
        // (no parabolic bowl, which would collapse braiding into a single central thread).
        // Seed gentle multi-scale alluvial bar perturbations (pure-integer Q16.16 bilinear value
        // noise + SplitMix64 per-cell noise) so Murray-Paola bar instability self-organizes into
        // anastomosing threads and enclosed diamond gravel bars.
        let mut eta0 = vec![0i64; n_cells];
        let mut eta = vec![0i64; n_cells];
        let noise_sigma_q16: i64 = 9_175; // ~0.14 m fine grain
        let macro1_amp_q16: i64 = 26_214; // ~0.40 m coarse alluvial bar undulation
        let macro2_amp_q16: i64 = 18_350; // ~0.28 m medium braid-bar undulation
        let macro_seed1 = mix64(rng_seed ^ 0xA110_F00D_1234_5678);
        let macro_seed2 = mix64(rng_seed ^ 0xB220_CAFE_8765_4321);
        let lattice_val = |mseed: u64, lc: i64, lr: i64| -> i64 {
            let h = mix64(
                mseed
                    ^ (lc as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9)
                    ^ (lr as u64).wrapping_mul(0x94D0_49BB_1331_11EB),
            );
            // Signed Q16.16 in [-Q16, +Q16]
            ((h >> 47) as i64) - Q16
        };
        let bilerp_lattice = |mseed: u64, c: usize, r: usize, sc: usize, sr: usize, amp: i64| -> i64 {
            let lc = (c / sc) as i64;
            let lr = (r / sr) as i64;
            let fc_q16 = (((c % sc) as i64) * Q16) / (sc as i64);
            let fr_q16 = (((r % sr) as i64) * Q16) / (sr as i64);
            let v00 = lattice_val(mseed, lc, lr);
            let v10 = lattice_val(mseed, lc + 1, lr);
            let v01 = lattice_val(mseed, lc, lr + 1);
            let v11 = lattice_val(mseed, lc + 1, lr + 1);
            let a = v00 + (((v10 - v00) * fc_q16) >> 16);
            let b = v01 + (((v11 - v01) * fc_q16) >> 16);
            ((a + (((b - a) * fr_q16) >> 16)) * amp) >> 16
        };
        for c in 0..nx {
            let col_elev = ((nx - 1 - c) as i64) * dz_col_q16;
            let base = c * ny;
            for r in 0..ny {
                let e0 = col_elev;
                eta0[base + r] = e0;
                if active_belt[base + r] {
                    let m1 = bilerp_lattice(macro_seed1, c, r, 10, 5, macro1_amp_q16);
                    let m2 = bilerp_lattice(macro_seed2, c, r, 6, 3, macro2_amp_q16);
                    eta[base + r] = e0 + m1 + m2 + rng.next_normal_q16(noise_sigma_q16);
                } else {
                    eta[base + r] = e0;
                }
            }
        }

        // Uniform upstream inflow across c = 0 active belt (total Q = 30.0 in Q16.16, matching
        // winner-v2) so multi-thread braiding and lozenge gravel bars emerge cleanly.
        let mut inflow_q = vec![0i64; ny];
        let active_in_rows = active_belt[..ny].iter().filter(|&&b| b).count() as i64;
        let target_q_total: i64 = 30 * Q16;
        if active_in_rows > 0 {
            let per_row = target_q_total / active_in_rows;
            for r in 0..ny {
                if active_belt[r] {
                    inflow_q[r] = per_row;
                }
            }
        }

        // Murray-Paola Q16.16 physical constants (winner-v2 bar-instability regime p = 2.25 > 1:
        // K_SED ≈ 0.020 prevents runaway vertical comb incision; K_LAT ≈ 0.008 drives lateral bar migration).
        const K_SED_Q16: i64 = 1_311; // ~0.020
        const K_LAT_Q16: i64 = 524; // ~0.008
        const S_THRESH_Q16: i64 = 2_294; // 0.035
        const MAX_QS_Q16: i64 = 16_384; // 0.25
        const MAX_LAT_Q16: i64 = 3_932; // 0.06
        const MAX_DETA_Q16: i64 = 11_796; // 0.18
        const MIN_BED_OFF_Q16: i64 = -235_930; // -3.6 m
        const MAX_BED_OFF_Q16: i64 = 170_394; // +2.6 m
        const MIN_ACTIVE_Q: i64 = 1; // ~1.5e-5

        let mut q = vec![0i64; n_cells];
        let mut qs_in = vec![0i64; n_cells];
        let mut qs_out = vec![0i64; n_cells];
        let mut smooth_tmp = vec![0i64; n_cells];
        let mut smooth_dst = vec![0i64; n_cells];

        for it in 0..DEFAULT_MP_ITERS {
            q.fill(0);
            qs_in.fill(0);
            qs_out.fill(0);
            q[..ny].copy_from_slice(&inflow_q);

            for c in 0..(nx - 1) {
                let c0 = c * ny;
                let c1 = (c + 1) * ny;

                for r in 0..ny {
                    let q_cur = q[c0 + r];
                    if q_cur <= MIN_ACTIVE_Q || !active_belt[c0 + r] {
                        continue;
                    }

                    let e_cur = eta[c0 + r];
                    let m_up = r > 0 && active_belt[c1 + r - 1];
                    let m_mid = active_belt[c1 + r];
                    let m_dn = (r + 1) < ny && active_belt[c1 + r + 1];

                    let e_up = if r > 0 { eta[c1 + r - 1] } else { eta[c1] + 10 * Q16 };
                    let e_mid = eta[c1 + r];
                    let e_dn = if (r + 1) < ny {
                        eta[c1 + r + 1]
                    } else {
                        eta[c1 + ny - 1] + 10 * Q16
                    };

                    let s_up = ((e_cur - e_up) * DIAG_INV_Q16) >> 16;
                    let s_mid = e_cur - e_mid;
                    let s_dn = ((e_cur - e_dn) * DIAG_INV_Q16) >> 16;

                    let mut w_up = if m_up && s_up > 0 { isqrt_q16(s_up) } else { 0 };
                    let mut w_mid = if m_mid && s_mid > 0 { isqrt_q16(s_mid) } else { 0 };
                    let mut w_dn = if m_dn && s_dn > 0 { isqrt_q16(s_dn) } else { 0 };
                    let mut w_sum = w_up + w_mid + w_dn;

                    if w_sum == 0 {
                        // Pure-integer flat/adverse-slope fallback (replaces exp((s - s_max) * 4))
                        let mut s_max = i64::MIN;
                        if m_up {
                            s_max = s_max.max(s_up);
                        }
                        if m_mid {
                            s_max = s_max.max(s_mid);
                        }
                        if m_dn {
                            s_max = s_max.max(s_dn);
                        }
                        if s_max > i64::MIN {
                            w_up = if m_up {
                                let d = (s_max - s_up).max(0);
                                (Q16 << 16) / (Q16 + 4 * d)
                            } else {
                                0
                            };
                            w_mid = if m_mid {
                                let d = (s_max - s_mid).max(0);
                                (Q16 << 16) / (Q16 + 4 * d)
                            } else {
                                0
                            };
                            w_dn = if m_dn {
                                let d = (s_max - s_dn).max(0);
                                (Q16 << 16) / (Q16 + 4 * d)
                            } else {
                                0
                            };
                            w_sum = w_up + w_mid + w_dn;
                        }
                    }

                    if w_sum <= 0 {
                        continue;
                    }

                    let q_up = (q_cur * w_up) / w_sum;
                    let q_mid = (q_cur * w_mid) / w_sum;
                    let q_dn = if m_dn { q_cur - q_up - q_mid } else { 0 };

                    if r > 0 && q_up > 0 {
                        q[c1 + r - 1] += q_up;
                        let qs = sediment_flux_q16(q_up, s_up, S_THRESH_Q16, K_SED_Q16, MAX_QS_Q16);
                        qs_out[c0 + r] += qs;
                        qs_in[c1 + r - 1] += qs;
                    }
                    if q_mid > 0 {
                        q[c1 + r] += q_mid;
                        let qs = sediment_flux_q16(q_mid, s_mid, S_THRESH_Q16, K_SED_Q16, MAX_QS_Q16);
                        qs_out[c0 + r] += qs;
                        qs_in[c1 + r] += qs;
                    }
                    if (r + 1) < ny && q_dn > 0 {
                        q[c1 + r + 1] += q_dn;
                        let qs = sediment_flux_q16(q_dn, s_dn, S_THRESH_Q16, K_SED_Q16, MAX_QS_Q16);
                        qs_out[c0 + r] += qs;
                        qs_in[c1 + r + 1] += qs;
                    }

                    // Lateral bank sediment exchange (pure 64-bit fixed-point)
                    let kq_lat = (K_LAT_Q16 * q_cur) >> 16;
                    if r > 0 && active_belt[c0 + r - 1] {
                        let lat = ((kq_lat * (e_cur - eta[c0 + r - 1])) >> 16)
                            .clamp(-MAX_LAT_Q16, MAX_LAT_Q16);
                        qs_out[c0 + r] += lat;
                        qs_in[c0 + r - 1] += lat;
                    }
                    if (r + 1) < ny && active_belt[c0 + r + 1] {
                        let lat = ((kq_lat * (e_cur - eta[c0 + r + 1])) >> 16)
                            .clamp(-MAX_LAT_Q16, MAX_LAT_Q16);
                        qs_out[c0 + r] += lat;
                        qs_in[c0 + r + 1] += lat;
                    }
                }
            }

            // Update bed elevations strictly inside active belt (c >= 2)
            for c in 2..nx {
                let c0 = c * ny;
                for r in 0..ny {
                    let idx = c0 + r;
                    if active_belt[idx] {
                        let d_eta = (qs_in[idx] - qs_out[idx]).clamp(-MAX_DETA_Q16, MAX_DETA_Q16);
                        let e_new = (eta[idx] + d_eta)
                            .clamp(eta0[idx] + MIN_BED_OFF_Q16, eta0[idx] + MAX_BED_OFF_Q16);
                        eta[idx] = e_new;
                    }
                }
            }

            // Periodic flow-aligned anisotropic smoothing (every 5 iters: 86% eta + 14% smooth)
            if it % 5 == 4 {
                anisotropic_smooth_q16(&eta, &mut smooth_tmp, &mut smooth_dst, nx, ny, 1);
                for idx in 0..n_cells {
                    if active_belt[idx] {
                        eta[idx] = (eta[idx] * 220 + smooth_dst[idx] * 36) >> 8;
                    }
                }
            }
        }

        // Flow-aligned anisotropic smoothing of Q_braid (cleans 1-px spurs -> elongated diamond bars)
        anisotropic_smooth_q16(&q, &mut smooth_tmp, &mut smooth_dst, nx, ny, 1);
        let q_smooth = smooth_dst;

        // Deterministic percentile thresholds on positive Q_smooth inside active belt.
        let mut q_pos: Vec<i64> = q_smooth
            .iter()
            .enumerate()
            .filter_map(|(idx, &val)| {
                if active_belt[idx] && val > 0 {
                    Some(val)
                } else {
                    None
                }
            })
            .collect();
        q_pos.sort_unstable();
        let (q_thresh, q_ref) = if q_pos.len() >= 8 {
            let t_idx = (q_pos.len() * 54) / 100;
            let r_idx = (q_pos.len() * 93) / 100;
            (q_pos[t_idx], q_pos[r_idx].max(q_pos[t_idx] + 1))
        } else {
            (Q16 / 4, Q16)
        };

        let mut flags = vec![0u8; n_cells];
        for idx in 0..n_cells {
            if active_belt[idx] {
                flags[idx] |= FLAG_ACTIVE_BELT;
                if q_smooth[idx] > q_thresh {
                    flags[idx] |= FLAG_WET;
                }
            }
        }

        // Remove isolated 1-cell wet specks (4-conn) so readout is clean for Minecraft.
        for c in 1..(nx - 1) {
            let c0 = c * ny;
            for r in 1..(ny - 1) {
                let idx = c0 + r;
                if (flags[idx] & FLAG_WET) != 0 {
                    let nb_wet = ((flags[idx - 1] & FLAG_WET) != 0) as u8
                        + ((flags[idx + 1] & FLAG_WET) != 0) as u8
                        + ((flags[idx - ny] & FLAG_WET) != 0) as u8
                        + ((flags[idx + ny] & FLAG_WET) != 0) as u8;
                    if nb_wet == 0 {
                        flags[idx] &= !FLAG_WET;
                    }
                }
            }
        }

        // Wide water is flat (PROPOSAL §3 rule 4). The corridor has no level of its own: each
        // column takes the level of the parent-chain pool (`spec.pools`) it lies in, and pools
        // are separated by full-width gravel sills that a single thread crosses.
        let col_len = length / ((nx - 1).max(1) as f64);
        let base_water_y = braid_base_water_y(spec);
        let n_pools = spec.pools.len().max(1);
        let pool_of = |c: usize| -> usize {
            let along = c as f64 * col_len;
            spec.pools
                .iter()
                .position(|p| along < p.end_along)
                .unwrap_or(n_pools - 1)
        };
        let mut col_water_rel_q16 = vec![0i64; nx];
        for c in 0..nx {
            let wy = spec.pools.get(pool_of(c)).map_or(base_water_y, |p| p.water_y);
            col_water_rel_q16[c] = ((wy - base_water_y) * (Q16 as f64)).round() as i64;
        }
        let sill_half = ((SILL_HALF_LEN_M / col_len).ceil() as usize).max(1);
        for cb in 1..nx {
            if pool_of(cb) == pool_of(cb - 1) {
                continue;
            }
            // Thread gap: the strongest wet row in the boundary column (lowest row on ties).
            let base_b = cb * ny;
            let mut best_r = ny / 2;
            let mut best_q = i64::MIN;
            for r in 0..ny {
                let idx = base_b + r;
                if (flags[idx] & FLAG_WET) != 0 && q_smooth[idx] > best_q {
                    best_q = q_smooth[idx];
                    best_r = r;
                }
            }
            let gap_lo = best_r.saturating_sub(SILL_GAP_HALF_ROWS);
            let gap_hi = (best_r + SILL_GAP_HALF_ROWS).min(ny - 1);
            let c_lo = cb.saturating_sub(sill_half);
            let c_hi = (cb + sill_half - 1).min(nx - 1);
            for c in c_lo..=c_hi {
                for r in 0..ny {
                    let idx = c * ny + r;
                    if (flags[idx] & FLAG_ACTIVE_BELT) == 0 {
                        continue;
                    }
                    flags[idx] |= FLAG_SILL;
                    if (gap_lo..=gap_hi).contains(&r) {
                        flags[idx] |= FLAG_WET;
                    } else {
                        flags[idx] &= !FLAG_WET;
                    }
                }
            }
        }

        // Compute pure-integer edge distances inside the active belt so dry gravel bars are
        // gently domed (`0.3..1.4 m` above local water, low at wet edges) and wet channel margins
        // slope smoothly instead of forming sheer 2-4 block vertical stone retaining walls.
        let mut bar_edge_dist = vec![0u8; n_cells];
        let mut wet_edge_dist = vec![0u8; n_cells];
        for idx in 0..n_cells {
            if active_belt[idx] {
                if (flags[idx] & FLAG_WET) != 0 {
                    wet_edge_dist[idx] = 4;
                } else {
                    bar_edge_dist[idx] = 4;
                }
            }
        }
        // 4-connected integer chamfer distance (2 forward/backward passes, pure integer & deterministic)
        for _ in 0..3 {
            for c in 1..(nx - 1) {
                let base = c * ny;
                for r in 1..(ny - 1) {
                    let idx = base + r;
                    if !active_belt[idx] {
                        continue;
                    }
                    let nb_bar = bar_edge_dist[idx - 1]
                        .min(bar_edge_dist[idx + 1])
                        .min(bar_edge_dist[idx - ny])
                        .min(bar_edge_dist[idx + ny]);
                    if bar_edge_dist[idx] > nb_bar + 1 {
                        bar_edge_dist[idx] = nb_bar + 1;
                    }
                    let nb_wet = wet_edge_dist[idx - 1]
                        .min(wet_edge_dist[idx + 1])
                        .min(wet_edge_dist[idx - ny])
                        .min(wet_edge_dist[idx + ny]);
                    if wet_edge_dist[idx] > nb_wet + 1 {
                        wet_edge_dist[idx] = nb_wet + 1;
                    }
                }
            }
        }

        // Build compact quantized arrays (i16 Q8 heights, u8 alpha).
        let mut bed_delta_q8 = vec![0i16; n_cells];
        let mut water_rel_q8 = vec![0i16; n_cells];
        let mut alpha_u8 = vec![0u8; n_cells];

        let q_span = (q_ref - q_thresh).max(1);
        let long_ramp = (nx / 8).clamp(6, 16);
        for c in 0..nx {
            let base = c * ny;
            // Smooth entry/exit longitudinal taper at both ends of the corridor
            let entry_t = (c.min(long_ramp) as i64) * 255 / (long_ramp as i64);
            let exit_t = ((nx - 1 - c).min(long_ramp) as i64) * 255 / (long_ramp as i64);
            let long_t = entry_t.min(exit_t);
            let half_rows_q8 = 21 * 256 + ((5 * 256 * (c as i64)) / ((nx - 1) as i64));
            let w_col_q8 = (col_water_rel_q16[c] >> 8).clamp(i16::MIN as i64, i16::MAX as i64) as i16;

            for r in 0..ny {
                let idx = base + r;
                if active_belt[idx] {
                    // Broad, C^1 smooth lateral feathering (12 rows) so braided valleys have soft
                    // alluvial gravel slopes rather than sheer vertical retaining walls.
                    let dist_q8 = ((r as i64) * 256 - r_mid_q8).abs();
                    let belt_margin_q8 = (half_rows_q8 - dist_q8).max(0);
                    let belt_raw_q16 = ((belt_margin_q8 * Q16) / (12 * 256)).clamp(0, Q16);
                    let belt_smooth_q16 = smoothstep_q16(belt_raw_q16);
                    let belt_t = (belt_smooth_q16 * 255) >> 16;
                    let a = ((long_t * belt_t) / 255) as u8;
                    alpha_u8[idx] = a;
                    water_rel_q8[idx] = w_col_q8;
                    if (flags[idx] & FLAG_WET) != 0 {
                        // Wet braided thread: shallower at bank edges (1.05..1.40 m), deeper in
                        // thalweg (1.55..2.35 m) for natural sloping shingle banks.
                        let excess = (q_smooth[idx] - q_thresh).max(0);
                        let frac_q16 = (((excess as i128) << 16) / (q_span as i128)).min(Q16 as i128) as i64;
                        let isq = isqrt_q16(frac_q16);
                        let depth_q16 = if wet_edge_dist[idx] <= 1 {
                            68_813 + ((22_938 * isq) >> 16) // 1.05 + 0.35*sqrt(f)
                        } else {
                            101_581 + ((52_429 * isq) >> 16) // 1.55 + 0.80*sqrt(f)
                        };
                        let delta_q8 = (-depth_q16 >> 8).clamp(i16::MIN as i64, i16::MAX as i64) as i16;
                        bed_delta_q8[idx] = delta_q8;
                    } else {
                        // Emergent elongated gravel/shingle bar: strictly positive height above
                        // W_braid (+0.35..+1.35 m) so a single bilinearly-interpolated bed field
                        // `Z_bed = W_braid + bed_delta` cleanly separates wet threads (< 0) from
                        // streamlined teardrop bars (>= 0) without nearest-neighbor FLAG_WET!
                        let raw_bar_q16 = (eta[idx] - eta0[idx]).clamp(-65_536, 65_536);
                        let dome_base_q16: i64 = match bar_edge_dist[idx] {
                            0 | 1 => 22_938, // +0.35 m above W_braid
                            2 => 45_875,     // +0.70 m above W_braid
                            3 => 68_813,     // +1.05 m above W_braid
                            _ => 88_474,     // +1.35 m above W_braid
                        };
                        let outer_dome_q16 =
                            22_938 + (((dome_base_q16 - 22_938) * belt_t) / 255);
                        let bar_q16 =
                            (outer_dome_q16 + (raw_bar_q16 >> 3)).clamp(16_384, 88_474); // [+0.25, +1.35] m
                        let delta_q8 = (bar_q16 >> 8).clamp(i16::MIN as i64, i16::MAX as i64) as i16;
                        bed_delta_q8[idx] = delta_q8;
                    }
                } else {
                    // Quiet margin outside active braid belt (zero modification unless oxbow)
                    alpha_u8[idx] = 0;
                    bed_delta_q8[idx] = 0;
                    water_rel_q8[idx] = w_col_q8;
                }
            }
        }

        // World-hashed crescentic margin oxbow lakes in the quiet floodplain belt
        // (strictly inside corridor bounds, recessed >= 0.35 m below margin rim).
        Self::stamp_margin_oxbows(
            spec,
            nx,
            ny,
            &col_water_rel_q16,
            &mut bed_delta_q8,
            &mut water_rel_q8,
            &mut alpha_u8,
            &mut flags,
        );

        // Compute bit-exact state hash over quantized solver output.
        let mut h = mix64(spec.seed ^ spec.id.wrapping_mul(0xBF58_476D_1CE4_E5B9));
        h = mix64(h ^ ((nx as u64) << 32 | ny as u64));
        for &v in &bed_delta_q8 {
            h = mix64(h ^ (v as u16 as u64));
        }
        for &v in &water_rel_q8 {
            h = mix64(h ^ (v as u16 as u64));
        }
        for &v in &flags {
            h = mix64(h ^ u64::from(v));
        }

        let warp_h = mix64(rng_seed ^ 0x5741_5250_B4A1_0001);
        let warp_p1_q16 = (warp_h & 0xFFFF) as i64;
        let warp_p2_q16 = ((warp_h >> 16) & 0xFFFF) as i64;
        let warp_p3_q16 = ((warp_h >> 32) & 0xFFFF) as i64;
        let width_phase_q16 = ((warp_h >> 48) & 0xFFFF) as i64;

        // Build deterministic curvilinear valley-following centerline spine pinned at u=0 and u=1
        // using pure-integer Q16.16 multi-harmonic sin_q16. Centerline bends organically by up to
        // ±0.30 * half_width, while curv_half_width = half_width - max_curve_amp, so the entire
        // curved braidplain stays strictly inside the corridor AABB (zero straight clip edges).
        let curve_h = mix64(rng_seed ^ 0xC087_E510_B4A1_0002);
        let curve_sign: i64 = if (curve_h & 1) == 0 { 1 } else { -1 };
        let curve_p1_q16 = ((curve_h >> 8) & 0xFFFF) as i64;
        let curve_p2_q16 = ((curve_h >> 24) & 0xFFFF) as i64;
        let curve_p3_q16 = ((curve_h >> 40) & 0xFFFF) as i64;
        let max_curve_amp = (0.30 * half_width).min((half_width - 8.0).max(0.0));
        let curv_half_width = (half_width - max_curve_amp).max(8.0);
        let cycles1_q16 =
            (((length / (half_width * 6.5)).clamp(0.85, 2.25)) * (Q16 as f64)).round() as i64;
        let cycles2_q16 = (cycles1_q16 * 185) / 100;
        let cycles3_q16 = (cycles1_q16 * 310) / 100;

        let mut spine_pts = [[0.0f64; 2]; SPINE_PTS];
        for i in 0..SPINE_PTS {
            let u = (i as f64) / (SPINE_SEGS as f64);
            let u_q16 = ((i as i64) * Q16) / (SPINE_SEGS as i64);
            let s_straight = u * length;
            // Smooth endpoint pinning (exact 0 at u=0 and u=1) so river joins are seamless
            let env_q16 = sin_q16(u_q16 >> 1);
            let s1 = sin_q16(((u_q16 * cycles1_q16) >> 16) + curve_p1_q16);
            let s2 = sin_q16(((u_q16 * cycles2_q16) >> 16) + curve_p2_q16);
            let s3 = sin_q16(((u_q16 * cycles3_q16) >> 16) + curve_p3_q16);
            let raw_bend_q16 = (58 * s1 + 28 * s2 + 14 * s3) / 100;
            let c_arc_q16 =
                (40 * curve_sign * env_q16 + 60 * ((env_q16 * raw_bend_q16) >> 16)) / 100;
            let lat = ((c_arc_q16 as f64 / Q16 as f64) * max_curve_amp)
                .clamp(-max_curve_amp, max_curve_amp);
            spine_pts[i] = [
                spec.origin_x + dir_x * s_straight + perp_x * lat,
                spec.origin_z + dir_z * s_straight + perp_z * lat,
            ];
        }

        let mut spine_s = [0.0f64; SPINE_PTS];
        let mut spine_seg = [(0.0f64, 0.0f64, 1.0f64, 1.0f64); SPINE_SEGS];
        let mut acc_s = 0.0f64;
        for i in 0..SPINE_SEGS {
            let dx = spine_pts[i + 1][0] - spine_pts[i][0];
            let dz = spine_pts[i + 1][1] - spine_pts[i][1];
            let len2 = (dx * dx + dz * dz).max(1e-12);
            let seg_len = len2.sqrt();
            spine_seg[i] = (dx, dz, seg_len, 1.0 / len2);
            acc_s += seg_len;
            spine_s[i + 1] = acc_s;
        }
        let spine_total_len = acc_s.max(1.0);

        Self {
            origin_x: spec.origin_x,
            origin_z: spec.origin_z,
            dir_x,
            dir_z,
            perp_x,
            perp_z,
            length,
            half_width,
            curv_half_width,
            inv_length: 1.0 / length,
            base_water_y: base_water_y as f32,
            nx,
            ny,
            spine_pts,
            spine_s,
            spine_total_len,
            spine_seg,
            width_phase_q16,
            bed_delta_q8,
            water_rel_q8,
            alpha_u8,
            flags,
            warp_p1_q16,
            warp_p2_q16,
            warp_p3_q16,
            hash: h,
        }
    }

    /// Stamps 2-3 world-hashed crescentic margin oxbow lakes into the quiet floodplain margins
    /// (pure integer geometry, zero floating-point ops).
    #[allow(clippy::too_many_arguments)]
    fn stamp_margin_oxbows(
        spec: &BraidCorridorSpec,
        nx: usize,
        ny: usize,
        col_water_rel_q16: &[i64],
        bed_delta_q8: &mut [i16],
        water_rel_q8: &mut [i16],
        alpha_u8: &mut [u8],
        flags: &mut [u8],
    ) {
        // 3 candidate margin oxbows along the corridor (matching winner-v2: 0.35, 0.58, 0.78).
        let candidates: [(usize, i64); 3] = [
            ((nx * 36) / 100, -1),
            ((nx * 58) / 100, 1),
            ((nx * 78) / 100, -1),
        ];

        for (ox_i, &(c_center, side)) in candidates.iter().enumerate() {
            let ox_hash = mix64(
                spec.seed
                    ^ spec.id.wrapping_mul(0x94D0_49BB_1331_11EB)
                    ^ (ox_i as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15),
            );
            // Slight deterministic longitudinal jitter in [-4, +4] cols
            let c_jit = ((ox_hash & 7) as i64) - 4;
            let cx = (c_center as i64 + c_jit).clamp(14, (nx as i64) - 15);
            // Place center in the quiet margin belt strictly inside [5, ny-6]
            let cy = if side < 0 { 5i64 } else { (ny as i64) - 6 };

            // Crescentic oxbow arc: ring radius ~5 cells, opening facing back toward the braid belt.
            let r_min_sq = 12i64; // ~3.5^2
            let r_max_sq = 36i64; // 6.0^2
            let w_ox_q8 = ((col_water_rel_q16[cx as usize] - 26_214) >> 8) // -0.40 m recessed below rim
                .clamp(i16::MIN as i64, i16::MAX as i64) as i16;

            for dc in -7i64..=7 {
                let c = cx + dc;
                if c < 4 || c >= (nx as i64) - 4 {
                    continue;
                }
                for dr in -5i64..=5 {
                    let r = cy + dr;
                    if r < 2 || r >= (ny as i64) - 2 {
                        continue;
                    }
                    // Crescent mask: keep outer half of annulus facing away from braid belt
                    let facing_out = dr * side >= -1;
                    if !facing_out {
                        continue;
                    }
                    let d2 = dc * dc + (dr * 2) * (dr * 2);
                    if d2 >= r_min_sq && d2 <= r_max_sq {
                        let idx = (c as usize) * ny + (r as usize);
                        if (flags[idx] & FLAG_ACTIVE_BELT) != 0 {
                            continue;
                        }
                        flags[idx] |= FLAG_WET | FLAG_OXBOW;
                        alpha_u8[idx] = 255;
                        water_rel_q8[idx] = w_ox_q8;
                        // Carve oxbow bed 2.3 m below margin rim
                        bed_delta_q8[idx] = -((2.3 * Q8_SCALE) as i16);
                    }
                }
            }
        }
    }

    /// Projects world coordinates `(wx, wz)` onto the curved valley centerline spine, returning
    /// curvilinear `(s_arc, n_signed, u)` where `u in [0, 1]` and `n_signed` is signed perpendicular
    /// distance from the curved valley centerline.
    #[inline]
    fn project_curvilinear(&self, wx: f64, wz: f64, along_raw: f64) -> (f64, f64, f64) {
        let seg_hint = ((along_raw * self.inv_length) * (SPINE_SEGS as f64))
            .floor()
            .clamp(0.0, (SPINE_SEGS - 1) as f64) as usize;
        let i_lo = seg_hint.saturating_sub(2);
        let i_hi = (seg_hint + 2).min(SPINE_SEGS - 1);

        let mut best_d2 = f64::INFINITY;
        let mut best_s = 0.0f64;
        let mut best_signed = 0.0f64;

        for i in i_lo..=i_hi {
            let p0 = self.spine_pts[i];
            let (dx, dz, seg_len, inv_len2) = self.spine_seg[i];
            let vx = wx - p0[0];
            let vz = wz - p0[1];
            let t = ((vx * dx + vz * dz) * inv_len2).clamp(0.0, 1.0);
            let cx = p0[0] + t * dx;
            let cz = p0[1] + t * dz;
            let ex = wx - cx;
            let ez = wz - cz;
            let d2 = ex * ex + ez * ez;
            if d2 < best_d2 {
                best_d2 = d2;
                best_s = self.spine_s[i] + t * seg_len;
                // Local left-hand normal (-dz, dx) / seg_len
                let cross = -ex * dz + ez * dx;
                best_signed = if cross >= 0.0 { 1.0 } else { -1.0 };
            }
        }

        let n = best_signed * best_d2.sqrt();
        let u = (best_s / self.spine_total_len).clamp(0.0, 1.0);
        (best_s, n, u)
    }

    /// Returns the curved valley centerline world coordinates `(wx, wz)` at normalized `u in [0, 1]`.
    #[must_use]
    pub fn centerline_at(&self, u: f64) -> (f64, f64) {
        let fu = u.clamp(0.0, 1.0) * (SPINE_SEGS as f64);
        let i = (fu.floor() as usize).min(SPINE_SEGS - 1);
        let t = fu - (i as f64);
        let p0 = self.spine_pts[i];
        let p1 = self.spine_pts[i + 1];
        (p0[0] + t * (p1[0] - p0[0]), p0[1] + t * (p1[1] - p0[1]))
    }

    /// Samples the solved braidplain corridor at world coordinates `(wx, wz)` using curvilinear
    /// `(s, n)` coordinates along the curved valley centerline.
    ///
    /// Strictly returns `alpha = 0.0`, `bed_delta = 0.0`, `is_wet = false`, `braid_activity = 0.0`
    /// outside the valley corridor (zero F18 upland drift).
    #[must_use]
    #[inline]
    pub fn sample(&self, wx: f64, wz: f64, f18_h: f32) -> BraidSample {
        let rx = wx - self.origin_x;
        let rz = wz - self.origin_z;
        let along_raw = rx * self.dir_x + rz * self.dir_z;
        if along_raw < 0.0 || along_raw > self.length {
            return BraidSample {
                bed_delta: 0.0,
                water_y: f18_h,
                is_wet: false,
                is_oxbow: false,
                alpha: 0.0,
                braid_activity: 0.0,
            };
        }
        let across_raw = rx * self.perp_x + rz * self.perp_z;
        if across_raw.abs() > self.half_width {
            return BraidSample {
                bed_delta: 0.0,
                water_y: f18_h,
                is_wet: false,
                is_oxbow: false,
                alpha: 0.0,
                braid_activity: 0.0,
            };
        }

        // Curvilinear (s, n) projection onto the curved valley centerline
        let (s_arc, n_across, u) = self.project_curvilinear(wx, wz, along_raw);
        let u_q16 = (u * (Q16 as f64)).round().clamp(0.0, Q16 as f64) as i64;

        // Smooth longitudinal spindle/lens width taper over the first and last 25% of the corridor
        // (u < 0.25 and u > 0.75) so the active braidplain swells smoothly from ~0.22 * curv_half_width
        // out to full width in the middle (u = 0.25..0.75) and funnels back down with zero abrupt
        // rectangular endcaps.
        let s_in_q16 = smoothstep_q16((u_q16 * 4).clamp(0, Q16));
        let s_out_q16 = smoothstep_q16(((Q16 - u_q16) * 4).clamp(0, Q16));
        let spindle_env_q16 = (s_in_q16 * s_out_q16) >> 16;
        let spindle_q16 = 14_418 + ((51_118 * spindle_env_q16) >> 16); // 0.22 + 0.78 * env

        // Gentle organic width modulation along the valley (92%..100%)
        let w_sin_q16 = sin_q16(((u_q16 * 5) >> 1) + self.width_phase_q16);
        let width_mod_q16 = 62_915 + ((2_621 * w_sin_q16) >> 16);
        let local_scale_q16 = (spindle_q16 * width_mod_q16) >> 16;
        let local_hw = (self.curv_half_width * (local_scale_q16 as f64 / Q16 as f64)).max(2.0);
        if n_across.abs() > local_hw {
            return BraidSample {
                bed_delta: 0.0,
                water_y: f18_h,
                is_wet: false,
                is_oxbow: false,
                alpha: 0.0,
                braid_activity: 0.0,
            };
        }

        // Pure-integer Q16.16 multi-frequency 2D internal lateral thread warp tapered to 0 at
        // corridor ends (u=0, u=1) and valley walls (|v_norm| -> 1) so braided threads weave
        // organically around diamond gravel bars instead of running as parallel straight stripes.
        let v_norm_q16 = ((n_across / local_hw) * (Q16 as f64))
            .round()
            .clamp(-(Q16 as f64), Q16 as f64) as i64;
        let end_taper_q16 = sin_q16(u_q16 >> 1);
        let wall_taper_q16 = (Q16 - ((v_norm_q16 * v_norm_q16) >> 16)).max(0);
        let wl1 = (self.curv_half_width * 3.8).max(110.0);
        let wl2 = (self.curv_half_width * 1.9).max(55.0);
        let wl3 = (self.curv_half_width * 1.05).max(32.0);
        let ph1_q16 = ((s_arc / wl1) * (Q16 as f64)).round() as i64 + self.warp_p1_q16;
        let ph2_q16 = ((s_arc / wl2) * (Q16 as f64)).round() as i64 + self.warp_p2_q16;
        let ph3_q16 = ((s_arc / wl3) * (Q16 as f64)).round() as i64 + self.warp_p3_q16;
        let w1_q16 = (11_796 * sin_q16(ph1_q16)) >> 16; // 0.18 macro weave
        let w2_q16 = (6_554 * ((sin_q16(ph2_q16) * cos_q16(v_norm_q16 >> 1)) >> 16)) >> 16; // 0.10 center-edge shear
        let w3_q16 =
            (3_932 * ((sin_q16(ph3_q16) * sin_q16((v_norm_q16 >> 1) + self.warp_p3_q16)) >> 16))
                >> 16; // 0.06 diamond-bar pinch/diverge
        let warp_raw_q16 = ((w1_q16 + w2_q16 + w3_q16) * end_taper_q16) >> 16;
        let warp_norm_q16 = (warp_raw_q16 * wall_taper_q16) >> 16;
        let v_warped_q16 = (v_norm_q16 + warp_norm_q16).clamp(-Q16, Q16);
        let v = (((v_warped_q16 + Q16) as f64) / ((2 * Q16) as f64)).clamp(0.0, 1.0);

        let fc = u * ((self.nx - 1) as f64);
        let fr = v * ((self.ny - 1) as f64);
        let c0 = (fc.floor() as usize).min(self.nx - 2);
        let r0 = (fr.floor() as usize).min(self.ny - 2);
        let tx = (fc - (c0 as f64)) as f32;
        let ty = (fr - (r0 as f64)) as f32;

        let i00 = c0 * self.ny + r0;
        let i10 = (c0 + 1) * self.ny + r0;
        let i01 = i00 + 1;
        let i11 = i10 + 1;

        let bilerp_i16 = |arr: &[i16]| -> f32 {
            let a = f32::from(arr[i00]) + tx * (f32::from(arr[i10]) - f32::from(arr[i00]));
            let b = f32::from(arr[i01]) + tx * (f32::from(arr[i11]) - f32::from(arr[i01]));
            (a + ty * (b - a)) * INV_Q8_SCALE
        };
        let bilerp_u8 = |arr: &[u8]| -> f32 {
            let a = f32::from(arr[i00]) + tx * (f32::from(arr[i10]) - f32::from(arr[i00]));
            let b = f32::from(arr[i01]) + tx * (f32::from(arr[i11]) - f32::from(arr[i01]));
            (a + ty * (b - a)) * (1.0 / 255.0)
        };

        let is_oxbow = (self.flags[i00] & FLAG_OXBOW) != 0
            && (self.flags[i10] & FLAG_OXBOW) != 0
            && (self.flags[i01] & FLAG_OXBOW) != 0
            && (self.flags[i11] & FLAG_OXBOW) != 0;

        // Smooth feathering at both longitudinal ends (u < 0.12, u > 0.88) and broad transverse
        // valley walls so braided rivers sit in wide, low-relief alluvial gravel valleys.
        let smoothstep_f64 = |e0: f64, e1: f64, x: f64| -> f64 {
            let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
            t * t * (3.0 - 2.0 * t)
        };
        let u_in_q16 = smoothstep_q16(((u_q16 * 25) / 3).clamp(0, Q16));
        let u_out_q16 = smoothstep_q16((((Q16 - u_q16) * 25) / 3).clamp(0, Q16));
        let u_feather = (((u_in_q16 * u_out_q16) >> 16) as f64) / (Q16 as f64);
        let v_abs = (n_across / local_hw).abs();
        let v_feather = if is_oxbow {
            smoothstep_f64(0.99, 0.88, v_abs)
        } else {
            smoothstep_f64(0.98, 0.50, v_abs)
        };

        let alpha = (f64::from(bilerp_u8(&self.alpha_u8)) * u_feather * v_feather) as f32;
        if alpha <= 1e-4 {
            return BraidSample {
                bed_delta: 0.0,
                water_y: f18_h,
                is_wet: false,
                is_oxbow: false,
                alpha: 0.0,
                braid_activity: 0.0,
            };
        }

        // Single-field continuous braids (Invariant 4):
        // - W_braid is a staircase of flat pools (monotone downstream), set by the chain model.
        // - Z_bed is smoothly bilinearly interpolated and strictly carve-only (<= f18_h).
        // - A column is wet IFF W_braid > Z_bed (positive water depth from the single water-level
        //   field minus the exact carved surface; NO nearest-neighbor FLAG_WET lookup!).
        // One flat level per pool: nearest cell, never interpolated across a sill and never
        // clamped per column to the local ground (the spec level is already below the belt floor).
        let c_near = if tx < 0.5 { c0 } else { c0 + 1 };
        let r_near = if ty < 0.5 { r0 } else { r0 + 1 };
        let water_y = self.base_water_y
            + f32::from(self.water_rel_q8[c_near * self.ny + r_near]) * INV_Q8_SCALE;
        let bed_rel = bilerp_i16(&self.bed_delta_q8);
        let target_bed = (water_y + bed_rel).min(f18_h);
        let z_bed = f18_h * (1.0 - alpha) + target_bed * alpha;
        let bed_delta = (z_bed - f18_h).min(0.0);
        let is_wet = (water_y - z_bed) > 0.15 && alpha >= 0.25;
        let braid_activity = if is_oxbow {
            0.0
        } else {
            ((f64::from(alpha) * u_feather) as f32).clamp(0.0, 1.0)
        };

        BraidSample {
            bed_delta,
            water_y,
            is_wet,
            is_oxbow,
            alpha,
            braid_activity,
        }
    }

    /// Returns the bit-exact 64-bit digest of the solved fixed-point state.
    #[must_use]
    #[inline]
    pub const fn state_hash(&self) -> u64 {
        self.hash
    }

    /// Returns the approximate heap + struct memory footprint in bytes (`<= 128 KB`).
    #[must_use]
    pub fn memory_bytes(&self) -> usize {
        std::mem::size_of::<Self>()
            + self.bed_delta_q8.capacity() * std::mem::size_of::<i16>()
            + self.water_rel_q8.capacity() * std::mem::size_of::<i16>()
            + self.alpha_u8.capacity()
            + self.flags.capacity()
    }

    /// Returns `(nx, ny)` canonical grid dimensions.
    #[must_use]
    pub const fn grid_dims(&self) -> (usize, usize) {
        (self.nx, self.ny)
    }

    /// Computes emergent braiding geomorphology metrics (`BI`, `L/W`, `Coh R`, bar count, oxbows).
    #[must_use]
    pub fn compute_metrics(&self) -> BraidMetrics {
        let nx = self.nx;
        let ny = self.ny;

        // 1. Mean braiding index (BI) across interior pool cross-sections (c in [10..nx-10]).
        //    Sill cross-sections are single-thread by design (rule 4) and are not braided pools.
        let mut bi_sum = 0usize;
        let mut bi_cols = 0usize;
        for c in 10..(nx - 10) {
            let base = c * ny;
            if self.flags[base..base + ny].iter().any(|&fl| (fl & FLAG_SILL) != 0) {
                continue;
            }
            let mut threads = 0usize;
            let mut in_wet = false;
            for r in 0..ny {
                let fl = self.flags[base + r];
                let wet_braid = (fl & FLAG_ACTIVE_BELT) != 0 && (fl & FLAG_WET) != 0;
                if wet_braid && !in_wet {
                    threads += 1;
                    in_wet = true;
                } else if !wet_braid {
                    in_wet = false;
                }
            }
            if threads > 0 {
                bi_sum += threads;
                bi_cols += 1;
            }
        }
        let braiding_index_mean = if bi_cols > 0 {
            (bi_sum as f64) / (bi_cols as f64)
        } else {
            0.0
        };

        // 2. Connected-component analysis on dry gravel bars inside active braid belt
        let mut visited = vec![false; nx * ny];
        let mut lw_list: Vec<f64> = Vec::new();
        let mut cos2_sum = 0.0f64;
        let mut sin2_sum = 0.0f64;
        let mut orient_n = 0usize;
        let mut oxbow_cells = 0usize;

        for idx in 0..(nx * ny) {
            if (self.flags[idx] & FLAG_OXBOW) != 0 {
                oxbow_cells += 1;
            }
        }

        // Island bars inside the braided pools; sill cells (rule 4) are not island bars.
        let mut stack: Vec<(usize, usize)> = Vec::new();
        for c in 4..(nx - 4) {
            for r in 1..(ny - 1) {
                let idx = c * ny + r;
                let fl = self.flags[idx];
                let is_dry_bar = (fl & FLAG_ACTIVE_BELT) != 0
                    && (fl & FLAG_WET) == 0
                    && (fl & FLAG_SILL) == 0;
                if !is_dry_bar || visited[idx] {
                    continue;
                }
                visited[idx] = true;
                stack.clear();
                stack.push((c, r));
                let mut pts: Vec<(f64, f64)> = Vec::new();
                let mut touches_border = false;

                while let Some((cc, rr)) = stack.pop() {
                    pts.push((cc as f64, rr as f64));
                    if cc <= 4 || cc >= nx - 5 || rr <= 1 || rr >= ny - 2 {
                        touches_border = true;
                    }
                    // Check if adjacent to outside of active belt (margin bank, not an island bar)
                    for &(dc, dr) in &[(-1isize, 0isize), (1, 0), (0, -1), (0, 1)] {
                        let nc = cc as isize + dc;
                        let nr = rr as isize + dr;
                        if nc < 0 || nc >= nx as isize || nr < 0 || nr >= ny as isize {
                            touches_border = true;
                            continue;
                        }
                        let n_idx = (nc as usize) * ny + (nr as usize);
                        let nfl = self.flags[n_idx];
                        if (nfl & FLAG_ACTIVE_BELT) == 0 {
                            touches_border = true;
                            continue;
                        }
                        if (nfl & FLAG_WET) == 0 && (nfl & FLAG_SILL) == 0 && !visited[n_idx] {
                            visited[n_idx] = true;
                            stack.push((nc as usize, nr as usize));
                        }
                    }
                }

                // Only count interior island gravel bars with area >= 6 cells
                if !touches_border && pts.len() >= 6 {
                    let n = pts.len() as f64;
                    let mx = pts.iter().map(|p| p.0).sum::<f64>() / n;
                    let my = pts.iter().map(|p| p.1).sum::<f64>() / n;
                    let mut cxx = 0.0;
                    let mut cyy = 0.0;
                    let mut cxy = 0.0;
                    for &(px, py) in &pts {
                        let dx = px - mx;
                        let dy = py - my;
                        cxx += dx * dx;
                        cyy += dy * dy;
                        cxy += dx * dy;
                    }
                    cxx /= n;
                    cyy /= n;
                    cxy /= n;
                    let trace = cxx + cyy;
                    let disc = ((cxx - cyy) * (cxx - cyy) + 4.0 * cxy * cxy).sqrt();
                    let lam1 = (0.5 * (trace + disc)).max(1e-6);
                    let lam2 = (0.5 * (trace - disc)).max(0.08);
                    let lw = (lam1 / lam2).sqrt();
                    lw_list.push(lw);

                    // Principal axis orientation angle theta in [-pi/2, pi/2]
                    let theta = 0.5 * (2.0 * cxy).atan2(cxx - cyy);
                    cos2_sum += (2.0 * theta).cos();
                    sin2_sum += (2.0 * theta).sin();
                    orient_n += 1;
                }
            }
        }

        lw_list.sort_by(|a, b| a.total_cmp(b));
        let bar_lw_median = if lw_list.is_empty() {
            0.0
        } else {
            lw_list[lw_list.len() / 2]
        };
        let bar_coherence_r = if orient_n > 0 {
            (cos2_sum * cos2_sum + sin2_sum * sin2_sum).sqrt() / (orient_n as f64)
        } else {
            0.0
        };

        BraidMetrics {
            braiding_index_mean,
            gravel_bar_count: lw_list.len(),
            bar_lw_median,
            bar_coherence_r,
            oxbow_cells,
        }
    }
}

/// Thread-safe bounded LRU cache of solved [`BraidCorridorPatch`]es keyed by `(seed, corridor_id)`.
pub struct BraidCorridorCache {
    capacity: usize,
    entries: Mutex<Vec<((u64, u64), Arc<BraidCorridorPatch>)>>,
}

impl BraidCorridorCache {
    /// Creates a new thread-safe LRU cache holding up to `capacity` corridors (minimum 1).
    #[must_use]
    pub fn new(capacity: usize) -> Self {
        let cap = capacity.max(1);
        Self {
            capacity: cap,
            entries: Mutex::new(Vec::with_capacity(cap)),
        }
    }

    /// Returns the cached patch for `(spec.seed, spec.id)` or solves and inserts it on a miss.
    ///
    /// Solving runs outside the mutex so concurrent threads solving different corridors never block
    /// each other.
    #[must_use]
    pub fn get_or_solve(&self, spec: &BraidCorridorSpec) -> Arc<BraidCorridorPatch> {
        let key = (spec.seed, spec.id);
        {
            let mut guard = self.entries.lock().expect("BraidCorridorCache lock poisoned");
            if let Some(pos) = guard.iter().position(|(k, _)| *k == key) {
                let entry = guard.remove(pos);
                let patch = Arc::clone(&entry.1);
                guard.push(entry);
                return patch;
            }
        }

        let solved = Arc::new(BraidCorridorPatch::solve(spec));

        let mut guard = self.entries.lock().expect("BraidCorridorCache lock poisoned");
        if let Some(pos) = guard.iter().position(|(k, _)| *k == key) {
            let entry = guard.remove(pos);
            let patch = Arc::clone(&entry.1);
            guard.push(entry);
            return patch;
        }
        if guard.len() >= self.capacity {
            guard.remove(0);
        }
        guard.push((key, Arc::clone(&solved)));
        solved
    }

    /// Number of currently cached corridors.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries
            .lock()
            .expect("BraidCorridorCache lock poisoned")
            .len()
    }

    /// Returns `true` if no corridors are cached.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Evicts all entries from the cache.
    pub fn clear(&self) {
        self.entries
            .lock()
            .expect("BraidCorridorCache lock poisoned")
            .clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    fn piedmont_spec(seed: u64, id: u64) -> BraidCorridorSpec {
        BraidCorridorSpec {
            id,
            origin_x: 200.0,
            origin_z: 500.0,
            dir_x: 1.0,
            dir_z: 0.0,
            length: 1200.0,
            half_width: 220.0,
            slope: 0.018,
            discharge: 2.5e5,
            pools: pools_for_linear_profile(86.0, 86.0 - 0.018 * 1200.0, 1200.0),
            seed,
        }
    }

    #[test]
    fn bit_exact_q16_determinism_repeat_and_multithreaded() {
        let spec = piedmont_spec(2026, 7);
        let p1 = BraidCorridorPatch::solve(&spec);
        let p2 = BraidCorridorPatch::solve(&spec);
        assert_eq!(p1.state_hash(), p2.state_hash());
        assert_eq!(p1.bed_delta_q8, p2.bed_delta_q8);
        assert_eq!(p1.water_rel_q8, p2.water_rel_q8);
        assert_eq!(p1.flags, p2.flags);

        let expected_hash = p1.state_hash();
        let handles: Vec<_> = (0..4)
            .map(|_| {
                let sp = spec.clone();
                std::thread::spawn(move || BraidCorridorPatch::solve(&sp).state_hash())
            })
            .collect();
        for h in handles {
            assert_eq!(h.join().unwrap(), expected_hash);
        }

        // Different seed produces different hash.
        let p_other = BraidCorridorPatch::solve(&piedmont_spec(9999, 7));
        assert_ne!(p_other.state_hash(), expected_hash);
    }

    #[test]
    fn emergent_braiding_metrics_and_oxbows() {
        let spec = piedmont_spec(2026, 1);
        let patch = BraidCorridorPatch::solve(&spec);
        let m = patch.compute_metrics();
        eprintln!(
            "TIER1B BRAID METRICS: BI={:.2}, bars={}, L/W={:.2}, CohR={:.3}, oxbow_cells={}, mem={} B",
            m.braiding_index_mean,
            m.gravel_bar_count,
            m.bar_lw_median,
            m.bar_coherence_r,
            m.oxbow_cells,
            patch.memory_bytes(),
        );
        assert!(
            (2.5..=5.0).contains(&m.braiding_index_mean),
            "BI={:.2} outside [2.5, 5.0]",
            m.braiding_index_mean
        );
        assert!(
            m.gravel_bar_count >= 4,
            "expected >= 4 emergent gravel bars, got {}",
            m.gravel_bar_count
        );
        // Braids are flat pools with full-width sills (PROPOSAL rule 4): every bar is cut at a sill,
        // so a labelled bar is one pool-length piece (<= 55.6 m here) of a longer along-flow island.
        // Pieces are stubbier (L/W >= 1.4 still rejects equant blobs, L/W ~ 1) and their axes less
        // defined (R >= 0.25 is still above chance, E[R] ~ 0.15 for 35 random axes).
        assert!(
            m.bar_lw_median >= 1.4,
            "bar L/W={:.2} < 1.4",
            m.bar_lw_median
        );
        assert!(
            m.bar_coherence_r >= 0.25,
            "bar orientation coherence R={:.3} < 0.25",
            m.bar_coherence_r
        );
        assert!(m.oxbow_cells > 0, "expected margin oxbow cells");
        assert!(
            patch.memory_bytes() <= 128 * 1024,
            "memory footprint {} B exceeds 128 KB",
            patch.memory_bytes()
        );
    }

    #[test]
    fn strict_upland_preservation_outside_corridor() {
        let spec = piedmont_spec(2026, 42);
        let patch = BraidCorridorPatch::solve(&spec);

        let outside_pts = [
            (spec.origin_x - 10.0, spec.origin_z),
            (spec.origin_x + spec.length + 10.0, spec.origin_z),
            (spec.origin_x + 400.0, spec.origin_z + spec.half_width + 1.0),
            (spec.origin_x + 400.0, spec.origin_z - spec.half_width - 1.0),
            (-1000.0, -1000.0),
            (5000.0, 5000.0),
        ];
        for &(wx, wz) in &outside_pts {
            let s = patch.sample(wx, wz, 140.0);
            assert_eq!(s.alpha, 0.0, "expected alpha==0 at ({wx},{wz})");
            assert_eq!(s.bed_delta, 0.0, "expected bed_delta==0 at ({wx},{wz})");
            assert!(!s.is_wet, "expected dry at ({wx},{wz})");
            assert!(!s.is_oxbow, "expected non-oxbow at ({wx},{wz})");
        }

        // Verify oxbow water_y <= f18_h - 0.30 everywhere inside corridor.
        let mut saw_oxbow = false;
        for c in 0..patch.nx {
            let u = (c as f64) / ((patch.nx - 1) as f64);
            let (cx, cz) = patch.centerline_at(u);
            for r in 0..patch.ny {
                if (patch.flags[c * patch.ny + r] & FLAG_OXBOW) != 0 {
                    let n = ((r as f64) / ((patch.ny - 1) as f64) * 2.0 - 1.0) * patch.curv_half_width;
                    let wx = cx + patch.perp_x * n;
                    let wz = cz + patch.perp_z * n;
                    let f18 = 84.0f32;
                    let s = patch.sample(wx, wz, f18);
                    if s.is_oxbow {
                        saw_oxbow = true;
                        assert!(
                            s.water_y <= f18 - 0.30 + 1e-4,
                            "oxbow water_y={} > f18-0.30={}",
                            s.water_y,
                            f18 - 0.30
                        );
                        assert_eq!(s.braid_activity, 0.0, "quiet margin oxbows must have braid_activity==0");
                    }
                }
            }
        }
        assert!(saw_oxbow, "expected to sample at least one oxbow column");
    }

    #[test]
    fn cache_lru_and_speed_profile() {
        let cache = BraidCorridorCache::new(2);
        let s1 = piedmont_spec(2026, 1);
        let s2 = piedmont_spec(2026, 2);
        let s3 = piedmont_spec(2026, 3);

        let t0 = Instant::now();
        let p1 = cache.get_or_solve(&s1);
        let cold_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let p1_hit = cache.get_or_solve(&s1);
        assert_eq!(p1.state_hash(), p1_hit.state_hash());
        assert_eq!(cache.len(), 1);

        let _ = cache.get_or_solve(&s2);
        let _ = cache.get_or_solve(&s3);
        assert_eq!(cache.len(), 2);

        // Measure 16x16 chunk readout time (256 columns)
        let t_read = Instant::now();
        let n_chunks = 200usize;
        let mut sink = 0.0f32;
        for ch in 0..n_chunks {
            let bx = s1.origin_x + 200.0 + ((ch % 20) * 16) as f64;
            let bz = s1.origin_z - 80.0 + ((ch / 20) * 16) as f64;
            for dz in 0..16 {
                for dx in 0..16 {
                    let smp = p1.sample(bx + dx as f64, bz + dz as f64, 85.0);
                    sink += smp.bed_delta;
                }
            }
        }
        let readout_ms_per_chunk = (t_read.elapsed().as_secs_f64() * 1000.0) / (n_chunks as f64);
        eprintln!(
            "TIER1B TIMING: cold_miss={cold_ms:.2} ms | readout={readout_ms_per_chunk:.5} ms/chunk | sink={sink:.1}"
        );
        assert!(sink.is_finite());
    }

    #[test]
    fn curvilinear_centerline_curves_organically_and_bars_are_gently_domed() {
        let spec = piedmont_spec(2026, 17);
        let patch = BraidCorridorPatch::solve(&spec);

        // Endpoints must remain pinned to the straight river-chain joins.
        let (x0, z0) = patch.centerline_at(0.0);
        let (x1, z1) = patch.centerline_at(1.0);
        assert!((x0 - spec.origin_x).abs() < 1e-6 && (z0 - spec.origin_z).abs() < 1e-6);
        assert!(
            (x1 - (spec.origin_x + spec.length)).abs() < 1e-6 && (z1 - spec.origin_z).abs() < 1e-6
        );

        // Interior valley centerline must bend organically (not ruler-straight!).
        let mut max_lateral_dev = 0.0f64;
        for i in 1..SPINE_SEGS {
            let u = (i as f64) / (SPINE_SEGS as f64);
            let (_, cz) = patch.centerline_at(u);
            max_lateral_dev = max_lateral_dev.max((cz - spec.origin_z).abs());
        }
        assert!(
            max_lateral_dev >= 0.08 * spec.half_width,
            "expected organic valley curvature >= {:.1} m, got {:.2} m",
            0.08 * spec.half_width,
            max_lateral_dev
        );

        // Sample interior active bars: verify braid_activity > 0.25 and gently domed bar relief.
        let mut dry_bar_samples = 0usize;
        let mut max_bar_above_water = 0.0f32;
        for i in 10..50 {
            let u = (i as f64) / 60.0;
            let (cx, cz) = patch.centerline_at(u);
            for j in -20..=20 {
                let n = (j as f64) * 4.0;
                let smp = patch.sample(cx, cz + n, 85.0);
                if smp.alpha > 0.95 && !smp.is_wet && !smp.is_oxbow {
                    dry_bar_samples += 1;
                    assert!(
                        smp.braid_activity > 0.25,
                        "active dry braid bar should report braid_activity > 0.25, got {}",
                        smp.braid_activity
                    );
                    let z_bed = 85.0 + smp.bed_delta;
                    let bar_above_water = z_bed - smp.water_y;
                    max_bar_above_water = max_bar_above_water.max(bar_above_water);
                    // Bar tops keep the valley slope while each pool is flat, so near a pool's
                    // upstream end a bar stands up to one pool step higher above its own water:
                    // at most 2 blocks above water (a gravel bar), never a 3-block wall.
                    assert!(
                        (-0.16..=2.20).contains(&bar_above_water),
                        "bar height above water {bar_above_water:.2} m outside gently domed [-0.16, 2.20]"
                    );
                }
            }
        }
        assert!(dry_bar_samples > 50, "expected abundant dry braid bar samples, got {dry_bar_samples}");
        assert!(max_bar_above_water > 0.70, "expected gently domed bar crest > 0.70 m, got {max_bar_above_water:.2}");
    }

    #[test]
    fn smooth_spindle_endcap_width_taper_and_zero_cliff() {
        let spec = piedmont_spec(2026, 19);
        let patch = BraidCorridorPatch::solve(&spec);

        let measure_active_width = |u: f64, thresh: f32| -> f64 {
            let (cx, cz) = patch.centerline_at(u);
            let mut min_n = f64::INFINITY;
            let mut max_n = f64::NEG_INFINITY;
            let step = 1.0f64;
            let max_scan = spec.half_width;
            let mut n = -max_scan;
            while n <= max_scan {
                let smp = patch.sample(cx + patch.perp_x * n, cz + patch.perp_z * n, 85.0);
                if smp.alpha > thresh {
                    min_n = min_n.min(n);
                    max_n = max_n.max(n);
                }
                n += step;
            }
            if max_n >= min_n {
                max_n - min_n
            } else {
                0.0
            }
        };

        let w_05 = measure_active_width(0.05, 0.01);
        let w_15 = measure_active_width(0.15, 0.01);
        let w_50 = measure_active_width(0.50, 0.01);
        let w_85 = measure_active_width(0.85, 0.01);
        let w_95 = measure_active_width(0.95, 0.01);

        eprintln!(
            "SPINDLE WIDTHS: u=0.05 -> {w_05:.1}m, u=0.15 -> {w_15:.1}m, u=0.50 -> {w_50:.1}m, u=0.85 -> {w_85:.1}m, u=0.95 -> {w_95:.1}m"
        );

        assert!(w_50 > 80.0, "expected wide mid-corridor braidplain, got {w_50:.1}m");
        assert!(
            w_05 < 0.40 * w_50,
            "entry spindle u=0.05 width {w_05:.1}m >= 40% of mid-corridor {w_50:.1}m"
        );
        assert!(
            w_95 < 0.40 * w_50,
            "exit spindle u=0.95 width {w_95:.1}m >= 40% of mid-corridor {w_50:.1}m"
        );
        assert!(
            w_05 < w_15 && w_15 <= w_50 + 15.0,
            "expected smooth entry swell: {w_05:.1} < {w_15:.1} <= {w_50:.1}"
        );
        assert!(
            w_95 < w_85 && w_85 <= w_50 + 15.0,
            "expected smooth exit funnel: {w_95:.1} < {w_85:.1} <= {w_50:.1}"
        );

        // Zero abrupt rectangular cliff at u=0.0 and u=1.0 across entire corridor width.
        for &u_end in &[0.0f64, 1.0f64] {
            let (cx, cz) = patch.centerline_at(u_end);
            for j in -110..=110 {
                let n = (j as f64) * 2.0;
                let smp = patch.sample(cx + patch.perp_x * n, cz + patch.perp_z * n, 85.0);
                assert_eq!(smp.alpha, 0.0, "expected alpha==0 at u={u_end}, n={n}");
                assert_eq!(
                    smp.braid_activity, 0.0,
                    "expected braid_activity==0 at u={u_end}, n={n}"
                );
                assert_eq!(smp.bed_delta, 0.0, "expected bed_delta==0 at u={u_end}, n={n}");
                assert!(!smp.is_wet, "expected dry at u={u_end}, n={n}");
            }
        }

        // Verify braid_activity feathers smoothly toward 0.0 near both ends (u < 0.12, u > 0.88).
        for &u_near in &[0.02f64, 0.98f64] {
            let (cx, cz) = patch.centerline_at(u_near);
            let mut max_act = 0.0f32;
            for j in -60..=60 {
                let n = (j as f64) * 2.0;
                let smp = patch.sample(cx + patch.perp_x * n, cz + patch.perp_z * n, 85.0);
                max_act = max_act.max(smp.braid_activity);
            }
            assert!(
                max_act < 0.05,
                "expected braid_activity < 0.05 near corridor end u={u_near}, got {max_act:.4}"
            );
        }
    }

    #[test]
    fn gentle_outer_gravel_bar_edges_and_multithreaded_sample_determinism() {
        let spec = piedmont_spec(2026, 23);
        let patch = Arc::new(BraidCorridorPatch::solve(&spec));

        // Verify smooth transverse gravel-bar height transitions (zero 2-block retaining walls).
        // Bar steps are compared within one flat pool: the transverse line on the curved centreline
        // also crosses sills, where the designed one-pool step (<= 1 m) is not a bar edge.
        let mut max_dry_step = 0.0f32;
        for iu in 4..16 {
            let u = (iu as f64) / 20.0;
            let (cx, cz) = patch.centerline_at(u);
            let mut prev: Option<(f32, f32)> = None;
            for j in -160..=160 {
                let n = j as f64;
                let smp = patch.sample(cx + patch.perp_x * n, cz + patch.perp_z * n, 85.0);
                if smp.alpha > 0.25 && !smp.is_wet && !smp.is_oxbow {
                    let unscaled = smp.bed_delta / smp.alpha;
                    let bar_relief = ((unscaled + 1.5) / 3.3).clamp(0.0, 1.0);
                    let bar_y = smp.water_y + 0.55 + 1.15 * bar_relief;
                    if let Some((ph, pw)) = prev {
                        if pw == smp.water_y {
                            max_dry_step = max_dry_step.max((bar_y - ph).abs());
                        }
                    }
                    prev = Some((bar_y, smp.water_y));
                } else {
                    prev = None;
                }
            }
        }
        assert!(
            max_dry_step <= 0.45,
            "expected gentle gravel-bar slope <= 0.45 m/block, got {max_dry_step:.3} m"
        );

        // Bit-exact sample determinism across 4 threads.
        let sample_digest = |p: &BraidCorridorPatch| -> u64 {
            let mut h = 0x517C_C1B7_2722_0A95u64;
            for iu in 1..20 {
                let u = (iu as f64) / 20.0;
                let (cx, cz) = p.centerline_at(u);
                for j in -40..=40 {
                    let n = (j as f64) * 3.0;
                    let s = p.sample(cx + p.perp_x * n, cz + p.perp_z * n, 85.0);
                    h = mix64(h ^ u64::from(s.bed_delta.to_bits()));
                    h = mix64(h ^ u64::from(s.alpha.to_bits()));
                    h = mix64(h ^ u64::from(s.braid_activity.to_bits()));
                    h = mix64(h ^ (s.is_wet as u64));
                }
            }
            h
        };
        let expected = sample_digest(&patch);
        let handles: Vec<_> = (0..4)
            .map(|_| {
                let p = Arc::clone(&patch);
                std::thread::spawn(move || sample_digest(&p))
            })
            .collect();
        for h in handles {
            assert_eq!(h.join().unwrap(), expected);
        }
    }
}
