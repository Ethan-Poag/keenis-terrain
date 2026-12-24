// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ethan Poag.
//! Seed-independent six-tier snow noise, matching Timmy's `snow_tiers.py` (PR #2 comment 171).
//!
//! This is the contract the terrain (Pumpkin, formula 9) must copy: the same constants
//! ([`LAM`], [`AMP`], the 0.37 / 0.61 lattice offsets, the hash salts, the 1e-6 coverage clip,
//! the 4096-entry inverse-normal table rule) and the same functions (`mix32`, [`gauss`],
//! [`layer`], [`snow_fraction`], [`norm_cdf`], [`norm_inv`], [`cell_hash`]). No world or
//! terrain seed enters any of them. [`norm_inv`] and [`norm_cdf`] use the platform's `ln` /
//! `exp`, so client and server can differ only when a value is within one rounding step of a
//! threshold.
//!
//! A point's six layers are equal-weight unit-variance value noise (wavelengths 256..8). Their
//! sum is standard normal, so the normal CDF of the sum is a uniform 0..=1 threshold, and
//! coverage is linear. A wide cell keeps only layers whose patch is at least two cells
//! (`λ >= 2 * width`, or every layer when `width == 1`) and folds the rest into a fraction
//! through the normal CDF — the expected share of the missing detail — so the mean does not
//! drift with LOD.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::cast_lossless,
    clippy::cast_possible_wrap,
    clippy::float_cmp,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::unreadable_literal,
    clippy::manual_midpoint,
    clippy::format_push_string
)]

/// 32-bit mask used by the Python prototype (`M = 0xffffffff`).
pub const HASH_MASK: u32 = 0xffff_ffff;

/// Patch sizes in blocks, coarse to fine (`LAM` in `snow_tiers.py`).
pub const LAM: [f64; 6] = [256.0, 128.0, 64.0, 32.0, 16.0, 8.0];

/// Equal layer amplitude: `1 / sqrt(6)`, so the six unit-variance layers sum to variance 1
/// (`AMP` in `snow_tiers.py`).
pub const AMP: f64 = 0.408_248_290_463_863_1;

/// Lattice offset along x for layer `i`: `x / λ + X_OFF * i`.
pub const X_OFF: f64 = 0.37;

/// Lattice offset along z for layer `i`: `z / λ + Z_OFF * i`.
pub const Z_OFF: f64 = 0.61;

/// Coverage is clipped into `(COVERAGE_CLIP, 1 - COVERAGE_CLIP)` before [`norm_inv`], as in
/// the Python `np.clip(..., 1e-6, 1 - 1e-6)`.
pub const COVERAGE_CLIP: f64 = 1e-6;

/// Inverse-normal table size: lattice [`gauss`] uses `n >> 20` of the 32-bit hash as an index
/// into 4096 entries of `norm_inv((i + 0.5) / 4096)`.
pub const INV_NORM_LEN: usize = 4096;

/// 32-bit mixer, identical to `mix` in `snow_tiers.py` (and to the old surface-module
/// `mix32`).
#[inline]
#[must_use]
pub const fn mix32(mut n: u32) -> u32 {
    n ^= n >> 16;
    n = n.wrapping_mul(0x7feb_352d);
    n ^= n >> 15;
    n = n.wrapping_mul(0x846c_a68b);
    n ^ (n >> 16)
}

/// Perlin fade `6t^5 - 15t^4 + 10t^3`.
#[inline]
#[must_use]
pub fn fade(t: f64) -> f64 {
    t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
}

/// Peter J. Acklam's inverse normal CDF (rational approximation, relative error ~1.15e-9).
/// `p` must be in (0, 1). Used to fill [`inv_norm_table`] and to invert coverage.
#[must_use]
#[inline]
pub fn norm_inv(p: f64) -> f64 {
    // Coefficients from Acklam's "An algorithm for computing the inverse normal cumulative
    // distribution function" (https://web.archive.org/web/20151030215612/http://home.online.no/~pjacklam/notes/invnorm/).
    const A: [f64; 6] = [
        -3.969_683_028_665_376e1,
        2.209_460_984_245_205e2,
        -2.759_285_104_469_687e2,
        1.383_577_517_672_815e2,
        -3.066_479_806_614_716e1,
        2.506_628_277_459_239,
    ];
    const B: [f64; 5] = [
        -5.447_609_879_822_406e1,
        1.615_858_368_580_409e2,
        -1.556_989_798_598_866e2,
        6.680_131_188_771_972e1,
        -1.328_068_155_288_572e1,
    ];
    const C: [f64; 6] = [
        -7.784_894_002_430_293e-3,
        -3.223_964_580_411_365e-1,
        -2.400_758_277_161_838,
        -2.549_732_539_343_734,
        4.374_664_141_464_858,
        2.938_163_982_698_783,
    ];
    const D: [f64; 4] = [
        7.784_695_709_041_462e-3,
        3.224_671_290_700_398e-1,
        2.445_134_137_142_996,
        3.754_408_661_907_416,
    ];
    const P_LOW: f64 = 0.024_25;
    const P_HIGH: f64 = 1.0 - P_LOW;

    if p <= 0.0 {
        return f64::NEG_INFINITY;
    }
    if p >= 1.0 {
        return f64::INFINITY;
    }
    if p < P_LOW {
        let q = (-2.0 * p.ln()).sqrt();
        (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    } else if p <= P_HIGH {
        let q = p - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    } else {
        let q = (-2.0 * (1.0 - p).ln()).sqrt();
        -(((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    }
}

/// Standard-normal CDF, Abramowitz & Stegun 7.1.26 via erf (max error ~1.5e-7).
/// Pumpkin must use this same approximation, not a libm `erfc`.
#[must_use]
#[inline]
pub fn norm_cdf(x: f64) -> f64 {
    // A&S 7.1.26, as in John D. Cook, "Computing the standard normal CDF".
    const P: f64 = 0.327_591_1;
    const A1: f64 = 0.254_829_592;
    const A2: f64 = -0.284_496_736;
    const A3: f64 = 1.421_413_741;
    const A4: f64 = -1.453_152_027;
    const A5: f64 = 1.061_405_429;
    if x == 0.0 {
        return 0.5;
    }
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    // A&S 7.1.26 approximates erf; Φ(x) = 1/2 (1 + erf(x / √2)).
    let ax = x.abs() / std::f64::consts::SQRT_2;
    let t = 1.0 / (1.0 + P * ax);
    let y = 1.0 - (((((A5 * t + A4) * t) + A3) * t + A2) * t + A1) * t * (-ax * ax).exp();
    0.5 * (1.0 + sign * y)
}

/// The 4096-entry inverse-normal table: `norm_inv((i + 0.5) / 4096)` for `i in 0..4096`.
#[must_use]
pub fn inv_norm_table() -> &'static [f64; INV_NORM_LEN] {
    static T: std::sync::OnceLock<[f64; INV_NORM_LEN]> = std::sync::OnceLock::new();
    T.get_or_init(|| std::array::from_fn(|i| norm_inv((i as f64 + 0.5) / INV_NORM_LEN as f64)))
}

/// Spatial hash of lattice (`ix`, `iz`) and layer salt `s` → a normal deviate. No world seed.
/// Matches `gauss` in `snow_tiers.py`, except the inverse-CDF uses the 4096-entry table
/// (`n >> 20`) instead of `ndtri((n + 0.5) / 2**32)`.
#[must_use]
#[inline]
pub fn gauss(ix: i32, iz: i32, s: u32) -> f64 {
    let mut n = mix32(
        (ix as u32)
            .wrapping_mul(0x9e37_79b1)
            .wrapping_add(s.wrapping_mul(0x85eb_ca6b)),
    );
    n = mix32(n.wrapping_add((iz as u32).wrapping_mul(0xc2b2_ae3d)));
    inv_norm_table()[(n >> 20) as usize]
}

/// One unit-variance value-noise layer at world point (`x`, `z`) with salt `s`.
/// Matches `layer` in `snow_tiers.py`.
#[must_use]
#[inline]
pub fn layer(x: f64, z: f64, s: u32) -> f64 {
    let x0 = x.floor() as i32;
    let z0 = z.floor() as i32;
    let a = fade(x - f64::from(x0));
    let b = fade(z - f64::from(z0));
    let v = (gauss(x0, z0, s) * (1.0 - a) + gauss(x0 + 1, z0, s) * a) * (1.0 - b)
        + (gauss(x0, z0 + 1, s) * (1.0 - a) + gauss(x0 + 1, z0 + 1, s) * a) * b;
    let denom = (((1.0 - a) * (1.0 - a) + a * a) * ((1.0 - b) * (1.0 - b) + b * b)).sqrt();
    v / denom
}

/// The coarse-layer sum `lo` and the folded-fine variance `hi2` at cell centre (`x`, `z`).
#[must_use]
#[inline]
pub fn tier_sum(x: f64, z: f64, width: i32) -> (f64, f64) {
    let mut lo = 0.0;
    let mut hi2 = 0.0;
    for (i, &lam) in LAM.iter().enumerate() {
        let a = AMP;
        if lam >= 2.0 * f64::from(width) || width == 1 {
            lo += a * layer(
                x / lam + X_OFF * i as f64,
                z / lam + Z_OFF * i as f64,
                i as u32,
            );
        } else {
            hi2 += a * a;
        }
    }
    (lo, hi2)
}

/// Share (0..=1) of the cell centred at (`x`, `z`) that is snow, at constant `coverage`.
/// Width 1 is 0 or 1. Matches `snow_fraction` in `snow_tiers.py`. Coverage exactly 0 (or
/// below) is always 0 and exactly 1 (or above) is always 1; the [`COVERAGE_CLIP`] clamp only
/// applies in between.
#[must_use]
#[inline]
pub fn snow_fraction(x: f64, z: f64, width: i32, coverage: f64) -> f64 {
    if coverage <= 0.0 {
        return 0.0;
    }
    if coverage >= 1.0 {
        return 1.0;
    }
    let (lo, hi2) = tier_sum(x, z, width);
    let p = coverage.clamp(COVERAGE_CLIP, 1.0 - COVERAGE_CLIP);
    let q = norm_inv(p);
    if hi2 == 0.0 {
        if lo < q { 1.0 } else { 0.0 }
    } else {
        norm_cdf((q - lo) / hi2.sqrt())
    }
}

/// Uniform (0, 1) hash of a cell whose corner is (`x`, `z`) and whose side is `width` blocks.
/// Independent of the tier noise (different salts), so `P(fraction > cell_hash) = E[fraction]`.
#[must_use]
#[inline]
pub fn cell_hash(x: i32, z: i32, width: i32) -> f64 {
    let n = mix32(
        (x as u32).wrapping_mul(0x8da6_b343)
            ^ (z as u32).wrapping_mul(0xd816_3841)
            ^ (width as u32).wrapping_mul(0x68e3_1da4)
            ^ 0xa511_e9b3,
    );
    (f64::from(n) + 0.5) / 4_294_967_296.0
}

/// Centre of the cell whose corner is (`x`, `z`) and whose side is `width` blocks.
#[inline]
#[must_use]
pub fn cell_centre(x: i32, z: i32, width: i32) -> (f64, f64) {
    let w = f64::from(width.max(1));
    (f64::from(x) + 0.5 * w, f64::from(z) + 0.5 * w)
}

/// Whether that cell is snowy at `coverage`: the six-tier fraction against [`cell_hash`].
#[must_use]
#[inline]
pub fn cell_snows(coverage: f32, x: i32, z: i32, width: i32) -> bool {
    let (cx, cz) = cell_centre(x, z, width);
    snow_fraction(cx, cz, width, f64::from(coverage)) > cell_hash(x, z, width)
}

/// Uniform 0..=1 threshold at block (`x`, `z`): the normal CDF of the six-layer sum, sampled
/// at the block centre. `coverage > snow_threshold` is the width-1 case of [`cell_snows`].
#[must_use]
#[inline]
pub fn snow_threshold(x: i32, z: i32) -> f32 {
    let (lo, _) = tier_sum(f64::from(x) + 0.5, f64::from(z) + 0.5, 1);
    norm_cdf(lo) as f32
}

/// Smooth, seed-independent world-space snowline wander in `[-2.0, 2.0]` (unit variance
/// before clamping), built from the two coarsest snow-tier wavelengths (`256` and `128` blocks).
///
/// Used by [`crate::snow_band`] so snowline elevation thresholds wander organically across
/// ridges instead of forming flat horizontal contours, while remaining LOD-invariant and
/// seed-independent.
#[must_use]
#[inline]
pub fn snowline_noise(x: f64, z: f64) -> f32 {
    // Distinct lattice salts (6 and 7) so the snowline wander is uncorrelated with the
    // 6-tier patch dither (salts 0..6).
    let c0 = layer(x / LAM[0] + 0.19, z / LAM[0] + 0.83, 6);
    let c1 = layer(x / LAM[1] + 0.53, z / LAM[1] + 0.29, 7);
    // 0.75^2 + 0.6614378277661477^2 = 1.0 (unit variance)
    let v = 0.75 * c0 + 0.661_437_827_766_147_7 * c1;
    v.clamp(-2.0, 2.0) as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Golden table for the snow-tier contract: pinned from a run of the client's own
    /// `snow_tiers` at horizon 91c4cb6ec4, carried verbatim from the server's `keenis_dither.rs`.
    /// (x, z, `snow_threshold` bits, `cell_hash` w=1/4/16 f64 bits).
    const SNOW_GOLDEN: &[(i32, i32, u32, [u64; 3])] = &[
        (
            1000,
            -2000,
            0x3d8ba173,
            [0x3fbec8a110800000, 0x3fec0f6fd2900000, 0x3fde799a5d600000],
        ),
        (
            0,
            0,
            0x3d896b48,
            [0x3fe3fa40a1100000, 0x3fb62049b6800000, 0x3fed936e59900000],
        ),
        (
            953,
            339,
            0x3f3e5f5e,
            [0x3fe7b35002500000, 0x3fd63bdd23200000, 0x3fb75686a6800000],
        ),
        (
            -31616,
            9856,
            0x3da9c955,
            [0x3fe5faa390f00000, 0x3fb575c028800000, 0x3f25e99300000000],
        ),
        (
            12345,
            -6789,
            0x3f42d891,
            [0x3fcda9aab5400000, 0x3fe78f4650b00000, 0x3fe4311642500000],
        ),
        (
            -1,
            -1,
            0x3dad87f1,
            [0x3fd53a6a4fe00000, 0x3fe3fea657d00000, 0x3fdd15e124600000],
        ),
        (
            34816,
            -2048,
            0x3df81ee3,
            [0x3fee942e35f00000, 0x3fe0c8cb70900000, 0x3fe1b0ebf4700000],
        ),
        (
            777,
            -777,
            0x3f484a37,
            [0x3fe2500743f00000, 0x3fe98dbae8900000, 0x3fd5862e14200000],
        ),
    ];

    /// (x, z, width, coverage, `snow_fraction` at the cell centre, f64 bits).
    const FRACTION_GOLDEN: &[(i32, i32, i32, f64, u64)] = &[
        (1000, -2000, 4, 0.5, 0x3ff0000000000000),
        (1000, -2000, 16, 0.5, 0x3fee7c5daae7c2f2),
        (1000, -2000, 4, 0.2, 0x3ff0000000000000),
        (1000, -2000, 16, 0.8, 0x3feff8d19f5da592),
        (0, 0, 4, 0.5, 0x3ff0000000000000),
        (0, 0, 16, 0.5, 0x3feeca13bdcabe2d),
        (0, 0, 4, 0.2, 0x3ff0000000000000),
        (0, 0, 16, 0.8, 0x3feffb0085bd216d),
        (953, 339, 4, 0.5, 0x0000000000000000),
        (953, 339, 16, 0.5, 0x3fc5f914e6ba6610),
        (953, 339, 4, 0.2, 0x0000000000000000),
        (953, 339, 16, 0.8, 0x3fe63d92fca15392),
        (-31616, 9856, 4, 0.5, 0x3ff0000000000000),
        (-31616, 9856, 16, 0.5, 0x3fefc16e46a180d9),
        (-31616, 9856, 4, 0.2, 0x3ff0000000000000),
        (-31616, 9856, 16, 0.8, 0x3fefff93fefae66c),
        (12345, -6789, 4, 0.5, 0x0000000000000000),
        (12345, -6789, 16, 0.5, 0x3fceb0a0322e888c),
        (12345, -6789, 4, 0.2, 0x0000000000000000),
        (12345, -6789, 16, 0.8, 0x3fe8c120f7dd3d7b),
        (-1, -1, 4, 0.5, 0x3ff0000000000000),
        (-1, -1, 16, 0.5, 0x3feef54a5595621b),
        (-1, -1, 4, 0.2, 0x3ff0000000000000),
        (-1, -1, 16, 0.8, 0x3feffc11fb92c571),
        (34816, -2048, 4, 0.5, 0x3ff0000000000000),
        (34816, -2048, 16, 0.5, 0x3fefadfcc19adc08),
        (34816, -2048, 4, 0.2, 0x0000000000000000),
        (34816, -2048, 16, 0.8, 0x3fefff5de59a0382),
        (777, -777, 4, 0.5, 0x0000000000000000),
        (777, -777, 16, 0.5, 0x3fdf78cad18116c6),
        (777, -777, 4, 0.2, 0x0000000000000000),
        (777, -777, 16, 0.8, 0x3fed96b59f2a3004),
    ];

    /// (x, z, coverage, `cell_snows` at width 1).
    const SNOWS_GOLDEN: &[(i32, i32, f32, bool)] = &[
        (1000, -2000, 0.0, false),
        (1000, -2000, 0.1, true),
        (1000, -2000, 0.5, true),
        (1000, -2000, 0.9, true),
        (1000, -2000, 1.0, true),
        (0, 0, 0.0, false),
        (0, 0, 0.1, true),
        (0, 0, 0.5, true),
        (0, 0, 0.9, true),
        (0, 0, 1.0, true),
        (953, 339, 0.0, false),
        (953, 339, 0.1, false),
        (953, 339, 0.5, false),
        (953, 339, 0.9, true),
        (953, 339, 1.0, true),
        (-31616, 9856, 0.0, false),
        (-31616, 9856, 0.1, true),
        (-31616, 9856, 0.5, true),
        (-31616, 9856, 0.9, true),
        (-31616, 9856, 1.0, true),
        (12345, -6789, 0.0, false),
        (12345, -6789, 0.1, false),
        (12345, -6789, 0.5, false),
        (12345, -6789, 0.9, true),
        (12345, -6789, 1.0, true),
        (-1, -1, 0.0, false),
        (-1, -1, 0.1, true),
        (-1, -1, 0.5, true),
        (-1, -1, 0.9, true),
        (-1, -1, 1.0, true),
        (34816, -2048, 0.0, false),
        (34816, -2048, 0.1, false),
        (34816, -2048, 0.5, true),
        (34816, -2048, 0.9, true),
        (34816, -2048, 1.0, true),
        (777, -777, 0.0, false),
        (777, -777, 0.1, false),
        (777, -777, 0.5, false),
        (777, -777, 0.9, true),
        (777, -777, 1.0, true),
    ];

    #[test]
    fn snow_tiers_golden() {
        for &(x, z, threshold, hashes) in SNOW_GOLDEN {
            assert_eq!(
                snow_threshold(x, z).to_bits(),
                threshold,
                "snow_threshold({x}, {z})"
            );
            for (w, bits) in [1, 4, 16].into_iter().zip(hashes) {
                assert_eq!(
                    cell_hash(x, z, w).to_bits(),
                    bits,
                    "cell_hash({x}, {z}, {w})"
                );
            }
        }
        for &(x, z, w, coverage, bits) in FRACTION_GOLDEN {
            let (cx, cz) = cell_centre(x, z, w);
            assert_eq!(
                snow_fraction(cx, cz, w, coverage).to_bits(),
                bits,
                "snow_fraction({x}, {z}, {w}, {coverage})"
            );
        }
        for &(x, z, coverage, snows) in SNOWS_GOLDEN {
            assert_eq!(
                cell_snows(coverage, x, z, 1),
                snows,
                "cell_snows({coverage}, {x}, {z})"
            );
        }
    }

    #[test]
    fn amp_is_one_over_sqrt_six() {
        assert!((AMP - 1.0 / 6.0_f64.sqrt()).abs() < 1e-15);
        let v: f64 = AMP * AMP * 6.0;
        assert!((v - 1.0).abs() < 1e-15);
    }

    #[test]
    fn mix32_matches_the_python_steps() {
        // mix(0) and mix(1) as a pinned cross-check of the wrapping multiplies.
        assert_eq!(mix32(0), 0);
        let mut n = 1u32;
        n ^= n >> 16;
        n = n.wrapping_mul(0x7feb_352d);
        n ^= n >> 15;
        n = n.wrapping_mul(0x846c_a68b);
        n ^= n >> 16;
        assert_eq!(mix32(1), n);
    }

    #[test]
    fn norm_inv_and_cdf_are_near_inverses() {
        for &p in &[0.001, 0.02425, 0.1, 0.5, 0.9, 0.97575, 0.999] {
            let x = norm_inv(p);
            let q = norm_cdf(x);
            assert!((q - p).abs() < 1.5e-6, "p={p} cdf(inv)={q}");
        }
        assert!((norm_inv(0.5)).abs() < 1e-12);
        assert!((norm_cdf(0.0) - 0.5).abs() < 1e-12);
    }

    #[test]
    fn inv_norm_table_is_the_mid_bucket_rule() {
        let t = inv_norm_table();
        assert_eq!(t.len(), 4096);
        assert!((t[0] - norm_inv(0.5 / 4096.0)).abs() < 1e-15);
        assert!((t[2048] - norm_inv((2048.5) / 4096.0)).abs() < 1e-15);
        assert!((t[4095] - norm_inv((4095.5) / 4096.0)).abs() < 1e-15);
        assert!(t[0] < t[1] && t[4094] < t[4095]);
    }

    #[test]
    fn snow_fraction_means_match_coverage_at_every_width() {
        // Timmy's check in comment 171 (300k in the script; 80k here keeps the test short).
        let mut st = 0x3u64;
        let mut next = || {
            st = st.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = st;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        };
        let covs = [0.1, 0.2, 0.3, 0.5, 0.7, 0.8, 0.9];
        let n = 80_000;
        for w in [1i32, 4, 16, 32, 64] {
            let mut sums = [0.0f64; 7];
            for _ in 0..n {
                let r = next();
                let x = f64::from(((r & 0xffff) as i32 - 32768) * w) + 0.5 * f64::from(w);
                let z = f64::from((((r >> 16) & 0xffff) as i32 - 32768) * w) + 0.5 * f64::from(w);
                for (i, &c) in covs.iter().enumerate() {
                    sums[i] += snow_fraction(x, z, w, c);
                }
            }
            let mut row = format!("FRAC width {w:>2}:");
            for (i, &c) in covs.iter().enumerate() {
                let mean = sums[i] / f64::from(n);
                row += &format!(" {mean:.3}");
                assert!(
                    (mean - c).abs() < 0.02,
                    "width {w}, coverage {c}: mean {mean}"
                );
            }
            println!("{row}");
        }
    }

    #[test]
    fn cell_snows_keeps_the_mean_at_every_width() {
        let mut st = 0x1234_5678_9abc_def0u64;
        let mut next = || {
            st = st.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = st;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        };
        let covs = [0.1f32, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9];
        let n = 80_000;
        let mut at_half = Vec::new();
        for w in [1i32, 4, 16, 64] {
            let mut row = format!("SHARE width {w:>2}:");
            for c in covs {
                let mut k = 0;
                // Rewind-free: independent samples per coverage would change the stream;
                // one pass over cells, all coverages, like the previous test's structure.
                // We re-run the PRNG from the same seed for each width, and for each
                // coverage walk n cells. To keep independence we just walk n cells per c.
                // Resetting per width happens by walking from the ongoing stream.
                for _ in 0..n {
                    let r = next();
                    let x = ((r & 0xffff) as i32 - 32768) * w;
                    let z = (((r >> 16) & 0xffff) as i32 - 32768) * w;
                    if cell_snows(c, x, z, w) {
                        k += 1;
                    }
                }
                let share = k as f32 / n as f32;
                row += &format!(" {share:.3}");
                assert!(
                    (share - c).abs() < 0.03,
                    "width {w}, coverage {c}: share {share}"
                );
                if (c - 0.5).abs() < f32::EPSILON {
                    at_half.push(share);
                }
            }
            println!("{row}");
        }
        let spread = at_half.iter().copied().fold(f32::MIN, f32::max)
            - at_half.iter().copied().fold(f32::MAX, f32::min);
        assert!(
            spread < 0.02,
            "share at coverage 0.5 drifts with width: {at_half:?}"
        );
    }

    #[test]
    fn fraction_is_stable_and_world_space() {
        let a = snow_fraction(1000.5, -2000.5, 1, 0.5);
        assert_eq!(snow_fraction(1000.5, -2000.5, 1, 0.5), a);
        let (lo_a, _) = tier_sum(1000.5, -2000.5, 1);
        let (lo_b, _) = tier_sum(1016.5, -2000.5, 1);
        assert_ne!(lo_a, lo_b, "a 16-block shift must change the six-tier sum");
        assert!(a == 0.0 || a == 1.0);
        let f = snow_fraction(1000.0 + 32.0, -2000.0 + 32.0, 64, 0.5);
        assert!((0.0..=1.0).contains(&f));
    }

    #[test]
    fn snow_fraction_is_exact_at_the_coverage_extremes() {
        let mut st = 0xc0ffeeu64;
        let mut next = || {
            st = st.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = st;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        };
        for w in [1i32, 4, 16, 64] {
            for _ in 0..20_000 {
                let r = next();
                let x = ((r & 0xffff) as i32 - 32768) * w;
                let z = (((r >> 16) & 0xffff) as i32 - 32768) * w;
                let (cx, cz) = cell_centre(x, z, w);
                assert_eq!(snow_fraction(cx, cz, w, 0.0), 0.0);
                assert_eq!(snow_fraction(cx, cz, w, 1.0), 1.0);
                assert!(
                    !cell_snows(0.0, x, z, w),
                    "width {w} ({x}, {z}) snowed at 0"
                );
                assert!(cell_snows(1.0, x, z, w), "width {w} ({x}, {z}) bare at 1");
            }
        }
    }
}
