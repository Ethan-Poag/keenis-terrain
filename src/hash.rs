// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ethan Poag.
//! Stable integer hashing, lattice value noise and a deterministic sine/cosine.
//!
//! Everything here is a server/client contract: the results are bit-identical on every
//! platform because only `+ - * /`, comparisons, `floor`, integer ops and `as` casts are used.
//! No libm transcendental call (`sin`, `cos`, `exp`, `powf`, `sqrt` ...) and no `mul_add`.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::cast_lossless,
    clippy::cast_possible_wrap,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::float_cmp
)]

/// splitmix64's finalizer.
#[must_use]
#[inline]
pub const fn mix64(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// Stable 64-bit hash of a seed, a salt and a block position. Every input changes the output.
#[must_use]
#[inline]
pub fn hash3(seed: u64, salt: u64, x: i32, y: i32, z: i32) -> u64 {
    let xz = u64::from(x as u32) | (u64::from(z as u32) << 32);
    let s = mix64(seed ^ salt.wrapping_mul(0x9e37_79b9_7f4a_7c15));
    mix64(s ^ mix64(xz ^ u64::from(y as u32).wrapping_mul(0xc2b2_ae3d_27d4_eb4f)))
}

/// Uniform `[0, 1)` from a hash (its top 24 bits, exact in an `f32`).
#[must_use]
#[inline]
pub fn unit(h: u64) -> f32 {
    (h >> 40) as f32 / 16_777_216.0
}

/// Quintic fade `6t^5 - 15t^4 + 10t^3`.
#[inline]
fn fade(t: f32) -> f32 {
    t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
}

/// 2D value noise in `[-1, 1]` on the integer lattice of (`x`, `z`), quintic fade, bilinear.
#[must_use]
#[inline]
pub fn value2(seed: u64, salt: u64, x: f64, z: f64) -> f32 {
    let (fx, fz) = (x.floor(), z.floor());
    let (ix, iz) = (fx as i32, fz as i32);
    let (tx, tz) = ((x - fx) as f32, (z - fz) as f32);
    let s = mix64(seed ^ salt.wrapping_mul(0x9e37_79b9_7f4a_7c15));
    let corner = |i: i32, k: i32| {
        let xz = u64::from(i as u32) | (u64::from(k as u32) << 32);
        unit(mix64(s ^ mix64(xz))) * 2.0 - 1.0
    };
    let (ix1, iz1) = (ix.wrapping_add(1), iz.wrapping_add(1));
    let (u, v) = (fade(tx), fade(tz));
    let (c00, c10) = (corner(ix, iz), corner(ix1, iz));
    let (c01, c11) = (corner(ix, iz1), corner(ix1, iz1));
    let a = c00 + u * (c10 - c00);
    let b = c01 + u * (c11 - c01);
    a + v * (b - a)
}

/// Scale that brings the normalised octave sum to a standard deviation of about 0.33.
pub const NOISE_SCALE: f32 = 1.1;

/// `2^e` as an exact `f64` (no libm).
#[inline]
fn exp2i(e: i32) -> f64 {
    let e = e.clamp(-1000, 1000);
    f64::from_bits(((1023 + i64::from(e)) as u64) << 52)
}

/// Fractal value noise: the sum over octaves `k = 0..octaves` of
/// `value2(seed, salt + k, x * 2^(base_octave + k), z * 2^(base_octave + k)) * 0.5^k`, divided by
/// the sum of the weights, times [`NOISE_SCALE`] and `amp0`.
///
/// `base_octave = -6` means features about 64 blocks across, like vanilla's `firstOctave -6`.
#[must_use]
#[inline]
pub fn fbm2(
    seed: u64,
    salt: u64,
    x: i32,
    z: i32,
    base_octave: i32,
    octaves: u32,
    amp0: f32,
) -> f32 {
    let (xf, zf) = (f64::from(x), f64::from(z));
    let mut sum = 0.0f32;
    let mut weights = 0.0f32;
    let mut w = 1.0f32;
    for k in 0..octaves {
        let s = exp2i(base_octave.saturating_add(k as i32));
        sum += value2(seed, salt.wrapping_add(u64::from(k)), xf * s, zf * s) * w;
        weights += w;
        w *= 0.5;
    }
    if weights <= 0.0 {
        return 0.0;
    }
    sum / weights * NOISE_SCALE * amp0
}

use std::f32::consts::{FRAC_PI_2 as HALF_PI, PI};

const INV_TAU_F64: f64 = 1.0 / std::f64::consts::TAU;

/// Deterministic sine: range reduction with `floor` in `f64`, then an odd degree 9 polynomial.
/// Error below 2e-4 for any finite argument. NaN or infinite input gives NaN.
#[must_use]
#[inline]
pub fn det_sin(x: f32) -> f32 {
    let xd = f64::from(x);
    let q = xd * INV_TAU_F64 + 0.5;
    let k = if q.abs() < 4_503_599_627_370_496.0 {
        let mut i = q as i64;
        if (i as f64) > q {
            i -= 1;
        }
        i as f64
    } else {
        q.floor()
    };
    let mut r = (xd - k * std::f64::consts::TAU) as f32;
    if r > HALF_PI {
        r = PI - r;
    } else if r < -HALF_PI {
        r = -PI - r;
    }
    let r = r.clamp(-HALF_PI, HALF_PI);
    let r2 = r * r;
    r * (1.0
        + r2 * (-1.0 / 6.0 + r2 * (1.0 / 120.0 + r2 * (-1.0 / 5040.0 + r2 * (1.0 / 362_880.0)))))
}

/// Deterministic cosine, `det_sin(x + pi / 2)`.
#[must_use]
#[inline]
pub fn det_cos(x: f32) -> f32 {
    det_sin(x + HALF_PI)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mix_and_hash_depend_on_every_input() {
        let base = hash3(1, 2, 3, 4, 5);
        assert_eq!(base, hash3(1, 2, 3, 4, 5));
        for h in [
            hash3(9, 2, 3, 4, 5),
            hash3(1, 9, 3, 4, 5),
            hash3(1, 2, 9, 4, 5),
            hash3(1, 2, 3, 9, 5),
            hash3(1, 2, 3, 4, 9),
        ] {
            assert_ne!(base, h);
        }
        assert_eq!(mix64(0), 0);
        assert!((0..2000).all(|i| (0.0..1.0).contains(&unit(hash3(7, 1, i, -i, 3)))));
    }

    #[test]
    fn value2_is_bounded_and_continuous() {
        let mut prev = value2(5, 1, 0.0, 0.3);
        for i in 1..4000 {
            let v = value2(5, 1, f64::from(i) * 0.01, 0.3);
            assert!((-1.0..=1.0).contains(&v));
            assert!((v - prev).abs() < 0.1, "{i}");
            prev = v;
        }
    }

    #[test]
    fn fbm2_std_is_vanilla_like() {
        let mut vals = Vec::new();
        for i in 0..300 {
            for j in 0..300 {
                vals.push(f64::from(fbm2(
                    77,
                    0x100,
                    i * 41,
                    j * 53 - 6000,
                    -6,
                    3,
                    1.0,
                )));
            }
        }
        let n = vals.len() as f64;
        let mean = vals.iter().sum::<f64>() / n;
        let var = vals.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / n;
        let std = var.sqrt();
        assert!((0.28..=0.38).contains(&std), "std {std}");
    }

    #[test]
    fn det_sin_cos_error_bound_and_determinism() {
        let mut worst = 0.0f32;
        for i in -10_000..=10_000 {
            let x = i as f32 * 0.01;
            worst = worst.max((det_sin(x) - x.sin()).abs());
            worst = worst.max((det_cos(x) - x.cos()).abs());
            assert_eq!(det_sin(x).to_bits(), det_sin(x).to_bits());
        }
        assert!(worst < 2e-4, "{worst}");
        assert!(det_sin(1e9).is_finite() && det_sin(1e9).abs() <= 1.001);
    }
}
