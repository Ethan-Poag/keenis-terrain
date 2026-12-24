// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ethan Poag.
//! Seed-independent world-space value noise and the height-threshold jitter built from it.
//!
//! [`value_dither`] is the two-layer (wavelength 16 / 32) value noise; it feeds only the
//! height-threshold jitter. Snow coverage (`snow_threshold`, `cell_hash`, `cell_snows`) lives in
//! [`crate::snow_tiers`], and the freeze ramp in [`crate::freeze`].

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::suboptimal_flops,
    clippy::many_single_char_names,
    clippy::similar_names
)]

use std::cell::Cell;

const fn fade_const(t: f32) -> f32 {
    t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
}

const fn make_fade_lut<const N: usize>() -> [f32; N] {
    let mut out = [0.0f32; N];
    let mut i = 0;
    while i < N {
        out[i] = fade_const(((i as f64) / (N as f64)) as f32);
        i += 1;
    }
    out
}

const FADE_16: [f32; 16] = make_fade_lut::<16>();
const FADE_32: [f32; 32] = make_fade_lut::<32>();
const FADE_128: [f32; 128] = make_fade_lut::<128>();

#[inline(always)]
fn value_lattice(x0: i32, z0: i32, tx: f32, tz: f32) -> f32 {
    let x0m = (x0 as u32).wrapping_mul(0x8da6_b343);
    let x1m = (x0.wrapping_add(1) as u32).wrapping_mul(0x8da6_b343);
    let z0m = (z0 as u32).wrapping_mul(0xd816_3841);
    let z1m = (z0.wrapping_add(1) as u32).wrapping_mul(0xd816_3841);

    let p00 = x0m ^ z0m;
    let p10 = x1m ^ z0m;
    let p01 = x0m ^ z1m;
    let p11 = x1m ^ z1m;

    let i00 = ((p00.wrapping_mul(0x9e37_79b9) ^ (p00 >> 16)) & 0x00ff_ffff) as i32;
    let i10 = ((p10.wrapping_mul(0x9e37_79b9) ^ (p10 >> 16)) & 0x00ff_ffff) as i32;
    let i01 = ((p01.wrapping_mul(0x9e37_79b9) ^ (p01 >> 16)) & 0x00ff_ffff) as i32;
    let i11 = ((p11.wrapping_mul(0x9e37_79b9) ^ (p11 >> 16)) & 0x00ff_ffff) as i32;

    #[cfg(target_arch = "x86_64")]
    let (h00, h10, h01, h11) = {
        use std::arch::x86_64::{_mm_cvtepi32_ps, _mm_div_ps, _mm_set1_ps, _mm_set_epi32, _mm_storeu_ps};
        // SAFETY: SSE2 is guaranteed on all x86_64 targets; all four integers are in 0..2^24.
        unsafe {
            let vi = _mm_set_epi32(i11, i01, i10, i00);
            let vf = _mm_cvtepi32_ps(vi);
            let vh = _mm_div_ps(vf, _mm_set1_ps(16_777_215.0));
            let mut tmp = [0.0f32; 4];
            _mm_storeu_ps(tmp.as_mut_ptr(), vh);
            (tmp[0], tmp[1], tmp[2], tmp[3])
        }
    };
    #[cfg(not(target_arch = "x86_64"))]
    let (h00, h10, h01, h11) = (
        i00 as f32 / 16_777_215.0,
        i10 as f32 / 16_777_215.0,
        i01 as f32 / 16_777_215.0,
        i11 as f32 / 16_777_215.0,
    );

    let om_tx = 1.0 - tx;
    let a = h00 * om_tx + h10 * tx;
    let b = h01 * om_tx + h11 * tx;
    a * (1.0 - tz) + b * tz
}

/// Seed-independent world-space value noise in 0..=1 at block (`x`, `z`).
///
/// Value noise at wavelengths 16 and 32, hashed on the noise lattice (not the LOD cell), so a
/// cell that splits keeps the same patches. Not keyed from any world or terrain seed.
#[must_use]
#[inline]
pub fn value_dither(x: i32, z: i32) -> f32 {
    let v16 = value_lattice(
        x >> 4,
        z >> 4,
        FADE_16[(x & 15) as usize],
        FADE_16[(z & 15) as usize],
    );
    let v32 = value_lattice(
        (x >> 5).wrapping_add(17),
        (z >> 5).wrapping_add(9),
        FADE_32[(x & 31) as usize],
        FADE_32[(z & 31) as usize],
    );
    (0.65 * v16 + 0.35 * v32).clamp(0.0, 1.0)
}

/// Wavelength of the slow wander in [`height_threshold_jitter`].
pub const JITTER_WANDER_WAVELENGTH: f32 = 128.0;
/// Lattice offset of the wander, so it is not phase-locked to the 16 / 32 terms.
pub const JITTER_WANDER_OFFSET: (f32, f32) = (101.5, 67.25);
/// Blocks of jitter per unit of wander value around 0.5 (so the wander alone is +-5).
pub const JITTER_WANDER_SCALE: f32 = 10.0;
/// Blocks of jitter per unit of [`value_dither`] around 0.5 (so the fine term alone is +-2).
pub const JITTER_FINE_SCALE: f32 = 4.0;
/// Hard bound on [`height_threshold_jitter`], in blocks.
pub const JITTER_MAX: f32 = 8.0;

#[derive(Clone, Copy)]
struct LastJitter {
    x: i32,
    z: i32,
    val: f32,
    valid: bool,
}

thread_local! {
    static LAST_JITTER: Cell<LastJitter> = const {
        Cell::new(LastJitter { x: 0, z: 0, val: 0.0, valid: false })
    };
}

/// Pure (uncached) computation of [`height_threshold_jitter`].
#[inline]
fn height_threshold_jitter_compute(x: i32, z: i32) -> f32 {
    let xs = i64::from(x) + 64;
    let zs = i64::from(z) + 32;
    let wander = value_lattice(
        ((xs >> 7) + 101) as i32,
        ((zs >> 7) + 67) as i32,
        FADE_128[(xs & 127) as usize],
        FADE_128[(zs & 127) as usize],
    );
    ((wander - 0.5) * JITTER_WANDER_SCALE + (value_dither(x, z) - 0.5) * JITTER_FINE_SCALE)
        .clamp(-JITTER_MAX, JITTER_MAX)
}

/// Offset in blocks (`-JITTER_MAX..=JITTER_MAX`) added to a fixed-Y threshold at block
/// (`x`, `z`), so a sharp height cutoff wanders instead of drawing a flat line on a slope.
///
/// A slow value-noise wander plus the fine [`value_dither`] term; the same lattice hash as the
/// old snow dither, not keyed from any seed. Never applied to sea level, caves or the height
/// field.
#[must_use]
#[inline]
pub fn height_threshold_jitter(x: i32, z: i32) -> f32 {
    LAST_JITTER.with(|cell| {
        let last = cell.get();
        if last.valid && last.x == x && last.z == z {
            return last.val;
        }
        let val = height_threshold_jitter_compute(x, z);
        cell.set(LastJitter {
            x,
            z,
            val,
            valid: true,
        });
        val
    })
}

/// `threshold` moved by [`height_threshold_jitter`] at (`x`, `z`); compare `y >= result`.
#[must_use]
#[inline]
pub fn jittered_threshold(threshold: f32, x: i32, z: i32) -> f32 {
    threshold + height_threshold_jitter(x, z)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// (x, z) -> bits of (`value_dither`, `height_threshold_jitter`). Carried verbatim from the
    /// client's `surface.rs` and the server's `keenis_dither.rs`, which asserted the same table.
    const DITHER_GOLDEN: &[(i32, i32, u32, u32)] = &[
        (1000, -2000, 0x3eba_a43a, 0x3dd4_f410),
        (0, 0, 0x3b03_ae9a, 0x3f51_606e),
        (953, 339, 0x3f1e_3e57, 0xc007_04e8),
        (-31616, 9856, 0x3f05_c758, 0x3f50_9434),
        (12345, -6789, 0x3f14_f43c, 0xbfe7_ebe2),
        (-1, -1, 0x3b57_eba4, 0x3f59_a146),
        (34816, -2048, 0x3d82_694a, 0x3f53_f65c),
        (777, -777, 0x3f0e_e411, 0xbf98_b44b),
    ];

    #[test]
    fn dither_and_jitter_golden() {
        for &(x, z, dither, jitter) in DITHER_GOLDEN {
            assert_eq!(
                value_dither(x, z).to_bits(),
                dither,
                "value_dither({x}, {z})"
            );
            assert_eq!(
                height_threshold_jitter(x, z).to_bits(),
                jitter,
                "jitter({x}, {z})"
            );
        }
    }

    #[test]
    fn jitter_is_bounded() {
        let (mut lo, mut hi) = (f32::MAX, f32::MIN);
        for x in (-4000..4000).step_by(13) {
            for z in (-4000..4000).step_by(17) {
                let j = height_threshold_jitter(x, z);
                assert!((-JITTER_MAX..=JITTER_MAX).contains(&j));
                lo = lo.min(j);
                hi = hi.max(j);
            }
        }
        // It wanders both ways.
        assert!(lo < -4.0 && hi > 4.0, "range {lo}..{hi}");
        assert_eq!(
            jittered_threshold(97.0, 953, 339),
            97.0 + height_threshold_jitter(953, 339)
        );
    }

    #[test]
    fn dither_and_jitter_retain_1b_resolution_at_30m() {
        // Wave-2 D4-P0-3: f64 lattice coordinates prevent 2x2 checkerboard collapse at ±30M.
        let mut distinct_dither = 0usize;
        let mut distinct_jitter = 0usize;
        for z in 0..8 {
            let x = 30_000_000 + z * 2;
            if value_dither(x, z).to_bits() != value_dither(x + 1, z).to_bits() {
                distinct_dither += 1;
            }
            if height_threshold_jitter(x, z).to_bits() != height_threshold_jitter(x + 1, z).to_bits()
            {
                distinct_jitter += 1;
            }
            let nx = -30_000_000 - z * 2;
            if value_dither(nx, -z).to_bits() != value_dither(nx - 1, -z).to_bits() {
                distinct_dither += 1;
            }
            if height_threshold_jitter(nx, -z).to_bits()
                != height_threshold_jitter(nx - 1, -z).to_bits()
            {
                distinct_jitter += 1;
            }
        }
        assert!(
            distinct_dither >= 12,
            "value_dither collapsed at ±30M ({distinct_dither}/16 distinct)"
        );
        assert!(
            distinct_jitter >= 12,
            "height_threshold_jitter collapsed at ±30M ({distinct_jitter}/16 distinct)"
        );
    }
}
