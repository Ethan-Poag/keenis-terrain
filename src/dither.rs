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

#[inline]
fn fade(t: f32) -> f32 {
    t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
}

#[inline]
fn hash01(ix: i32, iz: i32) -> f32 {
    let mut n = (ix as u32).wrapping_mul(0x8da6_b343) ^ (iz as u32).wrapping_mul(0xd816_3841);
    n = n.wrapping_mul(0x9e37_79b9) ^ (n >> 16);
    (n & 0x00ff_ffff) as f32 / 16_777_215.0
}

#[inline]
fn value(x: f32, z: f32) -> f32 {
    let x0 = x.floor() as i32;
    let z0 = z.floor() as i32;
    let tx = fade(x - x0 as f32);
    let tz = fade(z - z0 as f32);
    let a = hash01(x0, z0) * (1.0 - tx) + hash01(x0 + 1, z0) * tx;
    let b = hash01(x0, z0 + 1) * (1.0 - tx) + hash01(x0 + 1, z0 + 1) * tx;
    a * (1.0 - tz) + b * tz
}

/// Seed-independent world-space value noise in 0..=1 at block (`x`, `z`).
///
/// Value noise at wavelengths 16 and 32, hashed on the noise lattice (not the LOD cell), so a
/// cell that splits keeps the same patches. Not keyed from any world or terrain seed.
#[must_use]
#[inline]
pub fn value_dither(x: i32, z: i32) -> f32 {
    let xf = x as f32;
    let zf = z as f32;
    (0.65 * value(xf / 16.0, zf / 16.0) + 0.35 * value(xf / 32.0 + 17.0, zf / 32.0 + 9.0))
        .clamp(0.0, 1.0)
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

/// Offset in blocks (`-JITTER_MAX..=JITTER_MAX`) added to a fixed-Y threshold at block
/// (`x`, `z`), so a sharp height cutoff wanders instead of drawing a flat line on a slope.
///
/// A slow value-noise wander plus the fine [`value_dither`] term; the same lattice hash as the
/// old snow dither, not keyed from any seed. Never applied to sea level, caves or the height
/// field.
#[must_use]
#[inline]
pub fn height_threshold_jitter(x: i32, z: i32) -> f32 {
    let wander = value(
        x as f32 / JITTER_WANDER_WAVELENGTH + JITTER_WANDER_OFFSET.0,
        z as f32 / JITTER_WANDER_WAVELENGTH + JITTER_WANDER_OFFSET.1,
    );
    ((wander - 0.5) * JITTER_WANDER_SCALE + (value_dither(x, z) - 0.5) * JITTER_FINE_SCALE)
        .clamp(-JITTER_MAX, JITTER_MAX)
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
}
