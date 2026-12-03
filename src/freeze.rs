// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ethan Poag.
//! Freeze-rule snow coverage math of a Keenis world.
//!
//! Vanilla `freeze_top_layer` snows where the height-adjusted temperature is below 0.15, which
//! steps at every biome quart. Keenis instead turns the temperature into a coverage 0..=1 (a
//! ramp, [`freeze_coverage`]) and blends the coverage of the four biomes around a point
//! bilinearly over [`FREEZE_BLEND`] blocks ([`blend`]). A column snows when
//! [`crate::snow_tiers::cell_snows`] says so at that coverage.
//!
//! Only the pure math lives here. Looking up biomes and their temperatures is engine code, on
//! both the server and the client.

#![allow(clippy::suboptimal_flops)]

/// Freeze-rule coverage is 0 at this height-adjusted temperature. The midpoint of the ramp is
/// still vanilla's 0.15. Widened from 0.20..0.10 to 0.25..0.05.
pub const FREEZE_START: f32 = 0.25;
/// Freeze-rule coverage is 1 at and below this height-adjusted temperature.
pub const FREEZE_FULL: f32 = 0.05;
/// Blocks over which the freeze snow blends between biomes (a multiple of 4).
pub const FREEZE_BLEND: i32 = 32;
/// Temperature of a biome with no precipitation: never freezes, so a quart border with a warm
/// biome feathers.
pub const NO_PRECIPITATION_TEMPERATURE: f32 = 2.0;

/// The freeze ramp `(start, full)` for a biome of `base_temperature`.
///
/// Coverage is 0 at `start` and 1 at `full`. A biome warmer than 0.15 starts ramping at its own
/// base temperature (capped at [`FREEZE_START`]) so it is never already partly frozen at sea
/// level; colder biomes use [`FREEZE_START`] / [`FREEZE_FULL`]. The midpoint is always 0.15
/// (`start + full = 0.30`).
#[must_use]
#[inline]
pub fn freeze_ramp(base_temperature: f32) -> (f32, f32) {
    if base_temperature > 0.15 {
        let start = base_temperature.min(FREEZE_START);
        // At the cap, return the constant itself: `0.30 - 0.25` is not exactly `0.05` in f32.
        let full = if start == FREEZE_START {
            FREEZE_FULL
        } else {
            0.30 - start
        };
        (start, full)
    } else {
        (FREEZE_START, FREEZE_FULL)
    }
}

/// Freeze-rule coverage 0..=1 from a height-adjusted `temperature` in a biome of
/// `base_temperature`: linear from 0 at the [`freeze_ramp`] start to 1 at its full point.
#[must_use]
#[inline]
pub fn freeze_coverage(temperature: f32, base_temperature: f32) -> f32 {
    let (start, full) = freeze_ramp(base_temperature);
    ((start - temperature) / (start - full)).clamp(0.0, 1.0)
}

/// Linear interpolation; the operation order is part of the contract.
#[must_use]
#[inline]
pub fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

/// Bilinear blend of the four corner coverages (`fx` along x first).
#[must_use]
#[inline]
pub fn blend(c00: f32, c10: f32, c01: f32, c11: f32, fx: f32, fz: f32) -> f32 {
    lerp(lerp(c00, c10, fx), lerp(c01, c11, fx), fz)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The pre-ramp-from-base rule, for comparison.
    fn old_ramp(t: f32) -> f32 {
        ((FREEZE_START - t) / (FREEZE_START - FREEZE_FULL)).clamp(0.0, 1.0)
    }

    #[test]
    fn freeze_ramp_and_coverage() {
        assert_eq!(freeze_coverage(0.25, 0.25), 0.0);
        assert_eq!(freeze_coverage(0.5, 0.25), 0.0);
        assert_eq!(freeze_coverage(2.0, 0.25), 0.0);
        assert!((freeze_coverage(0.15, 0.25) - 0.5).abs() < 1e-6);
        assert_eq!(freeze_coverage(0.05, 0.25), 1.0);
        assert_eq!(freeze_coverage(-1.0, 0.25), 1.0);
        // monotone, linear between
        assert!((freeze_coverage(0.2, 0.25) - 0.25).abs() < 1e-6);
        assert!((freeze_coverage(0.1, 0.25) - 0.75).abs() < 1e-6);
        // windswept_hills / stony_shore (base 0.2) at y 64 are 0.2: not frozen at all.
        assert_eq!(freeze_coverage(0.2, 0.2), 0.0);
        let (s, f) = freeze_ramp(0.2);
        assert!((s - 0.2).abs() < 1e-6 && (f - 0.1).abs() < 1e-6);
        // Taiga (0.25) and colder biomes keep the old ramp exactly.
        for base in [0.25f32, 0.8, 0.15, 0.0, -0.5] {
            for t in [0.3f32, 0.25, 0.2, 0.15, 0.1, 0.05, 0.0, -0.3] {
                assert_eq!(freeze_coverage(t, base), old_ramp(t), "base {base} t {t}");
            }
        }
        // Midpoint 0.15 -> 0.5 for every base.
        for base in [0.2f32, 0.25, 0.8, 0.0, -0.5] {
            assert!(
                (freeze_coverage(0.15, base) - 0.5).abs() < 1e-5,
                "base {base}"
            );
        }
        assert_eq!(FREEZE_BLEND, 32);
        assert_eq!(NO_PRECIPITATION_TEMPERATURE, 2.0);
    }

    #[test]
    fn bilinear_blend_is_continuous() {
        // Coverage at x just below the cell edge (fx -> 1 in cell gx) must equal coverage
        // at the edge (fx = 0 in cell gx + 1): corners (1, *) of the left cell are the
        // corners (0, *) of the right cell.
        let (a, b, c, d) = (0.0_f32, 1.0, 0.25, 0.75);
        let left_edge = blend(a, b, c, d, 1.0, 0.4);
        let right_edge = blend(b, 0.5, d, 0.1, 0.0, 0.4);
        assert_eq!(left_edge.to_bits(), right_edge.to_bits());
        // and the same along z
        let top = blend(a, b, c, d, 0.3, 1.0);
        let next = blend(c, d, 0.9, 0.2, 0.3, 0.0);
        assert_eq!(top.to_bits(), next.to_bits());
        // a ramp across the 32 block cell goes smoothly from corner value to corner value
        let mut prev = blend(a, b, c, d, 0.0, 0.0);
        assert_eq!(prev, 0.0);
        for i in 1..=FREEZE_BLEND {
            #[allow(clippy::cast_precision_loss)]
            let fx = i as f32 / FREEZE_BLEND as f32;
            let now = blend(a, b, c, d, fx, 0.0);
            #[allow(clippy::cast_precision_loss)]
            let step = 1.0 / FREEZE_BLEND as f32 + 1e-6;
            assert!(now >= prev && now - prev <= step);
            prev = now;
        }
        assert_eq!(prev, 1.0);
    }
}
