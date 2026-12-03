// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ethan Poag.
//! The alpine snow band of a Keenis world (`keenis:snow_tiers` surface condition).
//!
//! A top block is snow when [`cell_snows`] says so at the coverage [`snow_coverage`] gives for
//! the column's real height and its field slope, with a `width == 1` cell, so the far terrain
//! and the real chunks agree block for block.
//!
//! No height-threshold jitter applies to the band.

#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]

use crate::field::KeenisField;
use crate::snow_tiers::cell_snows;

/// Height where patchy snow starts on gentle slopes.
pub const SNOW_LINE: f32 = 1180.0;
/// Summit snow line where snow caps slopes up to [`STEEP_SLOPE`].
pub const SNOW_FULL: f32 = 1500.0;
/// Height step per block above which snow stops sticking between [`SNOW_LINE`] and
/// [`SNOW_FULL`].
pub const SNOW_GENTLE_SLOPE: f32 = 0.5;
/// Slope above which no snow sticks at all.
pub const STEEP_SLOPE: f32 = 0.75;
/// Slope stencil step in blocks: `step.max(4)` for a one-block column.
pub const SLOPE_STEP: f64 = 4.0;

/// Fractional alpine-snow coverage 0..=1 for a column of `height` and `slope`.
///
/// A ramp, not a step: on gentle slopes (`<= SNOW_GENTLE_SLOPE`) it runs from [`SNOW_LINE`] to
/// [`SNOW_FULL`], so the old midpoint step at 1340 is coverage 0.5. As the slope rises toward
/// [`STEEP_SLOPE`] the ramp's start climbs toward [`SNOW_FULL`]. Steeper than that, snow does
/// not stick (0).
#[must_use]
#[inline]
pub fn snow_coverage(height: f32, slope: f32) -> f32 {
    if slope > STEEP_SLOPE {
        return 0.0;
    }
    let span = STEEP_SLOPE - SNOW_GENTLE_SLOPE;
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

/// Largest field-height difference per block to the neighbours `step` blocks away in +x and
/// +z, relative to `here`.
#[must_use]
#[inline]
pub fn slope(field: &KeenisField, x: f64, z: f64, step: f64, here: f32) -> f32 {
    let mut m = 0.0f32;
    for (dx, dz) in [(step, 0.0), (0.0, step)] {
        let h = field.sample_column(x + dx, z + dz).height;
        m = m.max((h - here).abs());
    }
    m / step as f32
}

/// Alpine coverage at column (`x`, `z`) for a top block at `height`: the slope is taken from
/// the field at the block corner with the field's own height as `here`; only `height` is the
/// real surface Y.
#[must_use]
#[inline]
pub fn column_coverage(field: &KeenisField, x: i32, z: i32, height: i32) -> f32 {
    let (fx, fz) = (f64::from(x), f64::from(z));
    let here = field.sample_column(fx, fz).height;
    snow_coverage(height as f32, slope(field, fx, fz, SLOPE_STEP, here))
}

/// Whether the top block at (`x`, `height`, `z`) is alpine snow.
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
        assert_eq!(snow_coverage(1600.0, 0.9), 0.0);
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
}
