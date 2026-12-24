// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ethan Poag.
//! The pure math of the pack's climate density functions (`keenis/terrain-pack/.../
//! density_function/{temperature,vegetation,desert_fix_weight,depth,surface_height}.json`), in
//! the exact operation order of the server's router.
//!
//! The server's router computes in f32, and a biome border is a threshold on a quantized
//! value, so every bit matters: every `add`/`mul` is the f32 op of two f32 values, constants
//! are the JSON's f64 rounded to f32 ([`k`]), `mul` of two non-constant functions is 0 when its
//! first input is 0 ([`mul`]), the desert-fix spline uses `mul_add`, and noise inputs are f64.
//! The `y_clamped_gradient` terms are the exception: the router evaluates their lerp in f64 and
//! rounds once ([`clamped_map`]).
//!
//! The noise sampling itself (`minecraft:temperature`, `minecraft:vegetation`,
//! `minecraft:offset`) is engine code and is not here: these functions take the raw noise
//! values as inputs.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::suboptimal_flops,
    clippy::float_cmp,
    clippy::many_single_char_names
)]

/// `xz_scale` of `keenis:vegetation_raw` (pack v7.3; vanilla's `overworld/vegetation` uses
/// 0.25).
pub const VEGETATION_XZ_SCALE: f64 = 0.0625;

/// `keenis:temperature` lapse gradient: from this Y ...
pub const LAPSE_FROM_Y: f64 = 300.0;
/// ... to this Y ...
pub const LAPSE_TO_Y: f64 = 2200.0;
/// ... the lapse goes from this value ...
pub const LAPSE_FROM_VALUE: f64 = 0.0;
/// ... to this value, on `y` minus the height-threshold jitter.
pub const LAPSE_TO_VALUE: f64 = -1.4;

/// `keenis:depth` gradient: from this Y ...
pub const DEPTH_FROM_Y: f64 = -64.0;
/// ... to this Y ...
pub const DEPTH_TO_Y: f64 = 2032.0;
/// ... the gradient goes from this value ...
pub const DEPTH_FROM_VALUE: f64 = 0.5;
/// ... to this value.
pub const DEPTH_TO_VALUE: f64 = -15.875;
/// Factor of the surface height in `keenis:depth`.
pub const DEPTH_HEIGHT_FACTOR: f64 = 0.007_812_5;

/// Lower clamp of `keenis:surface_height`.
pub const SURFACE_HEIGHT_MIN: f64 = -56.0;
/// Upper clamp of `keenis:surface_height`.
pub const SURFACE_HEIGHT_MAX: f64 = 1960.0;

/// A constant of a density function JSON as the server holds it (f64 rounded to f32).
#[must_use]
#[inline]
pub fn k(value: f64) -> f32 {
    value as f32
}

/// `y_clamped_gradient` as the server's router has it: the progress and the lerp in f64 on the
/// JSON's constants, rounded to f32 once (an f32 evaluation is up to 3 ulps off, which a
/// temperature that cancels near a border shows).
#[must_use]
#[inline]
pub fn clamped_map(value: f64, from: f64, to: f64, new_from: f64, new_to: f64) -> f32 {
    let delta = (value - from) / (to - from);
    (if delta < 0.0 {
        new_from
    } else if delta > 1.0 {
        new_to
    } else {
        new_from + delta * (new_to - new_from)
    }) as f32
}

/// Binary `mul`: 0 when the first input is 0, like the server's.
#[must_use]
#[inline]
pub fn mul(a: f32, b: f32) -> f32 {
    if a == 0.0 { 0.0 } else { a * b }
}

/// `keenis:coord_x` / `coord_z`: a clamp-to-edge gradient from -30000 to 30000 of value
/// -30000..30000, as the server's `Gradient::compute` has it.
#[must_use]
#[inline]
pub fn coord(c: i32) -> f32 {
    let (from_c, to_c) = (-30000_i32, 30000_i32);
    let (from_v, to_v) = (-30000.0_f32, 30000.0_f32);
    let factor = (to_v - from_v) / ((to_c - from_c) as f32);
    let relative = c.clamp(from_c, to_c) - from_c;
    from_v + relative as f32 * factor
}

/// The desert-fix spline's points: (location, value, derivative); the values are fixed.
const POINTS: [(f32, f32, f32); 3] = [(0.0, 1.0, 0.0), (560.0, 1.0, 0.0), (1100.0, 0.0, 0.0)];

/// `keenis:desert_fix_weight` at block (x, z): 1 within 560 blocks of (100, 730), 0 beyond 1100.
#[must_use]
#[inline]
pub fn desert_fix_weight(x: i32, z: i32) -> f32 {
    let dx = coord(x) + k(-100.0);
    let dz = coord(z) + k(-730.0);
    let d2 = dx * dx + dz * dz;
    // Exact in f32: 1100.0 * 1100.0 == 1_210_000.0, and POINTS[2] = (1100.0, 0.0, 0.0).
    if d2 >= 1_210_000.0 {
        return 0.0;
    }
    let location = d2.sqrt();
    let n = POINTS.len();
    let after = POINTS.partition_point(|p| location >= p.0);
    if after == 0 {
        let p = POINTS[0];
        return p.1 + p.2 * (location - p.0);
    }
    if after == n {
        let p = POINTS[n - 1];
        return p.1 + p.2 * (location - p.0);
    }
    let (previous, current) = (POINTS[after - 1], POINTS[after]);
    let (start_x, end_x) = (previous.0, current.0);
    let t = (location - start_x) / (end_x - start_x);
    let h00 = (1.0 + 2.0 * t) * (1.0 - t) * (1.0 - t);
    let h10 = t * (1.0 - t) * (1.0 - t);
    let h01 = t * t * (3.0 - 2.0 * t);
    let h11 = t * t * (t - 1.0);
    h00.mul_add(
        previous.1,
        h10.mul_add(
            previous.2 * (end_x - start_x),
            h01.mul_add(current.1, h11 * (current.2 * (end_x - start_x))),
        ),
    )
}

/// A raw climate noise value `raw` with the desert fix of weight `w` applied: `raw` moved
/// toward its clamp to `lo..=hi` by `w`.
#[must_use]
#[inline]
pub fn desert_fixed(raw: f32, w: f32, lo: f64, hi: f64) -> f32 {
    let clamped = raw.clamp(k(lo), k(hi));
    raw + mul(w, clamped + raw * k(-1.0))
}

/// `keenis:temperature` without its height term, from the raw temperature noise `raw` and the
/// desert-fix weight `w`: `(base, tail)`, where the full temperature is
/// [`temperature`]`(base, tail, lapse)`.
#[must_use]
#[inline]
pub fn temperature_base_and_tail(raw: f32, w: f32) -> (f32, f32) {
    let sum_t = desert_fixed(raw, w, -0.1, 0.09);
    let base = sum_t * k(0.9) + k(0.11);
    let cold = (sum_t * k(4.0) + k(-1.4)).clamp(k(0.0), k(0.75));
    let tail = k(1.0) + cold * k(-1.0);
    (base, tail)
}

/// `keenis:vegetation` from the raw vegetation noise `raw` (sampled at
/// [`VEGETATION_XZ_SCALE`]) and the desert-fix weight `w`.
#[must_use]
#[inline]
pub fn vegetation(raw: f32, w: f32) -> f32 {
    let sum_v = desert_fixed(raw, w, -0.05, 0.25);
    sum_v * k(0.9) + k(-0.02)
}

/// `keenis:surface_height`: the field height clamped to `-56..=1960`.
#[must_use]
#[inline]
pub fn surface_height(height: f32) -> f32 {
    height.clamp(k(SURFACE_HEIGHT_MIN), k(SURFACE_HEIGHT_MAX))
}

/// The `keenis:y_clamped_gradient` lapse of the temperature at block height `y`, on `y` minus
/// the height-threshold `jitter` ([`crate::dither::height_threshold_jitter`]) at the same
/// column: 300..2200 maps to 0..-1.4.
#[must_use]
#[inline]
pub fn temperature_lapse(y: f32, jitter: f32) -> f32 {
    clamped_map(
        f64::from(y) - f64::from(jitter),
        LAPSE_FROM_Y,
        LAPSE_TO_Y,
        LAPSE_FROM_VALUE,
        LAPSE_TO_VALUE,
    )
}

/// The full `keenis:temperature` from [`temperature_base_and_tail`] and [`temperature_lapse`].
#[must_use]
#[inline]
pub fn temperature(base: f32, tail: f32, lapse: f32) -> f32 {
    base + mul(lapse, tail)
}

/// `keenis:depth` at block height `y` for a [`surface_height`] of `surface_height`.
#[must_use]
#[inline]
pub fn depth(surface_height: f32, y: f32) -> f32 {
    surface_height * k(DEPTH_HEIGHT_FACTOR)
        + clamped_map(
            f64::from(y),
            DEPTH_FROM_Y,
            DEPTH_TO_Y,
            DEPTH_FROM_VALUE,
            DEPTH_TO_VALUE,
        )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Goldens below were generated once from a scratch copy of the ORIGINAL functions in the
    /// client's `keenis_climate.rs` (f9 `9f61e0a13d`), so they pin that code, not this module.
    /// (x, z, `desert_fix_weight` bits)
    const DESERT_GOLDEN: &[(i32, i32, u32)] = &[
        (100, 730, 0x3f80_0000),
        (660, 730, 0x3f80_0000),
        (1260, 730, 0x0000_0000),
        (1200, 730, 0x0000_0000),
        (100, 1560, 0x3f00_0000),
        (0, 0, 0x3f3f_a1de),
        (-30000, 30000, 0x0000_0000),
        (35000, -40000, 0x0000_0000),
        (-250, 400, 0x3f80_0000),
        (400, 900, 0x3f80_0000),
        (100, -2270, 0x0000_0000),
        (300, 1000, 0x3f80_0000),
        (-31616, -24064, 0x0000_0000),
    ];

    const COORD_GOLDEN: &[(i32, u32)] = &[
        (-40000, 0xc6ea_6000),
        (-30000, 0xc6ea_6000),
        (-1, 0xbf80_0000),
        (0, 0x0000_0000),
        (1, 0x3f80_0000),
        (12345, 0x4640_e400),
        (30000, 0x46ea_6000),
        (45000, 0x46ea_6000),
    ];

    /// (value, `clamped_map` bits) for the temperature lapse gradient 300..2200 -> 0..-1.4.
    const LAPSE_MAP_GOLDEN: &[(f64, u32)] = &[
        (-100.0, 0x0000_0000),
        (0.0, 0x0000_0000),
        (299.5, 0x0000_0000),
        (300.0, 0x0000_0000),
        (700.25, 0xbe96_ffe4),
        (1250.0, 0xbf33_3333),
        (2199.0, 0xbfb3_1b0e),
        (2200.0, 0xbfb3_3333),
        (3000.0, 0xbfb3_3333),
    ];

    /// (value, `clamped_map` bits) for the depth gradient -64..2032 -> 0.5..-15.875.
    const DEPTH_MAP_GOLDEN: &[(f64, u32)] = &[
        (-100.0, 0x3f00_0000),
        (-64.0, 0x3f00_0000),
        (0.0, 0x0000_0000),
        (63.0, 0xbefc_0000),
        (1000.5, 0xc0fa_2000),
        (2032.0, 0xc17e_0000),
        (3000.0, 0xc17e_0000),
    ];

    /// (raw temperature noise, desert-fix weight, base bits, tail bits)
    const TEMPERATURE_GOLDEN: &[(f32, f32, u32, u32)] = &[
        (0.0, 0.0, 0x3de1_47ae, 0x3f80_0000),
        (0.05, 0.0, 0x3e1e_b852, 0x3f80_0000),
        (-0.3, 0.0, 0xbe23_d70b, 0x3f80_0000),
        (0.4, 0.0, 0x3ef0_a3d6, 0x3f4c_cccc),
        (0.2, 1.0, 0x3e43_9581, 0x3f80_0000),
        (-0.3, 1.0, 0x3ca3_d710, 0x3f80_0000),
        (0.05, 0.5, 0x3e1e_b852, 0x3f80_0000),
        (0.4, 0.37, 0x3ebb_c948, 0x3f80_0000),
        (-0.1, 1.0, 0x3ca3_d70c, 0x3f80_0000),
        (0.09, 0.25, 0x3e43_9581, 0x3f80_0000),
        (0.6, 0.8, 0x3e90_cb2a, 0x3f80_0000),
    ];

    /// (raw vegetation noise, desert-fix weight, vegetation bits)
    const VEGETATION_GOLDEN: &[(f32, f32, u32)] = &[
        (0.0, 0.0, 0xbca3_d70a),
        (0.3, 0.0, 0x3e80_0000),
        (-0.2, 0.0, 0xbe4c_cccc),
        (0.1, 1.0, 0x3d8f_5c28),
        (0.5, 1.0, 0x3e51_eb85),
        (-0.2, 0.5, 0xbe07_ae14),
        (0.25, 0.3, 0x3e51_eb85),
    ];

    const SURFACE_HEIGHT_GOLDEN: &[(f32, u32)] = &[
        (-100.0, 0xc260_0000),
        (-56.0, 0xc260_0000),
        (0.0, 0x0000_0000),
        (93.5002, 0x42bb_001a),
        (1960.0, 0x44f5_0000),
        (2500.0, 0x44f5_0000),
    ];

    /// (y, jitter, lapse bits, temperature bits for raw noise 0.2 / weight 0)
    const LAPSE_GOLDEN: &[(f32, f32, u32, u32)] = &[
        (64.0, 0.0, 0x0000_0000, 0x3e94_7ae1),
        (300.0, 0.0, 0x0000_0000, 0x3e94_7ae1),
        (300.0, -8.0, 0xbbc1_28a3, 0x3e91_763e),
        (308.0, 8.0, 0x0000_0000, 0x3e94_7ae1),
        (1000.0, 3.5, 0xbf03_61c4, 0xbe64_914e),
        (1620.0, -2.25, 0xbf79_6b09, 0xbf2f_2d98),
        (2200.0, 0.0, 0xbfb3_3333, 0xbf8e_147b),
        (2400.0, 7.9, 0xbfb3_3333, 0xbf8e_147b),
        (0.0, 5.0, 0x0000_0000, 0x3e94_7ae1),
    ];

    /// (surface height, y, depth bits)
    const DEPTH_GOLDEN: &[(f32, f32, u32)] = &[
        (63.0, 64.0, 0xbc00_0000),
        (-56.0, -64.0, 0x3d80_0000),
        (1960.0, 2032.0, 0xbf10_0000),
        (500.0, 0.0, 0x407a_0000),
        (93.5, 320.0, 0xbfe2_8000),
        (1224.459, 1200.0, 0x3e43_ac00),
        (30.0, 3000.0, 0xc17a_4000),
    ];

    #[test]
    fn desert_fix_weight_golden() {
        for &(x, z, bits) in DESERT_GOLDEN {
            assert_eq!(
                desert_fix_weight(x, z).to_bits(),
                bits,
                "desert_fix_weight({x}, {z})"
            );
        }
        for &(c, bits) in COORD_GOLDEN {
            assert_eq!(coord(c).to_bits(), bits, "coord({c})");
        }
    }

    #[test]
    fn the_desert_fix_weight_is_the_pack_spline() {
        assert_eq!(desert_fix_weight(100, 730), 1.0);
        assert_eq!(desert_fix_weight(100 + 560, 730), 1.0);
        assert_eq!(desert_fix_weight(100 + 1100, 730), 0.0);
        assert_eq!(desert_fix_weight(100, 730 - 3000), 0.0);
        let mid = desert_fix_weight(100, 730 + 830);
        assert!(mid > 0.0 && mid < 1.0, "{mid}");
        // Monotonic falloff between the two knots.
        let mut last = 1.0;
        for d in (560..=1100).step_by(10) {
            let w = desert_fix_weight(100 + d, 730);
            assert!(w <= last + 1e-6, "{d}: {w} > {last}");
            last = w;
        }
    }

    #[test]
    fn clamped_map_golden() {
        for &(v, bits) in LAPSE_MAP_GOLDEN {
            let got = clamped_map(v, 300.0, 2200.0, 0.0, -1.4);
            assert_eq!(got.to_bits(), bits, "lapse gradient at {v}");
        }
        for &(v, bits) in DEPTH_MAP_GOLDEN {
            let got = clamped_map(v, -64.0, 2032.0, 0.5, -15.875);
            assert_eq!(got.to_bits(), bits, "depth gradient at {v}");
        }
    }

    #[test]
    fn mul_short_circuits_on_zero() {
        assert_eq!(mul(0.0, f32::INFINITY).to_bits(), 0.0f32.to_bits());
        assert_eq!(mul(0.0, f32::NAN).to_bits(), 0.0f32.to_bits());
        assert_eq!(mul(2.0, 3.0), 6.0);
        assert!(mul(f32::NAN, 1.0).is_nan());
    }

    #[test]
    fn temperature_base_and_tail_golden() {
        for &(raw, w, base, tail) in TEMPERATURE_GOLDEN {
            let (b, t) = temperature_base_and_tail(raw, w);
            assert_eq!(b.to_bits(), base, "base({raw}, {w})");
            assert_eq!(t.to_bits(), tail, "tail({raw}, {w})");
        }
    }

    #[test]
    fn vegetation_and_surface_height_golden() {
        for &(raw, w, bits) in VEGETATION_GOLDEN {
            assert_eq!(vegetation(raw, w).to_bits(), bits, "vegetation({raw}, {w})");
        }
        for &(h, bits) in SURFACE_HEIGHT_GOLDEN {
            assert_eq!(surface_height(h).to_bits(), bits, "surface_height({h})");
        }
    }

    #[test]
    fn temperature_lapse_golden() {
        let (base, tail) = temperature_base_and_tail(0.2, 0.0);
        for &(y, jitter, lapse, temp) in LAPSE_GOLDEN {
            let l = temperature_lapse(y, jitter);
            assert_eq!(l.to_bits(), lapse, "lapse({y}, {jitter})");
            assert_eq!(
                temperature(base, tail, l).to_bits(),
                temp,
                "temperature({y}, {jitter})"
            );
        }
    }

    #[test]
    fn depth_at_y() {
        for &(h, y, bits) in DEPTH_GOLDEN {
            assert_eq!(depth(h, y).to_bits(), bits, "depth({h}, {y})");
        }
    }
}
