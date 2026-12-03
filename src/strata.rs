// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ethan Poag.
//! Keenis `keenis:strata`: rock for mountain faces from a simple geological model.
//!
//! * A sedimentary **cover** whose beds follow the surface `y + fold + warp = const`. The world
//!   is split into regions ([`StrataParams::region_scale`] blocks); each has its own strike,
//!   fold wavelength and amplitude, plunge and a gentle regional tilt, and neighbouring regions
//!   are blended smoothly, so beds dip and fold differently from range to range and faces cut
//!   through them obliquely. Bed thickness swells and thins laterally and contacts are slightly
//!   irregular.
//! * A crystalline **core** below the cover. Its top follows the smoothed ground minus a cover
//!   thickness that shrinks with elevation, so the highest massifs expose granite and mid
//!   ranges show sediments. The core's banding is a steep foliation along the region's strike.
//!
//! Everything is a pure function of the surface seed, the position and the surface estimate
//! (no neighbouring chunks). Ported from Pumpkin's `strata.rs`; `sin`/`cos` are the crate's
//! deterministic [`det_sin`]/[`det_cos`], so the result is bit-identical on every platform.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::cast_lossless,
    clippy::cast_possible_wrap,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::too_many_lines,
    clippy::float_cmp
)]

use std::cell::Cell;

use crate::blocks::Block;
use crate::hash::{det_cos, det_sin, mix64, unit};

/// The parameters of the pack's `keenis:strata` rule.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StrataParams {
    pub salt: u64,
    pub region_scale: f32,
    pub fold_wavelength: f32,
    pub fold_amplitude: f32,
    pub warp_scale: f32,
    pub warp_amplitude: f32,
    pub thickness_variation: f32,
    pub core_cover_low: f32,
    pub core_cover_high: f32,
    pub core_surface_low: f32,
    pub core_surface_high: f32,
    pub foliation_dip: f32,
}

/// The pack's strata parameters.
pub const STRATA: StrataParams = StrataParams {
    salt: 6,
    region_scale: 3000.0,
    fold_wavelength: 900.0,
    fold_amplitude: 170.0,
    warp_scale: 5000.0,
    warp_amplitude: 300.0,
    thickness_variation: 0.3,
    core_cover_low: 650.0,
    core_cover_high: -80.0,
    core_surface_low: 900.0,
    core_surface_high: 1750.0,
    foliation_dip: 70.0,
};

use std::f32::consts::{PI, TAU};
/// `foliation_dip` (70 degrees) in radians.
const FOLIATION_DIP_RAD: f32 = 1.221_730_5;

use Block::{Andesite, Deepslate, Diorite, DripstoneBlock, Granite, Stone, Tuff};

const COVER_LAYERS: [(Block, f32); 57] = [
    (Deepslate, 4.0),
    (Andesite, 1.0),
    (Stone, 9.0),
    (Andesite, 2.0),
    (Stone, 7.0),
    (Andesite, 2.0),
    (Stone, 10.0),
    (Andesite, 1.0),
    (Stone, 8.0),
    (Andesite, 2.0),
    (Stone, 7.0),
    (Andesite, 2.0),
    (Andesite, 5.0),
    (Tuff, 2.0),
    (Andesite, 6.0),
    (Tuff, 3.0),
    (DripstoneBlock, 3.0),
    (Andesite, 6.0),
    (Tuff, 4.0),
    (Andesite, 4.0),
    (Tuff, 3.0),
    (Stone, 10.0),
    (Andesite, 2.0),
    (Stone, 9.0),
    (Andesite, 2.0),
    (Stone, 10.0),
    (Andesite, 1.0),
    (Stone, 6.0),
    (Andesite, 1.0),
    (Stone, 13.0),
    (Andesite, 2.0),
    (Stone, 6.0),
    (Andesite, 1.0),
    (Stone, 5.0),
    (Andesite, 2.0),
    (Stone, 12.0),
    (Andesite, 1.0),
    (Andesite, 3.0),
    (Tuff, 3.0),
    (Andesite, 4.0),
    (Tuff, 2.0),
    (Andesite, 2.0),
    (Tuff, 4.0),
    (Stone, 10.0),
    (Andesite, 2.0),
    (Stone, 13.0),
    (Andesite, 2.0),
    (Stone, 10.0),
    (Andesite, 2.0),
    (Stone, 11.0),
    (Andesite, 1.0),
    (Stone, 6.0),
    (Andesite, 2.0),
    (Stone, 8.0),
    (Andesite, 1.0),
    (Stone, 7.0),
    (Andesite, 1.0),
];

const CORE_LAYERS: [(Block, f32); 16] = [
    (Stone, 12.0),
    (Deepslate, 3.0),
    (Stone, 9.0),
    (Granite, 32.0),
    (Tuff, 5.0),
    (Diorite, 5.0),
    (Tuff, 2.0),
    (Stone, 13.0),
    (Deepslate, 4.0),
    (Granite, 28.0),
    (Deepslate, 5.0),
    (Stone, 13.0),
    (Tuff, 5.0),
    (Stone, 9.0),
    (Tuff, 3.0),
    (Granite, 17.0),
];

/// The sedimentary cover layers (block, thickness), bottom first, repeating.
pub const COVER: &[(Block, f32)] = &COVER_LAYERS;
/// The crystalline core layers (block, thickness), repeating.
pub const CORE: &[(Block, f32)] = &CORE_LAYERS;

const COVER_PREFIX: [f32; 58] = prefix58(&COVER_LAYERS);
const CORE_PREFIX: [f32; 17] = prefix17(&CORE_LAYERS);

const fn prefix58(layers: &[(Block, f32); 57]) -> [f32; 58] {
    let mut out = [0.0; 58];
    let mut i = 0;
    while i < 57 {
        out[i + 1] = out[i] + layers[i].1;
        i += 1;
    }
    out
}

const fn prefix17(layers: &[(Block, f32); 16]) -> [f32; 17] {
    let mut out = [0.0; 17];
    let mut i = 0;
    while i < 16 {
        out[i + 1] = out[i] + layers[i].1;
        i += 1;
    }
    out
}

/// Pumpkin's strata hash (kept identical to the pack's).
fn shash(seed: u64, x: i64, y: i64, z: i64) -> u64 {
    mix64(
        seed ^ mix64(
            (x as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)
                ^ (y as u64).wrapping_mul(0xc2b2_ae3d_27d4_eb4f)
                ^ (z as u64).wrapping_mul(0x1656_67b1_9e37_79f9),
        ),
    )
}

fn smooth(t: f32) -> f32 {
    t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
}

/// 2D gradient noise, roughly in [-1.7, 1.7], features about 1 unit across.
fn noise2(seed: u64, x: f32, z: f32) -> f32 {
    let (xf, zf) = (x.floor(), z.floor());
    let (xi, zi) = (xf as i64, zf as i64);
    let (tx, tz) = (x - xf, z - zf);
    let g = |i: i64, k: i64, dx: f32, dz: f32| {
        let a = unit(shash(seed, i, 0, k)) * TAU;
        det_cos(a) * dx + det_sin(a) * dz
    };
    let (u, v) = (smooth(tx), smooth(tz));
    let n00 = g(xi, zi, tx, tz);
    let n10 = g(xi.wrapping_add(1), zi, tx - 1.0, tz);
    let n01 = g(xi, zi.wrapping_add(1), tx, tz - 1.0);
    let n11 = g(xi.wrapping_add(1), zi.wrapping_add(1), tx - 1.0, tz - 1.0);
    let a = n00 + u * (n10 - n00);
    let b = n01 + u * (n11 - n01);
    (a + v * (b - a)) * 1.6
}

/// 3D value noise in [-1, 1].
fn noise3(seed: u64, x: f32, y: f32, z: f32) -> f32 {
    let (xf, yf, zf) = (x.floor(), y.floor(), z.floor());
    let (xi, yi, zi) = (xf as i64, yf as i64, zf as i64);
    let (u, v, w) = (smooth(x - xf), smooth(y - yf), smooth(z - zf));
    let c = |i: i64, j: i64, k: i64| {
        unit(shash(
            seed,
            xi.wrapping_add(i),
            yi.wrapping_add(j),
            zi.wrapping_add(k),
        )) * 2.0
            - 1.0
    };
    let l = |a: f32, b: f32, t: f32| a + t * (b - a);
    l(
        l(
            l(c(0, 0, 0), c(1, 0, 0), u),
            l(c(0, 1, 0), c(1, 1, 0), u),
            v,
        ),
        l(
            l(c(0, 0, 1), c(1, 0, 1), u),
            l(c(0, 1, 1), c(1, 1, 1), u),
            v,
        ),
        w,
    )
}

/// Geology of one column: what the per-block lookup needs.
#[derive(Clone, Copy)]
struct Column {
    /// Added to y to get the cover's bedding coordinate.
    bed_offset: f32,
    /// Lateral swelling of beds (> 0).
    thickness: f32,
    /// Top of the crystalline core.
    core_top: f32,
    /// Across-strike distance (blocks) for the core's foliation.
    across: f32,
}

/// Cache key: derived seed, column and the surface estimate's bits, so neither another seed
/// nor another estimate at the same column can hit a stale entry.
type Key = (u64, i32, i32, u32);

thread_local! {
    static CACHE: Cell<Option<(Key, Column)>> = const { Cell::new(None) };
}

fn column(p: &StrataParams, seed: u64, x: i32, z: i32, surface: f32) -> Column {
    let (xf, zf) = (x as f32, z as f32);
    let r = p.region_scale.max(256.0);
    // Regions on a jittered grid, blended bilinearly with smooth weights.
    let (gx, gz) = (xf / r, zf / r);
    let (cx0, cz0) = (gx.floor() as i64, gz.floor() as i64);
    let (wx, wz) = (smooth(gx - gx.floor()), smooth(gz - gz.floor()));
    let mut offset = 0.0;
    let mut across = 0.0;
    for (dx, dz, w) in [
        (0, 0, (1.0 - wx) * (1.0 - wz)),
        (1, 0, wx * (1.0 - wz)),
        (0, 1, (1.0 - wx) * wz),
        (1, 1, wx * wz),
    ] {
        if w <= 0.0 {
            continue;
        }
        let (ci, ck) = (cx0.wrapping_add(dx), cz0.wrapping_add(dz));
        let h = |n: i64| unit(shash(seed, ci, n, ck));
        let centre_x = (ci as f32 + 0.25 + 0.5 * h(1)) * r;
        let centre_z = (ck as f32 + 0.25 + 0.5 * h(2)) * r;
        let strike = h(3) * PI;
        let (s, c) = (det_sin(strike), det_cos(strike));
        let (lx, lz) = (xf - centre_x, zf - centre_z);
        let a = lx * c + lz * s; // across strike
        let b = -lx * s + lz * c; // along strike
        let wavelength = p.fold_wavelength * (0.6 + 0.8 * h(4));
        let amp = p.fold_amplitude * (0.15 + 0.85 * h(5) * h(5));
        let phase = h(6) * TAU;
        // Folds plunge: amplitude and phase drift slowly along strike.
        let plunge = 0.55 + 0.45 * noise2(seed ^ 0x51, b / (2.5 * wavelength), ci as f32 * 3.1);
        let drift = 1.2 * noise2(seed ^ 0x52, b / (3.0 * wavelength), ck as f32 * 2.7);
        let k = TAU * a / wavelength + phase + drift;
        let fold = amp * plunge * (det_sin(k) + 0.22 * det_sin(2.0 * k));
        // Gentle regional tilt (up to ~10 degrees) across strike.
        let tilt = (h(7) * 2.0 - 1.0) * 0.18 * a;
        offset += w * (fold + tilt);
        across += w * a;
    }
    let warp = p.warp_amplitude * noise2(seed ^ 0x53, xf / p.warp_scale, zf / p.warp_scale);
    let thickness =
        (1.0 + p.thickness_variation * noise2(seed ^ 0x54, xf / 900.0, zf / 900.0)).max(0.3);
    let t = ((surface - p.core_surface_low) / (p.core_surface_high - p.core_surface_low))
        .clamp(0.0, 1.0);
    let cover = p.core_cover_low
        + smooth(t) * (p.core_cover_high - p.core_cover_low)
        + 70.0 * noise2(seed ^ 0x55, xf / 700.0, zf / 700.0);
    Column {
        bed_offset: offset + warp,
        thickness,
        core_top: surface - cover + 0.4 * offset,
        across,
    }
}

fn pick(layers: &[(Block, f32)], prefix: &[f32], coord: f32) -> Block {
    let period = prefix.last().copied().unwrap_or(1.0);
    let t = coord.rem_euclid(period);
    let i = prefix.partition_point(|&p| p <= t).saturating_sub(1);
    layers[i.min(layers.len() - 1)].0
}

/// The strata block at (`x`, `y`, `z`) for the surface seed `surface_seed` (the
/// [`crate::surface_rules::SurfaceRules`] seed) and the field's surface estimate
/// `field_height` at the column.
///
/// Keeps a per-thread cache of the last column, keyed by seed, column and estimate.
#[must_use]
pub fn strata_block(surface_seed: u64, x: i32, y: i32, z: i32, field_height: f32) -> Block {
    let p = &STRATA;
    let seed = mix64(surface_seed ^ p.salt.wrapping_mul(0x2545_f491_4f6c_dd1d));
    let key = (seed, x, z, field_height.to_bits());
    let col = CACHE.with(|cell| match cell.get() {
        Some((k, col)) if k == key => col,
        _ => {
            let col = column(p, seed, x, z, field_height);
            cell.set(Some((key, col)));
            col
        }
    });
    let yf = y as f32;
    let jitter = noise3(seed ^ 0x61, x as f32 / 7.0, yf / 3.0, z as f32 / 7.0);
    if yf + 3.0 * jitter < col.core_top {
        let (s, c) = (det_sin(FOLIATION_DIP_RAD), det_cos(FOLIATION_DIP_RAD));
        let wobble = 5.0 * noise3(seed ^ 0x62, x as f32 / 23.0, yf / 23.0, z as f32 / 23.0);
        pick(CORE, &CORE_PREFIX, yf * c + col.across * s + wobble)
    } else {
        let bed = (yf + col.bed_offset + 0.8 * jitter) / col.thickness;
        pick(COVER, &COVER_PREFIX, bed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tables_match_the_pack() {
        assert_eq!(COVER.len(), 57);
        assert_eq!(CORE.len(), 16);
        assert_eq!(
            COVER_PREFIX[57],
            4.0 + 1.0
                + 9.0
                + 2.0
                + 7.0
                + 2.0
                + 10.0
                + 1.0
                + 8.0
                + 2.0
                + 7.0
                + 2.0
                + 5.0
                + 2.0
                + 6.0
                + 3.0
                + 3.0
                + 6.0
                + 4.0
                + 4.0
                + 3.0
                + 10.0
                + 2.0
                + 9.0
                + 2.0
                + 10.0
                + 1.0
                + 6.0
                + 1.0
                + 13.0
                + 2.0
                + 6.0
                + 1.0
                + 5.0
                + 2.0
                + 12.0
                + 1.0
                + 3.0
                + 3.0
                + 4.0
                + 2.0
                + 2.0
                + 4.0
                + 10.0
                + 2.0
                + 13.0
                + 2.0
                + 10.0
                + 2.0
                + 11.0
                + 1.0
                + 6.0
                + 2.0
                + 8.0
                + 1.0
                + 7.0
                + 1.0
        );
        assert_eq!(
            CORE_PREFIX[16],
            12.0 + 3.0
                + 9.0
                + 32.0
                + 5.0
                + 5.0
                + 2.0
                + 13.0
                + 4.0
                + 28.0
                + 5.0
                + 13.0
                + 5.0
                + 9.0
                + 3.0
                + 17.0
        );
        assert_eq!(COVER[0].0, Block::Deepslate);
        assert_eq!(CORE[3], (Block::Granite, 32.0));
    }

    #[test]
    fn noises_are_bounded_and_deterministic() {
        let (mut lo, mut hi) = (f32::MAX, f32::MIN);
        for i in 0..20_000 {
            let (x, z) = (i as f32 * 0.137, i as f32 * 0.071);
            let n = noise2(7, x, z);
            let m = noise3(7, x, z * 0.5, x * 0.3);
            assert_eq!(n.to_bits(), noise2(7, x, z).to_bits());
            lo = lo.min(n.min(m));
            hi = hi.max(n.max(m));
        }
        assert!(lo >= -1.7 && hi <= 1.7, "{lo} {hi}");
        assert!(hi - lo > 1.0, "{lo} {hi}");
    }

    #[test]
    fn seeds_and_estimates_do_not_collide_in_the_cache() {
        let a = |s, h| strata_block(s, 100, 700, 200, h);
        let first: Vec<Block> = (0..40).map(|i| a(1, 600.0 + i as f32 * 40.0)).collect();
        // Interleave another seed at the same column; results must not change.
        for (i, want) in first.iter().enumerate() {
            let _ = a(2, 600.0 + i as f32 * 40.0);
            assert_eq!(a(1, 600.0 + i as f32 * 40.0), *want);
        }
        assert!((0..40).any(|i| a(1, 900.0 + i as f32 * 20.0) != a(2, 900.0 + i as f32 * 20.0)));
    }
}
