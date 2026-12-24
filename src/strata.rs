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

use std::cell::RefCell;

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

use std::f32::consts::{FRAC_PI_2 as HALF_PI, PI, TAU};
/// `foliation_dip` (70 degrees) in radians.
const FOLIATION_DIP_RAD: f32 = 1.221_730_5;

/// `const fn` equivalent of [`det_sin`] for `|x| < PI` (where range-reduction `k == 0.0`).
const fn det_sin_k0(x: f32) -> f32 {
    let r = if x > HALF_PI {
        PI - x
    } else if x < -HALF_PI {
        -PI - x
    } else {
        x
    };
    let r2 = r * r;
    r * (1.0
        + r2 * (-1.0 / 6.0
            + r2 * (1.0 / 120.0 + r2 * (-1.0 / 5040.0 + r2 * (1.0 / 362_880.0)))))
}

/// Precomputed `det_sin(FOLIATION_DIP_RAD)` (bit-identical).
const FOLIATION_SIN: f32 = det_sin_k0(FOLIATION_DIP_RAD);
/// Precomputed `det_cos(FOLIATION_DIP_RAD)` (bit-identical).
const FOLIATION_COS: f32 = det_sin_k0(FOLIATION_DIP_RAD + HALF_PI);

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
const COVER_PERIOD: f32 = COVER_PREFIX[57];
const CORE_PERIOD: f32 = CORE_PREFIX[16];
const INV_COVER_PERIOD: f64 = 1.0 / (COVER_PERIOD as f64);
const INV_CORE_PERIOD: f64 = 1.0 / (CORE_PERIOD as f64);

const SHASH_KX: u64 = 0x9e37_79b9_7f4a_7c15;
const SHASH_KY: u64 = 0xc2b2_ae3d_27d4_eb4f;
const SHASH_KZ: u64 = 0x1656_67b1_9e37_79f9;

const fn smooth_const(t: f32) -> f32 {
    t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
}

const fn make_smooth_lut<const N: usize>() -> [f32; N] {
    let mut out = [0.0f32; N];
    let mut i = 0;
    while i < N {
        out[i] = smooth_const(((i as f64) / (N as f64)) as f32);
        i += 1;
    }
    out
}

const SMOOTH_DIV3: [f32; 3] = make_smooth_lut::<3>();
const SMOOTH_DIV7: [f32; 7] = make_smooth_lut::<7>();
const SMOOTH_DIV23: [f32; 23] = make_smooth_lut::<23>();

/// Fast, bit-exact Euclidean modulo for positive exact-integer `period` (`COVER_PERIOD` / `CORE_PERIOD`).
///
/// Eliminates `compiler_builtins::fmodf` and `libm::floor` on baseline x86-64 by using
/// `f64` quotient truncation (`as i64`) for normal coordinate ranges (`|coord| < 2^24`).
#[inline(always)]
fn fast_rem_euclid(coord: f32, period: f32, inv_period: f64) -> f32 {
    if coord.abs() < 16_777_216.0 {
        let d = f64::from(coord);
        let p64 = f64::from(period);
        let q_raw = d * inv_period;
        let mut qi = q_raw as i64;
        if (qi as f64) > q_raw {
            qi -= 1;
        }
        let mut r64 = d - (qi as f64) * p64;
        if r64 < 0.0 {
            r64 += p64;
        } else if r64 >= p64 {
            r64 -= p64;
        }
        r64 as f32
    } else {
        coord.rem_euclid(period)
    }
}

/// Fast `f64::floor` without calling `libm::floor` on baseline x86-64 for `|x| < 2^52`.
#[inline(always)]
fn fast_floor_f64(x: f64) -> (i64, f64) {
    if x.abs() < 4_503_599_627_370_496.0 {
        let mut i = x as i64;
        let mut f = i as f64;
        if f > x {
            i -= 1;
            f = i as f64;
        }
        (i, f)
    } else {
        let f = x.floor();
        (f as i64, f)
    }
}

/// `unit(h) * 2.0 - 1.0`, bit-exact because `2.0 / 16_777_216.0 == 2^-23` is an exact power of two.
#[inline(always)]
fn unit_signed(h: u64) -> f32 {
    ((h >> 40) as f32) * (1.0 / 8_388_608.0) - 1.0
}

/// Differential erosion resistance of each strata rock block in `[-1, 1]`.
///
/// Positive values represent competent, cliff-forming caprock beds that weather into
/// protruding ledges (`Deepslate`, `Granite`, `Diorite`, `Stone`); negative values
/// represent softer, friable beds (`Tuff`, `DripstoneBlock`, thin `Andesite` partings)
/// that recess into bedding-plane notches directly beneath resistant ledges.
#[inline]
#[must_use]
pub const fn block_hardness(b: Block) -> f32 {
    match b {
        Block::Deepslate => 0.95,
        Block::Granite => 0.75,
        Block::Diorite => 0.55,
        Block::Stone => 0.35,
        Block::Andesite => -0.35,
        Block::DripstoneBlock => -0.70,
        Block::Tuff => -0.95,
        _ => 0.0,
    }
}

const fn mean_hardness(layers: &[(Block, f32)]) -> f32 {
    let mut sum = 0.0;
    let mut tot = 0.0;
    let mut i = 0;
    while i < layers.len() {
        sum += block_hardness(layers[i].0) * layers[i].1;
        tot += layers[i].1;
        i += 1;
    }
    if tot > 0.0 { sum / tot } else { 0.0 }
}

const COVER_MEAN_HARDNESS: f32 = mean_hardness(&COVER_LAYERS);
const CORE_MEAN_HARDNESS: f32 = mean_hardness(&CORE_LAYERS);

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

const GRAD2_CACHE_SLOTS: usize = 256;

#[derive(Clone, Copy)]
struct Grad2Entry {
    seed: u64,
    i: i64,
    k: i64,
    cos: f32,
    sin: f32,
    valid: bool,
}

impl Grad2Entry {
    const EMPTY: Self = Self {
        seed: 0,
        i: 0,
        k: 0,
        cos: 0.0,
        sin: 0.0,
        valid: false,
    };
}

const REGION_CACHE_SLOTS: usize = 64;

#[derive(Clone, Copy)]
struct RegionParams {
    seed: u64,
    ci: i64,
    ck: i64,
    valid: bool,
    /// Local region-centre offset within cell `(ci, ck)`: `(0.25 + 0.5 * h) * r`.
    /// Stored relative to `(ci * r, ck * r)` so all 24 bits of `h(1), h(2)` survive at ±30M.
    centre_off_x: f32,
    centre_off_z: f32,
    s: f32,
    c: f32,
    wavelength: f32,
    amp: f32,
    phase: f32,
    tilt_coeff: f32,
}

impl RegionParams {
    const EMPTY: Self = Self {
        seed: 0,
        ci: 0,
        ck: 0,
        valid: false,
        centre_off_x: 0.0,
        centre_off_z: 0.0,
        s: 0.0,
        c: 0.0,
        wavelength: 0.0,
        amp: 0.0,
        phase: 0.0,
        tilt_coeff: 0.0,
    };
}

thread_local! {
    static GRAD2_CACHE: RefCell<[Grad2Entry; GRAD2_CACHE_SLOTS]> =
        const { RefCell::new([Grad2Entry::EMPTY; GRAD2_CACHE_SLOTS]) };
    static REGION_CACHE: RefCell<[RegionParams; REGION_CACHE_SLOTS]> =
        const { RefCell::new([RegionParams::EMPTY; REGION_CACHE_SLOTS]) };
}

#[inline]
fn grad2_slot(seed: u64, i: i64, k: i64) -> usize {
    (((seed as usize) & 7) << 5) | (((k as usize) & 3) << 3) | ((i as usize) & 7)
}

#[inline]
fn region_slot(seed: u64, ci: i64, ck: i64) -> usize {
    (((ci as usize) & 7) | (((ck as usize) & 7) << 3)) ^ ((seed as usize) & 63)
}

#[inline]
fn cached_region_params_in(
    tbl: &mut [RegionParams; REGION_CACHE_SLOTS],
    p: &StrataParams,
    seed: u64,
    ci: i64,
    ck: i64,
    r: f32,
) -> RegionParams {
    let slot = region_slot(seed, ci, ck);
    let cur = tbl[slot];
    if cur.valid && cur.seed == seed && cur.ci == ci && cur.ck == ck {
        return cur;
    }
    let h = |n: i64| unit(shash(seed, ci, n, ck));
    let centre_off_x = (0.25 + 0.5 * h(1)) * r;
    let centre_off_z = (0.25 + 0.5 * h(2)) * r;
    let strike = h(3) * PI;
    let (s, c) = (det_sin(strike), det_cos(strike));
    let wavelength = p.fold_wavelength * (0.6 + 0.8 * h(4));
    let amp = p.fold_amplitude * (0.15 + 0.85 * h(5) * h(5));
    let phase = h(6) * TAU;
    let tilt_coeff = (h(7) * 2.0 - 1.0) * 0.18;
    let entry = RegionParams {
        seed,
        ci,
        ck,
        valid: true,
        centre_off_x,
        centre_off_z,
        s,
        c,
        wavelength,
        amp,
        phase,
        tilt_coeff,
    };
    tbl[slot] = entry;
    entry
}

/// 2D gradient noise using a pre-borrowed `GRAD2_CACHE` table.
#[inline]
fn noise2_in(tbl: &mut [Grad2Entry; GRAD2_CACHE_SLOTS], seed: u64, x: f64, z: f64) -> f32 {
    let (xi, xf) = fast_floor_f64(x);
    let (zi, zf) = fast_floor_f64(z);
    let (tx, tz) = ((x - xf) as f32, (z - zf) as f32);
    let (u, v) = (smooth(tx), smooth(tz));
    let xi1 = xi.wrapping_add(1);
    let zi1 = zi.wrapping_add(1);
    let mut g = |i: i64, k: i64, dx: f32, dz: f32| -> f32 {
        let slot = grad2_slot(seed, i, k);
        let cur = tbl[slot];
        let (cos, sin) = if cur.valid && cur.seed == seed && cur.i == i && cur.k == k {
            (cur.cos, cur.sin)
        } else {
            let a = unit(shash(seed, i, 0, k)) * TAU;
            let cos = det_cos(a);
            let sin = det_sin(a);
            tbl[slot] = Grad2Entry {
                seed,
                i,
                k,
                cos,
                sin,
                valid: true,
            };
            (cos, sin)
        };
        cos * dx + sin * dz
    };
    let n00 = g(xi, zi, tx, tz);
    let n10 = g(xi1, zi, tx - 1.0, tz);
    let n01 = g(xi, zi1, tx, tz - 1.0);
    let n11 = g(xi1, zi1, tx - 1.0, tz - 1.0);
    let a = n00 + u * (n10 - n00);
    let b = n01 + u * (n11 - n01);
    (a + v * (b - a)) * 1.6
}

/// 2D gradient noise, roughly in [-1.7, 1.7], features about 1 unit across.
/// Coordinates are split in `f64` so 1-block precision holds across ±30,000,000.
#[cfg(test)]
fn noise2(seed: u64, x: f64, z: f64) -> f32 {
    GRAD2_CACHE.with(|cache| noise2_in(&mut cache.borrow_mut(), seed, x, z))
}

/// 3D value noise in [-1, 1].
/// Coordinates are split in `f64` so 1-block precision holds across ±30,000,000.
#[inline]
fn noise3(seed: u64, x: f64, y: f64, z: f64) -> f32 {
    let (xi, xf) = fast_floor_f64(x);
    let (yi, yf) = fast_floor_f64(y);
    let (zi, zf) = fast_floor_f64(z);
    let (u, v, w) = (
        smooth((x - xf) as f32),
        smooth((y - yf) as f32),
        smooth((z - zf) as f32),
    );
    let x0m = (xi as u64).wrapping_mul(SHASH_KX);
    let x1m = (xi.wrapping_add(1) as u64).wrapping_mul(SHASH_KX);
    let y0m = (yi as u64).wrapping_mul(SHASH_KY);
    let y1m = (yi.wrapping_add(1) as u64).wrapping_mul(SHASH_KY);
    let z0m = (zi as u64).wrapping_mul(SHASH_KZ);
    let z1m = (zi.wrapping_add(1) as u64).wrapping_mul(SHASH_KZ);
    let xz00 = x0m ^ z0m;
    let xz10 = x1m ^ z0m;
    let xz01 = x0m ^ z1m;
    let xz11 = x1m ^ z1m;
    let c = |xzm: u64, ym: u64| unit_signed(mix64(seed ^ mix64(xzm ^ ym)));
    let l = |a: f32, b: f32, t: f32| a + t * (b - a);
    let a0 = l(c(xz00, y0m), c(xz10, y0m), u);
    let a1 = l(c(xz00, y1m), c(xz10, y1m), u);
    let b0 = l(c(xz01, y0m), c(xz11, y0m), u);
    let b1 = l(c(xz01, y1m), c(xz11, y1m), u);
    l(l(a0, a1, v), l(b0, b1, v), w)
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

/// Cache key: derived seed, column, surface estimate bits, and quantized sedimentary flatness,
/// so neither another seed, estimate, nor geological province can hit a stale entry.
type Key = (u64, i32, i32, u32, u8);

/// 8×8 rolling block window (64 slots) eliminates horizontal/interleaved column cache thrashing.
const CACHE_SLOTS: usize = 64;

thread_local! {
    static CACHE: RefCell<[Option<(Key, Column)>; CACHE_SLOTS]> =
        const { RefCell::new([None; CACHE_SLOTS]) };
}

fn column(p: &StrataParams, seed: u64, x: i32, z: i32, surface: f32, sed_raw: f32) -> Column {
    let sed = sed_raw.clamp(0.0, 1.0);
    let fold_scale = 1.0 + sed * (0.08 - 1.0); // 1.0x alpine nappes -> 0.08x flat plateau
    let tilt_scale = 1.0 + sed * (0.12 - 1.0); // 10° alpine tilt -> <= 1.2° flat plateau
    let warp_scale_amp = 1.0 + sed * (0.10 - 1.0); // 300m alpine warp -> 30m plateau swell
    let (xf, zf) = (f64::from(x), f64::from(z));
    let r = p.region_scale.max(256.0);
    let r64 = f64::from(r);
    // Regions on a jittered grid, blended bilinearly with smooth weights (f64 grid split).
    let (gx, gz) = (xf / r64, zf / r64);
    let (cx0, gx_fl) = fast_floor_f64(gx);
    let (cz0, gz_fl) = fast_floor_f64(gz);
    let (wx, wz) = (smooth((gx - gx_fl) as f32), smooth((gz - gz_fl) as f32));
    let mut offset = 0.0;
    let mut across = 0.0;
    let (warp, thickness, cover_noise) = REGION_CACHE.with(|rcache| {
        let mut rtbl = rcache.borrow_mut();
        GRAD2_CACHE.with(|gcache| {
            let mut gtbl = gcache.borrow_mut();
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
                let rp = cached_region_params_in(&mut rtbl, p, seed, ci, ck, r);
                // Subtract the region origin `(ci * r, ck * r)` in `f64` before casting to `f32`:
                // 0-ULP identical in origin cell `(0, 0)` and exact sub-millimeter at ±30M.
                let lx = (xf - (ci as f64) * r64 - f64::from(rp.centre_off_x)) as f32;
                let lz = (zf - (ck as f64) * r64 - f64::from(rp.centre_off_z)) as f32;
                let a = lx * rp.c + lz * rp.s; // across strike
                let b = -lx * rp.s + lz * rp.c; // along strike
                // Folds plunge: amplitude and phase drift slowly along strike.
                let plunge = 0.55
                    + 0.45
                        * noise2_in(
                            &mut gtbl,
                            seed ^ 0x51,
                            f64::from(b) / (2.5 * f64::from(rp.wavelength)),
                            (ci as f64) * f64::from(3.1_f32),
                        );
                let drift = 1.2
                    * noise2_in(
                        &mut gtbl,
                        seed ^ 0x52,
                        f64::from(b) / (3.0 * f64::from(rp.wavelength)),
                        (ck as f64) * f64::from(2.7_f32),
                    );
                let k = TAU * a / rp.wavelength + rp.phase + drift;
                let fold = rp.amp * fold_scale * plunge * (det_sin(k) + 0.22 * det_sin(2.0 * k));
                // Gentle regional tilt (up to ~10 degrees alpine, <= 1.2 degrees flat plateau) across strike.
                let tilt = rp.tilt_coeff * tilt_scale * a;
                offset += w * (fold + tilt);
                across += w * a;
            }
            let warp = p.warp_amplitude
                * warp_scale_amp
                * noise2_in(
                    &mut gtbl,
                    seed ^ 0x53,
                    xf / f64::from(p.warp_scale),
                    zf / f64::from(p.warp_scale),
                );
            let thickness = (1.0
                + p.thickness_variation * noise2_in(&mut gtbl, seed ^ 0x54, xf / 900.0, zf / 900.0))
            .max(0.3);
            let cover_noise = 70.0 * noise2_in(&mut gtbl, seed ^ 0x55, xf / 700.0, zf / 700.0);
            (warp, thickness, cover_noise)
        })
    });
    let core_lo = p.core_surface_low + 600.0 * sed;
    let core_hi = p.core_surface_high + 600.0 * sed;
    let t = ((surface - core_lo) / (core_hi - core_lo)).clamp(0.0, 1.0);
    let cover = p.core_cover_low
        + smooth(t) * (p.core_cover_high - p.core_cover_low)
        + cover_noise;
    Column {
        bed_offset: offset + warp,
        thickness,
        core_top: surface - cover + 0.4 * offset - 280.0 * sed,
        across,
    }
}

#[inline]
fn eval_hardness_at_index(
    layers: &[(Block, f32)],
    prefix: &[f32],
    mean: f32,
    t: f32,
    i: usize,
    half_w: f32,
) -> f32 {
    let n = layers.len();
    let p0 = prefix[i];
    let p1 = prefix[i + 1];
    let h_cur = block_hardness(layers[i].0);
    let w = half_w.min(0.5 * (p1 - p0).max(1e-3));
    let h = if t - p0 < w {
        let i_prev = if i == 0 { n - 1 } else { i - 1 };
        let u = (0.5 + 0.5 * (t - p0) / w).clamp(0.0, 1.0);
        let s = smooth(u);
        block_hardness(layers[i_prev].0) * (1.0 - s) + h_cur * s
    } else if p1 - t < w {
        let i_next = if i + 1 == n { 0 } else { i + 1 };
        let u = (0.5 + 0.5 * (p1 - t) / w).clamp(0.0, 1.0);
        let s = smooth(u);
        block_hardness(layers[i_next].0) * (1.0 - s) + h_cur * s
    } else {
        h_cur
    };
    h - mean
}

#[inline]
fn find_layer_with_hint(prefix: &[f32], n: usize, t: f32, hint: usize) -> usize {
    if t >= prefix[hint] {
        if t < prefix[hint + 1] {
            return hint;
        }
        let mut i = hint + 1;
        let limit = (hint + 4).min(n - 1);
        while i < limit && prefix[i + 1] <= t {
            i += 1;
        }
        if i == n - 1 || t < prefix[i + 1] {
            return i;
        }
    } else {
        let mut i = hint;
        let limit = hint.saturating_sub(4);
        while i > limit && prefix[i] > t {
            i -= 1;
        }
        if i == 0 || prefix[i] <= t {
            return i;
        }
    }
    prefix
        .partition_point(|&p| p <= t)
        .saturating_sub(1)
        .min(n - 1)
}

#[inline]
fn pick_hardness_smooth_with_idx(
    layers: &[(Block, f32)],
    prefix: &[f32],
    mean: f32,
    coord: f32,
    half_w: f32,
) -> (f32, usize) {
    let n = layers.len();
    let period = prefix[n];
    let inv_period = if n == 57 {
        INV_COVER_PERIOD
    } else {
        INV_CORE_PERIOD
    };
    let t = fast_rem_euclid(coord, period, inv_period);
    let i = prefix
        .partition_point(|&p| p <= t)
        .saturating_sub(1)
        .min(n - 1);
    (eval_hardness_at_index(layers, prefix, mean, t, i, half_w), i)
}

#[inline]
fn pick_hardness_smooth_hint(
    layers: &[(Block, f32)],
    prefix: &[f32],
    mean: f32,
    coord: f32,
    half_w: f32,
    hint: usize,
) -> f32 {
    let n = layers.len();
    let period = prefix[n];
    let inv_period = if n == 57 {
        INV_COVER_PERIOD
    } else {
        INV_CORE_PERIOD
    };
    let t = fast_rem_euclid(coord, period, inv_period);
    let i = find_layer_with_hint(prefix, n, t, hint);
    eval_hardness_at_index(layers, prefix, mean, t, i, half_w)
}

#[inline]
fn cached_column(
    surface_seed: u64,
    x: i32,
    z: i32,
    field_height: f32,
    sedimentary_flatness: f32,
) -> (u64, Column) {
    let p = &STRATA;
    let seed = mix64(surface_seed ^ p.salt.wrapping_mul(0x2545_f491_4f6c_dd1d));
    let sed_q = (sedimentary_flatness.clamp(0.0, 1.0) * 255.0).round() as u8;
    let key = (seed, x, z, field_height.to_bits(), sed_q);
    let slot = ((x & 7) | ((z & 7) << 3)) as usize;
    let col = CACHE.with(|cell| {
        let mut slots = cell.borrow_mut();
        if let Some((k, col)) = slots[slot]
            && k == key
        {
            return col;
        }
        let col = column(p, seed, x, z, field_height, f32::from(sed_q) / 255.0);
        slots[slot] = Some((key, col));
        col
    });
    (seed, col)
}

/// The strata block at (`x`, `y`, `z`) for the surface seed `surface_seed` (the
/// [`crate::surface_rules::SurfaceRules`] seed) and the field's surface estimate
/// `field_height` at the column.
///
/// Keeps a per-thread cache of the last column, keyed by seed, column and estimate.
#[must_use]
pub fn strata_block(surface_seed: u64, x: i32, y: i32, z: i32, field_height: f32) -> Block {
    strata_block_with_province(surface_seed, x, y, z, field_height, 0.0)
}

struct LastStrataSlot {
    valid: bool,
    surface_seed: u64,
    x: i32,
    z: i32,
    fh_bits: u32,
    sed_bits: u32,
    cursor: StrataColumnCursor,
}

impl LastStrataSlot {
    const EMPTY: Self = Self {
        valid: false,
        surface_seed: 0,
        x: 0,
        z: 0,
        fh_bits: 0,
        sed_bits: 0,
        cursor: StrataColumnCursor::EMPTY,
    };
}

thread_local! {
    static LAST_STRATA: RefCell<LastStrataSlot> = const { RefCell::new(LastStrataSlot::EMPTY) };
}

/// Province-aware strata block at (`x`, `y`, `z`): `sedimentary_flatness` in `[0, 1]`
/// smoothly interpolates from alpine nappe folding (`0.0`) to near-horizontal sedimentary
/// plateau bedding (`1.0`, dip `< 1.5°`, deepened crystalline core).
#[must_use]
pub fn strata_block_with_province(
    surface_seed: u64,
    x: i32,
    y: i32,
    z: i32,
    field_height: f32,
    sedimentary_flatness: f32,
) -> Block {
    let fh_bits = field_height.to_bits();
    let sed_bits = sedimentary_flatness.to_bits();
    LAST_STRATA.with(|cell| {
        let mut slot = cell.borrow_mut();
        if !slot.valid
            || slot.x != x
            || slot.z != z
            || slot.surface_seed != surface_seed
            || slot.fh_bits != fh_bits
            || slot.sed_bits != sed_bits
        {
            slot.cursor =
                StrataColumnCursor::new(surface_seed, x, z, field_height, sedimentary_flatness);
            slot.surface_seed = surface_seed;
            slot.x = x;
            slot.z = z;
            slot.fh_bits = fh_bits;
            slot.sed_bits = sed_bits;
            slot.valid = true;
        }
        slot.cursor.block_at(y)
    })
}

/// Smooth, zero-mean stratified ledge & bedding-plane relief signal at `(x, y, z)`,
/// coupled directly to [`strata_block`] via the same regional dip/fold [`Column`],
/// `COVER`/`CORE` rock-layer hardness table, and 3D bedding jitter.
///
/// Positive values correspond to resistant caprock ledges (`Deepslate`, `Stone`, `Granite`);
/// negative values correspond to recessed soft-bed notches (`Tuff`, `DripstoneBlock`,
/// `Andesite`). Uses a 3-tap vertical filter (`±1.5b`) so the vertical derivative stays
/// bounded and cliff profiles form natural stepped benches without inverting.
#[must_use]
pub fn strata_ledge_signal(surface_seed: u64, x: i32, y: f32, z: i32, field_height: f32) -> f32 {
    strata_ledge_signal_antialiased_with_province(surface_seed, x, y, z, field_height, 1.0, 0.0)
}

/// Slope-aware anti-aliased version of [`strata_ledge_signal`].
///
/// On steep faces (`slope > 1.2`), a vertical height step of `slope` blocks per horizontal
/// block aliases fine vertical bedding ripples (`4.5b / 2.25b`) into the 2–4 block Nyquist
/// band. Scaling the 3-tap vertical filter width with `slope` and smoothly rolling off
/// sub-Nyquist bedding harmonics preserves crisp aligned ledges on moderate-to-steep cliffs
/// while eliminating salt-and-pepper aliasing on near-vertical alpine walls.
#[must_use]
pub fn strata_ledge_signal_antialiased(
    surface_seed: u64,
    x: i32,
    y: f32,
    z: i32,
    field_height: f32,
    slope: f32,
) -> f32 {
    strata_ledge_signal_antialiased_with_province(surface_seed, x, y, z, field_height, slope, 0.0)
}

/// Province-aware, slope-anti-aliased stratified cliff ledge signal.
#[must_use]
pub fn strata_ledge_signal_antialiased_with_province(
    surface_seed: u64,
    x: i32,
    y: f32,
    z: i32,
    field_height: f32,
    slope: f32,
    sedimentary_flatness: f32,
) -> f32 {
    let (seed, col) = cached_column(surface_seed, x, z, field_height, sedimentary_flatness);
    let (xf, yf, zf) = (f64::from(x), f64::from(y), f64::from(z));
    let jitter = noise3(seed ^ 0x61, xf / 7.0, yf / 3.0, zf / 7.0);

    let steep_excess = (slope - 1.2).max(0.0);
    let v_step = 1.5 + (0.65 * steep_excess).min(4.0);
    let smooth_w_cover = (0.75 + 0.35 * steep_excess).min(2.4);
    let smooth_w_core = (0.85 + 0.40 * steep_excess).min(2.6);
    let fine_aa = 1.0 - smooth(((slope - 0.70) / 0.95).clamp(0.0, 1.0));
    let harm2_aa = 1.0 - smooth(((slope - 0.45) / 0.70).clamp(0.0, 1.0));
    let jitter_damp = 1.0 - 0.55 * smooth(((slope - 1.2) / 1.8).clamp(0.0, 1.0));

    // Smooth blend between crystalline core (below core_top) and sedimentary cover (above)
    // over ±12 blocks so there is no step discontinuity on high alpine faces.
    let cover_t = smooth((((y + 3.0 * jitter) - (col.core_top - 12.0)) / 24.0).clamp(0.0, 1.0));

    let cover_val = if cover_t > 0.0 {
        let inv_t = 1.0 / col.thickness;
        let bed_base = (y + col.bed_offset + 0.8 * jitter_damp * jitter) * inv_t;
        let step_b = v_step * inv_t;
        let (h_0, i_0) = pick_hardness_smooth_with_idx(
            COVER,
            &COVER_PREFIX,
            COVER_MEAN_HARDNESS,
            bed_base,
            smooth_w_cover,
        );
        let h_m = pick_hardness_smooth_hint(
            COVER,
            &COVER_PREFIX,
            COVER_MEAN_HARDNESS,
            bed_base - step_b,
            smooth_w_cover,
            i_0,
        );
        let h_p = pick_hardness_smooth_hint(
            COVER,
            &COVER_PREFIX,
            COVER_MEAN_HARDNESS,
            bed_base + step_b,
            smooth_w_cover,
            i_0,
        );
        let macro_ledge = 0.25 * h_m + 0.50 * h_0 + 0.25 * h_p;

        // Fine-scale internal bedding-plane ripple (~4.5b wavelength, slightly asymmetric
        // bench/riser profile) with slope-coupled Nyquist rolloff.
        let fine_bedding = if fine_aa > 0.0 {
            let phi =
                ((f64::from(bed_base) / 4.5).rem_euclid(1.0) * std::f64::consts::TAU) as f32;
            0.16 * fine_aa
                * col.thickness.min(1.0)
                * (det_sin(phi) + 0.28 * harm2_aa * det_sin(2.0 * phi))
        } else {
            0.0
        };
        macro_ledge + fine_bedding
    } else {
        0.0
    };

    let core_val = if cover_t < 1.0 {
        let (s, c) = (FOLIATION_SIN, FOLIATION_COS);
        let wobble = 5.0 * noise3(seed ^ 0x62, xf / 23.0, yf / 23.0, zf / 23.0);
        let fol_base = y * c + col.across * s + wobble;
        let step_f = v_step * c;
        let (h_0, i_0) = pick_hardness_smooth_with_idx(
            CORE,
            &CORE_PREFIX,
            CORE_MEAN_HARDNESS,
            fol_base,
            smooth_w_core,
        );
        let h_m = pick_hardness_smooth_hint(
            CORE,
            &CORE_PREFIX,
            CORE_MEAN_HARDNESS,
            fol_base - step_f,
            smooth_w_core,
            i_0,
        );
        let h_p = pick_hardness_smooth_hint(
            CORE,
            &CORE_PREFIX,
            CORE_MEAN_HARDNESS,
            fol_base + step_f,
            smooth_w_core,
            i_0,
        );
        let macro_rib = 0.25 * h_m + 0.50 * h_0 + 0.25 * h_p;
        let fine_fol = if fine_aa > 0.0 {
            let phi =
                ((f64::from(fol_base) / 6.0).rem_euclid(1.0) * std::f64::consts::TAU) as f32;
            0.12 * fine_aa * (det_sin(phi) + 0.22 * harm2_aa * det_sin(2.0 * phi))
        } else {
            0.0
        };
        macro_rib + fine_fol
    } else {
        0.0
    };

    core_val * (1.0 - cover_t) + cover_val * cover_t
}

/// Immutable per-column geometry of a [`StrataColumnCursor`].
#[derive(Clone, Copy)]
struct CursorGeo {
    seed_j: u64,
    seed_w: u64,
    col: Column,
    across_sin: f32,
    xz7: [u64; 4],
    u7: f32,
    w7: f32,
    xz23: [u64; 4],
    u23: f32,
    w23: f32,
}

/// Mutable Y-sweep state of a [`StrataColumnCursor`].
#[derive(Clone, Copy)]
struct CursorState {
    yi7_cached: i64,
    p7_lo: (f32, f32),
    p7_hi: (f32, f32),
    yi23_cached: i64,
    p23_lo: (f32, f32),
    p23_hi: (f32, f32),
    cover_idx: usize,
    core_idx: usize,
}

impl CursorState {
    const EMPTY: Self = Self {
        yi7_cached: i64::MIN,
        p7_lo: (0.0, 0.0),
        p7_hi: (0.0, 0.0),
        yi23_cached: i64::MIN,
        p23_lo: (0.0, 0.0),
        p23_hi: (0.0, 0.0),
        cover_idx: 0,
        core_idx: 0,
    };
}

/// Where a cursor gets the X-interpolated corner pair `(c00 + u*(c10-c00), c01 + u*(c11-c01))`
/// of the jitter (`/7, /3, /7`) and wobble (`/23`) value-noise lattices at lattice row `yi`.
trait CornerSource {
    fn jitter_pair(&mut self, geo: &CursorGeo, yi: i64) -> (f32, f32);
    fn wobble_pair(&mut self, geo: &CursorGeo, yi: i64) -> (f32, f32);
}

/// Hash the four corners per row directly (the scalar path).
struct ScalarCorners;

impl CornerSource for ScalarCorners {
    #[inline(always)]
    fn jitter_pair(&mut self, geo: &CursorGeo, yi: i64) -> (f32, f32) {
        x_pair(geo.seed_j, &geo.xz7, yi, geo.u7)
    }

    #[inline(always)]
    fn wobble_pair(&mut self, geo: &CursorGeo, yi: i64) -> (f32, f32) {
        x_pair(geo.seed_w, &geo.xz23, yi, geo.u23)
    }
}

#[inline(always)]
fn precompute_xz(xi: i64, zi: i64) -> [u64; 4] {
    let x0m = (xi as u64).wrapping_mul(SHASH_KX);
    let x1m = (xi.wrapping_add(1) as u64).wrapping_mul(SHASH_KX);
    let z0m = (zi as u64).wrapping_mul(SHASH_KZ);
    let z1m = (zi.wrapping_add(1) as u64).wrapping_mul(SHASH_KZ);
    [x0m ^ z0m, x1m ^ z0m, x0m ^ z1m, x1m ^ z1m]
}

/// One value-noise lattice corner: `unit_signed(shash(seed, xi, yi, zi))` from the
/// pre-multiplied `xm ^ zm` term and `ym = yi * SHASH_KY`.
#[inline(always)]
fn corner(seed: u64, xzm: u64, ym: u64) -> f32 {
    unit_signed(mix64(seed ^ mix64(xzm ^ ym)))
}

#[inline(always)]
fn lerp_pair(c00: f32, c10: f32, c01: f32, c11: f32, u: f32) -> (f32, f32) {
    (c00 + u * (c10 - c00), c01 + u * (c11 - c01))
}

#[inline(always)]
fn x_pair(seed: u64, xz: &[u64; 4], yi: i64, u: f32) -> (f32, f32) {
    let ym = (yi as u64).wrapping_mul(SHASH_KY);
    lerp_pair(
        corner(seed, xz[0], ym),
        corner(seed, xz[1], ym),
        corner(seed, xz[2], ym),
        corner(seed, xz[3], ym),
        u,
    )
}

#[inline(always)]
fn eval_plane_int(
    pair: &mut impl FnMut(i64) -> (f32, f32),
    w: f32,
    yi: i64,
    v: f32,
    yi_cached: &mut i64,
    p_lo: &mut (f32, f32),
    p_hi: &mut (f32, f32),
) -> f32 {
    if yi != *yi_cached {
        if yi == yi_cached.wrapping_add(1) {
            *p_lo = *p_hi;
            *p_hi = pair(yi.wrapping_add(1));
        } else if yi == yi_cached.wrapping_sub(1) {
            *p_hi = *p_lo;
            *p_lo = pair(yi);
        } else {
            *p_lo = pair(yi);
            *p_hi = pair(yi.wrapping_add(1));
        }
        *yi_cached = yi;
    }
    let a = p_lo.0 + v * (p_hi.0 - p_lo.0);
    let b = p_lo.1 + v * (p_hi.1 - p_lo.1);
    a + w * (b - a)
}

/// The strata block at world `y` of the column `geo`, with corner pairs from `src`.
#[inline(always)]
fn eval_block<S: CornerSource>(
    geo: &CursorGeo,
    st: &mut CursorState,
    src: &mut S,
    y: i32,
) -> Block {
    let yf = y as f32;
    let yi7 = i64::from(y.div_euclid(3));
    let v7 = SMOOTH_DIV3[y.rem_euclid(3) as usize];
    let jitter = eval_plane_int(
        &mut |yi| src.jitter_pair(geo, yi),
        geo.w7,
        yi7,
        v7,
        &mut st.yi7_cached,
        &mut st.p7_lo,
        &mut st.p7_hi,
    );
    if yf + 3.0 * jitter < geo.col.core_top {
        let yi23 = i64::from(y.div_euclid(23));
        let v23 = SMOOTH_DIV23[y.rem_euclid(23) as usize];
        let wobble = 5.0
            * eval_plane_int(
                &mut |yi| src.wobble_pair(geo, yi),
                geo.w23,
                yi23,
                v23,
                &mut st.yi23_cached,
                &mut st.p23_lo,
                &mut st.p23_hi,
            );
        let coord = yf * FOLIATION_COS + geo.across_sin + wobble;
        let t = fast_rem_euclid(coord, CORE_PERIOD, INV_CORE_PERIOD);
        let i = find_layer_with_hint(&CORE_PREFIX, CORE.len(), t, st.core_idx);
        st.core_idx = i;
        CORE[i].0
    } else {
        let bed = (yf + geo.col.bed_offset + 0.8 * jitter) / geo.col.thickness;
        let t = fast_rem_euclid(bed, COVER_PERIOD, INV_COVER_PERIOD);
        let i = find_layer_with_hint(&COVER_PREFIX, COVER.len(), t, st.cover_idx);
        st.cover_idx = i;
        COVER[i].0
    }
}

/// Bit-exact O(1) per-Y column cursor for [`strata_block_with_province`].
///
/// Precomputes the column's regional [`Column`], pre-multiplied XZ hash terms & smoothstep
/// weights for both 3D noise scales (`/7` and `/23`), caches the active Y-slice
/// X-interpolated pairs (shifting `lo <- hi` or `hi <- lo` on vertical steps), uses pure
/// integer Euclidean division + LUTs for `y/3` and `y/23`, replaces `fmodf` with exact `f64`
/// quotient reduction, and maintains incremental `COVER`/`CORE` layer index cursors.
pub struct StrataColumnCursor {
    geo: CursorGeo,
    st: CursorState,
}

impl StrataColumnCursor {
    const EMPTY: Self = Self {
        geo: CursorGeo {
            seed_j: 0,
            seed_w: 0,
            col: Column {
                bed_offset: 0.0,
                thickness: 1.0,
                core_top: 0.0,
                across: 0.0,
            },
            across_sin: 0.0,
            xz7: [0; 4],
            u7: 0.0,
            w7: 0.0,
            xz23: [0; 4],
            u23: 0.0,
            w23: 0.0,
        },
        st: CursorState::EMPTY,
    };

    /// Construct a vertical strata cursor at column `(x, z)` for `surface_seed`, `field_height`,
    /// and `sedimentary_flatness` (`0.0` = alpine, `1.0` = flat sedimentary plateau).
    #[must_use]
    pub fn new(
        surface_seed: u64,
        x: i32,
        z: i32,
        field_height: f32,
        sedimentary_flatness: f32,
    ) -> Self {
        let (seed, col) = cached_column(surface_seed, x, z, field_height, sedimentary_flatness);
        let xi7 = i64::from(x.div_euclid(7));
        let zi7 = i64::from(z.div_euclid(7));
        let xi23 = i64::from(x.div_euclid(23));
        let zi23 = i64::from(z.div_euclid(23));
        Self {
            geo: CursorGeo {
                seed_j: seed ^ 0x61,
                seed_w: seed ^ 0x62,
                across_sin: col.across * FOLIATION_SIN,
                col,
                xz7: precompute_xz(xi7, zi7),
                u7: SMOOTH_DIV7[x.rem_euclid(7) as usize],
                w7: SMOOTH_DIV7[z.rem_euclid(7) as usize],
                xz23: precompute_xz(xi23, zi23),
                u23: SMOOTH_DIV23[x.rem_euclid(23) as usize],
                w23: SMOOTH_DIV23[z.rem_euclid(23) as usize],
            },
            st: CursorState::EMPTY,
        }
    }

    /// Bit-exact equivalent of [`strata_block_with_province`] at world `y`.
    #[must_use]
    #[inline]
    pub fn block_at(&mut self, y: i32) -> Block {
        eval_block(&self.geo, &mut self.st, &mut ScalarCorners, y)
    }

    /// Fill `out[k]` with the strata block at `y_top - k as i32` (descending column sweep,
    /// matching Pumpkin's `build_surface`).
    #[inline]
    pub fn fill_descending(&mut self, y_top: i32, out: &mut [Block]) {
        for (k, dst) in out.iter_mut().enumerate() {
            *dst = self.block_at(y_top - k as i32);
        }
    }

    /// Fill `out[k]` with the strata block at `y_bottom + k as i32` (ascending column sweep).
    #[inline]
    pub fn fill_ascending(&mut self, y_bottom: i32, out: &mut [Block]) {
        for (k, dst) in out.iter_mut().enumerate() {
            *dst = self.block_at(y_bottom + k as i32);
        }
    }
}

/// Side of the horizontal footprint covered by a [`StrataChunkLattice`] (one chunk).
pub const LATTICE_SIDE: i32 = 16;
/// Jitter-lattice corners per axis over a 16-block footprint: `floor(15 / 7) + 1 + 1` cells.
const J_N: usize = 5;
/// Wobble-lattice corners per axis over a 16-block footprint: `floor(15 / 23) + 1 + 1` cells.
const W_N: usize = 3;

/// Chunk-shared strata noise lattice: the jitter (`x/7, y/3, z/7`) and wobble (`/23`)
/// value-noise corner values for one 16×16 footprint, hashed once per lattice row `yi` (lazily,
/// on first use) instead of four times per row in every column.
///
/// Columns of the footprint bind a [`StrataLatticeCursor`] via [`Self::cursor`] and evaluate
/// through [`Self::block_at`] / [`Self::fill_descending`]; the result is bit-identical to
/// [`StrataColumnCursor::block_at`] (and thus to [`strata_block_with_province`]).
pub struct StrataChunkLattice {
    surface_seed: u64,
    seed_j: u64,
    seed_w: u64,
    x0: i32,
    z0: i32,
    xi7_min: i64,
    zi7_min: i64,
    xi23_min: i64,
    zi23_min: i64,
    /// `xm7[ix] ^ zm7[iz]` premultiplied corner terms, row-major `iz * J_N + ix`.
    xz7: [u64; J_N * J_N],
    xz23: [u64; W_N * W_N],
    j_yi_min: i64,
    j_rows: Vec<[f32; J_N * J_N]>,
    j_ok: Vec<bool>,
    w_yi_min: i64,
    w_rows: Vec<[f32; W_N * W_N]>,
    w_ok: Vec<bool>,
    j_scratch: [f32; J_N * J_N],
    w_scratch: [f32; W_N * W_N],
}

/// A column cursor bound to a [`StrataChunkLattice`] (offsets of its corner cells).
pub struct StrataLatticeCursor {
    geo: CursorGeo,
    st: CursorState,
    j00: usize,
    w00: usize,
}

struct LatticeCorners<'a> {
    lat: &'a mut StrataChunkLattice,
    j00: usize,
    w00: usize,
}

impl CornerSource for LatticeCorners<'_> {
    #[inline(always)]
    fn jitter_pair(&mut self, geo: &CursorGeo, yi: i64) -> (f32, f32) {
        let r = self.lat.jitter_row(yi);
        let j = self.j00;
        lerp_pair(r[j], r[j + 1], r[j + J_N], r[j + J_N + 1], geo.u7)
    }

    #[inline(always)]
    fn wobble_pair(&mut self, geo: &CursorGeo, yi: i64) -> (f32, f32) {
        let r = self.lat.wobble_row(yi);
        let w = self.w00;
        lerp_pair(r[w], r[w + 1], r[w + W_N], r[w + W_N + 1], geo.u23)
    }
}

impl StrataChunkLattice {
    /// The lattice of the 16×16 footprint with minimum corner (`x0`, `z0`) for `surface_seed`
    /// (the [`crate::surface_rules::SurfaceRules`] seed), with rows pre-sized for world
    /// `y_lo..=y_hi` (rows outside that range are still exact, just not memoised).
    #[must_use]
    pub fn new(surface_seed: u64, x0: i32, z0: i32, y_lo: i32, y_hi: i32) -> Self {
        let seed = mix64(surface_seed ^ STRATA.salt.wrapping_mul(0x2545_f491_4f6c_dd1d));
        let x1 = i64::from(x0) + i64::from(LATTICE_SIDE - 1);
        let z1 = i64::from(z0) + i64::from(LATTICE_SIDE - 1);
        let xi7_min = i64::from(x0).div_euclid(7);
        let zi7_min = i64::from(z0).div_euclid(7);
        let xi23_min = i64::from(x0).div_euclid(23);
        let zi23_min = i64::from(z0).div_euclid(23);
        debug_assert!(x1.div_euclid(7) + 1 - xi7_min < J_N as i64);
        debug_assert!(z1.div_euclid(23) + 1 - zi23_min < W_N as i64);
        let mut xz7 = [0u64; J_N * J_N];
        for iz in 0..J_N {
            let zm = (zi7_min.wrapping_add(iz as i64) as u64).wrapping_mul(SHASH_KZ);
            for ix in 0..J_N {
                let xm = (xi7_min.wrapping_add(ix as i64) as u64).wrapping_mul(SHASH_KX);
                xz7[iz * J_N + ix] = xm ^ zm;
            }
        }
        let mut xz23 = [0u64; W_N * W_N];
        for iz in 0..W_N {
            let zm = (zi23_min.wrapping_add(iz as i64) as u64).wrapping_mul(SHASH_KZ);
            for ix in 0..W_N {
                let xm = (xi23_min.wrapping_add(ix as i64) as u64).wrapping_mul(SHASH_KX);
                xz23[iz * W_N + ix] = xm ^ zm;
            }
        }
        let (y_lo, y_hi) = (y_lo.min(y_hi), y_lo.max(y_hi));
        let j_yi_min = i64::from(y_lo.div_euclid(3));
        let j_len = (i64::from(y_hi.div_euclid(3)) + 2 - j_yi_min) as usize;
        let w_yi_min = i64::from(y_lo.div_euclid(23));
        let w_len = (i64::from(y_hi.div_euclid(23)) + 2 - w_yi_min) as usize;
        Self {
            surface_seed,
            seed_j: seed ^ 0x61,
            seed_w: seed ^ 0x62,
            x0,
            z0,
            xi7_min,
            zi7_min,
            xi23_min,
            zi23_min,
            xz7,
            xz23,
            j_yi_min,
            j_rows: vec![[0.0; J_N * J_N]; j_len],
            j_ok: vec![false; j_len],
            w_yi_min,
            w_rows: vec![[0.0; W_N * W_N]; w_len],
            w_ok: vec![false; w_len],
            j_scratch: [0.0; J_N * J_N],
            w_scratch: [0.0; W_N * W_N],
        }
    }

    /// The surface seed this lattice was built for.
    #[must_use]
    #[inline]
    pub fn surface_seed(&self) -> u64 {
        self.surface_seed
    }

    /// Whether column (`x`, `z`) lies in this lattice's footprint.
    #[must_use]
    #[inline]
    pub fn contains(&self, x: i32, z: i32) -> bool {
        let dx = i64::from(x) - i64::from(self.x0);
        let dz = i64::from(z) - i64::from(self.z0);
        (0..i64::from(LATTICE_SIDE)).contains(&dx) && (0..i64::from(LATTICE_SIDE)).contains(&dz)
    }

    #[inline(always)]
    fn fill_row<const M: usize>(seed: u64, xz: &[u64; M], yi: i64, row: &mut [f32; M]) {
        let ym = (yi as u64).wrapping_mul(SHASH_KY);
        for (dst, &xzm) in row.iter_mut().zip(xz) {
            *dst = corner(seed, xzm, ym);
        }
    }

    #[inline]
    fn jitter_row(&mut self, yi: i64) -> &[f32; J_N * J_N] {
        let k = yi.wrapping_sub(self.j_yi_min);
        if let Ok(k) = usize::try_from(k)
            && k < self.j_rows.len()
        {
            if !self.j_ok[k] {
                Self::fill_row(self.seed_j, &self.xz7, yi, &mut self.j_rows[k]);
                self.j_ok[k] = true;
            }
            return &self.j_rows[k];
        }
        Self::fill_row(self.seed_j, &self.xz7, yi, &mut self.j_scratch);
        &self.j_scratch
    }

    #[inline]
    fn wobble_row(&mut self, yi: i64) -> &[f32; W_N * W_N] {
        let k = yi.wrapping_sub(self.w_yi_min);
        if let Ok(k) = usize::try_from(k)
            && k < self.w_rows.len()
        {
            if !self.w_ok[k] {
                Self::fill_row(self.seed_w, &self.xz23, yi, &mut self.w_rows[k]);
                self.w_ok[k] = true;
            }
            return &self.w_rows[k];
        }
        Self::fill_row(self.seed_w, &self.xz23, yi, &mut self.w_scratch);
        &self.w_scratch
    }

    /// Bind column (`x`, `z`) of the footprint (`field_height` and `sedimentary_flatness` as
    /// for [`StrataColumnCursor::new`]).
    ///
    /// # Panics
    ///
    /// If (`x`, `z`) is outside the footprint ([`Self::contains`]).
    #[must_use]
    pub fn cursor(
        &self,
        x: i32,
        z: i32,
        field_height: f32,
        sedimentary_flatness: f32,
    ) -> StrataLatticeCursor {
        assert!(
            self.contains(x, z),
            "column ({x}, {z}) outside the strata lattice footprint"
        );
        let c =
            StrataColumnCursor::new(self.surface_seed, x, z, field_height, sedimentary_flatness);
        let ix7 = (i64::from(x.div_euclid(7)) - self.xi7_min) as usize;
        let iz7 = (i64::from(z.div_euclid(7)) - self.zi7_min) as usize;
        let ix23 = (i64::from(x.div_euclid(23)) - self.xi23_min) as usize;
        let iz23 = (i64::from(z.div_euclid(23)) - self.zi23_min) as usize;
        StrataLatticeCursor {
            geo: c.geo,
            st: c.st,
            j00: iz7 * J_N + ix7,
            w00: iz23 * W_N + ix23,
        }
    }

    /// The strata block at world `y` of the bound column `cur`; bit-identical to
    /// [`StrataColumnCursor::block_at`].
    #[must_use]
    #[inline]
    pub fn block_at(&mut self, cur: &mut StrataLatticeCursor, y: i32) -> Block {
        let mut src = LatticeCorners {
            lat: self,
            j00: cur.j00,
            w00: cur.w00,
        };
        eval_block(&cur.geo, &mut cur.st, &mut src, y)
    }

    /// Fill `out[k]` with the strata block of column (`x`, `z`) at `y_top - k as i32`.
    ///
    /// # Panics
    ///
    /// If (`x`, `z`) is outside the footprint ([`Self::contains`]).
    pub fn fill_descending(
        &mut self,
        x: i32,
        z: i32,
        field_height: f32,
        sedimentary_flatness: f32,
        y_top: i32,
        out: &mut [Block],
    ) {
        let mut cur = self.cursor(x, z, field_height, sedimentary_flatness);
        for (k, dst) in out.iter_mut().enumerate() {
            *dst = self.block_at(&mut cur, y_top - k as i32);
        }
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
            let (x, z) = (i as f64 * 0.137, i as f64 * 0.071);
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

    #[test]
    fn sedimentary_plateau_strata_dip_under_1_5_deg() {
        let p = &STRATA;
        let seed = mix64(42069u64 ^ p.salt.wrapping_mul(0x2545_f491_4f6c_dd1d));
        let surface = 600.0f32;
        let step = 16i32;
        let mut dip_sed_sum = 0.0f64;
        let mut dip_alp_sum = 0.0f64;
        let mut n = 0usize;
        for iz in -10..=10 {
            for ix in -10..=10 {
                let x = ix * 200;
                let z = iz * 200;
                let c0 = column(p, seed, x, z, surface, 1.0);
                let cx = column(p, seed, x + step, z, surface, 1.0);
                let cz = column(p, seed, x, z + step, surface, 1.0);
                assert!(
                    c0.core_top < surface - 350.0,
                    "sedimentary plateau core_top too shallow at ({x},{z}): {} (surface={surface})",
                    c0.core_top
                );
                let gx = f64::from(cx.bed_offset - c0.bed_offset) / f64::from(step);
                let gz = f64::from(cz.bed_offset - c0.bed_offset) / f64::from(step);
                dip_sed_sum += gx.hypot(gz).atan().to_degrees();

                let a0 = column(p, seed, x, z, surface, 0.0);
                let ax = column(p, seed, x + step, z, surface, 0.0);
                let az = column(p, seed, x, z + step, surface, 0.0);
                let agx = f64::from(ax.bed_offset - a0.bed_offset) / f64::from(step);
                let agz = f64::from(az.bed_offset - a0.bed_offset) / f64::from(step);
                dip_alp_sum += agx.hypot(agz).atan().to_degrees();
                n += 1;
            }
        }
        let mean_dip_sed = dip_sed_sum / n as f64;
        let mean_dip_alp = dip_alp_sum / n as f64;
        assert!(
            mean_dip_sed < 1.5,
            "expected sedimentary plateau mean dip < 1.5 deg, got {mean_dip_sed:.3} deg"
        );
        assert!(
            mean_dip_alp > mean_dip_sed * 4.0,
            "expected alpine dip >> sedimentary dip: alp={mean_dip_alp:.2} deg, sed={mean_dip_sed:.3} deg"
        );
    }

    #[test]
    fn strata_column_cursor_matches_scalar_bit_exact() {
        let seed = 0xDEAD_BEEF_CAFE_BABEu64;
        for &(x, z, surface, sed) in &[
            (123, -456, 380.0f32, 0.0f32),
            (-3328, 7776, 260.0, 0.85),
            (3008, -3008, 1120.0, 0.05),
            (0, 0, 95.0, 0.5),
            (30_000_000, -29_999_900, 950.0, 0.0),
        ] {
            let mut cur_up = StrataColumnCursor::new(seed, x, z, surface, sed);
            for y in -64..=420 {
                let got = cur_up.block_at(y);
                let want = strata_block_with_province(seed, x, y, z, surface, sed);
                assert_eq!(got, want, "ascending mismatch at ({x},{y},{z})");
            }
            let mut cur_dn = StrataColumnCursor::new(seed, x, z, surface, sed);
            for y in (-64..=420).rev() {
                let got = cur_dn.block_at(y);
                let want = strata_block_with_province(seed, x, y, z, surface, sed);
                assert_eq!(got, want, "descending mismatch at ({x},{y},{z})");
            }
        }
    }

    #[test]
    fn chunk_lattice_fill_matches_block_at_bit_exact() {
        let seed = 0xDEAD_BEEF_CAFE_BABEu64;
        // Chunk origins: aligned, unaligned (lattice cells straddling the footprint), negative,
        // and near the world border.
        for &(x0, z0, base, sed) in &[
            (0, 0, 95.0f32, 0.5f32),
            (-16, 32, 380.0, 0.0),
            (-3328, 7776, 260.0, 0.85),
            (3005, -3011, 1120.0, 0.05),
            (29_999_984, -30_000_000, 950.0, 0.0),
        ] {
            let (y_lo, y_hi) = (-64, 1400);
            // Pre-size only part of the range so the out-of-range scratch rows are exercised too.
            let mut lat = StrataChunkLattice::new(seed, x0, z0, 0, 900);
            let n = (y_hi - y_lo + 1) as usize;
            let mut got = vec![Block::Air; n];
            let mut want = vec![Block::Air; n];
            for lz in 0..LATTICE_SIDE {
                for lx in 0..LATTICE_SIDE {
                    let (x, z) = (x0 + lx, z0 + lz);
                    assert!(lat.contains(x, z));
                    let fh = base + (lx * 7 - lz * 5) as f32 * 3.25;
                    let s = (sed + lx as f32 * 0.01).min(1.0);
                    lat.fill_descending(x, z, fh, s, y_hi, &mut got);
                    StrataColumnCursor::new(seed, x, z, fh, s).fill_descending(y_hi, &mut want);
                    for (k, (g, w)) in got.iter().zip(&want).enumerate() {
                        let y = y_hi - k as i32;
                        assert_eq!(g, w, "lattice/cursor mismatch at ({x},{y},{z})");
                        if (y & 15) == 0 {
                            let scalar = strata_block_with_province(seed, x, y, z, fh, s);
                            assert_eq!(*g, scalar, "lattice/scalar mismatch at ({x},{y},{z})");
                        }
                    }
                    // Random-access (ascending, jumping) sweep through the same lattice.
                    let mut cur = lat.cursor(x, z, fh, s);
                    for y in (y_lo..=y_hi).step_by(5).chain([7, 6, 5, -64, 1400, 1399]) {
                        let b = lat.block_at(&mut cur, y);
                        assert_eq!(
                            b,
                            want[(y_hi - y) as usize],
                            "jump mismatch at ({x},{y},{z})"
                        );
                    }
                }
            }
            assert!(!lat.contains(x0 - 1, z0));
            assert!(!lat.contains(x0, z0 + LATTICE_SIDE));
        }
    }

    #[test]
    fn strata_retains_1b_precision_at_30m() {
        let sseed = crate::surface_rules::surface_seed(42069);
        // At ±30_000_000, f32 previously collapsed x/7 to 2 unique phases and lx to even blocks.
        for &(x0, z0) in &[(30_000_000, -29_999_900), (-30_000_000, 29_999_900)] {
            let mut distinct = std::collections::HashSet::new();
            for dx in 0..16 {
                let sig = strata_ledge_signal_antialiased_with_province(
                    sseed,
                    x0 + dx,
                    950.0,
                    z0,
                    950.0,
                    1.4,
                    0.0,
                );
                assert!(sig.is_finite());
                distinct.insert(sig.to_bits());
            }
            assert_eq!(
                distinct.len(),
                16,
                "expected 16/16 distinct 1-block steps at ({x0}, {z0}), got {}/16",
                distinct.len()
            );
        }
    }
}
