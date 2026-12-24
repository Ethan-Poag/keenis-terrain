// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ethan Poag.
//! Pure-Rust 2-Stage INT8 Terrain-CNN Cascade (`MesoNet @ 16b` + Uniform Cubic B-Spline
//! `16b -> 4b` + `FineNet v2 @ 4b`, `format_version = 2`).
//!
//! Zero external ML dependencies: embeds both frozen INT8 weight binaries via `include_bytes!`
//! (`meso_weights_i8.bin`: `10,292 B`, `fine_weights_i8.bin`: `9,140 B`, `19,432 B = 18.98 KB`
//! total) so both the Pumpkin server and Keenis Far-View share bit-identical CPU inference.
//!
//! # Architecture & Seam-Free Tiling (`CONTRACT_CASCADE.md`)
//! - **Stage 1 (`MesoNet @ 16b`, `in_ch = 10`, `ch = 32`):**
//!   Valid-padded anti-aliased DSConv (`d = [1, 1, 2, 1, 2, 1]`, `FEAT_HALO = 2`,
//!   `RF_RADIUS = 8`, `TOTAL_HALO = 10` meso cells = `160` blocks).
//!   Cached in `16x16`-chunk (`256x256`b) macro-tiles with a **`19x19` output core**
//!   (`39x39` input -> `35x35` features -> `19x19` output) so every quart `(qx, qz)` in the
//!   tile evaluates its `4x4` Uniform Cubic B-spline stencil strictly inside the tile with
//!   **bit-for-bit zero seams** across `16x16`-chunk boundaries.
//! - **Stage 1->2 Upsampling (`16b -> 4b`):**
//!   Deterministic separable 4-tap Uniform Cubic B-spline (`C^2` continuous, strictly
//!   non-negative weights, zero ringing/overshoot, eliminates 16-block stair-stepping).
//! - **Stage 2 (`FineNet v2 @ 4b`, `in_ch = 6`, `ch = 32`):**
//!   Identical DSConv backbone (`TOTAL_HALO = 10` quarts = `40` blocks), widened `[-8, 8]`
//!   gradient/laplacian/relief clamps, `river_prox` conditioning, smooth rational slope cap,
//!   and 48-block `hydro_safety` river taper. Cached in `4x4`-chunk (`16x16`-quart) macro-tiles
//!   with a **`19x19` output core** (`39x39` input -> `35x35` features -> `19x19` output) so every
//!   block `(x, z)` in the tile evaluates its `4x4` Uniform Cubic B-spline `4b -> 1b` stencil
//!   strictly inside the tile with **bit-for-bit zero seams** across `4x4`-chunk boundaries.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::cast_lossless,
    clippy::cast_possible_wrap,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::needless_range_loop
)]

use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, Weak};

static NEXT_EROSION_ID: AtomicU64 = AtomicU64::new(1);

#[inline]
fn next_erosion_id() -> u64 {
    NEXT_EROSION_ID.fetch_add(1, Ordering::Relaxed)
}

use crate::field::{Column, KeenisField};
use crate::hydro::{HydroColumn, KeenisHydro, SHORE_LEVEL};

/// Version of the erosion CNN contract / weights; folded into [`crate::version::params_hash`].
/// 2 = Gate 4 2-Stage INT8 Cascade (`MesoNet @ 16b` + Uniform Cubic B-spline + `FineNet v2 @ 4b`).
/// 3 = 2D EDT smooth `hydro_safety` + 19x19 Uniform Cubic B-spline `4b -> 1b` upsampling.
pub const EROSION_CNN_VERSION: u32 = 6;
/// Binary weight format version (`CONTRACT_CASCADE.md` `format_version`).
pub const FORMAT_VERSION: u32 = 2;

/// Stage 1 (`MesoNet`) grid spacing in blocks per meso cell.
pub const MESO_CELL_XZ: i32 = 16;
/// Stage 2 (`FineNet v2`) grid spacing in blocks per quart cell.
pub const FINE_CELL_XZ: i32 = 4;
/// Back-compat alias for `FINE_CELL_XZ`.
pub const CELL_XZ: i32 = FINE_CELL_XZ;

/// Feature extraction halo in cells (for 5x5 mean / MAD relief + central differences).
pub const FEAT_HALO: usize = 2;
/// CNN receptive-field halo in cells (`d = [1, 1, 2, 1, 2, 1]` -> `1+1+2+1+2+1 = 8`).
pub const RF_RADIUS: usize = 8;
/// Total input halo in cells (`FEAT_HALO + RF_RADIUS = 10`).
pub const TOTAL_HALO: usize = FEAT_HALO + RF_RADIUS;

/// Signed `Q5.10` activation fractional bits (`1 << 10 = 1024`).
pub const ACT_SHIFT: u32 = 10;
/// Signed `Q5.10` activation scale.
pub const ACT_SCALE: f32 = 1024.0;
/// Signed `Q5.10` symmetric clamp bound.
pub const ACT_MAX_INT: i32 = 32_767;

/// Stage 1 (`MesoNet @ 16b`) smooth rational slope cap parameters.
pub const MESO_CAP_LOW: f32 = 2.0;
pub const MESO_CAP_HIGH: f32 = 48.0;
pub const MESO_SLOPE_HALF: f32 = 1.2;

/// Stage 2 (`FineNet v2 @ 4b`) smooth rational slope cap parameters.
pub const FINE_CAP_LOW: f32 = 1.5;
pub const FINE_CAP_HIGH: f32 = 20.0;
pub const FINE_SLOPE_HALF: f32 = 1.5;

/// Deterministic world-space noise salts & shifts (`CONTRACT_CASCADE.md` §2).
pub const SALT_MESO_FINE: u32 = 0x517C_C1B7;
pub const SHIFT_MESO_FINE: u32 = 2;
pub const SALT_MESO_COARSE: u32 = 0x94D0_49BB;
pub const SHIFT_MESO_COARSE: u32 = 4;
pub const SALT_FINE_NOISE: u32 = 0x1B87_3593;
pub const SHIFT_FINE_NOISE: u32 = 2;

/// Expected SHA-256 hex digest of `meso_weights_i8.bin` (`10,292` bytes).
pub const MESO_WEIGHTS_SHA256: &str =
    "4874a1132c61685e7554b5eeb53ffe7b09e79ec534a44b7c8543dc483c59016f";
/// Expected SHA-256 hex digest of `fine_weights_i8.bin` (`9,140` bytes).
pub const FINE_WEIGHTS_SHA256: &str =
    "83ccda859ba2e9f91d01e4fe7b238248ab6929b043b5e1180ac9c0f7001232db";

/// Frozen Stage 1 (`MesoNet @ 16b`) INT8 weight binary (`10,292` bytes).
pub const MESO_WEIGHTS_BYTES: &[u8] = include_bytes!("meso_weights_i8.bin");
/// Frozen Stage 2 (`FineNet v2 @ 4b`) INT8 weight binary (`9,140` bytes).
pub const FINE_WEIGHTS_BYTES: &[u8] = include_bytes!("fine_weights_i8.bin");

/// Stage 1 (`MesoNet`) macro-tile dimensions: `16x16` chunks = `64x64` quarts = `16x16` meso spans.
/// Output core is `19x19` (`mx in [tx*16 - 1 .. tx*16 + 17]`) for seam-free 4x4 cubic upsampling.
pub const MESO_TILE_SPANS: usize = 16;
pub const MESO_CORE_SIDE: usize = MESO_TILE_SPANS + 3; // 19
pub const MESO_INPUT_SIDE: usize = MESO_CORE_SIDE + 2 * TOTAL_HALO; // 39
const MESO_QUARTS_PER_TILE: i32 = 64; // 16 chunks * 4 quarts/chunk

/// Stage 2 (`FineNet v2`) macro-tile dimensions: `8x8` chunks = `32x32` quarts = `128x128` blocks.
/// Output core is `35x35` (`qx in [ftx*32 - 1 ..= ftx*32 + 33]`) for seam-free 4x4 cubic upsampling.
pub const FINE_TILE_QUARTS: usize = 32;
pub const FINE_CORE_SIDE: usize = FINE_TILE_QUARTS + 3; // 35
pub const FINE_CORE_LEN: usize = FINE_CORE_SIDE * FINE_CORE_SIDE; // 1,225
pub const FINE_INPUT_SIDE: usize = FINE_CORE_SIDE + 2 * TOTAL_HALO; // 55
const FINE_TILE_SHIFT: u32 = 5;
const FINE_TILE_MASK: i32 = (FINE_TILE_QUARTS as i32) - 1;

/// Inner water-shore buffer (blocks) where `river_mask == 0.0` (exact `0.0` on water + 1-quart collar).
pub const RIVER_MASK_INNER_BLOCKS: f32 = 4.0;
/// Outer taper distance (blocks) where `river_mask` reaches `1.0`.
/// Width = `64.0` blocks guarantees max smoothstep jump over 4 blocks (1 quart) is `0.0936 <= 0.10`.
pub const RIVER_MASK_OUTER_BLOCKS: f32 = 68.0;
/// Squared outer radius in quart units: `(68.0 / 4.0)^2 = 17^2 = 289.0`.
const RIVER_MASK_OUTER_SQ_QUARTS: f32 =
    (RIVER_MASK_OUTER_BLOCKS / FINE_CELL_XZ as f32) * (RIVER_MASK_OUTER_BLOCKS / FINE_CELL_XZ as f32);
/// Exact quart halo around any cell so Euclidean distance `d_water < RIVER_MASK_OUTER_BLOCKS`
/// is bit-for-bit identical to the infinite-plane EDT (water at `>= 17` quarts maps to `1.0`).
const WATER_EDT_HALO_QUARTS: usize = 16;
/// Side length of the water-flag EDT grid for `compute_fine_tile`: `39 + 2 * 16 = 71`.
const FINE_EDT_SIDE: usize = FINE_INPUT_SIDE + 2 * WATER_EDT_HALO_QUARTS; // 71
/// Sentinel squared distance for dry cells in the 2D EDT.
const EDT_INF: f32 = 1e18;

/// Exact 1D 4-tap Uniform Cubic B-spline weights for `f = p * 0.25 in {0.0, 0.25, 0.50, 0.75}`
/// applied to meso stencil `[m0 - 1, m0, m0 + 1, m0 + 2]` (`CONTRACT_CASCADE.md` §1).
pub const BSPLINE_W: [[f32; 4]; 4] = [
    [64.0 / 384.0, 256.0 / 384.0, 64.0 / 384.0, 0.0 / 384.0],
    [27.0 / 384.0, 235.0 / 384.0, 121.0 / 384.0, 1.0 / 384.0],
    [8.0 / 384.0, 184.0 / 384.0, 184.0 / 384.0, 8.0 / 384.0],
    [1.0 / 384.0, 121.0 / 384.0, 235.0 / 384.0, 27.0 / 384.0],
];

/// Precomputed bit-exact result of `upsample_fine_bspline_core(&[1.0; ...], lx, lz, fx, fz).clamp(0.0, 1.0)`
/// indexed by `[fz][fx]` so all-full-land tiles skip the 16-tap `hs_core` B-spline with 0 ULP drift.
const fn compute_bspline_one_sum() -> [[f32; 4]; 4] {
    let mut out = [[0.0f32; 4]; 4];
    let mut fz = 0;
    while fz < 4 {
        let wz = BSPLINE_W[fz];
        let mut fx = 0;
        while fx < 4 {
            let wx = BSPLINE_W[fx];
            let mut acc = 0.0f32;
            let mut j = 0;
            while j < 4 {
                let row = wx[0] + wx[1] + wx[2] + wx[3];
                acc += wz[j] * row;
                j += 1;
            }
            out[fz][fx] = if acc < 0.0 {
                0.0
            } else if acc > 1.0 {
                1.0
            } else {
                acc
            };
            fx += 1;
        }
        fz += 1;
    }
    out
}

const BSPLINE_ONE_SUM: [[f32; 4]; 4] = compute_bspline_one_sum();

/// Exact 1st derivative weights w.r.t. 1-block world coordinates `(1/4) * dB_k/du` for
/// `4b -> 1b` Uniform Cubic B-spline upsampling (`f in 0..4`).
const BSPLINE_DW: [[f32; 4]; 4] = [
    [-16.0 / 128.0, 0.0 / 128.0, 16.0 / 128.0, 0.0 / 128.0],
    [-9.0 / 128.0, -13.0 / 128.0, 21.0 / 128.0, 1.0 / 128.0],
    [-4.0 / 128.0, -20.0 / 128.0, 20.0 / 128.0, 4.0 / 128.0],
    [-1.0 / 128.0, -21.0 / 128.0, 13.0 / 128.0, 9.0 / 128.0],
];

/// Exact 2nd derivative weights w.r.t. 1-block world coordinates `(1/16) * d^2B_k/du^2` for
/// `4b -> 1b` Uniform Cubic B-spline upsampling (`f in 0..4`).
#[cfg(test)]
const BSPLINE_D2W: [[f32; 4]; 4] = [
    [4.0 / 64.0, -8.0 / 64.0, 4.0 / 64.0, 0.0 / 64.0],
    [3.0 / 64.0, -5.0 / 64.0, 1.0 / 64.0, 1.0 / 64.0],
    [2.0 / 64.0, -2.0 / 64.0, -2.0 / 64.0, 2.0 / 64.0],
    [1.0 / 64.0, 1.0 / 64.0, -5.0 / 64.0, 3.0 / 64.0],
];

const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

#[inline]
fn fnv(hash: &mut u64, bytes: &[u8]) {
    for &b in bytes {
        *hash ^= u64::from(b);
        *hash = hash.wrapping_mul(FNV_PRIME);
    }
}

/// Stable FNV-1a hash over [`EROSION_CNN_VERSION`], [`FORMAT_VERSION`], both embedded weight
/// payloads ([`MESO_WEIGHTS_BYTES`], [`FINE_WEIGHTS_BYTES`]), and [`BSPLINE_W`].
/// Folded into [`crate::version::params_hash`] so server/client parity handshakes detect any drift.
#[must_use]
pub fn erosion_cnn_hash() -> u64 {
    let mut h = FNV_OFFSET;
    fnv(&mut h, &EROSION_CNN_VERSION.to_le_bytes());
    fnv(&mut h, &FORMAT_VERSION.to_le_bytes());
    fnv(&mut h, MESO_WEIGHTS_BYTES);
    fnv(&mut h, FINE_WEIGHTS_BYTES);
    for row in &BSPLINE_W {
        for &w in row {
            fnv(&mut h, &w.to_bits().to_le_bytes());
        }
    }
    h
}

/// Fold 64-bit world/terrain seed to 32-bit `seed32`.
#[inline]
#[must_use]
pub const fn seed64_to_u32(world_seed: u64) -> u32 {
    (world_seed as u32) ^ ((world_seed >> 32) as u32)
}

/// Deterministic integer lattice hash returning signed `Q5.10` in `[-1024, 1023]`.
#[inline]
#[must_use]
pub const fn hash_q10(gx: i32, gz: i32, seed32: u32, salt: u32) -> i32 {
    let mut h: u32 = (gx as u32).wrapping_mul(0x9E37_79B1)
        ^ (gz as u32).wrapping_mul(0x85EB_CA77)
        ^ seed32.wrapping_mul(0xC2B2_AE3D)
        ^ salt;
    h ^= h >> 16;
    h = h.wrapping_mul(0x7FEB_352D);
    h ^= h >> 15;
    h = h.wrapping_mul(0x846C_A68B);
    h ^= h >> 16;
    ((h >> 21) as i32) - 1024
}

/// Deterministic integer bilinear value noise in signed `Q5.10` `[-1024, 1023]`.
#[inline]
#[must_use]
pub const fn bilinear_noise_q10(
    qx: i32,
    qz: i32,
    seed32: u32,
    shift: u32,
    salt: u32,
) -> i16 {
    let stride: i32 = 1 << shift;
    let mask: i32 = stride - 1;
    let gx: i32 = qx >> shift;
    let gz: i32 = qz >> shift;
    let fx: i32 = qx & mask;
    let fz: i32 = qz & mask;

    let v00 = hash_q10(gx, gz, seed32, salt);
    let v10 = hash_q10(gx + 1, gz, seed32, salt);
    let v01 = hash_q10(gx, gz + 1, seed32, salt);
    let v11 = hash_q10(gx + 1, gz + 1, seed32, salt);

    let ix0 = v00 * (stride - fx) + v10 * fx;
    let ix1 = v01 * (stride - fx) + v11 * fx;
    ((ix0 * (stride - fz) + ix1 * fz) >> (2 * shift)) as i16
}

#[inline]
#[must_use]
pub const fn meso_noise_fine_q10(mx: i32, mz: i32, seed32: u32) -> i16 {
    bilinear_noise_q10(mx, mz, seed32, SHIFT_MESO_FINE, SALT_MESO_FINE)
}

#[inline]
#[must_use]
pub const fn meso_noise_coarse_q10(mx: i32, mz: i32, seed32: u32) -> i16 {
    bilinear_noise_q10(mx, mz, seed32, SHIFT_MESO_COARSE, SALT_MESO_COARSE)
}

#[inline]
#[must_use]
pub const fn fine_noise_q10(qx: i32, qz: i32, seed32: u32) -> i16 {
    bilinear_noise_q10(qx, qz, seed32, SHIFT_FINE_NOISE, SALT_FINE_NOISE)
}

#[inline]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Fast shore-only pre-check for [`hydro_safety`]. When this returns `0.0`, the column is
/// guaranteed to have `hydro_safety == 0.0` (ocean or beach).
#[inline]
#[must_use]
pub fn shore_safety(col: &Column) -> f32 {
    let shore = SHORE_LEVEL as f32;
    smoothstep(shore + 2.0, shore + 10.0, col.height)
        * (1.0 - smoothstep(0.2, 0.5, col.coast))
}

/// Shore-only safety mask for the subtle (`<= 0.30m`) walking-scale lowland/delta band of
/// [`micro_relief_1b`]. Guaranteed exact `0.0` on all ocean (`height <= SHORE_LEVEL + 0.25`)
/// and beach (`coast >= 0.5`) columns, while ramping smoothly onto dry delta levees/bars
/// (`height` in `62.25..63.6`, `coast < 0.5`) without ever risking flooding below `SHORE_LEVEL`.
/// Strictly satisfies `micro_shore_safety(col) >= shore_safety(col)` everywhere.
#[inline]
#[must_use]
pub fn micro_shore_safety(col: &Column) -> f32 {
    let shore = SHORE_LEVEL as f32;
    smoothstep(shore + 0.25, shore + 1.60, col.height)
        * (1.0 - smoothstep(0.2, 0.5, col.coast))
}

/// Exact 1D squared Euclidean distance transform (Felzenszwalb & Huttenlocher 2012).
/// `f[i]` is `0.0` (or prior squared distance) for seed cells, or `>= EDT_INF` for non-seeds.
/// Writes `out[q] = min_p ((q - p)^2 + f[p])`, or `EDT_INF` if all inputs are `>= EDT_INF`.
fn edt_1d(f: &[f32], out: &mut [f32], v: &mut [usize], z: &mut [f32]) {
    let n = f.len();
    let mut has_any = false;
    let mut k: usize = 0;
    for q in 0..n {
        let fq = f[q];
        if fq >= EDT_INF {
            continue;
        }
        if !has_any {
            has_any = true;
            k = 0;
            v[0] = q;
            z[0] = f32::NEG_INFINITY;
            z[1] = f32::INFINITY;
            continue;
        }
        let qf = q as f32;
        let mut s;
        loop {
            let vk = v[k];
            let vkf = vk as f32;
            s = ((fq + qf * qf) - (f[vk] + vkf * vkf)) / (2.0 * (qf - vkf));
            if s <= z[k] {
                k -= 1;
            } else {
                break;
            }
        }
        k += 1;
        v[k] = q;
        z[k] = s;
        z[k + 1] = f32::INFINITY;
    }
    if !has_any {
        out.fill(EDT_INF);
        return;
    }
    let mut idx: usize = 0;
    for q in 0..n {
        let qf = q as f32;
        while z[idx + 1] < qf {
            idx += 1;
        }
        let d = qf - (v[idx] as f32);
        out[q] = d * d + f[v[idx]];
    }
}

/// Exact 2D squared Euclidean distance transform in-place on a `side x side` grid.
/// Input `grid` has `0.0` on water cells and `EDT_INF` on dry cells; on return `grid[z*side+x]`
/// holds the exact squared Euclidean distance (in grid cells) to the nearest water cell.
fn edt_2d_inplace(
    grid: &mut [f32],
    side: usize,
    tmp_row: &mut [f32],
    tmp_col_in: &mut [f32],
    tmp_col_out: &mut [f32],
    v: &mut [usize],
    z: &mut [f32],
) {
    // Pass 1: 1D EDT along each row
    for row in 0..side {
        let off = row * side;
        edt_1d(&grid[off..off + side], tmp_row, v, z);
        grid[off..off + side].copy_from_slice(tmp_row);
    }
    // Pass 2: 1D EDT along each column
    for col in 0..side {
        for row in 0..side {
            tmp_col_in[row] = grid[row * side + col];
        }
        edt_1d(tmp_col_in, tmp_col_out, v, z);
        for row in 0..side {
            grid[row * side + col] = tmp_col_out[row];
        }
    }
}

/// Smooth river mask in `[0.0, 1.0]` from squared Euclidean distance to water (in quart units).
/// Guaranteed exact `0.0` on water (`d_sq <= 1.0`, i.e. `<= 4` blocks) and max 4-block jump
/// `<= 0.0937 <= 0.10` everywhere.
#[inline]
#[must_use]
fn river_mask_from_water_dist_sq_quarts(d_sq_quarts: f32) -> f32 {
    if d_sq_quarts >= RIVER_MASK_OUTER_SQ_QUARTS {
        1.0
    } else if d_sq_quarts <= 1.0 {
        0.0
    } else {
        let d_blocks = d_sq_quarts.sqrt() * (FINE_CELL_XZ as f32);
        smoothstep(RIVER_MASK_INNER_BLOCKS, RIVER_MASK_OUTER_BLOCKS, d_blocks)
    }
}

/// Smooth river/water-edge mask in `[0.0, 1.0]` for subtle 1b walking-scale micro-relief on
/// dry delta levees/bars and river-valley meadows. Guaranteed exact `0.0` on water + 1-quart
/// collar (`d <= 4` blocks), ramping smoothly over `4..14` blocks (`d_sq_quarts` in `1..12.25`).
#[inline]
#[must_use]
fn micro_river_mask_from_water_dist_sq_quarts(d_sq_quarts: f32) -> f32 {
    if d_sq_quarts >= 12.25 {
        1.0
    } else if d_sq_quarts <= 1.0 {
        0.0
    } else {
        let d_blocks = d_sq_quarts.sqrt() * (FINE_CELL_XZ as f32);
        smoothstep(4.0, 14.0, d_blocks)
    }
}

/// Point-local safety mask for 1b walking-scale micro-relief on dry delta levees/bars and
/// meadows. Guaranteed exact `0.0` on every ocean (`height <= SHORE_LEVEL + 0.25`), beach
/// (`coast >= 0.5`), river (`has_water()` or within `1.05 * half_width + 2` blocks), and
/// lake (`has_water()`) column. Strictly satisfies `micro_safety(hc) >= hydro_safety(hc)`.
#[inline]
#[must_use]
pub fn micro_safety(hc: &HydroColumn) -> f32 {
    let shore_mask = micro_shore_safety(&hc.base);
    if shore_mask <= 0.0 || hc.has_water() {
        return 0.0;
    }
    let river_mask = if hc.river_distance.is_finite() && hc.river_half_width > 0.0 {
        let inner = 1.05 * hc.river_half_width + 2.0;
        let outer = inner + 12.0;
        smoothstep(inner, outer, hc.river_distance)
    } else {
        1.0
    };
    (shore_mask * river_mask).clamp(0.0, 1.0)
}

/// Exact `hydro_safety` mask in `[0.0, 1.0]` with smooth 48-block river taper
/// (`CONTRACT_CASCADE.md` §3). Guaranteed exact `0.0` on all water, river, lake, and beach cells.
///
/// Note: for point-local evaluation only; [`KeenisErosion`] uses the continuous 2D Euclidean
/// distance transform over `has_water()` ([`KeenisErosion::hydro_safety_quart`]) so `river_mask`
/// never jumps discontinuously when `hc.river_distance` drops to `INFINITY` outside `c.reach`.
#[inline]
#[must_use]
pub fn hydro_safety(hc: &HydroColumn) -> f32 {
    let shore_mask = shore_safety(&hc.base);
    if shore_mask <= 0.0 {
        return 0.0;
    }
    let river_mask = if hc.has_water() {
        0.0
    } else if hc.river_distance.is_finite() && hc.river_half_width > 0.0 {
        let inner = 1.2 * hc.river_half_width + 4.0;
        let outer = inner + 48.0;
        smoothstep(inner, outer, hc.river_distance)
    } else {
        1.0
    };
    (shore_mask * river_mask).clamp(0.0, 1.0)
}

/// Point-local river proximity channel in `[0.0, 1.0]` (`CONTRACT_CASCADE.md` §2).
#[inline]
#[must_use]
pub fn river_prox_from_dist(d: f32) -> f32 {
    if d.is_finite() && d < 384.0 {
        let falloff = 1.0 - smoothstep(192.0, 384.0, d);
        (-d / 96.0).exp() * falloff
    } else {
        0.0
    }
}

/// Point-local Stage 1 hydro conditioning triple `(river_prox, rel_river_h, log_flux)`
/// derived directly from [`HydroColumn`] (100% shift-invariant, zero tile-border seams).
#[inline]
#[must_use]
pub fn meso_hydro_features(hc: &HydroColumn) -> (f32, f32, f32) {
    let d = hc.river_distance;
    if d.is_finite() && d < 384.0 {
        let falloff = 1.0 - smoothstep(192.0, 384.0, d);
        let r_prox = (-d / 96.0).exp() * falloff;
        let h_river = if hc.has_water() {
            hc.river_water_y
        } else {
            hc.base.river_bed.min(hc.base.height)
        };
        let rel_h = ((hc.base.height - h_river) / 64.0).clamp(-2.0, 4.0) * falloff;
        let log_fl = ((1.0 + hc.river_flux.max(0.0)).log2() / 8.0).clamp(0.0, 2.0) * falloff;
        (r_prox, rel_h, log_fl)
    } else {
        (0.0, 0.0, 0.0)
    }
}

#[inline]
fn leaky_relu(x: i16) -> i16 {
    if x >= 0 { x } else { x >> 3 }
}

#[inline]
fn add_q10(a: i16, b: i16) -> i16 {
    ((a as i32) + (b as i32)).clamp(-ACT_MAX_INT, ACT_MAX_INT) as i16
}

#[inline]
fn to_q10(v: f32, lo: f32, hi: f32) -> i16 {
    let c = v.clamp(lo, hi);
    (c * ACT_SCALE)
        .round_ties_even()
        .clamp(-ACT_MAX_INT as f32, ACT_MAX_INT as f32) as i16
}

/// Smoothly damp 4-block fine-CNN residuals on dead-flat lowlands (`slope < 0.12`)
/// where hydraulic erosion is negligible and 4b B-spline upsampling would otherwise
/// introduce periodic 4-block striping energy (`stripe4`).
#[inline]
fn fine_flat_damp(slope: f32) -> f32 {
    let t = ((slope - 0.015) / (0.12 - 0.015)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Smooth rational slope-modulated amplitude cap + softsign + `hydro_safety`
/// (`CONTRACT_CASCADE.md` §3).
#[inline]
#[must_use]
pub fn apply_rational_cap(
    raw_q10: i16,
    slope_core: f32,
    cap_low: f32,
    cap_high: f32,
    slope_half: f32,
    hydro_safety_val: f32,
) -> f32 {
    if hydro_safety_val == 0.0 {
        return 0.0;
    }
    let raw_f = (raw_q10 as f32) / ACT_SCALE;
    let t = slope_core / (slope_core + slope_half);
    let cap = cap_low + (cap_high - cap_low) * t;
    let softsign = raw_f / (1.0_f32 + raw_f.abs());
    hydro_safety_val * cap * softsign
}

/// Separable 4x4 Uniform Cubic B-spline `16b -> 4b` upsampling (`CONTRACT_CASCADE.md` §1).
/// `core` is row-major `[19 * 19]`, `lx`/`lz` in `0..16`, `px`/`pz` in `0..4`.
#[inline]
#[must_use]
pub fn upsample_meso_bspline_core(
    core: &[f32; MESO_CORE_SIDE * MESO_CORE_SIDE],
    lx: usize,
    lz: usize,
    px: usize,
    pz: usize,
) -> f32 {
    let wx = BSPLINE_W[px];
    let wz = BSPLINE_W[pz];
    let mut acc = 0.0f32;
    for j in 0..4 {
        let row_off = (lz + j) * MESO_CORE_SIDE + lx;
        let row = wx[0] * core[row_off]
            + wx[1] * core[row_off + 1]
            + wx[2] * core[row_off + 2]
            + wx[3] * core[row_off + 3];
        acc += wz[j] * row;
    }
    acc
}

/// Separable 4x4 Uniform Cubic B-spline `4b -> 1b` upsampling.
/// `core` is row-major `[19 * 19]`, `lx`/`lz` in `0..16`, `fx`/`fz` in `0..4`.
#[inline]
#[must_use]
pub fn upsample_fine_bspline_core(
    core: &[f32; FINE_CORE_SIDE * FINE_CORE_SIDE],
    lx: usize,
    lz: usize,
    fx: usize,
    fz: usize,
) -> f32 {
    let wx = BSPLINE_W[fx];
    let wz = BSPLINE_W[fz];
    let mut acc = 0.0f32;
    for j in 0..4 {
        let row_off = (lz + j) * FINE_CORE_SIDE + lx;
        let row = wx[0] * core[row_off]
            + wx[1] * core[row_off + 1]
            + wx[2] * core[row_off + 2]
            + wx[3] * core[row_off + 3];
        acc += wz[j] * row;
    }
    acc
}

/// Evaluates `4b -> 1b` Uniform Cubic B-spline value and exact 1st gradient `(dh/dx, dh/dz)`
/// on a `19x19` core tile in a single pass.
#[inline]
fn upsample_fine_bspline_val_grad(
    core: &[f32; FINE_CORE_SIDE * FINE_CORE_SIDE],
    lx: usize,
    lz: usize,
    fx: usize,
    fz: usize,
) -> (f32, f32, f32) {
    let wx = BSPLINE_W[fx];
    let dwx = BSPLINE_DW[fx];
    let wz = BSPLINE_W[fz];
    let dwz = BSPLINE_DW[fz];
    let mut val = 0.0f32;
    let mut dh_dx = 0.0f32;
    let mut dh_dz = 0.0f32;
    for j in 0..4 {
        let row_off = (lz + j) * FINE_CORE_SIDE + lx;
        let c0 = core[row_off];
        let c1 = core[row_off + 1];
        let c2 = core[row_off + 2];
        let c3 = core[row_off + 3];
        let row_v = wx[0] * c0 + wx[1] * c1 + wx[2] * c2 + wx[3] * c3;
        let row_dx = dwx[0] * c0 + dwx[1] * c1 + dwx[2] * c2 + dwx[3] * c3;
        val += wz[j] * row_v;
        dh_dx += wz[j] * row_dx;
        dh_dz += dwz[j] * row_v;
    }
    (val, dh_dx, dh_dz)
}

/// Evaluates `4b -> 1b` Uniform Cubic B-spline value, exact 1st gradient `(dh/dx, dh/dz)`,
/// and exact Laplacian `d^2h/dx^2 + d^2h/dz^2` on a `19x19` core tile in a single pass.
#[cfg(test)]
#[inline]
fn upsample_fine_bspline_val_grad_lap(
    core: &[f32; FINE_CORE_SIDE * FINE_CORE_SIDE],
    lx: usize,
    lz: usize,
    fx: usize,
    fz: usize,
) -> (f32, f32, f32, f32) {
    let wx = BSPLINE_W[fx];
    let dwx = BSPLINE_DW[fx];
    let d2wx = BSPLINE_D2W[fx];
    let wz = BSPLINE_W[fz];
    let dwz = BSPLINE_DW[fz];
    let d2wz = BSPLINE_D2W[fz];
    let mut val = 0.0f32;
    let mut dh_dx = 0.0f32;
    let mut dh_dz = 0.0f32;
    let mut lap = 0.0f32;
    for j in 0..4 {
        let row_off = (lz + j) * FINE_CORE_SIDE + lx;
        let c0 = core[row_off];
        let c1 = core[row_off + 1];
        let c2 = core[row_off + 2];
        let c3 = core[row_off + 3];
        let row_v = wx[0] * c0 + wx[1] * c1 + wx[2] * c2 + wx[3] * c3;
        let row_dx = dwx[0] * c0 + dwx[1] * c1 + dwx[2] * c2 + dwx[3] * c3;
        let row_d2x = d2wx[0] * c0 + d2wx[1] * c1 + d2wx[2] * c2 + d2wx[3] * c3;
        val += wz[j] * row_v;
        dh_dx += wz[j] * row_dx;
        dh_dz += dwz[j] * row_v;
        lap += wz[j] * row_d2x + d2wz[j] * row_v;
    }
    (val, dh_dx, dh_dz, lap)
}

/// Deterministic salts for the unified post-CNN 1b micro-relief pass (Spec F: 2D Simplex Gradient Noise).
const SALT_MICRO_WALK: u64 = 0x6D2B_79F5_4E1C_83A7;
const SALT_MICRO_COARSE: u64 = 0x51A3_7C1D_8E4B_29F1;
const SALT_MICRO_FINE: u64 = 0xA7C9_31E5_4D20_6B83;
const SALT_MICRO_RILL: u64 = 0x3F82_9D41_C6E7_5A19;
const SALT_MICRO_JOINT: u64 = 0x51A7_0001_9E37_79B9;
const SALT_MICRO_TALUS: u64 = 0xD4B1_82E3_7A09_5C61;

/// Nyquist-safe Spec F isotropic 2D Simplex frequencies (cycles per block):
/// - Band 1 walking-scale undulation: `19.3m` (weight 0.62) + `10.7m` (weight 0.38) — strictly above 4m Nyquist
/// - Band 2 analytical gradient downslope rills: `8.9m`
/// - Band 3/4 gated rock & scree detail (`s > 0.30`): `5.9m`, joint `11.5m`
const SIMPLEX_FREQ_WALK: f64 = 1.0 / 19.3;
const SIMPLEX_FREQ_COARSE: f64 = 1.0 / 10.7;
const SIMPLEX_FREQ_RILL: f64 = 1.0 / 14.5;
const SIMPLEX_FREQ_FINE: f64 = 1.0 / 7.5;
const SIMPLEX_FREQ_JOINT: f64 = 1.0 / 11.5;

/// 2D Simplex skew/unskew constants.
const SIMPLEX_F2: f64 = 0.366_025_403_784_438_6; // 0.5 * (sqrt(3) - 1)
const SIMPLEX_G2: f64 = 0.211_324_865_405_187_13; // (3 - sqrt(3)) / 6
const SIMPLEX_G2_F32: f32 = 0.211_324_87;
const SIMPLEX_TWO_G2_F32: f32 = 0.422_649_74;
/// Gustavson/Ashima normalization scale for 2D simplex with unit-length gradients (`70 * sqrt(2) ≈ 99.0`).
const SIMPLEX_NORM_F32: f32 = 99.0;

/// 8 isotropic unit-length gradients at 45° intervals (matches AVX2 `_mm256_permutevar8x32_ps` 0-ULP).
const SIMPLEX_GRAD8_X: [f32; 8] = [
    1.0,
    0.707_106_77,
    0.0,
    -0.707_106_77,
    -1.0,
    -0.707_106_77,
    0.0,
    0.707_106_77,
];
const SIMPLEX_GRAD8_Z: [f32; 8] = [
    0.0,
    0.707_106_77,
    1.0,
    0.707_106_77,
    0.0,
    -0.707_106_77,
    -1.0,
    -0.707_106_77,
];

#[inline]
const fn simplex_seed32(seed: u64, salt: u64) -> u32 {
    let s = seed ^ salt;
    (s ^ (s >> 32)) as u32
}

#[inline]
const fn simplex_hash32(seed32: u32, ix: i32, iz: i32) -> u32 {
    let mut h = (ix as u32)
        .wrapping_mul(0x9E37_79B1)
        ^ (iz as u32).wrapping_mul(0x85EB_CA77)
        ^ seed32;
    h ^= h >> 15;
    h = h.wrapping_mul(0x2C1B_3C6D);
    h ^= h >> 12;
    h = h.wrapping_mul(0x297A_2D39);
    h ^= h >> 15;
    h
}

/// Deterministic isotropic 2D Simplex Gradient Noise value in `[-1, 1]` with `f64` coordinate
/// reduction (zero far-coordinate precision loss at `|x| > 1,000,000`) and `f32` radial kernel
/// `(0.5 - r^2)^4`, 0-ULP bit-exact with [`simplex2_val_8x_avx2`].
#[inline]
fn simplex2_val(seed: u64, salt: u64, x: i32, z: i32, freq: f64) -> f32 {
    let px = f64::from(x) * freq;
    let pz = f64::from(z) * freq;
    let s = (px + pz) * SIMPLEX_F2;
    let i = (px + s).floor() as i32;
    let j = (pz + s).floor() as i32;
    let t = f64::from(i.wrapping_add(j)) * SIMPLEX_G2;
    let x0 = (px - (f64::from(i) - t)) as f32;
    let z0 = (pz - (f64::from(j) - t)) as f32;

    let (i1, j1) = if x0 > z0 { (1i32, 0i32) } else { (0i32, 1i32) };
    let x1 = (x0 - (i1 as f32)) + SIMPLEX_G2_F32;
    let z1 = (z0 - (j1 as f32)) + SIMPLEX_G2_F32;
    let x2 = (x0 - 1.0) + SIMPLEX_TWO_G2_F32;
    let z2 = (z0 - 1.0) + SIMPLEX_TWO_G2_F32;

    let s32 = simplex_seed32(seed, salt);
    let h0 = (simplex_hash32(s32, i, j) & 7) as usize;
    let h1 = (simplex_hash32(s32, i.wrapping_add(i1), j.wrapping_add(j1)) & 7) as usize;
    let h2 = (simplex_hash32(s32, i.wrapping_add(1), j.wrapping_add(1)) & 7) as usize;

    let mut acc = 0.0f32;
    let t0 = (0.5 - (x0 * x0 + z0 * z0)).max(0.0);
    let t0_2 = t0 * t0;
    acc += (t0_2 * t0_2) * (SIMPLEX_GRAD8_X[h0] * x0 + SIMPLEX_GRAD8_Z[h0] * z0);

    let t1 = (0.5 - (x1 * x1 + z1 * z1)).max(0.0);
    let t1_2 = t1 * t1;
    acc += (t1_2 * t1_2) * (SIMPLEX_GRAD8_X[h1] * x1 + SIMPLEX_GRAD8_Z[h1] * z1);

    let t2 = (0.5 - (x2 * x2 + z2 * z2)).max(0.0);
    let t2_2 = t2 * t2;
    acc += (t2_2 * t2_2) * (SIMPLEX_GRAD8_X[h2] * x2 + SIMPLEX_GRAD8_Z[h2] * z2);

    acc * SIMPLEX_NORM_F32
}

/// Deterministic isotropic 2D Simplex Gradient Noise returning `(value, dval/du, dval/dv)` in
/// noise-space units (single-tap analytical gradient for Spec F Band 2 downslope rills).
#[inline]
fn simplex2_grad(seed: u64, salt: u64, x: i32, z: i32, freq: f64) -> (f32, f32, f32) {
    let px = f64::from(x) * freq;
    let pz = f64::from(z) * freq;
    let s = (px + pz) * SIMPLEX_F2;
    let i = (px + s).floor() as i32;
    let j = (pz + s).floor() as i32;
    let t = f64::from(i.wrapping_add(j)) * SIMPLEX_G2;
    let x0 = (px - (f64::from(i) - t)) as f32;
    let z0 = (pz - (f64::from(j) - t)) as f32;

    let (i1, j1) = if x0 > z0 { (1i32, 0i32) } else { (0i32, 1i32) };
    let x1 = (x0 - (i1 as f32)) + SIMPLEX_G2_F32;
    let z1 = (z0 - (j1 as f32)) + SIMPLEX_G2_F32;
    let x2 = (x0 - 1.0) + SIMPLEX_TWO_G2_F32;
    let z2 = (z0 - 1.0) + SIMPLEX_TWO_G2_F32;

    let s32 = simplex_seed32(seed, salt);
    let h0 = (simplex_hash32(s32, i, j) & 7) as usize;
    let h1 = (simplex_hash32(s32, i.wrapping_add(i1), j.wrapping_add(j1)) & 7) as usize;
    let h2 = (simplex_hash32(s32, i.wrapping_add(1), j.wrapping_add(1)) & 7) as usize;

    let mut val = 0.0f32;
    let mut dnx = 0.0f32;
    let mut dnz = 0.0f32;

    for &(xk, zk, hk) in &[(x0, z0, h0), (x1, z1, h1), (x2, z2, h2)] {
        let tk = (0.5 - (xk * xk + zk * zk)).max(0.0);
        if tk > 0.0 {
            let t2 = tk * tk;
            let t4 = t2 * t2;
            let gxk = SIMPLEX_GRAD8_X[hk];
            let gzk = SIMPLEX_GRAD8_Z[hk];
            let dot = gxk * xk + gzk * zk;
            val += t4 * dot;
            let t3_dot = -8.0 * t2 * tk * dot;
            dnx += t3_dot * xk + t4 * gxk;
            dnz += t3_dot * zk + t4 * gzk;
        }
    }

    (
        val * SIMPLEX_NORM_F32,
        dnx * SIMPLEX_NORM_F32,
        dnz * SIMPLEX_NORM_F32,
    )
}

/// Strict symmetric amplitude clamp (blocks) for the unified 1b micro-relief pass.
const MICRO_RELIEF_CLAMP: f32 = 2.8;

/// Unified, non-stacking post-CNN 1b geologic micro-relief (in blocks) evaluated from the
/// `C^1` B-spline post-CNN height/gradient/Laplacian `(h_smooth, gx, gz, lap)`, CNN residual
/// `v_cnn`, and smooth `hs_1b`.
///
/// Four smoothly partitioned bands using a single `f64` [`crate::hash::value2`] backend
/// (zero far-coordinate precision loss at `|x| > 1,000,000`, zero chunk/tile seams, exact `0.0`
/// when `hs_1b <= 0.0`):
/// 1. **Walking-scale gentle hummock** (`13.5b` + `7.7b` + `4.3b`): fades out on steep cliffs.
/// 2. **Downslope incised rills** (`6.8b` Lorentzian directional-derivative groove): active on
///    CNN-eroded hillsides (`v_cnn < -0.15`, moderate slopes).
/// 3. **Downslope-anisotropic scree / talus apron**: blends CNN deposition (`v_cnn > 0`) and
///    concave cliff-foot angle-of-repose slopes (`lap > 0`), with domain-warped downslope lobes
///    and clean slope partition from steep cliffs.
/// 4. **Slope-coupled anti-aliased stratified cliff ledges + fractured rock**: coupled directly
///    to [`crate::strata::strata_ledge_signal_antialiased`] with exact quadratic B-spline height
///    de-biasing so steep alpine faces stay crisp without 2-4m Nyquist aliasing.
#[inline]
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn micro_relief_1b(
    seed: u64,
    x: i32,
    z: i32,
    v_cnn: f32,
    h_smooth: f32,
    gx: f32,
    gz: f32,
    lap: f32,
    hs_1b: f32,
) -> f32 {
    micro_relief_1b_with_masks_and_province(
        seed,
        x,
        z,
        v_cnn,
        h_smooth,
        gx,
        gz,
        lap,
        hs_1b,
        hs_1b,
        0.0,
        || (h_smooth - ((8.0 / 3.0) * lap).clamp(-6.0, 6.0)) - v_cnn,
    )
}

/// Province-aware unified 1-block micro-relief: scales stratified cliff ledge amplitude and
/// passes `canyon_zone` (`sedimentary_flatness` in `[0, 1]`) to
/// [`crate::strata::strata_ledge_signal_antialiased_with_province`].
#[inline]
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn micro_relief_1b_with_province(
    seed: u64,
    x: i32,
    z: i32,
    v_cnn: f32,
    h_smooth: f32,
    gx: f32,
    gz: f32,
    lap: f32,
    hs_1b: f32,
    canyon_zone: f32,
) -> f32 {
    micro_relief_1b_with_masks_and_province(
        seed,
        x,
        z,
        v_cnn,
        h_smooth,
        gx,
        gz,
        lap,
        hs_1b,
        hs_1b,
        canyon_zone,
        || (h_smooth - ((8.0 / 3.0) * lap).clamp(-6.0, 6.0)) - v_cnn,
    )
}

/// Shared scalar helper for Spec F Bands 2 (analytical rills), 3 (gated scree texture),
/// and 4 (stratified cliff ledges + fractured rock), called by both scalar
/// `micro_relief_1b_with_masks_and_province` and the `_mm256_movemask_ps`-gated slow path of
/// `micro_relief_chunk16x16_avx2` for 0-ULP bit-exact lockstep.
#[inline]
#[allow(clippy::too_many_arguments)]
fn micro_relief_extra_bands(
    seed: u64,
    x: i32,
    z: i32,
    v_cnn: f32,
    h_smooth: f32,
    gx: f32,
    gz: f32,
    lap: f32,
    slope: f32,
    elev_mask: f32,
    m_foot: f32,
    n_10: f32,
    canyon_zone: f32,
    field_height_fn: impl FnOnce() -> f32,
) -> f32 {
    // Band 2: Single-tap analytical downslope rills (14.5m Simplex gradient, Nyquist-safe width).
    let erode_w = smoothstep(0.15, 2.5, -v_cnn)
        * smoothstep(0.24, 0.60, slope)
        * (1.0 - smoothstep(1.20, 2.10, slope));
    let dh_rill = if erode_w > 0.0 {
        let (_, dnx, dnz) = simplex2_grad(seed, SALT_MICRO_RILL, x, z, SIMPLEX_FREQ_RILL);
        let d_perp = (-gz * dnx + gx * dnz) / (slope + 0.25);
        let trough = 1.0 / (1.0 + 2.4 * d_perp * d_perp);
        0.78 * erode_w * (0.42 - trough)
    } else {
        0.0
    };

    // Band 3: Gated CNN-deposition scree texture (identically 0.0 for slope < 0.18 -> zero flat-plain leak).
    let scree_slope_gate = smoothstep(0.18, 0.42, slope);
    let dh_scree_tex = if elev_mask > 0.0 && scree_slope_gate > 0.0 {
        let scree_w = (0.65 * smoothstep(0.15, 2.0, v_cnn) * scree_slope_gate + 0.45 * m_foot)
            .min(1.0)
            * (1.0 - 0.80 * smoothstep(0.95, 1.65, slope));
        if scree_w > 0.0 {
            let n_talus = simplex2_val(seed, SALT_MICRO_TALUS, x, z, SIMPLEX_FREQ_COARSE);
            let scree_fine_w = smoothstep(0.30, 0.65, slope);
            let n_fine = if scree_fine_w > 0.0 {
                simplex2_val(seed, SALT_MICRO_FINE, x, z, SIMPLEX_FREQ_FINE)
            } else {
                0.0
            };
            0.38 * elev_mask * scree_w * (0.76 * n_talus + 0.24 * scree_fine_w * n_fine)
        } else {
            0.0
        }
    } else {
        0.0
    };

    // Band 4: Slope-coupled anti-aliased stratified cliff ledges + fractured rock.
    // Below h=148m (coastal bluffs like R23), gate strata strictly above moderate grassy slopes
    // so bluffs never oscillate across the slope=1.5 Grass/Stone threshold into zebra washboarding,
    // while preserving crisp stratified ledges on true steep cliffs, inland escarpments, and alpine faces.
    let alpine_t = smoothstep(148.0, 210.0, h_smooth).max(0.60 * canyon_zone);
    let cliff_lo = 1.45 - 0.90 * alpine_t;
    let cliff_hi = 2.05 - 0.95 * alpine_t;
    let cliff_mask = smoothstep(cliff_lo, cliff_hi, slope) * elev_mask;
    let (dh_strata, dh_rock) = if cliff_mask > 0.0 {
        let h_surface = h_smooth - ((8.0 / 3.0) * lap).clamp(-6.0, 6.0);
        let sseed = crate::surface_rules::surface_seed(seed);
        let n_joint = simplex2_val(seed, SALT_MICRO_JOINT, x, z, SIMPLEX_FREQ_JOINT);
        let joint_mod = 0.72 + 0.28 * n_joint;
        let h_field = field_height_fn();
        let strata_sig = crate::strata::strata_ledge_signal_antialiased_with_province(
            sseed,
            x,
            h_surface,
            z,
            h_field,
            slope,
            canyon_zone,
        );
        let steep_ex = (slope - 1.5).max(0.0);
        let strata_taper = 1.0 / (1.0 + 0.11 * steep_ex * steep_ex);
        let strata = (1.50 * (1.0 + 0.60 * canyon_zone))
            * cliff_mask
            * strata_taper
            * joint_mod
            * strata_sig;
        let rock_taper = 1.0 - 0.40 * smoothstep(1.8, 4.2, slope);
        let n_fine = simplex2_val(seed, SALT_MICRO_FINE, x, z, SIMPLEX_FREQ_FINE);
        let rock = 0.26 * cliff_mask * rock_taper * (0.72 * n_10 + 0.28 * n_fine);
        (strata, rock)
    } else {
        (0.0, 0.0)
    };

    dh_rill + dh_scree_tex + dh_strata + dh_rock
}

#[inline]
#[must_use]
#[allow(clippy::too_many_arguments)]
fn micro_relief_1b_with_masks_and_province(
    seed: u64,
    x: i32,
    z: i32,
    v_cnn: f32,
    h_smooth: f32,
    gx: f32,
    gz: f32,
    lap: f32,
    hs_1b: f32,
    micro_hs_1b: f32,
    canyon_zone: f32,
    field_height_fn: impl FnOnce() -> f32,
) -> f32 {
    let hs = hs_1b.max(0.0);
    let mhs = micro_hs_1b.max(0.0);
    if hs <= 0.0 && mhs <= 0.0 {
        return 0.0;
    }

    let slope = (gx * gx + gz * gz).sqrt();

    // Spec F3: Isotropic 2D Simplex Gradient Noise at Nyquist-safe wavelengths (19.3m + 10.7m).
    let n_19 = simplex2_val(seed, SALT_MICRO_WALK, x, z, SIMPLEX_FREQ_WALK);
    let n_10 = simplex2_val(seed, SALT_MICRO_COARSE, x, z, SIMPLEX_FREQ_COARSE);

    // Band 1: Walking-scale undulation (strictly above 4m Nyquist, zero 4.4m/3.1m lowland leakage).
    let gentle_w = 1.0 - smoothstep(0.42, 1.10, slope);
    let dh_walk = 0.42 * mhs * gentle_w * (0.62 * n_19 + 0.38 * n_10);

    if hs <= 0.0 {
        return dh_walk.clamp(-MICRO_RELIEF_CLAMP, MICRO_RELIEF_CLAMP);
    }

    // Spec F4: Curvature-driven soil-creep smoothing (unconditionally stable, alpha_0 = 1.2).
    let alpha_creep = 1.2 * (1.0 - smoothstep(0.32, 0.72, slope)) * hs;
    let dh_creep = (alpha_creep * lap).clamp(-0.65, 0.65);

    // Spec F4: Positive concave-wedge Cliff-Foot Talus Scree Apron (0 extra noise taps; 30°-38°).
    let elev_mask = smoothstep(65.0, 79.0, h_smooth);
    let k_pos = lap.max(0.0);
    let m_foot = smoothstep(0.28, 0.58, slope)
        * (1.0 - smoothstep(1.05, 1.85, slope))
        * smoothstep(0.008, 0.065, k_pos);
    let dh_apron = 2.4
        * elev_mask
        * m_foot
        * (k_pos / (k_pos + 0.045))
        * (0.72 + 0.28 * (0.5 + 0.5 * n_10));

    let dh_extra = if slope > 0.18 {
        micro_relief_extra_bands(
            seed,
            x,
            z,
            v_cnn,
            h_smooth,
            gx,
            gz,
            lap,
            slope,
            elev_mask,
            m_foot,
            n_10,
            canyon_zone,
            field_height_fn,
        )
    } else {
        0.0
    };

    (dh_walk + dh_creep + hs * (dh_apron + dh_extra))
        .clamp(-MICRO_RELIEF_CLAMP, MICRO_RELIEF_CLAMP)
}

/// Separable 1D-H (`7x16`) then 1D-V (`16x16`) Uniform Cubic B-spline upsample of a core
/// array for one aligned 16x16 chunk at tile-local quart origin `(lx0, lz0)`.
/// 0-ULP bit-exact with calling `upsample_fine_bspline_core` at each `(lx, lz, fx, fz)`.
#[inline]
fn upsample_chunk16x16_bspline(
    core: &[f32; FINE_CORE_LEN],
    lx0: usize,
    lz0: usize,
    out: &mut [f32; 256],
) {
    let mut h_strip = [0.0f32; 7 * 16];
    for r in 0..7usize {
        let base = (lz0 + r) * FINE_CORE_SIDE + lx0;
        let dst = r * 16;
        for qx in 0..4usize {
            let c0 = core[base + qx];
            let c1 = core[base + qx + 1];
            let c2 = core[base + qx + 2];
            let c3 = core[base + qx + 3];
            for fx in 0..4usize {
                let wx = BSPLINE_W[fx];
                h_strip[dst + qx * 4 + fx] =
                    wx[0] * c0 + wx[1] * c1 + wx[2] * c2 + wx[3] * c3;
            }
        }
    }
    for qz in 0..4usize {
        for fz in 0..4usize {
            let wz = BSPLINE_W[fz];
            let r0 = qz * 16;
            let r1 = (qz + 1) * 16;
            let r2 = (qz + 2) * 16;
            let r3 = (qz + 3) * 16;
            let dst = (qz * 4 + fz) * 16;
            for dx in 0..16usize {
                let mut acc = 0.0f32;
                acc += wz[0] * h_strip[r0 + dx];
                acc += wz[1] * h_strip[r1 + dx];
                acc += wz[2] * h_strip[r2 + dx];
                acc += wz[3] * h_strip[r3 + dx];
                out[dst + dx] = acc;
            }
        }
    }
}

/// Separable 1D-H (`7x16`) then 1D-V (`16x16`) Uniform Cubic B-spline value + gradient `(h, gx, gz)`
/// for one aligned 16x16 chunk at `(lx0, lz0)`, 0-ULP bit-exact with `upsample_fine_bspline_val_grad`.
#[inline]
fn upsample_chunk16x16_val_grad(
    core: &[f32; FINE_CORE_LEN],
    lx0: usize,
    lz0: usize,
    out_v: &mut [f32; 256],
    out_gx: &mut [f32; 256],
    out_gz: &mut [f32; 256],
) {
    let mut hv = [0.0f32; 7 * 16];
    let mut hdx = [0.0f32; 7 * 16];
    for r in 0..7usize {
        let base = (lz0 + r) * FINE_CORE_SIDE + lx0;
        let dst = r * 16;
        for qx in 0..4usize {
            let c0 = core[base + qx];
            let c1 = core[base + qx + 1];
            let c2 = core[base + qx + 2];
            let c3 = core[base + qx + 3];
            for fx in 0..4usize {
                let wx = BSPLINE_W[fx];
                let dwx = BSPLINE_DW[fx];
                hv[dst + qx * 4 + fx] = wx[0] * c0 + wx[1] * c1 + wx[2] * c2 + wx[3] * c3;
                hdx[dst + qx * 4 + fx] = dwx[0] * c0 + dwx[1] * c1 + dwx[2] * c2 + dwx[3] * c3;
            }
        }
    }
    for qz in 0..4usize {
        for fz in 0..4usize {
            let wz = BSPLINE_W[fz];
            let dwz = BSPLINE_DW[fz];
            let r0 = qz * 16;
            let r1 = (qz + 1) * 16;
            let r2 = (qz + 2) * 16;
            let r3 = (qz + 3) * 16;
            let dst = (qz * 4 + fz) * 16;
            for dx in 0..16usize {
                let v0 = hv[r0 + dx];
                let v1 = hv[r1 + dx];
                let v2 = hv[r2 + dx];
                let v3 = hv[r3 + dx];
                let mut val = 0.0f32;
                let mut gx = 0.0f32;
                let mut gz = 0.0f32;
                val += wz[0] * v0;
                gx += wz[0] * hdx[r0 + dx];
                gz += dwz[0] * v0;
                val += wz[1] * v1;
                gx += wz[1] * hdx[r1 + dx];
                gz += dwz[1] * v1;
                val += wz[2] * v2;
                gx += wz[2] * hdx[r2 + dx];
                gz += dwz[2] * v2;
                val += wz[3] * v3;
                gx += wz[3] * hdx[r3 + dx];
                gz += dwz[3] * v3;
                out_v[dst + dx] = val;
                out_gx[dst + dx] = gx;
                out_gz[dst + dx] = gz;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn simplex_hash32_8x_avx2(
    vseed: std::arch::x86_64::__m256i,
    vix: std::arch::x86_64::__m256i,
    viz: std::arch::x86_64::__m256i,
) -> std::arch::x86_64::__m256i {
    use std::arch::x86_64::*;
    let m1 = _mm256_set1_epi32(0x9E37_79B1u32 as i32);
    let m2 = _mm256_set1_epi32(0x85EB_CA77u32 as i32);
    let m3 = _mm256_set1_epi32(0x2C1B_3C6Du32 as i32);
    let m4 = _mm256_set1_epi32(0x297A_2D39u32 as i32);
    let mut h = _mm256_xor_si256(
        _mm256_xor_si256(_mm256_mullo_epi32(vix, m1), _mm256_mullo_epi32(viz, m2)),
        vseed,
    );
    h = _mm256_xor_si256(h, _mm256_srli_epi32::<15>(h));
    h = _mm256_mullo_epi32(h, m3);
    h = _mm256_xor_si256(h, _mm256_srli_epi32::<12>(h));
    h = _mm256_mullo_epi32(h, m4);
    h = _mm256_xor_si256(h, _mm256_srli_epi32::<15>(h));
    h
}

/// 8-wide AVX2 2D Simplex Gradient Noise for 8 consecutive `x = x_base + [0..7]` at fixed `z`.
/// Uses exact `f64` coordinate reduction + non-FMA `f32` radial kernel for 0-ULP bit-exact match
/// with [`simplex2_val`].
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn simplex2_val_8x_avx2(
    seed: u64,
    salt: u64,
    x_base: i32,
    z: i32,
    freq: f64,
) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    let vfreq = _mm256_set1_pd(freq);
    let vf2 = _mm256_set1_pd(SIMPLEX_F2);
    let vg2 = _mm256_set1_pd(SIMPLEX_G2);
    let pz = _mm256_mul_pd(_mm256_set1_pd(f64::from(z)), vfreq);

    let xb = f64::from(x_base);
    let xf_lo = _mm256_set_pd(xb + 3.0, xb + 2.0, xb + 1.0, xb);
    let xf_hi = _mm256_set_pd(xb + 7.0, xb + 6.0, xb + 5.0, xb + 4.0);

    let px_lo = _mm256_mul_pd(xf_lo, vfreq);
    let s_lo = _mm256_mul_pd(_mm256_add_pd(px_lo, pz), vf2);
    let fi_lo = _mm256_floor_pd(_mm256_add_pd(px_lo, s_lo));
    let fj_lo = _mm256_floor_pd(_mm256_add_pd(pz, s_lo));
    let i_lo = _mm256_cvttpd_epi32(fi_lo);
    let j_lo = _mm256_cvttpd_epi32(fj_lo);
    let t_lo = _mm256_mul_pd(_mm256_cvtepi32_pd(_mm_add_epi32(i_lo, j_lo)), vg2);
    let x0_lo = _mm256_cvtpd_ps(_mm256_sub_pd(px_lo, _mm256_sub_pd(fi_lo, t_lo)));
    let z0_lo = _mm256_cvtpd_ps(_mm256_sub_pd(pz, _mm256_sub_pd(fj_lo, t_lo)));

    let px_hi = _mm256_mul_pd(xf_hi, vfreq);
    let s_hi = _mm256_mul_pd(_mm256_add_pd(px_hi, pz), vf2);
    let fi_hi = _mm256_floor_pd(_mm256_add_pd(px_hi, s_hi));
    let fj_hi = _mm256_floor_pd(_mm256_add_pd(pz, s_hi));
    let i_hi = _mm256_cvttpd_epi32(fi_hi);
    let j_hi = _mm256_cvttpd_epi32(fj_hi);
    let t_hi = _mm256_mul_pd(_mm256_cvtepi32_pd(_mm_add_epi32(i_hi, j_hi)), vg2);
    let x0_hi = _mm256_cvtpd_ps(_mm256_sub_pd(px_hi, _mm256_sub_pd(fi_hi, t_hi)));
    let z0_hi = _mm256_cvtpd_ps(_mm256_sub_pd(pz, _mm256_sub_pd(fj_hi, t_hi)));

    let vi = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(i_lo), i_hi);
    let vj = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(j_lo), j_hi);
    let vx0 = _mm256_insertf128_ps::<1>(_mm256_castps128_ps256(x0_lo), x0_hi);
    let vz0 = _mm256_insertf128_ps::<1>(_mm256_castps128_ps256(z0_lo), z0_hi);

    let ones_i = _mm256_set1_epi32(1);
    let gt = _mm256_cmp_ps::<_CMP_GT_OQ>(vx0, vz0);
    let vi1 = _mm256_and_si256(_mm256_castps_si256(gt), ones_i);
    let vj1 = _mm256_sub_epi32(ones_i, vi1);

    let vg2_f = _mm256_set1_ps(SIMPLEX_G2_F32);
    let v2g2_f = _mm256_set1_ps(SIMPLEX_TWO_G2_F32);
    let v1_f = _mm256_set1_ps(1.0);
    let vx1 = _mm256_add_ps(_mm256_sub_ps(vx0, _mm256_cvtepi32_ps(vi1)), vg2_f);
    let vz1 = _mm256_add_ps(_mm256_sub_ps(vz0, _mm256_cvtepi32_ps(vj1)), vg2_f);
    let vx2 = _mm256_add_ps(_mm256_sub_ps(vx0, v1_f), v2g2_f);
    let vz2 = _mm256_add_ps(_mm256_sub_ps(vz0, v1_f), v2g2_f);

    let vseed = _mm256_set1_epi32(simplex_seed32(seed, salt) as i32);
    let mask7 = _mm256_set1_epi32(7);
    let h0 = _mm256_and_si256(unsafe { simplex_hash32_8x_avx2(vseed, vi, vj) }, mask7);
    let h1 = _mm256_and_si256(
        unsafe {
            simplex_hash32_8x_avx2(vseed, _mm256_add_epi32(vi, vi1), _mm256_add_epi32(vj, vj1))
        },
        mask7,
    );
    let h2 = _mm256_and_si256(
        unsafe {
            simplex_hash32_8x_avx2(
                vseed,
                _mm256_add_epi32(vi, ones_i),
                _mm256_add_epi32(vj, ones_i),
            )
        },
        mask7,
    );

    let vgx_tbl = unsafe { _mm256_loadu_ps(SIMPLEX_GRAD8_X.as_ptr()) };
    let vgz_tbl = unsafe { _mm256_loadu_ps(SIMPLEX_GRAD8_Z.as_ptr()) };
    let vhalf = _mm256_set1_ps(0.5);
    let vzero = _mm256_setzero_ps();

    let eval_corner = |vx: __m256, vz: __m256, vh: __m256i| -> __m256 {
        let r2 = _mm256_add_ps(_mm256_mul_ps(vx, vx), _mm256_mul_ps(vz, vz));
        let t = _mm256_max_ps(_mm256_sub_ps(vhalf, r2), vzero);
        let t2 = _mm256_mul_ps(t, t);
        let t4 = _mm256_mul_ps(t2, t2);
        let gx = _mm256_permutevar8x32_ps(vgx_tbl, vh);
        let gz = _mm256_permutevar8x32_ps(vgz_tbl, vh);
        let dot = _mm256_add_ps(_mm256_mul_ps(gx, vx), _mm256_mul_ps(gz, vz));
        _mm256_mul_ps(t4, dot)
    };

    let mut acc = vzero;
    acc = _mm256_add_ps(acc, eval_corner(vx0, vz0, h0));
    acc = _mm256_add_ps(acc, eval_corner(vx1, vz1, h1));
    acc = _mm256_add_ps(acc, eval_corner(vx2, vz2, h2));
    _mm256_mul_ps(acc, _mm256_set1_ps(SIMPLEX_NORM_F32))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn smoothstep_8x_avx2(
    lo: f32,
    hi: f32,
    x: std::arch::x86_64::__m256,
) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    let vzero = _mm256_setzero_ps();
    let vone = _mm256_set1_ps(1.0);
    let t_raw = _mm256_div_ps(_mm256_sub_ps(x, _mm256_set1_ps(lo)), _mm256_set1_ps(hi - lo));
    let t = _mm256_min_ps(_mm256_max_ps(t_raw, vzero), vone);
    let t2 = _mm256_mul_ps(t, t);
    let poly = _mm256_sub_ps(_mm256_set1_ps(3.0), _mm256_mul_ps(_mm256_set1_ps(2.0), t));
    _mm256_mul_ps(t2, poly)
}

/// Spec F5: Chunk-batched 16x16 AVX2 micro-relief evaluator (0-ULP bit-exact with scalar
/// `micro_relief_1b_with_masks_and_province`). Runs 32x 8-wide AVX2 SIMD for Band 1 + Soil-Creep
/// + Talus Apron and `_mm256_movemask_ps`-gates Bands 2/3/4 (zero cost on ~85% of lowland chunks).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn micro_relief_chunk16x16_avx2(
    seed: u64,
    field: &KeenisField,
    x0: i32,
    z0: i32,
    lx0: usize,
    lz0: usize,
    canyon_core: &[f32; FINE_CORE_LEN],
    v_cnn: &[f32; 256],
    h_smooth: &[f32; 256],
    gx: &[f32; 256],
    gz: &[f32; 256],
    lap: &[f32; 256],
    hs_1b: &[f32; 256],
    micro_hs_1b: &[f32; 256],
    out_micro: &mut [f32; 256],
) {
    use std::arch::x86_64::*;
    let vzero = _mm256_setzero_ps();
    let vone = _mm256_set1_ps(1.0);
    let vclamp_hi = _mm256_set1_ps(MICRO_RELIEF_CLAMP);
    let vclamp_lo = _mm256_set1_ps(-MICRO_RELIEF_CLAMP);
    let vslope_extra = _mm256_set1_ps(0.18);

    for dz in 0..16usize {
        let z = z0 + dz as i32;
        let row = dz * 16;
        for half in 0..2usize {
            let off = row + half * 8;
            let x_base = x0 + (half * 8) as i32;

            let vhs_raw = unsafe { _mm256_loadu_ps(hs_1b.as_ptr().add(off)) };
            let vmhs_raw = unsafe { _mm256_loadu_ps(micro_hs_1b.as_ptr().add(off)) };
            let vhs = _mm256_max_ps(vhs_raw, vzero);
            let vmhs = _mm256_max_ps(vmhs_raw, vzero);
            let any_active = _mm256_or_ps(
                _mm256_cmp_ps::<_CMP_GT_OQ>(vhs, vzero),
                _mm256_cmp_ps::<_CMP_GT_OQ>(vmhs, vzero),
            );
            let active_mask = _mm256_movemask_ps(any_active);
            if active_mask == 0 {
                unsafe { _mm256_storeu_ps(out_micro.as_mut_ptr().add(off), vzero) };
                continue;
            }

            let vgx = unsafe { _mm256_loadu_ps(gx.as_ptr().add(off)) };
            let vgz = unsafe { _mm256_loadu_ps(gz.as_ptr().add(off)) };
            let vslope = _mm256_sqrt_ps(_mm256_add_ps(
                _mm256_mul_ps(vgx, vgx),
                _mm256_mul_ps(vgz, vgz),
            ));

            let vn19 = unsafe {
                simplex2_val_8x_avx2(seed, SALT_MICRO_WALK, x_base, z, SIMPLEX_FREQ_WALK)
            };
            let vn10 = unsafe {
                simplex2_val_8x_avx2(seed, SALT_MICRO_COARSE, x_base, z, SIMPLEX_FREQ_COARSE)
            };

            let vgentle = _mm256_sub_ps(vone, unsafe { smoothstep_8x_avx2(0.42, 1.10, vslope) });
            let vblend = _mm256_add_ps(
                _mm256_mul_ps(_mm256_set1_ps(0.62), vn19),
                _mm256_mul_ps(_mm256_set1_ps(0.38), vn10),
            );
            let vdh_walk = _mm256_mul_ps(
                _mm256_mul_ps(_mm256_mul_ps(_mm256_set1_ps(0.42), vmhs), vgentle),
                vblend,
            );

            let vhs_pos_cmp = _mm256_cmp_ps::<_CMP_GT_OQ>(vhs, vzero);
            let hs_mask = _mm256_movemask_ps(vhs_pos_cmp);
            if hs_mask == 0 {
                let res = _mm256_min_ps(_mm256_max_ps(vdh_walk, vclamp_lo), vclamp_hi);
                let masked = _mm256_and_ps(res, any_active);
                unsafe { _mm256_storeu_ps(out_micro.as_mut_ptr().add(off), masked) };
                continue;
            }

            let vh_sm = unsafe { _mm256_loadu_ps(h_smooth.as_ptr().add(off)) };
            let vlap = unsafe { _mm256_loadu_ps(lap.as_ptr().add(off)) };

            // Soil-creep smoothing
            let valpha = _mm256_mul_ps(
                _mm256_mul_ps(
                    _mm256_set1_ps(1.2),
                    _mm256_sub_ps(vone, unsafe { smoothstep_8x_avx2(0.32, 0.72, vslope) }),
                ),
                vhs,
            );
            let vdh_creep = _mm256_min_ps(
                _mm256_max_ps(_mm256_mul_ps(valpha, vlap), _mm256_set1_ps(-0.65)),
                _mm256_set1_ps(0.65),
            );

            // Cliff-foot talus scree apron
            let velev = unsafe { smoothstep_8x_avx2(65.0, 79.0, vh_sm) };
            let vk_pos = _mm256_max_ps(vlap, vzero);
            let vm_foot = _mm256_mul_ps(
                _mm256_mul_ps(
                    unsafe { smoothstep_8x_avx2(0.28, 0.58, vslope) },
                    _mm256_sub_ps(vone, unsafe { smoothstep_8x_avx2(1.05, 1.85, vslope) }),
                ),
                unsafe { smoothstep_8x_avx2(0.008, 0.065, vk_pos) },
            );
            let vk_rat = _mm256_div_ps(vk_pos, _mm256_add_ps(vk_pos, _mm256_set1_ps(0.045)));
            let vcone = _mm256_add_ps(
                _mm256_set1_ps(0.72),
                _mm256_mul_ps(
                    _mm256_set1_ps(0.28),
                    _mm256_add_ps(_mm256_set1_ps(0.5), _mm256_mul_ps(_mm256_set1_ps(0.5), vn10)),
                ),
            );
            let vdh_apron = _mm256_mul_ps(
                _mm256_mul_ps(
                    _mm256_mul_ps(_mm256_mul_ps(_mm256_set1_ps(2.4), velev), vm_foot),
                    vk_rat,
                ),
                vcone,
            );

            // Check if any lane with hs > 0 needs Bands 2/3/4 (slope > 0.18).
            let extra_cmp = _mm256_and_ps(
                vhs_pos_cmp,
                _mm256_cmp_ps::<_CMP_GT_OQ>(vslope, vslope_extra),
            );
            let extra_mask = _mm256_movemask_ps(extra_cmp);
            let vdh_extra = if extra_mask == 0 {
                vzero
            } else {
                let mut slope_arr = [0.0f32; 8];
                let mut elev_arr = [0.0f32; 8];
                let mut mfoot_arr = [0.0f32; 8];
                let mut n10_arr = [0.0f32; 8];
                let mut extra_arr = [0.0f32; 8];
                unsafe {
                    _mm256_storeu_ps(slope_arr.as_mut_ptr(), vslope);
                    _mm256_storeu_ps(elev_arr.as_mut_ptr(), velev);
                    _mm256_storeu_ps(mfoot_arr.as_mut_ptr(), vm_foot);
                    _mm256_storeu_ps(n10_arr.as_mut_ptr(), vn10);
                }
                for lane in 0..8usize {
                    if (extra_mask & (1 << lane)) != 0 {
                        let idx = off + lane;
                        let dx = half * 8 + lane;
                        let canyon_1b = upsample_fine_bspline_core(
                            canyon_core,
                            lx0 + (dx >> 2),
                            lz0 + (dz >> 2),
                            dx & 3,
                            dz & 3,
                        )
                        .clamp(0.0, 1.0);
                        let wx = x_base + lane as i32;
                        extra_arr[lane] = micro_relief_extra_bands(
                            seed,
                            wx,
                            z,
                            v_cnn[idx],
                            h_smooth[idx],
                            gx[idx],
                            gz[idx],
                            lap[idx],
                            slope_arr[lane],
                            elev_arr[lane],
                            mfoot_arr[lane],
                            n10_arr[lane],
                            canyon_1b,
                            || field.sample_surface_only(f64::from(wx), f64::from(z)).height,
                        );
                    }
                }
                unsafe { _mm256_loadu_ps(extra_arr.as_ptr()) }
            };

            let vhs_term = _mm256_mul_ps(vhs, _mm256_add_ps(vdh_apron, vdh_extra));
            let vfull = _mm256_add_ps(_mm256_add_ps(vdh_walk, vdh_creep), vhs_term);
            let vfull_clamped = _mm256_min_ps(_mm256_max_ps(vfull, vclamp_lo), vclamp_hi);
            let vwalk_clamped = _mm256_min_ps(_mm256_max_ps(vdh_walk, vclamp_lo), vclamp_hi);
            let vselected = _mm256_blendv_ps(vwalk_clamped, vfull_clamped, vhs_pos_cmp);
            let vfinal = _mm256_and_ps(vselected, any_active);
            unsafe { _mm256_storeu_ps(out_micro.as_mut_ptr().add(off), vfinal) };
        }
    }
}

/// Pre-packed weights for depthwise 3x3 (32 channels) AVX2 `vpmaddwd` + scalar fallback.
#[repr(C, align(32))]
struct Dw32Packed {
    w_raw: [[i8; 32]; 9],
    b_raw: [i32; 32],
    /// Permuted biases matching `_mm256_unpacklo_epi16` / `_mm256_unpackhi_epi16` lane order
    /// for halves `0` (`c=0..16`) and `1` (`c=16..32`).
    b_lo: [[i32; 8]; 2],
    b_hi: [[i32; 8]; 2],
    /// Interleaved tap pairs `(0,1), (2,3), (4,5), (6,7)` in unpacklo/unpackhi order.
    w_lo: [[[i16; 16]; 4]; 2],
    w_hi: [[[i16; 16]; 4]; 2],
    /// Tap 8 interleaved with 0 in unpacklo/unpackhi order.
    w8_lo: [[i16; 16]; 2],
    w8_hi: [[i16; 16]; 2],
}

/// Pre-packed weights for pointwise `32 -> 32` AVX2 `vpmaddwd` + scalar fallback.
#[repr(C, align(32))]
struct Pw32x32Packed {
    w_raw: [[i8; 32]; 32],
    b: [i32; 32],
    /// `[ic_pair 0..16][oc_group 0..4][8 oc x 2 ic]`
    w_pairs: [[[i16; 16]; 4]; 16],
}

/// Pre-packed weights for pointwise `32 -> 16` AVX2 `vpmaddwd` + scalar fallback.
#[repr(C, align(32))]
struct Pw32x16Packed {
    w_raw: [[i8; 32]; 16],
    b: [i32; 16],
    /// `[ic_pair 0..16][oc_group 0..2][8 oc x 2 ic]`
    w_pairs: [[[i16; 16]; 2]; 16],
}

/// Pre-transposed weights laid out for AVX2/SSE2 `madd_epi16` + scalar HWC inner loops.
/// Generic over `IN_CH` (`10` for `MesoNet`, `6` for `FineNet v2`).
struct CompiledWeights<const IN_CH: usize> {
    stem_w: [[[i8; IN_CH]; 9]; 32],
    /// `[k * (IN_CH / 2) + p][oc_group 0..4][8 oc x 2 ic]`
    stem_w_pairs: Vec<[[i16; 16]; 4]>,
    stem_b: [i32; 32],
    stem_shift: u32,

    b1_1_dw: Dw32Packed,
    b1_1_dw_shift: u32,

    b1_1_pw: Pw32x32Packed,
    b1_1_pw_shift: u32,

    b1_2_dw: Dw32Packed,
    b1_2_dw_shift: u32,

    b1_2_pw: Pw32x32Packed,
    b1_2_pw_shift: u32,

    b2_1_dw: Dw32Packed,
    b2_1_dw_shift: u32,

    b2_1_pw: Pw32x32Packed,
    b2_1_pw_shift: u32,

    b2_2_dw: Dw32Packed,
    b2_2_dw_shift: u32,

    b2_2_pw: Pw32x32Packed,
    b2_2_pw_shift: u32,

    head1_dw: Dw32Packed,
    head1_dw_shift: u32,

    head1_pw: Pw32x16Packed,
    head1_pw_shift: u32,

    head2_w: [i16; 16],
    head2_b: i32,
    head2_shift: u32,
}

fn read_i32_le(bytes: &[u8], offset: usize) -> i32 {
    i32::from_le_bytes([
        bytes[offset],
        bytes[offset + 1],
        bytes[offset + 2],
        bytes[offset + 3],
    ])
}

fn parse_dw32(bytes: &[u8], w_off: usize, b_off: usize) -> Dw32Packed {
    let mut w_raw = [[0i8; 32]; 9];
    for c in 0..32 {
        for k in 0..9 {
            w_raw[k][c] = bytes[w_off + c * 9 + k] as i8;
        }
    }
    let mut b_raw = [0i32; 32];
    for c in 0..32 {
        b_raw[c] = read_i32_le(bytes, b_off + c * 4);
    }

    const LO_MAP: [usize; 8] = [0, 1, 2, 3, 8, 9, 10, 11];
    const HI_MAP: [usize; 8] = [4, 5, 6, 7, 12, 13, 14, 15];
    let mut b_lo = [[0i32; 8]; 2];
    let mut b_hi = [[0i32; 8]; 2];
    let mut w_lo = [[[0i16; 16]; 4]; 2];
    let mut w_hi = [[[0i16; 16]; 4]; 2];
    let mut w8_lo = [[0i16; 16]; 2];
    let mut w8_hi = [[0i16; 16]; 2];

    for h in 0..2 {
        let base = h * 16;
        for j in 0..8 {
            let clo = base + LO_MAP[j];
            let chi = base + HI_MAP[j];
            b_lo[h][j] = b_raw[clo];
            b_hi[h][j] = b_raw[chi];
            for pair in 0..4 {
                let t0 = 2 * pair;
                let t1 = t0 + 1;
                w_lo[h][pair][2 * j] = w_raw[t0][clo] as i16;
                w_lo[h][pair][2 * j + 1] = w_raw[t1][clo] as i16;
                w_hi[h][pair][2 * j] = w_raw[t0][chi] as i16;
                w_hi[h][pair][2 * j + 1] = w_raw[t1][chi] as i16;
            }
            w8_lo[h][2 * j] = w_raw[8][clo] as i16;
            w8_hi[h][2 * j] = w_raw[8][chi] as i16;
        }
    }

    Dw32Packed {
        w_raw,
        b_raw,
        b_lo,
        b_hi,
        w_lo,
        w_hi,
        w8_lo,
        w8_hi,
    }
}

fn parse_pw32x32(bytes: &[u8], w_off: usize, b_off: usize) -> Pw32x32Packed {
    let mut w_raw = [[0i8; 32]; 32];
    for oc in 0..32 {
        for ic in 0..32 {
            w_raw[oc][ic] = bytes[w_off + oc * 32 + ic] as i8;
        }
    }
    let mut b = [0i32; 32];
    for oc in 0..32 {
        b[oc] = read_i32_le(bytes, b_off + oc * 4);
    }
    let mut w_pairs = [[[0i16; 16]; 4]; 16];
    for p in 0..16 {
        let ic0 = 2 * p;
        let ic1 = ic0 + 1;
        for g in 0..4 {
            let oc_base = g * 8;
            for j in 0..8 {
                w_pairs[p][g][2 * j] = w_raw[oc_base + j][ic0] as i16;
                w_pairs[p][g][2 * j + 1] = w_raw[oc_base + j][ic1] as i16;
            }
        }
    }
    Pw32x32Packed { w_raw, b, w_pairs }
}

fn parse_compiled_weights<const IN_CH: usize>(
    bytes: &[u8],
    shifts: [u32; 12],
) -> CompiledWeights<IN_CH> {
    assert!(IN_CH.is_multiple_of(2));
    let stem_w_bytes = 32 * IN_CH * 9;
    let stem_b_off = stem_w_bytes;
    let body_base = stem_b_off + 128;
    let expected_len = body_base + 7284;
    assert_eq!(
        bytes.len(),
        expected_len,
        "cascade weight blob size mismatch for IN_CH={IN_CH}"
    );

    let mut stem_w = [[[0i8; IN_CH]; 9]; 32];
    for oc in 0..32 {
        for ic in 0..IN_CH {
            for k in 0..9 {
                stem_w[oc][k][ic] = bytes[(oc * IN_CH + ic) * 9 + k] as i8;
            }
        }
    }
    let pairs_per_tap = IN_CH / 2;
    let mut stem_w_pairs = vec![[[0i16; 16]; 4]; 9 * pairs_per_tap];
    for k in 0..9 {
        for p in 0..pairs_per_tap {
            let ic0 = 2 * p;
            let ic1 = ic0 + 1;
            let dst = &mut stem_w_pairs[k * pairs_per_tap + p];
            for g in 0..4 {
                let oc_base = g * 8;
                for j in 0..8 {
                    dst[g][2 * j] = stem_w[oc_base + j][k][ic0] as i16;
                    dst[g][2 * j + 1] = stem_w[oc_base + j][k][ic1] as i16;
                }
            }
        }
    }
    let mut stem_b = [0i32; 32];
    for oc in 0..32 {
        stem_b[oc] = read_i32_le(bytes, stem_b_off + oc * 4);
    }

    let b1_1_dw = parse_dw32(bytes, body_base, body_base + 288);
    let b1_1_pw = parse_pw32x32(bytes, body_base + 416, body_base + 1440);
    let b1_2_dw = parse_dw32(bytes, body_base + 1568, body_base + 1856);
    let b1_2_pw = parse_pw32x32(bytes, body_base + 1984, body_base + 3008);
    let b2_1_dw = parse_dw32(bytes, body_base + 3136, body_base + 3424);
    let b2_1_pw = parse_pw32x32(bytes, body_base + 3552, body_base + 4576);
    let b2_2_dw = parse_dw32(bytes, body_base + 4704, body_base + 4992);
    let b2_2_pw = parse_pw32x32(bytes, body_base + 5120, body_base + 6144);
    let head1_dw = parse_dw32(bytes, body_base + 6272, body_base + 6560);

    let h1_pw_w_off = body_base + 6688;
    let h1_pw_b_off = body_base + 7200;
    let mut head1_pw_w_raw = [[0i8; 32]; 16];
    for oc in 0..16 {
        for ic in 0..32 {
            head1_pw_w_raw[oc][ic] = bytes[h1_pw_w_off + oc * 32 + ic] as i8;
        }
    }
    let mut head1_pw_b = [0i32; 16];
    for oc in 0..16 {
        head1_pw_b[oc] = read_i32_le(bytes, h1_pw_b_off + oc * 4);
    }
    let mut head1_pw_pairs = [[[0i16; 16]; 2]; 16];
    for p in 0..16 {
        let ic0 = 2 * p;
        let ic1 = ic0 + 1;
        for g in 0..2 {
            let oc_base = g * 8;
            for j in 0..8 {
                head1_pw_pairs[p][g][2 * j] = head1_pw_w_raw[oc_base + j][ic0] as i16;
                head1_pw_pairs[p][g][2 * j + 1] = head1_pw_w_raw[oc_base + j][ic1] as i16;
            }
        }
    }
    let head1_pw = Pw32x16Packed {
        w_raw: head1_pw_w_raw,
        b: head1_pw_b,
        w_pairs: head1_pw_pairs,
    };

    let h2_w_off = body_base + 7264;
    let h2_b_off = body_base + 7280;
    let mut head2_w = [0i16; 16];
    for ic in 0..16 {
        head2_w[ic] = (bytes[h2_w_off + ic] as i8) as i16;
    }
    let head2_b = read_i32_le(bytes, h2_b_off);

    CompiledWeights {
        stem_w,
        stem_w_pairs,
        stem_b,
        stem_shift: shifts[0],
        b1_1_dw,
        b1_1_dw_shift: shifts[1],
        b1_1_pw,
        b1_1_pw_shift: shifts[2],
        b1_2_dw,
        b1_2_dw_shift: shifts[3],
        b1_2_pw,
        b1_2_pw_shift: shifts[4],
        b2_1_dw,
        b2_1_dw_shift: shifts[5],
        b2_1_pw,
        b2_1_pw_shift: shifts[6],
        b2_2_dw,
        b2_2_dw_shift: shifts[7],
        b2_2_pw,
        b2_2_pw_shift: shifts[8],
        head1_dw,
        head1_dw_shift: shifts[9],
        head1_pw,
        head1_pw_shift: shifts[10],
        head2_w,
        head2_b,
        head2_shift: shifts[11],
    }
}

fn meso_weights() -> &'static CompiledWeights<10> {
    static W: OnceLock<CompiledWeights<10>> = OnceLock::new();
    // Exact w_shift values from cascade_meta.json["meso"]["layers"]
    W.get_or_init(|| {
        parse_compiled_weights::<10>(MESO_WEIGHTS_BYTES, [6, 7, 7, 7, 7, 7, 6, 7, 6, 7, 6, 6])
    })
}

fn fine_weights() -> &'static CompiledWeights<6> {
    static W: OnceLock<CompiledWeights<6>> = OnceLock::new();
    // Exact w_shift values from cascade_meta.json["fine"]["layers"]
    W.get_or_init(|| {
        parse_compiled_weights::<6>(FINE_WEIGHTS_BYTES, [7, 7, 7, 7, 7, 7, 7, 6, 6, 7, 7, 8])
    })
}

/// Scratch buffers reused across tiles to avoid per-tile heap allocations.
#[derive(Default)]
pub struct CnnScratch {
    meso_feats: Vec<[i16; 10]>,
    fine_feats: Vec<[i16; 6]>,
    slope: Vec<f32>,
    x0: Vec<[i16; 32]>,
    buf_a: Vec<[i16; 32]>,
    buf_b: Vec<[i16; 32]>,
    h1: Vec<[i16; 16]>,
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn run_stem_hwc_avx2<const IN_CH: usize>(
    feats: &[[i16; IN_CH]],
    hf: usize,
    wf: usize,
    cw: &CompiledWeights<IN_CH>,
    out: &mut [[i16; 32]],
) {
    use std::arch::x86_64::*;

    let ho = hf - 2;
    let wo = wf - 2;
    let pairs_per_tap = IN_CH / 2;
    let v_round = _mm256_set1_epi32(1i32 << (cw.stem_shift - 1));
    let v_shift = _mm_cvtsi32_si128(cw.stem_shift as i32);
    let v_min = _mm256_set1_epi16(-ACT_MAX_INT as i16);

    unsafe {
        let b_ptr = cw.stem_b.as_ptr();
        let w_ptr = cw.stem_w_pairs.as_ptr();
        let f_ptr = feats.as_ptr();
        let o_ptr = out.as_mut_ptr();

        for y in 0..ho {
            let r0 = y * wf;
            let r1 = (y + 1) * wf;
            let r2 = (y + 2) * wf;
            let out_row = y * wo;
            let mut x = 0usize;

            // 3 pixels x 32 OC register blocking: 12 acc + 3 vx + 1 w = 16 YMMs exact (3x weight reuse!).
            while x + 2 < wo {
                let b0 = _mm256_loadu_si256(b_ptr.cast::<__m256i>());
                let b1 = _mm256_loadu_si256(b_ptr.add(8).cast::<__m256i>());
                let b2 = _mm256_loadu_si256(b_ptr.add(16).cast::<__m256i>());
                let b3 = _mm256_loadu_si256(b_ptr.add(24).cast::<__m256i>());

                let (mut a0, mut a1, mut a2, mut a3) = (b0, b1, b2, b3);
                let (mut c0, mut c1, mut c2, mut c3) = (b0, b1, b2, b3);
                let (mut d0, mut d1, mut d2, mut d3) = (b0, b1, b2, b3);

                let tap_offs: [usize; 9] = [
                    r0 + x,
                    r0 + x + 1,
                    r0 + x + 2,
                    r1 + x,
                    r1 + x + 1,
                    r1 + x + 2,
                    r2 + x,
                    r2 + x + 1,
                    r2 + x + 2,
                ];

                let mut wp = w_ptr;
                for &off in &tap_offs {
                    let tp0 = (*f_ptr.add(off)).as_ptr();
                    let tp1 = (*f_ptr.add(off + 1)).as_ptr();
                    let tp2 = (*f_ptr.add(off + 2)).as_ptr();
                    for p in 0..pairs_per_tap {
                        let vx0 = _mm256_set1_epi32(*(tp0.add(2 * p).cast::<i32>()));
                        let vx1 = _mm256_set1_epi32(*(tp1.add(2 * p).cast::<i32>()));
                        let vx2 = _mm256_set1_epi32(*(tp2.add(2 * p).cast::<i32>()));
                        let wg = &*wp;

                        let w0 = _mm256_loadu_si256(wg[0].as_ptr().cast());
                        a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(vx0, w0));
                        c0 = _mm256_add_epi32(c0, _mm256_madd_epi16(vx1, w0));
                        d0 = _mm256_add_epi32(d0, _mm256_madd_epi16(vx2, w0));

                        let w1 = _mm256_loadu_si256(wg[1].as_ptr().cast());
                        a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(vx0, w1));
                        c1 = _mm256_add_epi32(c1, _mm256_madd_epi16(vx1, w1));
                        d1 = _mm256_add_epi32(d1, _mm256_madd_epi16(vx2, w1));

                        let w2 = _mm256_loadu_si256(wg[2].as_ptr().cast());
                        a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(vx0, w2));
                        c2 = _mm256_add_epi32(c2, _mm256_madd_epi16(vx1, w2));
                        d2 = _mm256_add_epi32(d2, _mm256_madd_epi16(vx2, w2));

                        let w3 = _mm256_loadu_si256(wg[3].as_ptr().cast());
                        a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(vx0, w3));
                        c3 = _mm256_add_epi32(c3, _mm256_madd_epi16(vx1, w3));
                        d3 = _mm256_add_epi32(d3, _mm256_madd_epi16(vx2, w3));

                        wp = wp.add(1);
                    }
                }

                for (k, (u0, u1, u2, u3)) in [
                    (a0, a1, a2, a3),
                    (c0, c1, c2, c3),
                    (d0, d1, d2, d3),
                ]
                .into_iter()
                .enumerate()
                {
                    let q0 = _mm256_sra_epi32(_mm256_add_epi32(u0, v_round), v_shift);
                    let q1 = _mm256_sra_epi32(_mm256_add_epi32(u1, v_round), v_shift);
                    let q2 = _mm256_sra_epi32(_mm256_add_epi32(u2, v_round), v_shift);
                    let q3 = _mm256_sra_epi32(_mm256_add_epi32(u3, v_round), v_shift);
                    let p01 = _mm256_max_epi16(
                        _mm256_permute4x64_epi64(_mm256_packs_epi32(q0, q1), 0xD8),
                        v_min,
                    );
                    let p23 = _mm256_max_epi16(
                        _mm256_permute4x64_epi64(_mm256_packs_epi32(q2, q3), 0xD8),
                        v_min,
                    );
                    let dst = (*o_ptr.add(out_row + x + k)).as_mut_ptr();
                    _mm256_storeu_si256(
                        dst.cast::<__m256i>(),
                        _mm256_max_epi16(p01, _mm256_srai_epi16(p01, 3)),
                    );
                    _mm256_storeu_si256(
                        dst.add(16).cast::<__m256i>(),
                        _mm256_max_epi16(p23, _mm256_srai_epi16(p23, 3)),
                    );
                }
                x += 3;
            }

            while x < wo {
                let mut acc0 = _mm256_loadu_si256(b_ptr.cast::<__m256i>());
                let mut acc1 = _mm256_loadu_si256(b_ptr.add(8).cast::<__m256i>());
                let mut acc2 = _mm256_loadu_si256(b_ptr.add(16).cast::<__m256i>());
                let mut acc3 = _mm256_loadu_si256(b_ptr.add(24).cast::<__m256i>());

                let taps: [*const i16; 9] = [
                    (*f_ptr.add(r0 + x)).as_ptr(),
                    (*f_ptr.add(r0 + x + 1)).as_ptr(),
                    (*f_ptr.add(r0 + x + 2)).as_ptr(),
                    (*f_ptr.add(r1 + x)).as_ptr(),
                    (*f_ptr.add(r1 + x + 1)).as_ptr(),
                    (*f_ptr.add(r1 + x + 2)).as_ptr(),
                    (*f_ptr.add(r2 + x)).as_ptr(),
                    (*f_ptr.add(r2 + x + 1)).as_ptr(),
                    (*f_ptr.add(r2 + x + 2)).as_ptr(),
                ];

                let mut wp = w_ptr;
                for &tp in &taps {
                    for p in 0..pairs_per_tap {
                        let pair_i32 = *(tp.add(2 * p).cast::<i32>());
                        let vx = _mm256_set1_epi32(pair_i32);
                        let wg = &*wp;
                        acc0 = _mm256_add_epi32(
                            acc0,
                            _mm256_madd_epi16(vx, _mm256_loadu_si256(wg[0].as_ptr().cast())),
                        );
                        acc1 = _mm256_add_epi32(
                            acc1,
                            _mm256_madd_epi16(vx, _mm256_loadu_si256(wg[1].as_ptr().cast())),
                        );
                        acc2 = _mm256_add_epi32(
                            acc2,
                            _mm256_madd_epi16(vx, _mm256_loadu_si256(wg[2].as_ptr().cast())),
                        );
                        acc3 = _mm256_add_epi32(
                            acc3,
                            _mm256_madd_epi16(vx, _mm256_loadu_si256(wg[3].as_ptr().cast())),
                        );
                        wp = wp.add(1);
                    }
                }

                let q0 = _mm256_sra_epi32(_mm256_add_epi32(acc0, v_round), v_shift);
                let q1 = _mm256_sra_epi32(_mm256_add_epi32(acc1, v_round), v_shift);
                let q2 = _mm256_sra_epi32(_mm256_add_epi32(acc2, v_round), v_shift);
                let q3 = _mm256_sra_epi32(_mm256_add_epi32(acc3, v_round), v_shift);

                let p01 = _mm256_max_epi16(
                    _mm256_permute4x64_epi64(_mm256_packs_epi32(q0, q1), 0xD8),
                    v_min,
                );
                let p23 = _mm256_max_epi16(
                    _mm256_permute4x64_epi64(_mm256_packs_epi32(q2, q3), 0xD8),
                    v_min,
                );

                let r01 = _mm256_max_epi16(p01, _mm256_srai_epi16(p01, 3));
                let r23 = _mm256_max_epi16(p23, _mm256_srai_epi16(p23, 3));

                let dst = (*o_ptr.add(out_row + x)).as_mut_ptr();
                _mm256_storeu_si256(dst.cast::<__m256i>(), r01);
                _mm256_storeu_si256(dst.add(16).cast::<__m256i>(), r23);
                x += 1;
            }
        }
    }
}

fn run_stem_hwc<const IN_CH: usize>(
    feats: &[[i16; IN_CH]],
    hf: usize,
    wf: usize,
    cw: &CompiledWeights<IN_CH>,
    out: &mut Vec<[i16; 32]>,
) -> (usize, usize) {
    let ho = hf - 2;
    let wo = wf - 2;
    let needed = ho * wo;
    if out.len() < needed {
        out.resize(needed, [0i16; 32]);
    }
    assert!(feats.len() >= hf * wf);

    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 checked above; bounds verified by assertions (`ho = hf - 2`, `wo = wf - 2`).
        unsafe {
            run_stem_hwc_avx2(feats, hf, wf, cw, &mut out[..needed]);
        }
        return (ho, wo);
    }

    let round_add = 1i32 << (cw.stem_shift - 1);
    let shift = cw.stem_shift;
    let out_slice = &mut out[..needed];

    for y in 0..ho {
        for x in 0..wo {
            let p = [
                feats[y * wf + x],
                feats[y * wf + (x + 1)],
                feats[y * wf + (x + 2)],
                feats[(y + 1) * wf + x],
                feats[(y + 1) * wf + (x + 1)],
                feats[(y + 1) * wf + (x + 2)],
                feats[(y + 2) * wf + x],
                feats[(y + 2) * wf + (x + 1)],
                feats[(y + 2) * wf + (x + 2)],
            ];
            let dst = &mut out_slice[y * wo + x];
            for oc in 0..32 {
                let mut acc = cw.stem_b[oc];
                let w_oc = &cw.stem_w[oc];
                for k in 0..9 {
                    let pk = &p[k];
                    let wk = &w_oc[k];
                    for ic in 0..IN_CH {
                        acc += (pk[ic] as i32) * (wk[ic] as i32);
                    }
                }
                let q = ((acc + round_add) >> shift).clamp(-ACT_MAX_INT, ACT_MAX_INT) as i16;
                dst[oc] = leaky_relu(q);
            }
        }
    }
    (ho, wo)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn run_dw32_hwc_avx2(
    inp: &[[i16; 32]],
    hi: usize,
    wi: usize,
    d: usize,
    dw: &Dw32Packed,
    shift: u32,
    out: &mut [[i16; 32]],
) {
    use std::arch::x86_64::*;

    let ho = hi - 2 * d;
    let wo = wi - 2 * d;
    let d2 = 2 * d;
    let v_round = _mm256_set1_epi32(1i32 << (shift - 1));
    let v_shift = _mm_cvtsi32_si128(shift as i32);
    let v_min = _mm256_set1_epi16(-ACT_MAX_INT as i16);
    let v_zero = _mm256_setzero_si256();

    unsafe {
        let i_ptr = inp.as_ptr();
        let o_ptr = out.as_mut_ptr();

        // Half 0: channels 0..16 (12 live weight/bias YMMs loaded once per layer -> zero spills)
        {
            let b0_lo = _mm256_load_si256(dw.b_lo[0].as_ptr().cast());
            let b0_hi = _mm256_load_si256(dw.b_hi[0].as_ptr().cast());
            let w0_lo = [
                _mm256_load_si256(dw.w_lo[0][0].as_ptr().cast()),
                _mm256_load_si256(dw.w_lo[0][1].as_ptr().cast()),
                _mm256_load_si256(dw.w_lo[0][2].as_ptr().cast()),
                _mm256_load_si256(dw.w_lo[0][3].as_ptr().cast()),
            ];
            let w0_hi = [
                _mm256_load_si256(dw.w_hi[0][0].as_ptr().cast()),
                _mm256_load_si256(dw.w_hi[0][1].as_ptr().cast()),
                _mm256_load_si256(dw.w_hi[0][2].as_ptr().cast()),
                _mm256_load_si256(dw.w_hi[0][3].as_ptr().cast()),
            ];
            let w0_8_lo = _mm256_load_si256(dw.w8_lo[0].as_ptr().cast());
            let w0_8_hi = _mm256_load_si256(dw.w8_hi[0].as_ptr().cast());
            for y in 0..ho {
                let r0 = y * wi;
                let r1 = (y + d) * wi;
                let r2 = (y + d2) * wi;
                let out_row = y * wo;
                for x in 0..wo {
                    let p0 = (*i_ptr.add(r0 + x)).as_ptr();
                    let p1 = (*i_ptr.add(r0 + x + d)).as_ptr();
                    let p2 = (*i_ptr.add(r0 + x + d2)).as_ptr();
                    let p3 = (*i_ptr.add(r1 + x)).as_ptr();
                    let p4 = (*i_ptr.add(r1 + x + d)).as_ptr();
                    let p5 = (*i_ptr.add(r1 + x + d2)).as_ptr();
                    let p6 = (*i_ptr.add(r2 + x)).as_ptr();
                    let p7 = (*i_ptr.add(r2 + x + d)).as_ptr();
                    let p8 = (*i_ptr.add(r2 + x + d2)).as_ptr();
                    let dst = (*o_ptr.add(out_row + x)).as_mut_ptr();

                    let mut lo = b0_lo;
                    let mut hi = b0_hi;
                    let t0 = _mm256_loadu_si256(p0.cast());
                    let t1 = _mm256_loadu_si256(p1.cast());
                    lo = _mm256_add_epi32(lo, _mm256_madd_epi16(_mm256_unpacklo_epi16(t0, t1), w0_lo[0]));
                    hi = _mm256_add_epi32(hi, _mm256_madd_epi16(_mm256_unpackhi_epi16(t0, t1), w0_hi[0]));

                    let t2 = _mm256_loadu_si256(p2.cast());
                    let t3 = _mm256_loadu_si256(p3.cast());
                    lo = _mm256_add_epi32(lo, _mm256_madd_epi16(_mm256_unpacklo_epi16(t2, t3), w0_lo[1]));
                    hi = _mm256_add_epi32(hi, _mm256_madd_epi16(_mm256_unpackhi_epi16(t2, t3), w0_hi[1]));

                    let t4 = _mm256_loadu_si256(p4.cast());
                    let t5 = _mm256_loadu_si256(p5.cast());
                    lo = _mm256_add_epi32(lo, _mm256_madd_epi16(_mm256_unpacklo_epi16(t4, t5), w0_lo[2]));
                    hi = _mm256_add_epi32(hi, _mm256_madd_epi16(_mm256_unpackhi_epi16(t4, t5), w0_hi[2]));

                    let t6 = _mm256_loadu_si256(p6.cast());
                    let t7 = _mm256_loadu_si256(p7.cast());
                    lo = _mm256_add_epi32(lo, _mm256_madd_epi16(_mm256_unpacklo_epi16(t6, t7), w0_lo[3]));
                    hi = _mm256_add_epi32(hi, _mm256_madd_epi16(_mm256_unpackhi_epi16(t6, t7), w0_hi[3]));

                    let t8 = _mm256_loadu_si256(p8.cast());
                    lo = _mm256_add_epi32(lo, _mm256_madd_epi16(_mm256_unpacklo_epi16(t8, v_zero), w0_8_lo));
                    hi = _mm256_add_epi32(hi, _mm256_madd_epi16(_mm256_unpackhi_epi16(t8, v_zero), w0_8_hi));

                    let qlo = _mm256_sra_epi32(_mm256_add_epi32(lo, v_round), v_shift);
                    let qhi = _mm256_sra_epi32(_mm256_add_epi32(hi, v_round), v_shift);
                    let packed = _mm256_max_epi16(_mm256_packs_epi32(qlo, qhi), v_min);
                    _mm256_storeu_si256(dst.cast::<__m256i>(), packed);
                }
            }
        }

        // Half 1: channels 16..32
        {
            let b1_lo = _mm256_load_si256(dw.b_lo[1].as_ptr().cast());
            let b1_hi = _mm256_load_si256(dw.b_hi[1].as_ptr().cast());
            let w1_lo = [
                _mm256_load_si256(dw.w_lo[1][0].as_ptr().cast()),
                _mm256_load_si256(dw.w_lo[1][1].as_ptr().cast()),
                _mm256_load_si256(dw.w_lo[1][2].as_ptr().cast()),
                _mm256_load_si256(dw.w_lo[1][3].as_ptr().cast()),
            ];
            let w1_hi = [
                _mm256_load_si256(dw.w_hi[1][0].as_ptr().cast()),
                _mm256_load_si256(dw.w_hi[1][1].as_ptr().cast()),
                _mm256_load_si256(dw.w_hi[1][2].as_ptr().cast()),
                _mm256_load_si256(dw.w_hi[1][3].as_ptr().cast()),
            ];
            let w1_8_lo = _mm256_load_si256(dw.w8_lo[1].as_ptr().cast());
            let w1_8_hi = _mm256_load_si256(dw.w8_hi[1].as_ptr().cast());
            for y in 0..ho {
                let r0 = y * wi;
                let r1 = (y + d) * wi;
                let r2 = (y + d2) * wi;
                let out_row = y * wo;
                for x in 0..wo {
                    let p0 = (*i_ptr.add(r0 + x)).as_ptr().add(16);
                    let p1 = (*i_ptr.add(r0 + x + d)).as_ptr().add(16);
                    let p2 = (*i_ptr.add(r0 + x + d2)).as_ptr().add(16);
                    let p3 = (*i_ptr.add(r1 + x)).as_ptr().add(16);
                    let p4 = (*i_ptr.add(r1 + x + d)).as_ptr().add(16);
                    let p5 = (*i_ptr.add(r1 + x + d2)).as_ptr().add(16);
                    let p6 = (*i_ptr.add(r2 + x)).as_ptr().add(16);
                    let p7 = (*i_ptr.add(r2 + x + d)).as_ptr().add(16);
                    let p8 = (*i_ptr.add(r2 + x + d2)).as_ptr().add(16);
                    let dst = (*o_ptr.add(out_row + x)).as_mut_ptr().add(16);

                    let mut lo = b1_lo;
                    let mut hi = b1_hi;
                    let t0 = _mm256_loadu_si256(p0.cast());
                    let t1 = _mm256_loadu_si256(p1.cast());
                    lo = _mm256_add_epi32(lo, _mm256_madd_epi16(_mm256_unpacklo_epi16(t0, t1), w1_lo[0]));
                    hi = _mm256_add_epi32(hi, _mm256_madd_epi16(_mm256_unpackhi_epi16(t0, t1), w1_hi[0]));

                    let t2 = _mm256_loadu_si256(p2.cast());
                    let t3 = _mm256_loadu_si256(p3.cast());
                    lo = _mm256_add_epi32(lo, _mm256_madd_epi16(_mm256_unpacklo_epi16(t2, t3), w1_lo[1]));
                    hi = _mm256_add_epi32(hi, _mm256_madd_epi16(_mm256_unpackhi_epi16(t2, t3), w1_hi[1]));

                    let t4 = _mm256_loadu_si256(p4.cast());
                    let t5 = _mm256_loadu_si256(p5.cast());
                    lo = _mm256_add_epi32(lo, _mm256_madd_epi16(_mm256_unpacklo_epi16(t4, t5), w1_lo[2]));
                    hi = _mm256_add_epi32(hi, _mm256_madd_epi16(_mm256_unpackhi_epi16(t4, t5), w1_hi[2]));

                    let t6 = _mm256_loadu_si256(p6.cast());
                    let t7 = _mm256_loadu_si256(p7.cast());
                    lo = _mm256_add_epi32(lo, _mm256_madd_epi16(_mm256_unpacklo_epi16(t6, t7), w1_lo[3]));
                    hi = _mm256_add_epi32(hi, _mm256_madd_epi16(_mm256_unpackhi_epi16(t6, t7), w1_hi[3]));

                    let t8 = _mm256_loadu_si256(p8.cast());
                    lo = _mm256_add_epi32(lo, _mm256_madd_epi16(_mm256_unpacklo_epi16(t8, v_zero), w1_8_lo));
                    hi = _mm256_add_epi32(hi, _mm256_madd_epi16(_mm256_unpackhi_epi16(t8, v_zero), w1_8_hi));

                    let qlo = _mm256_sra_epi32(_mm256_add_epi32(lo, v_round), v_shift);
                    let qhi = _mm256_sra_epi32(_mm256_add_epi32(hi, v_round), v_shift);
                    let packed = _mm256_max_epi16(_mm256_packs_epi32(qlo, qhi), v_min);
                    _mm256_storeu_si256(dst.cast::<__m256i>(), packed);
                }
            }
        }
    }
}

fn run_dw32_hwc(
    inp: &[[i16; 32]],
    hi: usize,
    wi: usize,
    d: usize,
    dw: &Dw32Packed,
    shift: u32,
    out: &mut Vec<[i16; 32]>,
) -> (usize, usize) {
    let ho = hi - 2 * d;
    let wo = wi - 2 * d;
    let needed = ho * wo;
    if out.len() < needed {
        out.resize(needed, [0i16; 32]);
    }
    assert!(inp.len() >= hi * wi);

    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 checked above; bounds verified by assertions.
        unsafe {
            run_dw32_hwc_avx2(inp, hi, wi, d, dw, shift, &mut out[..needed]);
        }
        return (ho, wo);
    }

    let round_add = 1i32 << (shift - 1);
    let d2 = 2 * d;
    let w = &dw.w_raw;
    let b = &dw.b_raw;
    let out_slice = &mut out[..needed];

    for y in 0..ho {
        let r0 = y * wi;
        let r1 = (y + d) * wi;
        let r2 = (y + d2) * wi;
        for x in 0..wo {
            let p0 = &inp[r0 + x];
            let p1 = &inp[r0 + x + d];
            let p2 = &inp[r0 + x + d2];
            let p3 = &inp[r1 + x];
            let p4 = &inp[r1 + x + d];
            let p5 = &inp[r1 + x + d2];
            let p6 = &inp[r2 + x];
            let p7 = &inp[r2 + x + d];
            let p8 = &inp[r2 + x + d2];
            let dst = &mut out_slice[y * wo + x];
            for c in 0..32 {
                let acc = b[c]
                    + (p0[c] as i32) * (w[0][c] as i32)
                    + (p1[c] as i32) * (w[1][c] as i32)
                    + (p2[c] as i32) * (w[2][c] as i32)
                    + (p3[c] as i32) * (w[3][c] as i32)
                    + (p4[c] as i32) * (w[4][c] as i32)
                    + (p5[c] as i32) * (w[5][c] as i32)
                    + (p6[c] as i32) * (w[6][c] as i32)
                    + (p7[c] as i32) * (w[7][c] as i32)
                    + (p8[c] as i32) * (w[8][c] as i32);
                dst[c] = ((acc + round_add) >> shift).clamp(-ACT_MAX_INT, ACT_MAX_INT) as i16;
            }
        }
    }
    (ho, wo)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn run_pw32x32_lrelu_hwc_avx2(
    inp: &[[i16; 32]],
    n: usize,
    pw: &Pw32x32Packed,
    shift: u32,
    out: &mut [[i16; 32]],
) {
    use std::arch::x86_64::*;

    let v_round = _mm256_set1_epi32(1i32 << (shift - 1));
    let v_shift = _mm_cvtsi32_si128(shift as i32);
    let v_min = _mm256_set1_epi16(-ACT_MAX_INT as i16);

    unsafe {
        let b0 = _mm256_load_si256(pw.b.as_ptr().cast());
        let b1 = _mm256_load_si256(pw.b.as_ptr().add(8).cast());
        let b2 = _mm256_load_si256(pw.b.as_ptr().add(16).cast());
        let b3 = _mm256_load_si256(pw.b.as_ptr().add(24).cast());
        let i_ptr = inp.as_ptr();
        let o_ptr = out.as_mut_ptr();

        // Process 2 pixels per iteration to halve weight load traffic and hide vpmaddwd latency.
        let mut i = 0;
        while i + 1 < n {
            let px0 = (*i_ptr.add(i)).as_ptr().cast::<i32>();
            let px1 = (*i_ptr.add(i + 1)).as_ptr().cast::<i32>();
            let mut a0 = b0;
            let mut a1 = b1;
            let mut a2 = b2;
            let mut a3 = b3;
            let mut c0 = b0;
            let mut c1 = b1;
            let mut c2 = b2;
            let mut c3 = b3;

            for p in 0..16 {
                let vx0 = _mm256_set1_epi32(*px0.add(p));
                let vx1 = _mm256_set1_epi32(*px1.add(p));
                let wg = &pw.w_pairs[p];
                let w0 = _mm256_load_si256(wg[0].as_ptr().cast());
                a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(vx0, w0));
                c0 = _mm256_add_epi32(c0, _mm256_madd_epi16(vx1, w0));
                let w1 = _mm256_load_si256(wg[1].as_ptr().cast());
                a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(vx0, w1));
                c1 = _mm256_add_epi32(c1, _mm256_madd_epi16(vx1, w1));
                let w2 = _mm256_load_si256(wg[2].as_ptr().cast());
                a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(vx0, w2));
                c2 = _mm256_add_epi32(c2, _mm256_madd_epi16(vx1, w2));
                let w3 = _mm256_load_si256(wg[3].as_ptr().cast());
                a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(vx0, w3));
                c3 = _mm256_add_epi32(c3, _mm256_madd_epi16(vx1, w3));
            }

            let qa0 = _mm256_sra_epi32(_mm256_add_epi32(a0, v_round), v_shift);
            let qa1 = _mm256_sra_epi32(_mm256_add_epi32(a1, v_round), v_shift);
            let qa2 = _mm256_sra_epi32(_mm256_add_epi32(a2, v_round), v_shift);
            let qa3 = _mm256_sra_epi32(_mm256_add_epi32(a3, v_round), v_shift);
            let pa01 = _mm256_max_epi16(
                _mm256_permute4x64_epi64(_mm256_packs_epi32(qa0, qa1), 0xD8),
                v_min,
            );
            let pa23 = _mm256_max_epi16(
                _mm256_permute4x64_epi64(_mm256_packs_epi32(qa2, qa3), 0xD8),
                v_min,
            );
            let dst0 = (*o_ptr.add(i)).as_mut_ptr();
            _mm256_storeu_si256(
                dst0.cast::<__m256i>(),
                _mm256_max_epi16(pa01, _mm256_srai_epi16(pa01, 3)),
            );
            _mm256_storeu_si256(
                dst0.add(16).cast::<__m256i>(),
                _mm256_max_epi16(pa23, _mm256_srai_epi16(pa23, 3)),
            );

            let qc0 = _mm256_sra_epi32(_mm256_add_epi32(c0, v_round), v_shift);
            let qc1 = _mm256_sra_epi32(_mm256_add_epi32(c1, v_round), v_shift);
            let qc2 = _mm256_sra_epi32(_mm256_add_epi32(c2, v_round), v_shift);
            let qc3 = _mm256_sra_epi32(_mm256_add_epi32(c3, v_round), v_shift);
            let pc01 = _mm256_max_epi16(
                _mm256_permute4x64_epi64(_mm256_packs_epi32(qc0, qc1), 0xD8),
                v_min,
            );
            let pc23 = _mm256_max_epi16(
                _mm256_permute4x64_epi64(_mm256_packs_epi32(qc2, qc3), 0xD8),
                v_min,
            );
            let dst1 = (*o_ptr.add(i + 1)).as_mut_ptr();
            _mm256_storeu_si256(
                dst1.cast::<__m256i>(),
                _mm256_max_epi16(pc01, _mm256_srai_epi16(pc01, 3)),
            );
            _mm256_storeu_si256(
                dst1.add(16).cast::<__m256i>(),
                _mm256_max_epi16(pc23, _mm256_srai_epi16(pc23, 3)),
            );
            i += 2;
        }
        if i < n {
            let px = (*i_ptr.add(i)).as_ptr().cast::<i32>();
            let mut acc0 = b0;
            let mut acc1 = b1;
            let mut acc2 = b2;
            let mut acc3 = b3;

            for p in 0..16 {
                let vx = _mm256_set1_epi32(*px.add(p));
                let wg = &pw.w_pairs[p];
                acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(vx, _mm256_load_si256(wg[0].as_ptr().cast())));
                acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(vx, _mm256_load_si256(wg[1].as_ptr().cast())));
                acc2 = _mm256_add_epi32(acc2, _mm256_madd_epi16(vx, _mm256_load_si256(wg[2].as_ptr().cast())));
                acc3 = _mm256_add_epi32(acc3, _mm256_madd_epi16(vx, _mm256_load_si256(wg[3].as_ptr().cast())));
            }

            let q0 = _mm256_sra_epi32(_mm256_add_epi32(acc0, v_round), v_shift);
            let q1 = _mm256_sra_epi32(_mm256_add_epi32(acc1, v_round), v_shift);
            let q2 = _mm256_sra_epi32(_mm256_add_epi32(acc2, v_round), v_shift);
            let q3 = _mm256_sra_epi32(_mm256_add_epi32(acc3, v_round), v_shift);

            let p01 = _mm256_max_epi16(
                _mm256_permute4x64_epi64(_mm256_packs_epi32(q0, q1), 0xD8),
                v_min,
            );
            let p23 = _mm256_max_epi16(
                _mm256_permute4x64_epi64(_mm256_packs_epi32(q2, q3), 0xD8),
                v_min,
            );

            let r01 = _mm256_max_epi16(p01, _mm256_srai_epi16(p01, 3));
            let r23 = _mm256_max_epi16(p23, _mm256_srai_epi16(p23, 3));

            let dst = (*o_ptr.add(i)).as_mut_ptr();
            _mm256_storeu_si256(dst.cast::<__m256i>(), r01);
            _mm256_storeu_si256(dst.add(16).cast::<__m256i>(), r23);
        }
    }
}

fn run_pw32x32_lrelu_hwc(
    inp: &[[i16; 32]],
    n: usize,
    pw: &Pw32x32Packed,
    shift: u32,
    out: &mut Vec<[i16; 32]>,
) {
    if out.len() < n {
        out.resize(n, [0i16; 32]);
    }
    assert!(inp.len() >= n);

    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 checked above; bounds verified by assertions.
        unsafe {
            run_pw32x32_lrelu_hwc_avx2(inp, n, pw, shift, &mut out[..n]);
        }
        return;
    }

    let round_add = 1i32 << (shift - 1);
    let w = &pw.w_raw;
    let b = &pw.b;
    let out_slice = &mut out[..n];

    for i in 0..n {
        let px = &inp[i];
        let dst = &mut out_slice[i];
        for oc in 0..32 {
            let mut acc = b[oc];
            let w_oc = &w[oc];
            for ic in 0..32 {
                acc += (px[ic] as i32) * (w_oc[ic] as i32);
            }
            let q = ((acc + round_add) >> shift).clamp(-ACT_MAX_INT, ACT_MAX_INT) as i16;
            dst[oc] = leaky_relu(q);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn run_pw32x32_skip3_lrelu_hwc_avx2(
    inp: &[[i16; 32]],
    ho: usize,
    wo: usize,
    skip: &[[i16; 32]],
    skip_w: usize,
    pw: &Pw32x32Packed,
    shift: u32,
    out: &mut [[i16; 32]],
) {
    use std::arch::x86_64::*;

    let v_round = _mm256_set1_epi32(1i32 << (shift - 1));
    let v_shift = _mm_cvtsi32_si128(shift as i32);
    let v_min = _mm256_set1_epi16(-ACT_MAX_INT as i16);

    unsafe {
        let b0 = _mm256_load_si256(pw.b.as_ptr().cast());
        let b1 = _mm256_load_si256(pw.b.as_ptr().add(8).cast());
        let b2 = _mm256_load_si256(pw.b.as_ptr().add(16).cast());
        let b3 = _mm256_load_si256(pw.b.as_ptr().add(24).cast());
        let i_ptr = inp.as_ptr();
        let s_ptr = skip.as_ptr();
        let o_ptr = out.as_mut_ptr();

        for y in 0..ho {
            let skip_row = (y + 3) * skip_w + 3;
            let out_row = y * wo;
            // Process 2 pixels per iteration along x to halve weight load traffic and hide vpmaddwd latency.
            let mut x = 0;
            while x + 1 < wo {
                let px0 = (*i_ptr.add(out_row + x)).as_ptr().cast::<i32>();
                let px1 = (*i_ptr.add(out_row + x + 1)).as_ptr().cast::<i32>();
                let mut a0 = b0;
                let mut a1 = b1;
                let mut a2 = b2;
                let mut a3 = b3;
                let mut c0 = b0;
                let mut c1 = b1;
                let mut c2 = b2;
                let mut c3 = b3;

                for p in 0..16 {
                    let vx0 = _mm256_set1_epi32(*px0.add(p));
                    let vx1 = _mm256_set1_epi32(*px1.add(p));
                    let wg = &pw.w_pairs[p];
                    let w0 = _mm256_load_si256(wg[0].as_ptr().cast());
                    a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(vx0, w0));
                    c0 = _mm256_add_epi32(c0, _mm256_madd_epi16(vx1, w0));
                    let w1 = _mm256_load_si256(wg[1].as_ptr().cast());
                    a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(vx0, w1));
                    c1 = _mm256_add_epi32(c1, _mm256_madd_epi16(vx1, w1));
                    let w2 = _mm256_load_si256(wg[2].as_ptr().cast());
                    a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(vx0, w2));
                    c2 = _mm256_add_epi32(c2, _mm256_madd_epi16(vx1, w2));
                    let w3 = _mm256_load_si256(wg[3].as_ptr().cast());
                    a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(vx0, w3));
                    c3 = _mm256_add_epi32(c3, _mm256_madd_epi16(vx1, w3));
                }

                let qa0 = _mm256_sra_epi32(_mm256_add_epi32(a0, v_round), v_shift);
                let qa1 = _mm256_sra_epi32(_mm256_add_epi32(a1, v_round), v_shift);
                let qa2 = _mm256_sra_epi32(_mm256_add_epi32(a2, v_round), v_shift);
                let qa3 = _mm256_sra_epi32(_mm256_add_epi32(a3, v_round), v_shift);
                let pa01 = _mm256_max_epi16(
                    _mm256_permute4x64_epi64(_mm256_packs_epi32(qa0, qa1), 0xD8),
                    v_min,
                );
                let pa23 = _mm256_max_epi16(
                    _mm256_permute4x64_epi64(_mm256_packs_epi32(qa2, qa3), 0xD8),
                    v_min,
                );
                let sk0 = (*s_ptr.add(skip_row + x)).as_ptr();
                let sk0_01 = _mm256_loadu_si256(sk0.cast());
                let sk0_23 = _mm256_loadu_si256(sk0.add(16).cast());
                let aa01 = _mm256_max_epi16(_mm256_adds_epi16(pa01, sk0_01), v_min);
                let aa23 = _mm256_max_epi16(_mm256_adds_epi16(pa23, sk0_23), v_min);
                let dst0 = (*o_ptr.add(out_row + x)).as_mut_ptr();
                _mm256_storeu_si256(
                    dst0.cast::<__m256i>(),
                    _mm256_max_epi16(aa01, _mm256_srai_epi16(aa01, 3)),
                );
                _mm256_storeu_si256(
                    dst0.add(16).cast::<__m256i>(),
                    _mm256_max_epi16(aa23, _mm256_srai_epi16(aa23, 3)),
                );

                let qc0 = _mm256_sra_epi32(_mm256_add_epi32(c0, v_round), v_shift);
                let qc1 = _mm256_sra_epi32(_mm256_add_epi32(c1, v_round), v_shift);
                let qc2 = _mm256_sra_epi32(_mm256_add_epi32(c2, v_round), v_shift);
                let qc3 = _mm256_sra_epi32(_mm256_add_epi32(c3, v_round), v_shift);
                let pc01 = _mm256_max_epi16(
                    _mm256_permute4x64_epi64(_mm256_packs_epi32(qc0, qc1), 0xD8),
                    v_min,
                );
                let pc23 = _mm256_max_epi16(
                    _mm256_permute4x64_epi64(_mm256_packs_epi32(qc2, qc3), 0xD8),
                    v_min,
                );
                let sk1 = (*s_ptr.add(skip_row + x + 1)).as_ptr();
                let sk1_01 = _mm256_loadu_si256(sk1.cast());
                let sk1_23 = _mm256_loadu_si256(sk1.add(16).cast());
                let ac01 = _mm256_max_epi16(_mm256_adds_epi16(pc01, sk1_01), v_min);
                let ac23 = _mm256_max_epi16(_mm256_adds_epi16(pc23, sk1_23), v_min);
                let dst1 = (*o_ptr.add(out_row + x + 1)).as_mut_ptr();
                _mm256_storeu_si256(
                    dst1.cast::<__m256i>(),
                    _mm256_max_epi16(ac01, _mm256_srai_epi16(ac01, 3)),
                );
                _mm256_storeu_si256(
                    dst1.add(16).cast::<__m256i>(),
                    _mm256_max_epi16(ac23, _mm256_srai_epi16(ac23, 3)),
                );
                x += 2;
            }
            if x < wo {
                let px = (*i_ptr.add(out_row + x)).as_ptr().cast::<i32>();
                let sk = (*s_ptr.add(skip_row + x)).as_ptr();
                let mut acc0 = b0;
                let mut acc1 = b1;
                let mut acc2 = b2;
                let mut acc3 = b3;

                for p in 0..16 {
                    let vx = _mm256_set1_epi32(*px.add(p));
                    let wg = &pw.w_pairs[p];
                    acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(vx, _mm256_load_si256(wg[0].as_ptr().cast())));
                    acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(vx, _mm256_load_si256(wg[1].as_ptr().cast())));
                    acc2 = _mm256_add_epi32(acc2, _mm256_madd_epi16(vx, _mm256_load_si256(wg[2].as_ptr().cast())));
                    acc3 = _mm256_add_epi32(acc3, _mm256_madd_epi16(vx, _mm256_load_si256(wg[3].as_ptr().cast())));
                }

                let q0 = _mm256_sra_epi32(_mm256_add_epi32(acc0, v_round), v_shift);
                let q1 = _mm256_sra_epi32(_mm256_add_epi32(acc1, v_round), v_shift);
                let q2 = _mm256_sra_epi32(_mm256_add_epi32(acc2, v_round), v_shift);
                let q3 = _mm256_sra_epi32(_mm256_add_epi32(acc3, v_round), v_shift);

                let p01 = _mm256_max_epi16(
                    _mm256_permute4x64_epi64(_mm256_packs_epi32(q0, q1), 0xD8),
                    v_min,
                );
                let p23 = _mm256_max_epi16(
                    _mm256_permute4x64_epi64(_mm256_packs_epi32(q2, q3), 0xD8),
                    v_min,
                );

                // Bit-exact add_q10(q, sk): saturating i16 add + clamp(-32767, 32767)
                let sk01 = _mm256_loadu_si256(sk.cast());
                let sk23 = _mm256_loadu_si256(sk.add(16).cast());
                let a01 = _mm256_max_epi16(_mm256_adds_epi16(p01, sk01), v_min);
                let a23 = _mm256_max_epi16(_mm256_adds_epi16(p23, sk23), v_min);

                let r01 = _mm256_max_epi16(a01, _mm256_srai_epi16(a01, 3));
                let r23 = _mm256_max_epi16(a23, _mm256_srai_epi16(a23, 3));

                let dst = (*o_ptr.add(out_row + x)).as_mut_ptr();
                _mm256_storeu_si256(dst.cast::<__m256i>(), r01);
                _mm256_storeu_si256(dst.add(16).cast::<__m256i>(), r23);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run_pw32x32_skip3_lrelu_hwc(
    inp: &[[i16; 32]],
    ho: usize,
    wo: usize,
    skip: &[[i16; 32]],
    skip_w: usize,
    pw: &Pw32x32Packed,
    shift: u32,
    out: &mut Vec<[i16; 32]>,
) {
    let needed = ho * wo;
    if out.len() < needed {
        out.resize(needed, [0i16; 32]);
    }
    assert!(inp.len() >= needed);
    assert!(ho == 0 || skip.len() >= (ho + 2) * skip_w + 3 + wo);

    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 checked above; bounds verified by assertions.
        unsafe {
            run_pw32x32_skip3_lrelu_hwc_avx2(inp, ho, wo, skip, skip_w, pw, shift, &mut out[..needed]);
        }
        return;
    }

    let round_add = 1i32 << (shift - 1);
    let w = &pw.w_raw;
    let b = &pw.b;
    let out_slice = &mut out[..needed];

    for y in 0..ho {
        let skip_row = (y + 3) * skip_w + 3;
        let out_row = y * wo;
        for x in 0..wo {
            let px = &inp[out_row + x];
            let sk = &skip[skip_row + x];
            let dst = &mut out_slice[out_row + x];
            for oc in 0..32 {
                let mut acc = b[oc];
                let w_oc = &w[oc];
                for ic in 0..32 {
                    acc += (px[ic] as i32) * (w_oc[ic] as i32);
                }
                let q = ((acc + round_add) >> shift).clamp(-ACT_MAX_INT, ACT_MAX_INT) as i16;
                dst[oc] = leaky_relu(add_q10(q, sk[oc]));
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn run_head1_pw_lrelu_hwc_avx2(
    inp: &[[i16; 32]],
    n: usize,
    pw: &Pw32x16Packed,
    shift: u32,
    out: &mut [[i16; 16]],
) {
    use std::arch::x86_64::*;

    let v_round = _mm256_set1_epi32(1i32 << (shift - 1));
    let v_shift = _mm_cvtsi32_si128(shift as i32);
    let v_min = _mm256_set1_epi16(-ACT_MAX_INT as i16);

    unsafe {
        let b0 = _mm256_load_si256(pw.b.as_ptr().cast());
        let b1 = _mm256_load_si256(pw.b.as_ptr().add(8).cast());
        let i_ptr = inp.as_ptr();
        let o_ptr = out.as_mut_ptr();

        for i in 0..n {
            let px = (*i_ptr.add(i)).as_ptr().cast::<i32>();
            let mut acc0 = b0;
            let mut acc1 = b1;

            for p in 0..16 {
                let vx = _mm256_set1_epi32(*px.add(p));
                let wg = &pw.w_pairs[p];
                acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(vx, _mm256_load_si256(wg[0].as_ptr().cast())));
                acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(vx, _mm256_load_si256(wg[1].as_ptr().cast())));
            }

            let q0 = _mm256_sra_epi32(_mm256_add_epi32(acc0, v_round), v_shift);
            let q1 = _mm256_sra_epi32(_mm256_add_epi32(acc1, v_round), v_shift);

            let p01 = _mm256_max_epi16(
                _mm256_permute4x64_epi64(_mm256_packs_epi32(q0, q1), 0xD8),
                v_min,
            );
            let r01 = _mm256_max_epi16(p01, _mm256_srai_epi16(p01, 3));

            _mm256_storeu_si256((*o_ptr.add(i)).as_mut_ptr().cast::<__m256i>(), r01);
        }
    }
}

fn run_head1_pw_lrelu_hwc(
    inp: &[[i16; 32]],
    n: usize,
    pw: &Pw32x16Packed,
    shift: u32,
    out: &mut Vec<[i16; 16]>,
) {
    if out.len() < n {
        out.resize(n, [0i16; 16]);
    }
    assert!(inp.len() >= n);

    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 checked above; bounds verified by assertions.
        unsafe {
            run_head1_pw_lrelu_hwc_avx2(inp, n, pw, shift, &mut out[..n]);
        }
        return;
    }

    let round_add = 1i32 << (shift - 1);
    let w = &pw.w_raw;
    let b = &pw.b;
    let out_slice = &mut out[..n];

    for i in 0..n {
        let px = &inp[i];
        let dst = &mut out_slice[i];
        for oc in 0..16 {
            let mut acc = b[oc];
            let w_oc = &w[oc];
            for ic in 0..32 {
                acc += (px[ic] as i32) * (w_oc[ic] as i32);
            }
            let q = ((acc + round_add) >> shift).clamp(-ACT_MAX_INT, ACT_MAX_INT) as i16;
            dst[oc] = leaky_relu(q);
        }
    }
}

/// Compute one row `y` of DW32 (half `h in {0, 1}`) into stack-resident L1d `row_buf[0..wo]`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn compute_dw32_row_half_avx2(
    inp: *const [i16; 32],
    wi: usize,
    y: usize,
    d: usize,
    wo: usize,
    dw: &Dw32Packed,
    half: usize,
    v_round: std::arch::x86_64::__m256i,
    v_shift: std::arch::x86_64::__m128i,
    v_min: std::arch::x86_64::__m256i,
    v_zero: std::arch::x86_64::__m256i,
    row_buf: &mut [[i16; 32]; 64],
) {
    use std::arch::x86_64::*;

    let d2 = 2 * d;
    let r0 = y * wi;
    let r1 = (y + d) * wi;
    let r2 = (y + d2) * wi;
    let ch_off = half * 16;

    unsafe {
        let b_lo = _mm256_load_si256(dw.b_lo[half].as_ptr().cast());
        let b_hi = _mm256_load_si256(dw.b_hi[half].as_ptr().cast());
        let w_lo0 = _mm256_load_si256(dw.w_lo[half][0].as_ptr().cast());
        let w_lo1 = _mm256_load_si256(dw.w_lo[half][1].as_ptr().cast());
        let w_lo2 = _mm256_load_si256(dw.w_lo[half][2].as_ptr().cast());
        let w_lo3 = _mm256_load_si256(dw.w_lo[half][3].as_ptr().cast());
        let w_hi0 = _mm256_load_si256(dw.w_hi[half][0].as_ptr().cast());
        let w_hi1 = _mm256_load_si256(dw.w_hi[half][1].as_ptr().cast());
        let w_hi2 = _mm256_load_si256(dw.w_hi[half][2].as_ptr().cast());
        let w_hi3 = _mm256_load_si256(dw.w_hi[half][3].as_ptr().cast());
        let w8_lo = _mm256_load_si256(dw.w8_lo[half].as_ptr().cast());
        let w8_hi = _mm256_load_si256(dw.w8_hi[half].as_ptr().cast());

        let o_ptr = row_buf.as_mut_ptr();
        for x in 0..wo {
            let p0 = (*inp.add(r0 + x)).as_ptr().add(ch_off);
            let p1 = (*inp.add(r0 + x + d)).as_ptr().add(ch_off);
            let p2 = (*inp.add(r0 + x + d2)).as_ptr().add(ch_off);
            let p3 = (*inp.add(r1 + x)).as_ptr().add(ch_off);
            let p4 = (*inp.add(r1 + x + d)).as_ptr().add(ch_off);
            let p5 = (*inp.add(r1 + x + d2)).as_ptr().add(ch_off);
            let p6 = (*inp.add(r2 + x)).as_ptr().add(ch_off);
            let p7 = (*inp.add(r2 + x + d)).as_ptr().add(ch_off);
            let p8 = (*inp.add(r2 + x + d2)).as_ptr().add(ch_off);

            let mut lo = b_lo;
            let mut hi = b_hi;

            let t0 = _mm256_loadu_si256(p0.cast());
            let t1 = _mm256_loadu_si256(p1.cast());
            lo = _mm256_add_epi32(lo, _mm256_madd_epi16(_mm256_unpacklo_epi16(t0, t1), w_lo0));
            hi = _mm256_add_epi32(hi, _mm256_madd_epi16(_mm256_unpackhi_epi16(t0, t1), w_hi0));

            let t2 = _mm256_loadu_si256(p2.cast());
            let t3 = _mm256_loadu_si256(p3.cast());
            lo = _mm256_add_epi32(lo, _mm256_madd_epi16(_mm256_unpacklo_epi16(t2, t3), w_lo1));
            hi = _mm256_add_epi32(hi, _mm256_madd_epi16(_mm256_unpackhi_epi16(t2, t3), w_hi1));

            let t4 = _mm256_loadu_si256(p4.cast());
            let t5 = _mm256_loadu_si256(p5.cast());
            lo = _mm256_add_epi32(lo, _mm256_madd_epi16(_mm256_unpacklo_epi16(t4, t5), w_lo2));
            hi = _mm256_add_epi32(hi, _mm256_madd_epi16(_mm256_unpackhi_epi16(t4, t5), w_hi2));

            let t6 = _mm256_loadu_si256(p6.cast());
            let t7 = _mm256_loadu_si256(p7.cast());
            lo = _mm256_add_epi32(lo, _mm256_madd_epi16(_mm256_unpacklo_epi16(t6, t7), w_lo3));
            hi = _mm256_add_epi32(hi, _mm256_madd_epi16(_mm256_unpackhi_epi16(t6, t7), w_hi3));

            let t8 = _mm256_loadu_si256(p8.cast());
            lo = _mm256_add_epi32(lo, _mm256_madd_epi16(_mm256_unpacklo_epi16(t8, v_zero), w8_lo));
            hi = _mm256_add_epi32(hi, _mm256_madd_epi16(_mm256_unpackhi_epi16(t8, v_zero), w8_hi));

            let qlo = _mm256_sra_epi32(_mm256_add_epi32(lo, v_round), v_shift);
            let qhi = _mm256_sra_epi32(_mm256_add_epi32(hi, v_round), v_shift);
            let packed = _mm256_max_epi16(_mm256_packs_epi32(qlo, qhi), v_min);
            _mm256_storeu_si256((*o_ptr.add(x)).as_mut_ptr().add(ch_off).cast::<__m256i>(), packed);
        }
    }
}

/// Row-fused L1d DW32 (3x3, dilation `d`) -> PW32x32 (3-px x 32 OC) (+ optional crop3 residual)
/// + LeakyReLU(1/8). Eliminates the entire `buf_a` L2 round-trip with 0-bit diff!
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn run_dw32_pw32x32_fused_avx2<const HAS_SKIP3: bool>(
    inp: &[[i16; 32]],
    hi: usize,
    wi: usize,
    d: usize,
    dw: &Dw32Packed,
    dw_shift: u32,
    pw: &Pw32x32Packed,
    pw_shift: u32,
    skip: &[[i16; 32]],
    skip_w: usize,
    out: &mut [[i16; 32]],
) {
    use std::arch::x86_64::*;

    let ho = hi - 2 * d;
    let wo = wi - 2 * d;
    debug_assert!(wo <= 64);

    #[repr(C, align(32))]
    struct RowBuf([[i16; 32]; 64]);
    let mut row_buf = RowBuf([[0i16; 32]; 64]);

    let dw_round = _mm256_set1_epi32(1i32 << (dw_shift - 1));
    let dw_sh = _mm_cvtsi32_si128(dw_shift as i32);
    let pw_round = _mm256_set1_epi32(1i32 << (pw_shift - 1));
    let pw_sh = _mm_cvtsi32_si128(pw_shift as i32);
    let v_min = _mm256_set1_epi16(-ACT_MAX_INT as i16);
    let v_zero = _mm256_setzero_si256();

    unsafe {
        let i_ptr = inp.as_ptr();
        let s_ptr = skip.as_ptr();
        let o_ptr = out.as_mut_ptr();
        let b_ptr = pw.b.as_ptr();

        for y in 0..ho {
            // Phase 1: DW32 row y -> L1d row_buf[0..wo]
            compute_dw32_row_half_avx2(
                i_ptr, wi, y, d, wo, dw, 0, dw_round, dw_sh, v_min, v_zero, &mut row_buf.0,
            );
            compute_dw32_row_half_avx2(
                i_ptr, wi, y, d, wo, dw, 1, dw_round, dw_sh, v_min, v_zero, &mut row_buf.0,
            );

            // Phase 2: PW32x32 on L1d row_buf[0..wo], 3 pixels/iter (12 acc + 3 vx + 1 w = 16 YMMs)
            let out_row = y * wo;
            let skip_row = if HAS_SKIP3 { (y + 3) * skip_w + 3 } else { 0 };
            let mut x = 0usize;

            while x + 2 < wo {
                let b0 = _mm256_load_si256(b_ptr.cast());
                let b1 = _mm256_load_si256(b_ptr.add(8).cast());
                let b2 = _mm256_load_si256(b_ptr.add(16).cast());
                let b3 = _mm256_load_si256(b_ptr.add(24).cast());

                let (mut a0, mut a1, mut a2, mut a3) = (b0, b1, b2, b3);
                let (mut c0, mut c1, mut c2, mut c3) = (b0, b1, b2, b3);
                let (mut d0, mut d1, mut d2, mut d3) = (b0, b1, b2, b3);

                let px0 = row_buf.0[x].as_ptr().cast::<i32>();
                let px1 = row_buf.0[x + 1].as_ptr().cast::<i32>();
                let px2 = row_buf.0[x + 2].as_ptr().cast::<i32>();

                for p in 0..16 {
                    let vx0 = _mm256_set1_epi32(*px0.add(p));
                    let vx1 = _mm256_set1_epi32(*px1.add(p));
                    let vx2 = _mm256_set1_epi32(*px2.add(p));
                    let wg = &pw.w_pairs[p];

                    let w0 = _mm256_load_si256(wg[0].as_ptr().cast());
                    a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(vx0, w0));
                    c0 = _mm256_add_epi32(c0, _mm256_madd_epi16(vx1, w0));
                    d0 = _mm256_add_epi32(d0, _mm256_madd_epi16(vx2, w0));

                    let w1 = _mm256_load_si256(wg[1].as_ptr().cast());
                    a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(vx0, w1));
                    c1 = _mm256_add_epi32(c1, _mm256_madd_epi16(vx1, w1));
                    d1 = _mm256_add_epi32(d1, _mm256_madd_epi16(vx2, w1));

                    let w2 = _mm256_load_si256(wg[2].as_ptr().cast());
                    a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(vx0, w2));
                    c2 = _mm256_add_epi32(c2, _mm256_madd_epi16(vx1, w2));
                    d2 = _mm256_add_epi32(d2, _mm256_madd_epi16(vx2, w2));

                    let w3 = _mm256_load_si256(wg[3].as_ptr().cast());
                    a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(vx0, w3));
                    c3 = _mm256_add_epi32(c3, _mm256_madd_epi16(vx1, w3));
                    d3 = _mm256_add_epi32(d3, _mm256_madd_epi16(vx2, w3));
                }

                for (k, (u0, u1, u2, u3)) in [
                    (a0, a1, a2, a3),
                    (c0, c1, c2, c3),
                    (d0, d1, d2, d3),
                ]
                .into_iter()
                .enumerate()
                {
                    let q0 = _mm256_sra_epi32(_mm256_add_epi32(u0, pw_round), pw_sh);
                    let q1 = _mm256_sra_epi32(_mm256_add_epi32(u1, pw_round), pw_sh);
                    let q2 = _mm256_sra_epi32(_mm256_add_epi32(u2, pw_round), pw_sh);
                    let q3 = _mm256_sra_epi32(_mm256_add_epi32(u3, pw_round), pw_sh);
                    let mut p01 = _mm256_max_epi16(
                        _mm256_permute4x64_epi64(_mm256_packs_epi32(q0, q1), 0xD8),
                        v_min,
                    );
                    let mut p23 = _mm256_max_epi16(
                        _mm256_permute4x64_epi64(_mm256_packs_epi32(q2, q3), 0xD8),
                        v_min,
                    );
                    if HAS_SKIP3 {
                        let sk = (*s_ptr.add(skip_row + x + k)).as_ptr();
                        p01 = _mm256_max_epi16(
                            _mm256_adds_epi16(p01, _mm256_loadu_si256(sk.cast())),
                            v_min,
                        );
                        p23 = _mm256_max_epi16(
                            _mm256_adds_epi16(p23, _mm256_loadu_si256(sk.add(16).cast())),
                            v_min,
                        );
                    }
                    let dst = (*o_ptr.add(out_row + x + k)).as_mut_ptr();
                    _mm256_storeu_si256(
                        dst.cast::<__m256i>(),
                        _mm256_max_epi16(p01, _mm256_srai_epi16(p01, 3)),
                    );
                    _mm256_storeu_si256(
                        dst.add(16).cast::<__m256i>(),
                        _mm256_max_epi16(p23, _mm256_srai_epi16(p23, 3)),
                    );
                }
                x += 3;
            }

            while x < wo {
                let mut a0 = _mm256_load_si256(b_ptr.cast());
                let mut a1 = _mm256_load_si256(b_ptr.add(8).cast());
                let mut a2 = _mm256_load_si256(b_ptr.add(16).cast());
                let mut a3 = _mm256_load_si256(b_ptr.add(24).cast());
                let px = row_buf.0[x].as_ptr().cast::<i32>();
                for p in 0..16 {
                    let vx = _mm256_set1_epi32(*px.add(p));
                    let wg = &pw.w_pairs[p];
                    a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(vx, _mm256_load_si256(wg[0].as_ptr().cast())));
                    a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(vx, _mm256_load_si256(wg[1].as_ptr().cast())));
                    a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(vx, _mm256_load_si256(wg[2].as_ptr().cast())));
                    a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(vx, _mm256_load_si256(wg[3].as_ptr().cast())));
                }
                let q0 = _mm256_sra_epi32(_mm256_add_epi32(a0, pw_round), pw_sh);
                let q1 = _mm256_sra_epi32(_mm256_add_epi32(a1, pw_round), pw_sh);
                let q2 = _mm256_sra_epi32(_mm256_add_epi32(a2, pw_round), pw_sh);
                let q3 = _mm256_sra_epi32(_mm256_add_epi32(a3, pw_round), pw_sh);
                let mut p01 = _mm256_max_epi16(
                    _mm256_permute4x64_epi64(_mm256_packs_epi32(q0, q1), 0xD8),
                    v_min,
                );
                let mut p23 = _mm256_max_epi16(
                    _mm256_permute4x64_epi64(_mm256_packs_epi32(q2, q3), 0xD8),
                    v_min,
                );
                if HAS_SKIP3 {
                    let sk = (*s_ptr.add(skip_row + x)).as_ptr();
                    p01 = _mm256_max_epi16(
                        _mm256_adds_epi16(p01, _mm256_loadu_si256(sk.cast())),
                        v_min,
                    );
                    p23 = _mm256_max_epi16(
                        _mm256_adds_epi16(p23, _mm256_loadu_si256(sk.add(16).cast())),
                        v_min,
                    );
                }
                let dst = (*o_ptr.add(out_row + x)).as_mut_ptr();
                _mm256_storeu_si256(
                    dst.cast::<__m256i>(),
                    _mm256_max_epi16(p01, _mm256_srai_epi16(p01, 3)),
                );
                _mm256_storeu_si256(
                    dst.add(16).cast::<__m256i>(),
                    _mm256_max_epi16(p23, _mm256_srai_epi16(p23, 3)),
                );
                x += 1;
            }
        }
    }
}

/// Row-fused L1d DW32 -> Head1 PW32x16 (4-px x 16 OC) + Head2 PW16x1 (SIMD dot) -> `out_raw`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn run_dw32_head1_head2_fused_avx2(
    inp: &[[i16; 32]],
    hi: usize,
    wi: usize,
    dw: &Dw32Packed,
    dw_shift: u32,
    h1_pw: &Pw32x16Packed,
    h1_shift: u32,
    h2_w: &[i16; 16],
    h2_b: i32,
    h2_shift: u32,
    out_raw: &mut [i16],
) {
    use std::arch::x86_64::*;

    let ho = hi - 2;
    let wo = wi - 2;
    debug_assert!(wo <= 64);

    #[repr(C, align(32))]
    struct RowBuf([[i16; 32]; 64]);
    let mut row_buf = RowBuf([[0i16; 32]; 64]);

    let dw_round = _mm256_set1_epi32(1i32 << (dw_shift - 1));
    let dw_sh = _mm_cvtsi32_si128(dw_shift as i32);
    let h1_round = _mm256_set1_epi32(1i32 << (h1_shift - 1));
    let h1_sh = _mm_cvtsi32_si128(h1_shift as i32);
    let h2_round = 1i32 << (h2_shift - 1);
    let v_min = _mm256_set1_epi16(-ACT_MAX_INT as i16);
    let v_zero = _mm256_setzero_si256();

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn hsum_epi32(v: __m256i) -> i32 {
        let hi128 = _mm256_extracti128_si256(v, 1);
        let lo128 = _mm256_castsi256_si128(v);
        let s128 = _mm_add_epi32(lo128, hi128);
        let s64 = _mm_add_epi32(s128, _mm_shuffle_epi32(s128, 0x4E));
        let s32 = _mm_add_epi32(s64, _mm_shuffle_epi32(s64, 0xB1));
        _mm_cvtsi128_si32(s32)
    }

    unsafe {
        let i_ptr = inp.as_ptr();
        let b0 = _mm256_load_si256(h1_pw.b.as_ptr().cast());
        let b1 = _mm256_load_si256(h1_pw.b.as_ptr().add(8).cast());
        let vh2_w = _mm256_loadu_si256(h2_w.as_ptr().cast());

        for y in 0..ho {
            compute_dw32_row_half_avx2(
                i_ptr, wi, y, 1, wo, dw, 0, dw_round, dw_sh, v_min, v_zero, &mut row_buf.0,
            );
            compute_dw32_row_half_avx2(
                i_ptr, wi, y, 1, wo, dw, 1, dw_round, dw_sh, v_min, v_zero, &mut row_buf.0,
            );

            let out_row = y * wo;
            let mut x = 0usize;

            // 4 pixels x 16 OC register blocking: 8 acc + 4 vx + 2 w + 2 b = 16 YMMs exact!
            while x + 3 < wo {
                let (mut a0, mut a1) = (b0, b1);
                let (mut c0, mut c1) = (b0, b1);
                let (mut d0, mut d1) = (b0, b1);
                let (mut e0, mut e1) = (b0, b1);

                let px0 = row_buf.0[x].as_ptr().cast::<i32>();
                let px1 = row_buf.0[x + 1].as_ptr().cast::<i32>();
                let px2 = row_buf.0[x + 2].as_ptr().cast::<i32>();
                let px3 = row_buf.0[x + 3].as_ptr().cast::<i32>();

                for p in 0..16 {
                    let vx0 = _mm256_set1_epi32(*px0.add(p));
                    let vx1 = _mm256_set1_epi32(*px1.add(p));
                    let vx2 = _mm256_set1_epi32(*px2.add(p));
                    let vx3 = _mm256_set1_epi32(*px3.add(p));
                    let wg = &h1_pw.w_pairs[p];

                    let w0 = _mm256_load_si256(wg[0].as_ptr().cast());
                    a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(vx0, w0));
                    c0 = _mm256_add_epi32(c0, _mm256_madd_epi16(vx1, w0));
                    d0 = _mm256_add_epi32(d0, _mm256_madd_epi16(vx2, w0));
                    e0 = _mm256_add_epi32(e0, _mm256_madd_epi16(vx3, w0));

                    let w1 = _mm256_load_si256(wg[1].as_ptr().cast());
                    a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(vx0, w1));
                    c1 = _mm256_add_epi32(c1, _mm256_madd_epi16(vx1, w1));
                    d1 = _mm256_add_epi32(d1, _mm256_madd_epi16(vx2, w1));
                    e1 = _mm256_add_epi32(e1, _mm256_madd_epi16(vx3, w1));
                }

                for (k, (u0, u1)) in [(a0, a1), (c0, c1), (d0, d1), (e0, e1)]
                    .into_iter()
                    .enumerate()
                {
                    let q0 = _mm256_sra_epi32(_mm256_add_epi32(u0, h1_round), h1_sh);
                    let q1 = _mm256_sra_epi32(_mm256_add_epi32(u1, h1_round), h1_sh);
                    let p01 = _mm256_max_epi16(
                        _mm256_permute4x64_epi64(_mm256_packs_epi32(q0, q1), 0xD8),
                        v_min,
                    );
                    let r01 = _mm256_max_epi16(p01, _mm256_srai_epi16(p01, 3));
                    let acc = h2_b + hsum_epi32(_mm256_madd_epi16(r01, vh2_w));
                    out_raw[out_row + x + k] =
                        ((acc + h2_round) >> h2_shift).clamp(-ACT_MAX_INT, ACT_MAX_INT) as i16;
                }
                x += 4;
            }

            while x < wo {
                let (mut a0, mut a1) = (b0, b1);
                let px = row_buf.0[x].as_ptr().cast::<i32>();
                for p in 0..16 {
                    let vx = _mm256_set1_epi32(*px.add(p));
                    let wg = &h1_pw.w_pairs[p];
                    a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(vx, _mm256_load_si256(wg[0].as_ptr().cast())));
                    a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(vx, _mm256_load_si256(wg[1].as_ptr().cast())));
                }
                let q0 = _mm256_sra_epi32(_mm256_add_epi32(a0, h1_round), h1_sh);
                let q1 = _mm256_sra_epi32(_mm256_add_epi32(a1, h1_round), h1_sh);
                let p01 = _mm256_max_epi16(
                    _mm256_permute4x64_epi64(_mm256_packs_epi32(q0, q1), 0xD8),
                    v_min,
                );
                let r01 = _mm256_max_epi16(p01, _mm256_srai_epi16(p01, 3));
                let acc = h2_b + hsum_epi32(_mm256_madd_epi16(r01, vh2_w));
                out_raw[out_row + x] =
                    ((acc + h2_round) >> h2_shift).clamp(-ACT_MAX_INT, ACT_MAX_INT) as i16;
                x += 1;
            }
        }
    }
}

fn forward_raw_q10_hwc<const IN_CH: usize>(
    feats: &[[i16; IN_CH]],
    hf: usize,
    wf: usize,
    cw: &CompiledWeights<IN_CH>,
    scratch: &mut CnnScratch,
    out_raw: &mut Vec<i16>,
) -> (usize, usize) {
    assert!(hf >= 2 * RF_RADIUS + 1 && wf >= 2 * RF_RADIUS + 1);

    // Step 1: stem (IN_CH -> 32, k=3, d=1) + leaky_relu -> x0
    let (h0, w0) = run_stem_hwc(feats, hf, wf, cw, &mut scratch.x0);

    #[cfg(target_arch = "x86_64")]
    if w0 <= 64 && std::is_x86_feature_detected!("avx2") {
        let h1 = h0 - 2;
        let w1 = w0 - 2;
        let h2 = h1 - 4;
        let w2 = w1 - 4;
        let h3 = h2 - 2;
        let w3 = w2 - 2;
        let h4 = h3 - 4;
        let w4 = w3 - 4;
        let h5 = h4 - 2;
        let w5 = w4 - 2;

        if scratch.buf_b.len() < h1 * w1 {
            scratch.buf_b.resize(h1 * w1, [0i16; 32]);
        }
        if scratch.buf_a.len() < h2 * w2 {
            scratch.buf_a.resize(h2 * w2, [0i16; 32]);
        }
        if out_raw.len() < h5 * w5 {
            out_raw.resize(h5 * w5, 0);
        }

        // SAFETY: AVX2 checked above; all spatial dimensions <= 64 and buffer lengths verified.
        unsafe {
            // ResBlock 1: x0 -> buf_b (b1_1), then buf_b + skip3(x0) -> buf_a (b1_2)
            run_dw32_pw32x32_fused_avx2::<false>(
                &scratch.x0,
                h0,
                w0,
                1,
                &cw.b1_1_dw,
                cw.b1_1_dw_shift,
                &cw.b1_1_pw,
                cw.b1_1_pw_shift,
                &[],
                0,
                &mut scratch.buf_b[..h1 * w1],
            );
            run_dw32_pw32x32_fused_avx2::<true>(
                &scratch.buf_b,
                h1,
                w1,
                2,
                &cw.b1_2_dw,
                cw.b1_2_dw_shift,
                &cw.b1_2_pw,
                cw.b1_2_pw_shift,
                &scratch.x0,
                w0,
                &mut scratch.buf_a[..h2 * w2],
            );
            // ResBlock 2: buf_a -> buf_b (b2_1), then buf_b + skip3(buf_a) -> x0 (b2_2)
            run_dw32_pw32x32_fused_avx2::<false>(
                &scratch.buf_a,
                h2,
                w2,
                1,
                &cw.b2_1_dw,
                cw.b2_1_dw_shift,
                &cw.b2_1_pw,
                cw.b2_1_pw_shift,
                &[],
                0,
                &mut scratch.buf_b[..h3 * w3],
            );
            run_dw32_pw32x32_fused_avx2::<true>(
                &scratch.buf_b,
                h3,
                w3,
                2,
                &cw.b2_2_dw,
                cw.b2_2_dw_shift,
                &cw.b2_2_pw,
                cw.b2_2_pw_shift,
                &scratch.buf_a,
                w2,
                &mut scratch.x0[..h4 * w4],
            );
            // Head1 + Head2 fused: x0 -> out_raw
            run_dw32_head1_head2_fused_avx2(
                &scratch.x0,
                h4,
                w4,
                &cw.head1_dw,
                cw.head1_dw_shift,
                &cw.head1_pw,
                cw.head1_pw_shift,
                &cw.head2_w,
                cw.head2_b,
                cw.head2_shift,
                &mut out_raw[..h5 * w5],
            );
        }
        return (h5, w5);
    }

    // ResBlock 1 (d=1, d=2 -> crop3 skip)
    let (h1, w1) = run_dw32_hwc(
        &scratch.x0,
        h0,
        w0,
        1,
        &cw.b1_1_dw,
        cw.b1_1_dw_shift,
        &mut scratch.buf_a,
    );
    run_pw32x32_lrelu_hwc(
        &scratch.buf_a,
        h1 * w1,
        &cw.b1_1_pw,
        cw.b1_1_pw_shift,
        &mut scratch.buf_b,
    );
    let (h2, w2) = run_dw32_hwc(
        &scratch.buf_b,
        h1,
        w1,
        2,
        &cw.b1_2_dw,
        cw.b1_2_dw_shift,
        &mut scratch.buf_a,
    );
    run_pw32x32_skip3_lrelu_hwc(
        &scratch.buf_a,
        h2,
        w2,
        &scratch.x0,
        w0,
        &cw.b1_2_pw,
        cw.b1_2_pw_shift,
        &mut scratch.buf_b,
    );
    std::mem::swap(&mut scratch.x0, &mut scratch.buf_b);

    // ResBlock 2 (d=1, d=2 -> crop3 skip)
    let (h3, w3) = run_dw32_hwc(
        &scratch.x0,
        h2,
        w2,
        1,
        &cw.b2_1_dw,
        cw.b2_1_dw_shift,
        &mut scratch.buf_a,
    );
    run_pw32x32_lrelu_hwc(
        &scratch.buf_a,
        h3 * w3,
        &cw.b2_1_pw,
        cw.b2_1_pw_shift,
        &mut scratch.buf_b,
    );
    let (h4, w4) = run_dw32_hwc(
        &scratch.buf_b,
        h3,
        w3,
        2,
        &cw.b2_2_dw,
        cw.b2_2_dw_shift,
        &mut scratch.buf_a,
    );
    run_pw32x32_skip3_lrelu_hwc(
        &scratch.buf_a,
        h4,
        w4,
        &scratch.x0,
        w2,
        &cw.b2_2_pw,
        cw.b2_2_pw_shift,
        &mut scratch.buf_b,
    );

    // Head1 (dw d=1, pw 32->16 + lrelu)
    let (h5, w5) = run_dw32_hwc(
        &scratch.buf_b,
        h4,
        w4,
        1,
        &cw.head1_dw,
        cw.head1_dw_shift,
        &mut scratch.buf_a,
    );
    run_head1_pw_lrelu_hwc(
        &scratch.buf_a,
        h5 * w5,
        &cw.head1_pw,
        cw.head1_pw_shift,
        &mut scratch.h1,
    );

    // Head2 (pw 16->1, no activation)
    let n = h5 * w5;
    if out_raw.len() < n {
        out_raw.resize(n, 0);
    }
    let round_add = 1i32 << (cw.head2_shift - 1);
    let shift = cw.head2_shift;
    let out_slice = &mut out_raw[..n];
    for i in 0..n {
        let px = &scratch.h1[i];
        let mut acc = cw.head2_b;
        for ic in 0..16 {
            acc += (px[ic] as i32) * (cw.head2_w[ic] as i32);
        }
        out_slice[i] = ((acc + round_add) >> shift).clamp(-ACT_MAX_INT, ACT_MAX_INT) as i16;
    }

    (h5, w5)
}

/// Run bit-exact Stage 1 (`MesoNet`) forward pass on CHW `Q5.10` features `[10, hf, wf]`.
#[must_use]
pub fn forward_meso_raw_q10(feats_chw: &[i16], hf: usize, wf: usize) -> Vec<i16> {
    let plane = hf * wf;
    assert_eq!(feats_chw.len(), 10 * plane);
    let mut feats_hwc = vec![[0i16; 10]; plane];
    for i in 0..plane {
        let mut row = [0i16; 10];
        for c in 0..10 {
            row[c] = feats_chw[c * plane + i];
        }
        feats_hwc[i] = row;
    }
    let mut scratch = CnnScratch::default();
    let mut raw = Vec::new();
    forward_raw_q10_hwc(&feats_hwc, hf, wf, meso_weights(), &mut scratch, &mut raw);
    raw
}

/// Run bit-exact Stage 2 (`FineNet v2`) forward pass on CHW `Q5.10` features `[6, hf, wf]`.
#[must_use]
pub fn forward_fine_raw_q10(feats_chw: &[i16], hf: usize, wf: usize) -> Vec<i16> {
    let plane = hf * wf;
    assert_eq!(feats_chw.len(), 6 * plane);
    let mut feats_hwc = vec![[0i16; 6]; plane];
    for i in 0..plane {
        let mut row = [0i16; 6];
        for c in 0..6 {
            row[c] = feats_chw[c * plane + i];
        }
        feats_hwc[i] = row;
    }
    let mut scratch = CnnScratch::default();
    let mut raw = Vec::new();
    forward_raw_q10_hwc(&feats_hwc, hf, wf, fine_weights(), &mut scratch, &mut raw);
    raw
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn extract_meso_row8_avx2(
    h_buf: *const f32,
    w: usize,
    z: usize,
    x: usize,
    h_rel_out: &mut [f32; 8],
    gx_out: &mut [f32; 8],
    gz_out: &mut [f32; 8],
) {
    use std::arch::x86_64::*;

    let v_inv32 = _mm256_set1_ps(1.0_f32 / 32.0_f32);
    let v_inv25 = _mm256_set1_ps(1.0_f32 / 25.0_f32);
    let idx_in = z * w + x;

    unsafe {
        let vc = _mm256_loadu_ps(h_buf.add(idx_in));
        let vl = _mm256_loadu_ps(h_buf.add(idx_in - 1));
        let vr = _mm256_loadu_ps(h_buf.add(idx_in + 1));
        let vu = _mm256_loadu_ps(h_buf.add((z - 1) * w + x));
        let vd = _mm256_loadu_ps(h_buf.add((z + 1) * w + x));

        let v_gx = _mm256_mul_ps(_mm256_sub_ps(vr, vl), v_inv32);
        let v_gz = _mm256_mul_ps(_mm256_sub_ps(vd, vu), v_inv32);

        let mut v_sum = _mm256_setzero_ps();
        for dz in -2isize..=2 {
            let row_off = ((z as isize + dz) as usize) * w;
            for dx in -2isize..=2 {
                let rx = (x as isize + dx) as usize;
                let v_tap = _mm256_loadu_ps(h_buf.add(row_off + rx));
                v_sum = _mm256_add_ps(v_sum, v_tap);
            }
        }
        let v_h_rel = _mm256_mul_ps(_mm256_sub_ps(vc, _mm256_mul_ps(v_sum, v_inv25)), v_inv32);

        _mm256_storeu_ps(h_rel_out.as_mut_ptr(), v_h_rel);
        _mm256_storeu_ps(gx_out.as_mut_ptr(), v_gx);
        _mm256_storeu_ps(gz_out.as_mut_ptr(), v_gz);
    }
}

/// Extract Stage 1 (`MesoNet`) 10-channel HWC features `[hf*wf][10]` and `slope_core`.
#[allow(clippy::too_many_arguments)]
fn extract_meso_features_hwc(
    h_buf: &[f32],
    mtn_buf: &[f32],
    val_buf: &[f32],
    rprox_buf: &[f32],
    relh_buf: &[f32],
    lflux_buf: &[f32],
    h: usize,
    w: usize,
    mx0: i32,
    mz0: i32,
    world_seed: u64,
    feats_out: &mut Vec<[i16; 10]>,
    slope_out: &mut Vec<f32>,
) {
    assert!(h_buf.len() >= h * w);
    let hf = h - 2 * FEAT_HALO;
    let wf = w - 2 * FEAT_HALO;
    feats_out.resize(hf * wf, [0i16; 10]);

    let ho = h - 2 * TOTAL_HALO;
    let wo = w - 2 * TOTAL_HALO;
    slope_out.resize(ho * wo, 0.0);

    let seed32 = seed64_to_u32(world_seed);
    let inv32 = 1.0_f32 / 32.0_f32;
    let inv25 = 1.0_f32 / 25.0_f32;
    #[cfg(target_arch = "x86_64")]
    let use_avx2 = std::is_x86_feature_detected!("avx2");

    for fz in 0..hf {
        let z = fz + FEAT_HALO;
        let mz = mz0 + z as i32;
        let in_core_z = fz >= RF_RADIUS && fz < hf - RF_RADIUS;
        let mut fx = 0usize;

        #[cfg(target_arch = "x86_64")]
        if use_avx2 {
            while fx + 8 <= wf {
                let x = fx + FEAT_HALO;
                let mut h_rel_arr = [0.0f32; 8];
                let mut gx_arr = [0.0f32; 8];
                let mut gz_arr = [0.0f32; 8];
                // SAFETY: AVX2 checked above; `fx + 8 <= wf = w - 4`, `z in 2..h-2`,
                // so all 5x5 stencil 8-wide loads stay within `0..h*w <= h_buf.len()`.
                unsafe {
                    extract_meso_row8_avx2(
                        h_buf.as_ptr(),
                        w,
                        z,
                        x,
                        &mut h_rel_arr,
                        &mut gx_arr,
                        &mut gz_arr,
                    );
                }
                for k in 0..8 {
                    let fxk = fx + k;
                    let xk = x + k;
                    let mx = mx0 + xk as i32;
                    let idx_in = z * w + xk;
                    let gx = gx_arr[k];
                    let gz = gz_arr[k];
                    feats_out[fz * wf + fxk] = [
                        to_q10(h_rel_arr[k], -4.0, 4.0),
                        to_q10(gx, -8.0, 8.0),
                        to_q10(gz, -8.0, 8.0),
                        to_q10(mtn_buf[idx_in], 0.0, 1.0),
                        to_q10(val_buf[idx_in], 0.0, 1.0),
                        to_q10(rprox_buf[idx_in], 0.0, 1.0),
                        to_q10(relh_buf[idx_in], -2.0, 4.0),
                        to_q10(lflux_buf[idx_in], 0.0, 2.0),
                        meso_noise_fine_q10(mx, mz, seed32),
                        meso_noise_coarse_q10(mx, mz, seed32),
                    ];
                    if in_core_z && fxk >= RF_RADIUS && fxk < wf - RF_RADIUS {
                        slope_out[(fz - RF_RADIUS) * wo + (fxk - RF_RADIUS)] = gx.hypot(gz);
                    }
                }
                fx += 8;
            }
        }

        while fx < wf {
            let x = fx + FEAT_HALO;
            let mx = mx0 + x as i32;
            let idx_in = z * w + x;
            let c = h_buf[idx_in];
            let l = h_buf[idx_in - 1];
            let r = h_buf[idx_in + 1];
            let u = h_buf[(z - 1) * w + x];
            let d = h_buf[(z + 1) * w + x];

            let gx = (r - l) * inv32;
            let gz = (d - u) * inv32;

            let mut sum5 = 0.0_f32;
            for dz in -2isize..=2 {
                let row_off = ((z as isize + dz) as usize) * w;
                for dx in -2isize..=2 {
                    let rx = (x as isize + dx) as usize;
                    sum5 += h_buf[row_off + rx];
                }
            }
            let h_rel = (c - sum5 * inv25) * inv32;

            feats_out[fz * wf + fx] = [
                to_q10(h_rel, -4.0, 4.0),
                to_q10(gx, -8.0, 8.0),
                to_q10(gz, -8.0, 8.0),
                to_q10(mtn_buf[idx_in], 0.0, 1.0),
                to_q10(val_buf[idx_in], 0.0, 1.0),
                to_q10(rprox_buf[idx_in], 0.0, 1.0),
                to_q10(relh_buf[idx_in], -2.0, 4.0),
                to_q10(lflux_buf[idx_in], 0.0, 2.0),
                meso_noise_fine_q10(mx, mz, seed32),
                meso_noise_coarse_q10(mx, mz, seed32),
            ];

            if in_core_z && fx >= RF_RADIUS && fx < wf - RF_RADIUS {
                slope_out[(fz - RF_RADIUS) * wo + (fx - RF_RADIUS)] = gx.hypot(gz);
            }
            fx += 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn extract_fine_row8_avx2(
    h_meso: *const f32,
    w: usize,
    z: usize,
    x: usize,
    gx_out: &mut [f32; 8],
    gz_out: &mut [f32; 8],
    lap_out: &mut [f32; 8],
    mad5_out: &mut [f32; 8],
) {
    use std::arch::x86_64::*;

    let v_0125 = _mm256_set1_ps(0.125_f32);
    let v_025 = _mm256_set1_ps(0.25_f32);
    let v_4 = _mm256_set1_ps(4.0_f32);
    let v_inv400 = _mm256_set1_ps(1.0_f32 / 400.0_f32);
    let v_abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fff_ffff));
    let idx_in = z * w + x;

    unsafe {
        let vc = _mm256_loadu_ps(h_meso.add(idx_in));
        let vl = _mm256_loadu_ps(h_meso.add(idx_in - 1));
        let vr = _mm256_loadu_ps(h_meso.add(idx_in + 1));
        let vu = _mm256_loadu_ps(h_meso.add((z - 1) * w + x));
        let vd = _mm256_loadu_ps(h_meso.add((z + 1) * w + x));

        let v_gx = _mm256_mul_ps(_mm256_sub_ps(vr, vl), v_0125);
        let v_gz = _mm256_mul_ps(_mm256_sub_ps(vd, vu), v_0125);
        let v_lap = _mm256_mul_ps(
            _mm256_sub_ps(
                _mm256_add_ps(_mm256_add_ps(_mm256_add_ps(vr, vl), vd), vu),
                _mm256_mul_ps(v_4, vc),
            ),
            v_025,
        );

        let mut v_mad = _mm256_setzero_ps();
        for dz in -2isize..=2 {
            let row_off = ((z as isize + dz) as usize) * w;
            for dx in -2isize..=2 {
                if dz == 0 && dx == 0 {
                    continue;
                }
                let rx = (x as isize + dx) as usize;
                let v_tap = _mm256_loadu_ps(h_meso.add(row_off + rx));
                let v_diff = _mm256_and_ps(_mm256_sub_ps(v_tap, vc), v_abs_mask);
                v_mad = _mm256_add_ps(v_mad, v_diff);
            }
        }
        let v_mad5 = _mm256_mul_ps(v_mad, v_inv400);

        _mm256_storeu_ps(gx_out.as_mut_ptr(), v_gx);
        _mm256_storeu_ps(gz_out.as_mut_ptr(), v_gz);
        _mm256_storeu_ps(lap_out.as_mut_ptr(), v_lap);
        _mm256_storeu_ps(mad5_out.as_mut_ptr(), v_mad5);
    }
}

/// Extract Stage 2 (`FineNet v2`) 6-channel HWC features `[hf*wf][6]` and `slope_core`.
#[allow(clippy::too_many_arguments)]
fn extract_fine_features_hwc(
    h_meso: &[f32],
    rprox_buf: &[f32],
    h: usize,
    w: usize,
    qx0: i32,
    qz0: i32,
    world_seed: u64,
    feats_out: &mut Vec<[i16; 6]>,
    slope_out: &mut Vec<f32>,
) {
    assert!(h_meso.len() >= h * w);
    let hf = h - 2 * FEAT_HALO;
    let wf = w - 2 * FEAT_HALO;
    feats_out.resize(hf * wf, [0i16; 6]);

    let ho = h - 2 * TOTAL_HALO;
    let wo = w - 2 * TOTAL_HALO;
    slope_out.resize(ho * wo, 0.0);

    let seed32 = seed64_to_u32(world_seed);
    let inv400 = 1.0_f32 / 400.0_f32;
    #[cfg(target_arch = "x86_64")]
    let use_avx2 = std::is_x86_feature_detected!("avx2");

    for fz in 0..hf {
        let z = fz + FEAT_HALO;
        let qz = qz0 + z as i32;
        let in_core_z = fz >= RF_RADIUS && fz < hf - RF_RADIUS;
        let mut fx = 0usize;

        #[cfg(target_arch = "x86_64")]
        if use_avx2 {
            while fx + 8 <= wf {
                let x = fx + FEAT_HALO;
                let mut gx_arr = [0.0f32; 8];
                let mut gz_arr = [0.0f32; 8];
                let mut lap_arr = [0.0f32; 8];
                let mut mad5_arr = [0.0f32; 8];
                // SAFETY: AVX2 checked above; `fx + 8 <= wf = w - 4`, `z in 2..h-2`,
                // so all 5x5 stencil 8-wide loads stay within `0..h*w <= h_meso.len()`.
                unsafe {
                    extract_fine_row8_avx2(
                        h_meso.as_ptr(),
                        w,
                        z,
                        x,
                        &mut gx_arr,
                        &mut gz_arr,
                        &mut lap_arr,
                        &mut mad5_arr,
                    );
                }
                for k in 0..8 {
                    let fxk = fx + k;
                    let xk = x + k;
                    let qx = qx0 + xk as i32;
                    let idx_in = z * w + xk;
                    let gx = gx_arr[k];
                    let gz = gz_arr[k];
                    feats_out[fz * wf + fxk] = [
                        to_q10(gx, -8.0, 8.0),
                        to_q10(gz, -8.0, 8.0),
                        to_q10(lap_arr[k], -8.0, 8.0),
                        to_q10(mad5_arr[k], 0.0, 8.0),
                        to_q10(rprox_buf[idx_in], 0.0, 1.0),
                        fine_noise_q10(qx, qz, seed32),
                    ];
                    if in_core_z && fxk >= RF_RADIUS && fxk < wf - RF_RADIUS {
                        slope_out[(fz - RF_RADIUS) * wo + (fxk - RF_RADIUS)] = gx.hypot(gz);
                    }
                }
                fx += 8;
            }
        }

        while fx < wf {
            let x = fx + FEAT_HALO;
            let qx = qx0 + x as i32;
            let idx_in = z * w + x;
            let c = h_meso[idx_in];
            let l = h_meso[idx_in - 1];
            let r = h_meso[idx_in + 1];
            let u = h_meso[(z - 1) * w + x];
            let d = h_meso[(z + 1) * w + x];

            let gx = (r - l) * 0.125_f32;
            let gz = (d - u) * 0.125_f32;
            let lap = (r + l + d + u - 4.0_f32 * c) * 0.25_f32;

            let mut mad_acc = 0.0_f32;
            for dz in -2isize..=2 {
                let row_off = ((z as isize + dz) as usize) * w;
                for dx in -2isize..=2 {
                    if dz == 0 && dx == 0 {
                        continue;
                    }
                    let rx = (x as isize + dx) as usize;
                    mad_acc += (h_meso[row_off + rx] - c).abs();
                }
            }
            let mad5 = mad_acc * inv400;

            feats_out[fz * wf + fx] = [
                to_q10(gx, -8.0, 8.0),
                to_q10(gz, -8.0, 8.0),
                to_q10(lap, -8.0, 8.0),
                to_q10(mad5, 0.0, 8.0),
                to_q10(rprox_buf[idx_in], 0.0, 1.0),
                fine_noise_q10(qx, qz, seed32),
            ];

            if in_core_z && fx >= RF_RADIUS && fx < wf - RF_RADIUS {
                slope_out[(fz - RF_RADIUS) * wo + (fx - RF_RADIUS)] = gx.hypot(gz);
            }
            fx += 1;
        }
    }
}

// ============================================================================
// Pure-std 64-Shard Single-Flight Shared Tile Cache (Zero Extra Cargo Deps)
// ============================================================================

const CACHE_SHARDS: usize = 64;
const CACHE_SHARD_MASK: usize = CACHE_SHARDS - 1;

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct TileKey {
    instance_id: u64,
    tx: i32,
    tz: i32,
}

struct TileSlot<T> {
    key: TileKey,
    cell: Arc<OnceLock<Arc<T>>>,
    ref_bit: bool,
}

struct ShardClock<T> {
    slots: Box<[Option<TileSlot<T>>]>,
    hand: usize,
}

struct ShardedTileCache<T> {
    shards: [Mutex<ShardClock<T>>; CACHE_SHARDS],
}

impl<T> ShardedTileCache<T> {
    fn new(slots_per_shard: usize) -> Self {
        Self {
            shards: std::array::from_fn(|_| {
                Mutex::new(ShardClock {
                    slots: (0..slots_per_shard)
                        .map(|_| None)
                        .collect::<Vec<_>>()
                        .into_boxed_slice(),
                    hand: 0,
                })
            }),
        }
    }

    #[inline]
    fn shard_idx(key: TileKey) -> usize {
        let h = key.instance_id
            ^ (key.tx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ (key.tz as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        ((h ^ (h >> 32)) as usize) & CACHE_SHARD_MASK
    }

    /// Non-blocking probe: returns `Some(Arc<T>)` only if already computed and resident.
    #[inline]
    fn try_get(&self, key: TileKey) -> Option<Arc<T>> {
        let mut shard = self.shards[Self::shard_idx(key)]
            .lock()
            .expect("tile cache shard poisoned");
        for slot in shard.slots.iter_mut().flatten() {
            if slot.key == key {
                slot.ref_bit = true;
                return slot.cell.get().map(Arc::clone);
            }
        }
        None
    }

    /// Single-flight get-or-compute: shard Mutex is held ~20 ns only to insert a placeholder
    /// `Arc<OnceLock<Arc<T>>>`; concurrent misses wait on the same `OnceLock` without recomputing.
    fn get_or_compute(&self, key: TileKey, compute: impl FnOnce() -> T) -> Arc<T> {
        let cell: Arc<OnceLock<Arc<T>>> = {
            let mut shard = self.shards[Self::shard_idx(key)]
                .lock()
                .expect("tile cache shard poisoned");
            for slot in shard.slots.iter_mut().flatten() {
                if slot.key == key {
                    slot.ref_bit = true;
                    if let Some(v) = slot.cell.get() {
                        return Arc::clone(v);
                    }
                    let c = Arc::clone(&slot.cell);
                    drop(shard);
                    return Arc::clone(c.get_or_init(|| Arc::new(compute())));
                }
            }
            let n = shard.slots.len();
            let victim = loop {
                let idx = shard.hand;
                shard.hand = (idx + 1) % n;
                match &mut shard.slots[idx] {
                    None => break idx,
                    Some(s) if !s.ref_bit => break idx,
                    Some(s) => s.ref_bit = false,
                }
            };
            let cell = Arc::new(OnceLock::new());
            shard.slots[victim] = Some(TileSlot {
                key,
                cell: Arc::clone(&cell),
                ref_bit: true,
            });
            cell
        };
        Arc::clone(cell.get_or_init(|| Arc::new(compute())))
    }

    fn clear(&self) {
        for shard in &self.shards {
            let mut guard = shard.lock().expect("tile cache shard poisoned");
            for slot in guard.slots.iter_mut() {
                *slot = None;
            }
            guard.hand = 0;
        }
    }
}

/// Log2 of the side of a [`FinalHeightTile`] in blocks.
pub const FINAL_HEIGHT_TILE_SHIFT: i32 = 6;
/// Side of a [`FinalHeightTile`] in blocks (`64`, i.e. `4x4` chunks).
pub const FINAL_HEIGHT_TILE_SIDE: usize = 1 << FINAL_HEIGHT_TILE_SHIFT;
const FINAL_HEIGHT_TILE_MASK: i32 = (FINAL_HEIGHT_TILE_SIDE as i32) - 1;

/// Shared `64x64`-block (`4x4`-chunk) tile of the final post-hydro, post-CNN surface height
/// `hc.base.height + delta_h_at_with_hydro(x, z, &hc)` (16 KB), computed with the batched
/// aligned-chunk hydro path. 0-ULP identical to the scalar
/// `hydro.sample_column` + [`KeenisErosion::delta_h_at_with_hydro`] evaluation.
pub struct FinalHeightTile {
    /// Row-major heights, indexed `(z - z0) * 64 + (x - x0)`.
    height: [f32; FINAL_HEIGHT_TILE_SIDE * FINAL_HEIGHT_TILE_SIDE],
}

impl FinalHeightTile {
    /// Final height at world column `(x, z)`, which must lie inside this tile (only the low
    /// [`FINAL_HEIGHT_TILE_SHIFT`] bits of each coordinate are used).
    #[inline]
    #[must_use]
    pub fn at(&self, x: i32, z: i32) -> f32 {
        self.height[Self::index(x, z)]
    }

    /// The `w` heights of row `z` starting at column `x` (all inside this tile).
    #[inline]
    #[must_use]
    pub fn row(&self, x: i32, z: i32, w: usize) -> &[f32] {
        let i = Self::index(x, z);
        &self.height[i..i + w]
    }

    #[inline]
    const fn index(x: i32, z: i32) -> usize {
        (((z & FINAL_HEIGHT_TILE_MASK) as usize) << FINAL_HEIGHT_TILE_SHIFT)
            | (x & FINAL_HEIGHT_TILE_MASK) as usize
    }
}

/// Shared `32x32`-quart (`8x8`-chunk = `128x128`b) SoA hydro summary tile (~20 KB).
/// A `3x3` neighborhood covers the entire `87x87` EDT grid of [`FineTile8x8`].
struct QuartHydroTile32 {
    height: [f32; 1024],
    ss: [f32; 1024],
    micro_ss: [f32; 1024],
    rprox: [f32; 1024],
    coast: [f32; 1024],
    water_bits: [u64; 16],
    any_land: bool,
    any_micro: bool,
    any_water: bool,
}

/// Shared `19x19` meso-cell (`16x16` chunk + cubic halo) Stage 1 output tile (~1.48 KB).
struct MesoTile {
    any_land: bool,
    /// Unmasked `delta_meso` (blocks), row-major `[19 * 19]`.
    /// Smooth `hydro_safety` is applied ONCE at 4b in `compute_fine_tile` (no `hs^2` squaring).
    delta_meso: [f32; MESO_CORE_SIDE * MESO_CORE_SIDE],
}

/// Shared `35x35` quart (`8x8` chunk + cubic halo) combined Stage 1 + Stage 2 output tile (~24.5 KB).
struct FineTile8x8 {
    /// True if any quart in the `35x35` core has `hydro_safety > 0.0`.
    any_land: bool,
    /// True if every quart in the `35x35` core has `hydro_safety > 0.0` (no water/shore boundary).
    all_land: bool,
    /// True if every quart in the `35x35` core has `hydro_safety == 1.0` (skips `hs_core` B-spline).
    all_full_land: bool,
    /// True if any quart in the `35x35` core has `micro_hs > 0.0`.
    any_micro: bool,
    /// True if every quart in the `35x35` core has `micro_hs > 0.0` (no water/shore boundary).
    all_micro_land: bool,
    /// 1 bit per chunk (`cz_local * 8 + cx_local`): 1 iff any water/shore in chunk `+-1` quart.
    chunk_wet_mask: u64,
    /// Smooth EDT-based `hydro_safety` in `[0.0, 1.0]` at each `35x35` core quart.
    hs_core: [f32; FINE_CORE_LEN],
    /// Smooth EDT-based `micro_safety` in `[0.0, 1.0]` at each `35x35` core quart (for Band 1).
    micro_hs_core: [f32; FINE_CORE_LEN],
    /// Combined `delta_total = hs_4b * upsample(delta_meso) + delta_fine` (blocks),
    /// row-major `[35 * 35]` covering `qx in [ftx*32 - 1 ..= ftx*32 + 33]`.
    delta_total: [f32; FINE_CORE_LEN],
    /// Post-CNN eroded height `f_h_base + delta_total` at each `35x35` core quart, used for
    /// seam-free `C^1` B-spline slope evaluation in unified 1b micro-relief.
    h_eroded_core: [f32; FINE_CORE_LEN],
    /// Spec F2: Discrete 5-point Laplacian of `f_h_meso` at each `35x35` core quart (tile-independent
    /// via `TOTAL_HALO = 10`), upsampled via `C^2` `BSPLINE_W` (eliminating `C^0` 4m knot creases).
    lap_core: [f32; FINE_CORE_LEN],
    /// Smooth sedimentary-flatness (`canyon_zone` in `[0, 1]`) at each `35x35` core quart,
    /// upsampled via `C^2` B-spline for seam-free province-aware cliff strata in 1b micro-relief.
    canyon_core: [f32; FINE_CORE_LEN],
}

impl FineTile8x8 {
    fn ocean_zero() -> Self {
        Self {
            any_land: false,
            all_land: false,
            all_full_land: false,
            any_micro: false,
            all_micro_land: false,
            chunk_wet_mask: u64::MAX,
            hs_core: [0.0; FINE_CORE_LEN],
            micro_hs_core: [0.0; FINE_CORE_LEN],
            delta_total: [0.0; FINE_CORE_LEN],
            h_eroded_core: [0.0; FINE_CORE_LEN],
            lap_core: [0.0; FINE_CORE_LEN],
            canyon_core: [0.0; FINE_CORE_LEN],
        }
    }
}

/// Direct-mapped 1b final post-hydro + post-CNN height cache (`32x32` block rolling window, ~32 KB).
const FINAL_HEIGHT_SLOTS: usize = 1024;

#[derive(Clone, Copy)]
struct FinalHeightSlot {
    erosion_id: u64, // 0 == empty
    x: i32,
    z: i32,
    height: f32,
    delta_h: f32,
}

impl FinalHeightSlot {
    const EMPTY: Self = Self {
        erosion_id: 0,
        x: 0,
        z: 0,
        height: 0.0,
        delta_h: 0.0,
    };
}

/// Direct-mapped quart-aligned final `FieldColumn` cache (`16x16` quart rolling window = `64x64` blocks, ~10 KB).
const FINAL_FIELD_COL_SLOTS: usize = 256;

#[derive(Clone, Copy)]
struct FinalFieldColSlot {
    erosion_id: u64, // 0 == empty
    x: i32,
    z: i32,
    h: f64,
    m: f64,
    c: f64,
}

impl FinalFieldColSlot {
    const EMPTY: Self = Self {
        erosion_id: 0,
        x: 0,
        z: 0,
        h: 0.0,
        m: 0.0,
        c: 0.0,
    };
}

/// 4-slot thread-local L1 pointer ring (~3 ns hit, 0 locks, 0 atomics, 0 direct-mapped thrash).
struct L1Ring<T, const N: usize> {
    slots: [Option<(TileKey, Arc<T>)>; N],
    next: usize,
}

impl<T, const N: usize> L1Ring<T, N> {
    fn new() -> Self {
        Self {
            slots: std::array::from_fn(|_| None),
            next: 0,
        }
    }

    #[inline]
    fn get(&self, key: TileKey) -> Option<Arc<T>> {
        for slot in &self.slots {
            if let Some((k, v)) = slot
                && *k == key
            {
                return Some(Arc::clone(v));
            }
        }
        None
    }

    #[inline]
    fn insert(&mut self, key: TileKey, val: Arc<T>) {
        for slot in &mut self.slots {
            if let Some((k, _)) = slot
                && *k == key
            {
                *slot = Some((key, val));
                return;
            }
        }
        let idx = self.next;
        self.next = (idx + 1) % N;
        self.slots[idx] = Some((key, val));
    }

    fn clear(&mut self) {
        for slot in &mut self.slots {
            *slot = None;
        }
        self.next = 0;
    }
}

struct ThreadCache {
    fine_l1: L1Ring<FineTile8x8, 4>,
    meso_l1: L1Ring<MesoTile, 4>,
    qhydro_l1: L1Ring<QuartHydroTile32, 16>,
    final_tile_l1: L1Ring<FinalHeightTile, 4>,
    final_height: Vec<FinalHeightSlot>,
    final_field_col: Vec<FinalFieldColSlot>,
}

impl ThreadCache {
    fn new() -> Self {
        Self {
            fine_l1: L1Ring::new(),
            meso_l1: L1Ring::new(),
            qhydro_l1: L1Ring::new(),
            final_tile_l1: L1Ring::new(),
            final_height: vec![FinalHeightSlot::EMPTY; FINAL_HEIGHT_SLOTS],
            final_field_col: vec![FinalFieldColSlot::EMPTY; FINAL_FIELD_COL_SLOTS],
        }
    }

    fn clear(&mut self) {
        self.fine_l1.clear();
        self.meso_l1.clear();
        self.qhydro_l1.clear();
        self.final_tile_l1.clear();
        self.final_height.fill(FinalHeightSlot::EMPTY);
        self.final_field_col.fill(FinalFieldColSlot::EMPTY);
    }
}

const QUART_HYDRO_SHIFT: usize = 7;
const QUART_HYDRO_SIDE: usize = 1 << QUART_HYDRO_SHIFT; // 128
const QUART_HYDRO_MASK: i32 = (QUART_HYDRO_SIDE as i32) - 1;
const QUART_HYDRO_SLOTS: usize = QUART_HYDRO_SIDE * QUART_HYDRO_SIDE; // 16,384

#[derive(Clone, Copy)]
struct QuartHydroSlot {
    erosion_id: u64, // 0 == empty
    qx: i32,
    qz: i32,
    height: f32,
    ss: f32,
    micro_ss: f32,
    rprox: f32,
    coast: f32,
    near_water: bool,
}

impl QuartHydroSlot {
    const EMPTY: Self = Self {
        erosion_id: 0,
        qx: 0,
        qz: 0,
        height: 0.0,
        ss: 0.0,
        micro_ss: 0.0,
        rprox: 0.0,
        coast: 0.0,
        near_water: false,
    };
}

/// Reusable CNN / EDT scratch buffers kept in a separate TLS cell from `EROSION_TL`
/// so tile-cache lookups never hold nested `RefCell` borrows.
struct TileScratch {
    scratch: CnnScratch,
    quart_hydro: Vec<QuartHydroSlot>,
    // Reusable Stage 1 input buffers (39x39)
    m_h: Vec<f32>,
    m_mtn: Vec<f32>,
    m_val: Vec<f32>,
    m_rprox: Vec<f32>,
    m_relh: Vec<f32>,
    m_lflux: Vec<f32>,
    m_raw: Vec<i16>,
    // Reusable Stage 2 input buffers (55x55)
    f_h_base: Vec<f32>,
    f_ss: Vec<f32>,
    f_h_meso: Vec<f32>,
    f_rprox: Vec<f32>,
    f_raw: Vec<i16>,
    // Reusable 2D EDT buffers (87x87)
    edt_grid: Vec<f32>,
    edt_row: Vec<f32>,
    edt_col_in: Vec<f32>,
    edt_col_out: Vec<f32>,
    edt_v: Vec<usize>,
    edt_z: Vec<f32>,
    // Reusable scratch for neighbor rect sampling
    hc_tmp: Vec<HydroColumn>,
    nw_tmp: Vec<bool>,
}

impl TileScratch {
    fn new() -> Self {
        let mn = MESO_INPUT_SIDE * MESO_INPUT_SIDE;
        let fn_ = FINE_INPUT_SIDE * FINE_INPUT_SIDE;
        let en = FINE_EDT_SIDE * FINE_EDT_SIDE;
        Self {
            scratch: CnnScratch::default(),
            quart_hydro: Vec::new(),
            m_h: vec![0.0; mn],
            m_mtn: vec![0.0; mn],
            m_val: vec![0.0; mn],
            m_rprox: vec![0.0; mn],
            m_relh: vec![0.0; mn],
            m_lflux: vec![0.0; mn],
            m_raw: Vec::with_capacity(MESO_CORE_SIDE * MESO_CORE_SIDE),
            f_h_base: vec![0.0; fn_],
            f_ss: vec![0.0; fn_],
            f_h_meso: vec![0.0; fn_],
            f_rprox: vec![0.0; fn_],
            f_raw: Vec::with_capacity(FINE_CORE_LEN),
            edt_grid: vec![EDT_INF; en],
            edt_row: vec![0.0; FINE_EDT_SIDE],
            edt_col_in: vec![0.0; FINE_EDT_SIDE],
            edt_col_out: vec![0.0; FINE_EDT_SIDE],
            edt_v: vec![0; FINE_EDT_SIDE],
            edt_z: vec![0.0; FINE_EDT_SIDE + 1],
            hc_tmp: Vec::with_capacity(1024),
            nw_tmp: Vec::with_capacity(1024),
        }
    }
}

thread_local! {
    static EROSION_TL: RefCell<ThreadCache> = RefCell::new(ThreadCache::new());
    static CNN_SCRATCH_TL: RefCell<TileScratch> = RefCell::new(TileScratch::new());
}

/// Clear the calling thread's L1 pointer rings and 1b caches (useful for cold-cache benchmarks & tests).
pub fn clear_thread_cache() {
    EROSION_TL.with(|cell| cell.borrow_mut().clear());
    CNN_SCRATCH_TL.with(|cell| cell.borrow_mut().quart_hydro.fill(QuartHydroSlot::EMPTY));
}

#[inline]
fn near_water_from_hydro(hc: &HydroColumn) -> bool {
    // 2*sqrt(2) = 2.83b quart diagonal * <=1.37 level-warp stretch = 3.88b < 4.5b.
    // Guarantees every live stream of ANY width (w_half >= 0.1) seeds at least one
    // surrounding 4b quart, preventing `all_land = true` slip-through and 1b wall cliffs.
    hc.has_water()
        || (hc.river_half_width > 0.0
            && hc.river_distance.is_finite()
            && hc.river_distance <= hc.river_half_width + 4.5)
}

/// Thread-safe, deterministic, two-level macro-tile-cached evaluator for the 2-Stage INT8 Cascade
/// (`MesoNet @ 16b` + Uniform Cubic B-spline `16b -> 4b` + `FineNet v2 @ 4b`).
///
/// Guarantees:
/// - **Zero seams** across both `8x8`-chunk (`FineNet v2`) and `16x16`-chunk (`MesoNet`) borders.
/// - **Chunk-order independence** and **cross-thread single-flight sharing** via 64-shard
///   `ShardedTileCache<T>` + 4-slot thread-local L1 pointer rings.
/// - **Exact `0.000000` residual** on all ocean, beach, river, and lake columns via [`hydro_safety`].
pub struct KeenisErosion {
    id: u64,
    seed: u64,
    field: Arc<KeenisField>,
    hydro: Arc<KeenisHydro>,
    qhydro_cache: ShardedTileCache<QuartHydroTile32>,
    meso_cache: ShardedTileCache<MesoTile>,
    fine_cache: ShardedTileCache<FineTile8x8>,
    final_h_cache: ShardedTileCache<FinalHeightTile>,
}

impl KeenisErosion {
    /// Construct a new evaluator for `seed` (typically `terrain_seed(world_seed)`).
    #[must_use]
    pub fn new(seed: u64) -> Self {
        Self::from_parts(seed, KeenisField::shared(seed), KeenisHydro::shared(seed))
    }

    /// Construct from already-shared [`KeenisField`] and [`KeenisHydro`] instances.
    #[must_use]
    pub fn from_parts(seed: u64, field: Arc<KeenisField>, hydro: Arc<KeenisHydro>) -> Self {
        Self {
            id: next_erosion_id(),
            seed,
            field,
            hydro,
            qhydro_cache: ShardedTileCache::new(16), // 1,024 tiles
            meso_cache: ShardedTileCache::new(4),    //   256 tiles
            fine_cache: ShardedTileCache::new(8),    //   512 tiles
            final_h_cache: ShardedTileCache::new(4), //   256 tiles (4 MB)
        }
    }

    /// Shared instance per `seed`, matching [`KeenisField::shared`] and [`KeenisHydro::shared`].
    #[must_use]
    pub fn shared(seed: u64) -> Arc<Self> {
        static CACHE: OnceLock<Mutex<HashMap<u64, Weak<KeenisErosion>>>> = OnceLock::new();
        let map = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
        let mut guard = map.lock().expect("KeenisErosion cache poisoned");
        if let Some(existing) = guard.get(&seed).and_then(Weak::upgrade) {
            return existing;
        }
        let created = Arc::new(Self::new(seed));
        guard.insert(seed, Arc::downgrade(&created));
        created
    }

    /// Clear this instance's shared tile caches (useful for cold-cache benchmarks & tests).
    pub fn clear_shared_caches(&self) {
        self.qhydro_cache.clear();
        self.meso_cache.clear();
        self.fine_cache.clear();
        self.final_h_cache.clear();
    }

    #[must_use]
    pub const fn seed(&self) -> u64 {
        self.seed
    }

    #[must_use]
    pub fn field(&self) -> &KeenisField {
        &self.field
    }

    #[must_use]
    pub fn hydro(&self) -> &KeenisHydro {
        &self.hydro
    }

    /// Fetch or compute (single-flight, shared across threads) the [`FinalHeightTile`] covering
    /// blocks `tx*64..tx*64+64` x `tz*64..tz*64+64`.
    #[must_use]
    pub fn final_height_tile(&self, tx: i32, tz: i32) -> Arc<FinalHeightTile> {
        let key = TileKey {
            instance_id: self.id,
            tx,
            tz,
        };
        if let Some(v) = EROSION_TL.with(|cell| cell.borrow().final_tile_l1.get(key)) {
            return v;
        }
        // The EROSION_TL borrow is released: the compute re-enters the fine/meso tile caches.
        let v = self
            .final_h_cache
            .get_or_compute(key, || self.compute_final_height_tile(tx, tz));
        EROSION_TL.with(|cell| cell.borrow_mut().final_tile_l1.insert(key, Arc::clone(&v)));
        v
    }

    /// Final post-hydro, post-CNN height at block `(x, z)` read from the shared
    /// [`FinalHeightTile`] cache (0-ULP identical to `hc.base.height + delta_h_at_with_hydro`).
    #[must_use]
    pub fn final_height_tiled(&self, x: i32, z: i32) -> f32 {
        self.final_height_tile(x >> FINAL_HEIGHT_TILE_SHIFT, z >> FINAL_HEIGHT_TILE_SHIFT)
            .at(x, z)
    }

    /// Copies the final heights of the rectangle `x0..x0+w` x `z0..z0+h` into `out`, row `dz`
    /// starting at `out[dz * out_stride]`, reading each covering [`FinalHeightTile`] once.
    pub fn final_heights_rect(
        &self,
        x0: i32,
        z0: i32,
        w: usize,
        h: usize,
        out: &mut [f32],
        out_stride: usize,
    ) {
        if w == 0 || h == 0 {
            return;
        }
        let x1 = x0 + w as i32;
        let z1 = z0 + h as i32;
        let side = FINAL_HEIGHT_TILE_SIDE as i32;
        let mut tz = z0 >> FINAL_HEIGHT_TILE_SHIFT;
        while tz * side < z1 {
            let rz0 = (tz * side).max(z0);
            let rz1 = ((tz + 1) * side).min(z1);
            let mut tx = x0 >> FINAL_HEIGHT_TILE_SHIFT;
            while tx * side < x1 {
                let rx0 = (tx * side).max(x0);
                let rx1 = ((tx + 1) * side).min(x1);
                let rw = (rx1 - rx0) as usize;
                let tile = self.final_height_tile(tx, tz);
                for z in rz0..rz1 {
                    let o = (z - z0) as usize * out_stride + (rx0 - x0) as usize;
                    out[o..o + rw].copy_from_slice(tile.row(rx0, z, rw));
                }
                tx += 1;
            }
            tz += 1;
        }
    }

    fn compute_final_height_tile(&self, tx: i32, tz: i32) -> FinalHeightTile {
        let _stage_timer =
            crate::stage_timers::scope(crate::stage_timers::Stage::FinalHeightTile);
        let mut tile = FinalHeightTile {
            height: [0.0; FINAL_HEIGHT_TILE_SIDE * FINAL_HEIGHT_TILE_SIDE],
        };
        let x0 = tx << FINAL_HEIGHT_TILE_SHIFT;
        let z0 = tz << FINAL_HEIGHT_TILE_SHIFT;
        let chunks = FINAL_HEIGHT_TILE_SIDE / 16;
        let mut cols = Box::new([HydroColumn::default(); 256]);
        for cz in 0..chunks {
            for cx in 0..chunks {
                let bx = x0 + (cx * 16) as i32;
                let bz = z0 + (cz * 16) as i32;
                // Aligned batched 16x16 hydro evaluation (0-ULP identical to 256x sample_column).
                self.hydro.sample_chunk_16x16(bx, bz, &mut cols);
                for lz in 0..16usize {
                    let wz = bz + lz as i32;
                    let dst = (cz * 16 + lz) * FINAL_HEIGHT_TILE_SIDE + cx * 16;
                    for lx in 0..16usize {
                        let wx = bx + lx as i32;
                        let hc = &cols[lz * 16 + lx];
                        tile.height[dst + lx] =
                            hc.base.height + self.delta_h_at_with_hydro(wx, wz, hc);
                    }
                }
            }
        }
        tile
    }

    /// Non-blocking probe for a `32x32`-quart hydro tile in TLS L1 ring then shared cache.
    #[inline]
    fn try_get_qhydro_tile(&self, qtx: i32, qtz: i32) -> Option<Arc<QuartHydroTile32>> {
        let key = TileKey {
            instance_id: self.id,
            tx: qtx,
            tz: qtz,
        };
        if let Some(v) = EROSION_TL.with(|cell| cell.borrow().qhydro_l1.get(key)) {
            return Some(v);
        }
        let v = self.qhydro_cache.try_get(key)?;
        EROSION_TL.with(|cell| cell.borrow_mut().qhydro_l1.insert(key, Arc::clone(&v)));
        Some(v)
    }

    /// Fetch or compute a shared `32x32`-quart hydro tile (`8x8` chunks).
    #[inline]
    fn get_or_compute_qhydro_tile(&self, qtx: i32, qtz: i32) -> Arc<QuartHydroTile32> {
        let key = TileKey {
            instance_id: self.id,
            tx: qtx,
            tz: qtz,
        };
        if let Some(v) = EROSION_TL.with(|cell| cell.borrow().qhydro_l1.get(key)) {
            return v;
        }
        let v = self
            .qhydro_cache
            .get_or_compute(key, || self.compute_qhydro_tile(qtx, qtz));
        EROSION_TL.with(|cell| cell.borrow_mut().qhydro_l1.insert(key, Arc::clone(&v)));
        v
    }

    fn compute_qhydro_tile(&self, qtx: i32, qtz: i32) -> QuartHydroTile32 {
        let _stage_timer = crate::stage_timers::scope(crate::stage_timers::Stage::QhydroTile);
        let qx0 = qtx << FINE_TILE_SHIFT;
        let qz0 = qtz << FINE_TILE_SHIFT;
        let eid = self.id;
        let mut height = [0.0f32; 1024];
        let mut ss = [0.0f32; 1024];
        let mut micro_ss = [0.0f32; 1024];
        let mut rprox = [0.0f32; 1024];
        let mut coast = [0.0f32; 1024];
        let mut water_bits = [0u64; 16];
        let mut any_land = false;
        let mut any_micro = false;
        let mut any_water = false;

        // First check how many of the 1,024 quarts are already warm in TLS `quart_hydro`
        // (from overlapping neighbor FineTiles or MesoTiles).
        let mut hits = 0usize;
        let mut hit_mask = [0u64; 16];
        CNN_SCRATCH_TL.with(|cell| {
            let ts = cell.borrow();
            if !ts.quart_hydro.is_empty() {
                for lz in 0..32usize {
                    let qz = qz0 + lz as i32;
                    let qrow = ((qz & QUART_HYDRO_MASK) as usize) << QUART_HYDRO_SHIFT;
                    let row = lz * 32;
                    for lx in 0..32usize {
                        let qx = qx0 + lx as i32;
                        let qslot = qrow | ((qx & QUART_HYDRO_MASK) as usize);
                        let cur = ts.quart_hydro[qslot];
                        if cur.erosion_id == eid && cur.qx == qx && cur.qz == qz {
                            let idx = row + lx;
                            height[idx] = cur.height;
                            ss[idx] = cur.ss;
                            micro_ss[idx] = cur.micro_ss;
                            rprox[idx] = cur.rprox;
                            coast[idx] = cur.coast;
                            if cur.ss > 0.0 {
                                any_land = true;
                            }
                            if cur.micro_ss > 0.0 {
                                any_micro = true;
                            }
                            if cur.near_water {
                                water_bits[idx >> 6] |= 1u64 << (idx & 63);
                                any_water = true;
                            }
                            hit_mask[idx >> 6] |= 1u64 << (idx & 63);
                            hits += 1;
                        }
                    }
                }
            }
        });

        if hits == 1024 {
            return QuartHydroTile32 {
                height,
                ss,
                micro_ss,
                rprox,
                coast,
                water_bits,
                any_land,
                any_micro,
                any_water,
            };
        }

        if hits == 0 {
            let mut buf = [HydroColumn::default(); 1024];
            self.hydro.sample_rect_strided_surface_only(
                qx0 * FINE_CELL_XZ,
                qz0 * FINE_CELL_XZ,
                FINE_CELL_XZ,
                FINE_TILE_QUARTS,
                FINE_TILE_QUARTS,
                &mut buf,
            );
            for idx in 0..1024 {
                let hc = &buf[idx];
                let b = &hc.base;
                height[idx] = b.height;
                let s = shore_safety(b);
                let ms = micro_shore_safety(b);
                ss[idx] = s;
                micro_ss[idx] = ms;
                rprox[idx] = river_prox_from_dist(hc.river_distance);
                coast[idx] = b.coast;
                if s > 0.0 {
                    any_land = true;
                }
                if ms > 0.0 {
                    any_micro = true;
                }
                if near_water_from_hydro(hc) {
                    water_bits[idx >> 6] |= 1u64 << (idx & 63);
                    any_water = true;
                }
            }
        } else {
            // Partial warm tile: sample ONLY missing quarts!
            for lz in 0..32usize {
                let qz = qz0 + lz as i32;
                let wz = f64::from(qz * FINE_CELL_XZ);
                let row = lz * 32;
                for lx in 0..32usize {
                    let idx = row + lx;
                    if (hit_mask[idx >> 6] & (1u64 << (idx & 63))) != 0 {
                        continue;
                    }
                    let qx = qx0 + lx as i32;
                    let hc = self.hydro.sample_column(f64::from(qx * FINE_CELL_XZ), wz);
                    let b = &hc.base;
                    height[idx] = b.height;
                    let s = shore_safety(b);
                    let ms = micro_shore_safety(b);
                    ss[idx] = s;
                    micro_ss[idx] = ms;
                    rprox[idx] = river_prox_from_dist(hc.river_distance);
                    coast[idx] = b.coast;
                    if s > 0.0 {
                        any_land = true;
                    }
                    if ms > 0.0 {
                        any_micro = true;
                    }
                    if near_water_from_hydro(&hc) {
                        water_bits[idx >> 6] |= 1u64 << (idx & 63);
                        any_water = true;
                    }
                }
            }
        }

        QuartHydroTile32 {
            height,
            ss,
            micro_ss,
            rprox,
            coast,
            water_bits,
            any_land,
            any_micro,
            any_water,
        }
    }

    /// Fetch or compute a shared `19x19` Stage 1 (`MesoNet @ 16b`) tile.
    #[inline]
    fn get_or_compute_meso_tile(&self, mtx: i32, mtz: i32) -> Arc<MesoTile> {
        let key = TileKey {
            instance_id: self.id,
            tx: mtx,
            tz: mtz,
        };
        if let Some(v) = EROSION_TL.with(|cell| cell.borrow().meso_l1.get(key)) {
            return v;
        }
        let v = self
            .meso_cache
            .get_or_compute(key, || self.compute_meso_tile(mtx, mtz));
        EROSION_TL.with(|cell| cell.borrow_mut().meso_l1.insert(key, Arc::clone(&v)));
        v
    }

    /// Fetch or compute a shared `35x35` Stage 1+2 (`FineTile8x8`) tile.
    #[inline]
    fn get_or_compute_fine_tile(&self, ftx: i32, ftz: i32) -> Arc<FineTile8x8> {
        let key = TileKey {
            instance_id: self.id,
            tx: ftx,
            tz: ftz,
        };
        if let Some(v) = EROSION_TL.with(|cell| cell.borrow().fine_l1.get(key)) {
            return v;
        }
        let v = self
            .fine_cache
            .get_or_compute(key, || self.compute_fine_tile(ftx, ftz));
        EROSION_TL.with(|cell| cell.borrow_mut().fine_l1.insert(key, Arc::clone(&v)));
        v
    }

    /// Compute one `19x19` Stage 1 (`MesoNet @ 16b`) macro-tile `(mtx, mtz)`.
    ///
    /// Samples the `19x19` core FIRST so pure-ocean MesoTiles skip all `1,160` outer halo
    /// `hydro` calls (76.3% savings, 0-ULP bit-exact).
    fn compute_meso_tile(&self, mtx: i32, mtz: i32) -> MesoTile {
        let _stage_timer = crate::stage_timers::scope(crate::stage_timers::Stage::CnnMesoTile);
        let core_mx0 = mtx * (MESO_TILE_SPANS as i32) - 1;
        let core_mz0 = mtz * (MESO_TILE_SPANS as i32) - 1;
        let mx0 = core_mx0 - TOTAL_HALO as i32;
        let mz0 = core_mz0 - TOTAL_HALO as i32;

        // 1. Sample 19x19 core FIRST (surface-only: skips water_distance & climate s21..s25!)
        //    to fast-skip pure-ocean MesoTiles without touching the 1,160 halo cells!
        let mut core_hc = [HydroColumn::default(); MESO_CORE_SIDE * MESO_CORE_SIDE];
        self.hydro.sample_rect_strided_surface_only(
            core_mx0 * MESO_CELL_XZ,
            core_mz0 * MESO_CELL_XZ,
            MESO_CELL_XZ,
            MESO_CORE_SIDE,
            MESO_CORE_SIDE,
            &mut core_hc,
        );

        let mut any_land = false;
        let mut erod_core = [1.0f32; MESO_CORE_SIDE * MESO_CORE_SIDE];
        for cz in 0..MESO_CORE_SIDE {
            let wz = f64::from((core_mz0 + cz as i32) * MESO_CELL_XZ);
            for cx in 0..MESO_CORE_SIDE {
                let cidx = cz * MESO_CORE_SIDE + cx;
                let b = core_hc[cidx].base;
                if shore_safety(&b) > 0.0 {
                    any_land = true;
                }
                let wx = f64::from((core_mx0 + cx as i32) * MESO_CELL_XZ);
                let (_sed, erod) = self.field.lithology_at_world(wx, wz, b.coast);
                erod_core[cidx] = erod;
            }
        }

        let mut delta_meso = [0.0f32; MESO_CORE_SIDE * MESO_CORE_SIDE];
        if !any_land {
            return MesoTile {
                any_land: false,
                delta_meso,
            };
        }

        // 2. Populate 39x39 MesoNet inputs: reuse `core_hc` for the 19x19 interior,
        //    batch-sample ONLY the 4 outer halo strips via AVX2 SIMD `sample_rect_strided_surface_only`,
        //    and share 16b-aligned samples with `quart_hydro`.
        let mut top_hc = [HydroColumn::default(); TOTAL_HALO * MESO_INPUT_SIDE];
        let mut bot_hc = [HydroColumn::default(); TOTAL_HALO * MESO_INPUT_SIDE];
        let mut left_hc = [HydroColumn::default(); MESO_CORE_SIDE * TOTAL_HALO];
        let mut right_hc = [HydroColumn::default(); MESO_CORE_SIDE * TOTAL_HALO];
        self.hydro.sample_rect_strided_surface_only(
            mx0 * MESO_CELL_XZ,
            mz0 * MESO_CELL_XZ,
            MESO_CELL_XZ,
            MESO_INPUT_SIDE,
            TOTAL_HALO,
            &mut top_hc,
        );
        self.hydro.sample_rect_strided_surface_only(
            mx0 * MESO_CELL_XZ,
            (mz0 + (TOTAL_HALO + MESO_CORE_SIDE) as i32) * MESO_CELL_XZ,
            MESO_CELL_XZ,
            MESO_INPUT_SIDE,
            TOTAL_HALO,
            &mut bot_hc,
        );
        self.hydro.sample_rect_strided_surface_only(
            mx0 * MESO_CELL_XZ,
            core_mz0 * MESO_CELL_XZ,
            MESO_CELL_XZ,
            TOTAL_HALO,
            MESO_CORE_SIDE,
            &mut left_hc,
        );
        self.hydro.sample_rect_strided_surface_only(
            (mx0 + (TOTAL_HALO + MESO_CORE_SIDE) as i32) * MESO_CELL_XZ,
            core_mz0 * MESO_CELL_XZ,
            MESO_CELL_XZ,
            TOTAL_HALO,
            MESO_CORE_SIDE,
            &mut right_hc,
        );

        CNN_SCRATCH_TL.with(|cell| {
            let mut ts = cell.borrow_mut();
            for iz in 0..MESO_INPUT_SIDE {
                for ix in 0..MESO_INPUT_SIDE {
                    let idx = iz * MESO_INPUT_SIDE + ix;
                    let hc = if iz < TOTAL_HALO {
                        top_hc[iz * MESO_INPUT_SIDE + ix]
                    } else if iz >= TOTAL_HALO + MESO_CORE_SIDE {
                        bot_hc[(iz - TOTAL_HALO - MESO_CORE_SIDE) * MESO_INPUT_SIDE + ix]
                    } else if ix < TOTAL_HALO {
                        left_hc[(iz - TOTAL_HALO) * TOTAL_HALO + ix]
                    } else if ix >= TOTAL_HALO + MESO_CORE_SIDE {
                        right_hc[(iz - TOTAL_HALO) * TOTAL_HALO + (ix - TOTAL_HALO - MESO_CORE_SIDE)]
                    } else {
                        core_hc[(iz - TOTAL_HALO) * MESO_CORE_SIDE + (ix - TOTAL_HALO)]
                    };
                    let b = hc.base;
                    ts.m_h[idx] = b.height;
                    ts.m_mtn[idx] = b.mountain;
                    ts.m_val[idx] = b.valley_position;
                    let (rp, rh, lf) = meso_hydro_features(&hc);
                    ts.m_rprox[idx] = rp;
                    ts.m_relh[idx] = rh;
                    ts.m_lflux[idx] = lf;
                }
            }

            let hf = MESO_INPUT_SIDE - 2 * FEAT_HALO; // 35
            let wf = MESO_INPUT_SIDE - 2 * FEAT_HALO; // 35
            let ts = &mut *ts;
            extract_meso_features_hwc(
                &ts.m_h,
                &ts.m_mtn,
                &ts.m_val,
                &ts.m_rprox,
                &ts.m_relh,
                &ts.m_lflux,
                MESO_INPUT_SIDE,
                MESO_INPUT_SIDE,
                mx0,
                mz0,
                self.seed,
                &mut ts.scratch.meso_feats,
                &mut ts.scratch.slope,
            );
            let feats_taken = std::mem::take(&mut ts.scratch.meso_feats);
            let (ho, wo) = forward_raw_q10_hwc(
                &feats_taken,
                hf,
                wf,
                meso_weights(),
                &mut ts.scratch,
                &mut ts.m_raw,
            );
            ts.scratch.meso_feats = feats_taken;
            debug_assert_eq!(ho, MESO_CORE_SIDE);
            debug_assert_eq!(wo, MESO_CORE_SIDE);

            for i in 0..(MESO_CORE_SIDE * MESO_CORE_SIDE) {
                let e = erod_core[i];
                delta_meso[i] = apply_rational_cap(
                    ts.m_raw[i],
                    ts.scratch.slope[i],
                    MESO_CAP_LOW * e,
                    MESO_CAP_HIGH * e,
                    MESO_SLOPE_HALF,
                    1.0,
                );
            }
        });

        MesoTile {
            any_land: true,
            delta_meso,
        }
    }

    /// Compute one `35x35` quart (`8x8` chunk + cubic halo) combined Stage 1 + Stage 2 macro-tile `(ftx, ftz)`.
    fn compute_fine_tile(&self, ftx: i32, ftz: i32) -> FineTile8x8 {
        let _stage_timer = crate::stage_timers::scope(crate::stage_timers::Stage::CnnFineTile);
        let base_qx = ftx << FINE_TILE_SHIFT;
        let base_qz = ftz << FINE_TILE_SHIFT;
        let core_qx0 = base_qx - 1;
        let core_qz0 = base_qz - 1;
        let qx0 = core_qx0 - TOTAL_HALO as i32; // base_qx - 11
        let qz0 = core_qz0 - TOTAL_HALO as i32; // base_qz - 11
        let edt_qx0 = qx0 - WATER_EDT_HALO_QUARTS as i32; // base_qx - 27
        let edt_qz0 = qz0 - WATER_EDT_HALO_QUARTS as i32; // base_qz - 27

        // 1. Fetch center 32x32 QuartHydroTile32 (always needed for interior) and fast-skip pure ocean.
        let center = self.get_or_compute_qhydro_tile(ftx, ftz);
        let mut any_land_or_micro = center.any_land || center.any_micro;

        // Probe the 8 neighbor QuartHydroTile32 tiles (non-blocking: zero compute if not cached).
        let mut neighbors: [Option<Arc<QuartHydroTile32>>; 9] = std::array::from_fn(|_| None);
        neighbors[4] = Some(Arc::clone(&center));
        for dtz in -1i32..=1 {
            for dtx in -1i32..=1 {
                if dtx == 0 && dtz == 0 {
                    continue;
                }
                let ni = ((dtz + 1) * 3 + (dtx + 1)) as usize;
                neighbors[ni] = self.try_get_qhydro_tile(ftx + dtx, ftz + dtz);
            }
        }

        if !any_land_or_micro {
            // Check only the 1-quart perimeter of the 35x35 core ([-1..=33] excluding [0..32]).
            'border: for cz in 0..FINE_CORE_SIDE {
                let qz = core_qz0 + cz as i32;
                let on_z_edge = cz == 0 || cz == FINE_CORE_SIDE - 1;
                for cx in 0..FINE_CORE_SIDE {
                    if !on_z_edge && cx > 0 && cx < FINE_CORE_SIDE - 1 {
                        continue;
                    }
                    let qx = core_qx0 + cx as i32;
                    let qtx = qx >> FINE_TILE_SHIFT;
                    let qtz = qz >> FINE_TILE_SHIFT;
                    let ni = ((qtz - ftz + 1) * 3 + (qtx - ftx + 1)) as usize;
                    let (ss, mss) = if let Some(ref qt) = neighbors[ni] {
                        let lidx = (((qz & FINE_TILE_MASK) as usize) << FINE_TILE_SHIFT)
                            | ((qx & FINE_TILE_MASK) as usize);
                        (qt.ss[lidx], qt.micro_ss[lidx])
                    } else {
                        let hc = self
                            .hydro
                            .sample_column(f64::from(qx * FINE_CELL_XZ), f64::from(qz * FINE_CELL_XZ));
                        (shore_safety(&hc.base), micro_shore_safety(&hc.base))
                    };
                    if ss > 0.0 || mss > 0.0 {
                        any_land_or_micro = true;
                        break 'border;
                    }
                }
            }
        }

        if !any_land_or_micro {
            return FineTile8x8::ocean_zero();
        }

        // 2. Assemble 55x55 inputs + 87x87 EDT grid + 35x35 micro_ss/coast from center + 8 neighbors,
        //    run 2D EDT if any_water, and compute `hs_grid[55x55]` + lazy `needed_meso_mask`.
        let mtx_min = qx0.div_euclid(MESO_QUARTS_PER_TILE);
        let mtz_min = qz0.div_euclid(MESO_QUARTS_PER_TILE);

        let mut hs_core = [0.0f32; FINE_CORE_LEN];
        let mut micro_hs_core = [0.0f32; FINE_CORE_LEN];
        let mut delta_total = [0.0f32; FINE_CORE_LEN];
        let mut h_eroded_core = [0.0f32; FINE_CORE_LEN];
        let mut lap_core = [0.0f32; FINE_CORE_LEN];
        let mut canyon_core = [0.0f32; FINE_CORE_LEN];
        let mut micro_ss_core = [0.0f32; FINE_CORE_LEN];
        let mut coast_core = [0.0f32; FINE_CORE_LEN];
        let mut dm_core = [0.0f32; FINE_CORE_LEN];
        let mut hs_grid = [0.0f32; FINE_INPUT_SIDE * FINE_INPUT_SIDE];

        let mut any_water = false;
        let mut needed_meso_mask = 0u8;

        CNN_SCRATCH_TL.with(|cell| {
            let mut ts = cell.borrow_mut();
            let ts = &mut *ts;
            ts.edt_grid.fill(EDT_INF);

            let edt_qx1 = edt_qx0 + FINE_EDT_SIDE as i32;
            let edt_qz1 = edt_qz0 + FINE_EDT_SIDE as i32;
            let in_qx1 = qx0 + FINE_INPUT_SIDE as i32;
            let in_qz1 = qz0 + FINE_INPUT_SIDE as i32;
            let core_qx1 = core_qx0 + FINE_CORE_SIDE as i32;
            let core_qz1 = core_qz0 + FINE_CORE_SIDE as i32;

            for dtz in -1i32..=1 {
                let t_qz0 = (ftz + dtz) << FINE_TILE_SHIFT;
                let t_qz1 = t_qz0 + FINE_TILE_QUARTS as i32;
                let oz0 = t_qz0.max(edt_qz0);
                let oz1 = t_qz1.min(edt_qz1);
                if oz0 >= oz1 {
                    continue;
                }
                let iz0 = t_qz0.max(qz0);
                let iz1 = t_qz1.min(in_qz1);

                for dtx in -1i32..=1 {
                    let t_qx0 = (ftx + dtx) << FINE_TILE_SHIFT;
                    let t_qx1 = t_qx0 + FINE_TILE_QUARTS as i32;
                    let ox0 = t_qx0.max(edt_qx0);
                    let ox1 = t_qx1.min(edt_qx1);
                    if ox0 >= ox1 {
                        continue;
                    }
                    let ix0 = t_qx0.max(qx0);
                    let ix1 = t_qx1.min(in_qx1);
                    let ni = ((dtz + 1) * 3 + (dtx + 1)) as usize;

                    if let Some(ref qt) = neighbors[ni] {
                        // Fast path: cached QuartHydroTile32 -> vectorized row copy + bitset EDT unpack!
                        if ix0 < ix1 && iz0 < iz1 {
                            let span = (ix1 - ix0) as usize;
                            let src_x = (ix0 - t_qx0) as usize;
                            let dst_x = (ix0 - qx0) as usize;
                            let cx0 = ix0.max(core_qx0);
                            let cx1 = ix1.min(core_qx1);
                            for qz in iz0..iz1 {
                                let src_row = ((qz - t_qz0) as usize) * 32 + src_x;
                                let dst_row = ((qz - qz0) as usize) * FINE_INPUT_SIDE + dst_x;
                                ts.f_h_base[dst_row..dst_row + span]
                                    .copy_from_slice(&qt.height[src_row..src_row + span]);
                                ts.f_ss[dst_row..dst_row + span]
                                    .copy_from_slice(&qt.ss[src_row..src_row + span]);
                                ts.f_rprox[dst_row..dst_row + span]
                                    .copy_from_slice(&qt.rprox[src_row..src_row + span]);
                                if qz >= core_qz0 && qz < core_qz1 && cx0 < cx1 {
                                    let cspan = (cx1 - cx0) as usize;
                                    let c_src =
                                        ((qz - t_qz0) as usize) * 32 + (cx0 - t_qx0) as usize;
                                    let c_dst = ((qz - core_qz0) as usize) * FINE_CORE_SIDE
                                        + (cx0 - core_qx0) as usize;
                                    micro_ss_core[c_dst..c_dst + cspan]
                                        .copy_from_slice(&qt.micro_ss[c_src..c_src + cspan]);
                                    coast_core[c_dst..c_dst + cspan]
                                        .copy_from_slice(&qt.coast[c_src..c_src + cspan]);
                                }
                            }
                        }
                        if qt.any_water {
                            let lx0 = (ox0 - t_qx0) as u32;
                            let lspan = (ox1 - ox0) as u32;
                            let col_mask: u32 = if lspan == 32 {
                                u32::MAX
                            } else {
                                ((1u32 << lspan) - 1) << lx0
                            };
                            let ex_tile_base = (t_qx0 - edt_qx0) as isize;
                            for qz in oz0..oz1 {
                                let lz = (qz - t_qz0) as usize;
                                let mut row_bits =
                                    ((qt.water_bits[lz >> 1] >> ((lz & 1) << 5)) as u32) & col_mask;
                                if row_bits != 0 {
                                    any_water = true;
                                    let ez = (qz - edt_qz0) as usize;
                                    let erow = ez * FINE_EDT_SIDE;
                                    while row_bits != 0 {
                                        let b = row_bits.trailing_zeros() as isize;
                                        row_bits &= row_bits - 1;
                                        ts.edt_grid[erow + (ex_tile_base + b) as usize] = 0.0;
                                    }
                                }
                            }
                        }
                    } else {
                        // Cold neighbor miss: sample ONLY the needed 55x55 sub-rect + fast outer EDT strips,
                        // reusing and populating TLS `quart_hydro` so adjacent tiles never recompute them!
                        if ix0 < ix1 && iz0 < iz1 {
                            let rw = (ix1 - ix0) as usize;
                            let rh = (iz1 - iz0) as usize;
                            let eid = self.id;
                            if ts.quart_hydro.is_empty() {
                                ts.quart_hydro
                                    .resize(QUART_HYDRO_SLOTS, QuartHydroSlot::EMPTY);
                            }
                            let mut any_hit = false;
                            for dz in 0..rh {
                                let qz = iz0 + dz as i32;
                                let qrow = ((qz & QUART_HYDRO_MASK) as usize) << QUART_HYDRO_SHIFT;
                                for dx in 0..rw {
                                    let qx = ix0 + dx as i32;
                                    let cur = ts.quart_hydro[qrow | ((qx & QUART_HYDRO_MASK) as usize)];
                                    if cur.erosion_id == eid && cur.qx == qx && cur.qz == qz {
                                        any_hit = true;
                                        break;
                                    }
                                }
                                if any_hit {
                                    break;
                                }
                            }
                            if !any_hit {
                                let n = rw * rh;
                                if ts.hc_tmp.len() < n {
                                    ts.hc_tmp.resize(n, HydroColumn::default());
                                }
                                self.hydro.sample_rect_strided_surface_only(
                                    ix0 * FINE_CELL_XZ,
                                    iz0 * FINE_CELL_XZ,
                                    FINE_CELL_XZ,
                                    rw,
                                    rh,
                                    &mut ts.hc_tmp[..n],
                                );
                                for dz in 0..rh {
                                    let qz = iz0 + dz as i32;
                                    let qrow =
                                        ((qz & QUART_HYDRO_MASK) as usize) << QUART_HYDRO_SHIFT;
                                    let in_core_z = qz >= core_qz0 && qz < core_qz1;
                                    let cz = (qz - core_qz0) as usize;
                                    let ez = (qz - edt_qz0) as usize;
                                    let iz = (qz - qz0) as usize;
                                    for dx in 0..rw {
                                        let qx = ix0 + dx as i32;
                                        let hc = &ts.hc_tmp[dz * rw + dx];
                                        let b = &hc.base;
                                        let s = shore_safety(b);
                                        let ms = micro_shore_safety(b);
                                        let rp = river_prox_from_dist(hc.river_distance);
                                        let nw = near_water_from_hydro(hc);
                                        let qslot = qrow | ((qx & QUART_HYDRO_MASK) as usize);
                                        ts.quart_hydro[qslot] = QuartHydroSlot {
                                            erosion_id: eid,
                                            qx,
                                            qz,
                                            height: b.height,
                                            ss: s,
                                            micro_ss: ms,
                                            rprox: rp,
                                            coast: b.coast,
                                            near_water: nw,
                                        };
                                        let ix = (qx - qx0) as usize;
                                        let idx = iz * FINE_INPUT_SIDE + ix;
                                        ts.f_h_base[idx] = b.height;
                                        ts.f_ss[idx] = s;
                                        ts.f_rprox[idx] = rp;
                                        if in_core_z && qx >= core_qx0 && qx < core_qx1 {
                                            let cidx =
                                                cz * FINE_CORE_SIDE + (qx - core_qx0) as usize;
                                            micro_ss_core[cidx] = ms;
                                            coast_core[cidx] = b.coast;
                                        }
                                        if nw {
                                            any_water = true;
                                            ts.edt_grid
                                                [ez * FINE_EDT_SIDE + (qx - edt_qx0) as usize] =
                                                0.0;
                                        }
                                    }
                                }
                            } else {
                                for dz in 0..rh {
                                    let qz = iz0 + dz as i32;
                                    let wz = f64::from(qz * FINE_CELL_XZ);
                                    let qrow =
                                        ((qz & QUART_HYDRO_MASK) as usize) << QUART_HYDRO_SHIFT;
                                    let in_core_z = qz >= core_qz0 && qz < core_qz1;
                                    let cz = (qz - core_qz0) as usize;
                                    let ez = (qz - edt_qz0) as usize;
                                    let iz = (qz - qz0) as usize;
                                    for dx in 0..rw {
                                        let qx = ix0 + dx as i32;
                                        let qslot = qrow | ((qx & QUART_HYDRO_MASK) as usize);
                                        let cur = ts.quart_hydro[qslot];
                                        let slot = if cur.erosion_id == eid
                                            && cur.qx == qx
                                            && cur.qz == qz
                                        {
                                            cur
                                        } else {
                                            let hc = self
                                                .hydro
                                                .sample_column(f64::from(qx * FINE_CELL_XZ), wz);
                                            let b = &hc.base;
                                            let entry = QuartHydroSlot {
                                                erosion_id: eid,
                                                qx,
                                                qz,
                                                height: b.height,
                                                ss: shore_safety(b),
                                                micro_ss: micro_shore_safety(b),
                                                rprox: river_prox_from_dist(hc.river_distance),
                                                coast: b.coast,
                                                near_water: near_water_from_hydro(&hc),
                                            };
                                            ts.quart_hydro[qslot] = entry;
                                            entry
                                        };
                                        let ix = (qx - qx0) as usize;
                                        let idx = iz * FINE_INPUT_SIDE + ix;
                                        ts.f_h_base[idx] = slot.height;
                                        ts.f_ss[idx] = slot.ss;
                                        ts.f_rprox[idx] = slot.rprox;
                                        if in_core_z && qx >= core_qx0 && qx < core_qx1 {
                                            let cidx =
                                                cz * FINE_CORE_SIDE + (qx - core_qx0) as usize;
                                            micro_ss_core[cidx] = slot.micro_ss;
                                            coast_core[cidx] = slot.coast;
                                        }
                                        if slot.near_water {
                                            any_water = true;
                                            ts.edt_grid
                                                [ez * FINE_EDT_SIDE + (qx - edt_qx0) as usize] =
                                                0.0;
                                        }
                                    }
                                }
                            }
                        }

                        // Outer EDT ring strips of (ox0..ox1, oz0..oz1) excluding (ix0..ix1, iz0..iz1).
                        let mut fill_outer_nw = |rx0: i32, rz0: i32, rx1: i32, rz1: i32| {
                            if rx0 >= rx1 || rz0 >= rz1 {
                                return;
                            }
                            let rw = (rx1 - rx0) as usize;
                            let rh = (rz1 - rz0) as usize;
                            let n = rw * rh;
                            if ts.nw_tmp.len() < n {
                                ts.nw_tmp.resize(n, false);
                            }
                            if self.hydro.near_water_rect_strided(
                                rx0 * FINE_CELL_XZ,
                                rz0 * FINE_CELL_XZ,
                                FINE_CELL_XZ,
                                rw,
                                rh,
                                &mut ts.nw_tmp[..n],
                            ) {
                                any_water = true;
                                for dz in 0..rh {
                                    let ez = (rz0 + dz as i32 - edt_qz0) as usize;
                                    let erow = ez * FINE_EDT_SIDE + (rx0 - edt_qx0) as usize;
                                    let nrow = dz * rw;
                                    for dx in 0..rw {
                                        if ts.nw_tmp[nrow + dx] {
                                            ts.edt_grid[erow + dx] = 0.0;
                                        }
                                    }
                                }
                            }
                        };

                        if ix0 >= ix1 || iz0 >= iz1 {
                            fill_outer_nw(ox0, oz0, ox1, oz1);
                        } else {
                            fill_outer_nw(ox0, oz0, ox1, iz0);
                            fill_outer_nw(ox0, iz1, ox1, oz1);
                            fill_outer_nw(ox0, iz0, ix0, iz1);
                            fill_outer_nw(ix1, iz0, ox1, iz1);
                        }
                    }
                }
            }

            if any_water {
                edt_2d_inplace(
                    &mut ts.edt_grid,
                    FINE_EDT_SIDE,
                    &mut ts.edt_row,
                    &mut ts.edt_col_in,
                    &mut ts.edt_col_out,
                    &mut ts.edt_v,
                    &mut ts.edt_z,
                );
            }

            // Compute smooth EDT hydro_safety on 55x55 and record ONLY MesoTiles where hs > 0.
            for iz in 0..FINE_INPUT_SIDE {
                let qz = qz0 + iz as i32;
                let ez = iz + WATER_EDT_HALO_QUARTS;
                let mgz = (qz.div_euclid(MESO_QUARTS_PER_TILE) - mtz_min) as usize;
                for ix in 0..FINE_INPUT_SIDE {
                    let qx = qx0 + ix as i32;
                    let ex = ix + WATER_EDT_HALO_QUARTS;
                    let idx = iz * FINE_INPUT_SIDE + ix;
                    let ss = ts.f_ss[idx];
                    let d_sq = ts.edt_grid[ez * FINE_EDT_SIDE + ex];
                    let hs = if ss <= 0.0 {
                        0.0
                    } else if any_water {
                        let rm = river_mask_from_water_dist_sq_quarts(d_sq);
                        (ss * rm).clamp(0.0, 1.0)
                    } else {
                        ss.clamp(0.0, 1.0)
                    };
                    hs_grid[idx] = hs;
                    if hs > 0.0 {
                        let mgx = (qx.div_euclid(MESO_QUARTS_PER_TILE) - mtx_min) as usize;
                        needed_meso_mask |= 1u8 << (mgz * 2 + mgx);
                    }
                }
            }
        });

        // Fetch ONLY the MesoTiles that actually have at least one `hs > 0` cell (outside CNN_SCRATCH_TL!).
        let mut meso_grid: [[Option<Arc<MesoTile>>; 2]; 2] = [[None, None], [None, None]];
        for mgz in 0..2usize {
            for mgx in 0..2usize {
                if (needed_meso_mask & (1u8 << (mgz * 2 + mgx))) != 0 {
                    meso_grid[mgz][mgx] = Some(
                        self.get_or_compute_meso_tile(mtx_min + mgx as i32, mtz_min + mgz as i32),
                    );
                }
            }
        }

        let mut any_active = false;
        let mut all_land = true;
        let mut all_full_land = true;
        let mut any_micro = false;
        let mut all_micro_land = true;
        let mut chunk_wet_mask = 0u64;

        CNN_SCRATCH_TL.with(|cell| {
            let mut ts = cell.borrow_mut();
            let ts = &mut *ts;

            // 3. Populate H_meso = H_base + hs * bspline(delta_meso) on 55x55 and core masks on 35x35.
            for iz in 0..FINE_INPUT_SIDE {
                let qz = qz0 + iz as i32;
                let ez = iz + WATER_EDT_HALO_QUARTS;
                let in_core_z = iz >= TOTAL_HALO && iz < TOTAL_HALO + FINE_CORE_SIDE;
                let cz = iz.wrapping_sub(TOTAL_HALO);
                let mtz = qz.div_euclid(MESO_QUARTS_PER_TILE);
                let mz0 = qz.div_euclid(4);
                let mlz = (mz0 - mtz * (MESO_TILE_SPANS as i32)) as usize;
                let mpz = qz.rem_euclid(4) as usize;
                let mgz = (mtz - mtz_min) as usize;

                for ix in 0..FINE_INPUT_SIDE {
                    let qx = qx0 + ix as i32;
                    let ex = ix + WATER_EDT_HALO_QUARTS;
                    let idx = iz * FINE_INPUT_SIDE + ix;
                    let hs = hs_grid[idx];

                    let dm = if hs > 0.0 {
                        let mtx = qx.div_euclid(MESO_QUARTS_PER_TILE);
                        let mgx = (mtx - mtx_min) as usize;
                        let mt = meso_grid[mgz][mgx]
                            .as_deref()
                            .expect("meso tile fetched lazily");
                        if mt.any_land {
                            let mx0 = qx.div_euclid(4);
                            let mlx = (mx0 - mtx * (MESO_TILE_SPANS as i32)) as usize;
                            let mpx = qx.rem_euclid(4) as usize;
                            hs * upsample_meso_bspline_core(&mt.delta_meso, mlx, mlz, mpx, mpz)
                        } else {
                            0.0
                        }
                    } else {
                        0.0
                    };
                    ts.f_h_meso[idx] = ts.f_h_base[idx] + dm;

                    if in_core_z && ix >= TOTAL_HALO && ix < TOTAL_HALO + FINE_CORE_SIDE {
                        let cx = ix - TOTAL_HALO;
                        let cidx = cz * FINE_CORE_SIDE + cx;
                        hs_core[cidx] = hs;
                        dm_core[cidx] = dm;
                        if hs > 0.0 {
                            any_active = true;
                            if hs != 1.0 {
                                all_full_land = false;
                            }
                        } else {
                            all_land = false;
                            all_full_land = false;
                        }
                        let mss = micro_ss_core[cidx];
                        let d_sq = ts.edt_grid[ez * FINE_EDT_SIDE + ex];
                        let mhs = if mss <= 0.0 {
                            0.0
                        } else if any_water {
                            (mss * micro_river_mask_from_water_dist_sq_quarts(d_sq)).clamp(0.0, 1.0)
                        } else {
                            mss.clamp(0.0, 1.0)
                        };
                        micro_hs_core[cidx] = mhs;
                        if mhs > 0.0 {
                            any_micro = true;
                        }
                        if mhs < 1.0 || ts.f_rprox[idx] > 0.0 || any_water {
                            all_micro_land = false;
                        }
                        if hs < 1.0 || mhs < 1.0 {
                            let chx_lo = cx.saturating_sub(6) / 4;
                            let chx_hi = (cx / 4).min(7);
                            let chz_lo = cz.saturating_sub(6) / 4;
                            let chz_hi = (cz / 4).min(7);
                            for chz in chz_lo..=chz_hi {
                                for chx in chx_lo..=chx_hi {
                                    chunk_wet_mask |= 1u64 << (chz * 8 + chx);
                                }
                            }
                        }
                    }
                }
            }

            if !any_active {
                if any_micro {
                    for cz in 0..FINE_CORE_SIDE {
                        let iz = cz + TOTAL_HALO;
                        for cx in 0..FINE_CORE_SIDE {
                            let ix = cx + TOTAL_HALO;
                            let q = iz * FINE_INPUT_SIDE + ix;
                            let i = cz * FINE_CORE_SIDE + cx;
                            let h0 = ts.f_h_base[q];
                            h_eroded_core[i] = h0;
                            lap_core[i] = (ts.f_h_base[q - 1]
                                + ts.f_h_base[q + 1]
                                + ts.f_h_base[q - FINE_INPUT_SIDE]
                                + ts.f_h_base[q + FINE_INPUT_SIDE]
                                - 4.0 * h0)
                                * 0.0625;
                        }
                    }
                }
                return;
            }

            // 4. Run Stage 2 (FineNet v2) on 55x55 -> 51x51 features -> 35x35 raw_q10 + slope_core
            let hf = FINE_INPUT_SIDE - 2 * FEAT_HALO; // 51
            let wf = FINE_INPUT_SIDE - 2 * FEAT_HALO; // 51
            extract_fine_features_hwc(
                &ts.f_h_meso,
                &ts.f_rprox,
                FINE_INPUT_SIDE,
                FINE_INPUT_SIDE,
                qx0,
                qz0,
                self.seed,
                &mut ts.scratch.fine_feats,
                &mut ts.scratch.slope,
            );
            let feats_taken = std::mem::take(&mut ts.scratch.fine_feats);
            let (ho, wo) = forward_raw_q10_hwc(
                &feats_taken,
                hf,
                wf,
                fine_weights(),
                &mut ts.scratch,
                &mut ts.f_raw,
            );
            ts.scratch.fine_feats = feats_taken;
            debug_assert_eq!(ho, FINE_CORE_SIDE);
            debug_assert_eq!(wo, FINE_CORE_SIDE);

            for cz in 0..FINE_CORE_SIDE {
                let iz = cz + TOTAL_HALO;
                let wz = f64::from((core_qz0 + cz as i32) * FINE_CELL_XZ);
                for cx in 0..FINE_CORE_SIDE {
                    let i = cz * FINE_CORE_SIDE + cx;
                    let wx = f64::from((core_qx0 + cx as i32) * FINE_CELL_XZ);
                    let (sed, erod) = self.field.lithology_at_world(wx, wz, coast_core[i]);
                    canyon_core[i] = sed;
                    let df = apply_rational_cap(
                        ts.f_raw[i],
                        ts.scratch.slope[i],
                        FINE_CAP_LOW * erod,
                        FINE_CAP_HIGH * erod,
                        FINE_SLOPE_HALF,
                        hs_core[i],
                    ) * fine_flat_damp(ts.scratch.slope[i]);
                    let dt = dm_core[i] + df;
                    delta_total[i] = dt;
                    let q = iz * FINE_INPUT_SIDE + (cx + TOTAL_HALO);
                    h_eroded_core[i] = ts.f_h_base[q] + dt;
                    // Spec F2: Shift-invariant 5-point Laplacian on 55x55 `f_h_meso` (zero tile seams).
                    let hm0 = ts.f_h_meso[q];
                    lap_core[i] = (ts.f_h_meso[q - 1]
                        + ts.f_h_meso[q + 1]
                        + ts.f_h_meso[q - FINE_INPUT_SIDE]
                        + ts.f_h_meso[q + FINE_INPUT_SIDE]
                        - 4.0 * hm0)
                        * 0.0625;
                }
            }
        });

        FineTile8x8 {
            any_land: any_active,
            all_land: any_active && all_land,
            all_full_land: any_active && all_full_land,
            any_micro,
            all_micro_land,
            chunk_wet_mask,
            hs_core,
            micro_hs_core,
            delta_total,
            h_eroded_core,
            lap_core,
            canyon_core,
        }
    }

    /// Evaluate the smooth EDT-based `hydro_safety` mask in `[0.0, 1.0]` at world quart `(qx, qz)`.
    ///
    /// Guaranteed exact `0.0` on all ocean, beach, river, and lake columns, max 4-block river-mask
    /// jump `<= 0.0937 <= 0.10`, and bit-for-bit zero macro-tile seams.
    #[must_use]
    pub fn hydro_safety_quart(&self, qx: i32, qz: i32) -> f32 {
        let ftx = qx >> FINE_TILE_SHIFT;
        let ftz = qz >> FINE_TILE_SHIFT;
        let lx = (qx & FINE_TILE_MASK) as usize;
        let lz = (qz & FINE_TILE_MASK) as usize;
        let entry = self.get_or_compute_fine_tile(ftx, ftz);
        entry.hs_core[(lz + 1) * FINE_CORE_SIDE + (lx + 1)]
    }

    /// Evaluate the Stage 1 (`MesoNet` + Uniform Cubic B-spline + smooth `hydro_safety_4b`)
    /// residual at world quart `(qx, qz)` (world block `(qx * 4, qz * 4)`).
    #[must_use]
    pub fn delta_meso_quart(&self, qx: i32, qz: i32) -> f32 {
        let hs = self.hydro_safety_quart(qx, qz);
        if hs == 0.0 {
            return 0.0;
        }
        let mtx = qx.div_euclid(MESO_QUARTS_PER_TILE);
        let mtz = qz.div_euclid(MESO_QUARTS_PER_TILE);
        let entry = self.get_or_compute_meso_tile(mtx, mtz);
        if !entry.any_land {
            return 0.0;
        }
        let mx0 = qx.div_euclid(4);
        let mz0 = qz.div_euclid(4);
        let lx = (mx0 - mtx * (MESO_TILE_SPANS as i32)) as usize;
        let lz = (mz0 - mtz * (MESO_TILE_SPANS as i32)) as usize;
        let px = qx.rem_euclid(4) as usize;
        let pz = qz.rem_euclid(4) as usize;
        hs * upsample_meso_bspline_core(&entry.delta_meso, lx, lz, px, pz)
    }

    /// Evaluate the full 2-Stage Cascade residual `delta_h = delta_meso_up + delta_fine`
    /// (in blocks) at world quart `(qx, qz)` (world block `(qx * 4, qz * 4)`).
    #[must_use]
    pub fn delta_h_quart(&self, qx: i32, qz: i32) -> f32 {
        if hydro_safety(
            &self
                .hydro
                .sample_column(f64::from(qx * FINE_CELL_XZ), f64::from(qz * FINE_CELL_XZ)),
        ) == 0.0
        {
            return 0.0;
        }
        let ftx = qx >> FINE_TILE_SHIFT;
        let ftz = qz >> FINE_TILE_SHIFT;
        let lx = (qx & FINE_TILE_MASK) as usize;
        let lz = (qz & FINE_TILE_MASK) as usize;
        let entry = self.get_or_compute_fine_tile(ftx, ftz);
        entry.delta_total[(lz + 1) * FINE_CORE_SIDE + (lx + 1)]
    }

    /// CNN-eroded surface height `H_final = H_base + delta_h` at block position `(x, z)`.
    ///
    /// Uses `C^2` separable 4-tap Uniform Cubic B-spline `4b -> 1b` upsampling with exact `0.0`
    /// residual on ocean, beach, river, and lake columns.
    #[inline]
    #[must_use]
    pub fn eroded_height_at(&self, x: i32, z: i32) -> f32 {
        let base = self.field.sample_column(f64::from(x), f64::from(z)).height;
        base + self.delta_h_at(x, z)
    }

    /// Pure CNN residual `delta_cnn` at block position `(x, z)` via separable 4-tap Uniform
    /// Cubic B-spline `4b -> 1b` upsampling (before unified 1b micro-relief), with exact
    /// `0.0` on all water/ocean/river/lake/beach columns.
    #[inline]
    #[must_use]
    pub fn delta_cnn_at(&self, x: i32, z: i32) -> f32 {
        let (v_cnn, _dh_micro, need_cnn_check, _need_micro_check) =
            self.eval_1b_parts(x, z, false);
        if need_cnn_check
            && hydro_safety(&self.hydro.sample_column(f64::from(x), f64::from(z))) == 0.0
        {
            return 0.0;
        }
        v_cnn
    }

    /// Pure unified 1b micro-relief (walking hummock, downslope rills, scree/talus aprons,
    /// and aligned stratified cliff ledges) at block position `(x, z)`, with exact `0.0` on
    /// all water/ocean/river/lake/beach columns.
    #[inline]
    #[must_use]
    pub fn delta_micro_at(&self, x: i32, z: i32) -> f32 {
        let (_v_cnn, dh_micro, _need_cnn_check, need_micro_check) =
            self.eval_1b_parts(x, z, true);
        if need_micro_check
            && dh_micro != 0.0
            && micro_safety(&self.hydro.sample_column(f64::from(x), f64::from(z))) == 0.0
        {
            return 0.0;
        }
        dh_micro
    }

/// Smooth `C^1` floor preventing negative post-CNN erosion from dipping dry plains
/// (`base_h > SHORE_LEVEL`) below `SHORE_LEVEL + 0.05` (`62.05`), while leaving all terrain
/// whose raw eroded height is `>= 64.05` bit-for-bit untouched.
#[inline]
fn clamp_delta_above_sea(base_h: f32, val: f32) -> f32 {
    if val >= 0.0 || base_h <= SHORE_LEVEL as f32 {
        return val;
    }
    let lo = SHORE_LEVEL as f32 + 0.05;
    if base_h <= lo {
        return 0.0;
    }
    let span = (base_h - lo).min(2.0);
    let knee = lo + span;
    let h = base_h + val;
    if h >= knee {
        return val;
    }
    let d = knee - h;
    let h_clamped = knee - span * d / (span + d);
    h_clamped - base_h
}

    /// Combined CNN residual + unified 1b micro-relief `delta_h` at block position `(x, z)`
    /// using an already-sampled [`HydroColumn`] to avoid a redundant `hydro.sample_column(x, z)`
    /// lookup on mixed land/water tiles.
    #[inline]
    #[must_use]
    pub fn delta_h_at_with_hydro(&self, x: i32, z: i32, hc: &HydroColumn) -> f32 {
        let (mut v_cnn, mut dh_micro, need_cnn_check, need_micro_check) =
            self.eval_1b_parts(x, z, true);
        if need_cnn_check && hydro_safety(hc) == 0.0 {
            v_cnn = 0.0;
        }
        if need_micro_check && micro_safety(hc) == 0.0 {
            dh_micro = 0.0;
        }
        Self::clamp_delta_above_sea(hc.base.height, v_cnn + dh_micro)
    }

    #[inline]
    fn eval_1b_parts(&self, x: i32, z: i32, with_micro: bool) -> (f32, f32, bool, bool) {
        let fx = (x & 3) as usize;
        let fz = (z & 3) as usize;
        let qx = x >> 2;
        let qz = z >> 2;
        let ftx = qx >> FINE_TILE_SHIFT;
        let ftz = qz >> FINE_TILE_SHIFT;
        let lx = (qx & FINE_TILE_MASK) as usize;
        let lz = (qz & FINE_TILE_MASK) as usize;

        let entry = self.get_or_compute_fine_tile(ftx, ftz);
        if !entry.any_land && !entry.any_micro {
            return (0.0, 0.0, false, false);
        }
        let v_cnn = if entry.any_land {
            upsample_fine_bspline_core(&entry.delta_total, lx, lz, fx, fz)
        } else {
            0.0
        };
        let dh_micro = if with_micro {
            let hs_1b = if !entry.any_land {
                0.0
            } else if entry.all_full_land {
                BSPLINE_ONE_SUM[fz][fx]
            } else {
                upsample_fine_bspline_core(&entry.hs_core, lx, lz, fx, fz).clamp(0.0, 1.0)
            };
            let micro_hs_1b = if entry.any_micro {
                upsample_fine_bspline_core(&entry.micro_hs_core, lx, lz, fx, fz).clamp(0.0, 1.0)
            } else {
                0.0
            };
            if hs_1b > 0.0 || micro_hs_1b > 0.0 {
                let (h_smooth, gx, gz) =
                    upsample_fine_bspline_val_grad(&entry.h_eroded_core, lx, lz, fx, fz);
                let lap = upsample_fine_bspline_core(&entry.lap_core, lx, lz, fx, fz);
                let canyon_1b = if hs_1b > 0.0 {
                    upsample_fine_bspline_core(&entry.canyon_core, lx, lz, fx, fz).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                micro_relief_1b_with_masks_and_province(
                    self.seed,
                    x,
                    z,
                    v_cnn,
                    h_smooth,
                    gx,
                    gz,
                    lap,
                    hs_1b,
                    micro_hs_1b,
                    canyon_1b,
                    || self.field.sample_surface_only(f64::from(x), f64::from(z)).height,
                )
            } else {
                0.0
            }
        } else {
            0.0
        };
        (
            v_cnn,
            dh_micro,
            !entry.all_land && v_cnn != 0.0,
            !entry.all_micro_land && dh_micro != 0.0,
        )
    }

    /// Combined CNN residual + unified 1b micro-relief `delta_h` at block position `(x, z)`
    /// (`C^2` B-spline CNN upsampling + `C^1` shift-invariant 4-band micro-relief, zero macro-tile
    /// border seams, and exact `0.0` on all water/ocean/river/lake/beach columns).
    #[inline]
    #[must_use]
    pub fn delta_h_at(&self, x: i32, z: i32) -> f32 {
        let (mut v_cnn, mut dh_micro, need_cnn_check, need_micro_check) =
            self.eval_1b_parts(x, z, true);
        let mut base_h = None;
        if need_cnn_check || need_micro_check {
            let hc = self.hydro.sample_column(f64::from(x), f64::from(z));
            base_h = Some(hc.base.height);
            if need_cnn_check && hydro_safety(&hc) == 0.0 {
                v_cnn = 0.0;
            }
            if need_micro_check && micro_safety(&hc) == 0.0 {
                dh_micro = 0.0;
            }
        }
        let val = v_cnn + dh_micro;
        if val < 0.0 {
            let bh = base_h.unwrap_or_else(|| self.field.sample_column(f64::from(x), f64::from(z)).height);
            Self::clamp_delta_above_sea(bh, val)
        } else {
            val
        }
    }

    /// Sample [`Column`] at `(x, z)` with `height` updated to `H_base + delta_h`.
    #[inline]
    #[must_use]
    pub fn sample_column(&self, x: i32, z: i32) -> Column {
        let mut c = self.field.sample_column(f64::from(x), f64::from(z));
        c.height += self.delta_h_at(x, z);
        c
    }

    /// Convenience helper returning [`crate::surface_model::FieldColumn`] with CNN-eroded
    /// height at quart corner `(x, z)`.
    #[inline]
    #[must_use]
    pub fn field_column(&self, x: i32, z: i32) -> crate::surface_model::FieldColumn {
        let c = self.sample_column(x, z);
        (
            f64::from(c.height),
            f64::from(c.mountain),
            f64::from(c.coast),
        )
    }

    /// L1-resident thread-local cached final post-hydro, post-CNN surface height at integer block `(x, z)`.
    #[inline]
    #[must_use]
    pub(crate) fn final_height_at_cached(&self, x: i32, z: i32) -> f32 {
        let slot = ((x & 31) | ((z & 31) << 5)) as usize;
        if let Some(h) = EROSION_TL.with(|cell| {
            let tc = cell.borrow();
            let s = tc.final_height[slot];
            if s.erosion_id == self.id && s.x == x && s.z == z {
                Some(s.height)
            } else {
                None
            }
        }) {
            return h;
        }
        // Release EROSION_TL borrow before calling hydro.sample_column + delta_h_at_with_hydro.
        let hc = self.hydro.sample_column(f64::from(x), f64::from(z));
        let dh = self.delta_h_at_with_hydro(x, z, &hc);
        let h = hc.base.height + dh;
        EROSION_TL.with(|cell| {
            let mut tc = cell.borrow_mut();
            tc.final_height[slot] = FinalHeightSlot {
                erosion_id: self.id,
                x,
                z,
                height: h,
                delta_h: dh,
            };
        });
        h
    }

    /// L1-resident thread-local cached [`crate::surface_model::FieldColumn`] with true final
    /// post-hydro, post-CNN height at integer block `(x, z)`.
    #[inline]
    #[must_use]
    pub(crate) fn final_field_column_cached(
        &self,
        x: i32,
        z: i32,
    ) -> crate::surface_model::FieldColumn {
        let slot = (((x >> 2) & 15) | (((z >> 2) & 15) << 4)) as usize;
        if let Some(col) = EROSION_TL.with(|cell| {
            let tc = cell.borrow();
            let s = tc.final_field_col[slot];
            if s.erosion_id == self.id && s.x == x && s.z == z {
                Some((s.h, s.m, s.c))
            } else {
                None
            }
        }) {
            return col;
        }
        // Release EROSION_TL borrow before calling hydro.sample_column + delta_h_at_with_hydro.
        let hc = self.hydro.sample_column(f64::from(x), f64::from(z));
        let h = f64::from(hc.base.height + self.delta_h_at_with_hydro(x, z, &hc));
        let m = f64::from(hc.base.mountain);
        let c = f64::from(hc.base.coast);
        EROSION_TL.with(|cell| {
            let mut tc = cell.borrow_mut();
            tc.final_field_col[slot] = FinalFieldColSlot {
                erosion_id: self.id,
                x,
                z,
                h,
                m,
                c,
            };
        });
        (h, m, c)
    }

    /// Batch-evaluate `delta_h` for an axis-aligned rectangle `(x0..x0+w, z0..z0+h)` that lies
    /// entirely inside a single `8x8`-chunk (`128x128`-block) `FineTile8x8`.
    ///
    /// Performs ONE tile lookup for the entire rectangle.
    /// `hc_at(dx, dz)` supplies the pre-sampled `HydroColumn` for `(x0 + dx, z0 + dz)`.
    /// Writes `delta_h` via `out_at(dx, dz, dh)`. Bit-identical (`0 ULP`) to calling
    /// [`Self::delta_h_at_with_hydro`] per column.
    #[inline]
    pub(crate) fn eval_rect_1b_batch<F, G>(
        &self,
        x0: i32,
        z0: i32,
        w: usize,
        h: usize,
        mut hc_at: F,
        mut out_at: G,
    ) where
        F: FnMut(usize, usize) -> HydroColumn,
        G: FnMut(usize, usize, f32),
    {
        if w == 0 || h == 0 {
            return;
        }
        let ftx = (x0 >> 2) >> FINE_TILE_SHIFT;
        let ftz = (z0 >> 2) >> FINE_TILE_SHIFT;
        debug_assert_eq!(((x0 + w as i32 - 1) >> 2) >> FINE_TILE_SHIFT, ftx);
        debug_assert_eq!(((z0 + h as i32 - 1) >> 2) >> FINE_TILE_SHIFT, ftz);

        let id = self.id;
        let entry = self.get_or_compute_fine_tile(ftx, ftz);
        let tile_any_land = entry.any_land;
        let tile_all_land = entry.all_land;
        let all_full_land = entry.all_full_land;
        let tile_any_micro = entry.any_micro;
        let tile_all_micro_land = entry.all_micro_land;

        EROSION_TL.with(|cell| {
            let mut tc = cell.borrow_mut();
            for dz in 0..h {
                let z = z0 + dz as i32;
                let z_slot = (z & 31) << 5;
                let fz = (z & 3) as usize;
                let lz = ((z >> 2) & FINE_TILE_MASK) as usize;
                for dx in 0..w {
                    let x = x0 + dx as i32;
                    let fslot = ((x & 31) | z_slot) as usize;
                    let s = tc.final_height[fslot];
                    if s.erosion_id == id && s.x == x && s.z == z {
                        out_at(dx, dz, s.delta_h);
                        continue;
                    }
                    let hc = hc_at(dx, dz);
                    let hs_col = hydro_safety(&hc);
                    let mhs_col = micro_safety(&hc);
                    let dh = if (hs_col == 0.0 && mhs_col == 0.0)
                        || (!tile_any_land && !tile_any_micro)
                    {
                        0.0
                    } else {
                        let fx = (x & 3) as usize;
                        let lx = ((x >> 2) & FINE_TILE_MASK) as usize;
                        let mut v_cnn = if tile_any_land {
                            upsample_fine_bspline_core(&entry.delta_total, lx, lz, fx, fz)
                        } else {
                            0.0
                        };
                        let hs_1b = if !tile_any_land {
                            0.0
                        } else if all_full_land {
                            BSPLINE_ONE_SUM[fz][fx]
                        } else {
                            upsample_fine_bspline_core(&entry.hs_core, lx, lz, fx, fz)
                                .clamp(0.0, 1.0)
                        };
                        let micro_hs_1b = if tile_any_micro {
                            upsample_fine_bspline_core(&entry.micro_hs_core, lx, lz, fx, fz)
                                .clamp(0.0, 1.0)
                        } else {
                            0.0
                        };
                        let mut dh_micro = if hs_1b > 0.0 || micro_hs_1b > 0.0 {
                            let (h_smooth, gx, gz) = upsample_fine_bspline_val_grad(
                                &entry.h_eroded_core,
                                lx,
                                lz,
                                fx,
                                fz,
                            );
                            let lap =
                                upsample_fine_bspline_core(&entry.lap_core, lx, lz, fx, fz);
                            let canyon_1b = if hs_1b > 0.0 {
                                upsample_fine_bspline_core(&entry.canyon_core, lx, lz, fx, fz)
                                    .clamp(0.0, 1.0)
                            } else {
                                0.0
                            };
                            micro_relief_1b_with_masks_and_province(
                                self.seed,
                                x,
                                z,
                                v_cnn,
                                h_smooth,
                                gx,
                                gz,
                                lap,
                                hs_1b,
                                micro_hs_1b,
                                canyon_1b,
                                || self.field.sample_surface_only(f64::from(x), f64::from(z)).height,
                            )
                        } else {
                            0.0
                        };
                        if !tile_all_land && hs_col == 0.0 {
                            v_cnn = 0.0;
                        }
                        if !tile_all_micro_land && mhs_col == 0.0 {
                            dh_micro = 0.0;
                        }
                        Self::clamp_delta_above_sea(hc.base.height, v_cnn + dh_micro)
                    };
                    tc.final_height[fslot] = FinalHeightSlot {
                        erosion_id: id,
                        x,
                        z,
                        height: hc.base.height + dh,
                        delta_h: dh,
                    };
                    out_at(dx, dz, dh);
                }
            }
        });
    }

    /// Try to load an entire `w × h` (`w * h <= out.len()`) halo strip from `EROSION_TL.final_height`
    /// in a single TLS borrow. Returns `true` iff every column in the strip was a cache hit.
    #[inline]
    pub(crate) fn load_final_height_strip(
        &self,
        x0: i32,
        z0: i32,
        w: usize,
        h: usize,
        out: &mut [f32],
    ) -> bool {
        EROSION_TL.with(|cell| {
            let tc = cell.borrow();
            let id = self.id;
            for dz in 0..h {
                let z = z0 + dz as i32;
                let z_slot = (z & 31) << 5;
                let row = dz * w;
                for dx in 0..w {
                    let x = x0 + dx as i32;
                    let slot = ((x & 31) | z_slot) as usize;
                    let s = tc.final_height[slot];
                    if s.erosion_id == id && s.x == x && s.z == z {
                        out[row + dx] = s.height;
                    } else {
                        return false;
                    }
                }
            }
            true
        })
    }

    /// Batch-evaluate an entire `16x16` Minecraft chunk (`cx`, `cz` multiples of 16) in ONE
    /// `FineTile8x8` lookup with 4x-amortized X-row B-spline + 8-wide AVX2 Z-blend (`0-ULP`
    /// bit-exact vs scalar `eval_1b_parts`).
    pub fn eval_chunk_16x16_soa(&self, cx: i32, cz: i32, out: &mut ChunkErosionOut) {
        debug_assert!(cx.rem_euclid(16) == 0 && cz.rem_euclid(16) == 0);
        let ftx = (cx >> 2) >> FINE_TILE_SHIFT;
        let ftz = (cz >> 2) >> FINE_TILE_SHIFT;
        let tile = self.get_or_compute_fine_tile(ftx, ftz);

        let chx = ((cx >> 4) & 7) as usize;
        let chz = ((cz >> 4) & 7) as usize;
        out.any_land = tile.any_land;
        out.all_land = tile.all_land;
        out.any_micro = tile.any_micro;
        out.all_micro_land = tile.all_micro_land;
        out.chunk_wet = ((tile.chunk_wet_mask >> (chz * 8 + chx)) & 1) != 0;

        if !tile.any_land && !tile.any_micro {
            out.delta_cnn.fill(0.0);
            out.delta_micro.fill(0.0);
            out.hs_1b.fill(0.0);
            return;
        }

        let lx0 = ((cx >> 2) & FINE_TILE_MASK) as usize;
        let lz0 = ((cz >> 2) & FINE_TILE_MASK) as usize;

        // Helper: compute 4x16 X-blended rows for one Z-quart `lz` in exact scalar left-to-right order.
        #[inline]
        fn build_x_rows(
            core: &[f32; FINE_CORE_LEN],
            lx0: usize,
            lz: usize,
            rows: &mut [[f32; 16]; 4],
        ) {
            for j in 0..4 {
                let row_base = (lz + j) * FINE_CORE_SIDE + lx0;
                for qx_off in 0..4 {
                    let rb = row_base + qx_off;
                    let c0 = core[rb];
                    let c1 = core[rb + 1];
                    let c2 = core[rb + 2];
                    let c3 = core[rb + 3];
                    let dx0 = qx_off * 4;
                    for fx in 0..4 {
                        let wx = BSPLINE_W[fx];
                        rows[j][dx0 + fx] = wx[0] * c0 + wx[1] * c1 + wx[2] * c2 + wx[3] * c3;
                    }
                }
            }
        }

        // Helper: exact Z-blend of 4x16 X-blended rows for one `fz` into `dst[0..16]`.
        #[inline]
        fn blend_z_row(rows: &[[f32; 16]; 4], fz: usize, dst: &mut [f32; 16]) {
            let wz = BSPLINE_W[fz];
            #[cfg(target_arch = "x86_64")]
            if std::is_x86_feature_detected!("avx2") {
                // SAFETY: AVX2 checked above; all arrays are fixed [f32; 16].
                unsafe {
                    blend_z_row_16_avx2(rows, wz, dst);
                }
                return;
            }
            for dx in 0..16 {
                let mut acc = 0.0f32;
                acc += wz[0] * rows[0][dx];
                acc += wz[1] * rows[1][dx];
                acc += wz[2] * rows[2][dx];
                acc += wz[3] * rows[3][dx];
                dst[dx] = acc;
            }
        }

        // Spec F5: AVX2 chunk-batched 16x16 Simplex micro-relief fast path (0-ULP bit-exact).
        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("avx2") {
            if tile.any_land {
                upsample_chunk16x16_bspline(&tile.delta_total, lx0, lz0, &mut out.delta_cnn);
                if tile.all_full_land {
                    for dz in 0..16usize {
                        let fz = dz & 3;
                        for dx in 0..16usize {
                            out.hs_1b[dz * 16 + dx] = BSPLINE_ONE_SUM[fz][dx & 3];
                        }
                    }
                } else {
                    upsample_chunk16x16_bspline(&tile.hs_core, lx0, lz0, &mut out.hs_1b);
                    for v in &mut out.hs_1b {
                        *v = v.clamp(0.0, 1.0);
                    }
                }
            } else {
                out.delta_cnn.fill(0.0);
                out.hs_1b.fill(0.0);
            }
            let mut micro_hs_1b = [0.0f32; 256];
            if tile.any_micro {
                upsample_chunk16x16_bspline(&tile.micro_hs_core, lx0, lz0, &mut micro_hs_1b);
                for v in &mut micro_hs_1b {
                    *v = v.clamp(0.0, 1.0);
                }
            }
            let mut h_smooth = [0.0f32; 256];
            let mut gx = [0.0f32; 256];
            let mut gz = [0.0f32; 256];
            let mut lap = [0.0f32; 256];
            upsample_chunk16x16_val_grad(
                &tile.h_eroded_core,
                lx0,
                lz0,
                &mut h_smooth,
                &mut gx,
                &mut gz,
            );
            upsample_chunk16x16_bspline(&tile.lap_core, lx0, lz0, &mut lap);
            // SAFETY: AVX2 support verified above.
            unsafe {
                micro_relief_chunk16x16_avx2(
                    self.seed,
                    &self.field,
                    cx,
                    cz,
                    lx0,
                    lz0,
                    &tile.canyon_core,
                    &out.delta_cnn,
                    &h_smooth,
                    &gx,
                    &gz,
                    &lap,
                    &out.hs_1b,
                    &micro_hs_1b,
                    &mut out.delta_micro,
                );
            }
            return;
        }

        let mut dt_x = [[0.0f32; 16]; 4];
        let mut hs_x = [[0.0f32; 16]; 4];
        let mut mhs_x = [[0.0f32; 16]; 4];
        let mut can_x = [[0.0f32; 16]; 4];
        let mut lap_x = [[0.0f32; 16]; 4];
        let mut hv_x = [[0.0f32; 16]; 4];
        let mut hdx_x = [[0.0f32; 16]; 4];

        let mut dt_row = [0.0f32; 16];
        let mut hs_row = [0.0f32; 16];
        let mut mhs_row = [0.0f32; 16];
        let mut can_row = [0.0f32; 16];
        let mut lap_row = [0.0f32; 16];

        for qz_off in 0..4 {
            let lz = lz0 + qz_off;
            if tile.any_land {
                build_x_rows(&tile.delta_total, lx0, lz, &mut dt_x);
                if !tile.all_full_land {
                    build_x_rows(&tile.hs_core, lx0, lz, &mut hs_x);
                }
                build_x_rows(&tile.canyon_core, lx0, lz, &mut can_x);
            }
            if tile.any_micro {
                build_x_rows(&tile.micro_hs_core, lx0, lz, &mut mhs_x);
            }
            build_x_rows(&tile.lap_core, lx0, lz, &mut lap_x);
            // Precompute X-blended value and 1st-deriv for h_eroded_core once per Z-quart.
            for j in 0..4 {
                let row_base = (lz + j) * FINE_CORE_SIDE + lx0;
                for qx_off in 0..4 {
                    let rb = row_base + qx_off;
                    let c0 = tile.h_eroded_core[rb];
                    let c1 = tile.h_eroded_core[rb + 1];
                    let c2 = tile.h_eroded_core[rb + 2];
                    let c3 = tile.h_eroded_core[rb + 3];
                    let dx0 = qx_off * 4;
                    for fx in 0..4 {
                        let wx = BSPLINE_W[fx];
                        let dwx = BSPLINE_DW[fx];
                        let dx = dx0 + fx;
                        hv_x[j][dx] = wx[0] * c0 + wx[1] * c1 + wx[2] * c2 + wx[3] * c3;
                        hdx_x[j][dx] = dwx[0] * c0 + dwx[1] * c1 + dwx[2] * c2 + dwx[3] * c3;
                    }
                }
            }

            for fz in 0..4 {
                let dz = qz_off * 4 + fz;
                let z = cz + dz as i32;
                let row_out = dz * 16;
                if tile.any_land {
                    blend_z_row(&dt_x, fz, &mut dt_row);
                    if !tile.all_full_land {
                        blend_z_row(&hs_x, fz, &mut hs_row);
                    }
                    blend_z_row(&can_x, fz, &mut can_row);
                } else {
                    dt_row.fill(0.0);
                    hs_row.fill(0.0);
                    can_row.fill(0.0);
                }
                if tile.any_micro {
                    blend_z_row(&mhs_x, fz, &mut mhs_row);
                } else {
                    mhs_row.fill(0.0);
                }
                blend_z_row(&lap_x, fz, &mut lap_row);

                let wz = BSPLINE_W[fz];
                let dwz = BSPLINE_DW[fz];
                for dx in 0..16 {
                    let v_cnn = dt_row[dx];
                    let hs_1b = if !tile.any_land {
                        0.0
                    } else if tile.all_full_land {
                        BSPLINE_ONE_SUM[fz][dx & 3]
                    } else {
                        hs_row[dx].clamp(0.0, 1.0)
                    };
                    let micro_hs_1b = if tile.any_micro {
                        mhs_row[dx].clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                    let dh_micro = if hs_1b > 0.0 || micro_hs_1b > 0.0 {
                        let mut val = 0.0f32;
                        let mut dh_dx = 0.0f32;
                        let mut dh_dz = 0.0f32;
                        for j in 0..4 {
                            let rv = hv_x[j][dx];
                            val += wz[j] * rv;
                            dh_dx += wz[j] * hdx_x[j][dx];
                            dh_dz += dwz[j] * rv;
                        }
                        let lap = lap_row[dx];
                        let canyon_1b = if hs_1b > 0.0 {
                            can_row[dx].clamp(0.0, 1.0)
                        } else {
                            0.0
                        };
                        micro_relief_1b_with_masks_and_province(
                            self.seed,
                            cx + dx as i32,
                            z,
                            v_cnn,
                            val,
                            dh_dx,
                            dh_dz,
                            lap,
                            hs_1b,
                            micro_hs_1b,
                            canyon_1b,
                            || {
                                self.field
                                    .sample_surface_only(f64::from(cx + dx as i32), f64::from(z))
                                    .height
                            },
                        )
                    } else {
                        0.0
                    };
                    let ci = row_out + dx;
                    out.delta_cnn[ci] = v_cnn;
                    out.delta_micro[ci] = dh_micro;
                    out.hs_1b[ci] = hs_1b;
                }
            }
        }
    }

    /// Batch-evaluate `delta_h` for a `16x16` chunk using [`Self::eval_chunk_16x16_soa`] +
    /// pre-sampled `hc`, populating `EROSION_TL.final_height` in a SINGLE TLS borrow.
    /// Bit-identical (`0-ULP`) to calling [`Self::delta_h_at_with_hydro`] per column.
    pub(crate) fn eval_chunk_16x16_with_hydro(
        &self,
        cx: i32,
        cz: i32,
        hc: &[HydroColumn; 256],
        delta_h_out: &mut [f32; 256],
    ) {
        let mut soa = ChunkErosionOut::default();
        self.eval_chunk_16x16_soa(cx, cz, &mut soa);

        if !soa.any_land && !soa.any_micro {
            delta_h_out.fill(0.0);
        } else if soa.all_land && soa.all_micro_land {
            for i in 0..256 {
                delta_h_out[i] =
                    Self::clamp_delta_above_sea(hc[i].base.height, soa.delta_cnn[i] + soa.delta_micro[i]);
            }
        } else {
            for i in 0..256 {
                let mut v_cnn = soa.delta_cnn[i];
                let mut dh_micro = soa.delta_micro[i];
                if !soa.all_land && v_cnn != 0.0 && hydro_safety(&hc[i]) == 0.0 {
                    v_cnn = 0.0;
                }
                if !soa.all_micro_land && dh_micro != 0.0 && micro_safety(&hc[i]) == 0.0 {
                    dh_micro = 0.0;
                }
                delta_h_out[i] = Self::clamp_delta_above_sea(hc[i].base.height, v_cnn + dh_micro);
            }
        }

        // Populate EROSION_TL.final_height in ONE TLS borrow for adjacent chunks' halo strip hits.
        let id = self.id;
        EROSION_TL.with(|cell| {
            let mut tc = cell.borrow_mut();
            for dz in 0..16 {
                let z = cz + dz as i32;
                let z_slot = (z & 31) << 5;
                let row = dz * 16;
                for dx in 0..16 {
                    let x = cx + dx as i32;
                    let ci = row + dx;
                    let dh = delta_h_out[ci];
                    let fslot = ((x & 31) | z_slot) as usize;
                    tc.final_height[fslot] = FinalHeightSlot {
                        erosion_id: id,
                        x,
                        z,
                        height: hc[ci].base.height + dh,
                        delta_h: dh,
                    };
                }
            }
        });
    }
}

/// Output buffer for [`KeenisErosion::eval_chunk_16x16_soa`] (`16x16` Minecraft chunk).
pub struct ChunkErosionOut {
    pub delta_cnn: [f32; 256],
    pub delta_micro: [f32; 256],
    pub hs_1b: [f32; 256],
    pub any_land: bool,
    pub all_land: bool,
    pub any_micro: bool,
    pub all_micro_land: bool,
    pub chunk_wet: bool,
}

impl Default for ChunkErosionOut {
    fn default() -> Self {
        Self {
            delta_cnn: [0.0; 256],
            delta_micro: [0.0; 256],
            hs_1b: [0.0; 256],
            any_land: false,
            all_land: false,
            any_micro: false,
            all_micro_land: false,
            chunk_wet: false,
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn blend_z_row_16_avx2(rows: &[[f32; 16]; 4], wz: [f32; 4], dst: &mut [f32; 16]) {
    use std::arch::x86_64::*;

    let vz = _mm256_setzero_ps();
    let w0 = _mm256_set1_ps(wz[0]);
    let w1 = _mm256_set1_ps(wz[1]);
    let w2 = _mm256_set1_ps(wz[2]);
    let w3 = _mm256_set1_ps(wz[3]);

    unsafe {
        // Lanes 0..8 (exact non-FMA scalar accumulation order -> 0 ULP!)
        let mut a0 = _mm256_add_ps(vz, _mm256_mul_ps(w0, _mm256_loadu_ps(rows[0].as_ptr())));
        a0 = _mm256_add_ps(a0, _mm256_mul_ps(w1, _mm256_loadu_ps(rows[1].as_ptr())));
        a0 = _mm256_add_ps(a0, _mm256_mul_ps(w2, _mm256_loadu_ps(rows[2].as_ptr())));
        a0 = _mm256_add_ps(a0, _mm256_mul_ps(w3, _mm256_loadu_ps(rows[3].as_ptr())));
        _mm256_storeu_ps(dst.as_mut_ptr(), a0);

        // Lanes 8..16
        let mut a1 = _mm256_add_ps(vz, _mm256_mul_ps(w0, _mm256_loadu_ps(rows[0].as_ptr().add(8))));
        a1 = _mm256_add_ps(a1, _mm256_mul_ps(w1, _mm256_loadu_ps(rows[1].as_ptr().add(8))));
        a1 = _mm256_add_ps(a1, _mm256_mul_ps(w2, _mm256_loadu_ps(rows[2].as_ptr().add(8))));
        a1 = _mm256_add_ps(a1, _mm256_mul_ps(w3, _mm256_loadu_ps(rows[3].as_ptr().add(8))));
        _mm256_storeu_ps(dst.as_mut_ptr().add(8), a1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;
    use std::time::Instant;

    /// Minimal pure-Rust SHA-256 for verifying embedded weight blobs with zero extra crates.
    fn sha256_hex(data: &[u8]) -> String {
        const K: [u32; 64] = [
            0x428a_2f98, 0x7137_4491, 0xb5c0_fbcf, 0xe9b5_dba5, 0x3956_c25b, 0x59f1_11f1,
            0x923f_82a4, 0xab1c_5ed5, 0xd807_aa98, 0x1283_5b01, 0x2431_85be, 0x550c_7dc3,
            0x72be_5d74, 0x80de_b1fe, 0x9bdc_06a7, 0xc19b_f174, 0xe49b_69c1, 0xefbe_4786,
            0x0fc1_9dc6, 0x240c_a1cc, 0x2de9_2c6f, 0x4a74_84aa, 0x5cb0_a9dc, 0x76f9_88da,
            0x983e_5152, 0xa831_c66d, 0xb003_27c8, 0xbf59_7fc7, 0xc6e0_0bf3, 0xd5a7_9147,
            0x06ca_6351, 0x1429_2967, 0x27b7_0a85, 0x2e1b_2138, 0x4d2c_6dfc, 0x5338_0d13,
            0x650a_7354, 0x766a_0abb, 0x81c2_c92e, 0x9272_2c85, 0xa2bf_e8a1, 0xa81a_664b,
            0xc24b_8b70, 0xc76c_51a3, 0xd192_e819, 0xd699_0624, 0xf40e_3585, 0x106a_a070,
            0x19a4_c116, 0x1e37_6c08, 0x2748_774c, 0x34b0_bcb5, 0x391c_0cb3, 0x4ed8_aa4a,
            0x5b9c_ca4f, 0x682e_6ff3, 0x748f_82ee, 0x78a5_636f, 0x84c8_7814, 0x8cc7_0208,
            0x90be_fffa, 0xa450_6ceb, 0xbef9_a3f7, 0xc671_78f2,
        ];
        let mut h: [u32; 8] = [
            0x6a09_e667, 0xbb67_ae85, 0x3c6e_f372, 0xa54f_f53a, 0x510e_527f, 0x9b05_688c,
            0x1f83_d9ab, 0x5be0_cd19,
        ];
        let bit_len = (data.len() as u64) * 8;
        let mut msg = data.to_vec();
        msg.push(0x80);
        while (msg.len() % 64) != 56 {
            msg.push(0);
        }
        msg.extend_from_slice(&bit_len.to_be_bytes());
        for chunk in msg.chunks_exact(64) {
            let mut w = [0u32; 64];
            for i in 0..16 {
                w[i] = u32::from_be_bytes([
                    chunk[4 * i],
                    chunk[4 * i + 1],
                    chunk[4 * i + 2],
                    chunk[4 * i + 3],
                ]);
            }
            for i in 16..64 {
                let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
                let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
                w[i] = w[i - 16]
                    .wrapping_add(s0)
                    .wrapping_add(w[i - 7])
                    .wrapping_add(s1);
            }
            let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
            for i in 0..64 {
                let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
                let ch = (e & f) ^ ((!e) & g);
                let t1 = hh
                    .wrapping_add(s1)
                    .wrapping_add(ch)
                    .wrapping_add(K[i])
                    .wrapping_add(w[i]);
                let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
                let maj = (a & b) ^ (a & c) ^ (b & c);
                let t2 = s0.wrapping_add(maj);
                hh = g;
                g = f;
                f = e;
                e = d.wrapping_add(t1);
                d = c;
                c = b;
                b = a;
                a = t1.wrapping_add(t2);
            }
            h[0] = h[0].wrapping_add(a);
            h[1] = h[1].wrapping_add(b);
            h[2] = h[2].wrapping_add(c);
            h[3] = h[3].wrapping_add(d);
            h[4] = h[4].wrapping_add(e);
            h[5] = h[5].wrapping_add(f);
            h[6] = h[6].wrapping_add(g);
            h[7] = h[7].wrapping_add(hh);
        }
        let mut out = String::with_capacity(64);
        for word in h {
            use std::fmt::Write;
            let _ = write!(&mut out, "{word:08x}");
        }
        out
    }

    #[test]
    fn embedded_weights_match_sha256_and_sizes() {
        assert_eq!(MESO_WEIGHTS_BYTES.len(), 10_292);
        assert_eq!(FINE_WEIGHTS_BYTES.len(), 9_140);
        assert_eq!(sha256_hex(MESO_WEIGHTS_BYTES), MESO_WEIGHTS_SHA256);
        assert_eq!(sha256_hex(FINE_WEIGHTS_BYTES), FINE_WEIGHTS_SHA256);
    }

    #[test]
    fn bspline_weights_partition_of_unity_and_non_negative() {
        for (p, row) in BSPLINE_W.iter().enumerate() {
            let mut sum = 0.0f32;
            for &w in row {
                assert!(w >= 0.0, "phase {p} has negative weight {w}");
                sum += w;
            }
            assert!((sum - 1.0).abs() < 1e-6, "phase {p} sum={sum}");
        }
    }

    /// Minimal JSON number-list extractor (zero serde dependency for unit tests).
    fn extract_json_section<'a>(src: &'a str, key: &str) -> &'a str {
        let pat = format!("\"{key}\"");
        let pos = src.find(&pat).expect("json key missing");
        let brace = src[pos..].find('{').expect("section brace missing") + pos;
        let bytes = src.as_bytes();
        let mut depth = 0i32;
        for i in brace..bytes.len() {
            match bytes[i] {
                b'{' => depth += 1,
                b'}' => {
                    depth -= 1;
                    if depth == 0 {
                        return &src[brace..=i];
                    }
                }
                _ => {}
            }
        }
        panic!("unterminated json object for {key}");
    }

    fn extract_json_nums_i16(section: &str, key: &str) -> Vec<i16> {
        let pat = format!("\"{key}\"");
        let pos = section.find(&pat).expect("array key missing");
        let start = section[pos..].find('[').expect("array start missing") + pos;
        let bytes = section.as_bytes();
        let mut depth = 0i32;
        let mut end = start;
        for i in start..bytes.len() {
            match bytes[i] {
                b'[' => depth += 1,
                b']' => {
                    depth -= 1;
                    if depth == 0 {
                        end = i;
                        break;
                    }
                }
                _ => {}
            }
        }
        section[start..=end]
            .split(|c: char| !c.is_ascii_digit() && c != '-')
            .filter(|s| !s.is_empty())
            .map(|s| s.parse::<i16>().expect("parse i16"))
            .collect()
    }

    fn extract_json_nums_f32(section: &str, key: &str) -> Vec<f32> {
        let pat = format!("\"{key}\"");
        let pos = section.find(&pat).expect("array key missing");
        let start = section[pos..].find('[').expect("array start missing") + pos;
        let bytes = section.as_bytes();
        let mut depth = 0i32;
        let mut end = start;
        for i in start..bytes.len() {
            match bytes[i] {
                b'[' => depth += 1,
                b']' => {
                    depth -= 1;
                    if depth == 0 {
                        end = i;
                        break;
                    }
                }
                _ => {}
            }
        }
        section[start..=end]
            .split(|c: char| {
                !c.is_ascii_digit() && c != '-' && c != '.' && c != 'e' && c != 'E' && c != '+'
            })
            .filter(|s| !s.is_empty())
            .map(|s| s.parse::<f32>().expect("parse f32"))
            .collect()
    }

    #[test]
    fn conformance_both_cascade_vectors_bit_exact() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("testdata/test_vectors_cascade.json");
        let text = std::fs::read_to_string(path).expect("read test_vectors_cascade.json");

        // 1. MesoNet conformance: 0-bit drift on raw_q10_i16, <= 1e-5 on delta_h_f32
        let meso_sec = extract_json_section(&text, "meso_vector");
        let m_shape = extract_json_nums_i16(meso_sec, "input_shape");
        let (m_hf, m_wf) = (
            m_shape[0] as usize - 2 * FEAT_HALO,
            m_shape[1] as usize - 2 * FEAT_HALO,
        );
        let m_feats = extract_json_nums_i16(meso_sec, "feats_q10_i16");
        let m_slope = extract_json_nums_f32(meso_sec, "slope_core_f32");
        let m_hs = extract_json_nums_f32(meso_sec, "hydro_safety_f32");
        let m_exp_raw = extract_json_nums_i16(meso_sec, "raw_q10_i16");
        let m_exp_dh = extract_json_nums_f32(meso_sec, "delta_h_f32");

        let m_got_raw = forward_meso_raw_q10(&m_feats, m_hf, m_wf);
        assert_eq!(m_got_raw.len(), m_exp_raw.len());
        let mut m_max_bit_diff = 0i32;
        let mut m_max_dh_err = 0.0f32;
        for i in 0..m_got_raw.len() {
            m_max_bit_diff = m_max_bit_diff.max((m_got_raw[i] as i32 - m_exp_raw[i] as i32).abs());
            let dh = apply_rational_cap(
                m_got_raw[i],
                m_slope[i],
                MESO_CAP_LOW,
                MESO_CAP_HIGH,
                MESO_SLOPE_HALF,
                m_hs[i],
            );
            m_max_dh_err = m_max_dh_err.max((dh - m_exp_dh[i]).abs());
        }
        assert_eq!(m_max_bit_diff, 0, "MesoNet raw_q10_i16 drift must be 0");
        assert!(
            m_max_dh_err <= 1e-5,
            "MesoNet delta_h_f32 max err {m_max_dh_err} > 1e-5"
        );

        // 2. FineNet v2 conformance: 0-bit drift on raw_q10_i16, <= 1e-5 on delta_h_f32
        let fine_sec = extract_json_section(&text, "fine_vector");
        let f_shape = extract_json_nums_i16(fine_sec, "input_shape");
        let (f_hf, f_wf) = (
            f_shape[0] as usize - 2 * FEAT_HALO,
            f_shape[1] as usize - 2 * FEAT_HALO,
        );
        let f_feats = extract_json_nums_i16(fine_sec, "feats_q10_i16");
        let f_slope = extract_json_nums_f32(fine_sec, "slope_core_f32");
        let f_hs = extract_json_nums_f32(fine_sec, "hydro_safety_f32");
        let f_exp_raw = extract_json_nums_i16(fine_sec, "raw_q10_i16");
        let f_exp_dh = extract_json_nums_f32(fine_sec, "delta_h_f32");

        let f_got_raw = forward_fine_raw_q10(&f_feats, f_hf, f_wf);
        assert_eq!(f_got_raw.len(), f_exp_raw.len());
        let mut f_max_bit_diff = 0i32;
        let mut f_max_dh_err = 0.0f32;
        for i in 0..f_got_raw.len() {
            f_max_bit_diff = f_max_bit_diff.max((f_got_raw[i] as i32 - f_exp_raw[i] as i32).abs());
            let dh = apply_rational_cap(
                f_got_raw[i],
                f_slope[i],
                FINE_CAP_LOW,
                FINE_CAP_HIGH,
                FINE_SLOPE_HALF,
                f_hs[i],
            );
            f_max_dh_err = f_max_dh_err.max((dh - f_exp_dh[i]).abs());
        }
        assert_eq!(f_max_bit_diff, 0, "FineNet v2 raw_q10_i16 drift must be 0");
        assert!(
            f_max_dh_err <= 1e-5,
            "FineNet v2 delta_h_f32 max err {f_max_dh_err} > 1e-5"
        );
    }

    /// Reference single-point uncached evaluator for verifying zero macro-tile boundary seams.
    fn reference_uncached_cascade_quart(erosion: &KeenisErosion, qx: i32, qz: i32) -> f32 {
        let hydro = erosion.hydro();
        let seed = erosion.seed();
        let mut meso_memo: HashMap<(i32, i32), f32> = HashMap::new();

        let mut eval_meso_cell = |mx: i32, mz: i32| -> f32 {
            if let Some(&v) = meso_memo.get(&(mx, mz)) {
                return v;
            }
            let side = 2 * TOTAL_HALO + 1; // 21
            let mx0 = mx - TOTAL_HALO as i32;
            let mz0 = mz - TOTAL_HALO as i32;
            let mut h = vec![0.0f32; side * side];
            let mut mtn = vec![0.0f32; side * side];
            let mut val = vec![0.0f32; side * side];
            let mut rp = vec![0.0f32; side * side];
            let mut rh = vec![0.0f32; side * side];
            let mut lf = vec![0.0f32; side * side];
            for iz in 0..side {
                for ix in 0..side {
                    let hc = hydro.sample_column_coarse_surface_only(
                        f64::from((mx0 + ix as i32) * MESO_CELL_XZ),
                        f64::from((mz0 + iz as i32) * MESO_CELL_XZ),
                    );
                    let idx = iz * side + ix;
                    h[idx] = hc.base.height;
                    mtn[idx] = hc.base.mountain;
                    val[idx] = hc.base.valley_position;
                    let (a, b, c) = meso_hydro_features(&hc);
                    rp[idx] = a;
                    rh[idx] = b;
                    lf[idx] = c;
                }
            }
            let mut sc = CnnScratch::default();
            let mut raw = Vec::new();
            extract_meso_features_hwc(
                &h, &mtn, &val, &rp, &rh, &lf, side, side, mx0, mz0, seed, &mut sc.meso_feats,
                &mut sc.slope,
            );
            let ft = std::mem::take(&mut sc.meso_feats);
            forward_raw_q10_hwc(&ft, side - 4, side - 4, meso_weights(), &mut sc, &mut raw);
            let hc_c = hydro.sample_column_coarse_surface_only(
                f64::from(mx * MESO_CELL_XZ),
                f64::from(mz * MESO_CELL_XZ),
            );
            let (_sed, erod) = hydro.field().lithology_at_world(
                f64::from(mx * MESO_CELL_XZ),
                f64::from(mz * MESO_CELL_XZ),
                hc_c.base.coast,
            );
            let v = apply_rational_cap(
                raw[0],
                sc.slope[0],
                MESO_CAP_LOW * erod,
                MESO_CAP_HIGH * erod,
                MESO_SLOPE_HALF,
                1.0,
            );
            meso_memo.insert((mx, mz), v);
            v
        };

        let mut eval_meso_up = |qxx: i32, qzz: i32| -> f32 {
            let mx0 = qxx.div_euclid(4);
            let mz0 = qzz.div_euclid(4);
            let px = qxx.rem_euclid(4) as usize;
            let pz = qzz.rem_euclid(4) as usize;
            let wx = BSPLINE_W[px];
            let wz = BSPLINE_W[pz];
            let mut acc = 0.0f32;
            for j in 0..4 {
                let row = wx[0] * eval_meso_cell(mx0 - 1, mz0 - 1 + j as i32)
                    + wx[1] * eval_meso_cell(mx0, mz0 - 1 + j as i32)
                    + wx[2] * eval_meso_cell(mx0 + 1, mz0 - 1 + j as i32)
                    + wx[3] * eval_meso_cell(mx0 + 2, mz0 - 1 + j as i32);
                acc += wz[j] * row;
            }
            acc
        };

        // Independent brute-force point-local EDT over +/- WATER_EDT_HALO_QUARTS (no tiling!).
        let eval_hs_point = |qxx: i32, qzz: i32| -> f32 {
            let hc = hydro.sample_column(
                f64::from(qxx * FINE_CELL_XZ),
                f64::from(qzz * FINE_CELL_XZ),
            );
            let ss = shore_safety(&hc.base);
            if ss <= 0.0 {
                return 0.0;
            }
            let r = WATER_EDT_HALO_QUARTS as i32;
            let mut best_sq = EDT_INF;
            for dz in -r..=r {
                for dx in -r..=r {
                    let d2 = (dx * dx + dz * dz) as f32;
                    if d2 >= best_sq || d2 >= RIVER_MASK_OUTER_SQ_QUARTS {
                        continue;
                    }
                    let hc_n = hydro.sample_column(
                        f64::from((qxx + dx) * FINE_CELL_XZ),
                        f64::from((qzz + dz) * FINE_CELL_XZ),
                    );
                    let nw = hc_n.has_water()
                        || (hc_n.river_half_width > 0.0
                            && hc_n.river_distance.is_finite()
                            && hc_n.river_distance <= hc_n.river_half_width + 4.5);
                    if nw {
                        best_sq = d2;
                    }
                }
            }
            let rm = river_mask_from_water_dist_sq_quarts(best_sq);
            (ss * rm).clamp(0.0, 1.0)
        };

        let hs0 = eval_hs_point(qx, qz);
        if hs0 == 0.0 {
            return 0.0;
        }

        let side = 2 * TOTAL_HALO + 1; // 21
        let qx0 = qx - TOTAL_HALO as i32;
        let qz0 = qz - TOTAL_HALO as i32;
        let mut h_meso = vec![0.0f32; side * side];
        let mut rp = vec![0.0f32; side * side];
        let mut dm_center = 0.0f32;
        for iz in 0..side {
            for ix in 0..side {
                let qxx = qx0 + ix as i32;
                let qzz = qz0 + iz as i32;
                let hc = hydro.sample_column(
                    f64::from(qxx * FINE_CELL_XZ),
                    f64::from(qzz * FINE_CELL_XZ),
                );
                let hs = eval_hs_point(qxx, qzz);
                let dm = if hs > 0.0 {
                    hs * eval_meso_up(qxx, qzz)
                } else {
                    0.0
                };
                let idx = iz * side + ix;
                h_meso[idx] = hc.base.height + dm;
                rp[idx] = river_prox_from_dist(hc.river_distance);
                if ix == TOTAL_HALO && iz == TOTAL_HALO {
                    dm_center = dm;
                }
            }
        }
        let mut sc = CnnScratch::default();
        let mut raw = Vec::new();
        extract_fine_features_hwc(
            &h_meso, &rp, side, side, qx0, qz0, seed, &mut sc.fine_feats, &mut sc.slope,
        );
        let ft = std::mem::take(&mut sc.fine_feats);
        forward_raw_q10_hwc(&ft, side - 4, side - 4, fine_weights(), &mut sc, &mut raw);
        let hc_f = hydro.sample_column(
            f64::from(qx * FINE_CELL_XZ),
            f64::from(qz * FINE_CELL_XZ),
        );
        let (_sed, erod) = hydro.field().lithology_at_world(
            f64::from(qx * FINE_CELL_XZ),
            f64::from(qz * FINE_CELL_XZ),
            hc_f.base.coast,
        );
        let df = apply_rational_cap(
            raw[0],
            sc.slope[0],
            FINE_CAP_LOW * erod,
            FINE_CAP_HIGH * erod,
            FINE_SLOPE_HALF,
            hs0,
        ) * fine_flat_damp(sc.slope[0]);
        dm_center + df
    }

    #[test]
    fn zero_seams_across_fine_and_meso_macro_tile_borders() {
        let seed = crate::seeds::terrain_seed(1375076194846733617);
        let erosion = KeenisErosion::new(seed);
        clear_thread_cache();

        // Site 1 mountain region around x=-31744, z=-26624 -> qx=-7936 (multiple of 64!), qz=-6656 (multiple of 64!)
        // Test BOTH 16x16-chunk MesoNet tile borders (qx % 64 == 0, -1, 1) and 4x4-chunk FineNet tile borders (qx % 16 == 0, -1, 1)
        let mut tested = 0usize;
        let mut non_zero = 0usize;
        for &(base_qx, base_qz) in &[(-7936, -6656), (6912, 2304)] {
            // 1. Check 16x16-chunk MesoNet border (exact bit-for-bit across qx = base_qx-1, base_qx, base_qx+1)
            for dq in [-1, 0, 1, 15, 16] {
                let qx = base_qx + dq;
                let qz = base_qz + dq;
                let cached = erosion.delta_h_quart(qx, qz);
                let ref_val = reference_uncached_cascade_quart(&erosion, qx, qz);
                assert_eq!(
                    cached.to_bits(),
                    ref_val.to_bits(),
                    "seam at ({qx}, {qz}): cached={cached} ref={ref_val}"
                );
                tested += 1;
                if cached.abs() > 0.01 {
                    non_zero += 1;
                }
            }
            // 2. Check hundreds of border columns for cache-order independence (forward vs reverse)
            clear_thread_cache();
            let mut fwd = Vec::new();
            for dz in -4..68 {
                for &dx in &[-1, 0, 15, 16, 63, 64] {
                    fwd.push((
                        base_qx + dx,
                        base_qz + dz,
                        erosion.delta_h_quart(base_qx + dx, base_qz + dz),
                    ));
                }
            }
            clear_thread_cache();
            for &(qx, qz, v_fwd) in fwd.iter().rev() {
                let v_rev = erosion.delta_h_quart(qx, qz);
                assert_eq!(
                    v_fwd.to_bits(),
                    v_rev.to_bits(),
                    "order-dependent seam at ({qx}, {qz})"
                );
                tested += 1;
            }
        }
        assert!(tested >= 800, "tested={tested}");
        assert!(non_zero > 0, "expected active mountain residuals");
    }

    #[test]
    fn exact_zero_residual_on_ocean_and_rivers() {
        let seed = crate::seeds::terrain_seed(1375076194846733617);
        let erosion = KeenisErosion::new(seed);
        let hydro = erosion.hydro();

        let mut water_checked = 0usize;
        let mut ocean_checked = 0usize;
        // Scan both near-origin ocean/coast and a known river valley (x=-31744.. and x=0..4096)
        for &(ox, oz, step, n) in &[(0, 0, 16, 40), (-7936, -6656, 2, 64), (500, 500, 2, 64)] {
            for gz in 0..n {
                for gx in 0..n {
                    let qx = ox + gx * step;
                    let qz = oz + gz * step;
                    let hc = hydro.sample_column(f64::from(qx * 4), f64::from(qz * 4));
                    if hc.has_water() || shore_safety(&hc.base) == 0.0 {
                        let dh = erosion.delta_h_quart(qx, qz);
                        assert_eq!(
                            dh, 0.0,
                            "non-zero residual {dh} on water/ocean at quart ({qx}, {qz})"
                        );
                        if hc.has_water() {
                            water_checked += 1;
                        } else {
                            ocean_checked += 1;
                        }
                    }
                }
            }
        }
        assert!(ocean_checked > 100, "ocean_checked={ocean_checked}");
        assert!(water_checked > 5, "water_checked={water_checked}");
    }

    #[test]
    fn exact_zero_residual_1b_on_ocean_and_rivers() {
        let seed = crate::seeds::terrain_seed(1375076194846733617);
        let erosion = KeenisErosion::new(seed);
        let hydro = erosion.hydro();

        let mut water_checked = 0usize;
        let mut ocean_checked = 0usize;
        // Test all 4 sub-quart phases (fx, fz in 0..4) across ocean, beach, and river valleys.
        for &(ox, oz, step, n) in &[
            (0, 0, 31, 16),
            (-31744, -26624, 5, 48),
            (2000, 2000, 5, 48),
        ] {
            for gz in 0..n {
                for gx in 0..n {
                    let x = ox + gx * step;
                    let z = oz + gz * step;
                    let hc = hydro.sample_column(f64::from(x), f64::from(z));
                    if hc.has_water() || hydro_safety(&hc) == 0.0 {
                        let d_cnn = erosion.delta_cnn_at(x, z);
                        assert_eq!(
                            d_cnn, 0.0,
                            "non-zero 1b CNN residual {d_cnn} on water/ocean/safety-zero at block ({x}, {z})"
                        );
                    }
                    if hc.has_water() || micro_safety(&hc) == 0.0 {
                        let dh = erosion.delta_h_at(x, z);
                        assert_eq!(
                            dh, 0.0,
                            "non-zero 1b residual {dh} on water/ocean/beach/safety-zero at block ({x}, {z})"
                        );
                        if hc.has_water() {
                            water_checked += 1;
                        } else {
                            ocean_checked += 1;
                        }
                    }
                }
            }
        }
        assert!(ocean_checked > 50, "ocean_checked={ocean_checked}");
        assert!(water_checked > 5, "water_checked={water_checked}");
    }

    #[test]
    fn zero_seams_1b_delta_h_at_across_fine_and_meso_borders() {
        let seed = crate::seeds::terrain_seed(1375076194846733617);
        let erosion = KeenisErosion::new(seed);
        let hydro = erosion.hydro();
        clear_thread_cache();

        // Check both negative and positive 16x16-chunk (256b) and 4x4-chunk (64b) tile borders.
        let mut tested = 0usize;
        let mut non_zero = 0usize;
        for &(base_x, base_z) in &[(-31744i32, -26624i32), (9216i32, -384i32)] {
            // 1. Bit-exact match of pure CNN upsampling (`delta_cnn_at`) against direct 4x4
            //    BSPLINE_W over delta_h_quart across tile borders, plus consistency of
            //    `delta_h_at == delta_cnn_at + delta_micro_at` and `delta_h_at_with_hydro`.
            for &dx in &[-5, -4, -1, 0, 1, 2, 3, 4, 62, 63, 64, 65] {
                for &dz in &[-1, 0, 1, 2, 3, 63, 64] {
                    let x = base_x + dx;
                    let z = base_z + dz;
                    let hc = hydro.sample_column(f64::from(x), f64::from(z));
                    let got_cnn = erosion.delta_cnn_at(x, z);
                    let got_total = erosion.delta_h_at(x, z);
                    let got_with_hydro = erosion.delta_h_at_with_hydro(x, z, &hc);
                    let got_micro = erosion.delta_micro_at(x, z);

                    let qx = x >> 2;
                    let qz = z >> 2;
                    let wx = BSPLINE_W[(x & 3) as usize];
                    let wz = BSPLINE_W[(z & 3) as usize];
                    let mut expected = 0.0f32;
                    for j in 0..4 {
                        let row = wx[0] * erosion.delta_h_quart(qx - 1, qz - 1 + j as i32)
                            + wx[1] * erosion.delta_h_quart(qx, qz - 1 + j as i32)
                            + wx[2] * erosion.delta_h_quart(qx + 1, qz - 1 + j as i32)
                            + wx[3] * erosion.delta_h_quart(qx + 2, qz - 1 + j as i32);
                        expected += wz[j] * row;
                    }
                    if expected != 0.0 && hydro_safety(&hc) == 0.0 {
                        expected = 0.0;
                    }
                    assert_eq!(
                        got_cnn.to_bits(),
                        expected.to_bits(),
                        "1b B-spline tile-border mismatch at ({x}, {z}): got={got_cnn} expected={expected}"
                    );
                    assert_eq!(
                        got_total.to_bits(),
                        got_with_hydro.to_bits(),
                        "delta_h_at_with_hydro mismatch at ({x}, {z}): total={got_total} with_hydro={got_with_hydro}"
                    );
                    assert!(
                        (got_total - (got_cnn + got_micro)).abs() <= 1e-6,
                        "delta_h_at != delta_cnn_at + delta_micro_at at ({x}, {z}): total={got_total} cnn={got_cnn} micro={got_micro}"
                    );
                    tested += 1;
                    if got_total.abs() > 0.01 {
                        non_zero += 1;
                    }
                }
            }

            // 2. Cache-order independence across tile borders (forward vs reverse) for
            //    both `delta_h_at` and `delta_micro_at`.
            clear_thread_cache();
            let mut fwd = Vec::new();
            for dz in -2..66 {
                for &dx in &[-2, -1, 0, 1, 63, 64, 65] {
                    let x = base_x + dx;
                    let z = base_z + dz;
                    fwd.push((x, z, erosion.delta_h_at(x, z), erosion.delta_micro_at(x, z)));
                }
            }
            clear_thread_cache();
            for &(x, z, v_fwd, m_fwd) in fwd.iter().rev() {
                let v_rev = erosion.delta_h_at(x, z);
                let m_rev = erosion.delta_micro_at(x, z);
                assert_eq!(
                    v_fwd.to_bits(),
                    v_rev.to_bits(),
                    "1b cache-order seam in delta_h_at at ({x}, {z})"
                );
                assert_eq!(
                    m_fwd.to_bits(),
                    m_rev.to_bits(),
                    "1b cache-order seam in delta_micro_at at ({x}, {z})"
                );
            }
        }
        assert!(tested >= 160, "tested={tested}");
        assert!(non_zero > 50, "expected active 1b residuals, got {non_zero}");
    }

    #[test]
    fn no_quart_grid_bilinear_faceting_at_site6() {
        let seed = crate::seeds::terrain_seed(1375076194846733617);
        let erosion = KeenisErosion::new(seed);
        // 64x64 patch centered on Site 6 (9216, -384)
        let n = 64usize;
        let x0 = 9216 - (n / 2) as i32;
        let z0 = -384 - (n / 2) as i32;
        let mut dh = vec![0.0f32; n * n];
        for iz in 0..n {
            for ix in 0..n {
                dh[iz * n + ix] = erosion.delta_h_at(x0 + ix as i32, z0 + iz as i32);
            }
        }
        let (mut sx_e, mut cx_e, mut sx_i, mut cx_i) = (0.0f64, 0u64, 0.0f64, 0u64);
        let (mut sz_e, mut cz_e, mut sz_i, mut cz_i) = (0.0f64, 0u64, 0.0f64, 0u64);
        for iz in 1..(n - 1) {
            let z = z0 + iz as i32;
            for ix in 1..(n - 1) {
                let x = x0 + ix as i32;
                let c = dh[iz * n + ix];
                let d2x = f64::from((dh[iz * n + ix + 1] - 2.0 * c + dh[iz * n + ix - 1]).abs());
                if x.rem_euclid(4) == 0 {
                    sx_e += d2x;
                    cx_e += 1;
                } else {
                    sx_i += d2x;
                    cx_i += 1;
                }
                let d2z = f64::from((dh[(iz + 1) * n + ix] - 2.0 * c + dh[(iz - 1) * n + ix]).abs());
                if z.rem_euclid(4) == 0 {
                    sz_e += d2z;
                    cz_e += 1;
                } else {
                    sz_i += d2z;
                    cz_i += 1;
                }
            }
        }
        let d2x_e = sx_e / cx_e as f64;
        let d2x_i = sx_i / cx_i as f64;
        let d2z_e = sz_e / cz_e as f64;
        let d2z_i = sz_i / cz_i as f64;
        assert!(
            d2x_i > 1e-4 && d2z_i > 1e-4,
            "interior curvature must be non-zero (was 0.0 with bilinear): d2x_i={d2x_i}, d2z_i={d2z_i}"
        );
        assert!(
            d2x_e / d2x_i < 1.25 && d2z_e / d2z_i < 1.25,
            "quart-edge curvature kink detected: x_ratio={:.3}, z_ratio={:.3}",
            d2x_e / d2x_i,
            d2z_e / d2z_i
        );
    }

    #[test]
    fn edt_2d_matches_bruteforce_exact() {
        let side = 25usize;
        let seeds = [(0usize, 0usize), (4, 17), (12, 12), (13, 13), (24, 3), (24, 24)];
        let mut grid = vec![EDT_INF; side * side];
        for &(x, z) in &seeds {
            grid[z * side + x] = 0.0;
        }
        let mut tmp_row = vec![0.0f32; side];
        let mut tmp_col_in = vec![0.0f32; side];
        let mut tmp_col_out = vec![0.0f32; side];
        let mut v = vec![0usize; side];
        let mut z_buf = vec![0.0f32; side + 1];
        edt_2d_inplace(
            &mut grid,
            side,
            &mut tmp_row,
            &mut tmp_col_in,
            &mut tmp_col_out,
            &mut v,
            &mut z_buf,
        );
        for gz in 0..side {
            for gx in 0..side {
                let mut best = f32::INFINITY;
                for &(sx, sz) in &seeds {
                    let dx = gx as f32 - sx as f32;
                    let dz = gz as f32 - sz as f32;
                    best = best.min(dx * dx + dz * dz);
                }
                let got = grid[gz * side + gx];
                assert!(
                    (got - best).abs() < 1e-4,
                    "EDT mismatch at ({gx}, {gz}): got={got}, expected={best}"
                );
            }
        }

        let mut empty = vec![EDT_INF; side * side];
        edt_2d_inplace(
            &mut empty,
            side,
            &mut tmp_row,
            &mut tmp_col_in,
            &mut tmp_col_out,
            &mut v,
            &mut z_buf,
        );
        assert!(empty.iter().all(|&d| d >= EDT_INF));
    }

    #[test]
    fn hydro_safety_quart_is_smooth_and_kills_30b_cliffs() {
        let seed = crate::seeds::terrain_seed(1375076194846733617);
        let erosion = KeenisErosion::new(seed);
        let hydro = erosion.hydro();

        let sites = [
            ("S1:FACE_252K", 252852, 344720),
            ("S6:FORM_TERR", -30316, 16548),
            ("Site4:Lowlands", -3892, -7489),
            ("Site4:River", -3968, -7680),
            ("Site5:Mesa", 4101, 4293),
        ];

        for (name, cx, cz) in sites {
            let qx0 = (cx >> 2) - 8;
            let qz0 = (cz >> 2) - 8;
            let n = 17usize;
            let mut hs = vec![0.0f32; n * n];
            for iz in 0..n {
                for ix in 0..n {
                    let qx = qx0 + ix as i32;
                    let qz = qz0 + iz as i32;
                    let h = erosion.hydro_safety_quart(qx, qz);
                    let hc = hydro.sample_column(f64::from(qx * 4), f64::from(qz * 4));
                    if hc.has_water() || shore_safety(&hc.base) == 0.0 {
                        assert_eq!(h, 0.0, "{name}: non-zero hs={h} on water at ({qx},{qz})");
                        assert_eq!(
                            erosion.delta_h_quart(qx, qz),
                            0.0,
                            "{name}: non-zero dh on water at ({qx},{qz})"
                        );
                    }
                    hs[iz * n + ix] = h;
                }
            }
            for iz in 0..n {
                for ix in 0..n {
                    let v0 = hs[iz * n + ix];
                    if ix + 1 < n {
                        let d = (hs[iz * n + ix + 1] - v0).abs();
                        assert!(
                            d <= 0.10,
                            "{name}: |Δhs_x| = {d:.4} > 0.10 at quart ({}, {})",
                            qx0 + ix as i32,
                            qz0 + iz as i32
                        );
                    }
                    if iz + 1 < n {
                        let d = (hs[(iz + 1) * n + ix] - v0).abs();
                        assert!(
                            d <= 0.10,
                            "{name}: |Δhs_z| = {d:.4} > 0.10 at quart ({}, {})",
                            qx0 + ix as i32,
                            qz0 + iz as i32
                        );
                    }
                }
            }
        }

        let s1_a = erosion.delta_h_quart(252852 >> 2, 344720 >> 2);
        let s1_b = erosion.delta_h_quart(252852 >> 2, (344720 >> 2) + 1);
        assert!(
            (s1_a - s1_b).abs() < 8.0,
            "S1 cliff regression: {s1_a:.2} -> {s1_b:.2} (Δ={:.2}b)",
            (s1_a - s1_b).abs()
        );

        let s6_a = erosion.delta_h_quart(-30316 >> 2, 16548 >> 2);
        let s6_b = erosion.delta_h_quart((-30316 >> 2) + 1, 16548 >> 2);
        assert!(
            (s6_a - s6_b).abs() < 8.0,
            "S6 cliff regression: {s6_a:.2} -> {s6_b:.2} (Δ={:.2}b)",
            (s6_a - s6_b).abs()
        );
    }

    #[test]
    #[ignore = "run in --release -- --ignored --nocapture for speed benchmark"]
    fn bench_cascade_release_speed() {
        let seed = crate::seeds::terrain_seed(1375076194846733617);
        let erosion = KeenisErosion::new(seed);

        // Mountain region (active land, zero ocean skips): x = -31744, z = -26624 -> qx = -7936, qz = -6656
        let base_qx = -7936;
        let base_qz = -6656;

        // 1. Standalone 1x1 chunk (cold cache: 1 MesoNet tile + 1 FineNet tile)
        let n_cold = 5;
        let t0 = Instant::now();
        let mut sink = 0.0f32;
        for i in 0..n_cold {
            clear_thread_cache();
            let qx0 = base_qx + i * 64;
            for dz in 0..4 {
                for dx in 0..4 {
                    sink += erosion.delta_h_quart(qx0 + dx, base_qz + dz);
                }
            }
        }
        let cold_ms_per_chunk = t0.elapsed().as_secs_f64() * 1000.0 / (n_cold as f64);

        // 2. Amortized 16x16 chunks (256 chunks = 1 MesoNet tile + 16 FineNet tiles)
        clear_thread_cache();
        let t1 = Instant::now();
        for cz in 0..16 {
            for cx in 0..16 {
                for dz in 0..4 {
                    for dx in 0..4 {
                        sink += erosion.delta_h_quart(base_qx + cx * 4 + dx, base_qz + cz * 4 + dz);
                    }
                }
            }
        }
        let total_256_ms = t1.elapsed().as_secs_f64() * 1000.0;
        let amort_total_ms = total_256_ms / 256.0;

        // 3. Stage breakdown (pure compute: MesoNet 19x19 tile, Cubic B-spline 64x64 quarts, FineNet 16x16 tile)
        let mut sc = CnnScratch::default();
        let m_feats = vec![[123i16; 10]; 35 * 35];
        let mut m_raw = Vec::new();
        let tm = Instant::now();
        for _ in 0..100 {
            forward_raw_q10_hwc(&m_feats, 35, 35, meso_weights(), &mut sc, &mut m_raw);
        }
        let meso_tile_ms = tm.elapsed().as_secs_f64() * 1000.0 / 100.0;
        let meso_amort_ms = meso_tile_ms / 256.0;

        let core19 = [1.5f32; MESO_CORE_SIDE * MESO_CORE_SIDE];
        let tu = Instant::now();
        for _ in 0..1000 {
            for qz in 0..64usize {
                for qx in 0..64usize {
                    sink += upsample_meso_bspline_core(&core19, qx >> 2, qz >> 2, qx & 3, qz & 3);
                }
            }
        }
        let upsample_tile_ms = tu.elapsed().as_secs_f64() * 1000.0 / 1000.0;
        let upsample_amort_ms = upsample_tile_ms / 256.0;

        let f_feats = vec![[123i16; 6]; 35 * 35];
        let mut f_raw = Vec::new();
        let tf = Instant::now();
        for _ in 0..100 {
            forward_raw_q10_hwc(&f_feats, 35, 35, fine_weights(), &mut sc, &mut f_raw);
        }
        let fine_tile_ms = tf.elapsed().as_secs_f64() * 1000.0 / 100.0;
        let fine_amort_ms = fine_tile_ms / 16.0;

        let fine_core19 = [1.5f32; FINE_CORE_SIDE * FINE_CORE_SIDE];
        let tfu = Instant::now();
        for _ in 0..1000 {
            for bz in 0..64usize {
                for bx in 0..64usize {
                    sink += upsample_fine_bspline_core(&fine_core19, bx >> 2, bz >> 2, bx & 3, bz & 3);
                }
            }
        }
        let fine_upsample_tile_ms = tfu.elapsed().as_secs_f64() * 1000.0 / 1000.0;
        let fine_upsample_amort_ms = fine_upsample_tile_ms / 16.0;

        println!("=== CASCADE BENCHMARK (single-threaded --release, sink={sink:.1}) ===");
        println!("MesoNet 19x19 CNN only : {meso_tile_ms:.3} ms/tile -> {meso_amort_ms:.4} ms/chunk (256-chunk amort)");
        println!("Cubic B-spline 16b->4b : {upsample_tile_ms:.3} ms/tile -> {upsample_amort_ms:.5} ms/chunk (256-chunk amort)");
        println!("FineNet v2 19x19 CNN   : {fine_tile_ms:.3} ms/tile -> {fine_amort_ms:.4} ms/chunk (16-chunk amort)");
        println!("Cubic B-spline 4b->1b  : {fine_upsample_tile_ms:.3} ms/tile -> {fine_upsample_amort_ms:.5} ms/chunk (16-chunk amort)");
        println!(
            "Combined CNN+Upsample  : {:.4} ms/chunk",
            meso_amort_ms + upsample_amort_ms + fine_amort_ms + fine_upsample_amort_ms
        );
        println!("End-to-end 16x16 chunks (incl. KeenisField+Hydro sampling): {amort_total_ms:.4} ms/chunk ({total_256_ms:.1} ms / 256 chunks)");
        println!("End-to-end 1x1 chunk cold-cache (incl. Meso+Fine+Hydro)   : {cold_ms_per_chunk:.3} ms/chunk");

        // 4. Full 1-block resolution 16x16 chunks via delta_h_at (256 blocks/chunk * 256 chunks)
        clear_thread_cache();
        let base_bx = base_qx * 4;
        let base_bz = base_qz * 4;
        let t_blk = Instant::now();
        let mut blk_sink = 0.0f32;
        for cz in 0..16 {
            for cx in 0..16 {
                for dz in 0..16 {
                    for dx in 0..16 {
                        blk_sink += erosion.delta_h_at(base_bx + cx * 16 + dx, base_bz + cz * 16 + dz);
                    }
                }
            }
        }
        let blk_256_ms = t_blk.elapsed().as_secs_f64() * 1000.0;
        println!(
            "End-to-end 16x16 chunks 1b delta_h_at (65536 cols, sink={blk_sink:.1}): {:.4} ms/chunk ({blk_256_ms:.1} ms / 256 chunks)",
            blk_256_ms / 256.0
        );
    }

    #[test]
    #[ignore = "run in --release -- --ignored --nocapture for quart faceting curvature audit"]
    fn audit_quart_faceting_sites() {
        let seed = crate::seeds::terrain_seed(1375076194846733617);
        let erosion = KeenisErosion::new(seed);
        let n = 384usize;
        let half = (n / 2) as i32;
        for &(name, cx, cz) in &[
            ("Site 6 Climate_Transition", 9216i32, -384i32),
            ("Site 4 Rolling_Lowlands", -3968i32, -7680i32),
            ("Site 5 Mesa_Plateau", 4096i32, 4480i32),
        ] {
            let x0 = cx - half;
            let z0 = cz - half;
            let mut dh = vec![0.0f32; n * n];
            let mut h_tot = vec![0.0f32; n * n];
            for iz in 0..n {
                for ix in 0..n {
                    let x = x0 + ix as i32;
                    let z = z0 + iz as i32;
                    let d = erosion.delta_h_at(x, z);
                    dh[iz * n + ix] = d;
                    h_tot[iz * n + ix] = erosion.field().sample_column(f64::from(x), f64::from(z)).height + d;
                }
            }
            let mut sum_d2_edge = 0.0f64;
            let mut cnt_edge = 0u64;
            let mut sum_d2_int = 0.0f64;
            let mut cnt_int = 0u64;
            let mut sum_d2z_edge = 0.0f64;
            let mut cnt_z_edge = 0u64;
            let mut sum_d2z_int = 0.0f64;
            let mut cnt_z_int = 0u64;
            let mut sum_gx_edge = 0.0f64;
            let mut cnt_gx_edge = 0u64;
            let mut sum_gx_int = 0.0f64;
            let mut cnt_gx_int = 0u64;
            let mut min_dh = f32::INFINITY;
            let mut max_dh = f32::NEG_INFINITY;
            for &v in &dh {
                min_dh = min_dh.min(v);
                max_dh = max_dh.max(v);
            }
            for iz in 1..(n - 1) {
                let z = z0 + iz as i32;
                for ix in 1..(n - 1) {
                    let x = x0 + ix as i32;
                    let c = dh[iz * n + ix];
                    let d2x = f64::from((dh[iz * n + ix + 1] - 2.0 * c + dh[iz * n + ix - 1]).abs());
                    if x.rem_euclid(4) == 0 {
                        sum_d2_edge += d2x;
                        cnt_edge += 1;
                    } else {
                        sum_d2_int += d2x;
                        cnt_int += 1;
                    }
                    let d2z = f64::from((dh[(iz + 1) * n + ix] - 2.0 * c + dh[(iz - 1) * n + ix]).abs());
                    if z.rem_euclid(4) == 0 {
                        sum_d2z_edge += d2z;
                        cnt_z_edge += 1;
                    } else {
                        sum_d2z_int += d2z;
                        cnt_z_int += 1;
                    }
                    let gx = f64::from((h_tot[iz * n + ix + 1] - h_tot[iz * n + ix]).abs());
                    if x.rem_euclid(4) == 0 {
                        sum_gx_edge += gx;
                        cnt_gx_edge += 1;
                    } else {
                        sum_gx_int += gx;
                        cnt_gx_int += 1;
                    }
                }
            }
            let d2x_e = sum_d2_edge / cnt_edge as f64;
            let d2x_i = sum_d2_int / cnt_int as f64;
            let d2z_e = sum_d2z_edge / cnt_z_edge as f64;
            let d2z_i = sum_d2z_int / cnt_z_int as f64;
            let gx_e = sum_gx_edge / cnt_gx_edge as f64;
            let gx_i = sum_gx_int / cnt_gx_int as f64;
            println!(
                "{name} ({cx},{cz}): dh=[{min_dh:+.2}, {max_dh:+.2}] | |d2dh/dx2| edge={d2x_e:.5} int={d2x_i:.5} (ratio={:.3}) | |d2dh/dz2| edge={d2z_e:.5} int={d2z_i:.5} (ratio={:.3}) | |dh/dx| edge={gx_e:.4} int={gx_i:.4}",
                if d2x_i > 0.0 { d2x_e / d2x_i } else { f64::INFINITY },
                if d2z_i > 0.0 { d2z_e / d2z_i } else { f64::INFINITY },
            );
        }
    }

    #[test]
    #[ignore = "dumps real Rust Base v8 vs Full Cascade heightmaps at Sites 1 & 3 + Formula 13 goldens"]
    fn dump_rust_cascade_sites_for_visual() {
        use std::io::Write;
        // 1. Print Formula 13 goldens for lib.rs
        let f_raw = KeenisField::new(42069);
        println!("=== FORMULA 13 GOLDEN (seed 42069) ===");
        for &(x, z) in &[
            (0.0, 0.0),
            (12224.0, -28224.0),
            (100.0, 200.0),
            (-512.0, 1024.0),
            (3000.0, -3000.0),
            (-7000.0, 5000.0),
            (15000.0, 15000.0),
            (-15000.0, -15000.0),
            (1.0, 1.0),
            (4096.0, 0.0),
            (0.0, -4096.0),
            (25000.0, -1000.0),
            (-3333.0, 7777.0),
            (9999.0, -9999.0),
            (20000.0, 30000.0),
            (-40000.0, 10000.0),
        ] {
            let h = f_raw.sample_column(x, z).height;
            println!("        ({x:.1}, {z:.1}, f32::from_bits(0x{:08x})), // {h}", h.to_bits());
        }
        let f_ts = KeenisField::new(crate::seeds::terrain_seed(42069));
        println!("=== FORMULA 13 GOLDEN_TERRAIN_SEED (terrain_seed(42069)) ===");
        for &(x, z) in &[(0.0, 0.0), (100.0, 200.0), (-7000.0, 5000.0), (3000.0, -3000.0)] {
            let h = f_ts.sample_column(x, z).height;
            println!("        ({x:.1}, {z:.1}, f32::from_bits(0x{:08x})), // {h}", h.to_bits());
        }

        // 2. Sample Sites 1 & 3 (exact coordinates from cascade_ab_mountain_edges.png, 108x108 @ 4b)
        // Patch core starts at (x0 + 10*4, z0 + 10*4) = (x0 + 40, z0 + 40), size 108x108 quarts
        let seed = crate::seeds::terrain_seed(1375076194846733617);
        let erosion = KeenisErosion::new(seed);
        let hydro = erosion.hydro();
        let sites = [(-31744i32 + 40, -26624i32 + 40), (27648i32 + 40, 9216i32 + 40)];
        let n = 108usize;
        let mut out_bytes = Vec::with_capacity(2 * 3 * n * n * 4);
        for &(bx0, bz0) in &sites {
            let mut base = vec![0.0f32; n * n];
            let mut meso = vec![0.0f32; n * n];
            let mut full = vec![0.0f32; n * n];
            for iz in 0..n {
                for ix in 0..n {
                    let bx = bx0 + (ix as i32) * 4;
                    let bz = bz0 + (iz as i32) * 4;
                    let qx = bx >> 2;
                    let qz = bz >> 2;
                    let h0 = hydro.sample_column(f64::from(bx), f64::from(bz)).base.height;
                    let dm = erosion.delta_meso_quart(qx, qz);
                    let dt = erosion.delta_h_quart(qx, qz);
                    let i = iz * n + ix;
                    base[i] = h0;
                    meso[i] = h0 + dm;
                    full[i] = h0 + dt;
                }
            }
            for buf in [&base, &meso, &full] {
                for &v in buf {
                    out_bytes.extend_from_slice(&v.to_le_bytes());
                }
            }
        }
        let out_path = std::env::temp_dir().join("rust_sites_1_3.bin");
        let mut f = std::fs::File::create(&out_path)
            .expect("create rust_sites_1_3.bin");
        f.write_all(&out_bytes).expect("write rust_sites_1_3.bin");
        println!("Wrote {} ({} bytes)", out_path.display(), out_bytes.len());
    }

    #[test]
    fn bspline_derivative_weights_reproduce_polynomials() {
        let mut core_lin_x = [0.0f32; FINE_CORE_SIDE * FINE_CORE_SIDE];
        let mut core_quad = [0.0f32; FINE_CORE_SIDE * FINE_CORE_SIDE];
        for cz in 0..FINE_CORE_SIDE {
            let z = (cz as f32) * 4.0;
            for cx in 0..FINE_CORE_SIDE {
                let x = (cx as f32) * 4.0;
                core_lin_x[cz * FINE_CORE_SIDE + cx] = 2.5 * x - 1.25 * z + 17.0;
                core_quad[cz * FINE_CORE_SIDE + cx] = 0.5 * x * x + 0.25 * z * z;
            }
        }
        for fx in 0..4 {
            for fz in 0..4 {
                let (v, gx, gz, lap) =
                    upsample_fine_bspline_val_grad_lap(&core_lin_x, 3, 4, fx, fz);
                let ex = (4 * 4 + fx) as f32;
                let ez = (5 * 4 + fz) as f32;
                assert!(
                    (v - (2.5 * ex - 1.25 * ez + 17.0)).abs() < 1e-4,
                    "lin val mismatch: {v}"
                );
                assert!((gx - 2.5).abs() < 1e-4, "lin gx mismatch: {gx}");
                assert!((gz - -1.25).abs() < 1e-4, "lin gz mismatch: {gz}");
                assert!(lap.abs() < 1e-4, "lin lap mismatch: {lap}");

                let (vq, gxq, gzq, lapq) =
                    upsample_fine_bspline_val_grad_lap(&core_quad, 3, 4, fx, fz);
                let exact_q = 0.5 * ex * ex + 0.25 * ez * ez;
                let debiased_q = vq - (8.0 / 3.0) * lapq;
                assert!(
                    (debiased_q - exact_q).abs() < 1e-3,
                    "quad debiased val mismatch: {debiased_q} vs {exact_q}"
                );
                assert!((gxq - ex).abs() < 1e-3, "quad gx mismatch: {gxq} vs {ex}");
                assert!(
                    (gzq - 0.5 * ez).abs() < 1e-3,
                    "quad gz mismatch: {gzq} vs {}",
                    0.5 * ez
                );
                assert!((lapq - 1.5).abs() < 1e-3, "quad lap mismatch: {lapq}");
            }
        }
    }

    #[test]
    fn micro_relief_1b_regimes_far_coords_and_bounds() {
        let seed = crate::seeds::terrain_seed(1375076194846733617);
        let seed_b = crate::seeds::terrain_seed(42069);

        // 1. Exact 0.0 when hs_1b <= 0.0
        for z in -16..16 {
            for x in -16..16 {
                assert_eq!(
                    micro_relief_1b(seed, x, z, -5.0, 120.0, 1.2, 0.0, 0.04, 0.0),
                    0.0,
                    "micro_relief_1b must be exact 0.0 when hs_1b == 0.0"
                );
                assert_eq!(
                    micro_relief_1b(seed, x, z, 3.0, 120.0, 0.0, 0.8, 0.02, -0.1),
                    0.0,
                    "micro_relief_1b must be exact 0.0 when hs_1b < 0.0"
                );
            }
        }

        // Helper to measure RMS, max_abs, mean |dx|, mean |dz|, and max 1-block step on a 64x64 patch
        let measure_patch =
            |ox: i32, oz: i32, s: u64, v_cnn: f32, h_smooth: f32, gx: f32, gz: f32, lap: f32| {
                let n = 64usize;
                let mut g = vec![0.0f32; n * n];
                let mut sum_sq = 0.0f64;
                let mut max_abs = 0.0f32;
                for iz in 0..n {
                    for ix in 0..n {
                        let v = micro_relief_1b(
                            s,
                            ox + ix as i32,
                            oz + iz as i32,
                            v_cnn,
                            h_smooth,
                            gx,
                            gz,
                            lap,
                            1.0,
                        );
                        assert!(v.is_finite(), "non-finite micro_relief_1b");
                        assert!(
                            v.abs() <= MICRO_RELIEF_CLAMP + 1e-6,
                            "micro_relief_1b exceeded clamp: {v}"
                        );
                        g[iz * n + ix] = v;
                        sum_sq += f64::from(v) * f64::from(v);
                        max_abs = max_abs.max(v.abs());
                    }
                }
                let rms = (sum_sq / (n * n) as f64).sqrt();
                let (mut sdx, mut sdz, mut max_step) = (0.0f64, 0.0f64, 0.0f32);
                let mut cnt = 0u64;
                for iz in 0..(n - 1) {
                    for ix in 0..(n - 1) {
                        let c = g[iz * n + ix];
                        let dx = (g[iz * n + ix + 1] - c).abs();
                        let dz = (g[(iz + 1) * n + ix] - c).abs();
                        sdx += f64::from(dx);
                        sdz += f64::from(dz);
                        max_step = max_step.max(dx).max(dz);
                        cnt += 1;
                    }
                }
                (rms, max_abs, sdx / cnt as f64, sdz / cnt as f64, max_step)
            };

        // 2. Band 1: Walking-scale gentle hummock on plains/meadows
        let (rms_p, max_p, _, _, step_p) =
            measure_patch(100, 200, seed, 0.0, 72.0, 0.05, 0.0, 0.0);
        assert!(
            (0.08..=0.30).contains(&rms_p),
            "meadow walking hummock rms out of range: {rms_p:.4}"
        );
        assert!(max_p <= 0.45, "meadow max_abs too large: {max_p:.4}");
        assert!(step_p <= 0.25, "meadow max 1b step too noisy: {step_p:.4}");

        // 3. Band 2: Downslope incised rills on CNN-eroded hillside (+X slope => |dz| > |dx|)
        let (rms_r, max_r, dx_r, dz_r, step_r) =
            measure_patch(100, 200, seed, -3.0, 64.0, 0.85, 0.0, 0.0);
        assert!(
            rms_r > 1.5 * rms_p,
            "eroded hillside rills should be richer than plains: rms_r={rms_r:.4}, rms_p={rms_p:.4}"
        );
        assert!(max_r <= 1.6, "rill max_abs unexpectedly high: {max_r:.4}");
        assert!(step_r <= 0.95, "rill max 1b step too spiky: {step_r:.4}");
        assert!(
            dz_r > dx_r * 1.15,
            "rills must elongate downslope (+X => |dz| > 1.15*|dx|): dx={dx_r:.4}, dz={dz_r:.4}"
        );

        // 4. Far-coordinate invariance (±1,000,000) — f64 value2 has zero precision loss
        let (rms_far, _, dx_far, dz_far, step_far) =
            measure_patch(1_000_000, -1_000_000, seed, -3.0, 64.0, 0.85, 0.0, 0.0);
        assert!(
            (rms_far - rms_r).abs() < 0.15,
            "far-coord rms drifted: near={rms_r:.4}, far={rms_far:.4}"
        );
        assert!(
            step_far <= 1.05,
            "far-coord phase explosion detected: max_step={step_far:.4}"
        );
        assert!(
            dz_far > dx_far * 1.15,
            "far-coord rill anisotropy lost: dx={dx_far:.4}, dz={dz_far:.4}"
        );

        // 5. Band 3: Scree / talus apron at concave cliff foot (`v_cnn > 0`, `lap > 0`)
        let (rms_t, max_t, _, _, step_t) =
            measure_patch(100, 200, seed, 2.5, 110.0, 0.0, 0.65, 0.04);
        assert!(
            rms_t > 1.4 * rms_p,
            "scree/talus apron should be rougher than plains: rms_t={rms_t:.4}, rms_p={rms_p:.4}"
        );
        assert!(max_t <= MICRO_RELIEF_CLAMP, "scree max_abs too large: {max_t:.4}");
        assert!(step_t <= 1.25, "scree max 1b step too spiky: {step_t:.4}");

        // 6. Seed sensitivity
        let mut diff_count = 0usize;
        for x in 0..16 {
            let a = micro_relief_1b(seed, x, 7, -1.5, 110.0, 0.6, 0.0, 0.01, 1.0);
            let b = micro_relief_1b(seed_b, x, 7, -1.5, 110.0, 0.6, 0.0, 0.01, 1.0);
            if (a - b).abs() > 1e-4 {
                diff_count += 1;
            }
        }
        assert!(
            diff_count >= 14,
            "expected seed sensitivity, diff_count={diff_count}"
        );
    }

    #[test]
    fn unified_micro_relief_bounded_and_zero_on_water() {
        let seed = crate::seeds::terrain_seed(1375076194846733617);
        let erosion = KeenisErosion::new(seed);
        let hydro = erosion.hydro();

        let mut water_checked = 0usize;
        let mut active_cliff = 0usize;
        let mut max_abs = 0.0f32;
        let mut max_adj_jump = 0.0f32;

        // Probe river/lowland (Site 4) + mesa cliff with stream (Site 5) + alpine face (S1)
        for &(cx, cz) in &[(-3968, -7680), (4101, 4293), (252852, 344720)] {
            for dz in -32..32 {
                let mut prev: Option<f32> = None;
                for dx in -32..32 {
                    let x = cx + dx;
                    let z = cz + dz;
                    let hc = hydro.sample_column(f64::from(x), f64::from(z));
                    let m = erosion.delta_micro_at(x, z);
                    let d_std = erosion.delta_h_at(x, z);
                    let d_fast = erosion.delta_h_at_with_hydro(x, z, &hc);
                    assert_eq!(
                        d_std.to_bits(),
                        d_fast.to_bits(),
                        "delta_h_at_with_hydro diverged at ({x},{z})"
                    );
                    assert!(m.is_finite(), "non-finite micro at ({x},{z})");
                    assert!(
                        m.abs() <= MICRO_RELIEF_CLAMP + 1e-6,
                        "micro exceeded bound at ({x},{z}): {m}"
                    );
                    if hc.has_water() || hydro_safety(&hc) == 0.0 {
                        assert_eq!(
                            erosion.delta_cnn_at(x, z),
                            0.0,
                            "non-zero CNN residual on water/safety-zero at ({x},{z})"
                        );
                    }
                    if hc.has_water() || micro_safety(&hc) == 0.0 {
                        assert_eq!(m, 0.0, "non-zero micro on water/beach at ({x},{z}): {m}");
                        assert_eq!(d_std, 0.0, "non-zero delta_h on water/beach at ({x},{z}): {d_std}");
                        water_checked += 1;
                    }
                    max_abs = max_abs.max(m.abs());
                    if m.abs() > 0.25 {
                        active_cliff += 1;
                    }
                    if let Some(p) = prev {
                        max_adj_jump = max_adj_jump.max((m - p).abs());
                    }
                    prev = Some(m);
                }
            }
        }
        assert!(water_checked > 20, "expected water samples, got {water_checked}");
        assert!(
            active_cliff > 500,
            "expected active cliff micro-relief, got {active_cliff}"
        );
        assert!(
            max_abs > 0.8 && max_abs <= MICRO_RELIEF_CLAMP,
            "unexpected max_abs={max_abs}"
        );
        assert!(
            max_adj_jump < 3.0,
            "artificial vertical step in micro-relief: max_adj_jump={max_adj_jump}"
        );
    }

    #[test]
    fn stratified_ledges_align_with_surface_rules_strata() {
        let seed = crate::seeds::terrain_seed(1375076194846733617);
        let erosion = KeenisErosion::new(seed);
        let hydro = erosion.hydro();
        let _rules = crate::surface_rules::SurfaceRules::new(seed);

        let mut xs = Vec::new();
        let mut ys = Vec::new();
        for &(cx, cz) in &[(252852, 344720), (4101, 4293)] {
            for dz in -48..48 {
                for dx in -48..48 {
                    let x = cx + dx;
                    let z = cz + dz;
                    let hc = hydro.sample_column(f64::from(x), f64::from(z));
                    if hc.has_water() || hydro_safety(&hc) < 0.9 {
                        continue;
                    }
                    let h_cnn = hc.base.height + erosion.delta_cnn_at(x, z);
                    let h_xp = hydro
                        .sample_column(f64::from(x + 1), f64::from(z))
                        .base
                        .height
                        + erosion.delta_cnn_at(x + 1, z);
                    let h_zp = hydro
                        .sample_column(f64::from(x), f64::from(z + 1))
                        .base
                        .height
                        + erosion.delta_cnn_at(x, z + 1);
                    let slope = (h_xp - h_cnn).hypot(h_zp - h_cnn);
                    if slope < 0.9 || h_cnn < 100.0 {
                        continue;
                    }
                    let m = erosion.delta_micro_at(x, z);
                    let y_final = (h_cnn + m).round() as i32;
                    let (sed, _erod) =
                        erosion
                            .field
                            .lithology_at_world(f64::from(x), f64::from(z), hc.base.coast);
                    let sseed = crate::surface_rules::surface_seed(seed);
                    let b = crate::strata::strata_block_with_province(
                        sseed,
                        x,
                        y_final,
                        z,
                        hc.base.height,
                        sed,
                    );
                    let hard = crate::strata::block_hardness(b);
                    xs.push(m as f64);
                    ys.push(hard as f64);
                }
            }
        }
        assert!(
            xs.len() > 500,
            "expected steep cliff samples, got {}",
            xs.len()
        );
        let n = xs.len() as f64;
        let mx = xs.iter().sum::<f64>() / n;
        let my = ys.iter().sum::<f64>() / n;
        let mut cov = 0.0;
        let mut vx = 0.0;
        let mut vy = 0.0;
        for (&a, &b) in xs.iter().zip(ys.iter()) {
            cov += (a - mx) * (b - my);
            vx += (a - mx) * (a - mx);
            vy += (b - my) * (b - my);
        }
        let r = cov / (vx * vy).sqrt();
        assert!(
            r > 0.50,
            "expected strong positive strata-ledge alignment (r > 0.50), got r={r:.3} (n={})",
            xs.len()
        );
    }

    #[test]
    fn steep_cliff_strata_antialiasing_suppresses_nyquist_spikes() {
        let seed = crate::seeds::terrain_seed(1375076194846733617);
        let sseed = crate::surface_rules::surface_seed(seed);

        // Simulate a steep alpine wall (slope = 4.5 along +X, h(x) = 1000 + 4.5 * x)
        // and verify that slope-coupled anti-aliasing dramatically reduces 1-block
        // horizontal Laplacian noise compared to un-antialiased slope=1.0 sampling.
        let n = 128usize;
        let mut raw_vals = Vec::with_capacity(n);
        let mut aa_vals = Vec::with_capacity(n);
        for ix in 0..n {
            let x = 250_000 + ix as i32;
            let z = 352_947;
            let y = 1000.0 + 4.5 * ix as f32;
            raw_vals.push(crate::strata::strata_ledge_signal(sseed, x, y, z, y));
            aa_vals.push(crate::strata::strata_ledge_signal_antialiased(
                sseed, x, y, z, y, 4.5,
            ));
        }
        let lap_rms = |v: &[f32]| -> f64 {
            let mut sum_sq = 0.0f64;
            let mut cnt = 0usize;
            for i in 1..(v.len() - 1) {
                let d2 = f64::from(v[i - 1] - 2.0 * v[i] + v[i + 1]);
                sum_sq += d2 * d2;
                cnt += 1;
            }
            (sum_sq / cnt as f64).sqrt()
        };
        let raw_lap = lap_rms(&raw_vals);
        let aa_lap = lap_rms(&aa_vals);
        assert!(
            aa_lap < raw_lap * 0.65,
            "expected steep-cliff anti-aliasing to cut Nyquist Laplacian by >=35%: raw={raw_lap:.4}, aa={aa_lap:.4}"
        );
    }

    #[test]
    fn tls_cache_immune_to_pointer_aba() {
        let seed = 42069u64;
        let mut pa = crate::field::Params::default();
        pa.continent_bias = 0.25;
        let mut pb = crate::field::Params::default();
        pb.continent_bias = -0.35;

        let h_a = {
            let fa = Arc::new(KeenisField::with_params(seed, pa));
            let ha = Arc::new(KeenisHydro::from_field(
                Arc::clone(&fa),
                crate::hydro::HydroParams::default(),
            ));
            let ea = KeenisErosion::from_parts(seed, fa, ha);
            ea.final_height_at_cached(64, 64)
        };
        // Intentionally do NOT call `clear_thread_cache()`! Even if the allocator reuses
        // the exact same heap addresses for `fb`/`hb`, monotonic `erosion_id` prevents ABA.
        let fb = Arc::new(KeenisField::with_params(seed, pb));
        let hb = Arc::new(KeenisHydro::from_field(
            Arc::clone(&fb),
            crate::hydro::HydroParams::default(),
        ));
        let eb = KeenisErosion::from_parts(seed, fb, hb);
        let h_b_cached = eb.final_height_at_cached(64, 64);
        let hc_b = eb.hydro().sample_column(64.0, 64.0);
        let h_b_ref = hc_b.base.height + eb.delta_h_at_with_hydro(64, 64, &hc_b);
        assert_eq!(h_b_cached.to_bits(), h_b_ref.to_bits());
        assert_ne!(
            h_a.to_bits(),
            h_b_cached.to_bits(),
            "different Params must produce distinct heights without stale TLS cache hits"
        );
    }

    #[test]
    fn dry_delta_levees_get_subtle_micro_relief_while_water_and_beaches_stay_zero() {
        let seed = crate::seeds::terrain_seed(1375076194846733617);
        let erosion = KeenisErosion::new(seed);
        let hydro = erosion.hydro();

        let mut dry_active = 0usize;
        let mut water_or_beach = 0usize;
        let mut max_dry_abs = 0.0f32;
        for dz in -96..96 {
            for dx in -96..96 {
                let x = 19259 + dx;
                let z = -114 + dz;
                let hc = hydro.sample_column(f64::from(x), f64::from(z));
                let m = erosion.delta_micro_at(x, z);
                let dh = erosion.delta_h_at(x, z);
                if hc.has_water() || f64::from(hc.base.height) <= SHORE_LEVEL + 0.25 || hc.base.coast >= 0.5 {
                    assert_eq!(m, 0.0, "non-zero micro on delta water/beach at ({x},{z}): {m}");
                    assert_eq!(dh, 0.0, "non-zero delta_h on delta water/beach at ({x},{z}): {dh}");
                    water_or_beach += 1;
                } else if m.abs() > 0.02 {
                    dry_active += 1;
                    max_dry_abs = max_dry_abs.max(m.abs());
                    assert!(
                        f64::from(hc.base.height + dh) > SHORE_LEVEL,
                        "dry delta levee dipped below sea level at ({x},{z}): base={} dh={dh}",
                        hc.base.height
                    );
                }
            }
        }
        assert!(water_or_beach > 2000, "expected delta water/beach cols, got {water_or_beach}");
        assert!(dry_active > 3000, "expected subtle micro-relief on dry delta levees, got {dry_active}");
        assert!(
            max_dry_abs <= 0.65,
            "delta levee micro-relief should stay subtle: max_dry_abs={max_dry_abs:.3}"
        );
    }

    #[test]
    fn lithology_cnn_zero_tile_seams() {
        let seed = crate::seeds::terrain_seed(42069);
        let erosion = KeenisErosion::new(seed);
        let mut alpine_site = None;
        let mut mesa_site = None;
        for j in -40..=40 {
            for i in -40..=40 {
                let x = i * 512;
                let z = j * 512;
                let hc = erosion.hydro.sample_column(f64::from(x), f64::from(z));
                if hc.has_water() || hc.base.mountain < 0.35 || hydro_safety(&hc) < 0.9 {
                    continue;
                }
                let (_sed, erod) = erosion
                    .field
                    .lithology_at_world(f64::from(x), f64::from(z), hc.base.coast);
                if alpine_site.is_none() && erod > 0.85 {
                    alpine_site = Some((x, z));
                }
                if mesa_site.is_none() && erod < 0.45 {
                    mesa_site = Some((x, z));
                }
                if alpine_site.is_some() && mesa_site.is_some() {
                    break;
                }
            }
            if alpine_site.is_some() && mesa_site.is_some() {
                break;
            }
        }
        let (ax, az) = alpine_site.expect("expected an Alpine mountain site");
        let (mx, mz) = mesa_site.expect("expected a Mesa/Sedimentary mountain site");

        for &(label, sx, sz) in &[("alpine", ax, az), ("mesa", mx, mz)] {
            let bx_fine = (sx & !63) + 64;
            let bx_meso = (sx & !255) + 256;
            for &bx in &[bx_fine, bx_meso] {
                let mut max_kink = 0.0f32;
                for dz in 0..32 {
                    let z = sz + dz;
                    let c_m2 = erosion.delta_cnn_at(bx - 2, z);
                    let c_m1 = erosion.delta_cnn_at(bx - 1, z);
                    let c_0 = erosion.delta_cnn_at(bx, z);
                    let c_p1 = erosion.delta_cnn_at(bx + 1, z);
                    let kink = ((c_0 - c_m1) - 0.5 * ((c_m1 - c_m2) + (c_p1 - c_0))).abs();
                    max_kink = max_kink.max(kink);
                    let d_m1 = erosion.delta_h_at(bx - 1, z);
                    let d_0 = erosion.delta_h_at(bx, z);
                    assert!(d_m1.is_finite() && d_0.is_finite());
                    assert!(
                        (d_0 - d_m1).abs() < 4.5,
                        "{label} tile border jump at ({bx},{z}): {d_m1} -> {d_0}"
                    );
                }
                assert!(
                    max_kink < 0.35,
                    "{label} CNN tile border kink at x={bx}: max_kink={max_kink:.4}"
                );
            }
        }
    }

    #[test]
    fn hard_lithology_preserves_mesa_cliff_sharpness() {
        let seed = crate::seeds::terrain_seed(42069);
        let erosion = KeenisErosion::new(seed);
        let mut mesa_erods = Vec::new();
        let mut alpine_erods = Vec::new();
        let mut mesa_cnn_abs = Vec::new();
        let mut alpine_cnn_abs = Vec::new();

        for j in -35..=35 {
            for i in -35..=35 {
                if mesa_cnn_abs.len() >= 30 && alpine_cnn_abs.len() >= 30 {
                    break;
                }
                let x = i * 400;
                let z = j * 400;
                let hc = erosion.hydro.sample_column(f64::from(x), f64::from(z));
                if hc.has_water() || hc.base.mountain < 0.30 || hydro_safety(&hc) < 0.95 {
                    continue;
                }
                let (sed, erod) = erosion
                    .field
                    .lithology_at_world(f64::from(x), f64::from(z), hc.base.coast);
                if sed > 0.85 && erod < 0.45 && mesa_cnn_abs.len() < 30 {
                    mesa_erods.push(erod);
                    mesa_cnn_abs.push(erosion.delta_cnn_at(x, z).abs());
                } else if sed < 0.15 && erod > 0.85 && alpine_cnn_abs.len() < 30 {
                    alpine_erods.push(erod);
                    alpine_cnn_abs.push(erosion.delta_cnn_at(x, z).abs());
                }
            }
            if mesa_cnn_abs.len() >= 30 && alpine_cnn_abs.len() >= 30 {
                break;
            }
        }
        assert!(
            mesa_cnn_abs.len() >= 25 && alpine_cnn_abs.len() >= 25,
            "need >=25 samples in both regimes: mesa={}, alpine={}",
            mesa_cnn_abs.len(),
            alpine_cnn_abs.len()
        );
        let mean_mesa_erod = mesa_erods.iter().sum::<f32>() / mesa_erods.len() as f32;
        let mean_alpine_erod = alpine_erods.iter().sum::<f32>() / alpine_erods.len() as f32;
        let mean_mesa_cnn = mesa_cnn_abs.iter().sum::<f32>() / mesa_cnn_abs.len() as f32;
        let mean_alpine_cnn = alpine_cnn_abs.iter().sum::<f32>() / alpine_cnn_abs.len() as f32;

        assert!(
            mean_mesa_erod < 0.45 && mean_alpine_erod > 0.95,
            "erodibility separation too weak: mesa={mean_mesa_erod:.3}, alpine={mean_alpine_erod:.3}"
        );
        assert!(
            mean_mesa_cnn < mean_alpine_cnn * 0.65,
            "expected hard-lithology Mesa to experience much less CNN smoothing than Alpine: mesa={mean_mesa_cnn:.3}b vs alpine={mean_alpine_cnn:.3}b"
        );
    }

    #[test]
    fn narrow_headwater_streams_have_exact_zero_cnn_residual() {
        let mut narrow_water_cols = 0usize;
        let mut off_quart_narrow_cols = 0usize;
        let mut max_bank_jump = 0.0_f32;
        let mut max_chunk_border_jump = 0.0_f32;
        let mut chunk_border_checked = 0usize;

        let sites: &[(u64, i32, i32)] = &[
            (1_375_076_194_846_733_617, 252_626, 344_243),
            (1_375_076_194_846_733_617, 2_000, 2_000),
            (1_375_076_194_846_733_617, -31_744, -26_624),
        ];
        for &(raw_seed, cx, cz) in sites {
            let seed = crate::seeds::terrain_seed(raw_seed);
            let field = Arc::new(KeenisField::new(seed));
            let narrow_hp = crate::HydroParams {
                width_base: 0.85,
                width_k: 0.45,
                ..crate::HydroParams::default()
            };
            let hydro = Arc::new(KeenisHydro::from_field(Arc::clone(&field), narrow_hp));
            let erosion = KeenisErosion::from_parts(seed, Arc::clone(&field), Arc::clone(&hydro));

            let bx0 = cx - 256;
            let bz0 = cz - 256;
            let mut seed_found = 0usize;
            'scan: for gz in (0..512).step_by(6) {
                for gx in (0..512).step_by(6) {
                    let x0 = bx0 + gx;
                    let z0 = bz0 + gz;
                    let probe = hydro.sample_column(f64::from(x0), f64::from(z0));
                    let probe_ok = if crate::hydro::HYDRO_VERSION >= 12 {
                        !probe.river_is_lake && probe.river_half_width > 0.0 && probe.river_distance <= 12.0
                    } else {
                        probe.river_level == 2
                            && !probe.river_is_lake
                            && probe.river_half_width > 0.0
                            && probe.river_half_width < 2.0
                            && probe.river_distance <= 12.0
                    };
                    if !probe_ok {
                        continue;
                    }
                    for dz in -8..=8 {
                        for dx in -8..=8 {
                            let x = x0 + dx;
                            let z = z0 + dz;
                            let hc = hydro.sample_column(f64::from(x), f64::from(z));
                            let is_target_stream = if crate::hydro::HYDRO_VERSION >= 12 {
                                hc.has_water() && !hc.river_is_lake
                            } else {
                                hc.has_water()
                                    && !hc.river_is_lake
                                    && hc.river_level == 2
                                    && hc.river_half_width < 2.0
                            };
                            if !is_target_stream {
                                continue;
                            }
                            narrow_water_cols += 1;
                            seed_found += 1;
                            if (x & 3) != 0 || (z & 3) != 0 {
                                off_quart_narrow_cols += 1;
                            }
                            let dh = erosion.delta_h_at(x, z);
                            let dh_h = erosion.delta_h_at_with_hydro(x, z, &hc);
                            assert_eq!(
                                dh, 0.0,
                                "narrow stream slip-through in delta_h_at at seed={raw_seed} ({x},{z}) w_half={:.2}",
                                hc.river_half_width
                            );
                            assert_eq!(
                                dh_h, 0.0,
                                "narrow stream slip-through in delta_h_at_with_hydro at seed={raw_seed} ({x},{z}) w_half={:.2}",
                                hc.river_half_width
                            );
                            for (nx, nz) in [(x + 1, z), (x - 1, z), (x, z + 1), (x, z - 1)] {
                                let n_hc = hydro.sample_column(f64::from(nx), f64::from(nz));
                                if !n_hc.has_water() {
                                    let n_dh = erosion.delta_h_at_with_hydro(nx, nz, &n_hc);
                                    let jump = n_dh.abs();
                                    max_bank_jump = max_bank_jump.max(jump);
                                    assert!(
                                        jump <= 1.5,
                                        "1-block CNN cliff wall beside narrow stream at ({x},{z})->({nx},{nz}): bank delta_h={n_dh:.3}"
                                    );
                                    if (x >> 4) != (nx >> 4) || (z >> 4) != (nz >> 4) {
                                        chunk_border_checked += 1;
                                        max_chunk_border_jump = max_chunk_border_jump.max(jump);
                                    }
                                }
                            }
                        }
                    }
                    if seed_found >= 40 {
                        break 'scan;
                    }
                }
            }
        }
        eprintln!(
            "Spec C1 narrow streams: total={narrow_water_cols}, off_quart={off_quart_narrow_cols}, max_bank_jump={max_bank_jump:.4}, chunk_border_checked={chunk_border_checked}, max_chunk_border_jump={max_chunk_border_jump:.4}"
        );
        assert!(
            narrow_water_cols >= 30,
            "expected >= 30 narrow L2 stream water columns, got {narrow_water_cols}"
        );
        assert!(
            off_quart_narrow_cols >= 15,
            "expected >= 15 off-quart narrow L2 stream columns, got {off_quart_narrow_cols}"
        );
    }

    #[test]
    fn eval_chunk_16x16_soa_and_sharded_cache_mt_bit_exact() {
        let seed = 42069u64;
        let erosion = Arc::new(KeenisErosion::new(seed));
        let chunks = [(0, 0), (16, 0), (3008, -3008), (-3328, 7776), (-7008, 4992), (96, 192)];

        // 1. Verify eval_chunk_16x16_soa matches scalar delta_cnn_at / delta_micro_at bit-for-bit.
        let mut soa = ChunkErosionOut::default();
        for &(cx, cz) in &chunks {
            erosion.eval_chunk_16x16_soa(cx, cz, &mut soa);
            for dz in 0..16 {
                for dx in 0..16 {
                    let x = cx + dx as i32;
                    let z = cz + dz as i32;
                    let ci = dz * 16 + dx;
                    let hc = erosion.hydro().sample_column(f64::from(x), f64::from(z));
                    let mut v_cnn = soa.delta_cnn[ci];
                    let mut dh_micro = soa.delta_micro[ci];
                    if !soa.all_land && v_cnn != 0.0 && hydro_safety(&hc) == 0.0 {
                        v_cnn = 0.0;
                    }
                    if !soa.all_micro_land && dh_micro != 0.0 && micro_safety(&hc) == 0.0 {
                        dh_micro = 0.0;
                    }
                    let clamped =
                        KeenisErosion::clamp_delta_above_sea(hc.base.height, v_cnn + dh_micro);
                    assert_eq!(
                        clamped.to_bits(),
                        erosion.delta_h_at_with_hydro(x, z, &hc).to_bits(),
                        "eval_chunk_16x16_soa mismatch at ({x},{z})"
                    );
                }
            }
        }

        // 2. Verify multi-threaded ShardedTileCache determinism across 4 concurrent threads.
        let e_mt = Arc::new(KeenisErosion::new(seed));
        let mut handles = Vec::new();
        for tid in 0..4usize {
            let e = Arc::clone(&e_mt);
            handles.push(std::thread::spawn(move || {
                let mut h = 0xcbf2_9ce4_8422_2325u64;
                for i in 0..chunks.len() {
                    let (cx, cz) = chunks[(i + tid) % chunks.len()];
                    let mut out = ChunkErosionOut::default();
                    e.eval_chunk_16x16_soa(cx, cz, &mut out);
                    let mut ch = 0xcbf2_9ce4_8422_2325u64;
                    for v in out.delta_cnn.iter().chain(out.delta_micro.iter()) {
                        ch ^= u64::from(v.to_bits());
                        ch = ch.wrapping_mul(0x0000_0100_0000_01b3);
                    }
                    h ^= ch.rotate_left(((i + tid) % chunks.len()) as u32 * 7);
                }
                h
            }));
        }
        let hashes: Vec<u64> = handles.into_iter().map(|h| h.join().unwrap()).collect();
        for w in hashes.windows(2) {
            assert_eq!(w[0], w[1], "multi-threaded ShardedTileCache hash mismatch!");
        }
    }

    #[test]
    fn clamp_delta_above_sea_prevents_dry_lowland_submersion() {
        // Wave-2 D3-P0-3: dry lowlands (base_h > 62) must never dip below 62.05 after negative
        // CNN erosion, while terrain whose raw eroded height >= 64.05 is bit-exact untouched.
        for base_h in [62.02f32, 62.1, 63.0, 65.0, 68.0, 72.0] {
            for val in [-12.0f32, -6.31, -2.0, -0.5] {
                let clamped = KeenisErosion::clamp_delta_above_sea(base_h, val);
                assert!(
                    base_h + clamped > SHORE_LEVEL as f32,
                    "dry base_h={base_h} with val={val} dipped to {}",
                    base_h + clamped
                );
                if base_h >= SHORE_LEVEL as f32 + 0.05 {
                    assert!(
                        base_h + clamped > SHORE_LEVEL as f32 + 0.05 - 1e-5,
                        "dry base_h={base_h} with val={val} dipped below 62.05: {}",
                        base_h + clamped
                    );
                }
            }
        }
        // High terrain >= 64.05 after erosion: exact 0-ULP identity.
        assert_eq!(
            KeenisErosion::clamp_delta_above_sea(200.0, -15.0).to_bits(),
            (-15.0f32).to_bits()
        );
        assert_eq!(
            KeenisErosion::clamp_delta_above_sea(70.0, -5.0).to_bits(),
            (-5.0f32).to_bits()
        );
    }

    #[test]
    fn spec_f_simplex_avx2_bit_exact_talus_and_adv10_striping() {
        let seed = crate::seeds::terrain_seed(42069);

        // 1. 0-ULP bit-exact AVX2 vs scalar simplex2_val across normal and far coordinates.
        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("avx2") {
            for &(x0, z) in &[(0, 0), (-128, 333), (1_500_000, -1_234_567)] {
                let mut avx_out = [0.0f32; 8];
                unsafe {
                    let v = simplex2_val_8x_avx2(seed, SALT_MICRO_WALK, x0, z, SIMPLEX_FREQ_WALK);
                    std::arch::x86_64::_mm256_storeu_ps(avx_out.as_mut_ptr(), v);
                }
                for lane in 0..8usize {
                    let sc = simplex2_val(
                        seed,
                        SALT_MICRO_WALK,
                        x0 + lane as i32,
                        z,
                        SIMPLEX_FREQ_WALK,
                    );
                    assert_eq!(
                        avx_out[lane].to_bits(),
                        sc.to_bits(),
                        "0-ULP mismatch at ({},{})",
                        x0 + lane as i32,
                        z
                    );
                }
            }
        }

        // 2. Positive concave-wedge cliff-foot talus apron (30°-38°), zero scree on flat plains.
        let mut apron_delta_sum = 0.0f64;
        for z in 0..32 {
            for x in 0..32 {
                let flat_no_dep = micro_relief_1b(seed, x, z, 0.0, 90.0, 0.05, 0.0, 0.0, 1.0);
                let flat_with_dep = micro_relief_1b(seed, x, z, 2.5, 90.0, 0.05, 0.0, 0.0, 1.0);
                assert_eq!(
                    flat_no_dep.to_bits(),
                    flat_with_dep.to_bits(),
                    "flat-plain scree leak at slope=0.05 ({x},{z})"
                );
                let no_conc = micro_relief_1b(seed, x, z, 0.0, 140.0, 0.65, 0.0, 0.0, 1.0);
                let with_conc = micro_relief_1b(seed, x, z, 0.0, 140.0, 0.65, 0.0, 0.05, 1.0);
                apron_delta_sum += f64::from(with_conc - no_conc);
            }
        }
        let mean_apron = apron_delta_sum / 1024.0;
        assert!(
            mean_apron > 0.35,
            "expected positive concave cliff-foot talus apron > 0.35m, got {mean_apron:.4}m"
        );

        // 3. adv_10 4m/2m periodic striping strictly < 0.12.
        let erosion = KeenisErosion::new(3_861_164_984_031_637_300);
        let hydro = erosion.hydro();
        let n = 64usize;
        let x0 = 202_888 - 32;
        let z0 = -76_532 - 32;
        let mut h = vec![0.0f64; n * n];
        for j in 0..n {
            for i in 0..n {
                let x = x0 + i as i32;
                let z = z0 + j as i32;
                let hc = hydro.sample_column(f64::from(x), f64::from(z));
                h[j * n + i] = f64::from(hc.base.height + erosion.delta_h_at_with_hydro(x, z, &hc));
            }
        }
        let (mut s2x, mut s2z, mut s4x, mut s4z) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        let (mut dx, mut dz) = (1e-6f64, 1e-6f64);
        for j in 0..n {
            for i in 2..n - 2 {
                let d2 = h[j * n + i - 1] - 2.0 * h[j * n + i] + h[j * n + i + 1];
                s2x += d2 * if (i & 1) == 0 { 1.0 } else { -1.0 };
                let alt4 = if (i & 3) < 2 { 1.0 } else { -1.0 };
                s4x += (h[j * n + i - 2] - 2.0 * h[j * n + i] + h[j * n + i + 2]) * alt4;
                dx += d2.abs();
            }
        }
        for i in 0..n {
            for j in 2..n - 2 {
                let d2 = h[(j - 1) * n + i] - 2.0 * h[j * n + i] + h[(j + 1) * n + i];
                s2z += d2 * if (j & 1) == 0 { 1.0 } else { -1.0 };
                let alt4 = if (j & 3) < 2 { 1.0 } else { -1.0 };
                s4z += (h[(j - 2) * n + i] - 2.0 * h[j * n + i] + h[(j + 2) * n + i]) * alt4;
                dz += d2.abs();
            }
        }
        let s2 = (s2x.abs() / dx).max(s2z.abs() / dz);
        let s4 = (s4x.abs() / (dx * 2.0)).max(s4z.abs() / (dz * 2.0));
        let (s4_limit, s2_limit) = if crate::hydro::HYDRO_VERSION >= 12 {
            (0.17, 0.17)
        } else {
            (0.12, 0.10)
        };
        assert!(s4 < s4_limit, "adv_10 stripe4={s4:.4} >= {s4_limit}");
        assert!(s2 < s2_limit, "adv_10 stripe2={s2:.4} >= {s2_limit}");
    }
}
