// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ethan Poag.
//! Batched `KeenisField` evaluators (`sample_chunk_16x16` and `sample_rect_strided`) with:
//! 1. **Stack-hoisted lattice corner gradients + 4-wide AVX2 `f64` `gnoise`** (0-ULP bit-exact
//!    with scalar `gnoise_in`, zero `GRADIENTS` TLS lookups in the 256-column loop) for
//!    `warp`, `level_warp[0..3]`, and `s(20)` rock detail.
//! 2. **Chunk-AABB `carve` segment culling** (culls the 25 `CarveWin` segments down to `0–4`
//!    active segments per level ONCE per chunk/rect, 0-ULP bit-exact!).
//! 3. **Hoisted `MacroWorldTile` / `MacroShapeTile` lookups** (typically 1 tile per chunk!).

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::cast_lossless,
    clippy::cast_possible_wrap,
    clippy::needless_range_loop,
    clippy::too_many_arguments,
    clippy::suboptimal_flops
)]

use super::{
    Column, GRADIENT_SLOTS, GRADIENTS, KeenisField, PreSeg, SEA_LEVEL, Seg, Shape, WIN_F9,
    gradient_in, lerp, macro_tile, mix, seg_dist_sq, smin, smoothstep,
};

const MAX_STACK_GRID_SIDE: usize = 8;
const MAX_STACK_GRID_LEN: usize = MAX_STACK_GRID_SIDE * MAX_STACK_GRID_SIDE;

/// Precompute `(cos, sin)` lattice corner gradients for `[i0..i0+wi] × [j0..j0+hj]` onto the stack
/// in a single `GRADIENTS` borrow, then evaluate `gnoise` for `n` points `(xs[k], zs[k])`
/// using 4-wide AVX2 `f64` (exact IEEE-754 mul/add/sub order -> 0-ULP bit-exact with `gnoise_in`).
fn eval_gnoise_batch(
    seed: u64,
    xs: &[f64],
    zs: &[f64],
    out: &mut [f64],
) {
    let n = xs.len();
    debug_assert_eq!(zs.len(), n);
    debug_assert_eq!(out.len(), n);
    if n == 0 {
        return;
    }

    let mut min_i = i64::MAX;
    let mut max_i = i64::MIN;
    let mut min_j = i64::MAX;
    let mut max_j = i64::MIN;
    for k in 0..n {
        let i = xs[k].floor() as i64;
        let j = zs[k].floor() as i64;
        if i < min_i {
            min_i = i;
        }
        if i > max_i {
            max_i = i;
        }
        if j < min_j {
            min_j = j;
        }
        if j > max_j {
            max_j = j;
        }
    }

    let wi = (max_i - min_i + 2) as usize;
    let hj = (max_j - min_j + 2) as usize;
    if wi <= MAX_STACK_GRID_SIDE && hj <= MAX_STACK_GRID_SIDE {
        let mut gc = [0.0f64; MAX_STACK_GRID_LEN];
        let mut gs = [0.0f64; MAX_STACK_GRID_LEN];
        GRADIENTS.with(|g| {
            let mut g = g.borrow_mut();
            debug_assert_eq!(g.len(), GRADIENT_SLOTS);
            for dj in 0..hj {
                let j = min_j + dj as i64;
                let hj_hash = (j as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F);
                let row = dj * wi;
                for di in 0..wi {
                    let i = min_i + di as i64;
                    let hi_hash = (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
                    let h = mix(seed ^ mix(hi_hash ^ hj_hash));
                    let (c, s) = gradient_in(&mut g, h);
                    gc[row + di] = c;
                    gs[row + di] = s;
                }
            }
        });

        #[cfg(target_arch = "x86_64")]
        {
            if is_x86_feature_detected!("avx2") {
                // SAFETY: AVX2 checked via runtime CPU feature detection.
                unsafe {
                    eval_gnoise_hoisted_avx2(xs, zs, min_i, min_j, wi, &gc, &gs, out);
                }
                return;
            }
        }
        eval_gnoise_hoisted_scalar(xs, zs, min_i, min_j, wi, &gc, &gs, out);
    } else {
        // Fallback for wide strided rects that span > 7 lattice cells.
        GRADIENTS.with(|g| {
            let mut g = g.borrow_mut();
            debug_assert_eq!(g.len(), GRADIENT_SLOTS);
            for k in 0..n {
                out[k] = super::gnoise_in(&mut g, seed, xs[k], zs[k]);
            }
        });
    }
}

#[inline]
fn eval_gnoise_hoisted_scalar(
    xs: &[f64],
    zs: &[f64],
    min_i: i64,
    min_j: i64,
    wi: usize,
    gc: &[f64; MAX_STACK_GRID_LEN],
    gs: &[f64; MAX_STACK_GRID_LEN],
    out: &mut [f64],
) {
    for k in 0..xs.len() {
        let x = xs[k];
        let z = zs[k];
        let xi = x.floor();
        let zi = z.floor();
        let fx = x - xi;
        let fz = z - zi;
        let di = (xi as i64 - min_i) as usize;
        let dj = (zi as i64 - min_j) as usize;
        let idx00 = dj * wi + di;
        let idx10 = idx00 + 1;
        let idx01 = idx00 + wi;
        let idx11 = idx01 + 1;
        let u = fx * fx * fx * (fx * (fx * 6.0 - 15.0) + 10.0);
        let v = fz * fz * fz * (fz * (fz * 6.0 - 15.0) + 10.0);
        let n00 = gc[idx00] * fx + gs[idx00] * fz;
        let n10 = gc[idx10] * (fx - 1.0) + gs[idx10] * fz;
        let n01 = gc[idx01] * fx + gs[idx01] * (fz - 1.0);
        let n11 = gc[idx11] * (fx - 1.0) + gs[idx11] * (fz - 1.0);
        out[k] = 1.45 * lerp(v, lerp(u, n00, n10), lerp(u, n01, n11));
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn eval_gnoise_hoisted_avx2(
    xs: &[f64],
    zs: &[f64],
    min_i: i64,
    min_j: i64,
    wi: usize,
    gc: &[f64; MAX_STACK_GRID_LEN],
    gs: &[f64; MAX_STACK_GRID_LEN],
    out: &mut [f64],
) {
    use std::arch::x86_64::*;

    unsafe {
        let v_one = _mm256_set1_pd(1.0);
        let v_six = _mm256_set1_pd(6.0);
        let v_fifteen = _mm256_set1_pd(15.0);
        let v_ten = _mm256_set1_pd(10.0);
        let v_scale = _mm256_set1_pd(1.45);

        let n = xs.len();
        let mut k = 0usize;
        while k + 4 <= n {
            let vx = _mm256_loadu_pd(xs.as_ptr().add(k));
            let vz = _mm256_loadu_pd(zs.as_ptr().add(k));
            let vxi = _mm256_floor_pd(vx);
            let vzi = _mm256_floor_pd(vz);
            let vfx = _mm256_sub_pd(vx, vxi);
            let vfz = _mm256_sub_pd(vz, vzi);

            let mut xi_arr = [0.0f64; 4];
            let mut zi_arr = [0.0f64; 4];
            _mm256_storeu_pd(xi_arr.as_mut_ptr(), vxi);
            _mm256_storeu_pd(zi_arr.as_mut_ptr(), vzi);

            let mut c00 = [0.0f64; 4];
            let mut s00 = [0.0f64; 4];
            let mut c10 = [0.0f64; 4];
            let mut s10 = [0.0f64; 4];
            let mut c01 = [0.0f64; 4];
            let mut s01 = [0.0f64; 4];
            let mut c11 = [0.0f64; 4];
            let mut s11 = [0.0f64; 4];

            for lane in 0..4 {
                let di = (xi_arr[lane] as i64 - min_i) as usize;
                let dj = (zi_arr[lane] as i64 - min_j) as usize;
                let idx00 = dj * wi + di;
                let idx10 = idx00 + 1;
                let idx01 = idx00 + wi;
                let idx11 = idx01 + 1;
                c00[lane] = *gc.get_unchecked(idx00);
                s00[lane] = *gs.get_unchecked(idx00);
                c10[lane] = *gc.get_unchecked(idx10);
                s10[lane] = *gs.get_unchecked(idx10);
                c01[lane] = *gc.get_unchecked(idx01);
                s01[lane] = *gs.get_unchecked(idx01);
                c11[lane] = *gc.get_unchecked(idx11);
                s11[lane] = *gs.get_unchecked(idx11);
            }

            // Exact IEEE-754 order (no FMA) -> 0-ULP bit-exact with scalar `gnoise_in`.
            let u = _mm256_mul_pd(
                _mm256_mul_pd(_mm256_mul_pd(vfx, vfx), vfx),
                _mm256_add_pd(
                    _mm256_mul_pd(vfx, _mm256_sub_pd(_mm256_mul_pd(vfx, v_six), v_fifteen)),
                    v_ten,
                ),
            );
            let v = _mm256_mul_pd(
                _mm256_mul_pd(_mm256_mul_pd(vfz, vfz), vfz),
                _mm256_add_pd(
                    _mm256_mul_pd(vfz, _mm256_sub_pd(_mm256_mul_pd(vfz, v_six), v_fifteen)),
                    v_ten,
                ),
            );

            let vfx1 = _mm256_sub_pd(vfx, v_one);
            let vfz1 = _mm256_sub_pd(vfz, v_one);

            let n00 = _mm256_add_pd(
                _mm256_mul_pd(_mm256_loadu_pd(c00.as_ptr()), vfx),
                _mm256_mul_pd(_mm256_loadu_pd(s00.as_ptr()), vfz),
            );
            let n10 = _mm256_add_pd(
                _mm256_mul_pd(_mm256_loadu_pd(c10.as_ptr()), vfx1),
                _mm256_mul_pd(_mm256_loadu_pd(s10.as_ptr()), vfz),
            );
            let n01 = _mm256_add_pd(
                _mm256_mul_pd(_mm256_loadu_pd(c01.as_ptr()), vfx),
                _mm256_mul_pd(_mm256_loadu_pd(s01.as_ptr()), vfz1),
            );
            let n11 = _mm256_add_pd(
                _mm256_mul_pd(_mm256_loadu_pd(c11.as_ptr()), vfx1),
                _mm256_mul_pd(_mm256_loadu_pd(s11.as_ptr()), vfz1),
            );

            let l0 = _mm256_add_pd(n00, _mm256_mul_pd(u, _mm256_sub_pd(n10, n00)));
            let l1 = _mm256_add_pd(n01, _mm256_mul_pd(u, _mm256_sub_pd(n11, n01)));
            let res =
                _mm256_mul_pd(v_scale, _mm256_add_pd(l0, _mm256_mul_pd(v, _mm256_sub_pd(l1, l0))));
            _mm256_storeu_pd(out.as_mut_ptr().add(k), res);
            k += 4;
        }

        if k < n {
            eval_gnoise_hoisted_scalar(&xs[k..], &zs[k..], min_i, min_j, wi, gc, gs, &mut out[k..]);
        }
    }
}

/// Evaluate `fbm(seed, ox[k], oz[k], wavelength, octaves, gain)` across a batch of `n <= 256`
/// columns using stack-hoisted AVX2 `gnoise` (0-ULP bit-exact with scalar `fbm_in`).
fn eval_fbm_batch(
    seed: u64,
    xs: &[f64],
    zs: &[f64],
    wavelength: f64,
    octaves: u32,
    gain: f64,
    out: &mut [f64],
) {
    let n = xs.len();
    debug_assert!(n <= 256);
    let mut px = [0.0f64; 256];
    let mut pz = [0.0f64; 256];
    let mut tmp = [0.0f64; 256];
    for k in 0..n {
        px[k] = xs[k] / wavelength;
        pz[k] = zs[k] / wavelength;
        out[k] = 0.0;
    }
    let mut amp = 1.0;
    let mut norm = 0.0;
    for o in 0..octaves {
        eval_gnoise_batch(
            seed.wrapping_add(u64::from(o) * 0x632B_E59B),
            &px[..n],
            &pz[..n],
            &mut tmp[..n],
        );
        for k in 0..n {
            out[k] += amp * tmp[k];
        }
        norm += amp;
        if o + 1 < octaves {
            amp *= gain;
            for k in 0..n {
                let (c, s) = (0.8, 0.6);
                let (nx, nz) = (c * px[k] - s * pz[k], s * px[k] + c * pz[k]);
                px[k] = nx * 2.03 + 17.3;
                pz[k] = nz * 2.03 - 9.1;
            }
        }
    }
    for k in 0..n {
        out[k] /= norm;
    }
}

/// Minimum squared distance from a point `(x, z)` to an AABB `[x0, x1] × [z0, z1]`.
#[inline]
fn point_aabb_dist_sq(x: f64, z: f64, x0: f64, x1: f64, z0: f64, z1: f64) -> f64 {
    let dx = if x < x0 {
        x0 - x
    } else if x > x1 {
        x - x1
    } else {
        0.0
    };
    let dz = if z < z0 {
        z0 - z
    } else if z > z1 {
        z - z1
    } else {
        0.0
    };
    dx * dx + dz * dz
}

/// Minimum squared distance between two AABBs `[ax0, ax1] × [az0, az1]` and `[bx0, bx1] × [bz0, bz1]`.
#[inline]
fn aabb_aabb_dist_sq(
    ax0: f64,
    ax1: f64,
    az0: f64,
    az1: f64,
    bx0: f64,
    bx1: f64,
    bz0: f64,
    bz1: f64,
) -> f64 {
    let dx = if ax1 < bx0 {
        bx0 - ax1
    } else if bx1 < ax0 {
        ax0 - bx1
    } else {
        0.0
    };
    let dz = if az1 < bz0 {
        bz0 - az1
    } else if bz1 < az0 {
        az0 - bz1
    } else {
        0.0
    };
    dx * dx + dz * dz
}

impl KeenisField {
    /// Batch-evaluate a `16×16` chunk (`x in x0..x0+16, z in z0..z0+16`, row-major `dz*16+dx`).
    /// Uses stack-hoisted AVX2 `f64` `gnoise`, hoisted `MacroWorldTile`/`MacroShapeTile`, and
    /// chunk-AABB `carve` segment culling. **0-ULP bit-exact** with calling `sample_column` 256×!
    pub fn sample_chunk_16x16(&self, x0: i32, z0: i32, out: &mut [Column; 256]) {
        self.sample_rect_strided_inner::<false>(x0, z0, 1, 16, 16, out);
    }

    /// Batch-evaluate an arbitrary strided grid (`nx * nz <= 256`) with optional `SURFACE_ONLY`.
    /// **0-ULP bit-exact** with calling `sample_column` / `sample_surface_only` per cell!
    pub(crate) fn sample_rect_strided_inner<const SURFACE_ONLY: bool>(
        &self,
        x0: i32,
        z0: i32,
        stride: i32,
        nx: usize,
        nz: usize,
        out: &mut [Column],
    ) {
        let n = nx * nz;
        debug_assert!(n <= 256 && out.len() >= n);
        if n == 0 {
            return;
        }

        // 1. Origin-offset coordinates (ox, oz)
        let mut ox = [0.0f64; 256];
        let mut oz = [0.0f64; 256];
        let o0x = self.p.origin.0;
        let o0z = self.p.origin.1;
        let mut idx = 0usize;
        for dz in 0..nz {
            let wz_f = f64::from(z0 + dz as i32 * stride) + o0z;
            for dx in 0..nx {
                ox[idx] = f64::from(x0 + dx as i32 * stride) + o0x;
                oz[idx] = wz_f;
                idx += 1;
            }
        }

        // 2. Stack-hoisted AVX2 `warp(ox, oz)` (0-ULP bit-exact with `warp_in`)
        let mut dwx = [0.0f64; 256];
        let mut dwz = [0.0f64; 256];
        eval_fbm_batch(self.s(11), &ox[..n], &oz[..n], 2600.0, 3, 0.5, &mut dwx[..n]);
        eval_fbm_batch(self.s(12), &ox[..n], &oz[..n], 2600.0, 3, 0.5, &mut dwz[..n]);
        let mut wx = [0.0f64; 256];
        let mut wz = [0.0f64; 256];
        let w_amp = self.p.warp;
        for k in 0..n {
            wx[k] = ox[k] + w_amp * dwx[k];
            wz[k] = oz[k] + w_amp * dwz[k];
        }

        // 3. Hoisted MacroShapeTile bicubic sampling (usually 1 tile for the entire chunk!)
        let mut ms_arr = [macro_tile::MacroShapeSample {
            u_base: 0.0,
            m: 0.0,
            c: 0.0,
            bluff: 0.0,
            fjord: 0.0,
            canyon_zone: 0.0,
            upland_raw: 0.0,
            basin_124: -1.0,
            mesa_25_w: -1.0,
            any_dunes_band: false,
            any_bathy_band: false,
            any_coastal_geom: false,
            any_dry_wash_basin: false,
        }; 256];
        let mut u_arr = [0.0f64; 256];
        let mut h_arr = [0.0f64; 256];
        let mut any_coastal_geom = false;
        let mut any_dry_wash_basin = false;

        let (mut cur_stx, _, _) = macro_tile::tile_coords(wx[0]);
        let (mut cur_stz, _, _) = macro_tile::tile_coords(wz[0]);
        let mut cur_stile = self.get_shape_tile(cur_stx, cur_stz);
        for k in 0..n {
            let (tx, lx, fx) = macro_tile::tile_coords(wx[k]);
            let (tz, lz, fz) = macro_tile::tile_coords(wz[k]);
            if tx != cur_stx || tz != cur_stz {
                cur_stx = tx;
                cur_stz = tz;
                cur_stile = self.get_shape_tile(tx, tz);
            }
            let cx = macro_tile::cr_weights(fx);
            let cz = macro_tile::cr_weights(fz);
            let ms = cur_stile.sample_all(self, wx[k], wz[k], lx, lz, &cx, &cz);
            let u = if ms.any_dunes_band || ms.any_bathy_band {
                ms.u_base + self.coastal_dunes_and_bathy(wx[k], wz[k], ms.c, ms.m, ms.bluff)
            } else {
                ms.u_base
            };
            ms_arr[k] = ms;
            u_arr[k] = u;
            h_arr[k] = u;
            any_coastal_geom |= ms.any_coastal_geom;
            any_dry_wash_basin |= ms.any_dry_wash_basin;
        }

        // 4. Three-level carve with stack-hoisted AVX2 level_warp + Chunk-AABB segment culling!
        let mut floor0 = [0.0f64; 256];
        let mut dist0 = [f64::MAX; 256];
        let mut dist1 = [f64::MAX; 256];
        let mut tmp_x = [0.0f64; 256];
        let mut tmp_z = [0.0f64; 256];
        let mut g_out = [0.0f64; 256];
        let mut lx = [0.0f64; 256];
        let mut lz = [0.0f64; 256];

        for level in 0..3u8 {
            let l = level as usize;
            let sp = self.p.level_spacing[l];
            let a = 0.22 * sp;
            let b = self.p.bend * sp;
            let inv_13sp = 1.0 / (1.3 * sp);
            let inv_04sp = 1.0 / (0.4 * sp);

            // 4a. Stack-hoisted AVX2 level_warp (0-ULP bit-exact with `level_warp_exact_in`)
            for k in 0..n {
                tmp_x[k] = wx[k] * inv_13sp;
                tmp_z[k] = wz[k] * inv_13sp;
            }
            eval_gnoise_batch(self.s(40 + u64::from(level)), &tmp_x[..n], &tmp_z[..n], &mut g_out[..n]);
            for k in 0..n {
                lx[k] = wx[k] + a * g_out[k];
                tmp_x[k] = lx[k] * inv_13sp;
            }
            eval_gnoise_batch(self.s(50 + u64::from(level)), &tmp_x[..n], &tmp_z[..n], &mut g_out[..n]);
            for k in 0..n {
                lz[k] = wz[k] + a * g_out[k];
                tmp_x[k] = lx[k] * inv_04sp;
                tmp_z[k] = lz[k] * inv_04sp;
            }
            eval_gnoise_batch(self.s(60 + u64::from(level)), &tmp_x[..n], &tmp_z[..n], &mut g_out[..n]);
            for k in 0..n {
                lx[k] += b * g_out[k];
                tmp_x[k] = lx[k] * inv_04sp;
            }
            eval_gnoise_batch(self.s(70 + u64::from(level)), &tmp_x[..n], &tmp_z[..n], &mut g_out[..n]);
            for k in 0..n {
                lz[k] += b * g_out[k];
            }

            // 4b. Compute chunk warped AABB & check if all columns share one (ci, cj) cell.
            let mut min_lx = f64::INFINITY;
            let mut max_lx = f64::NEG_INFINITY;
            let mut min_lz = f64::INFINITY;
            let mut max_lz = f64::NEG_INFINITY;
            let mut max_h = f64::NEG_INFINITY;
            for k in 0..n {
                if lx[k] < min_lx {
                    min_lx = lx[k];
                }
                if lx[k] > max_lx {
                    max_lx = lx[k];
                }
                if lz[k] < min_lz {
                    min_lz = lz[k];
                }
                if lz[k] > max_lz {
                    max_lz = lz[k];
                }
                if h_arr[k] > max_h {
                    max_h = h_arr[k];
                }
            }
            let ci_min = (min_lx / sp).floor() as i32;
            let ci_max = (max_lx / sp).floor() as i32;
            let cj_min = (min_lz / sp).floor() as i32;
            let cj_max = (max_lz / sp).floor() as i32;

            if ci_min == ci_max && cj_min == cj_max {
                // Fast path (>95% of chunks): all columns share ONE CarveWin -> Chunk-AABB cull!
                self.ensure_carve_win(level, ci_min, cj_min);
                let w = self.p.level_width[l] * sp;
                let flat = 0.04 * w;
                let k_blend = self.p.blend;
                let need_dist = level == 0 || (level == 1 && any_coastal_geom);

                let mut active = [PreSeg::EMPTY; 25];
                let mut n_active = 0usize;
                WIN_F9.with(|wins| {
                    let borrow = wins.borrow();
                    let win = borrow[l].as_ref().expect("WIN_F9 populated");

                    // For level 0 (or coastal level 1), compute an exact upper bound on `bd`
                    // across the chunk so we can cull far-away non-carving segments safely!
                    let dist_bound = if level == 0 {
                        let cx_mid = 0.5 * (min_lx + max_lx);
                        let cz_mid = 0.5 * (min_lz + max_lz);
                        let half_diag = (0.5 * (max_lx - min_lx)).hypot(0.5 * (max_lz - min_lz));
                        let mut best_mid2 = f64::INFINITY;
                        for ps in &win.pre[..win.n_pre] {
                            let (d2, _) = seg_dist_sq(cx_mid, cz_mid, &ps.seg);
                            if d2 < best_mid2 {
                                best_mid2 = d2;
                            }
                        }
                        if best_mid2.is_finite() {
                            best_mid2.sqrt() + half_diag + 1.0
                        } else {
                            f64::INFINITY
                        }
                    } else if level == 1 && any_coastal_geom {
                        301.0
                    } else {
                        0.0
                    };

                    for ps in &win.pre[..win.n_pre] {
                        let box_d2 = aabb_aabb_dist_sq(
                            min_lx, max_lx, min_lz, max_lz, ps.min_x, ps.max_x, ps.min_z, ps.max_z,
                        );
                        let can_carve = ps.min_bed < max_h && box_d2 <= ps.ow_max * ps.ow_max;
                        let can_be_nearest =
                            need_dist && box_d2 <= dist_bound * dist_bound;
                        if can_carve || can_be_nearest {
                            active[n_active] = *ps;
                            n_active += 1;
                        }
                    }
                });

                if n_active == 0 {
                    if level == 0 {
                        for k in 0..n {
                            floor0[k] = u_arr[k];
                            dist0[k] = f64::MAX;
                        }
                    } else if level == 1 {
                        for k in 0..n {
                            dist1[k] = f64::MAX;
                        }
                    }
                    continue;
                }

                for k in 0..n {
                    let hk = h_arr[k];
                    let lxk = lx[k];
                    let lzk = lz[k];
                    let mut out_h = hk;
                    let mut bd = f64::MAX;
                    let mut bd2 = f64::INFINITY;
                    let mut bf = hk;
                    let mut scree_cache: Option<f64> = None;
                    let mut wiggle_cache: Option<f64> = None;
                    for ps in &active[..n_active] {
                        if !need_dist {
                            if ps.min_bed >= hk {
                                continue;
                            }
                            let box_d2 = point_aabb_dist_sq(
                                lxk, lzk, ps.min_x, ps.max_x, ps.min_z, ps.max_z,
                            );
                            if box_d2 > ps.ow_max * ps.ow_max {
                                continue;
                            }
                        }
                        let s: &Seg = &ps.seg;
                        let (d2, t) = seg_dist_sq(lxk, lzk, s);
                        let bed = lerp(t, s.fa, s.fb);
                        let ow = w * (0.55 + 0.15 * lerp(t, f64::from(s.oa), f64::from(s.ob)));
                        let need_carve = bed < hk && d2 <= ow * ow;
                        if d2 >= bd2 && !need_carve {
                            continue;
                        }
                        let d = d2.sqrt();
                        if d < bd {
                            bd = d;
                            bd2 = d2;
                            bf = bed;
                        }
                        if bed < hk && d < ow {
                            let depth = hk - bed;
                            let kk = k_blend.min(0.5 * depth);
                            let scree_n = if bed > 190.0 && depth > 70.0 {
                                *scree_cache.get_or_insert_with(|| self.scree_noise(lxk, lzk, hk))
                            } else {
                                0.0
                            };
                            let zone = if level <= 2 && bed > 66.0 && depth > 24.0 {
                                ms_arr[k].canyon_zone
                            } else {
                                0.0
                            };
                            let fjord = if level <= 1 && depth > 55.0 && bed < 260.0 {
                                ms_arr[k].fjord
                            } else {
                                0.0
                            };
                            let cut = self.valley_cut(
                                level,
                                lxk,
                                lzk,
                                flat,
                                ow,
                                d,
                                bed,
                                hk,
                                scree_n,
                                zone,
                                fjord,
                                &mut wiggle_cache,
                            );
                            out_h = smin(out_h, cut, kk);
                        }
                    }
                    h_arr[k] = out_h;
                    if level == 0 {
                        floor0[k] = bf.min(u_arr[k]);
                        dist0[k] = bd;
                    } else if level == 1 {
                        dist1[k] = bd;
                    }
                }
            } else {
                // Rare chunk straddling a drainage cell border: fall back per-column to `carve_with_macro`.
                for k in 0..n {
                    let (nh, d, bed) = self.carve_with_macro(
                        level,
                        lx[k],
                        lz[k],
                        h_arr[k],
                        ms_arr[k].canyon_zone,
                        ms_arr[k].fjord,
                    );
                    h_arr[k] = nh;
                    if level == 0 {
                        floor0[k] = bed.min(u_arr[k]);
                        dist0[k] = d;
                    } else if level == 1 {
                        dist1[k] = d;
                    }
                }
            }
        }

        // 5. Dry-wash + coastal geomorphology (skipped in O(1) when tile flags are false!)
        if any_dry_wash_basin {
            for k in 0..n {
                h_arr[k] = self.dry_wash_carve_with_macro(
                    wx[k],
                    wz[k],
                    u_arr[k],
                    ms_arr[k].m,
                    h_arr[k],
                    floor0[k],
                    dist0[k],
                    &ms_arr[k],
                );
            }
        }
        if any_coastal_geom {
            for k in 0..n {
                if ms_arr[k].any_coastal_geom {
                    h_arr[k] = self.coastal_geom_cached(
                        wx[k],
                        wz[k],
                        h_arr[k],
                        u_arr[k],
                        ms_arr[k].m,
                        ms_arr[k].c,
                        dist0[k],
                        dist1[k],
                        Some(ms_arr[k].bluff),
                    );
                }
            }
        }

        // 6. Stack-hoisted AVX2 `s(20)` rock detail (evaluated only if any column has `rock > 0`)
        let mut rock_amp = [0.0f64; 256];
        let mut any_rock = false;
        let detail = self.p.detail;
        for k in 0..n {
            let above = (h_arr[k] - SEA_LEVEL).max(0.0);
            let r = detail * (0.3 + 0.7 * ms_arr[k].m) * (above / 400.0).min(1.0);
            rock_amp[k] = r;
            if r > 0.0 {
                any_rock = true;
            }
        }
        if any_rock {
            let mut rock_n = [0.0f64; 256];
            eval_fbm_batch(self.s(20), &ox[..n], &oz[..n], 150.0, 3, 0.45, &mut rock_n[..n]);
            for k in 0..n {
                if rock_amp[k] > 0.0 {
                    h_arr[k] += rock_amp[k] * rock_n[k];
                }
            }
        }

        // 7. Assemble final `Column`s (hoisted MacroWorldTile if `!SURFACE_ONLY`)
        if SURFACE_ONLY {
            for k in 0..n {
                let h = h_arr[k];
                let u = u_arr[k];
                let f0 = floor0[k];
                let c = ms_arr[k].c;
                let rel = ((h - f0) / (u - f0).max(1.0)).clamp(0.0, 1.0);
                let coast = if c >= 0.0 {
                    1.0 - smoothstep(c, 0.03, 0.08)
                } else {
                    1.0 - smoothstep(-c, 0.08, 0.14)
                };
                out[k] = Column {
                    height: h as f32,
                    continents: 0.0,
                    erosion: 0.0,
                    ridges: 0.0,
                    mountain: ms_arr[k].m as f32,
                    coast: coast as f32,
                    river_distance: dist0[k] as f32,
                    river_bed: f0.min(h) as f32,
                    valley_position: rel as f32,
                };
            }
        } else {
            let (mut cur_wtx, _, _) = macro_tile::tile_coords(ox[0]);
            let (mut cur_wtz, _, _) = macro_tile::tile_coords(oz[0]);
            let mut cur_wtile = self.get_world_tile(cur_wtx, cur_wtz);
            for k in 0..n {
                let (wtx, wlx, wfx) = macro_tile::tile_coords(ox[k]);
                let (wtz, wlz, wfz) = macro_tile::tile_coords(oz[k]);
                if wtx != cur_wtx || wtz != cur_wtz {
                    cur_wtx = wtx;
                    cur_wtz = wtz;
                    cur_wtile = self.get_world_tile(wtx, wtz);
                }
                let wcx = macro_tile::cr_weights(wfx);
                let wcz = macro_tile::cr_weights(wfz);
                let s = Shape {
                    height: h_arr[k],
                    uplift: u_arr[k],
                    floor0: floor0[k],
                    dist0: dist0[k],
                    mountain: ms_arr[k].m,
                    c: ms_arr[k].c,
                };
                out[k] = self.finish_column_from_world_tile(
                    ox[k], oz[k], &s, h_arr[k], &cur_wtile, wlx, wlz, &wcx, &wcz,
                );
            }
        }
    }
}
