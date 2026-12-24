// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ethan Poag.
//! Hydro v2.1 Universal Non-River Specialist Suite — Emergent Knickpoint Waterfalls,
//! Lithology-Aware Long-Profile Grading & Irregular Step-Pools (`W1 + W3`).
//!
//! - **Lithology-aware 1D long-profile grading (`grade_long_profile`):**
//!   - Smoothly grades soft-rock / moderate-slope reaches toward concave-up equilibrium
//!     (`water_y <= surf_h - 0.15`).
//!   - Preserves crisp vertical knickpoints across hard-over-soft escarpments or steep bedrock
//!     breaks (`dz/ds >= 0.35` with `H_up >= 0.45`, or `Δz >= 4.5 m` over `<= 12 m`) instead of
//!     smearing them into ramps, naturally enabling multi-tier cascades on stepped cliffs.
//!   - Shapes irregular natural step-pools (`6–18 m` pools, `1–2 m` boulder sills, seeded by
//!     world-coord noise + rock hardness) on steep reaches (`0.07 <= S < 0.25`).
//! - **Emergent knickpoint waterfalls (`eval_waterfall_column` + `eval_waterfall_voxel`):**
//!   - Recessed semicircular rocky amphitheater behind and beside the falling curtain.
//!   - Deep boulder/cobble plunge pool (`depth ∝ (Q * Δz)^0.35`, clamped `2.5–6.5 m`, elongated
//!     downstream) with a wider natural cobble tailout.
//!   - Walkable 3D overhang cave SDF behind the falling water curtain (`caprock >= 2.80 m`,
//!     `headroom >= 2.60 m`).
//!   - Tree-clearance predicate (`is_in_waterfall_tree_clearance`) covering the lip (`<= 8` blocks),
//!     recessed amphitheater, and plunge-pool rim.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::cast_lossless
)]

use std::f64::consts::TAU;

use crate::hash::{det_sin, value2};

use super::tier0_voronoi::ReachKind;

/// Minimum guaranteed continuous caprock roof thickness (blocks) above every waterfall cave column.
/// Chosen at `2.80 m` so discrete 1-block voxelization always retains `>= 2` (typically 3) solid
/// caprock blocks, matching `winner-v2`'s `2.74 m` target.
pub const MIN_CAPROCK_ROOF_BLOCKS: f32 = 2.80;

/// Minimum walkable headroom (blocks) for an overhang cave column to be carved.
pub const MIN_CAVE_HEADROOM_BLOCKS: f32 = 2.60;

/// Minimum knickpoint vertical drop (m) that automatically attaches an emergent waterfall.
pub const MIN_WATERFALL_DROP_M: f64 = 5.0;

/// Minimum slope for steep-reach irregular step-pool shaping.
pub const STEP_POOL_SLOPE_MIN: f32 = 0.07;

/// Upper exclusive slope bound for steep-reach irregular step-pool shaping.
pub const STEP_POOL_SLOPE_MAX: f32 = 0.25;

/// Horizontal clearance (blocks) around the waterfall lip where trees are suppressed.
pub const WATERFALL_LIP_TREE_CLEARANCE_M: f64 = 8.0;

pub use crate::hydro_v21::{WaterfallSpec, WaterfallVoxelSample};

/// Detected crisp knickpoint break along a graded `4 m` routed river chain.
#[derive(Clone, Copy, Debug)]
pub struct KnickpointBreak {
    /// Vertex index of the waterfall brink / lip (last high vertex before the drop).
    pub lip_idx: usize,
    /// Vertex index at the foot of the drop where the plunge pool settles.
    pub plunge_idx: usize,
    /// Grounded water surface elevation at the lip (`<= surf_h[lip_idx] - 0.15`).
    pub lip_y: f64,
    /// Grounded water surface elevation at the plunge foot (`<= surf_h[plunge_idx] - 0.15`).
    pub plunge_y: f64,
    /// Total vertical drop `lip_y - plunge_y` (m).
    pub drop_m: f64,
    /// Upstream F18 rock hardness `H_up` at the caprock lip.
    pub hardness_up: f64,
}

#[inline]
fn smoothstep_f64(edge0: f64, edge1: f64, x: f64) -> f64 {
    let t = ((x - edge0) / (edge1 - edge0).max(1e-9)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// World-coordinate & rock-hardness seeded step-pool phase in `[0.0, 1.0)` for steep mountain
/// streams (`0.07 <= S < 0.25`).
///
/// Strictly monotonically descending along any falling stream (no L1 tile seam drift because it
/// depends purely on world `(wx, wz)`, elevation `elev`, rock hardness `hardness`, and `seed`).
/// - `frac ∈ [0.00, 0.16)`: `1–2 m` boulder sill lip (water drops briskly, bed at baseline `0.0`)
/// - `frac ∈ [0.16, 0.82)`: `6–18 m` calm irregular pool (flatter water, gentle scoured bed)
/// - `frac ∈ [0.82, 1.00)`: aerated plunge pocket immediately downstream of the upstream sill
#[inline]
#[must_use]
pub fn eval_step_pool_phase(
    wx: f64,
    wz: f64,
    elev: f64,
    hardness: f64,
    seed: u64,
) -> f64 {
    const BASE_STEP_Z: f64 = 1.55;
    let h = hardness.clamp(0.0, 1.0);
    let n1 = f64::from(value2(seed, 951, wx / 42.0, wz / 42.0));
    let n2 = f64::from(value2(seed, 952, wx / 19.0, wz / 19.0));
    let u = elev / BASE_STEP_Z;
    // Strictly monotonic aperiodic warp: dw/du in [0.58, 1.42] -> irregular step heights
    // 1.09..2.67 m -> irregular pool lengths 6–18 m across steep slopes [0.07, 0.25).
    let p1 = 0.27 * TAU * u + 1.4 * n1;
    let p2 = 0.17 * TAU * u + 1.1 * n2 + 0.85 * h;
    let w_phase = u + 0.165 * p1.sin() + 0.13 * p2.sin() + 0.20 * n1;
    w_phase - w_phase.floor()
}

/// Lithology-aware 1D long-profile grading along a `4 m` routed (2× Catmull-Rom subdivided)
/// river polyline.
///
/// 1. **Knickpoint detection:** identifies hard-over-soft escarpments or steep bedrock breaks
///    (`dz/ds >= 0.35` with `H_up >= 0.45`, or `Δz >= 4.5 m` over `<= 12 m`) and marks crisp
///    barriers so downstream/upstream smoothing never smears cliffs into ramps.
/// 2. **Concave-up equilibrium grading:** smooths soft-rock / moderate-slope reaches with a
///    bounded local stencil (`<= 28 m << 256 m` L1 halo -> `0.000 m` seam invariance), strictly
///    preserving `water_y <= surf_h - 0.15` and `>= sea_level`.
/// 3. **Crisp knickpoint preservation:** holds the caprock brink up at `lip_y` and drops sharply
///    down to `plunge_y` right below the lip.
/// 4. **Irregular step-pools:** shapes natural `6–18 m` pools separated by `1–2 m` boulder sills
///    on steep reaches (`0.07 <= S < 0.25`) away from major escarpments, seeded by world-coord
///    noise + rock hardness.
///
/// Returns `(graded_water_y, knickpoints)` where every returned [`KnickpointBreak`] has
/// `drop_m >= MIN_WATERFALL_DROP_M` (`5.0 m`).
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn grade_long_profile(
    pts_x: &[f64],
    pts_z: &[f64],
    arc: &[f64],
    surf_h: &[f64],
    hardness: &[f64],
    wy_raw: &[f64],
    macro_slope: &[f64],
    reach: &[ReachKind],
    sea_level: f64,
    seed: u64,
) -> (Vec<f64>, Vec<KnickpointBreak>) {
    let m = wy_raw.len();
    if m < 3 {
        return (wy_raw.to_vec(), Vec::new());
    }

    // -------------------------------------------------------------------------
    // Stage 1: Detect crisp knickpoint windows (hard-over-soft escarpments or
    //          steep bedrock breaks: dz/ds >= 0.35 && H_up >= 0.45, OR
    //          Δz >= 4.5 m over <= 12 m).
    // -------------------------------------------------------------------------
    let mut raw_knicks: Vec<(usize, usize, f64)> = Vec::new();
    let mut i = 1usize;
    while i + 1 < m {
        if matches!(
            reach[i],
            ReachKind::Lake | ReachKind::Braided | ReachKind::CoastalMouth
        ) || wy_raw[i] <= sea_level + 4.5
        {
            i += 1;
            continue;
        }

        let h_up = hardness[i].max(hardness[i.saturating_sub(1)]);
        let mut triggered_j: Option<usize> = None;
        let mut j = i + 1;
        while j < m {
            let ds = arc[j] - arc[i];
            if ds > 12.2 {
                break;
            }
            if ds >= 2.0 {
                let dz_raw = wy_raw[i] - wy_raw[j];
                let dz_surf = surf_h[i] - surf_h[j];
                let dz_eff = dz_raw.min(dz_surf.max(dz_raw * 0.85));
                let local_grad = dz_eff / ds;
                let hard_escarp = local_grad >= 0.35 && h_up >= 0.45 && dz_eff >= 2.8;
                let steep_break = dz_eff >= 4.5 && ds <= 12.2;
                if hard_escarp || steep_break {
                    triggered_j = Some(j);
                    break;
                }
            }
            j += 1;
        }

        if let Some(j_hit) = triggered_j {
            // Find the steepest local break inside [i..j_hit].
            let mut k_steep = i;
            let mut best_grad = f64::NEG_INFINITY;
            for k in i..j_hit {
                let ds_k = (arc[k + 1] - arc[k]).max(0.5);
                let g_k = (surf_h[k] - surf_h[k + 1]).max(wy_raw[k] - wy_raw[k + 1]) / ds_k;
                if g_k > best_grad {
                    best_grad = g_k;
                    k_steep = k;
                }
            }

            // Walk lip_idx back to the brink of the steep face (<= 8 m upstream of k_steep).
            let mut lip_idx = k_steep;
            while lip_idx > 1 && (arc[k_steep] - arc[lip_idx - 1]) <= 8.0 {
                let ds_b = (arc[lip_idx] - arc[lip_idx - 1]).max(0.5);
                let g_b = (wy_raw[lip_idx - 1] - wy_raw[lip_idx]) / ds_b;
                if g_b >= 0.26 {
                    lip_idx -= 1;
                } else {
                    break;
                }
            }

            // Walk plunge_idx forward to the foot of the steep cliff face (capped at <= 54 m
            // so tall escarpment cliffs like 55 m hero falls collect their full drop to the valley
            // floor in one dramatic plunge, while flatter benches < 0.38 split cleanly into
            // natural multi-tier cascades!).
            let mut plunge_idx = (k_steep + 1).max(j_hit).min(m - 1);
            while plunge_idx + 1 < m && (arc[plunge_idx + 1] - arc[lip_idx]) <= 54.0 {
                let ds_f = (arc[plunge_idx + 1] - arc[plunge_idx]).max(0.5);
                let g_f = (wy_raw[plunge_idx] - wy_raw[plunge_idx + 1]) / ds_f;
                if g_f >= 0.38 {
                    plunge_idx += 1;
                } else {
                    break;
                }
            }

            // Require a genuine convex escarpment break (plateau/bench approaching a steep
            // cliff, OR a clear terrain steepening ratio `g_dn_surf >= 1.45 * g_up` with
            // `g_up <= 0.55`). Rejects uniform or flattening steep mountain slopes (like
            // `rand_gorge`'s smooth 0.65..0.95 snowy mountainside) so they flow as natural
            // alpine cascades instead of stacked 35-50 m vertical shafts & stone aqueduct towers.
            let mut up_idx = lip_idx;
            while up_idx > 0 && (arc[lip_idx] - arc[up_idx]) < 14.0 {
                up_idx -= 1;
            }
            let mut up_idx2 = up_idx;
            while up_idx2 > 0 && (arc[lip_idx] - arc[up_idx2]) < 26.0 {
                up_idx2 -= 1;
            }
            let g_up1 = if up_idx < lip_idx {
                ((surf_h[up_idx] - surf_h[lip_idx]) / (arc[lip_idx] - arc[up_idx]).max(0.5))
                    .max(0.0)
            } else {
                macro_slope[lip_idx].abs()
            };
            let g_up2 = if up_idx2 < lip_idx {
                ((surf_h[up_idx2] - surf_h[lip_idx]) / (arc[lip_idx] - arc[up_idx2]).max(0.5))
                    .max(0.0)
            } else {
                g_up1
            };
            let g_up = if arc[lip_idx] - arc[up_idx] < 8.0 {
                g_up1.max(g_up2).max(macro_slope[lip_idx].abs())
            } else {
                g_up1.max(g_up2)
            };
            let ds_dn = (arc[plunge_idx] - arc[lip_idx]).max(1.0);
            let g_dn_surf = ((surf_h[lip_idx] - surf_h[plunge_idx]) / ds_dn).max(0.0);
            let has_gentle_approach = g_up <= 0.35 && g_dn_surf >= 0.40;
            let has_convex_break = g_up <= 0.55 && g_dn_surf >= g_up * 1.45 && g_dn_surf >= 0.55;
            if !(has_gentle_approach || has_convex_break) {
                i += 1;
                continue;
            }

            let h_lip = hardness[lip_idx].max(hardness[lip_idx.saturating_sub(1)]);
            if let Some(prev) = raw_knicks.last_mut() {
                // Merge if physically overlapping or tightly adjacent on the SAME continuous
                // cliff face (eliminates closely-spaced multi-drop rock fins).
                if lip_idx <= prev.1 + 3 && (arc[plunge_idx] - arc[prev.0]) <= 34.0 {
                    prev.1 = prev.1.max(plunge_idx);
                    prev.2 = prev.2.max(h_lip);
                } else {
                    raw_knicks.push((lip_idx, plunge_idx, h_lip));
                }
            } else {
                raw_knicks.push((lip_idx, plunge_idx, h_lip));
            }
            i = (plunge_idx + 1).max(i + 1);
        } else {
            i += 1;
        }
    }

    // Mark knickpoint barriers so Stage 2 grading never smears across a cliff lip.
    let mut knick_barrier = vec![false; m];
    for &(lip_idx, plunge_idx, _) in &raw_knicks {
        for flag in &mut knick_barrier[lip_idx..=plunge_idx] {
            *flag = true;
        }
    }

    // -------------------------------------------------------------------------
    // Stage 2: Lithology-aware concave-up grading on soft/moderate reaches.
    //          Bounded local stencil (6 passes * 2 verts ~ 28 m << 256 m halo).
    // -------------------------------------------------------------------------
    let mut wy = wy_raw.to_vec();
    if m >= 5 {
        let mut wy_tmp = vec![0.0f64; m];
        for _ in 0..6 {
            wy_tmp[0] = wy[0];
            wy_tmp[m - 1] = wy[m - 1];
            for k in 1..(m - 1) {
                if knick_barrier[k]
                    || matches!(reach[k], ReachKind::Lake | ReachKind::CoastalMouth)
                {
                    wy_tmp[k] = wy[k];
                    continue;
                }
                let soft = (1.0 - hardness[k].clamp(0.0, 1.0)).clamp(0.15, 1.0);
                let mod_slope = 1.0 - smoothstep_f64(0.05, 0.20, macro_slope[k].abs());
                let alpha = (0.20 + 0.65 * soft) * (0.25 + 0.75 * mod_slope);
                if alpha < 0.05 {
                    wy_tmp[k] = wy[k];
                    continue;
                }

                // Neumann one-sided stencil that never reaches across a knickpoint barrier.
                let mut w_sum = 6.0;
                let mut v_sum = 6.0 * wy[k];
                if !knick_barrier[k - 1] {
                    w_sum += 4.0;
                    v_sum += 4.0 * wy[k - 1];
                    if k >= 2 && !knick_barrier[k - 2] {
                        w_sum += 1.0;
                        v_sum += wy[k - 2];
                    }
                }
                if !knick_barrier[k + 1] {
                    w_sum += 4.0;
                    v_sum += 4.0 * wy[k + 1];
                    if k + 2 < m && !knick_barrier[k + 2] {
                        w_sum += 1.0;
                        v_sum += wy[k + 2];
                    }
                }
                let avg = v_sum / w_sum;

                // Concave-up equilibrium bias: gently pull down convex bumps on soft rock
                // toward the concave chord between immediate neighbors.
                let target = if !knick_barrier[k - 1] && !knick_barrier[k + 1] {
                    let chord = 0.5 * (wy[k - 1] + wy[k + 1]);
                    if wy[k] > chord {
                        avg * 0.65 + chord * 0.35
                    } else {
                        avg
                    }
                } else {
                    avg
                };

                let graded = wy[k] * (1.0 - alpha) + target * alpha;
                let cap_hi = (surf_h[k] - 0.15).min(wy_raw[k] + 0.14).max(sea_level);
                let cap_lo = (wy_raw[k] - 1.15 * soft).max(sea_level).min(cap_hi);
                wy_tmp[k] = graded.clamp(cap_lo, cap_hi);
            }
            wy.copy_from_slice(&wy_tmp);
        }
    }

    // -------------------------------------------------------------------------
    // Stage 3: Preserve crisp vertical knickpoints. Keep tall escarpment
    //          RiverSegment bank stepping (`drop >= 42 m`, e.g. 54 m hero falls)
    //          over the first ~16 m behind the plunge pool so flanking cliffs
    //          never suffer a 50-block Voronoi guillotine; smaller drops
    //          (`drop < 42 m`, e.g. parallel mountain cascades) drop cleanly at
    //          `lip_idx + 1` so even deduplicated parallel chains form clean
    //          vertical curtains instead of smeared checkerboard rapid ramps.
    // -------------------------------------------------------------------------
    for &(lip_idx, plunge_idx, _) in &raw_knicks {
        let lip_y = wy[lip_idx].min(surf_h[lip_idx] - 0.15).max(sea_level);
        let plunge_y = wy[plunge_idx].min(surf_h[plunge_idx] - 0.15).max(sea_level);
        let drop = lip_y - plunge_y;
        if drop >= 4.2 {
            wy[lip_idx] = lip_y;
            let cliff_step_span = if drop >= 42.0 {
                ((drop - 10.0) * 0.36).clamp(0.0, 16.0)
            } else {
                0.0
            };
            for k in (lip_idx + 1)..=plunge_idx {
                let target_k = if k < plunge_idx && cliff_step_span >= 4.0 {
                    let ds = (arc[k] - arc[lip_idx]).max(0.0);
                    let frac = smoothstep_f64(0.0, cliff_step_span, ds);
                    lip_y * (1.0 - frac) + plunge_y * frac
                } else {
                    plunge_y
                };
                wy[k] = target_k.min(surf_h[k] - 0.15).max(sea_level);
            }
        }
    }

    // -------------------------------------------------------------------------
    // Stage 4: Irregular natural step-pools on steep reaches (0.07 <= S < 0.25)
    //          away from major knickpoint drops.
    // -------------------------------------------------------------------------
    let mut near_knick = vec![false; m];
    for &(lip_idx, plunge_idx, _) in &raw_knicks {
        if wy[lip_idx] - wy[plunge_idx] >= 4.2 {
            let s_lo = arc[lip_idx] - 10.0;
            let s_hi = arc[plunge_idx] + 12.0;
            for k in 0..m {
                if arc[k] >= s_lo && arc[k] <= s_hi {
                    near_knick[k] = true;
                }
            }
        }
    }

    let wy_pre_step = wy.clone();
    for k in 1..(m - 1) {
        if near_knick[k]
            || matches!(
                reach[k],
                ReachKind::Lake | ReachKind::Braided | ReachKind::CoastalMouth | ReachKind::Waterfall
            )
            || wy_pre_step[k] <= sea_level + 3.0
        {
            continue;
        }
        let sl = macro_slope[k].abs();
        if !(f64::from(STEP_POOL_SLOPE_MIN)..f64::from(STEP_POOL_SLOPE_MAX)).contains(&sl) {
            continue;
        }
        let env_lo = smoothstep_f64(0.07, 0.095, sl);
        let env_hi = 1.0 - smoothstep_f64(0.215, 0.25, sl);
        let env = env_lo * env_hi;
        if env <= 1e-4 {
            continue;
        }
        let h = hardness[k].clamp(0.0, 1.0);
        let frac = eval_step_pool_phase(pts_x[k], pts_z[k], wy_pre_step[k], h, seed);
        // Gentle non-positive undulation <= 0.0: keeps the water surface smoothly descending
        // so `river_water` renders continuous vanilla flowing rapids (`level = 1..7`) instead
        // of harsh 2-block staircase shelves, while `eval_step_pool_rapids_with_hardness`
        // scours natural boulder-sill pools underneath on the riverbed.
        let step_amp = (0.14 + 0.10 * h) * env;
        let delta_wy = if frac >= 0.16 && frac <= 0.92 {
            let pool_u = (frac - 0.16) / 0.76; // 1.0 at upstream head of pool, 0.0 at sill lip
            -step_amp * pool_u
        } else if frac > 0.92 {
            // Steep cascade immediately below the upstream boulder sill lip
            let sill_u = (1.0 - frac) / 0.08; // 0 at lip -> 1 at pool head
            -step_amp * smoothstep_f64(0.0, 1.0, sill_u)
        } else {
            // Boulder sill crest (frac in 0.0..0.16): holds pool back right at baseline
            0.0
        };
        wy[k] = (wy_pre_step[k] + delta_wy)
            .min(surf_h[k] - 0.15)
            .max(sea_level);
    }

    // Strict downstream monotonicity (zero uphill water steps).
    for k in 1..m {
        if wy[k] > wy[k - 1] {
            wy[k] = wy[k - 1];
        }
    }

    // Collect verified knickpoints meeting Δz >= 5.0 m for automatic waterfall attachment.
    let mut knickpoints = Vec::new();
    for &(lip_idx, plunge_idx, h_up) in &raw_knicks {
        let lip_y = wy[lip_idx];
        let plunge_y = wy[plunge_idx];
        let drop_m = lip_y - plunge_y;
        if drop_m >= MIN_WATERFALL_DROP_M {
            knickpoints.push(KnickpointBreak {
                lip_idx,
                plunge_idx,
                lip_y,
                plunge_y,
                drop_m,
                hardness_up: h_up,
            });
        }
    }

    (wy, knickpoints)
}

/// Derived geometric parameters for a [`WaterfallSpec`] in local stream-aligned `(s, n)` frame.
struct WaterfallGeom {
    ux: f64,
    uz: f64,
    tx: f64,
    tz: f64,
    drop_h: f32,
    notch_hw: f64,
    s_impact: f64,
    s_pool: f64,
    pool_rx: f64,
    pool_ry: f64,
    s_tail_end: f64,
    pool_depth: f32,
}

impl WaterfallGeom {
    #[inline]
    fn from_spec(spec: &WaterfallSpec) -> Option<Self> {
        let drop_h = spec.lip_y - spec.foot_y;
        if drop_h < 4.0 {
            return None;
        }
        let dlen = spec.dir_x.hypot(spec.dir_z);
        let (ux, uz) = if dlen > 1e-6 {
            (spec.dir_x / dlen, spec.dir_z / dlen)
        } else {
            (1.0, 0.0)
        };
        let (tx, tz) = (-uz, ux);

        // Single concentrated flow-path knickpoint lip notch: never wider than min(channel_hw, 4.0)
        let notch_hw = f64::from((spec.width * 0.5).clamp(1.5, 4.0));

        // Parabolic free-fall trajectory impact distance: v0 = 2.4 m/s, g = 9.8 m/s^2.
        let s_impact = (2.4 * (2.0 * f64::from(drop_h) / 9.8).sqrt()).clamp(1.8, 6.5);

        // Deep boulder/cobble plunge pool: depth ∝ (Q * Δz)^0.35, clamped 2.5–6.5 m.
        // Normalized against L1 base river Q (~1.375e5) with floor 0.60 for compact creeks/tests.
        let q_norm = (spec.discharge / 1.375e5).max(0.60);
        let pool_depth = (1.80 * (q_norm * drop_h).powf(0.35)).clamp(2.5, 6.5);

        // Recessed semicircular amphitheater plunge pool: proportional to the stream's half-width
        // `notch_hw` with a bounded drop bonus so mainstem waterfalls carve grand basins while
        // narrow steep mountain creeks stay compact and never collide as giant overlapping
        // cylindrical bathtubs.
        let drop_cap = f64::from(drop_h).min(24.0);
        let pool_ry = (notch_hw * 1.38 + 1.6 + 0.055 * drop_cap)
            .min(notch_hw * 2.15 + 3.0)
            .clamp(3.8, 12.0);
        let pool_rx = (pool_ry * 1.28 + 1.4).clamp(5.2, 16.0);
        let s_pool = s_impact * 0.72 + pool_rx * 0.35;
        let s_tail_end = s_pool + pool_rx * 1.45;

        Some(Self {
            ux,
            uz,
            tx,
            tz,
            drop_h,
            notch_hw,
            s_impact,
            s_pool,
            pool_rx,
            pool_ry,
            s_tail_end,
            pool_depth,
        })
    }

    #[inline]
    fn local_sn(&self, spec: &WaterfallSpec, wx: f64, wz: f64) -> (f64, f64) {
        let dx = wx - spec.lip_x;
        let dz = wz - spec.lip_z;
        let s = dx * self.ux + dz * self.uz;
        let n = dx * self.tx + dz * self.tz;
        (s, n)
    }

    #[inline]
    fn curtain_traj_s(lip_y: f32, wy: f64) -> (f64, f64) {
        let dy_fall = (f64::from(lip_y) - wy).max(0.0);
        let s_traj = 2.4 * (2.0 * dy_fall / 9.8).sqrt();
        let half_thick = 0.75 + 0.025 * dy_fall;
        (s_traj, half_thick)
    }

    /// Curved horseshoe lip brink `s_lip(n)` so the waterfall drop forms an organic concave
    /// rocky notch rather than a rigid straight ledge, kept compact so it never extends down
    /// the cliff face into intermediate stair-stepped water blocks.
    #[inline]
    fn s_lip_curve(&self, spec: &WaterfallSpec, wx: f64, wz: f64, n: f64) -> f64 {
        let n_ratio = (n / self.notch_hw.max(1.0)).clamp(-1.5, 1.5);
        let micro = f64::from(value2(spec.seed, 960, wx / 7.5, wz / 7.5)) * 0.30;
        0.15 + 0.14 * self.notch_hw.min(5.0) * (n_ratio * n_ratio) + micro
    }

    /// Organic plunge-pool normalized squared radius with deterministic low-frequency angular
    /// harmonics + rock-wall irregularity so amphitheaters are craggy natural basins.
    #[inline]
    fn pool_r2_organic(&self, spec: &WaterfallSpec, s: f64, n: f64) -> f64 {
        let ds = (s - self.s_pool) / self.pool_rx;
        let dn = n / self.pool_ry;
        let r2_raw = ds * ds + dn * dn;
        if r2_raw < 1e-12 {
            return 0.0;
        }
        let theta = dn.atan2(ds);
        let h = crate::hash::mix64(spec.seed ^ spec.id.wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let p1 = ((h & 0xFFFF) as f64 / 65536.0) * TAU;
        let p2 = (((h >> 16) & 0xFFFF) as f64 / 65536.0) * TAU;
        let ang_mod = 1.0 + 0.12 * (2.0 * theta + p1).sin() + 0.08 * (3.0 * theta + p2).sin();
        r2_raw / (ang_mod * ang_mod)
    }

    /// Half-width of the wider cobble tailout smoothly tapering downstream from the plunge pool
    /// back into the outgoing river channel.
    #[inline]
    fn tailout_hw(&self, s: f64) -> f64 {
        let t = ((s - self.s_pool) / (self.s_tail_end - self.s_pool).max(1.0)).clamp(0.0, 1.0);
        let sm = t * t * (3.0 - 2.0 * t);
        let w_start = (self.pool_ry * 0.55).min(3.2).max(self.notch_hw.min(3.2));
        let w_end = self.notch_hw.min(3.0);
        w_start * (1.0 - sm) + w_end * sm
    }

    /// Upstream edge of the wide plunge basin: `(pool_s_min, eff_pool_s_min)`. Strictly > 2.0 so
    /// flanking caprock (`s <= 2, |n| > notch_hw`) stays solid, and the narrow impact throat
    /// (`|n| <= notch_hw`) stays distinct from the wider pool; beside the throat the basin edge
    /// steps back behind a buttressed cliff run.
    #[inline]
    fn basin_s_min(&self, spec: &WaterfallSpec, wx: f64, wz: f64, n: f64) -> (f64, f64) {
        let pool_s_min = 11.0_f64.min(self.s_pool + self.pool_rx * 0.20).max(2.05);
        let dn_side = (n.abs() - self.notch_hw).max(0.0);
        let side_t = smoothstep_f64(0.0, 2.8, dn_side);
        let buttress_macro = f64::from(value2(spec.seed, 966, wx / 11.0, wz / 11.0)) * 3.0;
        let buttress_micro = f64::from(value2(spec.seed, 967, wx / 4.5, wz / 4.5)) * 1.2;
        let buttress_off = buttress_macro + buttress_micro;
        let cliff_run = (0.18 * f64::from(self.drop_h)).clamp(3.0, 9.0);
        let s_pool_wall = (pool_s_min
            + (cliff_run + 0.18 * dn_side.min(12.0) + buttress_off).max(2.0))
        .min(self.s_pool + self.pool_rx * 0.18);
        (pool_s_min, pool_s_min + side_t * (s_pool_wall - pool_s_min).max(0.0))
    }

    #[inline]
    fn in_throat(&self, s: f64, n: f64, s_lip: f64) -> bool {
        s > s_lip && s <= self.s_pool && n.abs() <= self.notch_hw
    }

    #[inline]
    fn in_basin(&self, s: f64, n: f64, s_lip: f64, pool_r2: f64, eff_pool_s_min: f64) -> bool {
        pool_r2 <= 1.0 && (s > eff_pool_s_min || (s > s_lip && n.abs() <= self.notch_hw))
    }

    #[inline]
    fn in_tailout(&self, s: f64, n: f64) -> bool {
        s > self.s_pool && s <= self.s_tail_end && n.abs() <= self.tailout_hw(s)
    }

    /// Classifies a column for [`settle_plunge_pool`]: `Some(true)` inside the standing body
    /// (impact throat, plunge basin, tailout), `None` on the lip chute (the inflowing brink,
    /// neither body nor shore), `Some(false)` outside.
    fn pool_body_at(&self, spec: &WaterfallSpec, wx: f64, wz: f64) -> Option<bool> {
        let (s, n) = self.local_sn(spec, wx, wz);
        let s_lip = self.s_lip_curve(spec, wx, wz, n);
        if s >= -5.5 && s <= s_lip && n.abs() <= self.notch_hw {
            return None;
        }
        if self.in_throat(s, n, s_lip) || self.in_tailout(s, n) {
            return Some(true);
        }
        let pool_r2 = self.pool_r2_organic(spec, s, n);
        if pool_r2 > 1.0 {
            return Some(false);
        }
        let (_, eff_pool_s_min) = self.basin_s_min(spec, wx, wz, n);
        Some(self.in_basin(s, n, s_lip, pool_r2, eff_pool_s_min))
    }
}

/// Freeboard (m) between a settled plunge pool level and the lowest dry ground on its shore.
/// The same 0.5 m the old per-column `min(f18 - 0.5)` clamp used, now applied once per pool.
pub const POOL_SHORE_FREEBOARD_M: f64 = 0.5;

/// Rule 5 for a plunge pool: one level for the impact throat, basin and tailout.
///
/// Walks the body's footprint on the 1 m block lattice. Every dry column 4-adjacent to the body
/// is shore, except at the tailout's downstream end, where the river carries the outflow on.
/// `ground(x, z)` is the model surface; `water(x, z)` is the level of any *other* water there
/// (another river or pool), which counts as floor at its own level (rule 2).
/// Returns `(level, s_tail_end)` with `level = min(foot_y, lowest shore - POOL_SHORE_FREEBOARD_M)`.
/// Nothing reads ground beyond the shore: the block-grid fill (`block_fill`) owns the pool's
/// footprint and integer level on the written blocks. `s_tail_end` is the body's
/// downstream end along the fall axis, so the caller can pin the river chain to the level.
/// `None` if the spec has no pool geometry.
#[must_use]
pub fn settle_plunge_pool<G, W>(spec: &WaterfallSpec, ground: G, water: W) -> Option<(f32, f64)>
where
    G: Fn(f64, f64) -> f64,
    W: Fn(f64, f64) -> Option<f64>,
{
    let g = WaterfallGeom::from_spec(spec)?;
    // Bounding box of the body in (s, n), padded by one column.
    let n_max = g.pool_ry * 1.25 + g.notch_hw + 2.0;
    let corners = [(-6.0, -n_max), (-6.0, n_max), (g.s_tail_end + 2.0, -n_max), (g.s_tail_end + 2.0, n_max)];
    let (mut x0, mut x1, mut z0, mut z1) = (f64::MAX, f64::MIN, f64::MAX, f64::MIN);
    for (s, n) in corners {
        let x = spec.lip_x + s * g.ux + n * g.tx;
        let z = spec.lip_z + s * g.uz + n * g.tz;
        x0 = x0.min(x);
        x1 = x1.max(x);
        z0 = z0.min(z);
        z1 = z1.max(z);
    }
    let (ix0, iz0) = (x0.floor() as i64 - 1, z0.floor() as i64 - 1);
    let w = (x1.ceil() as i64 + 1 - ix0 + 1) as usize;
    let h = (z1.ceil() as i64 + 1 - iz0 + 1) as usize;
    let col = |i: usize| -> (f64, f64) { ((ix0 + (i % w) as i64) as f64, (iz0 + (i / w) as i64) as f64) };
    let body: Vec<Option<bool>> = (0..w * h)
        .map(|i| {
            let (x, z) = col(i);
            g.pool_body_at(spec, x, z)
        })
        .collect();

    let mut shore_min = f64::INFINITY;
    for i in 0..w * h {
        if body[i] != Some(true) {
            continue;
        }
        let (x, z) = col(i);
        for (dx, dz) in [(1.0f64, 0.0f64), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0)] {
            let (sx, sz) = (x + dx, z + dz);
            let nb = {
                let (c, r) = ((sx as i64 - ix0) as usize, (sz as i64 - iz0) as usize);
                if c < w && r < h { body[r * w + c] } else { g.pool_body_at(spec, sx, sz) }
            };
            if nb != Some(false) {
                continue;
            }
            let (s_nb, _) = g.local_sn(spec, sx, sz);
            if s_nb > g.s_tail_end - 1.0 {
                continue; // outflow end of the tailout: the river carries on
            }
            let gy = ground(sx, sz);
            shore_min = shore_min.min(water(sx, sz).map_or(gy, |wl| wl.min(gy)));
        }
    }
    let level = f64::from(spec.foot_y).min(shore_min - POOL_SHORE_FREEBOARD_M);
    Some((level as f32, g.s_tail_end))
}

/// `true` if `(wx, wz)` lies in the waterfall's standing pool body (impact throat, basin, tailout).
#[must_use]
pub fn in_pool_body(spec: &WaterfallSpec, wx: f64, wz: f64) -> bool {
    WaterfallGeom::from_spec(spec).is_some_and(|g| g.pool_body_at(spec, wx, wz) == Some(true))
}

/// Local downstream coordinate `s` of `(wx, wz)` along a waterfall's fall axis (0 at the lip).
#[must_use]
pub fn fall_axis_s(spec: &WaterfallSpec, wx: f64, wz: f64) -> f64 {
    let dlen = spec.dir_x.hypot(spec.dir_z);
    let (ux, uz) = if dlen > 1e-6 { (spec.dir_x / dlen, spec.dir_z / dlen) } else { (1.0, 0.0) };
    (wx - spec.lip_x) * ux + (wz - spec.lip_z) * uz
}

/// Evaluate the 2D column heightfield modification of an emergent knickpoint waterfall
/// `(bed_y, water_y, active)`.
///
/// - **No rectangular lip box stamp:** gently seats the curved horseshoe brink over `s ∈ [-4, s_lip]`
///   matching the approaching river's width `2 * hw`, leaving flanking rock untouched (`s <= 2.0,
///   |n| > notch_hw`) so caprock and amphitheater side-walls stay 100% solid.
/// - **Crisp vertical drop into plunge pool:** immediately past `s_lip`, water elevation drops
///   directly to `plunge_y` (allowing vanilla `river_water` to render a true free-falling vertical
///   water curtain instead of a stone ramp).
/// - **Deep boulder/cobble plunge pool + wider cobble tailout:** scours `depth ∝ (Q * Δz)^0.35`
///   (`2.5–6.5 m`) with boulder micro-relief, transitioning downstream into a wider cobble tailout.
/// - **Recessed semicircular rocky amphitheater:** carves craggy semicircular cliff walls around
///   the plunge pool (`1.0 < pool_r2 <= 2.25`, `s > 2.2`) so waterfalls sit inside dramatic
///   natural rock alcoves rather than spilling off flat hillside walls.
#[must_use]
pub fn eval_waterfall_column(
    spec: &WaterfallSpec,
    wx: f64,
    wz: f64,
    f18_h: f32,
) -> (f32, f32, bool) {
    let (bed_y, water_y, active, _) = eval_waterfall_column_with_lip(spec, wx, wz, f18_h);
    (bed_y, water_y, active)
}

/// Evaluates a flow-path knickpoint waterfall column, returning `(bed_y, water_y, active, is_lip)`.
/// `is_lip` is `true` ONLY on the concentrated lip columns right at `s_lip` (`|n| <= notch_hw`)
/// where multi-block vertical falling sheets (`hh - t >= 2`) are physically valid.
#[must_use]
pub fn eval_waterfall_column_with_lip(
    spec: &WaterfallSpec,
    wx: f64,
    wz: f64,
    f18_h: f32,
) -> (f32, f32, bool, bool) {
    let Some(g) = WaterfallGeom::from_spec(spec) else {
        return (f18_h, f18_h, false, false);
    };

    let (s, n) = g.local_sn(spec, wx, wz);
    // Stay strictly inside `tier1_fine_route`'s Waterfall BVH AABB radius (`(width*2 + 52).max(56)`)
    // so wider amphitheater/tailout flares maintain exact 0.000000 m chunk & super-tile seams.
    let bvh_r = (f64::from(spec.width) * 2.0 + 51.0).max(55.0);
    if s < -6.0 || s > bvh_r || n.abs() > bvh_r {
        return (f18_h, f18_h, false, false);
    }
    let bvh_fade = (1.0 - smoothstep_f64(bvh_r - 5.0, bvh_r, s.hypot(n))) as f32;
    if bvh_fade <= 1e-4 {
        return (f18_h, f18_h, false, false);
    }

    let s_lip = g.s_lip_curve(spec, wx, wz, n);

    // 1. Concentrated flow-path lip notch (|n| <= notch_hw <= min(channel_hw, 4.0)).
    //    Upstream of s_lip water is strictly confined within the approaching channel with dry
    //    rock walls outside |n| > notch_hw.
    let in_lip_chute = s >= -5.5 && s <= s_lip && n.abs() <= g.notch_hw;
    if in_lip_chute && f18_h >= spec.lip_y - 0.85 {
        // Brink of the fall: the approaching river at its one lip level (flowing water).
        let approach_w = smoothstep_f64(-5.5, -1.5, s) as f32;
        let edge_t = (n.abs() / g.notch_hw.max(0.5)).clamp(0.0, 1.0) as f32;
        let water_y = spec.lip_y;
        let chan_depth = (1.45 * (1.0 - 0.50 * edge_t * edge_t)).max(0.65);
        let target_bed = f18_h.min(water_y - chan_depth);
        let bed_y = (f18_h * (1.0 - approach_w) + target_bed * approach_w).min(f18_h);
        let active = bed_y < water_y - 0.05 && approach_w > 0.25;
        let is_lip = active && s >= s_lip - 1.5;
        return (bed_y, water_y, active, is_lip);
    }

    let pool_r2 = g.pool_r2_organic(spec, s, n);
    let (pool_s_min, eff_pool_s_min) = g.basin_s_min(spec, wx, wz, n);

    // 2. Concentrated impact throat (strictly |n| <= notch_hw, never flaring to pool_ry) +
    //    deep boulder/cobble plunge pool downstream of s_lip.
    let in_recessed_curtain = in_lip_chute && f18_h < spec.lip_y - 0.85;
    let in_impact_throat = in_recessed_curtain || g.in_throat(s, n, s_lip);
    let in_plunge_basin = g.in_basin(s, n, s_lip, pool_r2, eff_pool_s_min);
    if in_impact_throat || in_plunge_basin {
        let radial = if pool_r2 <= 1.0 {
            (1.0 - pool_r2).max(0.0).powf(0.75) as f32
        } else {
            let nt = (n.abs() / g.notch_hw.max(0.5)).clamp(0.0, 1.0) as f32;
            (0.78 * (1.0 - 0.40 * nt * nt)).max(0.45)
        };
        let boulder_n = value2(spec.seed, 962, wx / 5.5, wz / 5.5) * 0.45;
        let is_outlet = s > g.s_pool && n.abs() <= g.tailout_hw(s);
        let min_scour = if is_outlet { 0.85 } else { 0.55 };
        let scour = (g.pool_depth * radial + boulder_n).clamp(min_scour, g.pool_depth + 0.35);
        let water_y = spec.plunge_y;
        let bed_y = f18_h.min(water_y - scour);
        let active = bed_y < water_y - 0.05;
        let is_lip = active && n.abs() <= g.notch_hw && (in_recessed_curtain || s <= s_lip + 1.5);
        return (bed_y, water_y, active, is_lip);
    }

    // Track lowest dry amphitheater/tailout bed height so tailout banks and amphitheater walls
    // compose smoothly via `min()` with zero knife-edge septa where they meet.
    let mut best_dry_bed = f18_h;

    // 3. Wider natural cobble tailout downstream of the plunge pool.
    if s > g.s_pool && s <= g.s_tail_end {
        let thw = g.tailout_hw(s);
        let tail_t = ((s - g.s_pool) / (g.s_tail_end - g.s_pool).max(1.0)).clamp(0.0, 1.0) as f32;
        if n.abs() <= thw {
            let nt = (n.abs() / thw.max(0.5)).clamp(0.0, 1.0) as f32;
            let cobble_bar = value2(spec.seed, 963, wx / 7.0, wz / 7.0) * 0.25;
            let base_d = (1.45 * (1.0 - 0.45 * tail_t)) * (1.0 - 0.65 * nt * nt);
            let scour = (base_d + cobble_bar).clamp(0.40, 2.0);
            let water_y = spec.plunge_y;
            let bed_y = f18_h.min(water_y - scour);
            return (bed_y, water_y, bed_y < water_y - 0.05, false);
        }
        // Smooth relief-aware stepped talus/terrace bank flanking the tailout (flares gently
        // with height so tall valley walls never form sheer quarry cuts along the tailout).
        let tail_relief = (f18_h - spec.plunge_y).max(0.0);
        let bank_span = (8.0 + f64::from(tail_relief) * 1.15).clamp(8.0, 36.0);
        let bank_w = thw + bank_span;
        if n.abs() <= bank_w {
            let bt = ((n.abs() - thw) / bank_span).clamp(0.0, 1.0) as f32;
            let crag = (value2(spec.seed, 961, wx / 12.0, wz / 12.0) * 0.12
                + value2(spec.seed, 964, wx / 5.0, wz / 5.0) * 0.05)
                * bt
                * (1.0 - bt)
                * 3.0;
            let bt_eff = (bt + crag).clamp(0.0, 1.0);
            // Broad low basal talus apron over inner 25% of bank, rising smoothly above.
            let s_bt = if bt_eff <= 0.25 {
                0.14 * (bt_eff / 0.25).powf(1.35)
            } else {
                let u = (bt_eff - 0.25) / 0.75;
                0.14 + 0.86 * (u * u * (3.0 - 2.0 * u))
            };
            let rim_base = spec.plunge_y + 0.45;
            if f18_h > rim_base {
                let fade = (1.0 - tail_t * tail_t * (3.0 - 2.0 * tail_t)) * bvh_fade;
                let raw_target = rim_base * (1.0 - s_bt) + f18_h * s_bt;
                // Broad stepped geological benches (2-5 block wide horizontal treads) along tall
                // tailout walls.
                let step_h = 6.2_f32;
                let strata_warp = value2(spec.seed, 965, wx / 26.0, wz / 26.0) * 2.4;
                let phase = (raw_target + strata_warp) / step_h;
                let frac = phase - phase.floor();
                let stair_delta = -(step_h * (0.82 / std::f32::consts::TAU))
                    * det_sin(frac * std::f32::consts::TAU);
                let bench_env = smoothstep_f64(0.15, 0.34, f64::from(bt)) as f32
                    * (1.0 - smoothstep_f64(0.84, 0.98, f64::from(bt)) as f32);
                let target = (raw_target + stair_delta * bench_env).clamp(rim_base, f18_h);
                let blended = f18_h * (1.0 - fade) + target * fade;
                best_dry_bed = best_dry_bed.min(blended.max(rim_base));
            }
        }
    }

    // 4. Grand recessed semicircular terraced amphitheater walls + buttressed flanking cliff face
    //    (`s > 2.05`, `r_now <= rim_r_outer`): unifies the terraced rock ledges right beside the
    //    curtain (`pool_r2 <= 1.0 && s <= eff_pool_s_min`) with the outer semicircular alcove
    //    (`1.0 < r_now <= rim_r_outer`) into ONE seamless continuous craggy basalt/limestone cliff
    //    with protruding/recessed rock buttresses and genuine wide horizontal terraced benches
    //    every ~5.4 m vertically (catching moss/grass/soil treads across both lower and upper
    //    halves of tall amphitheaters), while keeping `s <= 2.0, |n| > notch_hw` untouched caprock.
    let target_flare_m = (1.05 * f64::from(g.drop_h)).clamp(8.0, 56.0);
    let max_lateral_r = ((bvh_r - 3.0) / g.pool_ry.max(4.0)).clamp(2.25, 6.4);
    let rim_r_outer = (1.0 + target_flare_m / g.pool_ry.max(4.0)).clamp(2.25, max_lateral_r);
    if s > pool_s_min {
        let r_now = pool_r2.sqrt();
        if r_now <= rim_r_outer {
            let d_wall_r = if r_now > 1.0 {
                ((r_now - 1.0) / (rim_r_outer - 1.0)).clamp(0.0, 1.0)
            } else {
                0.0
            };
            // Only apply the steep flanking buttress `d_wall_s` right beside the plunge basin
            // (`r_now <= 1.55`); further out along the semicircular amphitheater (`r_now > 1.55`),
            // let the wide `d_wall_r` flare step back gently in deep 3–5 block horizontal ledges
            // across the entire upper half of tall cliffs instead of slamming up in 8 blocks.
            let near_basin_w = 1.0 - smoothstep_f64(1.05, 1.85, r_now);
            let d_wall_s_raw = if s < eff_pool_s_min {
                ((eff_pool_s_min - s) / (eff_pool_s_min - pool_s_min).max(0.5)).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let d_wall_s = d_wall_s_raw * near_basin_w;
            let wall_t = d_wall_s.hypot(d_wall_r).min(1.0) as f32;
            // Multi-scale craggy buttress & talus modulation (strictly 0 at wall_t = 0 and 1)
            let crag = value2(spec.seed, 961, wx / 12.0, wz / 12.0) * 0.18
                + value2(spec.seed, 964, wx / 5.0, wz / 5.0) * 0.08;
            let rim_eff = (wall_t + crag * wall_t * (1.0 - wall_t) * 2.8).clamp(0.0, 1.0);
            // Wide gentle terraced semicircular amphitheater profile (`0.10 + 0.90 * u^1.12`)
            // that carves deeper than `RiverSegment`'s smooth un-terraced `s_gully` while keeping
            // the upper half (`y = 96..127`) gentle enough for 3–5 block flat mossy/grassy ledges.
            let s_rim = if rim_eff <= 0.18 {
                let u = rim_eff / 0.18;
                0.08 * (u * u * (2.0 - u) * 0.5 + u * u * 0.5)
            } else {
                let u = (rim_eff - 0.18) / 0.82;
                0.08 + 0.92 * u.powf(1.12)
            };
            let rim_base = spec.plunge_y + 0.45;
            if f18_h > rim_base {
                let relief = (f18_h - spec.plunge_y).max(0.0);
                let x_rel = relief / 170.0;
                let ridge_damp = 1.0 / (1.0 + x_rel * x_rel);
                // Smooth caprock entry from `s = 2.05` across `~10 m` on outer amphitheater walls
                // so the upper cliff rim steps back organically in terraced benches; right beside
                // the basin (`near_basin_w > 0`), `d_wall_s` already approaches `1.0` at `s = 2.05`.
                let s_enter_outer = smoothstep_f64(pool_s_min, 14.0, s) as f32;
                let s_enter = (s_enter_outer * (1.0 - near_basin_w as f32) + near_basin_w as f32)
                    .clamp(0.0, 1.0);
                let carve_w = s_enter * bvh_fade * (1.0 - (1.0 - ridge_damp) * wall_t);

                let raw_target = rim_base * (1.0 - s_rim) + f18_h * s_rim;
                // True flat-tread monotonic geological staircase (`step_h = 6.0 m`): spends 64%
                // of each vertical period on a genuine horizontal/gently-sloping bench tread
                // (2–5 blocks wide, `!steep`, strictly carved <= `raw_target` so `t.min(wf_bed)`
                // preserves every mossy/grassy bench!) followed by a craggy steep rock riser,
                // warped organically by 2-octave strata noise so ledges curve naturally.
                let step_h = 6.0_f32;
                let strata_warp = value2(spec.seed, 965, wx / 24.0, wz / 24.0) * 2.6
                    + value2(spec.seed, 968, wx / 9.0, wz / 9.0) * 1.0;
                let phase = (raw_target + strata_warp) / step_h;
                let k_step = phase.floor();
                let frac = phase - k_step;
                let tread_frac = 0.64_f32;
                let shaped_frac = if frac < tread_frac {
                    0.04 * (frac / tread_frac)
                } else {
                    let r = ((frac - tread_frac) / (1.0 - tread_frac)).clamp(0.0, 1.0);
                    let r_sm = r * r * (3.0 - 2.0 * r);
                    0.04 + 0.96 * r_sm
                };
                let terraced_y = (k_step + shaped_frac) * step_h - strata_warp;
                let bench_env = smoothstep_f64(0.04, 0.14, f64::from(wall_t)) as f32
                    * (1.0 - smoothstep_f64(0.92, 0.99, f64::from(wall_t)) as f32);
                let target = (raw_target * (1.0 - bench_env) + terraced_y * bench_env)
                    .clamp(rim_base, f18_h);

                let blended = f18_h * (1.0 - carve_w) + target * carve_w;
                // Also apply subtle flat-tread terracing directly to `blended` along the
                // `s_enter_outer` caprock transition so the upper flanking cliff rim (`s=2..14`)
                // steps down in organic `6.0 m` mossy ledges instead of a smooth planar ramp.
                let rim_terrace_w = (carve_w * (1.0 - carve_w) * 4.0).clamp(0.0, 1.0)
                    * smoothstep_f64(10.0, 26.0, f64::from(relief)) as f32;
                let final_y = if rim_terrace_w > 0.05 {
                    let p2 = (blended + strata_warp) / step_h;
                    let k2 = p2.floor();
                    let f2 = p2 - k2;
                    let sf2 = if f2 < tread_frac {
                        0.04 * (f2 / tread_frac)
                    } else {
                        let r = ((f2 - tread_frac) / (1.0 - tread_frac)).clamp(0.0, 1.0);
                        let r_sm = r * r * (3.0 - 2.0 * r);
                        0.04 + 0.96 * r_sm
                    };
                    let ty2 = ((k2 + sf2) * step_h - strata_warp).clamp(rim_base, f18_h);
                    (blended * (1.0 - rim_terrace_w) + ty2 * rim_terrace_w).min(blended)
                } else {
                    blended
                };
                best_dry_bed = best_dry_bed.min(final_y.max(rim_base));
            }
        }
    }

    // Amphitheater caprock side-walls and exterior upland remain untouched solid rock.
    (best_dry_bed.min(f18_h), f18_h, false, false)
}

/// Returns `true` if `(wx, wz)` lies on the flanking caprock beside a waterfall lip, past the
/// brink (`s_lip < s <= s_lip + 5.0` and `notch_hw < |n| <= pool_ry * 1.65 + 8.0`), where upper
/// river water must be suppressed so it funnels strictly through the concentrated lip notch
/// instead of spreading laterally alongside the plunge pool.
///
/// Upstream of the brink nothing is suppressed: there the river's own channel decides which
/// columns are wet. The fall's straight `(s, n)` axis is not the channel's (it bends into the
/// lip, and other chains pass beside it), so cutting `|n| > notch_hw` upstream dried the
/// channel just before the drop and left a dam of uncarved ground (p5-fix, spots 5 and 6).
#[must_use]
pub fn is_waterfall_flanking_caprock(spec: &WaterfallSpec, wx: f64, wz: f64) -> bool {
    let Some(g) = WaterfallGeom::from_spec(spec) else {
        return false;
    };
    let (s, n) = g.local_sn(spec, wx, wz);
    let s_lip = g.s_lip_curve(spec, wx, wz, n);
    let n_abs = n.abs();
    s > s_lip && s <= s_lip + 5.0 && n_abs > g.notch_hw + 0.5 && n_abs <= g.pool_ry * 1.65 + 8.0
}

/// Returns `true` if world column `(wx, wz)` falls inside the tree-suppression zone of `spec`:
/// within `<= 8` blocks of the waterfall lip, inside the recessed rocky amphitheater, or on the
/// plunge-pool / tailout rim so trees never grow on the brink and water never spills from beneath
/// a tree trunk.
#[must_use]
pub fn is_in_waterfall_tree_clearance(spec: &WaterfallSpec, wx: f64, wz: f64) -> bool {
    let Some(g) = WaterfallGeom::from_spec(spec) else {
        return false;
    };
    let (s, n) = g.local_sn(spec, wx, wz);
    let max_s = g.s_tail_end.max(g.s_pool + g.pool_rx * 1.55) + 4.0;
    let max_n = (g.pool_ry * 1.55).max(g.notch_hw + WATERFALL_LIP_TREE_CLEARANCE_M) + 2.0;
    if s < -(WATERFALL_LIP_TREE_CLEARANCE_M + 1.0) || s > max_s || n.abs() > max_n {
        return false;
    }

    // 1. Waterfall lip clearance: <= 8 blocks around the entire lip & flanking brink ledges.
    if s >= -WATERFALL_LIP_TREE_CLEARANCE_M
        && s <= g.s_impact + 4.0
        && n.abs() <= g.notch_hw + WATERFALL_LIP_TREE_CLEARANCE_M
    {
        return true;
    }

    // 2. Recessed semicircular amphitheater & plunge-pool rim.
    let pool_r2 = g.pool_r2_organic(spec, s, n);
    if pool_r2 <= 1.75 && s >= -1.0 {
        return true;
    }

    // 3. Downstream cobble tailout rim.
    if s > g.s_pool && s <= g.s_tail_end && n.abs() <= g.tailout_hw(s) + 3.5 {
        return true;
    }

    false
}

/// Evaluate a 3D voxel `(wx, wy, wz)` against a [`WaterfallSpec`].
///
/// Guarantees:
/// - At every carved overhang cave column (`is_cave_air == true`), `caprock_thickness >= 2.80`
///   blocks (`>= 2.0` hard invariant) of solid caprock remains above the cave ceiling.
/// - Every carved cave column has walkable headroom `>= 2.60` blocks (`>= 2.5` hard invariant)
///   above a dry ledge at `plunge_y + 0.5`.
/// - `is_cave_air`, `is_water_curtain`, and `is_plunge_water` are mutually exclusive.
#[must_use]
pub fn eval_waterfall_voxel(
    spec: &WaterfallSpec,
    wx: f64,
    wy: f64,
    wz: f64,
    f18_h: f32,
) -> WaterfallVoxelSample {
    let Some(g) = WaterfallGeom::from_spec(spec) else {
        return WaterfallVoxelSample::default();
    };

    let (s, n) = g.local_sn(spec, wx, wz);
    let max_s = g.s_pool + g.pool_rx * 1.35 + 2.0;
    let max_n = (g.pool_ry * 1.35).max(g.notch_hw * 1.35) + 2.0;
    if s < -12.0 || s > max_s || n.abs() > max_n {
        return WaterfallVoxelSample::default();
    }

    // 1. Parabolic free-fall water curtain (flanked by recessed solid rock side-walls).
    let (s_traj, curtain_half) = WaterfallGeom::curtain_traj_s(spec.lip_y, wy);
    let in_curtain_y = wy <= f64::from(spec.lip_y) && wy >= f64::from(spec.plunge_y) - 0.5;
    let is_water_curtain = in_curtain_y
        && n.abs() <= g.notch_hw * 0.92
        && (s - s_traj).abs() <= curtain_half
        && s >= -0.25;

    if is_water_curtain {
        return WaterfallVoxelSample {
            is_cave_air: false,
            is_water_curtain: true,
            is_plunge_water: false,
            caprock_thickness: 0.0,
        };
    }

    // 2. Walkable 3D overhang cave SDF behind the falling curtain (for drop_h >= 6.0).
    if g.drop_h >= 6.0 {
        let cave_s_center = -2.2_f64;
        let cave_rs = (3.6 + 0.10 * f64::from(g.drop_h)).clamp(4.0, 6.8);
        let cave_rn = (g.notch_hw * 1.05).clamp(2.8, 14.0);
        let cave_r2 = ((s - cave_s_center) / cave_rs).powi(2) + (n / cave_rn).powi(2);

        // Strictly behind the falling water curtain so cave air never breaches the curtain.
        let behind_curtain = s < s_traj - curtain_half - 0.4;
        if cave_r2 < 1.0 && behind_curtain {
            // Top of solid rock above this column (accounts for recessed lip channel bed).
            let surface_rock_top = if s <= 0.5 && n.abs() <= g.notch_hw {
                f18_h.min(spec.lip_y - 1.2)
            } else {
                f18_h
            };

            let cave_floor_y = spec.plunge_y + 0.5;
            let arch = (1.0 - cave_r2).max(0.0).sqrt() as f32;
            let raw_ceil = cave_floor_y
                + MIN_CAVE_HEADROOM_BLOCKS
                + (g.drop_h - 6.0).max(0.0) * 0.42 * arch;
            let max_safe_ceil = surface_rock_top - MIN_CAPROCK_ROOF_BLOCKS;
            let cave_ceil_y = raw_ceil.min(max_safe_ceil);

            // Hard guard: carve cave ONLY where both headroom >= 2.6 and caprock >= 2.8 hold!
            if cave_ceil_y >= cave_floor_y + MIN_CAVE_HEADROOM_BLOCKS {
                let caprock = (surface_rock_top - cave_ceil_y).max(0.0);
                if caprock >= MIN_CAPROCK_ROOF_BLOCKS
                    && wy >= f64::from(cave_floor_y)
                    && wy <= f64::from(cave_ceil_y)
                {
                    return WaterfallVoxelSample {
                        is_cave_air: true,
                        is_water_curtain: false,
                        is_plunge_water: false,
                        caprock_thickness: caprock,
                    };
                }
            }
        }
    }

    // 3. Organic rocky plunge pool water volume (strictly downstream of recessed cliff side-walls).
    let pool_r2 = g.pool_r2_organic(spec, s, n);
    if pool_r2 <= 1.0 && (s > 2.2 || n.abs() <= g.notch_hw) {
        let scour = g.pool_depth * (1.0 - pool_r2).max(0.0).powf(0.75) as f32;
        let bed_y = f18_h.min(spec.plunge_y - scour.max(0.8));
        if wy <= f64::from(spec.plunge_y) && wy >= f64::from(bed_y) {
            return WaterfallVoxelSample {
                is_cave_air: false,
                is_water_curtain: false,
                is_plunge_water: true,
                caprock_thickness: 0.0,
            };
        }
    }

    WaterfallVoxelSample::default()
}

/// Evaluate irregular natural step-pool rapids riverbed modulation for steep mountain reaches
/// (`0.07 <= slope < 0.25`) using world-coordinate noise and rock hardness.
///
/// Produces irregular `6–18 m` aerated pools separated by `1–2 m` rocky boulder sills.
/// Returns a non-positive bed offset (`<= 0.0`) so boulder sills sit at baseline riverbed while
/// aerated pools scour `0.0..1.25` blocks deeper, guaranteeing zero bank overflow.
/// Returns `0.0` outside `[0.07, 0.25)`.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn eval_step_pool_rapids_with_hardness(
    wx: f64,
    wz: f64,
    elev_or_dist: f64,
    use_elev_phase: bool,
    width: f32,
    slope: f32,
    hardness: f32,
    seed: u64,
) -> f32 {
    if !(STEP_POOL_SLOPE_MIN..STEP_POOL_SLOPE_MAX).contains(&slope) {
        return 0.0;
    }

    // Smooth envelope tapering to 0 at slope boundaries 0.07 and 0.25.
    let t_lo = ((slope - STEP_POOL_SLOPE_MIN) / 0.025).clamp(0.0, 1.0);
    let t_hi = ((STEP_POOL_SLOPE_MAX - slope) / 0.035).clamp(0.0, 1.0);
    let env = (t_lo * t_lo * (3.0 - 2.0 * t_lo)) * (t_hi * t_hi * (3.0 - 2.0 * t_hi));
    let h = hardness.clamp(0.0, 1.0);

    let frac = if use_elev_phase {
        eval_step_pool_phase(wx, wz, elev_or_dist, f64::from(h), seed)
    } else {
        // Irregular pool wavelength 6–18 m modulated by channel width, world-coord noise & hardness
        let base_lambda = (1.6 * f64::from(width.clamp(2.5, 11.0)) + 2.5 - 2.5 * f64::from(h))
            .clamp(6.0, 18.0);
        let n1 = f64::from(value2(seed, 950, wx / 38.0, wz / 38.0));
        let n2 = f64::from(value2(seed, 953, wx / 17.0, wz / 17.0));
        let u = elev_or_dist / base_lambda;
        let w_p = u + 0.16 * f64::from(det_sin((0.29 * TAU * u + 1.3 * n1) as f32))
            + 0.12 * f64::from(det_sin((0.17 * TAU * u + 1.0 * n2 + 0.8 * f64::from(h)) as f32))
            + 0.18 * n1;
        w_p - w_p.floor()
    };

    // Boulder sill occupies frac in [0.00, 0.16) (~1–2 m): bed stays at baseline 0.0.
    // Aerated scour pool occupies frac in [0.16, 1.00) (~6–18 m), deepest right below the
    // upstream boulder sill (frac ~ 0.82..0.95) and rising smoothly toward the downstream sill.
    if frac < 0.16 {
        0.0
    } else {
        let u_pool = ((frac - 0.16) / 0.84) as f32; // 0.0 at downstream sill -> 1.0 at upstream sill
        // Asymmetric scour profile: peak depth right below upstream sill (u_pool ~ 0.78)
        let shape = (u_pool.powf(0.85) * (1.0 - 0.45 * (u_pool - 0.78).max(0.0) / 0.22)).clamp(0.0, 1.0);
        let max_scour = 0.85 + 0.35 * h;
        -(max_scour * shape * env)
    }
}

/// Backwards-compatible wrapper for [`eval_step_pool_rapids_with_hardness`] using default medium
/// rock hardness (`0.50`) and along-stream distance `dist_along`.
#[must_use]
pub fn eval_step_pool_rapids(
    wx: f64,
    wz: f64,
    dist_along: f64,
    width: f32,
    slope: f32,
    seed: u64,
) -> f32 {
    eval_step_pool_rapids_with_hardness(wx, wz, dist_along, false, width, slope, 0.50, seed)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Synthetic escarpment height profile: flat plateau at `lip_y + 1.0` for `s <= 0`,
    /// steep cliff drop for `0 < s < 4`, flat valley floor at `plunge_y + 0.5` for `s >= 4`.
    fn synthetic_escarpment_h(s: f64, lip_y: f32, plunge_y: f32) -> f32 {
        if s <= 0.0 {
            lip_y + 1.0
        } else if s >= 4.0 {
            plunge_y + 0.5
        } else {
            let t = (s / 4.0) as f32;
            (lip_y + 1.0) * (1.0 - t) + (plunge_y + 0.5) * t
        }
    }

    #[test]
    fn escarpment_drops_verify_caprock_cave_headroom_plunge_and_sidewalls() {
        for drop_m in [8.0_f32, 12.0, 16.0, 22.0, 30.0] {
            let plunge_y = 64.0_f32;
            let lip_y = plunge_y + drop_m;
            let spec = WaterfallSpec {
                id: drop_m as u64,
                lip_x: 0.0,
                lip_z: 0.0,
                dir_x: 1.0,
                dir_z: 0.0,
                lip_y,
                plunge_y,
                foot_y: plunge_y,
                width: 8.0,
                discharge: 400.0,
                seed: 2026,
            };

            let mut cave_columns = 0usize;
            let mut min_caprock = f32::INFINITY;
            let mut min_discrete_caprock = i32::MAX;
            let mut max_cave_headroom = 0.0_f32;
            let mut max_plunge_depth = 0.0_f32;
            let mut curtain_voxels = 0usize;

            for n_i in -16_i32..=16 {
                for s_i in -10_i32..=26 {
                    let wx = f64::from(s_i);
                    let wz = f64::from(n_i);
                    let f18_h = synthetic_escarpment_h(wx, lip_y, plunge_y);

                    let (bed_y, water_y, active) = eval_waterfall_column(&spec, wx, wz, f18_h);
                    // Verify 0 floating water on amphitheater sides (outside chute width |n| > 4.0, s <= 2).
                    if s_i <= 2 && n_i.abs() > 4 {
                        assert!(
                            !active && bed_y == f18_h,
                            "drop={drop_m}: floating water or carving on side-wall at s={s_i}, n={n_i}"
                        );
                    }
                    if active && s_i >= 4 {
                        max_plunge_depth = max_plunge_depth.max(water_y - bed_y);
                    }

                    // Scan full 3D voxel column.
                    let y_lo = (plunge_y - 10.0) as i32;
                    let y_hi = (lip_y + 3.0) as i32;
                    let mut col_cave_min = i32::MAX;
                    let mut col_cave_max = i32::MIN;
                    let mut col_caprock = f32::INFINITY;

                    for yi in y_lo..=y_hi {
                        let v = eval_waterfall_voxel(&spec, wx, f64::from(yi), wz, f18_h);
                        // Mutual exclusion check.
                        let flags = usize::from(v.is_cave_air)
                            + usize::from(v.is_water_curtain)
                            + usize::from(v.is_plunge_water);
                        assert!(flags <= 1, "drop={drop_m}: overlapping voxel flags");

                        if v.is_water_curtain {
                            curtain_voxels += 1;
                            // Side-wall containment: curtain never spills outside |n| <= notch_hw.
                            assert!(
                                n_i.abs() <= 4,
                                "drop={drop_m}: curtain spilled onto side-wall at n={n_i}"
                            );
                        }
                        if v.is_cave_air {
                            col_cave_min = col_cave_min.min(yi);
                            col_cave_max = col_cave_max.max(yi);
                            col_caprock = col_caprock.min(v.caprock_thickness);
                            assert!(
                                v.caprock_thickness >= 2.0,
                                "drop={drop_m}: caprock_thickness {} < 2.0 at ({s_i},{yi},{n_i})",
                                v.caprock_thickness
                            );
                        }
                    }

                    if col_cave_max >= col_cave_min {
                        cave_columns += 1;
                        min_caprock = min_caprock.min(col_caprock);
                        let headroom = (col_cave_max - col_cave_min + 1) as f32;
                        max_cave_headroom = max_cave_headroom.max(headroom);
                        let rock_top_i = (if wx <= 0.5 && wz.abs() <= 4.0 {
                            f18_h.min(lip_y - 1.2)
                        } else {
                            f18_h
                        })
                        .floor() as i32;
                        let discrete_cap = rock_top_i - col_cave_max;
                        min_discrete_caprock = min_discrete_caprock.min(discrete_cap);
                    }
                }
            }

            assert!(
                cave_columns > 10,
                "drop={drop_m}: expected walkable overhang cave, got {cave_columns} columns"
            );
            assert!(
                min_caprock >= 2.5,
                "drop={drop_m}: min_caprock {min_caprock:.2} < 2.5"
            );
            assert!(
                min_discrete_caprock >= 2,
                "drop={drop_m}: min discrete caprock blocks {min_discrete_caprock} < 2"
            );
            assert!(
                max_cave_headroom >= 2.5,
                "drop={drop_m}: max_cave_headroom {max_cave_headroom:.2} < 2.5"
            );
            assert!(
                max_plunge_depth >= 3.0,
                "drop={drop_m}: max_plunge_depth {max_plunge_depth:.2} < 3.0"
            );
            assert!(curtain_voxels > 20, "drop={drop_m}: expected falling water curtain");
        }
    }

    #[test]
    fn plunge_pool_depth_scales_with_discharge_and_drop_and_has_amphitheater_and_tree_clearance() {
        let small = WaterfallSpec {
            id: 1,
            lip_x: 100.0,
            lip_z: 200.0,
            dir_x: 1.0,
            dir_z: 0.0,
            lip_y: 105.0,
            plunge_y: 100.0,
            foot_y: 100.0,
            width: 5.0,
            discharge: 1.0e5,
            seed: 77,
        };
        let large = WaterfallSpec {
            id: 2,
            lip_x: 100.0,
            lip_z: 200.0,
            dir_x: 1.0,
            dir_z: 0.0,
            lip_y: 120.0,
            plunge_y: 100.0,
            foot_y: 100.0,
            width: 12.0,
            discharge: 8.0e5,
            seed: 77,
        };
        let gs = WaterfallGeom::from_spec(&small).unwrap();
        let gl = WaterfallGeom::from_spec(&large).unwrap();
        assert!((2.5..=6.5).contains(&gs.pool_depth));
        assert!((2.5..=6.5).contains(&gl.pool_depth));
        assert!(gl.pool_depth > gs.pool_depth + 1.5);
        assert!(gl.pool_rx > gl.pool_ry, "plunge pool must be elongated downstream");
        assert!(gl.pool_ry > gl.notch_hw, "plunge pool must be wider than falling curtain");

        // No rectangular box stamp far upstream (-8 m)
        let (bed_up, _, act_up) = eval_waterfall_column(&large, 92.0, 200.0, 122.0);
        assert!(!act_up && (bed_up - 122.0).abs() < 1e-4, "must not stamp upstream lip box at s=-8");

        // Tree clearance covers <= 8 blocks around lip, amphitheater, and plunge-pool rim,
        // and turns off far from the waterfall.
        assert!(is_in_waterfall_tree_clearance(&large, 93.0, 200.0)); // 7 blocks upstream of lip
        assert!(is_in_waterfall_tree_clearance(&large, 100.0, 212.0)); // beside lip within notch_hw + 8
        assert!(is_in_waterfall_tree_clearance(&large, 100.0 + gl.s_pool, 200.0 + gl.pool_ry)); // pool rim
        assert!(!is_in_waterfall_tree_clearance(&large, 80.0, 200.0)); // 20 blocks upstream
        assert!(!is_in_waterfall_tree_clearance(&large, 100.0, 260.0)); // far lateral
    }

    #[test]
    fn grade_long_profile_preserves_multi_tier_knickpoints_and_grades_soft_rock() {
        // Synthetic 100 m river polyline (2.5 m spacing -> 41 vertices) with TWO stepped
        // hard-over-soft escarpments separated by a 25 m bench (multi-tier cascade!).
        let m = 41usize;
        let mut pts_x = Vec::with_capacity(m);
        let mut pts_z = Vec::with_capacity(m);
        let mut arc = Vec::with_capacity(m);
        let mut surf_h = Vec::with_capacity(m);
        let mut hardness = Vec::with_capacity(m);
        let mut wy_raw = Vec::with_capacity(m);
        let mut slope = Vec::with_capacity(m);
        let reach = vec![ReachKind::AlpineGorge; m];

        for k in 0..m {
            let s = k as f64 * 2.5;
            pts_x.push(s);
            pts_z.push(50.0);
            arc.push(s);
            let z = if k <= 8 {
                140.0 - 0.1 * k as f64
            } else if k <= 10 {
                // Tier 1 drop: 8.5 m over 5 m
                139.2 - 4.25 * (k - 8) as f64
            } else if k <= 20 {
                // Rocky bench (25 m)
                130.7 - 0.08 * (k - 10) as f64
            } else if k <= 22 {
                // Tier 2 drop: 9.0 m over 5 m
                129.9 - 4.5 * (k - 20) as f64
            } else {
                // Soft rock lower valley
                120.9 - 0.06 * (k - 22) as f64
            };
            surf_h.push(z + 0.5);
            wy_raw.push(z);
            hardness.push(if k <= 9 || (18..=21).contains(&k) { 0.72 } else { 0.25 });
            slope.push(0.04);
        }

        let (graded, knicks) = grade_long_profile(
            &pts_x, &pts_z, &arc, &surf_h, &hardness, &wy_raw, &slope, &reach, 62.0, 2026,
        );
        assert_eq!(
            knicks.len(),
            2,
            "expected 2 distinct knickpoints (multi-tier cascade), got {knicks:?}"
        );
        assert!(knicks[0].drop_m >= 7.0);
        assert!(knicks[1].drop_m >= 7.0);
        // Every vertex strictly grounded <= surf_h - 0.15 and monotonically non-increasing
        for k in 0..m {
            assert!(graded[k] <= surf_h[k] - 0.149);
            if k > 0 {
                assert!(graded[k] <= graded[k - 1] + 1e-9);
            }
        }
    }

    #[test]
    fn step_pool_rapids_band_and_non_overflow() {
        // Outside [0.07, 0.25) must be strictly 0.0.
        assert_eq!(eval_step_pool_rapids(10.0, 20.0, 50.0, 6.0, 0.05, 7), 0.0);
        assert_eq!(eval_step_pool_rapids(10.0, 20.0, 50.0, 6.0, 0.25, 7), 0.0);

        let mut min_off = 0.0_f32;
        let mut max_off = f32::NEG_INFINITY;
        let mut sill_count = 0usize;
        let mut pool_count = 0usize;
        for i in 0..200 {
            let d = f64::from(i);
            let off = eval_step_pool_rapids(d, d * 0.5, d, 6.0, 0.14, 42);
            min_off = min_off.min(off);
            max_off = max_off.max(off);
            if off == 0.0 {
                sill_count += 1;
            } else {
                pool_count += 1;
            }
            // Never raises bed above baseline -> zero bank overflow.
            assert!(off <= 0.0, "step-pool offset {off} must be <= 0.0");
        }
        assert!(min_off < -0.5, "expected rhythmic pool scour, got min={min_off}");
        assert_eq!(max_off, 0.0, "expected boulder sills at 0.0 baseline");
        assert!(sill_count > 10 && pool_count > 100, "expected mix of boulder sills and pools");
    }

    #[test]
    fn recessed_curtain_has_zero_rock_pokethrough_and_grand_amphitheater_planes_septa() {
        let plunge_y = 64.0_f32;
        let lip_y = 104.0_f32; // 40 m drop
        let spec_a = WaterfallSpec {
            id: 101,
            lip_x: 0.0,
            lip_z: 0.0,
            dir_x: 1.0,
            dir_z: 0.0,
            lip_y,
            plunge_y,
            foot_y: plunge_y,
            width: 8.0,
            discharge: 2.0e5,
            seed: 4242,
        };
        let spec_b = WaterfallSpec {
            id: 102,
            lip_x: 0.0,
            lip_z: 22.0, // Parallel waterfall 22 m away laterally
            ..spec_a
        };

        // 1. Recessed curtain column inside chute (s <= s_lip, |n| <= notch_hw) where terrain
        //    dropped halfway down the cliff must carve cleanly to the plunge pool (no pokethrough).
        let (bed_c, water_c, active_c) = eval_waterfall_column(&spec_a, 0.0, 0.0, 84.0);
        assert!(active_c, "recessed curtain column must be active wet");
        assert!(
            (water_c - plunge_y).abs() < 1e-3 && bed_c < plunge_y - 0.4,
            "recessed curtain column must carve to plunge basin, got bed={bed_c}, water={water_c}"
        );

        // 2. Grand amphitheater flare: at s=14, n=26 (outside pool, inside flared rim),
        //    a 40 m cliff must be substantially terraced below the raw 105 m plateau.
        let (bed_rim, _, active_rim) = eval_waterfall_column(&spec_a, 14.0, 26.0, 105.0);
        assert!(!active_rim);
        assert!(
            bed_rim < 90.0,
            "expected grand amphitheater flare at n=26 on 40 m drop, got bed_rim={bed_rim}"
        );

        // 3. Zero seam at BVH boundary (bvh_r = (8*2 + 51) = 67 m).
        let (bed_bvh, _, active_bvh) = eval_waterfall_column(&spec_a, 14.0, 67.0, 105.0);
        assert!(!active_bvh && (bed_bvh - 105.0).abs() < 1e-5);

        // 4. Midpoint septum between two parallel waterfalls (s=14, z=11 -> n=+11 from A, -11 from B)
        //    must be planed down into the plunge pool or low basal talus (< plunge_y + 6 m),
        //    never a tall knife-edge stone pillar!
        let (bed_a, _, _) = eval_waterfall_column(&spec_a, 14.0, 11.0, 105.0);
        let (bed_b, _, _) = eval_waterfall_column(&spec_b, 14.0, 11.0, 105.0);
        let septum_y = bed_a.min(bed_b);
        assert!(
            septum_y <= plunge_y + 6.0,
            "expected septum between adjacent falls to be planed down, got {septum_y}"
        );
    }

    #[test]
    fn narrow_mountain_creek_plunge_pool_is_compact_grounded_and_no_upstream_sinkhole() {
        // Narrow 4.5 m mountain gorge creek dropping 48 m (like rand_gorge).
        let spec = WaterfallSpec {
            id: 777,
            lip_x: 0.0,
            lip_z: 0.0,
            dir_x: 1.0,
            dir_z: 0.0,
            lip_y: 208.0,
            plunge_y: 160.0,
            foot_y: 160.0,
            width: 4.5,
            discharge: 1.375e5,
            seed: 9001,
        };
        let g = WaterfallGeom::from_spec(&spec).unwrap();
        assert!(
            g.pool_ry <= 7.0 && g.pool_rx <= 10.5,
            "narrow 4.5m creek plunge pool must stay compact (got ry={:.2}, rx={:.2})",
            g.pool_ry,
            g.pool_rx
        );
        // Must never punch a deep plunge-pool sinkhole upstream of the lip approach (s = -6).
        let (bed_up, _, act_up) = eval_waterfall_column(&spec, -6.0, 0.0, 210.0);
        assert!(
            !act_up && (bed_up - 210.0).abs() < 1e-4,
            "must not punch sinkhole upstream at s=-6, got bed={bed_up}, active={act_up}"
        );
        // On a steep downhill slope that falls below the foot, rule 5 settles the whole pool to
        // one level held by its shore, instead of dipping column by column.
        let ground = |x: f64, z: f64| 166.0 - 0.9 * x - 0.1 * z.abs();
        let mut settled = spec.clone();
        let (level, _) = settle_plunge_pool(&settled, ground, |_, _| None).unwrap();
        assert!(level < spec.foot_y, "downhill pool must settle below the foot, got {level}");
        settled.plunge_y = level;
        assert_pool_one_level_and_contained(&settled, ground);
    }

    /// Rule 5 invariant for a settled pool: every pool column (throat, basin, tailout) holds the
    /// one level `plunge_y` above its bed, and every dry column 4-adjacent to it (except the
    /// tailout's outflow end and the lip chute) stands at least the freeboard above that level.
    fn assert_pool_one_level_and_contained<G: Fn(f64, f64) -> f64>(spec: &WaterfallSpec, ground: G) {
        let g = WaterfallGeom::from_spec(spec).unwrap();
        let r = (g.s_tail_end + 4.0) as i32;
        let mut pool_cols = 0usize;
        for zi in -r..=r {
            for xi in -r..=r {
                let (x, z) = (f64::from(xi), f64::from(zi));
                if g.pool_body_at(spec, x, z) != Some(true) {
                    continue;
                }
                let (bed, water, active) = eval_waterfall_column(spec, x, z, ground(x, z) as f32);
                if !active || (water - spec.lip_y).abs() < 1e-4 {
                    continue; // recessed curtain / lip columns are the fall, not the pool
                }
                pool_cols += 1;
                assert!(
                    (water - spec.plunge_y).abs() < 1e-4 && bed < water,
                    "pool column ({x},{z}) water={water} bed={bed} != level {}",
                    spec.plunge_y
                );
                for (dx, dz) in [(1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0)] {
                    let (nx, nz) = (x + dx, z + dz);
                    if g.pool_body_at(spec, nx, nz) != Some(false)
                        || g.local_sn(spec, nx, nz).0 > g.s_tail_end - 1.0
                    {
                        continue;
                    }
                    let gy = ground(nx, nz);
                    assert!(
                        gy >= f64::from(spec.plunge_y) + POOL_SHORE_FREEBOARD_M - 1e-3,
                        "pool at level {} leaks over shore ({nx},{nz}) ground {gy}",
                        spec.plunge_y
                    );
                }
            }
        }
        assert!(pool_cols > 20, "expected a real pool footprint, got {pool_cols} columns");
    }

    #[test]
    fn rand_gorge_3640_8424_zero_elevated_aqueduct_towers_and_grounded_water() {
        // 1. Unit invariant: on steep laterally-sloping terrain, `eval_waterfall_column` must
        //    NEVER raise `bed_y > f18_h`, and the settled pool keeps one contained level.
        let spec = WaterfallSpec {
            id: 9991,
            lip_x: 0.0,
            lip_z: 0.0,
            dir_x: 1.0,
            dir_z: 0.0,
            lip_y: 200.0,
            plunge_y: 160.0,
            foot_y: 160.0,
            width: 5.0,
            discharge: 1.4e5,
            seed: 42,
        };
        for s_i in -6_i32..=26 {
            for n_i in -14_i32..=14 {
                // Steep mountain slope dropping both downhill and laterally.
                let f18_h = 201.0 - 0.85 * (s_i as f32) - 0.75 * (n_i.abs() as f32);
                let (bed_y, water_y, active) =
                    eval_waterfall_column(&spec, f64::from(s_i), f64::from(n_i), f18_h);
                let _ = (water_y, active);
                assert!(
                    bed_y <= f18_h + 1e-4,
                    "waterfall raised bed_y={bed_y} above f18_h={f18_h} at ({s_i},{n_i})"
                );
            }
        }
        let slope = |x: f64, z: f64| 201.0 - 0.85 * x - 0.75 * z.abs();
        let mut settled = spec.clone();
        settled.plunge_y = settle_plunge_pool(&settled, slope, |_, _| None).unwrap().0;
        assert_pool_one_level_and_contained(&settled, slope);

        // 2. Real-world probe at `rand_gorge (3640, 8424)` on seed 7314026958261340417:
        //    smooth snowy mountainside must NOT spawn stacked uniform-slope aqueduct towers
        //    and zero columns may raise terrain above `f18_h + 0.5`.
        let tseed = crate::seeds::terrain_seed(7314026958261340417);
        let hydro = crate::KeenisHydro::new(tseed);
        let field = hydro.field();
        let v21 = hydro.hydro_v21();
        let (tx, tz) = v21.super_tile_coords(3640.0, 8424.0);
        let st = v21.super_tile(tx, tz);
        let near_wfs: usize = st
            .waterfalls
            .iter()
            .filter(|wf| (wf.lip_x - 3640.0).hypot(wf.lip_z - 8424.0) <= 100.0)
            .count();
        assert_eq!(
            near_wfs, 0,
            "uniform snowy slope at rand_gorge (3640, 8424) must not spawn stacked waterfall towers, got {near_wfs}"
        );
        // Verify EVERY real waterfall in the super-tile is carve-only and holds one pool level
        // (`water_y == plunge_y` on every active non-lip column) across its entire footprint.
        for wf in &st.waterfalls {
            for dz in (-12_i32..=24).step_by(4) {
                for dx in (-12_i32..=24).step_by(4) {
                    let wx = wf.lip_x + f64::from(dx);
                    let wz = wf.lip_z + f64::from(dz);
                    let f18_h = field.sample_column(wx, wz).height;
                    let (bed_y, water_y, active) = eval_waterfall_column(wf, wx, wz, f18_h);
                    assert!(
                        bed_y <= f18_h + 1e-4,
                        "wf {} raised bed_y={bed_y:.2} > f18_h={f18_h:.2} at ({wx:.0},{wz:.0})",
                        wf.id
                    );
                    if active && (water_y - wf.lip_y).abs() > 1e-4 {
                        assert!(
                            (water_y - wf.plunge_y).abs() < 1e-4,
                            "wf {} pool column water_y={water_y:.2} != pool level {:.2} at ({wx:.0},{wz:.0})",
                            wf.id,
                            wf.plunge_y
                        );
                    }
                }
            }
        }
        // Verify zero isolated stone towers/monoliths protrude >= 12 m above r=8 surroundings
        // around `rand_gorge (3640, 8424)` (previously +20..+45 m stone aqueduct towers).
        for dz in (-48..=48).step_by(4) {
            for dx in (-48..=48).step_by(4) {
                let wx = f64::from(3640 + dx);
                let wz = f64::from(8424 + dz);
                let hc = hydro.sample_column(wx, wz);
                let avg8 = 0.25
                    * (hydro.sample_column(wx - 8.0, wz).base.height
                        + hydro.sample_column(wx + 8.0, wz).base.height
                        + hydro.sample_column(wx, wz - 8.0).base.height
                        + hydro.sample_column(wx, wz + 8.0).base.height);
                assert!(
                    hc.base.height - avg8 < 12.0,
                    "rand_gorge ({},{}) forms an elevated stone tower: {:.1} vs avg8 {:.1}",
                    3640 + dx,
                    8424 + dz,
                    hc.base.height,
                    avg8
                );
            }
        }
    }

    #[test]
    fn hero_waterfall_4368_7980_preserves_full_drop_and_has_terraced_cliff_ledges() {
        let tseed = crate::seeds::terrain_seed(7314026958261340417);
        let hydro = crate::KeenisHydro::new(tseed);
        let v21 = hydro.hydro_v21();
        let (tx, tz) = v21.super_tile_coords(4368.0, 7980.0);
        let st = v21.super_tile(tx, tz);
        let hero = st
            .waterfalls
            .iter()
            .find(|wf| (wf.lip_x - 4368.0).hypot(wf.lip_z - 7980.0) <= 16.0)
            .expect("hero waterfall at (4368, 7980) must be preserved");
        let drop = hero.lip_y - hero.plunge_y;
        // The lip sits 1-3 m under the rim terrace in a short chute (the valley-floor cap, rule 3);
        // rendered, the 44 m curtain still spans the cliff from just under the rim to the pool.
        assert!(
            drop >= 42.0,
            "hero waterfall must retain full dramatic drop >= 42 m, got {drop:.1}"
        );
        // Verify flanking amphitheater walls beside the curtain have intermediate stepped ledges
        // (y in 88..124) rather than dropping sheer from 130 straight to 78 in 1 block.
        let mut mid_ledge_cols = 0usize;
        for z in 7974..=7996 {
            for x in 4360..=4384 {
                let hc = hydro.sample_column(f64::from(x), f64::from(z));
                if !hc.has_water() && (88.0..=124.0).contains(&hc.base.height) {
                    mid_ledge_cols += 1;
                }
            }
        }
        assert!(
            mid_ledge_cols >= 25,
            "expected terraced flanking cliff ledges beside hero waterfall, got only {mid_ledge_cols} mid-cliff columns"
        );
    }

    #[test]
    fn rp5_waterfall_upper_terraces_and_rand_mountain_crisp_drop() {
        let tseed = crate::seeds::terrain_seed(7314026958261340417);
        let hydro = crate::KeenisHydro::new(tseed);
        let v21 = hydro.hydro_v21();

        // 1. At `rand_mountain (6808, 6728)`, deduplicated parallel chain 1 must drop crisply
        //    from lip to plunge in a single segment (zero smeared 10 m checkerboard ramp).
        let (tx, tz) = v21.super_tile_coords(6808.0, 6728.0);
        let st = v21.super_tile(tx, tz);
        let ch1 = st
            .chains
            .iter()
            .find(|c| c.chain_id == 1)
            .expect("chain 1 present near rand_mountain");
        let mid_ramp_verts = ch1
            .pts_x
            .iter()
            .zip(&ch1.pts_z)
            .zip(&ch1.water_y)
            .filter(|&((&x, &z), &wy)| {
                (x - 6805.0).hypot(z - 6731.0) <= 12.0 && (328.0..=357.0).contains(&wy)
            })
            .count();
        assert_eq!(
            mid_ramp_verts, 0,
            "deduplicated parallel waterfall chain 1 must drop crisply without intermediate ramp vertices, found {mid_ramp_verts}"
        );

        // 2. At hero `waterfall (4368, 7980)`, upper flanking amphitheater walls (y = 96..127)
        //    must form genuine terraced horizontal/gently-sloping benches (`!steep`) that catch
        //    organic moss/grass ledges rather than sheer vertical quarry planes.
        let mut upper_terrace_cols = 0usize;
        for z in 7968..=8006 {
            for x in 4346..=4400 {
                let hc = hydro.sample_column(f64::from(x), f64::from(z));
                if !hc.has_water() && (96.0..=127.0).contains(&hc.base.height) {
                    let top = |dx: i32, dz: i32| {
                        hydro
                            .sample_column(f64::from(x + dx), f64::from(z + dz))
                            .base
                            .height
                            .round() as i32
                    };
                    let rel = crate::surface_rules::Relief::from_tops(top);
                    if !rel.steep {
                        upper_terrace_cols += 1;
                    }
                }
            }
        }
        assert!(
            upper_terrace_cols >= 30,
            "expected abundant upper-half terraced amphitheater ledges at hero waterfall, got only {upper_terrace_cols}"
        );
    }
}
