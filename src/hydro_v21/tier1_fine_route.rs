// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ethan Poag.
//! Level 1 Fine Routing Tile (`Keenis Hydro v2.2` — 2-Level Hierarchical Real-Terrain Flow Router).
//!
//! Operates ONLY on wet L1 tiles (`512 × 512 m` core = 1,024 chunks, `256 m` halo ->
//! `1024 × 1024 m` domain at `Δ₁ = 4 m`, `256 × 256` cells):
//! - Dry L1 tiles (marked dry by L0 with no nearby cenotes/deltas) return an empty `TileBvh`
//!   immediately (`<= 0.0001 ms/ch` amortized).
//! - Wet L1 tiles sample real F18 at `4 m` stride via AVX2 `sample_rect_strided_inner::<true>`,
//!   inject deterministic L0 macro discharge and L1 edge seam portals, run Barnes (2014)
//!   Priority-Flood + Garbrecht & Martz (1997) Chamfer `(10, 14)` dual-gradient flat routing
//!   + D8 flow accumulation directly on the `4 m` heightfield.
//! - Extracts smooth, continuous, valley-locked river chains via heavy-light decomposition:
//!   - Restrained Catmull-Rom smoothing (strictly clamped to `<= 2.0 m` lateral drift and
//!     `water_y <= f18_h`), purely local stencil for `0.000000 m` seam invariance.
//!   - Acute natural confluence angles (eliminates 90° T- and X-junctions).
//!   - Strictly non-increasing monotonic `water_y` and zero dead-end hillside stubs.
//!   - Leopold-Maddock downstream hydraulic geometry: `W ∝ Q^0.50` (`2..42 m` full width),
//!     `D ∝ Q^0.40` (`1.0..6.5 m`).
//!   - `meander.rs` Kinoshita meanders strictly on wide, low-gradient alluvial floodplains
//!     (`S < 0.015`).
//! - Wires `RiverSegment`, `DeltaMouth` (from L0), `BraidCorridorSpec`, `LakeBasinSpec`,
//!   `WaterfallSpec`, and `CenoteSpec` (`detect_cenotes_in_region`) into `TileBvh`.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::cast_lossless,
    clippy::cast_possible_wrap,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::too_many_lines,
    clippy::too_many_arguments
)]

use std::cmp::Reverse;
use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::Arc;

use crate::field::{Column, KeenisField};
use crate::hash::{det_sin, mix64, value2};

use super::bvh::{Aabb2, BvhPrimitive, TileBvh};
use super::karst_springs::detect_cenotes_in_region;
use super::lakes::{LakeMaskPatch, detect_oxbows_along_reach};
use super::tier0_macro_grid::{
    D8_OFFSETS, FlowRoutingSolution, L0_CORE_CELLS, L0_GRID_N, L0_RIVER_Q_SCALE, L0_STRIDE_M,
    L1_PER_L0_AXIS,
    L1SeamPortal, MacroBasinTile, MacroLakeRecord, column_to_macro, l0_river_stream_power_ok,
    solve_exact_depression_fill, solve_priority_flood_garbrecht_martz, world_cell_hash_u32,
};
use super::tier0_voronoi::{
    DepressionWaterField, MouthRecord, ReachKind, RiverChain, StandingWaterBody, SuperTileGraph,
    Tier0Config,
    hash_u32,
};
use super::{BraidCorridorSpec, CenoteSpec, LakeBasinSpec, LakeKind, WaterfallSpec};

/// Level-1 core side length in world blocks (`512 m` = `32 × 32` chunks = `1,024` chunks).
pub const L1_TILE_SIZE_M: f64 = 512.0;
/// Level-1 halo width on each side in world blocks (`256 m`).
pub const L1_HALO_SIZE_M: f64 = 256.0;
/// Level-1 fine grid spacing in world blocks (`Δ₁ = 4 m`).
pub const L1_STRIDE_M: i32 = 4;
/// Level-1 core cells per axis (`512 / 4 = 128`).
pub const L1_CORE_CELLS: usize = 128;
/// Level-1 halo cells per side (`256 / 4 = 64`).
pub const L1_HALO_CELLS: usize = 64;
/// Total Level-1 grid side in cells (`64 + 128 + 64 = 256`).
pub const L1_GRID_N: usize = L1_CORE_CELLS + 2 * L1_HALO_CELLS;
/// Default LRU capacity for Level-1 fine routing tiles (`96` entries).
pub const L1_CACHE_CAPACITY: usize = 96;

/// Fine-scale local accumulation hops (`20 * 4 m = 80 m`).
const K_FINE_HOPS: usize = 20;
/// Macro discharge propagation hops (`20 * 4 m = 80 m`; `20 + 16 (L0 cell) + 20 + 4 (Q_WIN) = 60 <= 64` halo cells).
const K_MACRO_HOPS: usize = 20;
/// Step 4d: a macro line cell whose centreline is within this many cells (Euclidean, 16 m: a steep
/// 7 m channel plus its bench, the shared floor rule 6 carves) of a stronger, lower macro line drains
/// into it.
const L0_LINE_CAPTURE_CELLS: isize = 4;

/// Confluence-pin counters (diagnostics only, process-wide, summed over every tile chain build):
/// inverted confluences found, trunk vertices pinned, longest pinned run (m, along the trunk).
static PIN_INVERTED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static PIN_VERTICES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static PIN_MAX_RUN_BITS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static PIN_BRAIDED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Pinned trunk vertices on braided reaches so far (their braid corridors are built after the
/// pin, from the pinned levels).
#[must_use]
pub fn confluence_pin_braided() -> u64 {
    PIN_BRAIDED.load(std::sync::atomic::Ordering::Relaxed)
}

static R1_OVERRIDES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static R1_CYCLE_REVERTS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// `(halo cells routed by their owner, overrides reverted by the cycle guard)` so far in this
/// process (`owner_routed_halo`). Diagnostics only.
#[must_use]
pub fn owner_routing_stats() -> (u64, u64) {
    use std::sync::atomic::Ordering::Relaxed;
    (R1_OVERRIDES.load(Relaxed), R1_CYCLE_REVERTS.load(Relaxed))
}

/// `(inverted confluences, pinned trunk vertices, longest pinned run in m)` so far in this
/// process. Diagnostics for tests and tools; no result depends on it.
#[must_use]
pub fn confluence_pin_stats() -> (u64, u64, f64) {
    use std::sync::atomic::Ordering::Relaxed;
    (
        PIN_INVERTED.load(Relaxed),
        PIN_VERTICES.load(Relaxed),
        f64::from_bits(PIN_MAX_RUN_BITS.load(Relaxed)),
    )
}

#[inline]
fn smoothstep(edge0: f64, edge1: f64, x: f64) -> f64 {
    let d = edge1 - edge0;
    if d.abs() < 1e-12 {
        return if x >= edge1 { 1.0 } else { 0.0 };
    }
    let t = ((x - edge0) / d).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn dist_to_braid_corridor(br: &BraidCorridorSpec, wx: f64, wz: f64) -> f64 {
    let rx = wx - br.origin_x;
    let rz = wz - br.origin_z;
    let along = rx * br.dir_x + rz * br.dir_z;
    let across = (rx * (-br.dir_z) + rz * br.dir_x).abs();
    let da = if along < 0.0 {
        -along
    } else if along > br.length {
        along - br.length
    } else {
        0.0
    };
    let dw = (across - br.half_width).max(0.0);
    da.hypot(dw)
}

/// Margin between a river's water level and its valley floor `F(s)` (PROPOSAL §3 rule 3). Covers
/// the ±1 block difference between this model and the real 3D-noise surface.
const VALLEY_FLOOR_MARGIN_M: f64 = 1.5;
/// Valley floor window: median ground `8..16 m` beyond the channel edge (PROPOSAL §3 rule 2).
const VALLEY_FLOOR_OFFSETS_M: [f64; 5] = [8.0, 10.0, 12.0, 14.0, 16.0];
/// Largest widening `mod.rs` applies to a chain half-width (`hw_mod` bank noise: `1.18` at the
/// coast, `1.15` inland).
const BANK_NOISE_MAX: f64 = 1.18;
/// Flow that can render at least `2 × 4.5 = 9 m` wide is "wide water": one flat level (PROPOSAL §3
/// rule 4). This is the same 9 m width the lake gate's `R = 4` erosion uses.
const WIDE_FLOW_HW_M: f64 = 4.5 / BANK_NOISE_MAX;
/// Half-width of the narrow rapid between two flat pools of a wide reach (`3.5 × 1.18 = 4.13 m`
/// at most after bank noise, so a rapid always renders narrower than 9 m).
const RAPID_HW_M: f64 = 3.5;
/// Flat pools of a wide reach sit at `k + 0.25` (block `k` after pumpkin's `floor`).
const POOL_ANCHOR_M: f64 = 0.25;
/// Narrow chain vertices on each side of a pool-to-pool drop (`~8 m`), so the level change sits
/// outside the lake gate's `R + 1 = 5` dilation of either pool.
const RAPID_HALF_VERTS: usize = 4;
/// Widest Tier-1B braid corridor half-width (`22..38 m` from discharge).
const BRAID_MAX_HALF_WIDTH_M: f64 = 38.0;
/// Braided water spreads up to ~`0.8 × half_width` from the parent chain (active belt rows plus
/// the curved centerline), so the chain's valley floor `F(s)` is read beyond that edge.
const BRAID_WET_HALF_WIDTH_FRAC: f64 = 0.8;
/// Shortest braided reach (arc length along the chain) that counts as wide braided water for the
/// chain's own level and valley floor (the shortest braid corridor, `48 m`).
const BRAID_MIN_REACH_M: f64 = 48.0;

/// Braid belt half-width (`22..38 m`) from discharge `q`.
#[inline]
fn braid_half_width(q: f64, q_ref: f64) -> f64 {
    let q_log = ((q / q_ref).max(1.0) + 1.0).log10();
    (22.0 + 12.0 * q_log).clamp(22.0, BRAID_MAX_HALF_WIDTH_M)
}

/// Largest chain level drop inside one braid corridor: one pool step. A bigger drop is a step or
/// a fall, not braided wide water, so the corridor is split there.
const BRAID_MAX_POOL_DROP_M: f64 = 1.0;

/// Unit left-normal of a chain polyline at vertex `i` (central difference).
#[inline]
fn chain_normal(fx: &[f64], fz: &[f64], i: usize) -> (f64, f64) {
    let m = fx.len();
    let i0 = i.saturating_sub(1);
    let i1 = (i + 1).min(m - 1);
    let tx = fx[i1] - fx[i0];
    let tz = fz[i1] - fz[i0];
    let tl = tx.hypot(tz).max(1e-6);
    (-tz / tl, tx / tl)
}

/// Median (upper median for even counts) of the valid samples; `+inf` (no constraint) if none.
#[inline]
fn median_of(v: &mut [f64]) -> f64 {
    if v.is_empty() {
        return f64::INFINITY;
    }
    v.sort_unstable_by(f64::total_cmp);
    v[v.len() / 2]
}

/// PROPOSAL §3 rule 1 (thalweg first): pulls every chain vertex sideways, within its channel
/// half-width, onto the lowest ground of its cross-section, so meander and wander offsets never
/// leave a river on a side slope. The shift is smoothed along the chain and tapered to zero over
/// the first/last 3 vertices (lake outlets, confluence joins and chain ends stay pinned). Purely
/// local world-coordinate stencil, so L1 tile seams stay exact.
fn apply_thalweg_shift<F>(
    fx: &mut [f64],
    fz: &mut [f64],
    hw_est: &[f64],
    pins: &[usize],
    sample_fn: &F,
) where
    F: Fn(f64, f64) -> (f64, f64, f64),
{
    const N_PROBE: i32 = 4;
    // Chain ends and confluence vertices keep their position (and the acute confluence shaping
    // around them); the shift fades in over this many vertices (~12 m).
    const END_PIN: usize = 6;
    let m = fx.len();
    if m < 2 * END_PIN + 1 {
        return;
    }
    let normals: Vec<(f64, f64)> = (0..m).map(|i| chain_normal(fx, fz, i)).collect();
    let mut shift = vec![0.0f64; m];
    for i in END_PIN..(m - END_PIN) {
        let (nx, nz) = normals[i];
        let mut best_h = f64::INFINITY;
        let mut best_off = 0.0f64;
        for k in -N_PROBE..=N_PROBE {
            let off = hw_est[i] * f64::from(k) / f64::from(N_PROBE);
            let (h, _, _) = sample_fn(fx[i] + nx * off, fz[i] + nz * off);
            if h < best_h - 1e-6 || ((h - best_h).abs() <= 1e-6 && off.abs() < best_off.abs()) {
                best_h = h;
                best_off = off;
            }
        }
        shift[i] = best_off;
    }
    // Two [1, 2, 1] / 4 passes keep the shifted centreline smooth (no zig-zag between vertices).
    for _ in 0..2 {
        let prev = shift.clone();
        for i in 1..(m - 1) {
            shift[i] = 0.25 * prev[i - 1] + 0.5 * prev[i] + 0.25 * prev[i + 1];
        }
    }
    for i in 0..m {
        let d_pin = pins
            .iter()
            .map(|&p| p.abs_diff(i))
            .fold(i.min(m - 1 - i), usize::min);
        let pin = (d_pin as f64 / END_PIN as f64).min(1.0);
        let off = (shift[i] * pin).clamp(-hw_est[i], hw_est[i]);
        fx[i] += normals[i].0 * off;
        fz[i] += normals[i].1 * off;
    }
}

/// PROPOSAL §3 rule 4: wide water is flat. Every vertex of wide flow (`hw >= WIDE_FLOW_HW_M`),
/// and every vertex within `RAPID_HALF_VERTS` of one, takes a world-anchored block level
/// `floor(wy - POOL_ANCHOR_M) + POOL_ANCHOR_M` (pumpkin floors `wy` to the top water block, so a
/// pool is exactly one block level and levels only ever go down). Consecutive vertices with the
/// same level form a flat pool; wherever that level drops, the flow is narrowed to `RAPID_HW_M`
/// for `RAPID_HALF_VERTS` vertices on each side (a short rapid). Pool levels and rapids depend
/// only on a vertex and its `RAPID_HALF_VERTS` neighbours (plus the chain's never-rises-downstream
/// sweep), never on where a run starts, so overlapping L1 tiles agree on them.
/// `basin[i]` vertices (Priority-Flood depressions, already flat at `W_pf`) are left alone.
/// `braided[i]` vertices lie on a braided reach (wide water whatever the thread width).
fn pool_wide_reaches(wy: &mut [f64], hw: &mut [f64], basin: &[bool], braided: &[bool]) {
    let m = wy.len();
    let wide: Vec<bool> = (0..m)
        .map(|i| !basin[i] && (hw[i] >= WIDE_FLOW_HW_M || braided[i]))
        .collect();
    let near_wide: Vec<bool> = (0..m)
        .map(|i| {
            let lo = i.saturating_sub(RAPID_HALF_VERTS);
            let hi = (i + RAPID_HALF_VERTS).min(m - 1);
            !basin[i] && wide[lo..=hi].iter().any(|&w| w)
        })
        .collect();
    let orig = wy.to_vec();
    for i in 0..m {
        if near_wide[i] {
            wy[i] = (wy[i] - POOL_ANCHOR_M).floor() + POOL_ANCHOR_M;
        }
    }
    // A pool never drops below the water it flows into (a lake inlet held at `W_pf` by M1
    // backwater): it holds that level instead. Then never rises downstream (a quantized vertex
    // may sit below its unquantized successor).
    for i in (0..m.saturating_sub(1)).rev() {
        if near_wide[i] && wy[i] < wy[i + 1] {
            wy[i] = wy[i + 1].min(orig[i]);
        }
    }
    for i in 1..m {
        if !basin[i] && wy[i] > wy[i - 1] {
            wy[i] = wy[i - 1];
        }
    }
    for i in 0..m.saturating_sub(1) {
        if (near_wide[i] || near_wide[i + 1]) && wy[i + 1] < wy[i] {
            let lo = (i + 1).saturating_sub(RAPID_HALF_VERTS);
            let hi = (i + RAPID_HALF_VERTS).min(m - 1);
            for h in &mut hw[lo..=hi] {
                *h = h.min(RAPID_HW_M);
            }
        }
    }
}

/// Step 4c: every injection `(u, q, qs)` raises `q_macro`/`qs_macro` on the `K_MACRO_HOPS` cells
/// downstream of `u` to at least its own values (monotone max).
fn propagate_macro_hops(
    parent: &[i32],
    valid_p: &[bool],
    inj: &[(usize, f64, f64)],
    q_macro: &mut [f64],
    qs_macro: &mut [f64],
) {
    for &(u, q, qs) in inj {
        let mut v = u;
        for _ in 0..K_MACRO_HOPS {
            if !valid_p[v] {
                break;
            }
            v = parent[v] as usize;
            if q > q_macro[v] {
                q_macro[v] = q;
            }
            if qs > qs_macro[v] {
                qs_macro[v] = qs;
            }
        }
    }
}

/// Step 4d (see the call site): re-parents macro line cells into a stronger, strictly lower macro line
/// within `L0_LINE_CAPTURE_CELLS`. Returns whether any cell was re-parented. Every routed edge
/// descends the router's drainage order (`drain_key`) and every edit does too, so the routing stays
/// acyclic. A lower `water_z` alone is not enough: on L1 the router descends the wobbled routing
/// height, so a parent's real `water_z` can be higher, and an edit into a cell upstream on the same
/// line closed a loop. A loop has no terminal, so chain extraction dropped the whole river subtree
/// in that tile and the river ended at the tile border (class d).
#[allow(clippy::too_many_arguments)]
fn capture_parallel_macro_lines(
    parent: &mut [i32],
    dist_p: &mut [f64],
    water_z: &[f64],
    drain_key: &[(i64, u32)],
    is_depression: &[bool],
    valid_p: &[bool],
    is_lake_node: &[bool],
    inj: &[(usize, f64, f64)],
    gx0: i64,
    gz0: i64,
    seed: u64,
    stride_f: f64,
) -> bool {
    let n = L1_GRID_N * L1_GRID_N;
    // Line key: (Q, then the lower injection level, then world id); the largest key owns a cell.
    // Downstream injections carry the larger Q and the lower level, so a line a window cannot see
    // (its injection lies upstream, outside the window) is always the weaker one: windows agree.
    type Key = (f64, f64, u32);
    let mut key: Vec<Key> = vec![(0.0, 0.0, 0); n];
    let better = |a: Key, b: Key| {
        a.0 > b.0 || (a.0 == b.0 && (a.1 > b.1 || (a.1 == b.1 && a.2 > b.2)))
    };
    for &(u, q, _) in inj {
        let id = world_cell_hash_u32(
            gx0 + (u % L1_GRID_N) as i64,
            gz0 + (u / L1_GRID_N) as i64,
            seed ^ 0x4C49_4E45,
        ) | 1;
        let k: Key = (q, -water_z[u], id);
        let mut v = u;
        for hop in 0..=K_MACRO_HOPS {
            if better(k, key[v]) {
                key[v] = k;
            }
            if hop == K_MACRO_HOPS || !valid_p[v] {
                break;
            }
            v = parent[v] as usize;
        }
    }
    let rr = L0_LINE_CAPTURE_CELLS;
    let mut edits: Vec<(usize, usize, f64)> = Vec::new();
    for u in 0..n {
        if key[u].2 == 0 || !valid_p[u] || is_depression[u] || is_lake_node[u] {
            continue;
        }
        let (ur, uc) = ((u / L1_GRID_N) as isize, (u % L1_GRID_N) as isize);
        let mut best: Option<(usize, Key, isize)> = None;
        for dr in -rr..=rr {
            for dc in -rr..=rr {
                let (nr, nc) = (ur + dr, uc + dc);
                if (dr == 0 && dc == 0)
                    || nr < 0
                    || nc < 0
                    || nr >= L1_GRID_N as isize
                    || nc >= L1_GRID_N as isize
                {
                    continue;
                }
                let v = (nr as usize) * L1_GRID_N + nc as usize;
                if dr * dr + dc * dc > rr * rr
                    || !better(key[v], key[u])
                    || water_z[v] >= water_z[u] - 1e-6
                    || drain_key[v] >= drain_key[u]
                {
                    continue;
                }
                // Water must be able to cross: no ground on the straight link above u's level
                // (never cut through a ridge between two separate gullies).
                let steps = dr.abs().max(dc.abs());
                let blocked = (1..steps).any(|k| {
                    let (sr, sc) = (ur + dr * k / steps, uc + dc * k / steps);
                    let w = (sr as usize) * L1_GRID_N + sc as usize;
                    water_z[w] > water_z[u] + 1e-6
                });
                if blocked {
                    continue;
                }
                let d2 = dr * dr + dc * dc;
                let take = match best {
                    None => true,
                    Some((bv, bk, bd2)) => {
                        better(key[v], bk)
                            || (key[v] == bk
                                && (d2 < bd2
                                    || (d2 == bd2
                                        && (water_z[v] < water_z[bv]
                                            || (water_z[v] == water_z[bv] && v < bv)))))
                    }
                };
                if take {
                    best = Some((v, key[v], d2));
                }
            }
        }
        if let Some((v, _, d2)) = best {
            edits.push((u, v, stride_f * (d2 as f64).sqrt()));
        }
    }
    for &(u, v, d) in &edits {
        parent[u] = v as i32;
        dist_p[u] = d;
    }
    !edits.is_empty()
}

/// Builds a Level-1 fine routing tile `(l1_tx, l1_tz)` (`512 × 512 m` core + `256 m` halo at
/// `Δ₁ = 4 m`) backed by [`KeenisField`] and the L0 [`MacroBasinTile`] provider `get_l0`.
///
/// Dry tiles (where L0 marks the tile dry and no cenotes overlap) return immediately with an
/// empty [`TileBvh`] (`<= 0.0001 ms/ch` amortized).
///
/// With `auth = None` only the tile's own river phase ([`L1TileLocal`]) is built; with an
/// authority the tile's graph is built from the cross-tile river authority.
pub(crate) fn build_fine_route_tile<GL0>(
    field: &KeenisField,
    l1_tx: i32,
    l1_tz: i32,
    seed: u64,
    config: Tier0Config,
    get_l0: GL0,
    auth: Option<&dyn L1Authority>,
    samples: Option<&L1SampleCache>,
) -> L1Build
where
    GL0: Fn(i32, i32) -> Arc<MacroBasinTile>,
{
    let x_min = f64::from(l1_tx) * L1_TILE_SIZE_M;
    let x_max = x_min + L1_TILE_SIZE_M;
    let z_min = f64::from(l1_tz) * L1_TILE_SIZE_M;
    let z_max = z_min + L1_TILE_SIZE_M;

    let l0_tx_own = l1_tx.div_euclid(L1_PER_L0_AXIS as i32);
    let l0_tz_own = l1_tz.div_euclid(L1_PER_L0_AXIS as i32);
    let lx_in_l0 = l1_tx.rem_euclid(L1_PER_L0_AXIS as i32) as usize;
    let ly_in_l0 = l1_tz.rem_euclid(L1_PER_L0_AXIS as i32) as usize;
    let l0_own = get_l0(l0_tx_own, l0_tz_own);

    let l0_wet = l0_own.is_l1_wet(lx_in_l0, ly_in_l0);
    let sea_f32 = config.sea_level as f32;
    let Some(auth) = auth else {
        if !l0_wet {
            return L1Build { local: Arc::new(L1TileLocal::dry()), graph: None };
        }
        let (elev, rainfall, hardness) = sample_l1_window(field, l1_tx, l1_tz, samples);
        let gx0 = i64::from(l1_tx) * (L1_CORE_CELLS as i64) - (L1_HALO_CELLS as i64);
        let gz0 = i64::from(l1_tz) * (L1_CORE_CELLS as i64) - (L1_HALO_CELLS as i64);
        return build_fine_route_tile_from_arrays(
            l1_tx,
            l1_tz,
            gx0,
            gz0,
            seed,
            config,
            elev,
            rainfall,
            hardness,
            Vec::new(),
            &l0_own,
            &get_l0,
            |wx, wz| column_to_macro(&field.sample_surface_only(wx, wz)),
            None,
        );
    };

    // Cenote check is ultra-fast (~9 260m grid cells, <0.02 ms) and runs even on dry L1 tiles
    // so karst cenotes (including hero cenote (3307, 6127)) are never skipped by dry early-out!
    let pad_spec = 96.0;
    let raw_cenotes = detect_cenotes_in_region(
        x_min - pad_spec,
        x_max + pad_spec,
        z_min - pad_spec,
        z_max + pad_spec,
        sea_f32,
        seed,
        |wx, wz| {
            let c0 = field.sample_surface_only(wx, wz);
            let cx = field.sample_surface_only(wx + 8.0, wz);
            let cz = field.sample_surface_only(wx, wz + 8.0);
            let (e0, _, hard) = column_to_macro(&c0);
            let ex = f64::from(cx.height);
            let ez = f64::from(cz.height);
            let sl = ((ex - e0).hypot(ez - e0) / 8.0) as f32;
            let w_aq = (e0 - 6.0).max(config.sea_level) as f32;
            (e0 as f32, sl, hard as f32, w_aq)
        },
    );

    if !l0_wet {
        let local = auth.offer_local(l1_tx, l1_tz, L1TileLocal::dry());
        if raw_cenotes.is_empty() {
            return L1Build {
                local,
                graph: Some(make_empty_super_tile(l1_tx, l1_tz, x_min, x_max, z_min, z_max, seed, config)),
            };
        }
        let bvh = build_l1_bvh(
            &[],
            &[],
            &[],
            &[],
            &[],
            &[],
            &raw_cenotes,
            x_min,
            x_max,
            z_min,
            z_max,
        );
        return L1Build { local, graph: Some(SuperTileGraph {
            tile_x: l1_tx,
            tile_z: l1_tz,
            x_min,
            x_max,
            z_min,
            z_max,
            seed,
            config,
            ix: Vec::new(),
            iz: Vec::new(),
            px: Vec::new(),
            pz: Vec::new(),
            elev: Vec::new(),
            water_z: Vec::new(),
            spill_z: Vec::new(),
            parent: Vec::new(),
            cell_area: Vec::new(),
            discharge: Vec::new(),
            sediment: Vec::new(),
            slope: Vec::new(),
            regime: Vec::new(),
            nbr_offsets: Vec::new(),
            nbr_indices: Vec::new(),
            chains: Vec::new(),
            lakes: Vec::new(),
            mouths: Vec::new(),
            waterfalls: Vec::new(),
            braids: Vec::new(),
            cenotes: raw_cenotes,
            dep_water: DepressionWaterField::default(),
            bvh,
        }) };
    }

    let (elev, rainfall, hardness) = sample_l1_window(field, l1_tx, l1_tz, samples);
    let gx0 = i64::from(l1_tx) * (L1_CORE_CELLS as i64) - (L1_HALO_CELLS as i64);
    let gz0 = i64::from(l1_tz) * (L1_CORE_CELLS as i64) - (L1_HALO_CELLS as i64);

    build_fine_route_tile_from_arrays(
        l1_tx,
        l1_tz,
        gx0,
        gz0,
        seed,
        config,
        elev,
        rainfall,
        hardness,
        raw_cenotes,
        &l0_own,
        &get_l0,
        |wx, wz| {
            let col = field.sample_surface_only(wx, wz);
            column_to_macro(&col)
        },
        Some(auth),
    )
}

/// Samples real F18 `(elev, rainfall, hardness)` at 4 m stride over L1 tile `(l1_tx, l1_tz)`'s
/// window (256 × 256 = 65,536 cells via 256 AVX2 batches).
/// Overlapping windows share the sampled 256 m blocks through `samples` (the sampler is 0-ULP
/// bit-exact per column, so a cached block equals a fresh one).
fn sample_l1_window(
    field: &KeenisField,
    l1_tx: i32,
    l1_tz: i32,
    samples: Option<&L1SampleCache>,
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let gx0 = i64::from(l1_tx) * (L1_CORE_CELLS as i64) - (L1_HALO_CELLS as i64);
    let gz0 = i64::from(l1_tz) * (L1_CORE_CELLS as i64) - (L1_HALO_CELLS as i64);
    let n = L1_GRID_N * L1_GRID_N;
    if let Some(cache) = samples {
        let mut elev = vec![0.0f64; n];
        let mut rainfall = vec![0.0f64; n];
        let mut hardness = vec![0.0f64; n];
        let nb = L1_GRID_N / SAMPLE_BLOCK_CELLS;
        for by in 0..nb {
            for bx in 0..nb {
                let bgx = gx0.div_euclid(SAMPLE_BLOCK_CELLS as i64) + bx as i64;
                let bgz = gz0.div_euclid(SAMPLE_BLOCK_CELLS as i64) + by as i64;
                let blk = cache.get_or_sample(field, bgx, bgz);
                for r in 0..SAMPLE_BLOCK_CELLS {
                    let dst = (by * SAMPLE_BLOCK_CELLS + r) * L1_GRID_N + bx * SAMPLE_BLOCK_CELLS;
                    let src = r * SAMPLE_BLOCK_CELLS;
                    elev[dst..dst + SAMPLE_BLOCK_CELLS].copy_from_slice(&blk.0[src..src + SAMPLE_BLOCK_CELLS]);
                    rainfall[dst..dst + SAMPLE_BLOCK_CELLS].copy_from_slice(&blk.1[src..src + SAMPLE_BLOCK_CELLS]);
                    hardness[dst..dst + SAMPLE_BLOCK_CELLS].copy_from_slice(&blk.2[src..src + SAMPLE_BLOCK_CELLS]);
                }
            }
        }
        return (elev, rainfall, hardness);
    }

    let mut elev = vec![0.0f64; n];
    let mut rainfall = vec![0.0f64; n];
    let mut hardness = vec![0.0f64; n];

    let x0_world = (gx0 as i32) * L1_STRIDE_M;
    let z0_world = (gz0 as i32) * L1_STRIDE_M;
    let mut tile_buf = [Column::default(); 256];

    for bz in (0..L1_GRID_N).step_by(16) {
        let h = (L1_GRID_N - bz).min(16);
        for bx in (0..L1_GRID_N).step_by(16) {
            let w = (L1_GRID_N - bx).min(16);
            field.sample_rect_strided_inner::<true>(
                x0_world + (bx as i32) * L1_STRIDE_M,
                z0_world + (bz as i32) * L1_STRIDE_M,
                L1_STRIDE_M,
                w,
                h,
                &mut tile_buf[..w * h],
            );
            for dz in 0..h {
                let row_dst = (bz + dz) * L1_GRID_N + bx;
                let row_src = dz * w;
                for dx in 0..w {
                    let (e, r, hd) = column_to_macro(&tile_buf[row_src + dx]);
                    let dst = row_dst + dx;
                    elev[dst] = e;
                    rainfall[dst] = r;
                    hardness[dst] = hd;
                }
            }
        }
    }

    (elev, rainfall, hardness)
}

/// Builds a Level-1 fine routing tile with a custom `(wx, wz) -> (elev, rainfall, hardness)`
/// sampler (for synthetic seam, Flint's Law, Hack's Law, and confluence tests). Neighbouring
/// tiles' own phases (cross-tile river authority) are built with the same sampler.
pub fn build_fine_route_tile_with_sampler<GL0, F>(
    l1_tx: i32,
    l1_tz: i32,
    seed: u64,
    config: Tier0Config,
    get_l0: GL0,
    sample_fn: F,
) -> SuperTileGraph
where
    GL0: Fn(i32, i32) -> Arc<MacroBasinTile>,
    F: Fn(f64, f64) -> (f64, f64, f64),
{
    let auth = SamplerAuthority {
        seed,
        config,
        get_l0: &get_l0,
        sample_fn: &sample_fn,
        locals: std::sync::Mutex::new(HashMap::new()),
        memo: std::sync::Mutex::new(HashMap::new()),
    };
    sampler_tile(l1_tx, l1_tz, seed, config, &get_l0, &sample_fn, Some(&auth))
        .graph
        .expect("an L1 build with an authority returns its graph")
}

/// Cross-tile authority for sampler-built tiles: neighbours' own phases from the same sampler.
struct SamplerAuthority<'a, GL0, F> {
    seed: u64,
    config: Tier0Config,
    get_l0: &'a GL0,
    sample_fn: &'a F,
    locals: std::sync::Mutex<HashMap<(i32, i32), Arc<L1TileLocal>>>,
    memo: std::sync::Mutex<HashMap<(i64, i64), bool>>,
}

impl<GL0, F> L1Authority for SamplerAuthority<'_, GL0, F>
where
    GL0: Fn(i32, i32) -> Arc<MacroBasinTile>,
    F: Fn(f64, f64) -> (f64, f64, f64),
{
    fn tile_local(&self, tx: i32, tz: i32) -> Arc<L1TileLocal> {
        if let Some(l) = self.locals.lock().unwrap_or_else(|e| e.into_inner()).get(&(tx, tz)) {
            return Arc::clone(l);
        }
        let built =
            sampler_tile(tx, tz, self.seed, self.config, self.get_l0, self.sample_fn, None).local;
        Arc::clone(
            self.locals
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .entry((tx, tz))
                .or_insert(built),
        )
    }

    fn offer_local(&self, tx: i32, tz: i32, local: L1TileLocal) -> Arc<L1TileLocal> {
        Arc::clone(
            self.locals
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .entry((tx, tz))
                .or_insert_with(|| Arc::new(local)),
        )
    }

    fn inflow_memo(&self) -> &std::sync::Mutex<HashMap<(i64, i64), bool>> {
        &self.memo
    }
}

fn sampler_tile<GL0, F>(
    l1_tx: i32,
    l1_tz: i32,
    seed: u64,
    config: Tier0Config,
    get_l0: &GL0,
    sample_fn: &F,
    auth: Option<&dyn L1Authority>,
) -> L1Build
where
    GL0: Fn(i32, i32) -> Arc<MacroBasinTile>,
    F: Fn(f64, f64) -> (f64, f64, f64),
{
    let x_min = f64::from(l1_tx) * L1_TILE_SIZE_M;
    let x_max = x_min + L1_TILE_SIZE_M;
    let z_min = f64::from(l1_tz) * L1_TILE_SIZE_M;
    let z_max = z_min + L1_TILE_SIZE_M;

    let l0_tx_own = l1_tx.div_euclid(L1_PER_L0_AXIS as i32);
    let l0_tz_own = l1_tz.div_euclid(L1_PER_L0_AXIS as i32);
    let lx_in_l0 = l1_tx.rem_euclid(L1_PER_L0_AXIS as i32) as usize;
    let ly_in_l0 = l1_tz.rem_euclid(L1_PER_L0_AXIS as i32) as usize;
    let l0_own = get_l0(l0_tx_own, l0_tz_own);

    if !l0_own.is_l1_wet(lx_in_l0, ly_in_l0) {
        let dry = L1TileLocal::dry();
        return match auth {
            None => L1Build { local: Arc::new(dry), graph: None },
            Some(a) => L1Build {
                local: a.offer_local(l1_tx, l1_tz, dry),
                graph: Some(make_empty_super_tile(
                    l1_tx, l1_tz, x_min, x_max, z_min, z_max, seed, config,
                )),
            },
        };
    }

    let gx0 = i64::from(l1_tx) * (L1_CORE_CELLS as i64) - (L1_HALO_CELLS as i64);
    let gz0 = i64::from(l1_tz) * (L1_CORE_CELLS as i64) - (L1_HALO_CELLS as i64);
    let n = L1_GRID_N * L1_GRID_N;
    let stride_f = f64::from(L1_STRIDE_M);

    let mut elev = vec![0.0f64; n];
    let mut rainfall = vec![0.0f64; n];
    let mut hardness = vec![0.0f64; n];

    for r in 0..L1_GRID_N {
        let wz = (gz0 + r as i64) as f64 * stride_f;
        for c in 0..L1_GRID_N {
            let wx = (gx0 + c as i64) as f64 * stride_f;
            let (e, rn, hd) = sample_fn(wx, wz);
            let idx = r * L1_GRID_N + c;
            elev[idx] = e;
            rainfall[idx] = rn;
            hardness[idx] = hd;
        }
    }

    build_fine_route_tile_from_arrays(
        l1_tx,
        l1_tz,
        gx0,
        gz0,
        seed,
        config,
        elev,
        rainfall,
        hardness,
        Vec::new(),
        &l0_own,
        get_l0,
        sample_fn,
        auth,
    )
}

fn make_empty_super_tile(
    l1_tx: i32,
    l1_tz: i32,
    x_min: f64,
    x_max: f64,
    z_min: f64,
    z_max: f64,
    seed: u64,
    config: Tier0Config,
) -> SuperTileGraph {
    SuperTileGraph {
        tile_x: l1_tx,
        tile_z: l1_tz,
        x_min,
        x_max,
        z_min,
        z_max,
        seed,
        config,
        ix: Vec::new(),
        iz: Vec::new(),
        px: Vec::new(),
        pz: Vec::new(),
        elev: Vec::new(),
        water_z: Vec::new(),
        spill_z: Vec::new(),
        parent: Vec::new(),
        cell_area: Vec::new(),
        discharge: Vec::new(),
        sediment: Vec::new(),
        slope: Vec::new(),
        regime: Vec::new(),
        nbr_offsets: Vec::new(),
        nbr_indices: Vec::new(),
        chains: Vec::new(),
        lakes: Vec::new(),
        mouths: Vec::new(),
        waterfalls: Vec::new(),
        braids: Vec::new(),
        cenotes: Vec::new(),
        dep_water: DepressionWaterField::default(),
        bvh: TileBvh::default(),
    }
}

/// Canonical L0 tile neighborhood (1 tile when strictly interior to L0, up to 4 on L0 borders)
/// so every L0 cell `(Gx, Gz)` is read from its single canonical owning L0 tile!
struct CanonicalL0Window {
    tiles: Vec<((i32, i32), Arc<MacroBasinTile>)>,
}

impl CanonicalL0Window {
    fn new<GL0>(
        x0: f64,
        x1: f64,
        z0: f64,
        z1: f64,
        l0_own: &Arc<MacroBasinTile>,
        get_l0: &GL0,
    ) -> Self
    where
        GL0: Fn(i32, i32) -> Arc<MacroBasinTile>,
    {
        let gx_lo = (x0 / f64::from(L0_STRIDE_M)).floor() as i64 - 1;
        let gx_hi = (x1 / f64::from(L0_STRIDE_M)).ceil() as i64 + 1;
        let gz_lo = (z0 / f64::from(L0_STRIDE_M)).floor() as i64 - 1;
        let gz_hi = (z1 / f64::from(L0_STRIDE_M)).ceil() as i64 + 1;

        let tx_lo = gx_lo.div_euclid(L0_CORE_CELLS as i64) as i32;
        let tx_hi = gx_hi.div_euclid(L0_CORE_CELLS as i64) as i32;
        let tz_lo = gz_lo.div_euclid(L0_CORE_CELLS as i64) as i32;
        let tz_hi = gz_hi.div_euclid(L0_CORE_CELLS as i64) as i32;

        let mut tiles = Vec::with_capacity(4);
        for tz in tz_lo..=tz_hi {
            for tx in tx_lo..=tx_hi {
                let tile = if tx == l0_own.l0_tx && tz == l0_own.l0_tz {
                    Arc::clone(l0_own)
                } else {
                    get_l0(tx, tz)
                };
                tiles.push(((tx, tz), tile));
            }
        }
        Self { tiles }
    }

    #[inline]
    fn owner_tile(&self, gx: i64, gz: i64) -> &MacroBasinTile {
        let tx = gx.div_euclid(L0_CORE_CELLS as i64) as i32;
        let tz = gz.div_euclid(L0_CORE_CELLS as i64) as i32;
        for &((ktx, ktz), ref tile) in &self.tiles {
            if ktx == tx && ktz == tz {
                return tile;
            }
        }
        &self.tiles[0].1
    }

    /// Reads canonical `(water_z, discharge, sediment, active_river)` for global L0 cell `(gx, gz)`.
    #[inline]
    fn sample_l0_cell(&self, gx: i64, gz: i64) -> (f64, f64, f64, bool) {
        let tile = self.owner_tile(gx, gz);
        if let Some(idx) = tile.cell_index(gx, gz) {
            (
                tile.water_z[idx],
                tile.discharge[idx],
                tile.sediment[idx],
                tile.active_river[idx],
            )
        } else {
            (tile.sea_level, 0.0, 0.0, false)
        }
    }

    /// Reads canonical L0 flow edge `(discharge, slope, parent_gx, parent_gz)` for L0 cell `(gx, gz)`.
    #[inline]
    fn sample_l0_edge(&self, gx: i64, gz: i64) -> Option<(f64, f64, i64, i64)> {
        let tile = self.owner_tile(gx, gz);
        let idx = tile.cell_index(gx, gz)?;
        let p = tile.parent[idx];
        if p < 0 {
            return None;
        }
        let pu = p as usize;
        let pgx = tile.gx0 + (pu % L0_GRID_N) as i64;
        let pgz = tile.gz0 + (pu / L0_GRID_N) as i64;
        Some((tile.discharge[idx], tile.slope[idx], pgx, pgz))
    }

    /// Bilinearly interpolates canonical L0 `water_z` at world `(wx, wz)`.
    #[inline]
    fn water_z_bilinear(&self, wx: f64, wz: f64) -> f64 {
        let fx = wx / f64::from(L0_STRIDE_M);
        let fz = wz / f64::from(L0_STRIDE_M);
        let gx0 = fx.floor() as i64;
        let gz0 = fz.floor() as i64;
        let tx = (fx - gx0 as f64).clamp(0.0, 1.0);
        let tz = (fz - gz0 as f64).clamp(0.0, 1.0);
        let z00 = self.sample_l0_cell(gx0, gz0).0;
        let z10 = self.sample_l0_cell(gx0 + 1, gz0).0;
        let z01 = self.sample_l0_cell(gx0, gz0 + 1).0;
        let z11 = self.sample_l0_cell(gx0 + 1, gz0 + 1).0;
        let a = z00 + tx * (z10 - z00);
        let b = z01 + tx * (z11 - z01);
        a + tz * (b - a)
    }

    /// Collects deduplicated canonical `L1SeamPortal`s inside `[x0, x1] × [z0, z1]`.
    fn collect_portals(&self, x0: f64, x1: f64, z0: f64, z1: f64) -> Vec<L1SeamPortal> {
        let mut by_pos: HashMap<(i64, i64), L1SeamPortal> = HashMap::new();
        let mut tmp = Vec::new();
        for &(_, ref tile) in &self.tiles {
            tmp.clear();
            tile.portals_in_box(x0, x1, z0, z1, &mut tmp);
            for &p in &tmp {
                let key = (p.px.round() as i64, p.pz.round() as i64);
                // Only accept each portal from the canonical L0 tile owning its destination or
                // take deterministic max across overlapping L0 tiles.
                by_pos
                    .entry(key)
                    .and_modify(|e| {
                        if p.q_in > e.q_in {
                            *e = p;
                        }
                    })
                    .or_insert(p);
            }
        }
        let mut out: Vec<L1SeamPortal> = by_pos.into_values().collect();
        out.sort_by_key(|p| (p.px.round() as i64, p.pz.round() as i64));
        out
    }

    /// Returns `true` if L1 tile `(l1_tx, l1_tz)` is marked wet by its canonical owning L0 tile.
    #[inline]
    fn is_l1_tile_wet(&self, l1_tx: i32, l1_tz: i32) -> bool {
        let l0_tx = l1_tx.div_euclid(L1_PER_L0_AXIS as i32);
        let l0_tz = l1_tz.div_euclid(L1_PER_L0_AXIS as i32);
        let lx = l1_tx.rem_euclid(L1_PER_L0_AXIS as i32) as usize;
        let ly = l1_tz.rem_euclid(L1_PER_L0_AXIS as i32) as usize;
        for &((ktx, ktz), ref tile) in &self.tiles {
            if ktx == l0_tx && ktz == l0_tz {
                return tile.is_l1_wet(lx, ly);
            }
        }
        true
    }

    /// Collects deduplicated canonical L0 Priority-Flood mega-lakes overlapping `[x0, x1] × [z0, z1]`.
    fn collect_mega_lakes(&self, x0: f64, x1: f64, z0: f64, z1: f64) -> Vec<MacroLakeRecord> {
        let mut by_id: HashMap<u64, MacroLakeRecord> = HashMap::new();
        for &(_, ref tile) in &self.tiles {
            for ml in tile.mega_lakes_overlapping(x0, x1, z0, z1) {
                by_id.entry(ml.id).or_insert(ml);
            }
        }
        let mut out: Vec<MacroLakeRecord> = by_id.into_values().collect();
        out.sort_by_key(|ml| ml.id);
        out
    }

    /// Collects deduplicated canonical coastal `MouthRecord`s overlapping `[x0, x1] × [z0, z1]`.
    fn collect_mouths(&self, x0: f64, x1: f64, z0: f64, z1: f64) -> Vec<MouthRecord> {
        let mut by_key: HashMap<(i64, i64), MouthRecord> = HashMap::new();
        for &(_, ref tile) in &self.tiles {
            for m in tile.mouths_overlapping(x0, x1, z0, z1) {
                by_key
                    .entry((m.mouth_ix, m.mouth_iz))
                    .and_modify(|e| {
                        if m.spec.discharge > e.spec.discharge {
                            *e = m.clone();
                        }
                    })
                    .or_insert(m);
            }
        }
        let mut out: Vec<MouthRecord> = by_key.into_values().collect();
        out.sort_by_key(|m| (m.mouth_ix, m.mouth_iz));
        out
    }
}

fn build_fine_route_tile_from_arrays<GL0, F>(
    l1_tx: i32,
    l1_tz: i32,
    gx0: i64,
    gz0: i64,
    seed: u64,
    config: Tier0Config,
    elev: Vec<f64>,
    rainfall: Vec<f64>,
    hardness: Vec<f64>,
    raw_cenotes: Vec<CenoteSpec>,
    l0_own: &Arc<MacroBasinTile>,
    get_l0: &GL0,
    sample_fn: F,
    auth: Option<&dyn L1Authority>,
) -> L1Build
where
    GL0: Fn(i32, i32) -> Arc<MacroBasinTile>,
    F: Fn(f64, f64) -> (f64, f64, f64),
{
    let x_min = f64::from(l1_tx) * L1_TILE_SIZE_M;
    let x_max = x_min + L1_TILE_SIZE_M;
    let z_min = f64::from(l1_tz) * L1_TILE_SIZE_M;
    let z_max = z_min + L1_TILE_SIZE_M;
    let dom_x0 = (gx0 as f64) * f64::from(L1_STRIDE_M);
    let dom_x1 = dom_x0 + (L1_GRID_N as f64) * f64::from(L1_STRIDE_M);
    let dom_z0 = (gz0 as f64) * f64::from(L1_STRIDE_M);
    let dom_z1 = dom_z0 + (L1_GRID_N as f64) * f64::from(L1_STRIDE_M);

    let n = L1_GRID_N * L1_GRID_N;
    let stride_f = f64::from(L1_STRIDE_M);
    let shore_level = config.sea_level - 1.0;

    // 1. Canonical L0 window (1 tile interior, up to 4 on L0 borders) -> exact L0/L1 seam invariance
    let l0_win = CanonicalL0Window::new(dom_x0, dom_x1, dom_z0, dom_z1, l0_own, get_l0);
    let mouths = l0_win.collect_mouths(x_min - 64.0, x_max + 64.0, z_min - 64.0, z_max + 64.0);
    let portals = l0_win.collect_portals(dom_x0, dom_x1, dom_z0, dom_z1);
    let mega_lakes = l0_win.collect_mega_lakes(dom_x0, dom_x1, dom_z0, dom_z1);

    // 2a. Exact Real-Terrain Priority-Flood Lake Contours & Spill-Point Saddles (L0 mega-lakes + L1 4 m)
    //     Runs directly on unmodified F18 `elev` (zero routing wobble) so every lake surface is
    //     locked to the exact topographic rim saddle (0 perched lakes, 0 quarry walls, 0.000 m seams).
    let l1_lake_extract = extract_l1_lake_masks(
        gx0,
        gz0,
        &elev,
        &mega_lakes,
        &mouths,
        &l0_win,
        config,
        seed,
    );
    let lake_masks = l1_lake_extract.patches;
    let mut lakes = l1_lake_extract.meta_lakes;
    let is_lake_node = l1_lake_extract.is_lake_node;
    let lake_spill_of_cell = l1_lake_extract.lake_spill_of_cell;
    let lake_outlet_info = l1_lake_extract.lake_outlet_info;
    let lake_outlets = l1_lake_extract.outlets;
    let exact_spill_z = l1_lake_extract.exact_spill_z;
    let exact_spill_cell = l1_lake_extract.exact_spill_cell;

    // Disable routing valley wobble inside lake basins, along their immediate rims, and around
    // each lake's exact spill-point saddle so Priority-Flood + Garbrecht-Martz routes outflow
    // cleanly out of `(sx, sz)`!
    let mut no_wobble = vec![false; n];
    for r in 1..(L1_GRID_N - 1) {
        let row = r * L1_GRID_N;
        for c in 1..(L1_GRID_N - 1) {
            let u = row + c;
            if is_lake_node[u] {
                no_wobble[u] = true;
                for &(dc, dr, _, _) in &D8_OFFSETS {
                    let v = ((r as isize + dr) as usize) * L1_GRID_N + ((c as isize + dc) as usize);
                    no_wobble[v] = true;
                }
            }
        }
    }
    for out in &lake_outlets {
        if let Some(su) = out.saddle_u {
            let sr = su / L1_GRID_N;
            let sc = su % L1_GRID_N;
            let r0 = sr.saturating_sub(2);
            let r1 = (sr + 2).min(L1_GRID_N - 1);
            let c0 = sc.saturating_sub(2);
            let c1 = (sc + 2).min(L1_GRID_N - 1);
            for rr in r0..=r1 {
                for cc in c0..=c1 {
                    no_wobble[rr * L1_GRID_N + cc] = true;
                }
            }
        }
    }

    // Subtle world-invariant macro drainage guidance strictly on flat coastal plains so flat
    // terrain wider than 256 m drains smoothly toward the real ocean with 0.000 m seam error.
    let mut flat_bias = vec![0.0f64; n];
    for r in 0..L1_GRID_N {
        let wz = (gz0 + r as i64) as f64 * stride_f;
        let row = r * L1_GRID_N;
        for c in 0..L1_GRID_N {
            let idx = row + c;
            if elev[idx] > shore_level && !no_wobble[idx] {
                let wx = (gx0 + c as i64) as f64 * stride_f;
                let l0_wz = l0_win.water_z_bilinear(wx, wz);
                flat_bias[idx] = 0.03 * ((l0_wz - config.sea_level).clamp(0.0, 12.0) / 12.0);
            }
        }
    }

    // 2a-ii. Stream-power L0 macro valley pre-incision into the L1 routing DEM (pure world-coord
    //        deterministic function of L0 alone -> 0.000000 m L1 seams!). Captures flanking sheet
    //        flow on smooth desert slopes into branching dendritic wadis instead of parallel combs.
    //        Unmodified F18 `elev` is preserved intact for Priority-Flood depressions & grounding.
    let l0_q_river = config.q_river_threshold * L0_RIVER_Q_SCALE;
    let l0_stride_f = f64::from(L0_STRIDE_M);
    let mut route_elev = elev.clone();
    {
        let mut dz_val = vec![0.0f64; n];
        let mut any_dz = false;
        let l0_gx_lo = gx0.div_euclid(16) - 2;
        let l0_gx_hi = (gx0 + L1_GRID_N as i64 - 1).div_euclid(16) + 2;
        let l0_gz_lo = gz0.div_euclid(16) - 2;
        let l0_gz_hi = (gz0 + L1_GRID_N as i64 - 1).div_euclid(16) + 2;
        for l0_gz in l0_gz_lo..=l0_gz_hi {
            for l0_gx in l0_gx_lo..=l0_gx_hi {
                let Some((q_l0, slope_l0, pgx, pgz)) = l0_win.sample_l0_edge(l0_gx, l0_gz) else {
                    continue;
                };
                if q_l0 < l0_q_river * 0.50 {
                    continue;
                }
                let a_ratio = (q_l0 / l0_q_river).max(0.0);
                let s_l0 = slope_l0.max(0.002);
                let depth = (1.1 * a_ratio.powf(0.45) * s_l0.powf(0.35)).min(1.8);
                let w_val = (36.0 * a_ratio.powf(0.45)).clamp(24.0, 96.0);
                let inv_w2 = 1.0 / (w_val * w_val);

                let x0 = l0_gx as f64 * l0_stride_f;
                let z0 = l0_gz as f64 * l0_stride_f;
                let x1 = pgx as f64 * l0_stride_f;
                let z1 = pgz as f64 * l0_stride_f;
                let vx = x1 - x0;
                let vz = z1 - z0;
                let inv_len2 = 1.0 / (vx * vx + vz * vz).max(1.0);

                let c_lo = (((x0.min(x1) - w_val) / stride_f).floor() as i64 - gx0)
                    .clamp(0, (L1_GRID_N - 1) as i64) as usize;
                let c_hi = (((x0.max(x1) + w_val) / stride_f).ceil() as i64 - gx0)
                    .clamp(0, (L1_GRID_N - 1) as i64) as usize;
                let r_lo = (((z0.min(z1) - w_val) / stride_f).floor() as i64 - gz0)
                    .clamp(0, (L1_GRID_N - 1) as i64) as usize;
                let r_hi = (((z0.max(z1) + w_val) / stride_f).ceil() as i64 - gz0)
                    .clamp(0, (L1_GRID_N - 1) as i64) as usize;

                for r in r_lo..=r_hi {
                    let wz = (gz0 + r as i64) as f64 * stride_f;
                    let dz_s = wz - z0;
                    let row = r * L1_GRID_N;
                    for c in c_lo..=c_hi {
                        let idx = row + c;
                        if hardness[idx] >= 0.62 || no_wobble[idx] {
                            continue;
                        }
                        let wx = (gx0 + c as i64) as f64 * stride_f;
                        let dx_s = wx - x0;
                        let t_seg = ((dx_s * vx + dz_s * vz) * inv_len2).clamp(0.0, 1.0);
                        let dx = dx_s - t_seg * vx;
                        let dz = dz_s - t_seg * vz;
                        let r2 = (dx * dx + dz * dz) * inv_w2;
                        if r2 < 1.0 {
                            let phi = (1.0 - r2) * (1.0 - r2);
                            let d_inc = depth * phi;
                            if d_inc > dz_val[idx] {
                                dz_val[idx] = d_inc;
                                any_dz = true;
                            }
                        }
                    }
                }
            }
        }
        if any_dz {
            for idx in 0..n {
                if dz_val[idx] > 0.0 && elev[idx] > shore_level {
                    // Soft alluvial/sand slopes get full L0 valley capture; hard rocky mountain
                    // gorges preserve their exact 4 m F18 bedrock thalwegs.
                    let soft_w = 1.0 - smoothstep(0.38, 0.62, hardness[idx]);
                    let d_eff = dz_val[idx] * soft_w;
                    if d_eff > 1e-4 {
                        route_elev[idx] = (elev[idx] - d_eff).max(shore_level + 0.05);
                    }
                }
            }
        }
    }

    // 2b. Barnes (2014) Priority-Flood + Garbrecht & Martz (1997) Dual-Gradient Flat Routing at 4 m
    let mut sol = solve_priority_flood_garbrecht_martz(
        L1_GRID_N,
        L1_GRID_N,
        gx0,
        gz0,
        stride_f,
        config.sea_level,
        seed,
        &route_elev,
        Some(&flat_bias),
        Some(&no_wobble),
    );
    // Guarantee every lake spill-point saddle routes strictly OUT of its lake (never back inside)
    for out in &lake_outlets {
        if let Some(su) = out.saddle_u {
            let p = sol.parent[su];
            let points_into_lake = p < 0 || is_lake_node[p as usize];
            if points_into_lake {
                let sr = su / L1_GRID_N;
                let sc = su % L1_GRID_N;
                let mut best_v = -1i32;
                let mut best_wz = f64::INFINITY;
                let mut best_d = stride_f;
                let mut best_h = u32::MAX;
                for &(dc, dr, _, dscale) in &D8_OFFSETS {
                    let nr = sr as isize + dr;
                    let nc = sc as isize + dc;
                    if nr < 0 || nc < 0 || nr >= L1_GRID_N as isize || nc >= L1_GRID_N as isize {
                        continue;
                    }
                    let v = (nr as usize) * L1_GRID_N + (nc as usize);
                    if is_lake_node[v] {
                        continue;
                    }
                    let wz_v = sol.water_z[v];
                    let ch = world_cell_hash_u32(gx0 + nc as i64, gz0 + nr as i64, seed);
                    if wz_v < best_wz - 1e-6 || ((wz_v - best_wz).abs() <= 1e-6 && ch < best_h) {
                        best_wz = wz_v;
                        best_h = ch;
                        best_v = v as i32;
                        best_d = stride_f * dscale;
                    }
                }
                if best_v >= 0 {
                    sol.parent[su] = best_v;
                    sol.dist_p[su] = best_d;
                }
            }
        }
    }

    // 3. Local Fine-Scale Flow Accumulation (K_FINE_HOPS = 28 -> 112 m)
    let cell_area = stride_f * stride_f; // 16 m^2
    let mut valid_p = vec![false; n];
    for u in 0..n {
        if sol.parent[u] >= 0 && elev[u] > shore_level {
            valid_p[u] = true;
        }
    }

    let q_local: Vec<f64> = (0..n).map(|u| rainfall[u] * cell_area).collect();
    let mut q_fine = q_local.clone();
    let mut cur_q = q_local;
    let mut nxt_q = vec![0.0f64; n];
    for _ in 0..K_FINE_HOPS {
        nxt_q.fill(0.0);
        for u in 0..n {
            if valid_p[u] && cur_q[u] > 0.0 {
                nxt_q[sol.parent[u] as usize] += cur_q[u];
            }
        }
        for u in 0..n {
            q_fine[u] += nxt_q[u];
        }
        std::mem::swap(&mut cur_q, &mut nxt_q);
    }

    // Fine sediment flux (K_FINE_HOPS)
    let mut qs_fine = vec![0.0f64; n];
    let mut retain_arr = vec![0.995f64; n];
    let mut cur_qs = vec![0.0f64; n];
    for u in 0..n {
        let ret = if sol.is_depression[u] {
            0.22
        } else if sol.slope[u] < 0.01 {
            0.96
        } else {
            0.995
        };
        retain_arr[u] = ret;
        if valid_p[u] {
            let sp = q_fine[u].max(1.0).sqrt() * sol.slope[u];
            let erod = (1.15 - hardness[u]).max(0.15);
            cur_qs[u] = 0.095 * erod * sp * sol.dist_p[u] * ret;
        }
    }
    let mut nxt_qs = vec![0.0f64; n];
    for _ in 0..K_FINE_HOPS {
        nxt_qs.fill(0.0);
        for u in 0..n {
            if valid_p[u] && cur_qs[u] > 0.0 {
                nxt_qs[sol.parent[u] as usize] += cur_qs[u];
            }
        }
        for u in 0..n {
            qs_fine[u] += nxt_qs[u];
            cur_qs[u] = nxt_qs[u] * retain_arr[u];
        }
    }

    // 4–6. River decisions (L0 injection, macro lines, river mask).
    //   - The tile's own phase (`L1TileLocal`): 4a picks for every active L0 block in the window,
    //     rivers from its own window only. It is what neighbours read.
    //   - The tile's graph (cross-tile L1 river authority): every block's pick is the one made by
    //     the tile that owns the block (its core), and every river that enters the window from
    //     outside is seeded where it enters. Both are owner decisions, so neighbouring tiles agree
    //     on which line carries an L0 river and where a river is, whatever each window can see.
    let l1_q_river = config.q_river_threshold * 2.5;
    let ctx = RiverCtx {
        gx0,
        gz0,
        seed,
        config,
        stride_f,
        shore_level,
        l0_q_river,
        l1_q_river,
        elev: &elev,
        rainfall: &rainfall,
        hardness: &hardness,
        sol: &sol,
        parent: &sol.parent,
        dist_p: &sol.dist_p,
        valid_p: &valid_p,
        q_fine: &q_fine,
        qs_fine: &qs_fine,
        is_lake_node: &is_lake_node,
        lake_outlets: &lake_outlets,
    };
    let portal_inj = snap_portals(&ctx, &portals);
    let own_picks = block_picks(&ctx, &l0_win);
    let own_inj: Vec<(usize, f64, f64)> = own_picks.iter().map(|p| (p.u, p.q, p.qs)).collect();
    let local_rv = route_rivers(&ctx, &own_inj, &portal_inj, &[]);
    let local = L1TileLocal::from_run(l1_tx, l1_tz, gx0, gz0, &own_picks, &local_rv, &sol.parent, &elev, &is_lake_node, shore_level);
    let Some(auth) = auth else {
        return L1Build { local: Arc::new(local), graph: None };
    };
    let local = auth.offer_local(l1_tx, l1_tz, local);
    let mut auth_inj: Vec<(usize, f64, f64)> = Vec::with_capacity(own_picks.len());
    for (bgx, bgz) in active_window_blocks(gx0, gz0, &l0_win) {
        let (otx, otz) = (bgx.div_euclid(L1_BLOCKS_PER_TILE), bgz.div_euclid(L1_BLOCKS_PER_TILE));
        let pick = if (otx, otz) == (i64::from(l1_tx), i64::from(l1_tz)) {
            local.core_pick(bgx, bgz)
        } else {
            auth.tile_local(otx as i32, otz as i32).core_pick(bgx, bgz)
        };
        if let Some(p) = pick {
            let u = ((p.cgz - gz0) as usize) * L1_GRID_N + (p.cgx - gx0) as usize;
            auth_inj.push((u, p.q, p.qs));
        }
    }
    let inflow = ring_inflows(auth, gx0, gz0, &elev, &is_lake_node, shore_level);
    // Single-authority routing: every halo cell drains as the tile that owns it routes it, so an
    // owner-seeded inflow continues exactly as its owner routes it (spot B), and any cell drains
    // the same way in every window that contains it. The core keeps this window's routing.
    let (g_parent, g_dist) = owner_routed_halo(auth, l1_tx, l1_tz, gx0, gz0, stride_f, &sol.parent, &sol.dist_p);
    let g_valid: Vec<bool> = (0..n).map(|u| g_parent[u] >= 0 && elev[u] > shore_level).collect();
    let g_ctx = RiverCtx { parent: &g_parent, dist_p: &g_dist, valid_p: &g_valid, ..ctx };
    let rv = route_rivers(&g_ctx, &auth_inj, &portal_inj, &inflow);
    sol.parent = rv.parent;
    sol.dist_p = rv.dist_p;
    let discharge = rv.discharge;
    let sediment = rv.sediment;
    let is_river = rv.is_river;

    // 6b. Invariant 1 — Unified Barnes Priority-Flood Water-Level Field W_pf(x, z) for ALL
    //     Hydrated Depressions (NO area threshold: 1-cell river pools to mega-lakes!).
    let mut hydrated_pf_wz = lake_spill_of_cell.clone();
    {
        let mut dep_vis = vec![false; n];
        let mut comp_buf = Vec::with_capacity(64);
        let mut stack_buf = Vec::with_capacity(64);
        for start in 0..n {
            if dep_vis[start] || hydrated_pf_wz[start].is_finite() {
                continue;
            }
            let sz = exact_spill_z[start];
            let sc = exact_spill_cell[start];
            if sc < 0 || sz <= config.sea_level + 0.05 || elev[start] >= sz - 0.05 {
                continue;
            }
            dep_vis[start] = true;
            comp_buf.clear();
            stack_buf.clear();
            stack_buf.push(start);
            let mut hydrated = false;
            let mut touches_outer = false;
            while let Some(u) = stack_buf.pop() {
                comp_buf.push(u);
                let ur = u / L1_GRID_N;
                let uc = u % L1_GRID_N;
                if ur < 2 || ur >= L1_GRID_N - 2 || uc < 2 || uc >= L1_GRID_N - 2 {
                    touches_outer = true;
                }
                if is_river[u] || is_lake_node[u] {
                    hydrated = true;
                }
                for &(dc, dr, _, _) in &D8_OFFSETS {
                    let nr = ur as isize + dr;
                    let nc = uc as isize + dc;
                    if nr < 0 || nc < 0 || nr >= L1_GRID_N as isize || nc >= L1_GRID_N as isize {
                        continue;
                    }
                    let v = (nr as usize) * L1_GRID_N + (nc as usize);
                    if is_river[v] || is_lake_node[v] {
                        hydrated = true;
                    }
                    if !dep_vis[v] && exact_spill_cell[v] == sc && elev[v] < sz - 0.05 {
                        dep_vis[v] = true;
                        stack_buf.push(v);
                    }
                }
            }
            if hydrated && !touches_outer {
                for &u in &comp_buf {
                    hydrated_pf_wz[u] = sz;
                }
            }
        }
    }
    const DEP_PAD: usize = 4; // 16 m margin around 512 m core for PAD=4 chunks & quad lookup

    let dep_water = {
        let r_lo = L1_HALO_CELLS - DEP_PAD;
        let c_lo = L1_HALO_CELLS - DEP_PAD;
        let side = L1_CORE_CELLS + 2 * DEP_PAD;
        let mut grid = vec![f32::NAN; side * side];
        let mut any_finite = false;
        let mut min_c = side as u16;
        let mut max_c = 0u16;
        let mut min_r = side as u16;
        let mut max_r = 0u16;
        for dr in 0..side {
            let src_row = (r_lo + dr) * L1_GRID_N + c_lo;
            let dst_row = dr * side;
            for dc in 0..side {
                let wz = hydrated_pf_wz[src_row + dc];
                if wz.is_finite() {
                    grid[dst_row + dc] = wz as f32;
                    any_finite = true;
                    min_c = min_c.min(dc as u16);
                    max_c = max_c.max(dc as u16);
                    min_r = min_r.min(dr as u16);
                    max_r = max_r.max(dr as u16);
                }
            }
        }
        if any_finite {
            // Assign world-invariant body IDs and extract full-halo 4 m perimeter rims for EVERY
            // connected standing water body (mega-lakes, L1 lake masks, and hydrated depressions).
            let mut preset_id = vec![0u64; n];
            for lm in &lake_masks {
                let lw = usize::from(lm.width);
                let lh = usize::from(lm.height);
                for r in 0..lh {
                    let gr_i = lm.gz0 + r as i64 - gz0;
                    if gr_i < 0 || gr_i >= L1_GRID_N as i64 {
                        continue;
                    }
                    let gr = gr_i as usize;
                    for c in 0..lw {
                        if !lm.mask_spill_z[r * lw + c].is_finite() {
                            continue;
                        }
                        let gc_i = lm.gx0 + c as i64 - gx0;
                        if gc_i >= 0 && gc_i < L1_GRID_N as i64 {
                            preset_id[gr * L1_GRID_N + gc_i as usize] = lm.id;
                        }
                    }
                }
            }

            let mut body_idx = vec![0u16; side * side];
            let mut bodies: Vec<StandingWaterBody> = Vec::new();
            let mut comp_vis = vec![false; n];
            let mut rim_mark = vec![0u32; n];
            let mut rim_epoch = 0u32;
            let mut comp_buf = Vec::with_capacity(64);
            let mut stack_buf = Vec::with_capacity(64);
            let r_hi = r_lo + side;
            let c_hi = c_lo + side;

            for start in 0..n {
                if comp_vis[start] || !hydrated_pf_wz[start].is_finite() {
                    continue;
                }
                let wz0 = hydrated_pf_wz[start];
                comp_vis[start] = true;
                comp_buf.clear();
                stack_buf.clear();
                stack_buf.push(start);
                let mut touches_dep = false;
                let mut min_gx = i64::MAX;
                let mut min_gz = i64::MAX;
                let mut body_preset_id = 0u64;

                while let Some(u) = stack_buf.pop() {
                    comp_buf.push(u);
                    let ur = u / L1_GRID_N;
                    let uc = u % L1_GRID_N;
                    if ur >= r_lo && ur < r_hi && uc >= c_lo && uc < c_hi {
                        touches_dep = true;
                    }
                    let pid = preset_id[u];
                    if pid != 0 && (body_preset_id == 0 || pid < body_preset_id) {
                        body_preset_id = pid;
                    }
                    let gx = gx0 + uc as i64;
                    let gz = gz0 + ur as i64;
                    if gx < min_gx || (gx == min_gx && gz < min_gz) {
                        min_gx = gx;
                        min_gz = gz;
                    }
                    for &(dc, dr, _, _) in &D8_OFFSETS {
                        let nr = ur as isize + dr;
                        let nc = uc as isize + dc;
                        if nr < 0
                            || nc < 0
                            || nr >= L1_GRID_N as isize
                            || nc >= L1_GRID_N as isize
                        {
                            continue;
                        }
                        let v = (nr as usize) * L1_GRID_N + (nc as usize);
                        if !comp_vis[v]
                            && hydrated_pf_wz[v].is_finite()
                            && (hydrated_pf_wz[v] - wz0).abs() <= 1e-3
                        {
                            comp_vis[v] = true;
                            stack_buf.push(v);
                        }
                    }
                }

                if !touches_dep || bodies.len() >= usize::from(u16::MAX) {
                    continue;
                }

                let id = if body_preset_id != 0 {
                    body_preset_id
                } else {
                    mix64(
                        seed ^ (min_gx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
                            ^ (min_gz as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9)
                            ^ 0x4445_5057_0000_0001,
                    )
                };

                rim_epoch = rim_epoch.wrapping_add(1);
                if rim_epoch == 0 {
                    rim_mark.fill(0);
                    rim_epoch = 1;
                }
                for &u in &comp_buf {
                    rim_mark[u] = rim_epoch;
                }
                let mut rim = Vec::new();
                for &u in &comp_buf {
                    let ur = u / L1_GRID_N;
                    let uc = u % L1_GRID_N;
                    for (dc, dr) in [(1isize, 0isize), (-1, 0), (0, 1), (0, -1)] {
                        let nr = ur as isize + dr;
                        let nc = uc as isize + dc;
                        if nr < 0
                            || nc < 0
                            || nr >= L1_GRID_N as isize
                            || nc >= L1_GRID_N as isize
                        {
                            continue;
                        }
                        let v = (nr as usize) * L1_GRID_N + (nc as usize);
                        if rim_mark[v] == rim_epoch || hydrated_pf_wz[v].is_finite() {
                            continue;
                        }
                        rim_mark[v] = rim_epoch;
                        let rx = (gx0 + nc as i64) as i32 * L1_STRIDE_M;
                        let rz = (gz0 + nr as i64) as i32 * L1_STRIDE_M;
                        rim.push((rx, rz));
                    }
                }
                if rim.is_empty() {
                    // Fallback if completely bordered by other standing water bodies
                    for &u in &comp_buf {
                        let ur = u / L1_GRID_N;
                        let uc = u % L1_GRID_N;
                        for (dc, dr) in [(1isize, 0isize), (-1, 0), (0, 1), (0, -1)] {
                            let nr = ur as isize + dr;
                            let nc = uc as isize + dc;
                            if nr < 0
                                || nc < 0
                                || nr >= L1_GRID_N as isize
                                || nc >= L1_GRID_N as isize
                            {
                                continue;
                            }
                            let v = (nr as usize) * L1_GRID_N + (nc as usize);
                            if rim_mark[v] == rim_epoch {
                                continue;
                            }
                            rim_mark[v] = rim_epoch;
                            let rx = (gx0 + nc as i64) as i32 * L1_STRIDE_M;
                            let rz = (gz0 + nr as i64) as i32 * L1_STRIDE_M;
                            rim.push((rx, rz));
                        }
                    }
                }
                rim.sort_unstable_by_key(|&(rx, rz)| (rz, rx));

                bodies.push(StandingWaterBody {
                    id,
                    water_z: wz0 as f32,
                    rim,
                });
                let b_idx = bodies.len() as u16;
                for &u in &comp_buf {
                    let ur = u / L1_GRID_N;
                    let uc = u % L1_GRID_N;
                    if ur >= r_lo && ur < r_hi && uc >= c_lo && uc < c_hi {
                        body_idx[(ur - r_lo) * side + (uc - c_lo)] = b_idx;
                    }
                }
            }

            DepressionWaterField {
                gx0: gx0 + c_lo as i64,
                gz0: gz0 + r_lo as i64,
                width: side as u16,
                height: side as u16,
                stride_m: L1_STRIDE_M as f32,
                min_c,
                max_c,
                min_r,
                max_r,
                water_z: grid,
                body_idx,
                bodies,
            }
        } else {
            DepressionWaterField::default()
        }
    };

    // 7. Smooth Local Slope (over 6-cell = ~24 m downstream window) & Reach Classification
    let mut smooth_slope = vec![0.0f64; n];
    let mut regime = vec![ReachKind::None; n];
    for u in 0..n {
        if is_lake_node[u] {
            regime[u] = ReachKind::Lake;
            continue;
        }
        if !is_river[u] {
            continue;
        }
        let mut curr = u;
        let mut d_sum = 0.0f64;
        for _ in 0..6 {
            let p = sol.parent[curr];
            if p < 0 {
                break;
            }
            d_sum += sol.dist_p[curr];
            curr = p as usize;
            if elev[curr] <= shore_level {
                break;
            }
        }
        let s_u = if d_sum > 1.0 {
            ((sol.water_z[u] - sol.water_z[curr]).max(0.0)) / d_sum
        } else {
            sol.slope[u]
        };
        smooth_slope[u] = s_u;

        let p = sol.parent[u];
        if p < 0 {
            continue;
        }
        let pu = p as usize;
        let dist_to_sea_z = sol.water_z[u] - config.sea_level;
        let sed_ratio = sediment[u] / discharge[u].powf(0.78).max(1.0);

        if elev[pu] <= shore_level || dist_to_sea_z < 3.2 {
            regime[u] = ReachKind::CoastalMouth;
        } else if s_u > 0.045 || (hardness[u] > 0.55 && s_u > 0.028) {
            regime[u] = ReachKind::AlpineGorge;
        } else if s_u > 0.012 && s_u <= 0.045 && (sed_ratio > 0.12 || hardness[u] < 0.45) {
            regime[u] = ReachKind::Braided;
        } else if s_u < 0.015 {
            regime[u] = ReachKind::Meander;
        } else {
            regime[u] = ReachKind::AlpineGorge;
        }
    }

    // Fast bilinear lookup on L1's already-sampled 4 m real F18 grid (falls back to `sample_fn`
    // only outside the 1024×1024 m domain) — zero redundant KeenisField calls & 100% world-invariant!
    let sample_fast = |wx: f64, wz: f64| -> (f64, f64, f64) {
        let fx = wx / stride_f - gx0 as f64;
        let fz = wz / stride_f - gz0 as f64;
        if fx >= 0.0
            && fz >= 0.0
            && fx < (L1_GRID_N - 1) as f64
            && fz < (L1_GRID_N - 1) as f64
        {
            let c0 = fx.floor() as usize;
            let r0 = fz.floor() as usize;
            let tx = fx - c0 as f64;
            let tz = fz - r0 as f64;
            let i00 = r0 * L1_GRID_N + c0;
            let i10 = i00 + 1;
            let i01 = i00 + L1_GRID_N;
            let i11 = i01 + 1;
            let e = (elev[i00] + tx * (elev[i10] - elev[i00])) * (1.0 - tz)
                + (elev[i01] + tx * (elev[i11] - elev[i01])) * tz;
            let rn = (rainfall[i00] + tx * (rainfall[i10] - rainfall[i00])) * (1.0 - tz)
                + (rainfall[i01] + tx * (rainfall[i11] - rainfall[i01])) * tz;
            let hd = (hardness[i00] + tx * (hardness[i10] - hardness[i00])) * (1.0 - tz)
                + (hardness[i01] + tx * (hardness[i11] - hardness[i01])) * tz;
            (e, rn, hd)
        } else {
            sample_fn(wx, wz)
        }
    };

    // 8. Heavy-Light Chain Extraction, Acute Confluence Enforcement, Restrained Catmull-Rom
    //    Smoothing, Leopold-Maddock Hydraulic Geometry, Waterfalls & Braids
    let (chains, mut waterfalls, braids) = extract_l1_chains_and_features(
        gx0,
        gz0,
        &elev,
        &sol.water_z,
        &sol.parent,
        &discharge,
        &sediment,
        &smooth_slope,
        &regime,
        &is_river,
        &is_lake_node,
        &hydrated_pf_wz,
        &lake_outlet_info,
        &mouths,
        l1_q_river,
        config,
        seed,
        &sample_fast,
    );

    // 9. Non-River Specialist Suite: Oxbow Lakes along meandering reaches + Cenote Filtering
    let sea_f32 = config.sea_level as f32;
    let mut seen_lake_ids: HashSet<u64> = lakes.iter().map(|l| l.id).collect();

    for ch in &chains {
        if ch.pts_x.len() < 8 {
            continue;
        }
        let mut s = 0usize;
        while s + 4 < ch.pts_x.len() {
            if ch.regimes[s] == ReachKind::Meander {
                let start = s;
                while s + 1 < ch.pts_x.len() && ch.regimes[s + 1] == ReachKind::Meander {
                    s += 1;
                }
                if s > start + 4 {
                    let wy_ref = 0.5 * (ch.water_y[start] + ch.water_y[s]);
                    let oxbows = detect_oxbows_along_reach(
                        ch.pts_x[start],
                        ch.pts_z[start],
                        ch.pts_x[s],
                        ch.pts_z[s],
                        sea_f32,
                        seed,
                        |wx, wz| {
                            let (e0, _, _) = sample_fn(wx, wz);
                            let (ex, _, _) = sample_fn(wx + 8.0, wz);
                            let (ez, _, _) = sample_fn(wx, wz + 8.0);
                            let sl = ((ex - e0).hypot(ez - e0) / 8.0) as f32;
                            let hand = (e0 - wy_ref).max(0.0) as f32;
                            (e0 as f32, hand, sl)
                        },
                    );
                    for ox in oxbows {
                        let ox_outer_r = ox.radius_x * 1.18 + ox.radius_z + 10.0;
                        let overlaps_oxbow = lakes.iter().any(|ex| {
                            ex.kind == LakeKind::Oxbow && {
                                let dx = ex.cx - ox.cx;
                                let dz = ex.cz - ox.cz;
                                let lim = 1.45
                                    * (ex.radius_x.max(ex.radius_z) + ox.radius_x.max(ox.radius_z))
                                    + 16.0;
                                dx * dx + dz * dz < lim * lim
                            }
                        });
                        let overlaps_pf_lake = lake_masks
                            .iter()
                            .any(|lm| lm.is_near_wet(ox.cx, ox.cz, ox_outer_r + 12.0));
                        let overlaps_braid = braids
                            .iter()
                            .any(|br| dist_to_braid_corridor(br, ox.cx, ox.cz) < ox_outer_r + 12.0);
                        let overlaps_river = chains.iter().any(|rch| {
                            for seg in 0..rch.pts_x.len().saturating_sub(1) {
                                let vx = rch.pts_x[seg + 1] - rch.pts_x[seg];
                                let vz = rch.pts_z[seg + 1] - rch.pts_z[seg];
                                let len2 = vx * vx + vz * vz;
                                let u = if len2 > 1e-6 {
                                    (((ox.cx - rch.pts_x[seg]) * vx
                                        + (ox.cz - rch.pts_z[seg]) * vz)
                                        / len2)
                                        .clamp(0.0, 1.0)
                                } else {
                                    0.0
                                };
                                let px = rch.pts_x[seg] + u * vx;
                                let pz = rch.pts_z[seg] + u * vz;
                                let dist = (ox.cx - px).hypot(ox.cz - pz);
                                let ch_hw = rch.half_width[seg].max(rch.half_width[seg + 1]);
                                if dist < ox_outer_r + ch_hw + 6.0 {
                                    return true;
                                }
                            }
                            false
                        });
                        if !overlaps_oxbow
                            && !overlaps_pf_lake
                            && !overlaps_braid
                            && !overlaps_river
                            && seen_lake_ids.insert(ox.id)
                        {
                            lakes.push(ox);
                        }
                    }
                }
            }
            s += 1;
        }
    }

    // Suppress any LakeBasin (Oxbow) inside any DeltaMouth fan radius * 1.35
    lakes.retain(|lk| {
        !mouths.iter().any(|m| {
            if !m.is_delta {
                return false;
            }
            let fan_r = m.spec.fan_radius_u.max(m.spec.fan_radius_v) * 1.35;
            let d = (lk.cx - m.spec.world_x).hypot(lk.cz - m.spec.world_z);
            d < fan_r + lk.radius_x.max(lk.radius_z)
        })
    });

    // Suppress any waterfall directly colliding with an active BraidCorridor, LakeMask, or Oxbow
    waterfalls.retain(|wf| {
        let near_braid = braids
            .iter()
            .any(|br| dist_to_braid_corridor(br, wf.lip_x, wf.lip_z) < 24.0);
        let near_pf_lake = lake_masks
            .iter()
            .any(|lm| lm.is_near_wet(wf.lip_x, wf.lip_z, 18.0));
        let near_oxbow = lakes.iter().any(|lk| {
            lk.kind == LakeKind::Oxbow && {
                let d = (wf.lip_x - lk.cx).hypot(wf.lip_z - lk.cz);
                d < lk.radius_x.max(lk.radius_z) + 18.0
            }
        });
        !near_braid && !near_pf_lake && !near_oxbow
    });

    // Filter cenotes cleanly against lakes, braids, rivers, and deltas (keeping (3307, 6127) intact!)
    let cenotes: Vec<CenoteSpec> = raw_cenotes
        .into_iter()
        .filter(|cn| {
            let near_pf_lake = lake_masks
                .iter()
                .any(|lm| lm.is_near_wet(cn.cx, cn.cz, f64::from(cn.radius) + 8.0));
            let near_oxbow = lakes.iter().any(|ex| {
                ex.kind == LakeKind::Oxbow && {
                    let dx = ex.cx - cn.cx;
                    let dz = ex.cz - cn.cz;
                    let lim =
                        1.25 * (ex.radius_x.max(ex.radius_z) + f64::from(cn.radius)) + 8.0;
                    dx * dx + dz * dz < lim * lim
                }
            });
            let near_braid = braids.iter().any(|br| {
                dist_to_braid_corridor(br, cn.cx, cn.cz) < f64::from(cn.radius) + 8.0
            });
            let near_river = chains.iter().any(|ch| {
                let r_cn = f64::from(cn.radius);
                for s in 0..ch.pts_x.len().saturating_sub(1) {
                    let vx = ch.pts_x[s + 1] - ch.pts_x[s];
                    let vz = ch.pts_z[s + 1] - ch.pts_z[s];
                    let len2 = vx * vx + vz * vz;
                    let u = if len2 > 1e-6 {
                        (((cn.cx - ch.pts_x[s]) * vx + (cn.cz - ch.pts_z[s]) * vz) / len2)
                            .clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                    let px = ch.pts_x[s] + u * vx;
                    let pz = ch.pts_z[s] + u * vz;
                    let dist = (cn.cx - px).hypot(cn.cz - pz);
                    if dist < r_cn + ch.half_width[s].max(ch.half_width[s + 1]) + 4.0 {
                        return true;
                    }
                }
                false
            });
            let near_delta = mouths.iter().any(|m| {
                if !m.is_delta {
                    return false;
                }
                let fan_r = m.spec.fan_radius_u.max(m.spec.fan_radius_v) * 1.35;
                (cn.cx - m.spec.world_x).hypot(cn.cz - m.spec.world_z)
                    < fan_r + f64::from(cn.radius)
            });
            !near_pf_lake && !near_oxbow && !near_braid && !near_river && !near_delta
        })
        .collect();

    // 10. Build tight flat Tile-BVH covering the L1 core (+ margin for PAD=8 chunk borders)
    let bvh = build_l1_bvh(
        &chains,
        &lakes,
        &lake_masks,
        &mouths,
        &waterfalls,
        &braids,
        &cenotes,
        x_min,
        x_max,
        z_min,
        z_max,
    );

    let graph = SuperTileGraph {
        tile_x: l1_tx,
        tile_z: l1_tz,
        x_min,
        x_max,
        z_min,
        z_max,
        seed,
        config,
        // Drop the 65,536-cell routing grids so each cached L1 tile stays ~50-150 KB!
        ix: Vec::new(),
        iz: Vec::new(),
        px: Vec::new(),
        pz: Vec::new(),
        elev: Vec::new(),
        water_z: Vec::new(),
        spill_z: Vec::new(),
        parent: Vec::new(),
        cell_area: Vec::new(),
        discharge: Vec::new(),
        sediment: Vec::new(),
        slope: Vec::new(),
        regime: Vec::new(),
        nbr_offsets: Vec::new(),
        nbr_indices: Vec::new(),
        chains,
        lakes,
        mouths,
        waterfalls,
        braids,
        cenotes,
        dep_water,
        bvh,
    };
    L1Build { local, graph: Some(graph) }
}

/// L0 blocks (`64 × 64 m`, `16 × 16` L1 cells) per L1 tile core axis.
const L1_BLOCKS_PER_TILE: i64 = (L1_CORE_CELLS / 16) as i64;

/// One L0 block's 4a injection: the L1 cell `(cgx, cgz)` (global L1 cell indices; `u` in the
/// deciding tile's grid) that carries the block's macro discharge `q` / sediment `qs`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct BlockPick {
    bgx: i64,
    bgz: i64,
    cgx: i64,
    cgz: i64,
    u: usize,
    q: f64,
    qs: f64,
}

/// A tile's own river phase, decided from its own window only (no cross-tile input). Neighbours
/// read two things from it: the 4a picks of the blocks in its core (the owner decides them), and
/// its river mask and routing, which say whether a river leaves its window towards theirs.
#[derive(Debug)]
pub struct L1TileLocal {
    wet: bool,
    gx0: i64,
    gz0: i64,
    core_picks: Vec<BlockPick>,
    /// D8 receiver after step 4d (`-1` sink).
    parent: Vec<i32>,
    /// Priority-Flood D8 receiver (before step 4d) of every core cell, row-major over the core,
    /// as a window index (`-1` sink). The routing authority for this tile's cells in the halos
    /// of other windows (`owner_routed_halo`).
    core_pf_parent: Vec<i32>,
    /// River mask after step 6 (seeds of this window, propagated downstream).
    river: Vec<bool>,
    /// Cells a river does not propagate into (Priority-Flood lake nodes, sea and shore).
    stop: Vec<bool>,
    children: std::sync::OnceLock<(Vec<u32>, Vec<u32>)>,
}

impl L1TileLocal {
    /// Phase result of a dry tile (no routing, no rivers).
    #[must_use]
    pub fn dry() -> Self {
        Self {
            wet: false,
            gx0: 0,
            gz0: 0,
            core_picks: Vec::new(),
            parent: Vec::new(),
            core_pf_parent: Vec::new(),
            river: Vec::new(),
            stop: Vec::new(),
            children: std::sync::OnceLock::new(),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn from_run(
        l1_tx: i32,
        l1_tz: i32,
        gx0: i64,
        gz0: i64,
        picks: &[BlockPick],
        rv: &L1Rivers,
        pf_parent: &[i32],
        elev: &[f64],
        is_lake_node: &[bool],
        shore_level: f64,
    ) -> Self {
        let mut core_pf_parent = Vec::with_capacity(L1_CORE_CELLS * L1_CORE_CELLS);
        for r in L1_HALO_CELLS..L1_HALO_CELLS + L1_CORE_CELLS {
            core_pf_parent.extend_from_slice(&pf_parent[r * L1_GRID_N + L1_HALO_CELLS..r * L1_GRID_N + L1_HALO_CELLS + L1_CORE_CELLS]);
        }
        let core_picks = picks
            .iter()
            .filter(|p| {
                p.bgx.div_euclid(L1_BLOCKS_PER_TILE) == i64::from(l1_tx)
                    && p.bgz.div_euclid(L1_BLOCKS_PER_TILE) == i64::from(l1_tz)
            })
            .copied()
            .collect();
        let stop = (0..elev.len())
            .map(|u| elev[u] <= shore_level - 0.5 || is_lake_node[u])
            .collect();
        Self {
            wet: true,
            gx0,
            gz0,
            core_picks,
            parent: rv.parent.clone(),
            core_pf_parent,
            river: rv.is_river.clone(),
            stop,
            children: std::sync::OnceLock::new(),
        }
    }

    /// The pick this tile made for block `(bgx, bgz)` of its core (`None`: no injection).
    fn core_pick(&self, bgx: i64, bgz: i64) -> Option<BlockPick> {
        self.core_picks.iter().find(|p| p.bgx == bgx && p.bgz == bgz).copied()
    }

    #[inline]
    fn index(&self, cgx: i64, cgz: i64) -> Option<usize> {
        let c = cgx - self.gx0;
        let r = cgz - self.gz0;
        if self.wet && (0..L1_GRID_N as i64).contains(&c) && (0..L1_GRID_N as i64).contains(&r) {
            Some((r as usize) * L1_GRID_N + c as usize)
        } else {
            None
        }
    }

    /// Global cell of the Priority-Flood receiver of core cell `(cgx, cgz)` (`None`: not in the
    /// core, dry tile, or a sink).
    fn core_pf_receiver(&self, cgx: i64, cgz: i64) -> Option<(i64, i64)> {
        let c = cgx - self.gx0 - L1_HALO_CELLS as i64;
        let r = cgz - self.gz0 - L1_HALO_CELLS as i64;
        let core = 0..L1_CORE_CELLS as i64;
        if !self.wet || !core.contains(&c) || !core.contains(&r) {
            return None;
        }
        let p = self.core_pf_parent[(r as usize) * L1_CORE_CELLS + c as usize];
        (p >= 0).then(|| (self.gx0 + i64::from(p) % L1_GRID_N as i64, self.gz0 + i64::from(p) / L1_GRID_N as i64))
    }

    /// Upstream neighbours (D8 children) of every cell, CSR.
    fn children(&self) -> &(Vec<u32>, Vec<u32>) {
        self.children.get_or_init(|| {
            let n = self.parent.len();
            let mut off = vec![0u32; n + 1];
            for &p in &self.parent {
                if p >= 0 {
                    off[p as usize + 1] += 1;
                }
            }
            for i in 0..n {
                off[i + 1] += off[i];
            }
            let mut fill = off.clone();
            let mut list = vec![0u32; off[n] as usize];
            for (u, &p) in self.parent.iter().enumerate() {
                if p >= 0 {
                    list[fill[p as usize] as usize] = u as u32;
                    fill[p as usize] += 1;
                }
            }
            (off, list)
        })
    }
}


/// Side (in 4 m cells) of a cached F18 sample block (`256 m`; windows are aligned to it).
const SAMPLE_BLOCK_CELLS: usize = 64;

type SampleBlock = (Vec<f64>, Vec<f64>, Vec<f64>);

/// Bounded LRU of F18 `(elev, rainfall, hardness)` samples per 256 m block, shared by the
/// overlapping windows of neighbouring L1 tiles (pure values).
pub(crate) struct L1SampleCache {
    capacity: usize,
    inner: std::sync::Mutex<(u64, HashMap<(i64, i64), (u64, Arc<SampleBlock>)>)>,
}

impl L1SampleCache {
    pub(crate) const DEFAULT_CAPACITY: usize = 256;

    pub(crate) fn new(capacity: usize) -> Self {
        Self { capacity: capacity.max(1), inner: std::sync::Mutex::new((0, HashMap::new())) }
    }

    fn get_or_sample(&self, field: &KeenisField, bgx: i64, bgz: i64) -> Arc<SampleBlock> {
        {
            let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            g.0 = g.0.wrapping_add(1);
            let t = g.0;
            if let Some(e) = g.1.get_mut(&(bgx, bgz)) {
                e.0 = t;
                return Arc::clone(&e.1);
            }
        }
        let m = SAMPLE_BLOCK_CELLS * SAMPLE_BLOCK_CELLS;
        let (mut e, mut r, mut h) = (vec![0.0f64; m], vec![0.0f64; m], vec![0.0f64; m]);
        let x0 = (bgx * SAMPLE_BLOCK_CELLS as i64) as i32 * L1_STRIDE_M;
        let z0 = (bgz * SAMPLE_BLOCK_CELLS as i64) as i32 * L1_STRIDE_M;
        let mut buf = [Column::default(); 256];
        for bz in (0..SAMPLE_BLOCK_CELLS).step_by(16) {
            for bx in (0..SAMPLE_BLOCK_CELLS).step_by(16) {
                field.sample_rect_strided_inner::<true>(
                    x0 + (bx as i32) * L1_STRIDE_M,
                    z0 + (bz as i32) * L1_STRIDE_M,
                    L1_STRIDE_M,
                    16,
                    16,
                    &mut buf,
                );
                for dz in 0..16 {
                    for dx in 0..16 {
                        let (ev, rv, hv) = column_to_macro(&buf[dz * 16 + dx]);
                        let d = (bz + dz) * SAMPLE_BLOCK_CELLS + bx + dx;
                        e[d] = ev;
                        r[d] = rv;
                        h[d] = hv;
                    }
                }
            }
        }
        let blk = Arc::new((e, r, h));
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        g.0 = g.0.wrapping_add(1);
        let t = g.0;
        if let Some(e) = g.1.get_mut(&(bgx, bgz)) {
            e.0 = t;
            return Arc::clone(&e.1);
        }
        if g.1.len() >= self.capacity {
            if let Some((&k, _)) = g.1.iter().min_by_key(|(_, (ts, _))| *ts) {
                g.1.remove(&k);
            }
        }
        g.1.insert((bgx, bgz), (t, Arc::clone(&blk)));
        blk
    }
}

/// Bounded LRU of tiles' own river phases ([`L1TileLocal`], about 0.4–0.9 MB each). The values are
/// pure functions of the tile, so which thread builds an entry, and evictions, change no result.
pub(crate) struct L1LocalCache {
    capacity: usize,
    inner: std::sync::Mutex<(u64, HashMap<(i32, i32), (u64, Arc<L1TileLocal>)>)>,
}

impl L1LocalCache {
    pub(crate) const DEFAULT_CAPACITY: usize = 64;

    pub(crate) fn new(capacity: usize) -> Self {
        Self { capacity: capacity.max(1), inner: std::sync::Mutex::new((0, HashMap::new())) }
    }

    fn lookup(&self, tx: i32, tz: i32) -> Option<Arc<L1TileLocal>> {
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        g.0 = g.0.wrapping_add(1);
        let t = g.0;
        g.1.get_mut(&(tx, tz)).map(|e| {
            e.0 = t;
            Arc::clone(&e.1)
        })
    }

    fn insert(&self, tx: i32, tz: i32, v: Arc<L1TileLocal>) -> Arc<L1TileLocal> {
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        g.0 = g.0.wrapping_add(1);
        let t = g.0;
        if let Some(e) = g.1.get_mut(&(tx, tz)) {
            e.0 = t;
            return Arc::clone(&e.1);
        }
        if g.1.len() >= self.capacity {
            if let Some((&k, _)) = g.1.iter().min_by_key(|(_, (ts, _))| *ts) {
                g.1.remove(&k);
            }
        }
        g.1.insert((tx, tz), (t, Arc::clone(&v)));
        v
    }

    /// The cached phase of `(tx, tz)`, built outside the lock if missing.
    pub(crate) fn get_or_build<B: FnOnce() -> Arc<L1TileLocal>>(
        &self,
        tx: i32,
        tz: i32,
        build: B,
    ) -> Arc<L1TileLocal> {
        if let Some(v) = self.lookup(tx, tz) {
            return v;
        }
        let v = build();
        self.insert(tx, tz, v)
    }

    pub(crate) fn insert_or_get(&self, tx: i32, tz: i32, local: L1TileLocal) -> Arc<L1TileLocal> {
        if let Some(v) = self.lookup(tx, tz) {
            return v;
        }
        self.insert(tx, tz, Arc::new(local))
    }
}

/// Cross-tile L1 river authority: gives a tile the phase results of other tiles.
pub(crate) trait L1Authority {
    /// The own phase of tile `(tx, tz)` (built from its own window if needed).
    fn tile_local(&self, tx: i32, tz: i32) -> Arc<L1TileLocal>;
    /// Stores the own phase this tile just computed (or returns the one already stored).
    fn offer_local(&self, tx: i32, tz: i32, local: L1TileLocal) -> Arc<L1TileLocal>;
    /// Memo of resolved "a river leaves cell (cgx, cgz)" answers (pure values).
    fn inflow_memo(&self) -> &std::sync::Mutex<HashMap<(i64, i64), bool>>;
}

/// Result of one L1 tile build: its own phase, and the graph when built with an authority.
pub(crate) struct L1Build {
    pub(crate) local: Arc<L1TileLocal>,
    pub(crate) graph: Option<SuperTileGraph>,
}

/// Owner tile (core) of global L1 cell `(cgx, cgz)`.
#[inline]
fn owner_of_cell(cgx: i64, cgz: i64) -> (i32, i32) {
    (
        cgx.div_euclid(L1_CORE_CELLS as i64) as i32,
        cgz.div_euclid(L1_CORE_CELLS as i64) as i32,
    )
}

/// Whether a river leaves global L1 cell `o` (owned by tile `M`), as decided by `M`: the cell is
/// river in `M`'s own phase, or a river enters `M`'s window upstream of `o` and reaches it.
///
/// This is the least fixpoint of "river at `o` = river from a seed in the owner's window, or from
/// a river entering that window upstream of `o`", solved as reachability: a breadth-first search
/// upstream through windows, with a visited set. It terminates on any tile dependency cycle
/// (A feeds B on one river, B feeds A on another), and the answer is a path existence, so it does
/// not depend on search order, build order or thread.
fn river_leaves(auth: &dyn L1Authority, o: (i64, i64)) -> bool {
    if let Some(&v) = auth.inflow_memo().lock().unwrap_or_else(|e| e.into_inner()).get(&o) {
        return v;
    }
    let mut visited: HashSet<(i64, i64)> = HashSet::new();
    let mut queue: VecDeque<(i64, i64)> = VecDeque::new();
    visited.insert(o);
    queue.push_back(o);
    let mut found = false;
    let mut seen: Vec<bool> = Vec::new();
    let mut stack: Vec<usize> = Vec::new();
    'bfs: while let Some(q) = queue.pop_front() {
        if q != o {
            if let Some(&v) = auth.inflow_memo().lock().unwrap_or_else(|e| e.into_inner()).get(&q) {
                if v {
                    found = true;
                    break;
                }
                continue;
            }
        }
        let (tx, tz) = owner_of_cell(q.0, q.1);
        let loc = auth.tile_local(tx, tz);
        let Some(qi) = loc.index(q.0, q.1) else {
            continue;
        };
        if loc.stop[qi] {
            continue;
        }
        if loc.river[qi] {
            found = true;
            break;
        }
        // Cells of M's window whose downstream path reaches q without crossing a lake or the sea
        // (a river entering there would be propagated down to q).
        let (off, list) = loc.children();
        seen.clear();
        seen.resize(loc.parent.len(), false);
        stack.clear();
        stack.push(qi);
        seen[qi] = true;
        while let Some(v) = stack.pop() {
            // The window's outer ring is the Priority-Flood boundary (sinks), so flow from outside
            // enters at an interior cell beside it: a ring cell whose owner routes it into v.
            let (vr, vc) = ((v / L1_GRID_N) as i64, (v % L1_GRID_N) as i64);
            if vr <= 1 || vc <= 1 || vr >= L1_GRID_N as i64 - 2 || vc >= L1_GRID_N as i64 - 2 {
                let to = (loc.gx0 + vc, loc.gz0 + vr);
                for &(dc, dr, _, _) in &D8_OFFSETS {
                    let (nr, nc) = (vr + dr as i64, vc + dc as i64);
                    if !on_ring(nr, nc) {
                        continue;
                    }
                    let w = (loc.gx0 + nc, loc.gz0 + nr);
                    if visited.contains(&w) || !drains_into(auth, w, to) {
                        continue;
                    }
                    visited.insert(w);
                    queue.push_back(w);
                }
            }
            for &c in &list[off[v] as usize..off[v + 1] as usize] {
                let c = c as usize;
                if !seen[c] && !loc.stop[c] {
                    seen[c] = true;
                    if loc.river[c] {
                        found = true;
                        break 'bfs;
                    }
                    stack.push(c);
                }
            }
        }
    }
    let mut memo = auth.inflow_memo().lock().unwrap_or_else(|e| e.into_inner());
    if memo.len() > (1 << 20) {
        memo.clear();
    }
    if found {
        memo.insert(o, true);
    } else {
        for v in visited {
            memo.insert(v, false);
        }
    }
    found
}

/// Graph routing of window `(gx0, gz0)` of tile `(l1_tx, l1_tz)` with single-authority halo
/// routing (p5 fix7 R1).
///
/// The halo of a window lies in the cores of its eight neighbour tiles, and near its outer ring
/// the window's own Priority-Flood drains towards the ring (its boundary sinks), whatever the
/// terrain beyond. The owner of a halo cell sees that cell deep inside its own window, so its
/// routing there is the meaningful one. Every halo cell therefore takes its owner's
/// Priority-Flood D8 receiver (`L1TileLocal::core_pf_parent`) when that receiver lies inside this
/// window; otherwise (owner sink, receiver outside, dry owner) it keeps this window's receiver.
/// The core keeps this window's own Priority-Flood routing, which is the same authority (this
/// tile owns its core). So every cell starts from the same receiver in every window that holds
/// it, and step 4d (line capture, run on top by `route_rivers` from the owner-decided picks)
/// then reads the same inputs everywhere. The owner's receiver is taken before step 4d on
/// purpose: its own-phase 4d used its own-window picks, not the graph's, and would disagree with
/// the owner's graph. A ring cell that its owner routes inwards thus continues inwards, and an
/// inflow seeded beside the ring continues as the owner routes it.
///
/// Mixing two routings can in principle close a loop across ownerships. Cycles of the resulting
/// receiver graph are detected (a functional graph: its cycles do not depend on visit order), and
/// every overridden cell on a cycle falls back to its own receiver; this repeats until no cycle is
/// left. The window's own routing is acyclic, so every round removes at least one override and the
/// loop ends. The result is a pure function of this window's routing and the owners' phases.
#[allow(clippy::too_many_arguments)]
fn owner_routed_halo(
    auth: &dyn L1Authority,
    l1_tx: i32,
    l1_tz: i32,
    gx0: i64,
    gz0: i64,
    stride_f: f64,
    own_parent: &[i32],
    own_dist: &[f64],
) -> (Vec<i32>, Vec<f64>) {
    let nn = L1_GRID_N as i64;
    let core = (L1_HALO_CELLS as i64)..((L1_HALO_CELLS + L1_CORE_CELLS) as i64);
    let mut parent = own_parent.to_vec();
    let mut dist = own_dist.to_vec();
    let mut overridden = vec![false; parent.len()];
    // The (at most 8) owner phases, looked up once each.
    let mut owners: Vec<((i32, i32), Arc<L1TileLocal>)> = Vec::with_capacity(8);
    for r in 0..nn {
        for c in 0..nn {
            if core.contains(&r) && core.contains(&c) {
                continue;
            }
            let (cgx, cgz) = (gx0 + c, gz0 + r);
            let key = owner_of_cell(cgx, cgz);
            if key == (l1_tx, l1_tz) {
                continue;
            }
            let loc = match owners.iter().find(|(k, _)| *k == key) {
                Some((_, l)) => Arc::clone(l),
                None => {
                    let l = auth.tile_local(key.0, key.1);
                    owners.push((key, Arc::clone(&l)));
                    l
                }
            };
            let Some((pgx, pgz)) = loc.core_pf_receiver(cgx, cgz) else {
                continue;
            };
            let (pc, pr) = (pgx - gx0, pgz - gz0);
            if !(0..nn).contains(&pc) || !(0..nn).contains(&pr) {
                continue;
            }
            let u = (r as usize) * L1_GRID_N + c as usize;
            let v = (pr as usize) * L1_GRID_N + pc as usize;
            if parent[u] == v as i32 {
                continue;
            }
            parent[u] = v as i32;
            dist[u] = if pc != c && pr != r { stride_f * std::f64::consts::SQRT_2 } else { stride_f };
            overridden[u] = true;
        }
    }
    // Cycle guard.
    let n = parent.len();
    let mut state = vec![0u8; n]; // 0 new, 1 on the current walk, 2 done
    let mut walk: Vec<usize> = Vec::with_capacity(256);
    loop {
        state.fill(0);
        let mut revert: Vec<usize> = Vec::new();
        for start in 0..n {
            if state[start] != 0 {
                continue;
            }
            walk.clear();
            let mut u = start;
            loop {
                if state[u] == 2 {
                    break;
                }
                if state[u] == 1 {
                    // `u` closes a cycle: the walk from `u` onwards.
                    let at = walk.iter().position(|&w| w == u).unwrap_or(0);
                    revert.extend(walk[at..].iter().copied().filter(|&w| overridden[w]));
                    break;
                }
                state[u] = 1;
                walk.push(u);
                let p = parent[u];
                if p < 0 {
                    break;
                }
                u = p as usize;
            }
            for &w in &walk {
                state[w] = 2;
            }
        }
        if revert.is_empty() {
            break;
        }
        R1_CYCLE_REVERTS.fetch_add(revert.len() as u64, std::sync::atomic::Ordering::Relaxed);
        for u in revert {
            parent[u] = own_parent[u];
            dist[u] = own_dist[u];
            overridden[u] = false;
        }
    }
    let kept = overridden.iter().filter(|&&o| o).count();
    R1_OVERRIDES.fetch_add(kept as u64, std::sync::atomic::Ordering::Relaxed);
    (parent, dist)
}

/// Whether cell `w` drains into cell `to` under the routing of `w`'s owner tile.
fn drains_into(auth: &dyn L1Authority, w: (i64, i64), to: (i64, i64)) -> bool {
    let (tx, tz) = owner_of_cell(w.0, w.1);
    let loc = auth.tile_local(tx, tz);
    let Some(wi) = loc.index(w.0, w.1) else {
        return false;
    };
    let p = loc.parent[wi];
    if p < 0 {
        return false;
    }
    let p = p as usize;
    (loc.gx0 + (p % L1_GRID_N) as i64, loc.gz0 + (p / L1_GRID_N) as i64) == to
}

/// Whether local cell `(r, c)` is on the window's outer ring (the Priority-Flood boundary).
#[inline]
fn on_ring(r: i64, c: i64) -> bool {
    let nn = L1_GRID_N as i64;
    (0..nn).contains(&r) && (0..nn).contains(&c) && (r == 0 || c == 0 || r == nn - 1 || c == nn - 1)
}

/// Window cells where a river enters from outside. The window's outer ring is the Priority-Flood
/// boundary (sinks), so this tile cannot route it; the ring lies in the cores of the neighbour
/// tiles (on their midlines), and each ring cell's owner decides where it drains. A ring cell
/// that its owner routes into this window's interior, and from which a river leaves
/// (`river_leaves`), seeds the river at that interior cell.
fn ring_inflows(
    auth: &dyn L1Authority,
    gx0: i64,
    gz0: i64,
    elev: &[f64],
    is_lake_node: &[bool],
    shore_level: f64,
) -> Vec<usize> {
    let nn = L1_GRID_N as i64;
    let mut ring: Vec<(i64, i64)> = Vec::with_capacity(4 * L1_GRID_N);
    for c in 0..nn {
        ring.push((c, 0));
        ring.push((c, nn - 1));
    }
    for r in 1..nn - 1 {
        ring.push((0, r));
        ring.push((nn - 1, r));
    }
    let mut out = Vec::new();
    for (c, r) in ring {
        let o = (gx0 + c, gz0 + r);
        let (tx, tz) = owner_of_cell(o.0, o.1);
        let loc = auth.tile_local(tx, tz);
        let Some(oi) = loc.index(o.0, o.1) else {
            continue;
        };
        let p = loc.parent[oi];
        if p < 0 {
            continue;
        }
        let p = p as usize;
        let (pc, pr) = (
            loc.gx0 + (p % L1_GRID_N) as i64 - gx0,
            loc.gz0 + (p / L1_GRID_N) as i64 - gz0,
        );
        if !(1..nn - 1).contains(&pc) || !(1..nn - 1).contains(&pr) {
            continue;
        }
        let u = (pr as usize) * L1_GRID_N + pc as usize;
        if elev[u] <= shore_level - 0.5 || is_lake_node[u] {
            continue;
        }
        if river_leaves(auth, o) {
            out.push(u);
        }
    }
    out.sort_unstable();
    out.dedup();
    out
}

/// Active L0 blocks inside the L1 window, row-major.
fn active_window_blocks(gx0: i64, gz0: i64, l0_win: &CanonicalL0Window) -> Vec<(i64, i64)> {
    let mut out = Vec::new();
    for l0_gz in gz0.div_euclid(16)..=(gz0 + L1_GRID_N as i64 - 1).div_euclid(16) {
        for l0_gx in gx0.div_euclid(16)..=(gx0 + L1_GRID_N as i64 - 1).div_euclid(16) {
            if l0_win.sample_l0_cell(l0_gx, l0_gz).3 {
                out.push((l0_gx, l0_gz));
            }
        }
    }
    out
}

/// Window-local inputs of the river steps 4–6.
struct RiverCtx<'a> {
    gx0: i64,
    gz0: i64,
    seed: u64,
    config: Tier0Config,
    stride_f: f64,
    shore_level: f64,
    l0_q_river: f64,
    l1_q_river: f64,
    elev: &'a [f64],
    rainfall: &'a [f64],
    hardness: &'a [f64],
    sol: &'a FlowRoutingSolution,
    /// D8 receivers the river steps route on (`-1` sink), with their lengths and `valid_p`
    /// (receiver set and above the shore). The own phase uses the window's Priority-Flood
    /// routing; the graph uses the owner-routed one (`owner_routed_halo`).
    parent: &'a [i32],
    dist_p: &'a [f64],
    valid_p: &'a [bool],
    q_fine: &'a [f64],
    qs_fine: &'a [f64],
    is_lake_node: &'a [bool],
    lake_outlets: &'a [LakeOutletRecord],
}

/// Output of the river steps 4–6.
struct L1Rivers {
    parent: Vec<i32>,
    dist_p: Vec<f64>,
    discharge: Vec<f64>,
    sediment: Vec<f64>,
    is_river: Vec<bool>,
}

/// 4a. Inject active L0 macro discharge into the exact highest-Q_fine 4 m thalweg cell inside each
///     16 × 16 L1 sub-block (= one 64 × 64 m L0 cell). Uses the exact same single-authority
///     `active_river` flag as L0 border portals (zero threshold mismatch, zero ad-hoc suppression).
///     The tile owning the block decides it (its Q_fine there is whole); other tiles read that
///     decision (`L1TileLocal::core_pick`).
fn block_picks(ctx: &RiverCtx<'_>, l0_win: &CanonicalL0Window) -> Vec<BlockPick> {
    let (gx0, gz0, seed) = (ctx.gx0, ctx.gz0, ctx.seed);
    let mut picks = Vec::new();
    for (l0_gx, l0_gz) in active_window_blocks(gx0, gz0, l0_win) {
        let (_, q_l0, qs_l0, _) = l0_win.sample_l0_cell(l0_gx, l0_gz);
        let r_lo = ((l0_gz * 16) - gz0).max(0) as usize;
        let r_hi = (((l0_gz + 1) * 16) - gz0).min(L1_GRID_N as i64) as usize;
        let c_lo = ((l0_gx * 16) - gx0).max(0) as usize;
        let c_hi = (((l0_gx + 1) * 16) - gx0).min(L1_GRID_N as i64) as usize;
        let mut best_u: Option<usize> = None;
        let mut best_qf = -1.0f64;
        let mut best_wz = f64::INFINITY;
        let mut best_h = u32::MAX;
        for r in r_lo..r_hi {
            let row = r * L1_GRID_N;
            for c in c_lo..c_hi {
                let u = row + c;
                if ctx.elev[u] <= ctx.shore_level - 0.5 {
                    continue;
                }
                let qf = ctx.q_fine[u];
                let wz = ctx.sol.water_z[u];
                let ch = world_cell_hash_u32(gx0 + c as i64, gz0 + r as i64, seed);
                let better = if best_u.is_none() {
                    true
                } else if qf > best_qf + 1e-6 {
                    true
                } else if (qf - best_qf).abs() <= 1e-6 {
                    wz < best_wz - 1e-6 || ((wz - best_wz).abs() <= 1e-6 && ch < best_h)
                } else {
                    false
                };
                if better {
                    best_u = Some(u);
                    best_qf = qf;
                    best_wz = wz;
                    best_h = ch;
                }
            }
        }
        if let Some(u) = best_u {
            if best_qf >= 900.0 || q_l0 >= ctx.l0_q_river * 1.6 {
                picks.push(BlockPick {
                    bgx: l0_gx,
                    bgz: l0_gz,
                    cgx: gx0 + (u % L1_GRID_N) as i64,
                    cgz: gz0 + (u / L1_GRID_N) as i64,
                    u,
                    q: q_l0.max(ctx.l0_q_river),
                    qs: qs_l0,
                });
            }
        }
    }
    picks
}

/// 4b. Every single-authority L0 border portal, snapped to the converged 4 m thalweg within ±32 m
///     along its crossed 512 m L1 edge: `(cell, q, qs)` injections.
fn snap_portals(ctx: &RiverCtx<'_>, portals: &[L1SeamPortal]) -> Vec<(usize, f64, f64)> {
    let (gx0, gz0, seed, stride_f) = (ctx.gx0, ctx.gz0, ctx.seed, ctx.stride_f);
    let q_fine = ctx.q_fine;
    let elev = ctx.elev;
    let l0_q_river = ctx.l0_q_river;
    let mut out = Vec::with_capacity(portals.len());
    for portal in portals {
        let pc = (portal.px / stride_f).round() as i64 - gx0;
        let pr = (portal.pz / stride_f).round() as i64 - gz0;
        if !(9..(L1_GRID_N as i64 - 9)).contains(&pc) || !(9..(L1_GRID_N as i64 - 9)).contains(&pr)
        {
            continue;
        }
        let on_x_edge = (portal.px.round() as i64).rem_euclid(512) == 0;
        let mut best_qf_u: Option<usize> = None;
        let mut best_qf = 600.0f64;
        let mut best_qf_h = u32::MAX;
        let mut best_u = (pr as usize) * L1_GRID_N + (pc as usize);
        let mut best_e = f64::INFINITY;
        let mut best_h = u32::MAX;
        for off in -8isize..=8isize {
            let (rr, cc) = if on_x_edge {
                ((pr as isize + off) as usize, pc as usize)
            } else {
                (pr as usize, (pc as isize + off) as usize)
            };
            let u = rr * L1_GRID_N + cc;
            let qf = q_fine[u];
            let e = elev[u];
            let ch = world_cell_hash_u32(gx0 + cc as i64, gz0 + rr as i64, seed ^ 0x504F_5254);
            if qf > best_qf + 1e-6
                || (best_qf_u.is_some() && (qf - best_qf).abs() <= 1e-6 && ch < best_qf_h)
            {
                best_qf = qf;
                best_qf_h = ch;
                best_qf_u = Some(u);
            }
            if e < best_e - 1e-6 || ((e - best_e).abs() <= 1e-6 && ch < best_h) {
                best_e = e;
                best_h = ch;
                best_u = u;
            }
        }
        let target_u = best_qf_u.unwrap_or(best_u);
        out.push((target_u, portal.q_in.max(l0_q_river), portal.qs_in));
    }
    out
}


/// Steps 4–6 on one window: macro injections (`picks`: 4a, `portal_inj`: 4b), 4c macro lines,
/// 4d line capture, 5 lake outlet discharge, 6 river mask (with `inflow` seeds) and propagation.
fn route_rivers(
    ctx: &RiverCtx<'_>,
    picks: &[(usize, f64, f64)],
    portal_inj: &[(usize, f64, f64)],
    inflow: &[usize],
) -> L1Rivers {
    let n = L1_GRID_N * L1_GRID_N;
    let (gx0, gz0, seed, config, stride_f) = (ctx.gx0, ctx.gz0, ctx.seed, ctx.config, ctx.stride_f);
    let (shore_level, l0_q_river, l1_q_river) = (ctx.shore_level, ctx.l0_q_river, ctx.l1_q_river);
    let (elev, rainfall, hardness) = (ctx.elev, ctx.rainfall, ctx.hardness);
    let (sol, valid_p, q_fine, qs_fine) = (ctx.sol, ctx.valid_p, ctx.q_fine, ctx.qs_fine);
    let (is_lake_node, lake_outlets) = (ctx.is_lake_node, ctx.lake_outlets);
    let cell_area = stride_f * stride_f;
    let mut parent = ctx.parent.to_vec();
    let mut dist_p = ctx.dist_p.to_vec();
    let mut q_macro = vec![0.0f64; n];
    let mut qs_macro = vec![0.0f64; n];
    for &(u, q, qs) in picks.iter().chain(portal_inj) {
        if q > q_macro[u] {
            q_macro[u] = q;
        }
        if qs > qs_macro[u] {
            qs_macro[u] = qs;
        }
    }

    // 4c. Monotone max downstream propagation of Q_macro & Qs_macro for K_MACRO_HOPS hops
    //     (seamlessly bridging consecutive L0 thalweg injections).
    let inj: Vec<(usize, f64, f64)> =
        (0..n).filter(|&u| q_macro[u] > 0.0).map(|u| (u, q_macro[u], qs_macro[u])).collect();
    propagate_macro_hops(&parent, &valid_p, &inj, &mut q_macro, &mut qs_macro);

    // 4d. One river, one line. On a planar slope the 4 m D8 lines run parallel 1–2 cells apart with
    //     near-equal Q_fine, so the per-block thalweg picks (4a) and the border portals (4b) of ONE
    //     L0 river land on neighbouring lines. Each became a full-discharge river with its own sloped
    //     level, and the shared-valley carve merged them into one sloping sheet. Two channels closer
    //     than their own width are one channel: a macro line cell drains into a stronger macro line
    //     (larger Q, then the more downstream injection) within `L0_LINE_CAPTURE_CELLS` that lies
    //     strictly lower with no ridge between, then the macro discharge is propagated again on the
    //     merged routing. Every decision reads only the 4c lines around the cell (bounded, like 4a-4c),
    //     so tiles still agree where their windows overlap.
    if capture_parallel_macro_lines(
        &mut parent,
        &mut dist_p,
        &sol.water_z,
        &sol.drain_key,
        &sol.is_depression,
        &valid_p,
        &is_lake_node,
        &inj,
        gx0,
        gz0,
        seed,
        stride_f,
    ) {
        q_macro.fill(0.0);
        qs_macro.fill(0.0);
        for &(u, q, qs) in &inj {
            q_macro[u] = q;
            qs_macro[u] = qs;
        }
        propagate_macro_hops(&parent, &valid_p, &inj, &mut q_macro, &mut qs_macro);
    }

    let mut discharge: Vec<f64> = (0..n).map(|u| q_macro[u].max(q_fine[u])).collect();
    let mut sediment: Vec<f64> = (0..n).map(|u| qs_macro[u].max(qs_fine[u])).collect();

    // 5. Spill-Point Outlet Discharge Continuity: accumulate total basin inflow
    //    `Q_lake_out = sum(Q_inflows) + Q_precip_basin` at each lake's exact spill-point saddle
    //    `(sx, sz)` and propagate downstream (bounded K_MACRO_HOPS for exact seam invariance).
    if !lake_outlets.is_empty() {
        let mut in_this_lake = vec![false; n];
        for out in lake_outlets {
            let Some(su) = out.saddle_u else {
                continue;
            };
            for &u in &out.comp {
                in_this_lake[u] = true;
            }
            let mut q_precip = 0.0f64;
            let mut q_inflows = 0.0f64;
            let mut qs_inflows = 0.0f64;
            let mut max_macro_in = 0.0f64;
            for &u in &out.comp {
                q_precip += rainfall[u] * cell_area;
                max_macro_in = max_macro_in.max(q_macro[u]);
                let ur = u / L1_GRID_N;
                let uc = u % L1_GRID_N;
                for &(dc, dr, _, _) in &D8_OFFSETS {
                    let nr = ur as isize + dr;
                    let nc = uc as isize + dc;
                    if nr < 0 || nc < 0 || nr >= L1_GRID_N as isize || nc >= L1_GRID_N as isize {
                        continue;
                    }
                    let v = (nr as usize) * L1_GRID_N + (nc as usize);
                    if !in_this_lake[v] && parent[v] == u as i32 {
                        q_inflows += discharge[v];
                        qs_inflows += sediment[v] * 0.22;
                    }
                }
            }
            for &u in &out.comp {
                in_this_lake[u] = false;
            }
            let q_lake_out = (q_inflows + q_precip).max(max_macro_in).max(out.q_floor);
            let qs_lake_out = qs_inflows.max(out.qs_floor);
            if q_lake_out > discharge[su] {
                discharge[su] = q_lake_out;
            }
            if qs_lake_out > sediment[su] {
                sediment[su] = qs_lake_out;
            }
            // Propagate bounded K_MACRO_HOPS downstream from exact saddle `(sx, sz)`
            let mut curr = su;
            for _ in 0..K_MACRO_HOPS {
                let p = parent[curr];
                if p < 0 {
                    break;
                }
                let pu = p as usize;
                if elev[pu] <= shore_level - 0.5 || is_lake_node[pu] {
                    break;
                }
                if q_lake_out > discharge[pu] {
                    discharge[pu] = q_lake_out;
                }
                if qs_lake_out > sediment[pu] {
                    sediment[pu] = qs_lake_out;
                }
                curr = pu;
            }
        }
    }

    // 6. Active River Mask + Memoized O(N) L1 Tributary Sink Verification. A non-L0-backed local
    //    L1 stream is activated IFF its forward D8 path reaches an L0-backed trunk, a Priority-Flood
    //    lake, or SEA_LEVEL inside the L1 core+halo. Rivers that enter the window from outside are
    //    seeded by `inflow` (decided by the tile owning the cell they leave from).
    let is_l0_backed: Vec<bool> = (0..n).map(|u| q_macro[u] >= l0_q_river * 0.5).collect();
    // Memoized reachability state: 0 = unknown, 1 = reaches valid sink, 2 = exits boundary / invalid
    let mut sink_state = vec![0u8; n];
    let mut trace_stack = Vec::with_capacity(128);
    for start in 0..n {
        if sink_state[start] != 0 {
            continue;
        }
        trace_stack.clear();
        let mut curr = start;
        let resolved: u8 = loop {
            if sink_state[curr] != 0 {
                break sink_state[curr];
            }
            if elev[curr] <= shore_level - 0.5 || is_lake_node[curr] || is_l0_backed[curr] {
                sink_state[curr] = 1;
                break 1;
            }
            let p = parent[curr];
            if p < 0 || trace_stack.len() >= L1_GRID_N * 2 {
                break 2;
            }
            trace_stack.push(curr);
            curr = p as usize;
        };
        for &node in &trace_stack {
            sink_state[node] = resolved;
        }
    }

    let mut is_river: Vec<bool> = (0..n)
        .map(|u| {
            if elev[u] <= shore_level - 0.5 || is_lake_node[u] {
                return false;
            }
            if is_l0_backed[u] {
                return true;
            }
            discharge[u] >= l1_q_river
                && sink_state[u] == 1
                && l0_river_stream_power_ok(
                    discharge[u],
                    l1_q_river,
                    sol.slope[u],
                    rainfall[u],
                    hardness[u],
                    elev[u],
                    config.sea_level,
                )
        })
        .collect();
    // Rivers entering the window from outside (cross-tile authority): the owner of the cell
    // outside decided it is river, so it continues here.
    for &u in inflow {
        is_river[u] = true;
        if discharge[u] < l1_q_river {
            discharge[u] = l1_q_river;
        }
    }

    // Propagate any active river all the way downstream to sea level, a lake, or L0-backed border
    // so no river EVER terminates mid-hillside as a dry dead-end stub!
    let river_seeds: Vec<usize> = (0..n).filter(|&u| is_river[u]).collect();
    for seed_u in river_seeds {
        let mut curr = seed_u;
        let mut guard = 0usize;
        while guard < L1_GRID_N * 4 {
            let p = parent[curr];
            if p < 0 {
                break;
            }
            let pu = p as usize;
            if elev[pu] <= shore_level - 0.5 || is_lake_node[pu] {
                break;
            }
            if is_river[pu] {
                break;
            }
            if discharge[pu] < l1_q_river {
                discharge[pu] = l1_q_river;
            }
            is_river[pu] = true;
            curr = pu;
            guard += 1;
        }
    }

    L1Rivers {
        parent,
        dist_p,
        discharge,
        sediment,
        is_river,
    }
}

/// Per-lake basin record retained during L1 tile construction for spill-point outflow
/// accumulation (`Q_lake_out = sum(Q_inflows) + Q_precip_basin`).
struct LakeOutletRecord {
    comp: Vec<usize>,
    saddle_u: Option<usize>,
    q_floor: f64,
    qs_floor: f64,
}

/// Complete output of exact Priority-Flood lake extraction on an L1 (`4 m`) tile.
struct L1LakeExtraction {
    patches: Vec<LakeMaskPatch>,
    /// Lightweight bounding metadata for `SuperTileGraph::lakes` (never emitted as elliptical
    /// `BvhPrimitive::LakeBasin` — only `LakeKind::Oxbow` emits `LakeBasin`).
    meta_lakes: Vec<LakeBasinSpec>,
    is_lake_node: Vec<bool>,
    lake_spill_of_cell: Vec<f64>,
    /// For each lake's exact spill-point saddle `saddle_u`: `Some((u_in, spill_z))` where `u_in`
    /// is the deepest D8-adjacent cell inside the lake.
    lake_outlet_info: Vec<Option<(usize, f64)>>,
    outlets: Vec<LakeOutletRecord>,
    exact_spill_z: Vec<f64>,
    exact_spill_cell: Vec<i32>,
}

/// Extracts exact Priority-Flood flooded depression masks (`f18_h < spill_z`) and exact
/// spill-point saddles `(sx, sz)` on the L1 `4 m` grid (combining L0 `64 m` mega-lakes `> 200 m`
/// projected pointwise onto `4 m` and L1 `4 m` closed depressions `<= 200 m`).
///
/// Guarantees:
/// - Exact unmodified F18 depression fill (zero routing wobble).
/// - Every L1 lake has area `>= 200 m²` (`>= 12` cells at `4 m`), max depth `>= 1.2 m`,
///   and `spill_z > sea_level + 1.0`.
/// - Exact `0.000000 m` seam invariance across `512 m` L1 borders (`span <= 200 m` fits
///   strictly inside the `256 m` halo of both adjacent L1 tiles).
fn extract_l1_lake_masks(
    gx0: i64,
    gz0: i64,
    elev: &[f64],
    mega_lakes: &[MacroLakeRecord],
    mouths: &[MouthRecord],
    l0_win: &CanonicalL0Window,
    config: Tier0Config,
    seed: u64,
) -> L1LakeExtraction {
    let n = L1_GRID_N * L1_GRID_N;
    let stride_f = f64::from(L1_STRIDE_M);

    let mut patches: Vec<LakeMaskPatch> = Vec::new();
    let mut meta_lakes: Vec<LakeBasinSpec> = Vec::new();
    let mut is_lake_node = vec![false; n];
    let mut lake_spill_of_cell = vec![f64::NAN; n];
    let mut lake_outlet_info: Vec<Option<(usize, f64)>> = vec![None; n];
    let mut outlets: Vec<LakeOutletRecord> = Vec::new();
    let mut boundary_floor_vec: Option<Vec<f64>> = None;

    // -------------------------------------------------------------------------
    // A. L0 Mega-Lakes (> 200 m): project pointwise onto L1 4 m `elev < ml.spill_z`
    //    within the 4-corner L0 quad of `ml.cells` (100% pure world-coord function ->
    //    0.000000 m seam invariance across L1 and L0 borders!).
    // -------------------------------------------------------------------------
    for ml in mega_lakes {
        let cell_set: HashSet<(i64, i64)> = ml.cells.iter().copied().collect();
        let mut comp = Vec::new();
        let mut min_c = L1_GRID_N;
        let mut max_c = 0usize;
        let mut min_r = L1_GRID_N;
        let mut max_r = 0usize;
        let mut min_elev = f64::INFINITY;

        for r in 0..L1_GRID_N {
            let gz = gz0 + r as i64;
            let l0_fz = (gz as f64) / 16.0;
            let l0_z0 = l0_fz.floor() as i64;
            let row = r * L1_GRID_N;
            for c in 0..L1_GRID_N {
                let u = row + c;
                if elev[u] >= ml.spill_z || is_lake_node[u] {
                    continue;
                }
                let gx = gx0 + c as i64;
                let l0_fx = (gx as f64) / 16.0;
                let l0_x0 = l0_fx.floor() as i64;
                let in_quad = cell_set.contains(&(l0_x0, l0_z0))
                    || cell_set.contains(&(l0_x0 + 1, l0_z0))
                    || cell_set.contains(&(l0_x0, l0_z0 + 1))
                    || cell_set.contains(&(l0_x0 + 1, l0_z0 + 1));
                if !in_quad {
                    continue;
                }
                comp.push(u);
                min_c = min_c.min(c);
                max_c = max_c.max(c);
                min_r = min_r.min(r);
                max_r = max_r.max(r);
                min_elev = min_elev.min(elev[u]);
                if r == 0 || r == L1_GRID_N - 1 || c == 0 || c == L1_GRID_N - 1 {
                    let bf = boundary_floor_vec.get_or_insert_with(|| vec![f64::NEG_INFINITY; n]);
                    bf[u] = bf[u].max(ml.spill_z);
                }
            }
        }

        if comp.len() < 12 || (ml.spill_z - min_elev) < 1.2 || ml.spill_z <= config.sea_level + 1.0
        {
            continue;
        }

        // Suppress if overlapping any coastal DeltaMouth fan
        let cx = 0.5 * (ml.min_x + ml.max_x);
        let cz = 0.5 * (ml.min_z + ml.max_z);
        let rx_meta = (0.5 * (ml.max_x - ml.min_x) + 16.0).max(16.0);
        let rz_meta = (0.5 * (ml.max_z - ml.min_z) + 16.0).max(16.0);
        let in_delta = mouths.iter().any(|m| {
            if !m.is_delta {
                return false;
            }
            let fan_r = m.spec.fan_radius_u.max(m.spec.fan_radius_v) * 1.35;
            (cx - m.spec.world_x).hypot(cz - m.spec.world_z) < fan_r + rx_meta.max(rz_meta)
        });
        if in_delta {
            continue;
        }

        let p_c0 = min_c.saturating_sub(1);
        let p_c1 = (max_c + 1).min(L1_GRID_N - 1);
        let p_r0 = min_r.saturating_sub(1);
        let p_r1 = (max_r + 1).min(L1_GRID_N - 1);
        let pw = p_c1 - p_c0 + 1;
        let ph = p_r1 - p_r0 + 1;
        let mut mask = vec![f32::NAN; pw * ph];
        let spill_f32 = ml.spill_z as f32;
        for &u in &comp {
            is_lake_node[u] = true;
            lake_spill_of_cell[u] = ml.spill_z;
            let lr = (u / L1_GRID_N) - p_r0;
            let lc = (u % L1_GRID_N) - p_c0;
            mask[lr * pw + lc] = spill_f32;
        }

        // Locate exact 4 m saddle cell on this mega-lake's rim closest to (ml.spill_x, ml.spill_z_coord)
        let mut best_saddle: Option<(usize, usize)> = None;
        let mut best_sd = f64::INFINITY;
        for &u in &comp {
            let ur = u / L1_GRID_N;
            let uc = u % L1_GRID_N;
            for &(dc, dr, _, _) in &D8_OFFSETS {
                let nr = ur as isize + dr;
                let nc = uc as isize + dc;
                if nr <= 1
                    || nc <= 1
                    || nr >= (L1_GRID_N - 2) as isize
                    || nc >= (L1_GRID_N - 2) as isize
                {
                    continue;
                }
                let v = (nr as usize) * L1_GRID_N + (nc as usize);
                if !is_lake_node[v] {
                    let vx = (gx0 + nc as i64) as f64 * stride_f;
                    let vz = (gz0 + nr as i64) as f64 * stride_f;
                    let d = (vx - ml.spill_x).hypot(vz - ml.spill_z_coord);
                    if d < best_sd {
                        best_sd = d;
                        best_saddle = Some((v, u));
                    }
                }
            }
        }
        let saddle_u = best_saddle.map(|(su, u_in)| {
            lake_outlet_info[su] = Some((u_in, ml.spill_z));
            su
        });

        let is_glacial_tarn = ml.spill_z > config.sea_level + 80.0;
        let patch = LakeMaskPatch {
            id: ml.id,
            spill_z: spill_f32,
            min_elev: min_elev as f32,
            spill_x: ml.spill_x,
            spill_z_coord: ml.spill_z_coord,
            area_m2: (comp.len() as f32) * 16.0,
            is_glacial_tarn,
            gx0: gx0 + p_c0 as i64,
            gz0: gz0 + p_r0 as i64,
            width: pw as u16,
            height: ph as u16,
            stride_m: L1_STRIDE_M as f32,
            mask_spill_z: mask,
        };
        patches.push(patch);
        meta_lakes.push(LakeBasinSpec {
            id: ml.id,
            cx,
            cz,
            radius_x: rx_meta,
            radius_z: rz_meta,
            spill_y: spill_f32,
            max_depth: (ml.spill_z - min_elev).clamp(1.2, 32.0) as f32,
            kind: LakeKind::SpillTree,
            seed: ml.id,
        });
        outlets.push(LakeOutletRecord {
            comp,
            saddle_u,
            q_floor: ml.q_out,
            qs_floor: ml.qs_out,
        });
    }

    // -------------------------------------------------------------------------
    // B. L1 4 m Exact Priority-Flood Depressions (<= 200 m span)
    // -------------------------------------------------------------------------
    let exact = solve_exact_depression_fill(
        L1_GRID_N,
        L1_GRID_N,
        gx0,
        gz0,
        config.sea_level,
        seed,
        elev,
        boundary_floor_vec.as_deref(),
    );

    let mut visited = vec![false; n];
    let mut comps: Vec<((i64, usize, i64, i64), usize, Vec<usize>)> = Vec::new();

    for r in 4..(L1_GRID_N - 4) {
        let row = r * L1_GRID_N;
        for c in 4..(L1_GRID_N - 4) {
            let start = row + c;
            let sc = exact.spill_cell[start];
            if visited[start]
                || is_lake_node[start]
                || sc < 0
                || exact.spill_z[start] <= config.sea_level + 1.0
                || elev[start] >= exact.spill_z[start]
            {
                continue;
            }
            let sz0 = exact.spill_z[start];
            let mut comp = Vec::new();
            let mut stack = vec![start];
            visited[start] = true;
            let mut touches_outer = false;
            let mut touches_mega = false;
            let mut min_c = c;
            let mut max_c = c;
            let mut min_r = r;
            let mut max_r = r;
            let mut min_gx = i64::MAX;
            let mut min_gz = i64::MAX;
            let mut min_elev = f64::INFINITY;

            while let Some(u) = stack.pop() {
                comp.push(u);
                let ur = u / L1_GRID_N;
                let uc = u % L1_GRID_N;
                if ur < 4 || ur >= L1_GRID_N - 4 || uc < 4 || uc >= L1_GRID_N - 4 {
                    touches_outer = true;
                }
                min_c = min_c.min(uc);
                max_c = max_c.max(uc);
                min_r = min_r.min(ur);
                max_r = max_r.max(ur);
                min_elev = min_elev.min(elev[u]);
                let gx = gx0 + uc as i64;
                let gz = gz0 + ur as i64;
                if gx < min_gx || (gx == min_gx && gz < min_gz) {
                    min_gx = gx;
                    min_gz = gz;
                }
                for &(dc, dr, _, _) in &D8_OFFSETS {
                    let nr = ur as isize + dr;
                    let nc = uc as isize + dc;
                    if nr < 0 || nc < 0 || nr >= L1_GRID_N as isize || nc >= L1_GRID_N as isize {
                        continue;
                    }
                    let v = (nr as usize) * L1_GRID_N + (nc as usize);
                    if is_lake_node[v] {
                        touches_mega = true;
                        continue;
                    }
                    if !visited[v] && exact.spill_cell[v] == sc && elev[v] < sz0 {
                        visited[v] = true;
                        stack.push(v);
                    }
                }
            }

            let saddle_u = sc as usize;
            let sr = saddle_u / L1_GRID_N;
            let sc_col = saddle_u % L1_GRID_N;
            if touches_outer
                || touches_mega
                || sr < 4
                || sr >= L1_GRID_N - 4
                || sc_col < 4
                || sc_col >= L1_GRID_N - 4
            {
                continue;
            }

            // Require area >= 200 m² (>= 12 cells at 4 m -> 192 m², >= 13 cells -> 208 m²;
            // spec states ">= 200 m² (>= 12 cells at 4 m)") and max depth >= 1.2 m.
            if comp.len() < 12 || (sz0 - min_elev) < 1.2 {
                continue;
            }

            // Span <= 200 m guarantees the entire depression + saddle fits strictly inside the
            // 256 m halo of BOTH adjacent L1 tiles whenever it touches any L1 keep-box -> 0.000 m seams!
            let span_x = (max_c - min_c + 1) as f64 * stride_f;
            let span_z = (max_r - min_r + 1) as f64 * stride_f;
            if span_x > 200.0 || span_z > 200.0 {
                continue;
            }

            // Sort highest spill_z first (topological order for cascaded lakes!), then size, then world coords.
            let sz_q = (sz0 * 1000.0).round() as i64;
            comps.push(((sz_q, comp.len(), min_gx, min_gz), saddle_u, comp));
        }
    }

    comps.sort_by_key(|&((sz_q, len, mgx, mgz), _, _)| (Reverse(sz_q), Reverse(len), mgx, mgz));

    let mut seen_ids: HashSet<u64> = patches.iter().map(|p| p.id).collect();
    for ((_, _, min_gx, min_gz), saddle_u, comp) in comps {
        let sz0 = exact.spill_z[comp[0]];
        let mut min_c = L1_GRID_N;
        let mut max_c = 0usize;
        let mut min_r = L1_GRID_N;
        let mut max_r = 0usize;
        let mut min_elev = f64::INFINITY;
        for &u in &comp {
            let uc = u % L1_GRID_N;
            let ur = u / L1_GRID_N;
            min_c = min_c.min(uc);
            max_c = max_c.max(uc);
            min_r = min_r.min(ur);
            max_r = max_r.max(ur);
            min_elev = min_elev.min(elev[u]);
        }

        let min_wx = (gx0 + min_c as i64) as f64 * stride_f - stride_f;
        let max_wx = (gx0 + max_c as i64) as f64 * stride_f + stride_f;
        let min_wz = (gz0 + min_r as i64) as f64 * stride_f - stride_f;
        let max_wz = (gz0 + max_r as i64) as f64 * stride_f + stride_f;

        // Guarantee 0.000 m seam invariance at wet/dry L1 boundaries: every L1 tile whose BVH
        // keep-box (+32 m) overlaps this lake must be marked wet by L0!
        let l1_tx_lo = ((min_wx - 32.0) / L1_TILE_SIZE_M).floor() as i32;
        let l1_tx_hi = ((max_wx + 32.0) / L1_TILE_SIZE_M).floor() as i32;
        let l1_tz_lo = ((min_wz - 32.0) / L1_TILE_SIZE_M).floor() as i32;
        let l1_tz_hi = ((max_wz + 32.0) / L1_TILE_SIZE_M).floor() as i32;
        let mut all_tiles_wet = true;
        'wet_check: for ntz in l1_tz_lo..=l1_tz_hi {
            for ntx in l1_tx_lo..=l1_tx_hi {
                if !l0_win.is_l1_tile_wet(ntx, ntz) {
                    all_tiles_wet = false;
                    break 'wet_check;
                }
            }
        }
        if !all_tiles_wet {
            continue;
        }

        let cx = 0.5 * (min_wx + max_wx);
        let cz = 0.5 * (min_wz + max_wz);
        let rx_meta = (0.5 * (max_wx - min_wx) + 8.0).max(8.0);
        let rz_meta = (0.5 * (max_wz - min_wz) + 8.0).max(8.0);

        // Suppress lakes inside any active DeltaMouth fan
        let in_delta = mouths.iter().any(|m| {
            if !m.is_delta {
                return false;
            }
            let fan_r = m.spec.fan_radius_u.max(m.spec.fan_radius_v) * 1.35;
            (cx - m.spec.world_x).hypot(cz - m.spec.world_z) < fan_r + rx_meta.max(rz_meta)
        });
        if in_delta {
            continue;
        }

        let lake_id = mix64(
            seed ^ (min_gx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
                ^ (min_gz as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9)
                ^ 0x4C41_4B4D_0000_0001,
        );
        if !seen_ids.insert(lake_id) {
            continue;
        }

        // Build compact padded 4 m spill_z patch
        let p_c0 = min_c - 1;
        let p_c1 = max_c + 1;
        let p_r0 = min_r - 1;
        let p_r1 = max_r + 1;
        let pw = p_c1 - p_c0 + 1;
        let ph = p_r1 - p_r0 + 1;
        let mut mask = vec![f32::NAN; pw * ph];
        let spill_f32 = sz0 as f32;
        for &u in &comp {
            is_lake_node[u] = true;
            lake_spill_of_cell[u] = sz0;
            let lr = (u / L1_GRID_N) - p_r0;
            let lc = (u % L1_GRID_N) - p_c0;
            mask[lr * pw + lc] = spill_f32;
        }

        // Find the deepest D8 neighbor of `saddle_u` inside this lake so the outlet river chain
        // starts 1 cell inside the wet lake and crosses cleanly through `(sx, sz)` with zero dry dam!
        let sr = saddle_u / L1_GRID_N;
        let sc_col = saddle_u % L1_GRID_N;
        let mut best_in = comp[0];
        let mut best_in_e = f64::INFINITY;
        let mut best_in_h = u32::MAX;
        for &(dc, dr, _, _) in &D8_OFFSETS {
            let nr = sr as isize + dr;
            let nc = sc_col as isize + dc;
            if nr < 0 || nc < 0 || nr >= L1_GRID_N as isize || nc >= L1_GRID_N as isize {
                continue;
            }
            let v = (nr as usize) * L1_GRID_N + (nc as usize);
            if exact.spill_cell[v] == saddle_u as i32 && is_lake_node[v] {
                let ev = elev[v];
                let ch = world_cell_hash_u32(gx0 + nc as i64, gz0 + nr as i64, seed);
                if ev < best_in_e - 1e-6 || ((ev - best_in_e).abs() <= 1e-6 && ch < best_in_h) {
                    best_in_e = ev;
                    best_in_h = ch;
                    best_in = v;
                }
            }
        }
        lake_outlet_info[saddle_u] = Some((best_in, sz0));

        let spill_x = (gx0 + sc_col as i64) as f64 * stride_f;
        let spill_z_coord = (gz0 + sr as i64) as f64 * stride_f;
        let is_glacial_tarn = sz0 > config.sea_level + 80.0;

        patches.push(LakeMaskPatch {
            id: lake_id,
            spill_z: spill_f32,
            min_elev: min_elev as f32,
            spill_x,
            spill_z_coord,
            area_m2: (comp.len() as f32) * 16.0,
            is_glacial_tarn,
            gx0: gx0 + p_c0 as i64,
            gz0: gz0 + p_r0 as i64,
            width: pw as u16,
            height: ph as u16,
            stride_m: L1_STRIDE_M as f32,
            mask_spill_z: mask,
        });
        let meta_kind = if is_glacial_tarn && rx_meta <= 55.0 && rz_meta <= 55.0 {
            LakeKind::GlacialTarn
        } else {
            LakeKind::SpillTree
        };
        meta_lakes.push(LakeBasinSpec {
            id: lake_id,
            cx,
            cz,
            radius_x: rx_meta,
            radius_z: rz_meta,
            spill_y: spill_f32,
            max_depth: (sz0 - min_elev).clamp(1.2, 32.0) as f32,
            kind: meta_kind,
            seed: lake_id,
        });
        outlets.push(LakeOutletRecord {
            comp,
            saddle_u: Some(saddle_u),
            q_floor: 0.0,
            qs_floor: 0.0,
        });
    }

    L1LakeExtraction {
        patches,
        meta_lakes,
        is_lake_node,
        lake_spill_of_cell,
        lake_outlet_info,
        outlets,
        exact_spill_z: exact.spill_z,
        exact_spill_cell: exact.spill_cell,
    }
}

/// Restrained local smoothing (3 passes of `[1, 4, 6, 4, 1]/16`) clamped to `<= max_drift` m from
/// original `4 m` grid vertices, followed by Catmull-Rom midpoint insertion (clamped to `<= max_drift`).
///
/// Stencil radius is strictly `<= 8` vertices (`32 m << 256 m` halo) — ZERO dependence on chain
/// start/end length, guaranteeing `0.000000 m` seam invariance across L1 borders!
fn restrained_catmull_rom_smooth(
    raw_x: &[f64],
    raw_z: &[f64],
    max_drift: f64,
) -> (Vec<f64>, Vec<f64>) {
    let n = raw_x.len();
    if n < 3 {
        return (raw_x.to_vec(), raw_z.to_vec());
    }

    let mut sx = raw_x.to_vec();
    let mut sz = raw_z.to_vec();
    let mut tx = vec![0.0f64; n];
    let mut tz = vec![0.0f64; n];

    for _ in 0..3 {
        tx[0] = sx[0];
        tz[0] = sz[0];
        tx[n - 1] = sx[n - 1];
        tz[n - 1] = sz[n - 1];
        for i in 1..(n - 1) {
            let im2 = i.saturating_sub(2);
            let im1 = i - 1;
            let ip1 = i + 1;
            let ip2 = (i + 2).min(n - 1);
            let mut nx =
                (sx[im2] + 4.0 * sx[im1] + 6.0 * sx[i] + 4.0 * sx[ip1] + sx[ip2]) / 16.0;
            let mut nz =
                (sz[im2] + 4.0 * sz[im1] + 6.0 * sz[i] + 4.0 * sz[ip1] + sz[ip2]) / 16.0;
            // Strictly clamp lateral drift to <= max_drift (2.0 m) from original 4 m thalweg
            let dx = nx - raw_x[i];
            let dz = nz - raw_z[i];
            let d = dx.hypot(dz);
            if d > max_drift {
                let sc = max_drift / d;
                nx = raw_x[i] + dx * sc;
                nz = raw_z[i] + dz * sc;
            }
            tx[i] = nx;
            tz[i] = nz;
        }
        std::mem::swap(&mut sx, &mut tx);
        std::mem::swap(&mut sz, &mut tz);
    }

    // Insert 1 Catmull-Rom midpoint per grid edge -> ~2.0–2.8 m segments (purely local 4-pt stencil!)
    let m = 2 * n - 1;
    let mut out_x = Vec::with_capacity(m);
    let mut out_z = Vec::with_capacity(m);

    for i in 0..(n - 1) {
        out_x.push(sx[i]);
        out_z.push(sz[i]);

        let im1 = i.saturating_sub(1);
        let ip1 = i + 1;
        let ip2 = (i + 2).min(n - 1);
        let mut mx = 0.5625 * (sx[i] + sx[ip1]) - 0.0625 * (sx[im1] + sx[ip2]);
        let mut mz = 0.5625 * (sz[i] + sz[ip1]) - 0.0625 * (sz[im1] + sz[ip2]);
        let base_mx = 0.5 * (raw_x[i] + raw_x[ip1]);
        let base_mz = 0.5 * (raw_z[i] + raw_z[ip1]);
        let dx = mx - base_mx;
        let dz = mz - base_mz;
        let d = dx.hypot(dz);
        if d > max_drift {
            let sc = max_drift / d;
            mx = base_mx + dx * sc;
            mz = base_mz + dz * sc;
        }
        out_x.push(mx);
        out_z.push(mz);
    }
    out_x.push(sx[n - 1]);
    out_z.push(sz[n - 1]);

    (out_x, out_z)
}

/// Interpolates a per-grid-vertex scalar array to the Catmull-Rom subdivided length `2*n - 1`.
#[inline]
fn subdivide_attr(vals: &[f64]) -> Vec<f64> {
    let n = vals.len();
    if n < 2 {
        return vals.to_vec();
    }
    let mut out = Vec::with_capacity(2 * n - 1);
    for i in 0..(n - 1) {
        out.push(vals[i]);
        out.push(0.5 * (vals[i] + vals[i + 1]));
    }
    out.push(vals[n - 1]);
    out
}

/// Enforces acute natural confluence approach angles on a tributary's final 4–6 vertices
/// so no tributary meets a trunk stem at a blunt 90° T- or X-junction.
fn enforce_acute_confluence(
    rx: &mut [f64],
    rz: &mut [f64],
    trunk_tx: f64,
    trunk_tz: f64,
    is_flat_floodplain: bool,
) {
    let n = rx.len();
    if n < 5 {
        return;
    }
    let k_back = 4.min(n - 1);
    let tdx = rx[n - 1] - rx[n - 1 - k_back];
    let tdz = rz[n - 1] - rz[n - 1 - k_back];
    let tlen = tdx.hypot(tdz);
    if tlen < 1e-4 {
        return;
    }
    let ttx = tdx / tlen;
    let ttz = tdz / tlen;
    let cos_ang = ttx * trunk_tx + ttz * trunk_tz;
    // Already acute (<= ~66°)? Nothing to adjust!
    if cos_ang >= 0.40 {
        return;
    }

    // Curve the last few vertices gently upstream along -trunk_dir so the final entry points
    // downstream at an acute angle (~40°–55°). Keep endpoints pinned (confluence vertex untouched).
    let need = (0.55 - cos_ang).clamp(0.0, 1.2);
    let max_shift = if is_flat_floodplain { 3.5 } else { 2.0 };
    let shift_amp = (need * 2.5).min(max_shift);
    let span = 6.min(n - 2);
    for j in 1..span {
        let idx = n - 1 - j;
        let t = j as f64 / span as f64;
        // Smooth bell curve: 0 at confluence (j=0) and 0 at j=span
        let w = (t * std::f64::consts::PI).sin();
        rx[idx] -= trunk_tx * shift_amp * w;
        rz[idx] -= trunk_tz * shift_amp * w;
    }
}

/// Smooth world-coordinate organic lateral spline wandering (`±3..9 m`, wavelength `40..100 m`)
/// that breaks D8 cardinal N-S / E-W straightness on slopes, gorges, plains, and coastal reaches.
///
/// Strictly world-coordinate local (`0.000 m` seam invariance):
/// - Pinned cleanly to `0` at chain endpoints, active confluences, delta apices, lakes, and L1
///   `512 m` borders.
/// - Clamped against real `sample_fn` terrain so shifted centerlines stay inside the valley floor
///   and never climb high walls or drop over ledges.
/// - Anti-folding pass guarantees zero kinks or self-intersections.
#[allow(clippy::too_many_arguments)]
fn apply_organic_lateral_wander<F>(
    fx: &mut [f64],
    fz: &mut [f64],
    fsl: &[f64],
    freg: &[ReachKind],
    confluence_pts: &[usize],
    delta_apices: &[(f64, f64)],
    seed: u64,
    sample_fn: &F,
) where
    F: Fn(f64, f64) -> (f64, f64, f64),
{
    let m = fx.len();
    if m < 5 {
        return;
    }

    let mut arc = vec![0.0f64; m];
    for i in 1..m {
        arc[i] = arc[i - 1] + (fx[i] - fx[i - 1]).hypot(fz[i] - fz[i - 1]);
    }
    let total_len = arc[m - 1];
    if total_len < 16.0 {
        return;
    }

    // Purely local smoothed unit tangents (~16 m window + 2 Gaussian passes)
    let mut ux = vec![0.0f64; m];
    let mut uz = vec![0.0f64; m];
    for i in 0..m {
        let i0 = i.saturating_sub(3);
        let i1 = (i + 3).min(m - 1);
        let dx = fx[i1] - fx[i0];
        let dz = fz[i1] - fz[i0];
        let d = dx.hypot(dz).max(1e-6);
        ux[i] = dx / d;
        uz[i] = dz / d;
    }
    let smooth_1d = |arr: &mut [f64], passes: usize| {
        let n = arr.len();
        let mut tmp = vec![0.0f64; n];
        for _ in 0..passes {
            for i in 0..n {
                let im2 = i.saturating_sub(2);
                let im1 = i.saturating_sub(1);
                let ip1 = (i + 1).min(n - 1);
                let ip2 = (i + 2).min(n - 1);
                tmp[i] =
                    (arr[im2] + 4.0 * arr[im1] + 6.0 * arr[i] + 4.0 * arr[ip1] + arr[ip2]) / 16.0;
            }
            arr.copy_from_slice(&tmp);
        }
    };
    smooth_1d(&mut ux, 2);
    smooth_1d(&mut uz, 2);

    // Precompute arc-distance to nearest active confluence along this chain
    let mut conf_w = vec![1.0f64; m];
    if !confluence_pts.is_empty() {
        for &ci in confluence_pts {
            let s_c = arc[ci.min(m - 1)];
            let lo = ci.saturating_sub(10);
            let hi = (ci + 10).min(m - 1);
            for i in lo..=hi {
                let d_c = (arc[i] - s_c).abs();
                if d_c < 14.0 {
                    conf_w[i] = conf_w[i].min(smoothstep(0.0, 14.0, d_c));
                }
            }
        }
    }

    let mut lat = vec![0.0f64; m];
    let mut nx_arr = vec![0.0f64; m];
    let mut nz_arr = vec![0.0f64; m];

    for i in 0..m {
        let d = ux[i].hypot(uz[i]).max(1e-6);
        let tx = ux[i] / d;
        let tz = uz[i] / d;
        let nx = -tz;
        let nz = tx;
        nx_arr[i] = nx;
        nz_arr[i] = nz;

        if matches!(freg[i], ReachKind::Lake | ReachKind::None) {
            continue;
        }

        // Pin endpoints cleanly (18 m << 256 m halo -> halo-clipped ends do not affect L1 core)
        let mob = smoothstep(0.0, 18.0, arc[i]) * smoothstep(0.0, 18.0, total_len - arc[i]);
        let cw = conf_w[i];
        if mob * cw <= 1e-4 {
            continue;
        }

        let wx = fx[i];
        let wz = fz[i];

        // Pin smoothly to 0 at 512 m L1 tile borders so cross-border crossings sit on the exact
        // canonical 4 m F18 thalweg regardless of halo clipping.
        let dx512 = (wx - (wx / L1_TILE_SIZE_M).round() * L1_TILE_SIZE_M).abs();
        let dz512 = (wz - (wz / L1_TILE_SIZE_M).round() * L1_TILE_SIZE_M).abs();
        let border_w = smoothstep(0.0, 16.0, dx512.min(dz512));
        if border_w <= 1e-4 {
            continue;
        }

        // Taper near delta apices so delta feeder throats stay centered
        let mut delta_w = 1.0f64;
        for &(ax, az) in delta_apices {
            let da = (wx - ax).hypot(wz - az);
            if da < 140.0 {
                delta_w = delta_w.min(smoothstep(40.0, 140.0, da));
            }
        }
        if delta_w <= 1e-4 {
            continue;
        }

        let sl = fsl[i].abs();
        let (base_h, _, base_hard) = sample_fn(wx, wz);
        let soft_plain_t = (1.0 - smoothstep(0.32, 0.52, base_hard))
            * (1.0 - smoothstep(340.0, 385.0, base_h));
        // Strictly inland desert/savanna wadi boost (well above coastal beaches & spot2 mouths).
        let desert_inland_t = soft_plain_t * smoothstep(75.0, 95.0, base_h);

        // Organic wandering amplitude ±3..17.5 m by regime, slope, and soft desert/savanna terrain
        let amp = match freg[i] {
            ReachKind::Braided => 4.2,
            ReachKind::AlpineGorge => {
                // ±5.5 m on steep rocky gorges, ±8.0 m on gentle alpine brooks (e.g. lake inlets/outlets),
                // and up to ±16.0 m sinuous bends on inland soft desert/savanna wadis.
                let base_amp = 8.0 - 2.5 * smoothstep(0.08, 0.40, sl);
                base_amp + 5.5 * soft_plain_t + 2.5 * desert_inland_t
            }
            ReachKind::CoastalMouth => 10.5,
            ReachKind::Meander => 10.0 + 4.5 * soft_plain_t,
            ReachKind::Waterfall => 3.0,
            ReachKind::Lake | ReachKind::None => 0.0,
        };

        // Pure world-coordinate 3-octave phase-modulated wave (wavelengths 118 m, 72 m & 42 m)
        // with ZERO lever-arm amplification for exact seam invariance across L1 tiles.
        let p_mod = f64::from(value2(seed, 0x574E_4400, wx / 110.0, wz / 110.0));
        let th0_x = (std::f64::consts::TAU / 118.0) * wx + 1.1 * p_mod + 0.6;
        let th0_z = (std::f64::consts::TAU / 118.0) * wz + 1.1 * p_mod + 1.4;
        let th1_x = (std::f64::consts::TAU / 72.0) * wx + 1.3 * p_mod;
        let th1_z = (std::f64::consts::TAU / 72.0) * wz + 1.3 * p_mod;
        let th2_x = (std::f64::consts::TAU / 42.0) * wx - 1.1 * p_mod + 1.7;
        let th2_z = (std::f64::consts::TAU / 42.0) * wz - 1.1 * p_mod + 2.3;
        let s_x = 0.42 * f64::from(det_sin(th0_x as f32))
            + 0.38 * f64::from(det_sin(th1_x as f32))
            + 0.20 * f64::from(det_sin(th2_x as f32));
        let s_z = 0.42 * f64::from(det_sin(th0_z as f32))
            + 0.38 * f64::from(det_sin(th1_z as f32))
            + 0.20 * f64::from(det_sin(th2_z as f32));
        // Normalize variance across heading angles on inland wadis/alpine brooks (1.0 on axes,
        // sqrt(2) on 45 deg diagonals) without perturbing coastal river mouths.
        let raw_diag = 1.0 / (tx * tx * tx * tx + tz * tz * tz * tz).sqrt().max(0.5);
        let inland_w = smoothstep(75.0, 95.0, base_h);
        let diag_norm = 1.0 + (raw_diag - 1.0) * inland_w;
        let wave = ((tx * tx * s_x + tz * tz * s_z) * diag_norm).clamp(-1.15, 1.15);

        let mut offset = amp * mob * cw * border_w * delta_w * wave;

        // Clamp against real terrain & downhill bank Z_0 so the shifted centerline NEVER wanders
        // onto a side-slope where the downhill bank drops below W_chan (carve-only invariant!).
        let max_rise = (3.8 + 10.0 * sl).clamp(3.8, 8.0);
        let max_drop = (0.30 + 0.28 * soft_plain_t + 5.0 * sl).clamp(0.30, 1.6);
        for _ in 0..3 {
            if offset.abs() <= 0.25 {
                break;
            }
            let cx_c = wx + nx * offset;
            let cz_c = wz + nz * offset;
            let (cand_h, _, _) = sample_fn(cx_c, cz_c);
            let (bank_l, _, _) = sample_fn(cx_c + nx * 4.0, cz_c + nz * 4.0);
            let (bank_r, _, _) = sample_fn(cx_c - nx * 4.0, cz_c - nz * 4.0);
            let min_bank = bank_l.min(bank_r);
            let wall_excess = (cand_h - (base_h + max_rise)).max(0.0);
            if wall_excess > 0.0 {
                offset /= 1.0 + (wall_excess / 2.5).powi(2);
            }
            let drop_excess = ((base_h - max_drop) - cand_h).max(0.0);
            if drop_excess > 0.0 {
                offset /= 1.0 + (drop_excess / 0.75).powi(2);
            }
            let bank_drop = ((base_h - 0.65) - min_bank).max(0.0);
            if bank_drop > 0.0 {
                offset /= 1.0 + (bank_drop / 0.65).powi(2);
            }
        }
        lat[i] = offset;
    }

    // Smooth lateral offsets and preserve exact zero at endpoints & confluences
    smooth_1d(&mut lat, 2);
    lat[0] = 0.0;
    lat[m - 1] = 0.0;
    for &ci in confluence_pts {
        if ci < m {
            lat[ci] = 0.0;
        }
    }

    // Anti-folding guard: ensure adjacent displaced segments keep forward progress
    for _ in 0..3 {
        let mut any_folded = false;
        for i in 0..(m - 1) {
            let bdx = fx[i + 1] - fx[i];
            let bdz = fz[i + 1] - fz[i];
            let step = bdx.hypot(bdz);
            if step < 1e-4 {
                continue;
            }
            let btx = bdx / step;
            let btz = bdz / step;
            let p0x = fx[i] + nx_arr[i] * lat[i];
            let p0z = fz[i] + nz_arr[i] * lat[i];
            let p1x = fx[i + 1] + nx_arr[i + 1] * lat[i + 1];
            let p1z = fz[i + 1] + nz_arr[i + 1] * lat[i + 1];
            let proj = (p1x - p0x) * btx + (p1z - p0z) * btz;
            if proj < 0.30 * step {
                lat[i] *= 0.65;
                lat[i + 1] *= 0.65;
                any_folded = true;
            }
        }
        if !any_folded {
            break;
        }
        smooth_1d(&mut lat, 1);
        lat[0] = 0.0;
        lat[m - 1] = 0.0;
        for &ci in confluence_pts {
            if ci < m {
                lat[ci] = 0.0;
            }
        }
    }

    for i in 0..m {
        fx[i] += nx_arr[i] * lat[i];
        fz[i] += nz_arr[i] * lat[i];
    }
}

fn extract_l1_chains_and_features<F>(
    gx0: i64,
    gz0: i64,
    elev: &[f64],
    water_z: &[f64],
    parent: &[i32],
    discharge: &[f64],
    sediment: &[f64],
    slope: &[f64],
    regime: &[ReachKind],
    is_river: &[bool],
    is_lake_node: &[bool],
    lake_spill_of_cell: &[f64],
    lake_outlet_info: &[Option<(usize, f64)>],
    mouths: &[MouthRecord],
    q_ref: f64,
    config: Tier0Config,
    seed: u64,
    sample_fn: &F,
) -> (Vec<RiverChain>, Vec<WaterfallSpec>, Vec<BraidCorridorSpec>)
where
    F: Fn(f64, f64) -> (f64, f64, f64),
{
    let n = L1_GRID_N * L1_GRID_N;
    let stride_f = f64::from(L1_STRIDE_M);
    let shore_level = config.sea_level - 1.0;

    let mut children: Vec<Vec<usize>> = vec![Vec::new(); n];
    for u in 0..n {
        if is_river[u] && parent[u] >= 0 {
            children[parent[u] as usize].push(u);
        }
    }

    // Heavy-light decomposition starting from all terminal river nodes
    let mut terminals: Vec<usize> = (0..n)
        .filter(|&u| is_river[u] && (parent[u] < 0 || !is_river[parent[u] as usize]))
        .collect();
    terminals.sort_by_key(|&u| {
        let gx = gx0 + (u % L1_GRID_N) as i64;
        let gz = gz0 + (u / L1_GRID_N) as i64;
        (
            Reverse((discharge[u] * 100.0).round() as i64),
            world_cell_hash_u32(gx, gz, seed ^ 0x5445_524D),
        )
    });

    let delta_apices: Vec<(f64, f64)> = mouths
        .iter()
        .filter(|m| m.is_delta)
        .map(|m| (m.spec.world_x, m.spec.world_z))
        .collect();

    let mut chains: Vec<RiverChain> = Vec::new();
    // (chain, lip vertex, plunge vertex, spec)
    let mut cand_waterfalls: Vec<(usize, usize, usize, WaterfallSpec)> = Vec::new();
    let mut cand_braids: Vec<BraidCorridorSpec> = Vec::new();
    // (chain, braided runs, raw path x/z/Q, path) of every stem with braided runs.
    #[allow(clippy::type_complexity)]
    let mut deferred_braids: Vec<(usize, Vec<(usize, usize, f64, f64)>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<usize>)> = Vec::new();
    let mut in_chain = vec![false; n];
    let mut chain_counter = 0u32;

    // Record trunk downstream tangent, meandered world position, and water_y at every node
    // already assigned to a stem so tributaries connect 100% seamlessly to meandered trunks!
    let mut stem_tangent: Vec<(f32, f32)> = vec![(0.0, 0.0); n];
    let mut stem_wy: Vec<f64> = vec![f64::NAN; n];
    let mut stem_pos: Vec<(f64, f64)> = vec![(f64::NAN, f64::NAN); n];
    // (chain index, vertex) of the stem vertex at each grid node (`u32::MAX`: none), and every
    // confluence as (tributary chain, trunk chain, trunk vertex the tributary ends on).
    let mut stem_ref: Vec<(u32, u32)> = vec![(u32::MAX, 0); n];
    let mut junctions: Vec<(usize, usize, usize)> = Vec::new();
    // Per chain: vertices whose level is fixed by a lake or depression (Priority-Flood spill).
    let mut fixed_level: Vec<Vec<bool>> = Vec::new();

    let mut stem_queue: VecDeque<(usize, bool)> = VecDeque::new();
    for (idx_t, &term) in terminals.iter().enumerate() {
        if !in_chain[term] {
            in_chain[term] = true;
            stem_queue.push_back((term, idx_t == 0));
        }
    }

    while let Some((term_node, is_main)) = stem_queue.pop_front() {
        let mut path = vec![term_node];
        let mut curr = term_node;
        loop {
            let nxt = children[curr]
                .iter()
                .copied()
                .filter(|&c| is_river[c] && !in_chain[c])
                .max_by_key(|&c| {
                    let gx = gx0 + (c % L1_GRID_N) as i64;
                    let gz = gz0 + (c / L1_GRID_N) as i64;
                    (
                        (discharge[c] * 100.0).round() as i64,
                        world_cell_hash_u32(gx, gz, seed),
                    )
                });
            if let Some(nxt_u) = nxt {
                path.push(nxt_u);
                in_chain[nxt_u] = true;
                curr = nxt_u;
            } else {
                break;
            }
        }
        path.reverse();
        // Queue the tributaries feeding every river cell of this stem, its terminal included and
        // before the short-stem skip, so no river subtree is dropped. Which cells form a chain then
        // depends only on the routing, never on where this tile's domain ends.
        for &node in &path {
            let mut tribs: Vec<usize> = children[node]
                .iter()
                .copied()
                .filter(|&c| is_river[c] && !in_chain[c])
                .collect();
            tribs.sort_by_key(|&c| {
                let gx = gx0 + (c % L1_GRID_N) as i64;
                let gz = gz0 + (c / L1_GRID_N) as i64;
                (
                    Reverse((discharge[c] * 100.0).round() as i64),
                    world_cell_hash_u32(gx, gz, seed),
                )
            });
            for tr in tribs {
                in_chain[tr] = true;
                stem_queue.push_back((tr, false));
            }
        }
        if path.len() < 3 {
            continue;
        }

        let last_river = *path.last().unwrap();
        let p_end = parent[last_river];
        let is_tributary = p_end >= 0 && is_river[p_end as usize];
        let trunk_dir = if is_tributary {
            let td = stem_tangent[p_end as usize];
            let l = td.0.hypot(td.1);
            if l > 0.1 {
                Some((f64::from(td.0 / l), f64::from(td.1 / l)))
            } else {
                None
            }
        } else {
            None
        };
        let trunk_wy_target = if is_tributary {
            let tw = stem_wy[p_end as usize];
            if tw.is_finite() { Some(tw) } else { None }
        } else {
            None
        };
        let trunk_pos_target = if is_tributary {
            let tp = stem_pos[p_end as usize];
            if tp.0.is_finite() && tp.1.is_finite() {
                Some(tp)
            } else {
                None
            }
        } else {
            None
        };
        if p_end >= 0 {
            path.push(p_end as usize);
        }

        // Record tangent along this stem for incoming tributaries
        for i in 0..path.len() {
            let i0 = i.saturating_sub(2);
            let i1 = (i + 2).min(path.len() - 1);
            let u0 = path[i0];
            let u1 = path[i1];
            let dx = (u1 % L1_GRID_N) as f32 - (u0 % L1_GRID_N) as f32;
            let dz = (u1 / L1_GRID_N) as f32 - (u0 / L1_GRID_N) as f32;
            let d = dx.hypot(dz);
            if d > 1e-4 {
                stem_tangent[path[i]] = (dx / d, dz / d);
            }
        }

        let orig_start_u = path[0];
        let start_r = orig_start_u / L1_GRID_N;
        let start_c = orig_start_u % L1_GRID_N;
        let touches_halo_start =
            start_r <= 2 || start_r >= L1_GRID_N - 3 || start_c <= 2 || start_c >= L1_GRID_N - 3;

        // Detect exact Priority-Flood lake outlet start at spill-point saddle `(sx, sz)` (or
        // shore-adjacent start): prepend 1 step inside the wet lake (`u_in`) so the outlet
        // river begins seamlessly at `water_y = spill_z` with full `W(Q_lake_out)` and zero dry dam!
        let mut outlet_spill_z: Option<f64> = None;
        let mut starts_from_lake = is_lake_node[orig_start_u];
        if starts_from_lake && lake_spill_of_cell[orig_start_u].is_finite() {
            outlet_spill_z = Some(lake_spill_of_cell[orig_start_u]);
        } else if let Some((u_in, lk_spill)) = lake_outlet_info[orig_start_u] {
            starts_from_lake = true;
            outlet_spill_z = Some(lk_spill);
            path.insert(0, u_in);
        } else if children[orig_start_u].is_empty() {
            // Also detect a chain starting immediately adjacent to a lake rim (e.g., mega-lake shore)
            let mut best_lk: Option<(usize, f64, u32)> = None;
            for &(dc, dr, _, _) in &D8_OFFSETS {
                let nr = start_r as isize + dr;
                let nc = start_c as isize + dc;
                if nr < 0 || nc < 0 || nr >= L1_GRID_N as isize || nc >= L1_GRID_N as isize {
                    continue;
                }
                let v = (nr as usize) * L1_GRID_N + (nc as usize);
                if is_lake_node[v] && lake_spill_of_cell[v].is_finite() {
                    let sp = lake_spill_of_cell[v];
                    let ch = world_cell_hash_u32(gx0 + nc as i64, gz0 + nr as i64, seed);
                    let better = match best_lk {
                        None => true,
                        Some((_, bsp, bh)) => {
                            sp < bsp - 1e-6 || ((sp - bsp).abs() <= 1e-6 && ch < bh)
                        }
                    };
                    if better {
                        best_lk = Some((v, sp, ch));
                    }
                }
            }
            if let Some((u_in, lk_spill, _)) = best_lk {
                starts_from_lake = true;
                outlet_spill_z = Some(lk_spill);
                path.insert(0, u_in);
            }
        }
        let is_true_headwater =
            !touches_halo_start && !starts_from_lake && children[orig_start_u].is_empty();

        let last_path_u = *path.last().unwrap();
        let inlet_spill_z = if is_lake_node[last_path_u] && lake_spill_of_cell[last_path_u].is_finite()
        {
            Some(lake_spill_of_cell[last_path_u])
        } else {
            None
        };

        let mut rx: Vec<f64> = Vec::with_capacity(path.len() + 2);
        let mut rz: Vec<f64> = Vec::with_capacity(path.len() + 2);
        let mut rwz: Vec<f64> = Vec::with_capacity(path.len() + 2);
        let mut rbed: Vec<f64> = Vec::with_capacity(path.len() + 2);
        let mut rq: Vec<f64> = Vec::with_capacity(path.len() + 2);
        let mut rqs: Vec<f64> = Vec::with_capacity(path.len() + 2);
        let mut rsl: Vec<f64> = Vec::with_capacity(path.len() + 2);
        let mut rreg: Vec<ReachKind> = Vec::with_capacity(path.len() + 2);

        for (pi, &u) in path.iter().enumerate() {
            let c = u % L1_GRID_N;
            let r = u / L1_GRID_N;
            rx.push((gx0 + c as i64) as f64 * stride_f);
            rz.push((gz0 + r as i64) as f64 * stride_f);
            if pi == 0 && outlet_spill_z.is_some() {
                let lk_sp = outlet_spill_z.unwrap();
                let u_saddle = path[1.min(path.len() - 1)];
                rwz.push(lk_sp);
                rbed.push(elev[u]);
                rq.push(discharge[u_saddle]);
                rqs.push(sediment[u_saddle]);
                rsl.push(slope[u_saddle]);
                rreg.push(regime[u_saddle]);
            } else {
                rwz.push(if pi == 1 && outlet_spill_z.is_some() {
                    outlet_spill_z.unwrap()
                } else {
                    water_z[u]
                });
                rbed.push(elev[u]);
                rq.push(discharge[u]);
                rqs.push(sediment[u]);
                rsl.push(slope[u]);
                rreg.push(regime[u]);
            }
        }

        // Extend coastal-terminating chains across the shoreline into genuine ocean water
        // (`elev < shore_level - 1.5`) so beach sand NEVER forms a dry dam blocking the river mouth.
        // Priority-Flood sets `parent = -1` once `elev <= shore_level`, so after `parent` ends we
        // continue stepping downhill across forward D8 neighbors (deterministic world-hash tiebreak,
        // bounded to 8 × 4 m = 32 m << 256 m halo to preserve 0.000000 m L1 tile seams).
        let mut reaches_sea =
            inlet_spill_z.is_none() && !is_tributary && *rbed.last().unwrap() <= shore_level + 1.5;
        if reaches_sea {
            let mut last_node = *path.last().unwrap();
            let mut ext_seen: Vec<usize> = Vec::with_capacity(10);
            if path.len() >= 2 {
                ext_seen.push(path[path.len() - 2]);
            }
            ext_seen.push(last_node);
            for _ in 0..8 {
                if *rbed.last().unwrap() < config.sea_level - 1.25 {
                    break;
                }
                let np = parent[last_node];
                let next_node = if np >= 0 && !ext_seen.contains(&(np as usize)) {
                    Some(np as usize)
                } else {
                    let lr = last_node / L1_GRID_N;
                    let lc = last_node % L1_GRID_N;
                    let (dir_x, dir_z) = if rx.len() >= 2 {
                        let dx = rx[rx.len() - 1] - rx[rx.len() - 2];
                        let dz = rz[rz.len() - 1] - rz[rz.len() - 2];
                        let len = dx.hypot(dz).max(1e-6);
                        (dx / len, dz / len)
                    } else {
                        (0.0, 0.0)
                    };
                    let mut best: Option<(usize, f64, f64, u32)> = None;
                    for &(dc, dr, _, dscale) in &D8_OFFSETS {
                        let nr = lr as isize + dr;
                        let nc = lc as isize + dc;
                        if nr < 0
                            || nc < 0
                            || nr >= L1_GRID_N as isize
                            || nc >= L1_GRID_N as isize
                        {
                            continue;
                        }
                        let v = (nr as usize) * L1_GRID_N + (nc as usize);
                        if ext_seen.contains(&v) {
                            continue;
                        }
                        let dot = (dc as f64 * dir_x + dr as f64 * dir_z) / dscale;
                        if dot < -0.25 {
                            continue;
                        }
                        let ev = elev[v];
                        let ch = world_cell_hash_u32(gx0 + nc as i64, gz0 + nr as i64, seed);
                        let better = match best {
                            None => true,
                            Some((_, bev, bdot, bh)) => {
                                ev < bev - 1e-4
                                    || ((ev - bev).abs() <= 1e-4
                                        && (dot > bdot + 1e-4
                                            || ((dot - bdot).abs() <= 1e-4 && ch < bh)))
                            }
                        };
                        if better {
                            best = Some((v, ev, dot, ch));
                        }
                    }
                    best.map(|(v, _, _, _)| v)
                };
                if let Some(nu) = next_node {
                    ext_seen.push(nu);
                    rx.push((gx0 + (nu % L1_GRID_N) as i64) as f64 * stride_f);
                    rz.push((gz0 + (nu / L1_GRID_N) as i64) as f64 * stride_f);
                    rwz.push(config.sea_level);
                    rbed.push(elev[nu]);
                    rq.push(*rq.last().unwrap());
                    rqs.push(*rqs.last().unwrap());
                    rsl.push(0.002);
                    rreg.push(ReachKind::CoastalMouth);
                    last_node = nu;
                } else {
                    break;
                }
            }
            reaches_sea = *rbed.last().unwrap() <= shore_level;
        }

        // Enforce strictly monotonic downstream water_z on raw chain, and bounded-window (16-cell
        // = 64 m << 256 m halo) upstream max on Q so Leopold-Maddock width stays smooth without
        // leaking upstream Q from outside an adjacent L1 tile's halo!
        for k in 1..rwz.len() {
            if rwz[k] > rwz[k - 1] {
                rwz[k] = rwz[k - 1];
            }
        }
        for w in &mut rwz {
            *w = w.max(config.sea_level);
        }
        {
            const Q_WIN: usize = 4;
            let rq_orig = rq.clone();
            for k in 0..rq.len() {
                let lo = k.saturating_sub(Q_WIN);
                let mut qm = rq_orig[k];
                for &qv in &rq_orig[lo..k] {
                    if qv > qm {
                        qm = qv;
                    }
                }
                rq[k] = qm;
            }
        }

        // If this tributary joins a meandered trunk whose centerline shifted, smoothly blend the
        // tributary's final 6 grid vertices (~24 m) onto the exact meandered trunk vertex so the
        // confluence NEVER has a dry gap!
        if let Some((tx_end, tz_end)) = trunk_pos_target {
            let n_r = rx.len();
            let ddx = tx_end - rx[n_r - 1];
            let ddz = tz_end - rz[n_r - 1];
            if ddx.hypot(ddz) > 1e-4 {
                let span = 7.min(n_r - 1);
                for j in 0..=span {
                    let idx = n_r - 1 - j;
                    let w = smoothstep(span as f64, 0.0, j as f64);
                    rx[idx] += ddx * w;
                    rz[idx] += ddz * w;
                }
            }
        }

        // Enforce acute natural confluence angle on tributaries (eliminates 90° T/X-junctions)
        if let Some((mtx, mtz)) = trunk_dir {
            let flat_fp = *rsl.last().unwrap_or(&0.0) < 0.015;
            enforce_acute_confluence(&mut rx, &mut rz, mtx, mtz, flat_fp);
        }

        // Braided runs (raw path indices `s0..=s1`, corridor half-width, minimum length).
        let mut braid_runs: Vec<(usize, usize, f64, f64)> = Vec::new();
        // Extract contiguous braided piedmont corridors along this chain (before meander offset),
        // partitioned at canonical world-hash local-maximum breakpoints (W = 12 grid cells ≈ 48..68 m).
        // A corridor is built only from vertices at least `BRAID_MAX_HALF_WIDTH_M` inside this
        // tile's core, so the whole corridor lies in the core: this tile is the only one that ever
        // evaluates it, and it is built from this tile's own data (regime, discharge and levels in
        // a halo are not those of the tile that owns the columns there).
        let in_braid_core = |u: usize| -> bool {
            let inset = (BRAID_MAX_HALF_WIDTH_M / stride_f).ceil() as usize;
            let lo = L1_HALO_CELLS + inset;
            let hi = L1_HALO_CELLS + L1_CORE_CELLS - inset;
            (lo..=hi).contains(&(u % L1_GRID_N)) && (lo..=hi).contains(&(u / L1_GRID_N))
        };
        let is_braid_v = |k: usize| rreg[k] == ReachKind::Braided && in_braid_core(path[k]);
        let mut k = 0usize;
        while k < path.len() {
            if is_braid_v(k) {
                let run_start = k;
                while k + 1 < path.len() && is_braid_v(k + 1) {
                    k += 1;
                }
                let run_end = k;
                if run_end > run_start {
                    const BRAID_SPLIT_W: usize = 12;
                    let run_len = run_end - run_start + 1;
                    let mut hashes = Vec::with_capacity(run_len);
                    for &u in &path[run_start..=run_end] {
                        let gx_u = gx0 + (u % L1_GRID_N) as i64;
                        let gz_u = gz0 + (u / L1_GRID_N) as i64;
                        hashes.push(world_cell_hash_u32(gx_u, gz_u, seed ^ 0x4252_5350));
                    }
                    let mut splits: Vec<usize> = vec![run_start];
                    if run_len > 2 * BRAID_SPLIT_W {
                        for local_i in BRAID_SPLIT_W..(run_len - BRAID_SPLIT_W) {
                            let h_i = hashes[local_i];
                            let mut is_local_max = true;
                            for local_j in (local_i - BRAID_SPLIT_W)..=(local_i + BRAID_SPLIT_W) {
                                if local_j != local_i && hashes[local_j] >= h_i {
                                    is_local_max = false;
                                    break;
                                }
                            }
                            if is_local_max {
                                splits.push(run_start + local_i);
                            }
                        }
                    }
                    splits.push(run_end);

                    let min_braid_len = if splits.len() > 2 { 48.0 } else { 60.0 };
                    for seg_w in splits.windows(2) {
                        let s0 = seg_w[0];
                        let s1 = seg_w[1];
                        let dx_b = rx[s1] - rx[s0];
                        let dz_b = rz[s1] - rz[s0];
                        let len_b = dx_b.hypot(dz_b);
                        if len_b < min_braid_len {
                            continue;
                        }
                        let half_w = braid_half_width(rq[(s0 + s1) / 2], q_ref);
                        // Levels are set later from the final chain model (rule 4).
                        braid_runs.push((s0, s1, half_w, min_braid_len));
                    }
                }
            }
            k += 1;
        }

        // Restrained local smoothing + Catmull-Rom midpoints (clamped <= 2.0 m lateral drift,
        // purely local stencil -> 0.000000 m seam invariance across L1 borders!).
        let (mut fx, mut fz) = restrained_catmull_rom_smooth(&rx, &rz, 2.0);
        let m = fx.len();
        let fwz_sub = subdivide_attr(&rwz);
        let fbed_sub = subdivide_attr(&rbed);
        let mut fq_sub = subdivide_attr(&rq);
        let fqs_sub = subdivide_attr(&rqs);
        let fsl_sub = subdivide_attr(&rsl);
        let mut freg = Vec::with_capacity(m);
        for i in 0..(rreg.len() - 1) {
            freg.push(rreg[i]);
            freg.push(rreg[i]);
        }
        freg.push(*rreg.last().unwrap());

        // Smooth Q slightly along the subdivided chain (purely local 5-tap pass, NO infinite-horizon
        // carry!) so Leopold-Maddock W(Q) and D(Q) vary smoothly with 0.000 m seam invariance.
        if m >= 5 {
            let mut q_tmp = fq_sub.clone();
            for _ in 0..3 {
                for i in 1..(m - 1) {
                    let im2 = i.saturating_sub(2);
                    let ip2 = (i + 2).min(m - 1);
                    q_tmp[i] = (fq_sub[im2]
                        + 4.0 * fq_sub[i - 1]
                        + 6.0 * fq_sub[i]
                        + 4.0 * fq_sub[i + 1]
                        + fq_sub[ip2])
                        / 16.0;
                }
                fq_sub.copy_from_slice(&q_tmp);
            }
        }

        // Braid belt half-width carried by each subdivided vertex (0 off braided reaches). It comes
        // from the reach itself (regime and discharge), not from whether this tile owns a corridor
        // there, so every tile that holds the vertex gives the chain the same pools and floor.
        let mut braided_raw = vec![false; rreg.len()];
        let mut k = 0usize;
        while k < rreg.len() {
            if rreg[k] != ReachKind::Braided {
                k += 1;
                continue;
            }
            let k0 = k;
            let mut len = 0.0f64;
            while k + 1 < rreg.len() && rreg[k + 1] == ReachKind::Braided {
                len += (rx[k + 1] - rx[k]).hypot(rz[k + 1] - rz[k]);
                k += 1;
            }
            if len >= BRAID_MIN_REACH_M {
                braided_raw[k0..=k].fill(true);
            }
            k += 1;
        }
        let braid_hw_v: Vec<f64> = (0..m)
            .map(|i| {
                let (a, b) = (i / 2, (i + 1) / 2);
                if braided_raw[a.min(rreg.len() - 1)] && braided_raw[b.min(rreg.len() - 1)] {
                    braid_half_width(fq_sub[i], q_ref)
                } else {
                    0.0
                }
            })
            .collect();

        // Collect active confluence vertex indices along this chain (purely local to river network)
        let mut confluence_pts: Vec<usize> = Vec::new();
        for (pi, &u) in path.iter().enumerate() {
            if children[u].len() >= 2 {
                confluence_pts.push((pi * 2).min(m - 1));
            }
        }

        // Smooth world-coord lateral spline wandering (±3..9 m, wavelength 40..100 m),
        // clamped inside the valley floor and pinned at confluences/L1 borders.
        apply_organic_lateral_wander(
            &mut fx,
            &mut fz,
            &fsl_sub,
            &freg,
            &confluence_pts,
            &delta_apices,
            seed,
            sample_fn,
        );

        // Apply Kinoshita meanders STRICTLY on wide, low-gradient inland alluvial floodplains
        // (S < 0.015, ReachKind::Meander). Pass grounded water elevations so depressions never
        // distort valley-wall / drop-off containment checks.
        let mut meander_sl = vec![0.10f64; m];
        let mut meander_wz = vec![0.0f64; m];
        for i in 0..m {
            let (sh_i, _, _) = sample_fn(fx[i], fz[i]);
            let wz_g = fwz_sub[i]
                .min(if fwz_sub[i] > sh_i + 0.5 {
                    sh_i - 0.25
                } else {
                    sh_i - 0.15
                })
                .max(config.sea_level);
            meander_wz[i] = wz_g;
            let s_val = fsl_sub[i].abs();
            if s_val < 0.024 && freg[i] == ReachKind::Meander {
                // Check local tangent normal ±24 m for wide floodplain clearance
                let i0 = i.saturating_sub(1);
                let i1 = (i + 1).min(m - 1);
                let dx = fx[i1] - fx[i0];
                let dz = fz[i1] - fz[i0];
                let dl = dx.hypot(dz).max(1e-6);
                let nx = -dz / dl;
                let nz = dx / dl;
                let (hl, _, _) = sample_fn(fx[i] + nx * 24.0, fz[i] + nz * 24.0);
                let (hr, _, _) = sample_fn(fx[i] - nx * 24.0, fz[i] - nz * 24.0);
                let wall_l = (hl - wz_g).abs();
                let wall_r = (hr - wz_g).abs();
                if wall_l < 8.5 && wall_r < 8.5 {
                    // Scale [0, 0.024] -> [0, 0.055] so meander.rs slope_taper zeroes right at 0.024
                    meander_sl[i] = s_val * (0.055 / 0.024);
                }
            }
        }

        super::meander::apply_chain_kinoshita_meanders(
            &mut fx,
            &mut fz,
            &meander_wz,
            &fq_sub,
            &meander_sl,
            &freg,
            q_ref,
            seed,
            &delta_apices,
            sample_fn,
        );

        // Rule 1 (thalweg first): the channel half-width estimate W ∝ Q^0.5 used for the
        // cross-section search and for the valley-floor window below.
        let hw_est: Vec<f64> = fq_sub
            .iter()
            .map(|&q| (2.1 * (q / q_ref).max(0.05).sqrt()).clamp(1.0, 14.0))
            .collect();
        apply_thalweg_shift(&mut fx, &mut fz, &hw_est, &confluence_pts, sample_fn);

        // Compute arc length along final smoothed & meandered polyline
        let mut arc_res = vec![0.0f64; m];
        for i in 1..m {
            arc_res[i] = arc_res[i - 1] + (fx[i] - fx[i - 1]).hypot(fz[i] - fz[i - 1]);
        }
        let total_arc_res = arc_res[m - 1];

        let end_x = fx[m - 1];
        let end_z = fz[m - 1];
        let feeds_delta = delta_apices
            .iter()
            .any(|&(ax, az)| (end_x - ax).hypot(end_z - az) < 220.0);
        let is_tidal_estuary = reaches_sea && !feeds_delta;

        // Ground water_y <= f18_h and compute Leopold-Maddock W ∝ Q^0.50 (2..42 m), D ∝ Q^0.40 (1..6.5 m)
        let mut fwz = Vec::with_capacity(m);
        let mut fhw = Vec::with_capacity(m);
        let mut fdp = Vec::with_capacity(m);
        let mut fvw = Vec::with_capacity(m);
        let mut flv = Vec::with_capacity(m);

        // Invariant 1 & 2: Single Barnes Priority-Flood water-level field W_pf inside ALL hydrated
        // depressions + strictly carve-only W_chan = min(Z_0, min_bank_Z0) - h_inc (h_inc >= 0.65 m)
        // on non-depression slopes + M1 backwater physics (zero magic 16 m inlet constant!).
        let mut surf_h_arr = Vec::with_capacity(m);
        let mut hard_arr = Vec::with_capacity(m);
        let mut wy_raw = Vec::with_capacity(m);
        let mut dep_pf_arr = vec![f64::NAN; m];
        // Rule 2: valley floor F(s) at chain vertex `i` = the lower side's median ground
        // 8..16 m beyond the channel edge, and never above the lowest ground of the bank band
        // (thalweg and 1..3 m beyond the edge). Standing or flowing water counts as floor at its
        // surface: another river's water level, another lake's spill level. A water surface is an
        // exact level, so it carries no terrain-mismatch margin (it is returned + margin, i.e. the
        // river may sit at, never above, a neighbouring water surface). The river's own
        // source/sink lake is not a floor (NaN = no sample): its level is the basin's (rule 5).
        let mut own_nodes = path.clone();
        own_nodes.sort_unstable();
        let is_own_lake = |sp: f64| -> bool {
            [outlet_spill_z, inlet_spill_z]
                .iter()
                .flatten()
                .any(|&own| (own - sp).abs() <= 1e-6)
        };
        let floor_at = |x: f64, z: f64| -> f64 {
            let (h, _, _) = sample_fn(x, z);
            let c = (x / stride_f).round() as i64 - gx0;
            let r = (z / stride_f).round() as i64 - gz0;
            if c >= 0 && r >= 0 && c < L1_GRID_N as i64 && r < L1_GRID_N as i64 {
                let u = r as usize * L1_GRID_N + c as usize;
                let sp = lake_spill_of_cell[u];
                if sp.is_finite() && is_lake_node[u] && h < sp {
                    return if is_own_lake(sp) {
                        f64::NAN
                    } else {
                        sp + VALLEY_FLOOR_MARGIN_M
                    };
                }
                if is_river[u]
                    && own_nodes.binary_search(&u).is_err()
                    && water_z[u].is_finite()
                    && water_z[u] < h
                {
                    return h.min(water_z[u] + VALLEY_FLOOR_MARGIN_M);
                }
            }
            h
        };
        let valley_floor = |i: usize, surf_h: f64| -> f64 {
            let (nx, nz) = chain_normal(&fx, &fz, i);
            // A braided vertex's water spreads across its corridor, so its floor lies beyond that.
            let edge = hw_est[i].max(BRAID_WET_HALF_WIDTH_FRAC * braid_hw_v[i]);
            let mut side_med = [0.0f64; 2];
            let mut band_min = surf_h;
            for (si, sgn) in [1.0f64, -1.0].into_iter().enumerate() {
                let mut v = [0.0f64; 5];
                let mut n_v = 0usize;
                for &d in &VALLEY_FLOOR_OFFSETS_M {
                    let o = sgn * (edge + d);
                    let f = floor_at(fx[i] + nx * o, fz[i] + nz * o);
                    if !f.is_nan() {
                        v[n_v] = f;
                        n_v += 1;
                    }
                }
                side_med[si] = median_of(&mut v[..n_v]);
                for d in [1.0f64, 3.0] {
                    let o = sgn * (edge + d);
                    band_min = band_min.min(floor_at(fx[i] + nx * o, fz[i] + nz * o));
                }
            }
            side_med[0].min(side_med[1]).min(band_min)
        };
        let mut floor_cap = vec![f64::INFINITY; m];
        for pt_i in 0..m {
            let (surf_h, _, hd) = sample_fn(fx[pt_i], fz[pt_i]);
            surf_h_arr.push(surf_h);
            hard_arr.push(hd);

            // Check hydrated Barnes Priority-Flood depression field W_pf at this vertex
            let fc = (fx[pt_i] / stride_f).floor() as i64 - gx0;
            let fr = (fz[pt_i] / stride_f).floor() as i64 - gz0;
            let mut v_dep_wz = f64::NAN;
            if fc >= 0 && fr >= 0 && fc + 1 < L1_GRID_N as i64 && fr + 1 < L1_GRID_N as i64 {
                let c0 = fc as usize;
                let r0 = fr as usize;
                for &(dr, dc) in &[(0usize, 0usize), (0, 1), (1, 0), (1, 1)] {
                    let wz_c = lake_spill_of_cell[(r0 + dr) * L1_GRID_N + (c0 + dc)];
                    if wz_c.is_finite() && surf_h < wz_c - 0.05 {
                        v_dep_wz = if v_dep_wz.is_finite() {
                            v_dep_wz.max(wz_c)
                        } else {
                            wz_c
                        };
                    }
                }
            }
            dep_pf_arr[pt_i] = v_dep_wz;

            if v_dep_wz.is_finite() {
                wy_raw.push(v_dep_wz.max(config.sea_level));
            } else {
                // Rules 2-3: W_chan = Z_thalweg - h_inc, capped by the valley floor F(s) - 1.5 m.
                let h_inc = (0.65 + 0.15 * (1.0 - hd)).clamp(0.65, 0.90);
                let f_cap = valley_floor(pt_i, surf_h) - VALLEY_FLOOR_MARGIN_M;
                floor_cap[pt_i] = f_cap;
                wy_raw.push((surf_h - h_inc).min(f_cap).max(config.sea_level));
            }
        }
        // Lithology-aware long-profile grading: smooth soft/moderate reaches toward concave-up
        // equilibrium, preserve crisp vertical knickpoints over resistant strata/escarpments,
        // and shape irregular natural step-pools on steep reaches.
        let (mut wy_smooth, knickpoints) = super::waterfalls::grade_long_profile(
            &fx,
            &fz,
            &arc_res,
            &surf_h_arr,
            &hard_arr,
            &wy_raw,
            &fsl_sub,
            &freg,
            config.sea_level,
            seed,
        );
        // Rule 3: grading smooths, it never lifts a level above its valley floor cap.
        for i in 0..m {
            wy_smooth[i] = wy_smooth[i].min(floor_cap[i].max(config.sea_level));
        }
        // Restore exact Barnes W_pf inside hydrated depressions & apply M1 Backwater Physics:
        // along any flow path entering a depression of spill elevation W_pf, wherever the incised
        // channel bed Z_bed(s) = W_chan(s) - depth(Q) < W_pf, backwater fills the drowned mouth
        // flat to W_pf. Upstream where Z_bed(s) >= W_pf, W_chan(s) rises monotonically strictly
        // below Z_0(s). Zero magic 16 m constant!
        for i in 0..m {
            if dep_pf_arr[i].is_finite() {
                wy_smooth[i] = dep_pf_arr[i].max(config.sea_level);
            }
        }
        if let Some(lk_sp) = outlet_spill_z {
            let sp_cl = lk_sp.max(config.sea_level);
            if m > 0 {
                wy_smooth[0] = sp_cl;
            }
        }
        // Propagate M1 backwater upstream from every depression/lake-inlet spill elevation W_pf
        let apply_m1_backwater = |wy_arr: &mut [f64], start_idx: usize, w_pf: f64| {
            let w_pf_c = w_pf.max(config.sea_level);
            for j in (0..=start_idx).rev() {
                let q_r = (fq_sub[j] / q_ref).max(0.05);
                let dp_est = (1.7 * q_r.powf(0.40)).clamp(1.0, 6.5);
                let z_bed = wy_arr[j] - dp_est;
                if z_bed < w_pf_c {
                    // Drowned mouth: backwater holds water surface flat at W_pf (never above Z_0)
                    wy_arr[j] = w_pf_c.min(surf_h_arr[j] - 0.15).max(config.sea_level);
                    if dep_pf_arr[j].is_finite() {
                        wy_arr[j] = w_pf_c;
                    }
                } else {
                    break;
                }
            }
        };
        if let Some(in_sp) = inlet_spill_z {
            if m > 0 {
                wy_smooth[m - 1] = in_sp.max(config.sea_level);
                apply_m1_backwater(&mut wy_smooth, m - 1, in_sp);
            }
        }
        for i in (0..m).rev() {
            if dep_pf_arr[i].is_finite() {
                apply_m1_backwater(&mut wy_smooth, i, dep_pf_arr[i]);
            }
        }
        // Smoothly blend the last 28 m of every tributary down to match the receiving trunk's
        // exact water_y at the confluence so no tributary steps abruptly above a main stem.
        if let Some(target_wy) = trunk_wy_target {
            let s_end = arc_res[m - 1];
            for i in (0..m).rev() {
                let d_end = s_end - arc_res[i];
                if d_end > 28.0 {
                    break;
                }
                let t_c = smoothstep(28.0, 0.0, d_end);
                if wy_smooth[i] > target_wy {
                    wy_smooth[i] = wy_smooth[i] * (1.0 - t_c) + target_wy * t_c;
                }
            }
        }
        for i in 1..m {
            if wy_smooth[i] > wy_smooth[i - 1] {
                wy_smooth[i] = wy_smooth[i - 1];
            }
        }
        for pt_i in 0..m {
            let wz_v = wy_smooth[pt_i].max(config.sea_level);

            let q_v = fq_sub[pt_i];
            let sl_v = fsl_sub[pt_i];
            let reg_v = freg[pt_i];

            // Leopold-Maddock downstream hydraulic geometry:
            // W ∝ Q^0.50 (clamped 2..42 m full width -> 1.0..21.0 m half-width)
            // D ∝ Q^0.40 (clamped 1.0..6.5 m)
            let q_ratio = (q_v / q_ref).max(0.05);
            let full_w = (4.2 * q_ratio.sqrt()).clamp(2.0, 42.0);
            let mut hw = 0.5 * full_w;
            let mut dp = (1.7 * q_ratio.powf(0.40)).clamp(1.0, 6.5);

            let soft_wadi_w = (1.0 - smoothstep(0.32, 0.52, hard_arr[pt_i]))
                * smoothstep(config.sea_level + 3.5, config.sea_level + 9.0, wz_v)
                * (1.0 - smoothstep(config.sea_level + 295.0, config.sea_level + 340.0, wz_v));

            // Smooth headwater taper ONLY on genuine headwaters (never on halo-clipped entries!)
            if is_true_headwater && !starts_from_lake && arc_res[pt_i] < 55.0 {
                let head_t = smoothstep(0.0, 55.0, arc_res[pt_i]);
                hw *= head_t;
                dp = 0.35 + (dp - 0.35) * head_t;
            }

            // Organic low-frequency world-coordinate width variation along chain:
            // swells and pinches across 0.65x..1.75x on soft desert/savanna/mid-elevation streams
            // so they NEVER look like constant-width canals, while remaining 100% seam-invariant.
            let w_n1 = f64::from(value2(seed, 719, fx[pt_i] / 85.0, fz[pt_i] / 85.0));
            let w_n2 = f64::from(value2(seed, 720, fx[pt_i] / 34.0, fz[pt_i] / 34.0));
            let w_noise = (0.68 * w_n1 + 0.32 * w_n2).clamp(-1.0, 1.0);
            let width_mult = if w_noise >= 0.0 {
                1.0 + (0.32 + 0.43 * soft_wadi_w) * w_noise
            } else {
                1.0 + (0.22 + 0.13 * soft_wadi_w) * w_noise
            };
            // Gently widen gentle-slope soft desert/savanna washes (+16%) so flat desert wadis
            // (`spot4`) and savanna streams (`spot1`) read like natural washes, while steep
            // inland/gorge slopes narrow physically via Manning continuity (higher slope -> higher
            // velocity -> narrower channel, never 15–40 m wide sloping canals).
            let gentle_wadi_w = soft_wadi_w * (1.0 - smoothstep(0.02, 0.05, sl_v));
            let wadi_widen = 1.0 + 0.16 * gentle_wadi_w;
            let hw_before_mod = hw;
            hw = (hw * width_mult * wadi_widen).clamp(0.0, 21.0);
            let inland_slope_t = smoothstep(config.sea_level + 10.0, config.sea_level + 22.0, wz_v);
            let near_lake_outlet = outlet_spill_z.is_some() && arc_res[pt_i] < 36.0;
            if inland_slope_t > 0.0 && sl_v > 0.003 && !near_lake_outlet {
                let slope_cap = if sl_v >= 0.06 || reg_v == ReachKind::AlpineGorge {
                    3.5
                } else {
                    let s_t = smoothstep(0.003, 0.009, sl_v);
                    21.0 * (1.0 - s_t) + 3.8 * s_t
                };
                let eff_cap = 21.0 * (1.0 - inland_slope_t) + slope_cap * inland_slope_t;
                hw = hw.min(eff_cap);
            }
            if hw_before_mod >= 1.15 {
                hw = hw.max(1.15);
            }

            // Natural tidal estuary widening, smooth 120 m flare into delta apex, or soft 26 m
            // alpine lake inlet/outlet mouth flare (kills Q-tip stick entries/exits on tarns!).
            let dist_to_mouth = total_arc_res - arc_res[pt_i];
            if is_tidal_estuary && dist_to_mouth < 140.0 {
                let est_t = smoothstep(140.0, 0.0, dist_to_mouth);
                hw = (hw * (1.0 + 0.65 * est_t)).min(20.0);
                let bar_t = smoothstep(32.0, 0.0, dist_to_mouth);
                let shallow_dp = dp.min(1.35);
                dp = ((dp + 0.45 * est_t * (1.0 - bar_t)) * (1.0 - bar_t) + shallow_dp * bar_t)
                    .clamp(1.0, 5.5);
            } else if feeds_delta && dist_to_mouth < 120.0 {
                let flare_t = smoothstep(120.0, 0.0, dist_to_mouth);
                hw = (hw * (1.0 + 0.35 * flare_t)).min(21.0);
                let bar_t = smoothstep(32.0, 0.0, dist_to_mouth);
                dp = (dp * (1.0 - bar_t) + dp.min(1.35) * bar_t).clamp(1.0, 5.5);
            }
            if outlet_spill_z.is_some() && arc_res[pt_i] < 26.0 {
                let flare_t = smoothstep(26.0, 0.0, arc_res[pt_i]);
                hw = (hw * (1.0 + 0.65 * flare_t)).min(hw + 2.8).min(18.0);
            }
            if inlet_spill_z.is_some() && dist_to_mouth < 26.0 {
                let flare_t = smoothstep(26.0, 0.0, dist_to_mouth);
                hw = (hw * (1.0 + 0.65 * flare_t)).min(hw + 2.8).min(18.0);
            }

            let upland_t = smoothstep(config.sea_level + 12.0, config.sea_level + 22.0, wz_v);
            let coastal_t =
                1.0 - smoothstep(config.sea_level + 1.0, config.sea_level + 9.0, wz_v);
            let is_m = if reg_v == ReachKind::Meander { 1.0 } else { 0.0 };
            let is_b = if reg_v == ReachKind::Braided { 1.0 } else { 0.0 };
            let mut vw = (hw + 9.0 + 3.5 * is_m + 10.0 * coastal_t) * (1.0 - upland_t)
                + (hw + 12.0) * upland_t;
            // Ensure soft desert/savanna wadis have BVH valley width >= hw + 21 m so the full
            // 10–18 block angle-of-repose sand bank flare in mod.rs is never clipped.
            if soft_wadi_w > 0.0 {
                let wadi_vw_floor = (hw + 12.0 + 10.0 * soft_wadi_w).min(56.0);
                if wadi_vw_floor > vw {
                    vw = wadi_vw_floor;
                }
            }
            // Generous valley_width on steep mountain/gorge reaches (`>= (hw*3.0 + 22).min(54)`)
            // and even wider on soft desert wadis (`>= (hw*3.5 + 28).min(56)`) for gentle sand slopes.
            let steep_vw_t = if reg_v == ReachKind::AlpineGorge {
                1.0
            } else {
                smoothstep(0.015, 0.040, sl_v)
            };
            if steep_vw_t > 0.0 {
                vw *= 1.0 + 0.25 * steep_vw_t;
                let steep_floor = (hw * (3.0 + 0.5 * soft_wadi_w) + 22.0 + 6.0 * soft_wadi_w)
                    .min(56.0);
                if steep_floor > vw {
                    vw += (steep_floor - vw) * steep_vw_t;
                }
            }
            let lv = (0.55 + 0.85 * is_m + 0.40 * is_b)
                * (1.0 - upland_t * 0.75)
                * (1.0 - 0.60 * coastal_t);

            fwz.push(wz_v);
            fhw.push(hw);
            fdp.push(dp);
            fvw.push(vw);
            flv.push(lv);
        }

        // Rule 4: wide water is flat (pools + narrow rapids).
        let basin_v: Vec<bool> = dep_pf_arr.iter().map(|w| w.is_finite()).collect();
        let braided_v: Vec<bool> = braid_hw_v.iter().map(|&h| h > 0.0).collect();
        pool_wide_reaches(&mut fwz, &mut fhw, &basin_v, &braided_v);
        // Final valley width (rule 6): the bench sits between the channel and the graded wall,
        // and the wall reaches at least 16 m beyond the channel edge.
        for (vw, &hw) in fvw.iter_mut().zip(fhw.iter()) {
            *vw = (*vw + f64::from(super::safety::BENCH_WIDTH_M))
                .max(hw + f64::from(super::safety::VALLEY_WALL_MIN_M));
        }

        // Record final trunk water_y and meandered position at grid nodes for incoming tributaries
        for (pi, &u) in path.iter().enumerate() {
            let sub_i = (pi * 2).min(m - 1);
            if !stem_wy[u].is_finite() {
                stem_wy[u] = fwz[sub_i];
            }
            if !stem_pos[u].0.is_finite() {
                stem_pos[u] = (fx[sub_i], fz[sub_i]);
                stem_ref[u] = (chains.len() as u32, sub_i as u32);
            }
        }

        // Braid corridors read the chain's final levels, so they are built after the confluence
        // pin (below), from what this stem leaves for them.
        if !braid_runs.is_empty() {
            deferred_braids.push((chains.len(), braid_runs, rx.clone(), rz.clone(), rq.clone(), path.clone()));
        }

        // Emergent knickpoint waterfall attachment: every crisp knickpoint with Δz >= 5.0 m
        // attaches directly to the river's exact lip polyline segment (no 240 m spacing throttle,
        // enabling natural multi-tier cascades on stepped cliffs!).
        for kp in knickpoints {
            let lip_k = kp.lip_idx;
            let plunge_k = kp.plunge_idx;
            if lip_k >= m || plunge_k >= m {
                continue;
            }
            if matches!(
                freg[lip_k],
                ReachKind::Braided | ReachKind::Lake | ReachKind::CoastalMouth
            ) {
                continue;
            }
            let lip_y_f = fwz[lip_k];
            let plunge_y_f = fwz[plunge_k];
            let drop_m = lip_y_f - plunge_y_f;
            if drop_m < super::waterfalls::MIN_WATERFALL_DROP_M
                || lip_y_f <= config.sea_level + 5.0
                || fhw[lip_k] < 1.1
            {
                continue;
            }
            let lip_x = fx[lip_k];
            let lip_z = fz[lip_k];
            let km = lip_k.saturating_sub(1);
            let kp_end = plunge_k.max((lip_k + 1).min(m - 1));
            let tx_w = fx[kp_end] - fx[km];
            let tz_w = fz[kp_end] - fz[km];
            let tl_w = tx_w.hypot(tz_w).max(1e-6);
            let wf_seed = u64::from(hash_u32(
                lip_x.round() as i64,
                lip_z.round() as i64,
                seed ^ 0x5746_414C,
            ));
            // Concentrate flow-path knickpoint drop into a single steepest notch (notch_hw <= min(hw, 3.5))
            // and smoothly funnel the approaching channel over ~24 m upstream so upper water never
            // spills laterally onto the flanking cliff beside the plunge pool.
            let notch_hw = fhw[lip_k].min(3.5).max(1.5);
            let taper_start = lip_k.saturating_sub(10);
            let taper_end = (lip_k + 1).min(m - 1);
            for k_c in taper_start..=taper_end {
                let target_hw = if k_c >= lip_k.saturating_sub(2) {
                    notch_hw
                } else {
                    let t_f = ((k_c - taper_start) as f64 / (lip_k.saturating_sub(2) - taper_start).max(1) as f64)
                        .clamp(0.0, 1.0);
                    let sm = t_f * t_f * (3.0 - 2.0 * t_f);
                    fhw[k_c] * (1.0 - sm) + notch_hw * sm
                };
                fhw[k_c] = fhw[k_c].min(target_hw);
            }
            let w_m = (notch_hw * 2.0).clamp(3.0, 7.0) as f32;
            cand_waterfalls.push((
                chains.len(),
                lip_k,
                plunge_k,
                WaterfallSpec {
                    id: wf_seed,
                    lip_x,
                    lip_z,
                    dir_x: tx_w / tl_w,
                    dir_z: tz_w / tl_w,
                    lip_y: lip_y_f as f32,
                    plunge_y: plunge_y_f as f32,
                    foot_y: plunge_y_f as f32,
                    width: w_m,
                    discharge: fq_sub[lip_k] as f32,
                    seed: wf_seed,
                },
            ));
        }

        if is_tributary {
            let (tc, tk) = stem_ref[p_end as usize];
            if tc != u32::MAX {
                junctions.push((chains.len(), tc as usize, tk as usize));
            }
        }
        let mut fixed = basin_v;
        if outlet_spill_z.is_some() {
            fixed[0] = true;
        }
        if inlet_spill_z.is_some() {
            fixed[m - 1] = true;
        }
        fixed_level.push(fixed);
        chains.push(RiverChain {
            chain_id: chain_counter,
            pts_x: fx,
            pts_z: fz,
            water_y: fwz,
            bed_y: fbed_sub,
            discharge: fq_sub,
            sediment: fqs_sub,
            slope: fsl_sub,
            half_width: fhw,
            depth: fdp,
            valley_width: fvw,
            levee_h: flv,
            regimes: freg,
            is_main_stem: is_main,
        });
        chain_counter += 1;
    }

    // Confluence pin (p5 fix7 K1): a river is never higher downstream of a confluence than the
    // lowest water arriving there. The tributary blend above only brings a too-high tributary
    // down to its trunk; a tributary graded below its trunk (an incised gorge, spot 11) left the
    // trunk crossing the junction above it, with a fall into the gorge from both banks. Each
    // trunk vertex from the junction down is capped at the tributary's end level, until the
    // trunk's own profile is already that low (and never inside a lake or depression, whose level
    // the Priority-Flood owns). Each round reads one snapshot of the levels and the caps combine
    // with `min`; rounds repeat until nothing changes (a pinned trunk can itself be a tributary).
    // The result is the greatest fixpoint, so it does not depend on chain order, and it is a
    // function of the tile's chain set only. Only levels drop (carve-only: the bed follows the
    // water); a non-increasing profile stays non-increasing.
    {
        let mut pinned: std::collections::BTreeSet<(usize, usize)> = std::collections::BTreeSet::new();
        let mut max_run = 0.0f64;
        let mut first_round = true;
        loop {
            let mut caps: std::collections::BTreeMap<(usize, usize), f64> = std::collections::BTreeMap::new();
            for &(t, c, k) in &junctions {
                let Some(&lvl) = chains[t].water_y.last() else { continue };
                let tr = &chains[c];
                if k >= tr.water_y.len() || lvl >= tr.water_y[k] - 1e-9 {
                    continue;
                }
                if first_round {
                    PIN_INVERTED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
                // The run ends where the trunk is already that low, or at a lake/depression vertex.
                // A lake below the junction whose level is above the arriving water backs up to
                // the junction (a drowned confluence): the run is held at the lake level instead,
                // so the profile stays non-increasing into the lake.
                let mut end = k;
                let mut cap = lvl;
                while end < tr.water_y.len() && tr.water_y[end] > lvl {
                    if fixed_level[c][end] {
                        cap = tr.water_y[end];
                        break;
                    }
                    end += 1;
                }
                let mut run = 0.0f64;
                for j in k..end {
                    if j > k {
                        run += (tr.pts_x[j] - tr.pts_x[j - 1]).hypot(tr.pts_z[j] - tr.pts_z[j - 1]);
                    }
                    let e = caps.entry((c, j)).or_insert(f64::INFINITY);
                    *e = e.min(cap);
                }
                max_run = max_run.max(run);
            }
            first_round = false;
            if caps.is_empty() {
                break;
            }
            let mut changed = false;
            for ((c, j), lvl) in caps {
                let wy = &mut chains[c].water_y[j];
                if lvl < *wy {
                    *wy = lvl;
                    pinned.insert((c, j));
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        PIN_VERTICES.fetch_add(pinned.len() as u64, std::sync::atomic::Ordering::Relaxed);
        PIN_MAX_RUN_BITS.fetch_max(max_run.to_bits(), std::sync::atomic::Ordering::Relaxed);
        if !pinned.is_empty() {
            let braided = pinned.iter().filter(|&&(c, j)| chains[c].regimes[j] == ReachKind::Braided).count();
            PIN_BRAIDED.fetch_add(braided as u64, std::sync::atomic::Ordering::Relaxed);
            // Knickpoint falls read their levels from the (now pinned) chain; a fall whose drop
            // the pin removed is no fall.
            for (ci, lip_k, plunge_k, wf) in &mut cand_waterfalls {
                let wy = &chains[*ci].water_y;
                wf.lip_y = wy[*lip_k] as f32;
                wf.plunge_y = wf.plunge_y.min(wy[*plunge_k] as f32);
                wf.foot_y = wf.foot_y.min(wf.plunge_y);
            }
            cand_waterfalls.retain(|(_, _, _, wf)| {
                f64::from(wf.lip_y - wf.plunge_y) >= super::waterfalls::MIN_WATERFALL_DROP_M
            });
        }
    }

    for (ci, braid_runs, rx, rz, rq, path) in deferred_braids {
        let (fx, fz, fwz) = (&chains[ci].pts_x, &chains[ci].pts_z, &chains[ci].water_y);
        let m = fwz.len();
    // Rule 4 for braids: a corridor has no level of its own. Its pools are the parent chain's
    // final pooled levels along the run, so where the chain is flat the braid is flat and
    // where the chain drops the braid drops with it (at a sill). A chain drop bigger than one
    // pool step is a step or fall, not braided water: the run is split there.
    for &(r0, r1, half_w, min_len) in &braid_runs {
        let mut pieces: Vec<(usize, usize)> = Vec::new();
        let mut p0 = r0;
        for k in r0..r1 {
            let (ia, ib) = ((2 * k).min(m - 1), (2 * k + 2).min(m - 1));
            if fwz[ia] - fwz[ib] > BRAID_MAX_POOL_DROP_M + 1e-9 {
                pieces.push((p0, k));
                p0 = k + 1;
            }
        }
        pieces.push((p0, r1));
        for (s0, s1) in pieces {
            if s1 <= s0 {
                continue;
            }
            let dx_b = rx[s1] - rx[s0];
            let dz_b = rz[s1] - rz[s0];
            let len_b = dx_b.hypot(dz_b);
            if len_b < min_len {
                continue;
            }
            let dir_x = dx_b / len_b;
            let dir_z = dz_b / len_b;
            let i0 = (2 * s0).min(m - 1);
            let i1 = (2 * s1).min(m - 1);
            // Pools: runs of equal chain level, split halfway between the last vertex of one
            // level and the first of the next (positions projected on the corridor axis).
            let along = |i: usize| {
                ((fx[i] - rx[s0]) * dir_x + (fz[i] - rz[s0]) * dir_z).clamp(0.0, len_b)
            };
            let mut pools: Vec<super::BraidPool> = Vec::new();
            let mut a_prev = along(i0);
            for i in (i0 + 1)..=i1 {
                let a_i = along(i).max(a_prev);
                if fwz[i] < fwz[i - 1] - 1e-9 {
                    pools.push(super::BraidPool {
                        end_along: 0.5 * (a_prev + a_i),
                        water_y: fwz[i - 1],
                    });
                }
                a_prev = a_i;
            }
            pools.push(super::BraidPool {
                end_along: len_b,
                water_y: fwz[i1],
            });
            let chain_slope = (fwz[i0] - fwz[i1]) / len_b;
            let u0 = path[s0];
            let gx_b = gx0 + (u0 % L1_GRID_N) as i64;
            let gz_b = gz0 + (u0 / L1_GRID_N) as i64;
            let b_seed = u64::from(hash_u32(gx_b, gz_b, seed ^ 0x4252_4149));
            // `id` keys the solved patch in the (process-wide) braid cache, so it hashes
            // everything the patch depends on.
            let mut bid = mix64(b_seed ^ rx[s0].to_bits());
            bid = mix64(bid ^ rz[s0].to_bits().rotate_left(17));
            bid = mix64(bid ^ dir_x.to_bits().rotate_left(31));
            bid = mix64(bid ^ dir_z.to_bits().rotate_left(47));
            bid = mix64(bid ^ len_b.to_bits().rotate_left(13));
            bid = mix64(bid ^ half_w.to_bits().rotate_left(29));
            bid = mix64(bid ^ chain_slope.to_bits().rotate_left(41));
            for p in &pools {
                bid = mix64(bid ^ p.end_along.to_bits().rotate_left(7));
                bid = mix64(bid ^ p.water_y.to_bits().rotate_left(53));
            }
            cand_braids.push(BraidCorridorSpec {
                id: bid,
                origin_x: rx[s0],
                origin_z: rz[s0],
                dir_x,
                dir_z,
                length: len_b,
                half_width: half_w,
                slope: chain_slope,
                discharge: rq[(s0 + s1) / 2],
                pools,
                seed: b_seed,
            });
        }
    }
    }

    // World-invariant deduplication of BraidCorridorSpecs & WaterfallSpecs so adjacent L1 tiles
    // always resolve spatial overlaps in the exact same order regardless of chain traversal order.
    cand_braids.sort_by_key(|b| {
        (
            Reverse((b.discharge * 10.0).round() as i64),
            b.origin_x.round() as i64,
            b.origin_z.round() as i64,
            b.id,
        )
    });
    let mut braids: Vec<BraidCorridorSpec> = Vec::new();
    for br in cand_braids {
        let mid_x = br.origin_x + 0.5 * br.dir_x * br.length;
        let mid_z = br.origin_z + 0.5 * br.dir_z * br.length;
        let end_x = br.origin_x + br.dir_x * br.length;
        let end_z = br.origin_z + br.dir_z * br.length;
        let overlaps_braid = braids.iter().any(|ex| {
            let ex_end_x = ex.origin_x + ex.dir_x * ex.length;
            let ex_end_z = ex.origin_z + ex.dir_z * ex.length;
            // Allow consecutive sub-corridors along the same braided river that share a split vertex
            let is_continuation = (ex_end_x - br.origin_x).hypot(ex_end_z - br.origin_z) < 8.0
                || (end_x - ex.origin_x).hypot(end_z - ex.origin_z) < 8.0;
            if is_continuation {
                return false;
            }
            let ex_mx = ex.origin_x + 0.5 * ex.dir_x * ex.length;
            let ex_mz = ex.origin_z + 0.5 * ex.dir_z * ex.length;
            let lim = 0.9 * (ex.half_width + br.half_width) + 24.0;
            (mid_x - ex_mx).hypot(mid_z - ex_mz) < lim
        });
        if !overlaps_braid {
            braids.push(br);
        }
    }

    cand_waterfalls.sort_by_key(|(_, _, _, wf)| {
        (
            Reverse((f64::from(wf.discharge) * 10.0).round() as i64),
            Reverse((f64::from(wf.lip_y - wf.plunge_y) * 10.0).round() as i64),
            wf.lip_x.round() as i64,
            wf.lip_z.round() as i64,
            wf.id,
        )
    });
    let mut waterfalls: Vec<WaterfallSpec> = Vec::new();
    let mut wf_chain_lip: Vec<(usize, usize)> = Vec::new();
    for (ci, best_k, _, wf) in cand_waterfalls {
        // Deduplicate ONLY physically overlapping waterfalls on the same knickpoint drop;
        // allow natural multi-tier cascades on stepped cliffs (no 240 m spacing cap!).
        let overlaps_existing = waterfalls.iter().any(|ex| {
            let d = (wf.lip_x - ex.lip_x).hypot(wf.lip_z - ex.lip_z);
            let same_drop_band =
                wf.plunge_y < ex.lip_y - 1.0 && ex.plunge_y < wf.lip_y - 1.0;
            let same_lip_lim = f64::from(wf.width.max(ex.width)) + 12.0;
            d < 14.0 || (same_drop_band && d < same_lip_lim)
        });
        if !overlaps_existing {
            if ci < chains.len() && best_k < chains[ci].regimes.len() {
                chains[ci].regimes[best_k] = ReachKind::Waterfall;
            }
            waterfalls.push(wf);
            wf_chain_lip.push((ci, best_k));
        }
    }

    // Rule 5 for plunge pools: settle each pool + tailout to one level and pin its river chain to
    // it (flat through the body, never higher downstream). Every pool is settled against the same
    // snapshot (chain levels and the other pools' foot levels), and the pins combine with `min`,
    // so the result does not depend on chain order, which differs between tiles.
    const POOL_NEAR_M: f64 = 96.0; // > waterfall BVH radius + 16 m rays
    let settled: Vec<Option<(f32, f64)>> = waterfalls
        .iter()
        .enumerate()
        .map(|(i, wf)| {
            let own_ci = wf_chain_lip[i].0;
            let near = |x: f64, z: f64| (x - wf.lip_x).abs() <= POOL_NEAR_M && (z - wf.lip_z).abs() <= POOL_NEAR_M;
            // Other chains' channel segments near this pool: (x0, z0, x1, z1, hw, wy).
            let mut segs: Vec<(f64, f64, f64, f64, f64, f64)> = Vec::new();
            for (c, ch) in chains.iter().enumerate() {
                if c == own_ci {
                    continue;
                }
                for k in 1..ch.pts_x.len() {
                    let (xa, za, xb, zb) = (ch.pts_x[k - 1], ch.pts_z[k - 1], ch.pts_x[k], ch.pts_z[k]);
                    if near(xa, za) || near(xb, zb) {
                        let hw = ch.half_width[k - 1].max(ch.half_width[k]);
                        segs.push((xa, za, xb, zb, hw, ch.water_y[k - 1].min(ch.water_y[k])));
                    }
                }
            }
            let pools: Vec<&WaterfallSpec> = waterfalls
                .iter()
                .enumerate()
                .filter(|&(j, o)| j != i && near(o.lip_x, o.lip_z))
                .map(|(_, o)| o)
                .collect();
            let water = |x: f64, z: f64| -> Option<f64> {
                let mut best = f64::INFINITY;
                for &(xa, za, xb, zb, hw, wy) in &segs {
                    let (dx, dz) = (xb - xa, zb - za);
                    let t = (((x - xa) * dx + (z - za) * dz) / (dx * dx + dz * dz).max(1e-9)).clamp(0.0, 1.0);
                    if (x - xa - t * dx).hypot(z - za - t * dz) <= hw {
                        best = best.min(wy);
                    }
                }
                for o in &pools {
                    if super::waterfalls::in_pool_body(o, x, z) {
                        best = best.min(f64::from(o.foot_y));
                    }
                }
                best.is_finite().then_some(best)
            };
            super::waterfalls::settle_plunge_pool(wf, |x, z| sample_fn(x, z).0, water)
        })
        .collect();
    // Per chain vertex: `set` = min level of the pool bodies it lies in, `cap` = min level of the
    // pools it lies downstream of.
    let mut pins: HashMap<(usize, usize), (f64, f64)> = HashMap::new();
    for (i, st) in settled.iter().enumerate() {
        let Some((level, s_tail_end)) = *st else { continue };
        waterfalls[i].plunge_y = level;
        let level = f64::from(level);
        let (ci, lip_k) = wf_chain_lip[i];
        let Some(ch) = chains.get(ci) else { continue };
        let mut past_body = false;
        for k in (lip_k + 1)..ch.water_y.len() {
            let s_k = super::waterfalls::fall_axis_s(&waterfalls[i], ch.pts_x[k], ch.pts_z[k]);
            past_body |= s_k > s_tail_end;
            let e = pins.entry((ci, k)).or_insert((f64::INFINITY, f64::INFINITY));
            if past_body || s_k <= 0.0 {
                e.1 = e.1.min(level);
            } else {
                e.0 = e.0.min(level);
            }
        }
    }
    for ((ci, k), (set, cap)) in pins {
        let wy = &mut chains[ci].water_y[k];
        if set.is_finite() {
            *wy = set;
        }
        *wy = wy.min(cap);
    }

    (chains, waterfalls, braids)
}

/// Builds the flat 2D `TileBvh` indexing only primitives that overlap `[x_min - 32, x_max + 32] ×
/// [z_min - 32, z_max + 32]` so the BVH stays compact while preserving full `PAD = 8` border safety.
///
/// Priority-Flood depressions are indexed via `BvhPrimitive::LakeMask { idx }`; only floodplain
/// `LakeKind::Oxbow` cutoffs emit `BvhPrimitive::LakeBasin { idx }`.
fn build_l1_bvh(
    chains: &[RiverChain],
    lakes: &[LakeBasinSpec],
    lake_masks: &[LakeMaskPatch],
    mouths: &[MouthRecord],
    waterfalls: &[WaterfallSpec],
    braids: &[BraidCorridorSpec],
    cenotes: &[CenoteSpec],
    x_min: f64,
    x_max: f64,
    z_min: f64,
    z_max: f64,
) -> TileBvh {
    let keep_box = Aabb2::new(
        (x_min - 32.0) as f32,
        (z_min - 32.0) as f32,
        (x_max + 32.0) as f32,
        (z_max + 32.0) as f32,
    );
    let mut prims: Vec<(Aabb2, BvhPrimitive)> = Vec::new();
    let mut kept_lake_masks: Vec<LakeMaskPatch> = Vec::new();

    for (ci, ch) in chains.iter().enumerate() {
        for s in 0..ch.pts_x.len().saturating_sub(1) {
            let x0 = ch.pts_x[s] as f32;
            let z0 = ch.pts_z[s] as f32;
            let x1 = ch.pts_x[s + 1] as f32;
            let z1 = ch.pts_z[s + 1] as f32;
            let hw = 0.5 * (ch.half_width[s] + ch.half_width[s + 1]) as f32;
            let vw = 0.5 * (ch.valley_width[s] + ch.valley_width[s + 1]) as f32;
            let pad = vw.max(hw + 8.0) + 4.0;
            let aabb = Aabb2 {
                min_x: x0.min(x1) - pad,
                min_z: z0.min(z1) - pad,
                max_x: x0.max(x1) + pad,
                max_z: z0.max(z1) + pad,
            };
            if !aabb.intersects(keep_box) {
                continue;
            }
            prims.push((
                aabb,
                BvhPrimitive::RiverSegment {
                    chain_idx: ci as u32,
                    seg_idx: s as u32,
                    x0,
                    z0,
                    x1,
                    z1,
                    half_width: hw,
                    valley_width: vw,
                    water_y0: ch.water_y[s] as f32,
                    water_y1: ch.water_y[s + 1] as f32,
                    depth0: ch.depth[s] as f32,
                    depth1: ch.depth[s + 1] as f32,
                    levee_h: 0.5 * (ch.levee_h[s] + ch.levee_h[s + 1]) as f32,
                    reach: ch.regimes[s],
                },
            ));
        }
    }

    // Exact Priority-Flood lake masks (`BvhPrimitive::LakeMask`)
    for lm in lake_masks {
        let (bmin_x, bmin_z, bmax_x, bmax_z) = lm.world_bounds();
        let pad = lm.stride_m + 2.0;
        let aabb = Aabb2 {
            min_x: bmin_x as f32 - pad,
            min_z: bmin_z as f32 - pad,
            max_x: bmax_x as f32 + pad,
            max_z: bmax_z as f32 + pad,
        };
        if aabb.intersects(keep_box) {
            let idx = kept_lake_masks.len() as u32;
            kept_lake_masks.push(lm.clone());
            prims.push((aabb, BvhPrimitive::LakeMask { idx }));
        }
    }

    // Floodplain meander-cutoff Oxbows ONLY (`BvhPrimitive::LakeBasin`)
    for (li, lk) in lakes.iter().enumerate() {
        if lk.kind != LakeKind::Oxbow {
            continue;
        }
        let r = (lk.radius_x.max(lk.radius_z) * 2.4 + 24.0) as f32;
        let aabb = Aabb2 {
            min_x: lk.cx as f32 - r,
            min_z: lk.cz as f32 - r,
            max_x: lk.cx as f32 + r,
            max_z: lk.cz as f32 + r,
        };
        if aabb.intersects(keep_box) {
            prims.push((aabb, BvhPrimitive::LakeBasin { idx: li as u32 }));
        }
    }

    for (mi, m) in mouths.iter().enumerate() {
        if !m.is_delta {
            continue;
        }
        // Conservative oriented AABB matching `tier1a_delta::eval_delta_column`:
        // active support lies strictly within along in [-0.45*fv, +0.75*fv], |across| <= 1.25*fu
        // (with ±18° azimuth jitter + 32 m pad). Cuts inactive inland AABB area by ~3.5× with
        // zero clipping of any active delta pixel!
        let az = m.spec.azimuth_rad;
        let dx_f = az.cos();
        let dz_f = az.sin();
        let ux_f = -dz_f;
        let uz_f = dx_f;
        let fv = m.spec.fan_radius_v.max(40.0);
        let fu = m.spec.fan_radius_u.max(40.0);
        let along_lo = -0.52 * fv;
        let along_hi = 0.90 * fv;
        let across_max = 1.32 * fu;
        let pad = 40.0;
        let mut min_x = f64::INFINITY;
        let mut max_x = f64::NEG_INFINITY;
        let mut min_z = f64::INFINITY;
        let mut max_z = f64::NEG_INFINITY;
        for &a in &[along_lo, along_hi] {
            for &b in &[-across_max, across_max] {
                let cx = m.spec.world_x + a * dx_f + b * ux_f;
                let cz = m.spec.world_z + a * dz_f + b * uz_f;
                min_x = min_x.min(cx);
                max_x = max_x.max(cx);
                min_z = min_z.min(cz);
                max_z = max_z.max(cz);
            }
        }
        let aabb = Aabb2 {
            min_x: (min_x - pad) as f32,
            min_z: (min_z - pad) as f32,
            max_x: (max_x + pad) as f32,
            max_z: (max_z + pad) as f32,
        };
        if aabb.intersects(keep_box) {
            prims.push((aabb, BvhPrimitive::DeltaMouth { idx: mi as u32 }));
        }
    }

    for (wi, wf) in waterfalls.iter().enumerate() {
        let r = (wf.width * 2.0 + 52.0).max(56.0);
        let aabb = Aabb2 {
            min_x: wf.lip_x as f32 - r,
            min_z: wf.lip_z as f32 - r,
            max_x: wf.lip_x as f32 + r,
            max_z: wf.lip_z as f32 + r,
        };
        if aabb.intersects(keep_box) {
            prims.push((aabb, BvhPrimitive::Waterfall { idx: wi as u32 }));
        }
    }

    for (bi, br) in braids.iter().enumerate() {
        let x0 = br.origin_x;
        let z0 = br.origin_z;
        let x1 = br.origin_x + br.dir_x * br.length;
        let z1 = br.origin_z + br.dir_z * br.length;
        let pad = (br.half_width * 1.25 + 24.0) as f32;
        let aabb = Aabb2 {
            min_x: x0.min(x1) as f32 - pad,
            min_z: z0.min(z1) as f32 - pad,
            max_x: x0.max(x1) as f32 + pad,
            max_z: z0.max(z1) as f32 + pad,
        };
        if aabb.intersects(keep_box) {
            prims.push((aabb, BvhPrimitive::BraidCorridor { idx: bi as u32 }));
        }
    }

    for (ci, cn) in cenotes.iter().enumerate() {
        let r = cn.radius * 1.65 + 8.0;
        let aabb = Aabb2 {
            min_x: cn.cx as f32 - r,
            min_z: cn.cz as f32 - r,
            max_x: cn.cx as f32 + r,
            max_z: cn.cz as f32 + r,
        };
        if aabb.intersects(keep_box) {
            prims.push((aabb, BvhPrimitive::Cenote { idx: ci as u32 }));
        }
    }

    TileBvh::build_with_lake_masks(prims, kept_lake_masks)
}
