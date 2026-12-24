// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ethan Poag.
//! Level 0 Macro Basin Tile (`Keenis Hydro v2.2` — 2-Level Hierarchical Real-Terrain Flow Router).
//!
//! Operates directly on the real Formula 18 heightfield (`KeenisField`) at `Δ₀ = 64 m`:
//! - Core: `4096 × 4096 m` (`64 × 64` cells, covering `8 × 8 = 64` Level-1 fine tiles)
//! - Halo: `4096 m` on every side (`64` cells) -> total `12,288 × 12,288 m` (`192 × 192` cells)
//! - Horizon: `K₀ = 64` hops (`4.096 km <= halo`), guaranteeing exact seam invariance across
//!   adjacent L0 tiles for every core cell.
//! - Flow routing: Barnes (2014) Priority-Flood + Garbrecht & Martz (1997) Chamfer `(10, 14)`
//!   dual-gradient flat-area routing + deterministic low-amplitude (`±0.08 m`) organic
//!   valley-noise perturbation on strictly flat cells (`|∇h| < 0.002`) — ZERO axis-aligned
//!   `(ix, iz)` tie-breaking.
//! - Outputs: `K₀`-hop discharge `Q` and sediment flux `Qs`, an `8 × 8` L1 wet-tile bitmask,
//!   deterministic L1 edge seam portals snapped to the lowest real `4 m` F18 cell within `±32 m`,
//!   and macro coastal `DeltaMouth` descriptors (so `~700 m` delta fans never clip across `512 m`
//!   L1 tile boundaries).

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
use std::collections::{BinaryHeap, HashMap, VecDeque};
use std::sync::{Arc, Mutex};

use crate::field::{Column, KeenisField, SEA_LEVEL};
use crate::hash::{mix64, value2};

use super::tier0_voronoi::{MouthRecord, hash_u32};
use super::DeltaMouthSpec;

/// Level-0 core side length in world blocks (`4096 m = 8 × 512 m` L1 tiles).
pub const L0_CORE_SIZE_M: f64 = 4096.0;
/// Level-0 halo width on each side in world blocks (`4096 m`).
pub const L0_HALO_M: f64 = 4096.0;
/// Level-0 grid spacing in world blocks (`Δ₀ = 64 m`).
pub const L0_STRIDE_M: i32 = 64;
/// Number of L0 cells across one core axis (`4096 / 64 = 64`).
pub const L0_CORE_CELLS: usize = 64;
/// Number of L0 halo cells on each side (`4096 / 64 = 64`).
pub const L0_HALO_CELLS: usize = 64;
/// Total L0 grid side in cells (`64 + 64 + 64 = 192`).
pub const L0_GRID_N: usize = L0_CORE_CELLS + 2 * L0_HALO_CELLS;
/// Finite-horizon accumulation hops at L0 (`K₀ = 64` hops = `4.096 km <= halo`).
pub const L0_K_HOPS: usize = 64;
/// Default LRU capacity for Level-0 macro basin tiles.
pub const L0_CACHE_CAPACITY: usize = 32;
/// Number of L1 fine tiles (`512 m`) per L0 core axis (`4096 / 512 = 8`).
pub const L1_PER_L0_AXIS: usize = 8;
/// L1 core side length in world blocks (`512 m`).
pub const L1_CORE_SIZE_M: i32 = 512;
/// Discharge threshold at L0 (`K₀ = 64` hops = 4.096 km catchment -> real Earth ~0.165 km²
/// perennial river initiation, ~3.0× the old 18-hop Voronoi threshold).
pub const L0_RIVER_Q_SCALE: f64 = 3.0;
/// Fraction of L0 river threshold above which an L0 river crossing an L1 edge emits a seam portal.
pub const L0_PORTAL_Q_FRAC: f64 = 0.55;

/// Deterministic world-cell hash used strictly for non-directional tie-breaking (NO `(ix, iz)` bias).
#[inline]
#[must_use]
pub(crate) fn world_cell_hash_u32(gx: i64, gz: i64, seed: u64) -> u32 {
    let x = (gx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    let z = (gz as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    let h = mix64(seed ^ x ^ z.rotate_left(31));
    (h >> 32) as u32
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

/// D8 neighbor offsets `(dx, dz, chamfer_cost, euclidean_scale)`.
pub(crate) const D8_OFFSETS: [(isize, isize, u32, f64); 8] = [
    (-1, 0, 10, 1.0),
    (1, 0, 10, 1.0),
    (0, -1, 10, 1.0),
    (0, 1, 10, 1.0),
    (-1, -1, 14, std::f64::consts::SQRT_2),
    (1, -1, 14, std::f64::consts::SQRT_2),
    (-1, 1, 14, std::f64::consts::SQRT_2),
    (1, 1, 14, std::f64::consts::SQRT_2),
];

/// Output of the shared Barnes (2014) Priority-Flood + Garbrecht & Martz (1997) flat router.
pub(crate) struct FlowRoutingSolution {
    /// Priority-Flood water surface elevation (equals `elev` outside depressions, `spill_z` inside).
    pub water_z: Vec<f64>,
    /// Priority-Flood depression spill elevation (`spill_z - elev > 0` inside closed depressions).
    pub spill_z: Vec<f64>,
    /// Index of the exact lowest rim saddle cell (`elev[s] == spill_z[s]`) that first flooded
    /// this depression cell (`-1` when not flooded; `-2` when flooded from a boundary/sea sink).
    pub spill_cell: Vec<i32>,
    /// Downstream D8 receiver cell index (`-1` for sea/boundary sinks).
    pub parent: Vec<i32>,
    /// Step length (`Δ` or `Δ * sqrt(2)`) to `parent[u]`.
    pub dist_p: Vec<f64>,
    /// Local downstream water-surface slope `(water_z[u] - water_z[p]) / dist_p`.
    pub slope: Vec<f64>,
    /// True if cell lies in a closed topographic depression (`spill_z - elev > 0.85`).
    pub is_depression: Vec<bool>,
    /// Drainage order the router descends: `(filled routing height, Garbrecht-Martz flat rank)`,
    /// strictly smaller at `parent[u]` than at `u` on every routed edge. `water_z` is not an order
    /// (on L1 it is the real terrain, while the router descends the wobbled routing height).
    pub drain_key: Vec<(i64, u32)>,
}

/// Output of exact unmodified-terrain Barnes (2014) Priority-Flood depression filling.
pub(crate) struct ExactDepressionFill {
    /// Exact Priority-Flood spill elevation (`elev[u]` outside depressions, `elev[saddle]` inside).
    pub spill_z: Vec<f64>,
    /// Exact rim saddle cell index (`>= 0`) that first flooded this cell (`-1` dry/non-flooded,
    /// `-2` flooded from a domain boundary or sea sink).
    pub spill_cell: Vec<i32>,
}

/// Fast Barnes (2014) Priority-Flood (min-heap + O(1) FIFO pit queue) directly on unmodified
/// real terrain `elev`, retaining the exact flooded depression mask (`elev < spill_z`) and exact
/// lowest rim saddle cell `(sx, sz)` with deterministic `world_cell_hash_u32` tie-breaking.
pub(crate) fn solve_exact_depression_fill(
    nx: usize,
    nz: usize,
    gx0: i64,
    gz0: i64,
    sea_level: f64,
    seed: u64,
    elev: &[f64],
    boundary_floor: Option<&[f64]>,
) -> ExactDepressionFill {
    let n = nx * nz;
    let shore_level = sea_level - 1.0;
    const Q_SCALE: f64 = 1_000_000.0;
    let sea_q = (sea_level * Q_SCALE).round() as i64;

    let mut elev_q = vec![0i64; n];
    let mut cell_hash = vec![0u32; n];
    for r in 0..nz {
        let gz = gz0 + r as i64;
        let row = r * nx;
        for c in 0..nx {
            let idx = row + c;
            elev_q[idx] = (elev[idx] * Q_SCALE).round() as i64;
            cell_hash[idx] = world_cell_hash_u32(gx0 + c as i64, gz, seed);
        }
    }

    let mut fq = vec![i64::MAX; n];
    let mut spill_cell = vec![-1i32; n];
    let mut visited = vec![false; n];
    let mut heap: BinaryHeap<Reverse<(i64, u32, u32)>> = BinaryHeap::with_capacity(n / 4);
    let mut pit_queue: VecDeque<(i64, usize)> = VecDeque::new();

    for r in 0..nz {
        let row = r * nx;
        for c in 0..nx {
            let idx = row + c;
            let on_edge = r == 0 || r == nz - 1 || c == 0 || c == nx - 1;
            if on_edge || elev[idx] <= shore_level {
                let mut qz = elev_q[idx].max(sea_q);
                if on_edge {
                    if let Some(bf) = boundary_floor {
                        let bq = (bf[idx] * Q_SCALE).round() as i64;
                        if bq > qz {
                            qz = bq;
                        }
                    }
                }
                fq[idx] = qz;
                spill_cell[idx] = -2; // boundary/sea sink, never a closed interior saddle
                visited[idx] = true;
                heap.push(Reverse((qz, cell_hash[idx], idx as u32)));
            }
        }
    }

    loop {
        let (qz_u, u) = if let Some(pit_item) = pit_queue.pop_front() {
            pit_item
        } else if let Some(Reverse((qz_u, _, u_u32))) = heap.pop() {
            (qz_u, u_u32 as usize)
        } else {
            break;
        };

        let ur = u / nx;
        let uc = u % nx;
        let sc_u = spill_cell[u];
        for &(dc, dr, _, _) in &D8_OFFSETS {
            let nr = ur as isize + dr;
            let nc = uc as isize + dc;
            if nr < 0 || nc < 0 || nr >= nz as isize || nc >= nx as isize {
                continue;
            }
            let v = (nr as usize) * nx + (nc as usize);
            if visited[v] {
                continue;
            }
            visited[v] = true;
            if elev_q[v] < qz_u {
                fq[v] = qz_u;
                // If u is a real non-flooded rim cell (sc_u == -1), u IS the exact spill saddle!
                // Otherwise propagate u's saddle (or -2 if flooded from boundary/sea sink).
                spill_cell[v] = if sc_u == -1 { u as i32 } else { sc_u };
                pit_queue.push_back((qz_u, v));
            } else {
                fq[v] = elev_q[v];
                spill_cell[v] = -1;
                heap.push(Reverse((fq[v], cell_hash[v], v as u32)));
            }
        }
    }

    let spill_z = fq
        .into_iter()
        .map(|q| (q as f64 / Q_SCALE).max(sea_level))
        .collect();

    ExactDepressionFill {
        spill_z,
        spill_cell,
    }
}

/// Runs Barnes (2014) Priority-Flood + Garbrecht & Martz (1997) Chamfer `(10, 14)` dual-gradient
/// flat-area resolution + D8 steepest-descent routing on an `nx × nz` regular elevation grid.
///
/// Hard guarantees:
/// - **Zero axis-aligned `(ix, iz)` tie-breaking:** all ties break on `world_cell_hash_u32`.
/// - **Organic flat-area valley noise:** strictly flat land cells (`|∇h| < 0.002`) receive a
///   world-coordinate deterministic `±0.08 m` perturbation (+ optional `flat_extra_bias`) so flat
///   coastal plains form natural curved channels instead of 90° X/T-junctions.
/// - **Guaranteed acyclic drainage:** Chamfer `(10, 14)` dual gradient `2 * toward + away_inv`
///   is mathematically guaranteed to have a strictly descending neighbor (`Δgm >= 10`) on every
///   flat/depression cell, ensuring zero cycles and zero dead-end pits.
pub(crate) fn solve_priority_flood_garbrecht_martz(
    nx: usize,
    nz: usize,
    gx0: i64,
    gz0: i64,
    stride_m: f64,
    sea_level: f64,
    seed: u64,
    elev: &[f64],
    flat_extra_bias: Option<&[f64]>,
    no_wobble_mask: Option<&[bool]>,
) -> FlowRoutingSolution {
    let n = nx * nz;
    let shore_level = sea_level - 1.0;

    // 1. Compute local slope magnitude and apply deterministic organic valley noise.
    //    - L0 (64 m): ±0.08 m strictly on flat land cells (|∇h| < 0.002).
    //    - L1 (4 m): coherent 2-octave world-coordinate elevation wobble (±0.35..2.5 m)
    //      breaking cardinal N-S / E-W D8 grid locking on smooth slopes & plains while
    //      remaining 100% world-coordinate invariant across L1 borders.
    let mut h_route = vec![0.0f64; n];
    let inv_2d = 0.5 / stride_m;
    let wave_long = if stride_m >= 32.0 { 240.0 } else { 76.0 };
    let wave_short = if stride_m >= 32.0 { 110.0 } else { 34.0 };

    for r in 0..nz {
        let wz = (gz0 + r as i64) as f64 * stride_m;
        let r_prev = r.saturating_sub(1);
        let r_next = (r + 1).min(nz - 1);
        for c in 0..nx {
            let idx = r * nx + c;
            let e = elev[idx];
            if e <= shore_level
                || r == 0
                || r == nz - 1
                || c == 0
                || c == nx - 1
                || no_wobble_mask.is_some_and(|m| m[idx])
            {
                h_route[idx] = e;
                continue;
            }
            let c_prev = c - 1;
            let c_next = c + 1;
            let gx_h = (elev[r * nx + c_next] - elev[r * nx + c_prev]) * inv_2d;
            let gz_h = (elev[r_next * nx + c] - elev[r_prev * nx + c]) * inv_2d;
            let grad = gx_h.hypot(gz_h);
            if stride_m < 32.0 {
                let wx = (gx0 + c as i64) as f64 * stride_m;
                let coast_w = smoothstep(shore_level + 0.5, shore_level + 5.0, e);
                let flat_w = 1.0 - smoothstep(0.0008, 0.004, grad);
                let n1 = f64::from(value2(seed, 0x4C31_0001, wx / wave_long, wz / wave_long));
                let n2 = f64::from(value2(seed, 0x4C31_0002, wx / wave_short, wz / wave_short));
                let valley_n = 0.65 * n1 + 0.35 * n2;
                // Gentle ±0.45 m on flat plains (avoids artificial noise pits) ramping up to
                // ±2.4 m on smooth slopes (deflects D8 off cardinal rails), tapered on sheer cliffs.
                let slope_amp = 0.45 + 1.95 * smoothstep(0.012, 0.22, grad);
                let cliff_taper = 1.0 - 0.45 * smoothstep(0.55, 1.10, grad);
                let amp = (0.08 * flat_w).max(slope_amp * cliff_taper * coast_w);
                let extra = flat_extra_bias.map_or(0.0, |b| b[idx]) * flat_w;
                let pert = amp * valley_n + extra;
                h_route[idx] = (e + pert).max(shore_level + 0.02);
            } else if grad < 0.002 {
                let wx = (gx0 + c as i64) as f64 * stride_m;
                let flat_w = 1.0 - smoothstep(0.0008, 0.002, grad);
                let n1 = f64::from(value2(seed, 0x4C30_0001, wx / wave_long, wz / wave_long));
                let n2 = f64::from(value2(seed, 0x4C30_0002, wx / wave_short, wz / wave_short));
                let valley_n = 0.65 * n1 + 0.35 * n2;
                let extra = flat_extra_bias.map_or(0.0, |b| b[idx]);
                let pert = (0.08 * valley_n + extra) * flat_w;
                h_route[idx] = (e + pert).max(shore_level + 0.02);
            } else {
                h_route[idx] = e;
            }
        }
    }

    // Quantize routing heights to 1e-6 m integers for exact flat-component equivalence.
    const Q_SCALE: f64 = 1_000_000.0;
    let mut h_q = vec![0i64; n];
    let mut cell_hash = vec![0u32; n];
    for r in 0..nz {
        let gz = gz0 + r as i64;
        for c in 0..nx {
            let idx = r * nx + c;
            let gx = gx0 + c as i64;
            h_q[idx] = (h_route[idx] * Q_SCALE).round() as i64;
            cell_hash[idx] = world_cell_hash_u32(gx, gz, seed);
        }
    }

    // 2. Barnes (2014) Priority-Flood with hash-based tie-breaking (NO (ix, iz) bias).
    let sea_q = (sea_level * Q_SCALE).round() as i64;
    let mut fq = vec![i64::MAX; n];
    let mut spill_q = vec![i64::MIN; n];
    let mut spill_cell = vec![-1i32; n];
    let mut visited = vec![false; n];
    let mut is_sink = vec![false; n];
    let mut heap: BinaryHeap<Reverse<(i64, u32, u32)>> = BinaryHeap::with_capacity(n / 4);

    for r in 0..nz {
        for c in 0..nx {
            let idx = r * nx + c;
            let on_edge = r == 0 || r == nz - 1 || c == 0 || c == nx - 1;
            if on_edge || elev[idx] <= shore_level {
                let qz = h_q[idx].max(sea_q);
                fq[idx] = qz;
                spill_q[idx] = qz;
                spill_cell[idx] = -2;
                visited[idx] = true;
                is_sink[idx] = true;
                heap.push(Reverse((qz, cell_hash[idx], idx as u32)));
            }
        }
    }

    while let Some(Reverse((qz_u, _, u_u32))) = heap.pop() {
        let u = u_u32 as usize;
        let ur = u / nx;
        let uc = u % nx;
        let sp_u = spill_q[u];
        let sc_u = spill_cell[u];
        for &(dc, dr, _, _) in &D8_OFFSETS {
            let nr = ur as isize + dr;
            let nc = uc as isize + dc;
            if nr < 0 || nc < 0 || nr >= nz as isize || nc >= nx as isize {
                continue;
            }
            let v = (nr as usize) * nx + (nc as usize);
            if visited[v] {
                continue;
            }
            visited[v] = true;
            if h_q[v] < qz_u {
                // Inside a Priority-Flood filled depression: exact flat spill level & saddle cell.
                fq[v] = qz_u;
                spill_q[v] = sp_u;
                spill_cell[v] = if sc_u == -1 { u as i32 } else { sc_u };
            } else {
                fq[v] = h_q[v];
                spill_q[v] = h_q[v];
                spill_cell[v] = -1;
            }
            heap.push(Reverse((fq[v], cell_hash[v], v as u32)));
        }
    }

    // 3. Identify flat cells (interior land cells with no strictly lower D8 neighbor in `fq`).
    let mut is_flat = vec![false; n];
    let mut flat_cells = Vec::new();
    for r in 1..(nz - 1) {
        for c in 1..(nx - 1) {
            let u = r * nx + c;
            if is_sink[u] {
                continue;
            }
            let fu = fq[u];
            let mut has_lower = false;
            for &(dc, dr, _, _) in &D8_OFFSETS {
                let v = ((r as isize + dr) as usize) * nx + ((c as isize + dc) as usize);
                if fq[v] < fu {
                    has_lower = true;
                    break;
                }
            }
            if !has_lower {
                is_flat[u] = true;
                flat_cells.push(u);
            }
        }
    }

    // 4. Garbrecht & Martz (1997) Dual-Gradient Flat Resolution using O(N_flat) Dial's bucket
    //    queue with Chamfer (10, 14) weights (approximating Euclidean metric to <2%, eliminating
    //    cardinal/diagonal stair-stepping and 90° T-junctions on flat floodplains).
    let mut gm_rank = vec![0u32; n];
    if !flat_cells.is_empty() {
        const INF_D: u32 = u32::MAX / 4;
        let mut toward = vec![INF_D; n];
        let mut away = vec![INF_D; n];

        // Pass B: Chamfer distance TOWARD lower terrain / outlets / sinks.
        {
            let mut buckets: [Vec<u32>; 16] = std::array::from_fn(|_| Vec::new());
            let mut remaining = 0usize;
            for &u in &flat_cells {
                let ur = u / nx;
                let uc = u % nx;
                let fu = fq[u];
                let mut best_init = INF_D;
                for &(dc, dr, w, _) in &D8_OFFSETS {
                    let v = ((ur as isize + dr) as usize) * nx + ((uc as isize + dc) as usize);
                    // Exit cell: adjacent to a strictly lower cell, a non-flat cell of equal fq
                    // (which itself has a strictly lower neighbor), or a sink (sea/boundary).
                    if fq[v] < fu || (fq[v] == fu && !is_flat[v]) {
                        best_init = best_init.min(w);
                    }
                }
                if best_init < INF_D {
                    toward[u] = best_init;
                    buckets[(best_init as usize) & 15].push(u as u32);
                    remaining += 1;
                }
            }

            let mut cur_d = 0usize;
            while remaining > 0 {
                while buckets[cur_d & 15].is_empty() {
                    cur_d += 1;
                }
                let u = buckets[cur_d & 15].pop().unwrap() as usize;
                remaining -= 1;
                let du = toward[u];
                if (du as usize) < cur_d {
                    continue;
                }
                let ur = u / nx;
                let uc = u % nx;
                let fu = fq[u];
                for &(dc, dr, w, _) in &D8_OFFSETS {
                    let v = ((ur as isize + dr) as usize) * nx + ((uc as isize + dc) as usize);
                    if is_flat[v] && fq[v] == fu {
                        let nd = du + w;
                        if nd < toward[v] {
                            toward[v] = nd;
                            buckets[(nd as usize) & 15].push(v as u32);
                            remaining += 1;
                        }
                    }
                }
            }
        }

        // Pass A: Chamfer distance AWAY from higher terrain.
        let mut max_away = 0u32;
        {
            let mut buckets: [Vec<u32>; 16] = std::array::from_fn(|_| Vec::new());
            let mut remaining = 0usize;
            for &u in &flat_cells {
                let ur = u / nx;
                let uc = u % nx;
                let fu = fq[u];
                let mut best_init = INF_D;
                for &(dc, dr, w, _) in &D8_OFFSETS {
                    let v = ((ur as isize + dr) as usize) * nx + ((uc as isize + dc) as usize);
                    if fq[v] > fu {
                        best_init = best_init.min(w);
                    }
                }
                if best_init < INF_D {
                    away[u] = best_init;
                    buckets[(best_init as usize) & 15].push(u as u32);
                    remaining += 1;
                }
            }

            let mut cur_d = 0usize;
            while remaining > 0 {
                while buckets[cur_d & 15].is_empty() {
                    cur_d += 1;
                }
                let u = buckets[cur_d & 15].pop().unwrap() as usize;
                remaining -= 1;
                let du = away[u];
                if (du as usize) < cur_d {
                    continue;
                }
                if du > max_away {
                    max_away = du;
                }
                let ur = u / nx;
                let uc = u % nx;
                let fu = fq[u];
                for &(dc, dr, w, _) in &D8_OFFSETS {
                    let v = ((ur as isize + dr) as usize) * nx + ((uc as isize + dc) as usize);
                    if is_flat[v] && fq[v] == fu {
                        let nd = du + w;
                        if nd < away[v] {
                            away[v] = nd;
                            buckets[(nd as usize) & 15].push(v as u32);
                            remaining += 1;
                        }
                    }
                }
            }
        }

        // Combine dual gradient: gm_rank = 2 * toward + (max_away - away).
        // Because |away[u] - away[v]| <= edge_cost along every edge while toward decreases by
        // edge_cost along the shortest path, 2 * toward + away_inv strictly decreases by >= 10
        // at every flat cell (guaranteed cycle-free!).
        for &u in &flat_cells {
            let t = if toward[u] < INF_D { toward[u] } else { 0 };
            let a_inv = if away[u] < INF_D {
                max_away.saturating_sub(away[u])
            } else {
                0
            };
            gm_rank[u] = t.saturating_mul(2).saturating_add(a_inv);
        }
    }

    // 5. D8 Steepest-Descent Flow Direction (`parent`) with world-hash tie-breaking.
    let mut parent = vec![-1i32; n];
    let mut dist_p = vec![stride_m; n];
    let mut water_z = vec![0.0f64; n];
    let mut spill_z = vec![0.0f64; n];
    let mut is_depression = vec![false; n];

    for u in 0..n {
        let wz_pf = (fq[u] as f64 / Q_SCALE).max(sea_level);
        let sz = (spill_q[u] as f64 / Q_SCALE).max(sea_level);
        if stride_m < 32.0 {
            // On L1, keep `water_z` faithful to real terrain outside depressions so the routing
            // elevation wobble never introduces artificial bumps into slope or water_y profiles.
            let filled = fq[u] > h_q[u];
            water_z[u] = if filled {
                wz_pf.max(elev[u]).max(sea_level)
            } else {
                elev[u].max(sea_level)
            };
            spill_z[u] = sz;
            if !is_sink[u]
                && filled
                && elev[u] > sea_level + 1.0
                && (sz - h_route[u]) > 0.85
                && (sz - elev[u]) > 0.85
            {
                is_depression[u] = true;
            }
        } else {
            water_z[u] = wz_pf;
            spill_z[u] = sz;
            if !is_sink[u] && elev[u] > sea_level + 1.0 && (sz - elev[u]) > 0.85 {
                is_depression[u] = true;
            }
        }
    }

    for r in 1..(nz - 1) {
        for c in 1..(nx - 1) {
            let u = r * nx + c;
            if is_sink[u] {
                continue;
            }
            let fu = fq[u];
            let mut best_v: i32 = -1;
            let mut best_dist = stride_m;

            if !is_flat[u] {
                // Non-flat cell: steepest drop in `fq`.
                let mut best_slope = -1.0f64;
                let mut best_h = u32::MAX;
                for &(dc, dr, _, dscale) in &D8_OFFSETS {
                    let v = ((r as isize + dr) as usize) * nx + ((c as isize + dc) as usize);
                    if fq[v] < fu {
                        let d = stride_m * dscale;
                        let s = (fu - fq[v]) as f64 / d;
                        if s > best_slope + 1e-9
                            || ((s - best_slope).abs() <= 1e-9 && cell_hash[v] < best_h)
                        {
                            best_slope = s;
                            best_h = cell_hash[v];
                            best_v = v as i32;
                            best_dist = d;
                        }
                    }
                }
            } else {
                // Flat/depression cell: first check direct drop to a lower/non-flat exit cell,
                // otherwise follow steepest drop in Garbrecht-Martz `gm_rank`.
                let mut best_exit_score = -1.0f64;
                let mut best_exit_h = u32::MAX;
                for &(dc, dr, _, dscale) in &D8_OFFSETS {
                    let v = ((r as isize + dr) as usize) * nx + ((c as isize + dc) as usize);
                    if fq[v] < fu || (fq[v] == fu && !is_flat[v]) {
                        let d = stride_m * dscale;
                        let drop = ((fu - fq[v]).max(1)) as f64 / d;
                        if drop > best_exit_score + 1e-9
                            || ((drop - best_exit_score).abs() <= 1e-9
                                && cell_hash[v] < best_exit_h)
                        {
                            best_exit_score = drop;
                            best_exit_h = cell_hash[v];
                            best_v = v as i32;
                            best_dist = d;
                        }
                    }
                }
                if best_v < 0 {
                    let gmu = gm_rank[u];
                    let mut best_gm_slope = -1.0f64;
                    let mut best_h = u32::MAX;
                    for &(dc, dr, _, dscale) in &D8_OFFSETS {
                        let v = ((r as isize + dr) as usize) * nx + ((c as isize + dc) as usize);
                        if fq[v] == fu && gm_rank[v] < gmu {
                            let d = stride_m * dscale;
                            let s = (gmu - gm_rank[v]) as f64 / d;
                            if s > best_gm_slope + 1e-9
                                || ((s - best_gm_slope).abs() <= 1e-9 && cell_hash[v] < best_h)
                            {
                                best_gm_slope = s;
                                best_h = cell_hash[v];
                                best_v = v as i32;
                                best_dist = d;
                            }
                        }
                    }
                }
            }

            parent[u] = best_v;
            dist_p[u] = best_dist;
        }
    }

    // 6. Compute local downstream slopes.
    let mut slope = vec![0.0f64; n];
    for u in 0..n {
        let p = parent[u];
        if p >= 0 && elev[u] > shore_level {
            let pu = p as usize;
            let dz = (water_z[u] - water_z[pu]).max(0.0);
            slope[u] = dz / dist_p[u].max(1.0);
        }
    }

    // Flat cells rank above the non-flat exit cells of the same fill height (rank 0).
    let drain_key = (0..n)
        .map(|u| (fq[u], if is_flat[u] { gm_rank[u].saturating_add(1) } else { 0 }))
        .collect();

    FlowRoutingSolution {
        water_z,
        spill_z,
        spill_cell,
        parent,
        dist_p,
        slope,
        is_depression,
        drain_key,
    }
}

/// Deterministic seam portal emitted where an L0 macro flow edge crosses a `512 m` L1 tile edge.
#[derive(Clone, Copy, Debug)]
pub struct L1SeamPortal {
    /// World X coordinate snapped to the lowest real `4 m` F18 cell within `±32 m` along the edge.
    pub px: f64,
    /// World Z coordinate snapped to the lowest real `4 m` F18 cell within `±32 m` along the edge.
    pub pz: f64,
    /// Incoming continental discharge `Q_in` (`m^2 * rain`).
    pub q_in: f64,
    /// Incoming continental sediment flux `Qs_in`.
    pub qs_in: f64,
    /// Priority-Flood water elevation hint at the portal.
    pub water_y_hint: f64,
    /// Receiving L1 tile X index (`px / 512`).
    pub dst_l1_tx: i32,
    /// Receiving L1 tile Z index (`pz / 512`).
    pub dst_l1_tz: i32,
}

/// Macro depression mega-lake (`> 200 m`) extracted from L0 (`64 m`) Barnes Priority-Flood.
#[derive(Clone, Debug)]
pub struct MacroLakeRecord {
    /// Deterministic world-coordinate lake identifier.
    pub id: u64,
    /// Exact flat Priority-Flood spill elevation (verified against real F18 rim heights).
    pub spill_z: f64,
    /// Minimum natural elevation inside the flooded depression.
    pub min_elev: f64,
    /// World X coordinate of the exact spill-point saddle (outlet node).
    pub spill_x: f64,
    /// World Z coordinate of the exact spill-point saddle (outlet node).
    pub spill_z_coord: f64,
    /// Global L0 cell indices `(gx, gz)` belonging to this flooded depression.
    pub cells: Vec<(i64, i64)>,
    /// World-space bounding box of the flooded L0 cells.
    pub min_x: f64,
    pub max_x: f64,
    pub min_z: f64,
    pub max_z: f64,
    /// Accumulated basin outflow discharge `Q_lake_out = sum(Q_inflows) + Q_precip_basin`.
    pub q_out: f64,
    /// Outflowing sediment flux (after lake trapping).
    pub qs_out: f64,
}

/// Complete Level-0 Macro Basin Tile (`4096 × 4096 m` core + `4096 m` halo, `192 × 192` at `64 m`).
#[derive(Debug)]
pub struct MacroBasinTile {
    pub l0_tx: i32,
    pub l0_tz: i32,
    /// Global L0 cell index X of local column `0` (`l0_tx * 64 - 64`).
    pub gx0: i64,
    /// Global L0 cell index Z of local row `0` (`l0_tz * 64 - 64`).
    pub gz0: i64,
    pub seed: u64,
    pub sea_level: f64,
    /// Row-major (`r * 192 + c`) macro F18 elevation.
    pub elev: Vec<f64>,
    /// Row-major Priority-Flood water surface elevation.
    pub water_z: Vec<f64>,
    /// Row-major Priority-Flood spill elevation.
    pub spill_z: Vec<f64>,
    /// Row-major D8 downstream receiver (`-1` if sink/boundary).
    pub parent: Vec<i32>,
    /// Row-major `K₀ = 64`-hop accumulated discharge `Q`.
    pub discharge: Vec<f64>,
    /// Row-major `K₀ = 64`-hop accumulated sediment flux `Qs`.
    pub sediment: Vec<f64>,
    /// Row-major local slope.
    pub slope: Vec<f64>,
    /// Row-major depression flag (`spill_z - elev > 0.85`).
    pub is_depression: Vec<bool>,
    /// Single-authority L0 active river flag (stream-power + aridity initiation, propagated downstream).
    pub active_river: Vec<bool>,
    /// `8 × 8` bitmask of wet L1 fine tiles (`bit = ly * 8 + lx`) inside this L0 core.
    pub wet_l1_mask: u64,
    /// Deterministic L1 edge seam portals crossing edges inside and around this L0 core.
    pub portals: Vec<L1SeamPortal>,
    /// Macro coastal mouths / Tier-1A deltas overlapping this L0 core (+750 m margin).
    pub mouths: Vec<MouthRecord>,
    /// Macro Priority-Flood mega-lakes (`> 200 m`) overlapping this L0 core (+512 m margin).
    pub mega_lakes: Vec<MacroLakeRecord>,
}

impl MacroBasinTile {
    /// Returns `true` if L1 tile `(lx, ly)` (`0..8, 0..8`) inside this L0 core is marked wet.
    #[inline]
    #[must_use]
    pub const fn is_l1_wet(&self, lx: usize, ly: usize) -> bool {
        if lx >= L1_PER_L0_AXIS || ly >= L1_PER_L0_AXIS {
            return true;
        }
        ((self.wet_l1_mask >> (ly * L1_PER_L0_AXIS + lx)) & 1) != 0
    }

    /// Converts global L0 cell coordinates `(gx, gz)` into a flat index inside this `192 × 192`
    /// tile if in bounds.
    #[inline]
    #[must_use]
    pub fn cell_index(&self, gx: i64, gz: i64) -> Option<usize> {
        let c = gx - self.gx0;
        let r = gz - self.gz0;
        if (0..L0_GRID_N as i64).contains(&c) && (0..L0_GRID_N as i64).contains(&r) {
            Some((r as usize) * L0_GRID_N + (c as usize))
        } else {
            None
        }
    }

    /// Bilinearly interpolates `water_z` at arbitrary world coordinate `(wx, wz)` inside this tile.
    #[inline]
    #[must_use]
    pub fn sample_water_z_bilinear(&self, wx: f64, wz: f64) -> f64 {
        let fx = wx / f64::from(L0_STRIDE_M) - self.gx0 as f64;
        let fz = wz / f64::from(L0_STRIDE_M) - self.gz0 as f64;
        let c0 = (fx.floor() as isize).clamp(0, (L0_GRID_N - 2) as isize) as usize;
        let r0 = (fz.floor() as isize).clamp(0, (L0_GRID_N - 2) as isize) as usize;
        let tx = (fx - c0 as f64).clamp(0.0, 1.0);
        let tz = (fz - r0 as f64).clamp(0.0, 1.0);
        let z00 = self.water_z[r0 * L0_GRID_N + c0];
        let z10 = self.water_z[r0 * L0_GRID_N + c0 + 1];
        let z01 = self.water_z[(r0 + 1) * L0_GRID_N + c0];
        let z11 = self.water_z[(r0 + 1) * L0_GRID_N + c0 + 1];
        let a = z00 + tx * (z10 - z00);
        let b = z01 + tx * (z11 - z01);
        a + tz * (b - a)
    }

    /// Collects all L1 edge seam portals falling inside world bounding box `[x0, x1] × [z0, z1]`.
    pub fn portals_in_box(&self, x0: f64, x1: f64, z0: f64, z1: f64, out: &mut Vec<L1SeamPortal>) {
        for &p in &self.portals {
            if p.px >= x0 && p.px <= x1 && p.pz >= z0 && p.pz <= z1 {
                out.push(p);
            }
        }
    }

    /// Collects all coastal `MouthRecord`s whose delta fan overlaps `[x0, x1] × [z0, z1]`.
    pub fn mouths_overlapping(&self, x0: f64, x1: f64, z0: f64, z1: f64) -> Vec<MouthRecord> {
        let mut out = Vec::new();
        for m in &self.mouths {
            if !m.is_delta {
                continue;
            }
            let r = m.spec.fan_radius_u.max(m.spec.fan_radius_v) * 1.45 + 64.0;
            if m.spec.world_x + r >= x0
                && m.spec.world_x - r <= x1
                && m.spec.world_z + r >= z0
                && m.spec.world_z - r <= z1
            {
                out.push(m.clone());
            }
        }
        out
    }

    /// Collects all L0 Priority-Flood mega-lakes (`> 200 m`) overlapping `[x0, x1] × [z0, z1]`.
    pub fn mega_lakes_overlapping(
        &self,
        x0: f64,
        x1: f64,
        z0: f64,
        z1: f64,
    ) -> Vec<MacroLakeRecord> {
        let mut out = Vec::new();
        let pad = f64::from(L0_STRIDE_M) + 16.0;
        for ml in &self.mega_lakes {
            if ml.max_x + pad >= x0
                && ml.min_x - pad <= x1
                && ml.max_z + pad >= z0
                && ml.min_z - pad <= z1
            {
                out.push(ml.clone());
            }
        }
        out
    }
}

/// Converts a `KeenisField` [`Column`] into macro `(elev, rainfall, hardness)`.
#[inline]
pub(crate) fn column_to_macro(col: &Column) -> (f64, f64, f64) {
    let elev = f64::from(col.height);
    let elev_bonus = ((elev - SEA_LEVEL) / 180.0).clamp(0.0, 1.5);
    let m = f64::from(col.mountain).clamp(0.0, 1.0);
    let rainfall = (0.75 + 0.55 * elev_bonus + 0.22 * m).clamp(0.4, 2.4);
    let hardness = (0.25 + 0.65 * m).clamp(0.15, 0.95);
    (elev, rainfall, hardness)
}

/// Catmull-Rom 1D cubic interpolation weights for `t in [0, 1]`.
#[inline]
fn cr_weights(t: f64) -> [f64; 4] {
    let t2 = t * t;
    let t3 = t2 * t;
    [
        -0.5 * t + t2 - 0.5 * t3,
        1.0 - 2.5 * t2 + 1.5 * t3,
        0.5 * t + 2.0 * t2 - 1.5 * t3,
        -0.5 * t2 + 0.5 * t3,
    ]
}

/// Quadratic smooth minimum matching `KeenisField::smin`.
#[inline]
fn smin_f64(a: f64, b: f64, k: f64) -> f64 {
    if k <= 1e-9 {
        return a.min(b);
    }
    let h = (k - (a - b).abs()).max(0.0);
    a.min(b) - h * h / (4.0 * k)
}

/// Evaluates real F18 macro `(elev, mountain)` directly via `hk_world_to_shape` + `hk_uplift`,
/// bypassing `256×256` high-res `MacroShapeTile` allocation (20× faster across 12.288 km L0 tiles!).
#[inline]
fn sample_f18_uplift_fast(field: &KeenisField, wx: f64, wz: f64) -> (f64, f64, f64, f64) {
    let (sx, sz) = field.hk_world_to_shape(wx, wz);
    let (u, m, _c) = field.hk_uplift(sx, sz);
    (u, m.clamp(0.0, 1.0), sx, sz)
}

#[derive(Clone, Copy)]
struct MacroCarveSeg {
    ax: f64,
    az: f64,
    bx: f64,
    bz: f64,
    fa: f64,
    fb: f64,
    ow_a: f64,
    ow_b: f64,
    min_x: f64,
    max_x: f64,
    min_z: f64,
    max_z: f64,
    ow_max: f64,
    min_bed: f64,
    valid: bool,
}

impl MacroCarveSeg {
    const EMPTY: Self = Self {
        ax: 0.0,
        az: 0.0,
        bx: 0.0,
        bz: 0.0,
        fa: 0.0,
        fb: 0.0,
        ow_a: 0.0,
        ow_b: 0.0,
        min_x: 0.0,
        max_x: 0.0,
        min_z: 0.0,
        max_z: 0.0,
        ow_max: 0.0,
        min_bed: f64::INFINITY,
        valid: false,
    };
}

/// Applies F18's Level-0 (`3000 m`) and Level-1 (`1150 m`) macro valley carving onto the
/// `COARSE_N × COARSE_N` (`128 m`) uplift grid with ZERO `MacroShapeTile` builds!
/// Every node is evaluated ONCE via `hk_node`; steepest-descent `down`, exact Strahler `order`,
/// and exact `KeenisField::bed` are computed in-place on the pre-fetched lattice (`~3–4 ms`).
fn apply_f18_macro_valleys(
    field: &KeenisField,
    sea_level: f64,
    sx_arr: &[f64],
    sz_arr: &[f64],
    cu: &mut [f64],
) {
    let params = field.hk_params();
    let k_blend = params.blend;
    let n = cu.len();
    let ocean_skip_y = sea_level - 2.0;

    for level in 0..2u8 {
        let l = level as usize;
        let sp = params.level_spacing[l];
        let w = params.level_width[l] * sp;
        let flat = 0.04 * w;
        let pw = params.level_power[l];
        // Level 0 has wide valleys (up to ~0.7*sp); Level 1 has narrower valleys (< 0.4*sp) so ±1 cell suffices.
        let reach: i32 = if level == 0 { 2 } else { 1 };

        let mut lx_arr = vec![0.0f64; n];
        let mut lz_arr = vec![0.0f64; n];
        let mut min_lx = f64::INFINITY;
        let mut max_lx = f64::NEG_INFINITY;
        let mut min_lz = f64::INFINITY;
        let mut max_lz = f64::NEG_INFINITY;
        let mut any_land = false;

        for k in 0..n {
            if cu[k] <= ocean_skip_y {
                continue;
            }
            any_land = true;
            let (lx, lz) = field.hk_level_warp(level, sx_arr[k], sz_arr[k]);
            lx_arr[k] = lx;
            lz_arr[k] = lz;
            if lx < min_lx {
                min_lx = lx;
            }
            if lx > max_lx {
                max_lx = lx;
            }
            if lz < min_lz {
                min_lz = lz;
            }
            if lz > max_lz {
                max_lz = lz;
            }
        }
        if !any_land {
            continue;
        }

        let ci_min = (min_lx / sp).floor() as i32 - reach;
        let ci_max = (max_lx / sp).floor() as i32 + reach;
        let cj_min = (min_lz / sp).floor() as i32 - reach;
        let cj_max = (max_lz / sp).floor() as i32 + reach;
        let si = (ci_max - ci_min + 1) as usize;
        let sj = (cj_max - cj_min + 1) as usize;

        // Evaluate `hk_node` ONCE per lattice cell (with 1-cell border for steepest-descent lookup)
        let nsi = si + 2;
        let nsj = sj + 2;
        let mut nodes = Vec::with_capacity(nsi * nsj);
        for dj in 0..nsj {
            let cj = cj_min - 1 + dj as i32;
            for di in 0..nsi {
                let ci = ci_min - 1 + di as i32;
                nodes.push(field.hk_node(level, ci, cj));
            }
        }

        // Steepest-descent target index for every interior lattice node
        let n_lat = nsi * nsj;
        let mut down_idx = vec![-1i32; n_lat];
        for dj in 1..(nsj - 1) {
            for di in 1..(nsi - 1) {
                let idx = dj * nsi + di;
                let na = nodes[idx];
                let mut best_nb = -1i32;
                let mut best_slope = 0.0f64;
                for oz in -1isize..=1 {
                    for ox in -1isize..=1 {
                        if ox == 0 && oz == 0 {
                            continue;
                        }
                        let ni = (di as isize + ox) as usize;
                        let nj = (dj as isize + oz) as usize;
                        let nidx = nj * nsi + ni;
                        let nb = nodes[nidx];
                        let drop = na.elev - nb.elev;
                        if drop > 0.0 {
                            let d = (nb.x - na.x).hypot(nb.z - na.z).max(1.0);
                            let sl = drop / d;
                            if sl > best_slope {
                                best_slope = sl;
                                best_nb = nidx as i32;
                            }
                        }
                    }
                }
                down_idx[idx] = best_nb;
            }
        }

        // Exact 3-step Strahler-boosted stream order (0..=3) matching `KeenisField::order(depth=3)`
        // (base case depth=0 returns 1, then 3 steps accumulate `max(1 + child)` with +1 at confluences).
        let mut inflow_cnt = vec![0u8; n_lat];
        for &d in &down_idx {
            if d >= 0 {
                inflow_cnt[d as usize] = inflow_cnt[d as usize].saturating_add(1);
            }
        }
        let mut order = vec![1u8; n_lat];
        for _ in 0..3 {
            let prev = order.clone();
            let mut next_o = vec![0u8; n_lat];
            for u in 0..n_lat {
                let d = down_idx[u];
                if d >= 0 {
                    let du = d as usize;
                    let cand = 1 + prev[u];
                    if cand > next_o[du] {
                        next_o[du] = cand;
                    }
                }
            }
            for u in 0..n_lat {
                if inflow_cnt[u] >= 2 {
                    next_o[u] = next_o[u].saturating_add(1);
                }
                order[u] = next_o[u].min(3);
            }
        }

        // Exact `KeenisField::bed(level, node, order)` formula for every lattice node
        const K_ORDER: [f64; 4] = [0.45, 0.75, 0.92, 1.0];
        let mut beds = vec![0.0f64; n_lat];
        for u in 0..n_lat {
            let nd = nodes[u];
            let full = if level == 0 {
                SEA_LEVEL
                    + (nd.elev - SEA_LEVEL).max(0.0) * params.floor_fraction
                    + (nd.elev - SEA_LEVEL).min(0.0)
            } else {
                nd.elev - params.level_depth[l] * (nd.elev - nd.base_floor).max(0.0)
            };
            let k = K_ORDER[order[u].min(3) as usize];
            beds[u] = nd.elev - k * (nd.elev - full);
        }

        let mut segs = vec![MacroCarveSeg::EMPTY; si * sj];
        for dj in 0..sj {
            for di in 0..si {
                let ua = (dj + 1) * nsi + (di + 1);
                let db = down_idx[ua];
                if db < 0 {
                    continue;
                }
                let ub = db as usize;
                let na = nodes[ua];
                let nb = nodes[ub];
                let fa = beds[ua];
                let fb = beds[ub];
                let ow_a = w * (0.55 + 0.15 * f64::from(order[ua]));
                let ow_b = w * (0.55 + 0.15 * f64::from(order[ub]));
                segs[dj * si + di] = MacroCarveSeg {
                    ax: na.x,
                    az: na.z,
                    bx: nb.x,
                    bz: nb.z,
                    fa,
                    fb,
                    ow_a,
                    ow_b,
                    min_x: na.x.min(nb.x),
                    max_x: na.x.max(nb.x),
                    min_z: na.z.min(nb.z),
                    max_z: na.z.max(nb.z),
                    ow_max: ow_a.max(ow_b),
                    min_bed: fa.min(fb),
                    valid: true,
                };
            }
        }

        for k in 0..n {
            let hk = cu[k];
            if hk <= ocean_skip_y {
                continue;
            }
            let lx = lx_arr[k];
            let lz = lz_arr[k];
            let ci = (lx / sp).floor() as i32;
            let cj = (lz / sp).floor() as i32;
            let mut out_h = hk;

            for dj in -reach..=reach {
                let sj_idx = (cj + dj - cj_min) as usize;
                let row = sj_idx * si;
                for di in -reach..=reach {
                    let si_idx = (ci + di - ci_min) as usize;
                    let s = &segs[row + si_idx];
                    if !s.valid || s.min_bed >= hk {
                        continue;
                    }
                    let dx_box = if lx < s.min_x {
                        s.min_x - lx
                    } else if lx > s.max_x {
                        lx - s.max_x
                    } else {
                        0.0
                    };
                    let dz_box = if lz < s.min_z {
                        s.min_z - lz
                    } else if lz > s.max_z {
                        lz - s.max_z
                    } else {
                        0.0
                    };
                    if dx_box * dx_box + dz_box * dz_box > s.ow_max * s.ow_max {
                        continue;
                    }
                    let vx = s.bx - s.ax;
                    let vz = s.bz - s.az;
                    let len2 = vx * vx + vz * vz;
                    let t = if len2 > 1e-12 {
                        (((lx - s.ax) * vx + (lz - s.az) * vz) / len2).clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                    let px = s.ax + t * vx;
                    let pz = s.az + t * vz;
                    let d = (lx - px).hypot(lz - pz);
                    let bed = s.fa + t * (s.fb - s.fa);
                    let ow = s.ow_a + t * (s.ow_b - s.ow_a);
                    if bed < hk && d < ow {
                        let depth = hk - bed;
                        let kk = k_blend.min(0.5 * depth);
                        let u_prof = ((d - flat) / (ow - flat).max(1.0)).clamp(0.0, 1.0);
                        let p_val = if pw == 1.0 { u_prof } else { u_prof.powf(pw) };
                        let cut = bed + (depth + kk) * p_val;
                        out_h = smin_f64(out_h, cut, kk);
                    }
                }
            }
            cu[k] = out_h;
        }
    }
}

/// Builds a Level-0 [`MacroBasinTile`] directly from [`KeenisField`] by evaluating real F18 macro
/// uplift + Level-0/Level-1 carved valleys (`3000 m` / `1150 m`) on the world-aligned `128 m`
/// lattice (`99 × 99` nodes) and Catmull-Rom bicubic interpolating onto the `64 m` (`192 × 192`)
/// grid (`~25–35 ms`, 0-ULP world-coordinate invariant across all L0 tiles!).
#[must_use]
pub fn build_macro_basin_tile(
    field: &KeenisField,
    l0_tx: i32,
    l0_tz: i32,
    seed: u64,
    sea_level: f64,
    q_river_threshold: f64,
) -> MacroBasinTile {
    let gx0 = i64::from(l0_tx) * (L0_CORE_CELLS as i64) - (L0_HALO_CELLS as i64);
    let gz0 = i64::from(l0_tz) * (L0_CORE_CELLS as i64) - (L0_HALO_CELLS as i64);
    let n = L0_GRID_N * L0_GRID_N;

    // World-aligned 128 m coarse lattice (every even L0 index, with 1-node Catmull-Rom border
    // on each side: `gx0` is always even since L0_CORE_CELLS=64 and L0_HALO_CELLS=64).
    const COARSE_N: usize = L0_GRID_N / 2 + 3; // 96 + 3 = 99
    let cgx0 = gx0 - 2; // even
    let cgz0 = gz0 - 2; // even
    let stride_f = f64::from(L0_STRIDE_M);

    let mut cu = vec![0.0f64; COARSE_N * COARSE_N];
    let mut cm = vec![0.0f64; COARSE_N * COARSE_N];
    let mut sx_arr = vec![0.0f64; COARSE_N * COARSE_N];
    let mut sz_arr = vec![0.0f64; COARSE_N * COARSE_N];
    for cr in 0..COARSE_N {
        let wz = (cgz0 + (cr as i64) * 2) as f64 * stride_f;
        let row = cr * COARSE_N;
        for cc in 0..COARSE_N {
            let wx = (cgx0 + (cc as i64) * 2) as f64 * stride_f;
            let (u, m, sx, sz) = sample_f18_uplift_fast(field, wx, wz);
            let k = row + cc;
            cu[k] = u;
            cm[k] = m;
            sx_arr[k] = sx;
            sz_arr[k] = sz;
        }
    }

    // Apply F18's real Level-0 (3000 m) and Level-1 (1150 m) macro valley carving so L0 macro
    // drainage tracks real continental F18 valleys all the way to coastal deltas!
    apply_f18_macro_valleys(field, sea_level, &sx_arr, &sz_arr, &mut cu);

    let mut elev = vec![0.0f64; n];
    let mut rainfall = vec![0.0f64; n];
    let mut hardness = vec![0.0f64; n];
    let w_half = cr_weights(0.5);

    for r in 0..L0_GRID_N {
        let cr0 = (r / 2) + 1; // index of even node <= r (since cgz0 = gz0 - 2)
        let odd_z = (r & 1) != 0;
        let row_dst = r * L0_GRID_N;
        for c in 0..L0_GRID_N {
            let cc0 = (c / 2) + 1;
            let odd_x = (c & 1) != 0;
            let (e, m) = match (odd_x, odd_z) {
                (false, false) => {
                    let ci = cr0 * COARSE_N + cc0;
                    (cu[ci], cm[ci])
                }
                (true, false) => {
                    let row = cr0 * COARSE_N;
                    let eu = w_half[0] * cu[row + cc0 - 1]
                        + w_half[1] * cu[row + cc0]
                        + w_half[2] * cu[row + cc0 + 1]
                        + w_half[3] * cu[row + cc0 + 2];
                    let em = w_half[0] * cm[row + cc0 - 1]
                        + w_half[1] * cm[row + cc0]
                        + w_half[2] * cm[row + cc0 + 1]
                        + w_half[3] * cm[row + cc0 + 2];
                    (eu, em.clamp(0.0, 1.0))
                }
                (false, true) => {
                    let eu = w_half[0] * cu[(cr0 - 1) * COARSE_N + cc0]
                        + w_half[1] * cu[cr0 * COARSE_N + cc0]
                        + w_half[2] * cu[(cr0 + 1) * COARSE_N + cc0]
                        + w_half[3] * cu[(cr0 + 2) * COARSE_N + cc0];
                    let em = w_half[0] * cm[(cr0 - 1) * COARSE_N + cc0]
                        + w_half[1] * cm[cr0 * COARSE_N + cc0]
                        + w_half[2] * cm[(cr0 + 1) * COARSE_N + cc0]
                        + w_half[3] * cm[(cr0 + 2) * COARSE_N + cc0];
                    (eu, em.clamp(0.0, 1.0))
                }
                (true, true) => {
                    let mut eu = 0.0;
                    let mut em = 0.0;
                    for dz in 0..4 {
                        let row = (cr0 + dz - 1) * COARSE_N;
                        let wz_k = w_half[dz];
                        let ru = w_half[0] * cu[row + cc0 - 1]
                            + w_half[1] * cu[row + cc0]
                            + w_half[2] * cu[row + cc0 + 1]
                            + w_half[3] * cu[row + cc0 + 2];
                        let rm = w_half[0] * cm[row + cc0 - 1]
                            + w_half[1] * cm[row + cc0]
                            + w_half[2] * cm[row + cc0 + 1]
                            + w_half[3] * cm[row + cc0 + 2];
                        eu += wz_k * ru;
                        em += wz_k * rm;
                    }
                    (eu, em.clamp(0.0, 1.0))
                }
            };
            let elev_bonus = ((e - sea_level) / 180.0).clamp(0.0, 1.5);
            let dst = row_dst + c;
            elev[dst] = e;
            rainfall[dst] = (0.75 + 0.55 * elev_bonus + 0.22 * m).clamp(0.4, 2.4);
            hardness[dst] = (0.25 + 0.65 * m).clamp(0.15, 0.95);
        }
    }

    let elev_for_probes = elev.clone();

    build_macro_basin_tile_from_arrays(
        l0_tx,
        l0_tz,
        gx0,
        gz0,
        seed,
        sea_level,
        q_river_threshold,
        elev,
        rainfall,
        hardness,
        Some(field),
        move |wx, wz| {
            let fx = wx / stride_f - gx0 as f64;
            let fz = wz / stride_f - gz0 as f64;
            let c0 = (fx.floor() as isize).clamp(0, (L0_GRID_N - 2) as isize) as usize;
            let r0 = (fz.floor() as isize).clamp(0, (L0_GRID_N - 2) as isize) as usize;
            let tx = (fx - c0 as f64).clamp(0.0, 1.0);
            let tz = (fz - r0 as f64).clamp(0.0, 1.0);
            let z00 = elev_for_probes[r0 * L0_GRID_N + c0];
            let z10 = elev_for_probes[r0 * L0_GRID_N + c0 + 1];
            let z01 = elev_for_probes[(r0 + 1) * L0_GRID_N + c0];
            let z11 = elev_for_probes[(r0 + 1) * L0_GRID_N + c0 + 1];
            (z00 + tx * (z10 - z00)) * (1.0 - tz) + (z01 + tx * (z11 - z01)) * tz
        },
    )
}

/// Builds a Level-0 [`MacroBasinTile`] using a custom `(wx, wz) -> (elev, rainfall, hardness)`
/// sampler (for synthetic seam, Hack's Law, and Flint's Law unit tests).
pub fn build_macro_basin_tile_with_sampler<F>(
    l0_tx: i32,
    l0_tz: i32,
    seed: u64,
    sea_level: f64,
    q_river_threshold: f64,
    sample_fn: F,
) -> MacroBasinTile
where
    F: Fn(f64, f64) -> (f64, f64, f64),
{
    let gx0 = i64::from(l0_tx) * (L0_CORE_CELLS as i64) - (L0_HALO_CELLS as i64);
    let gz0 = i64::from(l0_tz) * (L0_CORE_CELLS as i64) - (L0_HALO_CELLS as i64);
    let n = L0_GRID_N * L0_GRID_N;

    let mut elev = vec![0.0f64; n];
    let mut rainfall = vec![0.0f64; n];
    let mut hardness = vec![0.0f64; n];

    for r in 0..L0_GRID_N {
        let wz = (gz0 + r as i64) as f64 * f64::from(L0_STRIDE_M);
        for c in 0..L0_GRID_N {
            let wx = (gx0 + c as i64) as f64 * f64::from(L0_STRIDE_M);
            let (e, rn, hd) = sample_fn(wx, wz);
            let idx = r * L0_GRID_N + c;
            elev[idx] = e;
            rainfall[idx] = rn;
            hardness[idx] = hd;
        }
    }

    build_macro_basin_tile_from_arrays(
        l0_tx,
        l0_tz,
        gx0,
        gz0,
        seed,
        sea_level,
        q_river_threshold,
        elev,
        rainfall,
        hardness,
        None,
        |wx, wz| sample_fn(wx, wz).0,
    )
}

fn build_macro_basin_tile_from_arrays<FE>(
    l0_tx: i32,
    l0_tz: i32,
    gx0: i64,
    gz0: i64,
    seed: u64,
    sea_level: f64,
    q_river_threshold: f64,
    elev: Vec<f64>,
    rainfall: Vec<f64>,
    hardness: Vec<f64>,
    field_opt: Option<&KeenisField>,
    sample_elev_fine: FE,
) -> MacroBasinTile
where
    FE: Fn(f64, f64) -> f64,
{
    let n = L0_GRID_N * L0_GRID_N;
    let stride_f = f64::from(L0_STRIDE_M);
    let shore_level = sea_level - 1.0;

    // 1. Barnes (2014) Priority-Flood + Garbrecht & Martz (1997) Dual-Gradient Flat Routing
    let sol = solve_priority_flood_garbrecht_martz(
        L0_GRID_N,
        L0_GRID_N,
        gx0,
        gz0,
        stride_f,
        sea_level,
        seed,
        &elev,
        None,
        None,
    );

    // 2. Finite-Horizon K₀ = 64 Hops Discharge Q & Sediment Flux Qs
    let cell_area = stride_f * stride_f; // 4096 m^2
    let mut valid_p = vec![false; n];
    for u in 0..n {
        if sol.parent[u] >= 0 && elev[u] > shore_level {
            valid_p[u] = true;
        }
    }

    let q_local: Vec<f64> = (0..n).map(|u| rainfall[u] * cell_area).collect();
    let mut discharge = q_local.clone();
    let mut cur_q = q_local;
    let mut nxt_q = vec![0.0f64; n];

    // 48-hop additive catchment accumulation + 16-hop monotone downstream floor = 64 total hops
    // (<= 64 halo cells, guaranteeing exact L0 border invariance AND preventing Q drop-offs).
    const K_ACC: usize = 48;
    const K_MONO: usize = L0_K_HOPS - K_ACC;

    for _ in 0..K_ACC {
        nxt_q.fill(0.0);
        for u in 0..n {
            if valid_p[u] && cur_q[u] > 0.0 {
                nxt_q[sol.parent[u] as usize] += cur_q[u];
            }
        }
        for u in 0..n {
            discharge[u] += nxt_q[u];
        }
        std::mem::swap(&mut cur_q, &mut nxt_q);
    }

    let l0_q_river = q_river_threshold * L0_RIVER_Q_SCALE;

    // Monotone downstream envelope (bounded to K_MONO = 16 hops so total horizon == K₀ = 64 <= halo).
    // Prevents any active river from dropping below Q_threshold on narrow canyons.
    let mut q_prop = discharge.clone();
    for _ in 0..K_MONO {
        nxt_q.fill(0.0);
        for u in 0..n {
            if valid_p[u] && q_prop[u] >= l0_q_river * 0.70 {
                let pu = sol.parent[u] as usize;
                if q_prop[u] > nxt_q[pu] {
                    nxt_q[pu] = q_prop[u];
                }
            }
        }
        for u in 0..n {
            if nxt_q[u] > discharge[u] {
                discharge[u] = nxt_q[u];
            }
            q_prop[u] = nxt_q[u];
        }
    }

    // Sediment flux Qs (K_ACC hops)
    let mut sediment = vec![0.0f64; n];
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
            let sp = discharge[u].max(1.0).sqrt() * sol.slope[u];
            let erod = (1.15 - hardness[u]).max(0.15);
            let dq_local = 0.095 * erod * sp * sol.dist_p[u];
            cur_qs[u] = dq_local * ret;
        }
    }
    let mut nxt_qs = vec![0.0f64; n];
    for _ in 0..K_ACC {
        nxt_qs.fill(0.0);
        for u in 0..n {
            if valid_p[u] && cur_qs[u] > 0.0 {
                nxt_qs[sol.parent[u] as usize] += cur_qs[u];
            }
        }
        for u in 0..n {
            sediment[u] += nxt_qs[u];
            cur_qs[u] = nxt_qs[u] * retain_arr[u];
        }
    }

    // 3. Macro Coastal Delta Mouths (extracted at L0 with full 4096 m halo so ~700 m delta fans
    //    never clip across 512 m L1 tile boundaries).
    let mouths = extract_l0_coastal_mouths(
        gx0,
        gz0,
        &elev,
        &sol.parent,
        &discharge,
        &sediment,
        &sol.is_depression,
        sea_level,
        l0_q_river,
        seed,
        &sample_elev_fine,
    );

    // 3b. Extract L0 Priority-Flood Mega-Lakes (> 200 m span) with real-F18 rim verification
    //     and accumulate total basin outflow `Q_lake_out` at each lake's exact spill-point saddle.
    let core_x0 = f64::from(l0_tx) * L0_CORE_SIZE_M;
    let core_z0 = f64::from(l0_tz) * L0_CORE_SIZE_M;
    let mega_lakes = extract_l0_mega_lakes(
        gx0,
        gz0,
        core_x0,
        core_z0,
        &elev,
        &rainfall,
        &sol.spill_z,
        &sol.spill_cell,
        &sol.parent,
        &mut discharge,
        &mut sediment,
        sea_level,
        seed,
        field_opt,
    );

    // Propagate L0 mega-lake outlet discharge downstream (bounded K_ACC hops) so lake outlets
    // crossing any 512 m L1 border always emit an exact L0 border portal.
    for ml in &mega_lakes {
        let sc = (ml.spill_x / f64::from(L0_STRIDE_M)).round() as i64 - gx0;
        let sr = (ml.spill_z_coord / f64::from(L0_STRIDE_M)).round() as i64 - gz0;
        if (0..L0_GRID_N as i64).contains(&sc) && (0..L0_GRID_N as i64).contains(&sr) {
            let mut curr = (sr as usize) * L0_GRID_N + (sc as usize);
            let q_out = ml.q_out.max(discharge[curr]);
            let qs_out = ml.qs_out.max(sediment[curr]);
            for _ in 0..K_ACC {
                let p = sol.parent[curr];
                if p < 0 {
                    break;
                }
                let pu = p as usize;
                if elev[pu] <= shore_level {
                    break;
                }
                if q_out > discharge[pu] {
                    discharge[pu] = q_out;
                }
                if qs_out > sediment[pu] {
                    sediment[pu] = qs_out;
                }
                curr = pu;
            }
        }
    }

    // 3c. Single-authority L0 active river mask: stream-power + aridity initiation threshold
    //     `Omega = K(H) * (Q / Q_act)^0.50 * (S / 0.01)^0.35 >= Omega_crit(aridity)`, propagated
    //     downstream for bounded K_ACC hops so active L0 trunks never drop out mid-slope.
    let l0_active_q = l0_q_river * 0.78;
    let mut active_river = vec![false; n];
    for u in 0..n {
        if elev[u] > shore_level
            && l0_river_stream_power_ok(
                discharge[u],
                l0_active_q,
                sol.slope[u],
                rainfall[u],
                hardness[u],
                elev[u],
                sea_level,
            )
        {
            active_river[u] = true;
        }
    }
    let active_seeds: Vec<usize> = (0..n).filter(|&u| active_river[u]).collect();
    for su in active_seeds {
        let mut curr = su;
        for _ in 0..K_ACC {
            let p = sol.parent[curr];
            if p < 0 {
                break;
            }
            let pu = p as usize;
            if elev[pu] <= shore_level || active_river[pu] {
                break;
            }
            active_river[pu] = true;
            if discharge[pu] < l0_active_q {
                discharge[pu] = l0_active_q;
            }
            curr = pu;
        }
    }

    // 4. Deterministic L1 Edge Seam Portals: L0 is the sole authority for any river crossing
    //    a 512 m L1 border (every active L0 river edge emits an exact portal, zero mismatch).
    let portals = extract_l1_seam_portals(
        gx0,
        gz0,
        &elev,
        &sol.water_z,
        &sol.parent,
        &discharge,
        &sediment,
        &active_river,
        shore_level,
        seed,
        &sample_elev_fine,
    );

    // 5. Compute 8 × 8 L1 Wet-Tile Bitmask (1-cell / 64 m margin around each 512 m L1 core).
    let mut wet_l1_mask = 0u64;
    let wet_q_thresh = l0_q_river * 0.65;

    for ly in 0..L1_PER_L0_AXIS {
        let r_lo = L0_HALO_CELLS + ly * 8 - 1;
        let r_hi = L0_HALO_CELLS + (ly + 1) * 8 + 1;
        let tile_z0 = core_z0 + (ly as f64) * f64::from(L1_CORE_SIZE_M);
        let tile_z1 = tile_z0 + f64::from(L1_CORE_SIZE_M);

        for lx in 0..L1_PER_L0_AXIS {
            let c_lo = L0_HALO_CELLS + lx * 8 - 1;
            let c_hi = L0_HALO_CELLS + (lx + 1) * 8 + 1;
            let mut is_wet = false;

            'scan: for r in r_lo..r_hi {
                let row = r * L0_GRID_N;
                for c in c_lo..c_hi {
                    let u = row + c;
                    if (elev[u] > shore_level && discharge[u] >= wet_q_thresh)
                        || sol.is_depression[u]
                    {
                        is_wet = true;
                        break 'scan;
                    }
                }
            }

            if !is_wet {
                let tile_x0 = core_x0 + (lx as f64) * f64::from(L1_CORE_SIZE_M);
                let tile_x1 = tile_x0 + f64::from(L1_CORE_SIZE_M);
                for m in &mouths {
                    if !m.is_delta {
                        continue;
                    }
                    let rad = m.spec.fan_radius_u.max(m.spec.fan_radius_v) * 1.45 + 64.0;
                    if m.spec.world_x + rad >= tile_x0
                        && m.spec.world_x - rad <= tile_x1
                        && m.spec.world_z + rad >= tile_z0
                        && m.spec.world_z - rad <= tile_z1
                    {
                        is_wet = true;
                        break;
                    }
                }
                if !is_wet {
                    let pad = f64::from(L0_STRIDE_M) + 16.0;
                    for ml in &mega_lakes {
                        if ml.max_x + pad >= tile_x0
                            && ml.min_x - pad <= tile_x1
                            && ml.max_z + pad >= tile_z0
                            && ml.min_z - pad <= tile_z1
                        {
                            is_wet = true;
                            break;
                        }
                    }
                }
            }

            if is_wet {
                wet_l1_mask |= 1u64 << (ly * L1_PER_L0_AXIS + lx);
            }
        }
    }

    MacroBasinTile {
        l0_tx,
        l0_tz,
        gx0,
        gz0,
        seed,
        sea_level,
        elev,
        water_z: sol.water_z,
        spill_z: sol.spill_z,
        parent: sol.parent,
        discharge,
        sediment,
        slope: sol.slope,
        is_depression: sol.is_depression,
        active_river,
        wet_l1_mask,
        portals,
        mouths,
        mega_lakes,
    }
}

/// Fast local Level-2 (`400 m`) F18 valley-carving verifier for candidate L0 mega-lake rims.
/// Uses `hk_world_to_shape` + `hk_level_warp(2, ...)` + `hk_node(2, ...)` directly (zero
/// `MacroShapeTile` allocations, `< 0.05 ms` per candidate!) so alpine basins drained by a
/// Level-2 (`400 m`) valley are never falsely promoted as perched L0 mega-lakes.
fn apply_f18_level2_local(
    field: &KeenisField,
    sea_level: f64,
    world_pts: &[(f64, f64)],
    heights: &mut [f64],
) {
    let n = world_pts.len();
    if n == 0 {
        return;
    }
    let params = field.hk_params();
    let k_blend = params.blend;
    let level: u8 = 2;
    let l: usize = 2;
    let sp = params.level_spacing[l];
    let w = params.level_width[l] * sp;
    let flat = 0.04 * w;
    let pw = params.level_power[l];
    let reach: i32 = 1;
    let ocean_skip_y = sea_level - 2.0;

    let mut lx_arr = vec![0.0f64; n];
    let mut lz_arr = vec![0.0f64; n];
    let mut min_lx = f64::INFINITY;
    let mut max_lx = f64::NEG_INFINITY;
    let mut min_lz = f64::INFINITY;
    let mut max_lz = f64::NEG_INFINITY;
    let mut any_land = false;

    for (k, &(wx, wz)) in world_pts.iter().enumerate() {
        if heights[k] <= ocean_skip_y {
            continue;
        }
        any_land = true;
        let (sx, sz) = field.hk_world_to_shape(wx, wz);
        let (lx, lz) = field.hk_level_warp(level, sx, sz);
        lx_arr[k] = lx;
        lz_arr[k] = lz;
        min_lx = min_lx.min(lx);
        max_lx = max_lx.max(lx);
        min_lz = min_lz.min(lz);
        max_lz = max_lz.max(lz);
    }
    if !any_land {
        return;
    }

    let ci_min = (min_lx / sp).floor() as i32 - reach;
    let ci_max = (max_lx / sp).floor() as i32 + reach;
    let cj_min = (min_lz / sp).floor() as i32 - reach;
    let cj_max = (max_lz / sp).floor() as i32 + reach;
    let si = (ci_max - ci_min + 1) as usize;
    let sj = (cj_max - cj_min + 1) as usize;
    let nsi = si + 2;
    let nsj = sj + 2;

    let mut nodes = Vec::with_capacity(nsi * nsj);
    for dj in 0..nsj {
        let cj = cj_min - 1 + dj as i32;
        for di in 0..nsi {
            let ci = ci_min - 1 + di as i32;
            nodes.push(field.hk_node(level, ci, cj));
        }
    }

    let n_lat = nsi * nsj;
    let mut down_idx = vec![-1i32; n_lat];
    for dj in 1..(nsj - 1) {
        for di in 1..(nsi - 1) {
            let idx = dj * nsi + di;
            let na = nodes[idx];
            let mut best_nb = -1i32;
            let mut best_slope = 0.0f64;
            for oz in -1isize..=1 {
                for ox in -1isize..=1 {
                    if ox == 0 && oz == 0 {
                        continue;
                    }
                    let nidx = ((dj as isize + oz) as usize) * nsi + ((di as isize + ox) as usize);
                    let nb = nodes[nidx];
                    let drop = na.elev - nb.elev;
                    if drop > 0.0 {
                        let d = (nb.x - na.x).hypot(nb.z - na.z).max(1.0);
                        let sl = drop / d;
                        if sl > best_slope {
                            best_slope = sl;
                            best_nb = nidx as i32;
                        }
                    }
                }
            }
            down_idx[idx] = best_nb;
        }
    }

    let mut inflow_cnt = vec![0u8; n_lat];
    for &d in &down_idx {
        if d >= 0 {
            inflow_cnt[d as usize] = inflow_cnt[d as usize].saturating_add(1);
        }
    }
    let mut order = vec![1u8; n_lat];
    for _ in 0..3 {
        let prev = order.clone();
        let mut next_o = vec![0u8; n_lat];
        for u in 0..n_lat {
            let d = down_idx[u];
            if d >= 0 {
                let du = d as usize;
                let cand = 1 + prev[u];
                if cand > next_o[du] {
                    next_o[du] = cand;
                }
            }
        }
        for u in 0..n_lat {
            if inflow_cnt[u] >= 2 {
                next_o[u] = next_o[u].saturating_add(1);
            }
            order[u] = next_o[u].min(3);
        }
    }

    const K_ORDER: [f64; 4] = [0.45, 0.75, 0.92, 1.0];
    let mut beds = vec![0.0f64; n_lat];
    for u in 0..n_lat {
        let nd = nodes[u];
        let full = nd.elev - params.level_depth[l] * (nd.elev - nd.base_floor).max(0.0);
        let k = K_ORDER[order[u].min(3) as usize];
        beds[u] = nd.elev - k * (nd.elev - full);
    }

    let mut segs = vec![MacroCarveSeg::EMPTY; si * sj];
    for dj in 0..sj {
        for di in 0..si {
            let ua = (dj + 1) * nsi + (di + 1);
            let db = down_idx[ua];
            if db < 0 {
                continue;
            }
            let ub = db as usize;
            let na = nodes[ua];
            let nb = nodes[ub];
            let fa = beds[ua];
            let fb = beds[ub];
            let ow_a = w * (0.55 + 0.15 * f64::from(order[ua]));
            let ow_b = w * (0.55 + 0.15 * f64::from(order[ub]));
            segs[dj * si + di] = MacroCarveSeg {
                ax: na.x,
                az: na.z,
                bx: nb.x,
                bz: nb.z,
                fa,
                fb,
                ow_a,
                ow_b,
                min_x: na.x.min(nb.x),
                max_x: na.x.max(nb.x),
                min_z: na.z.min(nb.z),
                max_z: na.z.max(nb.z),
                ow_max: ow_a.max(ow_b),
                min_bed: fa.min(fb),
                valid: true,
            };
        }
    }

    for k in 0..n {
        let hk = heights[k];
        if hk <= ocean_skip_y {
            continue;
        }
        let lx = lx_arr[k];
        let lz = lz_arr[k];
        let ci = (lx / sp).floor() as i32;
        let cj = (lz / sp).floor() as i32;
        let mut out_h = hk;

        for dj in -reach..=reach {
            let sj_idx = (cj + dj - cj_min) as usize;
            let row = sj_idx * si;
            for di in -reach..=reach {
                let si_idx = (ci + di - ci_min) as usize;
                let s = &segs[row + si_idx];
                if !s.valid || s.min_bed >= hk {
                    continue;
                }
                let vx = s.bx - s.ax;
                let vz = s.bz - s.az;
                let len2 = vx * vx + vz * vz;
                let t = if len2 > 1e-12 {
                    (((lx - s.ax) * vx + (lz - s.az) * vz) / len2).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let px = s.ax + t * vx;
                let pz = s.az + t * vz;
                let d = (lx - px).hypot(lz - pz);
                let bed = s.fa + t * (s.fb - s.fa);
                let ow = s.ow_a + t * (s.ow_b - s.ow_a);
                if bed < hk && d < ow {
                    let depth = hk - bed;
                    let kk = k_blend.min(0.5 * depth);
                    let u_prof = ((d - flat) / (ow - flat).max(1.0)).clamp(0.0, 1.0);
                    let p_val = if pw == 1.0 { u_prof } else { u_prof.powf(pw) };
                    let cut = bed + (depth + kk) * p_val;
                    out_h = smin_f64(out_h, cut, kk);
                }
            }
        }
        heights[k] = out_h;
    }
}

/// Extracts L0 Priority-Flood mega-lakes (`> 200 m` span, `<= 2500 m` span for exact L0 halo
/// seam invariance, depth `>= 1.2 m`, `spill_z > sea_level + 1.0`) directly from L0's in-memory
/// Priority-Flood arrays (verifying rims against F18 Level-2 `400 m` valleys with zero
/// `MacroShapeTile` builds) and injects accumulated basin outflow `Q_lake_out` at each lake's
/// exact spill-point saddle `(sx, sz)`.
fn extract_l0_mega_lakes(
    gx0: i64,
    gz0: i64,
    core_x0: f64,
    core_z0: f64,
    elev: &[f64],
    rainfall: &[f64],
    spill_z: &[f64],
    spill_cell: &[i32],
    parent: &[i32],
    discharge: &mut [f64],
    sediment: &mut [f64],
    sea_level: f64,
    seed: u64,
    field_opt: Option<&KeenisField>,
) -> Vec<MacroLakeRecord> {
    let n = L0_GRID_N * L0_GRID_N;
    let stride_f = f64::from(L0_STRIDE_M);
    let cell_area = stride_f * stride_f;
    let keep_x0 = core_x0 - 512.0;
    let keep_x1 = core_x0 + L0_CORE_SIZE_M + 512.0;
    let keep_z0 = core_z0 - 512.0;
    let keep_z1 = core_z0 + L0_CORE_SIZE_M + 512.0;

    let mut visited = vec![false; n];
    let mut out: Vec<MacroLakeRecord> = Vec::new();
    let mut in_comp = vec![false; n];

    for r in 8..(L0_GRID_N - 8) {
        let row = r * L0_GRID_N;
        for c in 8..(L0_GRID_N - 8) {
            let start = row + c;
            let sc = spill_cell[start];
            if visited[start] || sc < 0 || spill_z[start] <= sea_level + 1.0 || elev[start] >= spill_z[start] {
                continue;
            }
            let sz0 = spill_z[start];
            let mut comp = Vec::new();
            let mut stack = vec![start];
            visited[start] = true;
            let mut touches_outer = false;
            let mut min_c = c;
            let mut max_c = c;
            let mut min_r = r;
            let mut max_r = r;
            let mut min_gx = i64::MAX;
            let mut min_gz = i64::MAX;
            let mut min_elev = f64::INFINITY;

            while let Some(u) = stack.pop() {
                comp.push(u);
                let ur = u / L0_GRID_N;
                let uc = u % L0_GRID_N;
                if ur < 8 || ur >= L0_GRID_N - 8 || uc < 8 || uc >= L0_GRID_N - 8 {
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
                    if nr < 0 || nc < 0 || nr >= L0_GRID_N as isize || nc >= L0_GRID_N as isize {
                        continue;
                    }
                    let v = (nr as usize) * L0_GRID_N + (nc as usize);
                    if !visited[v] && spill_cell[v] == sc && elev[v] < sz0 {
                        visited[v] = true;
                        stack.push(v);
                    }
                }
            }

            let saddle_u = sc as usize;
            let sr = saddle_u / L0_GRID_N;
            let sc_col = saddle_u % L0_GRID_N;
            if touches_outer || sr < 8 || sr >= L0_GRID_N - 8 || sc_col < 8 || sc_col >= L0_GRID_N - 8 {
                continue;
            }

            let span_x = (max_c - min_c + 1) as f64 * stride_f;
            let span_z = (max_r - min_r + 1) as f64 * stride_f;
            // Mega-lakes strictly > 200 m and <= 2500 m (fits completely inside 4096 m halo of both L0 tiles)
            if (span_x <= 200.0 && span_z <= 200.0) || span_x > 2500.0 || span_z > 2500.0 {
                continue;
            }
            if (sz0 - min_elev) < 1.2 || comp.len() < 4 {
                continue;
            }

            let min_x = (gx0 + min_c as i64) as f64 * stride_f;
            let max_x = (gx0 + max_c as i64) as f64 * stride_f;
            let min_z = (gz0 + min_r as i64) as f64 * stride_f;
            let max_z = (gz0 + max_r as i64) as f64 * stride_f;
            if max_x + stride_f < keep_x0
                || min_x - stride_f > keep_x1
                || max_z + stride_f < keep_z0
                || min_z - stride_f > keep_z1
            {
                continue;
            }

            // Mark component cells to inspect rim and incoming tributaries
            for &u in &comp {
                in_comp[u] = true;
            }

            // Accumulate basin precipitation + incoming tributaries and collect rim cells.
            let mut q_precip = 0.0f64;
            let mut q_inflows = 0.0f64;
            let mut qs_inflows = 0.0f64;
            let mut rim_cells: Vec<usize> = Vec::new();
            let mut rim_seen: Vec<usize> = Vec::new();

            for &u in &comp {
                let ur = u / L0_GRID_N;
                let uc = u % L0_GRID_N;
                q_precip += rainfall[u] * cell_area;
                for &(dc, dr, _, _) in &D8_OFFSETS {
                    let v = ((ur as isize + dr) as usize) * L0_GRID_N + ((uc as isize + dc) as usize);
                    if !in_comp[v] {
                        if !rim_seen.contains(&v) {
                            rim_seen.push(v);
                            rim_cells.push(v);
                        }
                        if parent[v] == u as i32 {
                            q_inflows += discharge[v];
                            qs_inflows += sediment[v] * 0.22;
                        }
                    }
                }
            }

            for &u in &comp {
                in_comp[u] = false;
            }

            // Verify candidate L0 mega-lake rim against F18 Level-2 (400 m) valleys (zero
            // MacroShapeTile builds!). If a Level-2 valley cuts through the rim below sz0 - 0.5,
            // this coarse 64 m depression is actually drained in real 4 m F18 terrain -> reject!
            let mut verified_spill = sz0;
            let real_min_elev = min_elev;
            if let Some(field) = field_opt {
                let mut rim_pts = Vec::with_capacity(rim_cells.len());
                let mut rim_hs = Vec::with_capacity(rim_cells.len());
                for &v in &rim_cells {
                    let vr = v / L0_GRID_N;
                    let vc = v % L0_GRID_N;
                    rim_pts.push((
                        (gx0 + vc as i64) as f64 * stride_f,
                        (gz0 + vr as i64) as f64 * stride_f,
                    ));
                    rim_hs.push(elev[v]);
                }
                apply_f18_level2_local(field, sea_level, &rim_pts, &mut rim_hs);
                let min_l2_rim = rim_hs.iter().copied().fold(f64::INFINITY, f64::min);
                if min_l2_rim < sz0 - 0.5 {
                    // Drained by a real 400 m F18 Level-2 valley (let L1 exact 4 m handle sub-basins)
                    continue;
                }
                verified_spill = verified_spill.min(min_l2_rim);
                // Also reject extreme-relief alpine bowls (> 25 m deep at 64 m) where fine F18
                // ridge noise varies by +/- 10 m between 64 m samples
                if (verified_spill - real_min_elev) > 25.0 {
                    continue;
                }
            }
            if verified_spill <= sea_level + 1.0 || (verified_spill - real_min_elev) < 1.2 {
                continue;
            }
            if verified_spill <= sea_level + 1.0 || (verified_spill - real_min_elev) < 1.2 {
                continue;
            }

            let q_out = q_inflows + q_precip;
            if q_out > discharge[saddle_u] {
                discharge[saddle_u] = q_out;
            }
            if qs_inflows > sediment[saddle_u] {
                sediment[saddle_u] = qs_inflows;
            }

            let cells: Vec<(i64, i64)> = comp
                .iter()
                .map(|&u| (gx0 + (u % L0_GRID_N) as i64, gz0 + (u / L0_GRID_N) as i64))
                .collect();
            let id = mix64(
                seed ^ (min_gx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
                    ^ (min_gz as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9)
                    ^ 0x4D45_4741_4C4B_0001,
            );
            let spill_x = (gx0 + sc_col as i64) as f64 * stride_f;
            let spill_z_coord = (gz0 + sr as i64) as f64 * stride_f;

            out.push(MacroLakeRecord {
                id,
                spill_z: verified_spill,
                min_elev: real_min_elev,
                spill_x,
                spill_z_coord,
                cells,
                min_x,
                max_x,
                min_z,
                max_z,
                q_out,
                qs_out: qs_inflows,
            });
        }
    }

    out.sort_by_key(|ml| ml.id);
    out
}

/// Single-authority stream-power + aridity initiation threshold for L0 rivers:
/// `Omega = K(H) * (Q / Q_act)^0.50 * (S / 0.01)^0.35 >= Omega_crit(aridity)`.
/// Arid low-hardness inland desert ramps require stronger convergence to initiate a perennial
/// channel (preventing parallel sheet-flow combs), while humid/mountain rivers initiate at `Q >= Q_act`.
#[inline]
pub(crate) fn l0_river_stream_power_ok(
    q: f64,
    l0_q_act: f64,
    slope: f64,
    _rainfall: f64,
    hardness: f64,
    elev: f64,
    sea_level: f64,
) -> bool {
    if q < l0_q_act {
        return false;
    }
    if q >= l0_q_act * 2.2 {
        return true;
    }
    let soft = ((0.35 - hardness) / 0.10).clamp(0.0, 1.0);
    let inland = ((elev - (sea_level + 12.0)) / 36.0).clamp(0.0, 1.0);
    let non_alpine = ((sea_level + 235.0 - elev) / 20.0).clamp(0.0, 1.0);
    let arid = soft * inland * non_alpine;
    if arid <= 0.05 {
        return true;
    }
    let k_h = 0.70 + 0.50 * hardness;
    // Cap slope amplification on unconsolidated sand so steep desert dunes don't falsely initiate
    // unconverged parallel sheet-flow rills.
    let s_norm = (slope / 0.01).clamp(0.15, 2.2);
    let omega = k_h * (q / l0_q_act).powf(0.50) * s_norm.powf(0.35);
    let omega_crit = 0.85 + 0.65 * arid;
    omega >= omega_crit
}

/// Extracts deterministic L1 edge seam portals wherever an active L0 flow edge `u -> p` crosses a
/// `512 m` L1 tile boundary (`8` L0 cells) inside the L0 core (+ 1 L1 tile margin).
fn extract_l1_seam_portals<FE>(
    gx0: i64,
    gz0: i64,
    elev: &[f64],
    water_z: &[f64],
    parent: &[i32],
    discharge: &[f64],
    sediment: &[f64],
    active_river: &[bool],
    shore_level: f64,
    seed: u64,
    sample_elev_fine: &FE,
) -> Vec<L1SeamPortal>
where
    FE: Fn(f64, f64) -> f64,
{
    let mut portals = Vec::new();
    let stride_f = f64::from(L0_STRIDE_M);

    // Scan core + 1 L1 tile (8 L0 cells) margin on every side so boundary L1 tiles see all
    // portals entering their 256 m halo cleanly.
    let lo = L0_HALO_CELLS - 8;
    let hi = L0_HALO_CELLS + L0_CORE_CELLS + 8;

    for r in lo..hi {
        let gz_u = gz0 + r as i64;
        let l1_zu = gz_u.div_euclid(8) as i32;
        for c in lo..hi {
            let u = r * L0_GRID_N + c;
            let p = parent[u];
            if p < 0 || elev[u] <= shore_level || !active_river[u] {
                continue;
            }
            let pu = p as usize;
            let pr = pu / L0_GRID_N;
            let pc = pu % L0_GRID_N;

            let gx_u = gx0 + c as i64;
            let gx_p = gx0 + pc as i64;
            let gz_p = gz0 + pr as i64;
            let l1_xu = gx_u.div_euclid(8) as i32;
            let l1_xp = gx_p.div_euclid(8) as i32;
            let l1_zp = gz_p.div_euclid(8) as i32;

            if l1_xu == l1_xp && l1_zu == l1_zp {
                continue;
            }

            let ux = gx_u as f64 * stride_f;
            let uz = gz_u as f64 * stride_f;
            let px_raw = gx_p as f64 * stride_f;
            let pz_raw = gz_p as f64 * stride_f;

            // Vertical L1 edge crossed (X = 512 * k)
            if l1_xu != l1_xp {
                let edge_l1_x = l1_xu.max(l1_xp);
                let edge_x = f64::from(edge_l1_x * L1_CORE_SIZE_M);
                let frac = ((edge_x - ux) / (px_raw - ux)).clamp(0.0, 1.0);
                let z_cross = uz + frac * (pz_raw - uz);
                let z_center_4m = (z_cross / 4.0).round() as i64 * 4;

                // Snap to the lowest real 4 m F18 cell within ±32 m along the crossed L1 edge.
                let mut best_z = z_center_4m as f64;
                let mut best_e = f64::INFINITY;
                let mut best_h = u32::MAX;
                for off in -8i64..=8i64 {
                    let cz = (z_center_4m + off * 4) as f64;
                    let ce = sample_elev_fine(edge_x, cz);
                    let ch = world_cell_hash_u32(edge_x as i64 / 4, (z_center_4m + off * 4) / 4, seed ^ 0x504F_5254);
                    if ce < best_e - 1e-6 || ((ce - best_e).abs() <= 1e-6 && ch < best_h) {
                        best_e = ce;
                        best_z = cz;
                        best_h = ch;
                    }
                }
                let wy_hint = (water_z[u] * (1.0 - frac) + water_z[pu] * frac).max(best_e);
                portals.push(L1SeamPortal {
                    px: edge_x,
                    pz: best_z,
                    q_in: discharge[u],
                    qs_in: sediment[u],
                    water_y_hint: wy_hint,
                    dst_l1_tx: l1_xp,
                    dst_l1_tz: l1_zp,
                });
            }

            // Horizontal L1 edge crossed (Z = 512 * m)
            if l1_zu != l1_zp {
                let edge_l1_z = l1_zu.max(l1_zp);
                let edge_z = f64::from(edge_l1_z * L1_CORE_SIZE_M);
                let frac = ((edge_z - uz) / (pz_raw - uz)).clamp(0.0, 1.0);
                let x_cross = ux + frac * (px_raw - ux);
                let x_center_4m = (x_cross / 4.0).round() as i64 * 4;

                let mut best_x = x_center_4m as f64;
                let mut best_e = f64::INFINITY;
                let mut best_h = u32::MAX;
                for off in -8i64..=8i64 {
                    let cx = (x_center_4m + off * 4) as f64;
                    let ce = sample_elev_fine(cx, edge_z);
                    let ch = world_cell_hash_u32((x_center_4m + off * 4) / 4, edge_z as i64 / 4, seed ^ 0x504F_5254);
                    if ce < best_e - 1e-6 || ((ce - best_e).abs() <= 1e-6 && ch < best_h) {
                        best_e = ce;
                        best_x = cx;
                        best_h = ch;
                    }
                }
                let wy_hint = (water_z[u] * (1.0 - frac) + water_z[pu] * frac).max(best_e);
                portals.push(L1SeamPortal {
                    px: best_x,
                    pz: edge_z,
                    q_in: discharge[u],
                    qs_in: sediment[u],
                    water_y_hint: wy_hint,
                    dst_l1_tx: l1_xp,
                    dst_l1_tz: l1_zp,
                });
            }
        }
    }

    portals
}

/// Extracts macro coastal river mouths and Tier-1A prograding `DeltaMouthSpec`s on the L0 grid.
fn extract_l0_coastal_mouths<FE>(
    gx0: i64,
    gz0: i64,
    elev: &[f64],
    parent: &[i32],
    discharge: &[f64],
    sediment: &[f64],
    is_depression: &[bool],
    sea_level: f64,
    q_river_threshold: f64,
    seed: u64,
    sample_elev_fine: &FE,
) -> Vec<MouthRecord>
where
    FE: Fn(f64, f64) -> f64,
{
    let n = L0_GRID_N * L0_GRID_N;
    let stride_f = f64::from(L0_STRIDE_M);
    let shore_level = sea_level - 1.0;

    // Only scan cells within core + 16 cells (1024 m) so all mouths whose ~700 m fan reaches the
    // L0 core are detected identically by adjacent L0 tiles (all have >= 48 cells halo!).
    let lo = L0_HALO_CELLS - 16;
    let hi = L0_HALO_CELLS + L0_CORE_CELLS + 16;

    let mut children: Vec<Vec<usize>> = vec![Vec::new(); n];
    for u in 0..n {
        if parent[u] >= 0
            && elev[u] > shore_level - 0.5
            && discharge[u] >= q_river_threshold
            && !is_depression[u]
        {
            children[parent[u] as usize].push(u);
        }
    }

    let mut mouth_nodes: Vec<usize> = Vec::new();
    for r in lo..hi {
        for c in lo..hi {
            let u = r * L0_GRID_N + c;
            if discharge[u] >= q_river_threshold * 2.0
                && elev[u] > shore_level - 0.5
                && !is_depression[u]
                && parent[u] >= 0
                && elev[parent[u] as usize] <= shore_level
            {
                mouth_nodes.push(u);
            }
        }
    }

    mouth_nodes.sort_by_key(|&u| {
        let gx = gx0 + (u % L0_GRID_N) as i64;
        let gz = gz0 + (u / L0_GRID_N) as i64;
        (
            Reverse((discharge[u] * 100.0).round() as i64),
            world_cell_hash_u32(gx, gz, seed ^ 0x4D4F_5554),
        )
    });

    let mut mouths: Vec<MouthRecord> = Vec::new();
    let mut used_pos: Vec<(f64, f64)> = Vec::new();

    for &m in &mouth_nodes {
        let mr = m / L0_GRID_N;
        let mc = m % L0_GRID_N;
        let gx_m = gx0 + mc as i64;
        let gz_m = gz0 + mr as i64;
        let mx_raw = gx_m as f64 * stride_f;
        let mz_raw = gz_m as f64 * stride_f;

        if used_pos
            .iter()
            .any(|&(ux, uz)| (mx_raw - ux).hypot(mz_raw - uz) < 520.0)
        {
            continue;
        }

        // Trace back up to 3 L0 hops along the heaviest tributary to determine approach heading
        let mut curr = m;
        let mut back = vec![m];
        for _ in 0..3 {
            let best_c = children[curr]
                .iter()
                .copied()
                .max_by_key(|&c| {
                    let gxc = gx0 + (c % L0_GRID_N) as i64;
                    let gzc = gz0 + (c / L0_GRID_N) as i64;
                    (
                        (discharge[c] * 100.0).round() as i64,
                        world_cell_hash_u32(gxc, gzc, seed),
                    )
                });
            if let Some(c) = best_c {
                curr = c;
                back.push(c);
            } else {
                break;
            }
        }
        let apex_node = back[1.min(back.len() - 1)];
        let p_sea = parent[m] as usize;
        let p_sea_x = (gx0 + (p_sea % L0_GRID_N) as i64) as f64 * stride_f;
        let p_sea_z = (gz0 + (p_sea / L0_GRID_N) as i64) as f64 * stride_f;
        let apex_x = (gx0 + (apex_node % L0_GRID_N) as i64) as f64 * stride_f;
        let apex_z = (gz0 + (apex_node / L0_GRID_N) as i64) as f64 * stride_f;

        // Refine mouth coordinate along m -> p_sea to the exact 4 m coastline (elev ≈ sea_level)
        let mut mx = mx_raw;
        let mut mz = mz_raw;
        for step in 0..=16 {
            let frac = step as f64 / 16.0;
            let cx = mx_raw + frac * (p_sea_x - mx_raw);
            let cz = mz_raw + frac * (p_sea_z - mz_raw);
            let h = sample_elev_fine(cx, cz);
            if h <= sea_level {
                mx = cx;
                mz = cz;
                break;
            }
            mx = cx;
            mz = cz;
        }

        let raw_dx = p_sea_x - apex_x;
        let raw_dz = p_sea_z - apex_z;
        let dlen = raw_dx.hypot(raw_dz);
        let (raw_dx, raw_dz) = if dlen < 1e-3 {
            (0.0, 1.0)
        } else {
            (raw_dx / dlen, raw_dz / dlen)
        };

        // 15-ray bathymetry-aware seaward scan
        let raw_ang = raw_dz.atan2(raw_dx);
        let probe_dists = [70.0, 150.0, 240.0, 340.0];
        let mut ray_scores = [0.0f64; 15];
        let mut ray_offsets = [0.0f64; 15];
        let max_off = 75.0_f64.to_radians();
        for r_idx in 0..15 {
            let off = -max_off + (2.0 * max_off) * (r_idx as f64 / 14.0);
            ray_offsets[r_idx] = off;
            let ang = raw_ang + off;
            let mut sub_count = 0usize;
            let mut depth_sum = 0.0f64;
            for &pd in &probe_dists {
                let rh = sample_elev_fine(mx + ang.cos() * pd, mz + ang.sin() * pd);
                if rh < sea_level - 0.25 {
                    sub_count += 1;
                    depth_sum += (sea_level - rh).max(0.0);
                }
            }
            let water_frac = sub_count as f64 / probe_dists.len() as f64;
            if water_frac >= 0.5 && sub_count > 0 {
                let avg_d = depth_sum / sub_count as f64;
                let align_w = (off * 0.75).cos().powi(2);
                ray_scores[r_idx] =
                    water_frac * align_w / (1.0 + (avg_d - 14.0).max(0.0) * 0.08);
            }
        }

        let max_score = ray_scores.iter().copied().fold(0.0f64, f64::max);
        if max_score < 0.25 {
            continue;
        }
        let w_sum: f64 = ray_scores.iter().sum();
        let mut sx_dir = 0.0;
        let mut sz_dir = 0.0;
        let mut first_open = None;
        let mut last_open = None;
        for r_idx in 0..15 {
            let ang = raw_ang + ray_offsets[r_idx];
            sx_dir += ray_scores[r_idx] * ang.cos();
            sz_dir += ray_scores[r_idx] * ang.sin();
            if ray_scores[r_idx] > 0.25 * max_score {
                if first_open.is_none() {
                    first_open = Some(ray_offsets[r_idx]);
                }
                last_open = Some(ray_offsets[r_idx]);
            }
        }
        let slen = (sx_dir / w_sum).hypot(sz_dir / w_sum).max(1e-6);
        let dx = (sx_dir / w_sum) / slen;
        let dz = (sz_dir / w_sum) / slen;
        let bay_half_span = match (first_open, last_open) {
            (Some(a), Some(b)) if b > a => 0.5 * (b - a),
            _ => 45.0_f64.to_radians(),
        };

        let probe_h_200 = sample_elev_fine(mx + dx * 200.0, mz + dz * 200.0);
        let shelf_depth_200 = (sea_level - probe_h_200).max(0.5);
        let shelf_slope = shelf_depth_200 / 200.0;
        let delta_index =
            (sediment[m] / discharge[m].powf(0.55).max(1.0)) / (shelf_slope + 0.015);
        let is_delta = delta_index > 18.0
            && shelf_slope < 0.14
            && discharge[m] >= q_river_threshold * 5.5
            && bay_half_span >= 25.0_f64.to_radians();

        let q_norm = ((discharge[m] / (q_river_threshold * 2.5)).max(1.0) + 1.0).log10();
        let qs_norm = (delta_index / 90.0).clamp(0.75, 1.75);
        let lobe_radius = (200.0 + 155.0 * q_norm * qs_norm).clamp(200.0, 420.0);
        let mouth_seed = u64::from(hash_u32(gx_m, gz_m, seed ^ 0x4445_4C54));

        mouths.push(MouthRecord {
            mouth_ix: gx_m,
            mouth_iz: gz_m,
            is_delta,
            delta_index,
            shelf_slope,
            spec: DeltaMouthSpec {
                world_x: mx,
                world_z: mz,
                azimuth_rad: dz.atan2(dx),
                fan_radius_u: lobe_radius * 0.88,
                fan_radius_v: lobe_radius,
                discharge: discharge[m],
                sea_level,
                seed: mouth_seed,
            },
        });
        used_pos.push((mx_raw, mz_raw));
    }

    mouths
}

/// Thread-safe LRU cache of Level-0 [`MacroBasinTile`]s (default capacity `32`).
pub struct MacroTileCache {
    capacity: usize,
    inner: Mutex<MacroLruInner>,
}

struct MacroLruInner {
    tick: u64,
    entries: HashMap<(i32, i32), (u64, Arc<MacroBasinTile>)>,
}

impl MacroTileCache {
    #[must_use]
    pub fn new(capacity: usize) -> Self {
        Self {
            capacity: capacity.max(1),
            inner: Mutex::new(MacroLruInner {
                tick: 0,
                entries: HashMap::new(),
            }),
        }
    }

    /// Returns the cached L0 macro tile `(l0_tx, l0_tz)` or builds and inserts it via `builder`.
    pub fn get_or_build<F>(&self, l0_tx: i32, l0_tz: i32, builder: F) -> Arc<MacroBasinTile>
    where
        F: FnOnce() -> MacroBasinTile,
    {
        {
            let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            let next_t = guard.tick.wrapping_add(1);
            if let Some(entry) = guard.entries.get_mut(&(l0_tx, l0_tz)) {
                entry.0 = next_t;
                let res = Arc::clone(&entry.1);
                guard.tick = next_t;
                return res;
            }
        }

        // Build outside the mutex so parallel worker threads never stall each other.
        let built = Arc::new(builder());

        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        guard.tick = guard.tick.wrapping_add(1);
        let t = guard.tick;
        if let Some(existing) = guard.entries.get_mut(&(l0_tx, l0_tz)) {
            existing.0 = t;
            return Arc::clone(&existing.1);
        }
        if guard.entries.len() >= self.capacity {
            if let Some((&evict_key, _)) = guard.entries.iter().min_by_key(|(_, (ts, _))| *ts) {
                guard.entries.remove(&evict_key);
            }
        }
        guard.entries.insert((l0_tx, l0_tz), (t, Arc::clone(&built)));
        built
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .entries
            .len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}
