// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ethan Poag.
//! Tier-0 continental Voronoi/Delaunay watershed graph (`Keenis Hydro v2.1`).
//!
//! Generates a deterministic jittered hexagonal Voronoi/Delaunay dual mesh per super-tile
//! (`Δ ≈ 44 m`, overlap halo `H = 1056 m`) keyed strictly to integer world coordinates `(ix, iz)`,
//! runs Barnes (2014) Priority-Flood with deterministic `(elev_q, ix, iz)` integer tie-breaking,
//! computes finite-horizon `K = 18`-hop discharge `Q` and sediment flux `Qs`, classifies reaches,
//! extracts river chains / lakes / mouths / waterfalls / braid corridors, and builds a flat
//! per-super-tile [`TileBvh`].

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

use crate::field::{KeenisField, SEA_LEVEL};

use super::bvh::{Aabb2, BvhPrimitive, TileBvh};
use super::karst_springs::detect_cenotes_in_region;
use super::lakes::{detect_glacial_tarns_in_region, detect_oxbows_along_reach};
use super::{
    BraidCorridorSpec, CenoteSpec, DeltaMouthSpec, LakeBasinSpec, LakeKind,
    WaterfallSpec,
};

/// Default L1 fine routing tile side length in world blocks (`512 m`).
pub const SUPER_TILE_SIZE: f64 = 512.0;
/// Default L1 fine routing spacing in world blocks (`Δ₁ = 4 m`).
pub const VORONOI_SPACING: f64 = 4.0;
/// Default L1 fine routing halo in world blocks (`256 m`).
pub const VORONOI_HALO: f64 = 256.0;
/// Default finite-horizon L0 accumulation hops (`K₀ = 64`).
pub const DEFAULT_K_HOPS: usize = 64;
/// Default river discharge threshold (`m^2 * rain`).
pub const DEFAULT_Q_RIVER_THRESHOLD: f64 = 5.5e4;
/// Default LRU fine-tile cache capacity (`96` entries).
pub const DEFAULT_SUPER_TILE_CACHE_CAP: usize = 96;

/// Reach geomorphological classification along the Tier-0 watershed graph.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum ReachKind {
    #[default]
    None = 0,
    AlpineGorge = 1,
    Waterfall = 2,
    Lake = 3,
    Meander = 4,
    Braided = 5,
    CoastalMouth = 6,
}

/// Configuration for Tier-0 Voronoi/Delaunay super-tile graph construction.
#[derive(Clone, Copy, Debug)]
pub struct Tier0Config {
    pub super_tile_size: f64,
    pub spacing: f64,
    pub halo: f64,
    pub k_hops: usize,
    pub sea_level: f64,
    pub q_river_threshold: f64,
    pub cache_capacity: usize,
}

impl Default for Tier0Config {
    fn default() -> Self {
        Self {
            super_tile_size: SUPER_TILE_SIZE,
            spacing: VORONOI_SPACING,
            halo: VORONOI_HALO,
            k_hops: DEFAULT_K_HOPS,
            sea_level: SEA_LEVEL,
            q_river_threshold: DEFAULT_Q_RIVER_THRESHOLD,
            cache_capacity: DEFAULT_SUPER_TILE_CACHE_CAP,
        }
    }
}

/// A smoothed, resampled river polyline extracted from the Tier-0 graph.
#[derive(Clone, Debug)]
pub struct RiverChain {
    pub chain_id: u32,
    pub pts_x: Vec<f64>,
    pub pts_z: Vec<f64>,
    pub water_y: Vec<f64>,
    pub bed_y: Vec<f64>,
    pub discharge: Vec<f64>,
    pub sediment: Vec<f64>,
    pub slope: Vec<f64>,
    pub half_width: Vec<f64>,
    pub depth: Vec<f64>,
    pub valley_width: Vec<f64>,
    pub levee_h: Vec<f64>,
    pub regimes: Vec<ReachKind>,
    pub is_main_stem: bool,
}

/// Deterministic coastal mouth record (either a prograding delta or tidal estuary).
#[derive(Clone, Debug)]
pub struct MouthRecord {
    pub mouth_ix: i64,
    pub mouth_iz: i64,
    pub is_delta: bool,
    pub delta_index: f64,
    pub shelf_slope: f64,
    pub spec: DeltaMouthSpec,
}

/// One connected standing water body (lake mask or hydrated depression) in [`DepressionWaterField`],
/// with a world-invariant `id` and its 4 m perimeter rim cells in world coordinates.
#[derive(Clone, Debug)]
pub struct StandingWaterBody {
    pub id: u64,
    pub water_z: f32,
    pub rim: Vec<(i32, i32)>,
}

/// Compact `4 m` Barnes Priority-Flood water-level field `W_pf(x, z)` covering ALL hydrated
/// depressions (from 1-cell river pools to mega-lakes; `f32::NAN` on non-depression slopes).
#[derive(Clone, Debug, Default)]
pub struct DepressionWaterField {
    pub gx0: i64,
    pub gz0: i64,
    pub width: u16,
    pub height: u16,
    pub stride_m: f32,
    pub min_c: u16,
    pub max_c: u16,
    pub min_r: u16,
    pub max_r: u16,
    pub water_z: Vec<f32>,
    /// Per-cell 1-based index into `bodies` (`0` = no standing water body).
    pub body_idx: Vec<u16>,
    /// Connected standing water bodies overlapping this tile's `DepressionWaterField`.
    pub bodies: Vec<StandingWaterBody>,
}

impl DepressionWaterField {
    /// Returns `true` if any hydrated depression cell overlaps world box `[x0, x1] × [z0, z1]`.
    #[inline]
    #[must_use]
    pub fn has_any_in_box(&self, x0: f64, z0: f64, x1: f64, z1: f64) -> bool {
        let w = usize::from(self.width);
        let h = usize::from(self.height);
        if w < 2 || h < 2 || self.water_z.is_empty() {
            return false;
        }
        let inv = 1.0 / f64::from(self.stride_m);
        let c0_i = (x0 * inv).floor() as i64 - self.gx0;
        let c1_i = (x1 * inv).ceil() as i64 - self.gx0;
        let r0_i = (z0 * inv).floor() as i64 - self.gz0;
        let r1_i = (z1 * inv).ceil() as i64 - self.gz0;
        if c1_i < i64::from(self.min_c)
            || c0_i > i64::from(self.max_c)
            || r1_i < i64::from(self.min_r)
            || r0_i > i64::from(self.max_r)
        {
            return false;
        }
        let c0 = c0_i.clamp(i64::from(self.min_c), i64::from(self.max_c)) as usize;
        let c1 = c1_i.clamp(i64::from(self.min_c), i64::from(self.max_c)) as usize;
        let r0 = r0_i.clamp(i64::from(self.min_r), i64::from(self.max_r)) as usize;
        let r1 = r1_i.clamp(i64::from(self.min_r), i64::from(self.max_r)) as usize;
        for r in r0..=r1 {
            let row = r * w;
            for c in c0..=c1 {
                if self.water_z[row + c].is_finite() {
                    return true;
                }
            }
        }
        false
    }

    /// O(1) query at world coordinate `(wx, wz)`.
    /// By Barnes' Priority-Flood rim-barrier theorem, every non-flooded corner of a `2×2` quad
    /// touching a hydrated depression has `Z_0 >= W_pf`, so checking `base_h < W_pf - 0.05`
    /// yields exact 1 m terrain-following flat shorelines across ALL depressions and lake bays.
    #[inline]
    #[must_use]
    pub fn sample_flat_water(&self, wx: f64, wz: f64, base_h: f32) -> Option<f32> {
        let w = usize::from(self.width);
        let h = usize::from(self.height);
        if w < 2 || h < 2 || self.water_z.is_empty() {
            return None;
        }
        let inv = 1.0 / f64::from(self.stride_m);
        let fx = wx * inv - (self.gx0 as f64);
        let fz = wz * inv - (self.gz0 as f64);
        if fx < 0.0 || fz < 0.0 || fx > (w - 1) as f64 || fz > (h - 1) as f64 {
            return None;
        }
        let c0 = (fx.floor() as usize).min(w - 2);
        let r0 = (fz.floor() as usize).min(h - 2);
        let corners = [
            self.water_z[r0 * w + c0],
            self.water_z[r0 * w + c0 + 1],
            self.water_z[(r0 + 1) * w + c0],
            self.water_z[(r0 + 1) * w + c0 + 1],
        ];
        let mut best = f32::NEG_INFINITY;
        for wz_c in corners {
            if wz_c.is_finite() && base_h < wz_c - 0.05 {
                best = best.max(wz_c);
            }
        }
        if best.is_finite() {
            Some(best)
        } else {
            None
        }
    }

    /// O(1) lookup of the standing water body index at world coordinate `(wx, wz)`, matching the
    /// `2×2` quad corner whose `water_z` is closest to `target_wz`.
    #[inline]
    fn body_index_at(&self, wx: f64, wz: f64, target_wz: f32) -> Option<usize> {
        let w = usize::from(self.width);
        let h = usize::from(self.height);
        if w < 2 || h < 2 || self.body_idx.is_empty() {
            return None;
        }
        let inv = 1.0 / f64::from(self.stride_m);
        let fx = wx * inv - (self.gx0 as f64);
        let fz = wz * inv - (self.gz0 as f64);
        if fx < 0.0 || fz < 0.0 || fx > (w - 1) as f64 || fz > (h - 1) as f64 {
            return None;
        }
        let c0 = (fx.floor() as usize).min(w - 2);
        let r0 = (fz.floor() as usize).min(h - 2);
        let idxs = [
            self.body_idx[r0 * w + c0],
            self.body_idx[r0 * w + c0 + 1],
            self.body_idx[(r0 + 1) * w + c0],
            self.body_idx[(r0 + 1) * w + c0 + 1],
        ];
        let mut best: Option<(usize, f32, f32, u64)> = None;
        for bi in idxs {
            if bi == 0 {
                continue;
            }
            let idx = usize::from(bi - 1);
            let body = &self.bodies[idx];
            let diff = (body.water_z - target_wz).abs();
            let better = match best {
                None => true,
                Some((_, b_diff, b_wz, b_id)) => {
                    diff < b_diff - 1e-3
                        || ((diff - b_diff).abs() <= 1e-3
                            && (body.water_z > b_wz + 1e-3
                                || ((body.water_z - b_wz).abs() <= 1e-3 && body.id < b_id)))
                }
            };
            if better {
                best = Some((idx, diff, body.water_z, body.id));
            }
        }
        best.map(|(idx, _, _, _)| idx)
    }

    /// O(1) world-invariant standing water body ID at `(wx, wz)`.
    #[inline]
    #[must_use]
    pub fn body_id_at(&self, wx: f64, wz: f64, target_wz: f32) -> Option<u64> {
        self.body_index_at(wx, wz, target_wz)
            .map(|idx| self.bodies[idx].id)
    }

    /// O(1) world-invariant standing water body `(id, rim_world_coords)` at `(wx, wz)`.
    #[inline]
    #[must_use]
    pub fn body_rim_at(&self, wx: f64, wz: f64, target_wz: f32) -> Option<(u64, &[(i32, i32)])> {
        self.body_index_at(wx, wz, target_wz).map(|idx| {
            let b = &self.bodies[idx];
            (b.id, b.rim.as_slice())
        })
    }
}

/// Complete Tier-0 watershed graph and prebuilt Tile-BVH for one super-tile.
#[derive(Debug)]
pub struct SuperTileGraph {
    pub tile_x: i32,
    pub tile_z: i32,
    pub x_min: f64,
    pub x_max: f64,
    pub z_min: f64,
    pub z_max: f64,
    pub seed: u64,
    pub config: Tier0Config,
    /// Node integer world lattice X coordinate.
    pub ix: Vec<i64>,
    /// Node integer world lattice Z coordinate.
    pub iz: Vec<i64>,
    /// Node world X position.
    pub px: Vec<f64>,
    /// Node world Z position.
    pub pz: Vec<f64>,
    /// Sampled F18 macro elevation.
    pub elev: Vec<f64>,
    /// Priority-Flood water surface elevation.
    pub water_z: Vec<f64>,
    /// Priority-Flood spill elevation.
    pub spill_z: Vec<f64>,
    /// Downstream receiver node index (`-1` if sink/boundary/sea).
    pub parent: Vec<i32>,
    /// Voronoi dual cell area (`m^2`).
    pub cell_area: Vec<f64>,
    /// Finite-horizon K-hop discharge `Q`.
    pub discharge: Vec<f64>,
    /// Finite-horizon K-hop sediment flux `Qs`.
    pub sediment: Vec<f64>,
    /// Local downstream slope.
    pub slope: Vec<f64>,
    /// Classified reach regime per node.
    pub regime: Vec<ReachKind>,
    /// CSR offsets for Delaunay neighbors (`neighbors[offsets[u]..offsets[u+1]]`).
    pub nbr_offsets: Vec<u32>,
    /// CSR flat neighbor indices, sorted by `(ix, iz)`.
    pub nbr_indices: Vec<u32>,
    /// Extracted river chains.
    pub chains: Vec<RiverChain>,
    /// Extracted Priority-Flood lake basins.
    pub lakes: Vec<LakeBasinSpec>,
    /// Extracted coastal mouths.
    pub mouths: Vec<MouthRecord>,
    /// Extracted escarpment waterfalls.
    pub waterfalls: Vec<WaterfallSpec>,
    /// Extracted piedmont braided corridors.
    pub braids: Vec<BraidCorridorSpec>,
    /// Extracted karst cenote sinkholes.
    pub cenotes: Vec<CenoteSpec>,
    /// Unified Barnes Priority-Flood water-level field `W_pf` for ALL hydrated depressions.
    pub dep_water: DepressionWaterField,
    /// Flat Tile-BVH indexing all active features overlapping this super-tile.
    pub bvh: TileBvh,
}

impl SuperTileGraph {
    /// Returns the Delaunay neighbors of node `u`.
    #[inline]
    pub fn neighbors(&self, u: usize) -> &[u32] {
        let a = self.nbr_offsets[u] as usize;
        let b = self.nbr_offsets[u + 1] as usize;
        &self.nbr_indices[a..b]
    }

    /// Finds a node by its exact integer lattice coordinates `(ix, iz)`.
    #[must_use]
    pub fn find_node(&self, target_ix: i64, target_iz: i64) -> Option<usize> {
        self.ix
            .iter()
            .zip(self.iz.iter())
            .position(|(&x, &z)| x == target_ix && z == target_iz)
    }
}

/// Pure world-coordinate 32-bit hash matching `prototype.py::_hash_u32`.
#[inline]
#[must_use]
pub fn hash_u32(ix: i64, iz: i64, seed: u64) -> u32 {
    let mut h = (ix.wrapping_mul(374_761_393))
        .wrapping_add(iz.wrapping_mul(668_265_263))
        .wrapping_add((seed as i64).wrapping_mul(1_442_695_041)) as u32;
    h = (h ^ (h >> 13)).wrapping_mul(1_274_126_177);
    h ^ (h >> 16)
}

/// Pure world-coordinate deterministic uniform `[0, 1)` hash.
#[inline]
#[must_use]
pub fn world_rand(ix: i64, iz: i64, salt: u64, seed: u64) -> f64 {
    let mut h = (ix.wrapping_mul(374_761_393))
        .wrapping_add(iz.wrapping_mul(668_265_263))
        .wrapping_add((salt as i64).wrapping_mul(2_246_822_519_u32 as i64))
        .wrapping_add((seed as i64).wrapping_mul(1_442_695_041)) as u32;
    h = (h ^ (h >> 13)).wrapping_mul(1_274_126_177);
    let v = (h ^ (h >> 16)) & 0x00FF_FFFF;
    f64::from(v) / 16_777_216.0
}

/// Quantize a world coordinate to a 1/65536-block integer (`i128`) for exact geometric predicates.
#[inline]
fn quantize_coord(v: f64) -> i128 {
    (v * 65536.0).round() as i128
}

/// Exact 2D orientation predicate using quantized `i128` arithmetic (zero floating-point drift
/// across x86/ARM). Returns:
/// - `> 0` if `(a, b, c)` is counter-clockwise (CCW),
/// - `< 0` if clockwise (CW),
/// - `0` if collinear.
#[inline]
#[must_use]
pub fn orient2d(ax: f64, az: f64, bx: f64, bz: f64, cx: f64, cz: f64) -> i128 {
    let qax = quantize_coord(ax);
    let qaz = quantize_coord(az);
    let qbx = quantize_coord(bx);
    let qbz = quantize_coord(bz);
    let qcx = quantize_coord(cx);
    let qcz = quantize_coord(cz);
    (qbx - qax) * (qcz - qaz) - (qbz - qaz) * (qcx - qax)
}

/// Exact `incircle` predicate for a CCW triangle `(a, b, c)` and query point `d`.
/// Returns `> 0` if `d` lies strictly inside the circumcircle of `(a, b, c)`.
///
/// Uses local coordinates relative to `d` and 1/1024-block quantization so `i128` never overflows
/// even at `±30M` world coordinates (since local deltas in a super-tile are `< 4000 m`,
/// `4000 * 1024 ≈ 4e6`, so `d^4 ≈ 2.5e26 << i128::MAX ≈ 1.7e38`).
#[inline]
#[must_use]
pub fn incircle_ccw(
    ax: f64,
    az: f64,
    bx: f64,
    bz: f64,
    cx: f64,
    cz: f64,
    dx: f64,
    dz: f64,
) -> i128 {
    const SCALE: f64 = 1024.0;
    let adx = ((ax - dx) * SCALE).round() as i128;
    let adz = ((az - dz) * SCALE).round() as i128;
    let bdx = ((bx - dx) * SCALE).round() as i128;
    let bdz = ((bz - dz) * SCALE).round() as i128;
    let cdx = ((cx - dx) * SCALE).round() as i128;
    let cdz = ((cz - dz) * SCALE).round() as i128;

    let alift = adx * adx + adz * adz;
    let blift = bdx * bdx + bdz * bdz;
    let clift = cdx * cdx + cdz * cdz;

    let bcdet = bdx * cdz - bdz * cdx;
    let cadet = cdx * adz - cdz * adx;
    let abdet = adx * bdz - adz * bdx;

    alift * bcdet + blift * cadet + clift * abdet
}

/// Builds the exact Delaunay triangulation of a jittered `(nx, nz)` lattice via initial grid
/// triangulation followed by canonical Lawson edge-flipping using exact [`orient2d`] and
/// [`incircle_ccw`] predicates.
fn build_delaunay_grid(
    px: &[f64],
    pz: &[f64],
    nx: usize,
    nz: usize,
) -> Vec<[usize; 3]> {
    if nx < 2 || nz < 2 {
        return Vec::new();
    }
    let n_tris = 2 * (nx - 1) * (nz - 1);
    let mut tris: Vec<[usize; 3]> = Vec::with_capacity(n_tris);
    // adj[t][e] = neighbor triangle across edge (v[e], v[(e+1)%3]), or usize::MAX on hull.
    let mut adj: Vec<[usize; 3]> = vec![[usize::MAX; 3]; n_tris];

    // Create two CCW triangles per quad:
    // v00 = (ix, iz), v10 = (ix+1, iz), v11 = (ix+1, iz+1), v01 = (ix, iz+1)
    // T0 = (v00, v10, v11), T1 = (v00, v11, v01)
    let quad_t0 = |qx: usize, qz: usize| -> usize { 2 * (qz * (nx - 1) + qx) };
    for qz in 0..(nz - 1) {
        for qx in 0..(nx - 1) {
            let v00 = qz * nx + qx;
            let v10 = qz * nx + (qx + 1);
            let v11 = (qz + 1) * nx + (qx + 1);
            let v01 = (qz + 1) * nx + qx;

            let mut t0 = [v00, v10, v11];
            if orient2d(px[t0[0]], pz[t0[0]], px[t0[1]], pz[t0[1]], px[t0[2]], pz[t0[2]]) < 0 {
                t0.swap(1, 2);
            }
            let mut t1 = [v00, v11, v01];
            if orient2d(px[t1[0]], pz[t1[0]], px[t1[1]], pz[t1[1]], px[t1[2]], pz[t1[2]]) < 0 {
                t1.swap(1, 2);
            }
            tris.push(t0);
            tris.push(t1);
        }
    }

    // Build edge-to-triangle adjacency map for initial mesh.
    let mut edge_map: HashMap<(usize, usize), (usize, usize)> = HashMap::with_capacity(n_tris * 2);
    for (ti, tri) in tris.iter().enumerate() {
        for e in 0..3 {
            let a = tri[e];
            let b = tri[(e + 1) % 3];
            let key = if a < b { (a, b) } else { (b, a) };
            if let Some(&(other_t, other_e)) = edge_map.get(&key) {
                adj[ti][e] = other_t;
                adj[other_t][other_e] = ti;
            } else {
                edge_map.insert(key, (ti, e));
            }
        }
    }
    let _ = quad_t0; // keep helper concept clear

    // Lawson edge-flip queue: flip any interior edge whose opposite vertex lies strictly inside
    // the circumcircle, while maintaining strictly CCW orientation.
    let mut queue: VecDeque<usize> = (0..n_tris).collect();
    let mut in_queue = vec![true; n_tris];
    let max_flips = n_tris * 16;
    let mut flips = 0usize;

    while let Some(t) = queue.pop_front() {
        in_queue[t] = false;
        if flips >= max_flips {
            break;
        }
        let mut flipped = false;
        for e in 0..3 {
            let nb = adj[t][e];
            if nb == usize::MAX || nb == t {
                continue;
            }
            // Shared edge in t is (va, vb) = (tris[t][e], tris[t][(e+1)%3]); opposite vertex is vc.
            let va = tris[t][e];
            let vb = tris[t][(e + 1) % 3];
            let vc = tris[t][(e + 2) % 3];

            // Find matching edge in nb: (vb, va)
            let Some(nb_e) = (0..3).find(|&k| tris[nb][k] == vb && tris[nb][(k + 1) % 3] == va)
            else {
                continue;
            };
            let vd = tris[nb][(nb_e + 2) % 3];

            // Check strict convexity of quad (vc, va, vd, vb) before flipping
            if orient2d(px[vc], pz[vc], px[va], pz[va], px[vd], pz[vd]) <= 0
                || orient2d(px[vc], pz[vc], px[vd], pz[vd], px[vb], pz[vb]) <= 0
            {
                continue;
            }

            // Delaunay empty-circumcircle test
            let ic = incircle_ccw(
                px[va], pz[va], px[vb], pz[vb], px[vc], pz[vc], px[vd], pz[vd],
            );
            if ic > 0 {
                // Capture external neighbors of the two triangles
                let t_e1 = adj[t][(e + 1) % 3]; // across (vb, vc)
                let t_e2 = adj[t][(e + 2) % 3]; // across (vc, va)
                let nb_e1 = adj[nb][(nb_e + 1) % 3]; // across (va, vd)
                let nb_e2 = adj[nb][(nb_e + 2) % 3]; // across (vd, vb)

                // Replace (va, vb, vc) & (vb, va, vd) with:
                // t  = (vc, va, vd): edges (vc,va)=t_e2, (va,vd)=nb_e1, (vd,vc)=nb
                // nb = (vc, vd, vb): edges (vc,vd)=t, (vd,vb)=nb_e2, (vb,vc)=t_e1
                tris[t] = [vc, va, vd];
                adj[t] = [t_e2, nb_e1, nb];

                tris[nb] = [vc, vd, vb];
                adj[nb] = [t, nb_e2, t_e1];

                // Update back-pointers for the moved external neighbors
                if nb_e1 != usize::MAX {
                    for slot in &mut adj[nb_e1] {
                        if *slot == nb {
                            *slot = t;
                        }
                    }
                }
                if t_e1 != usize::MAX {
                    for slot in &mut adj[t_e1] {
                        if *slot == t {
                            *slot = nb;
                        }
                    }
                }

                flips += 1;
                flipped = true;
                for &cand in &[t, nb, t_e1, t_e2, nb_e1, nb_e2] {
                    if cand != usize::MAX && !in_queue[cand] {
                        in_queue[cand] = true;
                        queue.push_back(cand);
                    }
                }
                break;
            }
        }
        let _ = flipped;
    }

    tris
}

/// Samples macro elevation, rainfall proxy, and rock hardness from F18 [`KeenisField`].
#[inline]
pub fn sample_f18_macro(field: &KeenisField, wx: f64, wz: f64) -> (f64, f64, f64) {
    let col = field.sample_column(wx, wz);
    let elev = f64::from(col.height);
    // Rainfall proxy: wetter on mountains & humid climates, baseline ~1.0
    let elev_bonus = ((elev - SEA_LEVEL) / 180.0).clamp(0.0, 1.5);
    let rainfall = (0.75 + 0.55 * elev_bonus + 0.25 * f64::from(col.ridges.abs())).clamp(0.4, 2.4);
    // Hardness proxy: harder rock on ridges/mountains, softer on alluvial plains
    let hardness = (0.25 + 0.65 * f64::from(col.mountain).clamp(0.0, 1.0)).clamp(0.15, 0.95);
    (elev, rainfall, hardness)
}

/// Builds a Tier-0 Voronoi/Delaunay watershed graph for the given world bounding box using a
/// custom macro sampler `sample_fn(wx, wz) -> (elev, rainfall, hardness)`.
pub fn build_super_tile_graph_with_sampler<F>(
    tile_x: i32,
    tile_z: i32,
    seed: u64,
    config: Tier0Config,
    sample_fn: F,
) -> SuperTileGraph
where
    F: Fn(f64, f64) -> (f64, f64, f64),
{
    let x_min = f64::from(tile_x) * config.super_tile_size;
    let x_max = x_min + config.super_tile_size;
    let z_min = f64::from(tile_z) * config.super_tile_size;
    let z_max = z_min + config.super_tile_size;

    let gx0 = ((x_min - config.halo) / config.spacing).floor() as i64;
    let gx1 = ((x_max + config.halo) / config.spacing).ceil() as i64;
    let gz0 = ((z_min - config.halo) / config.spacing).floor() as i64;
    let gz1 = ((z_max + config.halo) / config.spacing).ceil() as i64;

    let nx = (gx1 - gx0 + 1) as usize;
    let nz = (gz1 - gz0 + 1) as usize;
    let n_nodes = nx * nz;

    let mut ix = Vec::with_capacity(n_nodes);
    let mut iz = Vec::with_capacity(n_nodes);
    let mut px = Vec::with_capacity(n_nodes);
    let mut pz = Vec::with_capacity(n_nodes);
    let mut is_boundary = Vec::with_capacity(n_nodes);
    let mut elev = Vec::with_capacity(n_nodes);
    let mut rainfall = Vec::with_capacity(n_nodes);
    let mut hardness = Vec::with_capacity(n_nodes);

    for gz in gz0..=gz1 {
        let stagger = if (gz & 1) != 0 { 0.35 } else { 0.0 };
        for gx in gx0..=gx1 {
            let jx = 0.18 + 0.64 * (f64::from(hash_u32(gx, gz, seed.wrapping_add(101))) / f64::from(u32::MAX));
            let jz = 0.18 + 0.64 * (f64::from(hash_u32(gx, gz, seed.wrapping_add(202))) / f64::from(u32::MAX));
            let wx = (gx as f64 + jx + stagger) * config.spacing;
            let wz = (gz as f64 + jz) * config.spacing;
            let (e, r, h) = sample_fn(wx, wz);

            ix.push(gx);
            iz.push(gz);
            px.push(wx);
            pz.push(wz);
            is_boundary.push(gx == gx0 || gx == gx1 || gz == gz0 || gz == gz1);
            elev.push(e);
            rainfall.push(r);
            hardness.push(h);
        }
    }

    // 1. Exact Delaunay triangulation + Voronoi dual cell areas + CSR adjacency
    let simplices = build_delaunay_grid(&px, &pz, nx, nz);
    let mut nbr_lists: Vec<Vec<u32>> = vec![Vec::with_capacity(8); n_nodes];
    let mut cell_area = vec![0.0f64; n_nodes];

    for &[a, b, c] in &simplices {
        nbr_lists[a].push(b as u32);
        nbr_lists[a].push(c as u32);
        nbr_lists[b].push(a as u32);
        nbr_lists[b].push(c as u32);
        nbr_lists[c].push(a as u32);
        nbr_lists[c].push(b as u32);

        let area = 0.5
            * ((px[b] - px[a]) * (pz[c] - pz[a]) - (px[c] - px[a]) * (pz[b] - pz[a])).abs();
        let third = area / 3.0;
        cell_area[a] += third;
        cell_area[b] += third;
        cell_area[c] += third;
    }

    let mut nbr_offsets = Vec::with_capacity(n_nodes + 1);
    let mut nbr_indices = Vec::with_capacity(n_nodes * 6);
    nbr_offsets.push(0u32);
    for list in &mut nbr_lists {
        list.sort_unstable_by_key(|&nb| (ix[nb as usize], iz[nb as usize]));
        list.dedup();
        nbr_indices.extend_from_slice(list);
        nbr_offsets.push(nbr_indices.len() as u32);
    }

    // 2. Barnes (2014) Priority-Flood with deterministic (elev_q, ix, iz) tie-breaking
    // Use SHORE_LEVEL = sea_level - 1.0 (62.0) as the ocean termination threshold so rivers
    // never die on the flat 62..63 beach shelf!
    let shore_level = config.sea_level - 1.0;
    let mut water_z = vec![f64::INFINITY; n_nodes];
    let mut spill_z = vec![f64::NEG_INFINITY; n_nodes];
    let mut parent = vec![-1i32; n_nodes];
    let mut visited = vec![false; n_nodes];
    let mut heap: BinaryHeap<Reverse<(i64, i64, i64, usize)>> = BinaryHeap::with_capacity(n_nodes);

    for i in 0..n_nodes {
        if is_boundary[i] || elev[i] <= shore_level {
            let wz = elev[i].max(config.sea_level);
            water_z[i] = wz;
            spill_z[i] = wz;
            visited[i] = true;
            let eq = (wz * 1_000_000.0).round() as i64;
            heap.push(Reverse((eq, ix[i], iz[i], i)));
        }
    }

    let eps_slope = 1e-4;
    while let Some(Reverse((_, _, _, u))) = heap.pop() {
        let wz_u = water_z[u];
        let a = nbr_offsets[u] as usize;
        let b = nbr_offsets[u + 1] as usize;
        for &v_u32 in &nbr_indices[a..b] {
            let v = v_u32 as usize;
            if visited[v] {
                continue;
            }
            visited[v] = true;
            let dist_uv = (px[v] - px[u]).hypot(pz[v] - pz[u]);
            if elev[v] < wz_u {
                water_z[v] = wz_u + eps_slope * dist_uv;
                spill_z[v] = spill_z[u];
                parent[v] = u as i32;
            } else {
                water_z[v] = elev[v];
                spill_z[v] = elev[v];
                parent[v] = u as i32;
            }
            let eq = (water_z[v] * 1_000_000.0).round() as i64;
            heap.push(Reverse((eq, ix[v], iz[v], v)));
        }
    }

    // 3. Steepest-descent refinement for non-lake land nodes
    for i in 0..n_nodes {
        if elev[i] <= shore_level || is_boundary[i] {
            continue;
        }
        if spill_z[i] - elev[i] > 0.5 {
            continue;
        }
        let mut best_p = parent[i];
        let mut best_slope = -1.0f64;
        let a = nbr_offsets[i] as usize;
        let b = nbr_offsets[i + 1] as usize;
        for &nb_u32 in &nbr_indices[a..b] {
            let nb = nb_u32 as usize;
            if water_z[nb] < water_z[i] - 1e-6 {
                let d = (px[nb] - px[i]).hypot(pz[nb] - pz[i]).max(1.0);
                let s = (water_z[i] - water_z[nb]) / d;
                if s > best_slope + 1e-9 {
                    best_slope = s;
                    best_p = nb as i32;
                }
            }
        }
        if best_p != -1 {
            parent[i] = best_p;
        }
    }

    // 4. Natural Priority-Flood Lake Basins
    let mut is_lake_node = vec![false; n_nodes];
    for i in 0..n_nodes {
        if elev[i] > config.sea_level + 1.0 && (spill_z[i] - elev[i]) > 0.85 && !is_boundary[i] {
            is_lake_node[i] = true;
        }
    }
    let mut lake_id_of = vec![-1i32; n_nodes];
    let mut lakes: Vec<LakeBasinSpec> = Vec::new();
    let mut cur_lake_id = 0i32;

    for i in 0..n_nodes {
        if !is_lake_node[i] || lake_id_of[i] != -1 {
            continue;
        }
        let mut comp = Vec::new();
        let mut stack = vec![i];
        lake_id_of[i] = cur_lake_id;
        let sz0 = spill_z[i];
        while let Some(u) = stack.pop() {
            comp.push(u);
            let a = nbr_offsets[u] as usize;
            let b = nbr_offsets[u + 1] as usize;
            for &nb_u32 in &nbr_indices[a..b] {
                let nb = nb_u32 as usize;
                if is_lake_node[nb] && lake_id_of[nb] == -1 && (spill_z[nb] - sz0).abs() < 1.2 {
                    lake_id_of[nb] = cur_lake_id;
                    stack.push(nb);
                }
            }
        }
        if comp.len() >= 2 {
            let n_c = comp.len() as f64;
            let cx: f64 = comp.iter().map(|&u| px[u]).sum::<f64>() / n_c;
            let cz: f64 = comp.iter().map(|&u| pz[u]).sum::<f64>() / n_c;
            let mut max_rx = config.spacing;
            let mut max_rz = config.spacing;
            let mut spills: Vec<f64> = comp.iter().map(|&u| spill_z[u]).collect();
            let mut min_elev = f64::INFINITY;
            for &u in &comp {
                max_rx = max_rx.max((px[u] - cx).abs() + config.spacing * 0.75);
                max_rz = max_rz.max((pz[u] - cz).abs() + config.spacing * 0.75);
                min_elev = min_elev.min(elev[u]);
            }
            spills.sort_by(|a, b| a.total_cmp(b));
            let mut med_spill = spills[spills.len() / 2];
            let kind = if med_spill > config.sea_level + 80.0 {
                LakeKind::GlacialTarn
            } else {
                LakeKind::SpillTree
            };
            // Cap GlacialTarn radius <= 55m so tarns sit naturally in alpine bowls instead of
            // shearing half a mountain face; cap SpillTree <= 140m to avoid spanning into steep cliffs.
            if kind == LakeKind::GlacialTarn {
                max_rx = max_rx.min(55.0);
                max_rz = max_rz.min(55.0);
            } else {
                max_rx = max_rx.min(140.0);
                max_rz = max_rz.min(140.0);
            }
            // Sample 24 perimeter rim points to guarantee spill_y <= min_rim - 0.35 (0 perched lakes)
            // and require gentle surrounding relief so lakes never carve sheer 60m mountain cliffs.
            let mut min_rim = f64::INFINITY;
            let mut max_rim = f64::NEG_INFINITY;
            for k in 0..24 {
                let theta = (k as f64 / 24.0) * std::f64::consts::TAU;
                let rx = cx + theta.cos() * max_rx * 1.12;
                let rz = cz + theta.sin() * max_rz * 1.12;
                let (re, _, _) = sample_fn(rx, rz);
                min_rim = min_rim.min(re);
                max_rim = max_rim.max(re);
            }
            med_spill = med_spill.min(min_rim - 0.35);
            let relief_too_steep = if kind == LakeKind::GlacialTarn {
                (max_rim - min_rim) > 22.0
            } else {
                (max_rim - med_spill) > 36.0
            };
            if relief_too_steep || med_spill <= min_elev + 0.5 || med_spill <= config.sea_level + 0.5 {
                for &u in &comp {
                    lake_id_of[u] = -1;
                    is_lake_node[u] = false;
                }
                continue;
            }
            let max_depth = (med_spill - min_elev).clamp(1.5, 16.0) as f32;
            let lake_seed = u64::from(hash_u32(ix[comp[0]], iz[comp[0]], seed ^ 0x4C41_4B45));
            let overlaps_existing = lakes.iter().any(|ex| {
                let dx = ex.cx - cx;
                let dz = ex.cz - cz;
                let lim = 1.45 * (ex.radius_x.max(ex.radius_z) + max_rx.max(max_rz)) + 16.0;
                dx * dx + dz * dz < lim * lim
            });
            if overlaps_existing {
                for &u in &comp {
                    lake_id_of[u] = -1;
                    is_lake_node[u] = false;
                }
                continue;
            }
            lakes.push(LakeBasinSpec {
                id: lake_seed,
                cx,
                cz,
                radius_x: max_rx,
                radius_z: max_rz,
                spill_y: med_spill as f32,
                max_depth,
                kind,
                seed: lake_seed,
            });
            cur_lake_id += 1;
        } else {
            for &u in &comp {
                lake_id_of[u] = -1;
                is_lake_node[u] = false;
            }
        }
    }

    // 5. Finite-Horizon K-hop Discharge (Q) & Sediment Flux (Qs)
    let mut slope = vec![0.0f64; n_nodes];
    let mut dist_p = vec![1.0f64; n_nodes];
    let mut valid_p = vec![false; n_nodes];
    for u in 0..n_nodes {
        let p = parent[u];
        if p >= 0 && elev[u] > shore_level {
            let pu = p as usize;
            let d = (px[u] - px[pu]).hypot(pz[u] - pz[pu]).max(1.0);
            let dz = (water_z[u] - water_z[pu]).max(0.0);
            dist_p[u] = d;
            slope[u] = dz / d;
            valid_p[u] = true;
        }
    }

    let q_local: Vec<f64> = (0..n_nodes).map(|u| rainfall[u] * cell_area[u]).collect();
    let mut discharge = q_local.clone();
    let mut cur_q = q_local;
    let mut nxt_q = vec![0.0f64; n_nodes];
    for _ in 0..config.k_hops {
        nxt_q.fill(0.0);
        for u in 0..n_nodes {
            if valid_p[u] && cur_q[u] > 0.0 {
                nxt_q[parent[u] as usize] += cur_q[u];
            }
        }
        for u in 0..n_nodes {
            discharge[u] += nxt_q[u];
        }
        std::mem::swap(&mut cur_q, &mut nxt_q);
    }

    let mut sediment = vec![0.0f64; n_nodes];
    let mut retain_arr = vec![0.995f64; n_nodes];
    let mut cur_qs = vec![0.0f64; n_nodes];
    for u in 0..n_nodes {
        let ret = if is_lake_node[u] {
            0.22
        } else if slope[u] < 0.01 {
            0.96
        } else {
            0.995
        };
        retain_arr[u] = ret;
        if valid_p[u] {
            let sp = discharge[u].max(1.0).sqrt() * slope[u];
            let erod = (1.15 - hardness[u]).max(0.15);
            let dq_local = 0.095 * erod * sp * dist_p[u];
            cur_qs[u] = dq_local * ret;
        }
    }
    let mut nxt_qs = vec![0.0f64; n_nodes];
    for _ in 0..config.k_hops {
        nxt_qs.fill(0.0);
        for u in 0..n_nodes {
            if valid_p[u] && cur_qs[u] > 0.0 {
                nxt_qs[parent[u] as usize] += cur_qs[u];
            }
        }
        for u in 0..n_nodes {
            sediment[u] += nxt_qs[u];
            cur_qs[u] = nxt_qs[u] * retain_arr[u];
        }
    }

    // 6. Reach Classification
    let mut regime = vec![ReachKind::None; n_nodes];
    for u in 0..n_nodes {
        if is_lake_node[u] {
            regime[u] = ReachKind::Lake;
            continue;
        }
        if elev[u] <= shore_level || discharge[u] < config.q_river_threshold {
            continue;
        }
        let p = parent[u];
        if p < 0 {
            continue;
        }
        let pu = p as usize;
        let s_u = slope[u];
        let dz_local = (water_z[u] - water_z[pu]).max(0.0);
        let dist_to_sea_z = water_z[u] - config.sea_level;
        let sed_ratio = sediment[u] / discharge[u].powf(0.78).max(1.0);

        if elev[pu] <= shore_level || dist_to_sea_z < 3.2 {
            regime[u] = ReachKind::CoastalMouth;
        } else if s_u >= 0.24
            && dz_local >= 12.0
            && elev[u] > config.sea_level + 32.0
            && discharge[u] >= config.q_river_threshold * 1.2
        {
            regime[u] = ReachKind::Waterfall;
        } else if s_u > 0.045 || (hardness[u] > 0.55 && s_u > 0.028) {
            regime[u] = ReachKind::AlpineGorge;
        } else if s_u > 0.012 && s_u <= 0.045 && (sed_ratio > 0.12 || hardness[u] < 0.45) {
            regime[u] = ReachKind::Braided;
        } else {
            regime[u] = ReachKind::Meander;
        }
    }

    // 7. Extract River Chains, Coastal Mouths, Waterfalls, and Braid Corridors
    let (mut chains, mouths, mut waterfalls, braids) = extract_features(
        &px,
        &pz,
        &ix,
        &iz,
        &elev,
        &water_z,
        &parent,
        &discharge,
        &sediment,
        &slope,
        &regime,
        &is_lake_node,
        config,
        seed,
        &sample_fn,
    );

    // 7b. Non-River Specialist Suite: Glacial Tarns, Oxbow Lakes, and Karst Cenotes.
    // Sampled with a 64m border margin on world-aligned cells so adjacent super-tiles agree 100%.
    let pad_spec = 64.0;
    let sea_f32 = config.sea_level as f32;
    let mut seen_lake_ids: std::collections::HashSet<u64> = lakes.iter().map(|l| l.id).collect();

    let tarns = detect_glacial_tarns_in_region(
        x_min - pad_spec,
        x_max + pad_spec,
        z_min - pad_spec,
        z_max + pad_spec,
        sea_f32,
        seed,
        |wx, wz| {
            let (e0, _, hard) = sample_fn(wx, wz);
            let (ex, _, _) = sample_fn(wx + 8.0, wz);
            let (ez, _, _) = sample_fn(wx, wz + 8.0);
            let sl = ((ex - e0).hypot(ez - e0) / 8.0) as f32;
            (e0 as f32, sl, hard as f32)
        },
    );
    for tarn in tarns {
        let overlaps = lakes.iter().any(|ex| {
            let dx = ex.cx - tarn.cx;
            let dz = ex.cz - tarn.cz;
            let lim = 1.45 * (ex.radius_x.max(ex.radius_z) + tarn.radius_x.max(tarn.radius_z)) + 16.0;
            dx * dx + dz * dz < lim * lim
        });
        if !overlaps && seen_lake_ids.insert(tarn.id) {
            lakes.push(tarn);
        }
    }

    // Oxbow lakes flanking meandering river reaches
    for ch in &chains {
        if ch.pts_x.len() < 4 {
            continue;
        }
        let mut s = 0usize;
        while s + 2 < ch.pts_x.len() {
            if ch.regimes[s] == ReachKind::Meander {
                let start = s;
                while s + 1 < ch.pts_x.len() && ch.regimes[s + 1] == ReachKind::Meander {
                    s += 1;
                }
                if s > start + 2 {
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
                        let overlaps_lake = lakes.iter().any(|ex| {
                            let dx = ex.cx - ox.cx;
                            let dz = ex.cz - ox.cz;
                            let lim = 1.45 * (ex.radius_x.max(ex.radius_z) + ox.radius_x.max(ox.radius_z)) + 16.0;
                            dx * dx + dz * dz < lim * lim
                        });
                        let overlaps_braid = braids
                            .iter()
                            .any(|br| dist_to_braid_corridor(br, ox.cx, ox.cz) < ox_outer_r + 12.0);
                        let overlaps_river = chains.iter().any(|rch| {
                            for seg in 0..rch.pts_x.len().saturating_sub(1) {
                                let vx = rch.pts_x[seg + 1] - rch.pts_x[seg];
                                let vz = rch.pts_z[seg + 1] - rch.pts_z[seg];
                                let len2 = vx * vx + vz * vz;
                                let u = if len2 > 1e-6 {
                                    (((ox.cx - rch.pts_x[seg]) * vx + (ox.cz - rch.pts_z[seg]) * vz) / len2)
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
                        if !overlaps_lake && !overlaps_braid && !overlaps_river && seen_lake_ids.insert(ox.id) {
                            lakes.push(ox);
                        }
                    }
                }
            }
            s += 1;
        }
    }

    // Suppress any LakeBasin (SpillTree, GlacialTarn, Oxbow) inside any DeltaMouth fan radius * 1.35
    // so no ghost circular water rings ever appear in a delta fork.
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

    // Smoothly blend river water_y down to lake.spill_y over the last 30m before any lake shore
    // so incoming tributaries widen cleanly into inlet coves without pinching off at the rim.
    blend_chains_into_lakes(&mut chains, &lakes);

    // Suppress any waterfall inside or within 70 m of any BraidCorridor or LakeBasin
    waterfalls.retain(|wf| {
        let near_braid = braids
            .iter()
            .any(|br| dist_to_braid_corridor(br, wf.lip_x, wf.lip_z) < 70.0);
        let near_lake = lakes.iter().any(|lk| {
            let d = (wf.lip_x - lk.cx).hypot(wf.lip_z - lk.cz);
            d < lk.radius_x.max(lk.radius_z) + 70.0
        });
        !near_braid && !near_lake
    });

    let cenotes: Vec<CenoteSpec> = detect_cenotes_in_region(
        x_min - pad_spec,
        x_max + pad_spec,
        z_min - pad_spec,
        z_max + pad_spec,
        sea_f32,
        seed,
        |wx, wz| {
            let (e0, _, hard) = sample_fn(wx, wz);
            let (ex, _, _) = sample_fn(wx + 8.0, wz);
            let (ez, _, _) = sample_fn(wx, wz + 8.0);
            let sl = ((ex - e0).hypot(ez - e0) / 8.0) as f32;
            let w_aq = (e0 - 6.0).max(config.sea_level) as f32;
            (e0 as f32, sl, hard as f32, w_aq)
        },
    )
    .into_iter()
    .filter(|cn| {
        let near_lake = lakes.iter().any(|ex| {
            let dx = ex.cx - cn.cx;
            let dz = ex.cz - cn.cz;
            let lim = 1.45 * (ex.radius_x.max(ex.radius_z) + f64::from(cn.radius)) + 16.0;
            dx * dx + dz * dz < lim * lim
        });
        let near_braid = braids
            .iter()
            .any(|br| dist_to_braid_corridor(br, cn.cx, cn.cz) < f64::from(cn.radius) + 30.0);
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
                if dist < r_cn + ch.half_width[s].max(ch.half_width[s + 1]) + 18.0 {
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
            (cn.cx - m.spec.world_x).hypot(cn.cz - m.spec.world_z) < fan_r + f64::from(cn.radius)
        });
        !near_lake && !near_braid && !near_river && !near_delta
    })
    .collect();

    // 8. Build flat Tile-BVH covering all features in this super-tile
    let bvh = build_super_tile_bvh(&chains, &lakes, &mouths, &waterfalls, &braids, &cenotes);

    SuperTileGraph {
        tile_x,
        tile_z,
        x_min,
        x_max,
        z_min,
        z_max,
        seed,
        config,
        ix,
        iz,
        px,
        pz,
        elev,
        water_z,
        spill_z,
        parent,
        cell_area,
        discharge,
        sediment,
        slope,
        regime,
        nbr_offsets,
        nbr_indices,
        chains,
        lakes,
        mouths,
        waterfalls,
        braids,
        cenotes,
        dep_water: DepressionWaterField::default(),
        bvh,
    }
}

/// Builds a Tier-0 super-tile graph backed directly by [`KeenisField`] (Formula 18).
#[must_use]
pub fn build_super_tile_graph(
    field: &KeenisField,
    tile_x: i32,
    tile_z: i32,
    seed: u64,
    config: Tier0Config,
) -> SuperTileGraph {
    build_super_tile_graph_with_sampler(tile_x, tile_z, seed, config, |wx, wz| {
        sample_f18_macro(field, wx, wz)
    })
}

fn chaikin_smooth(rx: &[f64], rz: &[f64], iters: usize) -> (Vec<f64>, Vec<f64>) {
    let mut x = rx.to_vec();
    let mut z = rz.to_vec();
    for _ in 0..iters {
        if x.len() < 3 {
            break;
        }
        let mut nx = Vec::with_capacity(x.len() * 2);
        let mut nz = Vec::with_capacity(z.len() * 2);
        nx.push(x[0]);
        nz.push(z[0]);
        for i in 0..(x.len() - 1) {
            nx.push(0.75 * x[i] + 0.25 * x[i + 1]);
            nz.push(0.75 * z[i] + 0.25 * z[i + 1]);
            nx.push(0.25 * x[i] + 0.75 * x[i + 1]);
            nz.push(0.25 * z[i] + 0.75 * z[i + 1]);
        }
        nx.push(*x.last().unwrap());
        nz.push(*z.last().unwrap());
        x = nx;
        z = nz;
    }
    (x, z)
}

fn resample_polyline(px: &[f64], pz: &[f64], step: f64) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    if px.len() < 2 {
        return (px.to_vec(), pz.to_vec(), vec![0.0; px.len()]);
    }
    let mut cum = Vec::with_capacity(px.len());
    cum.push(0.0f64);
    for i in 1..px.len() {
        let d = (px[i] - px[i - 1]).hypot(pz[i] - pz[i - 1]);
        cum.push(cum[i - 1] + d);
    }
    let total = *cum.last().unwrap();
    if total < 1e-6 {
        return (px.to_vec(), pz.to_vec(), vec![0.0; px.len()]);
    }
    let n_out = ((total / step).ceil() as usize).max(2);
    let mut ox = Vec::with_capacity(n_out);
    let mut oz = Vec::with_capacity(n_out);
    let mut ot = Vec::with_capacity(n_out);
    let mut seg = 0usize;
    for k in 0..n_out {
        let frac = k as f64 / (n_out - 1) as f64;
        let s = frac * total;
        while seg + 1 < cum.len() - 1 && cum[seg + 1] < s {
            seg += 1;
        }
        let dseg = (cum[seg + 1] - cum[seg]).max(1e-9);
        let u = ((s - cum[seg]) / dseg).clamp(0.0, 1.0);
        ox.push(px[seg] + u * (px[seg + 1] - px[seg]));
        oz.push(pz[seg] + u * (pz[seg + 1] - pz[seg]));
        ot.push(frac);
    }
    (ox, oz, ot)
}

fn interp_1d(t: f64, vals: &[f64]) -> f64 {
    if vals.is_empty() {
        return 0.0;
    }
    if vals.len() == 1 {
        return vals[0];
    }
    let pos = (t * (vals.len() - 1) as f64).clamp(0.0, (vals.len() - 1) as f64);
    let i0 = pos.floor() as usize;
    let i1 = (i0 + 1).min(vals.len() - 1);
    let u = pos - i0 as f64;
    vals[i0] + u * (vals[i1] - vals[i0])
}

#[inline]
fn smoothstep(edge0: f64, edge1: f64, x: f64) -> f64 {
    let t = ((x - edge0) / (edge1 - edge0).max(1e-6)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn extract_features<F>(
    px: &[f64],
    pz: &[f64],
    ix: &[i64],
    iz: &[i64],
    elev: &[f64],
    water_z: &[f64],
    parent: &[i32],
    discharge: &[f64],
    sediment: &[f64],
    slope: &[f64],
    regime: &[ReachKind],
    is_lake_node: &[bool],
    config: Tier0Config,
    seed: u64,
    sample_fn: &F,
) -> (
    Vec<RiverChain>,
    Vec<MouthRecord>,
    Vec<WaterfallSpec>,
    Vec<BraidCorridorSpec>,
)
where
    F: Fn(f64, f64) -> (f64, f64, f64),
{
    let n_nodes = px.len();
    let shore_level = config.sea_level - 1.0;
    let is_river: Vec<bool> = (0..n_nodes)
        .map(|u| {
            discharge[u] >= config.q_river_threshold
                && elev[u] > shore_level - 0.5
                && !is_lake_node[u]
        })
        .collect();

    let mut children: Vec<Vec<usize>> = vec![Vec::new(); n_nodes];
    for u in 0..n_nodes {
        if is_river[u] && parent[u] >= 0 {
            children[parent[u] as usize].push(u);
        }
    }

    // Coastal mouths: river nodes whose parent is at/below SHORE_LEVEL (62.0)
    let mut mouth_nodes: Vec<usize> = (0..n_nodes)
        .filter(|&u| is_river[u] && parent[u] >= 0 && elev[parent[u] as usize] <= shore_level)
        .collect();
    mouth_nodes.sort_by_key(|&u| {
        (
            Reverse((discharge[u] * 100.0).round() as i64),
            ix[u],
            iz[u],
        )
    });

    let mut mouths: Vec<MouthRecord> = Vec::new();
    let mut used_mouth_pos: Vec<(f64, f64)> = Vec::new();

    for &m in &mouth_nodes {
        if discharge[m] < config.q_river_threshold * 2.0 {
            continue;
        }
        if used_mouth_pos
            .iter()
            .any(|&(ux, uz)| (px[m] - ux).hypot(pz[m] - uz) < 240.0)
        {
            continue;
        }

        let mut curr = m;
        let mut back = vec![m];
        for _ in 0..4 {
            let best_child = children[curr]
                .iter()
                .copied()
                .filter(|&c| is_river[c])
                .max_by_key(|&c| ((discharge[c] * 100.0).round() as i64, ix[c], iz[c]));
            if let Some(c) = best_child {
                curr = c;
                back.push(c);
            } else {
                break;
            }
        }
        let apex_node = back[1.min(back.len() - 1)];
        let p_sea = parent[m] as usize;
        let raw_dx = px[p_sea] - px[apex_node];
        let raw_dz = pz[p_sea] - pz[apex_node];
        let dlen = raw_dx.hypot(raw_dz);
        let (raw_dx, raw_dz) = if dlen < 1e-3 {
            (0.0, 1.0)
        } else {
            (raw_dx / dlen, raw_dz / dlen)
        };

        // Bathymetry-aware seaward ray scan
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
                let (rh, _, _) = sample_fn(px[m] + ang.cos() * pd, pz[m] + ang.sin() * pd);
                if rh < config.sea_level - 0.25 {
                    sub_count += 1;
                    depth_sum += (config.sea_level - rh).max(0.0);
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

        let (probe_h_200, _, _) = sample_fn(px[m] + dx * 200.0, pz[m] + dz * 200.0);
        let shelf_depth_200 = (config.sea_level - probe_h_200).max(0.5);
        let shelf_slope = shelf_depth_200 / 200.0;
        let delta_index = (sediment[m] / discharge[m].powf(0.55).max(1.0)) / (shelf_slope + 0.015);
        let is_delta = delta_index > 1.8
            && shelf_slope < 0.14
            && discharge[m] >= config.q_river_threshold * 5.0
            && bay_half_span >= 25.0_f64.to_radians();

        let q_norm = ((discharge[m] / (config.q_river_threshold * 2.0)).max(1.0) + 1.0).log10();
        let qs_norm = (delta_index / 8.5).clamp(0.75, 1.9);
        let lobe_radius = (210.0 + 180.0 * q_norm * qs_norm).clamp(210.0, 440.0);
        let mouth_seed = u64::from(hash_u32(ix[m], iz[m], seed ^ 0x4445_4C54));

        mouths.push(MouthRecord {
            mouth_ix: ix[m],
            mouth_iz: iz[m],
            is_delta,
            delta_index,
            shelf_slope,
            spec: DeltaMouthSpec {
                world_x: px[m],
                world_z: pz[m],
                azimuth_rad: dz.atan2(dx),
                fan_radius_u: lobe_radius * 0.88,
                fan_radius_v: lobe_radius,
                discharge: discharge[m],
                sea_level: config.sea_level,
                seed: mouth_seed,
            },
        });
        used_mouth_pos.push((px[m], pz[m]));
    }

    // Heavy-light decomposition of river tree into maximal continuous stems
    let mut terminals: Vec<usize> = (0..n_nodes)
        .filter(|&u| is_river[u] && (parent[u] < 0 || !is_river[parent[u] as usize]))
        .collect();
    terminals.sort_by_key(|&u| {
        (
            Reverse((discharge[u] * 100.0).round() as i64),
            ix[u],
            iz[u],
        )
    });

    let mut chains: Vec<RiverChain> = Vec::new();
    let mut waterfalls: Vec<WaterfallSpec> = Vec::new();
    let mut braids: Vec<BraidCorridorSpec> = Vec::new();
    let mut in_chain = vec![false; n_nodes];
    let mut chain_counter = 0u32;

    // Iterative DFS over terminal/tributary stems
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
                .max_by_key(|&c| ((discharge[c] * 100.0).round() as i64, ix[c], iz[c]));
            if let Some(n) = nxt {
                path.push(n);
                in_chain[n] = true;
                curr = n;
            } else {
                break;
            }
        }
        path.reverse();
        if path.len() < 2 {
            continue;
        }
        let p_end = parent[*path.last().unwrap()];
        if p_end >= 0 {
            path.push(p_end as usize);
        }

        // Queue tributaries feeding into this stem
        for &node in &path[..path.len() - 1] {
            let mut tribs: Vec<usize> = children[node]
                .iter()
                .copied()
                .filter(|&c| is_river[c] && !in_chain[c])
                .collect();
            tribs.sort_by_key(|&c| {
                (
                    Reverse((discharge[c] * 100.0).round() as i64),
                    ix[c],
                    iz[c],
                )
            });
            for tr in tribs {
                in_chain[tr] = true;
                stem_queue.push_back((tr, false));
            }
        }

        let mut rx: Vec<f64> = path.iter().map(|&u| px[u]).collect();
        let mut rz: Vec<f64> = path.iter().map(|&u| pz[u]).collect();
        let mut rwz: Vec<f64> = path.iter().map(|&u| water_z[u]).collect();
        let mut rbed: Vec<f64> = path.iter().map(|&u| elev[u]).collect();
        let mut rq: Vec<f64> = path.iter().map(|&u| discharge[u]).collect();
        let mut rqs: Vec<f64> = path.iter().map(|&u| sediment[u]).collect();
        let mut rsl: Vec<f64> = path.iter().map(|&u| slope[u]).collect();
        let mut rreg: Vec<ReachKind> = path.iter().map(|&u| regime[u]).collect();

        // Extend coastal-terminating chains just across the shoreline (capped to 1 short hop)
        // so rivers merge cleanly at the coast instead of cutting straight diagonal streaks across
        // the open ocean seabed.
        let mut reaches_sea = *rbed.last().unwrap() <= shore_level + 1.0;
        if reaches_sea {
            let mut last_node = *path.last().unwrap();
            let mut hops = 0usize;
            while *rbed.last().unwrap() >= shore_level - 0.3 && hops < 1 {
                let np = parent[last_node];
                if np >= 0 {
                    let nu = np as usize;
                    rx.push(px[nu]);
                    rz.push(pz[nu]);
                    rwz.push(config.sea_level);
                    rbed.push(elev[nu]);
                    rq.push(*rq.last().unwrap());
                    rqs.push(*rqs.last().unwrap());
                    rsl.push(0.002);
                    rreg.push(ReachKind::CoastalMouth);
                    last_node = nu;
                } else {
                    // Short seaward extrapolation along terminal direction
                    let n_len = rx.len();
                    let dx_e = rx[n_len - 1] - rx[n_len - 2];
                    let dz_e = rz[n_len - 1] - rz[n_len - 2];
                    let dl_e = dx_e.hypot(dz_e).max(1.0);
                    let nx_e = rx[n_len - 1] + (dx_e / dl_e) * 22.0;
                    let nz_e = rz[n_len - 1] + (dz_e / dl_e) * 22.0;
                    let (eh, _, _) = sample_fn(nx_e, nz_e);
                    rx.push(nx_e);
                    rz.push(nz_e);
                    rwz.push(config.sea_level);
                    rbed.push(eh);
                    rq.push(*rq.last().unwrap());
                    rqs.push(*rqs.last().unwrap());
                    rsl.push(0.002);
                    rreg.push(ReachKind::CoastalMouth);
                }
                hops += 1;
            }
            reaches_sea = *rbed.last().unwrap() <= shore_level;
        }

        // Enforce strictly monotonic downstream water surface
        for k in 1..rwz.len() {
            if rwz[k] > rwz[k - 1] {
                rwz[k] = rwz[k - 1];
            }
        }
        for w in &mut rwz {
            *w = w.max(config.sea_level);
        }

        // Downgrade raw Voronoi-edge Waterfall tags to AlpineGorge here; genuine WaterfallSpecs
        // are extracted AFTER Chaikin smoothing & Kinoshita meandering directly on the final polyline!
        for reg_v in &mut rreg {
            if *reg_v == ReachKind::Waterfall {
                *reg_v = ReachKind::AlpineGorge;
            }
        }

        // Extract contiguous braided piedmont corridors along this chain
        let mut k = 0usize;
        while k < path.len() {
            if rreg[k] == ReachKind::Braided {
                let start = k;
                while k + 1 < path.len() && rreg[k + 1] == ReachKind::Braided {
                    k += 1;
                }
                if k > start {
                    let dx_b = rx[k] - rx[start];
                    let dz_b = rz[k] - rz[start];
                    let len_b = dx_b.hypot(dz_b);
                    if len_b >= 60.0 {
                        let u0 = path[start];
                        let q_mid = rq[(start + k) / 2];
                        let q_log = ((q_mid / config.q_river_threshold).max(1.0) + 1.0).log10();
                        // Wider braided corridors (48..96 m) for natural anastomosing gravel bars
                        let half_w = (48.0 + 28.0 * q_log).clamp(48.0, 96.0);
                        // Anchor physical water drop to chain's actual water_y(start) -> water_y(end)
                        let chain_slope = ((rwz[start] - rwz[k]).max(0.25)) / len_b;
                        let b_seed = u64::from(hash_u32(ix[u0], iz[u0], seed ^ 0x4252_4149));
                        braids.push(BraidCorridorSpec {
                            id: b_seed,
                            origin_x: rx[start],
                            origin_z: rz[start],
                            dir_x: dx_b / len_b,
                            dir_z: dz_b / len_b,
                            length: len_b,
                            half_width: half_w,
                            slope: chain_slope,
                            discharge: q_mid,
                            pools: super::tier1b_braid::pools_for_linear_profile(
                                rwz[start],
                                rwz[k],
                                len_b,
                            ),
                            seed: b_seed,
                        });
                    }
                }
            }
            k += 1;
        }

        let delta_apices: Vec<(f64, f64)> = mouths
            .iter()
            .filter(|m| m.is_delta)
            .map(|m| (m.spec.world_x, m.spec.world_z))
            .collect();

        // Check if this coastal-terminating chain feeds a non-delta tidal estuary
        let end_x = *rx.last().unwrap();
        let end_z = *rz.last().unwrap();
        let feeds_delta = delta_apices
            .iter()
            .any(|&(ax, az)| (end_x - ax).hypot(end_z - az) < 220.0);
        let is_tidal_estuary = reaches_sea && !feeds_delta;

        // 3 Chaikin smoothing passes eliminate all sharp 90° Voronoi corners (including coastal mouths)
        let (sx, sz) = chaikin_smooth(&rx, &rz, 3);
        let (mut fx0, mut fz0, t_param0) = resample_polyline(&sx, &sz, 8.0);
        let m0 = fx0.len();
        let n_r = rx.len();
        let mut fwz0 = Vec::with_capacity(m0);
        let mut fq0 = Vec::with_capacity(m0);
        let mut fsl0 = Vec::with_capacity(m0);
        let mut freg0 = Vec::with_capacity(m0);

        for &t in &t_param0 {
            let mut wz_v = interp_1d(t, &rwz);
            if let Some(&prev) = fwz0.last() {
                if wz_v > prev {
                    wz_v = prev;
                }
            }
            let reg_idx = ((t * (n_r - 1) as f64).round() as usize).min(n_r - 1);
            fwz0.push(wz_v);
            fq0.push(interp_1d(t, &rq));
            fsl0.push(interp_1d(t, &rsl));
            freg0.push(rreg[reg_idx]);
        }

        // Apply continuous chain-level Kinoshita meanders (no per-44m Voronoi-edge pinning!)
        crate::hydro_v21::meander::apply_chain_kinoshita_meanders(
            &mut fx0,
            &mut fz0,
            &fwz0,
            &fq0,
            &fsl0,
            &freg0,
            config.q_river_threshold,
            seed,
            &delta_apices,
            sample_fn,
        );

        // Resample the displaced polyline to step = 5.5 m AFTER meander displacement
        let (fx, fz, t_param_res) = resample_polyline(&fx0, &fz0, 5.5);
        let m = fx.len();
        let mut fwz = Vec::with_capacity(m);
        let mut fbed = Vec::with_capacity(m);
        let mut fq = Vec::with_capacity(m);
        let mut fqs = Vec::with_capacity(m);
        let mut fsl = Vec::with_capacity(m);
        let mut fhw = Vec::with_capacity(m);
        let mut fdp = Vec::with_capacity(m);
        let mut fvw = Vec::with_capacity(m);
        let mut flv = Vec::with_capacity(m);
        let mut freg = Vec::with_capacity(m);

        // Compute arc length along final resampled polyline
        let mut arc_res = vec![0.0f64; m];
        for i in 1..m {
            arc_res[i] = arc_res[i - 1] + (fx[i] - fx[i - 1]).hypot(fz[i] - fz[i - 1]);
        }
        let total_arc_res = arc_res[m - 1];

        // Omit short isolated stub chains (< 95 m without significant discharge) so dead-end
        // stubs never clutter lake shores or meander floodplains.
        let max_q = rq.iter().copied().fold(0.0f64, f64::max);
        if total_arc_res < 95.0 && !reaches_sea && max_q < config.q_river_threshold * 3.0 {
            continue;
        }

        let starts_from_lake = is_lake_node[path[0]];
        let q_ref = config.q_river_threshold;
        for (pt_i, &t_r) in t_param_res.iter().enumerate() {
            // Map resampled parameter back to original chain parameter
            let t = interp_1d(t_r, &t_param0);
            let mut wz_v = interp_1d(t, &rwz);
            // Ground water surface to actual valley-floor elevation at the final polyline point
            // so Chaikin corner-cutting or steep valley depressions NEVER produce raised aqueducts.
            let (surf_h, _, _) = sample_fn(fx[pt_i], fz[pt_i]);
            if wz_v > surf_h + 0.15 {
                wz_v = surf_h + 0.15;
            }
            if let Some(&prev) = fwz.last() {
                if wz_v > prev {
                    wz_v = prev;
                }
            }
            wz_v = wz_v.max(config.sea_level);
            let bed_v = interp_1d(t, &rbed);
            let q_v = interp_1d(t, &rq);
            let qs_v = interp_1d(t, &rqs);
            let sl_v = interp_1d(t, &rsl);
            let reg_idx = ((t * (n_r - 1) as f64).round() as usize).min(n_r - 1);
            let reg_v = rreg[reg_idx];

            let q_log = ((q_v / q_ref).max(1.0) + 1.0).log10();
            let mut hw = (2.8 + 6.4 * q_log).clamp(2.8, 17.5);
            let mut dp = (2.0 + 1.8 * q_log).clamp(2.0, 5.2);

            // Smooth headwater tapering from 0.0 over the first 55 m so streams emerge as a fine
            // 1-block spring trickle, never a blunt rounded club/sausage.
            if !starts_from_lake && arc_res[pt_i] < 55.0 {
                let head_t = smoothstep(0.0, 55.0, arc_res[pt_i]);
                hw *= head_t;
                dp = 0.25 + (dp - 0.25) * head_t;
            }

            // Organic width variation along chain: ±28% multi-frequency on steep/AlpineGorge
            // reaches (natural chutes & pools) and ±16% on lowland reaches.
            let w_n1 = f64::from(crate::hash::value2(seed, 719, fx[pt_i] / 52.0, fz[pt_i] / 52.0));
            let w_n2 = f64::from(crate::hash::value2(seed, 720, fx[pt_i] / 21.0, fz[pt_i] / 21.0));
            let w_noise = 0.65 * w_n1 + 0.35 * w_n2;
            let is_steep = reg_v == ReachKind::AlpineGorge || sl_v > 0.045;
            let w_amp = if is_steep { 0.28 } else { 0.16 };
            hw = (hw * (1.0 + w_amp * w_noise)).max(0.0);

            // Natural tidal estuary widening for non-delta coastal mouths, or smooth 120 m flare into delta apex
            let dist_to_mouth = total_arc_res - arc_res[pt_i];
            if is_tidal_estuary && dist_to_mouth < 180.0 {
                let est_t = smoothstep(180.0, 0.0, dist_to_mouth);
                hw = (hw * (1.0 + 1.05 * est_t)).min(30.0);
                dp = (dp + 1.1 * est_t).min(6.2);
            } else if feeds_delta && dist_to_mouth < 120.0 {
                let flare_t = smoothstep(120.0, 0.0, dist_to_mouth);
                hw = (hw * (1.0 + 0.45 * flare_t)).min(24.0);
            }

            let upland_t = smoothstep(config.sea_level + 12.0, config.sea_level + 22.0, wz_v);
            let coastal_t = 1.0 - smoothstep(config.sea_level + 1.0, config.sea_level + 9.0, wz_v);
            let is_m = if reg_v == ReachKind::Meander { 1.0 } else { 0.0 };
            let is_b = if reg_v == ReachKind::Braided { 1.0 } else { 0.0 };
            let mut vw = (hw + 9.0 + 3.5 * is_m + 10.0 * coastal_t) * (1.0 - upland_t)
                + (hw + 7.5) * upland_t;
            if is_steep {
                vw *= 1.25;
            }
            let lv = (0.55 + 0.85 * is_m + 0.40 * is_b)
                * (1.0 - upland_t * 0.75)
                * (1.0 - 0.60 * coastal_t);

            fwz.push(wz_v);
            fbed.push(bed_v);
            fq.push(q_v);
            fqs.push(qs_v);
            fsl.push(sl_v);
            fhw.push(hw);
            fdp.push(dp);
            fvw.push(vw);
            flv.push(lv);
            freg.push(reg_v);
        }

        // Extract WaterfallSpecs DIRECTLY on the final smoothed & meandered polyline (fx, fz, fwz)
        // so every waterfall lip & plunge pool sits 100% centered on the actual river channel!
        if m >= 6 {
            let mut last_wf_arc = -1000.0f64;
            let mut k0 = 1usize;
            while k0 + 4 < m {
                // Window <= 25m of chain arc (4 steps * 5.5m = 22m)
                let k1 = (k0 + 4).min(m - 1);
                let arc_span = arc_res[k1] - arc_res[k0];
                if arc_span <= 26.0
                    && fwz[k0] > config.sea_level + 32.0
                    && fq[k0] >= config.q_river_threshold * 1.2
                    && (arc_res[k0] - last_wf_arc) >= 240.0
                    && !matches!(freg[k0], ReachKind::Braided | ReachKind::Lake | ReachKind::CoastalMouth)
                {
                    let (e0, _, _) = sample_fn(fx[k0], fz[k0]);
                    let (e1, _, _) = sample_fn(fx[k1], fz[k1]);
                    let drop_terrain = e0 - e1;
                    let k_plunge = (k0 + 7).min(m - 1);
                    let drop_water = fwz[k0] - fwz[k_plunge];
                    if drop_terrain >= 14.0 && drop_water >= 12.0 {
                        // Locate exact steepest local step on the final polyline inside [k0, k1]
                        let mut best_k = (k0 + k1) / 2;
                        let mut best_step = f64::NEG_INFINITY;
                        for ks in k0..k1 {
                            let (ea, _, _) = sample_fn(fx[ks], fz[ks]);
                            let (eb, _, _) = sample_fn(fx[ks + 1], fz[ks + 1]);
                            if ea - eb > best_step {
                                best_step = ea - eb;
                                best_k = ks;
                            }
                        }
                        let lip_x = fx[best_k];
                        let lip_z = fz[best_k];
                        let too_close_spatial = waterfalls
                            .iter()
                            .any(|ex| (lip_x - ex.lip_x).hypot(lip_z - ex.lip_z) < 240.0);
                        if !too_close_spatial {
                            let km = best_k.saturating_sub(1);
                            let kp = (best_k + 1).min(m - 1);
                            let tx_w = fx[kp] - fx[km];
                            let tz_w = fz[kp] - fz[km];
                            let tl_w = tx_w.hypot(tz_w).max(1e-6);
                            let wf_seed = u64::from(hash_u32(
                                lip_x.round() as i64,
                                lip_z.round() as i64,
                                seed ^ 0x5746_414C,
                            ));
                            let w_m = (fhw[best_k] * 2.0).clamp(5.0, 18.0) as f32;
                            let lip_y = fwz[k0] as f32;
                            let plunge_y = fwz[k_plunge].min(fwz[k0] - 10.0).max(config.sea_level) as f32;
                            waterfalls.push(WaterfallSpec {
                                id: wf_seed,
                                lip_x,
                                lip_z,
                                dir_x: tx_w / tl_w,
                                dir_z: tz_w / tl_w,
                                lip_y,
                                plunge_y,
                                foot_y: plunge_y,
                                width: w_m,
                                discharge: fq[best_k] as f32,
                                seed: wf_seed,
                            });
                            freg[best_k] = ReachKind::Waterfall;
                            last_wf_arc = arc_res[best_k];
                            k0 = k1;
                            continue;
                        }
                    }
                }
                k0 += 1;
            }
        }

        chains.push(RiverChain {
            chain_id: chain_counter,
            pts_x: fx,
            pts_z: fz,
            water_y: fwz,
            bed_y: fbed,
            discharge: fq,
            sediment: fqs,
            slope: fsl,
            half_width: fhw,
            depth: fdp,
            valley_width: fvw,
            levee_h: flv,
            regimes: freg,
            is_main_stem: is_main,
        });
        chain_counter += 1;
    }

    (chains, mouths, waterfalls, braids)
}

/// Smoothly blends `RiverChain::water_y` down to `lake.spill_y` over the last 30 m before
/// entering any `LakeBasinSpec`, and gently flares incoming tributary width/depth so inlets
/// connect smoothly into irregular lake shorelines without pinching off at the rim.
fn blend_chains_into_lakes(chains: &mut [RiverChain], lakes: &[LakeBasinSpec]) {
    if lakes.is_empty() {
        return;
    }
    for ch in chains.iter_mut() {
        let m = ch.pts_x.len();
        if m < 2 {
            continue;
        }
        let mut arc = vec![0.0f64; m];
        for i in 1..m {
            arc[i] = arc[i - 1] + (ch.pts_x[i] - ch.pts_x[i - 1]).hypot(ch.pts_z[i] - ch.pts_z[i - 1]);
        }
        let mut touched = false;
        for lk in lakes {
            if lk.kind == LakeKind::Oxbow {
                continue;
            }
            let rx = lk.radius_x.max(1.0);
            let rz = lk.radius_z.max(1.0);
            let lk_wy = f64::from(lk.spill_y);
            let mut first_inside: Option<usize> = None;
            for k in 0..m {
                let r_norm = ((ch.pts_x[k] - lk.cx) / rx).hypot((ch.pts_z[k] - lk.cz) / rz);
                if r_norm <= 1.28 {
                    if first_inside.is_none() {
                        first_inside = Some(k);
                    }
                    if ch.water_y[k] > lk_wy {
                        ch.water_y[k] = lk_wy;
                        touched = true;
                    }
                    // Keep tributary wide and wet all the way into the irregular lake body
                    if r_norm >= 0.65 {
                        let cove_t = smoothstep(1.28, 0.85, r_norm);
                        ch.half_width[k] = (ch.half_width[k] * (1.0 + 0.45 * cove_t)).min(22.0);
                        ch.depth[k] = ch.depth[k].max(1.85);
                        ch.valley_width[k] = ch.valley_width[k].max(ch.half_width[k] + 8.0);
                    }
                }
            }
            if let Some(k_in) = first_inside {
                let s_in = arc[k_in];
                for k in (0..k_in).rev() {
                    let dist = s_in - arc[k];
                    if dist > 32.0 {
                        break;
                    }
                    let t_b = smoothstep(32.0, 0.0, dist);
                    if ch.water_y[k] > lk_wy {
                        ch.water_y[k] = ch.water_y[k] * (1.0 - t_b) + lk_wy * t_b;
                        touched = true;
                    }
                    // Gentle inlet flare approaching the lake rim
                    ch.half_width[k] = (ch.half_width[k] * (1.0 + 0.35 * t_b)).min(22.0);
                    ch.depth[k] = ch.depth[k].max(1.4 + 0.45 * t_b);
                    ch.valley_width[k] = ch.valley_width[k].max(ch.half_width[k] + 8.0);
                }
            }
        }
        if touched {
            for k in 1..m {
                if ch.water_y[k] > ch.water_y[k - 1] {
                    ch.water_y[k] = ch.water_y[k - 1];
                }
            }
        }
    }
}

/// Exact Euclidean distance from world point `(wx, wz)` to the oriented `BraidCorridorSpec`
/// rectangle `[0, length] × [-half_width, +half_width]` (`0.0` inside).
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

fn build_super_tile_bvh(
    chains: &[RiverChain],
    lakes: &[LakeBasinSpec],
    mouths: &[MouthRecord],
    waterfalls: &[WaterfallSpec],
    braids: &[BraidCorridorSpec],
    cenotes: &[CenoteSpec],
) -> TileBvh {
    let mut prims: Vec<(Aabb2, BvhPrimitive)> = Vec::new();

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

    for (li, lk) in lakes.iter().enumerate() {
        let (rx, rz) = match lk.kind {
            LakeKind::Oxbow => {
                let r = (lk.radius_x.max(lk.radius_z) * 2.4 + 24.0) as f32;
                (r, r)
            }
            LakeKind::SpillTree | LakeKind::GlacialTarn => (
                (lk.radius_x * 2.2 + 16.0) as f32,
                (lk.radius_z * 2.2 + 16.0) as f32,
            ),
        };
        let aabb = Aabb2 {
            min_x: lk.cx as f32 - rx,
            min_z: lk.cz as f32 - rz,
            max_x: lk.cx as f32 + rx,
            max_z: lk.cz as f32 + rz,
        };
        prims.push((aabb, BvhPrimitive::LakeBasin { idx: li as u32 }));
    }

    for (mi, m) in mouths.iter().enumerate() {
        if !m.is_delta {
            continue;
        }
        // Generous margin so ragged radial shelf_alpha always feathers to 0.0 well inside AABB
        let r = m.spec.fan_radius_u.max(m.spec.fan_radius_v) as f32 * 1.45 + 64.0;
        let aabb = Aabb2 {
            min_x: m.spec.world_x as f32 - r,
            min_z: m.spec.world_z as f32 - r,
            max_x: m.spec.world_x as f32 + r,
            max_z: m.spec.world_z as f32 + r,
        };
        prims.push((aabb, BvhPrimitive::DeltaMouth { idx: mi as u32 }));
    }

    for (wi, wf) in waterfalls.iter().enumerate() {
        let r = (wf.width * 1.5 + 48.0).max(52.0);
        let aabb = Aabb2 {
            min_x: wf.lip_x as f32 - r,
            min_z: wf.lip_z as f32 - r,
            max_x: wf.lip_x as f32 + r,
            max_z: wf.lip_z as f32 + r,
        };
        prims.push((aabb, BvhPrimitive::Waterfall { idx: wi as u32 }));
    }

    for (bi, br) in braids.iter().enumerate() {
        let x0 = br.origin_x;
        let z0 = br.origin_z;
        let x1 = br.origin_x + br.dir_x * br.length;
        let z1 = br.origin_z + br.dir_z * br.length;
        // Generous margin beyond half_width + transverse warp amplitude so feathered edges never clip
        let pad = (br.half_width * 1.25 + 24.0) as f32;
        let aabb = Aabb2 {
            min_x: x0.min(x1) as f32 - pad,
            min_z: z0.min(z1) as f32 - pad,
            max_x: x0.max(x1) as f32 + pad,
            max_z: z0.max(z1) as f32 + pad,
        };
        prims.push((aabb, BvhPrimitive::BraidCorridor { idx: bi as u32 }));
    }

    for (ci, cn) in cenotes.iter().enumerate() {
        // Generous margin for ±12% organic radius + 1.35x stepped limestone rim transition
        let r = cn.radius * 1.65 + 8.0;
        let aabb = Aabb2 {
            min_x: cn.cx as f32 - r,
            min_z: cn.cz as f32 - r,
            max_x: cn.cx as f32 + r,
            max_z: cn.cz as f32 + r,
        };
        prims.push((aabb, BvhPrimitive::Cenote { idx: ci as u32 }));
    }

    TileBvh::build(prims)
}

/// Thread-safe LRU cache of Tier-0 [`SuperTileGraph`]s.
pub struct SuperTileCache {
    capacity: usize,
    inner: Mutex<LruInner>,
}

struct LruInner {
    tick: u64,
    entries: HashMap<(i32, i32), (u64, Arc<SuperTileGraph>)>,
}

impl SuperTileCache {
    #[must_use]
    pub fn new(capacity: usize) -> Self {
        Self {
            capacity: capacity.max(1),
            inner: Mutex::new(LruInner {
                tick: 0,
                entries: HashMap::new(),
            }),
        }
    }

    /// Returns the cached super-tile `(tx, tz)` or builds and inserts it via `builder`.
    pub fn get_or_build<F>(&self, tx: i32, tz: i32, builder: F) -> Arc<SuperTileGraph>
    where
        F: FnOnce() -> SuperTileGraph,
    {
        {
            let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            let next_t = guard.tick.wrapping_add(1);
            if let Some(entry) = guard.entries.get_mut(&(tx, tz)) {
                entry.0 = next_t;
                let res = Arc::clone(&entry.1);
                guard.tick = next_t;
                return res;
            }
        }

        // Build outside the mutex so parallel chunk threads do not block each other.
        let built = Arc::new(builder());

        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        guard.tick = guard.tick.wrapping_add(1);
        let t = guard.tick;
        if let Some(existing) = guard.entries.get_mut(&(tx, tz)) {
            existing.0 = t;
            return Arc::clone(&existing.1);
        }
        if guard.entries.len() >= self.capacity {
            if let Some((&evict_key, _)) = guard.entries.iter().min_by_key(|(_, (ts, _))| *ts) {
                guard.entries.remove(&evict_key);
            }
        }
        guard.entries.insert((tx, tz), (t, Arc::clone(&built)));
        built
    }

    /// Current number of cached super-tiles.
    #[must_use]
    pub fn len(&self) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .entries
            .len()
    }

    /// Whether the cache is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}
