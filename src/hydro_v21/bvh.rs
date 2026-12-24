// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ethan Poag.
//! Flat per-region / per-super-tile 2D Tile-BVH for fast Tier-2 chunk queries and zero-allocation
//! dry-upland early-out (`Keenis Hydro v2.1`).

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss
)]

use super::lakes::LakeMaskPatch;
use super::tier0_voronoi::ReachKind;

/// 2D axis-aligned bounding box in world `(x, z)` coordinates.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Aabb2 {
    pub min_x: f32,
    pub min_z: f32,
    pub max_x: f32,
    pub max_z: f32,
}

impl Aabb2 {
    /// Returns an empty inverted AABB suitable as a fold identity.
    #[inline]
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            min_x: f32::INFINITY,
            min_z: f32::INFINITY,
            max_x: f32::NEG_INFINITY,
            max_z: f32::NEG_INFINITY,
        }
    }

    /// Constructs an AABB from explicit bounds.
    #[inline]
    #[must_use]
    pub const fn new(min_x: f32, min_z: f32, max_x: f32, max_z: f32) -> Self {
        Self {
            min_x,
            min_z,
            max_x,
            max_z,
        }
    }

    /// Returns the union of two AABBs.
    #[inline]
    #[must_use]
    pub fn union(self, other: Self) -> Self {
        Self {
            min_x: self.min_x.min(other.min_x),
            min_z: self.min_z.min(other.min_z),
            max_x: self.max_x.max(other.max_x),
            max_z: self.max_z.max(other.max_z),
        }
    }

    /// Returns `true` if `self` and `other` overlap (inclusive on edges).
    #[inline]
    #[must_use]
    pub fn intersects(self, other: Self) -> bool {
        self.min_x <= other.max_x
            && self.max_x >= other.min_x
            && self.min_z <= other.max_z
            && self.max_z >= other.min_z
    }

    /// Returns `true` if `(x, z)` lies inside `self`.
    #[inline]
    #[must_use]
    pub fn contains_point(self, x: f32, z: f32) -> bool {
        x >= self.min_x && x <= self.max_x && z >= self.min_z && z <= self.max_z
    }

    #[inline]
    #[must_use]
    pub fn center_x(self) -> f32 {
        0.5 * (self.min_x + self.max_x)
    }

    #[inline]
    #[must_use]
    pub fn center_z(self) -> f32 {
        0.5 * (self.min_z + self.max_z)
    }
}

/// Hydrological feature primitive indexed by [`TileBvh`].
#[derive(Clone, Copy, Debug)]
pub enum BvhPrimitive {
    RiverSegment {
        chain_idx: u32,
        seg_idx: u32,
        x0: f32,
        z0: f32,
        x1: f32,
        z1: f32,
        half_width: f32,
        valley_width: f32,
        water_y0: f32,
        water_y1: f32,
        depth0: f32,
        depth1: f32,
        levee_h: f32,
        reach: ReachKind,
    },
    DeltaMouth {
        idx: u32,
    },
    LakeBasin {
        idx: u32,
    },
    LakeMask {
        idx: u32,
    },
    BraidCorridor {
        idx: u32,
    },
    Waterfall {
        idx: u32,
    },
    Cenote {
        idx: u32,
    },
}

/// Flat BVH node (28 bytes).
#[derive(Clone, Copy, Debug)]
struct BvhNode {
    aabb: Aabb2,
    /// For leaves: starting index into `primitives`. For internal nodes: left child index.
    left_or_first: u32,
    /// For leaves: number of primitives (`> 0`). For internal nodes: right child index.
    right_or_count: u32,
    is_leaf: bool,
}

const MAX_LEAF_SIZE: usize = 8;

/// Flat 2D Bounding Volume Hierarchy for active river segments, mouths, lakes, braids, waterfalls,
/// and karst cenotes.
#[derive(Clone, Debug, Default)]
pub struct TileBvh {
    nodes: Vec<BvhNode>,
    primitives: Vec<BvhPrimitive>,
    prim_aabbs: Vec<Aabb2>,
    lake_masks: Vec<LakeMaskPatch>,
}

impl TileBvh {
    /// Builds a flat BVH from `(aabb, primitive)` pairs.
    #[must_use]
    pub fn build(items: Vec<(Aabb2, BvhPrimitive)>) -> Self {
        Self::build_with_lake_masks(items, Vec::new())
    }

    /// Builds a flat BVH from `(aabb, primitive)` pairs and exact Priority-Flood [`LakeMaskPatch`]es.
    #[must_use]
    pub fn build_with_lake_masks(
        mut items: Vec<(Aabb2, BvhPrimitive)>,
        lake_masks: Vec<LakeMaskPatch>,
    ) -> Self {
        if items.is_empty() {
            return Self {
                lake_masks,
                ..Self::default()
            };
        }
        let n = items.len();
        let mut nodes = Vec::with_capacity(n * 2);
        Self::build_recursive(&mut items, 0, n, &mut nodes);
        let mut primitives = Vec::with_capacity(n);
        let mut prim_aabbs = Vec::with_capacity(n);
        for (bb, p) in items {
            prim_aabbs.push(bb);
            primitives.push(p);
        }
        Self {
            nodes,
            primitives,
            prim_aabbs,
            lake_masks,
        }
    }

    fn build_recursive(
        items: &mut [(Aabb2, BvhPrimitive)],
        start: usize,
        end: usize,
        nodes: &mut Vec<BvhNode>,
    ) -> u32 {
        let node_idx = nodes.len() as u32;
        let mut bounds = Aabb2::empty();
        for &(bb, _) in &items[start..end] {
            bounds = bounds.union(bb);
        }

        let count = end - start;
        if count <= MAX_LEAF_SIZE {
            nodes.push(BvhNode {
                aabb: bounds,
                left_or_first: start as u32,
                right_or_count: count as u32,
                is_leaf: true,
            });
            return node_idx;
        }

        // Split along the longest axis by median centroid for balanced depth.
        let dx = bounds.max_x - bounds.min_x;
        let dz = bounds.max_z - bounds.min_z;
        let mid = start + count / 2;
        let slice = &mut items[start..end];
        let rel_mid = mid - start;
        if dx >= dz {
            slice.select_nth_unstable_by(rel_mid, |a, b| {
                a.0.center_x().total_cmp(&b.0.center_x())
            });
        } else {
            slice.select_nth_unstable_by(rel_mid, |a, b| {
                a.0.center_z().total_cmp(&b.0.center_z())
            });
        }

        // Reserve slot for internal node
        nodes.push(BvhNode {
            aabb: bounds,
            left_or_first: 0,
            right_or_count: 0,
            is_leaf: false,
        });

        let left = Self::build_recursive(items, start, mid, nodes);
        let right = Self::build_recursive(items, mid, end, nodes);
        nodes[node_idx as usize].left_or_first = left;
        nodes[node_idx as usize].right_or_count = right;
        node_idx
    }

    /// Returns `true` if the BVH contains no primitives.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// All primitives stored in this BVH.
    #[inline]
    #[must_use]
    pub fn primitives(&self) -> &[BvhPrimitive] {
        &self.primitives
    }

    /// All exact Priority-Flood [`LakeMaskPatch`]es owned by this BVH.
    #[inline]
    #[must_use]
    pub fn lake_masks(&self) -> &[LakeMaskPatch] {
        &self.lake_masks
    }

    /// Returns the [`LakeMaskPatch`] referenced by `BvhPrimitive::LakeMask { idx }`.
    #[inline]
    #[must_use]
    pub fn lake_mask(&self, idx: usize) -> &LakeMaskPatch {
        &self.lake_masks[idx]
    }

    /// Fast zero-allocation test for whether ANY primitive overlaps `query`.
    /// Used for the dry-upland chunk early-out.
    #[must_use]
    pub fn has_any_in_aabb(&self, query: Aabb2) -> bool {
        if self.nodes.is_empty() || !self.nodes[0].aabb.intersects(query) {
            return false;
        }
        let mut stack = [0u32; 64];
        let mut sp = 1usize;
        stack[0] = 0;

        while sp > 0 {
            sp -= 1;
            let node = self.nodes[stack[sp] as usize];
            if !node.aabb.intersects(query) {
                continue;
            }
            if node.is_leaf {
                let first = node.left_or_first as usize;
                let end = first + node.right_or_count as usize;
                for &bb in &self.prim_aabbs[first..end] {
                    if bb.intersects(query) {
                        return true;
                    }
                }
            } else if sp + 2 <= stack.len() {
                stack[sp] = node.left_or_first;
                stack[sp + 1] = node.right_or_count;
                sp += 2;
            }
        }
        false
    }

    /// Collects indices into [`Self::primitives`] of all primitives whose AABB overlaps `query`.
    pub fn query_aabb(&self, query: Aabb2, out: &mut Vec<usize>) {
        out.clear();
        if self.nodes.is_empty() || !self.nodes[0].aabb.intersects(query) {
            return;
        }
        let mut stack = [0u32; 64];
        let mut sp = 1usize;
        stack[0] = 0;

        while sp > 0 {
            sp -= 1;
            let node = self.nodes[stack[sp] as usize];
            if !node.aabb.intersects(query) {
                continue;
            }
            if node.is_leaf {
                let first = node.left_or_first as usize;
                let end = first + node.right_or_count as usize;
                for i in first..end {
                    if self.prim_aabbs[i].intersects(query) {
                        out.push(i);
                    }
                }
            } else if sp + 2 <= stack.len() {
                stack[sp] = node.left_or_first;
                stack[sp + 1] = node.right_or_count;
                sp += 2;
            }
        }
    }
}
