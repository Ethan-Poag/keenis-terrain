// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ethan Poag.
//! Keenis Hydro v2.1 ("Real-Earth Satellite Remix + Continental Voronoi Hybrid").
//!
//! # Architecture
//! - **Tier 0 (`tier0_voronoi`)**: Continental jittered-hex Voronoi/Delaunay watershed graph per
//!   super-tile (`Δ ≈ 44 m`, `H = 1056 m` halo), Barnes Priority-Flood with deterministic
//!   `(elev_q, ix, iz)` integer tie-breaking, finite-horizon `K = 18`-hop discharge & sediment
//!   flux, reach classification, and LRU super-tile caching.
//! - **Tile-BVH (`bvh`)**: Flat 2D BVH per super-tile indexing river spline segments, coastal
//!   mouths, lake basins, braided corridors, waterfalls, and karst cenotes for fast chunk queries
//!   and instant dry-upland early-out.
//! - **Tier 1A / 1B / Specialists (Wave-2 pluggable via [`HydroV21Hooks`])**:
//!   `atlas`, `tier1a_delta`, `tier1b_braid`, `meander`, `lakes`, `waterfalls`, `karst_springs`.
//! - **Tier 2 (`HydroV21Engine` + `safety`)**: Per-chunk (`16×16`) evaluation with bit-exact
//!   Formula 18 dry-upland early-out, quadratic F18 relief damping, padded 1-px bank containment
//!   (`t_dry >= water_y + 0.45`), iterative monotonic uphill-trap relaxation, and 4-/8-connected
//!   puddle/speck cleanup.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::cast_lossless,
    clippy::too_many_arguments
)]

pub mod atlas;
pub mod block_fill;
pub mod bvh;
pub mod karst_springs;
pub mod lakes;
pub mod meander;
pub mod safety;
pub mod tier0_macro_grid;
pub mod tier0_voronoi;
pub mod tier1_fine_route;
pub mod tier1a_delta;
pub mod tier1b_braid;
pub mod waterfalls;

use std::cell::RefCell;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

static NEXT_ENGINE_ID: AtomicU64 = AtomicU64::new(1);

const ST_L1_SLOTS: usize = 8;
const L0_TLS_SLOTS: usize = 4;

struct StL1Entry {
    engine_id: u64,
    tx: i32,
    tz: i32,
    graph: Arc<SuperTileGraph>,
}

struct L0TlsEntry {
    engine_id: u64,
    tx: i32,
    tz: i32,
    tile: Arc<MacroBasinTile>,
}

thread_local! {
    static ST_L1: RefCell<[Option<StL1Entry>; ST_L1_SLOTS]> = const {
        RefCell::new([None, None, None, None, None, None, None, None])
    };
    static L0_TLS: RefCell<[Option<L0TlsEntry>; L0_TLS_SLOTS]> = const {
        RefCell::new([None, None, None, None])
    };
}

use crate::field::{Column, KeenisField, SEA_LEVEL};

pub use self::atlas::{
    ATLAS_TILE_SIZE, EARTH_ATLAS_VERSION, EarthWaterAtlas, earth_atlas_hash, earth_atlas_hash_u64,
};
pub use self::lakes::LakeMaskPatch;
use self::bvh::{Aabb2, BvhPrimitive};
use self::safety::project_chunk_safety_with_reach;
use self::tier0_macro_grid::{
    L0_CACHE_CAPACITY, MacroBasinTile, MacroTileCache, build_macro_basin_tile,
};
use self::tier0_voronoi::{ReachKind, SuperTileCache, SuperTileGraph, Tier0Config};
use self::tier1_fine_route::{
    L1Authority, L1LocalCache, L1SampleCache, L1TileLocal, build_fine_route_tile,
};
use self::tier1b_braid::BraidCorridorCache;

/// Default bounded capacity of the per-engine Tier-1B Murray-Paola braidplain LRU cache.
pub const DEFAULT_BRAID_CACHE_CAP: usize = 96;

// =============================================================================
// 1. SHARED PUBLIC TYPES & CONSTANTS (API_CONTRACT.md)
// =============================================================================

/// Descriptor for a Tier-1A coastal delta mouth (world-keyed).
#[derive(Clone, Debug)]
pub struct DeltaMouthSpec {
    pub world_x: f64,
    pub world_z: f64,
    pub azimuth_rad: f64,
    pub fan_radius_u: f64,
    pub fan_radius_v: f64,
    pub discharge: f64,
    pub sea_level: f64,
    pub seed: u64,
}

/// Per-column output of Tier-1A coastal delta evaluation.
#[derive(Clone, Copy, Debug, Default)]
pub struct DeltaSample {
    pub delta_elev: f32,
    pub water_prob: f32,
    pub water_y: f32,
    pub shelf_alpha: f32,
    pub is_active: bool,
}

/// One flat pool of a braid corridor (PROPOSAL §3 rule 4): the parent chain's water level,
/// held from the previous pool's end up to `end_along` metres from the corridor origin.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BraidPool {
    pub end_along: f64,
    pub water_y: f64,
}

/// Descriptor for a Tier-1B piedmont braided corridor.
///
/// A corridor is built by exactly one L1 tile, from a braided run of one of its chains that lies
/// entirely inside that tile's core, so no other tile ever evaluates or rebuilds it. It has no
/// water level of its own: `pools` are its parent chain's final (pooled) levels along the run.
#[derive(Clone, Debug)]
pub struct BraidCorridorSpec {
    pub id: u64,
    pub origin_x: f64,
    pub origin_z: f64,
    pub dir_x: f64,
    pub dir_z: f64,
    pub length: f64,
    pub half_width: f64,
    pub slope: f64,
    pub discharge: f64,
    /// Upstream first; the last pool runs to the corridor end.
    pub pools: Vec<BraidPool>,
    pub seed: u64,
}

/// Per-column output of Tier-1B braided floodplain evaluation.
#[derive(Clone, Copy, Debug, Default)]
pub struct BraidSample {
    pub bed_delta: f32,
    pub water_y: f32,
    pub is_wet: bool,
    pub is_oxbow: bool,
    pub alpha: f32,
    /// Active braided gravel/shingle bar & thread activity in `[0.0, 1.0]` (`0.0` outside active
    /// braidplain and on quiet margin oxbows).
    pub braid_activity: f32,
}

/// Descriptor for a meandering alluvial river reach.
#[derive(Clone, Copy, Debug)]
pub struct MeanderReachSpec {
    pub x0: f64,
    pub z0: f64,
    pub x1: f64,
    pub z1: f64,
    pub width: f64,
    pub slope: f64,
    pub seed: u64,
}

/// Classification of non-river lake basins.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum LakeKind {
    SpillTree,
    GlacialTarn,
    Oxbow,
}

/// Descriptor for a flat spill-elevation lake basin.
#[derive(Clone, Debug)]
pub struct LakeBasinSpec {
    pub id: u64,
    pub cx: f64,
    pub cz: f64,
    pub radius_x: f64,
    pub radius_z: f64,
    pub spill_y: f32,
    pub max_depth: f32,
    pub kind: LakeKind,
    pub seed: u64,
}

/// Per-column output of lake basin evaluation.
#[derive(Clone, Copy, Debug, Default)]
pub struct LakeSample {
    pub bed_y: f32,
    pub water_y: f32,
    pub is_wet: bool,
    pub alpha: f32,
}

/// Descriptor for an escarpment knickpoint waterfall.
#[derive(Clone, Debug)]
pub struct WaterfallSpec {
    pub id: u64,
    pub lip_x: f64,
    pub lip_z: f64,
    pub dir_x: f64,
    pub dir_z: f64,
    pub lip_y: f32,
    /// The one water level of the plunge pool, impact throat and tailout (PROPOSAL §3 rule 5),
    /// settled by [`waterfalls::settle_plunge_pool`]; `<= foot_y`.
    pub plunge_y: f32,
    /// Knickpoint foot from the graded long profile. Sizes the pool geometry only, so settling
    /// `plunge_y` never reshapes the basin it was settled against.
    pub foot_y: f32,
    pub width: f32,
    pub discharge: f32,
    pub seed: u64,
}

/// Per-voxel output of 3D volumetric waterfall overhang cave evaluation.
#[derive(Clone, Copy, Debug, Default)]
pub struct WaterfallVoxelSample {
    pub is_cave_air: bool,
    pub is_water_curtain: bool,
    pub is_plunge_water: bool,
    pub caprock_thickness: f32,
}

/// Descriptor for a recessed karst cenote sinkhole.
#[derive(Clone, Debug)]
pub struct CenoteSpec {
    pub id: u64,
    pub cx: f64,
    pub cz: f64,
    pub radius: f32,
    pub rim_y: f32,
    pub water_y: f32,
    pub floor_y: f32,
    pub seed: u64,
}

pub use karst_springs::{CenoteVoxelKind, CenoteVoxelSample};

/// Per-column output of karst cenote / spring / wetland evaluation.
#[derive(Clone, Copy, Debug, Default)]
pub struct KarstWaterSample {
    pub bed_delta: f32,
    pub water_y: f32,
    pub is_wet: bool,
    pub is_wetland: bool,
    pub is_spring: bool,
    pub cave_floor_y: f32,
    pub cave_ceil_y: f32,
}

// =============================================================================
// 2. CROWN-JEWEL SPECIALIST HOOKS (TIER-1A, TIER-1B, MEANDER, LAKES, FALLS, KARST)
// =============================================================================

fn global_braid_cache() -> &'static BraidCorridorCache {
    static CACHE: OnceLock<BraidCorridorCache> = OnceLock::new();
    CACHE.get_or_init(|| BraidCorridorCache::new(DEFAULT_BRAID_CACHE_CAP))
}

/// Pluggable specialist hooks connecting all four Hydro v2.1 crown-jewel subsystems
/// (`atlas`/`tier1a_delta`, `tier1b_braid`/`meander`, `lakes`, `waterfalls`, `karst_springs`)
/// into [`HydroV21Engine`].
pub trait HydroV21Hooks: Send + Sync {
    /// Evaluates a Tier-1A Real-Earth coastal delta column.
    fn eval_delta(&self, mouth: &DeltaMouthSpec, wx: f64, wz: f64, f18_h: f32) -> DeltaSample {
        tier1a_delta::eval_delta_column(EarthWaterAtlas::global(), mouth, wx, wz, f18_h, 0)
    }

    /// Evaluates a Tier-1B Murray-Paola braided floodplain column via bounded LRU cache.
    fn eval_braid(&self, spec: &BraidCorridorSpec, wx: f64, wz: f64, f18_h: f32) -> BraidSample {
        let patch = global_braid_cache().get_or_solve(spec);
        patch.sample(wx, wz, f18_h)
    }

    /// Evaluates endpoint-pinned Kinoshita lateral meander offset `(dx, dz)`.
    fn kinoshita_offset(
        &self,
        spec: &MeanderReachSpec,
        s_frac: f64,
        wx: f64,
        wz: f64,
    ) -> (f64, f64) {
        meander::kinoshita_offset(spec, s_frac, wx, wz)
    }

    /// Evaluates an exact Priority-Flood `4 m` lake mask patch at `1 m` resolution.
    fn eval_lake_mask(
        &self,
        patch: &LakeMaskPatch,
        wx: f64,
        wz: f64,
        f18_h: f32,
    ) -> LakeSample {
        lakes::eval_lake_mask_column(patch, wx, wz, f18_h)
    }

    /// Evaluates a flat spill-elevation oxbow lake basin column (`LakeKind::Oxbow`).
    fn eval_lake(&self, spec: &LakeBasinSpec, wx: f64, wz: f64, f18_h: f32) -> LakeSample {
        lakes::eval_lake_column(
            spec,
            wx,
            wz,
            f18_h,
            spec.spill_y + lakes::LAKE_RIM_CLEARANCE,
        )
    }

    /// Evaluates a 2.5D waterfall plunge pool column `(bed_y, water_y, active)`.
    fn eval_waterfall(&self, spec: &WaterfallSpec, wx: f64, wz: f64, f18_h: f32) -> (f32, f32, bool) {
        waterfalls::eval_waterfall_column(spec, wx, wz, f18_h)
    }

    fn eval_waterfall_with_lip(
        &self,
        spec: &WaterfallSpec,
        wx: f64,
        wz: f64,
        f18_h: f32,
    ) -> (f32, f32, bool, bool) {
        waterfalls::eval_waterfall_column_with_lip(spec, wx, wz, f18_h)
    }

    /// Evaluates a recessed karst cenote sinkhole column.
    fn eval_cenote(&self, spec: &CenoteSpec, wx: f64, wz: f64, f18_h: f32) -> KarstWaterSample {
        karst_springs::eval_cenote_column(spec, wx, wz, f18_h)
    }

    /// Evaluates step-pool rapids bed offset for steep alpine reaches (`0.07 <= slope < 0.25`).
    fn eval_step_pool(
        &self,
        wx: f64,
        wz: f64,
        dist_along: f64,
        width: f32,
        slope: f32,
        seed: u64,
    ) -> f32 {
        waterfalls::eval_step_pool_rapids(wx, wz, dist_along, width, slope, seed)
    }

    /// Evaluates elevation-aligned irregular step-pool rapids bed offset (`0.07 <= slope < 0.25`)
    /// so riverbed scour pools align with graded water-surface boulder sills with `0.000 m` seams.
    fn eval_step_pool_elev(
        &self,
        wx: f64,
        wz: f64,
        water_y: f64,
        width: f32,
        slope: f32,
        hardness: f32,
        seed: u64,
    ) -> f32 {
        waterfalls::eval_step_pool_rapids_with_hardness(
            wx, wz, water_y, true, width, slope, hardness, seed,
        )
    }

    /// Evaluates floodplain backswamp / aquifer spring wetland column.
    fn eval_spring_wetland(
        &self,
        wx: f64,
        wz: f64,
        f18_h: f32,
        hand: f32,
        twi: f32,
        slope: f32,
        seed: u64,
    ) -> KarstWaterSample {
        karst_springs::eval_spring_wetland_column(wx, wz, f18_h, hand, twi, slope, seed)
    }
}

/// Default production Hydro v2.1 hooks with all four crown-jewel components active:
/// Tier-1A Real-Earth deltas, Tier-1B Murray-Paola braids + Kinoshita meanders,
/// and Universal Non-River Specialists (lakes/tarns/oxbows, waterfalls/rapids, karst/springs).
#[derive(Clone, Copy, Debug, Default)]
pub struct DefaultHydroV21Hooks;

impl HydroV21Hooks for DefaultHydroV21Hooks {}

/// Internal hooks adapter backed by a [`HydroV21Engine`]'s own bounded [`BraidCorridorCache`].
struct EngineHooks<'a> {
    braid_cache: &'a BraidCorridorCache,
}

impl HydroV21Hooks for EngineHooks<'_> {
    fn eval_braid(&self, spec: &BraidCorridorSpec, wx: f64, wz: f64, f18_h: f32) -> BraidSample {
        let patch = self.braid_cache.get_or_solve(spec);
        patch.sample(wx, wz, f18_h)
    }
}

// =============================================================================
// 3. TIER-2 EVALUATION OUTPUTS & ENGINE
// =============================================================================

/// Single column evaluated by [`HydroV21Engine`].
#[derive(Clone, Copy, Debug)]
pub struct HydroV21Column {
    /// Original unmodified Formula 18 column.
    pub base: Column,
    /// Final terrain height after hydro carving/deposition and safety projection.
    /// Equals `base.height` bit-for-bit on dry uplands.
    pub terrain_y: f32,
    /// Water surface height (`f32::NAN` if dry).
    pub water_y: f32,
    /// Active reach regime at this column.
    pub reach: ReachKind,
    /// Active braided gravel/shingle bar activity in `[0.0, 1.0]`.
    pub braid_activity: f32,
    /// True when this column sits on a concentrated flow-path knickpoint waterfall lip.
    pub is_waterfall_lip: bool,
    /// `true` if the column hit the zero-cost dry-upland early-out.
    pub is_dry_upland: bool,
}

/// Complete `16×16` chunk evaluation from [`HydroV21Engine`].
#[derive(Clone, Debug)]
pub struct ChunkHydroV21 {
    pub chunk_x: i32,
    pub chunk_z: i32,
    /// `true` if the entire chunk hit the dry-upland Tile-BVH early-out (exact F18 untouched).
    pub is_dry_upland: bool,
    /// Row-major (`lz * 16 + lx`) final terrain height.
    pub terrain_y: [f32; 256],
    /// Row-major (`lz * 16 + lx`) water surface height (`f32::NAN` when dry).
    pub water_y: [f32; 256],
    /// Row-major (`lz * 16 + lx`) original unmodified F18 terrain height.
    pub base_f18: [f32; 256],
    /// Row-major (`lz * 16 + lx`) reach classification.
    pub reach: [ReachKind; 256],
    /// Row-major (`lz * 16 + lx`) active braided gravel-bar activity in `[0.0, 1.0]`.
    pub braid_activity: [f32; 256],
    /// Row-major (`lz * 16 + lx`) flow-path knickpoint waterfall lip flag.
    pub is_waterfall_lip: [bool; 256],
}

const CHUNK_CACHE_SHARDS: usize = 16;
const CHUNK_CACHE_SLOTS_PER_SHARD: usize = 128;

#[inline]
fn chunk_cache_slot(cx: i32, cz: i32) -> (usize, usize) {
    let h = (cx as u32)
        .wrapping_mul(0x9e37_79b1)
        ^ (cz as u32).wrapping_mul(0x85eb_ca6b);
    let h = h ^ (h >> 16);
    let shard = (h as usize) & (CHUNK_CACHE_SHARDS - 1);
    let slot = ((h >> 4) as usize) & (CHUNK_CACHE_SLOTS_PER_SHARD - 1);
    (shard, slot)
}

/// Main Keenis Hydro v2.1 engine owning the Formula 18 field reference and the 2-level
/// hierarchical real-terrain flow router caches (L0 64 m macro + L1 4 m fine).
/// Thread-safe (`Send + Sync`).
pub struct HydroV21Engine {
    engine_id: u64,
    seed: u64,
    field: Arc<KeenisField>,
    config: Tier0Config,
    macro_cache: MacroTileCache,
    cache: SuperTileCache,
    braid_cache: Arc<BraidCorridorCache>,
    chunk_cache: [std::sync::Mutex<Vec<Option<((i32, i32), Arc<ChunkHydroV21>)>>>; CHUNK_CACHE_SHARDS],
    /// Own river phases of L1 tiles (cross-tile L1 river authority; pure values).
    local_cache: L1LocalCache,
    /// Resolved "a river leaves this L1 cell" answers (pure values).
    inflow_memo: std::sync::Mutex<std::collections::HashMap<(i64, i64), bool>>,
    /// F18 samples per 256 m block, shared by overlapping L1 windows (pure values).
    sample_cache: L1SampleCache,
}

impl HydroV21Engine {
    /// Creates a new `HydroV21Engine` with default [`Tier0Config`] and its own [`KeenisField`].
    #[must_use]
    pub fn new(seed: u64) -> Self {
        let field = KeenisField::shared(seed);
        Self::with_field(seed, field)
    }

    /// Creates a new `HydroV21Engine` sharing an existing [`KeenisField`].
    #[must_use]
    pub fn with_field(seed: u64, field: Arc<KeenisField>) -> Self {
        Self::with_config(seed, field, Tier0Config::default())
    }

    /// Creates a new `HydroV21Engine` with explicit [`Tier0Config`].
    #[must_use]
    pub fn with_config(seed: u64, field: Arc<KeenisField>, config: Tier0Config) -> Self {
        let macro_cache = MacroTileCache::new(L0_CACHE_CAPACITY);
        let cache = SuperTileCache::new(config.cache_capacity);
        let braid_cache = Arc::new(BraidCorridorCache::new(DEFAULT_BRAID_CACHE_CAP));
        let chunk_cache = std::array::from_fn(|_| {
            std::sync::Mutex::new(vec![None; CHUNK_CACHE_SLOTS_PER_SHARD])
        });
        Self {
            engine_id: NEXT_ENGINE_ID.fetch_add(1, Ordering::Relaxed),
            seed,
            field,
            config,
            macro_cache,
            cache,
            braid_cache,
            chunk_cache,
            local_cache: L1LocalCache::new(L1LocalCache::DEFAULT_CAPACITY),
            inflow_memo: std::sync::Mutex::new(std::collections::HashMap::new()),
            sample_cache: L1SampleCache::new(L1SampleCache::DEFAULT_CAPACITY),
        }
    }

    /// Returns the bounded LRU cache of solved Tier-1B Murray-Paola braidplain patches.
    #[inline]
    #[must_use]
    pub fn braid_cache(&self) -> &BraidCorridorCache {
        &self.braid_cache
    }

    /// Fast O(1) dry-upland check for a world-aligned box `[x0, x1] × [z0, z1]`, checking all
    /// super-tiles covering the box's corners.
    #[must_use]
    pub fn has_any_feature_in_box(&self, x0: i32, z0: i32, x1: i32, z1: i32) -> bool {
        let (tx_lo, tz_lo) = self.super_tile_coords(f64::from(x0), f64::from(z0));
        let (tx_hi, tz_hi) = self.super_tile_coords(f64::from(x1), f64::from(z1));
        let query_aabb = Aabb2::new(x0 as f32, z0 as f32, x1 as f32, z1 as f32);
        for tz in tz_lo..=tz_hi {
            for tx in tx_lo..=tx_hi {
                let st = self.super_tile(tx, tz);
                if st.bvh.has_any_in_aabb(query_aabb)
                    || st.dep_water.has_any_in_box(
                        f64::from(x0),
                        f64::from(z0),
                        f64::from(x1),
                        f64::from(z1),
                    )
                {
                    return true;
                }
            }
        }
        false
    }

    /// Returns the world-invariant standing water body ID at `(wx, wz)` from the unified
    /// Priority-Flood [`DepressionWaterField`] (covers mega-lakes, L1 lake masks, and all
    /// hydrated depressions).
    #[must_use]
    pub fn standing_water_id_at(&self, wx: f64, wz: f64, target_wz: f32) -> Option<u64> {
        self.super_tile_for_world(wx, wz)
            .dep_water
            .body_id_at(wx, wz, target_wz)
    }

    /// Returns `(body_id, rim_world_coords)` for the standing water body at `(wx, wz)` from the
    /// unified Priority-Flood [`DepressionWaterField`], where `rim_world_coords` are the 4 m
    /// perimeter rim cells immediately bordering the depression. Used by the voxelizer to compute
    /// a single world-invariant eroded-rim-safe integer water elevation per standing water body.
    #[must_use]
    pub fn standing_water_rim_at(
        &self,
        wx: f64,
        wz: f64,
        target_wz: f32,
    ) -> Option<(u64, Vec<(i32, i32)>)> {
        let st = self.super_tile_for_world(wx, wz);
        st.dep_water
            .body_rim_at(wx, wz, target_wz)
            .map(|(id, rim)| (id, rim.to_vec()))
    }

    /// Fast Tile-BVH pre-check: returns `false` if the `16×16` chunk (+4-block safety pad)
    /// overlaps zero Hydro v2.1 features (instant bit-exact F18 dry-upland early-out).
    #[must_use]

    pub fn has_any_feature_in_chunk(&self, chunk_x: i32, chunk_z: i32) -> bool {
        let x0 = chunk_x * 16;
        let z0 = chunk_z * 16;
        let st = self.super_tile_for_world(f64::from(x0) + 8.0, f64::from(z0) + 8.0);
        let query_aabb = Aabb2::new(
            (x0 - 4) as f32,
            (z0 - 4) as f32,
            (x0 + 20) as f32,
            (z0 + 20) as f32,
        );
        st.bvh.has_any_in_aabb(query_aabb)
            || st.dep_water.has_any_in_box(
                f64::from(x0 - 4),
                f64::from(z0 - 4),
                f64::from(x0 + 20),
                f64::from(z0 + 20),
            )
    }

    /// Evaluates 3D volumetric overhang waterfall cave / water curtain / plunge pool at `(wx, wy, wz)`.
    /// Returns [`WaterfallVoxelSample::default()`] immediately when no waterfall overlaps `(wx, wz)`.
    #[must_use]
    pub fn eval_waterfall_voxel_at(
        &self,
        wx: f64,
        wy: f64,
        wz: f64,
        f18_h: f32,
    ) -> WaterfallVoxelSample {
        let st = self.super_tile_for_world(wx, wz);
        let q = Aabb2::new(wx as f32 - 1.0, wz as f32 - 1.0, wx as f32 + 1.0, wz as f32 + 1.0);
        if !st.bvh.has_any_in_aabb(q) {
            return WaterfallVoxelSample::default();
        }
        let mut hits = Vec::with_capacity(8);
        st.bvh.query_aabb(q, &mut hits);
        let prims = st.bvh.primitives();
        let mut best = WaterfallVoxelSample::default();
        for &pi in &hits {
            if let BvhPrimitive::Waterfall { idx } = prims[pi] {
                let s = waterfalls::eval_waterfall_voxel(&st.waterfalls[idx as usize], wx, wy, wz, f18_h);
                if s.is_cave_air || s.is_water_curtain || s.is_plunge_water {
                    best.is_cave_air |= s.is_cave_air;
                    best.is_water_curtain |= s.is_water_curtain;
                    best.is_plunge_water |= s.is_plunge_water;
                    best.caprock_thickness = best.caprock_thickness.max(s.caprock_thickness);
                }
            }
        }
        best
    }

    /// Returns `true` if world column `(wx, wz)` falls inside any emergent knickpoint waterfall's
    /// lip (`<= 8` blocks), recessed rocky amphitheater, or plunge-pool rim tree-clearance zone.
    #[must_use]
    pub fn is_near_waterfall_lip(&self, wx: f64, wz: f64) -> bool {
        let st = self.super_tile_for_world(wx, wz);
        let q = Aabb2::new(wx as f32 - 1.0, wz as f32 - 1.0, wx as f32 + 1.0, wz as f32 + 1.0);
        if !st.bvh.has_any_in_aabb(q) {
            return false;
        }
        let mut hits = Vec::with_capacity(8);
        st.bvh.query_aabb(q, &mut hits);
        let prims = st.bvh.primitives();
        for &pi in &hits {
            if let BvhPrimitive::Waterfall { idx } = prims[pi]
                && waterfalls::is_in_waterfall_tree_clearance(
                    &st.waterfalls[idx as usize],
                    wx,
                    wz,
                )
            {
                return true;
            }
        }
        false
    }

    /// Evaluates 3D subterranean karst cave river conduit `(is_cave_air, is_cave_water)` at `(wx, wy, wz)`.
    #[inline]
    #[must_use]
    pub fn eval_karst_cave_river_at(&self, wx: f64, wy: f64, wz: f64, f18_h: f32) -> (bool, bool) {
        karst_springs::eval_karst_cave_river(wx, wy, wz, f18_h, self.seed)
    }

    /// Collects all unique [`CenoteSpec`]s whose BVH AABB overlaps chunk `(chunk_x, chunk_z)`,
    /// checking all super-tiles covering the chunk's corners so border-straddling cenotes are
    /// never clipped on one side. Returns an empty `Vec` immediately on non-cenote chunks.
    #[must_use]
    pub fn cenotes_in_chunk(&self, chunk_x: i32, chunk_z: i32) -> Vec<CenoteSpec> {
        let x0 = chunk_x * 16;
        let z0 = chunk_z * 16;
        let q = Aabb2::new(x0 as f32, z0 as f32, (x0 + 16) as f32, (z0 + 16) as f32);
        let (tx_lo, tz_lo) = self.super_tile_coords(f64::from(x0), f64::from(z0));
        let (tx_hi, tz_hi) = self.super_tile_coords(f64::from(x0 + 15), f64::from(z0 + 15));
        let mut hits = Vec::new();
        let mut out: Vec<CenoteSpec> = Vec::new();
        for tz in tz_lo..=tz_hi {
            for tx in tx_lo..=tx_hi {
                let st = self.super_tile(tx, tz);
                if !st.bvh.has_any_in_aabb(q) {
                    continue;
                }
                hits.clear();
                st.bvh.query_aabb(q, &mut hits);
                let prims = st.bvh.primitives();
                for &pi in &hits {
                    if let BvhPrimitive::Cenote { idx } = prims[pi] {
                        let cn = &st.cenotes[idx as usize];
                        if !out.iter().any(|existing| existing.id == cn.id) {
                            out.push(cn.clone());
                        }
                    }
                }
            }
        }
        out
    }

    /// Evaluates 3D collapsed karst cenote voxel classification at `(wx, wy, wz)`.
    /// Returns [`CenoteVoxelSample::default()`] immediately when no cenote overlaps `(wx, wz)`.
    #[must_use]
    pub fn eval_cenote_voxel_at(
        &self,
        wx: f64,
        wy: f64,
        wz: f64,
        f18_h: f32,
    ) -> CenoteVoxelSample {
        let st = self.super_tile_for_world(wx, wz);
        let q = Aabb2::new(wx as f32 - 1.0, wz as f32 - 1.0, wx as f32 + 1.0, wz as f32 + 1.0);
        if !st.bvh.has_any_in_aabb(q) {
            return CenoteVoxelSample::default();
        }
        let mut hits = Vec::with_capacity(8);
        st.bvh.query_aabb(q, &mut hits);
        let prims = st.bvh.primitives();
        for &pi in &hits {
            if let BvhPrimitive::Cenote { idx } = prims[pi] {
                let s = karst_springs::eval_cenote_voxel(
                    &st.cenotes[idx as usize],
                    wx,
                    wy,
                    wz,
                    f18_h,
                );
                if s.kind != CenoteVoxelKind::None {
                    return s;
                }
            }
        }
        CenoteVoxelSample::default()
    }

    #[inline]
    #[must_use]
    pub const fn seed(&self) -> u64 {
        self.seed
    }

    #[inline]
    #[must_use]
    pub fn field(&self) -> &KeenisField {
        &self.field
    }

    #[inline]
    #[must_use]
    pub const fn config(&self) -> Tier0Config {
        self.config
    }

    /// Returns the super-tile integer coordinates `(tile_x, tile_z)` containing `(wx, wz)`.
    #[inline]
    #[must_use]
    pub fn super_tile_coords(&self, wx: f64, wz: f64) -> (i32, i32) {
        let tx = (wx / self.config.super_tile_size).floor() as i32;
        let tz = (wz / self.config.super_tile_size).floor() as i32;
        (tx, tz)
    }

    /// Fetches or builds the cached Level-0 [`MacroBasinTile`] (`4096 × 4096 m` core, `64 m`
    /// grid) for `(l0_tx, l0_tz)` using TLS + LRU (`32` entries).
    #[must_use]
    pub fn macro_tile(&self, l0_tx: i32, l0_tz: i32) -> Arc<MacroBasinTile> {
        let eid = self.engine_id;
        let slot_ix = (((l0_tx as u32).wrapping_mul(0x9e37_79b1)
            ^ (l0_tz as u32).wrapping_mul(0x85eb_ca6b)) as usize)
            & (L0_TLS_SLOTS - 1);
        let tls_hit = L0_TLS.with(|cell| {
            let arr = cell.borrow();
            if let Some(ref e) = arr[slot_ix] {
                if e.engine_id == eid && e.tx == l0_tx && e.tz == l0_tz {
                    return Some(Arc::clone(&e.tile));
                }
            }
            None
        });
        if let Some(tile) = tls_hit {
            return tile;
        }
        let tile = self.macro_cache.get_or_build(l0_tx, l0_tz, || {
            build_macro_basin_tile(
                &self.field,
                l0_tx,
                l0_tz,
                self.seed,
                self.config.sea_level,
                self.config.q_river_threshold,
            )
        });
        L0_TLS.with(|cell| {
            let mut arr = cell.borrow_mut();
            arr[slot_ix] = Some(L0TlsEntry {
                engine_id: eid,
                tx: l0_tx,
                tz: l0_tz,
                tile: Arc::clone(&tile),
            });
        });
        tile
    }

    /// Fetches or builds the cached Level-1 fine routing tile ([`SuperTileGraph`], `512 × 512 m`
    /// core, `4 m` grid on wet tiles) for `(tile_x, tile_z)` using TLS + LRU (`96` entries).
    #[must_use]
    pub fn super_tile(&self, tile_x: i32, tile_z: i32) -> Arc<SuperTileGraph> {
        let eid = self.engine_id;
        let slot_ix = (((tile_x as u32).wrapping_mul(0x9e37_79b1)
            ^ (tile_z as u32).wrapping_mul(0x85eb_ca6b)) as usize)
            & (ST_L1_SLOTS - 1);
        let l1_hit = ST_L1.with(|cell| {
            let arr = cell.borrow();
            if let Some(ref e) = arr[slot_ix] {
                if e.engine_id == eid && e.tx == tile_x && e.tz == tile_z {
                    return Some(Arc::clone(&e.graph));
                }
            }
            None
        });
        if let Some(st) = l1_hit {
            return st;
        }
        let st = self.cache.get_or_build(tile_x, tile_z, || {
            build_fine_route_tile(
                &self.field,
                tile_x,
                tile_z,
                self.seed,
                self.config,
                |l0x, l0z| self.macro_tile(l0x, l0z),
                Some(self),
                Some(&self.sample_cache),
            )
            .graph
            .expect("an L1 build with an authority returns its graph")
        });
        ST_L1.with(|cell| {
            let mut arr = cell.borrow_mut();
            arr[slot_ix] = Some(StL1Entry {
                engine_id: eid,
                tx: tile_x,
                tz: tile_z,
                graph: Arc::clone(&st),
            });
        });
        st
    }

    /// Fetches or builds the cached Tier-0 [`SuperTileGraph`] containing world coordinate `(wx, wz)`.
    #[must_use]
    pub fn super_tile_for_world(&self, wx: f64, wz: f64) -> Arc<SuperTileGraph> {
        let (tx, tz) = self.super_tile_coords(wx, wz);
        self.super_tile(tx, tz)
    }

    /// Evaluates a single world column `(wx, wz)` with dry-upland BVH early-out.
    #[must_use]
    pub fn sample_column(&self, wx: f64, wz: f64) -> HydroV21Column {
        let hooks = EngineHooks {
            braid_cache: &self.braid_cache,
        };
        self.sample_column_with_hooks(wx, wz, &hooks)
    }

    /// Evaluates a single world column `(wx, wz)` using custom Wave-2 specialist hooks.
    #[must_use]
    pub fn sample_column_with_hooks(
        &self,
        wx: f64,
        wz: f64,
        hooks: &dyn HydroV21Hooks,
    ) -> HydroV21Column {
        let st = self.super_tile_for_world(wx, wz);
        self.sample_column_in_graph(&st, wx, wz, hooks)
    }

    /// Evaluates world column `(wx, wz)` with L1 tile `(tile_x, tile_z)`'s graph instead of the
    /// tile that owns the column. Seam-invariance oracle: within `32 m` of that tile's core the
    /// result must be bit-identical to [`Self::sample_column`] (no per-tile decision at a seam).
    #[must_use]
    pub fn sample_column_with_tile(&self, wx: f64, wz: f64, tile_x: i32, tile_z: i32) -> HydroV21Column {
        let hooks = EngineHooks {
            braid_cache: &self.braid_cache,
        };
        let st = self.super_tile(tile_x, tile_z);
        self.sample_column_in_graph(&st, wx, wz, &hooks)
    }

    fn sample_column_in_graph(
        &self,
        st: &SuperTileGraph,
        wx: f64,
        wz: f64,
        hooks: &dyn HydroV21Hooks,
    ) -> HydroV21Column {
        let base = self.field.sample_column(wx, wz);
        let q = Aabb2::new(wx as f32 - 1.0, wz as f32 - 1.0, wx as f32 + 1.0, wz as f32 + 1.0);
        if !st.bvh.has_any_in_aabb(q) && !st.dep_water.has_any_in_box(wx - 1.0, wz - 1.0, wx + 1.0, wz + 1.0) {
            return HydroV21Column {
                base,
                terrain_y: base.height,
                water_y: if base.height < SEA_LEVEL as f32 {
                    SEA_LEVEL as f32
                } else {
                    f32::NAN
                },
                reach: ReachKind::None,
                braid_activity: 0.0,
                is_waterfall_lip: false,
                is_dry_upland: true,
            };
        }

        let mut hits = Vec::with_capacity(16);
        st.bvh.query_aabb(q, &mut hits);
        let hardness = tier0_macro_grid::column_to_macro(&base).2 as f32;
        let (t, w, reach, _is_lake, _lake_spill, braid_activity, is_waterfall_lip) =
            eval_point_from_hits_with_hardness(st, &hits, wx, wz, base.height, hardness, hooks);

        HydroV21Column {
            base,
            terrain_y: t,
            water_y: w,
            reach,
            braid_activity,
            is_waterfall_lip,
            is_dry_upland: false,
        }
    }

    /// Evaluates a single world column `(wx, wz)` with dry-upland BVH early-out, using
    /// `KeenisField::sample_surface_only` (for coarse `KeenisErosion` meso/fine grids).
    /// Matches `eval_chunk_16x16_cached` bit-for-bit on feature-touched chunks.
    #[must_use]
    pub(crate) fn sample_column_surface_only(&self, wx: f64, wz: f64) -> HydroV21Column {
        let base = self.field.sample_surface_only(wx, wz);
        let xi = wx.floor() as i32;
        let zi = wz.floor() as i32;
        let cx = xi.div_euclid(16);
        let cz = zi.div_euclid(16);
        if !self.has_any_feature_in_chunk(cx, cz) {
            return HydroV21Column {
                base,
                terrain_y: base.height,
                water_y: if base.height < SEA_LEVEL as f32 {
                    SEA_LEVEL as f32
                } else {
                    f32::NAN
                },
                reach: ReachKind::None,
                braid_activity: 0.0,
                is_waterfall_lip: false,
                is_dry_upland: true,
            };
        }

        let ch = self.eval_chunk_16x16_cached(cx, cz, None);
        let lx = xi.rem_euclid(16) as usize;
        let lz = zi.rem_euclid(16) as usize;
        let idx = lz * 16 + lx;

        HydroV21Column {
            base,
            terrain_y: ch.terrain_y[idx],
            water_y: ch.water_y[idx],
            reach: ch.reach[idx],
            braid_activity: ch.braid_activity[idx],
            is_waterfall_lip: ch.is_waterfall_lip[idx],
            is_dry_upland: ch.is_dry_upland,
        }
    }

    /// Evaluates a full `16×16` chunk with Tile-BVH dry-upland early-out and Tier-2 safety
    /// projection.
    #[must_use]
    pub fn eval_chunk_16x16(&self, chunk_x: i32, chunk_z: i32) -> ChunkHydroV21 {
        self.eval_chunk_16x16_with_field(chunk_x, chunk_z, None)
    }

    /// Evaluates (or fetches from the bounded 2048-chunk sharded cache) a full `16×16` chunk,
    /// reusing precomputed `field_cols` for the `16×16` interior on a cache miss.
    #[must_use]
    pub fn eval_chunk_16x16_cached(
        &self,
        chunk_x: i32,
        chunk_z: i32,
        field_cols: Option<&[Column; 256]>,
    ) -> Arc<ChunkHydroV21> {
        let (shard, slot) = chunk_cache_slot(chunk_x, chunk_z);
        {
            let guard = self.chunk_cache[shard]
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if let Some(((kx, kz), ref ch)) = guard[slot] {
                if kx == chunk_x && kz == chunk_z {
                    return Arc::clone(ch);
                }
            }
        }
        let built = Arc::new(self.eval_chunk_16x16_with_field(chunk_x, chunk_z, field_cols));
        {
            let mut guard = self.chunk_cache[shard]
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            guard[slot] = Some(((chunk_x, chunk_z), Arc::clone(&built)));
        }
        built
    }

    /// Evaluates a full `16×16` chunk, reusing precomputed `field_cols` for the `16×16` interior
    /// to avoid double-sampling `KeenisField::sample_column`.
    #[must_use]
    pub fn eval_chunk_16x16_with_field(
        &self,
        chunk_x: i32,
        chunk_z: i32,
        field_cols: Option<&[Column; 256]>,
    ) -> ChunkHydroV21 {
        let hooks = EngineHooks {
            braid_cache: &self.braid_cache,
        };
        self.eval_chunk_16x16_with_hooks_and_field(chunk_x, chunk_z, &hooks, field_cols)
    }

    /// Evaluates a full `16×16` chunk using custom Wave-2 specialist hooks.
    #[must_use]
    pub fn eval_chunk_16x16_with_hooks(
        &self,
        chunk_x: i32,
        chunk_z: i32,
        hooks: &dyn HydroV21Hooks,
    ) -> ChunkHydroV21 {
        self.eval_chunk_16x16_with_hooks_and_field(chunk_x, chunk_z, hooks, None)
    }

    /// Evaluates a full `16×16` chunk using custom Wave-2 specialist hooks and optional precomputed
    /// interior `field_cols`.
    #[must_use]
    pub fn eval_chunk_16x16_with_hooks_and_field(
        &self,
        chunk_x: i32,
        chunk_z: i32,
        hooks: &dyn HydroV21Hooks,
        field_cols: Option<&[Column; 256]>,
    ) -> ChunkHydroV21 {
        let x0 = chunk_x * 16;
        let z0 = chunk_z * 16;
        let cx_world = f64::from(x0) + 8.0;
        let cz_world = f64::from(z0) + 8.0;
        let st = self.super_tile_for_world(cx_world, cz_world);

        const PAD: i32 = 4;
        const SIDE: usize = 16 + 2 * (PAD as usize);
        const N_PAD: usize = SIDE * SIDE;

        let query_aabb = Aabb2::new(
            (x0 - PAD) as f32,
            (z0 - PAD) as f32,
            (x0 + 16 + PAD) as f32,
            (z0 + 16 + PAD) as f32,
        );

        // Zero-allocation dry-upland early-out: exact bit-for-bit F18 preserved!
        if !st.bvh.has_any_in_aabb(query_aabb)
            && !st.dep_water.has_any_in_box(
                f64::from(x0 - PAD),
                f64::from(z0 - PAD),
                f64::from(x0 + 16 + PAD),
                f64::from(z0 + 16 + PAD),
            )
        {
            let mut terrain_y = [0.0f32; 256];
            let mut water_y = [f32::NAN; 256];
            let mut base_f18 = [0.0f32; 256];
            let sea = self.config.sea_level as f32;
            for lz in 0..16 {
                let wz = f64::from(z0 + lz as i32);
                for lx in 0..16 {
                    let idx = lz * 16 + lx;
                    let h = if let Some(fc) = field_cols {
                        fc[idx].height
                    } else {
                        let wx = f64::from(x0 + lx as i32);
                        self.field.sample_column(wx, wz).height
                    };
                    base_f18[idx] = h;
                    terrain_y[idx] = h;
                    if h < sea {
                        water_y[idx] = sea;
                    }
                }
            }
            return ChunkHydroV21 {
                chunk_x,
                chunk_z,
                is_dry_upland: true,
                terrain_y,
                water_y,
                base_f18,
                reach: [ReachKind::None; 256],
                braid_activity: [0.0; 256],
                is_waterfall_lip: [false; 256],
            };
        }

        let mut hits = Vec::with_capacity(32);
        st.bvh.query_aabb(query_aabb, &mut hits);

        let mut pad_t = [0.0f32; N_PAD];
        let mut pad_w = [f32::NAN; N_PAD];
        let mut pad_f18 = [0.0f32; N_PAD];
        let mut pad_spill = [f32::NAN; N_PAD];
        let mut pad_reach = [ReachKind::None; N_PAD];
        let mut pad_braid_act = [0.0f32; N_PAD];
        let mut pad_wf_lip = [false; N_PAD];

        let pad_u = PAD as usize;
        if let Some(fc) = field_cols {
            for r in 0..SIDE {
                let wz = f64::from(z0 - PAD + r as i32);
                let in_z = r >= pad_u && r < pad_u + 16;
                for c in 0..SIDE {
                    let wx = f64::from(x0 - PAD + c as i32);
                    let base_col = if in_z && c >= pad_u && c < pad_u + 16 {
                        fc[(r - pad_u) * 16 + (c - pad_u)]
                    } else {
                        self.field.sample_surface_only(wx, wz)
                    };
                    let base_h = base_col.height;
                    let hardness = tier0_macro_grid::column_to_macro(&base_col).2 as f32;
                    let (t, w, reach, _is_lk, lk_sp, b_act, wf_lip) =
                        eval_point_from_hits_with_hardness(
                            &st, &hits, wx, wz, base_h, hardness, hooks,
                        );
                    let idx = r * SIDE + c;
                    pad_f18[idx] = base_h;
                    pad_t[idx] = t;
                    pad_w[idx] = w;
                    pad_reach[idx] = reach;
                    pad_spill[idx] = lk_sp;
                    pad_braid_act[idx] = b_act;
                    pad_wf_lip[idx] = wf_lip;
                }
            }
        } else {
            let mut pad_cols = [Column::default(); N_PAD];
            let mut tile_buf = [Column::default(); 256];
            for tz in (0..SIDE).step_by(16) {
                let h = (SIDE - tz).min(16);
                for tx in (0..SIDE).step_by(16) {
                    let w = (SIDE - tx).min(16);
                    self.field.sample_rect_strided_inner::<true>(
                        x0 - PAD + tx as i32,
                        z0 - PAD + tz as i32,
                        1,
                        w,
                        h,
                        &mut tile_buf[..w * h],
                    );
                    for dz in 0..h {
                        let dst = (tz + dz) * SIDE + tx;
                        let src = dz * w;
                        pad_cols[dst..dst + w].copy_from_slice(&tile_buf[src..src + w]);
                    }
                }
            }
            for r in 0..SIDE {
                let wz = f64::from(z0 - PAD + r as i32);
                for c in 0..SIDE {
                    let idx = r * SIDE + c;
                    let wx = f64::from(x0 - PAD + c as i32);
                    let base_h = pad_cols[idx].height;
                    let hardness = tier0_macro_grid::column_to_macro(&pad_cols[idx]).2 as f32;
                    let (t, w, reach, _is_lk, lk_sp, b_act, wf_lip) =
                        eval_point_from_hits_with_hardness(
                            &st, &hits, wx, wz, base_h, hardness, hooks,
                        );
                    pad_f18[idx] = base_h;
                    pad_t[idx] = t;
                    pad_w[idx] = w;
                    pad_reach[idx] = reach;
                    pad_spill[idx] = lk_sp;
                    pad_braid_act[idx] = b_act;
                    pad_wf_lip[idx] = wf_lip;
                }
            }
        }

        // Flat standing water is the water the column API calls a lake (`ReachKind::Lake`), so
        // the projection, its output below and `v21_to_hydro_column` share one wet test.
        let mut pad_flat = [false; N_PAD];
        for (f, r) in pad_flat.iter_mut().zip(pad_reach.iter()) {
            *f = *r == ReachKind::Lake;
        }
        project_chunk_safety_with_reach(
            &mut pad_t,
            &mut pad_w,
            &pad_f18,
            &pad_flat,
            &pad_spill,
            Some(&mut pad_reach),
            SIDE,
            SIDE,
            self.config.sea_level as f32,
        );

        let mut terrain_y = [0.0f32; 256];
        let mut water_y = [f32::NAN; 256];
        let mut base_f18 = [0.0f32; 256];
        let mut reach = [ReachKind::None; 256];
        let mut braid_activity = [0.0f32; 256];
        let mut is_waterfall_lip = [false; 256];

        for lz in 0..16 {
            let pr = lz + PAD as usize;
            for lx in 0..16 {
                let pc = lx + PAD as usize;
                let pidx = pr * SIDE + pc;
                let idx = lz * 16 + lx;
                terrain_y[idx] = pad_t[pidx];
                base_f18[idx] = pad_f18[pidx];
                reach[idx] = pad_reach[pidx];
                braid_activity[idx] = pad_braid_act[pidx];
                // Convert dry water_y == terrain_y back to NaN for clean column API
                let wet = safety::is_wet_column(
                    pad_t[pidx],
                    pad_w[pidx],
                    pad_reach[pidx] == ReachKind::Lake,
                );
                water_y[idx] = if wet { pad_w[pidx] } else { f32::NAN };
                is_waterfall_lip[idx] = wet && pad_wf_lip[pidx];
            }
        }

        ChunkHydroV21 {
            chunk_x,
            chunk_z,
            is_dry_upland: false,
            terrain_y,
            water_y,
            base_f18,
            reach,
            braid_activity,
            is_waterfall_lip,
        }
    }
}

#[inline]
fn smoothstep_f32(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0).max(1e-6)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Computes the smooth interpolated signed bend turn at `(seg_idx, u)` along `st.chains[chain_idx]`.
/// Positive when the polyline bends toward its `+side_cross` side (`vx * (fz - z0) - vz * (fx - x0) > 0`).
#[inline]
fn eval_chain_bend_turn(st: &SuperTileGraph, chain_idx: u32, seg_idx: u32, u: f32) -> f32 {
    let Some(ch) = st.chains.get(chain_idx as usize) else {
        return 0.0;
    };
    let m = ch.pts_x.len();
    if m < 3 {
        return 0.0;
    }
    let vertex_turn = |k: usize| -> f32 {
        if k == 0 || k + 1 >= m {
            return 0.0;
        }
        let ax = ch.pts_x[k] - ch.pts_x[k - 1];
        let az = ch.pts_z[k] - ch.pts_z[k - 1];
        let bx = ch.pts_x[k + 1] - ch.pts_x[k];
        let bz = ch.pts_z[k + 1] - ch.pts_z[k];
        let la = ax.hypot(az);
        let lb = bx.hypot(bz);
        if la < 1e-4 || lb < 1e-4 {
            return 0.0;
        }
        ((ax * bz - az * bx) / (la * lb)) as f32
    };
    let s = seg_idx as usize;
    let t0 = vertex_turn(s);
    let t1 = vertex_turn(s + 1);
    t0 * (1.0 - u) + t1 * u
}

/// Evaluates all BVH primitives overlapping `(wx, wz)` against the base F18 height.
///
/// Uses a two-pass exact closest-segment polyline SDF for `RiverSegment` hits so overlapping
/// capsules never stamp upstream bank rings or flat endcap water discs across downstream channels.
#[cfg(test)]
fn eval_point_from_hits(
    st: &SuperTileGraph,
    hits: &[usize],
    wx: f64,
    wz: f64,
    base_h: f32,
    hooks: &dyn HydroV21Hooks,
) -> (f32, f32, ReachKind, bool, f32, f32) {
    let (t, w, r, lk, sp, ba, _) =
        eval_point_from_hits_with_hardness(st, hits, wx, wz, base_h, 0.50, hooks);
    (t, w, r, lk, sp, ba)
}

fn eval_point_from_hits_with_hardness(
    st: &SuperTileGraph,
    hits: &[usize],
    wx: f64,
    wz: f64,
    base_h: f32,
    hardness: f32,
    hooks: &dyn HydroV21Hooks,
) -> (f32, f32, ReachKind, bool, f32, f32, bool) {
    let sea = st.config.sea_level as f32;
    let mut t = base_h;
    let mut w = f32::NAN;
    let mut best_reach = ReachKind::None;
    let mut is_lake = false;
    let mut lake_spill = f32::NAN;
    let mut is_waterfall_lip = false;

    let prims = st.bvh.primitives();
    let fx = wx as f32;
    let fz = wz as f32;

    // -------------------------------------------------------------------------
    // Pre-pass: Evaluate BraidCorridor and DeltaMouth hits so single-thread
    // RiverSegment carving is smoothly suppressed inside braids and deltas,
    // and stray lakes/cenotes/wetlands are suppressed inside delta fans.
    // -------------------------------------------------------------------------
    let mut max_braid_alpha = 0.0f32;
    // Largest alpha among braid samples that hold water here (rule 4: the braid owns only the
    // columns it wets; everywhere else in the corridor the chain keeps its own channel).
    let mut max_wet_braid_alpha = 0.0f32;
    let mut braid_wet = false;
    let mut braid_t_delta = 0.0f32;
    let mut braid_water_y = f32::NAN;
    let mut braid_best_alpha = 0.0f32;
    let mut braid_raw_activity = 0.0f32;

    let mut max_delta_alpha = 0.0f32;
    let mut in_delta_fan = false;
    let mut best_delta: Option<DeltaSample> = None;
    let mut best_delta_key: (u64, u64) = (u64::MAX, u64::MAX);
    let mut second_delta: Option<DeltaSample> = None;
    let mut second_delta_key: (u64, u64) = (u64::MAX, u64::MAX);

    for &pi in hits {
        match prims[pi] {
            BvhPrimitive::BraidCorridor { idx } => {
                let br = &st.braids[idx as usize];
                let bs = hooks.eval_braid(br, wx, wz, base_h);
                if bs.alpha > 0.0 {
                    max_braid_alpha = max_braid_alpha.max(bs.alpha);
                    if bs.is_wet {
                        max_wet_braid_alpha = max_wet_braid_alpha.max(bs.alpha);
                    }
                    if bs.alpha >= braid_best_alpha {
                        braid_best_alpha = bs.alpha;
                        braid_t_delta = bs.bed_delta; // already scaled by alpha in BraidCorridorPatch::sample
                        braid_wet = bs.is_wet;
                        braid_water_y = bs.water_y;
                        braid_raw_activity = bs.braid_activity;
                    }
                }
            }
            BvhPrimitive::DeltaMouth { idx } => {
                let m = &st.mouths[idx as usize];
                if !m.is_delta {
                    continue;
                }
                let fan_r = m.spec.fan_radius_u.max(m.spec.fan_radius_v) * 1.35;
                if (wx - m.spec.world_x).hypot(wz - m.spec.world_z) < fan_r {
                    in_delta_fan = true;
                }
                let ds = hooks.eval_delta(&m.spec, wx, wz, base_h);
                if ds.is_active && ds.shelf_alpha > 0.0 {
                    let key = (m.spec.world_x.to_bits(), m.spec.world_z.to_bits());
                    let better_than_best = match best_delta {
                        None => true,
                        Some(b) => {
                            ds.shelf_alpha > b.shelf_alpha
                                || (ds.shelf_alpha == b.shelf_alpha && key < best_delta_key)
                        }
                    };
                    if better_than_best {
                        second_delta = best_delta;
                        second_delta_key = best_delta_key;
                        best_delta = Some(ds);
                        best_delta_key = key;
                        max_delta_alpha = ds.shelf_alpha;
                    } else {
                        let better_than_second = match second_delta {
                            None => true,
                            Some(s) => {
                                ds.shelf_alpha > s.shelf_alpha
                                    || (ds.shelf_alpha == s.shelf_alpha && key < second_delta_key)
                            }
                        };
                        if better_than_second {
                            second_delta = Some(ds);
                            second_delta_key = key;
                        }
                    }
                }
            }
            _ => {}
        }
    }
    // Smoothly suppress overlapping secondary delta mouths: full dominance when the primary
    // leads by >= 0.22 in shelf_alpha, and a C^1 symmetric blend across the narrow overlap seam
    // so two adjacent mouths never flicker or create speckled rings.
    if let (Some(d1), Some(d2)) = (best_delta, second_delta) {
        let margin = (d1.shelf_alpha - d2.shelf_alpha).max(0.0);
        let dom = (margin / 0.28).clamp(0.0, 1.0);
        let w1 = 0.5 + 0.5 * dom;
        let w2 = 0.5 - 0.5 * dom;
        if w2 > 1e-4 {
            let blended = DeltaSample {
                delta_elev: d1.delta_elev * w1 + d2.delta_elev * w2,
                water_prob: d1.water_prob * w1 + d2.water_prob * w2,
                water_y: d1.water_y * w1 + d2.water_y * w2,
                shelf_alpha: d1.shelf_alpha * w1 + d2.shelf_alpha * w2,
                is_active: true,
            };
            max_delta_alpha = blended.shelf_alpha;
            best_delta = Some(blended);
        }
    }
    // Smoothly suppress single-thread RiverSegment inside active braid corridor cores,
    // inside WET coastal-elevation DeltaMouth distributaries (never where the delta is a dry
    // sandbar lobe that would dam an incoming river mouth like spot2!), and once clearly
    // underwater offshore (`sea - 1.75 .. sea - 0.85`, i.e., `61.25 .. 62.15`) so rivers carve
    // cleanly through ALL dry beach dunes (`solid_y >= 62` down to `f18 ~ 61.7`) into open sea
    // while never projecting straight underwater trenches into shallow ocean seabeds (`spot5`).
    // The single thread fades out only under braid water. On the corridor's dry bars and margins
    // the chain keeps its channel and water (rule 4: "a column the chain already wets keeps the
    // chain's value"), so a river or tributary entering a corridor reaches the braid's water
    // instead of ending at its dry margin (p5-fix, spots 1, 3 and 12).
    let braid_fade = if max_wet_braid_alpha > 0.0 {
        1.0 - smoothstep_f32(0.15, 0.85, max_wet_braid_alpha)
    } else {
        1.0
    };
    let delta_wet_t = best_delta.map_or(0.0, |ds| smoothstep_f32(0.36, 0.56, ds.water_prob));
    let delta_elev_w = 1.0 - smoothstep_f32(sea + 1.5, sea + 5.0, base_h);
    let delta_fade = if max_delta_alpha > 0.08 {
        1.0 - delta_elev_w * delta_wet_t * smoothstep_f32(0.08, 0.42, max_delta_alpha)
    } else {
        1.0
    };
    let coast_fade_n = 0.22 * crate::hash::value2(st.seed, 725, wx / 24.0, wz / 24.0);
    let ocean_fade = smoothstep_f32(sea - 2.00 + coast_fade_n, sea - 1.10 + coast_fade_n, base_h);
    let delta_shore_fade = if max_delta_alpha > 0.12 {
        let fade_if_wet = smoothstep_f32(sea - 0.65, sea + 0.35, base_h);
        1.0 - delta_wet_t * (1.0 - fade_if_wet)
    } else {
        1.0
    };
    let river_weight = braid_fade * delta_fade * ocean_fade * delta_shore_fade;

    // -------------------------------------------------------------------------
    // Unified Barnes Priority-Flood Water-Level Field W_pf (ALL Hydrated Depressions,
    // NO area threshold) + LakeMask / Oxbow LakeBasin & Cenotes.
    // Suppressed inside any DeltaMouth fan radius (* 1.35).
    // -------------------------------------------------------------------------
    if !in_delta_fan {
        if let Some(w_pf) = st.dep_water.sample_flat_water(wx, wz, base_h) {
            w = if w.is_finite() { w.max(w_pf) } else { w_pf };
            is_lake = true;
            lake_spill = w_pf;
            best_reach = ReachKind::Lake;
        }
        for &pi in hits {
            match prims[pi] {
                BvhPrimitive::LakeMask { idx } => {
                    let lm = st.bvh.lake_mask(idx as usize);
                    let s = hooks.eval_lake_mask(lm, wx, wz, base_h);
                    if s.is_wet {
                        t = t.min(s.bed_y);
                        w = if w.is_finite() { w.max(s.water_y) } else { s.water_y };
                        is_lake = true;
                        lake_spill = s.water_y;
                        best_reach = ReachKind::Lake;
                    }
                }
                BvhPrimitive::LakeBasin { idx } => {
                    let lk = &st.lakes[idx as usize];
                    let s = hooks.eval_lake(lk, wx, wz, base_h);
                    if s.is_wet {
                        t = t.min(s.bed_y);
                        w = if w.is_finite() { w.max(s.water_y) } else { s.water_y };
                        is_lake = true;
                        lake_spill = s.water_y;
                        best_reach = ReachKind::Lake;
                    } else if s.alpha > 0.0 && s.bed_y < base_h {
                        t = t.min(s.bed_y);
                    }
                }
                BvhPrimitive::Cenote { idx } => {
                    if max_braid_alpha > 0.05 {
                        continue;
                    }
                    let cn = &st.cenotes[idx as usize];
                    let ks = hooks.eval_cenote(cn, wx, wz, base_h);
                    if ks.is_wet || ks.bed_delta.abs() > 1e-4 {
                        t = t.min(base_h + ks.bed_delta);
                        if ks.is_wet {
                            w = if w.is_finite() {
                                w.max(ks.water_y)
                            } else {
                                ks.water_y
                            };
                            is_lake = true;
                            lake_spill = ks.water_y;
                            best_reach = ReachKind::Lake;
                        }
                    }
                }
                _ => {}
            }
        }
    }

    // -------------------------------------------------------------------------
    // RiverSegment Two-Pass Exact Closest-Segment Polyline SDF
    // Pass 1: Find closest segment by signed channel margin (dist - half_width),
    //         tie-breaking by smaller dist, then lower wy at confluences.
    // -------------------------------------------------------------------------
    let mut found_seg = false;
    let mut best_margin = f32::INFINITY;
    let mut best_dist = f32::INFINITY;
    let mut best_hw = 0.0f32;
    let mut best_vw = 0.0f32;
    let mut best_max_vw = 0.0f32;
    let mut best_wy = f32::INFINITY;
    let mut best_dp = 0.0f32;
    let mut best_u = 0.0f32;
    let mut best_seg_slope = 0.0f32;
    let mut best_seg_reach = ReachKind::None;
    let mut best_chain_idx = 0u32;
    let mut best_seg_idx = 0u32;
    let mut best_signed_side = 0.0f32;
    let mut best_geom = (u32::MAX, u32::MAX, u32::MAX, u32::MAX);
    let mut any_in_chan = false;
    let mut min_chan_wy1 = f32::INFINITY;
    let mut min_chan_id1 = u32::MAX;
    let mut min_chan_wy2 = f32::INFINITY;
    let mut min_chan_id2 = u32::MAX;

    // Organic bank-width micro-perturbation: ±15% inland -> ±22% near sea level
    // so coastal riverbanks curve naturally and never look like straight canals.
    let bank_noise = 0.65 * crate::hash::value2(st.seed, 717, wx / 26.0, wz / 26.0)
        + 0.35 * crate::hash::value2(st.seed, 718, wx / 12.0, wz / 12.0);
    let coastal_bank_t = 1.0 - smoothstep_f32(sea + 1.0, sea + 10.0, base_h);
    let hw_mod = (1.0 - 0.04 * coastal_bank_t) + (0.15 + 0.07 * coastal_bank_t) * bank_noise;

    for &pi in hits {
        if let BvhPrimitive::RiverSegment {
            chain_idx,
            seg_idx,
            x0,
            z0,
            x1,
            z1,
            half_width,
            valley_width,
            water_y0,
            water_y1,
            depth0,
            depth1,
            reach,
            ..
        } = prims[pi]
        {
            let vx = x1 - x0;
            let vz = z1 - z0;
            let len2 = vx * vx + vz * vz;
            let seg_len_pre = len2.sqrt().max(1.0);
            // Flow-path knickpoint drop segment: step water surface directly from W_upper to
            // W_lower at the knickpoint lip and confine lip width to <= 4.0 m (NO ReachKind::Waterfall
            // masking — derived purely from the steep flow-path drop!).
            let is_knick_drop = (water_y0 - water_y1).abs() >= waterfalls::MIN_WATERFALL_DROP_M as f32
                && ((water_y0 - water_y1).abs() / seg_len_pre) >= 0.45;
            let eff_hw = if is_knick_drop {
                (half_width * hw_mod).clamp(0.0, 4.0)
            } else {
                (half_width * hw_mod).max(0.0)
            };
            if eff_hw < 0.05 {
                continue;
            }
            // Maximum valley reach strictly inside the BVH AABB pad (`vw.max(hw + 8.0) + 4.0`).
            let max_bvh_vw = valley_width.max(half_width + 8.0) + 3.9;
            let eff_vw = valley_width.max(eff_hw + 2.0).min(max_bvh_vw);
            let u = if len2 > 1e-6 {
                (((fx - x0) * vx + (fz - z0) * vz) / len2).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let px = x0 + u * vx;
            let pz = z0 + u * vz;
            let dist = (fx - px).hypot(fz - pz);
            if dist > max_bvh_vw {
                continue;
            }

            let wy = if is_knick_drop {
                if u <= 0.5 { water_y0 } else { water_y1 }
            } else {
                water_y0 + u * (water_y1 - water_y0)
            };
            let dp = depth0 + u * (depth1 - depth0);
            let margin = dist - eff_hw;

            if dist <= eff_hw {
                any_in_chan = true;
                if chain_idx == min_chan_id1 {
                    min_chan_wy1 = min_chan_wy1.min(wy);
                } else if wy < min_chan_wy1 {
                    min_chan_wy2 = min_chan_wy1;
                    min_chan_id2 = min_chan_id1;
                    min_chan_wy1 = wy;
                    min_chan_id1 = chain_idx;
                } else if chain_idx == min_chan_id2 {
                    min_chan_wy2 = min_chan_wy2.min(wy);
                } else if wy < min_chan_wy2 {
                    min_chan_wy2 = wy;
                    min_chan_id2 = chain_idx;
                }
            }

            let is_better = if !found_seg {
                true
            } else if margin < best_margin - 1e-4 {
                true
            } else if (margin - best_margin).abs() <= 1e-4 {
                if dist < best_dist - 1e-4 {
                    true
                } else if (dist - best_dist).abs() <= 1e-4 {
                    // Exact ties (flat pools share a level at a shared vertex) are broken by world
                    // geometry, never by BVH hit order, so overlapping L1 tiles pick the same one.
                    wy < best_wy
                        || (wy == best_wy
                            && (x0.to_bits(), z0.to_bits(), x1.to_bits(), z1.to_bits()) < best_geom)
                } else {
                    false
                }
            } else {
                false
            };

            if is_better {
                best_geom = (x0.to_bits(), z0.to_bits(), x1.to_bits(), z1.to_bits());
                let seg_len = len2.sqrt().max(1.0);
                let side_cross = vx * (fz - z0) - vz * (fx - x0);
                found_seg = true;
                best_margin = margin;
                best_dist = dist;
                best_hw = eff_hw;
                best_vw = eff_vw;
                best_max_vw = max_bvh_vw;
                best_wy = wy;
                best_dp = dp;
                best_u = u;
                best_seg_slope = ((water_y0 - water_y1).abs() / seg_len).clamp(0.0, 1.0);
                best_seg_reach = reach;
                best_chain_idx = chain_idx;
                best_seg_idx = seg_idx;
                best_signed_side = (side_cross / (seg_len * dist.max(0.5))).clamp(-1.0, 1.0);
            }
        }
    }

    // Pass 2: Mutually exclusive channel carve vs geomorphic graded valley / floodplain ramp.
    // Compute bend asymmetry (+1 = inner point-bar beach, -1 = outer cut-bank) and steepness blend.
    let incision = (base_h - best_wy).max(0.0);
    let steep_t = if found_seg {
        let s_slope = smoothstep_f32(0.02, 0.055, best_seg_slope);
        let s_inc = smoothstep_f32(2.5, 10.0, incision);
        let s_reach = if best_seg_reach == ReachKind::AlpineGorge {
            1.0
        } else {
            0.0
        };
        s_slope.max(s_inc).max(s_reach)
    } else {
        0.0
    };
    let lowland_t = 1.0 - steep_t;
    let inner_bar = if found_seg && lowland_t > 0.01 {
        let turn = eval_chain_bend_turn(st, best_chain_idx, best_seg_idx, best_u);
        (best_signed_side * turn * 4.0).clamp(-1.0, 1.0)
    } else {
        0.0
    };

    // Unified substrate angle-of-repose bank carving (Invariant 2):
    // Sand ~0.28 (hardness <= 0.30) -> Rock ~0.80 (hardness >= 0.70), strictly carve-only below Z_0.
    let rock_t = smoothstep_f32(0.30, 0.70, hardness);
    let repose_slope = 0.28 + (0.80 - 0.28) * rock_t;
    // Rule 6 valley geometry: a flat bench `BENCH_WIDTH_M` wide at `wy + BENCH_RISE_M`, then a
    // wall rising at the substrate's angle of repose out to at least 16 m beyond the channel edge.
    let geom_vw = if found_seg {
        let min_vw = best_hw + safety::BENCH_WIDTH_M + 1.0;
        let wall_w =
            (incision / repose_slope).max(safety::VALLEY_WALL_MIN_M - safety::BENCH_WIDTH_M);
        let low_vw = best_vw + 2.5 * inner_bar.max(0.0) * lowland_t;
        (best_hw + safety::BENCH_WIDTH_M + wall_w)
            .max(low_vw * lowland_t)
            .clamp(min_vw, best_max_vw.max(min_vw))
    } else {
        best_vw
    };

    let in_chan = found_seg && best_dist <= best_hw;
    let in_bank = found_seg && !in_chan && !any_in_chan && best_dist <= geom_vw;

    // Gate river channel carving and bank mutation with !is_lake so overlapping
    // RiverSegments never punch pill/capsule ("Q-tip") trenches across lakebeds, while
    // preserving uninterrupted channel carving right up to the lake rim/outlet mouth.
    if in_chan && river_weight > 0.001 && !is_lake {
        let r = (best_dist / best_hw.max(0.5)).clamp(0.0, 1.0);
        // Smooth parabolic channel bed with subtle meander thalweg asymmetry (shallower toward
        // inner point bar, deeper toward outer cut-bank), still meeting chan_wy smoothly at r = 1.
        // At confluences between distinct chains, take the lower water elevation so a tributary
        // never stamps an elevated endcap disc over the main stem; along a single steep chain,
        // use the closest-segment `best_wy` so downstream segments don't sink the centerline
        // by `eff_hw * slope` below the adjacent banks.
        let other_chain_wy = if min_chan_id1 != u32::MAX && min_chan_id1 != best_chain_idx {
            min_chan_wy1
        } else if min_chan_id2 != u32::MAX && min_chan_id2 != best_chain_idx {
            min_chan_wy2
        } else {
            f32::INFINITY
        };
        let chan_wy = best_wy.min(other_chain_wy);
        let asym_depth_scale = (1.0 - 0.30 * inner_bar * lowland_t * r).clamp(0.55, 1.25);
        // Smoothly shallow coastal river mouths as they cross the beach/surf zone into sea level
        // (depth <= 1.05–1.48 m at the surf zone with organic world-noise perturbation so a mouth
        // never punches an abrupt 3 m circular pit into a flat sandy beach, while still staying
        // open and wet through beach dunes).
        let surf_n = 0.18 * crate::hash::value2(st.seed, 726, wx / 18.0, wz / 18.0);
        let coast_depth_t = smoothstep_f32(sea - 0.25, sea + 3.2, base_h);
        let surf_cap = (1.28 + surf_n).clamp(1.05, 1.48);
        let eff_dp = best_dp.min(surf_cap) * (1.0 - coast_depth_t) + best_dp * coast_depth_t;
        let shoal_w = (1.0 - rock_t).clamp(0.0, 1.0);
        let bed_exp = 0.82 + 0.55 * shoal_w + 0.25 * shoal_w * inner_bar.max(0.0);
        let mut bed = chan_wy - eff_dp * asym_depth_scale * (1.0 - r * r).max(0.0).powf(bed_exp);

        // Irregular step-pool rapids bed modulation on steep reaches (0.07 <= S < 0.25),
        // aligned via world-coord elevation phase with the graded step-pool water surface.
        let reach_slope = st
            .chains
            .get(best_chain_idx as usize)
            .and_then(|ch| ch.slope.get(best_seg_idx as usize))
            .map_or(best_seg_slope, |&s| s.abs() as f32);
        if best_seg_reach == ReachKind::AlpineGorge && (0.07..0.25).contains(&reach_slope) {
            let step_delta = hooks.eval_step_pool_elev(
                wx,
                wz,
                f64::from(chan_wy),
                best_hw * 2.0,
                reach_slope,
                0.50,
                st.seed,
            );
            bed = (bed + step_delta).min(chan_wy - 0.45);
        }

        let carved = base_h * (1.0 - river_weight) + bed.min(base_h) * river_weight;
        t = t.min(carved);
        if river_weight > 0.35 {
            // Confluence water level uses min (never w.max(wy)!) to avoid flat upstream endcap discs
            w = if w.is_finite() {
                w.min(chan_wy)
            } else {
                chan_wy
            };
            best_reach = if best_seg_reach == ReachKind::Lake {
                ReachKind::Meander
            } else if best_seg_reach == ReachKind::None {
                ReachKind::CoastalMouth
            } else {
                best_seg_reach
            };
        }
    } else if in_bank && geom_vw > best_hw + 0.1 && river_weight > 0.001 && !is_lake {
        // Rule 6 (carve the valley around the water): final = min(natural, wy + bench + wall(d)).
        // Flat bench at `wy + BENCH_RISE_M` for 0..BENCH_WIDTH_M beyond the channel edge, then a
        // wall rising to the natural surface at `geom_vw` (>= 16 m beyond the edge), so septa
        // between nearby channels are cut into one shared valley. Carve-only: never above base_h.
        // The bench is the lowland floodplain / point-bar beach: wider on the inner bank, narrower
        // on the cut-bank, and absent on steep reaches (a flat bench beside a steep channel sits
        // below the water just upstream and turns it into a sheet flow); there the wall rises
        // from `wy + BENCH_RISE_M` right at the edge.
        let bank_t = ((best_dist - best_hw) / (geom_vw - best_hw)).clamp(0.0, 1.0);
        let bench_y = best_wy + safety::BENCH_RISE_M;
        let bench_w = safety::BENCH_WIDTH_M * lowland_t * (1.0 + 0.5 * inner_bar);
        let wall_d = best_dist - best_hw - bench_w;
        let target = if wall_d <= 0.0 {
            bench_y
        } else {
            let wall_t = (wall_d / (geom_vw - best_hw - bench_w).max(0.5)).clamp(0.0, 1.0);
            let pert_w = steep_t.max(1.0 - rock_t);
            let wt = if pert_w > 0.02 {
                let gorge_n = 0.65 * crate::hash::value2(st.seed, 719, wx / 16.0, wz / 16.0)
                    + 0.35 * crate::hash::value2(st.seed, 720, wx / 6.5, wz / 6.5);
                let wall_pert = 0.16 * pert_w * gorge_n * wall_t * (1.0 - wall_t) * 4.0;
                (wall_t + wall_pert).clamp(0.0, 1.0)
            } else {
                wall_t
            };
            let s_smooth = smoothstep_f32(0.0, 1.0, wt);
            let s_toe = wt * wt * (2.0 - wt);
            let s_gully = 0.20 * wt + 0.52 * s_smooth + 0.28 * s_toe;
            let asym_exp = if inner_bar >= 0.0 {
                1.10 + 0.75 * inner_bar
            } else {
                1.10 + 0.42 * inner_bar
            };
            let s_lowland = smoothstep_f32(0.0, 1.0, wt.powf(asym_exp));
            let s_wall = s_lowland * lowland_t + s_gully * steep_t;
            bench_y + (base_h - bench_y).max(0.0) * s_wall
        };
        if target < base_h {
            let carved = base_h + (target - base_h) * river_weight;
            t = t.min(carved.max(bench_y));
        }

        // Floodplain backswamp wetlands & footslope aquifer springs: rare organic pockets strictly
        // inside inland alluvial floodplains (never in CoastalMouths or DeltaMouth fans, and
        // tightened to pocket_w >= 0.30 so disconnected slivers never shred meander floodplains).
        let hand = (base_h - best_wy).max(0.0);
        if hand < 2.2
            && bank_t > 0.25
            && bank_t < 0.72
            && best_seg_reach != ReachKind::CoastalMouth
            && !in_delta_fan
            && river_weight > 0.5
        {
            let pocket_n = crate::hash::value2(st.seed, 723, wx / 48.0, wz / 48.0);
            if pocket_n > 0.66 {
                let pocket_w = smoothstep_f32(0.66, 0.88, pocket_n)
                    * smoothstep_f32(0.25, 0.40, bank_t)
                    * smoothstep_f32(0.72, 0.55, bank_t);
                let twi = ((geom_vw / best_hw.max(1.0)).ln() + 8.0).clamp(0.0, 16.0);
                let ks = hooks.eval_spring_wetland(
                    wx,
                    wz,
                    base_h,
                    hand,
                    twi,
                    best_seg_slope.min(0.5),
                    st.seed,
                );
                if ks.is_wet && ks.water_y <= base_h - 0.15 && pocket_w >= 0.30 {
                    t = t.min(base_h + ks.bed_delta * pocket_w);
                    if !is_lake {
                        w = if w.is_finite() {
                            w.min(ks.water_y)
                        } else {
                            ks.water_y
                        };
                    }
                }
            }
        }
    }

    // -------------------------------------------------------------------------
    // Waterfalls (flow-path knickpoint concentrated lip + plunge pool)
    // Suppressed whenever overlapping an active BraidCorridor.
    // -------------------------------------------------------------------------
    if max_braid_alpha <= 0.05 {
        for &pi in hits {
            if let BvhPrimitive::Waterfall { idx } = prims[pi] {
                let wf = &st.waterfalls[idx as usize];
                let (bed_y, wy, active, is_lip) = hooks.eval_waterfall_with_lip(wf, wx, wz, base_h);
                if active {
                    t = t.min(bed_y);
                    if !is_lake {
                        // The pool's one level is pinned into the river chain at build time,
                        // so `min` keeps the pool, throat and tailout flat.
                        w = if w.is_finite() { w.min(wy) } else { wy };
                        best_reach = ReachKind::Waterfall;
                    }
                    if is_lip {
                        is_waterfall_lip = true;
                    }
                } else if bed_y < base_h - 1e-4 {
                    t = t.min(bed_y);
                    if !is_lake
                        && w.is_finite()
                        && w > wf.plunge_y + 3.0
                        && waterfalls::is_waterfall_flanking_caprock(wf, wx, wz)
                    {
                        w = f32::NAN;
                        is_waterfall_lip = false;
                    }
                } else if !is_lake
                    && w.is_finite()
                    && w > wf.plunge_y + 3.0
                    && waterfalls::is_waterfall_flanking_caprock(wf, wx, wz)
                {
                    w = f32::NAN;
                    is_waterfall_lip = false;
                }
            }
        }
    }

    // -------------------------------------------------------------------------
    // BraidCorridor (strictly carve-only bilinear bed Z_bed <= Z_0; wet IFF the pool level
    // > Z_bed). The pool level is the parent chain's own level (rule 4), so it only fills
    // columns that hold no water yet; a column the chain already wets keeps the chain's value.
    // -------------------------------------------------------------------------
    if braid_best_alpha > 0.0 && !is_lake {
        let z_bed = (base_h + braid_t_delta).min(base_h);
        if braid_wet || !in_chan {
            t = t.min(z_bed);
        }
        if braid_wet && !w.is_finite() && braid_water_y > t + safety::WET_EPS {
            w = braid_water_y;
            best_reach = ReachKind::Braided;
        }
    }

    // -------------------------------------------------------------------------
    // DeltaMouth (single-alpha compositing + emergent delta islands & branching distributaries)
    // -------------------------------------------------------------------------
    if let Some(ds) = best_delta {
        // delta_elev already incorporates a0/a1/a2 in tier1a_delta.rs (no extra * shelf_alpha).
        // When an active RiverSegment is carving an open mouth through a dry delta sandbar lobe,
        // never allow positive delta lobe uplift to dam the channel.
        let active_chan_open = (in_chan || any_in_chan) && river_weight > 0.35 && !is_lake;
        if active_chan_open {
            t += ds.delta_elev.min(0.0);
        } else {
            t += ds.delta_elev;
        }
        let wy_d = ds.water_y.max(sea);
        if ds.shelf_alpha > 0.08 && !is_lake {
            let wp = ds.water_prob;
            let sa = ds.shelf_alpha;

            // Smooth C^1 morphological transition band across water_prob:
            //   wp <= 0.16  : coherent emergent silt-lobe interior (sea + 0.65 .. sea + 2.40)
            //   0.16..0.42  : gradual shoreline / wet-bar taper down to submerged shoal
            //   0.42..0.62  : smooth shallow-water -> active distributary channel ramp
            //   wp >= 0.62  : full distributary trunk depth (wy_d - 1.8 .. -3.3)
            // Replaces the hard water_prob >= 0.44 cliff and suppresses 1-2 px sand crumbs.
            let inland_w = smoothstep_f32(sea + 1.4, sea + 0.1, base_h)
                .max(smoothstep_f32(0.18, 0.36, sa));
            let chan_ramp = smoothstep_f32(0.30, 0.66, wp);
            let chan_w = chan_ramp * smoothstep_f32(0.12, 0.30, sa) * inland_w;
            if chan_w > 0.001 {
                let trunk_t = smoothstep_f32(0.40, 0.86, wp);
                let delta_surf_n = 0.18 * crate::hash::value2(st.seed, 727, wx / 22.0, wz / 22.0);
                let beach_shallow_t = smoothstep_f32(sea - 1.8, sea - 0.4, base_h)
                    * (1.0 - smoothstep_f32(sea + 0.6, sea + 2.4, base_h));
                let raw_chan_depth = 1.50 + 1.15 * trunk_t;
                let surf_depth = (1.20 + 0.25 * trunk_t + delta_surf_n).clamp(1.0, 1.50);
                let chan_depth = raw_chan_depth * (1.0 - 0.85 * beach_shallow_t)
                    + surf_depth * (0.85 * beach_shallow_t);
                let chan_floor = wy_d - chan_depth;
                let target_t = t.min(chan_floor);
                t = t * (1.0 - chan_w) + target_t * chan_w;
                if chan_w > 0.28 && t < wy_d - 0.15 {
                    w = if w.is_finite() { w.max(wy_d) } else { wy_d };
                    best_reach = ReachKind::CoastalMouth;
                }
            }

            if !active_chan_open && ((!in_chan && !any_in_chan) || (delta_fade < 0.15 && wp < 0.25)) {
                let lobe_core = 1.0 - smoothstep_f32(0.18, 0.42, wp);
                let lobe_alpha = smoothstep_f32(0.24, 0.56, sa);
                let island_w = lobe_core * lobe_alpha;
                if island_w > 0.08 {
                    let island_target = sea + 0.80 + 1.55 * lobe_core;
                    if island_target > t {
                        let lift_w = ((island_w - 0.08) / 0.92).clamp(0.0, 1.0);
                        t = t * (1.0 - lift_w) + island_target * lift_w;
                    }
                }
            }
        }
    }

    // Carve-only invariant above SEA_LEVEL (Invariant 2): terrain above sea level is NEVER raised
    // (only submerged coastal delta lobes < SEA_LEVEL deposit).
    if base_h >= sea && t > base_h {
        t = base_h;
    }

    // Ocean fill below sea level
    if t < sea {
        w = if w.is_finite() { w.max(sea) } else { sea };
    }

    // Active braided gravel/shingle bar activity: full on wet threads & low bars (<= 2.0 m above
    // local water), tapering smoothly to 0 on higher valley slopes (2.0..4.5 m above water).
    let braid_activity = if braid_raw_activity > 0.0 && braid_water_y.is_finite() && !is_lake {
        let low_mask = 1.0 - smoothstep_f32(2.0, 4.5, t - braid_water_y);
        (braid_raw_activity * low_mask).clamp(0.0, 1.0)
    } else {
        0.0
    };

    (t, w, best_reach, is_lake, lake_spill, braid_activity, is_waterfall_lip)
}


impl L1Authority for HydroV21Engine {
    fn tile_local(&self, tx: i32, tz: i32) -> Arc<L1TileLocal> {
        self.local_cache.get_or_build(tx, tz, || {
            build_fine_route_tile(
                &self.field,
                tx,
                tz,
                self.seed,
                self.config,
                |l0x, l0z| self.macro_tile(l0x, l0z),
                None,
                Some(&self.sample_cache),
            )
            .local
        })
    }

    fn offer_local(&self, tx: i32, tz: i32, local: L1TileLocal) -> Arc<L1TileLocal> {
        self.local_cache.insert_or_get(tx, tz, local)
    }

    fn inflow_memo(&self) -> &std::sync::Mutex<std::collections::HashMap<(i64, i64), bool>> {
        &self.inflow_memo
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hydro_v21::safety::{audit_grid_safety, project_chunk_safety};
    use crate::hydro_v21::tier0_voronoi::build_super_tile_graph_with_sampler;

    /// Synthetic inclined mountain-to-sea heightfield for deterministic halo invariance testing.
    fn synthetic_slope_sampler(wx: f64, wz: f64) -> (f64, f64, f64) {
        let ridge = 140.0 - 0.045 * wz + 12.0 * (wx * 0.004).sin() + 6.0 * (wz * 0.007).cos();
        let elev = ridge.max(40.0);
        let rain = 1.0 + 0.15 * (wx * 0.002).cos();
        let hard = 0.45;
        (elev, rain, hard)
    }

    #[test]
    fn tier0_super_tile_halo_invariance() {
        let cfg = Tier0Config {
            super_tile_size: 1024.0,
            spacing: 44.0,
            halo: 1056.0,
            k_hops: 18,
            sea_level: SEA_LEVEL,
            q_river_threshold: 5.5e4,
            cache_capacity: 4,
        };
        let g0 = build_super_tile_graph_with_sampler(0, 0, 1337, cfg, synthetic_slope_sampler);
        let g1 = build_super_tile_graph_with_sampler(1, 0, 1337, cfg, synthetic_slope_sampler);

        // Check every interior node near the shared X = 1024 border (within 200 m of x = 1024,
        // and inside z in [200, 824] well inside both super-tiles' halos).
        let mut checked = 0usize;
        for u0 in 0..g0.px.len() {
            let x = g0.px[u0];
            let z = g0.pz[u0];
            if (x - 1024.0).abs() <= 200.0 && (200.0..=824.0).contains(&z) {
                let u1 = g1
                    .find_node(g0.ix[u0], g0.iz[u0])
                    .expect("shared border node must exist in adjacent super-tile");
                assert_eq!(g0.px[u0].to_bits(), g1.px[u1].to_bits(), "px mismatch");
                assert_eq!(g0.pz[u0].to_bits(), g1.pz[u1].to_bits(), "pz mismatch");
                assert!(
                    (g0.discharge[u0] - g1.discharge[u1]).abs() < 1e-6,
                    "discharge mismatch at ({}, {}): {} vs {}",
                    g0.ix[u0],
                    g0.iz[u0],
                    g0.discharge[u0],
                    g1.discharge[u1]
                );
                assert!(
                    (g0.water_z[u0] - g1.water_z[u1]).abs() < 1e-5,
                    "water_z mismatch at ({}, {}): {} vs {}",
                    g0.ix[u0],
                    g0.iz[u0],
                    g0.water_z[u0],
                    g1.water_z[u1]
                );
                assert_eq!(g0.regime[u0], g1.regime[u1], "regime mismatch");
                checked += 1;
            }
        }
        assert!(
            checked >= 40,
            "expected at least 40 shared border nodes checked, got {checked}"
        );
    }

    #[test]
    fn dry_upland_chunk_early_out_is_bit_exact_f18() {
        let seed = crate::seeds::terrain_seed(42069);
        let field = KeenisField::shared(seed);
        let engine = HydroV21Engine::with_field(seed, Arc::clone(&field));

        // Scan chunks around a high-elevation upland area until we find a dry upland chunk
        let mut found_dry = false;
        for cz in -8..8 {
            for cx in -8..8 {
                let ch = engine.eval_chunk_16x16(cx, cz);
                if ch.is_dry_upland {
                    found_dry = true;
                    for lz in 0..16 {
                        for lx in 0..16 {
                            let idx = lz * 16 + lx;
                            let wx = f64::from(cx * 16 + lx as i32);
                            let wz = f64::from(cz * 16 + lz as i32);
                            let f18 = field.sample_column(wx, wz).height;
                            assert_eq!(
                                ch.terrain_y[idx].to_bits(),
                                f18.to_bits(),
                                "dry upland early-out must return exact unmodified F18 column"
                            );
                            assert_eq!(ch.base_f18[idx].to_bits(), f18.to_bits());
                        }
                    }
                    break;
                }
            }
            if found_dry {
                break;
            }
        }
        assert!(found_dry, "expected to find at least one dry upland chunk");
    }

    #[test]
    fn safety_projection_eliminates_walls_traps_and_puddles() {
        let w = 24usize;
        let h = 24usize;
        let n = w * h;
        let sea = SEA_LEVEL as f32;

        // Build synthetic test terrain with intentional hazards:
        // - a river channel with an uphill trap (a dip in water_y surrounded by higher water)
        // - a low dry bank next to water (floating water hazard)
        // - isolated 1-block and 2-block puddles
        // - high upland corners (> sea + 25) that must stay bit-exact
        let mut base_f18 = vec![sea + 40.0; n];
        let mut terrain_h = vec![sea + 40.0; n];
        let mut water_h = vec![f32::NAN; n];
        let lake_mask = vec![false; n];
        let lake_spill = vec![f32::NAN; n];

        // Carve an alluvial river running west-to-east along rows 10..=13
        for r in 8..=15 {
            for c in 0..w {
                let idx = r * w + c;
                base_f18[idx] = sea + 12.0 - 0.1 * c as f32;
                terrain_h[idx] = base_f18[idx];
            }
        }
        for r in 10..=13 {
            for c in 0..w {
                let idx = r * w + c;
                let wy = sea + 10.0 - 0.1 * c as f32;
                terrain_h[idx] = wy - 2.5;
                water_h[idx] = wy;
            }
        }

        // Inject an uphill trap in the middle of the river
        water_h[11 * w + 12] -= 1.8;
        terrain_h[11 * w + 12] = water_h[11 * w + 12] - 2.5;

        // Inject a floating water wall hazard (low dry bank right next to water)
        terrain_h[9 * w + 10] = sea + 4.0;

        // Inject a 1-block isolated puddle and a 2-block isolated puddle
        terrain_h[3 * w + 3] = sea + 5.0;
        water_h[3 * w + 3] = sea + 7.0;
        terrain_h[4 * w + 18] = sea + 5.0;
        water_h[4 * w + 18] = sea + 7.0;
        terrain_h[4 * w + 19] = sea + 5.0;
        water_h[4 * w + 19] = sea + 7.0;

        project_chunk_safety(
            &mut terrain_h,
            &mut water_h,
            &base_f18,
            &lake_mask,
            &lake_spill,
            w,
            h,
            sea,
        );

        let audit = audit_grid_safety(&terrain_h, &water_h, &base_f18, &lake_mask, w, h, sea);
        assert_eq!(audit.puddle_1px_cells, 0, "expected 0 1-block puddles");
        assert_eq!(audit.max_upland_diff, 0.0, "expected 0.0000 F18 upland diff");
        // Invariant 2: carve-only above SEA_LEVEL (never raise dry banks above base_f18)
        for i in 0..n {
            if base_f18[i] >= sea {
                assert!(
                    terrain_h[i] <= base_f18[i] + 1e-5,
                    "safety projection raised terrain above base_f18 at {i}: {} > {}",
                    terrain_h[i],
                    base_f18[i]
                );
            }
        }
    }

    #[test]
    fn determinism_across_runs_and_threads() {
        let seed = crate::seeds::terrain_seed(42069);
        let e1 = Arc::new(HydroV21Engine::new(seed));
        let e2 = Arc::new(HydroV21Engine::new(seed));

        let coords = [(0, 0), (3, -2), (-5, 4), (12, 7)];
        let ref_chunks: Vec<ChunkHydroV21> = coords
            .iter()
            .map(|&(cx, cz)| e1.eval_chunk_16x16(cx, cz))
            .collect();

        let mut handles = Vec::new();
        for t_idx in 0..4 {
            let eng = Arc::clone(&e2);
            handles.push(std::thread::spawn(move || {
                let (cx, cz) = coords[t_idx];
                eng.eval_chunk_16x16(cx, cz)
            }));
        }

        for (i, h) in handles.into_iter().enumerate() {
            let got = h.join().expect("worker thread panicked");
            let expected = &ref_chunks[i];
            assert_eq!(got.is_dry_upland, expected.is_dry_upland);
            for k in 0..256 {
                assert_eq!(
                    got.terrain_y[k].to_bits(),
                    expected.terrain_y[k].to_bits(),
                    "terrain mismatch at chunk {i} col {k}"
                );
                assert_eq!(
                    got.water_y[k].is_nan(),
                    expected.water_y[k].is_nan(),
                    "water NaN mismatch at chunk {i} col {k}"
                );
                if !got.water_y[k].is_nan() {
                    assert_eq!(
                        got.water_y[k].to_bits(),
                        expected.water_y[k].to_bits(),
                        "water mismatch at chunk {i} col {k}"
                    );
                }
            }
        }
    }

    fn make_synthetic_super_tile(
        seed: u64,
        prims: Vec<(Aabb2, BvhPrimitive)>,
        lakes: Vec<LakeBasinSpec>,
        mouths: Vec<tier0_voronoi::MouthRecord>,
    ) -> SuperTileGraph {
        SuperTileGraph {
            tile_x: 0,
            tile_z: 0,
            x_min: 0.0,
            x_max: 1024.0,
            z_min: 0.0,
            z_max: 1024.0,
            seed,
            config: Tier0Config::default(),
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
            lakes,
            waterfalls: Vec::new(),
            cenotes: Vec::new(),
            braids: Vec::new(),
            mouths,
            dep_water: tier0_voronoi::DepressionWaterField::default(),
            bvh: bvh::TileBvh::build(prims),
        }
    }

    #[test]
    fn lake_basin_blocks_river_capsule_trench_and_preserves_outlet_continuity() {
        // Synthetic unit test: a shallow Priority-Flood LakeMask centered at (100, 100) with
        // spill_z = 80.0 and spill-point saddle at (128, 100), overlapped by a deep outlet
        // RiverSegment starting inside the lake at (120, 100) through the saddle (128, 100)
        // out to (170, 100) with depth = 6.0 (deeper than the shallow lakebed).
        let spill_z = 80.0f32;
        let terrain = |wx: f64, wz: f64| -> f32 {
            let r = (wx - 100.0).hypot(wz - 100.0);
            if r < 28.0 {
                // Natural depression bowl down to 77.8 (max depth 2.2 m)
                (80.0 - 2.2 * (1.0 - (r / 28.0).powi(2))) as f32
            } else {
                // Gentle saddle rim at (128, 100) sloping downhill eastward
                let saddle_t = ((wx - 128.0) / 30.0).clamp(0.0, 1.0);
                (80.05 - 1.5 * saddle_t + 0.05 * (wz - 100.0).abs()) as f32
            }
        };
        let gx0 = 16i64; // x = 64
        let gz0 = 16i64; // z = 64
        let pw = 20usize;
        let ph = 20usize;
        let mut mask = vec![f32::NAN; pw * ph];
        for r in 0..ph {
            let wz = (gz0 + r as i64) as f64 * 4.0;
            for c in 0..pw {
                let wx = (gx0 + c as i64) as f64 * 4.0;
                if terrain(wx, wz) < spill_z {
                    mask[r * pw + c] = spill_z;
                }
            }
        }
        let patch = LakeMaskPatch {
            id: 1,
            spill_z,
            min_elev: 77.8,
            spill_x: 128.0,
            spill_z_coord: 100.0,
            area_m2: 2400.0,
            is_glacial_tarn: false,
            gx0,
            gz0,
            width: pw as u16,
            height: ph as u16,
            stride_m: 4.0,
            mask_spill_z: mask,
        };
        let box_all = Aabb2::new(0.0, 0.0, 256.0, 256.0);
        let prims = vec![
            (box_all, BvhPrimitive::LakeMask { idx: 0 }),
            (
                box_all,
                BvhPrimitive::RiverSegment {
                    x0: 80.0,
                    z0: 100.0,
                    x1: 170.0,
                    z1: 100.0,
                    half_width: 6.0,
                    valley_width: 18.0,
                    water_y0: 80.0,
                    water_y1: 79.0,
                    depth0: 6.0,
                    depth1: 6.0,
                    levee_h: 1.5,
                    reach: ReachKind::Meander,
                    chain_idx: 0,
                    seg_idx: 0,
                },
            ),
        ];
        let mut st = make_synthetic_super_tile(4242, Vec::new(), Vec::new(), Vec::new());
        st.bvh = bvh::TileBvh::build_with_lake_masks(prims, vec![patch.clone()]);
        let hooks = DefaultHydroV21Hooks;
        let hits = [0usize, 1usize];

        let mut inside_lake_checked = 0usize;
        let mut outside_outlet_checked = 0usize;
        let mut max_rim_water_jump = 0.0f32;
        let mut prev_wet = false;
        let mut prev_w = f32::NAN;

        // Walk along the river centerline z = 100 from inside the lake (x = 90) out through
        // the spill saddle (x = 128) into the outlet channel (x = 160).
        for x in 90..=160 {
            let wx = x as f64;
            let wz = 100.0;
            let base_h = terrain(wx, wz);
            let (t, w, _reach, is_lake, _spill, _braid_act) =
                eval_point_from_hits(&st, &hits, wx, wz, base_h, &hooks);
            let lk_only = hooks.eval_lake_mask(&patch, wx, wz, base_h);

            if is_lake {
                inside_lake_checked += 1;
                // Must NEVER carve a capsule trench below the lakebed inside the lake!
                assert!(
                    (t - lk_only.bed_y).abs() < 1e-4,
                    "capsule trench carved inside lake at x={x}: t={t:.3} vs lake_bed={:.3}",
                    lk_only.bed_y
                );
                assert!(
                    (w - spill_z).abs() < 1e-4,
                    "lake water_y disturbed at x={x}: w={w:.3} vs {spill_z:.3}",
                );
            } else if x <= 155 {
                outside_outlet_checked += 1;
                // Right outside the lake rim, the outlet channel must remain wet & carved (no dam!)
                assert!(
                    w.is_finite() && t < w - 0.5,
                    "outlet blocked/pinched at x={x}: t={t:.3}, w={w:.3}"
                );
            }

            let cur_wet = w.is_finite() && t < w - 0.1;
            assert!(
                cur_wet,
                "dry dam gap detected along lake-to-outlet centerline at x={x}: t={t:.3}, w={w:.3}"
            );
            if prev_wet && cur_wet {
                max_rim_water_jump = max_rim_water_jump.max((w - prev_w).abs());
            }
            prev_wet = cur_wet;
            prev_w = w;
        }

        assert!(inside_lake_checked >= 20, "expected >= 20 interior lake samples");
        assert!(outside_outlet_checked >= 15, "expected >= 15 outlet channel samples");
        assert!(
            max_rim_water_jump < 1.0,
            "water surface jumped across lake rim: {max_rim_water_jump:.3} m"
        );
    }

    #[test]
    fn real_world_lakes_zero_capsule_trench_below_lakebed() {
        // Verify on ETHAN_WORLD_SEED across real Priority-Flood lakes that no RiverSegment
        // punches below the lakebed inside any wet LakeMask / LakeBasin.
        let seed = crate::seeds::terrain_seed(7314026958261340417);
        let field = KeenisField::shared(seed);
        let engine = HydroV21Engine::with_field(seed, Arc::clone(&field));
        let hooks = DefaultHydroV21Hooks;

        let mut total_lake_cells = 0usize;
        // Scan tiles around rand_lake_outlet, lake, and nearby wet tiles until we verify real lakes
        for &(tx, tz) in &[
            (15, 4),
            (16, 4),
            (4, 11),
            (10, 4),
            (10, 5),
            (12, 10),
            (14, 9),
        ] {
            let st = engine.super_tile(tx, tz);
            if st.bvh.lake_masks().is_empty() {
                continue;
            }
            let mut hits = Vec::new();
            for lm in st.bvh.lake_masks() {
                let (bx0, bz0, bx1, bz1) = lm.world_bounds();
                let x0 = bx0.floor() as i32;
                let x1 = bx1.ceil() as i32;
                let z0 = bz0.floor() as i32;
                let z1 = bz1.ceil() as i32;
                for wz_i in (z0..=z1).step_by(4) {
                    for wx_i in (x0..=x1).step_by(4) {
                        let wx = f64::from(wx_i);
                        let wz = f64::from(wz_i);
                        let base_h = field.sample_column(wx, wz).height;
                        hits.clear();
                        let q = Aabb2::new(wx as f32, wz as f32, wx as f32, wz as f32);
                        st.bvh.query_aabb(q, &mut hits);
                        let (t, _w, _reach, is_lake, _spill, _braid_act) =
                            eval_point_from_hits(&st, &hits, wx, wz, base_h, &hooks);
                        if !is_lake {
                            continue;
                        }
                        let mut pure_lake_bed = base_h;
                        let prims = st.bvh.primitives();
                        for &pi in &hits {
                            match prims[pi] {
                                BvhPrimitive::LakeMask { idx } => {
                                    let s = hooks.eval_lake_mask(
                                        st.bvh.lake_mask(idx as usize),
                                        wx,
                                        wz,
                                        base_h,
                                    );
                                    if s.is_wet {
                                        pure_lake_bed = pure_lake_bed.min(s.bed_y);
                                    }
                                }
                                BvhPrimitive::LakeBasin { idx } => {
                                    let s = hooks.eval_lake(&st.lakes[idx as usize], wx, wz, base_h);
                                    if s.is_wet || (s.alpha > 0.0 && s.bed_y < base_h) {
                                        pure_lake_bed = pure_lake_bed.min(s.bed_y);
                                    }
                                }
                                BvhPrimitive::Cenote { idx } => {
                                    let ks = hooks.eval_cenote(&st.cenotes[idx as usize], wx, wz, base_h);
                                    if ks.is_wet || ks.bed_delta.abs() > 1e-4 {
                                        pure_lake_bed = pure_lake_bed.min(base_h + ks.bed_delta);
                                    }
                                }
                                _ => {}
                            }
                        }
                        total_lake_cells += 1;
                        assert!(
                            t >= pure_lake_bed - 0.05,
                            "lakebed carved deeper than pure lake at ({wx:.0},{wz:.0}): t={t:.3} < pure_lake_bed={pure_lake_bed:.3}"
                        );
                    }
                }
            }
        }
        assert!(
            total_lake_cells >= 20,
            "expected >= 20 real-world Priority-Flood lake cells checked, got {total_lake_cells}"
        );
    }

    #[test]
    fn delta_compositing_smooth_across_water_prob_and_suppresses_crumbs() {
        // Synthetic sweep of water_prob in [0.0, 1.0] across the former 0.44 cliff:
        // verifies C^0/C^1 smooth elevation ramp with zero sharp discontinuity, plus
        // smooth suppression of isolated 1-2 px sand crumbs at low shelf_alpha.
        struct SweepDeltaHooks {
            wp: f32,
            sa: f32,
            de: f32,
        }
        impl HydroV21Hooks for SweepDeltaHooks {
            fn eval_delta(
                &self,
                mouth: &DeltaMouthSpec,
                _wx: f64,
                _wz: f64,
                _f18_h: f32,
            ) -> DeltaSample {
                DeltaSample {
                    delta_elev: self.de,
                    water_prob: self.wp,
                    water_y: mouth.sea_level as f32,
                    shelf_alpha: self.sa,
                    is_active: true,
                }
            }
        }

        let sea = SEA_LEVEL as f32;
        let mouth = tier0_voronoi::MouthRecord {
            mouth_ix: 0,
            mouth_iz: 0,
            is_delta: true,
            delta_index: 1.0,
            shelf_slope: 0.01,
            spec: DeltaMouthSpec {
                world_x: 0.0,
                world_z: 0.0,
                azimuth_rad: 0.0,
                fan_radius_u: 380.0,
                fan_radius_v: 460.0,
                discharge: 1.0e6,
                sea_level: SEA_LEVEL,
                seed: 777,
            },
        };
        let box_all = Aabb2::new(-500.0, -500.0, 500.0, 500.0);
        let st = make_synthetic_super_tile(
            777,
            vec![(box_all, BvhPrimitive::DeltaMouth { idx: 0 })],
            Vec::new(),
            vec![mouth],
        );
        let hits = [0usize];
        let base_h = sea - 0.8;

        // Sweep water_prob from 0.00 to 1.00 in 0.01 steps at strong shelf_alpha = 0.70
        let mut prev_t = f32::NAN;
        let mut max_step = 0.0f32;
        for step in 0..=100 {
            let wp = step as f32 * 0.01;
            let hooks = SweepDeltaHooks {
                wp,
                sa: 0.70,
                de: 0.0,
            };
            let (t, _w, _reach, _is_lake, _spill, _braid_act) =
                eval_point_from_hits(&st, &hits, 10.0, 10.0, base_h, &hooks);
            if prev_t.is_finite() {
                max_step = max_step.max((t - prev_t).abs());
            }
            prev_t = t;
        }
        assert!(
            max_step < 0.25,
            "sharp cliff detected in delta water_prob sweep (former 0.44 jump): max_step={max_step:.3} m per 0.01 wp"
        );

        // At low outer-fringe shelf_alpha = 0.18, even low water_prob must stay submerged
        // (no isolated 1-2 block sand crumbs popping above sea level in outer shallows).
        let hooks_fringe = SweepDeltaHooks {
            wp: 0.15,
            sa: 0.18,
            de: 0.2,
        };
        let (t_fringe, _w, _r, _l, _s, _ba) =
            eval_point_from_hits(&st, &hits, 10.0, 10.0, base_h, &hooks_fringe);
        assert!(
            t_fringe < sea,
            "outer-fringe delta shoal popped above sea level as a sand crumb: t={t_fringe:.3} >= sea={sea:.3}"
        );
    }

    #[test]
    fn overlapping_delta_mouths_blend_smoothly_without_speckle_seam() {
        // Two overlapping delta mouths where mouth 0 is a silt lobe (wp=0.10) and mouth 1
        // is a distributary channel (wp=0.80). Sweeping shelf_alpha dominance across the
        // overlap seam must be smooth with zero hard winner-take-all jump.
        struct OverlapDeltaHooks {
            a0: f32,
            a1: f32,
        }
        impl HydroV21Hooks for OverlapDeltaHooks {
            fn eval_delta(
                &self,
                mouth: &DeltaMouthSpec,
                _wx: f64,
                _wz: f64,
                _f18_h: f32,
            ) -> DeltaSample {
                if mouth.world_x < 10.0 {
                    DeltaSample {
                        delta_elev: 1.2 * self.a0,
                        water_prob: 0.10,
                        water_y: mouth.sea_level as f32,
                        shelf_alpha: self.a0,
                        is_active: true,
                    }
                } else {
                    DeltaSample {
                        delta_elev: -1.8 * self.a1,
                        water_prob: 0.80,
                        water_y: mouth.sea_level as f32,
                        shelf_alpha: self.a1,
                        is_active: true,
                    }
                }
            }
        }

        let sea = SEA_LEVEL as f32;
        let m0 = tier0_voronoi::MouthRecord {
            mouth_ix: 0,
            mouth_iz: 0,
            is_delta: true,
            delta_index: 1.0,
            shelf_slope: 0.01,
            spec: DeltaMouthSpec {
                world_x: 0.0,
                world_z: 0.0,
                azimuth_rad: 0.0,
                fan_radius_u: 380.0,
                fan_radius_v: 460.0,
                discharge: 1.0e6,
                sea_level: SEA_LEVEL,
                seed: 777,
            },
        };
        let m1 = tier0_voronoi::MouthRecord {
            mouth_ix: 1,
            mouth_iz: 0,
            is_delta: true,
            delta_index: 1.0,
            shelf_slope: 0.01,
            spec: DeltaMouthSpec {
                world_x: 120.0,
                world_z: 0.0,
                azimuth_rad: 0.0,
                fan_radius_u: 380.0,
                fan_radius_v: 460.0,
                discharge: 1.0e6,
                sea_level: SEA_LEVEL,
                seed: 778,
            },
        };
        let box_all = Aabb2::new(-500.0, -500.0, 700.0, 500.0);
        let st = make_synthetic_super_tile(
            777,
            vec![
                (box_all, BvhPrimitive::DeltaMouth { idx: 0 }),
                (box_all, BvhPrimitive::DeltaMouth { idx: 1 }),
            ],
            Vec::new(),
            vec![m0, m1],
        );
        let hits = [0usize, 1usize];
        let base_h = sea - 0.8;

        let mut prev_t = f32::NAN;
        let mut max_step = 0.0f32;
        for step in 0..=100 {
            let f = step as f32 * 0.01;
            let hooks = OverlapDeltaHooks {
                a0: 0.30 + 0.40 * (1.0 - f),
                a1: 0.30 + 0.40 * f,
            };
            let (t, _w, _r, _l, _s, _ba) =
                eval_point_from_hits(&st, &hits, 60.0, 0.0, base_h, &hooks);
            if prev_t.is_finite() {
                max_step = max_step.max((t - prev_t).abs());
            }
            prev_t = t;
        }
        assert!(
            max_step < 0.30,
            "hard jump detected across overlapping delta mouth seam: max_step={max_step:.3} m"
        );
    }

    #[test]
    fn steep_slope_river_carves_graded_v_gully_without_vertical_wall() {
        // Steep AlpineGorge reach (slope = 0.08) incised 24m into a hillside (base_h = 112m, wy = 88m).
        // Must carve a wide, graded V-gully with no sheer vertical wall right at the water's edge.
        let box_all = Aabb2::new(-50.0, -50.0, 150.0, 50.0);
        let hw = 4.0f32;
        // Chain valley width = graded wall (16 m) + the rule-6 bench, as tier1 now emits it.
        let vw = 16.0f32 + safety::BENCH_WIDTH_M;
        let seg = BvhPrimitive::RiverSegment {
            chain_idx: 0,
            seg_idx: 0,
            x0: 0.0,
            z0: 0.0,
            x1: 100.0,
            z1: 0.0,
            half_width: hw,
            valley_width: vw,
            water_y0: 92.0,
            water_y1: 84.0,
            depth0: 2.5,
            depth1: 2.5,
            levee_h: 0.5,
            reach: ReachKind::AlpineGorge,
        };
        let st = make_synthetic_super_tile(42, vec![(box_all, seg)], Vec::new(), Vec::new());
        let hits = [0usize];
        let hooks = DefaultHydroV21Hooks;
        let base_h = 112.0f32;
        let wy_mid = 88.0f32;

        // Sample cross-section from channel center (z = 0) outward to undisturbed hillside (z = 26).
        let mut profile = Vec::new();
        let mut last_wet_z = 0usize;
        for z in 0..=26usize {
            let (t, w, _r, _l, _s, _) =
                eval_point_from_hits(&st, &hits, 50.0, z as f64, base_h, &hooks);
            if w.is_finite() && w > t + 0.15 {
                last_wet_z = z;
            }
            profile.push((z, t, w));
        }

        assert!(last_wet_z >= 3, "channel center must be wet (last_wet_z={last_wet_z})");

        // 1 block outside the water edge must NOT jump into a sheer retaining wall
        // (old quadratic_relief_damp(24) jumped by +11.5m right at dist = hw).
        let first_dry = profile[last_wet_z + 1].1;
        assert!(
            first_dry - wy_mid < 1.5,
            "sheer vertical wall immediately adjacent to water: first_dry={first_dry:.2}, wy={wy_mid:.2}"
        );
        let toe_step = profile[last_wet_z + 2].1 - first_dry;
        assert!(
            toe_step <= 1.5,
            "talus toe too steep right outside water edge: toe_step={toe_step:.2} m/block"
        );

        // Bank slope must rise monotonically to base_h with bounded per-block steps (graded V-gully)
        // and carve at least 2.5 * hw wide.
        let mut carved_outer_z = last_wet_z;
        let mut max_bank_step = 0.0f32;
        for z in (last_wet_z + 1)..26 {
            let t0 = profile[z].1;
            let t1 = profile[z + 1].1;
            if t0 < base_h - 0.5 {
                carved_outer_z = z;
            }
            assert!(
                t1 + 0.05 >= t0,
                "valley wall should rise monotonically outward: z={z} t0={t0:.2} t1={t1:.2}"
            );
            max_bank_step = max_bank_step.max(t1 - t0);
        }
        assert!(
            (carved_outer_z as f32) >= hw * 2.5,
            "steep gully too narrow: carved_outer_z={carved_outer_z}, hw={hw}"
        );
        assert!(
            max_bank_step < 2.8,
            "valley wall step too sheer for 24m incision: max_bank_step={max_bank_step:.2} m/block"
        );
        assert!(
            (profile[26].1 - base_h).abs() < 1e-3,
            "outer terrain must rejoin base_h cleanly: got {:.3}, expected {base_h:.3}",
            profile[26].1
        );
    }

    #[test]
    fn lowland_meander_banks_taper_smoothly_without_levee_bump_and_with_pointbar_asymmetry() {
        // Curved lowland meander chain bending toward +Z:
        // (0, 0) -> (50, 0) -> (100, 35) -> +Z is inner point-bar beach, -Z is outer cut-bank.
        let box_all = Aabb2::new(-50.0, -50.0, 150.0, 80.0);
        let hw = 6.0f32;
        let vw = 18.5f32;
        let seg0 = BvhPrimitive::RiverSegment {
            chain_idx: 0,
            seg_idx: 0,
            x0: 0.0,
            z0: 0.0,
            x1: 50.0,
            z1: 0.0,
            half_width: hw,
            valley_width: vw,
            water_y0: 66.2,
            water_y1: 66.0,
            depth0: 2.8,
            depth1: 2.8,
            levee_h: 1.4, // legacy non-zero levee height must NOT create artificial levee lips
            reach: ReachKind::Meander,
        };
        let seg1 = BvhPrimitive::RiverSegment {
            chain_idx: 0,
            seg_idx: 1,
            x0: 50.0,
            z0: 0.0,
            x1: 100.0,
            z1: 35.0,
            half_width: hw,
            valley_width: vw,
            water_y0: 66.0,
            water_y1: 65.8,
            depth0: 2.8,
            depth1: 2.8,
            levee_h: 1.4,
            reach: ReachKind::Meander,
        };
        let mut st = make_synthetic_super_tile(
            99,
            vec![(box_all, seg0), (box_all, seg1)],
            Vec::new(),
            Vec::new(),
        );
        st.chains.push(tier0_voronoi::RiverChain {
            chain_id: 0,
            pts_x: vec![0.0, 50.0, 100.0],
            pts_z: vec![0.0, 0.0, 35.0],
            water_y: vec![66.2, 66.0, 65.8],
            bed_y: vec![63.4, 63.2, 63.0],
            discharge: vec![1.0e5; 3],
            sediment: vec![1.0e3; 3],
            slope: vec![0.004; 3],
            half_width: vec![f64::from(hw); 3],
            depth: vec![2.8; 3],
            valley_width: vec![f64::from(vw); 3],
            levee_h: vec![1.4; 3],
            regimes: vec![ReachKind::Meander; 3],
            is_main_stem: true,
        });

        let hits = [0usize, 1usize];
        let hooks = DefaultHydroV21Hooks;

        // 1. No artificial levee bump above surrounding terrain even when base_h is low.
        let low_base = 66.2f32;
        for z in -22..=22 {
            let (t, _w, _r, _l, _s, _) =
                eval_point_from_hits(&st, &hits, 40.0, z as f64, low_base, &hooks);
            assert!(
                t <= low_base + 1e-4,
                "artificial levee bump raised bank above base_h at z={z}: t={t:.3} > base={low_base:.3}"
            );
        }

        // 2. Smooth bank taper and asymmetric inner point-bar (+Z) vs outer cut-bank (-Z).
        let floodplain_h = 69.5f32;
        let (t_inner_mid, _, _, _, _, _) =
            eval_point_from_hits(&st, &hits, 42.0, 11.0, floodplain_h, &hooks);
        let (t_outer_mid, _, _, _, _, _) =
            eval_point_from_hits(&st, &hits, 42.0, -11.0, floodplain_h, &hooks);
        assert!(
            t_inner_mid <= floodplain_h + 1e-4 && t_outer_mid <= floodplain_h + 1e-4,
            "banks must never exceed floodplain_h"
        );
        assert!(
            t_inner_mid < t_outer_mid - 0.15,
            "inner point-bar (+Z) should be gentler/lower than outer cut-bank (-Z): inner={t_inner_mid:.3}, outer={t_outer_mid:.3}"
        );

        // 3. No sheer 2-block dirt box immediately outside the water edge.
        let (t_near_edge, _, _, _, _, _) =
            eval_point_from_hits(&st, &hits, 42.0, 7.5, floodplain_h, &hooks);
        assert!(
            t_near_edge - 66.04 < 1.2,
            "lowland riverbank jumped too sharply at water edge: t={t_near_edge:.3}"
        );
    }

    #[test]
    fn safety_shoulder_blends_smoothly_over_multiple_blocks() {
        // River at wy = 70.0 adjacent to low dry ground at 68.5: safety containment raises the
        // 1-px bank to 70.45, and the exterior shoulder must taper smoothly over 3-4 blocks
        // (~24° slope, <= 0.50 m/block) rather than dropping in a sharp 1-block vertical lip.
        let w = 24usize;
        let h = 24usize;
        let n = w * h;
        let sea = SEA_LEVEL as f32;
        let mut base_f18 = vec![68.5f32; n];
        let mut terrain_h = vec![68.5f32; n];
        let mut water_h = vec![f32::NAN; n];
        let lake_mask = vec![false; n];
        let lake_spill = vec![f32::NAN; n];

        // River along rows 10..=13
        for r in 10..=13 {
            for c in 0..w {
                let idx = r * w + c;
                base_f18[idx] = 68.5;
                terrain_h[idx] = 67.5;
                water_h[idx] = 70.0;
            }
        }

        project_chunk_safety(
            &mut terrain_h,
            &mut water_h,
            &base_f18,
            &lake_mask,
            &lake_spill,
            w,
            h,
            sea,
        );

        // Invariant 2: strictly carve-only above SEA_LEVEL — safety projection must NEVER raise
        // dry banks into artificial berms above base_f18.
        for i in 0..n {
            assert!(
                terrain_h[i] <= base_f18[i] + 1e-5,
                "safety projection raised dry bank into berm at {i}: {} > {}",
                terrain_h[i],
                base_f18[i]
            );
        }
        let audit = audit_grid_safety(&terrain_h, &water_h, &base_f18, &lake_mask, w, h, sea);
        assert_eq!(audit.puddle_1px_cells, 0);
    }

    #[test]
    fn steep_same_chain_water_surface_is_level_across_width_and_confluence_takes_min() {
        // 1. Steep single-chain reach (slope = 0.45, hw = 4.5, 2m segments along -Z):
        //    Same-chain downstream segments within eff_hw must NOT sink the channel centerline
        //    below the adjacent bank edge (formerly caused a 2-block vertical snow/rock chute).
        let box_all = Aabb2::new(-40.0, -40.0, 40.0, 40.0);
        let mut prims = Vec::new();
        for s in 0..20usize {
            let z0 = 20.0 - 2.0 * s as f32;
            let z1 = z0 - 2.0;
            let wy0 = 360.0 + 0.45 * z0;
            let wy1 = 360.0 + 0.45 * z1;
            prims.push((
                box_all,
                BvhPrimitive::RiverSegment {
                    chain_idx: 0,
                    seg_idx: s as u32,
                    x0: 0.0,
                    z0,
                    x1: 0.0,
                    z1,
                    half_width: 4.5,
                    valley_width: 15.0,
                    water_y0: wy0,
                    water_y1: wy1,
                    depth0: 3.0,
                    depth1: 3.0,
                    levee_h: 0.3,
                    reach: ReachKind::AlpineGorge,
                },
            ));
        }
        let st = make_synthetic_super_tile(101, prims, Vec::new(), Vec::new());
        let hits: Vec<usize> = (0..20).collect();
        let hooks = DefaultHydroV21Hooks;

        // Cross-section at z = 0.0 (wy = 360.0): water surface must be level across the channel.
        let mut min_w = f32::INFINITY;
        let mut max_w = f32::NEG_INFINITY;
        for x in -3..=3 {
            let (_t, w, _r, _l, _s, _) =
                eval_point_from_hits(&st, &hits, f64::from(x), 0.0, 362.0, &hooks);
            assert!(w.is_finite(), "expected wet channel at x={x}");
            min_w = min_w.min(w);
            max_w = max_w.max(w);
        }
        assert!(
            max_w - min_w < 0.05,
            "steep same-chain water surface dipped across channel width: min={min_w:.3}, max={max_w:.3}"
        );
        assert!(
            (min_w - 360.0).abs() < 0.05,
            "centerline water_y drifted from exact segment wy=360.0: got {min_w:.3}"
        );

        // 2. Confluence between two distinct chains (chain 0 at wy=100, chain 1 at wy=98.5):
        //    Must take min(wy) across distinct chains so the higher tributary never stamps a disc.
        let conf_prims = vec![
            (
                box_all,
                BvhPrimitive::RiverSegment {
                    chain_idx: 0,
                    seg_idx: 0,
                    x0: -20.0,
                    z0: 0.0,
                    x1: 20.0,
                    z1: 0.0,
                    half_width: 5.0,
                    valley_width: 16.0,
                    water_y0: 98.5,
                    water_y1: 98.5,
                    depth0: 2.5,
                    depth1: 2.5,
                    levee_h: 0.4,
                    reach: ReachKind::Meander,
                },
            ),
            (
                box_all,
                BvhPrimitive::RiverSegment {
                    chain_idx: 1,
                    seg_idx: 0,
                    x0: 0.0,
                    z0: 20.0,
                    x1: 0.0,
                    z1: 2.0,
                    half_width: 4.0,
                    valley_width: 14.0,
                    water_y0: 100.5,
                    water_y1: 100.0,
                    depth0: 2.0,
                    depth1: 2.0,
                    levee_h: 0.4,
                    reach: ReachKind::Meander,
                },
            ),
        ];
        let st_conf = make_synthetic_super_tile(102, conf_prims, Vec::new(), Vec::new());
        let (_t, w_conf, _r, _l, _s, _) =
            eval_point_from_hits(&st_conf, &[0, 1], 0.0, 2.0, 102.0, &hooks);
        assert!(
            (w_conf - 98.5).abs() < 0.05,
            "confluence should take lower distinct-chain water_y=98.5, got {w_conf:.3}"
        );
    }

    #[test]
    fn real_world_rand_mountain_and_gorge_have_no_sheer_water_edge_wall() {
        let seed = crate::seeds::terrain_seed(7314026958261340417);
        let engine = HydroV21Engine::new(seed);

        // rand_mountain near (2236, 7464): steep snowy mountain channel (shifted organically by wandering).
        let z = 7464i32;
        let mut min_w = f32::INFINITY;
        let mut max_w = f32::NEG_INFINITY;
        let mut wet_xs = Vec::new();
        for x in 2200i32..=2272 {
            let ch = engine.eval_chunk_16x16_cached(x.div_euclid(16), z.div_euclid(16), None);
            let idx = (z.rem_euclid(16) as usize) * 16 + (x.rem_euclid(16) as usize);
            let w = ch.water_y[idx];
            if w.is_finite() {
                min_w = min_w.min(w);
                max_w = max_w.max(w);
                wet_xs.push(x);
            } else if !wet_xs.is_empty() {
                break;
            }
        }
        assert!(wet_xs.len() >= 3, "expected wet channel near rand_mountain");
        assert!(
            max_w - min_w < 1.2,
            "rand_mountain water surface not smooth across channel: min={min_w:.2}, max={max_w:.2}"
        );
        let left_bank_x = wet_xs[0] - 1;
        let ch_lb =
            engine.eval_chunk_16x16_cached(left_bank_x.div_euclid(16), z.div_euclid(16), None);
        let lb_t =
            ch_lb.terrain_y[(z.rem_euclid(16) as usize) * 16 + (left_bank_x.rem_euclid(16) as usize)];
        assert!(
            lb_t - max_w < 2.2,
            "sheer bank wall at rand_mountain left edge: bank={lb_t:.2}, water={max_w:.2}"
        );

        // rand_gorge near (6424, 5992): steep channel. Water across first wet run must be smooth.
        let gx = 6424i32;
        let mut gmin_w = f32::INFINITY;
        let mut gmax_w = f32::NEG_INFINITY;
        let mut g_found = false;
        for gz in 5964i32..=6020 {
            let ch = engine.eval_chunk_16x16_cached(gx.div_euclid(16), gz.div_euclid(16), None);
            let idx = (gz.rem_euclid(16) as usize) * 16 + (gx.rem_euclid(16) as usize);
            let w = ch.water_y[idx];
            if w.is_finite() {
                gmin_w = gmin_w.min(w);
                gmax_w = gmax_w.max(w);
                g_found = true;
            } else if g_found {
                break;
            }
        }
        assert!(g_found, "expected wet channel near rand_gorge");
        assert!(
            gmax_w - gmin_w < 1.2,
            "rand_gorge water surface not smooth across channel: min={gmin_w:.2}, max={gmax_w:.2}"
        );
    }

    #[test]
    fn p2_priority_flood_lakes_flat_non_perched_zero_floating_walls() {
        // Verify on real F18 terrain (ETHAN_WORLD_SEED & seed 42069) that Priority-Flood
        // LakeMask lakes have:
        //   - max_lake_spread == 0.00000 m (exact flat water surface)
        //   - 0 perched lakes
        //   - 0 floating water walls
        //   - non-elliptical terrain-following shorelines (no quarry walls / bathtub rings)
        let mut checked_lakes = 0usize;
        let mut max_spread = 0.0f32;
        let mut perched_lakes = 0usize;
        let mut total_floating_walls = 0usize;
        let mut non_elliptical_lakes = 0usize;

        for &(world_seed, tiles) in &[
            (
                7_314_026_958_261_340_417u64,
                &[(15, 4), (16, 4), (4, 11), (10, 4), (10, 5), (12, 10)][..],
            ),
            (42069u64, &[(-1, 11), (0, 11), (1, 1)][..]),
        ] {
            let tseed = crate::seeds::terrain_seed(world_seed);
            let eng = HydroV21Engine::new(tseed);

            let mut seen_ids = std::collections::HashSet::new();
            for &(tx, tz) in tiles {
                let st = eng.super_tile(tx, tz);
                for lm in st.bvh.lake_masks() {
                    if !seen_ids.insert(lm.id) {
                        continue;
                    }
                    let (bx0, bz0, bx1, bz1) = lm.world_bounds();
                    // Clip evaluation window to a bounded box around the lake (up to 192x192)
                    let x0 = (bx0.floor() as i32) - 8;
                    let z0 = (bz0.floor() as i32) - 8;
                    let w = ((bx1.ceil() as i32 - x0 + 9).clamp(24, 192)) as usize;
                    let h = ((bz1.ceil() as i32 - z0 + 9).clamp(24, 192)) as usize;

                    let mut terrain_h = vec![0.0f32; w * h];
                    let mut water_h = vec![f32::NAN; w * h];
                    let mut base_f18 = vec![0.0f32; w * h];
                    let mut lake_mask = vec![false; w * h];

                    let mut min_wy = f32::INFINITY;
                    let mut max_wy = f32::NEG_INFINITY;
                    let mut wet_lake_px = 0usize;
                    let mut shore_perim_px = 0usize;
                    let mut dry_rim_heights = Vec::new();

                    for r in 0..h {
                        for c in 0..w {
                            let wx = x0 + c as i32;
                            let wz = z0 + r as i32;
                            let ch = eng.eval_chunk_16x16_cached(
                                wx.div_euclid(16),
                                wz.div_euclid(16),
                                None,
                            );
                            let li =
                                (wz.rem_euclid(16) as usize) * 16 + (wx.rem_euclid(16) as usize);
                            let idx = r * w + c;
                            let t = ch.terrain_y[li];
                            let wy = ch.water_y[li];
                            let b = ch.base_f18[li];
                            let is_lk = ch.reach[li] == ReachKind::Lake
                                && wy.is_finite()
                                && (wy - t) > safety::WET_EPS
                                && (wy - lm.spill_z).abs() < 0.02;
                            terrain_h[idx] = t;
                            water_h[idx] = wy;
                            base_f18[idx] = b;
                            lake_mask[idx] = ch.reach[li] == ReachKind::Lake;

                            if is_lk {
                                wet_lake_px += 1;
                                min_wy = min_wy.min(wy);
                                max_wy = max_wy.max(wy);
                            }
                        }
                    }

                    if wet_lake_px < 40 {
                        continue;
                    }

                    // Perimeter & dry rim containment check
                    for r in 1..(h - 1) {
                        for c in 1..(w - 1) {
                            let idx = r * w + c;
                            let is_lk = lake_mask[idx]
                                && water_h[idx].is_finite()
                                && (water_h[idx] - terrain_h[idx]) > safety::WET_EPS
                                && (water_h[idx] - lm.spill_z).abs() < 0.02;
                            if !is_lk {
                                continue;
                            }
                            let nbs = [
                                (r - 1) * w + c,
                                (r + 1) * w + c,
                                r * w + (c - 1),
                                r * w + (c + 1),
                            ];
                            for ni in nbs {
                                let n_wet = water_h[ni].is_finite()
                                    && (water_h[ni] - terrain_h[ni]) > safety::WET_EPS;
                                if !n_wet {
                                    shore_perim_px += 1;
                                    dry_rim_heights.push(base_f18[ni]);
                                }
                            }
                        }
                    }

                    let audit = audit_grid_safety(
                        &terrain_h,
                        &water_h,
                        &base_f18,
                        &lake_mask,
                        w,
                        h,
                        SEA_LEVEL as f32,
                    );
                    total_floating_walls += audit.floating_water_cells;

                    let spread = max_wy - min_wy;
                    max_spread = max_spread.max(spread);

                    if !dry_rim_heights.is_empty() {
                        dry_rim_heights.sort_by(f32::total_cmp);
                        let rim_p10 = dry_rim_heights[dry_rim_heights.len() / 10];
                        if min_wy > rim_p10 + 0.5 {
                            perched_lakes += 1;
                        }
                    }

                    // Isoperimetric quotient 4*pi*A / P^2 (circle = 1.0, irregular natural lakes < 0.85)
                    let area = wet_lake_px as f64;
                    let perim = (shore_perim_px as f64).max(1.0);
                    let iso_q = (4.0 * std::f64::consts::PI * area) / (perim * perim);
                    if iso_q < 0.85 {
                        non_elliptical_lakes += 1;
                    }

                    checked_lakes += 1;
                    eprintln!(
                        "P2 REAL LAKE seed={world_seed} id={:#x} spill={:.2}m min_e={:.2}m \
                         area={:.0}m2 wet_1m={wet_lake_px} spread={spread:.5}m iso_q={iso_q:.3} \
                         tarn={} floating={}",
                        lm.id,
                        lm.spill_z,
                        lm.min_elev,
                        lm.area_m2,
                        lm.is_glacial_tarn,
                        audit.floating_water_cells
                    );
                }
            }
        }

        assert!(
            checked_lakes >= 2,
            "expected >= 2 real Priority-Flood lakes across test tiles, got {checked_lakes}"
        );
        assert_eq!(
            max_spread, 0.0,
            "lake water surface must be bit-exact flat (max_lake_spread={max_spread:.5}m)"
        );
        assert_eq!(perched_lakes, 0, "found {perched_lakes} perched Priority-Flood lakes");
        assert_eq!(
            total_floating_walls, 0,
            "found {total_floating_walls} floating water wall cells around Priority-Flood lakes"
        );
        assert!(
            non_elliptical_lakes >= 1,
            "expected natural irregular non-elliptical shorelines across real Priority-Flood lakes"
        );
    }

    #[test]
    fn p2_priority_flood_lake_non_elliptical_shore_and_saddle_outlet_continuity() {
        // Synthetic mountain valley containing an irregular L-shaped depression with a dry
        // peninsula, fed by an upstream valley from the west and draining through a single
        // explicit lowest rim saddle at (sx, sz) = (296, 256) into a steep eastern outlet valley.
        use crate::hydro_v21::tier0_macro_grid::build_macro_basin_tile_with_sampler;
        use crate::hydro_v21::tier1_fine_route::build_fine_route_tile_with_sampler;

        let saddle_x = 296.0f64;
        let saddle_z = 256.0f64;
        let rim_h = 110.0f64;

        let synth = move |wx: f64, wz: f64| -> (f64, f64, f64) {
            // Two overlapping basin lobes forming a non-elliptical L-shape:
            //   Lobe A: centered at (244, 256), rx = 44, rz = 24
            //   Lobe B: centered at (224, 296), rx = 24, rz = 38
            // Protruding dry peninsula in the inner corner around (264, 296)!
            let d_a = ((wx - 244.0) / 44.0).hypot((wz - 256.0) / 24.0);
            let d_b = ((wx - 224.0) / 24.0).hypot((wz - 296.0) / 38.0);
            let d_basin = d_a.min(d_b);

            // Base bowl surrounded by high hills (120..145 m) except a deep eastern outlet
            // gorge starting right at the saddle (296, 256) and running east (wx > 296).
            let mut h = if d_basin < 1.0 {
                // Deep natural bowl down to 103.5 m (6.5 m deep below rim_h = 110.0)
                rim_h - 6.5 * (1.0 - d_basin * d_basin)
            } else {
                // Surrounding ridges rise steeply above 110.0
                rim_h + 14.0 * ((d_basin - 1.0).min(2.0))
            };

            // Add upstream inflow valley from the west (wx < 200, wz ~ 256) feeding high Q into lake
            if wx < 210.0 {
                let valley_z = (wz - 256.0).abs();
                let v_floor = rim_h + (200.0 - wx).max(0.0) * 0.08 + 0.25 * valley_z;
                h = h.min(v_floor);
            }

            // Carve a single low rim saddle notch at (296, 256) opening into an eastern outlet
            // valley (wx >= 288, |wz - 256| small) descending downhill to sea level!
            if wx >= 284.0 {
                let dz = (wz - saddle_z).abs();
                let dx_out = (wx - saddle_x).max(0.0);
                // Saddle crest right at (296, 256) sits at rim_h = 110.0; east of 296 drops smoothly
                let gorge_floor = if wx < saddle_x {
                    // Gently rises from basin floor toward saddle crest at 296
                    let t = ((wx - 284.0) / (saddle_x - 284.0)).clamp(0.0, 1.0);
                    (rim_h - 1.5) * (1.0 - t) + rim_h * t + 0.35 * dz
                } else {
                    (rim_h - 0.10 * dx_out + 0.35 * dz).max(58.0)
                };
                h = h.min(gorge_floor);
            }

            (h, 2.2, 0.55)
        };

        let seed = 9001u64;
        let cfg = Tier0Config::default();
        let l0 = Arc::new(build_macro_basin_tile_with_sampler(
            0,
            0,
            seed,
            cfg.sea_level,
            cfg.q_river_threshold,
            synth,
        ));
        let st = build_fine_route_tile_with_sampler(
            0,
            0,
            seed,
            cfg,
            |_, _| Arc::clone(&l0),
            synth,
        );

        // 1. Find the extracted Priority-Flood LakeMaskPatch for our L-shaped basin
        let lm = st
            .bvh
            .lake_masks()
            .iter()
            .find(|p| p.contains_in_quad(244.0, 256.0))
            .expect("Priority-Flood must extract a LakeMaskPatch for the L-shaped basin");

        eprintln!(
            "P2 SYNTH LAKE: spill_z={:.2}m min_e={:.2}m area={:.0}m2 saddle=({:.1},{:.1}) chains={}",
            lm.spill_z,
            lm.min_elev,
            lm.area_m2,
            lm.spill_x,
            lm.spill_z_coord,
            st.chains.len()
        );

        // Verify exact spill-point saddle detection near (296, 256)
        assert!(
            (lm.spill_x - saddle_x).hypot(lm.spill_z_coord - saddle_z) <= 12.0,
            "detected spill saddle ({:.1},{:.1}) too far from true lowest rim saddle ({saddle_x},{saddle_z})",
            lm.spill_x,
            lm.spill_z_coord
        );
        // Verify non-elliptical L-shape: both Arm A (244, 256) and Arm B (224, 304) are wet,
        // while the protruding inner peninsula at (268, 296) stays DRY and unmodified!
        let hooks = DefaultHydroV21Hooks;
        let mut hits = Vec::new();
        let eval_at = |wx: f64, wz: f64, hits: &mut Vec<usize>| {
            let bh = synth(wx, wz).0 as f32;
            hits.clear();
            st.bvh
                .query_aabb(Aabb2::new(wx as f32, wz as f32, wx as f32, wz as f32), hits);
            (bh, eval_point_from_hits(&st, hits, wx, wz, bh, &hooks))
        };

        let (_, (ta, wa, ra, is_la, _, _)) = eval_at(244.0, 256.0, &mut hits);
        let (_, (tb, wb, rb, is_lb, _, _)) = eval_at(224.0, 304.0, &mut hits);
        let (bp, (_tp, wp, _, is_lp, _, _)) = eval_at(268.0, 296.0, &mut hits);
        let pen_lk = hooks.eval_lake_mask(lm, 268.0, 296.0, bp);
        assert!(is_la && ra == ReachKind::Lake && wa == lm.spill_z && ta < wa);
        assert!(is_lb && rb == ReachKind::Lake && wb == lm.spill_z && tb < wb);
        assert!(
            !is_lp && wp.is_nan() && !pen_lk.is_wet && pen_lk.alpha == 0.0 && pen_lk.bed_y == bp,
            "inner peninsula at (268,296) must stay dry and unmodified by lake: lake_bed={} vs base={bp}, w={wp}",
            pen_lk.bed_y
        );

        // 2. Walk directly from inside the lake (x = 264) through the exact lowest rim saddle
        //    (x = 296) into the downstream outlet river (x = 340) at z = 256 and verify 100%
        //    continuous wet surface (ZERO dry dam!) and ZERO capsule trench inside the lake!
        let mut inside_lake_cnt = 0usize;
        let mut outlet_river_cnt = 0usize;
        let mut min_lk_w = f32::INFINITY;
        let mut max_lk_w = f32::NEG_INFINITY;
        for x in 264..=340 {
            let wx = f64::from(x);
            let wz = saddle_z;
            let (bh, (t, w, _reach, is_lk, _sp, _ba)) = eval_at(wx, wz, &mut hits);
            assert!(
                w.is_finite() && t < w - 0.15,
                "dry dam / pinched outlet at x={x}, z={wz}: t={t:.3}, w={w:.3}, base={bh:.3}, is_lk={is_lk}"
            );
            if is_lk {
                inside_lake_cnt += 1;
                min_lk_w = min_lk_w.min(w);
                max_lk_w = max_lk_w.max(w);
                let pure_lk = hooks.eval_lake_mask(lm, wx, wz, bh);
                assert!(
                    (t - pure_lk.bed_y).abs() < 1e-4,
                    "capsule trench carved inside lake at x={x}: t={t:.3} vs pure_lk={:.3}",
                    pure_lk.bed_y
                );
            } else {
                outlet_river_cnt += 1;
            }
        }
        assert!(inside_lake_cnt >= 20, "expected >= 20 wet lake columns before saddle");
        assert!(outlet_river_cnt >= 30, "expected >= 30 continuous wet outlet columns past saddle");
        assert_eq!(max_lk_w - min_lk_w, 0.0, "lake surface must be exact 0.00000 m flat");
    }

    #[test]
    fn p2_priority_flood_lake_cross_border_seam_invariance_zero_error() {
        // Synthetic irregular Priority-Flood lake centered directly on the L1 512 m border
        // (x = 512.0, z = 256.0), crossing BOTH chunk (16 m) and L1 (512 m) borders!
        use crate::hydro_v21::tier0_macro_grid::build_macro_basin_tile_with_sampler;
        use crate::hydro_v21::tier1_fine_route::build_fine_route_tile_with_sampler;

        let synth = |wx: f64, wz: f64| -> (f64, f64, f64) {
            // Irregular twin-lobe depression spanning x in [460..564] across x = 512!
            let d1 = ((wx - 498.0) / 36.0).hypot((wz - 252.0) / 26.0);
            let d2 = ((wx - 532.0) / 30.0).hypot((wz - 266.0) / 32.0);
            let d = d1.min(d2);
            let rim = 104.0;
            let mut h = if d < 1.0 {
                rim - 5.5 * (1.0 - d * d)
            } else {
                rim + 12.0 * (d - 1.0).min(2.0)
            };
            // Eastern outlet valley draining downhill past x = 564
            if wx >= 554.0 {
                let dz = (wz - 266.0).abs();
                let dx_out = (wx - 562.0).max(0.0);
                let g = if wx < 562.0 {
                    let t = ((wx - 554.0) / 8.0).clamp(0.0, 1.0);
                    (rim - 1.2) * (1.0 - t) + rim * t + 0.35 * dz
                } else {
                    (rim - 0.12 * dx_out + 0.35 * dz).max(58.0)
                };
                h = h.min(g);
            }
            (h, 2.0, 0.5)
        };

        let seed = 7777u64;
        let cfg = Tier0Config::default();
        let l0 = Arc::new(build_macro_basin_tile_with_sampler(
            0,
            0,
            seed,
            cfg.sea_level,
            cfg.q_river_threshold,
            synth,
        ));
        let st_left = build_fine_route_tile_with_sampler(0, 0, seed, cfg, |_, _| Arc::clone(&l0), synth);
        let st_right = build_fine_route_tile_with_sampler(1, 0, seed, cfg, |_, _| Arc::clone(&l0), synth);

        let lm_left = st_left
            .bvh
            .lake_masks()
            .iter()
            .find(|p| p.contains_in_quad(512.0, 256.0))
            .expect("left L1 tile must extract cross-border LakeMaskPatch");
        let lm_right = st_right
            .bvh
            .lake_masks()
            .iter()
            .find(|p| p.contains_in_quad(512.0, 256.0))
            .expect("right L1 tile must extract cross-border LakeMaskPatch");

        // Exact bit-for-bit LakeMaskPatch parity across L1 512 m border!
        assert_eq!(lm_left.id, lm_right.id, "lake ID mismatch across L1 512 m border");
        assert_eq!(
            lm_left.spill_z.to_bits(),
            lm_right.spill_z.to_bits(),
            "spill_z mismatch across L1 512 m border"
        );
        assert_eq!(lm_left.spill_x.to_bits(), lm_right.spill_x.to_bits());
        assert_eq!(
            lm_left.spill_z_coord.to_bits(),
            lm_right.spill_z_coord.to_bits()
        );
        assert_eq!(lm_left.gx0, lm_right.gx0);
        assert_eq!(lm_left.gz0, lm_right.gz0);
        assert_eq!(lm_left.width, lm_right.width);
        assert_eq!(lm_left.height, lm_right.height);
        for (k, (&a, &b)) in lm_left
            .mask_spill_z
            .iter()
            .zip(lm_right.mask_spill_z.iter())
            .enumerate()
        {
            assert_eq!(a.is_nan(), b.is_nan(), "mask NaN mismatch at idx {k}");
            if !a.is_nan() {
                assert_eq!(a.to_bits(), b.to_bits(), "mask value mismatch at idx {k}");
            }
        }

        // 1. Exact 0.000000 m LakeMask evaluation parity across the entire lake footprint
        //    straddling chunk borders (464, 480, 496, 512, 528, 544) and L1 border (512).
        let hooks = DefaultHydroV21Hooks;
        let mut wet_checked = 0usize;
        for iz in 210..=306 {
            for ix in 456..=568 {
                let wx = f64::from(ix);
                let wz = f64::from(iz);
                let bh = synth(wx, wz).0 as f32;
                let sl = hooks.eval_lake_mask(lm_left, wx, wz, bh);
                let sr = hooks.eval_lake_mask(lm_right, wx, wz, bh);
                assert_eq!(sl.is_wet, sr.is_wet);
                assert_eq!(sl.bed_y.to_bits(), sr.bed_y.to_bits());
                assert_eq!(sl.water_y.to_bits(), sr.water_y.to_bits());
                if sl.is_wet {
                    wet_checked += 1;
                }
            }
        }

        // 2. Exact 0.000000 m full column evaluation parity across the PAD=8 L1 border seam band
        //    (x in [504..=520], z in [210..=306]) where adjacent chunks use st_left vs st_right!
        let mut hits_l = Vec::new();
        let mut hits_r = Vec::new();
        let mut seam_wet = 0usize;
        let mut max_t_diff = 0.0f32;
        let mut max_w_diff = 0.0f32;

        for iz in 210..=306 {
            for ix in 504..=520 {
                let wx = f64::from(ix);
                let wz = f64::from(iz);
                let bh = synth(wx, wz).0 as f32;
                let q = Aabb2::new(wx as f32, wz as f32, wx as f32, wz as f32);
                hits_l.clear();
                hits_r.clear();
                st_left.bvh.query_aabb(q, &mut hits_l);
                st_right.bvh.query_aabb(q, &mut hits_r);
                let (tl, wl, rl, _, _, _) =
                    eval_point_from_hits(&st_left, &hits_l, wx, wz, bh, &hooks);
                let (tr, wr, rr, _, _, _) =
                    eval_point_from_hits(&st_right, &hits_r, wx, wz, bh, &hooks);

                max_t_diff = max_t_diff.max((tl - tr).abs());
                assert_eq!(
                    tl.to_bits(),
                    tr.to_bits(),
                    "terrain seam mismatch at ({ix},{iz}): left={tl} right={tr}"
                );
                assert_eq!(
                    wl.is_nan(),
                    wr.is_nan(),
                    "water NaN seam mismatch at ({ix},{iz}): left={wl} right={wr}"
                );
                if !wl.is_nan() {
                    max_w_diff = max_w_diff.max((wl - wr).abs());
                    assert_eq!(
                        wl.to_bits(),
                        wr.to_bits(),
                        "water seam mismatch at ({ix},{iz}): left={wl} right={wr}"
                    );
                    if rl == ReachKind::Lake {
                        seam_wet += 1;
                    }
                }
                assert_eq!(rl, rr, "reach seam mismatch at ({ix},{iz})");
            }
        }

        eprintln!(
            "P2 CROSS-BORDER LAKE SEAM @ x=512: wet_lake_px={wet_checked} seam_wet={seam_wet} \
             max_t_diff={max_t_diff:.6}m max_w_diff={max_w_diff:.6}m"
        );
        assert!(wet_checked >= 1500, "expected >= 1500 wet lake pixels across border");
        assert!(seam_wet >= 400, "expected >= 400 wet lake pixels inside x=504..520 seam band");
        assert_eq!(max_t_diff, 0.0);
        assert_eq!(max_w_diff, 0.0);
    }

    #[test]
    fn rp1_desert_wadi_and_coastal_mouth_continuity() {
        let seed = crate::seeds::terrain_seed(7314026958261340417);
        let engine = HydroV21Engine::new(seed);

        // 1. spot2 (5280, -3408): coastal river chains must carve continuously to sea level
        //    with zero dry gaps at the upland->delta handoff or beach shoreline.
        //    Only the tile's own core and the ±8 m seam band: the outer halo is rendered by the
        //    neighbour tile, whose 4 m thalweg picks there need not match this window's.
        let st2 = engine.super_tile_for_world(5280.0, -3408.0);
        let in_core_band = |x: f64, z: f64| {
            x >= st2.x_min - 8.0 && x < st2.x_max + 8.0 && z >= st2.z_min - 8.0 && z < st2.z_max + 8.0
        };
        for (ci, ch) in st2.chains.iter().take(2).enumerate() {
            for k in 3..ch.pts_x.len() {
                if !in_core_band(ch.pts_x[k], ch.pts_z[k]) {
                    continue;
                }
                let c = engine.sample_column(ch.pts_x[k], ch.pts_z[k]);
                assert!(
                    c.water_y.is_finite() && c.water_y > c.terrain_y + 0.05,
                    "spot2 chain[{ci}] dry gap at k={k}/{} ({:.1},{:.1}): f18={:.2} t={:.2} w={:.2}",
                    ch.pts_x.len(),
                    ch.pts_x[k],
                    ch.pts_z[k],
                    c.base.height,
                    c.terrain_y,
                    c.water_y
                );
            }
        }

        // 2. spot4 (4560, 2064): desert wadi bank steps stay gentle (<= 2.0 m/block in F18;
        //    Pumpkin keenis_rivers further bevels 2-7 block sand banks over 4 blocks)
        let mut max_bank_step = 0.0f32;
        for dz in -24..=24 {
            for dx in -24..=24 {
                let c0 = engine.sample_column(4560.0 + dx as f64, 2064.0 + dz as f64);
                let c1 = engine.sample_column(4560.0 + (dx + 1) as f64, 2064.0 + dz as f64);
                let w0 = c0.water_y.is_finite() && c0.water_y > c0.terrain_y + 0.05;
                let w1 = c1.water_y.is_finite() && c1.water_y > c1.terrain_y + 0.05;
                if w0 != w1 {
                    max_bank_step = max_bank_step.max((c1.terrain_y - c0.terrain_y).abs());
                }
            }
        }
        assert!(
            max_bank_step <= 2.0,
            "spot4 desert wadi bank step too steep: {max_bank_step:.2} m"
        );

        // 3. spot5 (2720, 3360): coastal shoal seabed has smooth slopes (no sheer underwater shelf)
        let mut max_shoal_step = 0.0f32;
        for dx in -40..40 {
            let c0 = engine.sample_column(2720.0 + dx as f64, 3360.0);
            let c1 = engine.sample_column(2720.0 + (dx + 1) as f64, 3360.0);
            max_shoal_step = max_shoal_step.max((c1.terrain_y - c0.terrain_y).abs());
        }
        assert!(
            max_shoal_step <= 1.25,
            "spot5 coastal shoal step too steep: {max_shoal_step:.2} m"
        );
    }

    #[test]
    fn rp3_desert_wadi_spot2_mouth_and_spot5_seabed_proof() {
        let hydro = crate::KeenisHydro::new(crate::seeds::terrain_seed(7314026958261340417));
        let engine = hydro.hydro_v21();

        // 1. spot4 (4560, 2064): hero river remains active & wet near (4555, 2064) with gentle banks
        let mut spot4_wet = 0usize;
        for dx in -16..=16 {
            let c = engine.sample_column(4560.0 + dx as f64, 2064.0);
            if c.water_y.is_finite() && c.water_y > c.terrain_y + 0.05 {
                spot4_wet += 1;
            }
        }
        assert!(
            spot4_wet >= 4,
            "spot4 hero river at z=2064 must remain wet (got {spot4_wet} wet cols)"
        );

        // 2. spot2 (5280, -3408): coastal river mouths carve cleanly through dry delta/beach
        //    sandbars down to f18 < 61.8 (open ocean water), never dammed by dry delta lobes.
        let st2 = engine.super_tile_for_world(5200.0, -3444.0);
        let mut checked_coastal = 0usize;
        for (ci, ch) in st2.chains.iter().enumerate() {
            let near = ch.pts_x.iter().zip(ch.pts_z.iter()).any(|(&x, &z)| {
                (x - 5200.0).abs() <= 140.0 && (z - (-3444.0)).abs() <= 140.0
            });
            if !near {
                continue;
            }
            let n = ch.pts_x.len();
            if n < 10 {
                continue;
            }
            checked_coastal += 1;
            for k in 4..n {
                // Own core and ±8 m seam band only (the outer halo is the neighbour tile's).
                let (x, z) = (ch.pts_x[k], ch.pts_z[k]);
                if x < st2.x_min - 8.0 || x >= st2.x_max + 8.0 || z < st2.z_min - 8.0 || z >= st2.z_max + 8.0
                {
                    continue;
                }
                let c = engine.sample_column(ch.pts_x[k], ch.pts_z[k]);
                if c.base.height >= 61.65 {
                    assert!(
                        c.water_y.is_finite() && c.water_y > c.terrain_y + 0.05,
                        "spot2 chain[{ci}] dammed at k={k}/{n} ({:.1},{:.1}): f18={:.2} t={:.2} w={:.2}",
                        ch.pts_x[k],
                        ch.pts_z[k],
                        c.base.height,
                        c.terrain_y,
                        c.water_y
                    );
                }
            }
        }
        assert!(checked_coastal >= 2, "expected coastal chains near spot2");

        // 3. spot5 (2720, 3360): shallow coastal seabed stays smooth (keep Round 2 win!)
        let mut max_shoal_step = 0.0f32;
        for dx in -40..40 {
            let c0 = engine.sample_column(2720.0 + dx as f64, 3360.0);
            let c1 = engine.sample_column(2720.0 + (dx + 1) as f64, 3360.0);
            max_shoal_step = max_shoal_step.max((c1.terrain_y - c0.terrain_y).abs());
        }
        assert!(
            max_shoal_step <= 1.25,
            "spot5 coastal shoal step regressed: {max_shoal_step:.2} m"
        );
    }

    #[test]
    fn rp4_meander_lake_flare_and_spot4_sinuosity_proof() {
        let hydro = crate::KeenisHydro::new(crate::seeds::terrain_seed(7314026958261340417));
        let engine = hydro.hydro_v21();

        // 1. meander (7304, 5033): inlet stream flares smoothly into the alpine tarn (no Q-tip stick)
        //    while the tarn holds water (Priority-Flood level, held by its moraine crest).
        let st_m = engine.super_tile_for_world(7304.0, 5033.0);
        let tarn = engine.sample_column(7279.0, 5090.0);
        let tarn_wet = tarn.reach == ReachKind::Lake && tarn.water_y > tarn.terrain_y;
        let mut found_flared_inlet = false;
        for ch in &st_m.chains {
            let n = ch.pts_x.len();
            if n < 20 {
                continue;
            }
            let near_end = (ch.pts_x[n - 1] - 7279.0).hypot(ch.pts_z[n - 1] - 5090.0) < 40.0;
            if near_end {
                let hw_up = ch.half_width[n - 13];
                let hw_mouth = ch.half_width[n - 1];
                assert!(
                    !tarn_wet || hw_mouth > hw_up + 0.75,
                    "meander lake inlet must flare smoothly into tarn (up={hw_up:.2}, mouth={hw_mouth:.2})"
                );
                found_flared_inlet = true;
            }
        }
        assert!(found_flared_inlet, "expected meander alpine tarn inlet chain");

        // 2. spot4 (4560, 2064): desert tributaries have organic sinuosity (not ruler-straight ditches)
        let st_s = engine.super_tile_for_world(4560.0, 2064.0);
        let mut sinuous_count = 0usize;
        for ch in &st_s.chains {
            let n = ch.pts_x.len();
            let mut sub_arc = 0.0f64;
            let mut first_k = None;
            let mut last_k = 0usize;
            for k in 0..n {
                if (ch.pts_x[k] - 4560.0).abs() <= 128.0 && (ch.pts_z[k] - 2064.0).abs() <= 128.0 {
                    if first_k.is_none() {
                        first_k = Some(k);
                    }
                    if k > 0 && last_k == k - 1 {
                        sub_arc +=
                            (ch.pts_x[k] - ch.pts_x[k - 1]).hypot(ch.pts_z[k] - ch.pts_z[k - 1]);
                    }
                    last_k = k;
                }
            }
            if let Some(fk) = first_k {
                let chord = (ch.pts_x[last_k] - ch.pts_x[fk]).hypot(ch.pts_z[last_k] - ch.pts_z[fk]);
                if chord > 80.0 && sub_arc / chord >= 1.035 {
                    sinuous_count += 1;
                }
            }
        }
        assert!(
            sinuous_count >= 2,
            "expected >= 2 sinuous continuous desert channels near spot4, got {sinuous_count}"
        );
    }

    #[test]
    fn rp5_spot4_dead_end_removal_and_spot1_continuity_proof() {
        let hydro = crate::KeenisHydro::new(crate::seeds::terrain_seed(7314026958261340417));
        let engine = hydro.hydro_v21();

        // 1. spot4 (4560, 2064): zero mid-slope dead-end mouths in the desert zone
        //    (4400..4604, 2060..2200) — every chain must terminate at a confluence, sea level,
        //    or L1 tile border — while the continuous hero desert wadi remains wet and wide.
        let st4 = engine.super_tile_for_world(4560.0, 2064.0);
        for (ci, ch) in st4.chains.iter().enumerate() {
            let ex = *ch.pts_x.last().unwrap();
            let ez = *ch.pts_z.last().unwrap();
            if (4400.0..4604.0).contains(&ex) && (2060.0..2200.0).contains(&ez) {
                let joins_another = st4.chains.iter().enumerate().any(|(oj, och)| {
                    oj != ci
                        && och
                            .pts_x
                            .iter()
                            .zip(och.pts_z.iter())
                            .any(|(&x, &z)| (x - ex).hypot(z - ez) <= 12.0)
                });
                assert!(
                    joins_another,
                    "spot4 dead-end desert mouth: ch[{ci}] ends mid-slope at ({ex:.1},{ez:.1})"
                );
            }
        }
        let mut spot4_wet = 0usize;
        for dx in -16..=16 {
            let c = engine.sample_column(4560.0 + dx as f64, 2064.0);
            if c.water_y.is_finite() && c.water_y > c.terrain_y + 0.05 {
                spot4_wet += 1;
            }
        }
        assert!(
            spot4_wet >= 4,
            "spot4 desert wadi must have >= 4 wet cols at z=2064, got {spot4_wet}"
        );

        // 2. spot1 (5158, 6862): savanna stream starts up-valley (z < 6800) and flows
        //    100% continuously through the spot1 reach with zero dry gaps and full natural width.
        let st1 = engine.super_tile_for_world(5158.0, 6862.0);
        let mut found_spot1_stream = false;
        for ch in &st1.chains {
            let mut near_wet = 0usize;
            let mut near_dry = 0usize;
            let mut max_near_hw = 0.0f64;
            for k in 0..ch.pts_x.len() {
                if (ch.pts_x[k] - 5158.0).hypot(ch.pts_z[k] - 6862.0) <= 140.0 {
                    max_near_hw = max_near_hw.max(ch.half_width[k]);
                    let c = engine.sample_column(ch.pts_x[k], ch.pts_z[k]);
                    if c.water_y.is_finite() && c.water_y > c.terrain_y + 0.05 {
                        near_wet += 1;
                    } else {
                        near_dry += 1;
                    }
                }
            }
            if near_wet >= 80 {
                assert!(
                    ch.pts_z[0] < 6800.0,
                    "spot1 savanna stream must start up-valley (z < 6800), got z={:.1}",
                    ch.pts_z[0]
                );
                assert_eq!(
                    near_dry, 0,
                    "spot1 savanna stream must have 0 dry gaps through reach, got {near_dry}"
                );
                assert!(
                    max_near_hw >= 1.8,
                    "spot1 savanna stream must reach natural width >= 1.8 hw, got {max_near_hw:.2}"
                );
                found_spot1_stream = true;
            }
        }
        assert!(found_spot1_stream, "expected continuous savanna stream near spot1");
    }
}
