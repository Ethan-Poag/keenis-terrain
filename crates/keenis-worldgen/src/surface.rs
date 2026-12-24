//! The Keenis surface model (Formula 10 block parity).
//!
//! In a Keenis world the surface stage and the decoration stage follow the shared
//! [`keenis_terrain`] crate, so the client's far view (which calls the same crate) draws the
//! blocks the server places:
//!
//! * [`KeenisSurface`] holds the world's [`SurfaceRules`], height field and `keenis:roughness`
//!   sampler, built once with the generator (`Some` only when `keenis_rekey` is on, so every
//!   other world keeps the vanilla code paths).
//! * [`KeenisSurface::floor_state`] is the column's top block (surface stage).
//! * [`KeenisSurface::strata_state`] and [`KeenisSurface::band_state`] replace the pack's
//!   strata and the badlands bands below the top block.
//!
//! Everything here is a pure function of the world seed and the position.

use std::cell::Cell;
use std::sync::Arc;

use keenis_terrain::blocks::{Biome as KBiome, Block as KBlock};
use keenis_terrain::field::KeenisField;
use keenis_terrain::hydro::HydroColumn;
use keenis_terrain::karst::ColumnKarstPrep;
use keenis_terrain::snow_band::{self, TerrainGeom};
use keenis_terrain::strata::StrataChunkLattice;
use keenis_terrain::surface_rules::{Relief, SurfaceRules, TopInput};
use keenis_terrain::{
    ColumnContext, KarstField, KeenisErosion, KeenisHydro, column_context_from_erosion_with_hydro,
};

use crate::host::{BlockPalette, ChunkWriter, Noise3, StateId};
use crate::plan::{ModelTops, PlanSource, TOPS_MARGIN, TOPS_SIDE};
use crate::rivers::{ChunkPlan, Mark, PlanColumn, RiverColumn, RiverShaper};

/// Side of the surface model's cell in blocks (`surface_model::CELL_XZ`).
const CELL: usize = 4;
/// Alpine snow the crate's snow band always keeps: at or above this Y a snow block stays.
pub const SNOW_ALWAYS_Y: i32 = 1560;
/// The far view's sea rule: columns below this Y read as water (trees and seaweed only).
const FAR_SEA_Y: i32 = 62;

/// The decoration step (vanilla's `VEGETAL_DECORATION`) trees, seagrass and kelp are placed in.
pub const VEGETAL_STEP: usize = 9;

/// The far view's inputs at one column: what both the far view and the server derive from the
/// model alone (no real blocks). Trees and seaweed decide from these.
#[derive(Clone, Copy, Debug)]
pub struct FarColumn {
    /// The model top block y.
    pub y: i32,
    /// The biome stored at the model top (inside the chunk).
    pub biome: KBiome,
    /// Field slope over 4 blocks ([`KeenisSurface::far_slope`]).
    pub slope: f32,
    /// Water above the model top by the far sea rule ([`far_water_depth`]).
    pub water_depth: Option<i32>,
    /// The crate's top block over those inputs (dry-ceiling, far water).
    pub floor: KBlock,
}

/// One floor block (the topmost solid block of a column) as the surface stage sees it.
///
/// `biome` is a closure so the lookups behind it (the feathering reads up to eight neighbour
/// quarts) run only for the columns whose top block reads the biome.
pub struct Floor<B: FnOnce() -> KBiome> {
    pub x: i32,
    pub z: i32,
    /// Real Y of the floor block.
    pub y: i32,
    /// The model top of the column (`model_tops`), the Y the crate rules are evaluated at.
    pub model_y: i32,
    /// The biome the top block sees at `model_y` (the host's `quart_biome`); called at most once, and
    /// only when the crate's top-block rules read the biome ([`SurfaceRules::top_block_lazy`]).
    pub biome: B,
    /// Relief of the model tops around the column ([`KeenisSurface::relief`]).
    pub relief: Relief,
    /// Fluid blocks directly above the floor (`None` when dry).
    pub water_depth: Option<i32>,
    /// Vanilla `on_ceiling` at this block: air right below.
    pub ceiling: bool,
}

/// The Keenis surface of one world.
pub struct KeenisSurface {
    rules: SurfaceRules,
    field: Arc<KeenisField>,
    hydro: Arc<KeenisHydro>,
    erosion: Arc<KeenisErosion>,
    /// Seam-free 3D karst evaluator (cliffside cave alcoves and differential-erosion overhangs).
    karst: KarstField,
    /// Whether hydro's rivers shape the surface (on for a server; tests of the bare field turn it off).
    rivers: bool,
    /// The river shape (shared with the river carver), which also owns the roughness sampler.
    shaper: Arc<RiverShaper>,
}

impl KeenisSurface {
    /// The surface of the world of `world_seed`, sampling `roughness` as `keenis:roughness`.
    #[must_use]
    pub fn new(world_seed: u64, roughness: Arc<dyn Noise3>) -> Self {
        let terrain_seed = keenis_terrain::seeds::terrain_seed(world_seed);
        let field = KeenisField::shared(terrain_seed);
        let hydro = KeenisHydro::shared(terrain_seed);
        let erosion = KeenisErosion::shared(terrain_seed);
        Self {
            rules: SurfaceRules::new(terrain_seed),
            shaper: Arc::new(RiverShaper::new(
                Arc::clone(&hydro),
                Arc::clone(&field),
                Arc::clone(&erosion),
                roughness,
            )),
            field,
            hydro,
            erosion,
            karst: KarstField::new(terrain_seed),
            rivers: true,
        }
    }

    #[must_use]
    pub const fn rules(&self) -> &SurfaceRules {
        &self.rules
    }

    #[must_use]
    pub fn field(&self) -> &KeenisField {
        &self.field
    }

    #[must_use]
    pub fn hydro(&self) -> &KeenisHydro {
        &self.hydro
    }

    /// The 3D karst evaluator for this world (cliffside cave alcoves and overhangs).
    #[must_use]
    pub const fn karst(&self) -> &KarstField {
        &self.karst
    }

    /// The post-hydro erosion model for this world.
    #[must_use]
    pub fn erosion(&self) -> &KeenisErosion {
        &self.erosion
    }

    /// Column context for 3D karst density evaluation at world block `(x, z)`.
    ///
    /// Delegates directly to `keenis_terrain::column_context_from_erosion_with_hydro` (Karst v2
    /// smooth 2D EDT `water_safety_from_edt`), guaranteeing 0-ULP lockstep with
    /// `ChunkTerrainGrid::karst_context` and `ChunkKarstPlan::build_chunk_plan`.
    #[must_use]
    #[inline]
    pub fn karst_column_context(&self, x: i32, z: i32) -> ColumnContext {
        let river_buffer = self.karst.params().sinkhole_river_buffer;
        let hc = self.hydro.sample_column(f64::from(x), f64::from(z));
        column_context_from_erosion_with_hydro(&self.erosion, x, z, &hc, river_buffer)
    }

    /// Fast karst ceiling block using a precomputed [`ColumnKarstPrep`] (0-ULP identical to
    /// [`Self::karst_ceiling_state`]).
    #[must_use]
    #[inline]
    pub fn karst_ceiling_state_with_prep(
        &self,
        x: i32,
        y: i32,
        z: i32,
        prep: &ColumnKarstPrep,
    ) -> Option<KBlock> {
        if prep.alcove_density_delta(y - 1) >= -0.04 {
            return None;
        }
        Some(self.karst.alcove_ceiling_block(x, y, z))
    }

    /// Optional dripstone/tuff/stone ceiling block for a solid block directly above a carved
    /// karst cliffside cave alcove. Returns `None` outside active karst alcove ceilings.
    #[must_use]
    #[inline]
    pub fn karst_ceiling_state(
        &self,
        x: i32,
        y: i32,
        z: i32,
        ctx: &ColumnContext,
    ) -> Option<KBlock> {
        if ctx.water_safety <= 0.0 || self.karst.alcove_density_delta(x, y - 1, z, ctx) >= -0.04 {
            return None;
        }
        self.karst.surface_block_hint(x, y, z, ctx, true)
    }

    /// What hydro makes of column (`x`, `z`), `None` where the noise terrain stands
    /// (see `RiverShaper::river_column`).
    #[must_use]
    pub fn river_column(&self, x: i32, z: i32) -> Option<RiverColumn> {
        if self.rivers {
            self.shaper.river_column(x, z)
        } else {
            None
        }
    }

    /// The plan of chunk (`cx`, `cz`) if the rivers are on, for guards that need many columns.
    #[must_use]
    pub fn river_plan(&self, cx: i32, cz: i32) -> Option<Arc<ChunkPlan>> {
        self.rivers.then(|| self.shaper.plan(cx, cz))
    }

    /// The river shape of this world (shared with the river carver).
    #[must_use]
    pub const fn shaper(&self) -> &Arc<RiverShaper> {
        &self.shaper
    }

    /// The hydro column at (`x`, `z`). Hydro v2.1 bakes Kinoshita meanders directly into world
    /// coordinates, so no secondary meander warp is applied.
    #[must_use]
    pub fn hydro_column(&self, x: i32, z: i32) -> keenis_terrain::HydroColumn {
        self.hydro.sample_column(f64::from(x), f64::from(z))
    }

    /// Turns the rivers on or off (on by default).
    pub const fn set_rivers(&mut self, on: bool) {
        self.rivers = on;
    }

    /// Fast [`Self::model_tops`] using cached 4×4 natural cells and at most 9 chunk-plan lookups
    /// (reusing `center_plan` when already fetched) instead of 576 `river_column` lookups.
    #[must_use]
    pub fn model_tops_fast(
        &self,
        chunk_x: i32,
        chunk_z: i32,
        center_plan: Option<&Arc<ChunkPlan>>,
    ) -> ModelTops {
        let _stage_timer = keenis_terrain::stage_timers::scope(
            keenis_terrain::stage_timers::Stage::ModelTopsFast,
        );
        let margin = TOPS_MARGIN as i32;
        let (x0, z0) = (chunk_x * 16 - margin, chunk_z * 16 - margin);
        let mut out = [[0; TOPS_SIDE]; TOPS_SIDE];
        for cell_z in 0..TOPS_SIDE / CELL {
            for cell_x in 0..TOPS_SIDE / CELL {
                let cell = self
                    .shaper
                    .natural_cell_cached(x0 + (cell_x * CELL) as i32, z0 + (cell_z * CELL) as i32);
                for (dz, row) in cell.iter().enumerate() {
                    for (dx, top) in row.iter().enumerate() {
                        out[cell_z * CELL + dz][cell_x * CELL + dx] = *top;
                    }
                }
            }
        }
        if !self.rivers {
            return out;
        }
        // Apply river beds from the 3×3 chunk plans covering [x0..x0+24, z0..z0+24]
        // (at most 9 plan lookups instead of 576).
        for ncz in -1i32..=1 {
            let cz = chunk_z + ncz;
            let z_lo = (cz * 16).max(z0);
            let z_hi = (cz * 16 + 16).min(z0 + TOPS_SIDE as i32);
            if z_lo >= z_hi {
                continue;
            }
            for ncx in -1i32..=1 {
                let cx = chunk_x + ncx;
                let x_lo = (cx * 16).max(x0);
                let x_hi = (cx * 16 + 16).min(x0 + TOPS_SIDE as i32);
                if x_lo >= x_hi {
                    continue;
                }
                let owned_plan;
                let plan: &ChunkPlan = if ncx == 0
                    && ncz == 0
                    && let Some(cp) = center_plan
                {
                    cp.as_ref()
                } else {
                    owned_plan = self.shaper.plan(cx, cz);
                    owned_plan.as_ref()
                };
                if !plan.has_any() {
                    continue;
                }
                for wz in z_lo..z_hi {
                    let dz = (wz - z0) as usize;
                    let lz = (wz & 15) as usize;
                    for wx in x_lo..x_hi {
                        let lx = (wx & 15) as usize;
                        if let Some(col) = plan.get(lx, lz) {
                            out[dz][(wx - x0) as usize] = col.bed;
                        }
                    }
                }
            }
        }
        out
    }

    /// The model top block of every column of chunk (`chunk_x`, `chunk_z`) and a 4-block margin,
    /// indexed `[local_z + 4][local_x + 4]`: `surface_model::surface_y` per column (computed 4 x 4
    /// cell by cell), or `floor(field height)` where the model finds no surface.
    #[must_use]
    pub fn model_tops(&self, chunk_x: i32, chunk_z: i32) -> ModelTops {
        self.model_tops_fast(chunk_x, chunk_z, None)
    }

    /// The relief of the model tops around chunk column (`local_x`, `local_z`).
    #[must_use]
    pub fn relief(tops: &ModelTops, local_x: usize, local_z: usize) -> Relief {
        let (cx, cz) = (local_x + TOPS_MARGIN, local_z + TOPS_MARGIN);
        Relief::from_tops(|dx, dz| {
            tops[cz.wrapping_add_signed(dz as isize)][cx.wrapping_add_signed(dx as isize)]
        })
    }

    /// The far inputs of column (`x`, `z`) of `chunk`, from its margin-extended `tops`.
    #[must_use]
    pub fn far_column(
        &self,
        chunk: &impl ChunkWriter,
        tops: &ModelTops,
        x: i32,
        z: i32,
    ) -> FarColumn {
        let (lx, lz) = (
            (x - chunk.chunk_x() * 16) as usize,
            (z - chunk.chunk_z() * 16) as usize,
        );
        let y = tops[lz + TOPS_MARGIN][lx + TOPS_MARGIN];
        let biome = chunk.biome(x, y, z);
        let geom = snow_band::final_geom(&self.erosion, x, z, snow_band::SLOPE_STEP as i32);
        let slope = geom.slope;
        let river = self.river_column(x, z);
        let water_depth = river.map_or_else(
            || far_water_depth(y),
            |river| river.water_top.map(|top| top - y).filter(|d| *d >= 1),
        );
        let hydro_col = self.hydro_column(x, z);
        let floor = self.rules.top_block_with_geom_and_hydro(
            &TopInput {
                x,
                z,
                y,
                biome,
                relief: Self::relief(tops, lx, lz),
                water_depth,
                field_height: self.field_height(x, z),
                ceiling: false,
            },
            &hydro_col,
            geom,
        );
        // The model top of a river column is its planned bed, where `floor_state` puts the mark.
        let floor = river
            .and_then(|r| r.mark)
            .map_or(floor, |mark| marked(floor, mark));
        FarColumn {
            y,
            biome,
            slope,
            water_depth,
            floor,
        }
    }

    /// Post-hydro, post-CNN eroded slope over 4 blocks at column (`x`, `z`), matching the far view.
    #[must_use]
    pub fn far_slope(&self, x: i32, z: i32) -> f32 {
        snow_band::final_slope(&self.erosion, x, z, 4)
    }

    /// `(field_height, sedimentary_flatness)` at `(x, z)`, memoised per thread for the active
    /// column (strata queries every block of a cliff column).
    #[inline]
    fn strata_column_info(&self, x: i32, z: i32) -> (f32, f32) {
        thread_local! {
            static LAST: Cell<(u64, i32, i32, f32, f32)> =
                const { Cell::new((0, i32::MIN, i32::MIN, 0.0, 0.0)) };
        }
        let seed = self.erosion.seed();
        let (last_seed, last_x, last_z, height, sed) = LAST.get();
        if (last_seed, last_x, last_z) == (seed, x, z) {
            return (height, sed);
        }
        let (fx, fz) = (f64::from(x), f64::from(z));
        let height = self.field.sample_column(fx, fz).height;
        let sed = self.field.sedimentary_flatness_at(fx, fz);
        LAST.set((seed, x, z, height, sed));
        (height, sed)
    }

    /// The field's height at the column, memoised for the column the thread works on.
    #[must_use]
    pub fn field_height(&self, x: i32, z: i32) -> f32 {
        self.strata_column_info(x, z).0
    }

    /// The strata rock at (`x`, `y`, `z`), with the stone veins over it, reusing precomputed
    /// `field_height` from [`KeenisChunkPlan`](crate::plan::KeenisChunkPlan) and exact
    /// `sedimentary_flatness`.
    #[must_use]
    #[inline]
    pub fn strata_state_with_field_h(&self, x: i32, y: i32, z: i32, field_height: f32) -> KBlock {
        let (_, sed) = self.strata_column_info(x, z);
        self.rules
            .vein(x, y, z)
            .unwrap_or_else(|| self.rules.strata_with_province(x, y, z, field_height, sed))
    }

    /// A chunk strata lattice for the 16×16 footprint at (`x0`, `z0`), pre-sized for world
    /// `y_lo..=y_hi`, to share across the footprint's [`Self::fill_strata_states_in`] calls.
    #[must_use]
    pub fn strata_lattice(&self, x0: i32, z0: i32, y_lo: i32, y_hi: i32) -> StrataChunkLattice {
        self.rules.strata_lattice(x0, z0, y_lo, y_hi)
    }

    /// Fill `out[k]` with [`Self::strata_state_with_field_h`] at (`x`, `y_hi - k`, `z`) for `y`
    /// from `y_hi` down to `y_lo`: bit-identical, with the column's sedimentary flatness sampled
    /// once and no per-block thread-local lookups.
    ///
    /// # Panics
    ///
    /// If `out.len()` is not the number of blocks in `y_lo..=y_hi`.
    pub fn fill_strata_states(
        &self,
        x: i32,
        z: i32,
        y_hi: i32,
        y_lo: i32,
        field_height: f32,
        out: &mut [KBlock],
    ) {
        let _stage_timer =
            keenis_terrain::stage_timers::scope(keenis_terrain::stage_timers::Stage::StrataFill);
        let sed = self.sedimentary_flatness(x, z);
        self.rules
            .fill_strata_column(x, z, y_hi, y_lo, field_height, sed, out);
    }

    /// [`Self::fill_strata_states`] sharing the jitter/wobble noise corners of the chunk
    /// `lattice` (from [`Self::strata_lattice`]); columns outside its footprint fall back to the
    /// per-column path.
    ///
    /// # Panics
    ///
    /// If `out.len()` is not the number of blocks in `y_lo..=y_hi`.
    #[expect(clippy::too_many_arguments)]
    pub fn fill_strata_states_in(
        &self,
        lattice: &mut StrataChunkLattice,
        x: i32,
        z: i32,
        y_hi: i32,
        y_lo: i32,
        field_height: f32,
        out: &mut [KBlock],
    ) {
        let _stage_timer =
            keenis_terrain::stage_timers::scope(keenis_terrain::stage_timers::Stage::StrataFill);
        let sed = self.sedimentary_flatness(x, z);
        self.rules
            .fill_strata_column_in(lattice, x, z, y_hi, y_lo, field_height, sed, out);
    }

    /// The field's sedimentary flatness at column (`x`, `z`) (unmemoised).
    #[inline]
    fn sedimentary_flatness(&self, x: i32, z: i32) -> f32 {
        self.field
            .sedimentary_flatness_at(f64::from(x), f64::from(z))
    }

    /// The strata rock at (`x`, `y`, `z`), with the stone veins over it, using the exact
    /// `(field_height, sedimentary_flatness)` contract shared with `erosion_cnn`.
    #[must_use]
    pub fn strata_state(&self, x: i32, y: i32, z: i32) -> KBlock {
        let (h, sed) = self.strata_column_info(x, z);
        self.rules
            .vein(x, y, z)
            .unwrap_or_else(|| self.rules.strata_with_province(x, y, z, h, sed))
    }

    /// The badlands band block at (`x`, `y`, `z`).
    #[must_use]
    pub fn band_state(&self, x: i32, y: i32, z: i32) -> KBlock {
        self.rules.band(x, y, z)
    }

    /// Fast [`Self::floor_state`] reusing precomputed `hydro_col`, `geom`, `field_height`,
    /// `river_col`, and `snows` from [`KeenisChunkPlan`](crate::plan::KeenisChunkPlan) (0-ULP
    /// identical to [`Self::floor_state`]).
    #[must_use]
    #[expect(clippy::too_many_arguments)]
    pub fn floor_state_with_plan<B: FnOnce() -> KBiome>(
        &self,
        floor: Floor<B>,
        _rule: Option<StateId>,
        hydro_col: &HydroColumn,
        geom: TerrainGeom,
        field_height: f32,
        river_col: Option<&PlanColumn>,
        snows: bool,
    ) -> Option<KBlock> {
        let is_dry = floor.water_depth.is_none_or(|d| d <= 0);
        let snow = KBlock::SnowBlock;
        if is_dry && snows {
            return Some(snow);
        }
        let mark = river_col
            .filter(|river| river.bed == floor.y)
            .and_then(|river| mark_for_floor(river.mark, floor.ceiling));
        let top = self.rules.top_block_lazy_with_geom_and_hydro(
            &TopInput {
                x: floor.x,
                z: floor.z,
                y: floor.model_y,
                biome: KBiome::Other,
                relief: floor.relief,
                water_depth: floor.water_depth,
                field_height,
                ceiling: floor.ceiling,
            },
            hydro_col,
            geom,
            floor.biome,
        );
        let top = mark.map_or(top, |mark| marked(top, mark));
        Some(top)
    }

    /// The block to put at `floor` instead of what the material rule chose (`rule`), or `None`
    /// to keep `rule`: Keenis alpine snow stays, everything else is the crate's top block.
    #[must_use]
    pub fn floor_state<B: FnOnce() -> KBiome>(
        &self,
        floor: Floor<B>,
        _rule: Option<StateId>,
    ) -> Option<KBlock> {
        let is_dry = floor.water_depth.is_none_or(|d| d <= 0);
        let snow = KBlock::SnowBlock;
        if is_dry && snow_band::column_snows_eroded(&self.erosion, floor.x, floor.z, floor.y) {
            return Some(snow);
        }
        let mark = self
            .river_column(floor.x, floor.z)
            .filter(|river| river.bed == floor.y)
            .and_then(|river| mark_for_floor(river.mark, floor.ceiling));
        let hydro_col = self.hydro_column(floor.x, floor.z);
        let geom = snow_band::final_geom(
            &self.erosion,
            floor.x,
            floor.z,
            snow_band::SLOPE_STEP as i32,
        );
        // `TopInput.biome` is a placeholder here: the lazy rules read `floor.biome` instead.
        let top = self.rules.top_block_lazy_with_geom_and_hydro(
            &TopInput {
                x: floor.x,
                z: floor.z,
                y: floor.model_y,
                biome: KBiome::Other,
                relief: floor.relief,
                water_depth: floor.water_depth,
                field_height: self.field_height(floor.x, floor.z),
                ceiling: floor.ceiling,
            },
            &hydro_col,
            geom,
            floor.biome,
        );
        // A sand or gravel bar, beach or point bar of the river plan (snow stays snow).
        let top = mark.map_or(top, |mark| marked(top, mark));
        Some(top)
    }

    /// Subsurface cliff & arid mesa override for `depth_below_top` (`stone_depth_above`) in `2..=8`.
    ///
    /// Fixes `D2-P0-5`:
    /// 1. On steep cliffs (`d4 >= 4 || steep`, `depth_below_top <= 4`) or wherever the column's
    ///    top surface block is exposed cliff rock / bedrock strata (`depth_below_top <= 8`),
    ///    replaces vanilla `Dirt`/soil (and lowland default stone) with geological `strata_state`
    ///    so cliff faces never expose brown `Dirt` bands underneath 1-block rock caps.
    /// 2. On `Badlands` / `ErodedBadlands` / `WoodedBadlands` walls below the alpine ceiling,
    ///    preserves banded terracotta / red sandstone instead of letting `overworld.json` paint
    ///    gray alpine strata or `Dirt` beneath red terracotta walls.
    /// 3. On steep `Desert` canyon walls below the alpine ceiling, preserves `Sandstone` /
    ///    `Terracotta` instead of `Dirt` or gray alpine strata.
    ///
    /// `top_state` and `rule` are host states, classified through `palette`.
    #[must_use]
    #[expect(clippy::too_many_arguments)]
    #[expect(
        clippy::manual_range_contains,
        reason = "the bounds read like the tuned thresholds they are"
    )]
    pub fn subsurface_state(
        &self,
        palette: &impl BlockPalette,
        x: i32,
        y: i32,
        z: i32,
        depth_below_top: i32,
        top_state: StateId,
        relief: Relief,
        biome: impl FnOnce() -> KBiome,
        rule: Option<StateId>,
    ) -> Option<KBlock> {
        if !(2..=8).contains(&depth_below_top) {
            return None;
        }
        let steep_cliff = relief.d4 >= 4 || relief.steep;
        let moderate_wall = relief.d4 >= 3 || relief.steep;
        let top_is_arid = palette.is_terracotta_or_red_sandstone(top_state);
        let top_is_rock = palette.is_cliff_rock(top_state);

        // Fast path: flat/gentle lowland non-rock, non-arid columns (e.g. plains grass over dirt)
        // never need biome lookup or subsurface override.
        if !top_is_arid && !top_is_rock && !moderate_wall && !(190..920).contains(&y) {
            return None;
        }

        // Check arid badlands/mesa and steep desert canyon walls first so they never fall
        // through to gray alpine strata or brown dirt.
        if top_is_arid || (y >= 74 && y < 920 && (moderate_wall || y >= 190)) {
            let b = biome();
            let arid_ceiling =
                850 + keenis_terrain::dither::height_threshold_jitter(x, z).round() as i32;
            match b {
                KBiome::Badlands | KBiome::ErodedBadlands | KBiome::WoodedBadlands
                    if top_is_arid || (y >= 74 && y < arid_ceiling) =>
                {
                    if moderate_wall || top_is_arid {
                        if palette.is_red_sandstone(top_state) && depth_below_top == 2 {
                            return Some(KBlock::RedSandstone);
                        }
                        return Some(self.band_state(x, y, z));
                    }
                    // Gentle WoodedBadlands plateau top: keep 1 block of dirt under grass at depth 2,
                    // but never expose gray alpine strata below it.
                    if depth_below_top >= 3 || rule.is_some_and(|id| palette.is_cliff_rock(id)) {
                        return Some(self.band_state(x, y, z));
                    }
                    return None;
                }
                KBiome::Desert if moderate_wall && y >= 74 && y < arid_ceiling => {
                    if y >= 100
                        && matches!(
                            self.rules.band(x, y, z),
                            KBlock::OrangeTerracotta
                                | KBlock::YellowTerracotta
                                | KBlock::BrownTerracotta
                        )
                    {
                        return Some(KBlock::Terracotta);
                    }
                    return Some(KBlock::Sandstone);
                }
                _ => {}
            }
        }

        // Lowland & mountain cliffs: prevent Dirt/soil exposure underneath rock caps or on steep cliffs.
        if top_is_rock {
            if depth_below_top <= 4 || rule.is_some_and(|id| palette.is_soil(id)) {
                return Some(self.strata_state(x, y, z));
            }
            return None;
        }
        if steep_cliff && depth_below_top <= 4 && rule.is_some_and(|id| palette.is_soil(id)) {
            return Some(self.strata_state(x, y, z));
        }
        None
    }
}

/// The river `mark` a floor block takes: none on a ceiling (air right below), where the rules
/// avoid loose blocks (sand and gravel would fall). `far_column` has no ceiling, so it keeps the mark.
const fn mark_for_floor(mark: Option<Mark>, ceiling: bool) -> Option<Mark> {
    if ceiling { None } else { mark }
}

/// The crate block of a river `mark` over the block `top` the rules chose.
///
/// Alpine snow is always kept; `Mark::Sand` also defers to richer riparian, delta, upland-cobble,
/// and badlands surface blocks already chosen by `SurfaceRules` so flat sand never clobbers delta
/// marshes, cobble bars, or terracotta banks (Wave-2 D2-P0-2 / D2-P1-4).
#[expect(
    clippy::match_same_arms,
    reason = "the kept-top groups are separate rules (any mark, sand only)"
)]
const fn marked(top: KBlock, mark: Mark) -> KBlock {
    match (top, mark) {
        (KBlock::SnowBlock, _) => top,
        // Never stamp gray gravel slabs onto badlands terracotta or desert/beach sand.
        (
            KBlock::Terracotta
            | KBlock::WhiteTerracotta
            | KBlock::OrangeTerracotta
            | KBlock::YellowTerracotta
            | KBlock::BrownTerracotta
            | KBlock::RedTerracotta
            | KBlock::LightGrayTerracotta
            | KBlock::RedSand
            | KBlock::RedSandstone
            | KBlock::Sandstone,
            _,
        ) => top,
        (
            KBlock::Mud
            | KBlock::Clay
            | KBlock::MossBlock
            | KBlock::Podzol
            | KBlock::CoarseDirt
            | KBlock::Gravel
            | KBlock::Andesite
            | KBlock::Stone,
            Mark::Sand,
        ) => top,
        (_, Mark::Sand) => KBlock::Sand,
        (_, Mark::Gravel) => KBlock::Gravel,
    }
}

/// The far view's water depth over a column whose top is `y` (`None` at or above sea level).
#[must_use]
pub const fn far_water_depth(y: i32) -> Option<i32> {
    if y < FAR_SEA_Y {
        Some(FAR_SEA_Y - y)
    } else {
        None
    }
}

impl PlanSource for KeenisSurface {
    fn hydro(&self) -> &KeenisHydro {
        Self::hydro(self)
    }

    fn erosion(&self) -> &KeenisErosion {
        Self::erosion(self)
    }

    fn karst(&self) -> &KarstField {
        Self::karst(self)
    }

    fn field_height(&self, x: i32, z: i32) -> f32 {
        Self::field_height(self, x, z)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn far_water_is_the_sea_rule() {
        assert_eq!(far_water_depth(62), None);
        assert_eq!(far_water_depth(70), None);
        assert_eq!(far_water_depth(61), Some(1));
        assert_eq!(far_water_depth(-10), Some(72));
    }

    #[test]
    fn a_ceiling_floor_takes_no_river_mark() {
        assert_eq!(mark_for_floor(Some(Mark::Sand), true), None);
        assert_eq!(mark_for_floor(Some(Mark::Gravel), true), None);
        assert_eq!(mark_for_floor(Some(Mark::Sand), false), Some(Mark::Sand));
        assert_eq!(mark_for_floor(None, false), None);
    }

    #[test]
    fn keenis_marked_sand_does_not_clobber_delta_or_upland_surfaces() {
        // Wave-2 D2-P0-2 / D2-P1-4: Mark::Sand still paints plain grass/dirt beaches,
        // but must not clobber delta mud/clay/moss/podzol, upland cobble, or badlands terracotta.
        assert_eq!(marked(KBlock::GrassBlock, Mark::Sand), KBlock::Sand);
        assert_eq!(marked(KBlock::Dirt, Mark::Sand), KBlock::Sand);
        assert_eq!(marked(KBlock::SnowBlock, Mark::Sand), KBlock::SnowBlock);
        for preserved in [
            KBlock::Mud,
            KBlock::Clay,
            KBlock::MossBlock,
            KBlock::Podzol,
            KBlock::CoarseDirt,
            KBlock::Gravel,
            KBlock::Andesite,
            KBlock::Terracotta,
            KBlock::RedSandstone,
        ] {
            assert_eq!(
                marked(preserved, Mark::Sand),
                preserved,
                "Mark::Sand clobbered {preserved:?}"
            );
        }
    }
}
