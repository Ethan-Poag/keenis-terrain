//! The column-wise river-carving writer core.
//!
//! A [`RiverCarver`] is a pure function of the seed, the chunk position and a 16×16 grid of
//! column heights. It does not see or edit the chunk. The host's river carve pass reads those
//! heights, calls the carver, then writes each column with [`apply_column`]: it carves air and
//! fills water. It never places bank or bed blocks; surface rules still choose those from
//! whatever is left solid.
//!
//! Everything here is deterministic and keeps no state between chunks. Chunk access goes through
//! [`ChunkWriter`] and block states through [`BlockPalette`].

use keenis_terrain::blocks::Block as KBlock;

use crate::host::{BlockPalette, ChunkWriter, StateId};
use crate::river_water;

/// Hint for later surface-rule work. The adapter itself does not apply materials.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BankHint {
    /// Suggested bank width in blocks, measured out from the channel.
    pub width: u8,
}

/// What to do to one column. `carve_depth` 0 and no `water_level` is a no-op.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ColumnCarve {
    /// Number of blocks to remove downward from the post-noise surface, inclusive of the
    /// surface block. The solid floor left behind is at `surface - carve_depth`. Negative
    /// values are treated as 0.
    pub carve_depth: i32,
    /// Fill the carved interval with water up to this y, clamped to the original surface.
    /// `None` leaves the carved interval as air.
    pub water_level: Option<i32>,
    /// Optional bank hint for later surface-rule work. Ignored by the adapter.
    pub bank_hint: Option<BankHint>,
    /// Final column: when set, the other fields are informational and the adapter rebuilds the
    /// column to exactly this bed and water (it may also raise the ground).
    pub exact: Option<ExactColumn>,
    /// Uncarved natural terrain height `Z_0` (from F18 + erosion + 3D roughness), used to detect
    /// subterranean cave/geode breaches (`surface < natural_height - 2`) and cap wall-band sealing
    /// strictly at `<= natural_height` so solid blocks are never extruded above natural terrain.
    pub natural_height: Option<i32>,
}

/// The finished shape of one column, as a pure function of the position.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExactColumn {
    /// y of the topmost solid block. Blocks above it are air or water, blocks the noise stage
    /// left missing up to it are filled with stone.
    pub bed: i32,
    /// y of the topmost body water block, or `None` for dry. The body fills `bed + 1..=water_top`
    /// with sources on even y and falling water on odd y.
    pub water_top: Option<i32>,
    /// Water above the body: `(y, block level property)` (see `river_water`).
    pub film: Vec<(i32, u8)>,
    /// Delta-raised column built up from the sea floor: fill down to supported solid ground with
    /// sandstone below the bed (no bare stone sides, no overhang cavities) and preserve sea water
    /// up to y 62 above a submerged shoal apron (`bed < 62`).
    pub raised: bool,
}

/// A stateless, deterministic carver. `heights[lx][lz]` is the highest solid (non-air,
/// non-fluid) block y in that local column after the noise stage, or `min_y - 1` if the
/// column has no solid blocks.
pub trait RiverCarver: Send + Sync {
    /// Fast dry-chunk pre-check: when `false`, `RiverCarvePass` skips scanning column heights.
    fn has_any_carve(&self, _seed: u64, _chunk_x: i32, _chunk_z: i32) -> bool {
        true
    }

    fn carve_chunk(
        &self,
        seed: u64,
        chunk_x: i32,
        chunk_z: i32,
        heights: &[[i32; 16]; 16],
    ) -> [[ColumnCarve; 16]; 16];

    /// Out-of-chunk wet-neighbor wall bands `(wall_lo, wall_hi)` for the 4 edges of chunk
    /// `(chunk_x, chunk_z)`: `[+x (lx=15), -x (lx=0), +z (lz=15), -z (lz=0)]`, indexed by the
    /// tangential coordinate (`lz` for `±x`, `lx` for `±z`).
    fn border_wall_ranges(
        &self,
        _seed: u64,
        _chunk_x: i32,
        _chunk_z: i32,
    ) -> [[Option<(i32, i32)>; 16]; 4] {
        [[None; 16]; 4]
    }

    /// Uncarved natural terrain height `Z_0` for column `(wx, wz)` when `carve_chunk` left
    /// `ColumnCarve::natural_height` unset (e.g. an unplanned dry column bordering water).
    fn natural_height(&self, _seed: u64, _wx: i32, _wz: i32) -> Option<i32> {
        None
    }
}

/// Tripwire on the real blocks just written: each wet exact column must be held by the top solid
/// block of every dry in-chunk 4-neighbour. Counts failures in
/// [`tripwire::WRITE_CONTAINMENT`]; changes nothing.
///
/// Only active when `cfg(test)` or the `tripwires` feature is enabled; a no-op otherwise.
#[cfg(any(test, feature = "tripwires"))]
#[expect(
    clippy::needless_range_loop,
    reason = "the column indices also locate the 4-neighbours"
)]
pub fn count_write_containment_failures<W: ChunkWriter, P: BlockPalette>(
    chunk: &W,
    palette: &P,
    plan: &[[ColumnCarve; 16]; 16],
    min_y: i32,
) {
    let wet = |lx: usize, lz: usize| {
        plan[lx][lz]
            .exact
            .as_ref()
            .and_then(|e| e.water_top.map(|wt| (e, wt)))
    };
    let mut failures = 0u64;
    for lx in 0..16usize {
        for lz in 0..16usize {
            let Some((exact, wt)) = wet(lx, lz) else {
                continue;
            };
            let body_wt = plan[lx][lz].water_level.unwrap_or(wt).max(wt);
            let hold = water_hold(body_wt, exact.film.iter().copied());
            for (dx, dz) in [(1isize, 0isize), (-1, 0), (0, 1), (0, -1)] {
                let (nx, nz) = (lx as isize + dx, lz as isize + dz);
                if !(0..16).contains(&nx) || !(0..16).contains(&nz) {
                    continue;
                }
                let (nx, nz) = (nx as usize, nz as usize);
                if wet(nx, nz).is_some() {
                    continue;
                }
                let top = column_surface(chunk, palette, nx as i32, nz as i32, min_y);
                if !water_held(hold, top) {
                    failures += 1;
                }
            }
        }
    }
    if failures > 0 {
        tripwire::WRITE_CONTAINMENT.fetch_add(failures, std::sync::atomic::Ordering::Relaxed);
    }
}

/// No-op release stub for [`count_write_containment_failures`] when the `tripwires` feature is
/// disabled.
#[cfg(not(any(test, feature = "tripwires")))]
#[allow(clippy::missing_const_for_fn)]
#[inline]
pub fn count_write_containment_failures<W: ChunkWriter, P: BlockPalette>(
    chunk: &W,
    palette: &P,
    plan: &[[ColumnCarve; 16]; 16],
    min_y: i32,
) {
    let _ = (chunk, palette, plan, min_y);
}

/// The y of the topmost solid block in local column `(lx, lz)`, or `min_y - 1` if it has none.
#[must_use]
pub fn column_surface<W: ChunkWriter, P: BlockPalette>(
    chunk: &W,
    palette: &P,
    lx: i32,
    lz: i32,
    min_y: i32,
) -> i32 {
    // Top-down scan, skipping 16-block uniform-air sections in O(1). Everything above the
    // highest solid block in a uniform-air section is air, so this returns the exact same y as a
    // block-by-block linear scan.
    let height = chunk.height();
    if height <= 0 {
        return min_y - 1;
    }
    let bottom = chunk.min_y();
    let mut y = height - 1;
    while y >= 0 {
        let sec = (y as usize) >> 4;
        let sec_lo = y & !15;
        if chunk.section_is_uniform_air(sec) {
            y = sec_lo - 1;
            continue;
        }
        while y >= sec_lo {
            if palette.is_solid(chunk.get(lx, y, lz)) {
                return y + bottom;
            }
            y -= 1;
        }
    }
    min_y - 1
}

/// Water-containment band `(wall_lo, wall_hi)` required on a dry cardinal neighbor of a wet
/// column.
///
/// The wet column has `bed`, body top `body_wt`, and explicit `film` cells `(y, level)`. On flat
/// pools/rivers `wall_hi` is the full water top (`max(body_wt, max_film_y)`). On tall waterfall
/// curtains (`top - body_wt >= 6`), only `(body_wt + 2).min(top).max(max_src)` is sealed so
/// free-falling curtains are not boxed in.
#[must_use]
pub fn water_wall_range(
    bed: i32,
    body_wt: i32,
    film: impl IntoIterator<Item = (i32, u8)>,
) -> (i32, i32) {
    (bed - 1, water_hold(body_wt, film))
}

/// Height a dry cardinal neighbour must reach to hold a wet column.
///
/// The wet column has body top `body_wt` and explicit `film` cells `(y, level)`. The height is
/// the full water top, except on tall waterfall curtains (`top - body_wt >= 6`) where only
/// `(body_wt + 2).min(top).max(max_src)` is held. The planner's containment check and the
/// writer's wall sealing and tripwire all use this one rule.
#[must_use]
pub fn water_hold(body_wt: i32, film: impl IntoIterator<Item = (i32, u8)>) -> i32 {
    let mut top = body_wt;
    let mut max_src = body_wt;
    for (fy, lvl) in film {
        top = top.max(fy);
        if lvl == 0 {
            max_src = max_src.max(fy);
        }
    }
    if top - body_wt >= 6 {
        (body_wt + 2).min(top).max(max_src)
    } else {
        top
    }
}

/// Top solid block the writer leaves on a planned column with bed `bed` over a generated
/// surface `surface`.
///
/// Wet and delta-raised columns are rebuilt to `bed` exactly (`keep_bed`), dry columns are only
/// ever carved (`bed.min(surface)`, never raised).
#[must_use]
pub const fn written_dry_top(bed: i32, keep_bed: bool, surface: i32) -> i32 {
    if keep_bed || bed < surface {
        bed
    } else {
        surface
    }
}

/// Whether a dry neighbour whose top solid block is `dry_top` holds water that needs `hold`
/// (sea columns count as y 62, so water at or below sea level is always held).
#[must_use]
pub const fn water_held(hold: i32, dry_top: i32) -> bool {
    hold <= river_water::SEA_TOP || dry_top >= hold
}

/// Tripwire counters. They detect, they never fix: every one must read 0 on a finished world.
pub mod tripwire {
    use std::sync::atomic::{AtomicU64, Ordering};

    /// Planner: (wet center column, dry neighbour) pairs whose planned exact surface (over the
    /// natural surface estimate) is below the water the column holds.
    pub static PLAN_CONTAINMENT: AtomicU64 = AtomicU64::new(0);
    /// Writer: the same pairs measured on the real blocks right after the river pass wrote the
    /// chunk (neighbours inside the chunk).
    #[cfg(any(test, feature = "tripwires"))]
    pub static WRITE_CONTAINMENT: AtomicU64 = AtomicU64::new(0);
    /// `plane_narrow_waterfall_fins` Stage A1 septum-merge columns kept after its solve
    /// (center chunk only).
    pub static STAGE_A1_FIRES: AtomicU64 = AtomicU64::new(0);
    /// Writer: non-raised columns whose top solid block ended above both the noise surface and
    /// the natural surface (carve-only broken).
    #[cfg(any(test, feature = "tripwires"))]
    pub static RAISED_ABOVE_NATURAL: AtomicU64 = AtomicU64::new(0);
    /// Block-grid fill: bodies whose fill still escaped after lowering `max_lower` blocks (they
    /// keep only their own columns below the last level tried).
    pub static FILL_ESCAPED: AtomicU64 = AtomicU64::new(0);
    /// Block-grid fill: bodies too large to fill (the model footprint is kept).
    pub static FILL_OVERSIZE: AtomicU64 = AtomicU64::new(0);

    /// `(plan_containment, write_containment, stage_a1, raised_above_natural)`.
    #[must_use]
    pub fn snapshot() -> (u64, u64, u64, u64) {
        #[cfg(any(test, feature = "tripwires"))]
        let (w, r) = (
            WRITE_CONTAINMENT.load(Ordering::Relaxed),
            RAISED_ABOVE_NATURAL.load(Ordering::Relaxed),
        );
        #[cfg(not(any(test, feature = "tripwires")))]
        let (w, r) = (0, 0);
        (
            PLAN_CONTAINMENT.load(Ordering::Relaxed),
            w,
            STAGE_A1_FIRES.load(Ordering::Relaxed),
            r,
        )
    }

    /// One log line with every counter.
    #[must_use]
    pub fn report() -> String {
        let (p, w, a1, r) = snapshot();
        format!(
            "HYDRO_TRIPWIRE plan_containment={p} write_containment={w} stage_a1={a1} \
             raised_above_natural={r} fill_escaped={} fill_oversize={}",
            FILL_ESCAPED.load(Ordering::Relaxed),
            FILL_OVERSIZE.load(Ordering::Relaxed)
        )
    }
}

/// Writes one planned column: an exact rebuild when the plan has one, otherwise wall sealing,
/// a carve and a water fill.
#[expect(clippy::too_many_arguments)]
pub fn apply_column<W: ChunkWriter, P: BlockPalette>(
    chunk: &mut W,
    palette: &P,
    lx: i32,
    lz: i32,
    surface: i32,
    plan: &ColumnCarve,
    natural_height: Option<i32>,
    wall_ranges: [Option<(i32, i32)>; 4],
    min_y: i32,
) {
    if let Some(exact) = &plan.exact {
        apply_exact(
            chunk,
            palette,
            lx,
            lz,
            surface,
            exact,
            natural_height,
            wall_ranges,
            min_y,
        );
        return;
    }
    // Plug any noise-cave/geode pocket in an unguarded dry retaining wall adjacent to a water
    // column, strictly at or below `surface` (or `natural_height` when a subterranean cave/geode
    // breached `surface < natural_height`), never extruding solid blocks above `Z_0`.
    let bottom = chunk.min_y();
    let max_y = bottom + chunk.height() - 1;
    let ceil_y = match natural_height {
        Some(nat) if surface < nat => nat,
        _ => surface,
    }
    .min(max_y);
    for (wall_lo, wall_hi) in wall_ranges.into_iter().flatten() {
        let lo = wall_lo.max(min_y);
        let hi = wall_hi.min(ceil_y);
        if lo <= hi {
            for y in lo..=hi {
                if !palette.is_solid(chunk.get(lx, y - bottom, lz)) {
                    let mat = local_bed_lithology(chunk, palette, lx, lz, y, ceil_y, min_y);
                    chunk.set(lx, y, lz, mat);
                }
            }
        }
    }
    let depth = plan.carve_depth.max(0);
    if depth == 0 && plan.water_level.is_none() {
        return;
    }

    let lowest = (surface - depth + 1).max(min_y);
    if depth > 0 && lowest <= surface {
        for y in lowest..=surface {
            chunk.set(lx, y, lz, palette.state(KBlock::Air));
        }
    }

    if let Some(water_level) = plan.water_level {
        let top = water_level.min(surface);
        let bottom = if depth > 0 { lowest } else { surface + 1 };
        if bottom <= top {
            for y in bottom..=top {
                chunk.set(lx, y, lz, palette.water(0));
            }
        }
    }
}

/// Blocks under a river bed (the bed block included) that stay solid.
pub const BED_SHELL: i32 = 4;

#[expect(clippy::too_many_arguments)]
#[expect(
    clippy::too_many_lines,
    reason = "one column rebuild; kept whole so the write order stays easy to audit"
)]
fn apply_exact<W: ChunkWriter, P: BlockPalette>(
    chunk: &mut W,
    palette: &P,
    lx: i32,
    lz: i32,
    surface: i32,
    exact: &ExactColumn,
    natural_height: Option<i32>,
    wall_ranges: [Option<(i32, i32)>; 4],
    min_y: i32,
) {
    let bottom = chunk.min_y();
    let max_y = bottom + chunk.height() - 1;
    let bed = exact.bed.clamp(min_y, max_y);
    let eff_bed = if exact.raised {
        let stone = palette.state(KBlock::Stone);
        // Submerged delta lobes (`bed < 62`) use sandstone below the top stone block so bar sides
        // never expose bare gray stone; above-sea raised lake-shore banks (`bed >= 62`) use stone
        // so `build_surface` paints the biome's natural grass/dirt/snow/sand/gravel on top.
        let fill = if bed < 62 {
            palette.state(KBlock::Sandstone)
        } else {
            stone
        };
        chunk.set(lx, bed, lz, stone);
        let mut solid_run = 0i32;
        let stop_y = (bed - 32).max(min_y);
        let mut y = bed - 1;
        while y >= stop_y {
            if palette.is_solid(chunk.get(lx, y - bottom, lz)) {
                solid_run += 1;
                if solid_run >= BED_SHELL && y <= surface.min(bed - BED_SHELL) {
                    break;
                }
            } else {
                solid_run = 0;
                chunk.set(lx, y, lz, fill);
            }
            y -= 1;
        }
        bed
    } else {
        // NEVER extrude solid blocks above natural terrain `Z_0` into midair on steep slopes or
        // overhangs. When a subterranean cave or amethyst geode breached `surface` below the
        // uncarved natural terrain height (`surface < natural_h - 2`), seal the water-adjacent
        // retaining shell strictly `<= natural_h` (and floor shell `<= bed.min(natural_h)`) so
        // water never spills into caves while preserving `Z_final <= Z_0`.
        let cave_breach_nat = natural_height.filter(|&nat| surface < nat);
        let capped_bed = match cave_breach_nat {
            Some(nat) if exact.water_top.is_some() => bed.min(nat).clamp(min_y, max_y),
            _ if surface >= min_y => bed.min(surface),
            _ => min_y - 1,
        };
        let wall_ceil = cave_breach_nat.map_or(capped_bed, |nat| capped_bed.max(nat).min(max_y));
        let mut eff_bed_out = capped_bed;
        if capped_bed >= min_y && exact.water_top.is_some() {
            // Seal at most a 2-block floor shell directly underneath water against open caves,
            // strictly capped at `capped_bed <= natural_h`.
            let leak_lo = (capped_bed - 1).max(min_y);
            let lith_surf = cave_breach_nat.unwrap_or(surface);
            for y in leak_lo..=capped_bed {
                if !palette.is_solid(chunk.get(lx, y - bottom, lz)) {
                    let mat = local_bed_lithology(chunk, palette, lx, lz, y, lith_surf, min_y);
                    chunk.set(lx, y, lz, mat);
                }
            }
        }
        // Seal any underground noise-cave or geode pocket inside a cliff/bank wall directly
        // bordering an adjacent wet column's water band `[wall_lo..=wall_hi]`, strictly
        // `<= wall_ceil` (`<= natural_h` on cave breaches, `<= capped_bed` otherwise).
        if wall_ceil >= min_y {
            let lith_surf = cave_breach_nat.unwrap_or(surface);
            for (wall_lo, wall_hi) in wall_ranges.into_iter().flatten() {
                let lo = wall_lo.max(min_y);
                let hi = wall_hi.min(wall_ceil);
                if lo <= hi {
                    for y in lo..=hi {
                        if !palette.is_solid(chunk.get(lx, y - bottom, lz)) {
                            let mat =
                                local_bed_lithology(chunk, palette, lx, lz, y, lith_surf, min_y);
                            chunk.set(lx, y, lz, mat);
                        }
                    }
                    if exact.water_top.is_none() {
                        eff_bed_out = eff_bed_out.max(hi);
                    }
                }
            }
        }
        eff_bed_out
    };
    // Highest block of any kind, so fluid and loose blocks above the new top are cleared too.
    // Top-down scan skipping 16-block uniform-air sections in O(1).
    let air = palette.state(KBlock::Air);
    let mut top_any = eff_bed.max(min_y - 1);
    let mut sy = chunk.height() - 1;
    'top_any: while sy >= 0 {
        let sec = (sy as usize) >> 4;
        let sec_lo = sy & !15;
        if chunk.section_is_uniform_air(sec) {
            sy = sec_lo - 1;
            continue;
        }
        while sy >= sec_lo {
            if chunk.get(lx, sy, lz) != air {
                top_any = top_any.max(sy + bottom);
                break 'top_any;
            }
            sy -= 1;
        }
    }
    let sea_apron = exact.raised && exact.water_top.is_none() && eff_bed < 62;
    let water_top = if sea_apron {
        Some(62.min(max_y))
    } else {
        exact
            .water_top
            .filter(|t| *t > eff_bed)
            .map(|t| t.min(max_y))
    };
    let top_film = exact
        .film
        .iter()
        .map(|c| c.0)
        .max()
        .unwrap_or(eff_bed)
        .min(max_y);
    let clear_start = (eff_bed + 1).max(min_y);
    for y in clear_start..=top_any.max(water_top.unwrap_or(eff_bed)).max(top_film) {
        let state = if water_top.is_some_and(|t| y <= t) {
            if sea_apron {
                palette.water(0)
            } else {
                palette.water(river_water::body_level(y))
            }
        } else if let Some(&(_, level)) = exact.film.iter().find(|c| c.0 == y) {
            palette.water(level)
        } else {
            air
        };
        chunk.set(lx, y, lz, state);
    }
}

/// Choose a deterministic, biome- and elevation-appropriate solid (non-falling) lithology block.
///
/// It seals a river bed or bank pocket so bare gray stone is never stamped onto badlands,
/// deserts, or lowland riverbanks.
#[must_use]
pub fn local_bed_lithology<W: ChunkWriter, P: BlockPalette>(
    chunk: &W,
    palette: &P,
    lx: i32,
    lz: i32,
    y: i32,
    surface: i32,
    min_y: i32,
) -> StateId {
    use keenis_terrain::blocks::Biome as KBiome;

    let wx = chunk.chunk_x() * 16 + lx;
    let wz = chunk.chunk_z() * 16 + lz;
    let biome = chunk.biome(wx, y, wz);
    let h = keenis_terrain::hash::hash3(0x4245_445f_4c49_5448, 0, wx, y, wz);
    let pick = ((h >> 48) as u32) % 100;
    // Deep subterranean cave seals inside cliff/waterfall walls (`>= 3` blocks below surface)
    // must be solid bedrock (`STONE`) in non-arid, non-swamp biomes so `build_surface` paints
    // seamless 12-band geological strata over them instead of dirt/clay patches behind waterfalls.
    let deep_bedrock_seal = surface >= min_y && surface - y >= 3;

    match biome {
        KBiome::Badlands | KBiome::ErodedBadlands | KBiome::WoodedBadlands => {
            if y < 74 {
                palette.state(KBlock::RedSandstone)
            } else if pick < 30 {
                palette.state(KBlock::OrangeTerracotta)
            } else if pick < 45 {
                palette.state(KBlock::RedSandstone)
            } else {
                palette.state(KBlock::Terracotta)
            }
        }
        KBiome::Desert | KBiome::Beach => palette.state(KBlock::Sandstone),
        KBiome::Swamp | KBiome::MangroveSwamp => {
            if deep_bedrock_seal {
                palette.state(KBlock::Stone)
            } else if pick < 55 {
                palette.state(KBlock::Mud)
            } else if pick < 80 {
                palette.state(KBlock::Clay)
            } else {
                palette.state(KBlock::Dirt)
            }
        }
        _ if deep_bedrock_seal => palette.state(KBlock::Stone),
        KBiome::JaggedPeaks
        | KBiome::FrozenPeaks
        | KBiome::StonyPeaks
        | KBiome::SnowySlopes
        | KBiome::Grove
        | KBiome::Meadow
        | KBiome::WindsweptHills
        | KBiome::WindsweptGravellyHills
        | KBiome::WindsweptForest => {
            if pick < 45 {
                palette.state(KBlock::Andesite)
            } else if pick < 80 {
                palette.cobblestone()
            } else {
                palette.state(KBlock::CoarseDirt)
            }
        }
        KBiome::Other => {
            if surface >= min_y {
                let bottom = chunk.min_y();
                let raw = chunk.get(lx, surface - bottom, lz);
                if palette.is_solid(raw) && !palette.is_stone(raw) {
                    return palette.default_state_of(raw);
                }
            }
            if y >= 130 {
                if pick < 50 {
                    palette.state(KBlock::Andesite)
                } else {
                    palette.cobblestone()
                }
            } else if pick < 55 {
                palette.state(KBlock::CoarseDirt)
            } else if pick < 80 {
                palette.state(KBlock::Dirt)
            } else {
                palette.state(KBlock::Clay)
            }
        }
        _ => {
            if y >= 130 {
                if pick < 45 {
                    palette.state(KBlock::Andesite)
                } else if pick < 80 {
                    palette.cobblestone()
                } else {
                    palette.state(KBlock::CoarseDirt)
                }
            } else if pick < 45 {
                palette.state(KBlock::CoarseDirt)
            } else if pick < 75 {
                palette.state(KBlock::Dirt)
            } else {
                palette.state(KBlock::Clay)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;

    use keenis_terrain::blocks::Biome;

    use super::*;

    const AIR: StateId = 0;
    const WATER: StateId = 1;
    const STONE: StateId = 2;

    struct TestPalette;

    impl BlockPalette for TestPalette {
        fn state(&self, block: KBlock) -> StateId {
            match block {
                KBlock::Air => AIR,
                KBlock::Water => WATER,
                _ => STONE,
            }
        }
        fn water(&self, _level: u8) -> StateId {
            WATER
        }
        fn is_solid(&self, id: StateId) -> bool {
            id == STONE
        }
        fn is_water(&self, id: StateId) -> bool {
            id == WATER
        }
        fn default_state_of(&self, id: StateId) -> StateId {
            id
        }
        fn is_stone(&self, id: StateId) -> bool {
            id == STONE
        }
        fn cobblestone(&self) -> StateId {
            STONE
        }
        fn is_terracotta_or_red_sandstone(&self, _id: StateId) -> bool {
            false
        }
        fn is_cliff_rock(&self, id: StateId) -> bool {
            id == STONE
        }
        fn is_soil(&self, _id: StateId) -> bool {
            false
        }
        fn is_red_sandstone(&self, _id: StateId) -> bool {
            false
        }
    }

    struct TestChunk {
        min_y: i32,
        height: i32,
        blocks: Vec<StateId>,
        uniform_air_sections: Vec<bool>,
        use_section_skip: bool,
        get_calls: Cell<usize>,
    }

    impl TestChunk {
        fn new(min_y: i32, height: i32, use_section_skip: bool) -> Self {
            let n_sec = (height.max(0) as usize).div_ceil(16);
            Self {
                min_y,
                height,
                blocks: vec![AIR; height.max(0) as usize * 256],
                uniform_air_sections: vec![true; n_sec],
                use_section_skip,
                get_calls: Cell::new(0),
            }
        }

        fn recompute_air_flags(&mut self) {
            let n_sec = self.uniform_air_sections.len();
            let h = self.height.max(0) as usize;
            for sec in 0..n_sec {
                let y0 = sec * 16;
                let y1 = (y0 + 16).min(h);
                let mut all_air = true;
                'sec: for col in 0..256 {
                    let base = col * h;
                    for y in y0..y1 {
                        if self.blocks[base + y] != AIR {
                            all_air = false;
                            break 'sec;
                        }
                    }
                }
                self.uniform_air_sections[sec] = all_air;
            }
        }
    }

    impl ChunkWriter for TestChunk {
        fn chunk_x(&self) -> i32 {
            0
        }
        fn chunk_z(&self) -> i32 {
            0
        }
        fn biome(&self, _wx: i32, _y: i32, _wz: i32) -> Biome {
            Biome::Plains
        }
        fn min_y(&self) -> i32 {
            self.min_y
        }
        fn height(&self) -> i32 {
            self.height
        }
        fn get(&self, x: i32, y: i32, z: i32) -> StateId {
            self.get_calls.set(self.get_calls.get() + 1);
            let h = self.height as usize;
            self.blocks[(z as usize * 16 + x as usize) * h + y as usize]
        }
        fn set(&mut self, x: i32, y: i32, z: i32, id: StateId) {
            let ly = y - self.min_y;
            if ly >= 0 && ly < self.height {
                let h = self.height as usize;
                self.blocks[((z & 15) as usize * 16 + (x & 15) as usize) * h + ly as usize] = id;
                if id == AIR {
                    self.recompute_air_flags();
                } else {
                    self.uniform_air_sections[(ly as usize) >> 4] = false;
                }
            }
        }
        fn section_is_uniform_air(&self, section: usize) -> bool {
            self.use_section_skip && self.uniform_air_sections.get(section).copied().unwrap_or(true)
        }
    }

    fn linear_column_surface(chunk: &TestChunk, lx: i32, lz: i32, min_y: i32) -> i32 {
        let mut y = chunk.height() - 1;
        while y >= 0 {
            if TestPalette.is_solid(chunk.get(lx, y, lz)) {
                return y + chunk.min_y();
            }
            y -= 1;
        }
        min_y - 1
    }

    #[test]
    fn column_surface_section_skip_matches_linear_scan() {
        // 1. All-air chunk: 0 `get()` calls with section skipping, matches linear scan.
        let empty = TestChunk::new(-64, 384, true);
        assert_eq!(column_surface(&empty, &TestPalette, 3, 7, -64), -65);
        assert_eq!(empty.get_calls.get(), 0);
        assert_eq!(linear_column_surface(&empty, 3, 7, -64), -65);

        // 2. Zero-height chunk.
        let zero = TestChunk::new(-64, 0, true);
        assert_eq!(column_surface(&zero, &TestPalette, 0, 0, -64), -65);

        // 3. Tall chunk with solid blocks at section boundaries, mid-section, and water above.
        type ColumnCase<'a> = (i32, i32, &'a [(i32, StateId)]);
        let mut fast = TestChunk::new(-64, 2096, true);
        let mut slow = TestChunk::new(-64, 2096, false);
        let cases: &[ColumnCase<'_>] = &[
            // Bottom-most block (section 0, offset 0)
            (0, 0, &[(-64, STONE)]),
            // Section boundary: top of section 0 (local 15 => y = -49)
            (1, 0, &[(-49, STONE)]),
            // Section boundary: bottom of section 1 (local 16 => y = -48)
            (2, 0, &[(-48, STONE)]),
            // Water section high above a solid block, with uniform air sections in between
            (3, 0, &[(-60, STONE), (100, WATER), (101, WATER)]),
            // Water only, no solid block at all
            (4, 0, &[(80, WATER), (81, WATER)]),
            // Mid-height solid block with air above
            (5, 0, &[(62, STONE), (63, WATER)]),
            // Empty column in a chunk that has non-air blocks elsewhere
            (6, 0, &[]),
        ];
        for &(lx, lz, writes) in cases {
            for &(y, id) in writes {
                fast.set(lx, y, lz, id);
                slow.set(lx, y, lz, id);
            }
        }
        for &(lx, lz, _) in cases {
            fast.get_calls.set(0);
            slow.get_calls.set(0);
            let got_fast = column_surface(&fast, &TestPalette, lx, lz, -64);
            let got_slow = column_surface(&slow, &TestPalette, lx, lz, -64);
            assert_eq!(got_fast, got_slow, "mismatch at ({lx}, {lz})");
            assert_eq!(
                got_fast,
                linear_column_surface(&slow, lx, lz, -64),
                "linear mismatch at ({lx}, {lz})"
            );
            assert!(
                fast.get_calls.get() < slow.get_calls.get(),
                "expected section skip to read fewer blocks at ({lx}, {lz}): fast={} slow={}",
                fast.get_calls.get(),
                slow.get_calls.get()
            );
        }

        // 4. Non-multiple-of-16 height (partial top section).
        let mut partial = TestChunk::new(0, 50, true);
        assert_eq!(column_surface(&partial, &TestPalette, 0, 0, 0), -1);
        assert_eq!(partial.get_calls.get(), 0);
        partial.set(0, 49, 0, STONE);
        assert_eq!(column_surface(&partial, &TestPalette, 0, 0, 0), 49);
        partial.set(0, 49, 0, AIR);
        partial.set(0, 17, 0, STONE);
        partial.get_calls.set(0);
        assert_eq!(column_surface(&partial, &TestPalette, 0, 0, 0), 17);
        assert!(partial.get_calls.get() <= 16);
    }

    #[test]
    fn water_wall_range_handles_pools_and_tall_curtains() {
        assert_eq!(water_wall_range(280, 281, [(282, 0)]), (279, 282));
        assert_eq!(
            water_wall_range(100, 102, [(103, 8), (110, 8), (112, 1)]),
            (99, 104)
        );
        assert_eq!(water_wall_range(100, 102, [(108, 0), (112, 8)]), (99, 108));
    }
}
