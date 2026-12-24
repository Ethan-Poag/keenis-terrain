//! Keenis Hydro v2.1 river planner.
//!
//! [`HydroCarver`] places parity-layered river/lake water, shore containment (`lo`),
//! coastal/delta marks, raised delta lobes, and (through the host) 3D waterfall / karst cave
//! specialists on top of the terrain already carved and bank-blended by [`KeenisHydro`] /
//! [`KeenisErosion`].
//!
//! * **Water & bed**: Hydro v2.1 bakes Kinoshita meanders, bank-blended riverbeds, waterfalls,
//!   and lakes directly into world coordinates. Each wet column takes its bed from
//!   `floor(c.base.height)` and its even body water top from `c.river_water_y`.
//! * **Parity-layered water** ([`crate::river_water`]): sources on even y and falling water on
//!   odd y, with films and ramps over steps, so vanilla's fluid rules leave water exactly as
//!   placed. Water is contained against dry 4-neighbours by lowering water only, never by raising
//!   dry ground above the natural surface.
//! * **Coastal marks & delta lobes** ([`mouth`]): verified hydro-graph delta mouths build smooth
//!   shallow sand lobes into the sea (`raised`), and coastal river/beach columns get ragged sand
//!   or gravel `mark`s that the host's `KeenisSurface::floor_state_with_plan` paints.
//! * **3D specialists** (in the host): waterfall plunge/curtain/cave voxels and subterranean
//!   karst cave rivers are carved directly from Hydro v2.1's super-tile BVH.
//!
//! Everything here is a pure function of the seed and world coordinates; caches only memoise, so
//! chunks can be generated in any order.

#![expect(
    clippy::rc_buffer,
    clippy::manual_range_contains,
    clippy::option_if_let_else,
    clippy::unreachable,
    clippy::too_many_lines,
    clippy::iter_with_drain,
    clippy::if_then_some_else_none,
    clippy::if_not_else,
    clippy::single_match_else,
    clippy::unused_self,
    clippy::needless_range_loop,
    reason = "planner moved verbatim from pumpkin-world; kept as is so plans stay identical"
)]

use std::collections::VecDeque;
#[cfg(any(test, feature = "tripwires"))]
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering;
use std::sync::{Arc, LazyLock, Mutex, OnceLock};

use rustc_hash::FxHashMap;

use keenis_terrain::field::KeenisField;
use keenis_terrain::hash::value2;
use keenis_terrain::hydro::HydroColumn;
use keenis_terrain::hydro_v21::block_fill::{self, BlockGrid, BodyFill, FillLimits};
use keenis_terrain::hydro_v21::tier0_voronoi::ReachKind;
use keenis_terrain::surface_model::surface_cell_eroded;
use keenis_terrain::{KeenisErosion, KeenisHydro};

use crate::host::Noise3;
use crate::mouth::{self, Mouth};
use crate::river_carve::{
    ColumnCarve, ExactColumn, RiverCarver, tripwire, water_held, water_hold, written_dry_top,
};
use crate::river_water::{self, Cell, NONE};
use crate::{RC2_SEED, SEA_TOP, smoothstep};

/// Columns around a chunk (in chunks) the plan of the chunk reads for water-solve convergence.
pub const PAD_CHUNKS: i32 = 2;

/// Slope (degrees) above which a river starts to narrow (used for mouth/beach width estimation).
const NARROW_FROM_DEG: f64 = 12.0;
/// Slope (degrees) from which gorge narrowing reaches [`STEEP_FRAC_35`].
const NARROW_FULL_DEG: f64 = 35.0;
/// Minimum half-width floor (blocks) for narrow creeks at [`NARROW_FULL_DEG`].
const W_STEEP_30: f64 = 2.5;
/// Minimum half-width floor (blocks) for narrow creeks at [`STEEP_FULL_DEG`] and above.
const W_STEEP_45: f64 = 1.5;
/// Slope (degrees) from which steep narrowing reaches [`STEEP_FRAC_50`].
const STEEP_FULL_DEG: f64 = 50.0;
/// Fraction of `w_hg` retained at [`NARROW_FULL_DEG`].
const STEEP_FRAC_35: f64 = 0.78;
/// Fraction of `w_hg` retained at [`STEEP_FULL_DEG`] and above.
const STEEP_FRAC_50: f64 = 0.68;
/// Spacing of the world-aligned lattice the slope is sampled on (columns).
const SLOPE_LATTICE: i32 = 4;
/// Central difference half span for the gradient (columns).
const SLOPE_SPAN: i32 = 8;

/// River half width `min(w_b, WIDTH_K sqrt f)`.
const WIDTH_K: f64 = 4.0;
/// Spacing of the coast nodes (columns).
const COAST_LATTICE: i32 = 16;
/// Sea level of the field: hydro water is at or above it, columns below it are sea.
const SEA: f64 = 63.0;
/// Salt of the delta spread noise.
const SALT_D: u64 = 0x4445_4c54_0001;
/// Salt of the mark edge noise (plus 0..3): the ragged edge of beaches and bars.
const SALT_K: u64 = 0x4d41_524b_0000;

const TILE_CAP: usize = 8192;
const PLAN_CAP: usize = 4096;
/// Cells (4x4 columns) of natural surface kept across plans; neighbouring windows overlap a lot.
const CELL_CAP: usize = 32768;
const COAST_CAP: usize = 32768;
const MOUTH_CAP: usize = 8192;
/// Super tiles (512 m) whose sea mouths ([`SeaMouth`]) are kept.
const SEA_MOUTH_CAP: usize = 1024;
/// Longest walk of a sea mouth's corridor, along and across the river (p5-fix6 E1): the plan
/// window's pad, so a corridor lies inside the windows of the chunks around the river's end.
const MOUTH_REACH: f64 = (PAD_CHUNKS * 16) as f64;
/// Distance from a chain end within which its corridor can cover a column centre
/// (`hypot(MOUTH_REACH + step, MOUTH_REACH)`, rounded up).
const MOUTH_NEAR: f64 = 46.0;
const BODY_CAP: usize = 16384;

/// Chunks kept in [`RiverShaper::body_hints`] before it is cleared (it only saves recomputation).
const BODY_HINT_CAP: usize = 65536;
/// Memo of block-grid fills by the chunks their bounds touch.
type BodyHints = Mutex<FxHashMap<(i32, i32), Vec<Arc<BodyFill>>>>;
/// Bounds of the block-grid fill of one body.
const FILL_LIMITS: FillLimits = FillLimits {
    max_body: 1 << 18,
    land_reach: 16,
    max_land: 1 << 14,
    max_lower: 8,
};
const CACHE_SHARDS: usize = 64;

/// Sand or gravel on the bed of a column (coastal bars and beaches).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mark {
    Sand,
    Gravel,
}

/// The integer shape of one river or bank column.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RiverColumn {
    /// y of the topmost solid block (the final ground).
    pub bed: i32,
    /// y of the topmost body water block (even), if the column holds river or lake water.
    pub water_top: Option<i32>,
    /// y of the highest water block (film and ramp cells included).
    pub top: Option<i32>,
    /// Sand or gravel on the topmost solid block.
    pub mark: Option<Mark>,
}

/// Per-column Hydro v2.1 river and coastal metadata cached in a chunk [`Tile`].
#[derive(Clone, Copy, Debug)]
#[doc(hidden)]
pub struct Base {
    /// A dry column between the main and a side thread of a delta.
    island: bool,
    /// Whether Hydro v2.1 classified this column as a lake or cenote.
    lake: bool,
    /// `floor(hydro height)` at the column.
    cut: i32,
    /// Topmost solid y of a wet column (before water-solve caps).
    bed: i32,
    /// Body top (even, `> bed`) or [`NONE`].
    pub t: i32,
    /// Half width with estuary widening (for coastal beach band).
    w_m: f64,
    /// Distance to the nearest thread edge (0 inside a thread, infinite without a channel).
    e: f64,
    ec: f64,
    delta_k: f64,
    /// Positive valley/bank carving depth (`(f18_h - hydro_h).max(0.0)`) so `RiverCarvePass`
    /// applies the graded valley wall over the uncarved noise stage on dry Hydro v2.1 bank columns,
    /// and on wet columns the block-grid fill leaves dry.
    bank_cut: f32,
    /// True when this column sits on an active flow-path knickpoint waterfall lip where
    /// multi-block vertical falling sheets (`hh - t >= 2`) are physically valid.
    waterfall_lip: bool,
}

const DRY: Base = Base {
    island: false,
    lake: false,
    cut: 0,
    bed: 0,
    t: NONE,
    w_m: 0.0,
    e: f64::INFINITY,
    ec: 0.0,
    delta_k: 0.0,
    bank_cut: 0.0,
    waterfall_lip: false,
};

/// Where a sea-ending river of the model meets the sea, and the stretch of sea-level land the
/// blocks put between them (p5-fix6 E1).
///
/// The model ends a river where its ground (F18) drops below the sea, so to the model the river
/// runs straight on into open sea. The blocks draw the coast from the natural surface instead,
/// which `keenis:roughness` can hold at exactly `SEA_TOP` (sea-level land) a few columns further
/// out. Nothing carves that land, so the river stops one block short of the sea behind a flush
/// strip of grass. A sea mouth is the end of a model river chain whose last reach is a
/// `CoastalMouth` at sea level; its corridor is the river's own footprint width, continued
/// seaward from the chain end along the chain's last direction up to the block sea. Every column
/// in it that the model calls sea and the blocks keep as sea-level land is sea for the plan
/// (carved one block, to `SEA_TOP - 1`, and filled with vanilla sea water). No length is tuned:
/// the corridor ends where the walk along it meets the block sea, and a mouth whose walk meets
/// anything else (higher land, model land) does not join. The walks only have to stay inside the
/// plan window's pad ([`MOUTH_REACH`]), the locality every plan already has; a longer one does not
/// join at all rather than being cut short.
#[derive(Clone, Copy, Debug)]
struct SeaMouth {
    /// The chain's last point (inside the river's wet footprint).
    x: f64,
    z: f64,
    /// Unit seaward direction of the chain's last segment.
    dx: f64,
    dz: f64,
    /// Footprint half widths on the left (`(-dz, dx)`) and right side of the chain end.
    left: f64,
    right: f64,
    /// Distance along `(dx, dz)` at which the corridor's centre line meets the block sea.
    reach: f64,
}

/// The sea-ending chain ends of one super tile (`(x, z, dx, dz)`: end and unit seaward
/// direction), each with its corridor once a column near it asked ([`RiverShaper::join_sea_mouth`];
/// `None` when the mouth does not join).
struct SeaMouthTile {
    ends: Vec<(f64, f64, f64, f64)>,
    joined: Vec<OnceLock<Option<SeaMouth>>>,
}

/// The chain ends near a rectangle of columns, for [`RiverShaper::is_mouth_sea`]. Every chain end
/// within [`MOUTH_NEAR`] of a column of the rectangle is in it, so the answer for a column does not
/// depend on the rectangle it was asked from.
#[doc(hidden)]
pub struct MouthLookup {
    ends: Vec<(Arc<SeaMouthTile>, usize)>,
}

impl MouthLookup {
    /// The chain ends near the columns `[x0, x1] x [z0, z1]`.
    #[must_use]
    pub fn new(shaper: &RiverShaper, x0: i32, z0: i32, x1: i32, z1: i32) -> Self {
        let size = shaper.super_tile_size();
        let (fx0, fz0) = (f64::from(x0) - MOUTH_NEAR, f64::from(z0) - MOUTH_NEAR);
        let (fx1, fz1) = (
            f64::from(x1) + 1.0 + MOUTH_NEAR,
            f64::from(z1) + 1.0 + MOUTH_NEAR,
        );
        let mut ends = Vec::new();
        for tz in (fz0 / size).floor() as i32..=(fz1 / size).floor() as i32 {
            for tx in (fx0 / size).floor() as i32..=(fx1 / size).floor() as i32 {
                let tile = shaper.sea_mouth_tile(tx, tz);
                for (k, &(x, z, _, _)) in tile.ends.iter().enumerate() {
                    if (fx0..=fx1).contains(&x) && (fz0..=fz1).contains(&z) {
                        ends.push((Arc::clone(&tile), k));
                    }
                }
            }
        }
        Self { ends }
    }

    const fn is_empty(&self) -> bool {
        self.ends.is_empty()
    }

    /// Whether column (`x`, `z`) lies in a joining sea mouth's corridor.
    #[must_use]
    pub fn covers(&self, shaper: &RiverShaper, x: i32, z: i32) -> bool {
        let (px, pz) = (f64::from(x) + 0.5, f64::from(z) + 0.5);
        self.ends.iter().any(|(tile, k)| {
            let (ex, ez, dx, dz) = tile.ends[*k];
            (px - ex).hypot(pz - ez) <= MOUTH_NEAR
                && tile.joined[*k]
                    .get_or_init(|| shaper.join_sea_mouth(ex, ez, dx, dz))
                    .as_ref()
                    .is_some_and(|m| m.covers(px, pz))
        })
    }
}

impl SeaMouth {
    /// Whether the column centre (`px`, `pz`) lies in the corridor.
    fn covers(&self, px: f64, pz: f64) -> bool {
        let (rx, rz) = (px - self.x, pz - self.z);
        let along = rx * self.dx + rz * self.dz;
        let across = rz * self.dx - rx * self.dz;
        (0.0..=self.reach).contains(&along) && (-self.right..=self.left).contains(&across)
    }
}

// ----------------------------------------------------------------------------------------------
// Pure functions
// ----------------------------------------------------------------------------------------------

/// `lerp` of the corners of a cell: `v00` at (0, 0), `v10` at (1, 0), `v01` at (0, 1).
fn bilerp(v00: f64, v10: f64, v01: f64, v11: f64, fx: f64, fz: f64) -> f64 {
    let a = v00 + (v10 - v00) * fx;
    let b = v01 + (v11 - v01) * fx;
    a + (b - a) * fz
}

/// Mouth strength `ec` and delta share `delta_k` from the coast proximity and relief.
fn coast_classes(prox: f64, relief: f64) -> (f64, f64) {
    (
        smoothstep(0.35, 0.95, prox),
        1.0 - smoothstep(1.5, 4.5, relief),
    )
}

/// Whether a column near the sea gets a bar or beach mark: `ec > 0.2 + 0.15 noise`, so the edge
/// of the marked area is ragged (position noise only; never the shape or the water). A column
/// with `ec <= 0` never does.
fn coast_mark_here(ec: f64, x: i32, z: i32) -> bool {
    ec > 0.0
        && ec
            > 0.2
                + 0.15
                    * f64::from(value2(
                        RC2_SEED,
                        SALT_K,
                        f64::from(x) / 14.0,
                        f64::from(z) / 14.0,
                    ))
}

/// The coast mark's material: sand where the coast is a delta (`delta_k` plus noise >= 0.5), else gravel.
fn coast_mark_kind(delta_k: f64, x: i32, z: i32) -> Mark {
    let n = f64::from(value2(
        RC2_SEED,
        SALT_K + 1,
        f64::from(x) / 18.0,
        f64::from(z) / 18.0,
    ));
    if delta_k + 0.3 * n >= 0.5 {
        Mark::Sand
    } else {
        Mark::Gravel
    }
}

/// Whether a dry column at distance `e` from the thread edge is inside the beach band
/// `0.8 w_m (1 + 0.35 noise)`.
fn in_beach_band(e: f64, w_m: f64, x: i32, z: i32) -> bool {
    e <= 0.8
        * w_m
        * (1.0
            + 0.35
                * f64::from(value2(
                    RC2_SEED,
                    SALT_K + 2,
                    f64::from(x) / 10.0,
                    f64::from(z) / 10.0,
                )))
}

fn lattice_gradient_eroded(erosion: &KeenisErosion, gx: i32, gz: i32) -> f64 {
    let (x, z) = (gx * SLOPE_LATTICE, gz * SLOPE_LATTICE);
    let h = |x: i32, z: i32| f64::from(erosion.eroded_height_at(x, z));
    let dx = (h(x + SLOPE_SPAN, z) - h(x - SLOPE_SPAN, z)) / f64::from(2 * SLOPE_SPAN);
    let dz = (h(x, z + SLOPE_SPAN) - h(x, z - SLOPE_SPAN)) / f64::from(2 * SLOPE_SPAN);
    dx.hypot(dz)
}

/// Bilinear interpolation of the lattice gradient magnitudes at column (`x`, `z`), as a slope in
/// degrees.
fn slope_from_lattice(x: i32, z: i32, mut grad: impl FnMut(i32, i32) -> f64) -> f64 {
    let (gx, gz) = (x.div_euclid(SLOPE_LATTICE), z.div_euclid(SLOPE_LATTICE));
    let fx = f64::from(x.rem_euclid(SLOPE_LATTICE)) / f64::from(SLOPE_LATTICE);
    let fz = f64::from(z.rem_euclid(SLOPE_LATTICE)) / f64::from(SLOPE_LATTICE);
    let (a, b) = (grad(gx, gz), grad(gx + 1, gz));
    let (c, d) = (grad(gx, gz + 1), grad(gx + 1, gz + 1));
    bilerp(a, b, c, d, fx, fz).atan().to_degrees()
}

/// Half width limit (blocks) a river keeps on terrain of `deg` degrees.
fn w_steep(deg: f64) -> f64 {
    W_STEEP_30 + (W_STEEP_45 - W_STEEP_30) * smoothstep(NARROW_FULL_DEG, STEEP_FULL_DEG, deg)
}

/// Effective half width of a river of half width `w_half` on terrain of `deg` degrees.
fn effective_half_width(w_half: f64, deg: f64) -> f64 {
    let k = smoothstep(NARROW_FROM_DEG, NARROW_FULL_DEG, deg);
    if k <= 0.0 {
        return w_half;
    }
    let steep_frac = STEEP_FRAC_35
        + (STEEP_FRAC_50 - STEEP_FRAC_35) * smoothstep(NARROW_FULL_DEG, STEEP_FULL_DEG, deg);
    let target = (w_half * steep_frac).max(w_steep(deg)).min(w_half);
    w_half + (target - w_half) * k
}

/// Hydro's half width of a river of this column's flux and level.
fn river_half_width_hg(hydro: &KeenisHydro, c: &HydroColumn) -> f64 {
    let hp = hydro.params();
    let flux = f64::from(c.river_flux);
    let level = usize::from(c.river_level).min(2);
    let w_b = (hp.width_base + hp.width_k * flux.sqrt())
        .max(hp.width_base)
        .min(hp.width_cap[level]);
    w_b.min(WIDTH_K * flux.sqrt()) * (f64::from(c.river_half_width) / w_b).min(1.0)
}

// ----------------------------------------------------------------------------------------------
// Coast lattice & sampling context
// ----------------------------------------------------------------------------------------------

/// A coast node: proximity of the sea and the mean relief of the land around it.
#[derive(Clone, Copy, Debug)]
struct CoastNode {
    prox: f64,
    relief: f64,
}

fn coast_node(field: &KeenisField, gx: i32, gz: i32) -> CoastNode {
    let (cx, cz) = (gx * COAST_LATTICE, gz * COAST_LATTICE);
    let (mut nearest2, mut sum, mut count) = (i32::MAX, 0.0f64, 0u32);
    for b in -6i32..=6 {
        for a in -6i32..=6 {
            let r2 = a * a + b * b;
            if r2 > 36 {
                continue;
            }
            let h = f64::from(
                field
                    .sample_surface_only(
                        f64::from(cx + COAST_LATTICE * a),
                        f64::from(cz + COAST_LATTICE * b),
                    )
                    .height,
            );
            if h < SEA {
                nearest2 = nearest2.min(r2);
            }
            if h >= SEA - 1.0 {
                sum += h - SEA;
                count += 1;
            }
        }
    }
    let prox = if nearest2 == i32::MAX {
        0.0
    } else {
        (1.0 - f64::from(COAST_LATTICE) * f64::from(nearest2).sqrt() / 96.0).max(0.0)
    };
    let relief = if count == 0 {
        0.0
    } else {
        sum / f64::from(count)
    };
    CoastNode { prox, relief }
}

/// The sampling context of one tile or window: hydro, the field, and memoised coast/mouth nodes.
struct Shaping<'a> {
    shaper: &'a RiverShaper,
    hydro: &'a KeenisHydro,
    field: &'a KeenisField,
    erosion: &'a KeenisErosion,
    coast: FxHashMap<(i32, i32), CoastNode>,
    grad: FxHashMap<(i32, i32), f64>,
    mouths: FxHashMap<(i32, i32), Arc<Vec<Mouth>>>,
}

impl<'a> Shaping<'a> {
    fn new(shaper: &'a RiverShaper) -> Self {
        Self {
            shaper,
            hydro: &shaper.hydro,
            field: &shaper.field,
            erosion: &shaper.erosion,
            coast: FxHashMap::default(),
            grad: FxHashMap::default(),
            mouths: FxHashMap::default(),
        }
    }

    fn slope(&mut self, x: i32, z: i32) -> f64 {
        let erosion = self.erosion;
        let grad = &mut self.grad;
        slope_from_lattice(x, z, |gx, gz| {
            *grad
                .entry((gx, gz))
                .or_insert_with(|| lattice_gradient_eroded(erosion, gx, gz))
        })
    }

    fn coast_node(&mut self, gx: i32, gz: i32) -> CoastNode {
        if let Some(n) = self.coast.get(&(gx, gz)) {
            return *n;
        }
        let hit = self.shaper.coast.get((gx, gz));
        let node = hit.map_or_else(
            || {
                let n = Arc::new(coast_node(self.field, gx, gz));
                *self.shaper.coast.insert((gx, gz), n)
            },
            |n| *n,
        );
        self.coast.insert((gx, gz), node);
        node
    }

    /// Mouth classes at column (`x`, `z`): `(ec, delta_k)` from the bilinear coast nodes.
    fn coast_at(&mut self, x: i32, z: i32) -> (f64, f64) {
        let (gx, gz) = (x.div_euclid(COAST_LATTICE), z.div_euclid(COAST_LATTICE));
        let fx = f64::from(x.rem_euclid(COAST_LATTICE)) / f64::from(COAST_LATTICE);
        let fz = f64::from(z.rem_euclid(COAST_LATTICE)) / f64::from(COAST_LATTICE);
        let n = [
            self.coast_node(gx, gz),
            self.coast_node(gx + 1, gz),
            self.coast_node(gx, gz + 1),
            self.coast_node(gx + 1, gz + 1),
        ];
        let prox = bilerp(n[0].prox, n[1].prox, n[2].prox, n[3].prox, fx, fz);
        let relief = bilerp(n[0].relief, n[1].relief, n[2].relief, n[3].relief, fx, fz);
        coast_classes(prox, relief)
    }

    /// All verified real river mouths inside world-aligned `MOUTH_CELL` (`mcx`, `mcz`),
    /// taken directly from the hydro graph's shoreline crossings (`KeenisHydro::mouths_in_rect`).
    fn mouths_in_cell(&mut self, mcx: i32, mcz: i32) -> Arc<Vec<Mouth>> {
        if let Some(m) = self.mouths.get(&(mcx, mcz)) {
            return Arc::clone(m);
        }
        if let Some(hit) = self.shaper.mouths.get((mcx, mcz)) {
            self.mouths.insert((mcx, mcz), Arc::clone(&hit));
            return hit;
        }
        let x0 = f64::from(mcx * mouth::MOUTH_CELL);
        let z0 = f64::from(mcz * mouth::MOUTH_CELL);
        let x1 = x0 + f64::from(mouth::MOUTH_CELL);
        let z1 = z0 + f64::from(mouth::MOUTH_CELL);
        let hms = self.hydro.mouths_in_rect(x0, z0, x1, z1);
        let mut out = Vec::new();
        for hm in hms {
            if hm.upstream_len < mouth::MIN_UPSTREAM_LEN {
                continue;
            }
            let (mx, mz) = (hm.x, hm.z);
            if mx < x0 || mx >= x1 || mz < z0 || mz >= z1 {
                continue;
            }
            let (ix, iz) = (mx.round() as i32, mz.round() as i32);
            let (ec, delta_k) = self.coast_at(ix, iz);
            let c = self.hydro.sample_column(mx, mz);
            let slope = self.slope(ix, iz);
            let w_hg = if f64::from(c.river_distance).is_finite() && !c.river_is_lake {
                river_half_width_hg(self.hydro, &c)
            } else {
                hm.w_half
            };
            let w_eff = effective_half_width(w_hg, slope);
            let reach = (3.0 * w_eff).clamp(10.0, mouth::DELTA_MAX_REACH);
            out.push(Mouth {
                x: mx,
                z: mz,
                dx: hm.dx,
                dz: hm.dz,
                w_eff,
                reach,
                ec,
                delta_k,
                upstream_len: hm.upstream_len,
            });
        }
        let arc = Arc::new(out);
        self.shaper.mouths.insert((mcx, mcz), Arc::clone(&arc));
        self.mouths.insert((mcx, mcz), Arc::clone(&arc));
        arc
    }

    /// Whether a verified delta-class mouth lies within `reach + extra` of `(x, z)`.
    fn has_delta_mouth_near(&mut self, x: i32, z: i32, extra: f64) -> bool {
        let (mcx, mcz) = (
            x.div_euclid(mouth::MOUTH_CELL),
            z.div_euclid(mouth::MOUTH_CELL),
        );
        let (fx, fz) = (f64::from(x), f64::from(z));
        for dz in -1..=1 {
            for dx in -1..=1 {
                let ms = self.mouths_in_cell(mcx + dx, mcz + dz);
                for m in ms.iter() {
                    if m.del() > 0.5 && (fx - m.x).hypot(fz - m.z) <= m.reach + extra {
                        return true;
                    }
                }
            }
        }
        false
    }

    /// Smooth lobe delta bar bed at sea column `(x, z)` from verified real delta mouths.
    fn delta_lobe_bed_at(&mut self, x: i32, z: i32, natural: i32) -> Option<i32> {
        if natural < mouth::DELTA_MIN_N || natural >= SEA_TOP {
            return None;
        }
        let (mcx, mcz) = (
            x.div_euclid(mouth::MOUTH_CELL),
            z.div_euclid(mouth::MOUTH_CELL),
        );
        let mut best: Option<i32> = None;
        for dz in -1..=1 {
            for dx in -1..=1 {
                let ms = self.mouths_in_cell(mcx + dx, mcz + dz);
                for m in ms.iter() {
                    if let Some(bed) = mouth::delta_lobe_bed(m, x, z, natural) {
                        best = Some(best.map_or(bed, |b| b.max(bed)));
                    }
                }
            }
        }
        best
    }

    /// Hydro v2.1 river/lake water and coastal metadata at column (`x`, `z`).
    fn river_base_with_coast(
        &mut self,
        x: i32,
        z: i32,
        c: &HydroColumn,
        tile_coast: &mut Option<[CoastNode; 4]>,
        tile_cx_cz: (i32, i32),
    ) -> Base {
        let d = f64::from(c.river_distance);
        if !d.is_finite() {
            return DRY;
        }
        let lake = c.river_is_lake;
        let (ec, delta_k) = if lake {
            (0.0, 0.0)
        } else {
            let n = *tile_coast.get_or_insert_with(|| {
                let (gx, gz) = tile_cx_cz;
                [
                    self.coast_node(gx, gz),
                    self.coast_node(gx + 1, gz),
                    self.coast_node(gx, gz + 1),
                    self.coast_node(gx + 1, gz + 1),
                ]
            });
            let fx_c = f64::from(x & (COAST_LATTICE - 1)) / f64::from(COAST_LATTICE);
            let fz_c = f64::from(z & (COAST_LATTICE - 1)) / f64::from(COAST_LATTICE);
            let prox = bilerp(n[0].prox, n[1].prox, n[2].prox, n[3].prox, fx_c, fz_c);
            let relief = bilerp(
                n[0].relief,
                n[1].relief,
                n[2].relief,
                n[3].relief,
                fx_c,
                fz_c,
            );
            coast_classes(prox, relief)
        };
        let (w_m, e, island) = if ec <= 0.0 {
            (0.0, f64::INFINITY, false)
        } else {
            let slope = self.slope(x, z);
            let w_eff = effective_half_width(river_half_width_hg(self.hydro, c), slope);
            let est = ec * (1.0 - delta_k);
            let del = ec * delta_k;
            let w_m = w_eff * (1.0 + 1.2 * est);

            let delta = del > 0.05 && self.has_delta_mouth_near(x, z, 24.0);
            let (w_main, spread, w_side) = if delta {
                let (fx, fz) = (f64::from(x), f64::from(z));
                (
                    w_m * (1.0 - 0.5 * del),
                    1.8 * w_eff
                        * smoothstep(0.1, 0.9, del)
                        * (1.0 + 0.1 * f64::from(value2(RC2_SEED, SALT_D, fx / 96.0, fz / 96.0))),
                    0.35 * w_eff * smoothstep(0.1, 0.4, del),
                )
            } else {
                (w_m, 0.0, 0.0)
            };
            let side_dev = (d - spread).abs();
            let side = delta && w_side > 0.0;
            let in_main = d <= w_main;
            let in_side = side && side_dev <= w_side;
            let mut e = (d - w_main).max(0.0);
            if side {
                e = e.min((side_dev - w_side).max(0.0));
            }
            let island = delta && !in_main && !in_side && d < spread;
            (w_m, e, island)
        };

        let cut = c.base.height.floor() as i32;
        // The model's carve depth. A basin (lake) column the block-grid fill leaves dry is carved
        // like a bank (toward `cut`, never below the water beside it), not put back to the natural
        // top. Channel columns are never left dry: the fill keeps them at its settled level.
        let f18_h = self.field.sample_surface_only(f64::from(x), f64::from(z)).height;
        let bank_cut = (f18_h - c.base.height).max(0.0);
        let (t, bed) = if c.has_water() {
            // The model owns the water level; the one conversion (lakes and rivers alike) turns
            // it into the body's integer level. Bodies above the sea get their final level and
            // footprint from the block-grid fill in `compute_plan`.
            let t0 = block_fill::water_surface_block(c.river_water_y);
            (t0, cut.min(t0 - 1))
        } else {
            (NONE, 0)
        };
        Base {
            island,
            lake,
            cut,
            bed,
            t,
            w_m,
            e,
            ec,
            delta_k,
            bank_cut,
            waterfall_lip: c.is_waterfall_lip,
        }
    }
}

/// B1/B1b: every 4-adjacent wet step of two blocks or more (after
/// [`river_water::spill_unsupported_steps`], always a fall over a rock sill) marks its upper column
/// a waterfall lip on the `side` × `side` window, so the solve draws a vanilla curtain there.
fn mark_step_lips(side: usize, t: &[i32], bed: &[i32], lip: &mut [bool]) {
    for gz in 1..side - 1 {
        for gx in 1..side - 1 {
            let i = gz * side + gx;
            if t[i] == NONE {
                continue;
            }
            for ni in [i - 1, i + 1, i - side, i + side] {
                if t[ni] != NONE && t[i] >= t[ni] + 2 {
                    debug_assert!(river_water::is_sill_fall(t[i], bed[i], t[ni]));
                    lip[i] = true;
                }
            }
        }
    }
}

/// Integer form of the model's valley carve on a dry column (PROPOSAL rule 6): lower the natural
/// top `n_top` toward the model ground `b.cut`, never below the water a wet neighbour holds
/// (`lo`), never more than 1 below the water held next to a dry neighbour (`nb_lo`), and never
/// above `n_top` (carve-only).
fn dry_bank_carve(b: &Base, n_top: i32, lo: Option<i32>, nb_lo: Option<i32>) -> i32 {
    if b.bank_cut <= 0.05 {
        return n_top;
    }
    let min_bed = lo.map_or_else(
        || nb_lo.map_or(SEA_TOP, |l| (l - 1).max(SEA_TOP)),
        |l| l.max(SEA_TOP),
    );
    let target = b.cut.max(min_bed);
    let taper = smoothstep(0.0, 2.0, f64::from(b.bank_cut)) as f32;
    let blend = if lo.is_some() { 1.0 } else { taper };
    let carved = (n_top as f32 * (1.0 - blend) + target as f32 * blend).round() as i32;
    carved.max(target).min(n_top)
}

// ----------------------------------------------------------------------------------------------
// Plan & caches
// ----------------------------------------------------------------------------------------------

/// The planned shape of one column.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlanColumn {
    /// Final ground (topmost solid y).
    pub bed: i32,
    /// Body water top, for wet columns.
    pub water_top: Option<i32>,
    /// Highest water y (`M`), for wet columns.
    pub top: Option<i32>,
    /// Film and ramp cells above the body, ascending y.
    pub film: Vec<Cell>,
    /// Whether this column is wet in the river plan.
    pub touched: bool,
    /// `floor(hydro height)` at the column.
    pub cut: i32,
    /// Natural surface `N` (non-wet columns that needed it).
    pub natural: Option<i32>,
    /// The containment height from adjacent water (dry columns next to water).
    pub lo: Option<i32>,
    /// Sand or gravel on the topmost solid block.
    pub mark: Option<Mark>,
    /// A delta built this dry column up out of the sea (its `bed` is above `natural`).
    pub raised: bool,
}

/// The plan of one chunk: `cols[lz * 16 + lx]`, `None` where rivers leave the terrain alone.
#[derive(Debug)]
pub struct ChunkPlan {
    pub cols: Vec<Option<PlanColumn>>,
    pub any_column: bool,
    pub waterfall_lip_mask: [u128; 2],
    /// p5-fix7 F2 plunge notches `(lz * 16 + lx, y_lo, y_hi)`: air carved under a pour-over
    /// brink, behind its curtain (see [`river_water::plunge_notch`]).
    pub plunge_notches: Vec<(u8, i32, i32)>,
}

impl ChunkPlan {
    #[must_use]
    pub fn empty() -> Self {
        Self {
            cols: vec![None; 256],
            any_column: false,
            waterfall_lip_mask: [0, 0],
            plunge_notches: Vec::new(),
        }
    }

    #[must_use]
    #[inline]
    pub const fn is_waterfall_lip(&self, lx: usize, lz: usize) -> bool {
        let idx = lz * 16 + lx;
        ((self.waterfall_lip_mask[idx >> 7] >> (idx & 127)) & 1) != 0
    }

    #[must_use]
    pub fn empty_arc() -> Arc<Self> {
        static EMPTY: LazyLock<Arc<ChunkPlan>> = LazyLock::new(|| Arc::new(ChunkPlan::empty()));
        Arc::clone(&EMPTY)
    }

    #[must_use]
    #[inline]
    pub const fn has_any(&self) -> bool {
        self.any_column
    }

    #[must_use]
    #[inline]
    pub fn get(&self, lx: usize, lz: usize) -> Option<&PlanColumn> {
        if !self.any_column {
            return None;
        }
        self.cols[lz * 16 + lx].as_ref()
    }
}

struct Tile {
    cols: Box<[Base; 256]>,
    has_activity: bool,
}

impl Tile {
    fn empty_arc() -> Arc<Self> {
        static EMPTY: LazyLock<Arc<Tile>> = LazyLock::new(|| {
            Arc::new(Tile {
                cols: Box::new([DRY; 256]),
                has_activity: false,
            })
        });
        Arc::clone(&EMPTY)
    }
}

impl std::ops::Deref for Tile {
    type Target = [Base; 256];
    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.cols
    }
}

struct ShardedCache<V> {
    shards: [Mutex<Cache<V>>; CACHE_SHARDS],
}

impl<V> ShardedCache<V> {
    fn new(total_cap: usize) -> Self {
        let shard_cap = (total_cap / CACHE_SHARDS).max(16);
        Self {
            shards: std::array::from_fn(|_| Mutex::new(Cache::new(shard_cap))),
        }
    }

    #[inline]
    const fn shard_idx(key: (i32, i32)) -> usize {
        let h = (key.0 as u32).wrapping_mul(0x9e37_79b1)
            ^ (key.1 as u32).wrapping_mul(0x85eb_ca77);
        ((h ^ (h >> 16)) as usize) & (CACHE_SHARDS - 1)
    }

    #[inline]
    fn get(&self, key: (i32, i32)) -> Option<Arc<V>> {
        self.shards[Self::shard_idx(key)]
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(key)
    }

    #[inline]
    fn insert(&self, key: (i32, i32), value: Arc<V>) -> Arc<V> {
        self.shards[Self::shard_idx(key)]
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(key, value)
    }
}

struct Cache<V> {
    map: FxHashMap<(i32, i32), Arc<V>>,
    order: VecDeque<(i32, i32)>,
    cap: usize,
}

impl<V> Cache<V> {
    fn new(cap: usize) -> Self {
        Self {
            map: FxHashMap::default(),
            order: VecDeque::new(),
            cap,
        }
    }

    fn get(&self, key: (i32, i32)) -> Option<Arc<V>> {
        self.map.get(&key).cloned()
    }

    fn insert(&mut self, key: (i32, i32), value: Arc<V>) -> Arc<V> {
        if let Some(existing) = self.map.get(&key) {
            return Arc::clone(existing);
        }
        while self.map.len() >= self.cap {
            let Some(old) = self.order.pop_front() else {
                break;
            };
            self.map.remove(&old);
        }
        self.order.push_back(key);
        self.map.insert(key, Arc::clone(&value));
        value
    }
}

/// Surface model output for a 4x4 cell: column tops `tops[dz][dx]`, and a 16-bit mask
/// `fallback` whose bit `(dz * 4 + dx)` is set where `surface_cell_eroded` found no surface and
/// fell back to `floor(eroded height)`.
#[derive(Clone, Copy)]
struct NaturalCell {
    tops: [[i32; 4]; 4],
    fallback: u16,
}

impl NaturalCell {
    #[inline]
    const fn get(&self, x: i32, z: i32) -> (i32, bool) {
        let (dx, dz) = ((x & 3) as usize, (z & 3) as usize);
        let bit = 1u16 << (dz * 4 + dx);
        (self.tops[dz][dx], (self.fallback & bit) != 0)
    }
}

/// The river shape of a world.
///
/// Hydro v2.1, the crate's surface model, and bounded caches (tiles, plans, natural surface
/// cells, coast nodes, and river mouths). Thread-safe; every answer is a pure function of the
/// position.
pub struct RiverShaper {
    hydro: Arc<KeenisHydro>,
    field: Arc<KeenisField>,
    erosion: Arc<KeenisErosion>,
    roughness: Arc<dyn Noise3>,
    tiles: ShardedCache<Tile>,
    plans: ShardedCache<ChunkPlan>,
    cells: ShardedCache<NaturalCell>,
    coast: ShardedCache<CoastNode>,
    mouths: ShardedCache<Vec<Mouth>>,
    /// Sea-ending river chain ends of a super tile and their [`SeaMouth`]s.
    sea_mouths: ShardedCache<SeaMouthTile>,
    /// Block-grid fills ([`block_fill::fill_body`]) of every body with own columns in a chunk.
    chunk_bodies: ShardedCache<Vec<Arc<BodyFill>>>,
    /// Fills already found from other chunks, by the chunks their bounds touch (memo only).
    body_hints: BodyHints,
    /// Base fills (every lower body a wall) of the bodies a fill looked at (memo only).
    base_hints: BodyHints,
    /// Columns whose natural surface was compared with the generated one, and how many differed.
    #[cfg(any(test, feature = "tripwires"))]
    natural_checked: AtomicU64,
    #[cfg(any(test, feature = "tripwires"))]
    natural_mismatch: AtomicU64,
}

impl RiverShaper {
    #[must_use]
    pub fn new(
        hydro: Arc<KeenisHydro>,
        field: Arc<KeenisField>,
        erosion: Arc<KeenisErosion>,
        roughness: Arc<dyn Noise3>,
    ) -> Self {
        Self {
            hydro,
            field,
            erosion,
            roughness,
            tiles: ShardedCache::new(TILE_CAP),
            plans: ShardedCache::new(PLAN_CAP),
            cells: ShardedCache::new(CELL_CAP),
            coast: ShardedCache::new(COAST_CAP),
            mouths: ShardedCache::new(MOUTH_CAP),
            sea_mouths: ShardedCache::new(SEA_MOUTH_CAP),
            chunk_bodies: ShardedCache::new(BODY_CAP),
            body_hints: Mutex::new(FxHashMap::default()),
            base_hints: Mutex::new(FxHashMap::default()),
            #[cfg(any(test, feature = "tripwires"))]
            natural_checked: AtomicU64::new(0),
            #[cfg(any(test, feature = "tripwires"))]
            natural_mismatch: AtomicU64::new(0),
        }
    }

    /// All verified real river mouths inside the world rectangle `[x0, x1) x [z0, z1)`.
    #[must_use]
    pub fn mouths_in_window(&self, x0: i32, z0: i32, x1: i32, z1: i32) -> Vec<Mouth> {
        let mut shaping = Shaping::new(self);
        let cx0 = x0.div_euclid(mouth::MOUTH_CELL);
        let cz0 = z0.div_euclid(mouth::MOUTH_CELL);
        let cx1 = (x1 - 1).div_euclid(mouth::MOUTH_CELL);
        let cz1 = (z1 - 1).div_euclid(mouth::MOUTH_CELL);
        let mut out = Vec::new();
        for cz in cz0..=cz1 {
            for cx in cx0..=cx1 {
                for m in shaping.mouths_in_cell(cx, cz).iter() {
                    if m.x >= f64::from(x0)
                        && m.x < f64::from(x1)
                        && m.z >= f64::from(z0)
                        && m.z < f64::from(z1)
                    {
                        out.push(*m);
                    }
                }
            }
        }
        out
    }

    #[must_use]
    pub const fn hydro(&self) -> &Arc<KeenisHydro> {
        &self.hydro
    }

    #[must_use]
    pub const fn field(&self) -> &Arc<KeenisField> {
        &self.field
    }

    #[must_use]
    pub const fn roughness(&self) -> &Arc<dyn Noise3> {
        &self.roughness
    }

    /// `(checked, mismatched)`: how often the river pass saw a generated surface that differs from
    /// the natural surface this shaper computed for the column.
    ///
    /// Returns `(0, 0)` when the `tripwires` feature is disabled (release builds).
    #[must_use]
    #[allow(clippy::missing_const_for_fn)]
    pub fn natural_stats(&self) -> (u64, u64) {
        #[cfg(any(test, feature = "tripwires"))]
        {
            (
                self.natural_checked.load(Ordering::Relaxed),
                self.natural_mismatch.load(Ordering::Relaxed),
            )
        }
        #[cfg(not(any(test, feature = "tripwires")))]
        {
            (0, 0)
        }
    }

    /// The surface model's tops of the 4 x 4 cell whose minimum corner is (`x0`, `z0`), a multiple
    /// of 4, indexed `[dz][dx]`, along with a 16-bit mask of columns where the model found no
    /// surface and fell back to `floor(eroded height)`.
    fn natural_cell_full(&self, x0: i32, z0: i32) -> NaturalCell {
        let erosion = &*self.erosion;
        let rough = &self.roughness;
        let cell = surface_cell_eroded(x0, z0, erosion, |x, y, z| {
            f64::from(rough.sample(f64::from(x), f64::from(y), f64::from(z)))
        });
        let mut tops = [[0; 4]; 4];
        let mut fallback = 0u16;
        for (dz, row) in cell.iter().enumerate() {
            for (dx, top) in row.iter().enumerate() {
                tops[dz][dx] = top.unwrap_or_else(|| {
                    fallback |= 1u16 << (dz * 4 + dx);
                    erosion
                        .eroded_height_at(x0 + dx as i32, z0 + dz as i32)
                        .floor() as i32
                });
            }
        }
        NaturalCell { tops, fallback }
    }

    /// Cached [`Self::natural_cell_full`] routed through the 64-shard `self.cells` cache.
    #[inline]
    fn natural_cell_full_cached(&self, x0: i32, z0: i32) -> Arc<NaturalCell> {
        let key = (x0 >> 2, z0 >> 2);
        if let Some(hit) = self.cells.get(key) {
            return hit;
        }
        let cell = Arc::new(self.natural_cell_full(x0, z0));
        self.cells.insert(key, cell)
    }

    /// Cached 4x4 surface-model tops (`[dz][dx]`), routed through the 64-shard `self.cells` cache.
    #[must_use]
    pub fn natural_cell_cached(&self, x0: i32, z0: i32) -> [[i32; 4]; 4] {
        self.natural_cell_full_cached(x0, z0).tops
    }

    /// The surface model's tops of the 4 x 4 cell whose minimum corner is (`x0`, `z0`), a multiple
    /// of 4, indexed `[dz][dx]`.
    #[must_use]
    pub fn natural_cell(&self, x0: i32, z0: i32) -> [[i32; 4]; 4] {
        self.natural_cell_cached(x0, z0)
    }

    /// The natural (eroded) surface of column (`x`, `z`), the same Y the generated noise stage has.
    #[must_use]
    pub fn natural_top(&self, x: i32, z: i32) -> i32 {
        self.natural_cell(x & !3, z & !3)[(z & 3) as usize][(x & 3) as usize]
    }

    /// Populates the cached tile for chunk `(cx, cz)` reusing a pre-sampled 16x16 `HydroColumn`
    /// grid (from `KeenisChunkPlan`) when the tile is not yet cached.
    pub fn prime_tile_with_hydro(&self, cx: i32, cz: i32, hydro: &[HydroColumn; 256]) {
        if self.tiles.get((cx, cz)).is_some() {
            return;
        }
        let _ = self.tile_with_hydro(cx, cz, Some(hydro));
    }

    fn tile(&self, cx: i32, cz: i32) -> Arc<Tile> {
        self.tile_with_hydro(cx, cz, None)
    }

    /// The [`Base`] of column (`x`, `z`).
    #[doc(hidden)]
    #[must_use]
    pub fn base_at(&self, x: i32, z: i32) -> Base {
        self.tile(x >> 4, z >> 4)[((z & 15) * 16 + (x & 15)) as usize]
    }

    /// The model's integer water level at (`x`, `z`) (the one conversion, as in [`Base::t`]), or
    /// [`NONE`], from the single-column API: the sea mouth walks read a handful of columns and
    /// must not build whole chunk tiles for them.
    fn model_level_at(&self, x: i32, z: i32) -> i32 {
        let c = self.hydro.sample_column(f64::from(x), f64::from(z));
        if c.has_water() && c.river_distance.is_finite() {
            block_fill::water_surface_block(c.river_water_y)
        } else {
            NONE
        }
    }

    /// Sea-level land the model calls sea: natural top exactly `SEA_TOP`, dry for the model (its
    /// level `t` is [`NONE`]), and F18 ground below `SEA - 1` (the model's own sea).
    fn model_sea_land(&self, x: i32, z: i32, natural: i32, t: i32) -> bool {
        natural == SEA_TOP
            && t == NONE
            && f64::from(
                self.field
                    .sample_surface_only(f64::from(x), f64::from(z))
                    .height,
            ) < SEA - 1.0
    }

    /// Side of the model's super tiles (the sea mouth lookup grid).
    fn super_tile_size(&self) -> f64 {
        self.hydro.hydro_v21().config().super_tile_size
    }

    /// The sea-ending river chains whose end lies in super tile (`tx`, `tz`). Only the chain data
    /// is read here; each mouth's corridor ([`Self::join_sea_mouth`]) is worked out the first time
    /// a column near its end asks ([`MouthLookup`]).
    fn sea_mouth_tile(&self, tx: i32, tz: i32) -> Arc<SeaMouthTile> {
        if let Some(v) = self.sea_mouths.get((tx, tz)) {
            return v;
        }
        let st = self.hydro.hydro_v21().super_tile(tx, tz);
        let mut ends = Vec::new();
        for ch in &st.chains {
            let n = ch.pts_x.len();
            if n < 2
                || !matches!(ch.regimes.get(n - 1), Some(ReachKind::CoastalMouth))
                || ch.water_y[n - 1] > SEA
            {
                continue;
            }
            let (x, z) = (ch.pts_x[n - 1], ch.pts_z[n - 1]);
            if !(st.x_min..st.x_max).contains(&x) || !(st.z_min..st.z_max).contains(&z) {
                continue; // a neighbour tile's chain end
            }
            if let Some((dx, dz)) = (0..n - 1).rev().find_map(|k| {
                let (ddx, ddz) = (x - ch.pts_x[k], z - ch.pts_z[k]);
                let len = ddx.hypot(ddz);
                (len > 0.5).then(|| (ddx / len, ddz / len))
            }) {
                ends.push((x, z, dx, dz));
            }
        }
        let joined = ends.iter().map(|_| OnceLock::new()).collect();
        self.sea_mouths
            .insert((tx, tz), Arc::new(SeaMouthTile { ends, joined }))
    }

    /// The sea mouth of the chain ending at (`x`, `z`) heading (`dx`, `dz`), if its corridor joins
    /// the river to the block sea across sea-level land the model calls sea.
    ///
    /// The chain end must lie in the river's sea-level water (`t == SEA_TOP`). The corridor is the
    /// river's footprint width there (walked across the chain), and its length is the walk along
    /// the chain direction from the end: through the river's own water, then through
    /// [`Self::model_sea_land`], to the first column of block sea. Any other column on the way
    /// (higher land, land the model keeps) means the river does not end in this sea: no join.
    /// Both walks stay within [`MOUTH_REACH`] of the chain end (the plan window's pad, so the
    /// corridor lies inside the windows of the chunks around the river's end); a mouth whose walk
    /// goes further does not join at all, it is never cut short.
    fn join_sea_mouth(&self, x: f64, z: f64, dx: f64, dz: f64) -> Option<SeaMouth> {
        const STEP: f64 = 0.25;
        let col = |s: f64, ox: f64, oz: f64| {
            ((x + ox * s).floor() as i32, (z + oz * s).floor() as i32)
        };
        let (x0, z0) = col(0.0, dx, dz);
        if self.model_level_at(x0, z0) != SEA_TOP {
            return None;
        }
        let width = |ox: f64, oz: f64| {
            let mut s = 0.0;
            while s <= MOUTH_REACH {
                let (cx, cz) = col(s + STEP, ox, oz);
                if self.model_level_at(cx, cz) == NONE {
                    return Some(s);
                }
                s += STEP;
            }
            None
        };
        let left = width(-dz, dx)?;
        let right = width(dz, -dx)?;
        let mut s = 0.0;
        let mut land = false;
        while s <= MOUTH_REACH {
            s += STEP;
            let (cx, cz) = col(s, dx, dz);
            let natural = self.natural_top(cx, cz);
            if natural < SEA_TOP {
                return land.then_some(SeaMouth {
                    x,
                    z,
                    dx,
                    dz,
                    left,
                    right,
                    reach: s,
                });
            }
            let t = self.model_level_at(cx, cz);
            if t != NONE {
                continue; // still the river's water
            }
            if !self.model_sea_land(cx, cz, natural, t) {
                return None;
            }
            land = true;
        }
        None
    }

    /// p5-fix6 E1: column (`x`, `z`) is sea for the plan. It lies in a [`SeaMouth`] corridor and
    /// is sea-level land the model calls sea ([`Self::model_sea_land`]; `natural` is its natural
    /// top, asked only inside a corridor).
    fn is_mouth_sea(
        &self,
        mouths: &MouthLookup,
        x: i32,
        z: i32,
        natural: impl FnOnce() -> i32,
    ) -> bool {
        mouths.covers(self, x, z) && self.model_sea_land(x, z, natural(), self.base_at(x, z).t)
    }

    fn tile_with_hydro(
        &self,
        cx: i32,
        cz: i32,
        precomputed_hydro: Option<&[HydroColumn; 256]>,
    ) -> Arc<Tile> {
        if let Some(t) = self.tiles.get((cx, cz)) {
            return t;
        }
        if precomputed_hydro.is_none()
            && !self.hydro.hydro_v21().has_any_feature_in_chunk(cx, cz)
        {
            return Tile::empty_arc();
        }
        let mut shaping = Shaping::new(self);
        let mut owned_hydro;
        let hydro_slice: &[HydroColumn; 256] = if let Some(h) = precomputed_hydro {
            h
        } else {
            owned_hydro = [HydroColumn::default(); 256];
            self.hydro
                .sample_chunk_16x16(cx * 16, cz * 16, &mut owned_hydro);
            &owned_hydro
        };
        let mut tile_coast: Option<[CoastNode; 4]> = None;
        let mut cols = Vec::with_capacity(256);
        let mut has_activity = false;
        let x0 = cx * 16;
        let z0 = cz * 16;
        for lz in 0..16 {
            let z = z0 + lz;
            let row = (lz * 16) as usize;
            for lx in 0..16 {
                let x = x0 + lx;
                let idx = row + lx as usize;
                let hc = &hydro_slice[idx];
                if !hc.river_distance.is_finite() {
                    cols.push(DRY);
                    continue;
                }
                let b = shaping.river_base_with_coast(x, z, hc, &mut tile_coast, (cx, cz));
                if b.t != NONE || b.ec > 0.0 || b.bank_cut > 0.05 {
                    has_activity = true;
                }
                cols.push(b);
            }
        }
        let cols: Box<[Base; 256]> = cols
            .into_boxed_slice()
            .try_into()
            .unwrap_or_else(|_| unreachable!("256 columns"));
        self.tiles
            .insert((cx, cz), Arc::new(Tile { cols, has_activity }))
    }

    /// The (cached) plan of chunk (`cx`, `cz`).
    #[must_use]
    pub fn plan(&self, cx: i32, cz: i32) -> Arc<ChunkPlan> {
        let timer = keenis_terrain::stage_timers::Timer::start();
        if let Some(p) = self.plans.get((cx, cz)) {
            timer.finish(keenis_terrain::stage_timers::Stage::RiverPlanWarm);
            return p;
        }
        // Hydro v2.1 Tile-BVH dry-upland early-out: only skip when the entire PAD_CHUNKS
        // neighborhood has zero Hydro v2.1 features, so chunk borders stay 100% seamless and
        // `plan(cx, cz) == compute_plan(cx, cz, PAD_CHUNKS)`.
        let v21 = self.hydro.hydro_v21();
        let x0 = (cx - PAD_CHUNKS) * 16 - 4;
        let z0 = (cz - PAD_CHUNKS) * 16 - 4;
        let x1 = (cx + PAD_CHUNKS + 1) * 16 + 4;
        let z1 = (cz + PAD_CHUNKS + 1) * 16 + 4;
        if !v21.has_any_feature_in_box(x0, z0, x1, z1) {
            timer.finish(keenis_terrain::stage_timers::Stage::RiverPlanCold);
            return ChunkPlan::empty_arc();
        }
        let computed = self.compute_plan(cx, cz, PAD_CHUNKS);
        let plan = if computed.any_column {
            Arc::new(computed)
        } else {
            ChunkPlan::empty_arc()
        };
        let out = self.plans.insert((cx, cz), plan);
        timer.finish(keenis_terrain::stage_timers::Stage::RiverPlanCold);
        out
    }

    /// The shape of column (`x`, `z`), `None` where the noise terrain stands.
    #[must_use]
    pub fn river_column(&self, x: i32, z: i32) -> Option<RiverColumn> {
        self.plan(x >> 4, z >> 4)
            .get((x & 15) as usize, (z & 15) as usize)
            .map(|c| RiverColumn {
                bed: c.bed,
                water_top: c.water_top,
                top: c.top,
                mark: c.mark,
            })
    }

    /// The plan of a chunk computed over a window of `pad` chunks around it (not cached). The
    /// result does not depend on `pad` once it is at least [`PAD_CHUNKS`].
    #[must_use]
    pub fn compute_plan(&self, cx: i32, cz: i32, pad: i32) -> ChunkPlan {
        let n = (2 * pad + 1) as usize;
        let side = 16 * n;
        let tiles: Vec<Arc<Tile>> = (0..n * n)
            .map(|k| self.tile(cx - pad + (k % n) as i32, cz - pad + (k / n) as i32))
            .collect();
        // Dry-window early-out: if no tile in the window has any river/lake or coast activity,
        // skip all solver buffers and surface-cell lookups. Only check delta lobes if a verified
        // delta mouth is nearby.
        if !tiles.iter().any(|t| t.has_activity) {
            let mut shaping = Shaping::new(self);
            if !shaping.has_delta_mouth_near(cx * 16 + 8, cz * 16 + 8, 24.0) {
                return ChunkPlan::empty();
            }
            let center_tile = &tiles[pad as usize * n + pad as usize];
            let mut cols = Vec::with_capacity(256);
            let mut any_column = false;
            for lz in 0..16usize {
                for lx in 0..16usize {
                    let x = cx * 16 + lx as i32;
                    let z = cz * 16 + lz as i32;
                    let (n_top, is_fallback) =
                        self.natural_cell_full_cached(x & !3, z & !3).get(x, z);
                    if n_top < SEA_TOP
                        && !is_fallback
                        && n_top >= mouth::DELTA_MIN_N
                        && [(1, 0), (-1, 0), (0, 1), (0, -1)]
                            .into_iter()
                            .all(|(dx, dz)| {
                                let (nx, nz) = (x + dx, z + dz);
                                self.natural_cell_full_cached(nx & !3, nz & !3)
                                    .get(nx, nz)
                                    .0
                                    >= mouth::DELTA_MIN_N - 1
                            })
                        && let Some(bed) = shaping.delta_lobe_bed_at(x, z, n_top)
                    {
                        any_column = true;
                        cols.push(Some(PlanColumn {
                            bed,
                            water_top: None,
                            top: None,
                            film: Vec::new(),
                            touched: false,
                            cut: center_tile[lz * 16 + lx].cut,
                            natural: Some(n_top),
                            lo: None,
                            mark: Some(Mark::Sand),
                            raised: true,
                        }));
                    } else {
                        cols.push(None);
                    }
                }
            }
            return ChunkPlan {
                cols,
                any_column,
                waterfall_lip_mask: [0, 0],
                plunge_notches: Vec::new(),
            };
        }
        let at = |gx: usize, gz: usize| -> Base {
            tiles[(gz / 16) * n + gx / 16][(gz % 16) * 16 + gx % 16]
        };

        // Natural surface cells of the window, dense (the window origin is a multiple of 4), over
        // the shared cache.
        let (ox, oz) = (cx * 16 - pad * 16, cz * 16 - pad * 16);
        let ncw = side / 4;
        let mut naturals: Vec<Option<Arc<NaturalCell>>> = vec![None; ncw * ncw];
        let mut natural_info = |x: i32, z: i32| -> (i32, bool) {
            let (kx, kz) = ((x - ox) >> 2, (z - oz) >> 2);
            naturals[kz as usize * ncw + kx as usize]
                .get_or_insert_with(|| self.natural_cell_full_cached(x & !3, z & !3))
                .get(x, z)
        };
        let mut natural = |x: i32, z: i32| -> i32 { natural_info(x, z).0 };
        let pad_cols = pad as usize * 16;
        let world_of = |gx: usize, gz: usize| {
            (
                cx * 16 + gx as i32 - pad_cols as i32,
                cz * 16 + gz as i32 - pad_cols as i32,
            )
        };

        // Effective wet footprint: Hydro v2.1 wet columns above sea level (or with natural >= 61,
        // covering the ±1 block variance between the 4x4 natural estimate and exact 3D noise
        // heights so shoreline sand blocks at y=62 never plug an open sea-level river mouth).
        let mut t = vec![NONE; side * side];
        let mut bed = vec![0; side * side];
        let mut is_lake = vec![false; side * side];
        let mut waterfall_lip = vec![false; side * side];
        // Lip flags before the step lips are added (the model's Waterfall lips).
        let mut model_lip: Vec<bool> = Vec::new();
        let mut brinks: Vec<river_water::Brink> = Vec::new();
        let mut any_wet = false;
        // p5-fix6 E1: sea-level land the model calls sea, in a sea mouth's corridor, is sea for the
        // plan: its natural `SEA_TOP` block is carved to `SEA_TOP - 1` and vanilla sea water fills
        // it, so a river the model runs into its sea reaches the block sea.
        let mouths = MouthLookup::new(self, ox, oz, ox + side as i32 - 1, oz + side as i32 - 1);
        for gz in 0..side {
            for gx in 0..side {
                let b = at(gx, gz);
                if b.t == NONE {
                    let (x, z) = world_of(gx, gz);
                    if !mouths.is_empty() && self.is_mouth_sea(&mouths, x, z, || natural(x, z)) {
                        let i = gz * side + gx;
                        t[i] = SEA_TOP;
                        bed[i] = SEA_TOP - 1;
                        any_wet = true;
                    }
                    continue;
                }
                let (x, z) = world_of(gx, gz);
                if b.t > SEA_TOP || natural(x, z) >= SEA_TOP - 1 {
                    let i = gz * side + gx;
                    t[i] = b.t;
                    bed[i] = b.bed;
                    is_lake[i] = b.lake;
                    waterfall_lip[i] = b.waterfall_lip;
                    any_wet = true;
                }
            }
        }

        // Block-grid fill (p5): every body above the sea (model-wet columns sharing one integer
        // level: lakes, ponds, tarns, plunge and braid pools, flat river stretches) gets its
        // footprint and level from `block_fill::fill_body` over the written block heightmap. The
        // model's wet test only seeds the bodies. Fills reach at most `land_reach` (16) columns
        // past their own columns, so the bodies of the window's chunks plus one chunk around
        // them cover every fill that touches the window.
        if any_wet {
            let mut bodies: Vec<Arc<BodyFill>> = Vec::new();
            for bz in cz - pad - 1..=cz + pad + 1 {
                for bx in cx - pad - 1..=cx + pad + 1 {
                    for f in self.chunk_bodies(bx, bz).iter() {
                        if !bodies.iter().any(|g| g.key == f.key && g.y0 == f.y0) {
                            bodies.push(Arc::clone(f));
                        }
                    }
                }
            }
            bodies.sort_by_key(|f| (f.key, f.y0));
            let mut grid = ShaperGrid::new(self);
            for gz in 0..side {
                for gx in 0..side {
                    let i = gz * side + gx;
                    let (x, z) = world_of(gx, gz);
                    let b = at(gx, gz);
                    let own_body = b.t != NONE && b.t > SEA_TOP;
                    let mut y = NONE;
                    if own_body {
                        match bodies.iter().find(|f| f.y0 == b.t && f.is_own(x, z)) {
                            Some(f) if f.oversize => continue, // keep the model footprint
                            Some(f) if f.is_wet(x, z) => y = f.y,
                            Some(_) => {}
                            None => continue,
                        }
                    }
                    if y == NONE && (own_body || b.t == NONE) {
                        // Land, or a column its own body left dry: a higher body may flood it.
                        for f in &bodies {
                            if !f.oversize && f.is_wet(x, z) {
                                y = if y == NONE { f.y } else { y.min(f.y) };
                            }
                        }
                    }
                    if y == NONE {
                        if own_body {
                            t[i] = NONE;
                        }
                        continue;
                    }
                    t[i] = y;
                    bed[i] = grid.ground(x, z).min(y - 1);
                    if !own_body {
                        is_lake[i] = false;
                        waterfall_lip[i] = false;
                    }
                }
            }
            // p5-fix7 B1b: a fall needs a rock sill. Where two 4-adjacent wet columns step by two
            // blocks or more but the rock face of the step (`bed[u] - t[v]`) is lower than the
            // water standing on it (`t[u] - bed[u]`), the water is a wall beside the lower water,
            // not a fall over rock (a level the model's own ground can't hold, e.g. a second line
            // of a river kept high over a canyon the first line carved): it spills to
            // `max(t[v] + 1, bed[u] + 1)`, to a fixed point. Columns stay wet, levels only go
            // down (Priority-Flood at block scale).
            river_water::spill_unsupported_steps(side, side, &mut t, &bed);
            // p5-fix7 F2: pour-over. A sill fall whose lower column can keep its rock up to
            // `t_up - 2` becomes a brink one block below the upper water: a vanilla flowing ramp
            // pours over it and the curtain stands one column out, clear of the rock face (the
            // plunge notch behind it is carved by `carve_3d_specialists`). Brinks whose new water
            // the natural banks can't hold are reverted after the solve below.
            brinks = river_water::pour_over_brinks(side, side, &t, &bed, |i| {
                let (x, z) = world_of(i % side, i / side);
                natural(x, z)
            });
            for b in &brinks {
                t[b.v] = b.level();
                bed[b.v] = b.bed();
            }
            model_lip.clone_from(&waterfall_lip);
            // These levels are final: the solve draws them, it never changes them. Every
            // remaining step of two blocks or more is a fall over a rock sill, whether the model
            // flagged a lip (a Waterfall primitive), integer rounding of a steep continuous profile
            // made the step, the model's own long profile steps, or a fill moved one of the
            // levels. Mark the upper column a lip, so the solve draws a vanilla curtain at both
            // levels instead of its non-lip clamp lowering the upper column (or drying it into a
            // dam flush with the upper water when its bed is too high).
            mark_step_lips(side, &t, &bed, &mut waterfall_lip);
            any_wet = t.iter().any(|&v| v != NONE);
        }

        // Pumpkin never changes a water level: the model owns every level (through the fill
        // above). The only footprint edit is removing isolated 1-block inland specks.
        if any_wet {
            // Remove isolated 1-block inland specks deterministically on the padded window.
            for gz in 1..(side - 1) {
                for gx in 1..(side - 1) {
                    let i = gz * side + gx;
                    if t[i] == NONE || t[i] <= SEA_TOP || is_lake[i] {
                        continue;
                    }
                    let (x, z) = world_of(gx, gz);
                    let any_wet_nb = [(1i32, 0i32), (-1, 0), (0, 1), (0, -1)]
                        .into_iter()
                        .any(|(dx, dz)| {
                            let ni = (gz as i32 + dz) as usize * side + (gx as i32 + dx) as usize;
                            t[ni] != NONE || natural(x + dx, z + dz) < SEA_TOP
                        });
                    if !any_wet_nb {
                        t[i] = NONE;
                    }
                }
            }

            any_wet = t.iter().any(|&v| v != NONE);
        }

        // Exact vanilla water solve with flow-path knickpoint waterfall-lip gating. One solve:
        // the levels are final, so containment below is only checked, never repaired.
        let mut sol = river_water::Solution {
            cells: vec![Vec::new(); side * side],
            top: vec![None; side * side],
            body_top: vec![NONE; side * side],
        };
        if any_wet {
            let mut sea_floor = vec![NONE; side * side];
            let mut any_sea = false;
            for gz in 0..side {
                for gx in 0..side {
                    let i = gz * side + gx;
                    if t[i] == NONE {
                        continue;
                    }
                    let (x, z) = world_of(gx, gz);
                    for (dx, dz) in [(1i32, 0i32), (-1, 0), (0, 1), (0, -1)] {
                        let (nx, nz) = (gx as i32 + dx, gz as i32 + dz);
                        if nx < 0 || nz < 0 || nx >= side as i32 || nz >= side as i32 {
                            continue;
                        }
                        let ni = nz as usize * side + nx as usize;
                        if t[ni] == NONE {
                            let nt = natural(x + dx, z + dz);
                            if nt < SEA_TOP {
                                sea_floor[ni] = nt;
                                any_sea = true;
                            }
                        }
                    }
                }
            }
            let sea_slice: &[i32] = if any_sea { &sea_floor } else { &[] };
            sol = river_water::solve_with_sea_and_lips(
                side,
                side,
                &t,
                &bed,
                sea_slice,
                &waterfall_lip,
            );
            // F2 containment: a brink raises the water its neighbourhood holds (the brink itself,
            // the curtain one column out, the apron behind it). Every wet column within ramp
            // reach of a brink must be held by the natural top of each dry neighbour, or the
            // brink is reverted to the plain sill fall and the window solved again. Brinks are
            // only ever removed, so this ends.
            while !brinks.is_empty() {
                let r = river_water::RAMP_REACH as i32 + 1;
                let mut keep = Vec::with_capacity(brinks.len());
                let mut reverted = false;
                for b in brinks.drain(..) {
                    let (bx, bz) = ((b.v % side) as i32, (b.v / side) as i32);
                    let mut held = true;
                    'box_scan: for gz in (bz - r).max(1)..=(bz + r).min(side as i32 - 2) {
                        for gx in (bx - r).max(1)..=(bx + r).min(side as i32 - 2) {
                            let i = gz as usize * side + gx as usize;
                            if sol.top[i].is_none() {
                                continue;
                            }
                            let h = water_hold(
                                sol.body_top[i],
                                sol.cells[i].iter().map(|c| (c.y, c.level())),
                            );
                            for ni in [i + 1, i - 1, i + side, i - side] {
                                if sol.top[ni].is_some() {
                                    continue;
                                }
                                let (x, z) = world_of(ni % side, ni / side);
                                if !water_held(h, natural(x, z)) {
                                    held = false;
                                    break 'box_scan;
                                }
                            }
                        }
                    }
                    if held {
                        keep.push(b);
                    } else {
                        t[b.v] = b.t_v;
                        bed[b.v] = b.bed_v;
                        reverted = true;
                    }
                }
                brinks = keep;
                if !reverted {
                    break;
                }
                waterfall_lip.clone_from(&model_lip);
                mark_step_lips(side, &t, &bed, &mut waterfall_lip);
                sol = river_water::solve_with_sea_and_lips(
                    side,
                    side,
                    &t,
                    &bed,
                    sea_slice,
                    &waterfall_lip,
                );
            }
        }
        // F2 plunge notches of the centre chunk's brinks: `(chunk index, y_lo, y_hi)`.
        let plunge_notches: Vec<(u8, i32, i32)> = brinks
            .iter()
            .filter_map(|b| {
                let (gx, gz) = (b.v % side, b.v / side);
                let (lx, lz) = (gx.checked_sub(pad_cols)?, gz.checked_sub(pad_cols)?);
                if lx >= 16 || lz >= 16 {
                    return None;
                }
                let (lo, hi) = river_water::plunge_notch(side, &sol, &bed, b)?;
                Some(((lz * 16 + lx) as u8, lo, hi))
            })
            .collect();

        // Height dry ground beside wet column `i` must reach to hold its water: the same band
        // the writer seals (`river_carve::water_hold`).
        let hold = |i: usize| -> Option<i32> {
            sol.top[i]?;
            Some(water_hold(
                sol.body_top[i],
                sol.cells[i].iter().map(|c| (c.y, c.level())),
            ))
        };
        let neighbours = |i: usize| [i + 1, i - 1, i + side, i - side];
        // Highest water a dry column's wet 4-neighbours hold.
        let lo_at = |i: usize| neighbours(i).into_iter().filter_map(hold).max();
        // Highest water held next to a dry column's dry 4-neighbours (keeps `k = 2` from being
        // carved sharply below a water-holding `k = 1` bank).
        let nb_lo_at = |i: usize| {
            neighbours(i)
                .into_iter()
                .filter(|&ni| sol.top[ni].is_none())
                .filter_map(lo_at)
                .max()
        };

        // Containment tripwire (never a fixer): every center wet column must be held by the
        // exact surface the writer leaves on each dry neighbour, with this window's natural
        // surface standing in for the generated one.
        if any_wet {
            let mut failures = 0u64;
            for lz in 0..16usize {
                for lx in 0..16usize {
                    let gi = (pad_cols + lz) * side + pad_cols + lx;
                    let Some(h) = hold(gi) else { continue };
                    for ni in neighbours(gi) {
                        if sol.top[ni].is_some() {
                            continue;
                        }
                        let (nx, nz) = (ni % side, ni / side);
                        let (wx, wz) = world_of(nx, nz);
                        let n_top = natural_info(wx, wz).0;
                        let planned =
                            dry_bank_carve(&at(nx, nz), n_top, lo_at(ni), nb_lo_at(ni));
                        if !water_held(h, written_dry_top(planned, false, n_top)) {
                            failures += 1;
                        }
                    }
                }
            }
            if failures > 0 {
                tripwire::PLAN_CONTAINMENT.fetch_add(failures, Ordering::Relaxed);
            }
        }

        let mut shaping = Shaping::new(self);
        let has_delta_near = shaping.has_delta_mouth_near(cx * 16 + 8, cz * 16 + 8, 24.0);
        let mut cols = Vec::with_capacity(256);
        let mut waterfall_lip_mask = [0u128; 2];
        for lz in 0..16usize {
            for lx in 0..16usize {
                let (gx, gz) = (pad_cols + lx, pad_cols + lz);
                let gi = gz * side + gx;
                if waterfall_lip[gi] {
                    let cidx = lz * 16 + lx;
                    waterfall_lip_mask[cidx >> 7] |= 1u128 << (cidx & 127);
                }
                let b = at(gx, gz);
                let (x, z) = world_of(gx, gz);
                if let Some(eff_top) = sol.top[gi] {
                    let (n_top, _) = natural_info(x, z);
                    let eff_wt = sol.body_top[gi];
                    let eff_bed = bed[gi].min(eff_wt - 1);
                    let eff_film = sol.cells[gi].clone();
                    let mark = if coast_mark_here(b.ec, x, z) {
                        Some(if b.delta_k >= 0.25 {
                            Mark::Sand
                        } else {
                            coast_mark_kind(b.delta_k, x, z)
                        })
                    } else {
                        None
                    };
                    cols.push(Some(PlanColumn {
                        bed: eff_bed,
                        water_top: Some(eff_wt),
                        top: Some(eff_top),
                        film: eff_film,
                        touched: true,
                        cut: b.cut,
                        natural: Some(n_top),
                        lo: None,
                        mark,
                        raised: false,
                    }));
                    continue;
                }
                let lo = lo_at(gi);
                if lo.is_none() && b.bank_cut <= 0.05 && b.ec <= 0.0 && !has_delta_near {
                    cols.push(None);
                    continue;
                }
                let (n_top, is_fallback) = natural_info(x, z);
                // Submerged coastal delta lobes (`n_top < SEA_TOP`) may deposit below sea level;
                // above `SEA_LEVEL`, terrain is strictly carve-only (`Z_final <= Z_0`, never raised).
                if n_top < SEA_TOP {
                    let eligible = !is_fallback
                        && n_top >= mouth::DELTA_MIN_N
                        && [(1, 0), (-1, 0), (0, 1), (0, -1)].into_iter().all(|(dx, dz)| {
                            natural_info(x + dx, z + dz).0 >= mouth::DELTA_MIN_N - 1
                        });
                    cols.push(if eligible {
                        shaping.delta_lobe_bed_at(x, z, n_top).map(|bed| PlanColumn {
                            bed,
                            water_top: None,
                            top: None,
                            film: Vec::new(),
                            touched: false,
                            cut: b.cut,
                            natural: Some(n_top),
                            lo: None,
                            mark: Some(Mark::Sand),
                            raised: true,
                        })
                    } else {
                        None
                    });
                    continue;
                }
                let mark = if coast_mark_here(b.ec, x, z)
                    && (b.island
                        || (in_beach_band(b.e, b.w_m, x, z)
                            && (SEA_TOP..=SEA_TOP + 3).contains(&n_top)))
                {
                    Some(Mark::Sand)
                } else {
                    None
                };
                let bank_bed = dry_bank_carve(&b, n_top, lo, nb_lo_at(gi));
                if mark.is_some() || lo.is_some() || bank_bed < n_top {
                    cols.push(Some(PlanColumn {
                        bed: bank_bed,
                        water_top: None,
                        top: None,
                        film: Vec::new(),
                        touched: false,
                        cut: b.cut,
                        natural: Some(n_top),
                        lo,
                        mark,
                        raised: false,
                    }));
                } else {
                    cols.push(None);
                }
            }
        }
        let any_column = cols.iter().any(Option::is_some);
        ChunkPlan {
            cols,
            any_column,
            waterfall_lip_mask,
            plunge_notches,
        }
    }
}

/// The written block heightmap and the model's integer levels, as the block-grid fill reads them.
///
/// * `level`: the model's integer level of a wet column (the one conversion), `SEA_TOP` on sea
///   columns (natural top below the sea, or sea-level land in a sea mouth's corridor,
///   [`RiverShaper::is_mouth_sea`]), `None` on dry land.
/// * `ground`: the top solid block the writer leaves when the column holds no water of a body.
///   Model-wet columns are rebuilt to their carved bed (`min(natural, floor(model ground),
///   level - 1)`: the model's carve, at least one block below its own level).
///   Dry columns are only carved by `dry_bank_carve`, which never cuts below the water a wet
///   neighbour holds, so a dry column next to water at `Y` keeps `min(natural, ..) >= Y` exactly
///   when its natural top is `>= Y`: its ground for the fill is the natural top.
#[doc(hidden)]
pub struct ShaperGrid<'a> {
    shaper: &'a RiverShaper,
    tiles: FxHashMap<(i32, i32), Arc<Tile>>,
    cells: FxHashMap<(i32, i32), Arc<NaturalCell>>,
    /// `true`: every other body's water is a wall (the grid of a *base* fill).
    walls: bool,
    /// Base fills of lower bodies this grid has looked at.
    bases: Vec<Arc<BodyFill>>,
}

impl<'a> ShaperGrid<'a> {
    #[must_use]
    pub fn new(shaper: &'a RiverShaper) -> Self {
        Self {
            shaper,
            tiles: FxHashMap::default(),
            cells: FxHashMap::default(),
            walls: false,
            bases: Vec::new(),
        }
    }

    fn base(&mut self, x: i32, z: i32) -> Base {
        let shaper = self.shaper;
        let tile = self
            .tiles
            .entry((x >> 4, z >> 4))
            .or_insert_with(|| shaper.tile(x >> 4, z >> 4));
        tile[((z & 15) * 16 + (x & 15)) as usize]
    }

    fn natural(&mut self, x: i32, z: i32) -> i32 {
        let shaper = self.shaper;
        self.cells
            .entry((x >> 2, z >> 2))
            .or_insert_with(|| shaper.natural_cell_full_cached(x & !3, z & !3))
            .get(x, z)
            .0
    }

    /// p5-fix7 readiness for C1-c: the settled level of the body on (`x`, `z`), `None` on a column
    /// with no body (dry land).
    ///
    /// * A model-wet column above the sea belongs to the body of its model level: the answer is
    ///   the level that body's real block-grid fill settles at (`BodyFill::y`; the model level
    ///   for an oversize or unfillable body, whose model level the plan keeps). The fill comes
    ///   from the shaper's body cache (`body_hints`, the same memo `chunk_bodies` fills) or is computed
    ///   for that one body and memoised. A fill covers its whole body, so the answer is the same
    ///   from every column, chunk and window (deterministic, window-invariant).
    /// * Sea columns (and sea-level land a sea mouth makes sea) answer [`BlockGrid::level`].
    ///
    /// Only the one body is filled (never a whole chunk's bodies through `chunk_bodies`), so a
    /// fill that asks for a lower neighbour's settled level never re-enters itself.
    ///
    /// This method may start a fill, so it is **not** the `BlockGrid::settled_level` cache (whose
    /// contract forbids starting a fill from inside it); that trait method answers only from
    /// `body_hints` hits. This one is the reference the unit test checks the plan against.
    #[cfg(any(test, feature = "testing"))]
    pub fn settled_level(&mut self, x: i32, z: i32) -> Option<i32> {
        let b = self.base(x, z);
        if b.t == NONE || b.t <= SEA_TOP {
            return self.level(x, z);
        }
        let shaper = self.shaper;
        let f = match shaper.hint_at(&shaper.body_hints, x, z, b.t) {
            Some(f) => f,
            None => {
                let mut grid = ShaperGrid::new(shaper);
                // No fill: the plan keeps the model level on this body's columns.
                let Some(f) = block_fill::fill_body(x, z, &mut grid, &FILL_LIMITS) else {
                    return Some(b.t);
                };
                let f = Arc::new(f);
                shaper.hint_body(&shaper.body_hints, &f);
                f
            }
        };
        Some(if f.oversize { b.t } else { f.y })
    }
}

impl BlockGrid for ShaperGrid<'_> {
    fn level(&mut self, x: i32, z: i32) -> Option<i32> {
        let b = self.base(x, z);
        if b.t != NONE {
            return Some(b.t);
        }
        let n = self.natural(x, z);
        let shaper = self.shaper;
        // Sea columns, and sea-level land a sea mouth makes sea for the plan (p5-fix6 E1).
        (n < SEA_TOP
            || (n == SEA_TOP
                && shaper.is_mouth_sea(&MouthLookup::new(shaper, x, z, x, z), x, z, || n)))
            .then_some(SEA_TOP)
    }

    fn ground(&mut self, x: i32, z: i32) -> i32 {
        let b = self.base(x, z);
        let n = self.natural(x, z);
        if b.t != NONE { n.min(b.bed) } else { n }
    }

    /// River, braid and step-pool water (not a lake, cenote or plunge-pool basin): the fill keeps
    /// it wet at whatever level its body settles, and the plan carves its bed to that level - 1.
    fn is_channel(&mut self, x: i32, z: i32) -> bool {
        !self.base(x, z).lake
    }

    /// The model's carved ground on a dry column its valley carve lowers (`bank_cut > 0`, the
    /// same columns `dry_bank_carve` carves), so a fill never perches on a rim the writer would
    /// carve down into a lower valley.
    fn valley_floor(&mut self, x: i32, z: i32) -> i32 {
        let b = self.base(x, z);
        if b.t == NONE && b.bank_cut > 0.05 { b.cut } else { i32::MAX }
    }

    /// C1-c settled-level cache (`BlockGrid::settled_level` contract): answers only from a fill the
    /// shaper already has and never starts one. `body_hints` holds fills run on a non-walls
    /// `ShaperGrid`, so a hit is exactly `fill_body(..).y` on this grid; a walls (base-fill) grid
    /// has no such cache and answers `None`. Sea, sea-level and dry columns answer `None` too (the
    /// fill treats the sea itself). On `None` the fill computes the level itself.
    fn settled_level(&mut self, x: i32, z: i32) -> Option<i32> {
        if self.walls {
            return None;
        }
        let b = self.base(x, z);
        if b.t == NONE || b.t <= SEA_TOP {
            return None;
        }
        let shaper = self.shaper;
        let f = shaper.hint_at(&shaper.body_hints, x, z, b.t)?;
        Some(if f.oversize { b.t } else { f.y })
    }

    /// A lower body's column holds water where that body's base fill (every body below it a
    /// wall) keeps it wet. One level deep only, so a fill never depends on a whole river chain.
    fn holds_water(&mut self, x: i32, z: i32, level: i32) -> bool {
        if self.walls {
            return true;
        }
        let f = match self.bases.iter().find(|f| f.y0 == level && f.is_own(x, z)) {
            Some(f) => Arc::clone(f),
            None => {
                let shaper = self.shaper;
                let f = match shaper.hint_at(&shaper.base_hints, x, z, level) {
                    Some(f) => f,
                    None => {
                        let mut g = ShaperGrid::new(shaper);
                        g.walls = true;
                        let Some(f) = block_fill::fill_body(x, z, &mut g, &FILL_LIMITS) else {
                            return true;
                        };
                        let f = Arc::new(f);
                        shaper.hint_body(&shaper.base_hints, &f);
                        f
                    }
                };
                self.bases.push(Arc::clone(&f));
                f
            }
        };
        f.oversize || f.is_wet(x, z)
    }
}

impl RiverShaper {
    /// Block-grid fills of every body (model-wet columns above the sea sharing one integer level)
    /// with own columns in chunk (`cx`, `cz`), sorted by body key. Each fill covers its whole body,
    /// so every chunk that sees a body gets the same fill.
    fn chunk_bodies(&self, cx: i32, cz: i32) -> Arc<Vec<Arc<BodyFill>>> {
        if let Some(v) = self.chunk_bodies.get((cx, cz)) {
            return v;
        }
        let tile = self.tile(cx, cz);
        let mut found: Vec<Arc<BodyFill>> = Vec::new();
        if tile.has_activity {
            let mut grid = ShaperGrid::new(self);
            for lz in 0..16 {
                for lx in 0..16 {
                    let b = tile[(lz * 16 + lx) as usize];
                    if b.t == NONE || b.t <= SEA_TOP {
                        continue;
                    }
                    let (x, z) = (cx * 16 + lx, cz * 16 + lz);
                    if found.iter().any(|f| f.is_own(x, z)) {
                        continue;
                    }
                    let f = match self.hint_at(&self.body_hints, x, z, b.t) {
                        Some(f) => f,
                        None => {
                            let Some(f) = block_fill::fill_body(x, z, &mut grid, &FILL_LIMITS)
                            else {
                                continue;
                            };
                            let f = Arc::new(f);
                            if f.escaped {
                                tripwire::FILL_ESCAPED.fetch_add(1, Ordering::Relaxed);
                            }
                            if f.oversize {
                                tripwire::FILL_OVERSIZE.fetch_add(1, Ordering::Relaxed);
                            }
                            self.hint_body(&self.body_hints, &f);
                            f
                        }
                    };
                    found.push(f);
                }
            }
            found.sort_by_key(|f| (f.key, f.y0));
            found.dedup_by(|a, b| a.key == b.key && a.y0 == b.y0);
        }
        self.chunk_bodies.insert((cx, cz), Arc::new(found))
    }

    /// A fill found earlier (memo `hints`) whose own columns include (`x`, `z`) at level `level`.
    fn hint_at(&self, hints: &BodyHints, x: i32, z: i32, level: i32) -> Option<Arc<BodyFill>> {
        hints
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&(x >> 4, z >> 4))?
            .iter()
            .find(|f| f.y0 == level && f.is_own(x, z))
            .cloned()
    }

    fn hint_body(&self, hints: &BodyHints, f: &Arc<BodyFill>) {
        let (x0, z0, x1, z1) = f.bounds();
        let mut hints = hints
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if hints.len() > BODY_HINT_CAP {
            hints.clear();
        }
        for hz in z0 >> 4..=z1 >> 4 {
            for hx in x0 >> 4..=x1 >> 4 {
                let v = hints.entry((hx, hz)).or_default();
                if !v.iter().any(|g| g.key == f.key && g.y0 == f.y0) {
                    v.push(Arc::clone(f));
                }
            }
        }
    }
}

/// [`RiverCarver`] over the world's [`RiverShaper`].
pub struct HydroCarver {
    shaper: Arc<RiverShaper>,
}

impl HydroCarver {
    #[must_use]
    pub const fn new(shaper: Arc<RiverShaper>) -> Self {
        Self { shaper }
    }

    #[must_use]
    pub const fn shaper(&self) -> &Arc<RiverShaper> {
        &self.shaper
    }

    /// Whether the plan of a dry column has to rebuild it (an `exact` column) rather than leave
    /// the noise terrain as it is.
    #[must_use]
    pub fn needs_exact(col: &PlanColumn, height: i32) -> bool {
        let nothing_to_do = col.water_top.is_none()
            && col.film.is_empty()
            && col.lo.is_none()
            && !col.raised
            && col.natural == Some(col.bed)
            && height <= col.bed;
        !nothing_to_do
    }

    /// The carve of one planned column over a generated surface of `height`.
    #[must_use]
    pub fn column_carve(col: &PlanColumn, height: i32) -> ColumnCarve {
        if !Self::needs_exact(col, height) {
            return ColumnCarve {
                natural_height: col.natural,
                ..ColumnCarve::default()
            };
        }
        let bed = written_dry_top(col.bed, col.water_top.is_some() || col.raised, height);
        let exact_water_top = col
            .water_top
            .map(|wt| col.film.first().map_or(wt, |c| c.y - 1));
        ColumnCarve {
            carve_depth: (height - bed).max(0),
            water_level: col.water_top,
            bank_hint: None,
            exact: Some(ExactColumn {
                bed,
                water_top: exact_water_top,
                film: col.film.iter().map(|c| (c.y, c.level())).collect(),
                raised: col.raised,
            }),
            natural_height: col.natural,
        }
    }
}

impl RiverCarver for HydroCarver {
    fn has_any_carve(&self, _seed: u64, chunk_x: i32, chunk_z: i32) -> bool {
        if self.shaper.plan(chunk_x, chunk_z).has_any()
            || self
                .shaper
                .hydro()
                .hydro_v21()
                .has_any_feature_in_chunk(chunk_x, chunk_z)
        {
            return true;
        }
        let v21 = self.shaper.hydro().hydro_v21();
        let edges: [(i32, i32, bool, usize); 4] = [
            (chunk_x + 1, chunk_z, true, 0),
            (chunk_x - 1, chunk_z, true, 15),
            (chunk_x, chunk_z + 1, false, 0),
            (chunk_x, chunk_z - 1, false, 15),
        ];
        for (nx, nz, fixed_x, fixed_idx) in edges {
            if !v21.has_any_feature_in_chunk(nx, nz) {
                continue;
            }
            let nb = self.shaper.plan(nx, nz);
            if !nb.has_any() {
                continue;
            }
            for t in 0..16 {
                let (lx, lz) = if fixed_x { (fixed_idx, t) } else { (t, fixed_idx) };
                if nb.get(lx, lz).is_some_and(|c| c.water_top.is_some()) {
                    return true;
                }
            }
        }
        false
    }

    fn border_wall_ranges(
        &self,
        _seed: u64,
        chunk_x: i32,
        chunk_z: i32,
    ) -> [[Option<(i32, i32)>; 16]; 4] {
        let mut out = [[None; 16]; 4];
        let v21 = self.shaper.hydro().hydro_v21();
        let edges: [(i32, i32, bool, usize); 4] = [
            (chunk_x + 1, chunk_z, true, 0),
            (chunk_x - 1, chunk_z, true, 15),
            (chunk_x, chunk_z + 1, false, 0),
            (chunk_x, chunk_z - 1, false, 15),
        ];
        for (ei, (nx, nz, fixed_x, fixed_idx)) in edges.into_iter().enumerate() {
            if !v21.has_any_feature_in_chunk(nx, nz) {
                continue;
            }
            let nb = self.shaper.plan(nx, nz);
            if !nb.has_any() {
                continue;
            }
            for t in 0..16 {
                let (lx, lz) = if fixed_x { (fixed_idx, t) } else { (t, fixed_idx) };
                if let Some(col) = nb.get(lx, lz)
                    && let Some(wt) = col.water_top
                {
                    out[ei][t] = Some(crate::river_carve::water_wall_range(
                        col.bed,
                        wt,
                        col.film.iter().map(|c| (c.y, c.level())),
                    ));
                }
            }
        }
        out
    }

    fn natural_height(&self, _seed: u64, wx: i32, wz: i32) -> Option<i32> {
        Some(self.shaper.natural_top(wx, wz))
    }

    fn carve_chunk(
        &self,
        _seed: u64,
        chunk_x: i32,
        chunk_z: i32,
        heights: &[[i32; 16]; 16],
    ) -> [[ColumnCarve; 16]; 16] {
        let plan = self.shaper.plan(chunk_x, chunk_z);
        let mut out: [[ColumnCarve; 16]; 16] =
            std::array::from_fn(|_| std::array::from_fn(|_| ColumnCarve::default()));
        for (lx, row) in out.iter_mut().enumerate() {
            for (lz, carve) in row.iter_mut().enumerate() {
                let Some(col) = plan.get(lx, lz) else {
                    continue;
                };
                #[cfg(any(test, feature = "tripwires"))]
                if let Some(natural) = col.natural {
                    self.shaper.natural_checked.fetch_add(1, Ordering::Relaxed);
                    if natural != heights[lx][lz] {
                        self.shaper.natural_mismatch.fetch_add(1, Ordering::Relaxed);
                    }
                }
                *carve = Self::column_carve(col, heights[lx][lz]);
            }
        }
        out
    }
}

#[cfg(test)]
mod valley_bank_tests {
    use super::*;

    /// p5-fix6 E1: a sea mouth's corridor starts at the chain end, runs seaward to the block sea,
    /// and has the river's own footprint width on each side.
    #[test]
    fn sea_mouth_corridor_is_ahead_of_the_mouth_at_the_river_width() {
        let m = SeaMouth {
            x: 0.0,
            z: 0.0,
            dx: 0.0,
            dz: 1.0,
            left: 2.0,
            right: 3.0,
            reach: 5.0,
        };
        // Ahead, inside the width (left is (-dz, dx) = -x here).
        assert!(m.covers(0.0, 0.0));
        assert!(m.covers(0.5, 4.5));
        assert!(m.covers(-2.0, 1.0));
        assert!(m.covers(3.0, 1.0));
        // Beside the river (behind the chain end) or past the sea edge: not the mouth.
        assert!(!m.covers(0.5, -0.5));
        assert!(!m.covers(0.5, 5.5));
        // Wider than the river's footprint on either side.
        assert!(!m.covers(-2.5, 1.0));
        assert!(!m.covers(3.5, 1.0));
    }

    #[test]
    fn dry_bank_carve_needs_exact_and_never_raises() {
        let col = PlanColumn {
            bed: 112,
            water_top: None,
            top: None,
            film: Vec::new(),
            touched: false,
            cut: 112,
            natural: Some(115),
            lo: Some(111),
            mark: None,
            raised: false,
        };
        assert!(HydroCarver::needs_exact(&col, 115));
        let carve = HydroCarver::column_carve(&col, 115);
        let exact = carve.exact.expect("dry carved bank must emit exact column");
        assert_eq!(exact.bed, 112);
        assert_eq!(exact.water_top, None);
        assert_eq!(carve.carve_depth, 3);

        // If actual noise height is already lower than planned bed, never raise dry ground.
        let low = HydroCarver::column_carve(&col, 110);
        assert_eq!(low.exact.expect("lo set").bed, 110);
    }
}
