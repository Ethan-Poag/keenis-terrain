//! Aetherial floating islands over open ocean: placement, open-ocean validation, shapes,
//! altitude distribution, column queries, closed top ponds and block writing ([`write`]).
//!
//! Placement uses a lattice of [`CELL`]-block candidate cells aligned to multiples of [`CELL`].
//! Each cell holds one candidate cluster (a primary island plus 1-4 satellites) with probability
//! `min(1, P_BASE * m)`, where `m` in `[PATCH_MIN, PATCH_MAX]` (mean 1) is a smooth large-scale
//! patch noise (two `fbm2` octaves at 2048 and 1024 blocks, shaped by an algebraic `sqrt`
//! sigmoid) taken at the cell centre, so the ocean transitions gradually between denser sky
//! archipelagos and sparser stretches of open sky. The candidate centre is jittered by at most
//! [`JITTER`] inside its cell and every island outline stays within [`CLUSTER_MAX_R`] of it,
//! so a candidate only ever reaches the cells next to its own.
//!
//! Neighbouring candidates can overlap. Every candidate has a priority hash; an accepted
//! candidate is *kept* unless an accepted candidate of higher priority within
//! [`CONFLICT_CELLS`] cells, whose island columns come closer than [`GAP`] blocks to its own, is
//! itself kept. The conflict test is exact on columns (cheap ellipse bounds settle most pairs),
//! so clusters may nest into each other's bays: that packing lets dense patches stay cohesive
//! (about 1.5x the overall density of 8fa07d5c, where whole `1.3 R` circles had to stay apart).
//! Islands are never stacked: columns stay single-valued, whatever the levels. "Kept" only ever depends on strictly higher priorities, so the rule has no cycles and is
//! the same whichever candidate is asked first. Kept clusters never overlap; queries look at
//! every candidate cell within reach of the chunk or column and take kept clusters in priority
//! order, so every column is single-valued.
//!
//! Islands fade out towards land in a wide gradient instead of stopping at a hard line. A
//! cluster's clearance `D` is the distance from its centre to the nearest point of the 32-block
//! lattice that is *actual land*: field ground above `Y 60` (the field height already holds the
//! beaches, sea stacks, rocky islets and barrier islands of the coastal geometry). The shallow
//! continental shelf counts as open ocean wherever it is under water, so the fade is measured
//! from the real shoreline. The hydro layer can add land of its own at river mouths (levees,
//! deltas, river water above the sea); it is checked (on the shallow shelf, in chunks with hydro
//! features) on every lattice point around a cluster before the cluster is accepted. From `D_FULL = 1000` on, the
//! cluster is laid out as-is (deep-ocean density is untouched). Between `D_ZERO = 52` and
//! `D_FULL`, `t = clamp((D - D_ZERO) / (D_FULL - D_ZERO), 0, 1)` thins clusters out linearly (a
//! second roll keeps `0.12 + 0.88 t` of them) and mildly shrinks the ones it keeps (radii down to
//! `0.60x`, satellite count down to `0.65x`, and fringe primaries up to 120 lower, never below
//! the lowest level) so expected island count per unit ocean area drops evenly towards the shore
//! while near-shore islands stay full-featured. They shrink further until outline plus the
//! 32-block buffer fits inside `D`. `t` depends only on the candidate's own centre, so chunk
//! borders stay seamless.
//!
//! Every accepted cluster has no land lattice point within `extent + 32`. A column is always
//! within ~23 blocks of a lattice point, but a narrow sea stack can stand between lattice
//! points, so clusters with a lattice point in the coastal-geometry band (`coast >= 0.25`) or on
//! the shallow shelf nearby are also checked (field and hydro) on a 4-block grid under their islands
//! (every column within 3 blocks of a checked point): no island column is over land, a beach, a
//! stack, an islet, a bar or a levee. In the deep ocean this check never triggers.
//!
//! The clearance scan looks up to ~1032 blocks out, so the lattice verdicts are memoised per
//! tile of `8 x 8` lattice points as 64-bit masks. The scan checks the points within 96 blocks
//! one by one (a candidate on land stops at the first sample), then visits tiles nearest first
//! and stops once no tile can hold a nearer land point. The result is exactly the nearest land
//! lattice point, whatever was cached before.
//!
//! Primary levels follow a right-skewed triangular distribution on `175..1540` with its mode at
//! 500: most islands float around Y 500 with a sparse tail up to Y 1600 ([`MAX_TOP`]).
//!
//! Shapes come in hashed families ([`Archetype`]): warped blobs, curved ridges with spine tops,
//! bitten crescents, two- and three-lobed islands with their own peaks and roots, stepped
//! mesas, tilted wedges and pronged clefts. Each family turns its own dials up and any island
//! may pick up a weaker tilt, caldera, terraces, spine, bend, root or off-centre keel on top.
//! Every outline is clipped to its `1.3 R` bounding ellipse, so spacing and conflict bounds
//! hold for every family.
//!
//! Shapes are eroded inward only: ridged gullies and blocky breaks bite into the rim (no column
//! ever lies outside the plain outline, so spacing and conflicts are unchanged), the outer band
//! steps down onto a lower shelf with a thin overhanging lip, and the underside is sculpted into
//! radial fluted ribs, noise-broken strata ledges, spire keels with broken tips, nubs behind the
//! lip and (on large primaries) undercut niches, bounded below the plain bowl. Columns stay a
//! single solid run `bottom..=top`.
//!
//! Everything is a pure function of the terrain seed and world coordinates: the cluster layout
//! comes from integer hashes, shapes from lattice value noise on world coordinates, and the only
//! transcendental used is `sqrt` (correctly rounded, so bit-exact on every platform). The
//! per-cell and lattice caches only memoise results; chunk order never changes them.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_lossless,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::float_cmp,
    // `hypot` is a libm call that is not guaranteed bit-exact across platforms; `sqrt` is.
    clippy::imprecise_flops
)]

mod cache;
#[cfg(test)]
mod tests;
pub(crate) mod write;

use std::cell::RefCell;
use std::rc::Rc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

use keenis_terrain::KeenisHydro;
use keenis_terrain::blocks::Biome;
use keenis_terrain::field::KeenisField;
use keenis_terrain::hash::{fbm2, hash3, unit, value2};
use rustc_hash::FxHashMap;

use crate::{SEA_TOP, smoothstep};

/// Candidate cell size in blocks; cells are aligned to multiples of it.
pub const CELL: i32 = 128;
/// Candidate cell size in chunks.
pub const CELL_CHUNKS: i32 = CELL / 16;
/// Presence probability of a candidate at patch multiplier `m = 1`.
pub const P_BASE: f64 = 0.17;
/// Range of the patch multiplier `m` (symmetric around 1, so its mean is 1).
pub const PATCH_MIN: f64 = 0.10;
pub const PATCH_MAX: f64 = 1.90;
/// `fbm2` base octave of the patch noise: features about `2^11 = 2048` blocks across.
const PATCH_OCTAVE: i32 = -11;
const PATCH_OCTAVES: u32 = 2;
/// Gain on the patch noise (standard deviation about 0.33) inside the smooth algebraic sigmoid
/// `x / sqrt(1 + x^2)`: produces gradual density variation between denser archipelagos and
/// sparser stretches of open sky without sharp cutoffs.
const PATCH_GAIN: f64 = 1.8;
/// Largest offset of a cluster centre from its cell centre, per axis (stays inside the cell).
pub const JITTER: f64 = 48.0;
/// Largest distance of any island outline (including satellites) from the cluster centre.
pub const CLUSTER_MAX_R: f64 = 170.0;
/// Smallest gap between the outlines of two islands (satellites, or islands of two clusters).
pub const GAP: f64 = 6.0;
/// How far a candidate's outlines (and the `style_near` rim around them) reach from its cell
/// centre, per axis.
const CELL_REACH: f64 = JITTER + NEAR_RHO * CLUSTER_MAX_R;
/// Candidates more than this many cells apart (per axis) never conflict: their centres are at
/// least `(CONFLICT_CELLS + 1) * CELL - 2 * JITTER > 2 * CLUSTER_MAX_R + GAP` apart.
pub const CONFLICT_CELLS: i32 = 3;
/// Open-ocean buffer (blocks) checked around the cluster extent. With the 32-block lattice, a
/// column under an island is never more than ~23 blocks from a checked lattice point.
pub const BUFFER: f64 = 32.0;
/// Spacing of the world-aligned lattice the open-ocean check samples.
pub const LATTICE: i32 = 32;
/// Lattice points per side of an open-ocean cache tile (`TILE_POINTS^2 = 64` bits per tile).
const TILE_POINTS: i32 = 8;
/// Highest rendered island top.
pub const MAX_TOP: i32 = 1600;
/// Lowest island bottom: 40 blocks of air above the sea water.
pub const MIN_BOTTOM: i32 = SEA_TOP + 40;

/// Field `coast` factor from which a lattice point marks the coastal-geometry band. Checked
/// against `src/field.rs`: offshore, `coast = 1 - smoothstep(-c, 0.08, 0.14)`, and sea stacks,
/// rocky islets, bars and barrier islands only exist for `c > -0.108` (`coast > 0.55`).
/// `coast >= 0.25` means `c >= -0.1204`, so the band is flagged with a wide margin. Clusters with
/// a flagged lattice point around them get the fine footprint check ([`FINE`]), since a narrow
/// stack can sit between lattice points.
pub const FINE_COAST: f32 = 0.25;
/// Spacing of the world-aligned grid the fine footprint check samples, and how far past an
/// island's reach it looks. Every island column is within `FINE / sqrt(2) < 3` blocks of a
/// checked grid point; the narrowest sea stack is over 15 blocks across at `Y 60`.
pub const FINE: i32 = 4;
const FINE_MARGIN: f64 = 4.0;
/// The fine footprint check also looks out to `reach + SHORE_MARGIN` on a `2 * FINE` grid, so
/// island outlines keep more than `SHORE_MARGIN - FINE * sqrt(2) > 24` blocks from any land
/// the lattice misses (a beach or stack between lattice points).
pub const SHORE_MARGIN: f64 = 30.0;
/// Highest ground (field or hydro surface) of open ocean: 2 below the sea surface
/// (`SEA_TOP = 62`). Anything higher counts as land for the clearance and every check.
pub const MAX_LATTICE_HEIGHT: f32 = 60.0;
/// Deepest water (below the sea surface) the hydro layer can raise to land, with a wide
/// margin: see [`Islands::hydro_possible`].
pub const HYDRO_REACH: f32 = 24.0;

/// Clearance (distance to actual land) at which the coastal taper is complete: clusters with at
/// least this clearance are laid out untapered (full density), so the fade spans the ~1 km
/// coastal zone, shallow shelf included.
pub const D_FULL: f64 = 1000.0;
/// Clearance below which the taper factor is 0: the buffer plus about the smallest islet
/// extent (a 12-block primary reaches 15.6) and a little room.
pub const D_ZERO: f64 = BUFFER + 20.0;
/// How far past [`D_FULL`] the clearance scan looks: one lattice step, so the reported
/// clearance is exact up to `D_FULL + LATTICE` wherever the centre sits between lattice points.
const TAPER_SEARCH: f64 = LATTICE as f64;
/// Radius of the point-by-point start of the clearance scan.
const NEAR_SCAN: f64 = 3.0 * LATTICE as f64;
/// Share of clusters kept at the very fringe (`t = 0`); full density at `t = 1`.
const KEEP_FRINGE: f64 = 0.12;
/// Island size factor at the fringe (`t = 0`); 1 at `t = 1`.
const SCALE_FRINGE: f64 = 0.60;
/// Satellite count factor at the fringe (`t = 0`); 1 at `t = 1`.
const SATS_FRINGE: f64 = 0.65;
/// Smallest tapered primary and satellite radii.
const MIN_PRIMARY_R: f64 = 12.0;
const MIN_SAT_R: f64 = 4.0;
/// How far fringe primaries (`t = 0`) are lowered; levels stay at least [`LEVEL_MIN`].
const FRINGE_DROP: f64 = 120.0;
/// Right-skewed triangular distribution of primary levels: low end, mode and high end.
const LEVEL_MIN: f64 = 175.0;
const LEVEL_MODE: f64 = 500.0;
const LEVEL_MAX: f64 = 1540.0;

/// Bound on `|d| / R` for any point inside an outline: the noisy radius is at most `1.3 R`
/// and the aspect squeeze only shrinks the outline.
const OUTLINE_K: f64 = 1.3;
/// `rho` limit of [`Islands::style_near`].
const NEAR_RHO: f64 = 1.15;

const SALT_SEED: u64 = 0x4149_5354_4845_5249; // "AISTHERI"
const SALT_PRESENT: u64 = 0x10;
const SALT_JITTER_X: u64 = 0x11;
const SALT_JITTER_Z: u64 = 0x12;
const SALT_SAT_COUNT: u64 = 0x13;
/// Satellite placement tries use `SALT_PLACE + (try << 24)`.
const SALT_PLACE: u64 = 0x14;
/// Second, independent keep roll of a tapered (coastal) cluster.
const SALT_KEEP: u64 = 0x15;
/// Overlap-resolution priority of a candidate.
const SALT_PRIORITY: u64 = 0x16;
/// Patch noise (passed straight to `fbm2` with the islands seed).
const SALT_PATCH_NOISE: u64 = 0x400;
/// Per-island parameter salts; the island index goes into the hash's `y`.
const SALT_ISLAND: u64 = 0x100;
/// Noise salts of an island: `salt + NOISE_*`, with `salt` hashed per island.
const NOISE_OUTLINE: u64 = 0;
const NOISE_OUTLINE_FINE: u64 = 1;
const NOISE_ROLL: u64 = 0x10;
const NOISE_KEEL: u64 = 0x20;
/// Underside roughness octaves: `NOISE_ROUGH + k`.
const NOISE_ROUGH: u64 = 0x30;

/// Underside roughness: extra depth up to `ROUGH_K * depth`, at most `ROUGH_MAX` blocks.
const ROUGH_K: f64 = 0.25;
const ROUGH_MAX: f64 = 12.0;
/// Roughness octaves: `(wavelength, weight)`.
const ROUGH_OCTAVES: [(f64, f64); 3] = [(24.0, 0.25), (11.0, 0.35), (5.0, 0.4)];
/// Roughness shaping: the octave sum `n` becomes `clamp(ROUGH_BIAS + ROUGH_GAIN * n, 0, 1)`, so
/// part of the underside stays smooth and the rest hangs in bumps of up to full depth.
const ROUGH_BIAS: f64 = 0.4;
const ROUGH_GAIN: f64 = 3.0;
/// Roughness fades in from the rim (`s = 0`) to full strength at this `s = 1 - rho`.
const ROUGH_FADE: f64 = 0.35;

/// Rim domain warp noise: `NOISE_WARP + 0..2`.
const NOISE_WARP: u64 = 0x80;
/// Shape dial salts (passed to `Islands::h` with the island index): `SALT_SHAPE + k`.
const SALT_SHAPE: u64 = SALT_ISLAND + 0x20;
/// Smallest primary radius with every archetype (lobes, bites and clefts read as noise below).
const LARGE_R: f64 = 26.0;
/// Blend widths (normalised units) of the lobe union and of the bite and cleft cuts.
const LOBE_BLEND: f64 = 0.3;
const CUT_BLEND: f64 = 0.08;
/// Steepest top tilt (blocks per block): a 17-block pond footprint rises at most 3.
const TILT_MAX: f64 = 0.18;

/// Erosion noise salts: `NOISE_* + k`.
const NOISE_GULLY: u64 = 0x40;
const NOISE_SHELF: u64 = 0x48;
const NOISE_STRATA: u64 = 0x50;
const NOISE_RIB: u64 = 0x58;
const NOISE_SPIRE: u64 = 0x60;
const NOISE_NUB: u64 = 0x68;
const NOISE_NICHE: u64 = 0x70;

/// Rim gullies (inward cuts only, in blocks, at full strength from [`GULLY_FULL_R`]): a wide
/// ridged network (wavelength `GULLY_WIDE_WL`, ridge half-width `GULLY_WIDE_W` in noise units),
/// a narrow one, and blocky angular breaks on a `BREAK_CELL` lattice.
const GULLY_WIDE: f64 = 7.0;
const GULLY_WIDE_WL: f64 = 13.0;
const GULLY_WIDE_W: f64 = 0.16;
const GULLY_NARROW: f64 = 3.0;
const GULLY_NARROW_WL: f64 = 5.0;
const GULLY_NARROW_W: f64 = 0.25;
const BREAK: f64 = 2.5;
const BREAK_CELL: f64 = 6.0;
const GULLY_FULL_R: f64 = 30.0;
/// Deepest gully cut in `s = 1 - rho`: gullies never reach the pond ring or the crown.
const GULLY_MAX_S: f64 = 0.25;
/// Rim shelf: within `SHELF_W..SHELF_W + SHELF_W_VAR` blocks of the eroded edge the top drops
/// by 1 or 2 blocks (a stepped outer shelf).
const SHELF_W: f64 = 1.5;
const SHELF_W_VAR: f64 = 2.5;
/// Overhanging lip: within `LIP_W..LIP_W + LIP_W_VAR` blocks of the eroded edge the bottom is
/// cut back up to `top - LIP_THICK`, so the lip stands out over the deeper rock behind it.
const LIP_W: f64 = 1.5;
const LIP_W_VAR: f64 = 2.0;
const LIP_THICK: f64 = 3.0;
/// Strata ledges: the underside is quantised into steps of `STRATA_MIN..=STRATA_MIN + 2` blocks
/// whose phase wanders with `STRATA_WL`-block noise.
const STRATA_MIN: f64 = 2.0;
const STRATA_WL: f64 = 17.0;
/// Fluted ribs running radially from the keel: depth `min(RIB_K * depth, RIB_MAX)`, about
/// `RIB_SPACING` blocks apart at the rim, ridge half-width `RIB_W` in noise units.
const RIB_K: f64 = 0.14;
const RIB_MAX: f64 = 6.0;
const RIB_SPACING: f64 = 5.0;
const RIB_W: f64 = 0.3;
/// Spire keels: ridged stalactite tips under the keel, `min(SPIRE_K * depth, SPIRE_MAX)` deep.
const SPIRE_K: f64 = 0.22;
const SPIRE_MAX: f64 = 10.0;
/// Broken rock nubs hanging up to `NUB_DEPTH` below the rim underside, `NUB_BAND` blocks wide
/// behind the lip.
const NUB_DEPTH: f64 = 3.0;
const NUB_BAND: f64 = 7.0;
/// Underside detail never hangs more than `SCULPT_K` times the full roughness amplitude plus
/// `SCULPT_PAD` below the smooth bowl and keel.
const SCULPT_K: f64 = 1.5;
const SCULPT_PAD: f64 = 2.0;
/// Undercut niches in the underside flank of primaries of radius at least `NICHE_R`: up to
/// `NICHE_DEPTH` blocks deep, never closer than `NICHE_KEEP` blocks below the top.
const NICHE_R: f64 = 26.0;
const NICHE_DEPTH: f64 = 5.0;
const NICHE_KEEP: f64 = 9.0;
/// How far decorations (vine curtains) reach outside an outline: the cluster box grows by it.
pub const DECOR_REACH: f64 = 1.0;

/// Style of an island's top: decides its biome and (later) its vegetation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum IslandStyle {
    Plains,
    Meadow,
    Forest,
    Jungle,
    Savanna,
    Cherry,
}

impl IslandStyle {
    /// The biome the island's columns report.
    #[must_use]
    pub const fn biome(self) -> Biome {
        match self {
            Self::Plains => Biome::Plains,
            Self::Meadow => Biome::Meadow,
            Self::Forest => Biome::Forest,
            Self::Jungle => Biome::Jungle,
            Self::Savanna => Biome::Savanna,
            Self::Cherry => Biome::CherryGrove,
        }
    }

    /// Plains 22%, Meadow 18%, Forest 25%, Jungle 12%, Savanna 12%, Cherry 11%.
    fn pick(u: f64) -> Self {
        if u < 0.22 {
            Self::Plains
        } else if u < 0.40 {
            Self::Meadow
        } else if u < 0.65 {
            Self::Forest
        } else if u < 0.77 {
            Self::Jungle
        } else if u < 0.89 {
            Self::Savanna
        } else {
            Self::Cherry
        }
    }
}

/// Macro shape family of an island: it turns its own [`Dials`] up strongly, and each other
/// relief dial has a 30% chance of a 0.3-0.6 strength on top, so families blend organically.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Archetype {
    /// Today's rounded dome, with a warped rim.
    Blob,
    /// Elongated, sometimes curved ridge with a spine top and fangs along its axis.
    Ridge,
    /// Bent arc with a bite out of its inner side.
    Crescent,
    /// Two or three asymmetric lobes with their own peaks and roots.
    Lobed,
    /// Flat-topped stepped plateau over a shelf or a deep spire keel.
    Mesa,
    /// Tilted slab over a slanted wedge keel.
    Tilted,
    /// Pronged island with a cleft running in from one end.
    Split,
}

impl Archetype {
    /// Large primaries: Blob 22%, Ridge 15%, Crescent 13%, Lobed 15%, Mesa 12%, Tilted 13%,
    /// Split 10%. Small primaries and satellites: Blob 35%, Ridge 25%, Tilted 20%, Mesa 20%.
    fn pick(u: f64, large: bool) -> Self {
        use Archetype::{Blob, Crescent, Lobed, Mesa, Ridge, Split, Tilted};
        let table: &[(f64, Self)] = if large {
            &[
                (0.22, Blob),
                (0.37, Ridge),
                (0.50, Crescent),
                (0.65, Lobed),
                (0.77, Mesa),
                (0.90, Tilted),
                (1.0, Split),
            ]
        } else {
            &[(0.35, Blob), (0.60, Ridge), (0.80, Tilted), (1.0, Mesa)]
        };
        table.iter().find(|(p, _)| u < *p).map_or(Blob, |&(_, a)| a)
    }
}

/// Per-island shape dials. Planform terms work in normalised local coordinates
/// `a = along / R`, `c = across / (R * aspect)`, where the plain ellipse is `a² + c² < 1`.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Dials {
    arch: Archetype,
    /// Rim domain warp amplitude, and the share of the noisy radius kept.
    warp: f64,
    noise: f64,
    /// Bend of the axis: `c -= bend * (a² - 1/3)`.
    bend: f64,
    /// Lobes `(a, c, radius, peak)` (radius 0: unused) around a core of radius `core`; `peak`
    /// is the extra height (blocks) of the lobe's own crown.
    lobes: [(f64, f64, f64, f64); 3],
    core: f64,
    /// Crescent bite circle `(a, c, radius)` (radius 0: none).
    bite: (f64, f64, f64),
    /// Cleft `(side, c, a_end, half_width)`: runs in from the `side` end of the axis along
    /// `c` to `a_end` (half-width 0: none).
    cleft: (f64, f64, f64, f64),
    /// Top gradient (blocks per block along world x and z) and the share of it the underside
    /// does not follow (0: the whole slab tilts; 1: flat underside, a wedge).
    tilt: (f64, f64),
    wedge: f64,
    /// Ridge spine height, caldera depth and terrace step (blocks; 0: none).
    spine: f64,
    caldera: f64,
    terrace: f64,
    /// Plateau blend (0..1) and plateau height.
    mesa: f64,
    mesa_h: f64,
    /// Crown, roll and bowl factors (1: as before).
    crown: f64,
    roll: f64,
    bowl: f64,
    /// The bowl never hangs more than `flat * depth` (1: no cap; below: a flat shelf).
    flat: f64,
    /// Hanging roots: world offset from the centre, radius and length (blocks).
    roots: [(f64, f64, f64, f64); 3],
    /// Every outline contains the ellipse of semi-axes `inner * R` and `inner * R * aspect`.
    inner: f64,
    /// Block scale of `s` relative to the noisy radius (narrow shapes keep block-scale bands).
    edge: f64,
}

/// Polynomial smooth minimum with blend width `k`.
fn smin(x: f64, y: f64, k: f64) -> f64 {
    let h = (k - (x - y).abs()).max(0.0) / k;
    x.min(y) - 0.25 * k * h * h
}

/// Polynomial smooth maximum with blend width `k`.
fn smax(x: f64, y: f64, k: f64) -> f64 {
    -smin(-x, -y, k)
}

/// One point of an island's planform: normalised outline distance (`< 1` inside), the warped
/// and bent local coordinates and the noisy radius factor.
struct Spot {
    rho: f64,
    a: f64,
    c: f64,
    f: f64,
}

/// One island column: solid from `bottom` to `top` inclusive.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IslandColumn {
    pub top: i32,
    pub bottom: i32,
    pub style: IslandStyle,
    /// Pond water surface on this column, if any: water fills `top + 1..=water_top`.
    pub water_top: Option<i32>,
    /// Always `false`: islands have no waterfalls (kept so the struct stays the same).
    pub fall: bool,
}

/// One island of a cluster. All shape parameters are fixed per island; the outline and surfaces
/// are evaluated from world coordinates.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Island {
    cx: f64,
    cz: f64,
    /// Nominal radius `R`.
    radius: f64,
    /// Top level `T`.
    level: f64,
    /// Bowl depth `D`.
    depth: f64,
    /// Taper weight `w`.
    taper: f64,
    /// Outline squeeze across `axis`.
    aspect: f64,
    axis: (f64, f64),
    /// Keel centre offset from the island centre.
    keel_off: (f64, f64),
    keel_amp: f64,
    style: IslandStyle,
    /// Shape family and dials.
    dials: Dials,
    /// Salt base of this island's shape noises.
    salt: u64,
    primary: bool,
}

impl Island {
    /// Island centre in world coordinates.
    #[must_use]
    pub const fn centre(&self) -> (f64, f64) {
        (self.cx, self.cz)
    }

    /// Nominal radius `R`; the outline lies within `1.3 R` of the centre.
    #[must_use]
    pub const fn radius(&self) -> f64 {
        self.radius
    }

    /// Top level `T` the island surface is built around.
    #[must_use]
    pub const fn level(&self) -> f64 {
        self.level
    }

    #[must_use]
    pub const fn style(&self) -> IslandStyle {
        self.style
    }

    #[must_use]
    pub const fn archetype(&self) -> Archetype {
        self.dials.arch
    }

    /// Whether this is the cluster's primary island (not a satellite).
    #[must_use]
    pub const fn is_primary(&self) -> bool {
        self.primary
    }

    /// Distance from the centre beyond which no column is inside the outline.
    #[must_use]
    pub fn reach(&self) -> f64 {
        OUTLINE_K * self.radius
    }

    /// Support function of the ellipse bounding the outline (semi-axes `1.3 R` along `axis`
    /// and `1.3 R * aspect` across) in the unit direction `u`: no outline point lies further
    /// than this along `u` from the centre.
    fn support(&self, u: (f64, f64)) -> f64 {
        let along = u.0 * self.axis.0 + u.1 * self.axis.1;
        let across = -u.0 * self.axis.1 + u.1 * self.axis.0;
        let a = self.reach();
        let b = a * self.aspect;
        ((a * along).powi(2) + (b * across).powi(2)).sqrt()
    }

    /// Radius in the unit direction `u` of the ellipse every outline contains (semi-axes
    /// `inner R` along `axis` and `inner R * aspect` across; 0 for non-convex families).
    fn inner_radius(&self, u: (f64, f64)) -> f64 {
        let along = u.0 * self.axis.0 + u.1 * self.axis.1;
        let across = -u.0 * self.axis.1 + u.1 * self.axis.0;
        let a = self.dials.inner * self.radius;
        if a <= 0.0 {
            return 0.0;
        }
        let b = a * self.aspect;
        a * b / ((b * along).powi(2) + (a * across).powi(2)).sqrt()
    }

    /// The pond centre this island's shape suits best (world), if any: the caldera, a lobe
    /// centre, the plateau, a ridge saddle, the high side of a tilt, the crescent's thick middle
    /// or the unsplit end.
    fn pond_site(&self) -> Option<(f64, f64)> {
        let fm = &self.dials;
        let at = |a: f64, c: f64| {
            let (al, ac) = (a * self.radius, c * self.radius * self.aspect);
            (
                self.cx + al * self.axis.0 - ac * self.axis.1,
                self.cz + al * self.axis.1 + ac * self.axis.0,
            )
        };
        if fm.caldera > 0.0 || fm.arch == Archetype::Mesa {
            return Some((self.cx, self.cz));
        }
        match fm.arch {
            Archetype::Lobed => {
                let l = fm.lobes.iter().fold(fm.lobes[0], |m, l| if l.2 > m.2 { *l } else { m });
                Some(at(l.0, l.1))
            }
            Archetype::Ridge => Some(at(0.3, fm.bend * (0.09 - 1.0 / 3.0))),
            Archetype::Tilted => {
                let g = (fm.tilt.0 * fm.tilt.0 + fm.tilt.1 * fm.tilt.1).sqrt().max(1e-9);
                let d = 0.3 * self.radius / g;
                Some((self.cx + fm.tilt.0 * d, self.cz + fm.tilt.1 * d))
            }
            Archetype::Crescent => Some(at(0.0, -0.35 * fm.bend.signum())),
            Archetype::Split => Some(at(-0.5 * fm.cleft.0, fm.cleft.1)),
            Archetype::Blob | Archetype::Mesa => None,
        }
    }

    /// Noisy outline radius at world `(x, z)`.
    fn noisy_radius(&self, seed: u64, x: f64, z: f64) -> f64 {
        let sc = (0.55 * self.radius).max(12.0);
        let v1 = f64::from(value2(seed, self.salt + NOISE_OUTLINE, x / sc, z / sc));
        let v2 = f64::from(value2(
            seed,
            self.salt + NOISE_OUTLINE_FINE,
            x / 7.0,
            z / 7.0,
        ));
        self.radius * (1.0 + 0.22 * v1 + 0.08 * v2)
    }

    /// Normalised outline distance at world `(x, z)` (block centre `x + 0.5`): `< 1` inside.
    fn rho(&self, seed: u64, x: i32, z: i32) -> f64 {
        self.spot(seed, x, z).map_or(f64::INFINITY, |p| p.rho)
    }

    /// The planform at block `(x, z)`, or `None` far outside. The warped, bent (lobed, bitten,
    /// cleft) shape is clipped to the plain bounding ellipse `a² + c² < OUTLINE_K²`, so every
    /// outline stays inside the ellipse `reach`, `support` and the layout bounds assume; the
    /// noisy radius never exceeds `OUTLINE_K`, so the clip only bites on strong warps.
    fn spot(&self, seed: u64, x: i32, z: i32) -> Option<Spot> {
        let (px, pz) = (f64::from(x) + 0.5, f64::from(z) + 0.5);
        let (dx, dz) = (px - self.cx, pz - self.cz);
        let reach = NEAR_RHO * self.reach();
        if dx.abs() >= reach || dz.abs() >= reach {
            return None;
        }
        let fm = &self.dials;
        let a0 = (dx * self.axis.0 + dz * self.axis.1) / self.radius;
        let c0 = (-dx * self.axis.1 + dz * self.axis.0) / (self.radius * self.aspect);
        let f = 1.0 + fm.noise * (self.noisy_radius(seed, px, pz) / self.radius - 1.0);
        let r0 = (a0 * a0 + c0 * c0).sqrt();
        // The warp fades out towards the centre, so the centre stays where it is.
        let warp = fm.warp * (2.0 * r0).min(1.0);
        let sc = (0.6 * self.radius).max(10.0);
        let w = |k: u64| f64::from(value2(seed, self.salt + NOISE_WARP + k, px / sc, pz / sc));
        let (a, cw) = (a0 + warp * w(0), c0 + warp * w(1));
        let c = cw - fm.bend * (a * a - 1.0 / 3.0);
        let mut d = if fm.core > 0.0 {
            fm.lobes
                .iter()
                .filter(|l| l.2 > 0.0)
                .fold(1.0 + (a * a + c * c).sqrt() - fm.core, |d, &(la, lc, lr, _)| {
                    let dl = 1.0 + ((a - la).powi(2) + (c - lc).powi(2)).sqrt() - lr;
                    smin(d, dl, LOBE_BLEND)
                })
        } else {
            (a * a + c * c).sqrt()
        } / f;
        let wobble = 0.3 * (1.0 - f);
        let (ba, bc, br) = fm.bite;
        if br > 0.0 {
            let db = ((a - ba).powi(2) + (cw - bc).powi(2)).sqrt();
            d = smax(d, 1.0 + br - db + wobble, CUT_BLEND);
        }
        let (side, cc, a_end, hw) = fm.cleft;
        if hw > 0.0 {
            let along = side * a - a_end;
            let dc = if along > 0.0 {
                (c - cc).abs()
            } else {
                (along * along + (c - cc).powi(2)).sqrt()
            };
            d = smax(d, 1.0 + hw - dc + wobble, CUT_BLEND);
        }
        let bound = r0 / OUTLINE_K;
        Some(Spot {
            rho: d.max(bound),
            a,
            c,
            f,
        })
    }

    /// The island's column at `(x, z)`, if inside the (eroded) outline.
    fn column(&self, seed: u64, x: i32, z: i32) -> Option<IslandColumn> {
        self.shape(seed, x, z, true)
    }

    /// The island's column at `(x, z)`: eroded (gullies, rim shelf, lip, sculpted underside) or
    /// the plain bowl, keel and roughness shape of before the erosion. Erosion only ever removes
    /// columns, so every eroded column is inside the plain outline.
    fn shape(&self, seed: u64, x: i32, z: i32, eroded: bool) -> Option<IslandColumn> {
        let p = self.spot(seed, x, z)?;
        if p.rho >= 1.0 {
            return None;
        }
        let s = 1.0 - p.rho;
        let (px, pz) = (f64::from(x) + 0.5, f64::from(z) + 0.5);
        let rn = p.f * self.radius;
        let fm = &self.dials;
        // Distance (about, in blocks) inside the eroded edge.
        let scale = rn * fm.edge;
        let edge = if eroded {
            let e = s - self.gully(seed, px, pz, s, scale);
            if e < 0.0 {
                return None;
            }
            e * scale
        } else {
            s * scale
        };
        let (dx, dz) = (px - self.cx, pz - self.cz);
        let crown = (2.0 + 0.08 * self.radius) * fm.crown;
        let mut lift = crown * smoothstep(0.0, 0.8, s);
        if fm.mesa > 0.0 {
            lift += fm.mesa * (fm.mesa_h * smoothstep(0.0, 0.22, s) - lift);
        }
        if fm.spine > 0.0 {
            let ridge = (1.0 - p.c.abs()).max(0.0);
            lift += fm.spine * ridge * ridge * smoothstep(0.0, 0.3, s);
        }
        if fm.caldera > 0.0 {
            lift += fm.caldera * (smoothstep(0.05, 0.35, s) - 1.8 * smoothstep(0.35, 0.8, s));
        }
        for &(la, lc, lr, peak) in &fm.lobes {
            if peak > 0.0 {
                let q = (1.0 - ((p.a - la).powi(2) + (p.c - lc).powi(2)).sqrt() / lr).max(0.0);
                lift += peak * q * q;
            }
        }
        if fm.terrace > 0.0 {
            lift = (lift / fm.terrace).floor() * fm.terrace;
        }
        let tilt = fm.tilt.0 * dx + fm.tilt.1 * dz;
        let roll = 2.0 * fm.roll * f64::from(fbm2(seed, self.salt + NOISE_ROLL, x, z, -5, 2, 1.0));
        let mut t = self.level + lift + roll + tilt - 2.5 * (1.0 - smoothstep(0.0, 0.12, s));
        if eroded {
            t -= self.shelf_drop(seed, px, pz, edge);
        }

        let w = self.taper;
        let one_s = 1.0 - s;
        let bowl = (1.0 - w) * (1.0 - one_s * one_s).sqrt() + w * s * s.sqrt();
        let (kx, kz) = (dx - self.keel_off.0, dz - self.keel_off.1);
        let s_keel = (1.0 - (kx * kx + kz * kz).sqrt() / rn).max(0.0);
        let keel = self.keel_amp
            * (0.5 + 0.5 * f64::from(value2(seed, self.salt + NOISE_KEEL, px / 7.0, pz / 7.0)));
        let root = fm.roots.iter().fold(0.0f64, |m, &(ox, oz, rr, len)| {
            if len <= 0.0 {
                return m;
            }
            let q = (1.0 - ((dx - ox).powi(2) + (dz - oz).powi(2)).sqrt() / rr).max(0.0);
            m.max(len * q * q)
        });
        let hang = (self.depth * bowl * fm.bowl).min(self.depth * fm.flat);
        let mut b = self.level - 3.0 - hang - keel * s_keel - root * smoothstep(0.0, 0.25, s)
            + tilt * (1.0 - fm.wedge);
        if eroded {
            b = self.sculpt(seed, (px, pz), (kx, kz), s, s_keel, edge, b, t);
        } else {
            b -= self.roughness(seed, px, pz, s);
        }
        let b = b.min(t - 3.0);

        let top = (t.floor() as i32).min(MAX_TOP);
        let bottom = (b.floor() as i32).max(MIN_BOTTOM).min(top - 3);
        Some(IslandColumn {
            top,
            bottom,
            style: self.style,
            water_top: None,
            fall: false,
        })
    }

    /// Rocky underside: how far below the smooth bowl and keel the bottom hangs at block centre
    /// `(px, pz)`, `s = 1 - rho`. Three value-noise octaves (wavelengths 24, 11 and 5) are shaped
    /// into downward bumps of up to `min(ROUGH_K * depth, ROUGH_MAX)` blocks, fading to nothing
    /// at the rim so outlines stay clean. Never negative: it only ever pushes the bottom down.
    fn roughness(&self, seed: u64, px: f64, pz: f64, s: f64) -> f64 {
        let amp = (ROUGH_K * self.depth).min(ROUGH_MAX) * smoothstep(0.0, ROUGH_FADE, s);
        if amp <= 0.0 {
            return 0.0;
        }
        let mut n = 0.0;
        for (k, &(wl, wt)) in ROUGH_OCTAVES.iter().enumerate() {
            let salt = self.salt + NOISE_ROUGH + k as u64;
            n += wt * f64::from(value2(seed, salt, px / wl, pz / wl));
        }
        amp * (ROUGH_BIAS + ROUGH_GAIN * n).clamp(0.0, 1.0)
    }

    /// How far (in `s`) the rim is eroded back at block centre `(px, pz)`, `rn` the noisy
    /// radius there: sharp ridged gullies at two scales plus blocky angular breaks, scaled down
    /// on small islands, never more than [`GULLY_MAX_S`]. Never negative (inward only).
    fn gully(&self, seed: u64, px: f64, pz: f64, s: f64, rn: f64) -> f64 {
        if s >= GULLY_MAX_S {
            return 0.0;
        }
        let ridge = |k: u64, wl: f64, w: f64| {
            let v = f64::from(value2(seed, self.salt + NOISE_GULLY + k, px / wl, pz / wl));
            let r = (1.0 - v.abs() / w).max(0.0);
            r * r
        };
        let wide = ridge(0, GULLY_WIDE_WL, GULLY_WIDE_W);
        let narrow = ridge(1, GULLY_NARROW_WL, GULLY_NARROW_W);
        // Blocky breaks: the hashed lattice value of the cell, so the cut changes in steps.
        let cell = value2(
            seed,
            self.salt + NOISE_GULLY + 2,
            (px / BREAK_CELL).floor(),
            (pz / BREAK_CELL).floor(),
        );
        let brk = (2.0 * f64::from(cell) - 0.6).clamp(0.0, 1.0);
        let blocks = GULLY_WIDE * wide + GULLY_NARROW * narrow + BREAK * brk;
        let scale = (self.radius / GULLY_FULL_R).min(1.0);
        (blocks * scale / rn).min(GULLY_MAX_S)
    }

    /// How far the top drops on the stepped outer shelf, `edge` blocks inside the eroded edge.
    fn shelf_drop(&self, seed: u64, px: f64, pz: f64, edge: f64) -> f64 {
        if edge >= SHELF_W + SHELF_W_VAR {
            return 0.0;
        }
        let v = f64::from(value2(seed, self.salt + NOISE_SHELF, px / 9.0, pz / 9.0));
        if edge >= SHELF_W + SHELF_W_VAR * (0.5 + 0.5 * v) {
            return 0.0;
        }
        let w = value2(seed, self.salt + NOISE_SHELF + 1, px / 5.0, pz / 5.0);
        if w > 0.15 { 2.0 } else { 1.0 }
    }

    /// The sculpted underside below the smooth bowl-and-keel bottom `b` (top `t`): multi-octave
    /// bumps, fluted ribs running radially down from the keel (`k` from the keel centre),
    /// ridged spire tips under the keel, broken nubs behind the rim, all bounded, then
    /// quantised into noise-broken strata ledges, cut back under the overhanging lip and
    /// recessed by undercut niches on large primaries.
    #[allow(clippy::too_many_arguments)]
    fn sculpt(
        &self,
        seed: u64,
        (px, pz): (f64, f64),
        k: (f64, f64),
        s: f64,
        s_keel: f64,
        edge: f64,
        b: f64,
        t: f64,
    ) -> f64 {
        let n = |salt: u64, wl: f64| {
            f64::from(value2(seed, self.salt + salt, px / wl, pz / wl))
        };
        let amp = (ROUGH_K * self.depth).min(ROUGH_MAX);
        let mut extra = 0.7 * self.roughness(seed, px, pz, s);
        // Ribs: value noise of the direction from the keel (stretched along the radius).
        let rk = (k.0 * k.0 + k.1 * k.1).sqrt().max(1.0);
        let f = (self.radius / RIB_SPACING).max(2.0);
        let v = f64::from(value2(
            seed,
            self.salt + NOISE_RIB,
            k.0 / rk * f + rk / 23.0,
            k.1 / rk * f,
        ));
        let rib = (1.0 - v.abs() / RIB_W).max(0.0);
        extra += (RIB_K * self.depth).min(RIB_MAX)
            * rib
            * smoothstep(0.04, 0.3, s)
            * (1.0 - 0.6 * s_keel);
        // Spires: two ridged octaves peaked into stalactite tips, strongest under the keel.
        if s_keel > 0.0 {
            let peak = |salt: u64, wl: f64, cut: f64| {
                let p = ((n(salt, wl) - cut) / (1.0 - cut)).max(0.0);
                p * p
            };
            let tips = 0.65 * peak(NOISE_SPIRE, 7.0, 0.05) + 0.35 * peak(NOISE_SPIRE + 1, 3.0, 0.25);
            extra += (SPIRE_K * self.depth).min(SPIRE_MAX) * s_keel * tips.sqrt();
        }
        // Nubs: small broken shelves hanging just behind the lip.
        if edge < LIP_W + NUB_BAND {
            let v = n(NOISE_NUB, 3.5);
            if v > 0.35 {
                extra += NUB_DEPTH * ((v - 0.35) / 0.3).min(1.0);
            }
        }
        let mut b = b - extra.min(SCULPT_K * amp + SCULPT_PAD);
        // Strata: whole-block steps of 2..=4 with a wandering phase.
        let step = STRATA_MIN + (1.5 + 1.5 * n(NOISE_STRATA + 1, 23.0)).floor().clamp(0.0, 2.0);
        let phase = 8.0 * n(NOISE_STRATA, STRATA_WL);
        b = ((b - phase) / step).floor() * step + phase;
        // Lip: the outer band is cut back to a thin overhanging slab.
        if edge < LIP_W + LIP_W_VAR * (0.5 + 0.5 * n(NOISE_SHELF + 2, 8.0)) {
            b = b.max(t - LIP_THICK);
        }
        // Niches: shallow recesses cut up into the underside flank of large primaries.
        if self.primary && self.radius >= NICHE_R && (0.1..0.5).contains(&s) {
            let v = n(NOISE_NICHE, 8.0);
            if v > 0.3 {
                let window = smoothstep(0.1, 0.18, s) * (1.0 - smoothstep(0.38, 0.5, s));
                let raised = b + NICHE_DEPTH * ((v - 0.3) / 0.25).min(1.0) * window;
                b = raised.min(t - NICHE_KEEP).max(b);
            }
        }
        b
    }
}

/// A cluster laid out from hashes only (not yet checked against the ocean).
#[derive(Clone, Debug)]
struct Layout {
    cx: f64,
    cz: f64,
    islands: Vec<Island>,
    /// Largest distance of any outline from `(cx, cz)`.
    extent: f64,
    /// Bounding box of every outline grown by [`DECOR_REACH`] (vine curtains hang just outside
    /// the outlines), `[x0, z0, x1, z1]`.
    bbox: [f64; 4],
    /// Hashed satellite count (before placement drops any).
    sat_count: usize,
    /// The placed satellites at full size, in placement order; tapering keeps their directions.
    sats: Vec<SatPlan>,
}

/// A placed satellite of the untapered layout.
#[derive(Clone, Copy, Debug)]
struct SatPlan {
    /// Island index `n` (its hash index).
    n: usize,
    /// Full-size radius.
    r: f64,
    /// Hashed gap beyond the `6`-block minimum separation from the primary.
    gap: f64,
    /// Unit direction from the cluster centre.
    dir: (f64, f64),
}

/// Primary level from a uniform `u` in `[0, 1)`: inverse CDF of the right-skewed triangular
/// distribution on `LEVEL_MIN..LEVEL_MAX` with mode `LEVEL_MODE` (densest around Y 500, a sparse
/// tail up to Y 1540).
fn primary_level(u: f64) -> f64 {
    let (a, c, b) = (LEVEL_MIN, LEVEL_MODE, LEVEL_MAX);
    if u < (c - a) / (b - a) {
        a + (u * (b - a) * (c - a)).sqrt()
    } else {
        b - ((1.0 - u) * (b - a) * (b - c)).sqrt()
    }
}

/// Taper factor `t` of a cluster with clearance `d`: 0 at or below [`D_ZERO`], 1 at or above
/// [`D_FULL`], linear in between.
fn taper(d: f64) -> f64 {
    ((d - D_ZERO) / (D_FULL - D_ZERO)).clamp(0.0, 1.0)
}

/// An accepted cluster: its (tapered) layout, islands and planned ponds.
struct Cluster {
    /// The candidate cell.
    cell: (i32, i32),
    layout: Layout,
    islands: Arc<[Island]>,
    ponds: Arc<[write::Pond]>,
}

/// A candidate cell: its hash-only layout, and its lazily computed open-ocean verdict and
/// overlap resolution.
struct Candidate {
    /// The untapered layout from hashes only; `None` when the cell has no candidate.
    layout: Option<Layout>,
    /// The accepted cluster, or `None` when the coastal taper or open-ocean check drops it.
    accepted: OnceLock<Option<Arc<Cluster>>>,
    /// Whether the accepted cluster survives overlap resolution.
    kept: OnceLock<bool>,
}

/// Overlap-resolution priority of a candidate: higher wins. The cell breaks (astronomically
/// unlikely) hash ties, so the order is total.
type Priority = (u64, i32, i32);

/// Per-cell candidates.
type CellCache = cache::ShardedClock<Arc<Candidate>>;
/// Open-ocean verdicts of the lattice points of one tile of `TILE_POINTS x TILE_POINTS` lattice
/// points, by bit `a + TILE_POINTS * b` for point `(a, b)` of the tile. Points are evaluated
/// lazily: `fails` only holds verdicts of `known` points.
#[derive(Clone, Copy, Default)]
struct TileMask {
    /// Points evaluated so far.
    known: u64,
    /// Evaluated points that are land in the field: ground above [`MAX_LATTICE_HEIGHT`].
    fails: u64,
    /// Evaluated points in the coastal-geometry band ([`FINE_COAST`]): clusters around them get
    /// the fine footprint check of the field.
    fine: u64,
    /// Evaluated points where the hydro layer could make land of open field water.
    shallow: u64,
    /// Shallow points whose hydro verdict is known, and those where the hydro layer has land.
    hydro_known: u64,
    hydro_fails: u64,
    /// The same under the stricter 3c45fa6 test (`coast == 0`, `height <= 54`), which the
    /// density survey's deep-ocean tiles are defined by.
    #[cfg(test)]
    old_fails: u64,
}

/// Open-ocean verdicts, by tile.
type LatticeCache = cache::ShardedClock<TileMask>;

/// Candidates each cache shard holds at most (64 shards: 65536 cells, a square of about 32k
/// blocks). Evicted candidates are recomputed with the same value when asked again.
const CELL_CACHE_PER_SHARD: usize = 1024;
/// Lattice tiles each cache shard holds at most (64 shards: 65536 tiles of 256 x 256 blocks).
const TILE_CACHE_PER_SHARD: usize = 1024;

/// Source of [`Islands`] instance ids, which key the per-thread caches.
static NEXT_ID: AtomicU64 = AtomicU64::new(1);

thread_local! {
    /// Per-thread L1 of the candidate cache.
    static CANDIDATE_L1: RefCell<cache::L1<Arc<Candidate>, 512>> =
        const { RefCell::new(cache::L1::new()) };
    /// Per-thread L1 of the lattice cache (copies of shard entries: only their `known` and
    /// `hydro_known` bits are relied on).
    static TILE_L1: RefCell<cache::L1<TileMask, 256>> = const { RefCell::new(cache::L1::new()) };
    /// Per-thread memo of the kept clusters of recently queried chunks.
    static CHUNK_L1: RefCell<cache::L1<Rc<[Arc<Cluster>]>, 16>> =
        const { RefCell::new(cache::L1::new()) };
}

/// Side of the [`Islands::chunk_columns`] grid: the chunk and a one-block border.
pub const CHUNK_GRID: usize = 18;

/// The island columns of a chunk and its one-block border: `grid[gz][gx]` is the column at block
/// `(cx * 16 + gx - 1, cz * 16 + gz - 1)`.
pub type ChunkColumns = [[Option<IslandColumn>; CHUNK_GRID]; CHUNK_GRID];

/// Floating-island placement and queries for one world.
pub struct Islands {
    seed: u64,
    field: Arc<KeenisField>,
    hydro: Arc<KeenisHydro>,
    cache: CellCache,
    open: LatticeCache,
    /// Instance id keying the per-thread caches.
    id: u64,
}

impl Islands {
    /// Islands of a world: the same terrain seed and shared field as `KeenisSurface::new`.
    #[must_use]
    pub fn new(world_seed: u64) -> Self {
        Self::with_cache_capacity(world_seed, CELL_CACHE_PER_SHARD, TILE_CACHE_PER_SHARD)
    }

    /// Islands of a world whose candidate and lattice caches hold at most `cells` and `tiles`
    /// entries in each of their 64 shards. Results never depend on the capacities: evicted
    /// entries are pure and recomputed when asked again.
    #[must_use]
    pub fn with_cache_capacity(world_seed: u64, cells: usize, tiles: usize) -> Self {
        let terrain_seed = keenis_terrain::seeds::terrain_seed(world_seed);
        Self {
            seed: keenis_terrain::hash::mix64(terrain_seed ^ SALT_SEED),
            field: KeenisField::shared(terrain_seed),
            hydro: KeenisHydro::shared(terrain_seed),
            cache: cache::ShardedClock::new(cells),
            open: cache::ShardedClock::new(tiles),
            id: NEXT_ID.fetch_add(1, Ordering::Relaxed),
        }
    }

    /// The islands of the kept clusters that chunk `(cx, cz)` may touch (in priority order), or
    /// `None` when the chunk misses every kept cluster's bounding box.
    #[must_use]
    pub fn chunk(&self, cx: i32, cz: i32) -> Option<Arc<[Island]>> {
        let _stage_timer =
            keenis_terrain::stage_timers::scope(keenis_terrain::stage_timers::Stage::IslandsChunk);
        let clusters = self.chunk_clusters_shared(cx, cz);
        match &clusters[..] {
            [] => None,
            [one] => Some(one.islands.clone()),
            many => Some(
                many.iter()
                    .flat_map(|c| c.islands.iter().copied())
                    .collect(),
            ),
        }
    }

    /// The island columns of chunk `(cx, cz)` and its one-block border (see [`ChunkColumns`]),
    /// from a single cluster list: exactly [`Self::column`] at every grid column.
    ///
    /// The border needs no further clusters: a cluster's box holds its outlines plus
    /// [`DECOR_REACH`], so any cluster with a column in the border touches the chunk itself.
    #[must_use]
    pub fn chunk_columns(&self, cx: i32, cz: i32) -> ChunkColumns {
        let _stage_timer =
            keenis_terrain::stage_timers::scope(keenis_terrain::stage_timers::Stage::IslandsChunk);
        let clusters = self.chunk_clusters_shared(cx, cz);
        let mut out = [[None; CHUNK_GRID]; CHUNK_GRID];
        if clusters.is_empty() {
            return out;
        }
        let grid = write::chunk_grid(self.seed, &clusters, cx, cz);
        for (k, hit) in grid.iter().enumerate() {
            out[k / CHUNK_GRID][k % CHUNK_GRID] = hit.map(|h| h.2);
        }
        out
    }

    /// The kept clusters of chunk `(cx, cz)` ([`Self::chunk_clusters`]), memoised per thread
    /// for the last few chunks so column-by-column queries share one cluster list.
    fn chunk_clusters_shared(&self, cx: i32, cz: i32) -> Rc<[Arc<Cluster>]> {
        if let Some(v) = CHUNK_L1.with(|l1| l1.borrow().get(self.id, (cx, cz)).cloned()) {
            return v;
        }
        let v: Rc<[Arc<Cluster>]> = self.chunk_clusters(cx, cz).into();
        CHUNK_L1.with(|l1| l1.borrow_mut().put(self.id, (cx, cz), v.clone()));
        v
    }

    /// The kept clusters whose bounding box the chunk `(cx, cz)` touches, highest priority
    /// first.
    fn chunk_clusters(&self, cx: i32, cz: i32) -> Vec<Arc<Cluster>> {
        let (x0, z0) = (f64::from(cx) * 16.0, f64::from(cz) * 16.0);
        let misses = |[bx0, bz0, bx1, bz1]: [f64; 4]| {
            x0 + 16.0 <= bx0 || x0 >= bx1 || z0 + 16.0 <= bz0 || z0 >= bz1
        };
        let mut out = Vec::new();
        for cell in Self::cells_around(x0, z0, x0 + 16.0, z0 + 16.0) {
            let cand = self.candidate(cell);
            // Cheap hash-only rejection: tapering only shrinks, so the untapered box holds the
            // accepted cluster's box.
            let Some(layout) = &cand.layout else {
                continue;
            };
            if misses(layout.bbox) {
                continue;
            }
            if let Some(c) = self.kept(cell)
                && !misses(c.layout.bbox)
            {
                out.push(c);
            }
        }
        self.by_priority(&mut out);
        out
    }

    /// Sorts clusters by priority, highest first.
    fn by_priority(&self, clusters: &mut [Arc<Cluster>]) {
        clusters.sort_by_key(|c| std::cmp::Reverse(self.priority(c.cell)));
    }

    /// The candidate cell range `(i0, i1, j0, j1)` (inclusive) of [`Self::cells_around`].
    fn cell_range(x0: f64, z0: f64, x1: f64, z1: f64) -> (i32, i32, i32, i32) {
        let c = f64::from(CELL);
        let lo = |v: f64| ((v - CELL_REACH) / c - 0.5).ceil() as i32;
        let hi = |v: f64| ((v + CELL_REACH) / c - 0.5).floor() as i32;
        (lo(x0), hi(x1), lo(z0), hi(z1))
    }

    /// Every candidate cell whose cluster (or `style_near` rim) could reach the block box
    /// `[x0, x1) x [z0, z1)`.
    fn cells_around(x0: f64, z0: f64, x1: f64, z1: f64) -> impl Iterator<Item = (i32, i32)> {
        let (i0, i1, j0, j1) = Self::cell_range(x0, z0, x1, z1);
        (j0..=j1).flat_map(move |j| (i0..=i1).map(move |i| (i, j)))
    }

    /// The island column at block `(x, z)`, if any island covers it, with pond water applied.
    #[must_use]
    pub fn column(&self, x: i32, z: i32) -> Option<IslandColumn> {
        let _stage_timer = keenis_terrain::stage_timers::scope(
            keenis_terrain::stage_timers::Stage::IslandsColumn,
        );
        self.chunk_clusters_shared(x.div_euclid(16), z.div_euclid(16))
            .iter()
            .find_map(|c| write::cluster_column(self.seed, c, x, z))
            .map(|(_, c)| c)
    }

    /// Style of the island whose outline is within `rho < 1.15` of `(x, z)`, for biome lookups
    /// around the rim. The island that holds the column wins; otherwise the highest-priority
    /// kept cluster's rim (closely nested clusters can reach into each other's rims).
    #[must_use]
    pub fn style_near(&self, x: i32, z: i32) -> Option<IslandStyle> {
        let mut out = [None];
        self.styles_near(&[(x, z)], &mut out);
        out[0]
    }

    /// [`Self::style_near`] at the 16 quarts of chunk `(cx, cz)`: entry `qx + 4 * qz` is
    /// `style_near(cx * 16 + 4 * qx, cz * 16 + 4 * qz)` (the quart's first block). One scan of
    /// the candidate cells serves all 16.
    #[must_use]
    pub fn style_near_quarts(&self, cx: i32, cz: i32) -> [Option<IslandStyle>; 16] {
        let pts: [(i32, i32); 16] =
            std::array::from_fn(|k| (cx * 16 + 4 * (k % 4) as i32, cz * 16 + 4 * (k / 4) as i32));
        let mut out = [None; 16];
        self.styles_near(&pts, &mut out);
        out
    }

    /// [`Self::style_near`] at every point of `pts`, into `out`, from one scan of the candidate
    /// cells around all of them.
    ///
    /// Per point this is exactly the single-point rule: among the cells [`Self::cells_around`]
    /// lists for the point whose candidate's `NEAR_RHO` disc holds it, the kept clusters in
    /// priority order; the first island with `rho < 1` wins, else the first with
    /// `rho < NEAR_RHO`.
    fn styles_near(&self, pts: &[(i32, i32)], out: &mut [Option<IslandStyle>]) {
        debug_assert_eq!(pts.len(), out.len());
        if pts.is_empty() {
            return;
        }
        let centre = |(x, z): (i32, i32)| (f64::from(x) + 0.5, f64::from(z) + 0.5);
        let (mut x0, mut z0) = (f64::INFINITY, f64::INFINITY);
        let (mut x1, mut z1) = (f64::NEG_INFINITY, f64::NEG_INFINITY);
        for &p in pts {
            let (px, pz) = centre(p);
            (x0, z0, x1, z1) = (x0.min(px), z0.min(pz), x1.max(px), z1.max(pz));
        }
        let mut cells: Vec<(Priority, Arc<Candidate>)> = Self::cells_around(x0, z0, x1, z1)
            .filter_map(|cell| {
                let cand = self.candidate(cell);
                cand.layout.is_some().then(|| (self.priority(cell), cand))
            })
            .collect();
        cells.sort_unstable_by_key(|(p, _)| std::cmp::Reverse(*p));
        let mut kept: Vec<Option<Option<Arc<Cluster>>>> = vec![None; cells.len()];
        for (&(x, z), o) in pts.iter().zip(out.iter_mut()) {
            let (px, pz) = centre((x, z));
            let (i0, i1, j0, j1) = Self::cell_range(px, pz, px, pz);
            let mut rim = None;
            *o = 'found: {
                for (k, ((_, ci, cj), cand)) in cells.iter().enumerate() {
                    if !(i0..=i1).contains(ci) || !(j0..=j1).contains(cj) {
                        continue;
                    }
                    let Some(layout) = &cand.layout else {
                        continue;
                    };
                    let (dx, dz) = (px - layout.cx, pz - layout.cz);
                    let r = NEAR_RHO * layout.extent;
                    if dx * dx + dz * dz >= r * r {
                        continue;
                    }
                    let Some(c) = kept[k].get_or_insert_with(|| self.kept((*ci, *cj))) else {
                        continue;
                    };
                    for i in c.islands.iter() {
                        let rho = i.rho(self.seed, x, z);
                        if rho < 1.0 {
                            break 'found Some(i.style);
                        }
                        if rim.is_none() && rho < NEAR_RHO {
                            rim = Some(i.style);
                        }
                    }
                }
                rim
            };
        }
    }

    /// The cached candidate of a cell: the per-thread L1, then the cell's shard.
    fn candidate(&self, cell: (i32, i32)) -> Arc<Candidate> {
        if let Some(v) = CANDIDATE_L1.with(|l1| l1.borrow().get(self.id, cell).cloned()) {
            return v;
        }
        let found = self.cache.lock(cell).get(&cell).cloned();
        let v = found.unwrap_or_else(|| {
            let v = Arc::new(Candidate {
                layout: self.layout(cell),
                accepted: OnceLock::new(),
                kept: OnceLock::new(),
            });
            self.cache.lock(cell).get_or_insert_with(cell, || v).clone()
        });
        CANDIDATE_L1.with(|l1| l1.borrow_mut().put(self.id, cell, v.clone()));
        v
    }

    /// The accepted cluster of a cell (coastal taper and open-ocean check passed, ponds planned),
    /// before overlap resolution. Computed once per cell.
    fn accepted(&self, cell: (i32, i32)) -> Option<Arc<Cluster>> {
        let cand = self.candidate(cell);
        cand.accepted
            .get_or_init(|| {
                let accepted = self.accept(cell, cand.layout.as_ref()?)?;
                let islands: Arc<[Island]> = accepted.islands.clone().into();
                let ponds = self.plan_ponds(cell, &islands);
                Some(Arc::new(Cluster {
                    cell,
                    layout: accepted,
                    islands,
                    ponds,
                }))
            })
            .clone()
    }

    /// The kept cluster of a cell: accepted, and not displaced by an overlapping kept cluster of
    /// higher priority.
    ///
    /// Only candidates within [`CONFLICT_CELLS`] can overlap. A candidate of higher priority
    /// displaces this one only if it is accepted, its outlines come closer than [`GAP`] to this
    /// cluster's, and it is itself kept. That last test only looks at strictly higher
    /// priorities again, so the recursion ends, the rule has no cycles, and the answer does not
    /// depend on which cell is asked first. (Every `kept` lock waits only on cells of higher
    /// priority, so concurrent queries cannot deadlock either.)
    fn kept(&self, cell: (i32, i32)) -> Option<Arc<Cluster>> {
        let cluster = self.accepted(cell)?;
        let cand = self.candidate(cell);
        let kept = *cand.kept.get_or_init(|| {
            let prio = self.priority(cell);
            let mine = &cluster.layout;
            for dz in -CONFLICT_CELLS..=CONFLICT_CELLS {
                for dx in -CONFLICT_CELLS..=CONFLICT_CELLS {
                    let other = (cell.0 + dx, cell.1 + dz);
                    if other == cell || self.priority(other) < prio {
                        continue;
                    }
                    // Cheap hash-only test first: an accepted cluster keeps its candidate's
                    // centre and its extent only shrinks.
                    let theirs = self.candidate(other);
                    let Some(ol) = &theirs.layout else {
                        continue;
                    };
                    let (ddx, ddz) = (ol.cx - mine.cx, ol.cz - mine.cz);
                    let reach = ol.extent + mine.extent + GAP;
                    if ddx * ddx + ddz * ddz >= reach * reach {
                        continue;
                    }
                    let Some(oc) = self.accepted(other) else {
                        continue;
                    };
                    if self.conflict(&cluster.islands, &oc.islands) && self.kept(other).is_some() {
                        return false;
                    }
                }
            }
            true
        });
        kept.then_some(cluster)
    }

    /// Whether any island of `a` comes closer than [`GAP`] to any island of `b`.
    fn conflict(&self, a: &[Island], b: &[Island]) -> bool {
        a.iter()
            .any(|i| b.iter().any(|j| self.islands_conflict(i, j)))
    }

    /// Whether two islands of different clusters come closer than [`GAP`]: some column inside
    /// `a` and some column inside `b` (by [`Island::rho`], exactly as the columns are built)
    /// have block centres less than `GAP` apart, or are the same column. Symmetric.
    ///
    /// Cheap bounds settle almost every pair: each outline lies inside its ellipse of semi-axes
    /// `1.3 R` along its axis and `1.3 R * aspect` across, and contains the ellipse of semi-axes
    /// `0.7 R` and `0.7 R * aspect`. Pairs whose outer ellipses are `GAP` apart along the centre
    /// line are clear; pairs whose inner ellipses come closer than `GAP` on the centre line
    /// conflict. Only the rest are checked column by column, so islands may nest into each
    /// other's noisy bays and squeezed sides as long as their blocks keep `GAP` apart. Kept
    /// clusters therefore never share a column, so every column stays single-valued.
    fn islands_conflict(&self, a: &Island, b: &Island) -> bool {
        let (dx, dz) = (b.cx - a.cx, b.cz - a.cz);
        let d2 = dx * dx + dz * dz;
        let far = a.reach() + b.reach() + GAP;
        if d2 >= far * far {
            return false;
        }
        let d = d2.sqrt();
        if d < GAP {
            return true;
        }
        let u = (dx / d, dz / d);
        if d >= a.support(u) + b.support(u) + GAP {
            return false;
        }
        if a.inner_radius(u) + b.inner_radius(u) + GAP > d {
            return true;
        }
        self.columns_conflict(a, b)
    }

    /// The exact column test of [`Self::islands_conflict`].
    fn columns_conflict(&self, a: &Island, b: &Island) -> bool {
        // Only columns of `a` within `GAP` of `b`'s box (and the other way round) can matter.
        let (ra, rb) = (a.reach(), b.reach());
        let x0 = (a.cx - ra).max(b.cx - rb - GAP).floor() as i32 - 1;
        let x1 = (a.cx + ra).min(b.cx + rb + GAP).ceil() as i32 + 1;
        let z0 = (a.cz - ra).max(b.cz - rb - GAP).floor() as i32 - 1;
        let z1 = (a.cz + ra).min(b.cz + rb + GAP).ceil() as i32 + 1;
        let bx0 = (b.cx - rb).max(a.cx - ra - GAP).floor() as i32 - 1;
        let bx1 = (b.cx + rb).min(a.cx + ra + GAP).ceil() as i32 + 1;
        let bz0 = (b.cz - rb).max(a.cz - ra - GAP).floor() as i32 - 1;
        let bz1 = (b.cz + rb).min(a.cz + ra + GAP).ceil() as i32 + 1;
        if x0 > x1 || z0 > z1 || bx0 > bx1 || bz0 > bz1 {
            return false;
        }
        // `b`'s columns on a grid over its window.
        let (w, h) = ((bx1 - bx0 + 1) as usize, (bz1 - bz0 + 1) as usize);
        let mut in_b = vec![false; w * h];
        let mut any = false;
        for z in bz0..=bz1 {
            for x in bx0..=bx1 {
                if b.rho(self.seed, x, z) < 1.0 {
                    in_b[(z - bz0) as usize * w + (x - bx0) as usize] = true;
                    any = true;
                }
            }
        }
        if !any {
            return false;
        }
        let g = GAP.ceil() as i32;
        let gap2 = GAP * GAP;
        let held = |x: i32, z: i32| {
            (bx0..=bx1).contains(&x)
                && (bz0..=bz1).contains(&z)
                && in_b[(z - bz0) as usize * w + (x - bx0) as usize]
        };
        for z in z0..=z1 {
            for x in x0..=x1 {
                if a.rho(self.seed, x, z) >= 1.0 {
                    continue;
                }
                for oz in -g..=g {
                    for ox in -g..=g {
                        if f64::from(ox * ox + oz * oz) < gap2 && held(x + ox, z + oz) {
                            return true;
                        }
                    }
                }
            }
        }
        false
    }

    /// Overlap-resolution priority of a cell.
    fn priority(&self, cell: (i32, i32)) -> Priority {
        (
            hash3(self.seed, SALT_PRIORITY, cell.0, 0, cell.1),
            cell.0,
            cell.1,
        )
    }

    /// Patch multiplier `m` of a cell, in `[PATCH_MIN, PATCH_MAX]` with mean 1: large-scale
    /// noise at the cell centre shaped by a smooth `sqrt`-only algebraic sigmoid, so neighbouring
    /// cells vary gradually without sharp density cutoffs.
    fn patch(&self, cell: (i32, i32)) -> f64 {
        let (x, z) = (cell.0 * CELL + CELL / 2, cell.1 * CELL + CELL / 2);
        let v = f64::from(fbm2(
            self.seed,
            SALT_PATCH_NOISE,
            x,
            z,
            PATCH_OCTAVE,
            PATCH_OCTAVES,
            1.0,
        ));
        let (mid, half) = (
            f64::midpoint(PATCH_MIN, PATCH_MAX),
            0.5 * (PATCH_MAX - PATCH_MIN),
        );
        let x = PATCH_GAIN * v;
        let s = x / (1.0 + x * x).sqrt();
        mid + half * s
    }

    /// The coastal taper of a candidate's untapered `layout`: the accepted (possibly tapered)
    /// layout, or `None` when the cluster is dropped.
    ///
    /// The clearance `D` (distance to the nearest land lattice point, see [`Self::clearance`])
    /// gives the taper factor `t`. At `t = 1` the layout is kept unchanged, exactly as before
    /// tapering existed. Below that, a second hash roll thins the clusters out and the survivors
    /// shrink (radii, satellite count and spread) until `extent + BUFFER < D`. The open-ocean
    /// check of the final layout ([`Self::open_ocean`]) stays as the safety net and adds the fine
    /// footprint check near the coast. A land lattice point within `BUFFER` of the centre fails
    /// that check whatever the layout, so such candidates stop at once.
    fn accept(&self, cell: (i32, i32), layout: &Layout) -> Option<Layout> {
        let d = self.clearance(layout.cx, layout.cz);
        if d <= BUFFER {
            return None;
        }
        let t = taper(d);
        let accepted = if t >= 1.0 {
            layout.clone()
        } else {
            if self.h(SALT_KEEP, 0, cell) >= KEEP_FRINGE + (1.0 - KEEP_FRINGE) * t {
                return None;
            }
            self.fitted(cell, layout, t, d)?
        };
        self.open_ocean(&accepted).then_some(accepted)
    }

    /// The layout tapered by `t`, shrunk further until `extent + BUFFER < d`, or `None` if
    /// even the minimum radii do not fit.
    fn fitted(&self, cell: (i32, i32), layout: &Layout, t: f64, d: f64) -> Option<Layout> {
        let mut fit = 1.0;
        let mut last = f64::INFINITY;
        for _ in 0..16 {
            let l = self.tapered(cell, layout, t, fit);
            if l.extent + BUFFER < d {
                return Some(l);
            }
            // Stuck at the minimum radii (or no room at all): drop the cluster.
            if l.extent >= last || d <= BUFFER {
                return None;
            }
            last = l.extent;
            fit *= 0.98 * (d - BUFFER) / l.extent;
        }
        None
    }

    /// Whether the hydro layer has land at block `(x, z)`: ground above
    /// [`MAX_LATTICE_HEIGHT`] (river-mouth levees and deltas can reach out onto the shelf where
    /// the field has none) or river or lake water above the sea (a channel's water meeting the
    /// sea at `SEA_TOP + 1` is the sea). Only called in chunks with hydro features: elsewhere the
    /// hydro column is the field column (`has_any_feature_in_chunk` is the hydro sampler's own
    /// exact early-out).
    fn hydro_land(&self, x: i32, z: i32) -> bool {
        let hc = self
            .hydro
            .sample_column_coarse_surface_only(f64::from(x), f64::from(z));
        hc.base.height > MAX_LATTICE_HEIGHT
            || (hc.has_water() && hc.river_water_y > (SEA_TOP + 1) as f32)
    }

    /// Whether the hydro layer can make land of a field column that is under water: only where
    /// the field is within [`HYDRO_REACH`] of the sea surface (levees, deltas and the fill of
    /// below-sea inland depressions, which can rise 12 blocks over the field, never build up
    /// deep water). Elsewhere the costly hydro index (it builds a routing tile per 512 blocks)
    /// is not consulted. Inland depressions have `coast == 0` just like the open sea, so the
    /// depth is the only safe gate.
    fn hydro_possible(col: &keenis_terrain::field::Column) -> bool {
        col.height > SEA_TOP as f32 - HYDRO_REACH
    }

    /// Whether chunk `(cx, cz)` holds any hydro feature (exact, cheap BVH query).
    fn hydro_chunk(&self, cx: i32, cz: i32) -> bool {
        self.hydro.hydro_v21().has_any_feature_in_chunk(cx, cz)
    }

    /// The land verdicts of tile `(ti, tj)` as bit masks (see [`TileMask`]): bit
    /// `a + TILE_POINTS * b` stands for lattice point `(ti * TILE_POINTS + a, tj * TILE_POINTS
    /// + b)`. Evaluates the whole tile.
    fn tile_fails(&self, ti: i32, tj: i32) -> u64 {
        self.tile_mask(ti, tj, u64::MAX).fails
    }

    /// The memoised verdicts of tile `(ti, tj)`, with at least the points of `want` evaluated.
    /// Verdicts are pure, so concurrent evaluations of the same point agree and merge.
    ///
    /// A lattice point is land when the field there is above [`MAX_LATTICE_HEIGHT`] (the field
    /// height includes the coastal geometry: beaches, sea stacks, rocky islets and barrier
    /// islands). The shallow shelf is open ocean wherever it is under water. Hydro verdicts
    /// (levees, deltas, river water at the mouths) are kept apart ([`Self::hydro_point_land`])
    /// and only taken for clusters that are about to be accepted: the hydro index builds a
    /// costly routing tile per 512 blocks, and those levees and deltas hug the river mouths on
    /// the shore, so they barely move the clearance.
    fn tile_mask(&self, ti: i32, tj: i32, want: u64) -> TileMask {
        let key = (ti, tj);
        if let Some(m) = self.tile_l1(key)
            && want & !m.known == 0
        {
            return m;
        }
        let cur = self.open.lock(key).get(&key).copied().unwrap_or_default();
        let mut missing = want & !cur.known;
        if missing == 0 {
            self.put_tile_l1(key, cur);
            return cur;
        }
        let mut add = TileMask {
            known: missing,
            ..TileMask::default()
        };
        while missing != 0 {
            let k = missing.trailing_zeros() as i32;
            missing &= missing - 1;
            let (x, z) = (
                (ti * TILE_POINTS + k % TILE_POINTS) * LATTICE,
                (tj * TILE_POINTS + k / TILE_POINTS) * LATTICE,
            );
            let col = self.field.sample_surface_only(f64::from(x), f64::from(z));
            let bit = 1 << k;
            let land = col.height > MAX_LATTICE_HEIGHT;
            let shallow = !land && Self::hydro_possible(&col);
            if land {
                add.fails |= bit;
            }
            if shallow {
                add.shallow |= bit;
            }
            if col.coast >= FINE_COAST {
                add.fine |= bit;
            }
            #[cfg(test)]
            if !(col.coast == 0.0 && col.height <= 54.0) {
                add.old_fails |= bit;
            }
        }
        let merged = {
            let mut shard = self.open.lock(key);
            let e = shard.get_or_insert_with(key, TileMask::default);
            e.known |= add.known;
            e.fails |= add.fails;
            e.fine |= add.fine;
            e.shallow |= add.shallow;
            #[cfg(test)]
            {
                e.old_fails |= add.old_fails;
            }
            *e
        };
        self.put_tile_l1(key, merged);
        merged
    }

    /// The per-thread L1 copy of tile `key`'s verdicts, if held (its `known` and `hydro_known`
    /// bits are exact; it may lag the shard).
    fn tile_l1(&self, key: (i32, i32)) -> Option<TileMask> {
        TILE_L1.with(|l1| l1.borrow().get(self.id, key).copied())
    }

    /// Refreshes the per-thread L1 copy of tile `key`.
    fn put_tile_l1(&self, key: (i32, i32), m: TileMask) {
        TILE_L1.with(|l1| l1.borrow_mut().put(self.id, key, m));
    }

    /// Whether the hydro layer has land at the shallow lattice point `(i, j) * LATTICE` (in a
    /// chunk with hydro features, [`Self::hydro_land`]). Memoised per point.
    fn hydro_point_land(&self, i: i32, j: i32) -> bool {
        let (key, bit) = Self::tile_bit(i, j);
        if let Some(m) = self.tile_l1(key)
            && m.hydro_known & bit != 0
        {
            return m.hydro_fails & bit != 0;
        }
        let cur = self.open.lock(key).get(&key).copied();
        if let Some(m) = cur
            && m.hydro_known & bit != 0
        {
            self.put_tile_l1(key, m);
            return m.hydro_fails & bit != 0;
        }
        let (x, z) = (i * LATTICE, j * LATTICE);
        let land = self.hydro_chunk(x.div_euclid(16), z.div_euclid(16)) && self.hydro_land(x, z);
        let merged = {
            let mut shard = self.open.lock(key);
            let e = shard.get_or_insert_with(key, TileMask::default);
            e.hydro_known |= bit;
            if land {
                e.hydro_fails |= bit;
            }
            *e
        };
        self.put_tile_l1(key, merged);
        land
    }

    /// Tile and bit of the lattice point `(i, j)`.
    fn tile_bit(i: i32, j: i32) -> ((i32, i32), u64) {
        let (ti, tj) = (i.div_euclid(TILE_POINTS), j.div_euclid(TILE_POINTS));
        let k = i.rem_euclid(TILE_POINTS) + TILE_POINTS * j.rem_euclid(TILE_POINTS);
        ((ti, tj), 1 << k)
    }

    /// Whether the lattice point `(i, j) * LATTICE` is open water in the field, whether it asks
    /// for the fine footprint check, and whether the hydro layer could make land there.
    fn open_point(&self, i: i32, j: i32) -> (bool, bool, bool) {
        let ((ti, tj), bit) = Self::tile_bit(i, j);
        let m = self.tile_mask(ti, tj, bit);
        (m.fails & bit == 0, m.fine & bit != 0, m.shallow & bit != 0)
    }

    /// Offshore clearance of a cluster centre: the distance to the nearest lattice point with
    /// field land (see [`Self::tile_mask`]), or infinity if there is none within
    /// `D_FULL + TAPER_SEARCH`.
    fn clearance(&self, cx: f64, cz: f64) -> f64 {
        self.nearest_land(cx, cz, D_FULL + TAPER_SEARCH)
    }

    /// The distance from `(cx, cz)` to the nearest land lattice point within `r`, or infinity.
    ///
    /// The lattice points within [`NEAR_SCAN`] are checked one by one, nearest first, so a
    /// candidate on land or right at the coast stops after a sample or two. Past that, tiles are
    /// visited by the distance from the centre to their box of lattice points; once that
    /// distance reaches the nearest land point found so far, no later tile can hold a nearer
    /// one. The result is the exact minimum over all lattice points in range, so it does not
    /// depend on the scan order or on what is cached.
    fn nearest_land(&self, cx: f64, cz: f64, r: f64) -> f64 {
        let l = f64::from(LATTICE);
        let near_r = NEAR_SCAN.min(r);
        let n2 = near_r * near_r;
        let mut near = Vec::new();
        for j in ((cz - near_r) / l).floor() as i32..=((cz + near_r) / l).ceil() as i32 {
            for i in ((cx - near_r) / l).floor() as i32..=((cx + near_r) / l).ceil() as i32 {
                let (dx, dz) = (f64::from(i * LATTICE) - cx, f64::from(j * LATTICE) - cz);
                let d2 = dx * dx + dz * dz;
                if d2 <= n2 {
                    near.push((d2, i, j));
                }
            }
        }
        near.sort_by(|a, b| a.0.total_cmp(&b.0));
        // Every point beyond `NEAR_SCAN` is farther than these, so the first land point is the
        // nearest overall.
        if let Some(&(d2, _, _)) = near.iter().find(|&&(_, i, j)| !self.open_point(i, j).0) {
            return d2.sqrt();
        }
        let r2 = r * r;
        let span = f64::from(TILE_POINTS * LATTICE);
        let lo = |c: f64| ((c - r) / span).floor() as i32;
        let hi = |c: f64| ((c + r) / span).floor() as i32;
        // Distance from `c` to the lattice points `k * TILE_POINTS .. k * TILE_POINTS + 7`.
        let gap = |c: f64, k: i32| {
            let x0 = f64::from(k * TILE_POINTS * LATTICE);
            let x1 = f64::from((k * TILE_POINTS + TILE_POINTS - 1) * LATTICE);
            (x0 - c).max(c - x1).max(0.0)
        };
        let mut tiles = Vec::new();
        for tj in lo(cz)..=hi(cz) {
            let dz = gap(cz, tj);
            for ti in lo(cx)..=hi(cx) {
                let dx = gap(cx, ti);
                let d2 = dx * dx + dz * dz;
                if d2 <= r2 {
                    tiles.push((d2, ti, tj));
                }
            }
        }
        tiles.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut best = f64::INFINITY;
        for (d2, ti, tj) in tiles {
            if d2 >= best {
                break;
            }
            let mut fails = self.tile_fails(ti, tj);
            while fails != 0 {
                let k = fails.trailing_zeros() as i32;
                fails &= fails - 1;
                let (i, j) = (
                    ti * TILE_POINTS + k % TILE_POINTS,
                    tj * TILE_POINTS + k / TILE_POINTS,
                );
                let (dx, dz) = (f64::from(i * LATTICE) - cx, f64::from(j * LATTICE) - cz);
                let p2 = dx * dx + dz * dz;
                if p2 <= r2 && p2 < best {
                    best = p2;
                }
            }
        }
        best.sqrt()
    }

    /// Whether the cluster floats over open ocean: no lattice point within `extent + BUFFER` of
    /// the centre is land in the field or (on the shallow shelf, in chunks with hydro features)
    /// in the hydro layer and, if any of those points lies in the coastal-geometry band or on
    /// the shallow shelf, no land on the fine grid under the islands
    /// ([`Self::footprint_clear`]). Out in the deep ocean (no flagged point) this is exactly the
    /// field lattice test of 3c45fa6.
    fn open_ocean(&self, layout: &Layout) -> bool {
        let r = layout.extent + BUFFER;
        let lo = |c: f64| ((c - r) / f64::from(LATTICE)).floor() as i32;
        let hi = |c: f64| ((c + r) / f64::from(LATTICE)).ceil() as i32;
        let (mut fine, mut shallow) = (false, Vec::new());
        for j in lo(layout.cz)..=hi(layout.cz) {
            for i in lo(layout.cx)..=hi(layout.cx) {
                let (x, z) = (f64::from(i * LATTICE), f64::from(j * LATTICE));
                let (dx, dz) = (x - layout.cx, z - layout.cz);
                if dx * dx + dz * dz <= r * r {
                    let (open, f, s) = self.open_point(i, j);
                    if !open {
                        return false;
                    }
                    fine |= f;
                    if s {
                        shallow.push((i, j));
                    }
                }
            }
        }
        // Cheapest first: field verdicts, then hydro samples, then the fine footprint.
        shallow.iter().all(|&(i, j)| !self.hydro_point_land(i, j))
            && ((!fine && shallow.is_empty()) || self.footprint_clear(layout, fine))
    }

    /// Whether every point of the world-aligned [`FINE`]-block grid within `reach + FINE_MARGIN`
    /// of an island centre, and of the `2 * FINE` grid within `reach + SHORE_MARGIN`, is open
    /// ocean: in the field (if `field`) and, where the hydro layer could make land in a chunk
    /// with hydro features, in the hydro layer. Every island column is within 3 blocks of a
    /// checked point, so no sea stack, islet, bar, levee or delta narrow enough to slip between
    /// lattice points can sit under an island, and outlines keep over `SHORE_MARGIN - FINE * sqrt(2)`
    /// blocks from shore.
    fn footprint_clear(&self, layout: &Layout, field: bool) -> bool {
        let mut chunks: FxHashMap<(i32, i32), bool> = FxHashMap::default();
        let mut point = |x: i32, z: i32| {
            let ch = (x.div_euclid(16), z.div_euclid(16));
            let feature = *chunks
                .entry(ch)
                .or_insert_with(|| self.hydro_chunk(ch.0, ch.1));
            if !field && !feature {
                return true;
            }
            let col = self.field.sample_surface_only(f64::from(x), f64::from(z));
            if col.height > MAX_LATTICE_HEIGHT {
                return false;
            }
            !(feature && Self::hydro_possible(&col) && self.hydro_land(x, z))
        };
        for island in &layout.islands {
            for (step, margin) in [(2 * FINE, SHORE_MARGIN), (FINE, FINE_MARGIN)] {
                let r = island.reach() + margin;
                let f = f64::from(step);
                let (i0, i1) = (
                    ((island.cx - r) / f).floor() as i32,
                    ((island.cx + r) / f).ceil() as i32,
                );
                let (j0, j1) = (
                    ((island.cz - r) / f).floor() as i32,
                    ((island.cz + r) / f).ceil() as i32,
                );
                for j in j0..=j1 {
                    for i in i0..=i1 {
                        let (x, z) = (i * step, j * step);
                        let (dx, dz) = (f64::from(x) - island.cx, f64::from(z) - island.cz);
                        if dx * dx + dz * dz <= r * r && !point(x, z) {
                            return false;
                        }
                    }
                }
            }
        }
        true
    }

    /// Uniform `[0, 1)` from the hash of `salt`, island index `n` and the cell.
    fn h(&self, salt: u64, n: usize, cell: (i32, i32)) -> f64 {
        f64::from(unit(hash3(self.seed, salt, cell.0, n as i32, cell.1)))
    }

    /// A hashed unit vector (rejection sampling in the unit disk; no trigonometry).
    fn direction(&self, salt: u64, n: usize, cell: (i32, i32)) -> (f64, f64) {
        for k in 0..16u64 {
            let a = 2.0 * self.h(salt + (k << 16), n, cell) - 1.0;
            let b = 2.0 * self.h(salt + (k << 16) + 0x8000, n, cell) - 1.0;
            let l2 = a * a + b * b;
            if (0.01..=1.0).contains(&l2) {
                let l = l2.sqrt();
                return (a / l, b / l);
            }
        }
        (1.0, 0.0)
    }

    /// The untapered cluster of a cell from hashes only, or `None` if the cell has none.
    fn layout(&self, cell: (i32, i32)) -> Option<Layout> {
        if self.h(SALT_PRESENT, 0, cell) >= (P_BASE * self.patch(cell)).min(1.0) {
            return None;
        }
        let centre = |k: i32, salt| {
            f64::from(k * CELL + CELL / 2) + JITTER * (2.0 * self.h(salt, 0, cell) - 1.0)
        };
        let (cx, cz) = (centre(cell.0, SALT_JITTER_X), centre(cell.1, SALT_JITTER_Z));

        let primary = self.island(cell, 0, cx, cz, None, 1.0, 1.0);
        let mut islands = vec![primary];
        let mut sats = Vec::new();
        let sat_count = 1 + ((self.h(SALT_SAT_COUNT, 0, cell) * 4.0) as usize).min(3);
        for n in 1..=sat_count {
            let r = 5.0 + 11.0 * self.h(SALT_ISLAND, n, cell);
            let gap = 30.0 * self.h(SALT_ISLAND + 1, n, cell);
            let dist = OUTLINE_K * (primary.radius + r) + GAP + gap;
            // Try a few directions; drop the satellite if every one overlaps an earlier one.
            let placed = (0..6u64).find_map(|k| {
                let dir = self.direction(SALT_PLACE + (k << 24), n, cell);
                let (sx, sz) = (cx + dir.0 * dist, cz + dir.1 * dist);
                Self::clear_of(&islands[1..], sx, sz, r).then_some((dir, sx, sz))
            });
            if let Some((dir, sx, sz)) = placed {
                islands.push(self.island(cell, n, sx, sz, Some((&primary, r)), 1.0, 1.0));
                sats.push(SatPlan { n, r, gap, dir });
            }
        }
        Some(Self::framed(cx, cz, islands, sat_count, sats))
    }

    /// `layout` tapered by `t`, with every radius additionally scaled by `fit` (1 = none).
    ///
    /// Radii scale by `SCALE_FRINGE + (1 - SCALE_FRINGE) t` (primary at least 12, satellites at
    /// least 4), the first `round(n (SATS_FRINGE + (1 - SATS_FRINGE) t))` hashed satellites stay,
    /// keeping their directions with offsets following the scaled radii, and the primary level
    /// drops by up to `FRINGE_DROP` at the fringe. A satellite that would overlap an earlier one
    /// after scaling is dropped. Everything only shrinks towards the centre, so the result stays
    /// inside `layout`'s box.
    fn tapered(&self, cell: (i32, i32), layout: &Layout, t: f64, fit: f64) -> Layout {
        let scale = (SCALE_FRINGE + (1.0 - SCALE_FRINGE) * t) * fit;
        let (cx, cz) = (layout.cx, layout.cz);
        let primary = self.island(cell, 0, cx, cz, None, scale, t);
        let mut islands = vec![primary];
        let keep = (layout.sat_count as f64 * (SATS_FRINGE + (1.0 - SATS_FRINGE) * t)).round();
        for sat in layout.sats.iter().filter(|s| s.n as f64 <= keep) {
            let r = (sat.r * scale).max(MIN_SAT_R).min(sat.r);
            let dist = OUTLINE_K * (primary.radius + r) + GAP + sat.gap * scale.min(1.0);
            let (sx, sz) = (cx + sat.dir.0 * dist, cz + sat.dir.1 * dist);
            if Self::clear_of(&islands[1..], sx, sz, r) {
                islands.push(self.island(cell, sat.n, sx, sz, Some((&primary, r)), 1.0, t));
            }
        }
        Self::framed(cx, cz, islands, layout.sat_count, layout.sats.clone())
    }

    /// Whether a satellite of radius `r` at `(sx, sz)` keeps clear of every island in `others`.
    fn clear_of(others: &[Island], sx: f64, sz: f64, r: f64) -> bool {
        others.iter().all(|o| {
            let (dx, dz) = (o.cx - sx, o.cz - sz);
            let min = OUTLINE_K * (o.radius + r) + GAP;
            dx * dx + dz * dz >= min * min
        })
    }

    /// A layout of `islands` around `(cx, cz)` with its extent and bounding box.
    fn framed(
        cx: f64,
        cz: f64,
        islands: Vec<Island>,
        sat_count: usize,
        sats: Vec<SatPlan>,
    ) -> Layout {
        let mut extent = 0.0f64;
        let mut bbox = [
            f64::INFINITY,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NEG_INFINITY,
        ];
        for i in &islands {
            let reach = i.reach();
            let (dx, dz) = (i.cx - cx, i.cz - cz);
            extent = extent.max((dx * dx + dz * dz).sqrt() + reach);
            // The box also holds the decorations just outside the outlines.
            let r = reach + DECOR_REACH;
            bbox[0] = bbox[0].min(i.cx - r);
            bbox[1] = bbox[1].min(i.cz - r);
            bbox[2] = bbox[2].max(i.cx + r);
            bbox[3] = bbox[3].max(i.cz + r);
        }
        debug_assert!(extent <= CLUSTER_MAX_R);
        Layout {
            cx,
            cz,
            islands,
            extent,
            bbox,
            sat_count,
            sats,
        }
    }

    /// Island `n` of a cell's cluster: the primary (`sat == None`) or a satellite of radius `r`.
    /// A primary's hashed radius is scaled by `scale` (at least 12, never above full size) and,
    /// at taper `t < 1`, its level drops towards the fringe.
    #[allow(clippy::too_many_arguments)]
    fn island(
        &self,
        cell: (i32, i32),
        n: usize,
        cx: f64,
        cz: f64,
        sat: Option<(&Island, f64)>,
        scale: f64,
        t: f64,
    ) -> Island {
        let h = |k: u64| self.h(SALT_ISLAND + k, n, cell);
        let (radius, level, k, taper, style) = match sat {
            None => {
                let u = h(2);
                let full = 20.0 + 45.0 * u * u.sqrt();
                let radius = if scale >= 1.0 {
                    full
                } else {
                    (full * scale).max(MIN_PRIMARY_R)
                };
                let mut level = primary_level(h(3));
                if t < 1.0 {
                    level = (level - (1.0 - t) * FRINGE_DROP).max(LEVEL_MIN);
                }
                let k = 0.8 + 0.4 * h(5);
                let taper = 0.35 + 0.4 * h(6);
                (radius, level, k, taper, IslandStyle::pick(h(7)))
            }
            Some((p, r)) => {
                let level = (p.level - 12.0 + 28.0 * h(3)).max(LEVEL_MIN);
                let k = 0.9 + 0.5 * h(5);
                let taper = 0.75 + 0.1 * h(6);
                let style = if h(7) < 0.7 {
                    p.style
                } else {
                    IslandStyle::pick(h(8))
                };
                (r, level, k, taper, style)
            }
        };
        let depth = (radius * k)
            .min(level - f64::from(MIN_BOTTOM) - 3.0 - 8.0)
            .max(0.0);
        let arch = Archetype::pick(
            self.h(SALT_SHAPE, n, cell),
            sat.is_none() && radius >= LARGE_R,
        );
        let (lo, hi) = match arch {
            Archetype::Ridge => (0.4, 0.6),
            Archetype::Tilted => (0.5, 0.8),
            Archetype::Crescent => (0.55, 0.8),
            Archetype::Split => (0.6, 0.9),
            Archetype::Lobed => (0.75, 1.0),
            Archetype::Blob | Archetype::Mesa => (0.7, 1.0),
        };
        // Small islands stay at least about 5 blocks across.
        let lo = f64::max(lo, (2.5 / radius).min(0.7));
        let aspect = lo + (hi - lo) * h(9);
        let axis = self.direction(SALT_ISLAND + 10, n, cell);
        let (ox, oz) = self.direction(SALT_ISLAND + 11, n, cell);
        let off = 0.25 * radius * h(12);
        let keel_amp = (0.12 * depth).min(8.0);
        let salt = hash3(self.seed, SALT_ISLAND + 13, cell.0, n as i32, cell.1) & !0xff;
        let (dials, off_k) =
            self.dials(cell, n, arch, (radius, aspect, axis), (level, depth, keel_amp));
        let off = off * off_k;
        Island {
            cx,
            cz,
            radius,
            level,
            depth,
            taper,
            aspect,
            axis,
            keel_off: (ox * off, oz * off),
            keel_amp,
            style,
            dials,
            salt,
            primary: sat.is_none(),
        }
    }

    /// The shape dials of island `n` of archetype `arch` (radius, aspect and axis; level, bowl
    /// depth and keel amplitude), and the factor on its keel offset. Every value comes from the
    /// [`SALT_SHAPE`] hashes, so sizes, levels, styles, axes and placement are unchanged.
    #[allow(clippy::too_many_lines)]
    fn dials(
        &self,
        cell: (i32, i32),
        n: usize,
        arch: Archetype,
        (r, aspect, axis): (f64, f64, (f64, f64)),
        (level, depth, keel_amp): (f64, f64, f64),
    ) -> (Dials, f64) {
        let g = |k: u64| self.h(SALT_SHAPE + k, n, cell);
        let sign = |k: u64| if g(k) < 0.5 { -1.0 } else { 1.0 };
        // A secondary dial: 30% of islands get it at 0.3..0.6 strength.
        let extra = |k: u64| if g(k) < 0.3 { 0.3 + 0.3 * g(k + 1) } else { 0.0 };
        // World offset from the centre of normalised local point `(a, c)`.
        let at = |a: f64, c: f64| {
            let (al, ac) = (a * r, c * r * aspect);
            (al * axis.0 - ac * axis.1, al * axis.1 + ac * axis.0)
        };
        let root = |a: f64, c: f64, rr: f64, len: f64| {
            let (x, z) = at(a, c);
            (x, z, rr.max(3.0), len)
        };
        let crown_h = 2.0 + 0.08 * r;
        let mut d = Dials {
            arch,
            warp: 0.05 + 0.07 * g(1),
            noise: 1.0,
            bend: 0.35 * extra(2) * sign(4),
            lobes: [(0.0, 0.0, 0.0, 0.0); 3],
            core: 0.0,
            bite: (0.0, 0.0, 0.0),
            cleft: (1.0, 0.0, 0.0, 0.0),
            tilt: (0.0, 0.0),
            wedge: 0.0,
            spine: if aspect < 0.75 { extra(5) * (0.12 * r).min(10.0) } else { 0.0 },
            caldera: extra(7) * (3.0 + 0.1 * r).min(9.0),
            terrace: if extra(9) > 0.0 { 3.0 } else { 0.0 },
            mesa: 0.0,
            mesa_h: 0.0,
            crown: 1.0,
            roll: 1.0,
            bowl: 1.0,
            flat: 1.0,
            roots: [(0.0, 0.0, 0.0, 0.0); 3],
            inner: 0.0,
            edge: (aspect / 0.7).min(1.0),
        };
        let mut tilt = TILT_MAX * extra(11);
        let rooted = extra(13);
        if rooted > 0.0 {
            let (u, v) = (0.8 * g(15) - 0.4, 0.8 * g(16) - 0.4);
            d.roots[0] = root(u, v, 0.25 * r, rooted * depth);
            d.bowl = 1.0 - 0.4 * rooted;
        }
        let off_k = 1.0 + 1.5 * extra(17);
        match arch {
            Archetype::Blob => d.warp = 0.1 + 0.08 * g(1),
            Archetype::Ridge => {
                d.bend = if g(20) < 0.5 { 0.15 + 0.3 * g(21) } else { 0.0 } * sign(4);
                d.spine = (0.7 + 0.3 * g(22)) * (0.15 * r).min(12.0);
                // Narrow tips break up under the full rim noise.
                d.noise = 0.75;
                d.crown = 0.5;
                d.bowl = 0.7;
                let len = (0.35 + 0.25 * g(23)) * depth;
                let jit = |k: u64| 0.2 * g(k) - 0.1;
                for (k, a) in [-0.55, 0.0, 0.55].into_iter().enumerate() {
                    let a = a + jit(24 + k as u64);
                    let c = d.bend * (a * a - 1.0 / 3.0);
                    let l = if k == 1 && g(27) < 0.5 { 0.0 } else { len * (0.7 + 0.3 * g(28 + k as u64)) };
                    d.roots[k] = root(a, c, (0.25 + 0.1 * g(31)) * r * aspect, l);
                }
            }
            Archetype::Crescent => {
                let side = sign(4);
                d.bend = side * (0.4 + 0.25 * g(20));
                // The bite stops short of the centre.
                let bc = 0.65 + 0.25 * g(22);
                d.bite = (0.3 * g(21) - 0.15, side * bc, bc - 0.15 - 0.1 * g(23));
                d.warp = 0.06 + 0.06 * g(1);
                d.roots[1] = root(0.6 * sign(24), 0.2 * side, 0.25 * r * aspect, 0.4 * depth * g(25));
            }
            Archetype::Lobed => {
                let u = self.direction(SALT_SHAPE + 40, n, cell);
                let three = g(20) < 0.5;
                let base: &[(f64, f64)] = if three {
                    &[(1.0, 0.0), (-0.5, 0.866), (-0.5, -0.866)]
                } else {
                    &[(1.0, 0.0), (-1.0, 0.0)]
                };
                d.core = 0.4;
                d.noise = 0.7;
                d.crown = 0.8;
                d.bowl = 0.65;
                for (k, &(bx, bz)) in base.iter().enumerate() {
                    let k = k as u64;
                    let lr = 0.5 + 0.18 * g(21 + k);
                    let dist = lr - 0.1 - 0.12 * g(24 + k);
                    let (la, lc) = (dist * (bx * u.0 - bz * u.1), dist * (bx * u.1 + bz * u.0));
                    let peak = (0.03 + 0.1 * g(27 + k)) * r;
                    d.lobes[k as usize] = (la, lc, lr, peak);
                    let len = (0.25 + 0.3 * g(30 + k)) * depth;
                    d.roots[k as usize] = root(la, lc, 0.3 * lr * r, len);
                }
            }
            Archetype::Mesa => {
                d.mesa = 0.85 + 0.15 * g(20);
                d.mesa_h = crown_h + 3.0 + 6.0 * g(21);
                d.terrace = if g(22) < 0.7 { (3.0 + 3.0 * g(23)).floor().min(5.0) } else { 0.0 };
                d.roll = 0.3;
                d.caldera = 0.0;
                if g(24) < 0.5 {
                    d.flat = 0.35 + 0.2 * g(25);
                } else {
                    d.bowl = 0.55;
                    let (u, v) = (0.4 * g(26) - 0.2, 0.4 * g(27) - 0.2);
                    d.roots[0] = root(u, v, (0.18 + 0.1 * g(28)) * r, (0.6 + 0.3 * g(29)) * depth);
                }
            }
            Archetype::Tilted => {
                tilt = TILT_MAX * (0.5 + 0.5 * g(20));
                d.wedge = 0.3 + 0.9 * g(21);
                d.crown = 0.6;
            }
            Archetype::Split => {
                // The cleft runs past the centre on one side: a thick and a thin prong.
                let hw = 0.12 + 0.08 * g(23);
                let cc = sign(21) * (hw + 0.15 + 0.12 * g(24));
                d.cleft = (sign(20), cc, -0.35 + 0.45 * g(22), hw);
                d.bowl = 0.75;
                let side = d.cleft.0;
                for (k, c) in [0.5 * (cc - hw - 1.0), 0.5 * (cc + hw + 1.0)].into_iter().enumerate() {
                    let len = (0.25 + 0.25 * g(25 + k as u64)) * depth;
                    d.roots[k] = root(0.55 * side, c, 0.22 * r * aspect, len);
                }
            }
        }
        if tilt > 0.0 {
            let t = self.direction(SALT_SHAPE + 41, n, cell);
            d.tilt = (tilt * t.0, tilt * t.1);
        }
        // Keep the deepest hang above the lowest bottom: scale the new keel terms into the
        // room the bowl, keel and sculpted underside leave.
        let amp = (ROUGH_K * depth).min(ROUGH_MAX);
        let low = level - 3.0 - depth * d.bowl.min(d.flat) - keel_amp - (SCULPT_K + 1.0) * amp;
        let room = (low - SCULPT_PAD - f64::from(MIN_BOTTOM)).max(0.0);
        let longest = d.roots.iter().fold(0.0f64, |m, r| m.max(r.3));
        let need = longest + tilt * OUTLINE_K * r * (1.0 - d.wedge).abs();
        if need > room {
            let k = room / need;
            for root in &mut d.roots {
                root.3 *= k;
            }
            d.tilt = (d.tilt.0 * k, d.tilt.1 * k);
        }
        if matches!(arch, Archetype::Blob | Archetype::Ridge | Archetype::Mesa | Archetype::Tilted) {
            d.inner = (2.0 - OUTLINE_K - 1.42 * d.warp - 0.34 * d.bend.abs()).max(0.0);
        }
        (d, off_k)
    }
}
