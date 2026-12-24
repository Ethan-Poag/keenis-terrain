//! Block placement for the floating islands, and closed top ponds.
//!
//! Every column is layered from its own shape and its four neighbours' shapes alone
//! ([`column_cells`]), so a chunk writes exactly the blocks the whole-world function gives for
//! its columns, in any chunk order.
//!
//! Weathering: exposed faces (a side neighbour does not cover the block, or the block is the
//! underside) get noise-clustered stone, andesite, cobblestone, mossy cobblestone, tuff and
//! deepslate (deepslate and tuff on the low keels and spire tips, terracotta accents on
//! savanna cliffs); interior rock keeps the layering. Moss drapes over the rim in noise patches
//! and spills a block or two down the face; rooted dirt sits under mossy rims. Decorations hang
//! as single chains per column: vine curtains in the air column just outside a face (clinging
//! to it, then hanging on from the vine above), and cave vines, hanging roots or ledge vines
//! under a column's bottom. They are only written into air, top down, and a chain stops at its
//! first blocked or unavailable block, so nothing ever floats.
//!
//! Ponds are planned once per cluster (when the cluster is accepted) and cached with it. A pond
//! sits on a primary island; its water surface is one below the lowest top on the ring just
//! outside it, so it is contained by construction without raising any terrain, and the plan is
//! verified ([`Pond::contained`]) before it is kept: every water block is held by solid ground or
//! more pond water on all four sides and rests on a bed at least 3 thick.
//!
//! Every pond is closed: islands have no outlets and no waterfalls, so no water is ever written
//! below, beside or outside an island's solid ground.
//!
//! Ores: hash-jittered blobs on coarse 3D lattices (one per kind) turn island rock (stone,
//! andesite, tuff, deepslate) into small veins: coal and copper anywhere, iron mostly inside,
//! gold, redstone, lapis and diamond only deep in thick primary cores. Columns around a pond keep
//! their rock. Sugar cane: on some pond islands a few shore columns are notched down to the pond
//! surface, so their top sits beside pond water at the same height (as vanilla sugar cane needs),
//! and get a 1-3 block stalk. The notch stays solid at the water level, so the pond is held as
//! before.

use keenis_terrain::blocks::Block;
use keenis_terrain::hash::{det_cos, det_sin, hash3, unit, value2};

use super::{Cluster, Island, IslandColumn, IslandStyle, Islands, MIN_BOTTOM};
use crate::host::{BlockPalette, ChunkWriter, OreKind, StateId, VineSide};
use crate::smoothstep;

/// Pond plan salts (passed to `Islands::h` with the island index).
const SALT_POND: u64 = 0x200;
/// Block noise salts (passed straight to the hash functions with the islands seed).
const SALT_PATCH: u64 = 0x300;
const SALT_PODZOL: u64 = 0x301;
const SALT_ANDESITE: u64 = 0x302;
const SALT_DITHER: u64 = 0x303;
const SALT_MOSS: u64 = 0x304;
const SALT_WEATHER: u64 = 0x306;
const SALT_ROOTED: u64 = 0x308;
const SALT_HANG: u64 = 0x309;
const SALT_CLUMP: u64 = 0x30a;
const SALT_CURTAIN: u64 = 0x30b;
const SALT_CANE: u64 = 0x30c;
/// Ore vein `k` of [`VEINS`] uses `SALT_ORE + 8 * k + 0..8`.
const SALT_ORE: u64 = 0x310;

/// Probability that a large enough primary island gets a pond.
const P_POND: f64 = 0.35;
/// Smallest primary radius with a pond.
const POND_MIN_R: f64 = 26.0;
/// Hanging-dirt rim: columns with `s = 1 - rho` below this are dirt under the grass.
const RIM_S: f64 = 0.15;
/// Probability that a pond gets sugar cane on its shore.
const P_CANE: f64 = 0.45;
/// Columns within this many blocks of a pond's radius keep their rock (no ores).
const ORE_POND_GAP: f64 = 3.0;
/// Thinnest primary column with deep-core ores, and with exposed iron.
const CORE_THICK: i32 = 12;
const IRON_FACE_THICK: i32 = 10;

/// An ore vein lattice: blobs of `kind` in a share `p` of its `cell`-block cubes, radius
/// `r.0..r.1` stretched along one hashed axis by up to `stretch`. A share `face` of the veins may
/// show on exposed faces; `deep` veins only lie in thick primary cores.
struct Vein {
    kind: OreKind,
    cell: i32,
    p: f64,
    r: (f64, f64),
    stretch: f64,
    face: f64,
    deep: bool,
}

/// The ore veins, rarest first (where veins overlap the rarer one wins).
#[rustfmt::skip]
const VEINS: [Vein; 7] = [
    Vein { kind: OreKind::Diamond, cell: 12, p: 0.3, r: (0.65, 0.85), stretch: 1.3, face: 0.0, deep: true },
    Vein { kind: OreKind::Gold, cell: 10, p: 0.25, r: (0.7, 0.95), stretch: 1.5, face: 0.0, deep: true },
    Vein { kind: OreKind::Redstone, cell: 10, p: 0.25, r: (0.7, 0.95), stretch: 1.5, face: 0.0, deep: true },
    Vein { kind: OreKind::Lapis, cell: 10, p: 0.25, r: (0.7, 0.95), stretch: 1.5, face: 0.0, deep: true },
    Vein { kind: OreKind::Iron, cell: 8, p: 0.6, r: (0.8, 1.05), stretch: 1.7, face: 0.25, deep: false },
    Vein { kind: OreKind::Copper, cell: 8, p: 0.7, r: (0.8, 1.05), stretch: 1.7, face: 1.0, deep: false },
    Vein { kind: OreKind::Coal, cell: 7, p: 0.75, r: (0.8, 1.1), stretch: 1.8, face: 1.0, deep: false },
];

/// The cardinal directions, in the order pond placement tries them.
const CARDINALS: [(i32, i32); 4] = [(1, 0), (0, 1), (-1, 0), (0, -1)];
/// Horizontal neighbours.
const NEIGHBOURS: [(i32, i32); 4] = [(1, 0), (-1, 0), (0, 1), (0, -1)];
/// Side of the column grid `write_chunk` evaluates: the chunk plus a one-block border.
const GRID_W: i32 = super::CHUNK_GRID as i32;

/// A closed pond on one island of a cluster.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Pond {
    /// Index of the island in its cluster.
    pub(super) island: usize,
    /// Centre block.
    pub(super) x: i32,
    pub(super) z: i32,
    /// Squared radius: columns with `dx² + dz² < rp²` are pond columns.
    pub(super) rp2: f64,
    /// Water surface.
    pub(super) level: i32,
    /// Bed depth below the surface at the centre (`1..=3`).
    pub(super) depth: i32,
}

impl Pond {
    /// Bounding half-size of the pond's columns around its centre.
    fn half(&self) -> i32 {
        self.rp2.sqrt().ceil() as i32
    }

    /// `col` of island `n` at `(x, z)` with this pond applied: the solid top lowered to the
    /// paraboloid bed and the water surface set.
    fn apply(&self, n: usize, x: i32, z: i32, mut col: IslandColumn) -> IslandColumn {
        let (dx, dz) = (x - self.x, z - self.z);
        let half = self.half();
        if n != self.island || dx.abs() > half || dz.abs() > half {
            return col;
        }
        let d2 = f64::from(dx * dx + dz * dz);
        if d2 >= self.rp2 {
            return col;
        }
        let depth = (f64::from(self.depth) * (1.0 - d2 / self.rp2))
            .ceil()
            .clamp(1.0, f64::from(self.depth)) as i32;
        col.top = col.top.min(self.level - depth);
        col.water_top = Some(self.level);
        col
    }

    /// Whether every water block of the pond is held by solid ground or more water on all four
    /// sides and rests on solid ground, given island `i` (index `self.island`).
    fn contained(&self, seed: u64, i: &Island) -> bool {
        let half = self.half();
        let at = |x: i32, z: i32| {
            i.column(seed, x, z)
                .map(|c| self.apply(self.island, x, z, c))
        };
        for z in self.z - half..=self.z + half {
            for x in self.x - half..=self.x + half {
                let Some(c) = at(x, z) else {
                    return false;
                };
                if c.water_top.is_none() {
                    continue;
                }
                // The bed stays at least 3 thick; the lowest water block rests on it.
                if c.top - c.bottom < 3 {
                    return false;
                }
                let lowest = c.top + 1;
                for (dx, dz) in NEIGHBOURS {
                    let Some(n) = at(x + dx, z + dz) else {
                        return false;
                    };
                    // Solid from `n.bottom` to `n.top`, water above it up to `n.water_top`.
                    let reach = n.water_top.unwrap_or(n.top);
                    if n.bottom > lowest || reach < self.level {
                        return false;
                    }
                }
            }
        }
        true
    }
}

/// The island column at `(x, z)` in a cluster, with its island's index and ponds applied.
pub(super) fn cluster_column(
    seed: u64,
    cluster: &Cluster,
    x: i32,
    z: i32,
) -> Option<(usize, IslandColumn)> {
    cluster.islands.iter().enumerate().find_map(|(n, i)| {
        let c = i.column(seed, x, z)?;
        let c = cluster.ponds.iter().fold(c, |c, p| p.apply(n, x, z, c));
        Some((n, c))
    })
}

/// A block the island writer places: a Keenis block, or one of the weathering blocks and
/// plants the host provides ([`BlockPalette`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[allow(clippy::redundant_pub_crate)]
pub(crate) enum Cell {
    Block(Block),
    Cobble,
    MossyCobble,
    RootedDirt,
    HangingRoots,
    /// `tip` is `cave_vines`, otherwise the `cave_vines_plant` body.
    CaveVines {
        berries: bool,
        tip: bool,
    },
    /// A vine supported on the given side.
    Vine(VineSide),
    /// An ore in `rock` (stone, andesite, tuff or deepslate, which gives the deepslate variant);
    /// the rock itself when the host has no such ore.
    Ore {
        kind: OreKind,
        rock: Block,
    },
    /// Sugar cane on a pond shore.
    SugarCane,
}

#[allow(clippy::redundant_pub_crate)]
impl Cell {
    /// The host state, or `None` when the host has no such block.
    pub(crate) fn id(self, p: &impl BlockPalette) -> Option<StateId> {
        Some(match self {
            Self::Block(Block::Water) => p.water(0),
            Self::Block(b) => p.state(b),
            Self::Cobble => p.cobblestone(),
            Self::MossyCobble => p.mossy_cobblestone(),
            Self::RootedDirt => p.rooted_dirt(),
            Self::HangingRoots => return p.hanging_roots(),
            Self::CaveVines { berries, tip } => return p.cave_vines(berries, tip),
            Self::Vine(side) => return p.vine(side),
            Self::Ore { kind, rock } => p
                .ore(kind, rock == Block::Deepslate)
                .unwrap_or_else(|| p.state(rock)),
            Self::SugarCane => return p.sugar_cane(),
        })
    }

    /// Whether this is a decoration of the column's chain (a hanging plant, or sugar cane): it
    /// is only written while every block before it was.
    pub(crate) const fn hangs(self) -> bool {
        matches!(
            self,
            Self::HangingRoots | Self::CaveVines { .. } | Self::Vine(_) | Self::SugarCane
        )
    }
}

/// Per-style weathering and vegetation.
struct Tune {
    /// Share of rim columns with a moss drape.
    moss: f64,
    /// Moss drapes cover rim columns with `s` below this.
    moss_s: f64,
    /// Cobble patch share of exposed upper rock, and the mossy share of those.
    cobble: f64,
    mossy: f64,
    /// Chance of a vine curtain on an outside face column, and its length range.
    curtain: f64,
    vine_len: (i32, i32),
    /// Chances of cave vines, hanging roots and ledge vines under a column, cave vine length
    /// and glow berry chance.
    cave: f64,
    cave_len: i32,
    berries: f64,
    roots: f64,
    ledge: f64,
    terracotta: bool,
}

impl Tune {
    const fn of(style: IslandStyle) -> Self {
        match style {
            IslandStyle::Jungle => Self {
                moss: 0.8,
                moss_s: 0.3,
                cobble: 0.55,
                mossy: 0.85,
                curtain: 0.55,
                vine_len: (3, 10),
                cave: 0.22,
                cave_len: 6,
                berries: 0.35,
                roots: 0.2,
                ledge: 0.25,
                terracotta: false,
            },
            IslandStyle::Forest | IslandStyle::Meadow | IslandStyle::Cherry => Self {
                moss: 0.5,
                moss_s: 0.22,
                cobble: 0.45,
                mossy: 0.5,
                curtain: 0.3,
                vine_len: (2, 7),
                cave: 0.08,
                cave_len: 4,
                berries: 0.12,
                roots: 0.22,
                ledge: 0.12,
                terracotta: false,
            },
            IslandStyle::Plains => Self {
                moss: 0.28,
                moss_s: 0.16,
                cobble: 0.45,
                mossy: 0.25,
                curtain: 0.14,
                vine_len: (2, 5),
                cave: 0.04,
                cave_len: 3,
                berries: 0.08,
                roots: 0.14,
                ledge: 0.06,
                terracotta: false,
            },
            IslandStyle::Savanna => Self {
                moss: 0.05,
                moss_s: 0.12,
                cobble: 0.5,
                mossy: 0.05,
                curtain: 0.03,
                vine_len: (2, 3),
                cave: 0.0,
                cave_len: 1,
                berries: 0.0,
                roots: 0.05,
                ledge: 0.0,
                terracotta: true,
            },
        }
    }
}

/// The columns around a block: its own (with its island and its cluster's ponds) and its four
/// [`NEIGHBOURS`]'.
#[derive(Clone, Copy)]
pub(super) struct Around<'a> {
    pub(super) here: Option<(&'a Island, &'a [Pond], IslandColumn)>,
    pub(super) nb: [Option<IslandColumn>; 4],
}

/// The column at `(x, z)` among `clusters` (highest priority first), with its island and its
/// cluster's ponds.
#[cfg(test)]
fn look(
    seed: u64,
    clusters: &[std::sync::Arc<Cluster>],
    x: i32,
    z: i32,
) -> Option<(&Island, &[Pond], IslandColumn)> {
    clusters
        .iter()
        .find_map(|cl| cluster_column(seed, cl, x, z).map(|(n, c)| (&cl.islands[n], &*cl.ponds, c)))
}

/// A column found among a chunk's clusters: its island, its cluster's ponds and the column.
pub(super) type Hit<'a> = (&'a Island, &'a [Pond], IslandColumn);

/// `look` at every column of chunk `(cx, cz)` and its one-block border, row by row
/// (`grid[gz * GRID_W + gx]` is block `(cx * 16 + gx - 1, cz * 16 + gz - 1)`).
///
/// Clusters are taken in priority order and each only fills the still-empty grid columns inside
/// its box (grown by a block for safety): a cluster has no column outside its box, so every
/// grid column gets exactly what `look` finds there.
pub(super) fn chunk_grid<'a>(
    seed: u64,
    clusters: &'a [std::sync::Arc<Cluster>],
    cx: i32,
    cz: i32,
) -> Vec<Option<Hit<'a>>> {
    let (gx0, gz0) = (cx * 16 - 1, cz * 16 - 1);
    let mut grid = vec![None; (GRID_W * GRID_W) as usize];
    for cl in clusters {
        let [bx0, bz0, bx1, bz1] = cl.layout.bbox;
        let span = |lo: f64, hi: f64, g0: i32| {
            let a = (lo.floor() as i32 - 2 - g0).max(0);
            let b = (hi.ceil() as i32 + 1 - g0).min(GRID_W - 1);
            a..=b
        };
        let xs = span(bx0, bx1, gx0);
        for gz in span(bz0, bz1, gz0) {
            for gx in xs.clone() {
                let k = (gz * GRID_W + gx) as usize;
                if grid[k].is_some() {
                    continue;
                }
                grid[k] = cluster_column(seed, cl, gx0 + gx, gz0 + gz)
                    .map(|(n, c)| (&cl.islands[n], &*cl.ponds, c));
            }
        }
    }
    grid
}

/// Whether some side neighbour leaves the block at height `y` open (no solid or pond water).
fn side_open(nb: &[Option<IslandColumn>; 4], y: i32) -> bool {
    nb.iter()
        .any(|n| n.is_none_or(|n| y < n.bottom || y > n.water_top.unwrap_or(n.top)))
}

/// Uniform `[0, 1)` hash of a block and salt.
fn hu(seed: u64, salt: u64, x: i32, y: i32, z: i32) -> f64 {
    f64::from(unit(hash3(seed, salt, x, y, z)))
}

/// Clustering of decorations: `[0, 1]`, about 6-block patches.
fn clump(seed: u64, x: i32, z: i32) -> f64 {
    let v = f64::from(value2(
        seed,
        SALT_CLUMP,
        f64::from(x) / 6.0,
        f64::from(z) / 6.0,
    ));
    (0.5 + 0.9 * v).clamp(0.0, 1.0)
}

/// Whether the rim column at `(x, z)` wears a moss drape: two-octave noise patches.
fn mossy(seed: u64, tune: &Tune, x: i32, z: i32) -> bool {
    let (fx, fz) = (f64::from(x), f64::from(z));
    let v = 0.7 * f64::from(value2(seed, SALT_MOSS, fx / 7.0, fz / 7.0))
        + 0.3 * f64::from(value2(seed, SALT_MOSS + 1, fx / 3.0, fz / 3.0));
    v > 0.45 - 1.1 * tune.moss
}

/// Every block of the column at `(x, z)`, given the columns around it: the island's solid run
/// bottom to top (and pond water above it), sugar cane on it (only if `cane`: the host has
/// sugar cane), then its hanging chain top down. A column outside every island gets at most a
/// vine curtain on a neighbouring face.
pub(super) fn column_cells(
    seed: u64,
    x: i32,
    z: i32,
    around: &Around,
    cane: bool,
    out: &mut Vec<(i32, Cell)>,
) {
    let Some((island, ponds, dry)) = around.here else {
        return curtain(seed, x, z, &around.nb, out);
    };
    let ores = ponds.iter().all(|p| {
        let r = p.rp2.sqrt() + ORE_POND_GAP;
        f64::from((x - p.x).pow(2) + (z - p.z).pow(2)) >= r * r
    });
    let start = out.len();
    let mut col = dry;
    let stalk = cane
        .then(|| cane_spot(seed, x, z, ponds, &col, &around.nb))
        .flatten();
    if let Some((level, _)) = stalk {
        col.top = level;
    }
    solid_cells(seed, island, x, z, &col, &around.nb, ores, out);
    if let Some((level, len)) = stalk {
        // Every surface block a dry column gets supports sugar cane; checked all the same.
        let support = matches!(
            out.last(),
            Some((
                _,
                Cell::Block(
                    Block::GrassBlock
                        | Block::Dirt
                        | Block::CoarseDirt
                        | Block::Podzol
                        | Block::MossBlock
                        | Block::Sand
                ) | Cell::RootedDirt
            ))
        );
        if support {
            out.extend((level + 1..=level + len).map(|y| (y, Cell::SugarCane)));
        } else {
            out.truncate(start);
            col = dry;
            solid_cells(seed, island, x, z, &col, &around.nb, ores, out);
        }
    }
    let bottom_cell = out[start].1;
    hang_under(seed, x, z, &col, bottom_cell, &around.nb, out);
}

/// The sugar cane on dry column `col` at `(x, z)`, if it is a cane spot of one of `ponds`: the
/// pond level its top is lowered to and the stalk height (`1..=3`). A pond gets cane with
/// probability [`P_CANE`], on 1-4 shore columns: the first column outside the pond along a hashed
/// ray from its centre (stepped so the column before it is a cardinal neighbour in the pond). The
/// spot must border the pond's water and stand above its level.
fn cane_spot(
    seed: u64,
    x: i32,
    z: i32,
    ponds: &[Pond],
    col: &IslandColumn,
    nb: &[Option<IslandColumn>; 4],
) -> Option<(i32, i32)> {
    if col.water_top.is_some() {
        return None;
    }
    ponds.iter().find_map(|p| {
        let shore = nb
            .iter()
            .any(|n| n.is_some_and(|n| n.water_top == Some(p.level)));
        if !shore || col.top <= p.level || col.bottom >= p.level {
            return None;
        }
        let h = |k: u64| hu(seed, SALT_CANE + k, p.x, p.level, p.z);
        if h(0) >= P_CANE {
            return None;
        }
        let stalks = 1 + ((4.0 * h(1)) as i32).min(3);
        let spot = (x - p.x, z - p.z);
        (0..stalks).find_map(|j| {
            let a = std::f64::consts::TAU * (f64::from(j) + h(2)) / f64::from(stalks);
            (shore_column(p.rp2, a as f32) == spot).then(|| {
                let len = 1 + ((3.0 * hu(seed, SALT_CANE + 3, x, j, z)) as i32).min(2);
                (p.level, len)
            })
        })
    })
}

/// The first column (offset from the pond centre) with `dx² + dz² >= rp2` on a 4-connected walk
/// along the ray at angle `a` from the centre.
fn shore_column(rp2: f64, a: f32) -> (i32, i32) {
    let (ux, uz) = (f64::from(det_cos(a)), f64::from(det_sin(a)));
    let (mut cx, mut cz) = (0, 0);
    let mut t = 0.0;
    loop {
        t += 0.1;
        let (ox, oz) = ((t * ux).round() as i32, (t * uz).round() as i32);
        for step in [(ox, cz), (ox, oz)] {
            if step != (cx, cz) {
                (cx, cz) = step;
                if f64::from(cx * cx + cz * cz) >= rp2 {
                    return step;
                }
            }
        }
    }
}

/// The solid run (and pond water) of an island column, weathered where exposed, with ore veins
/// in its rock if `ores`.
#[allow(clippy::too_many_arguments)]
fn solid_cells(
    seed: u64,
    island: &Island,
    x: i32,
    z: i32,
    col: &IslandColumn,
    nb: &[Option<IslandColumn>; 4],
    ores: bool,
    out: &mut Vec<(i32, Cell)>,
) {
    let s = (1.0 - island.rho(seed, x, z)).max(0.0);
    let (t, b) = (col.top, col.bottom);
    let span = f64::from((t - b).max(1));
    let dirt = 2 + (2.0 * smoothstep(0.1, 0.6, s)).round() as i32;
    let tune = Tune::of(col.style);
    let pond = col.water_top.is_some();
    let rim = s < tune.moss_s;
    let moss = !pond && (rim || side_open(nb, t)) && mossy(seed, &tune, x, z);
    let spill = 1 + i32::from(hu(seed, SALT_MOSS, x, 0, z) < 0.5);
    let surface = if pond {
        Cell::Block(Block::Dirt)
    } else if moss {
        Cell::Block(Block::MossBlock)
    } else {
        Cell::Block(top_block(seed, col.style, x, z))
    };
    for y in b..=t {
        let d = t - y;
        let open = y == b || side_open(nb, y);
        let cell = if d == 0 {
            surface
        } else if open && moss && d <= spill {
            Cell::Block(Block::MossBlock)
        } else if d <= dirt || s < RIM_S {
            let rooted = open
                && (if moss { 0.55 } else { 0.12 }) > hu(seed, SALT_ROOTED, x, y, z);
            if rooted { Cell::RootedDirt } else { Cell::Block(Block::Dirt) }
        } else {
            let h = f64::from(y - b) / span;
            let cell = if open {
                weathered(seed, &tune, x, y, z, h, moss)
            } else {
                Cell::Block(rock(seed, x, y, z, h))
            };
            match cell {
                Cell::Block(
                    rock @ (Block::Stone | Block::Andesite | Block::Tuff | Block::Deepslate),
                ) if ores => {
                    let thick = t - b + 1;
                    let core =
                        island.primary && thick >= CORE_THICK && d >= 3 && y - b >= 2 && !open;
                    let face = !open || thick >= IRON_FACE_THICK;
                    ore(seed, x, y, z, open, core, face)
                        .map_or(cell, |kind| Cell::Ore { kind, rock })
                }
                _ => cell,
            }
        };
        out.push((y, cell));
    }
    out.extend((t + 1..=col.water_top.unwrap_or(t)).map(|y| (y, Cell::Block(Block::Water))));
}

/// The ore at rock block `(x, y, z)`, if a vein covers it: `open` if the block is exposed,
/// `core` if it is deep in a thick primary core, `face` if exposed iron may show there.
fn ore(seed: u64, x: i32, y: i32, z: i32, open: bool, core: bool, face: bool) -> Option<OreKind> {
    let p = [x, y, z].map(|v| f64::from(v) + 0.5);
    VEINS.iter().zip(0u64..).find_map(|(v, k)| {
        if (v.deep && !core) || (v.kind == OreKind::Iron && !face) {
            return None;
        }
        let c = [x, y, z].map(|q| q.div_euclid(v.cell));
        let h = |j: u64| hu(seed, SALT_ORE + 8 * k + j, c[0], c[1], c[2]);
        if h(0) >= v.p || (open && h(1) >= v.face) {
            return None;
        }
        // A blob kept inside its cube, so only the block's own cube can cover it.
        let r = v.r.0 + (v.r.1 - v.r.0) * h(2);
        let axis = (3.0 * h(3)) as usize;
        let stretch = 1.0 + (v.stretch - 1.0) * h(4);
        let margin = v.r.1 * v.stretch;
        let span = f64::from(v.cell) - 2.0 * margin;
        let mut d2 = 0.0;
        let mut inside = true;
        for i in 0..3 {
            let centre = f64::from(c[i] * v.cell) + margin + span * h(5 + i as u64);
            let ri = if i == axis { r * stretch } else { r };
            d2 += ((p[i] - centre) / ri).powi(2);
            inside &= (p[i] - centre).abs() <= 0.5;
        }
        (d2 < 1.0 || inside).then_some(v.kind)
    })
}

/// An exposed rock face block at height fraction `h`: noise-clustered (5 and 7 block patches,
/// leaning through the rock) weathering by band.
fn weathered(seed: u64, tune: &Tune, x: i32, y: i32, z: i32, h: f64, wet: bool) -> Cell {
    let (fx, fy, fz) = (f64::from(x), f64::from(y), f64::from(z));
    let n = f64::from(value2(
        seed,
        SALT_WEATHER,
        (fx + 0.5 * fy) / 5.0,
        (fz - 0.3 * fy) / 5.0,
    ));
    let m = f64::from(value2(
        seed,
        SALT_WEATHER + 1,
        (fx - 0.4 * fy) / 7.0,
        (fz + 0.6 * fy) / 7.0,
    ));
    let cobble = |mossy: f64| {
        if m < 2.0 * mossy - 1.0 + if wet { 0.4 } else { 0.0 } {
            Cell::MossyCobble
        } else {
            Cell::Cobble
        }
    };
    if h < 0.2 {
        // Low keels and spire tips.
        return Cell::Block(if n > 0.3 { Block::Tuff } else { Block::Deepslate });
    }
    if h < 0.45 {
        return if n > 0.3 {
            Cell::Block(Block::Tuff)
        } else if n < -0.35 {
            cobble(tune.mossy * 0.6)
        } else if m > 0.15 {
            Cell::Block(Block::Deepslate)
        } else {
            Cell::Block(Block::Stone)
        };
    }
    if tune.terracotta && m > 0.3 {
        // Wind-cut terracotta bands on savanna cliffs.
        return Cell::Block(match y.rem_euclid(7) {
            0 | 1 => Block::OrangeTerracotta,
            2 => Block::WhiteTerracotta,
            3 | 4 => Block::Terracotta,
            _ => Block::BrownTerracotta,
        });
    }
    if n > 0.45 - tune.cobble {
        cobble(tune.mossy)
    } else if n < -0.35 {
        Cell::Block(Block::Andesite)
    } else if m > 0.4 {
        Cell::Block(Block::Tuff)
    } else {
        Cell::Block(Block::Stone)
    }
}

/// The hanging chain under an island column's bottom block `bottom_cell` (at `col.bottom`):
/// hanging roots under dirt, cave vines under rock and moss, or a vine clinging to a deeper
/// neighbour's face under a ledge step.
fn hang_under(
    seed: u64,
    x: i32,
    z: i32,
    col: &IslandColumn,
    bottom_cell: Cell,
    nb: &[Option<IslandColumn>; 4],
    out: &mut Vec<(i32, Cell)>,
) {
    let y0 = col.bottom - 1;
    if y0 < MIN_BOTTOM {
        return;
    }
    let tune = Tune::of(col.style);
    let r = hu(seed, SALT_HANG, x, col.bottom, z) / clump(seed, x, z).max(1e-3);
    let soil = matches!(
        bottom_cell,
        Cell::RootedDirt | Cell::Block(Block::Dirt | Block::MossBlock)
    );
    if soil && r < tune.roots * if bottom_cell == Cell::RootedDirt { 2.5 } else { 1.0 } {
        out.push((y0, Cell::HangingRoots));
        return;
    }
    if !soil && r < tune.cave {
        let len = 1 + (hu(seed, SALT_HANG + 1, x, 0, z) * f64::from(tune.cave_len)) as i32;
        let low = (y0 - len + 1).max(MIN_BOTTOM);
        for y in (low..=y0).rev() {
            let berries = hu(seed, SALT_HANG + 2, x, y, z) < tune.berries;
            out.push((y, Cell::CaveVines { berries, tip: y == low }));
        }
        return;
    }
    // A ledge step: a deeper neighbour's face beside the block under the bottom.
    if r < tune.cave + tune.ledge {
        let k0 = (hu(seed, SALT_HANG + 3, x, 0, z) * 4.0) as usize;
        for k in 0..4 {
            let k = (k0 + k) % 4;
            if let Some(n) = nb[k]
                && n.bottom <= y0
                && y0 <= n.top
            {
                let (lo, hi) = tune.vine_len;
                let len = lo + (hu(seed, SALT_HANG + 4, x, 0, z) * f64::from(hi - lo + 1)) as i32;
                push_vine(y0, len, side(k), out);
                return;
            }
        }
    }
}

/// The vine side facing neighbour `k` of [`NEIGHBOURS`].
const fn side(k: usize) -> VineSide {
    match k {
        0 => VineSide::East,
        1 => VineSide::West,
        2 => VineSide::South,
        _ => VineSide::North,
    }
}

/// A vine chain from `y0` down `len` blocks (never into the sea gap).
fn push_vine(y0: i32, len: i32, side: VineSide, out: &mut Vec<(i32, Cell)>) {
    let low = (y0 - len + 1).max(MIN_BOTTOM);
    out.extend((low..=y0).rev().map(|y| (y, Cell::Vine(side))));
}

/// A vine curtain in the air column at `(x, z)` just outside an island face: it clings to the
/// face from just under the lip and hangs on below it, `vine_len` blocks (now and then longer).
fn curtain(seed: u64, x: i32, z: i32, nb: &[Option<IslandColumn>; 4], out: &mut Vec<(i32, Cell)>) {
    let k0 = (hu(seed, SALT_CURTAIN, x, 0, z) * 4.0) as usize;
    let Some((k, n)) = (0..4).find_map(|k| {
        let k = (k0 + k) % 4;
        nb[k].map(|n| (k, n))
    }) else {
        return;
    };
    let tune = Tune::of(n.style);
    let c = clump(seed, x, z);
    if hu(seed, SALT_CURTAIN + 1, x, 0, z) >= tune.curtain * c * c * 2.0 {
        return;
    }
    let (lo, hi) = tune.vine_len;
    let u = hu(seed, SALT_CURTAIN + 2, x, 0, z);
    let mut len = lo + (u * u * f64::from(hi - lo + 1)) as i32;
    if hu(seed, SALT_CURTAIN + 3, x, 0, z) < 0.15 {
        len += hi / 2;
    }
    let y0 = n.top - i32::from(hu(seed, SALT_CURTAIN + 4, x, 0, z) < 0.5);
    push_vine(y0.max(n.bottom), len, side(k), out);
}

/// The grass layer of a style, with its patches.
fn top_block(seed: u64, style: IslandStyle, x: i32, z: i32) -> Block {
    let patch = || {
        f64::from(value2(
            seed,
            SALT_PATCH,
            f64::from(x) / 5.0,
            f64::from(z) / 5.0,
        ))
    };
    match style {
        IslandStyle::Jungle => {
            let v = patch();
            if v > 0.4 {
                Block::Podzol
            } else if v < -0.45 {
                Block::MossBlock
            } else {
                Block::GrassBlock
            }
        }
        IslandStyle::Savanna if patch() > 0.3 => Block::CoarseDirt,
        // About 5% podzol, in 2x2 specks.
        IslandStyle::Forest
            if unit(hash3(
                seed,
                SALT_PODZOL,
                x.div_euclid(2),
                0,
                z.div_euclid(2),
            )) < 0.05 =>
        {
            Block::Podzol
        }
        _ => Block::GrassBlock,
    }
}

/// The rock at height fraction `h = (y - b) / (t - b)` of a column.
fn rock(seed: u64, x: i32, y: i32, z: i32, h: f64) -> Block {
    if h >= 0.5 {
        // Andesite blotches: 2D value noise sheared with `y`, so they lean through the rock.
        let (fy, fx, fz) = (f64::from(y), f64::from(x), f64::from(z));
        let v = value2(
            seed,
            SALT_ANDESITE,
            (fx + 0.6 * fy) / 6.0,
            (fz - 0.4 * fy) / 6.0,
        );
        if v > 0.45 {
            Block::Andesite
        } else {
            Block::Stone
        }
    } else if h >= 0.35 {
        let u = f64::from(unit(hash3(seed, SALT_DITHER, x, y, z)));
        if u < 0.25 {
            Block::Tuff
        } else if (u - 0.25) / 0.75 < (h - 0.35) / 0.15 {
            Block::Stone
        } else {
            Block::Deepslate
        }
    } else {
        Block::Deepslate
    }
}

impl Islands {
    /// The ponds of a newly accepted cluster: at most one per primary island of radius at least
    /// [`POND_MIN_R`], with probability [`P_POND`].
    pub(super) fn plan_ponds(
        &self,
        cell: (i32, i32),
        islands: &[Island],
    ) -> std::sync::Arc<[Pond]> {
        islands
            .iter()
            .enumerate()
            .filter(|(_, i)| i.primary && i.radius >= POND_MIN_R)
            .filter_map(|(n, i)| self.plan_pond(cell, n, i))
            .collect()
    }

    fn plan_pond(&self, cell: (i32, i32), n: usize, i: &Island) -> Option<Pond> {
        let h = |k: u64| self.h(SALT_POND + k, n, cell);
        if h(0) >= P_POND {
            return None;
        }
        let rp = 3.0 + 4.0 * h(1);
        let dist = i.radius * (0.45 + 0.15 * h(2));
        let depth = 1 + ((3.0 * h(3)) as i32).min(2);
        let first = ((4.0 * h(4)) as usize).min(3);
        // The shape's own site first (a lobe, caldera, plateau, saddle or high side), then the
        // hashed cardinal direction, the others, and the same again nearer the centre.
        let cardinals = [dist, 0.3 * i.radius].into_iter().flat_map(|d| {
            (0..4).map(move |k| {
                let (dx, dz) = CARDINALS[(first + k) % 4];
                (i.cx + f64::from(dx) * d, i.cz + f64::from(dz) * d)
            })
        });
        i.pond_site()
            .into_iter()
            .chain(cardinals)
            .find_map(|(x, z)| self.try_pond(n, i, x.floor() as i32, z.floor() as i32, rp, depth))
    }

    /// A pond of radius `rp` centred on block `(px, pz)` of island `i` (index `n`), if it fits,
    /// its ring of shore tops spreads at most 3 (no deep pit walls on steep tops) and it holds
    /// its water.
    fn try_pond(&self, n: usize, i: &Island, px: i32, pz: i32, rp: f64, depth: i32) -> Option<Pond> {
        let seed = self.seed;
        let rp2 = rp * rp;
        let ring = rp + 1.5;
        let ring2 = ring * ring;
        let r = ring.ceil() as i32;
        // Lowest top on the ring just outside the pond (it holds every pond neighbour).
        let (mut low, mut high) = (i32::MAX, i32::MIN);
        for oz in -r..=r {
            for ox in -r..=r {
                let d2 = f64::from(ox * ox + oz * oz);
                if d2 >= rp2 && d2 < ring2 {
                    let top = i.column(seed, px + ox, pz + oz)?.top;
                    low = low.min(top);
                    high = high.max(top);
                }
            }
        }
        if high - low > 3 {
            return None;
        }
        let pond = Pond {
            island: n,
            x: px,
            z: pz,
            rp2,
            level: low - 1,
            depth,
        };
        pond.contained(seed, i).then_some(pond)
    }

    /// The cells of block column `(x, z)` (ponds applied, decorations included), straight from
    /// the shapes around it: the whole-area reference of the chunk writer.
    /// `cane` is whether the host has sugar cane.
    #[cfg(test)]
    pub(super) fn stack_at(&self, x: i32, z: i32, cane: bool) -> Vec<(i32, Cell)> {
        let clusters = self.chunk_clusters_shared(x.div_euclid(16), z.div_euclid(16));
        let look = |x: i32, z: i32| look(self.seed, &clusters, x, z);
        let around = Around {
            here: look(x, z),
            nb: NEIGHBOURS.map(|(dx, dz)| look(x + dx, z + dz).map(|h| h.2)),
        };
        let mut out = Vec::new();
        column_cells(self.seed, x, z, &around, cane, &mut out);
        out
    }

    /// The planned ponds of the kept clusters chunk `(cx, cz)` touches.
    #[cfg(test)]
    pub(super) fn chunk_ponds(&self, cx: i32, cz: i32) -> Vec<Pond> {
        self.chunk_clusters_shared(cx, cz)
            .iter()
            .flat_map(|c| c.ponds.iter().copied())
            .collect()
    }

    /// Writes the island blocks of the chunk into `chunk`, only into blocks that are currently
    /// air (never over water or any solid). Hanging chains are written top down and stop at
    /// their first block that is not air (or that the host has no state for). Returns whether
    /// anything was written.
    pub fn write_chunk(&self, chunk: &mut impl ChunkWriter, palette: &impl BlockPalette) -> bool {
        let _stage_timer = keenis_terrain::stage_timers::scope(
            keenis_terrain::stage_timers::Stage::IslandsWriteChunk,
        );
        let (cx, cz) = (chunk.chunk_x(), chunk.chunk_z());
        // Same rejection as `chunk()` (boxes grown by the decoration reach), plus the ponds.
        let clusters = self.chunk_clusters_shared(cx, cz);
        if clusters.is_empty() {
            return false;
        }
        // The columns of the chunk and a one-block border (kept clusters never overlap;
        // priority order makes every column single-valued regardless), the same grid
        // `chunk_columns` hands out.
        let grid = chunk_grid(self.seed, &clusters, cx, cz);
        let at = |lx: i32, lz: i32| grid[((lz + 1) * GRID_W + lx + 1) as usize];
        let (min_y, height) = (chunk.min_y(), chunk.height());
        let mut wrote = false;
        let mut cells = Vec::new();
        let cane = palette.sugar_cane().is_some();
        for lz in 0..16 {
            for lx in 0..16 {
                let around = Around {
                    here: at(lx, lz),
                    nb: NEIGHBOURS.map(|(dx, dz)| at(lx + dx, lz + dz).map(|h| h.2)),
                };
                if around.here.is_none() && around.nb.iter().all(Option::is_none) {
                    continue;
                }
                let (x, z) = (cx * 16 + lx, cz * 16 + lz);
                cells.clear();
                column_cells(self.seed, x, z, &around, cane, &mut cells);
                let mut chain = true;
                for &(y, cell) in &cells {
                    let hangs = cell.hangs();
                    if hangs && !chain {
                        break;
                    }
                    let ly = y - min_y;
                    let cur = (0..height).contains(&ly).then(|| chunk.get(lx, ly, lz));
                    let free = cur.is_some_and(|c| !palette.is_solid(c) && !palette.is_water(c));
                    let id = cell.id(palette);
                    match id {
                        Some(id) if free => {
                            chunk.set(lx, y, lz, id);
                            wrote = true;
                        }
                        _ => chain = false,
                    }
                }
            }
        }
        wrote
    }
}
