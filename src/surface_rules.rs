// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ethan Poag.
//! The column top block: the Keenis pack's material rule followed by vanilla's
//! `minecraft:overworld` floor rule, as straight-line Rust.
//!
//! The server and the client far view both call [`SurfaceRules::top_block`] with the same
//! inputs, so the far terrain shows the block the real chunk will have. All noise is
//! [`fbm2`](crate::hash::fbm2) keyed from the terrain sub-seed the client receives in the
//! handshake (never the world seed), so it is an approximation of vanilla's noise in scale and
//! range, not in value.
//!
//! The branch order mirrors `assets/datapack/data/minecraft/worldgen/material_rule/overworld/
//! surface.json`; each branch is commented with the JSON file it comes from.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::cast_lossless,
    clippy::cast_possible_wrap,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::too_many_lines,
    clippy::too_many_arguments,
    clippy::match_same_arms,
    clippy::float_cmp
)]

use crate::blocks::{Biome, Block};
use crate::hash::{fbm2, hash3, mix64, unit};
use crate::hydro::HydroColumn;
use crate::strata::{StrataChunkLattice, StrataColumnCursor, strata_block};

/// Label of the surface seed ("SURFACE1").
pub const SURFACE_LABEL: u64 = 0x5355_5246_4143_4531;

pub const SALT_SURFACE: u64 = 0x1000;
pub const SALT_SWAMP: u64 = 0x1010;
pub const SALT_PACKED_ICE: u64 = 0x1020;
pub const SALT_ICE: u64 = 0x1030;
pub const SALT_POWDER: u64 = 0x1040;
pub const SALT_CALCITE: u64 = 0x1050;
pub const SALT_GRAVEL: u64 = 0x1060;
pub const SALT_SMALL_PATCH: u64 = 0x1070;
/// Keenis `snow_patch`.
pub const SALT_PATCH: u64 = 0x1080;
pub const SALT_BAND_OFFSET: u64 = 0x1090;
pub const SALT_RUN: u64 = 0x10a0;
pub const SALT_VEIN: u64 = 0x10b0;
pub const SALT_DISK: u64 = 0x10c0;
pub const SALT_BAND_GEN: u64 = 0x10d0;

/// Settings of one [`fbm2`] noise.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NoiseSpec {
    pub salt: u64,
    pub base_octave: i32,
    pub octaves: u32,
    pub amp: f32,
}

const fn spec(salt: u64, base_octave: i32, octaves: u32, amp: f32) -> NoiseSpec {
    NoiseSpec {
        salt,
        base_octave,
        octaves,
        amp,
    }
}

pub const NOISE_SURFACE: NoiseSpec = spec(SALT_SURFACE, -6, 3, 1.0);
pub const NOISE_SWAMP: NoiseSpec = spec(SALT_SWAMP, -2, 1, 1.0);
pub const NOISE_PACKED_ICE: NoiseSpec = spec(SALT_PACKED_ICE, -7, 4, 1.0);
pub const NOISE_ICE: NoiseSpec = spec(SALT_ICE, -4, 4, 1.0);
pub const NOISE_POWDER: NoiseSpec = spec(SALT_POWDER, -6, 4, 1.0);
pub const NOISE_CALCITE: NoiseSpec = spec(SALT_CALCITE, -9, 4, 1.0);
pub const NOISE_GRAVEL: NoiseSpec = spec(SALT_GRAVEL, -8, 4, 1.0);
pub const NOISE_SMALL_PATCH: NoiseSpec = spec(SALT_SMALL_PATCH, -3, 1, 3.0);
pub const NOISE_BAND_OFFSET: NoiseSpec = spec(SALT_BAND_OFFSET, -8, 1, 1.0);
pub const NOISE_PATCH: NoiseSpec = spec(SALT_PATCH, -5, 2, 1.0);

/// Every noise, for the parity hash.
pub const NOISES: [NoiseSpec; 10] = [
    NOISE_SURFACE,
    NOISE_SWAMP,
    NOISE_PACKED_ICE,
    NOISE_ICE,
    NOISE_POWDER,
    NOISE_CALCITE,
    NOISE_GRAVEL,
    NOISE_SMALL_PATCH,
    NOISE_BAND_OFFSET,
    NOISE_PATCH,
];

/// Version of the relief stencils and the thresholds below.
pub const RELIEF_VERSION: u32 = 1;
/// Ledge: `d2 <=` this (pack `slope(hi=1, radius=2)`).
pub const LEDGE_D2: i32 = 1;
/// Vegetation: `d4 <=` this (pack `slope(hi=2)`).
pub const VEG_D4: i32 = 2;
/// Low ground keeps vegetation: `d4 <=` this (pack `slope(hi=3)`).
pub const VEG_LOW_D4: i32 = 3;
/// Rock strata show from `d4 >=` this (pack `slope(lo=3)`).
pub const ROCK_D4: i32 = 3;
/// Vanilla `steep`: the height step across the block must reach this.
pub const STEEP_DROP: i32 = 4;
/// Far-cell stand-in: `d ~ FIELD_FACTOR * field slope`.
pub const FIELD_FACTOR: f32 = 4.3;
/// Far-cell stand-in: field slope from which a column is `steep`.
pub const FIELD_STEEP: f32 = 0.93;

/// Local height differences of the model tops, with the pack's own stencils.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Relief {
    /// Radius 2: max - min of the N, S, W, E neighbours at distance 2 (not the centre).
    pub d2: i32,
    /// Radius 4, scaled: `(2 * diff + 2) / 4` of the neighbours at distance 4.
    pub d4: i32,
    /// Vanilla `steep`.
    pub steep: bool,
}

impl Relief {
    /// `top(dx, dz)` is the model top block y at (x + dx, z + dz).
    pub fn from_tops(mut top: impl FnMut(i32, i32) -> i32) -> Self {
        let mut spread = |r: i32| {
            let v = [top(0, -r), top(0, r), top(-r, 0), top(r, 0)];
            let hi = v.into_iter().max().unwrap_or(0);
            let lo = v.into_iter().min().unwrap_or(0);
            hi.saturating_sub(lo)
        };
        let d2 = spread(2);
        let d4 = spread(4).saturating_mul(2).saturating_add(2) / 4;
        let steep = top(0, 1) >= top(0, -1).saturating_add(STEEP_DROP)
            || top(-1, 0) >= top(1, 0).saturating_add(STEEP_DROP);
        Self { d2, d4, steep }
    }

    /// Statistical stand-in for wide far cells (no model neighbours): `d ~ 4.3 * slope`,
    /// rounded. Pass a post-CNN post-hydro eroded slope ([`crate::snow_band::final_slope`] or
    /// [`crate::snow_band::eroded_slope`]) whenever available.
    #[must_use]
    pub fn from_field_slope(slope: f32) -> Self {
        let d = (slope * FIELD_FACTOR + 0.5).floor() as i32;
        Self {
            d2: d,
            d4: d,
            steep: slope >= FIELD_STEEP,
        }
    }

    /// Alias for [`Self::from_field_slope`] emphasizing that eroded/final slope should be passed.
    #[must_use]
    #[inline]
    pub fn from_eroded_slope(slope: f32) -> Self {
        Self::from_field_slope(slope)
    }

    /// Compute [`Relief`] directly from the CNN-eroded heightfield (`eroded_height_at`) at
    /// `(x, z)`, using symmetric steepness so cliffs facing any compass direction match.
    #[must_use]
    pub fn from_eroded(erosion: &crate::erosion_cnn::KeenisErosion, x: i32, z: i32) -> Self {
        Self::from_height_fn(|dx, dz| erosion.eroded_height_at(x + dx, z + dz).floor() as i32)
    }

    /// Compute [`Relief`] directly from the true final post-hydro, post-CNN surface height
    /// ([`crate::surface_model::final_height_at`]) at `(x, z)`, using symmetric steepness.
    #[must_use]
    pub fn from_final(erosion: &crate::erosion_cnn::KeenisErosion, x: i32, z: i32) -> Self {
        Self::from_height_fn(|dx, dz| {
            crate::surface_model::final_height_at(erosion, x + dx, z + dz).floor() as i32
        })
    }

    /// Internal helper: same `d2`/`d4` stencils as [`Self::from_tops`] with symmetric steepness.
    fn from_height_fn(mut top: impl FnMut(i32, i32) -> i32) -> Self {
        let mut spread = |r: i32| {
            let v = [top(0, -r), top(0, r), top(-r, 0), top(r, 0)];
            let hi = v.into_iter().max().unwrap_or(0);
            let lo = v.into_iter().min().unwrap_or(0);
            hi.saturating_sub(lo)
        };
        let d2 = spread(2);
        let d4 = spread(4).saturating_mul(2).saturating_add(2) / 4;
        let dz = top(0, 1).saturating_sub(top(0, -1)).saturating_abs();
        let dx = top(1, 0).saturating_sub(top(-1, 0)).saturating_abs();
        let steep = dz >= STEEP_DROP || dx >= STEEP_DROP;
        Self { d2, d4, steep }
    }
}

/// Height around which mountain cover/strata bands begin (modulated by noise jitter).
pub const ROCK_FROM: i32 = 260;
/// Height below which moderately steep slopes keep green cover (modulated by noise jitter).
pub const ROCK_LOW: i32 = 700;
/// Height where lush alpine meadow transitions into sparse tundra & scree pockets (jittered).
pub const ALPINE_TUNDRA_Y: i32 = 1050;
/// Height below which gentle slopes keep vegetated cover (modulated by noise jitter).
pub const VEG_TOP: i32 = 1400;
/// Height from which the alpine snow band reaches full coverage on gentle slopes.
pub const SNOW_FULL: i32 = 1500;
/// Base elevation below which lowland cliffs require [`LOWLAND_CLIFF_D4`] to expose strata.
pub const LOWLAND_CLIFF_Y: i32 = 100;
/// Minimum `d4` relief (`slope >= ~1.4`) to expose bedrock strata on dry lowland cliffs.
pub const LOWLAND_CLIFF_D4: i32 = 6;
/// Elevation span (blocks) over which the cliff rock threshold eases smoothly from
/// [`LOWLAND_CLIFF_D4`] down to [`ROCK_D4`], eliminating any horizontal cutoff at `Y = 260`.
pub const CLIFF_TRANSITION_SPAN: i32 = 320;
/// Elevation wander amplitude (blocks per unit `NOISE_SURFACE`) applied to rock/veg bands.
pub const ROCK_JITTER_SURF: f32 = 48.0;

/// Chance a vein lattice cell holds a blob.
pub const VEIN_PRESENCE: f32 = 0.10;
/// Side of the vein lattice in blocks.
pub const VEIN_CELL: i32 = 8;
/// Vein kinds and weights.
pub const VEIN_KINDS: [(Block, u32); 6] = [
    (Block::Gravel, 30),
    (Block::Andesite, 20),
    (Block::Diorite, 15),
    (Block::Granite, 15),
    (Block::Tuff, 10),
    (Block::CoalOre, 10),
];
/// Vein radius range (min, extra), `r = min + unit * extra`.
pub const VEIN_RADIUS: (f32, f32) = (1.5, 1.5);
/// Chance a disk lattice cell holds a disk.
pub const DISK_PRESENCE: f32 = 0.7;
/// Side of the disk lattice in blocks.
pub const DISK_CELL: i32 = 16;
/// Disk radius ranges (inclusive) for sand, clay and gravel.
pub const DISK_RADII: [(i32, i32); 3] = [(2, 5), (2, 3), (2, 4)];
/// Version of the badlands band table generator.
pub const BAND_GEN_VERSION: u32 = 2;
/// Number of entries of the band table.
pub const BAND_LEN: usize = 192;

/// One top-block query.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TopInput {
    pub x: i32,
    pub z: i32,
    /// Top solid block y (the model top on both sides).
    pub y: i32,
    pub biome: Biome,
    /// Relief of the model tops around the column.
    pub relief: Relief,
    /// Water blocks above the top block (0 or `None` = dry). Server: real fluid; far view:
    /// `62 - y` below sea level.
    pub water_depth: Option<i32>,
    /// `field.sample_column(x, z).height` (strata's surface estimate).
    pub field_height: f32,
    /// The block is also a ceiling (air right below). Far view passes false.
    pub ceiling: bool,
}

/// The surface rules of one world (server) or one source (client). Cheap to clone, `Send` and
/// `Sync`: it is a seed and a small table.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SurfaceRules {
    seed: u64,
    vein_s: u64,
    bands: [Block; BAND_LEN],
}

/// Exact integer threshold on `(h >> 40)` equivalent to `unit(h) < VEIN_PRESENCE` (`0.10_f32`).
/// `1_677_721 as f32 / 16_777_216.0 == 0.099999964 < 0.10` and `1_677_722 as f32 / 16_777_216.0 == 0.100000024 >= 0.10`.
const VEIN_PRESENCE_U64: u64 = 1_677_722;

const VEIN_CELL_CACHE_SLOTS: usize = 256;

#[derive(Clone, Copy)]
struct VeinCellEntry {
    vein_s: u64,
    bx: i32,
    by: i32,
    bz: i32,
    /// 0 = empty, 1 = no vein, 2 = vein present.
    state: u8,
    kind: Block,
    cx: f32,
    cy: f32,
    cz: f32,
    r2: f32,
}

impl VeinCellEntry {
    const EMPTY: Self = Self {
        vein_s: 0,
        bx: 0,
        by: 0,
        bz: 0,
        state: 0,
        kind: Block::Stone,
        cx: 0.0,
        cy: 0.0,
        cz: 0.0,
        r2: 0.0,
    };
}

std::thread_local! {
    static VEIN_CELL_CACHE: std::cell::RefCell<[VeinCellEntry; VEIN_CELL_CACHE_SLOTS]> =
        const { std::cell::RefCell::new([VeinCellEntry::EMPTY; VEIN_CELL_CACHE_SLOTS]) };
}

#[inline(always)]
fn vein_cell_slot(bx: i32, by: i32, bz: i32) -> usize {
    ((bx as usize) & 3) | (((bz as usize) & 3) << 2) | (((by as usize) & 15) << 4)
}

#[inline]
fn eval_vein_cell(vein_s: u64, bx: i32, by: i32, bz: i32) -> VeinCellEntry {
    let xz = u64::from(bx as u32) | (u64::from(bz as u32) << 32);
    let h = mix64(vein_s ^ mix64(xz ^ u64::from(by as u32).wrapping_mul(0xc2b2_ae3d_27d4_eb4f)));
    if (h >> 40) >= VEIN_PRESENCE_U64 {
        return VeinCellEntry {
            vein_s,
            bx,
            by,
            bz,
            state: 1,
            kind: Block::Stone,
            cx: 0.0,
            cy: 0.0,
            cz: 0.0,
            r2: 0.0,
        };
    }
    let cell = VEIN_CELL as f32;
    let cx = sub(h, 1) * cell;
    let cy = sub(h, 2) * cell;
    let cz = sub(h, 3) * cell;
    let r = VEIN_RADIUS.0 + sub(h, 4) * VEIN_RADIUS.1;
    let r2 = r * r;
    // Sum of VEIN_KINDS weights is 100.
    let mut t = (sub(h, 5) * 100.0) as u32;
    let mut kind = VEIN_KINDS[0].0;
    for (block, w) in VEIN_KINDS {
        kind = block;
        if t < w {
            break;
        }
        t -= w;
    }
    VeinCellEntry {
        vein_s,
        bx,
        by,
        bz,
        state: 2,
        kind,
        cx,
        cy,
        cz,
        r2,
    }
}

/// Bit-exact per-column vertical cursor for [`SurfaceRules::vein`].
///
/// Precomputes the column's horizontal cell indices and active neighbor range `(ox, oz)`, and
/// caches the active vertical cell layer (`by - 1..=by + 1`) so each Y evaluation performs
/// zero TLS lookups and checks only the ~0–2 blobs present in the adjacent cells.
pub struct VeinColumnCursor {
    vein_s: u64,
    lx: i32,
    lz: i32,
    bx: i32,
    bz: i32,
    ox_lo: i32,
    ox_hi: i32,
    oz_lo: i32,
    oz_hi: i32,
    /// Cached `by` cell coordinate (`i32::MIN` when uninitialized).
    by_cached: i32,
    /// True if any of the 3 cached layers has at least 1 blob intersecting `(x, z)`.
    any_blobs: bool,
    /// Active blobs in `by_cached - 1`, `by_cached`, `by_cached + 1`.
    /// Each layer holds at most 4 blobs (since `ox` and `oz` span at most 2 cells each).
    layers: [[VeinBlob; 4]; 3],
    counts: [u8; 3],
}

#[derive(Clone, Copy)]
struct VeinBlob {
    dx2_plus_dz2: f32,
    cy: f32,
    r2: f32,
    kind: Block,
}

impl VeinBlob {
    const EMPTY: Self = Self {
        dx2_plus_dz2: 0.0,
        cy: 0.0,
        r2: 0.0,
        kind: Block::Stone,
    };
}

impl VeinColumnCursor {
    const EMPTY: Self = Self {
        vein_s: 0,
        lx: 0,
        lz: 0,
        bx: 0,
        bz: 0,
        ox_lo: 0,
        ox_hi: 0,
        oz_lo: 0,
        oz_hi: 0,
        by_cached: i32::MIN,
        any_blobs: false,
        layers: [[VeinBlob::EMPTY; 4]; 3],
        counts: [0; 3],
    };

    /// Construct a vertical vein cursor at column `(x, z)` for `rules`.
    #[must_use]
    #[inline]
    pub fn new(rules: &SurfaceRules, x: i32, z: i32) -> Self {
        Self::from_vein_s(rules.vein_s, x, z)
    }

    #[inline]
    fn from_vein_s(vein_s: u64, x: i32, z: i32) -> Self {
        let lx = x & (VEIN_CELL - 1);
        let lz = z & (VEIN_CELL - 1);
        let bx = x >> 3;
        let bz = z >> 3;
        let (ox_lo, ox_hi) = (if lx <= 2 { -1 } else { 0 }, if lx >= 5 { 1 } else { 0 });
        let (oz_lo, oz_hi) = (if lz <= 2 { -1 } else { 0 }, if lz >= 5 { 1 } else { 0 });
        Self {
            vein_s,
            lx,
            lz,
            bx,
            bz,
            ox_lo,
            ox_hi,
            oz_lo,
            oz_hi,
            by_cached: i32::MIN,
            any_blobs: false,
            layers: [[VeinBlob::EMPTY; 4]; 3],
            counts: [0; 3],
        }
    }

    fn load_layer(&self, by_cell: i32) -> ([VeinBlob; 4], u8) {
        let mut blobs = [VeinBlob::EMPTY; 4];
        let mut n = 0usize;
        VEIN_CELL_CACHE.with(|cell| {
            let mut tbl = cell.borrow_mut();
            for oz in self.oz_lo..=self.oz_hi {
                let cz = self.bz.wrapping_add(oz);
                for ox in self.ox_lo..=self.ox_hi {
                    let cx = self.bx.wrapping_add(ox);
                    let slot = vein_cell_slot(cx, by_cell, cz);
                    let mut e = tbl[slot];
                    if e.state == 0
                        || e.bx != cx
                        || e.by != by_cell
                        || e.bz != cz
                        || e.vein_s != self.vein_s
                    {
                        e = eval_vein_cell(self.vein_s, cx, by_cell, cz);
                        tbl[slot] = e;
                    }
                    if e.state == 2 {
                        let dx = (self.lx - VEIN_CELL * ox) as f32 + 0.5 - e.cx;
                        let dz = (self.lz - VEIN_CELL * oz) as f32 + 0.5 - e.cz;
                        let dx2_plus_dz2 = dx * dx + dz * dz;
                        if dx2_plus_dz2 <= e.r2 {
                            blobs[n] = VeinBlob {
                                dx2_plus_dz2,
                                cy: e.cy,
                                r2: e.r2,
                                kind: e.kind,
                            };
                            n += 1;
                        }
                    }
                }
            }
        });
        (blobs, n as u8)
    }

    #[inline(never)]
    fn refresh(&mut self, by: i32) {
        if by == self.by_cached.wrapping_sub(1) {
            // Descending by 1 cell: shift [0, 1] -> [1, 2], load new [0].
            self.layers[2] = self.layers[1];
            self.counts[2] = self.counts[1];
            self.layers[1] = self.layers[0];
            self.counts[1] = self.counts[0];
            let (b0, c0) = self.load_layer(by.wrapping_sub(1));
            self.layers[0] = b0;
            self.counts[0] = c0;
        } else if by == self.by_cached.wrapping_add(1) {
            // Ascending by 1 cell: shift [1, 2] -> [0, 1], load new [2].
            self.layers[0] = self.layers[1];
            self.counts[0] = self.counts[1];
            self.layers[1] = self.layers[2];
            self.counts[1] = self.counts[2];
            let (b2, c2) = self.load_layer(by.wrapping_add(1));
            self.layers[2] = b2;
            self.counts[2] = c2;
        } else {
            let (b0, c0) = self.load_layer(by.wrapping_sub(1));
            let (b1, c1) = self.load_layer(by);
            let (b2, c2) = self.load_layer(by.wrapping_add(1));
            self.layers = [b0, b1, b2];
            self.counts = [c0, c1, c2];
        }
        self.by_cached = by;
        self.any_blobs = (self.counts[0] | self.counts[1] | self.counts[2]) != 0;
    }

    /// Bit-exact equivalent of [`SurfaceRules::vein`] at world `y`.
    #[must_use]
    #[inline]
    pub fn vein_at(&mut self, y: i32) -> Option<Block> {
        let by = y >> 3;
        if by != self.by_cached {
            self.refresh(by);
        }
        if !self.any_blobs {
            return None;
        }
        let ly = y & (VEIN_CELL - 1);
        let oy_lo = if ly <= 2 { 0usize } else { 1usize };
        let oy_hi = if ly >= 5 { 2usize } else { 1usize };
        let mut best_d2 = f32::INFINITY;
        let mut best: Option<Block> = None;
        for layer_idx in oy_lo..=oy_hi {
            let count = self.counts[layer_idx] as usize;
            if count == 0 {
                continue;
            }
            let oy = layer_idx as i32 - 1;
            let ly_base = (ly - VEIN_CELL * oy) as f32 + 0.5;
            for b in &self.layers[layer_idx][..count] {
                let dy = ly_base - b.cy;
                let d2 = b.dx2_plus_dz2 + dy * dy;
                if d2 <= b.r2 && d2 < best_d2 {
                    best_d2 = d2;
                    best = Some(b.kind);
                }
            }
        }
        best
    }
}

struct LastVeinSlot {
    valid: bool,
    vein_s: u64,
    x: i32,
    z: i32,
    cursor: VeinColumnCursor,
}

impl LastVeinSlot {
    const EMPTY: Self = Self {
        valid: false,
        vein_s: 0,
        x: 0,
        z: 0,
        cursor: VeinColumnCursor::EMPTY,
    };
}

std::thread_local! {
    static LAST_VEIN: std::cell::RefCell<LastVeinSlot> =
        const { std::cell::RefCell::new(LastVeinSlot::EMPTY) };
}

#[inline]
fn within(v: f32, lo: f32, hi: f32) -> bool {
    v >= lo && v <= hi
}

#[inline]
fn smoothstep_f32(x: f32, lo: f32, hi: f32) -> f32 {
    if hi <= lo {
        return if x >= hi { 1.0 } else { 0.0 };
    }
    let t = ((x - lo) / (hi - lo)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
const fn is_badlands(biome: Biome) -> bool {
    matches!(
        biome,
        Biome::Badlands | Biome::ErodedBadlands | Biome::WoodedBadlands
    )
}

#[inline]
const fn is_frozen_delta_biome(biome: Biome) -> bool {
    matches!(
        biome,
        Biome::FrozenRiver
            | Biome::FrozenOcean
            | Biome::DeepFrozenOcean
            | Biome::SnowyBeach
            | Biome::SnowyPlains
            | Biome::SnowyTaiga
            | Biome::IceSpikes
            | Biome::FrozenPeaks
            | Biome::SnowySlopes
            | Biome::Grove
    )
}

#[inline]
fn gravel_or_stone(ceiling: bool) -> Block {
    // overworld/gravel_or_stone_if_ceiling
    if ceiling { Block::Stone } else { Block::Gravel }
}

#[inline]
fn sand_or_sandstone(ceiling: bool) -> Block {
    // overworld/sand_or_sandstone_if_ceiling
    if ceiling {
        Block::Sandstone
    } else {
        Block::Sand
    }
}

/// The three `terracotta` noise windows of the badlands.
#[inline]
fn badlands_window(s: f32) -> bool {
    within(s, -0.909, -0.5454) || within(s, -0.1818, 0.1818) || within(s, 0.5454, 0.909)
}

/// Derive the surface-rules & geological strata sub-seed from `terrain_seed`.
///
/// Shared between [`SurfaceRules::new`] and [`crate::erosion_cnn`] so physical stratified
/// cliff ledges align exactly with painted [`crate::strata::strata_block`] rock bands.
#[must_use]
#[inline]
pub fn surface_seed(terrain_seed: u64) -> u64 {
    mix64(terrain_seed ^ mix64(SURFACE_LABEL))
}

/// Per-column lazy cache of `SurfaceRules` noises and derived column scalars so each noise is
/// evaluated at most once across lake shore, delta, river bar, ridge crest, and floor rules.
#[derive(Default)]
struct ColNoise {
    surf: Option<f32>,
    rd: Option<i32>,
    patch: Option<f32>,
    gravel: Option<f32>,
    small: Option<f32>,
    swamp: Option<f32>,
    y_jit: Option<i32>,
}

impl ColNoise {
    #[inline]
    fn surf(&mut self, rules: &SurfaceRules, x: i32, z: i32) -> f32 {
        *self
            .surf
            .get_or_insert_with(|| rules.noise(&NOISE_SURFACE, x, z))
    }

    #[inline]
    fn rd(&mut self, rules: &SurfaceRules, x: i32, z: i32) -> i32 {
        if let Some(r) = self.rd {
            return r;
        }
        let surf = self.surf(rules, x, z);
        let r = rules.depth_from(surf, x, z);
        self.rd = Some(r);
        r
    }

    #[inline]
    fn patch(&mut self, rules: &SurfaceRules, x: i32, z: i32) -> f32 {
        *self
            .patch
            .get_or_insert_with(|| rules.noise(&NOISE_PATCH, x, z))
    }

    #[inline]
    fn gravel(&mut self, rules: &SurfaceRules, x: i32, z: i32) -> f32 {
        *self
            .gravel
            .get_or_insert_with(|| rules.noise(&NOISE_GRAVEL, x, z))
    }

    #[inline]
    fn small(&mut self, rules: &SurfaceRules, x: i32, z: i32) -> f32 {
        *self
            .small
            .get_or_insert_with(|| rules.noise(&NOISE_SMALL_PATCH, x, z))
    }

    #[inline]
    fn swamp(&mut self, rules: &SurfaceRules, x: i32, z: i32) -> f32 {
        *self
            .swamp
            .get_or_insert_with(|| rules.noise(&NOISE_SWAMP, x, z))
    }

    #[inline]
    fn y_jit(&mut self, rules: &SurfaceRules, x: i32, z: i32) -> i32 {
        if let Some(j) = self.y_jit {
            return j;
        }
        let surf = self.surf(rules, x, z);
        let j = (surf * ROCK_JITTER_SURF + crate::dither::height_threshold_jitter(x, z) * 2.0)
            .round() as i32;
        self.y_jit = Some(j);
        j
    }
}

/// Below [`ROCK_FROM`], plain strata `Stone` on lowland/foothill gorges and waterfall cliff walls
/// becomes gently-warped sedimentary and metamorphic banding (`Tuff`, `Deepslate`,
/// `DripstoneBlock`, `Andesite`, `Granite`, `Gravel`, `Diorite`, `Stone`), from the column's
/// [`SurfaceRules::low_band_noise`].
#[inline]
fn low_band_block(y: i32, warp: f32, detail: f32) -> Block {
    let bed_y = y as f32 + warp;
    let band = (bed_y / 2.6).floor().rem_euclid(12.0) as u8;
    match band {
        0 | 4 | 8 => Block::Tuff,
        1 | 6 => Block::Deepslate,
        2 | 9 => Block::DripstoneBlock,
        3 => Block::Andesite,
        5 => {
            if detail > 0.20 {
                Block::Granite
            } else {
                Block::DripstoneBlock
            }
        }
        7 => {
            if detail < -0.15 {
                Block::Gravel
            } else {
                Block::Andesite
            }
        }
        10 => {
            if detail > 0.28 {
                Block::Diorite
            } else {
                Block::Andesite
            }
        }
        _ => Block::Stone,
    }
}

/// Continuous elevation-and-noise-modulated cliff rock threshold (`ROCK_D4..=LOWLAND_CLIFF_D4`).
#[inline]
fn cliff_d4_for(y: i32, y_jit: i32) -> i32 {
    let cliff_base_y = LOWLAND_CLIFF_Y.saturating_add(y_jit);
    let t_elev = ((y.saturating_sub(cliff_base_y)) as f32 / CLIFF_TRANSITION_SPAN as f32)
        .clamp(0.0, 1.0);
    LOWLAND_CLIFF_D4 - (t_elev * (LOWLAND_CLIFF_D4 - ROCK_D4) as f32).round() as i32
}

impl SurfaceRules {
    /// Keyed from the terrain sub-seed the client receives in the handshake (never the world
    /// seed).
    #[must_use]
    pub fn new(terrain_seed: u64) -> Self {
        let seed = surface_seed(terrain_seed);
        let vein_s = mix64(seed ^ SALT_VEIN.wrapping_mul(0x9e37_79b9_7f4a_7c15));
        Self {
            seed,
            vein_s,
            bands: build_bands(seed),
        }
    }

    /// Construct a per-column vertical vein cursor at `(x, z)` for O(1) Y-sweep evaluation.
    #[must_use]
    #[inline]
    pub fn vein_cursor(&self, x: i32, z: i32) -> VeinColumnCursor {
        VeinColumnCursor::new(self, x, z)
    }

    /// The derived seed (for the other parity modules).
    #[must_use]
    #[inline]
    pub(crate) fn seed(&self) -> u64 {
        self.seed
    }

    /// The 192-entry badlands band table.
    #[must_use]
    pub fn bands(&self) -> &[Block; BAND_LEN] {
        &self.bands
    }

    #[inline]
    fn noise(&self, s: &NoiseSpec, x: i32, z: i32) -> f32 {
        fbm2(self.seed, s.salt, x, z, s.base_octave, s.octaves, s.amp)
    }

    #[inline]
    fn depth_from(&self, surface: f32, x: i32, z: i32) -> i32 {
        (surface * 2.75 + 3.0 + unit(hash3(self.seed, SALT_RUN, x, 0, z)) * 0.25) as i32
    }

    /// Vanilla's surface depth at the column.
    #[must_use]
    #[inline]
    pub fn run_depth(&self, x: i32, z: i32) -> i32 {
        self.depth_from(self.noise(&NOISE_SURFACE, x, z), x, z)
    }

    /// The badlands bands block at (`x`, `y`, `z`).
    #[must_use]
    #[inline]
    pub fn band(&self, x: i32, y: i32, z: i32) -> Block {
        let off = (self.noise(&NOISE_BAND_OFFSET, x, z) * 4.0 + 0.5).floor() as i32;
        self.bands[(y.wrapping_add(off)).rem_euclid(BAND_LEN as i32) as usize]
    }

    /// The Keenis strata rock at (`x`, `y`, `z`); `field_height` is the field's height at the
    /// column.
    #[must_use]
    #[inline]
    pub fn strata(&self, x: i32, y: i32, z: i32, field_height: f32) -> Block {
        strata_block(self.seed, x, y, z, field_height)
    }

    /// Province-aware Keenis strata rock at (`x`, `y`, `z`), matching
    /// [`crate::erosion_cnn`]'s physical cliff ledges (`sedimentary_flatness` from
    /// [`crate::field::KeenisField::sedimentary_flatness_at`]).
    #[must_use]
    #[inline]
    pub fn strata_with_province(
        &self,
        x: i32,
        y: i32,
        z: i32,
        field_height: f32,
        sedimentary_flatness: f32,
    ) -> Block {
        let base = crate::strata::strata_block_with_province(
            self.seed,
            x,
            y,
            z,
            field_height,
            sedimentary_flatness,
        );
        // Below `ROCK_FROM` (lowland/foothill gorges and waterfall cliff walls), break up
        // monotonous plain `Stone` on vertical cliff faces into rich, gently-warped sedimentary
        // and metamorphic rock strata (`Tuff`, `Deepslate`, `DripstoneBlock`, `Andesite`,
        // `Granite`, `Gravel`, `Diorite`, `Stone`).
        if y < ROCK_FROM && base == Block::Stone {
            let (warp, detail) = self.low_band_noise(x, z);
            return low_band_block(y, warp, detail);
        }
        base
    }

    /// The column noises of the below-[`ROCK_FROM`] stone banding: `(warp, detail)`.
    #[inline]
    fn low_band_noise(&self, x: i32, z: i32) -> (f32, f32) {
        let warp = fbm2(self.seed, SALT_SURFACE, x, z, -6, 2, 1.0) * 5.0
            + fbm2(self.seed, SALT_PATCH, x, z, -5, 1, 1.0) * 2.0;
        let detail = fbm2(self.seed, SALT_GRAVEL, x, z, -4, 1, 1.0);
        (warp, detail)
    }

    /// A strata lattice for the 16×16 footprint at (`x0`, `z0`) keyed to these rules' seed,
    /// pre-sized for world `y_lo..=y_hi`; see [`Self::fill_strata_column_in`].
    #[must_use]
    pub fn strata_lattice(&self, x0: i32, z0: i32, y_lo: i32, y_hi: i32) -> StrataChunkLattice {
        StrataChunkLattice::new(self.seed, x0, z0, y_lo, y_hi)
    }

    /// Fill `out[k]` with `self.vein(x, y, z).unwrap_or_else(|| self.strata_with_province(x, y,
    /// z, field_h, sed))` at `y = y_hi - k` for `y` in `y_hi` down to `y_lo`, bit-identical to
    /// the per-block path but with one strata and one vein column cursor (no per-block
    /// thread-local lookups) and the low-band column noises evaluated at most once.
    ///
    /// # Panics
    ///
    /// If `out.len()` is not the number of blocks in `y_lo..=y_hi`.
    #[expect(clippy::too_many_arguments)]
    pub fn fill_strata_column(
        &self,
        x: i32,
        z: i32,
        y_hi: i32,
        y_lo: i32,
        field_h: f32,
        sed: f32,
        out: &mut [Block],
    ) {
        let mut cur = StrataColumnCursor::new(self.seed, x, z, field_h, sed);
        self.fill_strata_column_with(x, z, y_hi, y_lo, out, |y| cur.block_at(y));
    }

    /// [`Self::fill_strata_column`] with the jitter/wobble corner hashes shared through the
    /// chunk `lattice` (from [`Self::strata_lattice`]). Falls back to the per-column path when
    /// `lattice` was built for another seed or (`x`, `z`) is outside its footprint.
    ///
    /// # Panics
    ///
    /// If `out.len()` is not the number of blocks in `y_lo..=y_hi`.
    #[expect(clippy::too_many_arguments)]
    pub fn fill_strata_column_in(
        &self,
        lattice: &mut StrataChunkLattice,
        x: i32,
        z: i32,
        y_hi: i32,
        y_lo: i32,
        field_h: f32,
        sed: f32,
        out: &mut [Block],
    ) {
        if lattice.surface_seed() != self.seed || !lattice.contains(x, z) {
            self.fill_strata_column(x, z, y_hi, y_lo, field_h, sed, out);
            return;
        }
        let mut cur = lattice.cursor(x, z, field_h, sed);
        self.fill_strata_column_with(x, z, y_hi, y_lo, out, |y| lattice.block_at(&mut cur, y));
    }

    #[inline]
    fn fill_strata_column_with(
        &self,
        x: i32,
        z: i32,
        y_hi: i32,
        y_lo: i32,
        out: &mut [Block],
        mut strata: impl FnMut(i32) -> Block,
    ) {
        let n = (i64::from(y_hi) - i64::from(y_lo) + 1).max(0);
        assert_eq!(
            out.len() as i64,
            n,
            "fill_strata_column: out holds {} blocks for y {y_lo}..={y_hi}",
            out.len()
        );
        let mut vein = VeinColumnCursor::from_vein_s(self.vein_s, x, z);
        let mut low_band: Option<(f32, f32)> = None;
        for (k, dst) in out.iter_mut().enumerate() {
            let y = y_hi - k as i32;
            *dst = if let Some(v) = vein.vein_at(y) {
                v
            } else {
                let base = strata(y);
                if y < ROCK_FROM && base == Block::Stone {
                    let (warp, detail) = *low_band.get_or_insert_with(|| self.low_band_noise(x, z));
                    low_band_block(y, warp, detail)
                } else {
                    base
                }
            };
        }
    }

    /// Smooth zero-mean stratified ledge resistance signal at (`x`, `y`, `z`), coupled
    /// directly to [`Self::strata`] via [`crate::strata::strata_ledge_signal`].
    #[must_use]
    #[inline]
    pub fn strata_ledge_signal(&self, x: i32, y: f32, z: i32, field_height: f32) -> f32 {
        crate::strata::strata_ledge_signal(self.seed, x, y, z, field_height)
    }

    /// Stone vein blob at (`x`, `y`, `z`), if any: 3D blobs on an 8-block lattice; the nearest
    /// centre wins.
    #[must_use]
    pub fn vein(&self, x: i32, y: i32, z: i32) -> Option<Block> {
        let vein_s = self.vein_s;
        LAST_VEIN.with(|cell| {
            let mut slot = cell.borrow_mut();
            if !slot.valid || slot.x != x || slot.z != z || slot.vein_s != vein_s {
                slot.cursor = VeinColumnCursor::from_vein_s(vein_s, x, z);
                slot.vein_s = vein_s;
                slot.x = x;
                slot.z = z;
                slot.valid = true;
            }
            slot.cursor.vein_at(y)
        })
    }

    #[inline]
    fn vein_or(&self, b: Block, x: i32, y: i32, z: i32, ceiling: bool) -> Block {
        if b.is_rock() {
            match self.vein(x, y, z) {
                Some(Block::Gravel) if ceiling => Block::Stone,
                Some(v) => v,
                None => b,
            }
        } else {
            b
        }
    }

    /// Underwater patch (sand, clay, gravel disk) at column (`x`, `z`) of `biome`, if any: 2D
    /// disks on a 16-block lattice; the nearest centre wins.
    #[must_use]
    pub fn disk(&self, x: i32, z: i32, biome: Biome) -> Option<Block> {
        let w = disk_weights(biome)?;
        let total: u32 = w.iter().sum();
        let (lx, lz) = (x.rem_euclid(DISK_CELL), z.rem_euclid(DISK_CELL));
        let (bx, bz) = (x.div_euclid(DISK_CELL), z.div_euclid(DISK_CELL));
        let mut best: Option<(f32, Block)> = None;
        // Max disk radius is 5.0 in a 16-block cell:
        //   ox = -1 => dx >= lx + 0.5 (> 5.0 for lx >= 5)
        //   ox = +1 => dx <= lx - 15.5 (< -5.0 for lx <= 10)
        let (ox_lo, ox_hi) = (if lx <= 4 { -1 } else { 0 }, if lx >= 11 { 1 } else { 0 });
        let (oz_lo, oz_hi) = (if lz <= 4 { -1 } else { 0 }, if lz >= 11 { 1 } else { 0 });
        for oz in oz_lo..=oz_hi {
            for ox in ox_lo..=ox_hi {
                let h = hash3(
                    self.seed,
                    SALT_DISK,
                    bx.wrapping_add(ox),
                    0,
                    bz.wrapping_add(oz),
                );
                if unit(h) >= DISK_PRESENCE {
                    continue;
                }
                let cell = DISK_CELL as f32;
                let dx = (lx - DISK_CELL * ox) as f32 + 0.5 - sub(h, 1) * cell;
                let dz = (lz - DISK_CELL * oz) as f32 + 0.5 - sub(h, 2) * cell;
                let d2 = dx * dx + dz * dz;
                if best.is_some_and(|(b, _)| b <= d2) {
                    continue;
                }
                let mut t = (sub(h, 3) * total as f32) as u32;
                let mut idx = 0;
                for (i, wi) in w.iter().enumerate() {
                    if t < *wi {
                        idx = i;
                        break;
                    }
                    t -= *wi;
                }
                let (lo, hi) = DISK_RADII[idx];
                let r = (lo + (sub(h, 4) * (hi - lo + 1) as f32) as i32).min(hi) as f32;
                if d2 > r * r {
                    continue;
                }
                best = Some((d2, [Block::Sand, Block::Clay, Block::Gravel][idx]));
            }
        }
        best.map(|b| b.1)
    }

    #[inline]
    fn disk_or(&self, b: Block, x: i32, z: i32, biome: Biome) -> Block {
        if matches!(b, Block::Dirt | Block::Sand | Block::Gravel | Block::Mud) {
            self.disk(x, z, biome).unwrap_or(b)
        } else {
            b
        }
    }

    /// The top block of a column: the pack's layers, then vanilla's floor rule.
    #[must_use]
    pub fn top_block(&self, t: &TopInput) -> Block {
        self.top_block_lazy(t, || t.biome)
    }

    /// Natural pebble/sand/gravel/clay shore collar for inland lakes (both dry gentle banks within
    /// 2.5–5 blocks of the shoreline and shallow underwater lakebeds up to 4 blocks deep).
    /// Returns `None` outside lake shorelines so normal biome/pack rules apply.
    #[must_use]
    pub fn lake_shore_block(&self, t: &TopInput, hydro: &HydroColumn) -> Option<Block> {
        let mut cache = ColNoise::default();
        self.lake_shore_block_cached(t, hydro, &mut || t.biome, &mut cache)
    }

    fn lake_shore_block_cached(
        &self,
        t: &TopInput,
        hydro: &HydroColumn,
        biome: &mut dyn FnMut() -> Biome,
        cache: &mut ColNoise,
    ) -> Option<Block> {
        if !hydro.river_is_lake || t.y >= ROCK_FROM {
            return None;
        }
        let (x, z) = (t.x, t.z);
        let dry = !hydro.has_water() && t.water_depth.is_none_or(|d| d <= 0);
        if dry {
            if t.relief.d4 > 2 {
                return None;
            }
            let dist = hydro.river_distance - hydro.river_half_width;
            if !dist.is_finite() || dist < -0.5 || dist > 5.0 {
                return None;
            }
            let surf = cache.surf(self, x, z);
            let width = 2.5 + 2.5 * (0.5 + 0.5 * surf).clamp(0.0, 1.0);
            if dist > width {
                return None;
            }
            let patch = cache.patch(self, x, z);
            // Feather outer edge so pebbles/sand blend organically into grass.
            if dist > width - 1.0 && patch < -0.20 {
                return None;
            }
            let b = biome();
            if is_badlands(b) {
                return Some(if dist < 1.8 && !t.ceiling {
                    Block::RedSand
                } else if patch > 0.15 {
                    Block::OrangeTerracotta
                } else {
                    Block::RedSandstone
                });
            }
            if b == Biome::Desert {
                return Some(if dist < 2.2 {
                    sand_or_sandstone(t.ceiling)
                } else {
                    Block::Sandstone
                });
            }
            let upland_y = 130 + (surf * 16.0).round() as i32;
            let gravel = cache.gravel(self, x, z);
            if t.y >= upland_y {
                if gravel < -0.18 {
                    return Some(Block::Andesite);
                }
                if gravel < 0.22 || dist < 1.5 {
                    return Some(gravel_or_stone(t.ceiling));
                }
                return Some(Block::CoarseDirt);
            }
            if patch > 0.38 && dist < 2.2 {
                return Some(Block::Clay);
            }
            if gravel < -0.05 || (dist < 1.2 && gravel < 0.15) {
                return Some(gravel_or_stone(t.ceiling));
            }
            return Some(sand_or_sandstone(t.ceiling));
        }
        // Shallow underwater lakebed (1..=4 blocks deep): sand/gravel/clay instead of bare dirt.
        if hydro.has_water() && t.water_depth.is_some_and(|d| (1..=4).contains(&d)) {
            let b = biome();
            if is_badlands(b) {
                return Some(if t.ceiling {
                    Block::RedSandstone
                } else if cache.patch(self, x, z) > 0.25 {
                    Block::Terracotta
                } else {
                    Block::RedSand
                });
            }
            if b == Biome::Desert {
                return Some(sand_or_sandstone(t.ceiling));
            }
            let patch = cache.patch(self, x, z);
            if patch > 0.30 {
                return Some(Block::Clay);
            }
            let gravel = cache.gravel(self, x, z);
            if gravel < 0.05 {
                return Some(gravel_or_stone(t.ceiling));
            }
            return Some(sand_or_sandstone(t.ceiling));
        }
        None
    }

    /// Bare fluvial shingle, gravel, cobble, andesite, and sand for active braided river bars
    /// and shallow braided channels (`hydro.braid_activity > 0.15`).
    ///
    /// Never paints lush grass or dark forest floor on active braided gravel bars so curved
    /// bare-gravel braidplains stand out cleanly against surrounding forested valley uplands.
    #[must_use]
    pub fn braid_bar_block(&self, t: &TopInput, hydro: &HydroColumn) -> Option<Block> {
        let mut cache = ColNoise::default();
        self.braid_bar_block_cached(t, hydro, &mut || t.biome, &mut cache)
    }

    fn braid_bar_block_cached(
        &self,
        t: &TopInput,
        hydro: &HydroColumn,
        biome: &mut dyn FnMut() -> Biome,
        cache: &mut ColNoise,
    ) -> Option<Block> {
        let act = hydro.braid_activity;
        if act <= 0.15 || hydro.river_is_lake || t.y >= ROCK_LOW {
            return None;
        }
        let (x, z, y) = (t.x, t.z, t.y);
        let dry = !hydro.has_water() && t.water_depth.is_none_or(|d| d <= 0);
        // Steep bedrock cliffs outside the alluvial gravel floor keep strata intact.
        if dry && t.relief.d4 > 4 {
            return None;
        }

        let patch = cache.patch(self, x, z);
        // Smooth organic feathering at the outer braidplain rim (act in 0.15..0.30) into valley soil.
        if dry && act < 0.30 {
            let rim_t = (0.30 - act) / 0.15; // 0 at 0.30 -> 1 at 0.15
            if patch < -0.25 + 1.15 * rim_t {
                return None;
            }
        }

        let b = biome();
        // Arid lithology: keep desert/badlands braided washes in red/tan alluvial sands & stone.
        if is_badlands(b) && y < 850 {
            return Some(if !dry || patch < 0.05 {
                if t.ceiling { Block::RedSandstone } else { Block::RedSand }
            } else if patch > 0.35 {
                Block::OrangeTerracotta
            } else {
                Block::RedSandstone
            });
        }
        if b == Biome::Desert && y < 850 {
            return Some(if !dry || patch < 0.15 {
                sand_or_sandstone(t.ceiling)
            } else if patch > 0.45 {
                Block::CoarseDirt
            } else {
                Block::Sandstone
            });
        }

        let gravel = cache.gravel(self, x, z);
        let surf = cache.surf(self, x, z);

        if !dry {
            // Shallow submerged braided thread bed: dark shingle, gravel, and sand.
            if gravel < -0.28 {
                return Some(if patch < 0.0 { Block::Tuff } else { Block::Andesite });
            }
            if gravel < 0.32 {
                return Some(gravel_or_stone(t.ceiling));
            }
            return Some(sand_or_sandstone(t.ceiling));
        }

        // Dry active braided gravel/shingle bar (never lush grass or forest floor):
        // Occasional damp moss/cobble pocket near wet bar edges.
        if surf < -0.28 && patch > 0.34 && act < 0.72 {
            return Some(Block::MossBlock);
        }
        // Coarse dark shingle / river cobble core (tuff + andesite + stone).
        if gravel < -0.32 {
            return Some(if patch < -0.10 {
                Block::Tuff
            } else if patch < 0.25 {
                Block::Andesite
            } else {
                Block::Stone
            });
        }
        // Primary outwash gravel & shingle bar body.
        if gravel < 0.26 {
            return Some(gravel_or_stone(t.ceiling));
        }
        // River sand lenses along bar tails & margins.
        if patch < -0.15 {
            return Some(sand_or_sandstone(t.ceiling));
        }
        // Subtle warm coarse-dirt / andesite bar-crest variation (still bare alluvial shingle).
        if surf > 0.20 {
            Some(Block::CoarseDirt)
        } else {
            Some(Block::Andesite)
        }
    }

    /// Natural gravel, cobble, sand, and clay point bars & riverbeds for flowing rivers.
    ///
    /// - **Upland / mountain rivers** (`y >= 110` or `river_level >= 1`): coarse cobble/shingle
    ///   bars (`Gravel`, `Andesite`, `Stone`, `CoarseDirt`) on gentle banks and cobble riverbeds.
    /// - **Lowland rivers**: depositional gravel/sand/clay point bars on inner/braided banks
    ///   (`river_is_split` widens bars) and gravel-thalweg / sand-margin riverbeds.
    /// - Steep gorge/canyon walls (`d4 > 3`) return `None` so exposed bedrock strata remain intact.
    #[must_use]
    pub fn river_bar_block(&self, t: &TopInput, hydro: &HydroColumn) -> Option<Block> {
        let mut cache = ColNoise::default();
        self.river_bar_block_cached(t, hydro, &mut || t.biome, &mut cache)
    }

    fn river_bar_block_cached(
        &self,
        t: &TopInput,
        hydro: &HydroColumn,
        biome: &mut dyn FnMut() -> Biome,
        cache: &mut ColNoise,
    ) -> Option<Block> {
        if hydro.river_is_lake
            || hydro.river_half_width <= 0.5
            || !hydro.river_distance.is_finite()
            || t.y >= ROCK_LOW
        {
            return None;
        }
        let (x, z, y) = (t.x, t.z, t.y);
        let dry = !hydro.has_water() && t.water_depth.is_none_or(|d| d <= 0);
        // Smoothly jitter the lowland-to-upland cobble transition so there is no horizontal snap at Y=110.
        let upland_y = 110 + (cache.surf(self, x, z) * 14.0).round() as i32;
        let upland = y >= upland_y || hydro.river_level >= 1;

        if dry {
            if t.relief.d4 > 3 {
                return None;
            }
            // Spec D6: Outer-bend cutbanks suppress depositional point-bar collar.
            if hydro.river_bend_lat < -0.15 && !hydro.river_is_split {
                return None;
            }
            let dist = hydro.river_distance - hydro.river_half_width;
            let base_w = (hydro.river_half_width * 0.45).clamp(1.5, 6.0);
            let split_bonus = if hydro.river_is_split { 1.5 } else { 0.0 };
            let bend_mult = if hydro.river_bend_lat > 0.15 {
                1.45
            } else {
                1.0
            };
            let max_w = (base_w + split_bonus) * bend_mult;
            if !dist.is_finite() || dist < -0.5 || dist > max_w + 1.8 {
                return None;
            }
            // Point bars form on depositional stretches; cut-banks keep grass/forest to the edge.
            if !hydro.river_is_split
                && hydro.river_bend_lat <= 0.15
                && cache.patch(self, x, z) < -0.30
            {
                return None;
            }
            let surf = cache.surf(self, x, z);
            let width = max_w * (0.55 + 0.45 * (0.5 + 0.5 * surf).clamp(0.0, 1.0));
            if dist > width + 1.8 {
                return None;
            }
            let patch = cache.patch(self, x, z);
            // Outer moist riparian collar: gentle damp moss/coarse-dirt feathering into inland soil.
            if dist > width {
                if t.relief.d4 <= 2 && !upland && patch >= 0.28 && surf <= -0.08 {
                    let b = biome();
                    if !is_badlands(b) && b != Biome::Desert {
                        return Some(Block::MossBlock);
                    }
                }
                return None;
            }
            // Feather outer edge into surrounding soil/grass.
            if dist > width - 1.0 && patch < 0.05 {
                return None;
            }
            let b = biome();
            // Arid lithology: never stamp gray stone/andesite/gravel scars onto badlands or deserts.
            if is_badlands(b) && y < 850 {
                return Some(if dist < 2.0 && !t.ceiling {
                    Block::RedSand
                } else if patch > 0.20 {
                    Block::OrangeTerracotta
                } else {
                    Block::RedSandstone
                });
            }
            if b == Biome::Desert && y < 850 {
                return Some(if dist < 1.6 && !upland && patch > 0.38 {
                    Block::CoarseDirt
                } else if patch > 0.10 || dist < 2.0 {
                    sand_or_sandstone(t.ceiling)
                } else {
                    Block::Sandstone
                });
            }
            let gravel = cache.gravel(self, x, z);
            if upland {
                if gravel < -0.18 {
                    return Some(Block::Andesite);
                }
                if gravel < 0.28 || dist < 1.5 {
                    return Some(gravel_or_stone(t.ceiling));
                }
                if patch > 0.25 {
                    return Some(Block::Stone);
                }
                return Some(Block::CoarseDirt);
            }
            if gravel < 0.05 || (dist < 1.2 && gravel < 0.25) {
                return Some(gravel_or_stone(t.ceiling));
            }
            if patch > 0.35 && dist < 2.5 {
                return Some(Block::Clay);
            }
            if patch < -0.05 {
                return Some(sand_or_sandstone(t.ceiling));
            }
            return Some(Block::CoarseDirt);
        }

        // Shallow underwater riverbed (1..=5 blocks deep): coarse thalweg, finer margins.
        if hydro.has_water() && t.water_depth.is_some_and(|d| (1..=5).contains(&d)) {
            let b = biome();
            if is_badlands(b) && y < 850 {
                return Some(if t.ceiling {
                    Block::RedSandstone
                } else if cache.patch(self, x, z) > 0.25 {
                    Block::Terracotta
                } else {
                    Block::RedSand
                });
            }
            if b == Biome::Desert && y < 850 {
                return Some(if cache.patch(self, x, z) > 0.25 {
                    Block::Sandstone
                } else {
                    sand_or_sandstone(t.ceiling)
                });
            }
            // Steep waterfall brinks & rocky cascade chutes: expose dark wet bedrock caprock
            // instead of loose lowland dirt/sand.
            if t.relief.d4 >= 4 || t.relief.steep {
                let gravel = cache.gravel(self, x, z);
                let patch = cache.patch(self, x, z);
                if gravel < -0.15 {
                    return Some(Block::Deepslate);
                }
                if patch > 0.18 {
                    return Some(Block::Tuff);
                }
                return Some(Block::Andesite);
            }
            let thalweg = hydro.river_distance < 0.55 * hydro.river_half_width;
            let gravel = cache.gravel(self, x, z);
            if upland {
                if gravel < -0.15 {
                    return Some(Block::Andesite);
                }
                if gravel < 0.35 || thalweg {
                    return Some(gravel_or_stone(t.ceiling));
                }
                return Some(Block::Stone);
            }
            if thalweg && gravel < 0.25 {
                return Some(gravel_or_stone(t.ceiling));
            }
            if cache.patch(self, x, z) > 0.30 {
                return Some(Block::Clay);
            }
            if gravel < 0.0 {
                return Some(gravel_or_stone(t.ceiling));
            }
            return Some(sand_or_sandstone(t.ceiling));
        }

        None
    }

    /// Continuous surface painting for river deltas, estuaries, marshes, barrier spits, and
    /// lowland floodplains.
    ///
    /// Blends wet silt/mud/clay, coarse dirt/gravel point bars, sandy shoals/barrier spits, and
    /// lush marsh/reed-friendly grass/moss on delta islands using continuous elevation above
    /// water, discharge (`river_flux`), coastal proximity (`base.coast`), distributary split
    /// status, wetness, and multi-scale micro-noise so transitions have no hard ring stripes.
    /// Returns `None` outside delta/floodplain envelopes so normal biome/pack rules apply.
    #[must_use]
    pub fn delta_surface_block(&self, t: &TopInput, hydro: &HydroColumn) -> Option<Block> {
        let mut cache = ColNoise::default();
        self.delta_surface_block_cached(t, hydro, &mut || t.biome, &mut cache)
    }

    /// Lazy-biome, noise-cached implementation of [`Self::delta_surface_block`].
    fn delta_surface_block_cached(
        &self,
        t: &TopInput,
        hydro: &HydroColumn,
        biome: &mut dyn FnMut() -> Biome,
        cache: &mut ColNoise,
    ) -> Option<Block> {
        // Inland lakes have their own shore collar; mountain streams above ROCK_FROM keep rock/veg.
        if hydro.river_is_lake || t.y >= ROCK_FROM {
            return None;
        }
        if !hydro.river_distance.is_finite() || hydro.river_half_width <= 0.0 {
            return None;
        }

        let (x, z) = (t.x, t.z);
        let dry = !hydro.has_water() && t.water_depth.is_none_or(|d| d <= 0);
        // Steep bluffs / incised canyon walls keep bedrock strata from top_block_lazy.
        if dry && t.relief.d4 > 3 {
            return None;
        }

        let sea = crate::field::SEA_LEVEL as f32;
        let water_y = if hydro.has_water() {
            hydro.river_water_y
        } else {
            sea
        };
        let elev_sea = t.y as f32 - sea;
        let elev_water = t.y as f32 - water_y;

        let w_half = hydro.river_half_width.max(1.0);
        let bank_dist = hydro.river_distance - w_half;
        let coast = hydro.base.coast.clamp(0.0, 1.0);
        let flux = hydro.river_flux.max(0.0);
        let flow = smoothstep_f32(flux.sqrt(), 0.5, 2.6);
        let estuary_flare = smoothstep_f32(w_half, 10.0, 30.0);
        let split_boost = if hydro.river_is_split { 0.36 } else { 0.0 };
        let lowland = 1.0 - smoothstep_f32(elev_sea, 8.0, 26.0);
        let delta_strength = ((0.70 * coast + 0.35 * estuary_flare + split_boost)
            * lowland
            * (0.35 + 0.65 * flow))
            .clamp(0.0, 1.0);

        // Steep rocky waterfall brinks and gorge rapids keep wet bedrock/cobble from
        // `river_bar_block` rather than lowland dirt/mud.
        if !dry && (t.relief.d4 >= 4 || t.relief.steep) {
            return None;
        }
        // On inland non-split rivers far from coastal deltas, defer to `river_bar_block` so
        // upland gravel/cobble bars are not shadowed by delta Zone 5 floodplain painting.
        if dry && delta_strength < 0.06 && !hydro.river_is_split {
            return None;
        }

        // Lateral reach scales continuously from a narrow inland riparian ribbon to a wide
        // delta/estuary/marsh envelope on coastal mouths and braided distributary islands.
        let bank_span = (2.5 + 0.22 * w_half) + delta_strength * (11.0 + 0.85 * w_half);
        if bank_dist > bank_span + 6.0 {
            return None;
        }
        if dry && elev_water > 4.0 + 6.0 * delta_strength + 2.5 {
            return None;
        }

        let water_depth = t.water_depth.unwrap_or_else(|| {
            if hydro.has_water() {
                (hydro.river_water_y.floor() as i32 - t.y).max(0)
            } else if t.y < sea as i32 {
                sea as i32 - t.y
            } else {
                0
            }
        });
        if !dry && !(1..=6).contains(&water_depth) {
            return None;
        }

        // Submerged delta channels, mouth bars, and shallow estuarine shoals (1..=6 blocks deep).
        if !dry {
            let surf = cache.surf(self, x, z);
            let patch = cache.patch(self, x, z);
            let micro = cache.small(self, x, z) * (1.0 / 3.0);
            let fine = cache.swamp(self, x, z);
            // Multi-octave noise-feathered outer edge so submerged delta bars taper organically
            // into coastal sand/seabed with zero sharp geometric border.
            let sub_span = 0.35 * bank_span;
            let sub_dist = bank_dist + 2.6 * patch + 1.4 * surf + 1.0 * micro;
            if sub_dist > sub_span + 1.5 {
                return None;
            }
            let sub_env = 1.0 - smoothstep_f32(sub_dist, sub_span * 0.45, sub_span + 1.5);
            if sub_env < 0.40 && sub_env < 0.18 + 0.22 * (0.5 + 0.5 * fine + 0.3 * micro) {
                return None;
            }
            let b = biome();
            if is_badlands(b) || matches!(b, Biome::MushroomFields | Biome::StonyShore) {
                return None;
            }
            let seaward = smoothstep_f32(coast, 0.38, 0.85);
            let center_t = 1.0 - (hydro.river_distance / w_half).clamp(0.0, 1.0);
            let bed_energy = (0.45 * flow + 0.35 * center_t + 0.20 * micro).clamp(0.0, 1.0);

            // Seaward sandy shoals & submerged mouth bars (prefer natural sand over flat gravel).
            if seaward > 0.32 && water_depth <= 5 {
                let gravel_n = cache.gravel(self, x, z);
                if 0.35 * gravel_n + 0.35 * surf + 0.30 * patch + 0.25 * micro > -0.35 {
                    return Some(sand_or_sandstone(t.ceiling));
                }
            }
            // High-energy gravel/shingle riffles & thalweg bars (inland / non-seaward reaches).
            if seaward < 0.55
                && bed_energy > 0.66
                && (micro > 0.32 || (cache.gravel(self, x, z) + 0.45 * patch) < -0.12)
            {
                return Some(gravel_or_stone(t.ceiling));
            }
            // Silty clay lenses on channel slopes & delta beds.
            if patch + 0.40 * micro > 0.18 {
                return Some(Block::Clay);
            }
            // Wet organic mud & silt in deltas, estuaries, and distributaries.
            if delta_strength > 0.15 || hydro.river_is_split {
                if fine > -0.25 {
                    return Some(Block::Mud);
                }
                if micro > 0.15 {
                    return Some(Block::CoarseDirt);
                }
                return Some(Block::Dirt);
            }
            // Ordinary shallow lowland riverbeds: organic gravel/sand/dirt mix.
            if cache.gravel(self, x, z) + 0.40 * patch < -0.15 {
                return Some(gravel_or_stone(t.ceiling));
            }
            if patch > 0.15 {
                return Some(sand_or_sandstone(t.ceiling));
            }
            return Some(Block::Dirt);
        }

        // Dry / emergent delta plain, tidal mudflat, gravel bar, marsh island, or barrier spit.
        // Noise-warp both lateral distance and elevation before thresholding to prevent rings.
        let surf = cache.surf(self, x, z);
        let patch = cache.patch(self, x, z);
        let micro = cache.small(self, x, z) * (1.0 / 3.0);
        let fine = cache.swamp(self, x, z);

        let dist_warped = bank_dist + 3.2 * patch + 1.5 * micro + 0.6 * fine;
        let max_elev = (2.5 + 4.5 * delta_strength + 1.4 * surf + 0.7 * patch).max(1.5);
        let elev_warped = elev_water + 1.1 * patch + 0.65 * micro + 0.35 * fine;

        let lat_t = 1.0 - smoothstep_f32(dist_warped, -1.0, bank_span);
        let elev_t = 1.0 - smoothstep_f32(elev_warped, 0.2, max_elev);
        let envelope = lat_t * elev_t;
        if envelope <= 0.02 {
            return None;
        }
        // Multi-octave noise-feathered outer rim so delta bars taper organically into coastal
        // sand/biome ground with zero sharp geometric border.
        if envelope < 0.42
            && envelope < 0.18 + 0.24 * (0.5 + 0.35 * fine + 0.35 * patch + 0.30 * micro)
        {
            return None;
        }

        let b = biome();
        if is_badlands(b) || matches!(b, Biome::MushroomFields | Biome::StonyShore) {
            return None;
        }

        // Continuous wetness field (0..1) from water-table height, channel proximity, and coast.
        let wetness = (0.55
            * (1.0 - smoothstep_f32(elev_warped, -0.4, 3.0 + 1.5 * delta_strength))
            + 0.45 * (1.0 - smoothstep_f32(dist_warped, -1.0, 0.55 * bank_span))
            + 0.15 * delta_strength * (0.5 + 0.5 * surf)
            + 0.12 * micro)
            .clamp(0.0, 1.0);

        // Frozen / polar deltas: keep only an unfrozen silt/gravel waterline; snow rules win above.
        if is_frozen_delta_biome(b) {
            if elev_warped > 1.8 || dist_warped > 3.5 + 1.5 * micro {
                return None;
            }
            let m = 0.50 * patch + 0.35 * micro + 0.15 * fine;
            if m > 0.28 {
                return Some(Block::Clay);
            }
            if cache.gravel(self, x, z) < 0.05 {
                return Some(gravel_or_stone(t.ceiling));
            }
            return Some(if fine > 0.0 {
                Block::CoarseDirt
            } else {
                Block::Mud
            });
        }

        // Arid desert deltas (Nile-style): sandy spits, wet mud/clay margins, and lush oasis
        // grass/moss only on the wettest low delta islands.
        if b == Biome::Desert {
            if elev_warped > 2.4 && delta_strength < 0.35 {
                return None;
            }
            if delta_strength > 0.35 && wetness > 0.62 && elev_warped <= 1.8 && patch > 0.10 {
                return Some(if fine > 0.25 && wetness > 0.72 {
                    Block::MossBlock
                } else {
                    Block::GrassBlock
                });
            }
            if wetness > 0.64 && elev_warped <= 2.0 {
                let m = 0.50 * patch + 0.35 * micro + 0.15 * fine;
                if m > 0.32 {
                    return Some(Block::Clay);
                }
                if m > -0.10 {
                    return Some(Block::Mud);
                }
                return Some(Block::CoarseDirt);
            }
            return Some(sand_or_sandstone(t.ceiling));
        }

        let gravel_n = cache.gravel(self, x, z);

        // Spec D6: Emergent mid-channel braided shoal islands (`dry && river_distance < w_half`):
        // sand/gravel fringes grading to GrassBlock interiors.
        if hydro.river_distance < w_half && w_half >= 13.0 {
            let edge_t = (hydro.river_distance / w_half).clamp(0.0, 1.0);
            if elev_water > 0.45 && edge_t < 0.58 && patch + 0.30 * micro > -0.10 {
                return Some(Block::GrassBlock);
            }
            if gravel_n < -0.15 {
                return Some(gravel_or_stone(t.ceiling));
            }
            return Some(sand_or_sandstone(t.ceiling));
        }

        // Continuous geomorphic sub-environment scores:
        // 1. Seaward sandy barrier spits & shoal ridges.
        let spit_score = smoothstep_f32(coast, 0.42, 0.88)
            * (1.0 - smoothstep_f32(elev_sea + 0.9 * patch, 2.5, 6.0))
            * (0.55 + 0.45 * (0.55 * gravel_n + 0.30 * surf + 0.15 * micro));
        // 2. High-energy gravel & coarse-dirt point bars.
        let bar_score = (0.35 + 0.65 * flow)
            * (1.0 - smoothstep_f32(dist_warped, 0.0, 0.60 * bank_span))
            * (1.0 - smoothstep_f32(elev_warped, 1.0, 4.0))
            * (0.50 + 0.50 * (-gravel_n * 0.60 + 0.40 * micro));
        // 3. Lush marsh & reed-friendly delta islands.
        let marsh_score = smoothstep_f32(delta_strength, 0.12, 0.55)
            * (1.0 - smoothstep_f32(elev_warped, 2.0, 5.5))
            * (0.50
                + 0.35 * patch
                + 0.15 * surf
                + if hydro.river_is_split { 0.18 } else { 0.0 });

        // Spec D6: Intertidal salt-marsh creeks (`elev_water <= 0.15`) -> Mud/Clay, and
        // emergent salt-marsh platforms (`0.2..1.1m`) where marsh dominates over bars/spits.
        if delta_strength > 0.15 && coast > 0.20 && marsh_score >= bar_score {
            if elev_water <= 0.15 && gravel_n > -0.25 {
                return Some(if patch + 0.35 * micro > 0.20 {
                    Block::Clay
                } else {
                    Block::Mud
                });
            }
            if (0.2..=1.1).contains(&elev_water) && wetness > 0.65 && marsh_score >= spit_score {
                let m_mix = 0.50 * patch + 0.30 * fine + 0.20 * micro;
                if m_mix > 0.22 {
                    return Some(Block::MossBlock);
                }
                if m_mix > -0.18 {
                    return Some(Block::GrassBlock);
                }
                return Some(Block::Mud);
            }
        }

        // Zone 1: Seaward barrier spits & sandy shoal ridges.
        if spit_score > 0.48 && spit_score >= marsh_score && spit_score >= bar_score {
            if elev_warped > 2.0 && patch + 0.35 * micro > 0.28 {
                return Some(if fine > 0.15 {
                    Block::GrassBlock
                } else {
                    Block::CoarseDirt
                });
            }
            if elev_warped < 1.2 && fine > 0.42 && gravel_n < 0.0 {
                return Some(gravel_or_stone(t.ceiling));
            }
            if wetness > 0.72 && patch < -0.32 {
                return Some(if fine > 0.0 { Block::Clay } else { Block::Mud });
            }
            return Some(sand_or_sandstone(t.ceiling));
        }

        // Zone 2: Very wet tidal mudflats & silt margins (noise-feathered boundary so mudflats
        // blend organically into marsh islands and sandy spits without monotonous mud slabs).
        let mud_wet_thresh = 0.64 + 0.08 * patch + 0.05 * micro;
        let mud_bar_ceil = 0.58 + 0.06 * micro;
        if wetness >= mud_wet_thresh && bar_score < mud_bar_ceil {
            if elev_warped > 0.55 && patch > 0.22 && fine > 0.20 {
                return Some(if surf > 0.0 {
                    Block::MossBlock
                } else {
                    Block::GrassBlock
                });
            }
            let silt_m = 0.50 * patch + 0.35 * micro + 0.15 * fine;
            if silt_m > 0.34 {
                return Some(Block::Clay);
            }
            if silt_m > 0.08 {
                return Some(Block::Mud);
            }
            if coast > 0.35 && gravel_n > 0.05 {
                return Some(sand_or_sandstone(t.ceiling));
            }
            if silt_m > -0.22 {
                return Some(if fine > 0.08 { Block::Dirt } else { Block::Mud });
            }
            return Some(Block::CoarseDirt);
        }

        // Zone 3: Coarse dirt, sand & gravel point bars / mid-delta sediment bars.
        // On coastal deltas (`coast > 0.35`), blend multi-octave noise to prevent large flat
        // gray gravel sheets and transition organically into sandy coastal bars.
        if bar_score >= 0.50 && bar_score >= marsh_score {
            let coastal_sand_bias = smoothstep_f32(coast, 0.35, 0.72);
            let bar_mix = 0.45 * gravel_n + 0.35 * patch + 0.20 * micro;
            if coastal_sand_bias > 0.25 && bar_mix > -0.22 - 0.30 * coastal_sand_bias {
                return Some(sand_or_sandstone(t.ceiling));
            }
            if flow > 0.35 && coastal_sand_bias < 0.60 && (bar_mix < -0.18 || micro > 0.35) {
                return Some(gravel_or_stone(t.ceiling));
            }
            if coast > 0.30 && (gravel_n + 0.40 * patch) > 0.10 {
                return Some(sand_or_sandstone(t.ceiling));
            }
            return Some(if fine > 0.05 {
                Block::CoarseDirt
            } else {
                Block::Dirt
            });
        }

        // Zone 4: Lush marsh & reed-friendly delta islands.
        if marsh_score >= 0.36 {
            // Waterline reed-friendly edge (warped width so the margin meanders organically).
            if elev_warped <= 1.1 && bank_dist < 2.8 + 1.6 * patch + 1.2 * micro {
                let edge_m = 0.45 * patch + 0.35 * micro + 0.20 * fine;
                if edge_m > 0.28 {
                    return Some(Block::Clay);
                }
                if edge_m > -0.05 {
                    return Some(Block::GrassBlock);
                }
                if edge_m > -0.35 {
                    return Some(sand_or_sandstone(t.ceiling));
                }
                return Some(Block::Mud);
            }
            // Wet emerald marsh cushions.
            if wetness > 0.44 && patch + 0.40 * micro > 0.10 {
                return Some(if fine > -0.25 {
                    Block::MossBlock
                } else {
                    Block::GrassBlock
                });
            }
            // Soggy mud hollows inside the marsh.
            if elev_warped < 1.3 && patch < -0.28 && fine < 0.10 {
                return Some(Block::Mud);
            }
            // Organic peat / humus hummocks.
            if surf < -0.20 && micro > 0.18 {
                return Some(if fine > 0.0 {
                    Block::Podzol
                } else {
                    Block::CoarseDirt
                });
            }
            return Some(Block::GrassBlock);
        }

        // Zone 5: Outer floodplain & inland riparian margin.
        let m = 0.45 * patch + 0.35 * micro + 0.20 * fine;
        if wetness > 0.50 {
            if m > 0.30 {
                return Some(Block::Clay);
            }
            if m > -0.05 {
                return Some(Block::Mud);
            }
            if m > -0.35 {
                return Some(Block::CoarseDirt);
            }
            return Some(sand_or_sandstone(t.ceiling));
        }
        if m > 0.32 {
            Some(Block::CoarseDirt)
        } else if m > -0.10 {
            Some(Block::GrassBlock)
        } else if coast > 0.45 {
            Some(sand_or_sandstone(t.ceiling))
        } else {
            Some(Block::Dirt)
        }
    }

    /// Continuous coastal bluff, beach shingle/dune, stony headland, and beach-to-inland
    /// transition painting driven by `hydro.base.coast`, elevation above sea level, and relief.
    ///
    /// Returns `None` inland (`coast <= 0.25`), underwater, above [`ROCK_FROM`], or in arid
    /// badlands/desert/swamp/mushroom biomes so standard rules apply untouched.
    #[must_use]
    pub fn coastal_surface_block(&self, t: &TopInput, hydro: &HydroColumn) -> Option<Block> {
        let mut cache = ColNoise::default();
        self.coastal_surface_block_cached(t, hydro, &mut || t.biome, &mut cache)
    }

    /// Lazy-biome, noise-cached implementation of [`Self::coastal_surface_block`].
    fn coastal_surface_block_cached(
        &self,
        t: &TopInput,
        hydro: &HydroColumn,
        biome: &mut dyn FnMut() -> Biome,
        cache: &mut ColNoise,
    ) -> Option<Block> {
        let dry = !hydro.has_water() && t.water_depth.is_none_or(|d| d <= 0);
        let coast = hydro.base.coast.clamp(0.0, 1.0);
        let sea = crate::field::SEA_LEVEL as i32;
        if !dry || t.y < sea || t.y >= ROCK_FROM || coast <= 0.25 {
            return None;
        }

        let b = biome();
        if is_badlands(b)
            || matches!(
                b,
                Biome::Desert | Biome::MushroomFields | Biome::Swamp | Biome::MangroveSwamp
            )
        {
            return None;
        }

        let (x, z, y) = (t.x, t.z, t.y);
        let d4 = t.relief.d4;
        let elev = (y - sea) as f32;
        let surf = cache.surf(self, x, z);
        let patch = cache.patch(self, x, z);
        let gravel = cache.gravel(self, x, z);
        let fine = cache.swamp(self, x, z);

        // Compute the same continuous cliff_d4 threshold used in `top_block_plain` so sheer
        // coastal sea-cliffs (`d4 >= cliff_d4`) still fall through to geological bedrock strata.
        let y_jit = cache.y_jit(self, x, z);
        let cliff_base_y = LOWLAND_CLIFF_Y.saturating_add(y_jit);
        let t_elev = ((y.saturating_sub(cliff_base_y)) as f32 / CLIFF_TRANSITION_SPAN as f32)
            .clamp(0.0, 1.0);
        let cliff_d4 =
            LOWLAND_CLIFF_D4 - (t_elev * (LOWLAND_CLIFF_D4 - ROCK_D4) as f32).round() as i32;
        if d4 >= cliff_d4 {
            return None;
        }

        // 1. Coastal bluffs & sea-cliff aprons (moderate-to-steep slopes near the coast).
        if coast > 0.30 && y >= 65 && d4 >= 3 {
            // Sandy beaches on steep bluffs expose coherent sandstone rather than loose sand.
            if matches!(b, Biome::Beach | Biome::SnowyBeach) {
                if d4 >= 4 {
                    return Some(Block::Sandstone);
                }
                // Wave-cut toe of a sandy bluff: mixed sandstone/gravel/sand.
                if elev <= 8.0 && gravel < -0.10 {
                    return Some(gravel_or_stone(t.ceiling));
                }
                if patch > 0.20 {
                    return Some(Block::Sandstone);
                }
                return Some(sand_or_sandstone(t.ceiling));
            }
            // Wave-washed rocky/temperate bluff toe (y = 65..72).
            if y <= 72 {
                if d4 >= 4 {
                    return Some(if gravel < -0.18 {
                        Block::Tuff
                    } else if patch < -0.10 {
                        Block::Andesite
                    } else {
                        gravel_or_stone(t.ceiling)
                    });
                }
                if gravel < 0.12 {
                    return Some(gravel_or_stone(t.ceiling));
                }
                if surf >= -0.10 {
                    return Some(Block::CoarseDirt);
                }
                return None;
            }
            // Mid-to-upper coastal bluff face (d4 = 4..cliff_d4-1): scree & exposed rock collar.
            if d4 >= 5 {
                return Some(if gravel < -0.20 {
                    Block::Tuff
                } else if patch < 0.05 {
                    Block::Andesite
                } else {
                    gravel_or_stone(t.ceiling)
                });
            }
            if d4 == 4 && coast > 0.38 && (surf >= -0.05 || patch >= 0.12) {
                return Some(if gravel < -0.22 {
                    gravel_or_stone(t.ceiling)
                } else {
                    Block::CoarseDirt
                });
            }
        }

        // 2. Stony headlands: richer andesite/tuff/shingle coastal variation.
        if b == Biome::StonyShore && coast > 0.35 {
            if elev <= 2.5 && gravel < 0.15 {
                return Some(gravel_or_stone(t.ceiling));
            }
            if patch < -0.26 {
                return Some(Block::Andesite);
            }
            if surf > 0.32 && patch > 0.08 {
                return Some(Block::Tuff);
            }
            return None;
        }

        // 3. Beaches: coherent waterline shingle bars and soft back-beach dune-grass transition.
        if matches!(b, Biome::Beach | Biome::SnowyBeach) && d4 <= 3 {
            // Waterline pebble/shingle stretches and sheltered clay pockets.
            if elev <= 2.5 && coast > 0.50 {
                if elev <= 1.2 && patch >= 0.46 && fine > 0.15 {
                    return Some(Block::Clay);
                }
                if gravel <= -0.28 && patch < 0.15 {
                    return Some(gravel_or_stone(t.ceiling));
                }
                return Some(sand_or_sandstone(t.ceiling));
            }
            // Back-beach berm & dune stabilization transition into inland biomes (temperate Beach).
            if b == Biome::Beach && elev >= 3.0 && d4 <= 2 {
                let elev_w = smoothstep_f32(elev + 1.2 * patch, 3.0, 8.5);
                let inland_w = 1.0 - smoothstep_f32(coast + 0.12 * surf, 0.42, 0.86);
                let dune_t = (0.55 * elev_w + 0.45 * inland_w).clamp(0.0, 1.0);
                if dune_t > 0.42 {
                    let m = patch + 0.30 * fine;
                    if dune_t > 0.72 && m > -0.10 {
                        return Some(Block::GrassBlock);
                    }
                    if m > 0.15 {
                        return Some(Block::GrassBlock);
                    }
                    if m > -0.20 {
                        return Some(Block::CoarseDirt);
                    }
                }
            }
            return None;
        }

        // 4. Inland temperate biomes right at sea level: soft shoreline fringe so grass/forest
        // doesn't form a razor-sharp wall against water or adjacent Beach biomes.
        if !is_frozen_delta_biome(b) && d4 <= 2 && coast > 0.68 {
            let elev_w = elev + 0.9 * patch + 0.35 * fine;
            if elev_w <= 1.6 && coast > 0.72 && patch < 0.25 {
                return Some(if gravel < -0.15 {
                    gravel_or_stone(t.ceiling)
                } else {
                    sand_or_sandstone(t.ceiling)
                });
            }
            if elev_w <= 3.4 && patch < -0.18 {
                return Some(if surf > 0.10 {
                    sand_or_sandstone(t.ceiling)
                } else {
                    Block::CoarseDirt
                });
            }
        }

        None
    }

    /// Layered geological strata, wet splash-zone moss, grassy rock ledges, and talus/scree
    /// aprons for steep river-carved gorge & waterfall amphitheater walls.
    ///
    /// Returns `None` outside steep non-arid, non-lake, non-braid river/gorge envelopes so
    /// braids, lakes, swamps, beaches, arid canyons, and lowland meanders remain untouched.
    fn gorge_cliff_block_cached(
        &self,
        t: &TopInput,
        hydro: &HydroColumn,
        biome: &mut dyn FnMut() -> Biome,
        cache: &mut ColNoise,
    ) -> Option<Block> {
        let dry = !hydro.has_water() && t.water_depth.is_none_or(|d| d <= 0);
        if !dry
            || hydro.river_is_lake
            || hydro.braid_activity > 0.25
            || hydro.river_half_width <= 0.5
            || !hydro.river_distance.is_finite()
            || t.y < 68
            || t.y >= ROCK_LOW
            || (t.relief.d4 < 2 && !t.relief.steep)
        {
            return None;
        }
        let dist = hydro.river_distance - hydro.river_half_width;
        let max_wall_dist = (hydro.river_half_width * 2.5 + 38.0).clamp(28.0, 62.0);
        if !dist.is_finite() || dist < -1.0 || dist > max_wall_dist {
            return None;
        }
        let b = biome();
        if is_badlands(b)
            || matches!(
                b,
                Biome::Desert
                    | Biome::Swamp
                    | Biome::MangroveSwamp
                    | Biome::MushroomFields
                    | Biome::Beach
                    | Biome::SnowyBeach
            )
        {
            return None;
        }

        let (x, z, y) = (t.x, t.z, t.y);
        let frozen = is_frozen_delta_biome(b);
        // Outside high-elevation frozen alpine gullies, keep the strict `d4 >= 3 || steep` gate
        // so lowland/temperate banks and meanders remain untouched.
        if t.relief.d4 < 3 && !t.relief.steep && !(frozen && y >= 110) {
            return None;
        }
        let surf = cache.surf(self, x, z);
        let patch = cache.patch(self, x, z);
        let gravel = cache.gravel(self, x, z);

        // 0. Frozen high-alpine rocky mountain gullies (`y >= 110`, e.g. SnowySlopes / FrozenPeaks):
        //    replace stark white-snow vs black-deepslate zebra stripes with cohesive boulder/scree
        //    and pale alpine granite/andesite rock that feathers organically into surrounding snow.
        if frozen && y >= 110 {
            if t.relief.d4 == 2 && !t.relief.steep {
                if dist <= 2.0 && surf + 0.45 * patch < 0.14 {
                    return Some(if gravel < 0.05 {
                        gravel_or_stone(t.ceiling)
                    } else if surf < -0.15 {
                        Block::Andesite
                    } else {
                        Block::Stone
                    });
                }
                return None;
            }
            if t.relief.d4 == 3 && !t.relief.steep {
                if patch > 0.38 && surf > 0.10 {
                    return None; // Natural snow drift pockets tucked on gentler gully shelves
                }
                if gravel < 0.12 {
                    return Some(gravel_or_stone(t.ceiling));
                }
                if surf < -0.10 {
                    return Some(Block::Tuff);
                }
                if patch < -0.20 {
                    return Some(Block::Stone);
                }
                return Some(Block::Andesite);
            }
            // Steep alpine gully bedrock & scree (pale-to-medium alpine rock strata, no harsh black bands)
            let bed_y = y as f32 + surf * 4.5 + patch * 2.0;
            let band = (bed_y / 3.0).floor().rem_euclid(8.0) as u8;
            return Some(match band {
                0 | 4 => Block::Andesite,
                1 | 5 => Block::Tuff,
                2 => {
                    if gravel < 0.15 {
                        gravel_or_stone(t.ceiling)
                    } else {
                        Block::Stone
                    }
                }
                3 => {
                    if gravel > 0.15 {
                        Block::Diorite
                    } else {
                        Block::Andesite
                    }
                }
                6 => Block::Stone,
                _ => {
                    if patch < -0.15 {
                        Block::Tuff
                    } else {
                        Block::Andesite
                    }
                }
            });
        }

        // 1. Stepped waterfall amphitheater ledges, mossy/grassy benches & basal talus treads
        //    (runs BEFORE steep-wall strata even when Hydro v2.1 sets `dist = -0.90`, so wide
        //    2–5 block terraced rock ledges on BOTH lower and upper halves of tall waterfall
        //    amphitheaters reliably catch lush moss, grass, and coarse-dirt treads! Note `d2`/`d4`
        //    measure 4- and 8-block spreads across neighboring 6 m cliff risers, whereas `!steep`
        //    cleanly isolates horizontal/gently-sloping bench treads from steep cliff risers).
        if (t.relief.d2 <= 2 || !t.relief.steep) && y < 380 {
            if !frozen {
                if patch >= 0.02 || (dist <= 7.5 && surf < -0.05) {
                    return Some(Block::MossBlock);
                }
                if y < 290 && patch >= -0.26 && surf >= -0.15 {
                    return Some(Block::GrassBlock);
                }
                if patch < -0.26 && gravel >= -0.05 {
                    return Some(Block::CoarseDirt);
                }
            }
            if gravel < 0.12 {
                return Some(gravel_or_stone(t.ceiling));
            }
            if surf < -0.10 {
                return Some(Block::Tuff);
            }
            return Some(Block::Andesite);
        }

        // 2. Moderate talus/scree slopes (`d4 == 3 && !steep`).
        if t.relief.d4 == 3 && !t.relief.steep {
            if !frozen && patch >= 0.20 && dist <= 22.0 {
                return Some(Block::MossBlock);
            }
            if !frozen && y < 280 && patch >= -0.05 && surf > 0.15 {
                return Some(Block::GrassBlock);
            }
            if gravel < 0.08 {
                return Some(gravel_or_stone(t.ceiling));
            }
            if patch < -0.18 {
                return Some(Block::CoarseDirt);
            }
            if surf < -0.15 {
                return Some(Block::Tuff);
            }
            if patch > 0.22 {
                return Some(Block::DripstoneBlock);
            }
            return Some(Block::Andesite);
        }

        // 3. Steep gorge / waterfall amphitheater cliff walls: undulating 12-band geological
        //    strata aligned with `strata_with_province` (`Tuff`, `Deepslate`, `DripstoneBlock`,
        //    `Andesite`, `Granite`, `Gravel`, `Diorite`, `Stone`) plus damp moss pockets in the
        //    spray zone on non-frozen cliffs (applies across ALL Hydro v2.1 wall distances!).
        if !frozen && dist <= 5.0 && patch >= 0.30 && surf > -0.15 {
            return Some(Block::MossBlock);
        }
        let bed_y = y as f32 + surf * 5.0 + patch * 2.0;
        let band = (bed_y / 2.6).floor().rem_euclid(12.0) as u8;
        let blk = match band {
            0 | 4 | 8 => Block::Tuff,
            1 | 6 => Block::Deepslate,
            2 | 9 => Block::DripstoneBlock,
            3 => {
                if !frozen && patch >= 0.22 && dist <= 20.0 {
                    Block::MossBlock
                } else {
                    Block::Andesite
                }
            }
            5 => {
                if gravel > 0.20 {
                    Block::Granite
                } else {
                    Block::DripstoneBlock
                }
            }
            7 => {
                if gravel < -0.15 {
                    gravel_or_stone(t.ceiling)
                } else {
                    Block::Andesite
                }
            }
            10 => {
                if gravel > 0.28 {
                    Block::Diorite
                } else if !frozen && patch >= 0.30 && dist <= 18.0 {
                    Block::MossBlock
                } else {
                    Block::Andesite
                }
            }
            _ => {
                if gravel < -0.25 {
                    Block::Andesite
                } else if patch > 0.32 {
                    Block::Tuff
                } else {
                    Block::Stone
                }
            }
        };
        Some(blk)
    }

    /// Like [`Self::top_block`], with hydrology context so inland lake shorelines, flowing
    /// rivers, coastal bluffs/beaches, and deltas/estuaries/floodplains receive natural pebble,
    /// gravel, cobble, mudflat, barrier-spit, dune, and marsh-island painting.
    #[must_use]
    pub fn top_block_with_hydro(&self, t: &TopInput, hydro: &HydroColumn) -> Block {
        self.top_block_lazy_with_hydro(t, hydro, || t.biome)
    }

    /// Like [`Self::top_block_lazy`], with hydrology context for inland lake shore collars,
    /// river gravel/cobble bars, coastal bluffs/beaches, and river delta/estuary/marsh painting.
    #[must_use]
    pub fn top_block_lazy_with_hydro(
        &self,
        t: &TopInput,
        hydro: &HydroColumn,
        biome: impl FnOnce() -> Biome,
    ) -> Block {
        let mut cache = ColNoise::default();
        let mut cached_biome: Option<Biome> = None;
        let mut biome_fn = Some(biome);
        let mut get_biome = || -> Biome {
            if let Some(b) = cached_biome {
                b
            } else {
                let b = (biome_fn.take().expect("biome evaluated at most once"))();
                cached_biome = Some(b);
                b
            }
        };
        if let Some(shore) = self.lake_shore_block_cached(t, hydro, &mut get_biome, &mut cache) {
            return self.vein_or(shore, t.x, t.y, t.z, t.ceiling);
        }
        if let Some(braid) = self.braid_bar_block_cached(t, hydro, &mut get_biome, &mut cache) {
            return braid;
        }
        if let Some(delta) =
            self.delta_surface_block_cached(t, hydro, &mut get_biome, &mut cache)
        {
            return delta;
        }
        if let Some(bar) = self.river_bar_block_cached(t, hydro, &mut get_biome, &mut cache) {
            return self.vein_or(bar, t.x, t.y, t.z, t.ceiling);
        }
        if let Some(coastal) =
            self.coastal_surface_block_cached(t, hydro, &mut get_biome, &mut cache)
        {
            return if t.ceiling {
                coastal
            } else {
                self.vein_or(coastal, t.x, t.y, t.z, t.ceiling)
            };
        }
        if let Some(gorge) = self.gorge_cliff_block_cached(t, hydro, &mut get_biome, &mut cache) {
            return self.vein_or(gorge, t.x, t.y, t.z, t.ceiling);
        }
        let suppress_disks = hydro.river_distance.is_finite()
            || hydro.river_is_lake
            || hydro.base.coast > 0.05
            || (t.water_depth.is_some() && t.y >= 46);
        let b = self.top_block_plain_with_geom(t, None, !suppress_disks, get_biome, &mut cache);
        self.vein_or(b, t.x, t.y, t.z, t.ceiling)
    }

    /// Full surface classification combining hydrology (lake shores, river gravel/cobble bars,
    /// coastal bluffs/beaches, and deltas/estuaries) and local terrain geometry (wind-scoured
    /// alpine ridge crests and lowland aspect/curvature soil & outcrop variation).
    #[must_use]
    pub fn top_block_with_geom_and_hydro(
        &self,
        t: &TopInput,
        hydro: &HydroColumn,
        geom: crate::snow_band::TerrainGeom,
    ) -> Block {
        self.top_block_lazy_with_geom_and_hydro(t, hydro, geom, || t.biome)
    }

    /// Lazy-biome variant of [`Self::top_block_with_geom_and_hydro`].
    #[must_use]
    pub fn top_block_lazy_with_geom_and_hydro(
        &self,
        t: &TopInput,
        hydro: &HydroColumn,
        geom: crate::snow_band::TerrainGeom,
        biome: impl FnOnce() -> Biome,
    ) -> Block {
        let mut cache = ColNoise::default();
        let mut cached_biome: Option<Biome> = None;
        let mut biome_fn = Some(biome);
        let mut get_biome = || -> Biome {
            if let Some(b) = cached_biome {
                b
            } else {
                let b = (biome_fn.take().expect("biome evaluated at most once"))();
                cached_biome = Some(b);
                b
            }
        };
        if let Some(shore) = self.lake_shore_block_cached(t, hydro, &mut get_biome, &mut cache) {
            return self.vein_or(shore, t.x, t.y, t.z, t.ceiling);
        }
        if let Some(braid) = self.braid_bar_block_cached(t, hydro, &mut get_biome, &mut cache) {
            return braid;
        }
        if let Some(delta) =
            self.delta_surface_block_cached(t, hydro, &mut get_biome, &mut cache)
        {
            return delta;
        }
        if let Some(bar) = self.river_bar_block_cached(t, hydro, &mut get_biome, &mut cache) {
            return self.vein_or(bar, t.x, t.y, t.z, t.ceiling);
        }
        if let Some(coastal) =
            self.coastal_surface_block_cached(t, hydro, &mut get_biome, &mut cache)
        {
            return if t.ceiling {
                coastal
            } else {
                self.vein_or(coastal, t.x, t.y, t.z, t.ceiling)
            };
        }
        if let Some(gorge) = self.gorge_cliff_block_cached(t, hydro, &mut get_biome, &mut cache) {
            return self.vein_or(gorge, t.x, t.y, t.z, t.ceiling);
        }
        let dry = !hydro.has_water() && t.water_depth.is_none_or(|d| d <= 0);
        if dry && t.y >= ROCK_FROM - 80 {
            let c_jit = (crate::dither::value_dither(t.x, t.z) - 0.5) * 0.08;
            // Sharp wind-scoured ridge crests expose bedrock strata (except arid/mesa rims
            // below 850 + y_jit, which keep their terracotta/sandstone caprock & canyon walls).
            if geom.curvature <= crate::snow_band::RIDGE_CURV_BARE + c_jit {
                let y_jit = cache.y_jit(self, t.x, t.z);
                if t.y >= ROCK_FROM.saturating_add(y_jit) {
                    if t.y < 850_i32.saturating_add(y_jit) {
                        let b = get_biome();
                        if let Some(arid) = self.arid_canyon_surface(t, b, &mut cache) {
                            return self.vein_or(arid, t.x, t.y, t.z, t.ceiling);
                        }
                    }
                    let b = self.strata(t.x, t.y, t.z, t.field_height);
                    return self.vein_or(b, t.x, t.y, t.z, t.ceiling);
                }
            }
            // Moderately scoured alpine ridge shoulders shed soil into rocky scree/strata.
            if t.y >= ROCK_LOW - 80
                && geom.curvature < crate::snow_band::RIDGE_CURV_START + c_jit
                && t.relief.d4 >= VEG_D4
            {
                let y_jit = cache.y_jit(self, t.x, t.z);
                if t.y >= ROCK_LOW.saturating_add(y_jit) {
                    if t.y < 850_i32.saturating_add(y_jit) {
                        let b = get_biome();
                        if let Some(arid) = self.arid_canyon_surface(t, b, &mut cache) {
                            return self.vein_or(arid, t.x, t.y, t.z, t.ceiling);
                        }
                    }
                    let b = if geom.curvature <= -0.25 + c_jit {
                        self.strata(t.x, t.y, t.z, t.field_height)
                    } else if cache.gravel(self, t.x, t.z) >= 0.05 {
                        gravel_or_stone(t.ceiling)
                    } else {
                        Block::Andesite
                    };
                    return self.vein_or(b, t.x, t.y, t.z, t.ceiling);
                }
            }
        }
        if dry && t.y >= 66 && t.y < ROCK_FROM {
            // Walking-scale lowland & foothill aspect/curvature variation:
            // - Convex rocky spurs expose tuff/andesite/gravel outcrops or thinned coarse dirt.
            // - Shady north-facing slopes & concave hollows retain moisture -> subtle moss pockets.
            // - Sun-baked south-facing slopes dry out -> subtle coarse dirt on moderate slopes.
            // Strictly skipped when `geom` is flat/neutral, or in arid/frozen/coastal/swamp biomes.
            if geom.aspect.abs() > 0.20 || geom.curvature.abs() > 0.08 || geom.slope > 0.55 {
                let b = get_biome();
                if !is_badlands(b)
                    && !is_frozen_delta_biome(b)
                    && !matches!(
                        b,
                        Biome::Desert
                            | Biome::Beach
                            | Biome::SnowyBeach
                            | Biome::StonyShore
                            | Biome::Swamp
                            | Biome::MangroveSwamp
                            | Biome::MushroomFields
                    )
                {
                    let expos = geom.outcrop_exposure();
                    let moist = geom.moisture_bias();
                    let patch = cache.patch(self, t.x, t.z);
                    if expos >= 0.62 && t.y >= 88 && t.relief.d4 >= 3 {
                        let gravel = cache.gravel(self, t.x, t.z);
                        let blk = if expos >= 0.78 || t.relief.d4 >= 4 {
                            if gravel < -0.15 {
                                Block::Tuff
                            } else if patch < 0.05 {
                                Block::Andesite
                            } else {
                                gravel_or_stone(t.ceiling)
                            }
                        } else {
                            Block::CoarseDirt
                        };
                        return self.vein_or(blk, t.x, t.y, t.z, t.ceiling);
                    }
                    // Spec E2: Flood-basalt trap riser palette (`slope > 0.90`): dark columnar
                    // Deepslate with Tuff/Andesite interbeds on sheer volcanic trap steps.
                    if geom.slope > 0.90 && t.y >= 88 {
                        let b_prov = crate::hash::value2(
                            self.seed,
                            0xBA5A_1700,
                            f64::from(t.x) / 7500.0,
                            f64::from(t.z) / 7500.0,
                        );
                        if b_prov > 0.50 {
                            let bed = (t.y.rem_euclid(7)) as u8;
                            let blk = if bed == 0 || (bed == 3 && patch > 0.15) {
                                Block::Tuff
                            } else if bed == 5 && patch < -0.10 {
                                Block::Andesite
                            } else {
                                Block::Deepslate
                            };
                            return self.vein_or(blk, t.x, t.y, t.z, t.ceiling);
                        }
                    }
                    // Spec F4: Continuous cliff-foot talus scree apron (`30°–38°` angle of repose
                    // or concave cliff-foot wedge `M_foot`), replacing discrete `d4 == 3` snaps.
                    if t.y >= 76 && geom.slope > 0.28 {
                        let s = geom.slope;
                        let k_pos = geom.curvature.max(0.0);
                        let m_foot = smoothstep_f32(s, 0.28, 0.58)
                            * (1.0 - smoothstep_f32(s, 1.05, 1.85))
                            * smoothstep_f32(k_pos, 0.008, 0.065);
                        let talus_w = m_foot.max(
                            smoothstep_f32(s, 0.55, 0.78) * (1.0 - smoothstep_f32(s, 0.85, 1.15)),
                        );
                        if talus_w > 0.42 {
                            let gravel = cache.gravel(self, t.x, t.z);
                            let blk = if gravel < 0.08 {
                                gravel_or_stone(t.ceiling)
                            } else if patch > 0.12 {
                                Block::Andesite
                            } else {
                                Block::CoarseDirt
                            };
                            return self.vein_or(blk, t.x, t.y, t.z, t.ceiling);
                        }
                    }
                    if moist >= 0.42 && t.relief.d4 <= 2 && patch >= 0.12 {
                        return Block::MossBlock;
                    }
                    if moist <= -0.42 && t.relief.d4 >= 2 && t.y >= 80 && patch <= 0.20 {
                        let surf = cache.surf(self, t.x, t.z);
                        if surf >= 0.10 {
                            return Block::CoarseDirt;
                        }
                    }
                }
            }
        }
        let suppress_disks = hydro.river_distance.is_finite()
            || hydro.river_is_lake
            || hydro.base.coast > 0.05
            || (t.water_depth.is_some() && t.y >= 46);
        let b =
            self.top_block_plain_with_geom(t, Some(geom), !suppress_disks, get_biome, &mut cache);
        self.vein_or(b, t.x, t.y, t.z, t.ceiling)
    }

    /// [`Self::top_block`] with the biome supplied lazily: `t.biome` is ignored and `biome()` is
    /// called at most once, only when the vanilla floor rule is reached (the ledge, veg and
    /// strata layers and the stone veins do not depend on the biome).
    #[must_use]
    pub fn top_block_lazy(&self, t: &TopInput, biome: impl FnOnce() -> Biome) -> Block {
        let mut cache = ColNoise::default();
        let b = self.top_block_plain(t, biome, &mut cache);
        self.vein_or(b, t.x, t.y, t.z, t.ceiling)
    }

    /// [`Self::top_block`] before the stone veins.
    fn top_block_plain(
        &self,
        t: &TopInput,
        biome: impl FnOnce() -> Biome,
        cache: &mut ColNoise,
    ) -> Block {
        self.top_block_plain_with_geom(t, None, true, biome, cache)
    }

    /// [`Self::top_block`] before the stone veins, optionally using [`crate::snow_band::TerrainGeom`]
    /// for aspect-coupled alpine treeline/tundra and concave cirque/talus aprons.
    fn top_block_plain_with_geom(
        &self,
        t: &TopInput,
        geom: Option<crate::snow_band::TerrainGeom>,
        allow_disks: bool,
        biome: impl FnOnce() -> Biome,
        cache: &mut ColNoise,
    ) -> Block {
        let (x, z, y) = (t.x, t.z, t.y);
        let dry = t.water_depth.is_none_or(|d| d <= 0);

        let mut cached_biome: Option<Biome> = None;
        let mut biome_fn = Some(biome);
        let mut get_biome =
            || -> Biome { *cached_biome.get_or_insert_with(|| biome_fn.take().unwrap()()) };

        // Mountain cover, alpine meadow -> tundra -> scree -> cliff transitions above `rock_from`.
        // Since |y_jit| <= 69, `rock_from = 260 + y_jit >= 191 > 190`, so `y < 190` cannot enter.
        if y >= 190 {
            let y_jit = cache.y_jit(self, x, z);
            let rock_from = ROCK_FROM.saturating_add(y_jit);
            if y >= rock_from {
                if !dry {
                    if y < 850_i32.saturating_add(y_jit) {
                        let b = get_biome();
                        if is_badlands(b) {
                            return if t.ceiling {
                                Block::RedSandstone
                            } else if t.relief.d4 >= ROCK_D4 {
                                self.band(x, y, z)
                            } else {
                                Block::RedSand
                            };
                        }
                        if b == Biome::Desert {
                            return if t.relief.d4 >= ROCK_D4 {
                                Block::Sandstone
                            } else {
                                sand_or_sandstone(t.ceiling)
                            };
                        }
                    }
                    if t.relief.d4 >= ROCK_D4 {
                        return self.strata(x, y, z, t.field_height);
                    }
                    let gravel = cache.gravel(self, x, z);
                    return if gravel >= -0.15 {
                        gravel_or_stone(t.ceiling)
                    } else if cache.patch(self, x, z) >= 0.25 {
                        Block::Andesite
                    } else {
                        Block::Dirt
                    };
                }
                let arid_ceiling = 850_i32.saturating_add(y_jit);
                if dry && y < arid_ceiling {
                    let b = get_biome();
                    if let Some(arid) = self.arid_canyon_surface(t, b, cache) {
                        return arid;
                    }
                }
                // Aspect-coupled alpine vegetation shift: shady north slopes transition to tundra/scree
                // ~40-55b lower (matching the lower north snowline), sunny south slopes hold veg higher.
                let aspect_y = geom.map_or(0, |g| (g.aspect.clamp(-1.0, 1.0) * 55.0).round() as i32);
                let rock_low = ROCK_LOW.saturating_add(y_jit);
                let alpine_tundra = ALPINE_TUNDRA_Y.saturating_add(y_jit).saturating_add(aspect_y);
                let veg_top = VEG_TOP.saturating_add(y_jit).saturating_add(aspect_y);
                let nival_top = (crate::snow_band::SNOW_FULL as i32)
                    .saturating_add(y_jit)
                    .saturating_add(aspect_y);
                // Concave cliff-foot / glacial cirque talus apron: where terrain curves concavely
                // at the base of alpine headwalls (y >= rock_low), deposit cobble/gravel/andesite
                // scree instead of lush grass.
                let concave_talus = geom.is_some_and(|g| {
                    let c_jit = (crate::dither::value_dither(x, z) - 0.5) * 0.06;
                    y >= rock_low && t.relief.d4 >= 1 && g.curvature > 0.07 + c_jit
                });
                // Gentle ledges: alpine meadow -> sub-nival tundra -> high alpine felsenmeer/scree.
                if t.relief.d2 <= LEDGE_D2 {
                    if concave_talus && y >= rock_low + 80 {
                        let gravel = cache.gravel(self, x, z);
                        let patch = cache.patch(self, x, z);
                        return if gravel >= 0.05 {
                            gravel_or_stone(t.ceiling)
                        } else if patch >= 0.20 {
                            Block::Stone
                        } else if patch >= -0.20 {
                            Block::Andesite
                        } else if y < alpine_tundra {
                            Block::CoarseDirt
                        } else {
                            Block::Tuff
                        };
                    }
                    if y < alpine_tundra {
                        let patch = cache.patch(self, x, z);
                        return if patch >= 0.22 {
                            Block::MossBlock
                        } else if cache.surf(self, x, z) >= 0.55 && patch < -0.20 {
                            Block::CoarseDirt
                        } else {
                            Block::GrassBlock
                        };
                    }
                    if y < veg_top {
                        let patch = cache.patch(self, x, z);
                        return if patch >= 0.20 {
                            Block::MossBlock
                        } else if patch >= -0.15 {
                            Block::CoarseDirt
                        } else if cache.gravel(self, x, z) >= 0.25 {
                            gravel_or_stone(t.ceiling)
                        } else if y < alpine_tundra + 150 {
                            Block::GrassBlock
                        } else {
                            Block::CoarseDirt
                        };
                    }
                    if y >= nival_top {
                        let gravel = cache.gravel(self, x, z);
                        let patch = cache.patch(self, x, z);
                        return if gravel >= 0.05 {
                            gravel_or_stone(t.ceiling)
                        } else if patch >= 0.20 {
                            Block::Stone
                        } else if patch >= -0.20 {
                            Block::Andesite
                        } else {
                            Block::Tuff
                        };
                    }
                    return if cache.gravel(self, x, z) >= 0.05 {
                        gravel_or_stone(t.ceiling)
                    } else {
                        let patch = cache.patch(self, x, z);
                        if patch >= 0.25 {
                            Block::Andesite
                        } else if patch >= -0.25 {
                            Block::CoarseDirt
                        } else {
                            Block::MossBlock
                        }
                    };
                }
                // Moderate slopes (d4 <= 2): meadow -> scree apron -> high alpine talus.
                if t.relief.d4 <= VEG_D4 {
                    if concave_talus {
                        let gravel = cache.gravel(self, x, z);
                        let patch = cache.patch(self, x, z);
                        return if gravel >= 0.0 {
                            gravel_or_stone(t.ceiling)
                        } else if patch >= 0.22 {
                            Block::Stone
                        } else if patch >= -0.20 {
                            Block::Andesite
                        } else if y < alpine_tundra {
                            Block::CoarseDirt
                        } else {
                            Block::Tuff
                        };
                    }
                    if y < alpine_tundra {
                        let patch = cache.patch(self, x, z);
                        return if patch >= 0.45 {
                            Block::CoarseDirt
                        } else if patch <= -0.35 && y >= rock_low - 100 {
                            Block::MossBlock
                        } else {
                            Block::GrassBlock
                        };
                    }
                    if y < veg_top {
                        if cache.gravel(self, x, z) >= 0.0 {
                            return gravel_or_stone(t.ceiling);
                        }
                        let patch = cache.patch(self, x, z);
                        return if patch >= 0.30 {
                            gravel_or_stone(t.ceiling)
                        } else if patch >= -0.25 {
                            Block::CoarseDirt
                        } else if y < veg_top - 120 {
                            Block::MossBlock
                        } else {
                            Block::Andesite
                        };
                    }
                    let gravel = cache.gravel(self, x, z);
                    let patch = cache.patch(self, x, z);
                    return if gravel >= -0.08 {
                        gravel_or_stone(t.ceiling)
                    } else if patch >= 0.22 {
                        Block::Stone
                    } else if patch >= -0.15 {
                        Block::Andesite
                    } else {
                        Block::Tuff
                    };
                }
                if y < rock_low && t.relief.d4 <= VEG_LOW_D4 {
                    let patch = cache.patch(self, x, z);
                    // Soft scree/talus transition at the steep edge (d4 == VEG_LOW_D4) near rock_low.
                    if t.relief.d4 == VEG_LOW_D4 && (y >= rock_low - 120 || patch >= 0.25) {
                        return if cache.gravel(self, x, z) >= 0.05 {
                            gravel_or_stone(t.ceiling)
                        } else if patch >= 0.45 {
                            Block::Andesite
                        } else {
                            Block::CoarseDirt
                        };
                    }
                    return if patch >= 0.50 {
                        Block::CoarseDirt
                    } else {
                        Block::GrassBlock
                    };
                }
                if t.relief.d4 >= ROCK_D4 {
                    return self.strata(x, y, z, t.field_height);
                }
            }
        }

        let b = get_biome();
        if dry && y > 68 {
            if let Some(arid) = self.arid_canyon_surface(t, b, cache) {
                return arid;
            }
        }

        // Lowland & foothill cliffs below `rock_from`: any dry steep cliff above sea level
        // exposes bedrock strata (except badlands, which keep their banded terracotta).
        // `cliff_d4` is always in `ROCK_D4..=LOWLAND_CLIFF_D4` (3..=6).
        if dry && y > 64 && t.relief.d4 >= ROCK_D4 - 1 {
            let cliff_d4 = cliff_d4_for(y, cache.y_jit(self, x, z));
            if t.relief.d4 >= cliff_d4 {
                if !matches!(
                    b,
                    Biome::Badlands | Biome::ErodedBadlands | Biome::WoodedBadlands
                ) {
                    return self.strata(x, y, z, t.field_height);
                }
                return self.vanilla_floor(t, b, allow_disks, cache);
            }
            // Steep lowland cliff-foot scree/talus collar just below the bedrock threshold.
            if y > 80 && t.relief.d4 == cliff_d4 - 1 {
                let surf = cache.surf(self, x, z);
                if surf >= 0.15 {
                    if !matches!(
                        b,
                        Biome::Badlands
                            | Biome::ErodedBadlands
                            | Biome::WoodedBadlands
                            | Biome::Desert
                            | Biome::Beach
                            | Biome::SnowyBeach
                    ) {
                        return if surf >= 0.45 {
                            gravel_or_stone(t.ceiling)
                        } else {
                            Block::CoarseDirt
                        };
                    }
                    return self.vanilla_floor(t, b, allow_disks, cache);
                }
            }
        }

        self.vanilla_floor(t, b, allow_disks, cache)
    }

    /// Caprock rimrock, banded sedimentary canyon walls, warm talus aprons, and subtle dry-wash
    /// beds for arid, mesa, badlands, and savanna plateau biomes. Returns `None` for non-arid
    /// biomes or columns that should fall through to standard rules.
    fn arid_canyon_surface(
        &self,
        t: &TopInput,
        biome: Biome,
        cache: &mut ColNoise,
    ) -> Option<Block> {
        let (x, z, y) = (t.x, t.z, t.y);
        let d4 = t.relief.d4;
        let d2 = t.relief.d2;
        let ceiling = t.ceiling;

        match biome {
            Biome::Badlands | Biome::ErodedBadlands | Biome::WoodedBadlands => {
                let rd = cache.rd(self, x, z);
                if y < 74 + rd {
                    return None;
                }
                let surf = cache.surf(self, x, z);
                // Steep canyon / mesa walls: exposed banded terracotta with resistant caprock rim.
                if d4 >= 4 || t.relief.steep {
                    if y >= 110 && d4 == 4 && surf >= 0.35 {
                        return Some(if cache.patch(self, x, z) >= 0.10 {
                            Block::RedSandstone
                        } else {
                            Block::Terracotta
                        });
                    }
                    return Some(self.band(x, y, z));
                }
                // Cliff-foot talus / scree apron on moderate slopes.
                if d4 == 3 {
                    return Some(if cache.patch(self, x, z) >= 0.25 {
                        Block::CoarseDirt
                    } else if surf >= -0.10 {
                        if ceiling {
                            Block::RedSandstone
                        } else {
                            Block::RedSand
                        }
                    } else {
                        self.band(x, y, z)
                    });
                }
                // WoodedBadlands plateau caps keep grass/coarse-dirt interiors with rimrock edges.
                if biome == Biome::WoodedBadlands && y >= 97 + 2 * rd {
                    if d4 == 2 && d2 >= 1 {
                        return Some(if surf >= 0.0 {
                            Block::RedSandstone
                        } else {
                            Block::Terracotta
                        });
                    }
                    return Some(if badlands_window(surf) {
                        Block::CoarseDirt
                    } else {
                        Block::GrassBlock
                    });
                }
                // Subtle dry wash / arroyo floor on flat low-to-mid badlands benches.
                if y < 360 && d2 <= 1 && surf.abs() < 0.09 {
                    let patch = cache.patch(self, x, z);
                    if patch < 0.0 {
                        return Some(if patch < -0.35 {
                            gravel_or_stone(ceiling)
                        } else if ceiling {
                            Block::RedSandstone
                        } else {
                            Block::RedSand
                        });
                    }
                }
                // Resistant caprock tableland and rimrock lip on elevated mesas.
                if y >= 110 {
                    if d2 <= 1 {
                        return Some(if cache.patch(self, x, z) >= 0.20 {
                            Block::RedSandstone
                        } else if surf >= 0.0 {
                            Block::Terracotta
                        } else {
                            Block::OrangeTerracotta
                        });
                    }
                    if d4 == 2 {
                        return Some(if surf >= 0.15 {
                            Block::RedSandstone
                        } else {
                            self.band(x, y, z)
                        });
                    }
                }
                Some(if badlands_window(surf) {
                    Block::Terracotta
                } else {
                    self.band(x, y, z)
                })
            }
            Biome::Desert => {
                // Steep desert canyon walls: sandstone with warm sedimentary terracotta streaks.
                if (y >= 110 && d4 >= 4)
                    || (d4 >= ROCK_D4 && d4 >= cliff_d4_for(y, cache.y_jit(self, x, z)))
                {
                    if y >= 100
                        && matches!(
                            self.band(x, y, z),
                            Block::OrangeTerracotta
                                | Block::YellowTerracotta
                                | Block::BrownTerracotta
                        )
                    {
                        return Some(Block::Terracotta);
                    }
                    return Some(Block::Sandstone);
                }
                // Desert talus / scree apron.
                if y >= 80 && d4 == 3 {
                    return Some(if cache.patch(self, x, z) >= 0.0 {
                        Block::Sandstone
                    } else if cache.surf(self, x, z) >= 0.25 {
                        Block::CoarseDirt
                    } else if ceiling {
                        Block::Sandstone
                    } else {
                        Block::Sand
                    });
                }
                // Dry wash / arroyo floor in flat arid basins & benches.
                if y >= 76 && y < 360 && d2 <= 1 && cache.surf(self, x, z).abs() < 0.08 {
                    let patch = cache.patch(self, x, z);
                    if patch < -0.05 {
                        return Some(if patch < -0.38 {
                            gravel_or_stone(ceiling)
                        } else {
                            Block::CoarseDirt
                        });
                    }
                }
                // Elevated desert mesa caprock rimrock.
                if y >= 130 && (d4 == 2 || (d2 <= 1 && cache.patch(self, x, z) >= 0.30)) {
                    return Some(Block::Sandstone);
                }
                Some(if ceiling {
                    Block::Sandstone
                } else {
                    Block::Sand
                })
            }
            Biome::SavannaPlateau | Biome::Savanna if y > 78 && d4 >= ROCK_D4 - 1 => {
                let y_jit = cache.y_jit(self, x, z);
                if y < 460_i32.saturating_add(y_jit) {
                    let cliff_d4 = cliff_d4_for(y, y_jit);
                    if d4 >= cliff_d4 {
                        return Some(if cache.patch(self, x, z) >= 0.10 {
                            Block::Terracotta
                        } else if cache.surf(self, x, z) >= -0.15 {
                            Block::Sandstone
                        } else {
                            self.strata(x, y, z, t.field_height)
                        });
                    }
                    if d4 == cliff_d4 - 1 {
                        return Some(if cache.surf(self, x, z) >= -0.10 {
                            Block::CoarseDirt
                        } else {
                            Block::Sandstone
                        });
                    }
                }
                None
            }
            _ => None,
        }
    }

    /// `minecraft:overworld/surface` at the floor of a column.
    fn vanilla_floor(
        &self,
        t: &TopInput,
        biome: Biome,
        allow_disks: bool,
        cache: &mut ColNoise,
    ) -> Block {
        let (x, z, y) = (t.x, t.z, t.y);
        let dry = t.water_depth.is_none_or(|d| d <= 0);
        let ceiling = t.ceiling;

        // overworld/surface: wooded_badlands grass patches, swamp and mangrove water.
        match biome {
            Biome::WoodedBadlands if y >= 97 + 2 * cache.rd(self, x, z) => {
                if badlands_window(cache.surf(self, x, z)) {
                    return Block::CoarseDirt;
                }
                // overworld/biome_surface/default
                return if dry { Block::GrassBlock } else { Block::Dirt };
            }
            Biome::Swamp if y == 62 && cache.swamp(self, x, z) >= 0.0 => {
                return Block::Water;
            }
            Biome::MangroveSwamp
                if (60..63).contains(&y) && cache.swamp(self, x, z) >= 0.0 =>
            {
                return Block::Water;
            }
            _ => {}
        }

        // overworld/surface: badlands floor.
        if matches!(
            biome,
            Biome::Badlands | Biome::ErodedBadlands | Biome::WoodedBadlands
        ) {
            if y >= 256 {
                return Block::OrangeTerracotta;
            }
            let rd = cache.rd(self, x, z);
            if y >= 74 + rd {
                return if badlands_window(cache.surf(self, x, z)) {
                    Block::Terracotta
                } else {
                    self.band(x, y, z)
                };
            }
            if dry {
                return if ceiling {
                    Block::RedSandstone
                } else {
                    Block::RedSand
                };
            }
            if rd > 0 {
                return Block::OrangeTerracotta;
            }
            if t.water_depth.is_none_or(|d| d <= 5 + rd) {
                return Block::WhiteTerracotta;
            }
            return gravel_or_stone(ceiling);
        }

        if dry {
            // overworld/surface: not_underwater floor.
            if matches!(biome, Biome::FrozenOcean | Biome::DeepFrozenOcean)
                && cache.rd(self, x, z) <= 0
            {
                return Block::Air;
            }
            return self.biome_surface(t, biome, cache);
        }

        let rd = cache.rd(self, x, z);
        if t.water_depth.is_none_or(|d| d <= 5 + rd) {
            // overworld/surface: not_under_deep_water floor.
            if matches!(biome, Biome::FrozenOcean | Biome::DeepFrozenOcean) && rd <= 0 {
                return Block::Water;
            }
            let b = self.under_biome_surface(t, biome, cache);
            return if allow_disks {
                self.disk_or(b, x, z, biome)
            } else {
                b
            };
        }

        // overworld/surface: deep floor.
        let b = match biome {
            Biome::FrozenPeaks | Biome::JaggedPeaks => Block::Stone,
            Biome::WarmOcean | Biome::LukewarmOcean | Biome::DeepLukewarmOcean => {
                sand_or_sandstone(ceiling)
            }
            _ => gravel_or_stone(ceiling),
        };
        if allow_disks {
            self.disk_or(b, x, z, biome)
        } else {
            b
        }
    }

    /// `overworld/biome_surface` of a dry floor.
    fn biome_surface(&self, t: &TopInput, biome: Biome, cache: &mut ColNoise) -> Block {
        let (x, z) = (t.x, t.z);
        let steep = t.relief.steep;
        let ceiling = t.ceiling;
        match biome {
            // overworld/biome_surface/frozen_peaks
            Biome::FrozenPeaks => {
                if steep || within(self.noise(&NOISE_PACKED_ICE, x, z), 0.0, 0.2) {
                    Block::PackedIce
                } else if within(self.noise(&NOISE_ICE, x, z), 0.0, 0.025) {
                    Block::Ice
                } else {
                    Block::SnowBlock
                }
            }
            // overworld/biome_surface/snowy_slopes
            Biome::SnowySlopes => {
                if steep {
                    Block::Stone
                } else if within(self.noise(&NOISE_POWDER, x, z), 0.35, 0.6) {
                    Block::PowderSnow
                } else {
                    Block::SnowBlock
                }
            }
            // overworld/biome_surface/jagged_peaks
            Biome::JaggedPeaks => {
                if steep {
                    Block::Stone
                } else {
                    Block::SnowBlock
                }
            }
            // overworld/biome_surface/grove
            Biome::Grove => {
                if within(self.noise(&NOISE_POWDER, x, z), 0.35, 0.6) {
                    Block::PowderSnow
                } else {
                    Block::SnowBlock
                }
            }
            // overworld/biome_surface/windswept_savanna
            Biome::WindsweptSavanna => {
                let surf = cache.surf(self, x, z);
                if surf >= 0.2121 {
                    Block::Stone
                } else if surf >= -0.06061 {
                    Block::CoarseDirt
                } else {
                    Block::GrassBlock
                }
            }
            // overworld/biome_surface/windswept_gravelly_hills
            Biome::WindsweptGravellyHills => {
                let surf = cache.surf(self, x, z);
                if surf >= 0.2424 {
                    gravel_or_stone(ceiling)
                } else if surf >= 0.1212 {
                    Block::Stone
                } else if surf >= -0.1212 {
                    Block::GrassBlock
                } else {
                    gravel_or_stone(ceiling)
                }
            }
            // overworld/biome_surface/old_growth_pine_taiga
            Biome::OldGrowthPineTaiga | Biome::OldGrowthSpruceTaiga => {
                let surf = cache.surf(self, x, z);
                if surf >= 0.2121 {
                    Block::CoarseDirt
                } else if surf >= -0.1152 {
                    Block::Podzol
                } else {
                    Block::GrassBlock
                }
            }
            // overworld/biome_surface/ice_spikes
            Biome::IceSpikes => Block::SnowBlock,
            // overworld/biome_surface/mushroom_fields
            Biome::MushroomFields => Block::Mycelium,
            // overworld/biome_surface/dappled_forest
            Biome::DappledForest => {
                if cache.small(self, x, z) >= 1.2 {
                    Block::CoarseDirt
                } else {
                    Block::GrassBlock
                }
            }
            // Natural forest floor & foothill slope variation (flat ground strictly satisfies
            // Block::is_soil(); rocky outcrops appear only on steep foothill slopes).
            Biome::Taiga | Biome::SnowyTaiga => {
                let patch = cache.patch(self, x, z);
                let surf = cache.surf(self, x, z);
                if t.relief.d4 >= 4 && t.y >= 105 {
                    let gravel = cache.gravel(self, x, z);
                    if gravel <= -0.20 {
                        return if patch < 0.0 {
                            Block::Tuff
                        } else {
                            Block::Andesite
                        };
                    }
                    if gravel >= 0.34 {
                        return gravel_or_stone(ceiling);
                    }
                }
                if patch >= 0.28 {
                    Block::Podzol
                } else if biome == Biome::Taiga && surf <= -0.38 && patch >= 0.16 {
                    Block::MossBlock
                } else if (surf >= 0.38 && patch >= 0.02) || (t.relief.d4 >= 3 && surf >= 0.15) {
                    Block::CoarseDirt
                } else {
                    Block::GrassBlock
                }
            }
            Biome::DarkForest | Biome::PaleGarden => {
                let patch = cache.patch(self, x, z);
                let surf = cache.surf(self, x, z);
                if t.relief.d4 >= 4 && t.y >= 105 {
                    let gravel = cache.gravel(self, x, z);
                    if gravel <= -0.22 {
                        return if patch < 0.0 {
                            Block::Tuff
                        } else {
                            Block::Andesite
                        };
                    }
                    if gravel >= 0.36 {
                        return gravel_or_stone(ceiling);
                    }
                }
                if patch >= 0.32 {
                    Block::Podzol
                } else if surf <= -0.30 && patch >= 0.05 {
                    Block::MossBlock
                } else if (patch <= -0.34 && surf >= 0.10) || (t.relief.d4 >= 3 && surf >= 0.18) {
                    Block::CoarseDirt
                } else {
                    Block::GrassBlock
                }
            }
            Biome::Forest
            | Biome::BirchForest
            | Biome::OldGrowthBirchForest
            | Biome::FlowerForest => {
                let patch = cache.patch(self, x, z);
                let surf = cache.surf(self, x, z);
                if t.relief.d4 >= 4 && t.y >= 105 {
                    let gravel = cache.gravel(self, x, z);
                    if gravel <= -0.20 {
                        return if patch < 0.0 {
                            Block::Tuff
                        } else {
                            Block::Andesite
                        };
                    }
                    if gravel >= 0.35 {
                        return gravel_or_stone(ceiling);
                    }
                }
                if (patch >= 0.36 && surf >= 0.05) || (t.y >= 115 && patch >= 0.24 && surf >= -0.10)
                {
                    Block::Podzol
                } else if (surf <= -0.38 && patch >= 0.28 && t.y <= 96)
                    || (surf <= -0.35 && patch >= 0.45)
                {
                    Block::MossBlock
                } else if (patch <= -0.30 && surf >= 0.18)
                    || (t.relief.d4 >= 3 && (surf >= 0.18 || patch <= -0.20))
                    || (t.relief.d4 >= 2 && surf >= 0.28 && patch >= -0.10)
                {
                    Block::CoarseDirt
                } else {
                    Block::GrassBlock
                }
            }
            Biome::WindsweptForest => {
                let patch = cache.patch(self, x, z);
                let surf = cache.surf(self, x, z);
                if t.relief.d4 >= 4 {
                    let gravel = cache.gravel(self, x, z);
                    if gravel <= -0.16 {
                        return if patch < 0.0 {
                            Block::Tuff
                        } else {
                            Block::Andesite
                        };
                    }
                    if surf >= 0.28 || gravel >= 0.30 {
                        return gravel_or_stone(ceiling);
                    }
                }
                if patch >= 0.32 {
                    Block::Podzol
                } else if surf <= -0.35 && patch >= 0.15 {
                    Block::MossBlock
                } else if surf >= 0.28 || (t.relief.d4 >= 3 && surf >= 0.05) {
                    Block::CoarseDirt
                } else {
                    Block::GrassBlock
                }
            }
            Biome::Jungle | Biome::BambooJungle | Biome::SparseJungle => {
                let patch = cache.patch(self, x, z);
                if patch >= 0.28 {
                    Block::MossBlock
                } else if patch <= -0.15 && cache.surf(self, x, z) >= 0.40 {
                    Block::Podzol
                } else {
                    Block::GrassBlock
                }
            }
            Biome::Meadow | Biome::CherryGrove => {
                let patch = cache.patch(self, x, z);
                let surf = cache.surf(self, x, z);
                if t.relief.d4 >= 4 && t.y >= 120 {
                    let gravel = cache.gravel(self, x, z);
                    if gravel <= -0.22 {
                        return if patch < 0.0 {
                            Block::Tuff
                        } else {
                            Block::Andesite
                        };
                    }
                    if gravel >= 0.36 {
                        return gravel_or_stone(ceiling);
                    }
                }
                if patch >= 0.44 || (surf <= -0.40 && patch >= 0.20) {
                    Block::MossBlock
                } else if t.relief.d4 >= 3 && t.y >= 100 && surf >= 0.22 {
                    Block::CoarseDirt
                } else {
                    Block::GrassBlock
                }
            }
            // Subtle, coherent plains ground variation (no noisy confetti):
            // damp low meadow hollows -> moss; dry/worn rises & hillsides -> coarse dirt;
            // steep rocky hillside breaks -> tuff/andesite/gravel outcrops.
            Biome::Plains | Biome::SunflowerPlains => {
                let patch = cache.patch(self, x, z);
                let surf = cache.surf(self, x, z);
                if t.relief.d4 >= 4 && t.y >= 88 {
                    let gravel = cache.gravel(self, x, z);
                    if gravel <= -0.22 {
                        return if patch < 0.0 {
                            Block::Tuff
                        } else {
                            Block::Andesite
                        };
                    }
                    if gravel >= 0.34 {
                        return gravel_or_stone(ceiling);
                    }
                    if surf >= 0.18 || patch >= 0.48 {
                        return Block::CoarseDirt;
                    }
                }
                if t.relief.d4 == 3 && surf >= 0.25 && patch >= -0.10 {
                    Block::CoarseDirt
                } else if t.relief.d4 <= 2 && t.y <= 84 && surf <= -0.42 && patch >= 0.28 {
                    Block::MossBlock
                } else if surf >= 0.44 && patch <= -0.18 {
                    Block::CoarseDirt
                } else {
                    Block::GrassBlock
                }
            }
            Biome::SnowyPlains => {
                let patch = cache.patch(self, x, z);
                let surf = cache.surf(self, x, z);
                if t.relief.d4 >= 4 && t.y >= 85 {
                    let gravel = cache.gravel(self, x, z);
                    if gravel <= -0.18 {
                        return gravel_or_stone(ceiling);
                    }
                    if surf >= 0.15 {
                        return Block::CoarseDirt;
                    }
                }
                if surf >= 0.42 && patch <= -0.15 {
                    Block::CoarseDirt
                } else {
                    Block::GrassBlock
                }
            }
            Biome::Savanna | Biome::SavannaPlateau => {
                let patch = cache.patch(self, x, z);
                let surf = cache.surf(self, x, z);
                if t.relief.d4 >= 4 && t.y >= 72 && cache.gravel(self, x, z) <= -0.25 {
                    Block::Sandstone
                } else if (t.relief.d4 >= 3 && t.y >= 72 && (surf >= 0.05 || patch >= 0.15))
                    || (surf >= 0.34 && patch <= 0.10)
                {
                    Block::CoarseDirt
                } else {
                    Block::GrassBlock
                }
            }
            Biome::Swamp => {
                if (63..=67).contains(&t.y) {
                    let patch = cache.patch(self, x, z);
                    if cache.surf(self, x, z) <= -0.25 && patch >= 0.25 {
                        return Block::MossBlock;
                    }
                    if t.y <= 64 && patch <= -0.35 {
                        return Block::Mud;
                    }
                }
                Block::GrassBlock
            }
            // The shared stone / sand biomes, then overworld/biome_surface/default.
            b => self
                .shared_surface(b, t, cache)
                .unwrap_or(Block::GrassBlock),
        }
    }

    /// The biome rules `biome_surface` and `under_biome_surface` share.
    fn shared_surface(&self, biome: Biome, t: &TopInput, cache: &mut ColNoise) -> Option<Block> {
        let (x, z) = (t.x, t.z);
        Some(match biome {
            // overworld/biome_surface/stony_peaks
            Biome::StonyPeaks => {
                if within(self.noise(&NOISE_CALCITE, x, z), -0.0125, 0.0125) {
                    Block::Calcite
                } else {
                    Block::Stone
                }
            }
            // overworld/biome_surface/stony_shore
            Biome::StonyShore => {
                if within(cache.gravel(self, x, z), -0.05, 0.05) {
                    gravel_or_stone(t.ceiling)
                } else {
                    Block::Stone
                }
            }
            // overworld/biome_surface/windswept_hills
            Biome::WindsweptHills if cache.surf(self, x, z) >= 0.1212 => Block::Stone,
            Biome::WarmOcean | Biome::Beach | Biome::SnowyBeach | Biome::Desert => {
                sand_or_sandstone(t.ceiling)
            }
            // overworld/biome_surface/dripstone_caves, sulfur_caves (bands omitted)
            Biome::DripstoneCaves | Biome::SulfurCaves => Block::Stone,
            // overworld/biome_surface/mangrove_swamp
            Biome::MangroveSwamp => Block::Mud,
            _ => return None,
        })
    }

    /// `overworld/under_biome_surface` of a floor under shallow water.
    fn under_biome_surface(&self, t: &TopInput, biome: Biome, cache: &mut ColNoise) -> Block {
        let (x, z) = (t.x, t.z);
        let steep = t.relief.steep;
        match biome {
            // overworld/under_biome_surface/frozen_peaks
            Biome::FrozenPeaks => {
                if steep || within(self.noise(&NOISE_PACKED_ICE, x, z), -0.5, 0.2) {
                    Block::PackedIce
                } else if within(self.noise(&NOISE_ICE, x, z), -0.0625, 0.025) {
                    Block::Ice
                } else {
                    Block::Dirt
                }
            }
            // overworld/under_biome_surface/snowy_slopes
            Biome::SnowySlopes => {
                if steep {
                    Block::Stone
                } else {
                    Block::Dirt
                }
            }
            // overworld/under_biome_surface/jagged_peaks
            Biome::JaggedPeaks => Block::Stone,
            // overworld/under_biome_surface/windswept_savanna
            Biome::WindsweptSavanna => {
                if cache.surf(self, x, z) >= 0.2121 {
                    Block::Stone
                } else {
                    Block::Dirt
                }
            }
            // overworld/under_biome_surface/windswept_gravelly_hills
            Biome::WindsweptGravellyHills => {
                let surf = cache.surf(self, x, z);
                if surf >= 0.2424 {
                    gravel_or_stone(t.ceiling)
                } else if surf >= 0.1212 {
                    Block::Stone
                } else if surf >= -0.1212 {
                    Block::Dirt
                } else {
                    gravel_or_stone(t.ceiling)
                }
            }
            // The shared rules, then overworld/under_biome_surface/default.
            b => self.shared_surface(b, t, cache).unwrap_or(Block::Dirt),
        }
    }
}

/// A further uniform draw from the hash `h`, independent per `i`.
#[inline]
fn sub(h: u64, i: u64) -> f32 {
    unit(mix64(h ^ i.wrapping_mul(0x9e37_79b9_7f4a_7c15)))
}

/// Disk kind weights (sand, clay, gravel) of a biome group, `None` where no disks form.
#[must_use]
pub const fn disk_weights(biome: Biome) -> Option<[u32; 3]> {
    match biome {
        Biome::River | Biome::FrozenRiver => Some([3, 1, 1]),
        b if b.is_ocean() => Some([2, 1, 1]),
        Biome::Swamp | Biome::MangroveSwamp => Some([0, 1, 0]),
        Biome::Beach | Biome::SnowyBeach => Some([1, 0, 0]),
        _ => None,
    }
}

/// The badlands band table: plain terracotta with a seed-keyed scatter of coloured bands.
fn build_bands(seed: u64) -> [Block; BAND_LEN] {
    let mut bands = [Block::Terracotta; BAND_LEN];
    let n = 36 + (hash3(seed, SALT_BAND_GEN, -1, 0, 0) % 13) as usize;
    for i in 0..n {
        let h = hash3(seed, SALT_BAND_GEN, i as i32, 0, 0);
        let pos = (h % BAND_LEN as u64) as usize;
        let len = 1 + ((h >> 20) % 3) as usize;
        // Weights: orange 30, red 20, yellow 15, brown 15, white 10, light gray 10.
        let colour = match (sub(h, 1) * 100.0) as u32 {
            0..=29 => Block::OrangeTerracotta,
            30..=49 => Block::RedTerracotta,
            50..=64 => Block::YellowTerracotta,
            65..=79 => Block::BrownTerracotta,
            80..=89 => Block::WhiteTerracotta,
            _ => Block::LightGrayTerracotta,
        };
        for j in 0..len {
            bands[(pos + j) % BAND_LEN] = colour;
        }
    }
    bands
}

#[cfg(test)]
mod lazy_tests {
    use super::*;
    use std::cell::Cell;

    /// A deterministic spread of inputs around the layer thresholds, all reliefs, water depths
    /// and the ceiling flag.
    fn samples(n: usize) -> Vec<TopInput> {
        let ys = [
            -20,
            0,
            62,
            63,
            70,
            100,
            150,
            255,
            ROCK_FROM - 1,
            ROCK_FROM,
            ROCK_FROM + 1,
            ROCK_FROM + 20,
            500,
            ROCK_LOW - 1,
            ROCK_LOW,
            ROCK_LOW + 1,
            VEG_TOP - 1,
            VEG_TOP,
            SNOW_FULL - 1,
            SNOW_FULL,
            SNOW_FULL + 1,
            1800,
        ];
        let waters = [None, Some(0), Some(1), Some(3), Some(6), Some(12), Some(40)];
        let mut s = 0x9e37_79b9_7f4a_7c15_u64;
        let mut next = move || {
            s = s
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (s >> 33) as u32
        };
        (0..n)
            .map(|i| TopInput {
                x: (next() % 20_000) as i32 - 10_000,
                z: (next() % 20_000) as i32 - 10_000,
                y: ys[i % ys.len()] + (next() % 3) as i32 - 1,
                biome: Biome::ALL[next() as usize % Biome::ALL.len()],
                relief: Relief {
                    d2: (next() % 40) as i32,
                    d4: (next() % 80) as i32,
                    steep: next() % 3 == 0,
                },
                water_depth: waters[next() as usize % waters.len()],
                field_height: (next() % 2000) as f32,
                ceiling: next() % 2 == 0,
            })
            .collect()
    }

    #[test]
    fn lazy_matches_top_block() {
        let rules = SurfaceRules::new(crate::seeds::terrain_seed(42069));
        for t in samples(4000) {
            let calls = Cell::new(0);
            let lazy = rules.top_block_lazy(&t, || {
                calls.set(calls.get() + 1);
                t.biome
            });
            assert_eq!(lazy, rules.top_block(&t), "{t:?}");
            assert!(calls.get() <= 1, "biome() called twice for {t:?}");
        }
    }

    #[test]
    fn skipped_biome_is_irrelevant() {
        let rules = SurfaceRules::new(crate::seeds::terrain_seed(42069));
        let (mut skipped, mut reached) = (0, 0);
        for t in samples(4000) {
            let calls = Cell::new(0);
            let b = rules.top_block_lazy(&t, || {
                calls.set(calls.get() + 1);
                t.biome
            });
            if calls.get() == 0 {
                skipped += 1;
                for biome in Biome::ALL {
                    let u = TopInput { biome, ..t };
                    assert_eq!(rules.top_block(&u), b, "{t:?} as {biome:?}");
                }
            } else {
                reached += 1;
            }
        }
        assert!(skipped > 100 && reached > 100, "{skipped} {reached}");
    }

    #[test]
    fn arid_canyon_and_mesa_surface_rules_produce_caprock_strata_and_talus() {
        let rules = SurfaceRules::new(crate::seeds::terrain_seed(42069));
        // High-elevation Badlands & ErodedBadlands mesas never get alpine grass/moss/gray stone.
        for &biome in &[Biome::Badlands, Biome::ErodedBadlands] {
            let mut saw_caprock = false;
            let mut saw_talus = false;
            let mut saw_strata_band = false;
            for i in 0..80 {
                let x = i * 37 - 1200;
                let z = i * 53 + 400;
                let y = 260 + (i % 6) * 45;
                // Flat caprock top
                let top = rules.top_block(&TopInput {
                    x,
                    z,
                    y,
                    biome,
                    relief: Relief {
                        d2: 0,
                        d4: 1,
                        steep: false,
                    },
                    water_depth: None,
                    field_height: y as f32,
                    ceiling: false,
                });
                assert!(
                    !matches!(top, Block::GrassBlock | Block::MossBlock | Block::Stone),
                    "{biome:?} mesa top got {top:?} at y={y}"
                );
                if matches!(
                    top,
                    Block::RedSandstone | Block::Terracotta | Block::OrangeTerracotta
                ) {
                    saw_caprock = true;
                }
                // Talus apron
                let talus = rules.top_block(&TopInput {
                    x,
                    z,
                    y,
                    biome,
                    relief: Relief {
                        d2: 2,
                        d4: 3,
                        steep: false,
                    },
                    water_depth: None,
                    field_height: y as f32,
                    ceiling: false,
                });
                if matches!(talus, Block::RedSand | Block::CoarseDirt) {
                    saw_talus = true;
                }
                // Steep canyon wall
                let cliff = rules.top_block(&TopInput {
                    x,
                    z,
                    y,
                    biome,
                    relief: Relief {
                        d2: 3,
                        d4: 5,
                        steep: true,
                    },
                    water_depth: None,
                    field_height: y as f32,
                    ceiling: false,
                });
                assert!(
                    !matches!(cliff, Block::GrassBlock | Block::MossBlock | Block::Stone),
                    "{biome:?} canyon wall got {cliff:?} at y={y}"
                );
                if matches!(
                    cliff,
                    Block::Terracotta
                        | Block::OrangeTerracotta
                        | Block::YellowTerracotta
                        | Block::RedTerracotta
                        | Block::WhiteTerracotta
                        | Block::BrownTerracotta
                        | Block::LightGrayTerracotta
                ) {
                    saw_strata_band = true;
                }
            }
            assert!(saw_caprock && saw_talus && saw_strata_band, "{biome:?}");
        }
        // Desert canyons expose sandstone/terracotta walls and never green grass/moss.
        let mut saw_sandstone_cliff = false;
        for i in 0..60 {
            let x = i * 41 - 800;
            let z = i * 29 + 900;
            let y = 140 + (i % 8) * 55;
            let cliff = rules.top_block(&TopInput {
                x,
                z,
                y,
                biome: Biome::Desert,
                relief: Relief {
                    d2: 3,
                    d4: 5,
                    steep: true,
                },
                water_depth: None,
                field_height: y as f32,
                ceiling: false,
            });
            assert!(
                matches!(cliff, Block::Sandstone | Block::Terracotta),
                "Desert canyon wall got {cliff:?} at y={y}"
            );
            if cliff == Block::Sandstone {
                saw_sandstone_cliff = true;
            }
            let flat = rules.top_block(&TopInput {
                x,
                z,
                y,
                biome: Biome::Desert,
                relief: Relief {
                    d2: 0,
                    d4: 1,
                    steep: false,
                },
                water_depth: None,
                field_height: y as f32,
                ceiling: false,
            });
            assert!(
                !matches!(flat, Block::GrassBlock | Block::MossBlock),
                "Desert mesa flat got {flat:?} at y={y}"
            );
        }
        assert!(saw_sandstone_cliff);
    }

    #[test]
    fn alpine_meadow_to_scree_to_cliff_progression() {
        let rules = SurfaceRules::new(crate::seeds::terrain_seed(42069));
        let sample_blocks = |y: i32, d2: i32, d4: i32| {
            let mut counts = std::collections::HashMap::new();
            for gx in 0..24 {
                for gz in 0..24 {
                    let t = TopInput {
                        x: gx * 19 - 200,
                        z: gz * 23 - 200,
                        y,
                        biome: Biome::Meadow,
                        relief: Relief {
                            d2,
                            d4,
                            steep: d4 >= 4,
                        },
                        water_depth: None,
                        field_height: y as f32,
                        ceiling: false,
                    };
                    *counts.entry(rules.top_block(&t)).or_insert(0usize) += 1;
                }
            }
            counts
        };

        // Alpine meadow (y=600, gentle ledge): grass + moss.
        let meadow = sample_blocks(600, 0, 0);
        assert!(meadow.get(&Block::GrassBlock).copied().unwrap_or(0) > 100);
        assert!(meadow.get(&Block::MossBlock).copied().unwrap_or(0) > 50);

        // Alpine scree slope (y=1220, moderate slope d2=2, d4=2): gravel/coarse dirt/andesite/moss.
        let scree = sample_blocks(1220, 2, 2);
        assert!(scree.get(&Block::Gravel).copied().unwrap_or(0) > 50);
        assert!(scree.get(&Block::CoarseDirt).copied().unwrap_or(0) > 30);

        // High alpine felsenmeer (y=1560, gentle ledge): no lush GrassBlock.
        let felsenmeer = sample_blocks(1560, 0, 0);
        assert_eq!(felsenmeer.get(&Block::GrassBlock).copied().unwrap_or(0), 0);
        assert!(felsenmeer.get(&Block::Gravel).copied().unwrap_or(0) > 50);

        // Steep cliff (y=900, d2=4, d4=4): 100% rock strata.
        let cliff = sample_blocks(900, 4, 4);
        assert!(cliff.keys().all(|b| b.is_rock()), "cliff blocks: {cliff:?}");
    }

    #[test]
    fn forest_floor_variation_all_soil() {
        let rules = SurfaceRules::new(crate::seeds::terrain_seed(42069));
        for biome in [
            Biome::Taiga,
            Biome::DarkForest,
            Biome::Forest,
            Biome::BirchForest,
            Biome::Jungle,
            Biome::Meadow,
        ] {
            let mut seen = std::collections::HashSet::new();
            for gx in 0..30 {
                for gz in 0..30 {
                    let t = TopInput {
                        x: gx * 11,
                        z: gz * 13,
                        y: 90,
                        biome,
                        relief: Relief {
                            d2: 0,
                            d4: 0,
                            steep: false,
                        },
                        water_depth: None,
                        field_height: 90.0,
                        ceiling: false,
                    };
                    let b = rules.top_block(&t);
                    assert!(
                        b.is_soil(),
                        "forest floor block {b:?} in {biome:?} must be soil"
                    );
                    seen.insert(b);
                }
            }
            assert!(
                seen.len() >= 2,
                "expected forest floor variation in {biome:?}, only saw {seen:?}"
            );
        }
    }

    #[test]
    fn river_gravel_and_cobble_bars() {
        let rules = SurfaceRules::new(crate::seeds::terrain_seed(42069));
        let make_hydro = |is_lake: bool, water_y: f32, dist: f32, hw: f32, level: u8| HydroColumn {
            base: crate::field::Column::default(),
            river_water_y: water_y,
            river_is_lake: is_lake,
            river_is_split: false,
            river_flux: 200.0,
            river_half_width: hw,
            river_distance: dist,
            river_level: level,
            river_bend_lat: 0.0,
            braid_activity: 0.0,
            is_waterfall_lip: false,
        };

        // Lowland dry point bar: produces Gravel/Sand/Clay/CoarseDirt and occasional None (cut-banks).
        let mut lowland_seen = std::collections::HashSet::new();
        let mut lowland_none = 0usize;
        for i in 0..400 {
            let t = TopInput {
                x: i * 17 - 3000,
                z: i * 13 - 2000,
                y: 66,
                biome: Biome::Plains,
                relief: Relief {
                    d2: 1,
                    d4: 1,
                    steep: false,
                },
                water_depth: None,
                field_height: 66.0,
                ceiling: false,
            };
            let h = make_hydro(false, crate::hydro::NO_WATER, 9.0, 8.0, 0);
            match rules.river_bar_block(&t, &h) {
                Some(b) => {
                    lowland_seen.insert(b);
                }
                None => lowland_none += 1,
            }
        }
        assert!(lowland_seen.contains(&Block::Gravel), "{lowland_seen:?}");
        assert!(lowland_seen.contains(&Block::Sand), "{lowland_seen:?}");
        assert!(lowland_none > 10, "expected organic cut-bank gaps");

        // Upland cobble bar: produces Andesite + Gravel.
        let mut upland_seen = std::collections::HashSet::new();
        for i in 0..400 {
            let t = TopInput {
                x: i * 17,
                z: i * 19,
                y: 180,
                biome: Biome::Taiga,
                relief: Relief {
                    d2: 1,
                    d4: 2,
                    steep: false,
                },
                water_depth: None,
                field_height: 180.0,
                ceiling: false,
            };
            let h = make_hydro(false, crate::hydro::NO_WATER, 5.8, 5.0, 1);
            if let Some(b) = rules.river_bar_block(&t, &h) {
                upland_seen.insert(b);
            }
        }
        assert!(upland_seen.contains(&Block::Andesite), "{upland_seen:?}");
        assert!(upland_seen.contains(&Block::Gravel), "{upland_seen:?}");

        // Steep gorge wall (d4=5) returns None so bedrock strata stay exposed.
        let steep_t = TopInput {
            x: 100,
            z: 200,
            y: 120,
            biome: Biome::Taiga,
            relief: Relief {
                d2: 4,
                d4: 5,
                steep: true,
            },
            water_depth: None,
            field_height: 120.0,
            ceiling: false,
        };
        let h_dry = make_hydro(false, crate::hydro::NO_WATER, 5.5, 5.0, 1);
        assert_eq!(rules.river_bar_block(&steep_t, &h_dry), None);

        // Lakes are excluded from river_bar_block (handled by lake_shore_block).
        let h_lake = make_hydro(true, crate::hydro::NO_WATER, 9.0, 8.0, 0);
        let gentle_t = TopInput {
            relief: Relief {
                d2: 0,
                d4: 0,
                steep: false,
            },
            ..steep_t
        };
        assert_eq!(rules.river_bar_block(&gentle_t, &h_lake), None);

        // Arid biomes (Badlands & Desert) must never receive gray Stone/Andesite/Gravel bars.
        for biome in [Biome::Badlands, Biome::ErodedBadlands, Biome::Desert] {
            for i in 0..200 {
                let t_dry = TopInput {
                    x: i * 13,
                    z: i * 17,
                    y: 220,
                    biome,
                    relief: Relief {
                        d2: 1,
                        d4: 2,
                        steep: false,
                    },
                    water_depth: None,
                    field_height: 220.0,
                    ceiling: false,
                };
                let h_bank = make_hydro(false, crate::hydro::NO_WATER, 5.8, 5.0, 1);
                if let Some(b) = rules.river_bar_block(&t_dry, &h_bank) {
                    assert!(
                        !matches!(b, Block::Stone | Block::Andesite | Block::Gravel),
                        "arid river bank in {biome:?} emitted gray {b:?}"
                    );
                }
                let t_wet = TopInput {
                    water_depth: Some(2),
                    ..t_dry
                };
                let h_wet = make_hydro(false, 222.0, 2.0, 5.0, 1);
                if let Some(b) = rules.river_bar_block(&t_wet, &h_wet) {
                    assert!(
                        !matches!(b, Block::Stone | Block::Andesite | Block::Gravel),
                        "arid riverbed in {biome:?} emitted gray {b:?}"
                    );
                }
            }
        }

        // Shallow coastal sandy seabed with Hydro v2.1 must suppress circular polka-dot Clay disks.
        let mut hydro_coast = make_hydro(false, crate::hydro::NO_WATER, f32::INFINITY, 0.0, 0);
        hydro_coast.base.coast = 0.6;
        for z in 0..64 {
            for x in 0..64 {
                let t = TopInput {
                    x,
                    z,
                    y: 59,
                    biome: Biome::Beach,
                    relief: Relief {
                        d2: 0,
                        d4: 0,
                        steep: false,
                    },
                    water_depth: Some(3),
                    field_height: 59.0,
                    ceiling: false,
                };
                let got = rules.top_block_lazy_with_hydro(&t, &hydro_coast, || Biome::Beach);
                assert_ne!(
                    got,
                    Block::Clay,
                    "coastal beach seabed at ({x},{z}) emitted polka-dot Clay disk"
                );
            }
        }
    }

    #[test]
    fn wind_scoured_ridge_crest_exposes_rock_in_surface_rules() {
        let rules = SurfaceRules::new(crate::seeds::terrain_seed(42069));
        let hydro = HydroColumn {
            base: crate::field::Column::default(),
            river_water_y: crate::hydro::NO_WATER,
            river_is_lake: false,
            river_is_split: false,
            river_flux: 0.0,
            river_half_width: 0.0,
            river_distance: f32::INFINITY,
            river_level: u8::MAX,
            river_bend_lat: 0.0,
            braid_activity: 0.0,
            is_waterfall_lip: false,
        };
        let t = TopInput {
            x: 123,
            z: -456,
            y: 1200,
            biome: Biome::Meadow,
            relief: Relief {
                d2: 1,
                d4: 1,
                steep: false,
            },
            water_depth: None,
            field_height: 1200.0,
            ceiling: false,
        };
        let sharp_crest = crate::snow_band::TerrainGeom {
            slope: 0.2,
            aspect: 0.0,
            curvature: -0.50,
        };
        let flat = crate::snow_band::TerrainGeom::default();
        let b_crest = rules.top_block_with_geom_and_hydro(&t, &hydro, sharp_crest);
        let b_flat = rules.top_block_with_geom_and_hydro(&t, &hydro, flat);
        assert!(
            b_crest.is_rock(),
            "sharp ridge crest should expose rock, got {b_crest:?}"
        );
        assert!(
            !b_flat.is_rock() || b_flat == Block::Gravel,
            "flat tundra should not be solid bedrock, got {b_flat:?}"
        );

        // Sharp arid mesa rim below 850 + y_jit keeps warm terracotta/sandstone caprock
        // instead of gray alpine strata.
        for biome in [Biome::Badlands, Biome::ErodedBadlands, Biome::Desert] {
            let rim = TopInput {
                x: 320,
                z: -640,
                y: 340,
                biome,
                relief: Relief {
                    d2: 2,
                    d4: 4,
                    steep: true,
                },
                water_depth: None,
                field_height: 340.0,
                ceiling: false,
            };
            let b_rim = rules.top_block_with_geom_and_hydro(&rim, &hydro, sharp_crest);
            assert!(
                !matches!(
                    b_rim,
                    Block::Stone | Block::Andesite | Block::Diorite | Block::Granite | Block::Tuff
                ),
                "sharp {biome:?} mesa rim should keep arid caprock/strata, got {b_rim:?}"
            );
        }
    }
}

#[cfg(test)]
mod delta_tests {
    use super::*;
    use crate::field::Column;
    use crate::hydro::{KeenisHydro, NO_WATER};
    use std::cell::Cell;
    use std::collections::HashMap;

    fn delta_hydro(
        coast: f32,
        flux: f32,
        half_width: f32,
        distance: f32,
        split: bool,
        water_y: f32,
    ) -> HydroColumn {
        HydroColumn {
            base: Column {
                height: 64.0,
                coast,
                ..Column::default()
            },
            river_water_y: water_y,
            river_is_lake: false,
            river_is_split: split,
            river_flux: flux,
            river_half_width: half_width,
            river_distance: distance,
            river_level: 0,
            river_bend_lat: 0.0,
            braid_activity: 0.0,
            is_waterfall_lip: false,
        }
    }

    fn flat_input(x: i32, z: i32, y: i32, biome: Biome, water_depth: Option<i32>) -> TopInput {
        TopInput {
            x,
            z,
            y,
            biome,
            relief: Relief {
                d2: 0,
                d4: 1,
                steep: false,
            },
            water_depth,
            field_height: y as f32,
            ceiling: false,
        }
    }

    #[test]
    fn delta_plain_has_rich_geomorphic_variety() {
        let rules = SurfaceRules::new(crate::seeds::terrain_seed(42069));
        let mut counts: HashMap<Block, usize> = HashMap::new();

        // Sweep across a coastal delta: wet mudflats, gravel/coarse-dirt bars, marsh islands,
        // and seaward sandy barrier spits.
        for gz in 0..80 {
            for gx in 0..80 {
                let x = -400 + gx * 5;
                let z = 600 + gz * 5;
                let coast = (gx as f32 / 79.0).clamp(0.15, 0.98);
                let bank_dist = (gz as f32) * 0.45;
                let y = 63 + (gz / 16).min(4);
                let split = (gx + gz) % 3 == 0;
                let hydro = delta_hydro(coast, 36.0, 26.0, 26.0 + bank_dist, split, NO_WATER);
                let t = flat_input(x, z, y, Biome::Plains, None);
                if let Some(b) = rules.delta_surface_block(&t, &hydro) {
                    *counts.entry(b).or_insert(0) += 1;
                }
            }
        }

        // Must exhibit all core delta surface families: mud/clay/dirt, coarse dirt/gravel bars,
        // sandy barrier spits, and lush marsh grass/moss.
        for expected in [
            Block::Mud,
            Block::Clay,
            Block::CoarseDirt,
            Block::Gravel,
            Block::Sand,
            Block::GrassBlock,
            Block::MossBlock,
        ] {
            let n = counts.get(&expected).copied().unwrap_or(0);
            assert!(
                n >= 25,
                "expected at least 25 columns of {expected:?} in delta sweep, got {n}; full={counts:?}"
            );
        }
    }

    #[test]
    fn delta_transitions_have_no_hard_ring_stripes() {
        let rules = SurfaceRules::new(crate::seeds::terrain_seed(42069));

        // 1. At a constant elevation and constant distance from the channel, multi-scale noise
        // must produce mixed materials rather than a uniform concentric stripe.
        let mut ring_blocks: HashMap<Block, usize> = HashMap::new();
        for i in 0..200 {
            let x = 1000 + i * 3;
            let z = -2000 + (i % 17) * 5;
            let hydro = delta_hydro(0.75, 32.0, 24.0, 24.0 + 4.0, true, NO_WATER);
            let t = flat_input(x, z, 64, Biome::Plains, None);
            let b = rules.top_block_with_hydro(&t, &hydro);
            *ring_blocks.entry(b).or_insert(0) += 1;
        }
        assert!(
            ring_blocks.len() >= 4,
            "fixed-distance delta contour should mix >= 4 materials (no hard ring stripe), got {ring_blocks:?}"
        );
        let max_share = ring_blocks.values().copied().max().unwrap_or(0) as f32 / 200.0;
        assert!(
            max_share < 0.75,
            "single block dominates {max_share:.2} of a fixed-distance ring: {ring_blocks:?}"
        );

        // 2. Outer envelope feathering: near the outer edge of the delta reach, both Some and
        // None must occur so the delta feathers organically into the surrounding biome.
        let mut some_n = 0;
        let mut none_n = 0;
        for i in 0..300 {
            let x = -1200 + i * 4;
            let z = 900 + (i % 13) * 4;
            let hydro = delta_hydro(0.65, 25.0, 22.0, 22.0 + 13.0, false, NO_WATER);
            let t = flat_input(x, z, 65, Biome::Forest, None);
            if rules.delta_surface_block(&t, &hydro).is_some() {
                some_n += 1;
            } else {
                none_n += 1;
            }
        }
        assert!(
            some_n > 20 && none_n > 20,
            "expected smooth feathered outer boundary (both Some and None), got some={some_n}, none={none_n}"
        );
    }

    #[test]
    fn submerged_mouth_bars_and_channels_show_sediment_sorting() {
        let rules = SurfaceRules::new(crate::seeds::terrain_seed(42069));
        let mut counts: HashMap<Block, usize> = HashMap::new();

        for gz in 0..40 {
            for gx in 0..40 {
                let x = 2000 + gx * 4;
                let z = -1500 + gz * 4;
                let coast = (gx as f32 / 39.0).clamp(0.1, 0.95);
                let dist = (gz as f32) * 0.6;
                let depth = 1 + (gz % 4);
                let hydro = delta_hydro(coast, 36.0, 26.0, dist, gz % 2 == 0, 63.0);
                let t = flat_input(x, z, 63 - depth, Biome::River, Some(depth));
                if let Some(b) = rules.delta_surface_block(&t, &hydro) {
                    *counts.entry(b).or_insert(0) += 1;
                }
            }
        }

        for expected in [Block::Sand, Block::Gravel, Block::Clay, Block::Mud] {
            let n = counts.get(&expected).copied().unwrap_or(0);
            assert!(
                n >= 20,
                "expected at least 20 submerged delta columns of {expected:?}, got {n}; full={counts:?}"
            );
        }
    }

    #[test]
    fn delta_respects_biomes_steep_cliffs_lakes_and_ceilings() {
        let rules = SurfaceRules::new(crate::seeds::terrain_seed(42069));
        let hydro = delta_hydro(0.85, 36.0, 26.0, 28.0, true, NO_WATER);

        // Badlands, MushroomFields, and StonyShore keep their native surfaces untouched.
        for b in [
            Biome::Badlands,
            Biome::ErodedBadlands,
            Biome::WoodedBadlands,
            Biome::MushroomFields,
            Biome::StonyShore,
        ] {
            let t = flat_input(100, 200, 64, b, None);
            assert_eq!(rules.delta_surface_block(&t, &hydro), None);
        }

        // Inland non-split rivers far from coast defer to river_bar_block.
        let inland_h = delta_hydro(0.0, 12.0, 8.0, 10.0, false, NO_WATER);
        let inland_t = flat_input(100, 200, 72, Biome::Plains, None);
        assert_eq!(rules.delta_surface_block(&inland_t, &inland_h), None);

        // Steep dry cliffs return None so bedrock strata show.
        let mut steep_t = flat_input(100, 200, 65, Biome::Plains, None);
        steep_t.relief.d4 = 5;
        assert_eq!(rules.delta_surface_block(&steep_t, &hydro), None);

        // High mountain elevation returns None.
        let high_t = flat_input(100, 200, ROCK_FROM, Biome::Plains, None);
        assert_eq!(rules.delta_surface_block(&high_t, &hydro), None);

        // Inland lakes are handled by lake_shore_block, not delta_surface_block.
        let mut lake_h = hydro;
        lake_h.river_is_lake = true;
        assert_eq!(
            rules.delta_surface_block(&flat_input(100, 200, 64, Biome::Plains, None), &lake_h),
            None
        );

        // Frozen biomes never paint lush grass/moss on dry deltas.
        for i in 0..100 {
            let t = flat_input(500 + i * 3, -300 + i * 2, 64, Biome::SnowyPlains, None);
            if let Some(b) = rules.delta_surface_block(&t, &hydro) {
                assert!(
                    !matches!(b, Block::GrassBlock | Block::MossBlock),
                    "frozen delta should not emit {b:?}"
                );
            }
        }

        // Ceilings never emit falling Sand or Gravel.
        for i in 0..200 {
            let mut t = flat_input(-800 + i * 5, 400 + (i % 19) * 3, 64, Biome::Beach, None);
            t.ceiling = true;
            if let Some(b) = rules.delta_surface_block(&t, &hydro) {
                assert!(
                    !matches!(b, Block::Sand | Block::Gravel),
                    "ceiling column emitted falling block {b:?}"
                );
            }
        }
    }

    #[test]
    fn top_block_lazy_with_hydro_matches_eager_and_calls_biome_once() {
        let rules = SurfaceRules::new(crate::seeds::terrain_seed(42069));
        for i in 0..500 {
            let x = -2000 + i * 7;
            let z = 1500 - i * 5;
            let y = 61 + (i % 12);
            let water_depth = if y < 63 { Some(63 - y) } else { None };
            let dist = if i % 5 == 0 {
                f32::INFINITY
            } else {
                (i % 45) as f32
            };
            let hydro = delta_hydro(
                (i % 10) as f32 * 0.1,
                25.0,
                20.0,
                dist,
                i % 3 == 0,
                if y < 63 { 63.0 } else { NO_WATER },
            );
            let biome = Biome::ALL[i as usize % Biome::ALL.len()];
            let t = flat_input(x, z, y, biome, water_depth);

            let calls = Cell::new(0);
            let lazy = rules.top_block_lazy_with_hydro(&t, &hydro, || {
                calls.set(calls.get() + 1);
                biome
            });
            let eager = rules.top_block_with_hydro(&t, &hydro);
            assert_eq!(lazy, eager, "mismatch at i={i}");
            assert!(calls.get() <= 1, "biome() called {} times", calls.get());
        }
    }

    #[test]
    fn real_hydro_river_mouths_gain_delta_variety() {
        let seed = crate::seeds::terrain_seed(42069);
        let rules = SurfaceRules::new(seed);
        let hydro = KeenisHydro::new(seed);
        let mouths = hydro.mouths_in_rect(-6000.0, -6000.0, 6000.0, 6000.0);
        assert!(!mouths.is_empty(), "expected real river mouths in rect");

        let mut before: HashMap<Block, usize> = HashMap::new();
        let mut after: HashMap<Block, usize> = HashMap::new();
        let mut delta_hits = 0usize;

        for m in mouths.iter().take(6) {
            let mx = m.x.round() as i32;
            let mz = m.z.round() as i32;
            for dz in (-40..=40).step_by(4) {
                for dx in (-40..=40).step_by(4) {
                    let x = mx + dx;
                    let z = mz + dz;
                    let hc = hydro.sample_column(f64::from(x), f64::from(z));
                    let y = hc.base.height.floor() as i32;
                    let water_depth = if hc.has_water() {
                        Some((hc.river_water_y.floor() as i32 - y).max(1))
                    } else if y < 63 {
                        Some(63 - y)
                    } else {
                        None
                    };
                    let biome = if y < 62 {
                        Biome::River
                    } else if hc.base.coast > 0.65 && y <= 65 {
                        Biome::Beach
                    } else {
                        Biome::Plains
                    };
                    let t = TopInput {
                        x,
                        z,
                        y,
                        biome,
                        relief: Relief {
                            d2: 1,
                            d4: 1,
                            steep: false,
                        },
                        water_depth,
                        field_height: hc.base.height,
                        ceiling: false,
                    };
                    *before.entry(rules.top_block(&t)).or_insert(0) += 1;
                    if rules.delta_surface_block(&t, &hc).is_some() {
                        delta_hits += 1;
                    }
                    *after.entry(rules.top_block_with_hydro(&t, &hc)).or_insert(0) += 1;
                }
            }
        }

        println!("delta_hits={delta_hits} before={before:?} after={after:?}");
        assert!(
            delta_hits >= 100,
            "expected >= 100 real river-mouth columns painted by delta rules, got {delta_hits}"
        );
        // Real river mouths must now exhibit mud, clay, gravel, sand, and grass/moss variety.
        for b in [
            Block::Mud,
            Block::Clay,
            Block::Gravel,
            Block::Sand,
            Block::GrassBlock,
        ] {
            assert!(
                after.get(&b).copied().unwrap_or(0) > 0,
                "expected {b:?} around real river mouths; before={before:?} after={after:?}"
            );
        }
        assert!(
            after.len() > before.len(),
            "expected more block variety after delta painting: before={before:?} after={after:?}"
        );
    }

    #[test]
    fn alpine_aspect_treeline_concave_talus_and_no_nival_moss() {
        let rules = SurfaceRules::new(42069);
        let dry_hydro = HydroColumn {
            base: crate::field::Column::default(),
            river_water_y: crate::hydro::NO_WATER,
            river_is_lake: false,
            river_is_split: false,
            river_flux: 0.0,
            river_half_width: 0.0,
            river_distance: f32::INFINITY,
            river_level: u8::MAX,
            river_bend_lat: 0.0,
            braid_activity: 0.0,
            is_waterfall_lip: false,
        };
        let mut north_veg = 0usize;
        let mut south_veg = 0usize;
        let mut talus_rock = 0usize;
        let mut nival_moss = 0usize;

        let north_geom = crate::snow_band::TerrainGeom {
            slope: 0.35,
            aspect: -0.75,
            curvature: 0.0,
        };
        let south_geom = crate::snow_band::TerrainGeom {
            slope: 0.35,
            aspect: 0.75,
            curvature: 0.0,
        };
        let cirque_toe = crate::snow_band::TerrainGeom {
            slope: 0.40,
            aspect: 0.0,
            curvature: 0.22,
        };

        for ix in 0..20 {
            for iz in 0..20 {
                let x = 250000 + ix * 17;
                let z = 350000 + iz * 17;
                let t_line = TopInput {
                    x,
                    z,
                    y: 1050,
                    biome: Biome::StonyPeaks,
                    relief: Relief {
                        d2: 1,
                        d4: 1,
                        steep: false,
                    },
                    water_depth: None,
                    field_height: 1050.0,
                    ceiling: false,
                };
                if rules.top_block_with_geom_and_hydro(&t_line, &dry_hydro, north_geom)
                    == Block::GrassBlock
                {
                    north_veg += 1;
                }
                if rules.top_block_with_geom_and_hydro(&t_line, &dry_hydro, south_geom)
                    == Block::GrassBlock
                {
                    south_veg += 1;
                }

                let t_toe = TopInput {
                    y: 880,
                    relief: Relief {
                        d2: 1,
                        d4: 2,
                        steep: false,
                    },
                    field_height: 880.0,
                    ..t_line
                };
                let b_toe = rules.top_block_with_geom_and_hydro(&t_toe, &dry_hydro, cirque_toe);
                if matches!(
                    b_toe,
                    Block::Gravel | Block::Stone | Block::Andesite | Block::Tuff | Block::CoarseDirt
                ) {
                    talus_rock += 1;
                }

                let t_nival = TopInput {
                    y: 1620,
                    field_height: 1620.0,
                    ..t_line
                };
                if rules.top_block_with_geom_and_hydro(&t_nival, &dry_hydro, north_geom)
                    == Block::MossBlock
                {
                    nival_moss += 1;
                }
            }
        }

        assert!(
            south_veg > north_veg + 20,
            "expected sunny south slopes to hold grass higher than shady north slopes: south={south_veg} north={north_veg}"
        );
        assert!(
            talus_rock > 350,
            "expected concave cirque-toe columns to be talus/scree, got {talus_rock}/400"
        );
        assert_eq!(
            nival_moss, 0,
            "expected zero MossBlock above SNOW_FULL nival line, got {nival_moss}"
        );
    }
}

#[cfg(test)]
mod surface_realism_tests {
    use super::*;
    use crate::erosion_cnn::KeenisErosion;
    use crate::field::Column;
    use crate::hydro::NO_WATER;
    use crate::snow_band::{SLOPE_STEP, TerrainGeom, final_geom};
    use crate::surface_model::final_height_at;
    use std::cell::Cell;
    use std::collections::{HashMap, HashSet};

    fn coast_hydro(coast: f32) -> HydroColumn {
        HydroColumn {
            base: Column {
                height: 66.0,
                coast,
                ..Column::default()
            },
            river_water_y: NO_WATER,
            river_is_lake: false,
            river_is_split: false,
            river_flux: 0.0,
            river_half_width: 0.0,
            river_distance: f32::INFINITY,
            river_level: u8::MAX,
            river_bend_lat: 0.0,
            braid_activity: 0.0,
            is_waterfall_lip: false,
        }
    }

    #[test]
    fn plains_variation_is_subtle_and_spatially_coherent() {
        let rules = SurfaceRules::new(crate::seeds::terrain_seed(42069));
        let mut counts: HashMap<Block, usize> = HashMap::new();
        let w = 96_i32;
        let mut grid = vec![Block::Air; (w * w) as usize];

        for gz in 0..w {
            for gx in 0..w {
                let x = -400 + gx * 3;
                let z = 200 + gz * 3;
                let t = TopInput {
                    x,
                    z,
                    y: 74,
                    biome: Biome::Plains,
                    relief: Relief {
                        d2: 0,
                        d4: 0,
                        steep: false,
                    },
                    water_depth: None,
                    field_height: 74.0,
                    ceiling: false,
                };
                let b = rules.top_block(&t);
                assert!(b.is_soil(), "flat plains must be soil, got {b:?}");
                grid[(gz * w + gx) as usize] = b;
                *counts.entry(b).or_insert(0) += 1;
            }
        }

        let total = (w * w) as f32;
        let grass_frac = counts.get(&Block::GrassBlock).copied().unwrap_or(0) as f32 / total;
        assert!(
            (0.75..0.985).contains(&grass_frac),
            "expected subtle plains variation (75%..98.5% grass), got {:.1}%: {counts:?}",
            grass_frac * 100.0
        );
        assert!(
            counts.get(&Block::CoarseDirt).copied().unwrap_or(0) > 20,
            "expected coherent CoarseDirt patches in plains: {counts:?}"
        );
        assert!(
            counts.get(&Block::MossBlock).copied().unwrap_or(0) > 10,
            "expected damp MossBlock hollows in low plains: {counts:?}"
        );

        let mut same = 0usize;
        let mut pairs = 0usize;
        for gz in 0..48_i32 {
            for gx in 0..48_i32 {
                let x = -100 + gx;
                let z = 300 + gz;
                let a = rules.top_block(&TopInput {
                    x,
                    z,
                    y: 74,
                    biome: Biome::Plains,
                    relief: Relief {
                        d2: 0,
                        d4: 0,
                        steep: false,
                    },
                    water_depth: None,
                    field_height: 74.0,
                    ceiling: false,
                });
                let b = rules.top_block(&TopInput {
                    x: x + 1,
                    z,
                    y: 74,
                    biome: Biome::Plains,
                    relief: Relief {
                        d2: 0,
                        d4: 0,
                        steep: false,
                    },
                    water_depth: None,
                    field_height: 74.0,
                    ceiling: false,
                });
                pairs += 1;
                if a == b {
                    same += 1;
                }
            }
        }
        let coherence = same as f32 / pairs as f32;
        assert!(
            coherence > 0.92,
            "plains ground variation too noisy (coherence={coherence:.3})"
        );
    }

    #[test]
    fn foothill_forests_and_slopes_expose_realistic_soil_and_outcrops() {
        let rules = SurfaceRules::new(crate::seeds::terrain_seed(42069));

        let mut wf_flat = HashSet::new();
        for gz in 0..32 {
            for gx in 0..32 {
                let b = rules.top_block(&TopInput {
                    x: gx * 9 - 200,
                    z: gz * 11 + 100,
                    y: 120,
                    biome: Biome::WindsweptForest,
                    relief: Relief {
                        d2: 0,
                        d4: 0,
                        steep: false,
                    },
                    water_depth: None,
                    field_height: 120.0,
                    ceiling: false,
                });
                assert!(b.is_soil(), "flat WindsweptForest got non-soil {b:?}");
                wf_flat.insert(b);
            }
        }
        assert!(
            wf_flat.len() >= 3,
            "expected >= 3 soil blocks in WindsweptForest, got {wf_flat:?}"
        );

        for biome in [Biome::Plains, Biome::Forest, Biome::Taiga, Biome::WindsweptForest] {
            let mut seen = HashSet::new();
            for gz in 0..32 {
                for gx in 0..32 {
                    let b = rules.top_block(&TopInput {
                        x: gx * 13 - 300,
                        z: gz * 17 - 300,
                        y: 130,
                        biome,
                        relief: Relief {
                            d2: 2,
                            d4: 4,
                            steep: false,
                        },
                        water_depth: None,
                        field_height: 130.0,
                        ceiling: false,
                    });
                    seen.insert(b);
                }
            }
            assert!(
                seen.contains(&Block::Tuff) || seen.contains(&Block::Andesite),
                "expected rocky foothill outcrops in steep {biome:?}, got {seen:?}"
            );
            assert!(
                seen.contains(&Block::CoarseDirt),
                "expected eroded CoarseDirt on steep {biome:?}, got {seen:?}"
            );
        }
    }

    #[test]
    fn coastal_bluffs_beaches_and_inland_transitions_are_smooth_and_arid_safe() {
        let rules = SurfaceRules::new(crate::seeds::terrain_seed(42069));

        let mut beach_waterline = HashSet::new();
        for gz in 0..40 {
            for gx in 0..40 {
                let x = gx * 7 - 200;
                let z = gz * 9 + 400;
                let hydro = coast_hydro(0.82);
                let t = TopInput {
                    x,
                    z,
                    y: 64,
                    biome: Biome::Beach,
                    relief: Relief {
                        d2: 0,
                        d4: 0,
                        steep: false,
                    },
                    water_depth: None,
                    field_height: 64.0,
                    ceiling: false,
                };
                beach_waterline.insert(rules.top_block_with_hydro(&t, &hydro));

                let mut ceil_t = t;
                ceil_t.ceiling = true;
                let cb = rules.top_block_with_hydro(&ceil_t, &hydro);
                assert!(
                    !matches!(cb, Block::Sand | Block::Gravel),
                    "ceiling beach emitted falling block {cb:?}"
                );
            }
        }
        assert!(beach_waterline.contains(&Block::Sand));
        assert!(beach_waterline.contains(&Block::Gravel));

        let mut back_beach = HashSet::new();
        for gz in 0..32 {
            for gx in 0..32 {
                let hydro = coast_hydro(0.42);
                let t = TopInput {
                    x: gx * 8,
                    z: gz * 8,
                    y: 69,
                    biome: Biome::Beach,
                    relief: Relief {
                        d2: 0,
                        d4: 1,
                        steep: false,
                    },
                    water_depth: None,
                    field_height: 69.0,
                    ceiling: false,
                };
                back_beach.insert(rules.top_block_with_hydro(&t, &hydro));
            }
        }
        for b in [Block::Sand, Block::CoarseDirt, Block::GrassBlock] {
            assert!(
                back_beach.contains(&b),
                "expected back-beach transition to include {b:?}, got {back_beach:?}"
            );
        }

        let mut beach_bluff = HashSet::new();
        let mut plains_bluff = HashSet::new();
        for i in 0..120 {
            let hydro = coast_hydro(0.60);
            let t_beach = TopInput {
                x: i * 11,
                z: i * 13 - 500,
                y: 78,
                biome: Biome::Beach,
                relief: Relief {
                    d2: 2,
                    d4: 4,
                    steep: false,
                },
                water_depth: None,
                field_height: 78.0,
                ceiling: false,
            };
            beach_bluff.insert(rules.top_block_with_hydro(&t_beach, &hydro));

            let t_plains = TopInput {
                biome: Biome::Plains,
                relief: Relief {
                    d2: 3,
                    d4: 5,
                    steep: false,
                },
                ..t_beach
            };
            plains_bluff.insert(rules.top_block_with_hydro(&t_plains, &hydro));
        }
        assert!(beach_bluff.contains(&Block::Sandstone), "{beach_bluff:?}");
        assert!(
            plains_bluff.contains(&Block::Tuff)
                || plains_bluff.contains(&Block::Andesite)
                || plains_bluff.contains(&Block::Gravel),
            "{plains_bluff:?}"
        );

        let hydro = coast_hydro(0.85);
        for b in [
            Biome::Badlands,
            Biome::ErodedBadlands,
            Biome::WoodedBadlands,
            Biome::Desert,
        ] {
            let t = TopInput {
                x: 120,
                z: -240,
                y: 72,
                biome: b,
                relief: Relief {
                    d2: 2,
                    d4: 4,
                    steep: false,
                },
                water_depth: None,
                field_height: 72.0,
                ceiling: false,
            };
            assert_eq!(rules.coastal_surface_block(&t, &hydro), None);
        }
    }

    #[test]
    fn lowland_geom_aspect_and_curvature_drive_moisture_and_outcrops() {
        let rules = SurfaceRules::new(crate::seeds::terrain_seed(42069));
        let hydro = coast_hydro(0.0);

        let neutral = TerrainGeom::default();
        let north_hollow = TerrainGeom {
            slope: 0.30,
            aspect: -0.65,
            curvature: 0.25,
        };
        let south_slope = TerrainGeom {
            slope: 0.45,
            aspect: 0.65,
            curvature: -0.10,
        };
        let steep_spur = TerrainGeom {
            slope: 0.90,
            aspect: 0.10,
            curvature: -0.32,
        };

        let mut north_moss = 0usize;
        let mut south_moss = 0usize;
        let mut south_coarse = 0usize;
        let mut spur_rock = 0usize;

        for i in 0..160 {
            let x = -600 + i * 11;
            let z = 300 + (i % 19) * 13;
            let t_gentle = TopInput {
                x,
                z,
                y: 110,
                biome: Biome::Plains,
                relief: Relief {
                    d2: 1,
                    d4: 2,
                    steep: false,
                },
                water_depth: None,
                field_height: 110.0,
                ceiling: false,
            };
            assert_eq!(
                rules.top_block_with_geom_and_hydro(&t_gentle, &hydro, neutral),
                rules.top_block_with_hydro(&t_gentle, &hydro)
            );
            if rules.top_block_with_geom_and_hydro(&t_gentle, &hydro, north_hollow)
                == Block::MossBlock
            {
                north_moss += 1;
            }
            let b_south = rules.top_block_with_geom_and_hydro(&t_gentle, &hydro, south_slope);
            if b_south == Block::MossBlock {
                south_moss += 1;
            }
            if b_south == Block::CoarseDirt {
                south_coarse += 1;
            }
            let t_spur = TopInput {
                relief: Relief {
                    d2: 2,
                    d4: 4,
                    steep: false,
                },
                ..t_gentle
            };
            if rules
                .top_block_with_geom_and_hydro(&t_spur, &hydro, steep_spur)
                .is_rock()
            {
                spur_rock += 1;
            }
        }
        assert!(
            north_moss > south_moss + 20,
            "expected north hollow moss ({north_moss}) > south slope moss ({south_moss})"
        );
        assert!(south_coarse > 15, "expected dry south coarse dirt: {south_coarse}");
        assert!(spur_rock > 100, "expected rocky outcrops on steep convex spur: {spur_rock}");
    }

    #[test]
    fn real_world_surface_rules_have_zero_chunk_seams() {
        let seed = crate::seeds::terrain_seed(42069);
        let rules = SurfaceRules::new(seed);
        let erosion = KeenisErosion::new(seed);
        let hydro = erosion.hydro();

        let eval = |x: i32, z: i32| -> Block {
            let hc = hydro.sample_column(f64::from(x), f64::from(z));
            let y = final_height_at(&erosion, x, z).floor() as i32;
            let water_depth = if hc.has_water() {
                Some((hc.river_water_y.floor() as i32 - y).max(1))
            } else if y < 63 {
                Some(63 - y)
            } else {
                None
            };
            let biome = if hc.base.coast > 0.70 && y <= 66 {
                Biome::Beach
            } else if y >= 130 {
                Biome::Taiga
            } else if hc.base.erosion < -0.1 {
                Biome::Forest
            } else {
                Biome::Plains
            };
            let t = TopInput {
                x,
                z,
                y,
                biome,
                relief: Relief::from_final(&erosion, x, z),
                water_depth,
                field_height: hc.base.height,
                ceiling: false,
            };
            let g = final_geom(&erosion, x, z, SLOPE_STEP as i32);
            let calls = Cell::new(0);
            let lazy = rules.top_block_lazy_with_geom_and_hydro(&t, &hc, g, || {
                calls.set(calls.get() + 1);
                biome
            });
            assert!(calls.get() <= 1, "biome() called more than once at ({x},{z})");
            let eager = rules.top_block_with_geom_and_hydro(&t, &hc, g);
            assert_eq!(lazy, eager, "lazy/eager mismatch at ({x},{z})");
            lazy
        };

        let mut border_changes = 0usize;
        let mut border_total = 0usize;
        let mut interior_changes = 0usize;
        let mut interior_total = 0usize;

        for z in 0..32_i32 {
            let mut prev = eval(-1, z);
            for x in 0..64_i32 {
                let cur = eval(x, z);
                assert_eq!(cur, eval(x, z));
                if x.rem_euclid(16) == 0 {
                    border_total += 1;
                    if cur != prev {
                        border_changes += 1;
                    }
                } else {
                    interior_total += 1;
                    if cur != prev {
                        interior_changes += 1;
                    }
                }
                prev = cur;
            }
        }

        let border_rate = border_changes as f32 / border_total as f32;
        let interior_rate = interior_changes as f32 / interior_total as f32;
        assert!(
            border_rate <= interior_rate + 0.10,
            "chunk-border block-change rate ({border_rate:.3}) significantly exceeds interior ({interior_rate:.3})"
        );
    }

    #[test]
    fn submerged_alpine_floors_never_emit_grass_or_moss() {
        // Wave-2 D2-P0-1: submerged alpine tarns/lakes/rivers (y >= 260) must never get live
        // GrassBlock / MossBlock / Podzol / Mycelium underwater.
        let rules = SurfaceRules::new(42);
        for y in [260, 300, 450, 720, 950, 1150] {
            for i in 0..16 {
                let x = 120 + i * 37;
                let z = -340 + i * 29;
                let b = rules.top_block(&TopInput {
                    x,
                    z,
                    y,
                    biome: Biome::Meadow,
                    relief: Relief {
                        d2: 0,
                        d4: 0,
                        steep: false,
                    },
                    water_depth: Some(4),
                    field_height: (y + 4) as f32,
                    ceiling: false,
                });
                assert!(
                    !matches!(
                        b,
                        Block::GrassBlock | Block::MossBlock | Block::Podzol | Block::Mycelium
                    ),
                    "submerged vegetation block {b:?} at ({x},{y},{z})"
                );
            }
        }
    }

    #[test]
    fn ceiling_never_emits_falling_gravel_or_sand() {
        // Wave-2 P0-6: vein_or and dry-wash branches must never place gravity-falling Gravel/Sand
        // on cave or overhang ceilings.
        let rules = SurfaceRules::new(42);
        let reliefs = [
            Relief { d2: 0, d4: 0, steep: false },
            Relief { d2: 1, d4: 2, steep: false },
            Relief { d2: 3, d4: 6, steep: true },
        ];
        for (bi, &biome) in Biome::ALL.iter().enumerate() {
            for (ri, &relief) in reliefs.iter().enumerate() {
                for y in [70, 95, 140, 280, 520, 900] {
                    for k in 0..8 {
                        let x = (bi as i32) * 53 + k * 19 + (ri as i32) * 7;
                        let z = (ri as i32) * 71 - k * 23 + y;
                        let b = rules.top_block(&TopInput {
                            x,
                            z,
                            y,
                            biome,
                            relief,
                            water_depth: None,
                            field_height: y as f32,
                            ceiling: true,
                        });
                        assert!(
                            !matches!(b, Block::Gravel | Block::Sand | Block::RedSand),
                            "gravity-falling {b:?} on ceiling at ({x},{y},{z}) biome={biome:?} relief={relief:?}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn active_braid_bars_emit_bare_gravel_shingle_never_jungle_grass() {
        let rules = SurfaceRules::new(crate::seeds::terrain_seed(2026));
        let braid_hydro = HydroColumn {
            base: crate::field::Column {
                height: 86.0,
                ..crate::field::Column::default()
            },
            river_water_y: crate::hydro::NO_WATER,
            river_is_lake: false,
            river_is_split: true,
            river_flux: 40.0,
            river_half_width: 24.0,
            river_distance: 20.4,
            river_level: 0,
            river_bend_lat: 0.0,
            braid_activity: 0.85,
            is_waterfall_lip: false,
        };
        let mut seen = std::collections::HashSet::new();
        for i in 0..400 {
            let t = TopInput {
                x: i * 7 - 1400,
                z: i * 11 + 300,
                y: 86,
                biome: Biome::Jungle,
                relief: Relief { d2: 0, d4: 1, steep: false },
                water_depth: None,
                field_height: 86.0,
                ceiling: false,
            };
            let b = rules.top_block_lazy_with_hydro(&t, &braid_hydro, || Biome::Jungle);
            assert!(
                !matches!(b, Block::GrassBlock | Block::Podzol | Block::Mycelium | Block::Dirt),
                "active braid bar in Jungle must never emit lush grass/forest floor, got {b:?}"
            );
            seen.insert(b);
        }
        assert!(seen.contains(&Block::Gravel), "expected Gravel on braid bars, saw {seen:?}");
        assert!(seen.contains(&Block::Andesite), "expected Andesite on braid bars, saw {seen:?}");
        assert!(seen.contains(&Block::Sand), "expected Sand on braid bars, saw {seen:?}");
    }

    #[test]
    fn gorge_and_waterfall_walls_emit_layered_strata_moss_and_talus_without_touching_arid_canyons() {
        let rules = SurfaceRules::new(crate::seeds::terrain_seed(2026));
        let gorge_hydro = HydroColumn {
            base: crate::field::Column {
                height: 130.0,
                ..crate::field::Column::default()
            },
            river_water_y: crate::hydro::NO_WATER,
            river_is_lake: false,
            river_is_split: false,
            river_flux: 25.0,
            river_half_width: 6.0,
            river_distance: 16.0,
            river_level: 1,
            river_bend_lat: 0.0,
            braid_activity: 0.0,
            is_waterfall_lip: false,
        };
        let splash_hydro = HydroColumn {
            river_distance: 10.0,
            ..gorge_hydro
        };
        let mut wall_blocks = std::collections::HashSet::new();
        let mut splash_blocks = std::collections::HashSet::new();
        for i in 0..200 {
            let x = i * 5 - 500;
            let z = i * 7 + 120;
            // Steep gorge wall across elevations 105..165
            let y_wall = 105 + (i % 60);
            let t_wall = TopInput {
                x,
                z,
                y: y_wall,
                biome: Biome::Forest,
                relief: Relief { d2: 4, d4: 6, steep: true },
                water_depth: None,
                field_height: 150.0,
                ceiling: false,
            };
            wall_blocks.insert(rules.top_block_lazy_with_hydro(&t_wall, &gorge_hydro, || Biome::Forest));

            // Wet splash-zone talus foot near plunge pool (y = 98..103)
            let y_splash = 98 + (i % 6);
            let t_splash = TopInput {
                x,
                z,
                y: y_splash,
                biome: Biome::Forest,
                relief: Relief { d2: 2, d4: 3, steep: false },
                water_depth: None,
                field_height: 150.0,
                ceiling: false,
            };
            splash_blocks.insert(rules.top_block_lazy_with_hydro(&t_splash, &splash_hydro, || Biome::Forest));

            // Desert canyon must stay sandstone/terracotta, never gray gorge rock.
            let t_desert = TopInput {
                x,
                z,
                y: y_wall,
                biome: Biome::Desert,
                relief: Relief { d2: 4, d4: 6, steep: true },
                water_depth: None,
                field_height: 150.0,
                ceiling: false,
            };
            let b_des = rules.top_block_lazy_with_hydro(&t_desert, &gorge_hydro, || Biome::Desert);
            assert!(
                matches!(b_des, Block::Sandstone | Block::Terracotta | Block::Sand | Block::CoarseDirt),
                "desert canyon must not receive gray gorge strata, got {b_des:?}"
            );
        }
        assert!(wall_blocks.contains(&Block::Andesite), "expected Andesite in gorge wall, saw {wall_blocks:?}");
        assert!(wall_blocks.contains(&Block::Tuff), "expected Tuff in gorge wall, saw {wall_blocks:?}");
        assert!(wall_blocks.contains(&Block::DripstoneBlock), "expected DripstoneBlock in gorge wall, saw {wall_blocks:?}");
        assert!(wall_blocks.contains(&Block::Deepslate), "expected Deepslate in gorge wall, saw {wall_blocks:?}");
        assert!(splash_blocks.contains(&Block::MossBlock), "expected MossBlock in wet splash zone, saw {splash_blocks:?}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fill_strata_column_matches_per_block() {
        let rules = SurfaceRules::new(42069);
        let mut total = 0usize;
        let mut veins = 0usize;
        let mut low_bands = 0usize;
        for &(x0, z0, base, sed) in &[
            (0, 0, 95.0f32, 0.5f32),
            (-48, 80, 380.0, 0.0),
            (3005, -3011, 1120.0, 0.05),
            (-3328, 7776, 260.0, 0.85),
            (29_999_984, -30_000_000, 950.0, 0.0),
        ] {
            let (y_lo, y_hi) = (-64, 720);
            let mut lat = rules.strata_lattice(x0, z0, y_lo, y_hi);
            let n = (y_hi - y_lo + 1) as usize;
            let mut col = vec![Block::Air; n];
            let mut col_lat = vec![Block::Air; n];
            for lz in 0..16 {
                for lx in 0..16 {
                    let (x, z) = (x0 + lx, z0 + lz);
                    let fh = base + (lx * 5 - lz * 3) as f32 * 2.5;
                    let s = (sed + lz as f32 * 0.02).min(1.0);
                    rules.fill_strata_column(x, z, y_hi, y_lo, fh, s, &mut col);
                    rules.fill_strata_column_in(&mut lat, x, z, y_hi, y_lo, fh, s, &mut col_lat);
                    for (k, (&a, &b)) in col.iter().zip(&col_lat).enumerate() {
                        let y = y_hi - k as i32;
                        let v = rules.vein(x, y, z);
                        let want = v.unwrap_or_else(|| rules.strata_with_province(x, y, z, fh, s));
                        assert_eq!(a, want, "column mismatch at ({x},{y},{z})");
                        assert_eq!(b, want, "lattice column mismatch at ({x},{y},{z})");
                        total += 1;
                        veins += usize::from(v.is_some());
                        low_bands += usize::from(
                            v.is_none()
                                && y < ROCK_FROM
                                && strata_block_with_province_for_test(&rules, x, y, z, fh, s)
                                    == Block::Stone,
                        );
                    }
                }
            }
            // A lattice of another footprint or seed falls back to the per-column path.
            let mut other = rules.strata_lattice(x0 + 16, z0, y_lo, y_hi);
            rules.fill_strata_column_in(&mut other, x0, z0, y_hi, y_lo, base, sed, &mut col_lat);
            rules.fill_strata_column(x0, z0, y_hi, y_lo, base, sed, &mut col);
            assert_eq!(col, col_lat);
            let mut foreign = SurfaceRules::new(7).strata_lattice(x0, z0, y_lo, y_hi);
            rules.fill_strata_column_in(&mut foreign, x0, z0, y_hi, y_lo, base, sed, &mut col_lat);
            assert_eq!(col, col_lat);
        }
        assert!(veins > 0, "no vein blocks covered");
        assert!(low_bands > 0, "no below-ROCK_FROM stone bands covered");
        assert!(total > veins);

        // Empty and single-block ranges.
        rules.fill_strata_column(5, 9, 99, 100, 300.0, 0.3, &mut []);
        let mut one = [Block::Air];
        rules.fill_strata_column(5, 9, 100, 100, 300.0, 0.3, &mut one);
        let want = rules
            .vein(5, 100, 9)
            .unwrap_or_else(|| rules.strata_with_province(5, 100, 9, 300.0, 0.3));
        assert_eq!(one[0], want);
    }

    fn strata_block_with_province_for_test(
        rules: &SurfaceRules,
        x: i32,
        y: i32,
        z: i32,
        fh: f32,
        sed: f32,
    ) -> Block {
        crate::strata::strata_block_with_province(rules.seed, x, y, z, fh, sed)
    }
}
