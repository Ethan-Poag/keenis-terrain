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
use crate::strata::strata_block;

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

    /// Statistical stand-in for wide far cells (no model neighbours): `d ~ 4.3 * field slope`,
    /// rounded.
    #[must_use]
    pub fn from_field_slope(slope: f32) -> Self {
        let d = (slope * FIELD_FACTOR + 0.5).floor() as i32;
        Self {
            d2: d,
            d4: d,
            steep: slope >= FIELD_STEEP,
        }
    }
}

/// Height above which rock strata replace cover by slope.
pub const ROCK_FROM: i32 = 260;
/// Height below which moderately steep slopes keep green cover.
pub const ROCK_LOW: i32 = 700;
/// Height below which gentle slopes keep ordinary cover.
pub const VEG_TOP: i32 = 1400;
/// Height from which the alpine snow band replaces cover.
pub const SNOW_FULL: i32 = 1500;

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
    bands: [Block; BAND_LEN],
}

#[inline]
fn within(v: f32, lo: f32, hi: f32) -> bool {
    v >= lo && v <= hi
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

impl SurfaceRules {
    /// Keyed from the terrain sub-seed the client receives in the handshake (never the world
    /// seed).
    #[must_use]
    pub fn new(terrain_seed: u64) -> Self {
        let seed = mix64(terrain_seed ^ mix64(SURFACE_LABEL));
        Self {
            seed,
            bands: build_bands(seed),
        }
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

    /// Stone vein blob at (`x`, `y`, `z`), if any: 3D blobs on an 8-block lattice; the nearest
    /// centre wins.
    #[must_use]
    pub fn vein(&self, x: i32, y: i32, z: i32) -> Option<Block> {
        let (lx, ly, lz) = (
            x.rem_euclid(VEIN_CELL),
            y.rem_euclid(VEIN_CELL),
            z.rem_euclid(VEIN_CELL),
        );
        let (bx, by, bz) = (
            x.div_euclid(VEIN_CELL),
            y.div_euclid(VEIN_CELL),
            z.div_euclid(VEIN_CELL),
        );
        let total: u32 = VEIN_KINDS.iter().map(|k| k.1).sum();
        let mut best: Option<(f32, Block)> = None;
        for oy in -1..=1 {
            for oz in -1..=1 {
                for ox in -1..=1 {
                    let h = hash3(
                        self.seed,
                        SALT_VEIN,
                        bx.wrapping_add(ox),
                        by.wrapping_add(oy),
                        bz.wrapping_add(oz),
                    );
                    if unit(h) >= VEIN_PRESENCE {
                        continue;
                    }
                    let cell = VEIN_CELL as f32;
                    let dx = (lx - VEIN_CELL * ox) as f32 + 0.5 - sub(h, 1) * cell;
                    let dy = (ly - VEIN_CELL * oy) as f32 + 0.5 - sub(h, 2) * cell;
                    let dz = (lz - VEIN_CELL * oz) as f32 + 0.5 - sub(h, 3) * cell;
                    let r = VEIN_RADIUS.0 + sub(h, 4) * VEIN_RADIUS.1;
                    let d2 = dx * dx + dy * dy + dz * dz;
                    if d2 > r * r || best.is_some_and(|(b, _)| b <= d2) {
                        continue;
                    }
                    let mut t = (sub(h, 5) * total as f32) as u32;
                    let mut kind = VEIN_KINDS[0].0;
                    for (block, w) in VEIN_KINDS {
                        kind = block;
                        if t < w {
                            break;
                        }
                        t -= w;
                    }
                    best = Some((d2, kind));
                }
            }
        }
        best.map(|b| b.1)
    }

    #[inline]
    fn vein_or(&self, b: Block, x: i32, y: i32, z: i32) -> Block {
        if b.is_rock() {
            self.vein(x, y, z).unwrap_or(b)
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
        for oz in -1..=1 {
            for ox in -1..=1 {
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
                let d2 = dx * dx + dz * dz;
                if d2 > r * r || best.is_some_and(|(b, _)| b <= d2) {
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

    /// [`Self::top_block`] with the biome supplied lazily: `t.biome` is ignored and `biome()` is
    /// called at most once, only when the vanilla floor rule is reached (the ledge, veg and
    /// strata layers and the stone veins do not depend on the biome).
    #[must_use]
    pub fn top_block_lazy(&self, t: &TopInput, biome: impl FnOnce() -> Biome) -> Block {
        let b = self.top_block_plain(t, biome);
        self.vein_or(b, t.x, t.y, t.z)
    }

    /// [`Self::top_block`] before the stone veins.
    fn top_block_plain(&self, t: &TopInput, biome: impl FnOnce() -> Biome) -> Block {
        let (x, z, y) = (t.x, t.z, t.y);
        let surf = self.noise(&NOISE_SURFACE, x, z);
        let rd = self.depth_from(surf, x, z);

        // gen_terrain_pack.py material_rule: ledge, veg, strata.
        if (ROCK_FROM..SNOW_FULL).contains(&y) {
            let patch = self.noise(&NOISE_PATCH, x, z);
            let high_cover = if patch >= 0.25 {
                Block::MossBlock
            } else {
                Block::GrassBlock
            };
            let cover = if patch >= 0.55 {
                Block::CoarseDirt
            } else {
                Block::GrassBlock
            };
            if t.relief.d2 <= LEDGE_D2 {
                return high_cover;
            }
            if y < VEG_TOP && t.relief.d4 <= VEG_D4 {
                return cover;
            }
            if t.relief.d4 <= VEG_D4 {
                return high_cover;
            }
            if y < ROCK_LOW && t.relief.d4 <= VEG_LOW_D4 {
                return cover;
            }
        }
        if y >= ROCK_FROM.saturating_add(rd) && t.relief.d4 >= ROCK_D4 {
            return self.strata(x, y, z, t.field_height);
        }

        self.vanilla_floor(t, biome(), surf, rd)
    }

    /// `minecraft:overworld/surface` at the floor of a column.
    fn vanilla_floor(&self, t: &TopInput, biome: Biome, surf: f32, rd: i32) -> Block {
        let (x, z, y) = (t.x, t.z, t.y);
        let dry = t.water_depth.is_none_or(|d| d <= 0);
        let not_under_deep = t.water_depth.is_none_or(|d| d <= 5 + rd);
        let hole = rd <= 0;
        let ceiling = t.ceiling;

        // overworld/surface: wooded_badlands grass patches, swamp and mangrove water.
        match biome {
            Biome::WoodedBadlands if y >= 97 + 2 * rd => {
                if badlands_window(surf) {
                    return Block::CoarseDirt;
                }
                // overworld/biome_surface/default
                return if dry { Block::GrassBlock } else { Block::Dirt };
            }
            Biome::Swamp if y == 62 && self.noise(&NOISE_SWAMP, x, z) >= 0.0 => {
                return Block::Water;
            }
            Biome::MangroveSwamp
                if (60..63).contains(&y) && self.noise(&NOISE_SWAMP, x, z) >= 0.0 =>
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
            if y >= 74 + rd {
                return if badlands_window(surf) {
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
            if !hole {
                return Block::OrangeTerracotta;
            }
            if not_under_deep {
                return Block::WhiteTerracotta;
            }
            return gravel_or_stone(ceiling);
        }

        if dry {
            // overworld/surface: not_underwater floor.
            if matches!(biome, Biome::FrozenOcean | Biome::DeepFrozenOcean) && hole {
                return Block::Air;
            }
            return self.biome_surface(t, biome, surf);
        }

        if not_under_deep {
            // overworld/surface: not_under_deep_water floor.
            if matches!(biome, Biome::FrozenOcean | Biome::DeepFrozenOcean) && hole {
                return Block::Water;
            }
            let b = self.under_biome_surface(t, biome, surf);
            return self.disk_or(b, x, z, biome);
        }

        // overworld/surface: deep floor.
        let b = match biome {
            Biome::FrozenPeaks | Biome::JaggedPeaks => Block::Stone,
            Biome::WarmOcean | Biome::LukewarmOcean | Biome::DeepLukewarmOcean => {
                sand_or_sandstone(ceiling)
            }
            _ => gravel_or_stone(ceiling),
        };
        self.disk_or(b, x, z, biome)
    }

    /// `overworld/biome_surface` of a dry floor.
    fn biome_surface(&self, t: &TopInput, biome: Biome, surf: f32) -> Block {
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
                if self.noise(&NOISE_SMALL_PATCH, x, z) >= 1.2 {
                    Block::CoarseDirt
                } else {
                    Block::GrassBlock
                }
            }
            // The shared stone / sand biomes, then overworld/biome_surface/default.
            b => self.shared_surface(b, t, surf).unwrap_or(Block::GrassBlock),
        }
    }

    /// The biome rules `biome_surface` and `under_biome_surface` share.
    fn shared_surface(&self, biome: Biome, t: &TopInput, surf: f32) -> Option<Block> {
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
                if within(self.noise(&NOISE_GRAVEL, x, z), -0.05, 0.05) {
                    gravel_or_stone(t.ceiling)
                } else {
                    Block::Stone
                }
            }
            // overworld/biome_surface/windswept_hills
            Biome::WindsweptHills if surf >= 0.1212 => Block::Stone,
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
    fn under_biome_surface(&self, t: &TopInput, biome: Biome, surf: f32) -> Block {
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
                if surf >= 0.2121 {
                    Block::Stone
                } else {
                    Block::Dirt
                }
            }
            // overworld/under_biome_surface/windswept_gravelly_hills
            Biome::WindsweptGravellyHills => {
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
            b => self.shared_surface(b, t, surf).unwrap_or(Block::Dirt),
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
}
