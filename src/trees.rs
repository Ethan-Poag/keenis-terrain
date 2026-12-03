// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ethan Poag.
//! Trees as a pure function of the position and the biome's tree mix, shared by the Pumpkin
//! server and the Keenis client far view.
//!
//! The world is cut into a uniform [`TREE_GRID`]-block grid with at most one candidate tree per
//! grid cell. [`tree_at`] decides it from the cell, the biome's [`TreeMix`] at the trunk and
//! the ground there ([`TreeGround`]); a hash picks the kind, shape and the trunk's jitter, so
//! canopies stay near their cell. There is no RNG state: every roll is a stable 64-bit hash of
//! (cell, salt) and does not depend on any seed, so server and client agree on every position.
//!
//! [`cell_tree`] is the statistical texture for WIDE far cells (4+ blocks), where individual
//! trees are not drawn.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::cast_lossless,
    clippy::cast_possible_wrap,
    clippy::match_same_arms,
    clippy::many_single_char_names,
    clippy::float_cmp
)]

use crate::blocks::{Biome, Block};
use crate::hash::{mix64, unit};
use crate::snow_band::snow_coverage;
use crate::snow_tiers::cell_snows;

/// Side of the uniform tree grid in blocks.
pub const TREE_GRID: i32 = 5;

/// Widest cell that is NOT a wide cell: [`cell_tree`] draws nothing up to this width.
pub const NARROW_MAX_WIDTH: i32 = 3;

/// Steepest field slope a tree grows on.
pub const MAX_TREE_SLOPE: f32 = 1.2;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TreeKind {
    Oak,
    Birch,
    Spruce,
    Jungle,
    Acacia,
    DarkOak,
    Cherry,
    Mangrove,
}

impl TreeKind {
    pub const ALL: [TreeKind; 8] = [
        Self::Oak,
        Self::Birch,
        Self::Spruce,
        Self::Jungle,
        Self::Acacia,
        Self::DarkOak,
        Self::Cherry,
        Self::Mangrove,
    ];

    #[must_use]
    pub const fn leaves_name(self) -> &'static str {
        match self {
            Self::Oak => "minecraft:oak_leaves",
            Self::Birch => "minecraft:birch_leaves",
            Self::Spruce => "minecraft:spruce_leaves",
            Self::Jungle => "minecraft:jungle_leaves",
            Self::Acacia => "minecraft:acacia_leaves",
            Self::DarkOak => "minecraft:dark_oak_leaves",
            Self::Cherry => "minecraft:cherry_leaves",
            Self::Mangrove => "minecraft:mangrove_leaves",
        }
    }

    #[must_use]
    pub const fn log_name(self) -> &'static str {
        match self {
            Self::Oak => "minecraft:oak_log",
            Self::Birch => "minecraft:birch_log",
            Self::Spruce => "minecraft:spruce_log",
            Self::Jungle => "minecraft:jungle_log",
            Self::Acacia => "minecraft:acacia_log",
            Self::DarkOak => "minecraft:dark_oak_log",
            Self::Cherry => "minecraft:cherry_log",
            Self::Mangrove => "minecraft:mangrove_log",
        }
    }

    /// Blocks from the ground's top to the canopy's top.
    #[must_use]
    pub const fn canopy_height(self) -> i32 {
        match self {
            Self::Oak => 6,
            Self::Birch => 7,
            Self::Spruce => 8,
            Self::Jungle => 10,
            Self::Acacia => 6,
            Self::DarkOak => 7,
            Self::Cherry => 7,
            Self::Mangrove => 8,
        }
    }

    /// Canopy footprint: its side, and whether it is a plus (else a full square).
    #[must_use]
    pub const fn footprint(self) -> (i32, bool) {
        match self {
            Self::Oak => (3, false),
            Self::Birch => (3, true),
            Self::Spruce => (3, true),
            Self::Jungle => (4, false),
            Self::Acacia => (3, false),
            Self::DarkOak => (4, false),
            Self::Cherry => (3, false),
            Self::Mangrove => (3, false),
        }
    }

    /// Blocks the footprint covers.
    #[must_use]
    pub const fn footprint_area(self) -> i32 {
        let (size, plus) = self.footprint();
        if plus { 2 * size - 1 } else { size * size }
    }

    /// Fraction of a grid cell the canopy covers.
    #[must_use]
    pub fn share(self) -> f32 {
        self.footprint_area() as f32 / (TREE_GRID * TREE_GRID) as f32
    }

    /// Whether the kind has a vanilla alternate shape (fancy oak, super birch, pine, mega
    /// jungle, tall mangrove).
    #[must_use]
    pub const fn has_alt(self) -> bool {
        matches!(
            self,
            Self::Oak | Self::Birch | Self::Spruce | Self::Jungle | Self::Mangrove
        )
    }

    /// Whether the kind can also lie as a fallen log.
    #[must_use]
    pub const fn has_fallen(self) -> bool {
        matches!(self, Self::Oak | Self::Birch | Self::Spruce | Self::Jungle)
    }
}

/// The trees of a biome. `density` is the fraction of grid cells that hold a tree.
///
/// `alt` is the vanilla alternate shape (Oak fancy oak, Birch super birch, Spruce pine, Jungle
/// mega jungle (2x2), Mangrove tall mangrove). Dark oak is always 2x2.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TreeMix {
    pub primary: TreeKind,
    pub secondary: Option<TreeKind>,
    /// Chance a tree is the secondary kind.
    pub secondary_frac: f32,
    pub density: f32,
    /// Chance a tree takes its alternate shape.
    pub alt_frac: f32,
    /// Chance a tree is a fallen log instead.
    pub fallen_frac: f32,
    /// Deepest water above the ground a tree still grows in.
    pub max_water: i32,
}

const fn mix(
    primary: TreeKind,
    secondary: Option<TreeKind>,
    frac: f32,
    density: f32,
    alt_frac: f32,
    fallen_frac: f32,
    max_water: i32,
) -> TreeMix {
    TreeMix {
        primary,
        secondary,
        secondary_frac: frac,
        density,
        alt_frac,
        fallen_frac,
        max_water,
    }
}

/// The tree mix of a biome, `None` where trees are not placed (they keep vanilla or nothing).
///
/// Density is per 5x5 cell: vanilla's count per chunk / 10.24, capped at 0.95.
#[must_use]
pub fn biome_mix(b: Biome) -> Option<TreeMix> {
    use Biome as B;
    use TreeKind::{Acacia, Birch, Cherry, DarkOak, Jungle, Mangrove, Oak, Spruce};
    Some(match b {
        B::Forest => mix(Oak, Some(Birch), 0.2, 0.9, 0.1, 0.03, 0),
        B::FlowerForest => mix(Oak, Some(Birch), 0.2, 0.6, 0.1, 0.03, 0),
        B::BirchForest => mix(Birch, None, 0.0, 0.9, 0.0, 0.03, 0),
        B::OldGrowthBirchForest => mix(Birch, None, 0.0, 0.9, 0.5, 0.03, 0),
        B::DarkForest => mix(DarkOak, Some(Oak), 0.15, 0.95, 0.1, 0.0, 0),
        B::Plains | B::SunflowerPlains => mix(Oak, None, 0.0, 0.005, 0.1, 0.1, 0),
        B::Meadow => mix(Oak, Some(Birch), 0.5, 0.003, 0.5, 0.0, 0),
        B::CherryGrove => mix(Cherry, None, 0.0, 0.9, 0.0, 0.0, 0),
        B::Taiga | B::SnowyTaiga => mix(Spruce, None, 0.0, 0.9, 0.33, 0.03, 0),
        B::OldGrowthPineTaiga => mix(Spruce, None, 0.0, 0.95, 0.5, 0.03, 0),
        B::OldGrowthSpruceTaiga => mix(Spruce, None, 0.0, 0.95, 0.2, 0.03, 0),
        B::Grove => mix(Spruce, None, 0.0, 0.9, 0.3, 0.0, 0),
        B::SnowyPlains | B::IceSpikes => mix(Spruce, None, 0.0, 0.01, 0.0, 0.0, 0),
        B::WindsweptForest => mix(Spruce, Some(Oak), 0.33, 0.3, 0.0, 0.03, 0),
        B::WindsweptHills | B::WindsweptGravellyHills => {
            mix(Spruce, Some(Oak), 0.33, 0.01, 0.0, 0.0, 0)
        }
        B::Jungle => mix(Jungle, Some(Oak), 0.1, 0.95, 0.2, 0.02, 0),
        B::SparseJungle => mix(Jungle, Some(Oak), 0.1, 0.2, 0.0, 0.02, 0),
        B::BambooJungle => mix(Jungle, Some(Oak), 0.05, 0.6, 0.7, 0.0, 0),
        B::Savanna | B::SavannaPlateau => mix(Acacia, Some(Oak), 0.2, 0.11, 0.0, 0.0, 0),
        B::WindsweptSavanna => mix(Acacia, Some(Oak), 0.2, 0.2, 0.0, 0.0, 0),
        B::WoodedBadlands => mix(Oak, None, 0.0, 0.5, 0.0, 0.03, 0),
        B::Swamp => mix(Oak, None, 0.0, 0.2, 0.0, 0.0, 2),
        B::MangroveSwamp => mix(Mangrove, None, 0.0, 0.95, 0.15, 0.0, 5),
        B::River | B::FrozenRiver => mix(Oak, None, 0.0, 0.01, 0.1, 0.0, 0),
        b if b.is_ocean() => mix(Oak, None, 0.0, 0.01, 0.1, 0.0, 0),
        _ => return None,
    })
}

/// [`biome_mix`] of a vanilla biome name, with or without the `minecraft:` prefix.
#[must_use]
pub fn biome_trees(name: &str) -> Option<TreeMix> {
    biome_mix(Biome::from_name(name))
}

const SALT_PRESENCE: u64 = 0x1;
const SALT_KIND: u64 = 0x2;
const SALT_JITTER_X: u64 = 0x3;
const SALT_JITTER_Z: u64 = 0x4;
const SALT_WIDE: u64 = 0x5;
const SALT_WIDE_KIND: u64 = 0x6;
const SALT_ALT: u64 = 0x7;
const SALT_FALLEN: u64 = 0x8;

/// Stable 64-bit hash of (`x`, `z`, `salt`); no state, no seed.
fn hroll(x: i32, z: i32, salt: u64) -> u64 {
    let key = u64::from(x as u32) | (u64::from(z as u32) << 32);
    mix64(mix64(key ^ salt.wrapping_mul(0x9e37_79b9_7f4a_7c15)).wrapping_add(salt))
}

/// Uniform `[0, 1)` from (`x`, `z`, `salt`).
fn roll(x: i32, z: i32, salt: u64) -> f32 {
    unit(hroll(x, z, salt))
}

/// The trunk position of grid cell (`gx`, `gz`): one of 3x3 blocks starting one block into the
/// cell.
#[must_use]
pub fn trunk(gx: i32, gz: i32) -> (i32, i32) {
    let jx = (hroll(gx, gz, SALT_JITTER_X) % 3) as i32;
    let jz = (hroll(gx, gz, SALT_JITTER_Z) % 3) as i32;
    (
        gx.wrapping_mul(TREE_GRID).wrapping_add(1 + jx),
        gz.wrapping_mul(TREE_GRID).wrapping_add(1 + jz),
    )
}

/// What a tree would stand on, from the shared top-block model at the trunk with the far
/// inputs.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TreeGround {
    /// [`crate::surface_rules::SurfaceRules::top_block`] at the trunk.
    pub ground: Block,
    /// Water blocks above the ground.
    pub water_depth: Option<i32>,
    /// Field slope at the trunk.
    pub slope: f32,
    /// Alpine snow picks the trunk: `cell_snows(snow_coverage(y, slope), x, z, 1)`.
    pub snow: bool,
}

impl TreeGround {
    /// The alpine snow pick for a trunk at (`x`, `z`) with ground height `y`.
    #[must_use]
    pub fn snow_at(x: i32, z: i32, y: i32, slope: f32) -> bool {
        cell_snows(snow_coverage(y as f32, slope), x, z, 1)
    }
}

/// Whether a tree of `kind` can grow on `g` in a biome with `mix`.
#[must_use]
pub fn can_grow(kind: TreeKind, mix: &TreeMix, g: &TreeGround) -> bool {
    if g.water_depth.unwrap_or(0) > mix.max_water || g.slope >= MAX_TREE_SLOPE || g.slope.is_nan() {
        return false;
    }
    if g.snow && kind != TreeKind::Spruce {
        return false;
    }
    match kind {
        TreeKind::Spruce if matches!(g.ground, Block::SnowBlock | Block::PowderSnow) => true,
        TreeKind::Mangrove => matches!(
            g.ground,
            Block::Mud | Block::Dirt | Block::GrassBlock | Block::Clay | Block::MossBlock
        ),
        _ => match g.ground {
            Block::Mud => mix.max_water > 0,
            b => matches!(
                b,
                Block::GrassBlock
                    | Block::Dirt
                    | Block::CoarseDirt
                    | Block::Podzol
                    | Block::MossBlock
            ),
        },
    }
}

/// One tree of a grid cell.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TreeSite {
    pub kind: TreeKind,
    /// The vanilla alternate shape.
    pub alt: bool,
    /// A fallen log (covers no canopy).
    pub fallen: bool,
    /// Trunk position.
    pub x: i32,
    pub z: i32,
}

impl TreeSite {
    /// Whether the trunk is 2x2 (dark oak, mega jungle).
    #[must_use]
    pub const fn two_by_two(&self) -> bool {
        matches!(self.kind, TreeKind::DarkOak)
            || (matches!(self.kind, TreeKind::Jungle) && self.alt)
    }

    /// Whether the canopy covers block (`x`, `z`). The canopy is centred on the trunk: a 3x3
    /// square or plus, or 4x4 (trunk-1..=trunk+2) for 2x2 trunks. Fallen trees cover nothing.
    #[must_use]
    pub fn covers(&self, x: i32, z: i32) -> bool {
        if self.fallen {
            return false;
        }
        let (dx, dz) = (
            i64::from(x) - i64::from(self.x),
            i64::from(z) - i64::from(self.z),
        );
        if self.two_by_two() {
            return (-1..=2).contains(&dx) && (-1..=2).contains(&dz);
        }
        if !(-1..=1).contains(&dx) || !(-1..=1).contains(&dz) {
            return false;
        }
        !self.kind.footprint().1 || dx.abs() + dz.abs() <= 1
    }
}

/// The tree of grid cell (`gx`, `gz`), if its roll is under the density and it can grow on
/// `g`. The caller supplies the mix of the biome AT THE TRUNK ([`trunk`]) and the ground there.
#[must_use]
pub fn tree_at(gx: i32, gz: i32, mix: &TreeMix, g: &TreeGround) -> Option<TreeSite> {
    if roll(gx, gz, SALT_PRESENCE) >= mix.density {
        return None;
    }
    let kind = match mix.secondary {
        Some(s) if roll(gx, gz, SALT_KIND) < mix.secondary_frac => s,
        _ => mix.primary,
    };
    let alt = match kind {
        TreeKind::DarkOak => false,
        k if k.has_alt() => roll(gx, gz, SALT_ALT) < mix.alt_frac,
        _ => false,
    };
    // A fallen log is never also a fancy tree.
    let fallen = kind.has_fallen() && roll(gx, gz, SALT_FALLEN) < mix.fallen_frac;
    if !can_grow(kind, mix, g) {
        return None;
    }
    let (x, z) = trunk(gx, gz);
    Some(TreeSite {
        kind,
        alt: alt && !fallen,
        fallen,
        x,
        z,
    })
}

/// The tree kind that stands over the WIDE far cell of `width` blocks (4+) whose minimum
/// corner is (`x`, `z`), if any.
///
/// This is statistical texture, a pure density roll, NOT tree positions: the far view uses it
/// where cells are too wide to place single trees. Narrow cells (up to [`NARROW_MAX_WIDTH`])
/// get `None`; callers place those with [`tree_at`].
#[must_use]
pub fn cell_tree(x: i32, z: i32, width: i32, mix: &TreeMix) -> Option<TreeKind> {
    if width <= NARROW_MAX_WIDTH {
        return None;
    }
    let salt = |s: u64| s ^ (width as u64).wrapping_mul(0x1_0000_0001);
    if roll(x, z, salt(SALT_WIDE)) >= mix.density {
        return None;
    }
    Some(match mix.secondary {
        Some(s) if roll(x, z, salt(SALT_WIDE_KIND)) < mix.secondary_frac => s,
        _ => mix.primary,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn single(kind: TreeKind, density: f32) -> TreeMix {
        mix(kind, None, 0.0, density, 0.0, 0.0, 0)
    }

    const GRASS: TreeGround = TreeGround {
        ground: Block::GrassBlock,
        water_depth: None,
        slope: 0.1,
        snow: false,
    };

    #[test]
    fn hashing_is_deterministic() {
        let m = biome_trees("minecraft:forest").unwrap();
        for gx in -20..20 {
            for gz in -20..20 {
                assert_eq!(tree_at(gx, gz, &m, &GRASS), tree_at(gx, gz, &m, &GRASS));
                assert_eq!(trunk(gx, gz), trunk(gx, gz));
            }
        }
        for w in [4, 8] {
            assert_eq!(cell_tree(-37, 91, w, &m), cell_tree(-37, 91, w, &m));
        }
        assert_ne!(roll(1, 2, SALT_PRESENCE), roll(1, 2, SALT_KIND));
        assert!((0..1000).all(|i| (0.0..1.0).contains(&roll(i, -i, SALT_WIDE))));
    }

    #[test]
    fn trunks_lie_in_their_cell_and_canopies_contain_them() {
        for kind in TreeKind::ALL {
            let m = mix(kind, None, 0.0, 1.0, 0.5, 0.0, 5);
            let g = TreeGround {
                ground: Block::Mud,
                ..GRASS
            };
            for gx in -60..60 {
                for gz in -60..60 {
                    let (tx, tz) = trunk(gx, gz);
                    assert!((gx * 5 + 1..=gx * 5 + 3).contains(&tx));
                    assert!((gz * 5 + 1..=gz * 5 + 3).contains(&tz));
                    let t = tree_at(gx, gz, &m, &g).expect("density 1");
                    assert_eq!((t.x, t.z), (tx, tz));
                    assert_eq!(t.kind, kind);
                    assert!(t.covers(t.x, t.z), "{kind:?}");
                    assert!(!t.covers(t.x + 3, t.z) && !t.covers(t.x, t.z - 2));
                }
            }
        }
    }

    #[test]
    fn extreme_cells_do_not_panic() {
        for g in [i32::MIN / 5, i32::MAX / 5, 0, -1] {
            let (x, z) = trunk(g, g);
            let m = single(TreeKind::DarkOak, 1.0);
            if let Some(t) = tree_at(g, g, &m, &GRASS) {
                assert!(t.covers(x, z));
            }
        }
        let t = TreeSite {
            kind: TreeKind::Jungle,
            alt: true,
            fallen: false,
            x: i32::MAX,
            z: i32::MIN,
        };
        assert!(t.covers(i32::MAX, i32::MIN) && !t.covers(i32::MIN, i32::MAX));
    }

    #[test]
    fn shares_are_area_over_the_grid_cell() {
        assert_eq!(TreeKind::Oak.share(), 9.0 / 25.0);
        assert_eq!(TreeKind::Birch.share(), 5.0 / 25.0);
        assert_eq!(TreeKind::Spruce.share(), 5.0 / 25.0);
        assert_eq!(TreeKind::Jungle.share(), 16.0 / 25.0);
        assert_eq!(TreeKind::Acacia.share(), 9.0 / 25.0);
        assert_eq!(TreeKind::DarkOak.share(), 16.0 / 25.0);
        assert_eq!(TreeKind::Cherry.canopy_height(), 7);
        assert_eq!(TreeKind::Mangrove.canopy_height(), 8);
        assert_eq!(TreeKind::Mangrove.log_name(), "minecraft:mangrove_log");
        for kind in TreeKind::ALL {
            let (size, plus) = kind.footprint();
            let covered = (-10..20)
                .flat_map(|x| (-10..20).map(move |z| (x, z)))
                .filter(|&(x, z)| {
                    let (dx, dz) = (x, z);
                    (0..size).contains(&dx)
                        && (0..size).contains(&dz)
                        && (!plus || (dx - size / 2).abs() + (dz - size / 2).abs() <= size / 2)
                })
                .count();
            assert_eq!(covered as i32, kind.footprint_area());
        }
    }

    fn coverage(m: &TreeMix, width: i32) -> f32 {
        let n = 400 / width;
        let mut hit = 0;
        for i in 0..n {
            for j in 0..n {
                // Offset into negative coordinates too.
                if cell_tree(i * width - 200, j * width - 200, width, m).is_some() {
                    hit += 1;
                }
            }
        }
        hit as f32 / (n * n) as f32
    }

    #[test]
    fn wide_coverage_matches_density_and_narrow_is_empty() {
        for kind in TreeKind::ALL {
            let density = 0.6;
            let m = single(kind, density);
            for width in [1, 2, 3] {
                assert_eq!(coverage(&m, width), 0.0);
            }
            for width in [4, 8, 16] {
                let got = coverage(&m, width);
                // Fewer cells at the wider widths: a looser tolerance.
                assert!(
                    (got - density).abs() < 0.02 + 0.0004 * width as f32,
                    "{kind:?} width {width}: {got} vs {density}"
                );
            }
        }
    }

    #[test]
    fn density_zero_never_and_one_always_when_wide() {
        let none = single(TreeKind::Oak, 0.0);
        let all = single(TreeKind::Oak, 1.0);
        for w in [1, 2, 4, 8, 16, 32] {
            for i in -30..30 {
                assert_eq!(cell_tree(i * w, i * 7 * w, w, &none), None);
                if w >= 4 {
                    assert_eq!(cell_tree(i * w, i * 7 * w, w, &all), Some(TreeKind::Oak));
                }
            }
        }
    }

    #[test]
    fn secondary_alt_and_fallen_appear_at_their_fractions() {
        let m = mix(TreeKind::Oak, Some(TreeKind::Birch), 0.25, 1.0, 0.4, 0.2, 0);
        let (mut birch, mut alt, mut fallen, mut total) = (0, 0, 0, 0);
        for gx in -50..50 {
            for gz in -50..50 {
                total += 1;
                let t = tree_at(gx, gz, &m, &GRASS).unwrap();
                birch += i32::from(t.kind == TreeKind::Birch);
                alt += i32::from(t.alt);
                fallen += i32::from(t.fallen);
                assert!(!(t.alt && t.fallen));
            }
        }
        let f = |n: i32| n as f32 / total as f32;
        assert!((f(birch) - 0.25).abs() < 0.03, "{}", f(birch));
        // Alt is suppressed by fallen: 0.4 * (1 - 0.2).
        assert!((f(alt) - 0.32).abs() < 0.03, "{}", f(alt));
        assert!((f(fallen) - 0.2).abs() < 0.03, "{}", f(fallen));
        // Dark oak never has an alt, cherry has no fallen.
        let d = mix(TreeKind::DarkOak, None, 0.0, 1.0, 1.0, 1.0, 0);
        assert!(!tree_at(0, 0, &d, &GRASS).unwrap().alt);
        let c = mix(TreeKind::Cherry, None, 0.0, 1.0, 1.0, 1.0, 0);
        let t = tree_at(0, 0, &c, &GRASS).unwrap();
        assert!(!t.alt && !t.fallen);
    }

    #[test]
    fn growing_conditions() {
        let oak = single(TreeKind::Oak, 1.0);
        let on = |ground, water_depth, slope, snow| TreeGround {
            ground,
            water_depth,
            slope,
            snow,
        };
        assert!(can_grow(TreeKind::Oak, &oak, &GRASS));
        assert!(!can_grow(
            TreeKind::Oak,
            &oak,
            &on(Block::Sand, None, 0.1, false)
        ));
        assert!(!can_grow(
            TreeKind::Oak,
            &oak,
            &on(Block::Mud, None, 0.1, false)
        ));
        assert!(!can_grow(
            TreeKind::Oak,
            &oak,
            &on(Block::GrassBlock, Some(1), 0.1, false)
        ));
        assert!(!can_grow(
            TreeKind::Oak,
            &oak,
            &on(Block::GrassBlock, None, 1.2, false)
        ));
        assert!(!can_grow(
            TreeKind::Oak,
            &oak,
            &on(Block::GrassBlock, None, 0.1, true)
        ));
        let swamp = biome_mix(Biome::Swamp).unwrap();
        assert!(can_grow(
            TreeKind::Oak,
            &swamp,
            &on(Block::Mud, Some(2), 0.1, false)
        ));
        assert!(!can_grow(
            TreeKind::Oak,
            &swamp,
            &on(Block::Mud, Some(3), 0.1, false)
        ));
        let sp = single(TreeKind::Spruce, 1.0);
        assert!(can_grow(
            TreeKind::Spruce,
            &sp,
            &on(Block::SnowBlock, None, 0.1, true)
        ));
        assert!(can_grow(
            TreeKind::Spruce,
            &sp,
            &on(Block::GrassBlock, None, 0.1, true)
        ));
        let mg = biome_mix(Biome::MangroveSwamp).unwrap();
        assert!(can_grow(
            TreeKind::Mangrove,
            &mg,
            &on(Block::Mud, Some(5), 0.1, false)
        ));
        assert!(!can_grow(
            TreeKind::Mangrove,
            &mg,
            &on(Block::Podzol, None, 0.1, false)
        ));
        assert!(!can_grow(
            TreeKind::Mangrove,
            &mg,
            &on(Block::Sand, None, 0.1, false)
        ));
    }

    #[test]
    fn every_kind_is_in_the_table_and_desert_has_none() {
        let mixes: Vec<TreeMix> = Biome::ALL.iter().filter_map(|&b| biome_mix(b)).collect();
        for kind in TreeKind::ALL {
            assert!(
                mixes
                    .iter()
                    .any(|m| m.primary == kind || m.secondary == Some(kind)),
                "{kind:?}"
            );
        }
        assert!(mixes.iter().all(|m| (0.0..=0.95).contains(&m.density)));
        assert!(mixes.iter().all(|m| (0.0..=1.0).contains(&m.alt_frac)));
        assert_eq!(biome_trees("minecraft:desert"), None);
        assert_eq!(biome_trees("pale_garden"), None);
        assert_eq!(biome_trees("minecraft:forest"), biome_mix(Biome::Forest));
        assert_eq!(biome_mix(Biome::Ocean), biome_mix(Biome::DeepFrozenOcean));
        assert_eq!(biome_mix(Biome::Taiga), biome_mix(Biome::SnowyTaiga));
    }
}
