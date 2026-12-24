// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ethan Poag.
//! Biome surface-block feathering (`FEATHER_VERSION` 1). See `docs/FEATHER.md`.
//!
//! Additive to Formula 9: height, field, climate and snow coverage are untouched. Only the biome
//! that picks the top surface block of a column changes, and only within [`FEATHER_RADIUS`]
//! blocks of a quart-cell border between two biomes whose top-block classes ([`TopClass`])
//! differ.
//!
//! The only border the server (fuzzy-zoomed biomes, world seed) and the client far view (plain
//! quart biomes, no seed) can both evaluate identically is the quart grid, so [`feather`] is a
//! pure function of the quart classes around (x, z) and of (x, z):
//!
//! - Own class `None` (oceans, rivers, swamps, snowy peaks, ...) or no in-range neighbour quart
//!   with a different `Some` class: [`Feather::Interior`] (callers do exactly what Formula 9 did).
//! - Otherwise the nearest differing neighbour (smallest Chebyshev distance `d`, ties by
//!   [`OFFSETS`] order) is chosen, and one hash [`speckle`] against [`FEATHER_THRESHOLDS`]
//!   (`d` = 1, 2, 3 -> 1/2, 1/3, 1/6) decides [`Feather::Take`] (use that neighbour quart's
//!   biome for the top block) or [`Feather::Keep`] (use the own quart biome).
//!
//! Integer only, seed independent, no blending. [`feather_params_hash`] pins the parameters and
//! class table. It is folded into `params_hash` (fold 2, after hydro) since Formula 10.

use crate::snow_tiers::mix32;

/// Version of the feathering rule.
/// 2 = add Mud/Podzol/Mycelium classes and 8 missing overworld surface biomes (35 total).
pub const FEATHER_VERSION: u32 = 2;
/// Feather radius in blocks (Chebyshev distance to the neighbouring quart cell).
pub const FEATHER_RADIUS: i32 = 3;
/// Far LOD cells wider than one block skip feathering: the speckle is a per-block pattern, and a wider cell's single sample could only alias it.
pub const FEATHER_MAX_WIDTH: i32 = 1;
/// Speckle hash salt, distinct from the snow salts.
pub const FEATHER_SALT: u32 = 0x5f3a_c9e1;
/// Integer take-thresholds for d = 1..=3: `floor(2^32 * (R+1-d)/(2R))` -> 1/2, 1/3, 1/6.
pub const FEATHER_THRESHOLDS: [u32; 3] = [0x8000_0000, 0x5555_5555, 0x2aaa_aaaa];

/// Top-surface-block class of a biome.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum TopClass {
    /// Default grass block.
    Grass = 1,
    /// Sand (beach, desert).
    Sand = 2,
    /// Terracotta (badlands).
    Terracotta = 3,
    /// Stone / gravel rock surface (stony shore, stony peaks, windswept gravelly hills).
    Stone = 4,
    /// Mud (mangrove swamp).
    Mud = 5,
    /// Podzol / coarse dirt conifer floor (old-growth pine & spruce taiga).
    Podzol = 6,
    /// Mycelium (mushroom fields).
    Mycelium = 7,
}

/// Biome name -> class, sorted strictly by name for binary search. Every other biome has no class.
pub const TOP_CLASSES: &[(&str, TopClass)] = &[
    ("minecraft:badlands", TopClass::Terracotta),
    ("minecraft:bamboo_jungle", TopClass::Grass),
    ("minecraft:beach", TopClass::Sand),
    ("minecraft:birch_forest", TopClass::Grass),
    ("minecraft:cherry_grove", TopClass::Grass),
    ("minecraft:dappled_forest", TopClass::Grass),
    ("minecraft:dark_forest", TopClass::Grass),
    ("minecraft:desert", TopClass::Sand),
    ("minecraft:eroded_badlands", TopClass::Terracotta),
    ("minecraft:flower_forest", TopClass::Grass),
    ("minecraft:forest", TopClass::Grass),
    ("minecraft:jungle", TopClass::Grass),
    ("minecraft:mangrove_swamp", TopClass::Mud),
    ("minecraft:meadow", TopClass::Grass),
    ("minecraft:mushroom_fields", TopClass::Mycelium),
    ("minecraft:old_growth_birch_forest", TopClass::Grass),
    ("minecraft:old_growth_pine_taiga", TopClass::Podzol),
    ("minecraft:old_growth_spruce_taiga", TopClass::Podzol),
    ("minecraft:pale_garden", TopClass::Grass),
    ("minecraft:plains", TopClass::Grass),
    ("minecraft:savanna", TopClass::Grass),
    ("minecraft:savanna_plateau", TopClass::Grass),
    ("minecraft:snowy_beach", TopClass::Sand),
    ("minecraft:snowy_plains", TopClass::Grass),
    ("minecraft:snowy_taiga", TopClass::Grass),
    ("minecraft:sparse_jungle", TopClass::Grass),
    ("minecraft:stony_peaks", TopClass::Stone),
    ("minecraft:stony_shore", TopClass::Stone),
    ("minecraft:sunflower_plains", TopClass::Grass),
    ("minecraft:taiga", TopClass::Grass),
    ("minecraft:windswept_forest", TopClass::Grass),
    ("minecraft:windswept_gravelly_hills", TopClass::Stone),
    ("minecraft:windswept_hills", TopClass::Grass),
    ("minecraft:windswept_savanna", TopClass::Grass),
    ("minecraft:wooded_badlands", TopClass::Terracotta),
];

/// Class of a biome name, with or without the `minecraft:` prefix. `None` = never feathered.
#[must_use]
pub fn top_class(biome: &str) -> Option<TopClass> {
    let short = biome.strip_prefix("minecraft:").unwrap_or(biome);
    TOP_CLASSES
        .binary_search_by(|(n, _)| n["minecraft:".len()..].cmp(short))
        .ok()
        .map(|i| TOP_CLASSES[i].1)
}

/// Result of [`feather`] for one column.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Feather {
    /// Not near a class border: do what Formula 9 did.
    Interior,
    /// Near a border, keep the own quart biome for the top block.
    Keep,
    /// Near a border, use the biome of the quart at (qx + dqx, qz + dqz) for the top block.
    Take {
        /// Neighbour quart x offset.
        dqx: i32,
        /// Neighbour quart z offset.
        dqz: i32,
    },
}

/// Neighbour quart offsets in tie-break order: W, E, N, S, NW, NE, SW, SE.
pub const OFFSETS: [(i32, i32); 8] = [
    (-1, 0),
    (1, 0),
    (0, -1),
    (0, 1),
    (-1, -1),
    (1, -1),
    (-1, 1),
    (1, 1),
];

const fn axis_distance(l: i32, dq: i32) -> i32 {
    match dq {
        -1 => l + 1,
        1 => 4 - l,
        _ => 0,
    }
}

/// Chebyshev distance in blocks from (`x`, `z`) to the nearest block of the neighbouring quart
/// at offset (`dqx`, `dqz`); `lx = x & 3`, `dqx = -1 -> lx + 1`, `+1 -> 4 - lx`, `0 -> 0`.
#[inline]
#[must_use]
pub const fn quart_distance(x: i32, z: i32, dqx: i32, dqz: i32) -> i32 {
    let a = axis_distance(x & 3, dqx);
    let b = axis_distance(z & 3, dqz);
    if a > b { a } else { b }
}

/// The single 32-bit hash deciding Take / Keep at (`x`, `z`).
#[inline]
#[must_use]
pub const fn speckle(x: i32, z: i32) -> u32 {
    mix32(
        x.cast_unsigned().wrapping_mul(0x8da6_b343)
            ^ z.cast_unsigned().wrapping_mul(0xd816_3841)
            ^ FEATHER_SALT,
    )
}

/// Feathering decision for block column (`x`, `z`). `here` is the own quart's class and
/// `class_at(dqx, dqz)` the class of the quart at that offset (called at most once per
/// in-range offset, never when `here` is `None`).
#[inline]
pub fn feather<F: FnMut(i32, i32) -> Option<TopClass>>(
    x: i32,
    z: i32,
    here: Option<TopClass>,
    mut class_at: F,
) -> Feather {
    let Some(own) = here else {
        return Feather::Interior;
    };
    let mut best: Option<(i32, i32, i32)> = None;
    for (dqx, dqz) in OFFSETS {
        let d = quart_distance(x, z, dqx, dqz);
        if d > FEATHER_RADIUS {
            continue;
        }
        if best.is_some_and(|(bd, _, _)| bd <= d) {
            // Cannot beat the current best (ties go to the earlier offset); the call is
            // skipped, which the contract allows ("at most once").
            continue;
        }
        if class_at(dqx, dqz).is_some_and(|c| c != own) {
            best = Some((d, dqx, dqz));
        }
    }
    match best {
        None => Feather::Interior,
        Some((d, dqx, dqz)) => {
            if speckle(x, z) < FEATHER_THRESHOLDS[(d - 1).cast_unsigned() as usize] {
                Feather::Take { dqx, dqz }
            } else {
                Feather::Keep
            }
        }
    }
}

const _: () = {
    // `feather_take` relies on the take-thresholds strictly decreasing with the distance.
    let mut i = 1;
    while i < FEATHER_THRESHOLDS.len() {
        assert!(FEATHER_THRESHOLDS[i] < FEATHER_THRESHOLDS[i - 1]);
        i += 1;
    }
    assert!(FEATHER_THRESHOLDS.len() == FEATHER_RADIUS as usize);
};

/// [`feather`] reduced to what a biome-only caller needs: `Some((dqx, dqz))` exactly when
/// `feather(..)` returns `Take { dqx, dqz }`, else `None` (Keep or Interior).
///
/// The speckle is computed first. The thresholds decrease with the distance, so it bounds the
/// distance `max_d` of any offset that could still take; no lookup is made when none can, and
/// offsets beyond `max_d` are skipped. The nearest differing offset of `feather` is found in the
/// same order, so if its distance is `<= max_d` the same offset is found here and it takes,
/// otherwise `feather` keeps (its distance is `> max_d`, so its speckle is not below its
/// threshold). `class_at` is called at most as often as in [`feather`].
#[inline]
pub fn feather_take<F: FnMut(i32, i32) -> Option<TopClass>>(
    x: i32,
    z: i32,
    here: Option<TopClass>,
    mut class_at: F,
) -> Option<(i32, i32)> {
    let own = here?;
    let s = speckle(x, z);
    let mut max_d = 0;
    let mut d = FEATHER_RADIUS;
    while d >= 1 {
        if s < FEATHER_THRESHOLDS[(d - 1).cast_unsigned() as usize] {
            max_d = d;
            break;
        }
        d -= 1;
    }
    if max_d == 0 {
        return None;
    }
    let mut best: Option<(i32, i32, i32)> = None;
    for (dqx, dqz) in OFFSETS {
        let d = quart_distance(x, z, dqx, dqz);
        if d > max_d || best.is_some_and(|(bd, _, _)| bd <= d) {
            continue;
        }
        if class_at(dqx, dqz).is_some_and(|c| c != own) {
            best = Some((d, dqx, dqz));
        }
    }
    best.map(|(_, dqx, dqz)| (dqx, dqz))
}

fn fnv(hash: &mut u64, bytes: &[u8]) {
    for b in bytes {
        *hash ^= u64::from(*b);
        *hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
}

/// 64-bit FNV-1a over the version, radius, max width, salt, thresholds and class table.
#[must_use]
pub fn feather_params_hash() -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    fnv(&mut h, &FEATHER_VERSION.to_le_bytes());
    fnv(&mut h, &FEATHER_RADIUS.to_le_bytes());
    fnv(&mut h, &FEATHER_MAX_WIDTH.to_le_bytes());
    fnv(&mut h, &FEATHER_SALT.to_le_bytes());
    for t in FEATHER_THRESHOLDS {
        fnv(&mut h, &t.to_le_bytes());
    }
    for (name, class) in TOP_CLASSES {
        fnv(&mut h, name.as_bytes());
        fnv(&mut h, &[0, *class as u8]);
    }
    h
}

/// Pinned [`feather_params_hash`]: changing the rule must be a conscious act.
pub const EXPECTED_FEATHER_PARAMS_HASH: u64 = 0x2723_ac64_5b30_6326;

#[cfg(test)]
#[allow(
    clippy::unnecessary_wraps,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss
)]
mod tests {
    use super::*;

    type Grid = fn(i32, i32) -> Option<TopClass>;

    fn sand_grass(qx: i32, _qz: i32) -> Option<TopClass> {
        Some(if qx < 0 {
            TopClass::Sand
        } else {
            TopClass::Grass
        })
    }
    fn terra_grass(_qx: i32, qz: i32) -> Option<TopClass> {
        Some(if qz < 10 {
            TopClass::Terracotta
        } else {
            TopClass::Grass
        })
    }
    fn beach_strip(qx: i32, _qz: i32) -> Option<TopClass> {
        match qx {
            ..=-1 => None,
            0..=2 => Some(TopClass::Sand),
            _ => Some(TopClass::Grass),
        }
    }
    fn corner(qx: i32, qz: i32) -> Option<TopClass> {
        Some(if (qx, qz) == (-4, 8) {
            TopClass::Sand
        } else {
            TopClass::Grass
        })
    }

    fn run(grid: Grid, x: i32, z: i32) -> Feather {
        feather(x, z, grid(x >> 2, z >> 2), |dx, dz| {
            grid((x >> 2) + dx, (z >> 2) + dz)
        })
    }

    fn cases() -> Vec<(i32, i32, Feather)> {
        let mut v = Vec::new();
        for z in [0, 37, -123] {
            for x in -6..=5 {
                v.push((x, z, run(sand_grass, x, z)));
            }
        }
        for x in [5, -77] {
            for z in 34..=45 {
                v.push((x, z, run(terra_grass, x, z)));
            }
        }
        for x in -6..=17 {
            v.push((x, 200, run(beach_strip, x, 200)));
        }
        for z in 28..=31 {
            for x in -20..=-17 {
                v.push((x, z, run(corner, x, z)));
            }
        }
        v
    }

    /// (x, z, expected) for cases (a) sand/grass, (b) terracotta/grass, (c) beach strip,
    /// (d) diagonal corner, in the order produced by `cases()`.
    ///
    ///
    /// Hand checks (d from the rule, then the threshold): (-1, 0) has lx = 3, the east quart is
    /// Grass, d = 4 - 3 = 1, so Take below 1/2. (-2, 0) has d = 2 (1/3), (-3, 0) has d = 3
    /// (1/6) and (-4, 0) has d = 4, out of range, so Interior. (0, 0) has lx = 0, the west
    /// quart is Sand, d = 1. (-18, 29): lx = 2, lz = 1, only the SE diagonal differs,
    /// d = max(4 - 2, 4 - 1) = 3 (1/6). (-17, 30): lx = 3, lz = 2, d = max(1, 2) = 2.
    /// (-20, 29): lx = 0, the SE diagonal is d = max(4, 3) = 4, out of range: Interior.
    const GOLDEN: &[(i32, i32, Feather)] = &[
        (-6, 0, Feather::Interior),
        (-5, 0, Feather::Interior),
        (-4, 0, Feather::Interior),
        (-3, 0, Feather::Keep),
        (-2, 0, Feather::Take { dqx: 1, dqz: 0 }),
        (-1, 0, Feather::Take { dqx: 1, dqz: 0 }),
        (0, 0, Feather::Keep),
        (1, 0, Feather::Keep),
        (2, 0, Feather::Keep),
        (3, 0, Feather::Interior),
        (4, 0, Feather::Interior),
        (5, 0, Feather::Interior),
        (-6, 37, Feather::Interior),
        (-5, 37, Feather::Interior),
        (-4, 37, Feather::Interior),
        (-3, 37, Feather::Keep),
        (-2, 37, Feather::Keep),
        (-1, 37, Feather::Keep),
        (0, 37, Feather::Keep),
        (1, 37, Feather::Keep),
        (2, 37, Feather::Keep),
        (3, 37, Feather::Interior),
        (4, 37, Feather::Interior),
        (5, 37, Feather::Interior),
        (-6, -123, Feather::Interior),
        (-5, -123, Feather::Interior),
        (-4, -123, Feather::Interior),
        (-3, -123, Feather::Keep),
        (-2, -123, Feather::Take { dqx: 1, dqz: 0 }),
        (-1, -123, Feather::Take { dqx: 1, dqz: 0 }),
        (0, -123, Feather::Keep),
        (1, -123, Feather::Keep),
        (2, -123, Feather::Keep),
        (3, -123, Feather::Interior),
        (4, -123, Feather::Interior),
        (5, -123, Feather::Interior),
        (5, 34, Feather::Interior),
        (5, 35, Feather::Interior),
        (5, 36, Feather::Interior),
        (5, 37, Feather::Keep),
        (5, 38, Feather::Take { dqx: 0, dqz: 1 }),
        (5, 39, Feather::Keep),
        (5, 40, Feather::Keep),
        (5, 41, Feather::Keep),
        (5, 42, Feather::Keep),
        (5, 43, Feather::Interior),
        (5, 44, Feather::Interior),
        (5, 45, Feather::Interior),
        (-77, 34, Feather::Interior),
        (-77, 35, Feather::Interior),
        (-77, 36, Feather::Interior),
        (-77, 37, Feather::Keep),
        (-77, 38, Feather::Keep),
        (-77, 39, Feather::Take { dqx: 0, dqz: 1 }),
        (-77, 40, Feather::Keep),
        (-77, 41, Feather::Keep),
        (-77, 42, Feather::Keep),
        (-77, 43, Feather::Interior),
        (-77, 44, Feather::Interior),
        (-77, 45, Feather::Interior),
        (-6, 200, Feather::Interior),
        (-5, 200, Feather::Interior),
        (-4, 200, Feather::Interior),
        (-3, 200, Feather::Interior),
        (-2, 200, Feather::Interior),
        (-1, 200, Feather::Interior),
        (0, 200, Feather::Interior),
        (1, 200, Feather::Interior),
        (2, 200, Feather::Interior),
        (3, 200, Feather::Interior),
        (4, 200, Feather::Interior),
        (5, 200, Feather::Interior),
        (6, 200, Feather::Interior),
        (7, 200, Feather::Interior),
        (8, 200, Feather::Interior),
        (9, 200, Feather::Keep),
        (10, 200, Feather::Take { dqx: 1, dqz: 0 }),
        (11, 200, Feather::Take { dqx: 1, dqz: 0 }),
        (12, 200, Feather::Keep),
        (13, 200, Feather::Keep),
        (14, 200, Feather::Keep),
        (15, 200, Feather::Interior),
        (16, 200, Feather::Interior),
        (17, 200, Feather::Interior),
        (-20, 28, Feather::Interior),
        (-19, 28, Feather::Interior),
        (-18, 28, Feather::Interior),
        (-17, 28, Feather::Interior),
        (-20, 29, Feather::Interior),
        (-19, 29, Feather::Keep),
        (-18, 29, Feather::Take { dqx: 1, dqz: 1 }),
        (-17, 29, Feather::Keep),
        (-20, 30, Feather::Interior),
        (-19, 30, Feather::Take { dqx: 1, dqz: 1 }),
        (-18, 30, Feather::Keep),
        (-17, 30, Feather::Take { dqx: 1, dqz: 1 }),
        (-20, 31, Feather::Interior),
        (-19, 31, Feather::Keep),
        (-18, 31, Feather::Keep),
        (-17, 31, Feather::Keep),
    ];

    const SPECKLE_GOLDEN: &[(i32, i32, u32)] = &[
        (0, 0, 0xff58_3652),
        (1, 0, 0x5570_3362),
        (0, 1, 0x06e1_8ee0),
        (-1, -1, 0x1d06_325f),
        (37, -123, 0x54e9_977e),
        (-6, 200, 0xe8cc_b4e2),
        (1000, 1000, 0xe0bc_08b6),
        (-4096, 77, 0x62af_b805),
    ];

    #[test]
    fn goldens_match() {
        assert_eq!(cases(), GOLDEN);
        for &(x, z, h) in SPECKLE_GOLDEN {
            assert_eq!(speckle(x, z), h, "speckle({x}, {z})");
        }
        // Interior columns far from any border in case (a).
        for z in [0, 37, -123] {
            for x in 40..=44 {
                assert_eq!(run(sand_grass, x, z), Feather::Interior);
                assert_eq!(run(sand_grass, -x, z), Feather::Interior);
            }
        }
    }

    #[test]
    fn feather_params_hash_is_pinned() {
        let h = feather_params_hash();
        eprintln!("feather_params_hash = {h:#018x}");
        assert_eq!(h, EXPECTED_FEATHER_PARAMS_HASH);
        assert_eq!(FEATHER_VERSION, 2);
        assert_eq!(crate::default_params_hash(), crate::EXPECTED_PARAMS_HASH);
        assert_eq!(crate::FORMULA_VERSION, 18);
    }

    #[test]
    fn thresholds_match_formula() {
        let r = FEATHER_RADIUS as u64;
        for d in 1..=3_u64 {
            let t = (1_u64 << 32) * (r + 1 - d) / (2 * r);
            assert_eq!(u64::from(FEATHER_THRESHOLDS[d as usize - 1]), t, "d = {d}");
        }
    }

    #[test]
    fn top_class_table() {
        assert!(
            TOP_CLASSES.windows(2).all(|w| w[0].0 < w[1].0),
            "sorted, unique"
        );
        assert!(TOP_CLASSES.iter().all(|(n, _)| n.starts_with("minecraft:")));
        for (name, class) in TOP_CLASSES {
            assert_eq!(top_class(name), Some(*class));
            assert_eq!(top_class(&name["minecraft:".len()..]), Some(*class));
        }
        assert_eq!(top_class("minecraft:beach"), Some(TopClass::Sand));
        assert_eq!(top_class("beach"), Some(TopClass::Sand));
        assert_eq!(top_class("minecraft:stony_peaks"), Some(TopClass::Stone));
        assert_eq!(top_class("wooded_badlands"), Some(TopClass::Terracotta));
        assert_eq!(top_class("dappled_forest"), Some(TopClass::Grass));
        assert_eq!(top_class("mangrove_swamp"), Some(TopClass::Mud));
        assert_eq!(top_class("mushroom_fields"), Some(TopClass::Mycelium));
        assert_eq!(top_class("old_growth_pine_taiga"), Some(TopClass::Podzol));
        assert_eq!(top_class("old_growth_spruce_taiga"), Some(TopClass::Podzol));
        assert_eq!(top_class("windswept_gravelly_hills"), Some(TopClass::Stone));
        assert_eq!(top_class("windswept_hills"), Some(TopClass::Grass));
        assert_eq!(top_class("windswept_savanna"), Some(TopClass::Grass));
        for n in [
            "ocean",
            "river",
            "swamp",
            "frozen_peaks",
            "ice_spikes",
            "",
            "minecraft:",
        ] {
            assert_eq!(top_class(n), None, "{n}");
            assert_eq!(top_class(&format!("minecraft:{n}")), None, "minecraft:{n}");
        }
    }

    #[test]
    fn quart_distance_values() {
        // x = -1 is lx 3 in quart -1: the east quart is 1 block away, the west quart 4.
        assert_eq!(quart_distance(-1, 0, 1, 0), 1);
        assert_eq!(quart_distance(-1, 0, -1, 0), 4);
        assert_eq!(quart_distance(-4, 0, -1, 0), 1);
        assert_eq!(quart_distance(-5, -1, -1, 1), 4);
        assert_eq!(quart_distance(0, 0, 0, 0), 0);
        assert_eq!(quart_distance(2, 3, 1, 1), 2);
        assert_eq!(quart_distance(2, 3, -1, -1), 4);
        assert_eq!(quart_distance(-3, -2, 1, -1), 3);
    }

    #[test]
    fn in_range_offsets_are_3_5_or_8() {
        for lx in 0..4 {
            for lz in 0..4 {
                for (bx, bz) in [(0, 0), (-4, -4), (400, -8)] {
                    let n = OFFSETS
                        .iter()
                        .filter(|&&(dx, dz)| {
                            quart_distance(bx + lx, bz + lz, dx, dz) <= FEATHER_RADIUS
                        })
                        .count();
                    assert!(matches!(n, 3 | 5 | 8), "lx {lx} lz {lz}: {n}");
                }
            }
        }
        // Corner, edge and middle columns.
        let count = |x, z| {
            OFFSETS
                .iter()
                .filter(|&&(dx, dz)| quart_distance(x, z, dx, dz) <= FEATHER_RADIUS)
                .count()
        };
        assert_eq!(count(0, 0), 3);
        assert_eq!(count(0, 1), 5);
        assert_eq!(count(1, 1), 8);
    }

    #[test]
    fn interior_early_out() {
        let mut calls = 0_u32;
        for x in -8..8 {
            for z in -8..8 {
                let f = feather(x, z, None, |_, _| {
                    calls += 1;
                    Some(TopClass::Sand)
                });
                assert_eq!(f, Feather::Interior);
            }
        }
        assert_eq!(calls, 0);
        // Uniform grid: Interior everywhere, and every call is at most once per offset.
        for x in -32..32 {
            for z in -32..32 {
                let mut n = 0;
                let f = feather(x, z, Some(TopClass::Grass), |_, _| {
                    n += 1;
                    Some(TopClass::Grass)
                });
                assert_eq!(f, Feather::Interior);
                assert!(n <= 8);
            }
        }
    }

    #[test]
    fn take_never_beyond_radius_and_shares() {
        // Case (a): column with d = 1, 2, 3 on the Grass side (x = 0, 1, 2) over a long strip.
        for (x, d, p) in [(0, 1, 0.5), (1, 2, 1.0 / 3.0), (2, 3, 1.0 / 6.0)] {
            let n = 4096;
            let takes = (0..n)
                .filter(|&z| matches!(run(sand_grass, x, z), Feather::Take { .. }))
                .count();
            let share = takes as f64 / f64::from(n);
            eprintln!("take share d={d}: {share:.4}");
            assert!((share - p).abs() < 0.03, "d {d}: {share}");
        }
        // Take never happens out of range, and the Take offset always has d <= R.
        for z in [0, 37, -123] {
            for x in -40..40 {
                if let Feather::Take { dqx, dqz } = run(sand_grass, x, z) {
                    assert!(quart_distance(x, z, dqx, dqz) <= FEATHER_RADIUS);
                }
            }
        }
    }

    fn class_hash(qx: i32, qz: i32) -> Option<TopClass> {
        let n = mix32(
            qx.cast_unsigned().wrapping_mul(0x9e37_79b1)
                ^ qz.cast_unsigned().wrapping_mul(0x85eb_ca6b)
                ^ 0x1234_5678,
        );
        match n % 5 {
            1 => Some(TopClass::Grass),
            2 => Some(TopClass::Sand),
            3 => Some(TopClass::Terracotta),
            4 => Some(TopClass::Stone),
            _ => None,
        }
    }

    fn grid_hash() -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        for z in -256..256 {
            for x in -256..256 {
                let f = feather(x, z, class_hash(x >> 2, z >> 2), |dx, dz| {
                    class_hash((x >> 2) + dx, (z >> 2) + dz)
                });
                let bytes = match f {
                    Feather::Interior => [0, 0, 0],
                    Feather::Keep => [1, 0, 0],
                    Feather::Take { dqx, dqz } => [2, (dqx + 1) as u8, (dqz + 1) as u8],
                };
                fnv(&mut h, &bytes);
            }
        }
        h
    }

    const GRID_HASH: u64 = 0xba62_04ce_48e5_7210;

    #[test]
    fn determinism_across_runs_and_threads() {
        let a = grid_hash();
        eprintln!("grid_hash = {a:#018x}");
        assert_eq!(a, grid_hash());
        let workers: Vec<_> = (0..4).map(|_| std::thread::spawn(grid_hash)).collect();
        for w in workers {
            assert_eq!(w.join().unwrap(), a);
        }
        assert_eq!(a, GRID_HASH);
    }

    #[test]
    fn feather_take_matches_feather() {
        let classes = [
            None,
            Some(TopClass::Grass),
            Some(TopClass::Sand),
            Some(TopClass::Terracotta),
            Some(TopClass::Stone),
        ];
        let mut state = 0x1234_5678_9abc_def0_u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for map in 0..400_u32 {
            // Map kinds: uniform, two-class sparse, fully random, random with many Nones.
            let kind = map % 4;
            let salt = next();
            let uniform = classes[(next() % 5) as usize];
            let cls = move |qx: i32, qz: i32| -> Option<TopClass> {
                let h = mix32(
                    (qx as u32).wrapping_mul(0x9e37_79b1)
                        ^ (qz as u32).wrapping_mul(0x85eb_ca6b)
                        ^ (salt as u32)
                        ^ ((salt >> 32) as u32).rotate_left(7),
                );
                match kind {
                    0 => uniform,
                    1 => classes[1 + (h % 2) as usize],
                    2 => classes[(h % 5) as usize],
                    _ => {
                        if h.is_multiple_of(3) {
                            classes[1 + ((h >> 8) % 4) as usize]
                        } else {
                            None
                        }
                    }
                }
            };
            for z in -70..70 {
                for x in -70..70 {
                    let (xx, zz) = (x + (map as i32 - 200) * 37, z - (map as i32) * 11);
                    let here = cls(xx >> 2, zz >> 2);
                    let (mut n_f, mut n_t) = (0, 0);
                    let f = feather(xx, zz, here, |a, b| {
                        n_f += 1;
                        cls((xx >> 2) + a, (zz >> 2) + b)
                    });
                    let t = feather_take(xx, zz, here, |a, b| {
                        n_t += 1;
                        cls((xx >> 2) + a, (zz >> 2) + b)
                    });
                    let expect = match f {
                        Feather::Take { dqx, dqz } => Some((dqx, dqz)),
                        _ => None,
                    };
                    assert_eq!(t, expect, "map {map} at ({xx}, {zz})");
                    assert!(
                        n_t <= n_f,
                        "map {map} at ({xx}, {zz}): {n_t} > {n_f} lookups"
                    );
                }
            }
        }
    }
}
