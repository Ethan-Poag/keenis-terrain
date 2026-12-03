// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ethan Poag.
//! Golden values and properties of the parity modules. The constants were generated once from
//! the implementation and pinned; any change to them is a change of the shared rules (bump
//! `PARITY_VERSION`, re-pin `EXPECTED_PARITY_HASH`), never a silent regeneration.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::too_many_lines,
    clippy::type_complexity,
    clippy::unreadable_literal
)]

use crate::blocks::{Biome, Block};
use crate::hash::{det_cos, det_sin, fbm2};
use crate::seaweed::{Seaweed, seaweed};
use crate::surface_rules::{Relief, SurfaceRules, TopInput};
use crate::trees::{TreeGround, TreeKind, biome_mix, tree_at, trunk};

fn rules() -> SurfaceRules {
    SurfaceRules::new(crate::seeds::terrain_seed(42069))
}

/// `(x, z, base_octave, octaves, bits)`; salt is `0x1000 + index`.
#[rustfmt::skip]
const FBM2: &[(i32, i32, i32, u32, u32)] = &[
    (0, 0, -6, 3, 0x3dc9367d),
    (1, 1, -2, 1, 0xbf2c134f),
    (100, 200, -9, 4, 0x3eae1025),
    (-512, 1024, -6, 3, 0xbdba9e4c),
    (3000, -3000, -2, 1, 0x3ee93334),
    (-7000, 5000, -9, 4, 0x3e435542),
    (15000, 15000, -6, 3, 0xbe2ea908),
    (-15000, -15000, -2, 1, 0xbebaf1ab),
    (12345, -54321, -9, 4, 0xbe90c41e),
    (64, 64, -6, 3, 0xbf4f567a),
    (-1, -1, -2, 1, 0xbf4f8d0f),
    (999999, 31, -9, 4, 0x3dbfda0c),
];

#[test]
fn golden_fbm2() {
    let seed = rules().seed();
    for (i, &(x, z, b, o, bits)) in FBM2.iter().enumerate() {
        assert_eq!(
            fbm2(seed, 0x1000 + i as u64, x, z, b, o, 1.0).to_bits(),
            bits,
            "{i}"
        );
    }
}

/// `(x, sin bits, cos bits)`.
#[rustfmt::skip]
#[allow(clippy::approx_constant)]
const SINCOS: &[(f32, u32, u32)] = &[
    (0.0, 0x00000000, 0x3f80001e),
    (0.5, 0x3ef57744, 0x3f60a941),
    (1.0, 0x3f576aa5, 0x3f0a513f),
    (-2.5, 0xbf193579, 0xbf4d17bf),
    (3.14159, 0x36300000, 0xbf80001e),
    (10.0, 0xbf0b44f4, 0xbf56cd6a),
    (-77.7, 0xbf3e990b, 0xbf2ae7ce),
    (100.0, 0xbf01a156, 0x3f5cc0bc),
];

#[test]
fn golden_det_sin_cos() {
    for &(x, s, c) in SINCOS {
        assert_eq!(det_sin(x).to_bits(), s, "sin {x}");
        assert_eq!(det_cos(x).to_bits(), c, "cos {x}");
    }
}

#[rustfmt::skip]
const RUN: &[(i32, i32, i32)] = &[
    (0, 0, 3),
    (1, 1, 3),
    (100, 200, 2),
    (-512, 1024, 4),
    (3000, -3000, 2),
    (-7000, 5000, 2),
    (15000, 15000, 3),
    (-15000, -15000, 2),
];

#[test]
fn golden_run_depth() {
    let r = rules();
    for &(x, z, d) in RUN {
        assert_eq!(r.run_depth(x, z), d, "({x},{z})");
    }
}

#[rustfmt::skip]
const BAND: &[(i32, i32, i32, Block)] = &[
    (-200, 50, 3, Block::Terracotta),
    (-163, 73, -88, Block::YellowTerracotta),
    (-126, 96, -179, Block::Terracotta),
    (-89, 119, -270, Block::RedTerracotta),
    (-52, 142, -361, Block::Terracotta),
    (-15, 165, -452, Block::Terracotta),
    (22, 188, -543, Block::Terracotta),
    (59, 211, -634, Block::Terracotta),
    (96, 234, -725, Block::Terracotta),
    (133, 257, -816, Block::Terracotta),
    (281, 349, -1180, Block::RedTerracotta),
    (392, 418, -1453, Block::OrangeTerracotta),
    (651, 579, -2090, Block::OrangeTerracotta),
    (762, 648, -2363, Block::YellowTerracotta),
    (873, 717, -2636, Block::OrangeTerracotta),
    (947, 763, -2818, Block::OrangeTerracotta),
];

#[test]
fn golden_band() {
    let r = rules();
    for &(x, y, z, b) in BAND {
        assert_eq!(r.band(x, y, z), b, "({x},{y},{z})");
    }
    assert_eq!(
        r.bands()
            .iter()
            .filter(|b| **b != Block::Terracotta)
            .count(),
        63
    );
}

/// `(x, y, z, field_height, block)`.
#[rustfmt::skip]
const STRATA: &[(i32, i32, i32, f32, Block)] = &[
    (-1500, 200, 700, 400.0, Block::Tuff),
    (-1289, 297, 527, 490.0, Block::Stone),
    (-1078, 394, 354, 580.0, Block::Stone),
    (-867, 491, 181, 670.0, Block::Stone),
    (-656, 588, 8, 760.0, Block::Andesite),
    (-445, 685, -165, 850.0, Block::Stone),
    (-234, 782, -338, 940.0, Block::Stone),
    (-23, 879, -511, 1030.0, Block::Tuff),
    (188, 976, -684, 1120.0, Block::Stone),
    (399, 1073, -857, 1210.0, Block::Stone),
    (610, 1170, -1030, 1300.0, Block::Stone),
    (821, 1267, -1203, 1390.0, Block::Stone),
    (1032, 1364, -1376, 1480.0, Block::Stone),
    (1243, 1461, -1549, 1570.0, Block::Stone),
    (1454, 1558, -1722, 1660.0, Block::Deepslate),
    (1665, 1655, -1895, 1750.0, Block::Granite),
];

#[test]
fn golden_strata() {
    let r = rules();
    for &(x, y, z, fh, b) in STRATA {
        assert_eq!(r.strata(x, y, z, fh), b, "({x},{y},{z})");
    }
}

/// `(x, z, floor, water_depth, biome, weed)`.
#[rustfmt::skip]
const WEED: &[(i32, i32, Block, i32, Biome, Option<Seaweed>)] = &[
    (-100, 17, Block::Sand, 1, Biome::WarmOcean, Some(Seaweed::Seagrass)),
    (-71, -24, Block::Gravel, 2, Biome::LukewarmOcean, None),
    (-42, -65, Block::Dirt, 3, Biome::Ocean, Some(Seaweed::Seagrass)),
    (-13, -106, Block::Clay, 4, Biome::ColdOcean, None),
    (16, -147, Block::Sand, 6, Biome::FrozenOcean, None),
    (45, -188, Block::Gravel, 9, Biome::River, None),
    (132, -311, Block::Sand, 3, Biome::WarmOcean, Some(Seaweed::Seagrass)),
    (219, -434, Block::Clay, 9, Biome::ColdOcean, Some(Seaweed::Seagrass)),
    (1089, -1664, Block::Gravel, 9, Biome::LukewarmOcean, Some(Seaweed::TallSeagrass)),
    (1611, -2402, Block::Clay, 9, Biome::ColdOcean, Some(Seaweed::Kelp { height: 8 })),
    (1698, -2525, Block::Dirt, 3, Biome::Swamp, Some(Seaweed::TallSeagrass)),
    (2133, -3140, Block::Gravel, 9, Biome::River, Some(Seaweed::TallSeagrass)),
    (2655, -3878, Block::Clay, 9, Biome::DeepOcean, Some(Seaweed::Kelp { height: 2 })),
    (3583, -5190, Block::Clay, 2, Biome::DeepOcean, Some(Seaweed::TallSeagrass)),
    (3670, -5313, Block::Dirt, 6, Biome::Ocean, Some(Seaweed::Kelp { height: 5 })),
    (7121, -10192, Block::Gravel, 4, Biome::LukewarmOcean, Some(Seaweed::Kelp { height: 1 })),
];

#[test]
fn golden_seaweed() {
    let r = rules();
    for &(x, z, floor, d, biome, want) in WEED {
        assert_eq!(seaweed(&r, x, z, floor, d, biome), want, "({x},{z})");
    }
}

/// `(x, z, y, biome, relief, water_depth, field_height, ceiling, block)`.
#[rustfmt::skip]
const TOP: &[(i32, i32, i32, Biome, Relief, Option<i32>, f32, bool, Block)] = &[
    (-663, 64, 300, Biome::Badlands, Relief { d2: 1, d4: 1, steep: false }, None, 500.0, false, Block::GrassBlock),
    (-700, 11, 150, Biome::Badlands, Relief { d2: 1, d4: 1, steep: false }, None, 500.0, false, Block::RedTerracotta),
    (-441, 382, 150, Biome::Badlands, Relief { d2: 1, d4: 1, steep: false }, None, 500.0, false, Block::Terracotta),
    (-700, 11, 70, Biome::Badlands, Relief { d2: 1, d4: 1, steep: false }, None, 500.0, false, Block::RedSand),
    (-700, 11, 70, Biome::Badlands, Relief { d2: 1, d4: 1, steep: false }, None, 500.0, true, Block::RedSandstone),
    (188, 1283, 100, Biome::Badlands, Relief { d2: 1, d4: 1, steep: false }, None, 500.0, true, Block::RedTerracotta),
    (-700, 11, 100, Biome::Badlands, Relief { d2: 4, d4: 4, steep: true }, None, 500.0, false, Block::Terracotta),
    (-441, 382, 100, Biome::Badlands, Relief { d2: 4, d4: 4, steep: true }, None, 500.0, false, Block::Terracotta),
    (188, 1283, 100, Biome::Badlands, Relief { d2: 4, d4: 4, steep: true }, None, 500.0, false, Block::RedTerracotta),
    (-700, 11, 58, Biome::Badlands, Relief { d2: 1, d4: 1, steep: false }, Some(3), 500.0, false, Block::OrangeTerracotta),
    (11843, 17978, 58, Biome::Badlands, Relief { d2: 1, d4: 1, steep: false }, Some(3), 500.0, false, Block::WhiteTerracotta),
    (-700, 11, 40, Biome::Badlands, Relief { d2: 1, d4: 1, steep: false }, Some(20), 500.0, false, Block::OrangeTerracotta),
    (11843, 17978, 40, Biome::Badlands, Relief { d2: 1, d4: 1, steep: false }, Some(20), 500.0, false, Block::Gravel),
    (11843, 17978, 40, Biome::Badlands, Relief { d2: 1, d4: 1, steep: false }, Some(20), 500.0, true, Block::Stone),
    (-626, 117, 130, Biome::Badlands, Relief { d2: 1, d4: 1, steep: false }, None, 500.0, false, Block::OrangeTerracotta),
    (-700, 11, 100, Biome::Beach, Relief { d2: 1, d4: 1, steep: false }, None, 500.0, false, Block::Sand),
    (-700, 11, 100, Biome::Beach, Relief { d2: 1, d4: 1, steep: false }, None, 500.0, true, Block::Sandstone),
    (-700, 11, 100, Biome::Beach, Relief { d2: 4, d4: 4, steep: true }, None, 500.0, false, Block::Sand),
    (-700, 11, 58, Biome::Beach, Relief { d2: 1, d4: 1, steep: false }, Some(3), 500.0, false, Block::Sand),
    (-700, 11, 58, Biome::Beach, Relief { d2: 1, d4: 1, steep: false }, Some(3), 500.0, true, Block::Sandstone),
    (-700, 11, 40, Biome::Beach, Relief { d2: 1, d4: 1, steep: false }, Some(20), 500.0, false, Block::Sand),
    (-663, 64, 40, Biome::Beach, Relief { d2: 1, d4: 1, steep: false }, Some(20), 500.0, false, Block::Gravel),
    (-700, 11, 40, Biome::Beach, Relief { d2: 1, d4: 1, steep: false }, Some(20), 500.0, true, Block::Stone),
    (-700, 11, 100, Biome::DappledForest, Relief { d2: 1, d4: 1, steep: false }, None, 500.0, false, Block::GrassBlock),
    (-663, 64, 100, Biome::DappledForest, Relief { d2: 1, d4: 1, steep: false }, None, 500.0, false, Block::CoarseDirt),
    (-700, 11, 100, Biome::DappledForest, Relief { d2: 4, d4: 4, steep: true }, None, 500.0, false, Block::GrassBlock),
    (-663, 64, 100, Biome::DappledForest, Relief { d2: 4, d4: 4, steep: true }, None, 500.0, false, Block::CoarseDirt),
    (-700, 11, 58, Biome::DappledForest, Relief { d2: 1, d4: 1, steep: false }, Some(3), 500.0, false, Block::Dirt),
    (-700, 11, 40, Biome::DappledForest, Relief { d2: 1, d4: 1, steep: false }, Some(20), 500.0, false, Block::Gravel),
    (-700, 11, 40, Biome::DappledForest, Relief { d2: 1, d4: 1, steep: false }, Some(20), 500.0, true, Block::Stone),
    (-700, 11, 100, Biome::DeepFrozenOcean, Relief { d2: 1, d4: 1, steep: false }, None, 500.0, false, Block::GrassBlock),
    (11843, 17978, 100, Biome::DeepFrozenOcean, Relief { d2: 1, d4: 1, steep: false }, None, 500.0, false, Block::Air),
    (-700, 11, 100, Biome::DeepFrozenOcean, Relief { d2: 4, d4: 4, steep: true }, None, 500.0, false, Block::GrassBlock),
    (11843, 17978, 100, Biome::DeepFrozenOcean, Relief { d2: 4, d4: 4, steep: true }, None, 500.0, false, Block::Air),
    (-700, 11, 58, Biome::DeepFrozenOcean, Relief { d2: 1, d4: 1, steep: false }, Some(3), 500.0, false, Block::Sand),
    (-663, 64, 58, Biome::DeepFrozenOcean, Relief { d2: 1, d4: 1, steep: false }, Some(3), 500.0, false, Block::Dirt),
    (-515, 276, 58, Biome::DeepFrozenOcean, Relief { d2: 1, d4: 1, steep: false }, Some(3), 500.0, false, Block::Clay),
    (114, 1177, 58, Biome::DeepFrozenOcean, Relief { d2: 1, d4: 1, steep: false }, Some(3), 500.0, false, Block::Gravel),
    (11843, 17978, 58, Biome::DeepFrozenOcean, Relief { d2: 1, d4: 1, steep: false }, Some(3), 500.0, false, Block::Water),
    (-700, 11, 40, Biome::DeepFrozenOcean, Relief { d2: 1, d4: 1, steep: false }, Some(20), 500.0, false, Block::Sand),
    (-663, 64, 40, Biome::DeepFrozenOcean, Relief { d2: 1, d4: 1, steep: false }, Some(20), 500.0, false, Block::Gravel),
    (-515, 276, 40, Biome::DeepFrozenOcean, Relief { d2: 1, d4: 1, steep: false }, Some(20), 500.0, false, Block::Clay),
    (-700, 11, 40, Biome::DeepFrozenOcean, Relief { d2: 1, d4: 1, steep: false }, Some(20), 500.0, true, Block::Stone),
    (-700, 11, 100, Biome::DeepLukewarmOcean, Relief { d2: 1, d4: 1, steep: false }, None, 500.0, false, Block::GrassBlock),
    (-700, 11, 100, Biome::DeepLukewarmOcean, Relief { d2: 4, d4: 4, steep: true }, None, 500.0, false, Block::GrassBlock),
    (-700, 11, 58, Biome::DeepLukewarmOcean, Relief { d2: 1, d4: 1, steep: false }, Some(3), 500.0, false, Block::Sand),
    (-663, 64, 58, Biome::DeepLukewarmOcean, Relief { d2: 1, d4: 1, steep: false }, Some(3), 500.0, false, Block::Dirt),
    (-515, 276, 58, Biome::DeepLukewarmOcean, Relief { d2: 1, d4: 1, steep: false }, Some(3), 500.0, false, Block::Clay),
    (114, 1177, 58, Biome::DeepLukewarmOcean, Relief { d2: 1, d4: 1, steep: false }, Some(3), 500.0, false, Block::Gravel),
    (-700, 11, 40, Biome::DeepLukewarmOcean, Relief { d2: 1, d4: 1, steep: false }, Some(20), 500.0, false, Block::Sand),
    (-515, 276, 40, Biome::DeepLukewarmOcean, Relief { d2: 1, d4: 1, steep: false }, Some(20), 500.0, false, Block::Clay),
    (114, 1177, 40, Biome::DeepLukewarmOcean, Relief { d2: 1, d4: 1, steep: false }, Some(20), 500.0, false, Block::Gravel),
    (-700, 11, 40, Biome::DeepLukewarmOcean, Relief { d2: 1, d4: 1, steep: false }, Some(20), 500.0, true, Block::Sandstone),
    (-700, 11, 100, Biome::Desert, Relief { d2: 1, d4: 1, steep: false }, None, 500.0, false, Block::Sand),
    (-700, 11, 100, Biome::Desert, Relief { d2: 1, d4: 1, steep: false }, None, 500.0, true, Block::Sandstone),
    (-700, 11, 100, Biome::Desert, Relief { d2: 4, d4: 4, steep: true }, None, 500.0, false, Block::Sand),
    (-700, 11, 58, Biome::Desert, Relief { d2: 1, d4: 1, steep: false }, Some(3), 500.0, false, Block::Sand),
    (-700, 11, 58, Biome::Desert, Relief { d2: 1, d4: 1, steep: false }, Some(3), 500.0, true, Block::Sandstone),
    (-700, 11, 40, Biome::Desert, Relief { d2: 1, d4: 1, steep: false }, Some(20), 500.0, false, Block::Gravel),
    (-700, 11, 40, Biome::Desert, Relief { d2: 1, d4: 1, steep: false }, Some(20), 500.0, true, Block::Stone),
    (-700, 11, 100, Biome::DripstoneCaves, Relief { d2: 1, d4: 1, steep: false }, None, 500.0, false, Block::Stone),
    (-700, 11, 100, Biome::DripstoneCaves, Relief { d2: 4, d4: 4, steep: true }, None, 500.0, false, Block::Stone),
    (-700, 11, 58, Biome::DripstoneCaves, Relief { d2: 1, d4: 1, steep: false }, Some(3), 500.0, false, Block::Stone),
    (-700, 11, 40, Biome::DripstoneCaves, Relief { d2: 1, d4: 1, steep: false }, Some(20), 500.0, false, Block::Gravel),
    (-700, 11, 40, Biome::DripstoneCaves, Relief { d2: 1, d4: 1, steep: false }, Some(20), 500.0, true, Block::Stone),
    (-700, 11, 300, Biome::ErodedBadlands, Relief { d2: 1, d4: 1, steep: false }, None, 500.0, false, Block::MossBlock),
    (-663, 64, 300, Biome::ErodedBadlands, Relief { d2: 1, d4: 1, steep: false }, None, 500.0, false, Block::GrassBlock),
    (-700, 11, 150, Biome::ErodedBadlands, Relief { d2: 1, d4: 1, steep: false }, None, 500.0, false, Block::RedTerracotta),
    (-441, 382, 150, Biome::ErodedBadlands, Relief { d2: 1, d4: 1, steep: false }, None, 500.0, false, Block::Terracotta),
    (-700, 11, 70, Biome::ErodedBadlands, Relief { d2: 1, d4: 1, steep: false }, None, 500.0, false, Block::RedSand),
    (188, 1283, 100, Biome::ErodedBadlands, Relief { d2: 1, d4: 1, steep: false }, None, 500.0, true, Block::RedTerracotta),
    (-700, 11, 100, Biome::ErodedBadlands, Relief { d2: 4, d4: 4, steep: true }, None, 500.0, false, Block::Terracotta),
    (-441, 382, 100, Biome::ErodedBadlands, Relief { d2: 4, d4: 4, steep: true }, None, 500.0, false, Block::Terracotta),
    (188, 1283, 100, Biome::ErodedBadlands, Relief { d2: 4, d4: 4, steep: true }, None, 500.0, false, Block::RedTerracotta),
    (-700, 11, 58, Biome::ErodedBadlands, Relief { d2: 1, d4: 1, steep: false }, Some(3), 500.0, false, Block::OrangeTerracotta),
    (11843, 17978, 58, Biome::ErodedBadlands, Relief { d2: 1, d4: 1, steep: false }, Some(3), 500.0, false, Block::WhiteTerracotta),
    (-700, 11, 40, Biome::ErodedBadlands, Relief { d2: 1, d4: 1, steep: false }, Some(20), 500.0, false, Block::OrangeTerracotta),
    (11843, 17978, 40, Biome::ErodedBadlands, Relief { d2: 1, d4: 1, steep: false }, Some(20), 500.0, false, Block::Gravel),
    (11843, 17978, 40, Biome::ErodedBadlands, Relief { d2: 1, d4: 1, steep: false }, Some(20), 500.0, true, Block::Stone),
    (-626, 117, 130, Biome::ErodedBadlands, Relief { d2: 1, d4: 1, steep: false }, None, 500.0, false, Block::OrangeTerracotta),
    (-700, 11, 100, Biome::Forest, Relief { d2: 1, d4: 1, steep: false }, None, 500.0, false, Block::GrassBlock),
    (-700, 11, 100, Biome::Forest, Relief { d2: 4, d4: 4, steep: true }, None, 500.0, false, Block::GrassBlock),
    (-700, 11, 58, Biome::Forest, Relief { d2: 1, d4: 1, steep: false }, Some(3), 500.0, false, Block::Dirt),
    (-700, 11, 40, Biome::Forest, Relief { d2: 1, d4: 1, steep: false }, Some(20), 500.0, false, Block::Gravel),
    (-700, 11, 40, Biome::Forest, Relief { d2: 1, d4: 1, steep: false }, Some(20), 500.0, true, Block::Stone),
    (-700, 11, 100, Biome::FrozenOcean, Relief { d2: 1, d4: 1, steep: false }, None, 500.0, false, Block::GrassBlock),
    (11843, 17978, 100, Biome::FrozenOcean, Relief { d2: 1, d4: 1, steep: false }, None, 500.0, false, Block::Air),
    (-700, 11, 100, Biome::FrozenOcean, Relief { d2: 4, d4: 4, steep: true }, None, 500.0, false, Block::GrassBlock),
    (11843, 17978, 100, Biome::FrozenOcean, Relief { d2: 4, d4: 4, steep: true }, None, 500.0, false, Block::Air),
    (-700, 11, 58, Biome::FrozenOcean, Relief { d2: 1, d4: 1, steep: false }, Some(3), 500.0, false, Block::Sand),
    (-663, 64, 58, Biome::FrozenOcean, Relief { d2: 1, d4: 1, steep: false }, Some(3), 500.0, false, Block::Dirt),
    (-515, 276, 58, Biome::FrozenOcean, Relief { d2: 1, d4: 1, steep: false }, Some(3), 500.0, false, Block::Clay),
    (114, 1177, 58, Biome::FrozenOcean, Relief { d2: 1, d4: 1, steep: false }, Some(3), 500.0, false, Block::Gravel),
    (11843, 17978, 58, Biome::FrozenOcean, Relief { d2: 1, d4: 1, steep: false }, Some(3), 500.0, false, Block::Water),
    (-700, 11, 40, Biome::FrozenOcean, Relief { d2: 1, d4: 1, steep: false }, Some(20), 500.0, false, Block::Sand),
    (-663, 64, 40, Biome::FrozenOcean, Relief { d2: 1, d4: 1, steep: false }, Some(20), 500.0, false, Block::Gravel),
    (-515, 276, 40, Biome::FrozenOcean, Relief { d2: 1, d4: 1, steep: false }, Some(20), 500.0, false, Block::Clay),
    (-700, 11, 40, Biome::FrozenOcean, Relief { d2: 1, d4: 1, steep: false }, Some(20), 500.0, true, Block::Stone),
    (-700, 11, 100, Biome::FrozenPeaks, Relief { d2: 1, d4: 1, steep: false }, None, 500.0, false, Block::SnowBlock),
    (-663, 64, 100, Biome::FrozenPeaks, Relief { d2: 1, d4: 1, steep: false }, None, 500.0, false, Block::PackedIce),
    (-256, 647, 100, Biome::FrozenPeaks, Relief { d2: 1, d4: 1, steep: false }, None, 500.0, false, Block::Ice),
    (-700, 11, 100, Biome::FrozenPeaks, Relief { d2: 4, d4: 4, steep: true }, None, 500.0, false, Block::PackedIce),
    (-700, 11, 58, Biome::FrozenPeaks, Relief { d2: 1, d4: 1, steep: false }, Some(3), 500.0, false, Block::Dirt),
    (-663, 64, 58, Biome::FrozenPeaks, Relief { d2: 1, d4: 1, steep: false }, Some(3), 500.0, false, Block::PackedIce),
    (928, 2343, 58, Biome::FrozenPeaks, Relief { d2: 1, d4: 1, steep: false }, Some(3), 500.0, false, Block::Ice),
    (-700, 11, 40, Biome::FrozenPeaks, Relief { d2: 1, d4: 1, steep: false }, Some(20), 500.0, false, Block::Stone),
    (-700, 11, 100, Biome::Grove, Relief { d2: 1, d4: 1, steep: false }, None, 500.0, false, Block::SnowBlock),
    (-663, 64, 100, Biome::Grove, Relief { d2: 1, d4: 1, steep: false }, None, 500.0, false, Block::PowderSnow),
    (-700, 11, 100, Biome::Grove, Relief { d2: 4, d4: 4, steep: true }, None, 500.0, false, Block::SnowBlock),
    (-663, 64, 100, Biome::Grove, Relief { d2: 4, d4: 4, steep: true }, None, 500.0, false, Block::PowderSnow),
    (-700, 11, 58, Biome::Grove, Relief { d2: 1, d4: 1, steep: false }, Some(3), 500.0, false, Block::Dirt),
    (-700, 11, 40, Biome::Grove, Relief { d2: 1, d4: 1, steep: false }, Some(20), 500.0, false, Block::Gravel),
    (-700, 11, 40, Biome::Grove, Relief { d2: 1, d4: 1, steep: false }, Some(20), 500.0, true, Block::Stone),
    (-700, 11, 100, Biome::IceSpikes, Relief { d2: 1, d4: 1, steep: false }, None, 500.0, false, Block::SnowBlock),
    (-700, 11, 100, Biome::IceSpikes, Relief { d2: 4, d4: 4, steep: true }, None, 500.0, false, Block::SnowBlock),
    (-700, 11, 58, Biome::IceSpikes, Relief { d2: 1, d4: 1, steep: false }, Some(3), 500.0, false, Block::Dirt),
    (-700, 11, 40, Biome::IceSpikes, Relief { d2: 1, d4: 1, steep: false }, Some(20), 500.0, false, Block::Gravel),
    (-700, 11, 40, Biome::IceSpikes, Relief { d2: 1, d4: 1, steep: false }, Some(20), 500.0, true, Block::Stone),
    (-700, 11, 100, Biome::JaggedPeaks, Relief { d2: 1, d4: 1, steep: false }, None, 500.0, false, Block::SnowBlock),
    (-700, 11, 100, Biome::JaggedPeaks, Relief { d2: 4, d4: 4, steep: true }, None, 500.0, false, Block::Stone),
    (-700, 11, 58, Biome::JaggedPeaks, Relief { d2: 1, d4: 1, steep: false }, Some(3), 500.0, false, Block::Stone),
    (-700, 11, 40, Biome::JaggedPeaks, Relief { d2: 1, d4: 1, steep: false }, Some(20), 500.0, false, Block::Stone),
    (-700, 11, 100, Biome::LukewarmOcean, Relief { d2: 1, d4: 1, steep: false }, None, 500.0, false, Block::GrassBlock),
    (-700, 11, 100, Biome::LukewarmOcean, Relief { d2: 4, d4: 4, steep: true }, None, 500.0, false, Block::GrassBlock),
    (-700, 11, 58, Biome::LukewarmOcean, Relief { d2: 1, d4: 1, steep: false }, Some(3), 500.0, false, Block::Sand),
    (-663, 64, 58, Biome::LukewarmOcean, Relief { d2: 1, d4: 1, steep: false }, Some(3), 500.0, false, Block::Dirt),
    (-515, 276, 58, Biome::LukewarmOcean, Relief { d2: 1, d4: 1, steep: false }, Some(3), 500.0, false, Block::Clay),
    (114, 1177, 58, Biome::LukewarmOcean, Relief { d2: 1, d4: 1, steep: false }, Some(3), 500.0, false, Block::Gravel),
    (-700, 11, 40, Biome::LukewarmOcean, Relief { d2: 1, d4: 1, steep: false }, Some(20), 500.0, false, Block::Sand),
    (-515, 276, 40, Biome::LukewarmOcean, Relief { d2: 1, d4: 1, steep: false }, Some(20), 500.0, false, Block::Clay),
    (114, 1177, 40, Biome::LukewarmOcean, Relief { d2: 1, d4: 1, steep: false }, Some(20), 500.0, false, Block::Gravel),
    (-700, 11, 40, Biome::LukewarmOcean, Relief { d2: 1, d4: 1, steep: false }, Some(20), 500.0, true, Block::Sandstone),
    (-700, 11, 61, Biome::MangroveSwamp, Relief { d2: 1, d4: 1, steep: false }, None, 500.0, false, Block::Water),
    (-663, 64, 61, Biome::MangroveSwamp, Relief { d2: 1, d4: 1, steep: false }, None, 500.0, false, Block::Mud),
    (-700, 11, 61, Biome::MangroveSwamp, Relief { d2: 4, d4: 4, steep: true }, None, 500.0, false, Block::Water),
    (-663, 64, 61, Biome::MangroveSwamp, Relief { d2: 4, d4: 4, steep: true }, None, 500.0, false, Block::Mud),
    (-700, 11, 61, Biome::MangroveSwamp, Relief { d2: 1, d4: 1, steep: false }, Some(3), 500.0, false, Block::Water),
    (-663, 64, 61, Biome::MangroveSwamp, Relief { d2: 1, d4: 1, steep: false }, Some(3), 500.0, false, Block::Mud),
    (-515, 276, 61, Biome::MangroveSwamp, Relief { d2: 1, d4: 1, steep: false }, Some(3), 500.0, false, Block::Clay),
    (-700, 11, 61, Biome::MangroveSwamp, Relief { d2: 1, d4: 1, steep: false }, Some(20), 500.0, false, Block::Water),
    (-663, 64, 61, Biome::MangroveSwamp, Relief { d2: 1, d4: 1, steep: false }, Some(20), 500.0, false, Block::Gravel),
    (-515, 276, 61, Biome::MangroveSwamp, Relief { d2: 1, d4: 1, steep: false }, Some(20), 500.0, false, Block::Clay),
    (-663, 64, 61, Biome::MangroveSwamp, Relief { d2: 1, d4: 1, steep: false }, Some(20), 500.0, true, Block::Stone),
    (-700, 11, 100, Biome::MushroomFields, Relief { d2: 1, d4: 1, steep: false }, None, 500.0, false, Block::Mycelium),
    (-700, 11, 100, Biome::MushroomFields, Relief { d2: 4, d4: 4, steep: true }, None, 500.0, false, Block::Mycelium),
    (-700, 11, 58, Biome::MushroomFields, Relief { d2: 1, d4: 1, steep: false }, Some(3), 500.0, false, Block::Dirt),
    (-700, 11, 40, Biome::MushroomFields, Relief { d2: 1, d4: 1, steep: false }, Some(20), 500.0, false, Block::Gravel),
    (-700, 11, 40, Biome::MushroomFields, Relief { d2: 1, d4: 1, steep: false }, Some(20), 500.0, true, Block::Stone),
    (-700, 11, 100, Biome::Ocean, Relief { d2: 1, d4: 1, steep: false }, None, 500.0, false, Block::GrassBlock),
    (-700, 11, 100, Biome::Ocean, Relief { d2: 4, d4: 4, steep: true }, None, 500.0, false, Block::GrassBlock),
    (-700, 11, 58, Biome::Ocean, Relief { d2: 1, d4: 1, steep: false }, Some(3), 500.0, false, Block::Sand),
    (-663, 64, 58, Biome::Ocean, Relief { d2: 1, d4: 1, steep: false }, Some(3), 500.0, false, Block::Dirt),
    (-515, 276, 58, Biome::Ocean, Relief { d2: 1, d4: 1, steep: false }, Some(3), 500.0, false, Block::Clay),
    (114, 1177, 58, Biome::Ocean, Relief { d2: 1, d4: 1, steep: false }, Some(3), 500.0, false, Block::Gravel),
    (-700, 11, 40, Biome::Ocean, Relief { d2: 1, d4: 1, steep: false }, Some(20), 500.0, false, Block::Sand),
    (-663, 64, 40, Biome::Ocean, Relief { d2: 1, d4: 1, steep: false }, Some(20), 500.0, false, Block::Gravel),
    (-515, 276, 40, Biome::Ocean, Relief { d2: 1, d4: 1, steep: false }, Some(20), 500.0, false, Block::Clay),
    (-700, 11, 40, Biome::Ocean, Relief { d2: 1, d4: 1, steep: false }, Some(20), 500.0, true, Block::Stone),
    (-700, 11, 100, Biome::OldGrowthPineTaiga, Relief { d2: 1, d4: 1, steep: false }, None, 500.0, false, Block::GrassBlock),
    (-663, 64, 100, Biome::OldGrowthPineTaiga, Relief { d2: 1, d4: 1, steep: false }, None, 500.0, false, Block::CoarseDirt),
    (-367, 488, 100, Biome::OldGrowthPineTaiga, Relief { d2: 1, d4: 1, steep: false }, None, 500.0, false, Block::Podzol),
    (-700, 11, 100, Biome::OldGrowthPineTaiga, Relief { d2: 4, d4: 4, steep: true }, None, 500.0, false, Block::GrassBlock),
    (-663, 64, 100, Biome::OldGrowthPineTaiga, Relief { d2: 4, d4: 4, steep: true }, None, 500.0, false, Block::CoarseDirt),
    (-367, 488, 100, Biome::OldGrowthPineTaiga, Relief { d2: 4, d4: 4, steep: true }, None, 500.0, false, Block::Podzol),
    (-700, 11, 58, Biome::OldGrowthPineTaiga, Relief { d2: 1, d4: 1, steep: false }, Some(3), 500.0, false, Block::Dirt),
    (-700, 11, 40, Biome::OldGrowthPineTaiga, Relief { d2: 1, d4: 1, steep: false }, Some(20), 500.0, false, Block::Gravel),
    (-700, 11, 40, Biome::OldGrowthPineTaiga, Relief { d2: 1, d4: 1, steep: false }, Some(20), 500.0, true, Block::Stone),
    (-700, 11, 100, Biome::OldGrowthSpruceTaiga, Relief { d2: 1, d4: 1, steep: false }, None, 500.0, false, Block::GrassBlock),
    (-663, 64, 100, Biome::OldGrowthSpruceTaiga, Relief { d2: 1, d4: 1, steep: false }, None, 500.0, false, Block::CoarseDirt),
    (-367, 488, 100, Biome::OldGrowthSpruceTaiga, Relief { d2: 1, d4: 1, steep: false }, None, 500.0, false, Block::Podzol),
    (-700, 11, 100, Biome::OldGrowthSpruceTaiga, Relief { d2: 4, d4: 4, steep: true }, None, 500.0, false, Block::GrassBlock),
    (-663, 64, 100, Biome::OldGrowthSpruceTaiga, Relief { d2: 4, d4: 4, steep: true }, None, 500.0, false, Block::CoarseDirt),
    (-367, 488, 100, Biome::OldGrowthSpruceTaiga, Relief { d2: 4, d4: 4, steep: true }, None, 500.0, false, Block::Podzol),
    (-700, 11, 58, Biome::OldGrowthSpruceTaiga, Relief { d2: 1, d4: 1, steep: false }, Some(3), 500.0, false, Block::Dirt),
    (-700, 11, 40, Biome::OldGrowthSpruceTaiga, Relief { d2: 1, d4: 1, steep: false }, Some(20), 500.0, false, Block::Gravel),
    (-700, 11, 40, Biome::OldGrowthSpruceTaiga, Relief { d2: 1, d4: 1, steep: false }, Some(20), 500.0, true, Block::Stone),
    (-700, 11, 100, Biome::Plains, Relief { d2: 1, d4: 1, steep: false }, None, 500.0, false, Block::GrassBlock),
    (-700, 11, 100, Biome::Plains, Relief { d2: 4, d4: 4, steep: true }, None, 500.0, false, Block::GrassBlock),
    (-700, 11, 58, Biome::Plains, Relief { d2: 1, d4: 1, steep: false }, Some(3), 500.0, false, Block::Dirt),
    (-700, 11, 40, Biome::Plains, Relief { d2: 1, d4: 1, steep: false }, Some(20), 500.0, false, Block::Gravel),
    (-700, 11, 40, Biome::Plains, Relief { d2: 1, d4: 1, steep: false }, Some(20), 500.0, true, Block::Stone),
    (-700, 11, 100, Biome::River, Relief { d2: 1, d4: 1, steep: false }, None, 500.0, false, Block::GrassBlock),
    (-700, 11, 100, Biome::River, Relief { d2: 4, d4: 4, steep: true }, None, 500.0, false, Block::GrassBlock),
    (-700, 11, 58, Biome::River, Relief { d2: 1, d4: 1, steep: false }, Some(3), 500.0, false, Block::Sand),
    (-663, 64, 58, Biome::River, Relief { d2: 1, d4: 1, steep: false }, Some(3), 500.0, false, Block::Dirt),
    (-515, 276, 58, Biome::River, Relief { d2: 1, d4: 1, steep: false }, Some(3), 500.0, false, Block::Clay),
    (114, 1177, 58, Biome::River, Relief { d2: 1, d4: 1, steep: false }, Some(3), 500.0, false, Block::Gravel),
    (-700, 11, 40, Biome::River, Relief { d2: 1, d4: 1, steep: false }, Some(20), 500.0, false, Block::Sand),
    (-663, 64, 40, Biome::River, Relief { d2: 1, d4: 1, steep: false }, Some(20), 500.0, false, Block::Gravel),
    (-515, 276, 40, Biome::River, Relief { d2: 1, d4: 1, steep: false }, Some(20), 500.0, false, Block::Clay),
    (-700, 11, 40, Biome::River, Relief { d2: 1, d4: 1, steep: false }, Some(20), 500.0, true, Block::Stone),
    (-700, 11, 100, Biome::SnowyBeach, Relief { d2: 1, d4: 1, steep: false }, None, 500.0, false, Block::Sand),
    (-700, 11, 100, Biome::SnowyBeach, Relief { d2: 1, d4: 1, steep: false }, None, 500.0, true, Block::Sandstone),
    (-700, 11, 100, Biome::SnowyBeach, Relief { d2: 4, d4: 4, steep: true }, None, 500.0, false, Block::Sand),
    (-700, 11, 58, Biome::SnowyBeach, Relief { d2: 1, d4: 1, steep: false }, Some(3), 500.0, false, Block::Sand),
    (-700, 11, 58, Biome::SnowyBeach, Relief { d2: 1, d4: 1, steep: false }, Some(3), 500.0, true, Block::Sandstone),
    (-700, 11, 40, Biome::SnowyBeach, Relief { d2: 1, d4: 1, steep: false }, Some(20), 500.0, false, Block::Sand),
    (-663, 64, 40, Biome::SnowyBeach, Relief { d2: 1, d4: 1, steep: false }, Some(20), 500.0, false, Block::Gravel),
    (-700, 11, 40, Biome::SnowyBeach, Relief { d2: 1, d4: 1, steep: false }, Some(20), 500.0, true, Block::Stone),
    (-700, 11, 100, Biome::SnowySlopes, Relief { d2: 1, d4: 1, steep: false }, None, 500.0, false, Block::SnowBlock),
    (-663, 64, 100, Biome::SnowySlopes, Relief { d2: 1, d4: 1, steep: false }, None, 500.0, false, Block::PowderSnow),
    (-700, 11, 100, Biome::SnowySlopes, Relief { d2: 4, d4: 4, steep: true }, None, 500.0, false, Block::Stone),
    (-700, 11, 58, Biome::SnowySlopes, Relief { d2: 1, d4: 1, steep: false }, Some(3), 500.0, false, Block::Dirt),
    (-700, 11, 58, Biome::SnowySlopes, Relief { d2: 4, d4: 4, steep: true }, Some(3), 500.0, false, Block::Stone),
    (-700, 11, 40, Biome::SnowySlopes, Relief { d2: 1, d4: 1, steep: false }, Some(20), 500.0, false, Block::Gravel),
    (-700, 11, 40, Biome::SnowySlopes, Relief { d2: 1, d4: 1, steep: false }, Some(20), 500.0, true, Block::Stone),
    (-700, 11, 100, Biome::StonyPeaks, Relief { d2: 1, d4: 1, steep: false }, None, 500.0, false, Block::Stone),
    (2778, 4993, 100, Biome::StonyPeaks, Relief { d2: 1, d4: 1, steep: false }, None, 500.0, false, Block::Calcite),
    (-700, 11, 100, Biome::StonyPeaks, Relief { d2: 4, d4: 4, steep: true }, None, 500.0, false, Block::Stone),
    (2778, 4993, 100, Biome::StonyPeaks, Relief { d2: 4, d4: 4, steep: true }, None, 500.0, false, Block::Calcite),
    (-700, 11, 58, Biome::StonyPeaks, Relief { d2: 1, d4: 1, steep: false }, Some(3), 500.0, false, Block::Stone),
    (2778, 4993, 58, Biome::StonyPeaks, Relief { d2: 1, d4: 1, steep: false }, Some(3), 500.0, false, Block::Calcite),
    (-700, 11, 40, Biome::StonyPeaks, Relief { d2: 1, d4: 1, steep: false }, Some(20), 500.0, false, Block::Gravel),
    (-700, 11, 40, Biome::StonyPeaks, Relief { d2: 1, d4: 1, steep: false }, Some(20), 500.0, true, Block::Stone),
    (-700, 11, 100, Biome::StonyShore, Relief { d2: 1, d4: 1, steep: false }, None, 500.0, false, Block::Gravel),
    (-663, 64, 100, Biome::StonyShore, Relief { d2: 1, d4: 1, steep: false }, None, 500.0, false, Block::Stone),
    (-700, 11, 100, Biome::StonyShore, Relief { d2: 4, d4: 4, steep: true }, None, 500.0, false, Block::Gravel),
    (-663, 64, 100, Biome::StonyShore, Relief { d2: 4, d4: 4, steep: true }, None, 500.0, false, Block::Stone),
    (-700, 11, 58, Biome::StonyShore, Relief { d2: 1, d4: 1, steep: false }, Some(3), 500.0, false, Block::Gravel),
    (-663, 64, 58, Biome::StonyShore, Relief { d2: 1, d4: 1, steep: false }, Some(3), 500.0, false, Block::Stone),
    (-700, 11, 40, Biome::StonyShore, Relief { d2: 1, d4: 1, steep: false }, Some(20), 500.0, false, Block::Gravel),
    (-700, 11, 40, Biome::StonyShore, Relief { d2: 1, d4: 1, steep: false }, Some(20), 500.0, true, Block::Stone),
    (-700, 11, 100, Biome::SulfurCaves, Relief { d2: 1, d4: 1, steep: false }, None, 500.0, false, Block::Stone),
    (-700, 11, 100, Biome::SulfurCaves, Relief { d2: 4, d4: 4, steep: true }, None, 500.0, false, Block::Stone),
    (-700, 11, 58, Biome::SulfurCaves, Relief { d2: 1, d4: 1, steep: false }, Some(3), 500.0, false, Block::Stone),
    (-700, 11, 40, Biome::SulfurCaves, Relief { d2: 1, d4: 1, steep: false }, Some(20), 500.0, false, Block::Gravel),
    (-700, 11, 40, Biome::SulfurCaves, Relief { d2: 1, d4: 1, steep: false }, Some(20), 500.0, true, Block::Stone),
    (-700, 11, 62, Biome::Swamp, Relief { d2: 1, d4: 1, steep: false }, None, 500.0, false, Block::Water),
    (-663, 64, 62, Biome::Swamp, Relief { d2: 1, d4: 1, steep: false }, None, 500.0, false, Block::GrassBlock),
    (-700, 11, 62, Biome::Swamp, Relief { d2: 4, d4: 4, steep: true }, None, 500.0, false, Block::Water),
    (-663, 64, 62, Biome::Swamp, Relief { d2: 4, d4: 4, steep: true }, None, 500.0, false, Block::GrassBlock),
    (-700, 11, 62, Biome::Swamp, Relief { d2: 1, d4: 1, steep: false }, Some(3), 500.0, false, Block::Water),
    (-663, 64, 62, Biome::Swamp, Relief { d2: 1, d4: 1, steep: false }, Some(3), 500.0, false, Block::Dirt),
    (-515, 276, 62, Biome::Swamp, Relief { d2: 1, d4: 1, steep: false }, Some(3), 500.0, false, Block::Clay),
    (-700, 11, 62, Biome::Swamp, Relief { d2: 1, d4: 1, steep: false }, Some(20), 500.0, false, Block::Water),
    (-663, 64, 62, Biome::Swamp, Relief { d2: 1, d4: 1, steep: false }, Some(20), 500.0, false, Block::Gravel),
    (-515, 276, 62, Biome::Swamp, Relief { d2: 1, d4: 1, steep: false }, Some(20), 500.0, false, Block::Clay),
    (-663, 64, 62, Biome::Swamp, Relief { d2: 1, d4: 1, steep: false }, Some(20), 500.0, true, Block::Stone),
    (-700, 11, 100, Biome::WarmOcean, Relief { d2: 1, d4: 1, steep: false }, None, 500.0, false, Block::Sand),
    (-700, 11, 100, Biome::WarmOcean, Relief { d2: 1, d4: 1, steep: false }, None, 500.0, true, Block::Sandstone),
    (-700, 11, 100, Biome::WarmOcean, Relief { d2: 4, d4: 4, steep: true }, None, 500.0, false, Block::Sand),
    (-700, 11, 58, Biome::WarmOcean, Relief { d2: 1, d4: 1, steep: false }, Some(3), 500.0, false, Block::Sand),
    (-515, 276, 58, Biome::WarmOcean, Relief { d2: 1, d4: 1, steep: false }, Some(3), 500.0, false, Block::Clay),
    (114, 1177, 58, Biome::WarmOcean, Relief { d2: 1, d4: 1, steep: false }, Some(3), 500.0, false, Block::Gravel),
    (-700, 11, 58, Biome::WarmOcean, Relief { d2: 1, d4: 1, steep: false }, Some(3), 500.0, true, Block::Sandstone),
    (-700, 11, 40, Biome::WarmOcean, Relief { d2: 1, d4: 1, steep: false }, Some(20), 500.0, false, Block::Sand),
    (-515, 276, 40, Biome::WarmOcean, Relief { d2: 1, d4: 1, steep: false }, Some(20), 500.0, false, Block::Clay),
    (114, 1177, 40, Biome::WarmOcean, Relief { d2: 1, d4: 1, steep: false }, Some(20), 500.0, false, Block::Gravel),
    (-700, 11, 40, Biome::WarmOcean, Relief { d2: 1, d4: 1, steep: false }, Some(20), 500.0, true, Block::Sandstone),
    (-700, 11, 100, Biome::WindsweptGravellyHills, Relief { d2: 1, d4: 1, steep: false }, None, 500.0, false, Block::Gravel),
    (-404, 435, 100, Biome::WindsweptGravellyHills, Relief { d2: 1, d4: 1, steep: false }, None, 500.0, false, Block::Stone),
    (-367, 488, 100, Biome::WindsweptGravellyHills, Relief { d2: 1, d4: 1, steep: false }, None, 500.0, false, Block::GrassBlock),
    (-700, 11, 100, Biome::WindsweptGravellyHills, Relief { d2: 4, d4: 4, steep: true }, None, 500.0, false, Block::Gravel),
    (-404, 435, 100, Biome::WindsweptGravellyHills, Relief { d2: 4, d4: 4, steep: true }, None, 500.0, false, Block::Stone),
    (-367, 488, 100, Biome::WindsweptGravellyHills, Relief { d2: 4, d4: 4, steep: true }, None, 500.0, false, Block::GrassBlock),
    (-700, 11, 58, Biome::WindsweptGravellyHills, Relief { d2: 1, d4: 1, steep: false }, Some(3), 500.0, false, Block::Gravel),
    (-404, 435, 58, Biome::WindsweptGravellyHills, Relief { d2: 1, d4: 1, steep: false }, Some(3), 500.0, false, Block::Stone),
    (-367, 488, 58, Biome::WindsweptGravellyHills, Relief { d2: 1, d4: 1, steep: false }, Some(3), 500.0, false, Block::Dirt),
    (-700, 11, 40, Biome::WindsweptGravellyHills, Relief { d2: 1, d4: 1, steep: false }, Some(20), 500.0, false, Block::Gravel),
    (-700, 11, 40, Biome::WindsweptGravellyHills, Relief { d2: 1, d4: 1, steep: false }, Some(20), 500.0, true, Block::Stone),
    (-700, 11, 100, Biome::WindsweptHills, Relief { d2: 1, d4: 1, steep: false }, None, 500.0, false, Block::GrassBlock),
    (-663, 64, 100, Biome::WindsweptHills, Relief { d2: 1, d4: 1, steep: false }, None, 500.0, false, Block::Stone),
    (-700, 11, 100, Biome::WindsweptHills, Relief { d2: 4, d4: 4, steep: true }, None, 500.0, false, Block::GrassBlock),
    (-663, 64, 100, Biome::WindsweptHills, Relief { d2: 4, d4: 4, steep: true }, None, 500.0, false, Block::Stone),
    (-700, 11, 58, Biome::WindsweptHills, Relief { d2: 1, d4: 1, steep: false }, Some(3), 500.0, false, Block::Dirt),
    (-663, 64, 58, Biome::WindsweptHills, Relief { d2: 1, d4: 1, steep: false }, Some(3), 500.0, false, Block::Stone),
    (-700, 11, 40, Biome::WindsweptHills, Relief { d2: 1, d4: 1, steep: false }, Some(20), 500.0, false, Block::Gravel),
    (-700, 11, 40, Biome::WindsweptHills, Relief { d2: 1, d4: 1, steep: false }, Some(20), 500.0, true, Block::Stone),
    (-700, 11, 100, Biome::WindsweptSavanna, Relief { d2: 1, d4: 1, steep: false }, None, 500.0, false, Block::GrassBlock),
    (-663, 64, 100, Biome::WindsweptSavanna, Relief { d2: 1, d4: 1, steep: false }, None, 500.0, false, Block::Stone),
    (-293, 594, 100, Biome::WindsweptSavanna, Relief { d2: 1, d4: 1, steep: false }, None, 500.0, false, Block::CoarseDirt),
    (-700, 11, 100, Biome::WindsweptSavanna, Relief { d2: 4, d4: 4, steep: true }, None, 500.0, false, Block::GrassBlock),
    (-663, 64, 100, Biome::WindsweptSavanna, Relief { d2: 4, d4: 4, steep: true }, None, 500.0, false, Block::Stone),
    (-293, 594, 100, Biome::WindsweptSavanna, Relief { d2: 4, d4: 4, steep: true }, None, 500.0, false, Block::CoarseDirt),
    (-700, 11, 58, Biome::WindsweptSavanna, Relief { d2: 1, d4: 1, steep: false }, Some(3), 500.0, false, Block::Dirt),
    (-663, 64, 58, Biome::WindsweptSavanna, Relief { d2: 1, d4: 1, steep: false }, Some(3), 500.0, false, Block::Stone),
    (-700, 11, 40, Biome::WindsweptSavanna, Relief { d2: 1, d4: 1, steep: false }, Some(20), 500.0, false, Block::Gravel),
    (-700, 11, 40, Biome::WindsweptSavanna, Relief { d2: 1, d4: 1, steep: false }, Some(20), 500.0, true, Block::Stone),
    (-700, 11, 300, Biome::WoodedBadlands, Relief { d2: 1, d4: 1, steep: false }, None, 500.0, false, Block::MossBlock),
    (-663, 64, 300, Biome::WoodedBadlands, Relief { d2: 1, d4: 1, steep: false }, None, 500.0, false, Block::GrassBlock),
    (-441, 382, 150, Biome::WoodedBadlands, Relief { d2: 1, d4: 1, steep: false }, None, 500.0, false, Block::CoarseDirt),
    (-700, 11, 70, Biome::WoodedBadlands, Relief { d2: 1, d4: 1, steep: false }, None, 500.0, false, Block::RedSand),
    (-663, 64, 100, Biome::WoodedBadlands, Relief { d2: 1, d4: 1, steep: false }, None, 500.0, true, Block::Terracotta),
    (-367, 488, 100, Biome::WoodedBadlands, Relief { d2: 1, d4: 1, steep: false }, None, 500.0, true, Block::Terracotta),
    (188, 1283, 100, Biome::WoodedBadlands, Relief { d2: 1, d4: 1, steep: false }, None, 500.0, true, Block::RedTerracotta),
    (-700, 11, 100, Biome::WoodedBadlands, Relief { d2: 4, d4: 4, steep: true }, None, 500.0, false, Block::GrassBlock),
    (-663, 64, 100, Biome::WoodedBadlands, Relief { d2: 4, d4: 4, steep: true }, None, 500.0, false, Block::Terracotta),
    (-441, 382, 100, Biome::WoodedBadlands, Relief { d2: 4, d4: 4, steep: true }, None, 500.0, false, Block::CoarseDirt),
    (-367, 488, 100, Biome::WoodedBadlands, Relief { d2: 4, d4: 4, steep: true }, None, 500.0, false, Block::Terracotta),
    (188, 1283, 100, Biome::WoodedBadlands, Relief { d2: 4, d4: 4, steep: true }, None, 500.0, false, Block::RedTerracotta),
    (-700, 11, 58, Biome::WoodedBadlands, Relief { d2: 1, d4: 1, steep: false }, Some(3), 500.0, false, Block::OrangeTerracotta),
    (11843, 17978, 58, Biome::WoodedBadlands, Relief { d2: 1, d4: 1, steep: false }, Some(3), 500.0, false, Block::WhiteTerracotta),
    (-700, 11, 40, Biome::WoodedBadlands, Relief { d2: 1, d4: 1, steep: false }, Some(20), 500.0, false, Block::OrangeTerracotta),
    (11843, 17978, 40, Biome::WoodedBadlands, Relief { d2: 1, d4: 1, steep: false }, Some(20), 500.0, false, Block::Gravel),
    (11843, 17978, 40, Biome::WoodedBadlands, Relief { d2: 1, d4: 1, steep: false }, Some(20), 500.0, true, Block::Stone),
    (-700, 11, 300, Biome::Plains, Relief { d2: 1, d4: 1, steep: false }, None, 750.0, false, Block::MossBlock),
    (-663, 64, 300, Biome::Plains, Relief { d2: 1, d4: 1, steep: false }, None, 750.0, false, Block::GrassBlock),
    (-700, 11, 300, Biome::Plains, Relief { d2: 2, d4: 2, steep: false }, None, 750.0, false, Block::GrassBlock),
    (-515, 276, 300, Biome::Plains, Relief { d2: 2, d4: 2, steep: false }, None, 750.0, false, Block::CoarseDirt),
    (-700, 11, 300, Biome::Plains, Relief { d2: 3, d4: 3, steep: false }, None, 750.0, false, Block::GrassBlock),
    (-515, 276, 300, Biome::Plains, Relief { d2: 3, d4: 3, steep: false }, None, 750.0, false, Block::CoarseDirt),
    (-700, 11, 300, Biome::Plains, Relief { d2: 4, d4: 4, steep: true }, None, 750.0, false, Block::Stone),
    (-552, 223, 300, Biome::Plains, Relief { d2: 4, d4: 4, steep: true }, None, 750.0, false, Block::Andesite),
    (-700, 11, 500, Biome::Plains, Relief { d2: 3, d4: 3, steep: false }, None, 850.0, false, Block::GrassBlock),
    (-515, 276, 500, Biome::Plains, Relief { d2: 3, d4: 3, steep: false }, None, 850.0, false, Block::CoarseDirt),
    (-700, 11, 800, Biome::Plains, Relief { d2: 3, d4: 3, steep: false }, None, 1000.0, false, Block::Stone),
    (-626, 117, 800, Biome::Plains, Relief { d2: 3, d4: 3, steep: false }, None, 1000.0, false, Block::Andesite),
    (-700, 11, 800, Biome::Plains, Relief { d2: 4, d4: 4, steep: false }, None, 1000.0, false, Block::Stone),
    (-626, 117, 800, Biome::Plains, Relief { d2: 4, d4: 4, steep: false }, None, 1000.0, false, Block::Andesite),
    (-700, 11, 1450, Biome::Plains, Relief { d2: 2, d4: 2, steep: false }, None, 1325.0, false, Block::MossBlock),
    (-663, 64, 1450, Biome::Plains, Relief { d2: 2, d4: 2, steep: false }, None, 1325.0, false, Block::GrassBlock),
    (-700, 11, 1450, Biome::Plains, Relief { d2: 1, d4: 1, steep: false }, None, 1325.0, false, Block::MossBlock),
    (-663, 64, 1450, Biome::Plains, Relief { d2: 1, d4: 1, steep: false }, None, 1325.0, false, Block::GrassBlock),
    (-700, 11, 1450, Biome::Plains, Relief { d2: 4, d4: 4, steep: false }, None, 1325.0, false, Block::Andesite),
    (-663, 64, 1450, Biome::Plains, Relief { d2: 4, d4: 4, steep: false }, None, 1325.0, false, Block::Stone),
    (-700, 11, 1600, Biome::Plains, Relief { d2: 2, d4: 2, steep: false }, None, 1400.0, false, Block::GrassBlock),
    (-700, 11, 1600, Biome::Plains, Relief { d2: 4, d4: 4, steep: false }, None, 1400.0, false, Block::Andesite),
    (-663, 64, 1600, Biome::Plains, Relief { d2: 4, d4: 4, steep: false }, None, 1400.0, false, Block::Stone),
    (-700, 11, 2000, Biome::Plains, Relief { d2: 5, d4: 5, steep: true }, None, 1600.0, false, Block::Stone),
    (-478, 329, 2000, Biome::Plains, Relief { d2: 5, d4: 5, steep: true }, None, 1600.0, false, Block::DripstoneBlock),
    (-700, 11, 258, Biome::Plains, Relief { d2: 4, d4: 4, steep: false }, None, 729.0, false, Block::GrassBlock),
    (-700, 11, 300, Biome::Badlands, Relief { d2: 1, d4: 1, steep: false }, None, 750.0, false, Block::MossBlock),
    (-663, 64, 300, Biome::Badlands, Relief { d2: 1, d4: 1, steep: false }, None, 750.0, false, Block::GrassBlock),
    (-700, 11, 300, Biome::Badlands, Relief { d2: 2, d4: 2, steep: false }, None, 750.0, false, Block::GrassBlock),
    (-515, 276, 300, Biome::Badlands, Relief { d2: 2, d4: 2, steep: false }, None, 750.0, false, Block::CoarseDirt),
    (-700, 11, 300, Biome::Badlands, Relief { d2: 3, d4: 3, steep: false }, None, 750.0, false, Block::GrassBlock),
    (-515, 276, 300, Biome::Badlands, Relief { d2: 3, d4: 3, steep: false }, None, 750.0, false, Block::CoarseDirt),
    (-700, 11, 300, Biome::Badlands, Relief { d2: 4, d4: 4, steep: true }, None, 750.0, false, Block::Stone),
    (-552, 223, 300, Biome::Badlands, Relief { d2: 4, d4: 4, steep: true }, None, 750.0, false, Block::Andesite),
    (-700, 11, 500, Biome::Badlands, Relief { d2: 3, d4: 3, steep: false }, None, 850.0, false, Block::GrassBlock),
    (-515, 276, 500, Biome::Badlands, Relief { d2: 3, d4: 3, steep: false }, None, 850.0, false, Block::CoarseDirt),
    (-700, 11, 800, Biome::Badlands, Relief { d2: 3, d4: 3, steep: false }, None, 1000.0, false, Block::Stone),
    (-626, 117, 800, Biome::Badlands, Relief { d2: 3, d4: 3, steep: false }, None, 1000.0, false, Block::Andesite),
    (-700, 11, 800, Biome::Badlands, Relief { d2: 4, d4: 4, steep: false }, None, 1000.0, false, Block::Stone),
    (-626, 117, 800, Biome::Badlands, Relief { d2: 4, d4: 4, steep: false }, None, 1000.0, false, Block::Andesite),
    (-700, 11, 1450, Biome::Badlands, Relief { d2: 2, d4: 2, steep: false }, None, 1325.0, false, Block::MossBlock),
    (-663, 64, 1450, Biome::Badlands, Relief { d2: 2, d4: 2, steep: false }, None, 1325.0, false, Block::GrassBlock),
    (-700, 11, 1450, Biome::Badlands, Relief { d2: 1, d4: 1, steep: false }, None, 1325.0, false, Block::MossBlock),
    (-663, 64, 1450, Biome::Badlands, Relief { d2: 1, d4: 1, steep: false }, None, 1325.0, false, Block::GrassBlock),
    (-700, 11, 1450, Biome::Badlands, Relief { d2: 4, d4: 4, steep: false }, None, 1325.0, false, Block::Andesite),
    (-663, 64, 1450, Biome::Badlands, Relief { d2: 4, d4: 4, steep: false }, None, 1325.0, false, Block::Stone),
    (-700, 11, 1600, Biome::Badlands, Relief { d2: 2, d4: 2, steep: false }, None, 1400.0, false, Block::OrangeTerracotta),
    (-700, 11, 1600, Biome::Badlands, Relief { d2: 4, d4: 4, steep: false }, None, 1400.0, false, Block::Andesite),
    (-663, 64, 1600, Biome::Badlands, Relief { d2: 4, d4: 4, steep: false }, None, 1400.0, false, Block::Stone),
    (-700, 11, 2000, Biome::Badlands, Relief { d2: 5, d4: 5, steep: true }, None, 1600.0, false, Block::Stone),
    (-478, 329, 2000, Biome::Badlands, Relief { d2: 5, d4: 5, steep: true }, None, 1600.0, false, Block::DripstoneBlock),
    (-700, 11, 258, Biome::Badlands, Relief { d2: 4, d4: 4, steep: false }, None, 729.0, false, Block::OrangeTerracotta),
    (-700, 11, 300, Biome::Plains, Relief { d2: 1, d4: 1, steep: false }, None, 900.0, false, Block::MossBlock),
    (-700, 11, 300, Biome::Plains, Relief { d2: 2, d4: 2, steep: false }, None, 900.0, false, Block::GrassBlock),
    (-700, 11, 300, Biome::Plains, Relief { d2: 2, d4: 3, steep: false }, None, 900.0, false, Block::GrassBlock),
    (-700, 11, 300, Biome::Plains, Relief { d2: 3, d4: 3, steep: false }, None, 900.0, false, Block::GrassBlock),
    (-700, 11, 300, Biome::Plains, Relief { d2: 2, d4: 4, steep: false }, None, 900.0, false, Block::Stone),
    (-700, 11, 300, Biome::Plains, Relief { d2: 1, d4: 3, steep: false }, None, 900.0, false, Block::MossBlock),
    (-700, 11, 300, Biome::Plains, Relief { d2: 0, d4: 0, steep: true }, None, 900.0, false, Block::MossBlock),
    (-700, 11, 300, Biome::Plains, Relief { d2: 5, d4: 5, steep: true }, None, 900.0, false, Block::Stone),
    (-700, 11, 500, Biome::Plains, Relief { d2: 1, d4: 1, steep: false }, None, 900.0, false, Block::MossBlock),
    (-700, 11, 500, Biome::Plains, Relief { d2: 2, d4: 2, steep: false }, None, 900.0, false, Block::GrassBlock),
    (-700, 11, 500, Biome::Plains, Relief { d2: 2, d4: 3, steep: false }, None, 900.0, false, Block::GrassBlock),
    (-700, 11, 500, Biome::Plains, Relief { d2: 3, d4: 3, steep: false }, None, 900.0, false, Block::GrassBlock),
    (-700, 11, 500, Biome::Plains, Relief { d2: 2, d4: 4, steep: false }, None, 900.0, false, Block::Stone),
    (-700, 11, 500, Biome::Plains, Relief { d2: 1, d4: 3, steep: false }, None, 900.0, false, Block::MossBlock),
    (-700, 11, 500, Biome::Plains, Relief { d2: 0, d4: 0, steep: true }, None, 900.0, false, Block::MossBlock),
    (-700, 11, 500, Biome::Plains, Relief { d2: 5, d4: 5, steep: true }, None, 900.0, false, Block::Stone),
    (-700, 11, 800, Biome::Plains, Relief { d2: 1, d4: 1, steep: false }, None, 900.0, false, Block::MossBlock),
    (-700, 11, 800, Biome::Plains, Relief { d2: 2, d4: 2, steep: false }, None, 900.0, false, Block::GrassBlock),
    (-700, 11, 800, Biome::Plains, Relief { d2: 2, d4: 3, steep: false }, None, 900.0, false, Block::Stone),
    (-700, 11, 800, Biome::Plains, Relief { d2: 3, d4: 3, steep: false }, None, 900.0, false, Block::Stone),
    (-700, 11, 800, Biome::Plains, Relief { d2: 2, d4: 4, steep: false }, None, 900.0, false, Block::Stone),
    (-700, 11, 800, Biome::Plains, Relief { d2: 1, d4: 3, steep: false }, None, 900.0, false, Block::MossBlock),
    (-700, 11, 800, Biome::Plains, Relief { d2: 0, d4: 0, steep: true }, None, 900.0, false, Block::MossBlock),
    (-700, 11, 800, Biome::Plains, Relief { d2: 5, d4: 5, steep: true }, None, 900.0, false, Block::Stone),
    (-700, 11, 1450, Biome::Plains, Relief { d2: 1, d4: 1, steep: false }, None, 900.0, false, Block::MossBlock),
    (-700, 11, 1450, Biome::Plains, Relief { d2: 2, d4: 2, steep: false }, None, 900.0, false, Block::MossBlock),
    (-700, 11, 1450, Biome::Plains, Relief { d2: 2, d4: 3, steep: false }, None, 900.0, false, Block::Andesite),
    (-700, 11, 1450, Biome::Plains, Relief { d2: 3, d4: 3, steep: false }, None, 900.0, false, Block::Andesite),
    (-700, 11, 1450, Biome::Plains, Relief { d2: 2, d4: 4, steep: false }, None, 900.0, false, Block::Andesite),
    (-700, 11, 1450, Biome::Plains, Relief { d2: 1, d4: 3, steep: false }, None, 900.0, false, Block::MossBlock),
    (-700, 11, 1450, Biome::Plains, Relief { d2: 0, d4: 0, steep: true }, None, 900.0, false, Block::MossBlock),
    (-700, 11, 1450, Biome::Plains, Relief { d2: 5, d4: 5, steep: true }, None, 900.0, false, Block::Andesite),
    (-700, 11, 100, Biome::SnowySlopes, Relief { d2: 0, d4: 0, steep: false }, None, 900.0, false, Block::SnowBlock),
    (-700, 11, 100, Biome::SnowySlopes, Relief { d2: 0, d4: 0, steep: true }, None, 900.0, false, Block::Stone),
    (-700, 11, 100, Biome::FrozenPeaks, Relief { d2: 0, d4: 0, steep: false }, None, 900.0, false, Block::SnowBlock),
    (-700, 11, 100, Biome::FrozenPeaks, Relief { d2: 0, d4: 0, steep: true }, None, 900.0, false, Block::PackedIce),
    (-700, 11, 100, Biome::JaggedPeaks, Relief { d2: 0, d4: 0, steep: false }, None, 900.0, false, Block::SnowBlock),
    (-700, 11, 100, Biome::JaggedPeaks, Relief { d2: 0, d4: 0, steep: true }, None, 900.0, false, Block::Stone),
    (188, 1283, 300, Biome::Plains, Relief { d2: 1, d4: 1, steep: false }, None, 900.0, false, Block::GrassBlock),
    (188, 1283, 300, Biome::Plains, Relief { d2: 2, d4: 2, steep: false }, None, 900.0, false, Block::GrassBlock),
    (188, 1283, 300, Biome::Plains, Relief { d2: 2, d4: 3, steep: false }, None, 900.0, false, Block::GrassBlock),
    (188, 1283, 300, Biome::Plains, Relief { d2: 3, d4: 3, steep: false }, None, 900.0, false, Block::GrassBlock),
    (188, 1283, 300, Biome::Plains, Relief { d2: 2, d4: 4, steep: false }, None, 900.0, false, Block::Stone),
    (188, 1283, 300, Biome::Plains, Relief { d2: 1, d4: 3, steep: false }, None, 900.0, false, Block::GrassBlock),
    (188, 1283, 300, Biome::Plains, Relief { d2: 0, d4: 0, steep: true }, None, 900.0, false, Block::GrassBlock),
    (188, 1283, 300, Biome::Plains, Relief { d2: 5, d4: 5, steep: true }, None, 900.0, false, Block::Stone),
    (188, 1283, 500, Biome::Plains, Relief { d2: 1, d4: 1, steep: false }, None, 900.0, false, Block::GrassBlock),
    (188, 1283, 500, Biome::Plains, Relief { d2: 2, d4: 2, steep: false }, None, 900.0, false, Block::GrassBlock),
    (188, 1283, 500, Biome::Plains, Relief { d2: 2, d4: 3, steep: false }, None, 900.0, false, Block::GrassBlock),
    (188, 1283, 500, Biome::Plains, Relief { d2: 3, d4: 3, steep: false }, None, 900.0, false, Block::GrassBlock),
    (188, 1283, 500, Biome::Plains, Relief { d2: 2, d4: 4, steep: false }, None, 900.0, false, Block::Andesite),
    (188, 1283, 500, Biome::Plains, Relief { d2: 1, d4: 3, steep: false }, None, 900.0, false, Block::GrassBlock),
    (188, 1283, 500, Biome::Plains, Relief { d2: 0, d4: 0, steep: true }, None, 900.0, false, Block::GrassBlock),
    (188, 1283, 500, Biome::Plains, Relief { d2: 5, d4: 5, steep: true }, None, 900.0, false, Block::Andesite),
    (188, 1283, 800, Biome::Plains, Relief { d2: 1, d4: 1, steep: false }, None, 900.0, false, Block::GrassBlock),
    (188, 1283, 800, Biome::Plains, Relief { d2: 2, d4: 2, steep: false }, None, 900.0, false, Block::GrassBlock),
    (188, 1283, 800, Biome::Plains, Relief { d2: 2, d4: 3, steep: false }, None, 900.0, false, Block::Stone),
    (188, 1283, 800, Biome::Plains, Relief { d2: 3, d4: 3, steep: false }, None, 900.0, false, Block::Stone),
    (188, 1283, 800, Biome::Plains, Relief { d2: 2, d4: 4, steep: false }, None, 900.0, false, Block::Stone),
    (188, 1283, 800, Biome::Plains, Relief { d2: 1, d4: 3, steep: false }, None, 900.0, false, Block::GrassBlock),
    (188, 1283, 800, Biome::Plains, Relief { d2: 0, d4: 0, steep: true }, None, 900.0, false, Block::GrassBlock),
    (188, 1283, 800, Biome::Plains, Relief { d2: 5, d4: 5, steep: true }, None, 900.0, false, Block::Stone),
    (188, 1283, 1450, Biome::Plains, Relief { d2: 1, d4: 1, steep: false }, None, 900.0, false, Block::GrassBlock),
    (188, 1283, 1450, Biome::Plains, Relief { d2: 2, d4: 2, steep: false }, None, 900.0, false, Block::GrassBlock),
    (188, 1283, 1450, Biome::Plains, Relief { d2: 2, d4: 3, steep: false }, None, 900.0, false, Block::Stone),
    (188, 1283, 1450, Biome::Plains, Relief { d2: 3, d4: 3, steep: false }, None, 900.0, false, Block::Stone),
    (188, 1283, 1450, Biome::Plains, Relief { d2: 2, d4: 4, steep: false }, None, 900.0, false, Block::Stone),
    (188, 1283, 1450, Biome::Plains, Relief { d2: 1, d4: 3, steep: false }, None, 900.0, false, Block::GrassBlock),
    (188, 1283, 1450, Biome::Plains, Relief { d2: 0, d4: 0, steep: true }, None, 900.0, false, Block::GrassBlock),
    (188, 1283, 1450, Biome::Plains, Relief { d2: 5, d4: 5, steep: true }, None, 900.0, false, Block::Stone),
    (188, 1283, 100, Biome::SnowySlopes, Relief { d2: 0, d4: 0, steep: false }, None, 900.0, false, Block::SnowBlock),
    (188, 1283, 100, Biome::SnowySlopes, Relief { d2: 0, d4: 0, steep: true }, None, 900.0, false, Block::Stone),
    (188, 1283, 100, Biome::FrozenPeaks, Relief { d2: 0, d4: 0, steep: false }, None, 900.0, false, Block::PackedIce),
    (188, 1283, 100, Biome::FrozenPeaks, Relief { d2: 0, d4: 0, steep: true }, None, 900.0, false, Block::PackedIce),
    (188, 1283, 100, Biome::JaggedPeaks, Relief { d2: 0, d4: 0, steep: false }, None, 900.0, false, Block::SnowBlock),
    (188, 1283, 100, Biome::JaggedPeaks, Relief { d2: 0, d4: 0, steep: true }, None, 900.0, false, Block::Stone),
];

#[test]
fn golden_top_block() {
    let r = rules();
    assert!(TOP.len() >= 60);
    let mut seen = std::collections::HashSet::new();
    for &(x, z, y, biome, relief, water_depth, field_height, ceiling, want) in TOP {
        let t = TopInput {
            x,
            z,
            y,
            biome,
            relief,
            water_depth,
            field_height,
            ceiling,
        };
        assert_eq!(r.top_block(&t), want, "{t:?}");
        assert_eq!(r.top_block(&t), want);
        seen.insert(want);
    }
    // Every block the rules can return from a top block shows up in the table.
    for b in [
        Block::Air,
        Block::Water,
        Block::GrassBlock,
        Block::Dirt,
        Block::CoarseDirt,
        Block::Podzol,
        Block::Mycelium,
        Block::Mud,
        Block::MossBlock,
        Block::Sand,
        Block::RedSand,
        Block::Gravel,
        Block::Stone,
        Block::Andesite,
        Block::Calcite,
        Block::SnowBlock,
        Block::PowderSnow,
        Block::PackedIce,
        Block::Ice,
        Block::Terracotta,
        Block::WhiteTerracotta,
        Block::OrangeTerracotta,
        Block::Sandstone,
        Block::RedSandstone,
        Block::Clay,
    ] {
        assert!(seen.contains(&b), "{b:?}");
    }
}

/// `(gx, gz, biome, kind, alt, fallen, trunk x, trunk z)`.
#[rustfmt::skip]
const SITES: &[(i32, i32, Biome, TreeKind, bool, bool, i32, i32)] = &[
    (-20, -17, Biome::Forest, TreeKind::Oak, false, false, -97, -83),
    (-20, -6, Biome::Forest, TreeKind::Oak, true, false, -99, -28),
    (-18, -1, Biome::Forest, TreeKind::Birch, true, false, -88, -2),
    (-20, -17, Biome::Jungle, TreeKind::Jungle, false, false, -97, -83),
    (-20, -6, Biome::Jungle, TreeKind::Jungle, true, false, -99, -28),
    (-18, -12, Biome::Jungle, TreeKind::Jungle, true, false, -89, -57),
    (-20, -17, Biome::DarkForest, TreeKind::DarkOak, false, false, -97, -83),
    (-18, -1, Biome::DarkForest, TreeKind::Oak, true, false, -88, -2),
    (-6, -4, Biome::DarkForest, TreeKind::Oak, true, false, -27, -19),
    (-20, -17, Biome::Taiga, TreeKind::Spruce, false, false, -97, -83),
    (-20, -6, Biome::Taiga, TreeKind::Spruce, true, false, -99, -28),
    (-20, 16, Biome::Taiga, TreeKind::Spruce, true, false, -97, 83),
];

/// FNV-1a over the 40x40 window starting at (-20, -20): per cell the cell, the trunk and the
/// site (present, kind, alt, fallen, x, z).
fn window(biome: Biome) -> (u64, usize) {
    let m = biome_mix(biome).unwrap();
    let ground = TreeGround {
        ground: Block::GrassBlock,
        water_depth: None,
        slope: 0.1,
        snow: false,
    };
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    let mut n = 0;
    for gx in -20..20i32 {
        for gz in -20..20i32 {
            let (tx, tz) = trunk(gx, gz);
            let t = tree_at(gx, gz, &m, &ground);
            let mut rec = vec![gx, gz, tx, tz];
            if let Some(t) = t {
                rec.extend([
                    1,
                    t.kind as i32,
                    i32::from(t.alt),
                    i32::from(t.fallen),
                    t.x,
                    t.z,
                ]);
                n += 1;
            } else {
                rec.push(0);
            }
            for v in rec {
                for byte in v.to_le_bytes() {
                    h ^= u64::from(byte);
                    h = h.wrapping_mul(0x100_0000_01b3);
                }
            }
        }
    }
    (h, n)
}

#[test]
fn golden_tree_sites() {
    let ground = TreeGround {
        ground: Block::GrassBlock,
        water_depth: None,
        slope: 0.1,
        snow: false,
    };
    for &(gx, gz, biome, kind, alt, fallen, x, z) in SITES {
        let t = tree_at(gx, gz, &biome_mix(biome).unwrap(), &ground).unwrap();
        assert_eq!(
            (t.kind, t.alt, t.fallen, t.x, t.z),
            (kind, alt, fallen, x, z),
            "({gx},{gz})"
        );
    }
    assert!(SITES.len() >= 10);
    let want: &[(Biome, u64, usize)] = &[
        (Biome::Forest, 0xb73c7c3ac92ce805, 1443),
        (Biome::Jungle, 0x109b4883a07effe7, 1517),
        (Biome::DarkForest, 0xdfbae5d542f90e28, 1517),
        (Biome::Taiga, 0x03733358ee3e0cc6, 1443),
    ];
    for &(biome, h, n) in want {
        assert_eq!(window(biome), (h, n), "{biome:?}");
    }
}

#[test]
fn rules_are_cheap_shared_values() {
    fn check<T: Send + Sync + Clone>() {}
    check::<SurfaceRules>();
    let a = rules();
    assert_eq!(a, a.clone());
    assert_ne!(a, SurfaceRules::new(crate::seeds::terrain_seed(42070)));
    assert!(std::mem::size_of::<SurfaceRules>() <= 256);
}

fn plateau(x: i32, z: i32, y: i32, biome: Biome, slope: f32) -> TopInput {
    TopInput {
        x,
        z,
        y,
        biome,
        relief: Relief::from_field_slope(slope),
        water_depth: None,
        field_height: 1000.0 + (x % 50) as f32,
        ceiling: false,
    }
}

#[test]
fn evaluation_order_does_not_matter() {
    let r = rules();
    // Slopes and heights chosen so most columns go through the strata and the vein code.
    let cells: Vec<(i32, i32)> = (0..64)
        .flat_map(|i| (0..64).map(move |j| (1000 + i * 3, -2000 + j * 5)))
        .collect();
    let eval = |&(x, z): &(i32, i32)| {
        let t = plateau(x, z, 700 + (x + z).rem_euclid(300), Biome::Plains, 0.9);
        (
            r.top_block(&t),
            r.strata(x, 650, z, t.field_height),
            r.band(x, 90, z),
        )
    };
    let forward: Vec<_> = cells.iter().map(eval).collect();
    let backward: Vec<_> = cells.iter().rev().map(eval).collect();
    assert!(forward.iter().eq(backward.iter().rev()));
    // A fixed pseudo-random permutation (multiplicative step, coprime to 4096).
    let mut seen = vec![false; cells.len()];
    for i in 0..cells.len() {
        let k = (i * 2749 + 11) % cells.len();
        seen[k] = true;
        assert_eq!(eval(&cells[k]), forward[k]);
    }
    assert!(seen.iter().all(|s| *s));
    assert!(
        forward.iter().any(|f| f.0 == Block::Stone)
            || forward.iter().any(|f| f.0 == Block::Andesite)
    );
    // A second rules value of another seed in between does not disturb the strata cache.
    let other = SurfaceRules::new(7);
    for c in cells.iter().take(300) {
        let _ = other.strata(c.0, 650, c.1, 1000.0);
        assert_eq!(eval(c), forward[cells.iter().position(|d| d == c).unwrap()]);
    }
}

#[test]
fn extreme_inputs_are_finite_and_do_not_panic() {
    let r = rules();
    let xs = [
        i32::MIN / 2,
        i32::MAX / 2,
        i32::MIN + 1,
        i32::MAX - 1,
        0,
        -1,
    ];
    let slopes = [0.0f32, 0.3, 0.6, 0.9, 1.5, 50.0];
    let mut count = 0u32;
    for &x in &xs {
        for &z in &xs {
            let fh = r.run_depth(x, z);
            assert!((-10..=20).contains(&fh), "{fh}");
            for (n, &biome) in Biome::ALL.iter().enumerate() {
                for y in (-64..=2100i32).step_by(131) {
                    let relief = Relief::from_field_slope(
                        slopes[(n + y.unsigned_abs() as usize) % slopes.len()],
                    );
                    for water_depth in [None, Some(0), Some(3), Some(40)] {
                        let t = TopInput {
                            x,
                            z,
                            y,
                            biome,
                            relief,
                            water_depth,
                            field_height: y as f32,
                            ceiling: n % 2 == 0,
                        };
                        assert!(Block::ALL.contains(&r.top_block(&t)));
                        count += 1;
                    }
                }
            }
            for y in [-64, 0, 63, 1000, 2100] {
                assert!(Block::ALL.contains(&r.strata(x, y, z, 0.0)));
                assert!(Block::ALL.contains(&r.strata(x, y, z, 3000.0)));
                assert!(Block::ALL.contains(&r.band(x, y, z)));
                let _ = r.vein(x, y, z);
            }
            for &b in &Biome::ALL {
                let _ = r.disk(x, z, b);
                let _ = seaweed(&r, x, z, Block::Sand, 7, b);
            }
            for v in [
                fbm2(1, 2, x, z, -6, 3, 1.0),
                fbm2(1, 2, x, z, -9, 4, 3.0),
                fbm2(1, 2, x, z, 0, 1, 1.0),
            ] {
                assert!(v.is_finite());
            }
        }
    }
    assert!(count > 10_000);
}

#[test]
fn vein_and_disk_coverage_are_sane() {
    let r = rules();
    let (mut hits, mut total) = (0u32, 0u32);
    let mut kinds = std::collections::HashSet::new();
    for x in (0..160).step_by(2) {
        for y in (0..160).step_by(2) {
            for z in (0..160).step_by(2) {
                total += 1;
                if let Some(b) = r.vein(x - 80, y, z - 80) {
                    hits += 1;
                    kinds.insert(b);
                    assert!(b.is_rock());
                }
            }
        }
    }
    let frac = f64::from(hits) / f64::from(total);
    assert!((0.003..0.03).contains(&frac), "vein {frac}");
    assert_eq!(kinds.len(), 6);

    let cover = |biome| {
        let mut hit = 0u32;
        let mut kinds = std::collections::HashSet::new();
        for x in -150..150 {
            for z in -150..150 {
                if let Some(b) = r.disk(x, z, biome) {
                    hit += 1;
                    kinds.insert(b);
                }
            }
        }
        (f64::from(hit) / 90_000.0, kinds)
    };
    let (river, river_kinds) = cover(Biome::River);
    assert!((0.04..0.35).contains(&river), "river {river}");
    assert_eq!(river_kinds.len(), 3);
    let (swamp, swamp_kinds) = cover(Biome::Swamp);
    assert!((0.01..0.2).contains(&swamp), "swamp {swamp}");
    assert_eq!(swamp_kinds, [Block::Clay].into_iter().collect());
    let (beach, beach_kinds) = cover(Biome::Beach);
    assert!(beach > 0.02);
    assert_eq!(beach_kinds, [Block::Sand].into_iter().collect());
    assert_eq!(cover(Biome::Plains).0, 0.0);
}

#[test]
fn disks_replace_only_underwater_soft_floors() {
    let r = rules();
    let mut changed = 0;
    for x in -100..100 {
        for z in -100..100 {
            let base = TopInput {
                x,
                z,
                y: 55,
                biome: Biome::River,
                relief: Relief::from_field_slope(0.1),
                water_depth: Some(3),
                field_height: 55.0,
                ceiling: false,
            };
            let wet = r.top_block(&base);
            assert!(matches!(
                wet,
                Block::Dirt | Block::Sand | Block::Clay | Block::Gravel
            ));
            changed += i32::from(wet != Block::Dirt);
            let dry = r.top_block(&TopInput {
                water_depth: None,
                ..base
            });
            assert_eq!(dry, Block::GrassBlock);
        }
    }
    assert!(changed > 1000);
}

fn relief_of(f: impl Fn(i32, i32) -> i32) -> Relief {
    Relief::from_tops(f)
}

#[test]
fn relief_flat_and_centre_is_ignored() {
    let flat = Relief {
        d2: 0,
        d4: 0,
        steep: false,
    };
    assert_eq!(relief_of(|_, _| 64), flat);
    // Only the centre differs: it is not part of any stencil.
    assert_eq!(
        relief_of(|dx, dz| if (dx, dz) == (0, 0) { 200 } else { 64 }),
        flat
    );
}

#[test]
fn relief_ramps_in_each_direction() {
    for k in [1, 2, 3] {
        let along_x = relief_of(|dx, _| 64 + k * dx);
        let along_z = relief_of(|_, dz| 64 + k * dz);
        // r=2: 4k; r=4: diff 8k, (16k + 2) / 4.
        for r in [along_x, along_z] {
            assert_eq!((r.d2, r.d4), (4 * k, (16 * k + 2) / 4), "k={k}");
        }
        let against_x = relief_of(|dx, _| 64 - k * dx);
        assert_eq!((against_x.d2, against_x.d4), (4 * k, (16 * k + 2) / 4));
    }
}

#[test]
fn relief_steep_is_asymmetric_like_vanilla() {
    // Height falls towards +x: top(-1,0) = top(1,0) + 4.
    assert!(relief_of(|dx, _| 64 - 2 * dx).steep);
    assert!(!relief_of(|dx, _| 64 + 2 * dx).steep);
    // Height rises towards +z: top(0,1) = top(0,-1) + 4.
    assert!(relief_of(|_, dz| 64 + 2 * dz).steep);
    assert!(!relief_of(|_, dz| 64 - 2 * dz).steep);
    // A drop of 3 is not steep.
    assert!(!relief_of(|_, dz| if dz == 1 { 67 } else { 64 }).steep);
    assert!(relief_of(|_, dz| if dz == 1 { 68 } else { 64 }).steep);
    // Steepness is independent of the wider stencils.
    let r = relief_of(|_, dz| if dz == 1 { 68 } else { 64 });
    assert_eq!((r.d2, r.d4), (0, 0));
}

#[test]
fn relief_wide_stencil_rounds_like_pumpkin() {
    let at4 = |diff: i32| relief_of(|dx, dz| if (dx, dz) == (0, -4) { 64 + diff } else { 64 });
    let got: Vec<i32> = (0..6).map(|d| at4(d).d4).collect();
    assert_eq!(got, [0, 1, 1, 2, 2, 3]);
    // A single far neighbour at distance 2 does not feed d4.
    let r = relief_of(|dx, dz| if (dx, dz) == (0, -2) { 69 } else { 64 });
    assert_eq!((r.d2, r.d4), (5, 0));
    // Extreme heights saturate instead of overflowing.
    let r = relief_of(|dx, _| if dx > 0 { i32::MAX } else { i32::MIN });
    assert!(r.d2 > 0 && r.d4 > 0);
}

#[test]
fn relief_from_field_slope_matches_the_calibration() {
    let d = |s: f32| Relief::from_field_slope(s);
    assert_eq!(
        d(0.0),
        Relief {
            d2: 0,
            d4: 0,
            steep: false
        }
    );
    assert_eq!(
        (d(0.2).d2, d(0.35).d4, d(0.58).d4, d(0.81).d4),
        (1, 2, 2, 3)
    );
    assert!(d(0.93).steep && !d(0.92).steep);
    assert_eq!(d(0.93).d4, 4);
}
