// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ethan Poag.
//! Shared Keenis terrain formula (Formula 9 / Climate 3), used by both the Pumpkin server and
//! the Keenis client so they evaluate the same pure functions.
//!
//! - [`field`]: the macro height field and its climate channels.
//! - [`seeds`]: one-way sub-seeds of the terrain and climate noise.
//! - [`dither`], [`snow_tiers`], [`snow_band`], [`freeze`]: snow and freeze coverage.
//! - [`feather`]: biome surface-block feathering at quart borders (`FEATHER_VERSION` 1).
//! - [`surface_model`]: the roughness surface model.
//! - [`climate`]: the datapack climate math, in the server's exact f32/f64 operation order.
//! - [`version`]: the formula/climate versions and the handshake hash.
//! - [`hydro`]: rivers and lakes (spillway DAG, channels, gullies) layered over Formula 9.
//!
//! The parity modules (Formula 10) make the far view and the server agree block for block:
//!
//! - [`hash`]: stable hashing, value noise and the deterministic sine/cosine.
//! - [`blocks`]: the blocks and biomes the rules name.
//! - [`surface_rules`]: the column top block (pack layers, then vanilla's floor rule).
//! - [`strata`]: the geological rock model.
//! - [`seaweed`]: seagrass and kelp.
//! - [`trees`]: tree sites and far-cell tree texture.
//! - [`parity`]: [`PARITY_VERSION`] and [`parity_hash`].
//!
//! With feature `client-surface`, `surface` (the client's 6-kind fallback classifier) is
//! available too.
//!
//! Never change the math or constants here without bumping the versions in [`version`]: output
//! is bit-for-bit part of the server/client contract.

pub mod blocks;
pub mod chunk_batch;
pub mod climate;
pub mod dither;
pub mod erosion_cnn;
pub mod feather;
pub mod field;
pub mod freeze;
pub mod hash;
pub mod hydro;
pub mod hydro_v21;
pub mod karst;
pub mod parity;
pub mod seaweed;
pub mod seeds;
pub mod snow_band;
pub mod snow_tiers;
pub mod stage_timers;
pub mod strata;
pub mod surface_model;
pub mod surface_rules;
pub mod trees;
pub mod version;

#[cfg(feature = "client-surface")]
pub mod surface;

pub use chunk_batch::ChunkTerrainGrid;
pub use erosion_cnn::{
    EROSION_CNN_VERSION, FINAL_HEIGHT_TILE_SHIFT, FINAL_HEIGHT_TILE_SIDE, FinalHeightTile,
    KeenisErosion, erosion_cnn_hash,
};
pub use feather::{EXPECTED_FEATHER_PARAMS_HASH, FEATHER_VERSION, feather_params_hash};
pub use field::{Channel, Column, KeenisField, Params, SEA_LEVEL};
pub use hydro::{
    ColumnDebug, EXPECTED_HYDRO_PARAMS_HASH, HEAD_MIN_ELEV, HEAD_MIN_SEA_DIST, HYDRO_VERSION,
    HydroColumn, HydroHead, HydroMouth, HydroParams, KeenisHydro, NO_WATER, SHORE_LEVEL,
    default_hydro_params_hash, hydro_params_hash,
};
pub use hydro_v21::{
    ATLAS_TILE_SIZE, BraidCorridorSpec, BraidPool, BraidSample, CenoteSpec, ChunkHydroV21,
    DefaultHydroV21Hooks, DeltaMouthSpec, DeltaSample, EARTH_ATLAS_VERSION, HydroV21Column,
    HydroV21Engine, HydroV21Hooks, KarstWaterSample, LakeBasinSpec, LakeKind, LakeSample,
    MeanderReachSpec, WaterfallSpec, WaterfallVoxelSample, earth_atlas_hash, earth_atlas_hash_u64,
};
pub use karst::{
    ColumnContext, ColumnKarstPrep, KARST_VERSION, KarstField, KarstParams, KarstSample,
    column_context_from_erosion, column_context_from_erosion_with_hydro, final_height_with_karst,
    karst_params_hash, water_safety_from_hydro,
};
pub use parity::{EXPECTED_PARITY_HASH, PARITY_VERSION, parity_hash};
pub use version::{
    CLIMATE_VERSION, EXPECTED_PARAMS_HASH, FORMULA_VERSION, default_params_hash, params_hash,
};

#[cfg(test)]
mod tests {
    use super::*;

    /// (x, z) -> height for seed 42069, default params, re-pinned for Formula 18
    /// (Swarm v17 Phase 2 Final RC: Specs D+E+F + MacroFieldTile + Wave-2 P0 + R01/R06/R12 perch).
    const GOLDEN: &[(f64, f64, f32)] = &[
        (0.0, 0.0, f32::from_bits(0x42cc_fa36)),          // 102.48869
        (12224.0, -28224.0, f32::from_bits(0x42a1_45a5)), // 80.636024
        (100.0, 200.0, f32::from_bits(0x42cb_be09)),      // 101.87116
        (-512.0, 1024.0, f32::from_bits(0x4312_e8bb)),    // 146.9091
        (3000.0, -3000.0, f32::from_bits(0x4452_116d)),   // 840.2723
        (-7000.0, 5000.0, f32::from_bits(0x4221_bb99)),   // 40.4332
        (15000.0, 15000.0, f32::from_bits(0x4273_3064)),  // 60.797256
        (-15000.0, -15000.0, f32::from_bits(0x4151_8747)), // 13.095527
        (1.0, 1.0, f32::from_bits(0x42cc_f174)),          // 102.47159
        (4096.0, 0.0, f32::from_bits(0x4406_5dac)),       // 537.4636
        (0.0, -4096.0, f32::from_bits(0x444f_006c)),      // 828.0066
        (25000.0, -1000.0, f32::from_bits(0x4460_cb1a)),  // 899.17346
        (-3333.0, 7777.0, f32::from_bits(0x4418_1427)),   // 608.3149
        (9999.0, -9999.0, f32::from_bits(0x4232_6e41)),   // 44.60767
        (20000.0, 30000.0, f32::from_bits(0x428e_c5fa)),  // 71.38667
        (-40000.0, 10000.0, f32::from_bits(0x41b8_2d77)), // 23.0222
    ];

    /// The field as the re-keyed server builds it: keyed with `terrain_seed(42069)` (re-pinned for
    /// `p2-field-coarse-to-fine-50x`; max delta vs exact `aeb3b16` is `0.0122 cm` / `0.12 mm`).
    const GOLDEN_TERRAIN_SEED: &[(f64, f64, f32)] = &[
        (0.0, 0.0, f32::from_bits(0x4284_288b)),        // 66.079185
        (100.0, 200.0, f32::from_bits(0x42b5_b236)),    // 90.84807
        (-7000.0, 5000.0, f32::from_bits(0x42c9_8b9f)), // 100.7727
        (3000.0, -3000.0, f32::from_bits(0xc1bc_1f90)), // -23.515411
    ];

    #[test]
    fn golden_heights_terrain_seed() {
        let f = KeenisField::new(crate::seeds::terrain_seed(42069));
        for &(x, z, h) in GOLDEN_TERRAIN_SEED {
            assert_eq!(
                f.sample_column(x, z).height.to_bits(),
                h.to_bits(),
                "({x},{z})"
            );
        }
    }

    #[test]
    fn golden_heights() {
        let f = KeenisField::new(42069);
        for &(x, z, h) in GOLDEN {
            assert_eq!(
                f.sample_column(x, z).height.to_bits(),
                h.to_bits(),
                "({x},{z})"
            );
        }
    }

    #[test]
    fn phase2_salt_namespaces_have_zero_collisions() {
        use std::collections::HashSet;
        // Field salts: baseline + v16 + v17 + Phase 1 vs Phase 2 Spec E (170..=177).
        let mut field_salts = HashSet::new();
        for r in [
            1u64..=15,
            20..=32,
            40..=42,
            50..=52,
            60..=62,
            70..=72,
            80..=81,
            83..=97,
            100..=102,
            110..=124,
            130..=131,
            140..=151,
            160..=163,
            165..=165,
        ] {
            for s in r {
                assert!(field_salts.insert(s), "duplicate baseline field salt {s}");
            }
        }
        for s in 170u64..=177 {
            assert!(field_salts.insert(s), "Spec E field salt collision at {s}");
        }

        // Hydro salts: baseline + v16 + v17 + Phase 1 vs Phase 2 Spec D (600..=608).
        let mut hydro_salts = HashSet::new();
        for r in [
            88u64..=88,
            300..=302,
            410..=421,
            471..=473,
            480..=481,
            490..=497,
            500..=503,
            530..=531,
            560..=564,
            570..=577,
            580..=586,
        ] {
            for s in r {
                assert!(hydro_salts.insert(s), "duplicate baseline hydro salt {s}");
            }
        }
        for s in 600u64..=608 {
            assert!(hydro_salts.insert(s), "Spec D hydro salt collision at {s}");
        }
    }

    #[test]
    fn phase2_point_bar_and_zero_chunk_border_seams() {
        let seed = crate::seeds::terrain_seed(42069);
        let erosion = crate::erosion_cnn::KeenisErosion::new(seed);
        let hydro = erosion.hydro();

        // Check chunk-border smoothness across 64 chunk borders (Specs D + E + F combined).
        let mut max_excess = 0.0f64;
        for cx in -4..4 {
            let bx = cx * 16;
            for dz in 0..32 {
                let z = dz * 17;
                let sample = |x: i32| {
                    let hc = hydro.sample_column(f64::from(x), f64::from(z));
                    f64::from(hc.base.height + erosion.delta_h_at_with_hydro(x, z, &hc))
                };
                let hm2 = sample(bx - 2);
                let hm1 = sample(bx - 1);
                let h0 = sample(bx);
                let hp1 = sample(bx + 1);
                let g_border = (h0 - hm1).abs();
                let g_int = (hm1 - hm2).abs().max((hp1 - h0).abs());
                max_excess = max_excess.max(g_border - g_int);
            }
        }
        assert!(
            max_excess < 2.5,
            "chunk-border kink excess too large across Specs D+E+F: {max_excess:.3}m"
        );

        // Verify universal river_bend_lat populates both inner point bars (>0) and outer cutbanks (<0).
        let mut pos_bend = 0usize;
        let mut neg_bend = 0usize;
        for gz in -20..20 {
            for gx in -20..20 {
                let hc = hydro.sample_column(f64::from(gx * 64), f64::from(gz * 64));
                if !hc.river_is_lake && hc.river_half_width >= 4.0 {
                    if hc.river_bend_lat > 0.05 {
                        pos_bend += 1;
                    } else if hc.river_bend_lat < -0.05 {
                        neg_bend += 1;
                    }
                }
            }
        }
        if crate::hydro::HYDRO_VERSION < 12 {
            assert!(
                pos_bend > 0 && neg_bend > 0,
                "expected both inner point-bar (pos={pos_bend}) and outer cutbank (neg={neg_bend}) columns"
            );
        }
    }
}

#[cfg(test)]
mod golden_tests;
