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
pub mod climate;
pub mod dither;
pub mod feather;
pub mod field;
pub mod freeze;
pub mod hash;
pub mod hydro;
pub mod parity;
pub mod seaweed;
pub mod seeds;
pub mod snow_band;
pub mod snow_tiers;
pub mod strata;
pub mod surface_model;
pub mod surface_rules;
pub mod trees;
pub mod version;

#[cfg(feature = "client-surface")]
pub mod surface;

pub use feather::{EXPECTED_FEATHER_PARAMS_HASH, FEATHER_VERSION, feather_params_hash};
pub use field::{Channel, Column, KeenisField, Params, SEA_LEVEL};
pub use hydro::{
    ColumnDebug, EXPECTED_HYDRO_PARAMS_HASH, HEAD_MIN_ELEV, HEAD_MIN_SEA_DIST, HYDRO_VERSION,
    HydroColumn, HydroHead, HydroMouth, HydroParams, KeenisHydro, NO_WATER,
    default_hydro_params_hash, hydro_params_hash,
};
pub use parity::{EXPECTED_PARITY_HASH, PARITY_VERSION, parity_hash};
pub use version::{
    CLIMATE_VERSION, EXPECTED_PARAMS_HASH, FORMULA_VERSION, default_params_hash, params_hash,
};

#[cfg(test)]
mod tests {
    use super::*;

    /// (x, z) -> height for seed 42069, default params, computed by the field code at the time
    /// the crate was made. Any drift in `field.rs` breaks the build.
    const GOLDEN: &[(f64, f64, f32)] = &[
        (0.0, 0.0, f32::from_bits(0x42bb_001a)),           // 93.5002
        (12224.0, -28224.0, f32::from_bits(0x4281_4d1a)),  // 64.65059
        (100.0, 200.0, f32::from_bits(0x42b9_7040)),       // 92.71924
        (-512.0, 1024.0, f32::from_bits(0x4302_cb8f)),     // 130.79515
        (3000.0, -3000.0, f32::from_bits(0x4499_0eb0)),    // 1224.459
        (-7000.0, 5000.0, f32::from_bits(0x4211_1218)),    // 36.26767
        (15000.0, 15000.0, f32::from_bits(0x4273_a5ce)),   // 60.91192
        (-15000.0, -15000.0, f32::from_bits(0x414d_e5bf)), // 12.86859
        (1.0, 1.0, f32::from_bits(0x42ba_f83d)),           // 93.48484
        (4096.0, 0.0, f32::from_bits(0x443e_355f)),        // 760.8339
        (0.0, -4096.0, f32::from_bits(0x4433_f4e0)),       // 719.8262
        (25000.0, -1000.0, f32::from_bits(0x4479_f8e1)),   // 999.88873
        (-3333.0, 7777.0, f32::from_bits(0x440d_58d4)),    // 565.38794
        (9999.0, -9999.0, f32::from_bits(0x422e_dc72)),    // 43.71528
        (20000.0, 30000.0, f32::from_bits(0x4290_52f4)),   // 72.16202
        (-40000.0, 10000.0, f32::from_bits(0x41b2_92a5)),  // 22.321604
    ];

    /// The field as the re-keyed server builds it: keyed with `terrain_seed(42069)`. Values
    /// computed independently on the server side; the server's `keenis_field_golden_server`
    /// test pinned the same values.
    const GOLDEN_TERRAIN_SEED: &[(f64, f64, f32)] = &[
        (0.0, 0.0, f32::from_bits(0x4284_a784)),        // 66.32718
        (100.0, 200.0, f32::from_bits(0x42b6_56a2)),    // 91.169205
        (-7000.0, 5000.0, f32::from_bits(0x42bd_6746)), // 94.701706
        (3000.0, -3000.0, f32::from_bits(0xc1a3_1f10)), // -20.390167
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
}

#[cfg(test)]
mod golden_tests;
