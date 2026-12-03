// SPDX-License-Identifier: MIT
//! Feathering is additive: Formula 9 output and the version pins must not move.

use keenis_terrain::feather::{FEATHER_RADIUS, FEATHER_VERSION, feather_params_hash};
use keenis_terrain::{
    EXPECTED_FEATHER_PARAMS_HASH, EXPECTED_PARAMS_HASH, FORMULA_VERSION, KeenisField,
    default_params_hash,
};

/// FNV-1a over the little-endian bits of all nine `Column` fields, 256x256 grid, z outer.
fn grid_hash() -> u64 {
    let f = KeenisField::new(42069);
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for z in 0..256 {
        for x in 0..256 {
            let c = f.sample_column(f64::from(x), f64::from(z));
            for v in [
                c.height,
                c.continents,
                c.erosion,
                c.ridges,
                c.mountain,
                c.coast,
                c.river_distance,
                c.river_bed,
                c.valley_position,
            ] {
                for b in v.to_bits().to_le_bytes() {
                    h = (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3);
                }
            }
        }
    }
    h
}

#[test]
fn f9_grid_hash_pinned() {
    assert_eq!(grid_hash(), 0xba6d_54fa_1dd9_712a);
}

#[test]
fn f9_versions_unchanged_by_feather() {
    assert_eq!(default_params_hash(), 0x9b5b_9d48_98cf_3bc7);
    assert_eq!(EXPECTED_PARAMS_HASH, 0x9b5b_9d48_98cf_3bc7);
    assert_eq!(FORMULA_VERSION, 10);
}

#[test]
fn feather_pins() {
    assert_eq!(FEATHER_VERSION, 1);
    assert_eq!(FEATHER_RADIUS, 3);
    assert_eq!(feather_params_hash(), EXPECTED_FEATHER_PARAMS_HASH);
}
