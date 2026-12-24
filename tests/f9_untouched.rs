// SPDX-License-Identifier: MIT
//! Pins Formula 9 output: any drift in the field math shows up here.

use keenis_terrain::{FORMULA_VERSION, KeenisField, default_params_hash};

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
    assert_eq!(grid_hash(), 0x8a88_e411_3cdd_97b4);
}

#[test]
fn f9_versions_pinned() {
    assert_eq!(default_params_hash(), keenis_terrain::EXPECTED_PARAMS_HASH);
    assert_eq!(FORMULA_VERSION, 18);
}
