// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ethan Poag.
//! Versions of the formula and climate, and the handshake hash over them and the parameters.
//!
//! This module is the single owner of [`FORMULA_VERSION`], [`CLIMATE_VERSION`] and
//! [`EXPECTED_PARAMS_HASH`]. Server and client must both take them from here.

use crate::field::Params;

/// Version of the formula (`field.rs` plus the parameters' meaning). Part of the handshake
/// with [`params_hash`]: a client with another version must not draw its own terrain.
pub const FORMULA_VERSION: u32 = 10;

/// Version of the climate the server's pack builds from the field (`temperature.json`,
/// `vegetation.json`, `vegetation_raw.json`, `desert_fix_weight.json`) and the far view mirrors with
/// [`crate::climate`]. Bump it whenever those change: it is folded into [`params_hash`], so a
/// client with an older climate cannot draw biomes for a newer server. 2 = terrain mix v7.3,
/// 3 = height-threshold jitter on the temperature lapse.
pub const CLIMATE_VERSION: u32 = 3;

/// [`params_hash`] of the default parameters at [`FORMULA_VERSION`] 10 / [`CLIMATE_VERSION`] 3, with the hydro, feather and parity folds.
/// Changing `Params::default` or either version must be a conscious act that changes this.
pub const EXPECTED_PARAMS_HASH: u64 = 0xb46e_fc2e_c01a_783c;

const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

#[inline]
fn fnv(hash: &mut u64, bytes: &[u8]) {
    for b in bytes {
        *hash ^= u64::from(*b);
        *hash = hash.wrapping_mul(FNV_PRIME);
    }
}

/// Stable FNV-1a over [`FORMULA_VERSION`], [`CLIMATE_VERSION`], the hydro, feather and parity module hashes (in that order) and the bit patterns of every
/// parameter, in declaration order. Never contains the seed.
#[must_use]
pub fn params_hash(p: &Params) -> u64 {
    let mut h = FNV_OFFSET;
    fnv(&mut h, &FORMULA_VERSION.to_le_bytes());
    fnv(&mut h, &CLIMATE_VERSION.to_le_bytes());
    fnv(
        &mut h,
        &crate::hydro::default_hydro_params_hash().to_le_bytes(),
    ); // F10: rivers (fold 1)
    fnv(&mut h, &crate::feather::feather_params_hash().to_le_bytes()); // F10: feathering (fold 2)
    fnv(&mut h, &crate::parity::parity_hash().to_le_bytes()); // F10: surface/tree parity (fold 3)
    let mut f = |v: f64| fnv(&mut h, &v.to_bits().to_le_bytes());
    f(p.continent_wavelength);
    f(p.continent_bias);
    f(p.mountain_wavelength);
    f(p.mountain_height);
    p.level_spacing.into_iter().for_each(&mut f);
    p.level_width.into_iter().for_each(&mut f);
    p.level_depth.into_iter().for_each(&mut f);
    p.level_power.into_iter().for_each(&mut f);
    f(p.floor_fraction);
    f(p.warp);
    f(p.detail);
    f(p.crown);
    f(p.origin.0);
    f(p.origin.1);
    f(p.spawn_hold.0);
    f(p.spawn_hold.1);
    f(p.coast_warp.0);
    f(p.coast_warp.1);
    f(p.coast_detail);
    f(p.bend);
    f(p.blend);
    f(p.range_edges.0);
    f(p.range_edges.1);
    f(p.hill_amp);
    f(p.hill_wavelength);
    f(p.upland_amp);
    h
}

/// [`params_hash`] of the default parameters (what the server runs).
#[must_use]
pub fn default_params_hash() -> u64 {
    params_hash(&Params::default())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn params_hash_is_stable_and_sensitive() {
        let a = Params::default();
        assert_eq!(params_hash(&a), params_hash(&a.clone()));
        let mut b = a.clone();
        b.blend += 1.0;
        assert_ne!(params_hash(&a), params_hash(&b));
        // Pinned: changing Params::default or the version must be a conscious act.
        assert_eq!(default_params_hash(), EXPECTED_PARAMS_HASH);
        assert_eq!(EXPECTED_PARAMS_HASH, 0xb46e_fc2e_c01a_783c);
    }
}
