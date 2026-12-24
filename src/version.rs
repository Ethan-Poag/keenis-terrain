// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ethan Poag.
//! Versions of the formula and climate, and the handshake hash over them and the parameters.
//!
//! This module is the single owner of [`FORMULA_VERSION`], [`CLIMATE_VERSION`] and
//! [`EXPECTED_PARAMS_HASH`]. Server and client must both take them from here.

use crate::field::Params;

/// Version of the formula (`field.rs` plus the parameters' meaning). Part of the handshake
/// with [`params_hash`]: a client with another version must not draw its own terrain.
/// 12 = Gate 2/3 INT8 erosion CNN residual pass (`erosion_cnn`).
/// 13 = Softened Piedmont v8 (`field.rs`) + 2-Stage INT8 Cascade (`MesoNet @ 16b` + Uniform Cubic B-spline + `FineNet v2 @ 4b`).
/// 14 = Swarm v14 terrain synthesis (macro-geology v9, coastal bluffs/dunes, Hermite meandering,
///      continuous waterfalls, organic lakes/estuaries, 2D EDT hydro_safety, 19x19 B-spline 4b->1b,
///      eroded-slope surface & snowline painting).
/// 15 = Swarm v15 terrain synthesis (distributary deltas + C1 coastal flats/bathymetry + delta biomes,
///      unified 4-band post-CNN 1b micro-relief + aligned cliff strata, waterfall gorge & plunge-pool
///      polish, alpine cirques/U-troughs, canyons/plateaus/dry-washes, aspect/ridge/gully snow &
///      alpine progression, SIMD/TLS chunkgen perf).
/// 16 = Swarm v15 Wave 2.5 synthesis (Wave-1 + coastal headlands/coves/terraces/barrier-islands/
///      sea-stacks, alpine cirque tarns/paternoster stepped lakes/wetland bogs, karst sinkholes/
///      cliff alcoves/3D overhang hooks).
/// 17 = Swarm v17 Phase 1 synthesis (v16 + v17 Spec A/B/C lithology/cirques/fjords/hydro-perch,
///      mega-delta/marsh distributaries, walking-scale surface/snow/micro-relief, karst fold 5).
pub const FORMULA_VERSION: u32 = 18;

/// Version of the climate the server's pack builds from the field (`temperature.json`,
/// `vegetation.json`, `vegetation_raw.json`, `desert_fix_weight.json`) and the far view mirrors with
/// [`crate::climate`]. Bump it whenever those change: it is folded into [`params_hash`], so a
/// client with an older climate cannot draw biomes for a newer server. 2 = terrain mix v7.3,
/// 3 = height-threshold jitter on the temperature lapse.
pub const CLIMATE_VERSION: u32 = 3;

/// [`params_hash`] of the default parameters at [`FORMULA_VERSION`] 18 (Formula 18 land unchanged) /
/// [`CLIMATE_VERSION`] 3, with the hydro (`HYDRO_VERSION` 13 — Keenis Hydro v2.2 / Phase 4 river
/// rewrite + Earth atlas hash fold), feather, parity (`PARITY_VERSION` 4), erosion CNN
/// (`EROSION_CNN_VERSION` 5), and karst (`KARST_VERSION` 1) folds.
/// Changing `Params::default` or either version must be a conscious act that changes this.
/// Updated solely due to `HYDRO_VERSION` 12 -> 13 bump (F18 land untouched).
pub const EXPECTED_PARAMS_HASH: u64 = 0x1eff_b839_75ee_3e32;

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
    fnv(&mut h, &crate::erosion_cnn::erosion_cnn_hash().to_le_bytes()); // F12: INT8 erosion CNN (fold 4)
    fnv(
        &mut h,
        &crate::karst::karst_params_hash(&crate::karst::KarstParams::default()).to_le_bytes(),
    ); // F17: 3D karst (fold 5)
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
    // Formula 11: mountain forms.
    f(p.form_wavelength);
    f(p.form_power);
    f(p.form_arete.0);
    f(p.form_arete.1);
    f(p.form_horn.0);
    f(p.form_horn.1);
    p.form_mesa.into_iter().for_each(&mut f);
    f(p.form_terrace.0);
    f(p.form_terrace.1);
    f(p.form_badlands.0);
    f(p.form_badlands.1);
    f(p.form_fade.0);
    f(p.form_fade.1);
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
        assert_eq!(EXPECTED_PARAMS_HASH, 0x1eff_b839_75ee_3e32);
    }
}
