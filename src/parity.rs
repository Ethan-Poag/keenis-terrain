// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ethan Poag.
//! The parity version and hash: a fingerprint of every table and constant behind the shared
//! surface, strata, seaweed and tree rules.
//!
//! Server and client compare [`parity_hash`] (next to the params hash) so a client with other
//! parity rules does not draw its own far terrain. It is folded into
//! [`crate::params_hash`] (fold 3, after hydro and feather) since Formula 10.

#![allow(clippy::cast_possible_truncation, clippy::too_many_lines)]

use crate::blocks::{Biome, Block};
use crate::hash::{NOISE_SCALE, det_sin};
use crate::seaweed::weed_params;
use crate::seaweed::{SALT_KELP, SALT_KELP_HEIGHT, SALT_SEAGRASS, SALT_TALL, SALT_WEED_PATCH};
use crate::snow_band as sb;
use crate::strata::{CORE, COVER, STRATA};
use crate::surface_rules as sr;
use crate::trees::{MAX_TREE_SLOPE, NARROW_MAX_WIDTH, TREE_GRID, TreeKind, biome_mix};

/// Version of the parity rules (surface rules, strata, seaweed, trees). Bump on any change.
/// 2 = eroded-slope snow band + continuous lowland-to-mountain cliff rock strata + jittered bands.
/// 3 = aspect-based snowlines, wind-scoured ridges, concave gully/cirque snow accumulation,
///     alpine meadow->tundra->scree->cliff transitions, forest floor variation, river gravel/cobble bars.
/// 4 = Swarm v17 Phase 1 surface realism, multiscale snow, concave talus, coastal/delta polish.
pub const PARITY_VERSION: u32 = 5;

/// [`parity_hash`] at [`PARITY_VERSION`] 4. Changing any parity rule must be a conscious act
/// that changes this.
pub const EXPECTED_PARITY_HASH: u64 = 0xdc33_219d_50ba_f452;

const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

struct Fnv(u64);

impl Fnv {
    fn bytes(&mut self, bytes: &[u8]) {
        for b in bytes {
            self.0 ^= u64::from(*b);
            self.0 = self.0.wrapping_mul(FNV_PRIME);
        }
    }
    fn str(&mut self, s: &str) {
        self.u32(s.len() as u32);
        self.bytes(s.as_bytes());
    }
    fn u32(&mut self, v: u32) {
        self.bytes(&v.to_le_bytes());
    }
    fn i32(&mut self, v: i32) {
        self.bytes(&v.to_le_bytes());
    }
    fn u64(&mut self, v: u64) {
        self.bytes(&v.to_le_bytes());
    }
    fn f32(&mut self, v: f32) {
        self.u32(v.to_bits());
    }
}

/// Stable FNV-1a over [`PARITY_VERSION`], every block and biome name, every biome's tree mix,
/// the thresholds, noise settings, strata tables, seaweed and vein/disk parameters and the band
/// table generator version. Never contains a seed.
#[must_use]
pub fn parity_hash() -> u64 {
    let mut h = Fnv(FNV_OFFSET);
    h.u32(PARITY_VERSION);
    h.u32(Block::ALL.len() as u32);
    for b in Block::ALL {
        h.str(b.name());
    }
    h.u32(Biome::ALL.len() as u32);
    for b in Biome::ALL {
        h.str(b.name());
    }

    // Trees.
    h.i32(TREE_GRID);
    h.i32(NARROW_MAX_WIDTH);
    h.f32(MAX_TREE_SLOPE);
    for k in TreeKind::ALL {
        h.str(k.leaves_name());
        h.str(k.log_name());
        h.i32(k.canopy_height());
        h.i32(k.footprint().0);
        h.u32(u32::from(k.footprint().1));
        h.u32(u32::from(k.has_alt()) | u32::from(k.has_fallen()) << 1);
    }
    for b in Biome::ALL {
        match biome_mix(b) {
            None => h.u32(0),
            Some(m) => {
                h.u32(1);
                h.u32(m.primary as u32);
                h.u32(m.secondary.map_or(0, |s| s as u32 + 1));
                h.f32(m.secondary_frac);
                h.f32(m.density);
                h.f32(m.alt_frac);
                h.f32(m.fallen_frac);
                h.i32(m.max_water);
            }
        }
    }

    // Thresholds and heights.
    h.u32(sr::RELIEF_VERSION);
    for v in [
        sr::LEDGE_D2,
        sr::VEG_D4,
        sr::VEG_LOW_D4,
        sr::ROCK_D4,
        sr::STEEP_DROP,
    ] {
        h.i32(v);
    }
    h.f32(sr::FIELD_FACTOR);
    h.f32(sr::FIELD_STEEP);
    for v in [
        sr::ROCK_FROM,
        sr::ROCK_LOW,
        sr::ALPINE_TUNDRA_Y,
        sr::VEG_TOP,
        sr::SNOW_FULL,
        sr::LOWLAND_CLIFF_Y,
        sr::LOWLAND_CLIFF_D4,
        sr::CLIFF_TRANSITION_SPAN,
    ] {
        h.i32(v);
    }
    h.f32(sr::ROCK_JITTER_SURF);
    for v in [
        sb::SNOW_LINE,
        sb::SNOW_FULL,
        sb::SNOW_GENTLE_SLOPE,
        sb::STEEP_SLOPE,
        sb::STEEP_SLOPE_HIGH,
        sb::STEEP_HIGH_Y,
        sb::SNOWLINE_NOISE_AMP,
        sb::ASPECT_SNOWLINE_SHIFT,
        sb::ASPECT_STEEP_BONUS,
        sb::RIDGE_CURV_START,
        sb::RIDGE_CURV_BARE,
        sb::RIDGE_SCOUR_SHIFT,
        sb::GULLY_CURV_CAP,
        sb::GULLY_SNOW_SHIFT,
        sb::GULLY_STEEP_BONUS,
        sb::STEEP_SLOPE_MAX,
    ] {
        h.f32(v);
    }

    // Noises and salts.
    h.f32(NOISE_SCALE);
    h.f32(det_sin(0.7));
    h.u64(sr::SURFACE_LABEL);
    for s in sr::NOISES {
        h.u64(s.salt);
        h.i32(s.base_octave);
        h.u32(s.octaves);
        h.f32(s.amp);
    }
    for s in [
        sr::SALT_RUN,
        sr::SALT_VEIN,
        sr::SALT_DISK,
        sr::SALT_BAND_GEN,
        SALT_WEED_PATCH,
        SALT_KELP,
        SALT_KELP_HEIGHT,
        SALT_SEAGRASS,
        SALT_TALL,
    ] {
        h.u64(s);
    }

    // Strata.
    h.u64(STRATA.salt);
    for v in [
        STRATA.region_scale,
        STRATA.fold_wavelength,
        STRATA.fold_amplitude,
        STRATA.warp_scale,
        STRATA.warp_amplitude,
        STRATA.thickness_variation,
        STRATA.core_cover_low,
        STRATA.core_cover_high,
        STRATA.core_surface_low,
        STRATA.core_surface_high,
        STRATA.foliation_dip,
    ] {
        h.f32(v);
    }
    for table in [COVER, CORE] {
        h.u32(table.len() as u32);
        for &(b, t) in table {
            h.str(b.name());
            h.f32(t);
        }
    }

    // Seaweed.
    for b in Biome::ALL {
        match weed_params(b) {
            None => h.u32(0),
            Some(p) => {
                h.u32(1);
                h.f32(p.seagrass);
                h.f32(p.tall);
                h.f32(p.kelp);
            }
        }
    }

    // Veins, disks and bands.
    h.f32(sr::VEIN_PRESENCE);
    h.i32(sr::VEIN_CELL);
    for (b, w) in sr::VEIN_KINDS {
        h.str(b.name());
        h.u32(w);
    }
    h.f32(sr::VEIN_RADIUS.0);
    h.f32(sr::VEIN_RADIUS.1);
    h.f32(sr::DISK_PRESENCE);
    h.i32(sr::DISK_CELL);
    for (lo, hi) in sr::DISK_RADII {
        h.i32(lo);
        h.i32(hi);
    }
    for b in Biome::ALL {
        match sr::disk_weights(b) {
            None => h.u32(0),
            Some(w) => w.into_iter().for_each(|v| h.u32(v + 1)),
        }
    }
    h.u32(sr::BAND_GEN_VERSION);
    h.u32(sr::BAND_LEN as u32);
    h.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parity_hash_is_pinned_and_stable() {
        assert_eq!(parity_hash(), parity_hash());
        assert_eq!(parity_hash(), EXPECTED_PARITY_HASH);
        assert_eq!(PARITY_VERSION, 5);
    }

    #[test]
    fn parity_hash_is_an_input_to_the_params_hash() {
        assert_eq!(crate::default_params_hash(), crate::EXPECTED_PARAMS_HASH);
        assert_ne!(parity_hash(), crate::EXPECTED_PARAMS_HASH);
    }
}
