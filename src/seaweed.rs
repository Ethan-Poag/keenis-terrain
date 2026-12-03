// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ethan Poag.
//! Seagrass and kelp on shallow sea floors: a pure function of the position, the floor block
//! and the biome, patchy through a low-frequency noise. Server and far view agree on where the
//! weed grows.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::cast_lossless,
    clippy::cast_possible_wrap
)]

use crate::blocks::{Biome, Block};
use crate::hash::{fbm2, hash3, unit};
use crate::surface_rules::SurfaceRules;

pub const SALT_WEED_PATCH: u64 = 0x2000;
pub const SALT_KELP: u64 = 0x2010;
pub const SALT_KELP_HEIGHT: u64 = 0x2011;
pub const SALT_SEAGRASS: u64 = 0x2012;
pub const SALT_TALL: u64 = 0x2013;

/// What grows on a sea floor block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Seaweed {
    Seagrass,
    TallSeagrass,
    Kelp { height: u8 },
}

/// Per-biome-group weed chances.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WeedParams {
    /// Base chance of seagrass (doubled at the thickest patches).
    pub seagrass: f32,
    /// Chance a seagrass is the tall kind (needs depth 2).
    pub tall: f32,
    /// Base chance of kelp, 0 for none (needs depth 3).
    pub kelp: f32,
}

const fn wp(seagrass: f32, tall: f32, kelp: f32) -> WeedParams {
    WeedParams {
        seagrass,
        tall,
        kelp,
    }
}

/// The weed parameters of a biome, `None` where nothing grows.
#[must_use]
pub const fn weed_params(biome: Biome) -> Option<WeedParams> {
    Some(match biome {
        Biome::WarmOcean => wp(0.30, 0.3, 0.0),
        Biome::LukewarmOcean | Biome::DeepLukewarmOcean => wp(0.25, 0.3, 0.06),
        Biome::Ocean | Biome::DeepOcean => wp(0.15, 0.4, 0.10),
        Biome::ColdOcean | Biome::DeepColdOcean => wp(0.10, 0.4, 0.12),
        Biome::FrozenOcean | Biome::DeepFrozenOcean => wp(0.03, 0.4, 0.0),
        Biome::River | Biome::FrozenRiver => wp(0.12, 0.4, 0.0),
        Biome::Swamp | Biome::MangroveSwamp => wp(0.10, 0.6, 0.0),
        _ => return None,
    })
}

const fn grows_on(floor: Block) -> bool {
    matches!(
        floor,
        Block::Sand
            | Block::Gravel
            | Block::Dirt
            | Block::Clay
            | Block::Mud
            | Block::Stone
            | Block::Andesite
            | Block::Diorite
            | Block::Granite
            | Block::Tuff
            | Block::GrassBlock
            | Block::Sandstone
            | Block::CoarseDirt
    )
}

/// The weed on the sea floor `floor` of column (`x`, `z`), with `water_depth` water blocks
/// above it.
#[must_use]
pub fn seaweed(
    rules: &SurfaceRules,
    x: i32,
    z: i32,
    floor: Block,
    water_depth: i32,
    biome: Biome,
) -> Option<Seaweed> {
    if water_depth < 1 || !grows_on(floor) {
        return None;
    }
    let p = weed_params(biome)?;
    let seed = rules.seed();
    let m = (0.5 + fbm2(seed, SALT_WEED_PATCH, x, z, -4, 2, 1.0)).clamp(0.0, 1.0);
    let roll = |salt| unit(hash3(seed, salt, x, 0, z));
    if p.kelp > 0.0 && water_depth >= 3 && roll(SALT_KELP) < p.kelp * 2.0 * m {
        let cap = (water_depth - 1).min(255) as u8;
        let height = (1 + (roll(SALT_KELP_HEIGHT) * 10.0) as u8).min(cap);
        return Some(Seaweed::Kelp { height });
    }
    if roll(SALT_SEAGRASS) < p.seagrass * 2.0 * m {
        return Some(if water_depth >= 2 && roll(SALT_TALL) < p.tall {
            Seaweed::TallSeagrass
        } else {
            Seaweed::Seagrass
        });
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rules_of_thumb() {
        let r = SurfaceRules::new(42069);
        assert_eq!(seaweed(&r, 1, 1, Block::Sand, 0, Biome::Ocean), None);
        assert_eq!(seaweed(&r, 1, 1, Block::Dirt, 5, Biome::Plains), None);
        assert_eq!(seaweed(&r, 1, 1, Block::Water, 5, Biome::Ocean), None);
        let mut kelp = 0;
        let mut grass = 0;
        let mut tall = 0;
        for x in 0..200 {
            for z in 0..200 {
                match seaweed(&r, x, z, Block::Sand, 6, Biome::ColdOcean) {
                    Some(Seaweed::Kelp { height }) => {
                        assert!((1..=5).contains(&height));
                        kelp += 1;
                    }
                    Some(Seaweed::TallSeagrass) => tall += 1,
                    Some(Seaweed::Seagrass) => grass += 1,
                    None => {}
                }
                // Depth 1: no kelp, no tall.
                assert!(matches!(
                    seaweed(&r, x, z, Block::Sand, 1, Biome::ColdOcean),
                    None | Some(Seaweed::Seagrass)
                ));
                // Warm ocean never grows kelp.
                assert!(!matches!(
                    seaweed(&r, x, z, Block::Sand, 6, Biome::WarmOcean),
                    Some(Seaweed::Kelp { .. })
                ));
            }
        }
        assert!(kelp > 1000 && kelp < 8000, "{kelp}");
        assert!(grass > 0 && tall > 0);
    }
}
