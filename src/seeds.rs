// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ethan Poag. Keenis terrain v7 one-way sub-seeds (see keenis/LICENSE).
//! One-way sub-seeds for the Keenis terrain and climate noise.
//!
//! The world seed never keys the terrain directly. Each stream gets a sub-seed that is the
//! first 8 bytes (little-endian) of SHA-256(label || 0x00 || key), so a sub-seed cannot be
//! turned back into its key. A world uses a per-world 32-byte secret as the key, so the world
//! seed alone cannot reproduce the terrain. The secret is never logged or put in an error
//! message. Creating and storing the secret is the server's job and is not part of this crate.

use sha2::{Digest, Sha256};

pub const TERRAIN_LABEL: &str = "keenis-terrain/v1";
pub const CLIMATE_LABEL: &str = "keenis-climate/v1";

fn derive_from_bytes(label: &str, key: &[u8]) -> u64 {
    let mut hasher = Sha256::new();
    hasher.update(label.as_bytes());
    hasher.update([0u8]);
    hasher.update(key);
    let digest = hasher.finalize();
    let mut first = [0u8; 8];
    first.copy_from_slice(&digest[..8]);
    u64::from_le_bytes(first)
}

#[must_use]
pub fn derive(world_seed: u64, label: &str) -> u64 {
    derive_from_bytes(label, &world_seed.to_le_bytes())
}

/// Like [`self::derive`], but keyed by a per-world 32-byte secret instead of the world seed.
#[must_use]
pub fn derive_from_secret(secret: &[u8; 32], label: &str) -> u64 {
    derive_from_bytes(label, secret)
}

/// Seed of the macro height field and the terrain noises.
#[must_use]
pub fn terrain_seed(world_seed: u64) -> u64 {
    derive(world_seed, TERRAIN_LABEL)
}

/// Seed of the temperature and vegetation noises.
#[must_use]
pub fn climate_seed(world_seed: u64) -> u64 {
    derive(world_seed, CLIMATE_LABEL)
}

/// Terrain sub-seed of a world secret.
#[must_use]
pub fn terrain_seed_from_secret(secret: &[u8; 32]) -> u64 {
    derive_from_secret(secret, TERRAIN_LABEL)
}

/// Climate sub-seed of a world secret.
#[must_use]
pub fn climate_seed_from_secret(secret: &[u8; 32]) -> u64 {
    derive_from_secret(secret, CLIMATE_LABEL)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn derive_is_pinned() {
        assert_eq!(derive(42069, TERRAIN_LABEL), 6_430_322_558_128_356_409);
        assert_eq!(derive(42069, CLIMATE_LABEL), 5_566_324_133_437_093_248);
        assert_eq!(derive(0, TERRAIN_LABEL), 17_540_818_507_258_544_111);
        assert_eq!(derive(0, CLIMATE_LABEL), 6_310_210_528_545_006_765);
        assert_eq!(terrain_seed(42069), 0x593d_184c_1c6b_fc39);
        assert_eq!(climate_seed(42069), 0x4d3f_8e4e_c633_b580);
    }

    /// Test pattern only (bytes 0..32), never a real world secret.
    #[test]
    fn derive_from_secret_is_pinned() {
        let secret: [u8; 32] = std::array::from_fn(|i| u8::try_from(i).unwrap_or(0));
        assert_eq!(
            derive_from_secret(&secret, TERRAIN_LABEL),
            0xda48_d1cf_d236_9d86
        );
        assert_eq!(
            derive_from_secret(&secret, CLIMATE_LABEL),
            0x0f67_a9a0_4832_beb5
        );
        assert_eq!(
            terrain_seed_from_secret(&secret),
            derive_from_secret(&secret, TERRAIN_LABEL)
        );
        assert_eq!(
            climate_seed_from_secret(&secret),
            derive_from_secret(&secret, CLIMATE_LABEL)
        );
    }
}
