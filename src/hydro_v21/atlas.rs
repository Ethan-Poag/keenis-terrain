// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ethan Poag.
//! Compact quantized Real-Earth + Galloway-triad coastal delta atlas (`earth_water_atlas.bin`).
//!
//! Format (`KEENATL1`):
//! - 32-byte header: magic (`8B`), version (`u32`), archetype_count (`u32`, 24..=32),
//!   tile_size (`u32`, 192), mip_levels (`u32`, 4), encoding (`u32`, 1 = PackBits-RLE), reserved (`u32`).
//! - Archetype table (`archetype_count * 40` bytes): name (`24B` ASCII), flags (`u32`),
//!   data_offset (`u32`), data_len (`u32`), reserved (`u32`).
//! - Per-archetype payload: for each mip level (`192, 96, 48, 24`) and each channel
//!   (`0 = water_prob [0, 1]`, `1 = rel_elev_m [-4, +4]`, `2 = envelope [0, 1]`),
//!   a `u32` compressed byte length followed by PackBits-RLE bytes decoding to `size * size` `u8`.

use std::sync::OnceLock;

use sha2::{Digest, Sha256};

/// Binary format version of `earth_water_atlas.bin`.
pub const EARTH_ATLAS_VERSION: u32 = 1;

/// Base resolution (mip 0) of each canonical delta archetype tile.
pub const ATLAS_TILE_SIZE: usize = 192;

/// Number of pre-baked mipmap levels per archetype (`192, 96, 48, 24`).
pub const ATLAS_MIP_LEVELS: usize = 4;

const MAGIC: &[u8; 8] = b"KEENATL1";
const HEADER_SIZE: usize = 32;
const TABLE_ENTRY_SIZE: usize = 40;
const ENCODING_RAW: u32 = 0;
const ENCODING_PACKBITS: u32 = 1;

/// Embedded license-audited delta atlas binary (rebuilt via `tools/bake_earth_atlas.py`).
pub const EARTH_ATLAS_BYTES: &[u8] = include_bytes!("earth_water_atlas.bin");

/// SHA-256 digest of the embedded `earth_water_atlas.bin` bytes.
pub fn earth_atlas_hash() -> [u8; 32] {
    static HASH: OnceLock<[u8; 32]> = OnceLock::new();
    *HASH.get_or_init(|| {
        let mut hasher = Sha256::new();
        hasher.update(EARTH_ATLAS_BYTES);
        let digest = hasher.finalize();
        let mut out = [0u8; 32];
        out.copy_from_slice(&digest);
        out
    })
}

/// Deterministic 64-bit hash folded into `hydro_params_hash` and FarView handshakes.
pub fn earth_atlas_hash_u64() -> u64 {
    let h = earth_atlas_hash();
    u64::from_le_bytes([h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7]])
}

#[derive(Clone, Debug)]
struct MipLevel {
    size: usize,
    /// Planar `[water_prob, rel_elev, envelope]` each of length `size * size`.
    channels: [Vec<u8>; 3],
}

#[derive(Clone, Debug)]
struct ArchetypeData {
    name: String,
    flags: u32,
    mips: Vec<MipLevel>,
}

/// Decoded, L3-friendly delta geomorphology atlas with 4-level mipmaps.
pub struct EarthWaterAtlas {
    version: u32,
    tile_size: usize,
    mip_levels: usize,
    archetypes: Vec<ArchetypeData>,
}

fn read_u32_le(bytes: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
}

fn decode_packbits(src: &[u8], expected_len: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(expected_len);
    let mut i = 0usize;
    while i < src.len() && out.len() < expected_len {
        let ctrl = src[i];
        i += 1;
        if ctrl < 128 {
            let lit_len = (ctrl as usize) + 1;
            let end = (i + lit_len).min(src.len());
            out.extend_from_slice(&src[i..end]);
            i = end;
        } else {
            let rep_len = (ctrl as usize) - 128 + 3;
            if i < src.len() {
                let val = src[i];
                i += 1;
                let count = rep_len.min(expected_len - out.len());
                out.resize(out.len() + count, val);
            }
        }
    }
    assert_eq!(
        out.len(),
        expected_len,
        "earth_water_atlas.bin PackBits decode length mismatch"
    );
    out
}

impl EarthWaterAtlas {
    /// Returns the lazily-decoded global singleton atlas.
    pub fn global() -> &'static EarthWaterAtlas {
        static GLOBAL: OnceLock<EarthWaterAtlas> = OnceLock::new();
        GLOBAL.get_or_init(|| Self::from_bytes(EARTH_ATLAS_BYTES))
    }

    /// Parse and decode an atlas from raw `KEENATL1` binary bytes.
    pub fn from_bytes(bytes: &[u8]) -> Self {
        assert!(
            bytes.len() >= HEADER_SIZE,
            "earth_water_atlas.bin truncated header"
        );
        assert_eq!(&bytes[0..8], MAGIC, "earth_water_atlas.bin bad magic");

        let version = read_u32_le(bytes, 8);
        assert_eq!(
            version, EARTH_ATLAS_VERSION,
            "earth_water_atlas.bin version mismatch: got {version}, expected {EARTH_ATLAS_VERSION}"
        );
        let archetype_count = read_u32_le(bytes, 12) as usize;
        let tile_size = read_u32_le(bytes, 16) as usize;
        let mip_levels = read_u32_le(bytes, 20) as usize;
        let encoding = read_u32_le(bytes, 24);

        assert!(
            (24..=32).contains(&archetype_count),
            "earth_water_atlas.bin archetype_count {archetype_count} out of required 24..=32 range"
        );
        assert_eq!(tile_size, ATLAS_TILE_SIZE);
        assert_eq!(mip_levels, ATLAS_MIP_LEVELS);
        assert!(encoding == ENCODING_RAW || encoding == ENCODING_PACKBITS);

        let table_end = HEADER_SIZE + archetype_count * TABLE_ENTRY_SIZE;
        assert!(bytes.len() >= table_end, "earth_water_atlas.bin truncated table");

        let mut archetypes = Vec::with_capacity(archetype_count);
        for idx in 0..archetype_count {
            let entry_off = HEADER_SIZE + idx * TABLE_ENTRY_SIZE;
            let raw_name = &bytes[entry_off..entry_off + 24];
            let nul_pos = raw_name.iter().position(|&b| b == 0).unwrap_or(24);
            let name = String::from_utf8_lossy(&raw_name[..nul_pos]).into_owned();
            let flags = read_u32_le(bytes, entry_off + 24);
            let data_offset = read_u32_le(bytes, entry_off + 28) as usize;
            let data_len = read_u32_le(bytes, entry_off + 32) as usize;

            assert!(
                data_offset + data_len <= bytes.len(),
                "earth_water_atlas.bin payload out of bounds for archetype {idx}"
            );
            let payload = &bytes[data_offset..data_offset + data_len];
            let mut cursor = 0usize;
            let mut mips = Vec::with_capacity(mip_levels);

            for m in 0..mip_levels {
                let sz = tile_size >> m;
                let expected = sz * sz;
                let mut ch_vecs: [Vec<u8>; 3] = [Vec::new(), Vec::new(), Vec::new()];
                for ch in 0..3 {
                    if encoding == ENCODING_PACKBITS {
                        let enc_len = read_u32_le(payload, cursor) as usize;
                        cursor += 4;
                        let slice = &payload[cursor..cursor + enc_len];
                        cursor += enc_len;
                        ch_vecs[ch] = decode_packbits(slice, expected);
                    } else {
                        ch_vecs[ch] = payload[cursor..cursor + expected].to_vec();
                        cursor += expected;
                    }
                }
                mips.push(MipLevel {
                    size: sz,
                    channels: ch_vecs,
                });
            }

            archetypes.push(ArchetypeData { name, flags, mips });
        }

        Self {
            version,
            tile_size,
            mip_levels,
            archetypes,
        }
    }

    /// Format version stored in header.
    #[inline]
    pub fn version(&self) -> u32 {
        self.version
    }

    /// Base tile resolution (192).
    #[inline]
    pub fn tile_size(&self) -> usize {
        self.tile_size
    }

    /// Number of mipmap levels (4).
    #[inline]
    pub fn mip_levels(&self) -> usize {
        self.mip_levels
    }

    /// Number of delta archetypes in the atlas (24..=32).
    #[inline]
    pub fn archetype_count(&self) -> usize {
        self.archetypes.len()
    }

    /// Human-readable ASCII name of archetype `arch`.
    #[inline]
    pub fn archetype_name(&self, arch: usize) -> &str {
        &self.archetypes[arch % self.archetypes.len()].name
    }

    /// Whether archetype `arch` was extracted from real-Earth data (`true`) vs procedural (`false`).
    #[inline]
    pub fn archetype_is_real(&self, arch: usize) -> bool {
        (self.archetypes[arch % self.archetypes.len()].flags & 1) != 0
    }

    /// Galloway geomorphology class (`0=fluvial, 1=tidal, 2=wave, 3=arctic/anastomosing`).
    #[inline]
    pub fn archetype_class(&self, arch: usize) -> u8 {
        ((self.archetypes[arch % self.archetypes.len()].flags >> 1) & 0x7) as u8
    }

    /// Bilinearly sample archetype `arch` at mip level `mip` (`0..4`) in canonical UV `[-1, 1]^2`.
    ///
    /// Returns `[water_prob, rel_elev_m, envelope]`:
    /// - `water_prob` in `[0.0, 1.0]`
    /// - `rel_elev_m` in `[-4.0, +4.0]` meters
    /// - `envelope` in `[0.0, 1.0]`
    ///
    /// Coordinates outside `[-1, 1]^2` smoothly return `[0.0, 0.0, 0.0]`.
    #[inline]
    pub fn sample_mip(&self, arch: usize, mip: usize, u: f32, v: f32) -> [f32; 3] {
        if !(-1.0..=1.0).contains(&u) || !(-1.0..=1.0).contains(&v) {
            return [0.0, 0.0, 0.0];
        }
        let a = &self.archetypes[arch % self.archetypes.len()];
        let m = &a.mips[mip.min(a.mips.len() - 1)];
        let sz = m.size;
        let max_idx = (sz - 1) as f32;

        let fc = ((u + 1.0) * 0.5 * max_idx).clamp(0.0, max_idx);
        let fr = ((v + 1.0) * 0.5 * max_idx).clamp(0.0, max_idx);

        let c0 = fc.floor() as usize;
        let r0 = fr.floor() as usize;
        let c1 = (c0 + 1).min(sz - 1);
        let r1 = (r0 + 1).min(sz - 1);

        let tc = fc - c0 as f32;
        let tr = fr - r0 as f32;

        let w00 = (1.0 - tc) * (1.0 - tr);
        let w10 = tc * (1.0 - tr);
        let w01 = (1.0 - tc) * tr;
        let w11 = tc * tr;

        let i00 = r0 * sz + c0;
        let i10 = r0 * sz + c1;
        let i01 = r1 * sz + c0;
        let i11 = r1 * sz + c1;

        let interp = |ch: usize| -> f32 {
            let data = &m.channels[ch];
            let v00 = data[i00] as f32;
            let v10 = data[i10] as f32;
            let v01 = data[i01] as f32;
            let v11 = data[i11] as f32;
            (v00 * w00 + v10 * w10 + v01 * w01 + v11 * w11) * (1.0 / 255.0)
        };

        let water_prob = interp(0);
        let rel_elev_m = -4.0 + interp(1) * 8.0;
        let envelope = interp(2);
        [water_prob, rel_elev_m, envelope]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn atlas_loads_and_has_valid_header_and_hash() {
        let atlas = EarthWaterAtlas::global();
        assert_eq!(atlas.version(), EARTH_ATLAS_VERSION);
        assert_eq!(atlas.tile_size(), ATLAS_TILE_SIZE);
        assert_eq!(atlas.mip_levels(), ATLAS_MIP_LEVELS);
        assert!(
            (24..=32).contains(&atlas.archetype_count()),
            "archetype count {} not in 24..=32",
            atlas.archetype_count()
        );
        assert!(
            EARTH_ATLAS_BYTES.len() <= 3_500_000,
            "atlas binary {} bytes exceeds 3.5 MB target",
            EARTH_ATLAS_BYTES.len()
        );

        let h1 = earth_atlas_hash();
        let h2 = earth_atlas_hash();
        assert_eq!(h1, h2);
        assert_ne!(h1, [0u8; 32]);
        assert_eq!(
            earth_atlas_hash_u64(),
            u64::from_le_bytes([h1[0], h1[1], h1[2], h1[3], h1[4], h1[5], h1[6], h1[7]])
        );
    }

    #[test]
    fn atlas_sample_mip_bounds_and_ranges() {
        let atlas = EarthWaterAtlas::global();
        for arch in 0..atlas.archetype_count() {
            for mip in 0..atlas.mip_levels() {
                let s = atlas.sample_mip(arch, mip, 0.0, 0.0);
                assert!((0.0..=1.0).contains(&s[0]), "water_prob out of range: {}", s[0]);
                assert!((-4.0..=4.0).contains(&s[1]), "rel_elev out of range: {}", s[1]);
                assert!((0.0..=1.0).contains(&s[2]), "envelope out of range: {}", s[2]);
            }
            // Out-of-bounds must cleanly return zeros
            assert_eq!(atlas.sample_mip(arch, 0, -1.2, 0.0), [0.0, 0.0, 0.0]);
            assert_eq!(atlas.sample_mip(arch, 0, 0.0, 1.2), [0.0, 0.0, 0.0]);
            // Corners of canonical tile must have ~0 envelope (no rectangular box edge!)
            for &(cu, cv) in &[(-1.0f32, -1.0f32), (1.0, -1.0), (-1.0, 1.0), (1.0, 1.0)] {
                let s = atlas.sample_mip(arch, 0, cu, cv);
                assert!(
                    s[2] < 0.02,
                    "archetype {} ({}) has non-zero corner envelope {} at ({cu},{cv})",
                    arch,
                    atlas.archetype_name(arch),
                    s[2]
                );
            }
        }
    }
}
