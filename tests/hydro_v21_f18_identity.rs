// SPDX-License-Identifier: MIT
//! Quality Gate 1: F18 Upland Identity & RC `5e23593` Golden Hash Gate.
//!
//! Verifies across 4 world seeds (`42069`, `1337`, `99999`, `20261213`) and 24 diverse
//! upland/alpine/foothill/coastal regions (24 × 16×16 chunks = 6,144 chunks):
//!   1. `KeenisField` heights & `SurfaceRules` top blocks match the immutable RC `5e23593`
//!      golden FNV-1a hashes bit-for-bit (0-ULP parity).
//!   2. `KeenisHydro` leaves every dry upland column outside the water-affected mask
//!      **byte-identical** (`to_bits()`) to `KeenisField`.
//!   3. Prints a full coverage report: total chunks tested, share (%) of dry upland chunks
//!      that are 100% bit-identical, and share (%) touched by water.
//!
//! Run with:
//!   `cargo test --release --test hydro_v21_f18_identity -- --nocapture`

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::float_cmp,
    clippy::too_many_lines
)]

use keenis_terrain::blocks::Biome;
use keenis_terrain::hydro::NO_LEVEL;
use keenis_terrain::seeds::terrain_seed;
use keenis_terrain::surface_rules::{Relief, SurfaceRules, TopInput};
use keenis_terrain::{
    FORMULA_VERSION, HYDRO_VERSION, HydroColumn, KeenisField, KeenisHydro, SEA_LEVEL,
};

const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

/// Number of chunks along each axis of every test region (16×16 chunks = 256×256 blocks).
const REGION_CHUNKS: i32 = 16;
const REGION_BLOCKS: i32 = REGION_CHUNKS * 16;

#[derive(Clone, Copy, Debug)]
struct RegionSpec {
    name: &'static str,
    world_seed: u64,
    /// Origin chunk X (block X = `cx0 * 16`).
    cx0: i32,
    /// Origin chunk Z (block Z = `cz0 * 16`).
    cz0: i32,
    /// Immutable RC `5e23593` FNV-1a hash of `KeenisField::sample_column(x, z).height.to_bits()`
    /// across all 256×256 blocks (z outer, x inner) using `terrain_seed(world_seed)`.
    rc_field_hash: u64,
    /// Immutable RC `5e23593` FNV-1a hash of `SurfaceRules::top_block` sampled every 4 blocks
    /// (64×64 = 4,096 columns, 16 per chunk) using `terrain_seed(world_seed)`.
    rc_surface_hash: u64,
}

/// 24 regions × 16×16 chunks = 6,144 chunks across 4 world seeds (`42069`, `1337`, `99999`, `20261213`).
/// Golden hashes captured directly from RC `5e23593` (`r3/terrain`, 0-ULP F18 parity).
const REGIONS: &[RegionSpec] = &[
    // Seed 42069 (Keenis primary world seed)
    RegionSpec { name: "s42069_spawn_upland",   world_seed: 42069,    cx0: 0,    cz0: 0,    rc_field_hash: 0x6353_58b2_a1a0_e9f8, rc_surface_hash: 0x9237_9076_721d_f6a3 }, // h=[66.1, 85.5, 102.5]
    RegionSpec { name: "s42069_river_valley",   world_seed: 42069,    cx0: -96,  cz0: 24,   rc_field_hash: 0x26e2_f45a_49fa_4013, rc_surface_hash: 0x7bef_daf3_8dc0_a3e5 }, // h=[91.2, 108.9, 129.4]
    RegionSpec { name: "s42069_foothill_sw",    world_seed: 42069,    cx0: -32,  cz0: 64,   rc_field_hash: 0x0a34_a910_5520_27eb, rc_surface_hash: 0x0f15_d168_f3cc_d1a3 }, // h=[133.8, 183.8, 228.5]
    RegionSpec { name: "s42069_upland_west",    world_seed: 42069,    cx0: -448, cz0: 320,  rc_field_hash: 0xcc3c_f5ee_79a0_a374, rc_surface_hash: 0xf7cf_42c9_2778_e803 }, // h=[102.7, 106.1, 108.6]
    RegionSpec { name: "s42069_high_upland",    world_seed: 42069,    cx0: -156, cz0: 112,  rc_field_hash: 0xf7e6_8471_5da2_c047, rc_surface_hash: 0x28e1_6d60_1800_55c3 }, // h=[97.6, 130.3, 151.7]
    RegionSpec { name: "s42069_coastal_est",    world_seed: 42069,    cx0: 556,  cz0: -38,  rc_field_hash: 0x0f0a_d921_ef43_a6c1, rc_surface_hash: 0x8bec_ba4f_80bb_f3a5 }, // h=[34.7, 36.7, 51.3]
    // Seed 1337
    RegionSpec { name: "s1337_origin",          world_seed: 1337,     cx0: 0,    cz0: 0,    rc_field_hash: 0xfe68_0545_1c5d_845d, rc_surface_hash: 0xcbb2_cfe0_56d3_6089 }, // h=[49.5, 60.0, 85.5]
    RegionSpec { name: "s1337_ne_shelf",        world_seed: 1337,     cx0: 128,  cz0: -128, rc_field_hash: 0x50ed_fd9d_3254_ab21, rc_surface_hash: 0xb938_bfb0_ba3b_f916 }, // h=[6.5, 10.0, 53.0]
    RegionSpec { name: "s1337_sw_basin",        world_seed: 1337,     cx0: -160, cz0: 128,  rc_field_hash: 0xb1a0_3c4c_6d7a_ad2f, rc_surface_hash: 0x2e03_c042_331d_4aef }, // h=[47.5, 50.5, 53.9]
    RegionSpec { name: "s1337_se_plain",        world_seed: 1337,     cx0: 256,  cz0: 256,  rc_field_hash: 0x1b94_0bc3_4558_2648, rc_surface_hash: 0x60af_fd9b_8ad9_2665 }, // h=[79.1, 92.5, 108.0]
    RegionSpec { name: "s1337_se_upland",       world_seed: 1337,     cx0: 320,  cz0: 320,  rc_field_hash: 0x2fd9_e0ec_0073_fb41, rc_surface_hash: 0xe7e9_3a1c_7cc0_48fe }, // h=[82.6, 101.6, 130.5]
    RegionSpec { name: "s1337_east_coast",      world_seed: 1337,     cx0: 384,  cz0: -64,  rc_field_hash: 0x20b3_3f0b_9b44_35dc, rc_surface_hash: 0xb1bb_80d2_3f4a_f7c1 }, // h=[15.4, 17.2, 21.5]
    // Seed 99999
    RegionSpec { name: "s99999_origin",         world_seed: 99999,    cx0: 0,    cz0: 0,    rc_field_hash: 0x9e22_0c54_2970_7f45, rc_surface_hash: 0xc189_fda1_f4c5_c130 }, // h=[22.7, 30.7, 92.8]
    RegionSpec { name: "s99999_ne_upland",      world_seed: 99999,    cx0: 160,  cz0: -160, rc_field_hash: 0x8c35_e512_f2d0_5c65, rc_surface_hash: 0x1835_573f_f1c2_a327 }, // h=[58.8, 71.6, 94.0]
    RegionSpec { name: "s99999_sw_valley",      world_seed: 99999,    cx0: -128, cz0: 192,  rc_field_hash: 0xc131_d820_3380_f663, rc_surface_hash: 0x7afc_0ba3_267c_209d }, // h=[52.0, 53.0, 53.8]
    RegionSpec { name: "s99999_se_alpine",      world_seed: 99999,    cx0: 320,  cz0: 128,  rc_field_hash: 0xa0dd_9990_ffe4_9c9f, rc_surface_hash: 0x0e09_a691_2f43_c281 }, // h=[218.7, 224.0, 230.4]
    RegionSpec { name: "s99999_nw_coast",       world_seed: 99999,    cx0: -320, cz0: -128, rc_field_hash: 0x5d4e_620e_e5ad_6b2e, rc_surface_hash: 0x5a11_0b86_ed13_bcc0 }, // h=[50.2, 55.2, 83.7]
    RegionSpec { name: "s99999_north_shelf",    world_seed: 99999,    cx0: 64,   cz0: -320, rc_field_hash: 0x19d2_300a_44aa_9f58, rc_surface_hash: 0xebd1_751e_678a_3654 }, // h=[29.0, 29.9, 31.0]
    // Seed 20261213
    RegionSpec { name: "s20261213_upland_a",    world_seed: 20261213, cx0: 256,  cz0: -192, rc_field_hash: 0x4453_2982_85cd_f20b, rc_surface_hash: 0xcfa6_3695_18c6_b9c5 }, // h=[103.0, 137.3, 162.9]
    RegionSpec { name: "s20261213_upland_b",    world_seed: 20261213, cx0: -192, cz0: 256,  rc_field_hash: 0x07fe_58f2_5f01_930a, rc_surface_hash: 0x3c17_8128_0b8a_1969 }, // h=[68.0, 75.7, 83.2]
    RegionSpec { name: "s20261213_se_shelf",    world_seed: 20261213, cx0: 192,  cz0: 128,  rc_field_hash: 0x991b_c9aa_9f59_4507, rc_surface_hash: 0x0045_0c9d_d478_cde4 }, // h=[-14.6, -12.2, -8.4]
    RegionSpec { name: "s20261213_ne_alpine",   world_seed: 20261213, cx0: 320,  cz0: -256, rc_field_hash: 0x82c7_d23f_569a_bcc4, rc_surface_hash: 0x8b51_7cf2_e53f_324a }, // h=[266.6, 282.3, 294.4]
    RegionSpec { name: "s20261213_sw_plain",    world_seed: 20261213, cx0: -256, cz0: 320,  rc_field_hash: 0x7fb3_90dd_f3f7_3f56, rc_surface_hash: 0xf0c4_8819_4eea_5ac3 }, // h=[116.7, 119.4, 122.1]
    RegionSpec { name: "s20261213_south_coast", world_seed: 20261213, cx0: 128,  cz0: 384,  rc_field_hash: 0x7ccd_288c_cbed_b82d, rc_surface_hash: 0xe1a7_975b_4581_7b52 }, // h=[16.5, 19.0, 21.5]
];

#[inline]
fn fnv_bytes(h: &mut u64, bytes: &[u8]) {
    for &b in bytes {
        *h = (*h ^ u64::from(b)).wrapping_mul(FNV_PRIME);
    }
}

/// Deterministic biome choice from F18 field attributes so `SurfaceRules::top_block`
/// exercises plains, beach, ocean, stony peaks, and snowy slopes without needing a full
/// Pumpkin datapack runtime.
fn proxy_biome(height: f32, mountain: f32) -> Biome {
    if height < SEA_LEVEL as f32 - 1.0 {
        Biome::Ocean
    } else if height <= SEA_LEVEL as f32 + 2.0 {
        Biome::Beach
    } else if height > 180.0 {
        Biome::SnowySlopes
    } else if mountain > 0.35 {
        Biome::StonyPeaks
    } else {
        Biome::Plains
    }
}

fn compute_region_hashes(spec: &RegionSpec) -> (u64, u64, f32, f32, f32) {
    let tseed = terrain_seed(spec.world_seed);
    let field = KeenisField::new(tseed);
    let surface = SurfaceRules::new(tseed);
    let x0 = spec.cx0 * 16;
    let z0 = spec.cz0 * 16;

    let mut fh = FNV_OFFSET;
    let mut sh = FNV_OFFSET;
    let mut min_h = f32::INFINITY;
    let mut max_h = f32::NEG_INFINITY;
    let mut sum_h = 0.0f64;

    for dz in 0..REGION_BLOCKS {
        let wz = z0 + dz;
        for dx in 0..REGION_BLOCKS {
            let wx = x0 + dx;
            let col = field.sample_column(f64::from(wx), f64::from(wz));
            fnv_bytes(&mut fh, &col.height.to_bits().to_le_bytes());
            min_h = min_h.min(col.height);
            max_h = max_h.max(col.height);
            sum_h += f64::from(col.height);

            if (dx & 3) == 0 && (dz & 3) == 0 {
                let y = col.height.floor() as i32;
                let h_e = field.sample_column(f64::from(wx + 2), f64::from(wz)).height;
                let h_w = field.sample_column(f64::from(wx - 2), f64::from(wz)).height;
                let h_s = field.sample_column(f64::from(wx), f64::from(wz + 2)).height;
                let h_n = field.sample_column(f64::from(wx), f64::from(wz - 2)).height;
                let slope = ((h_e - h_w).hypot(h_s - h_n)) * 0.25;
                let water_depth = if y < SEA_LEVEL as i32 - 1 {
                    Some((SEA_LEVEL as i32 - 1) - y)
                } else {
                    None
                };
                let block = surface.top_block(&TopInput {
                    x: wx,
                    z: wz,
                    y,
                    biome: proxy_biome(col.height, col.mountain),
                    relief: Relief::from_field_slope(slope),
                    water_depth,
                    field_height: col.height,
                    ceiling: false,
                });
                fnv_bytes(&mut sh, &(block as u32).to_le_bytes());
            }
        }
    }

    let mean_h = (sum_h / f64::from(REGION_BLOCKS * REGION_BLOCKS)) as f32;
    (fh, sh, min_h, mean_h, max_h)
}

#[inline]
fn bank_radius(c: &HydroColumn) -> f32 {
    if c.river_is_lake {
        1.6 * c.river_half_width
    } else {
        2.4 * c.river_half_width
    }
}

/// Returns `true` if the column is inside an explicitly water-affected footprint
/// (active water surface, river/lake corridor, or coastal delta zone <= sea_level + 13).
#[inline]
fn is_water_affected(hc: &HydroColumn, f18_h: f32) -> bool {
    if hc.has_water() {
        return true;
    }
    if hc.river_level != NO_LEVEL && hc.river_distance < bank_radius(hc) + 2.0 {
        return true;
    }
    // Coastal delta shelf zone (API_CONTRACT.md: alpha == 0 for f18_height > sea_level + 13.0).
    // On Hydro v2.1 (v12+), dry levee bars inside the delta lobe sit <= SEA_LEVEL + 13.0.
    if HYDRO_VERSION >= 12 && f18_h <= SEA_LEVEL as f32 + 13.0 {
        return true;
    }
    false
}

/// Legacy v11 mountain-gully exemption: in `HYDRO_VERSION < 12`, `KeenisHydro` applies an
/// analytic mountain gully pass whenever `mountain > 0.04 && f18_h > SEA_LEVEL + 10.0`.
/// In Hydro v2.1 (`HYDRO_VERSION >= 12`), dry uplands have ZERO gully distortion.
#[inline]
fn is_legacy_v11_gully(hc: &HydroColumn, f18_h: f32) -> bool {
    HYDRO_VERSION < 12 && hc.base.mountain > 0.04 && f18_h > SEA_LEVEL as f32 + 10.0
}

#[test]
fn gate1_rc_5e23593_f18_golden_hashes() {
    assert_eq!(FORMULA_VERSION, 18, "F18 FORMULA_VERSION must remain 18");
    let print_mode = std::env::var("PRINT_GOLDEN").is_ok();

    let mut results = Vec::with_capacity(REGIONS.len());
    std::thread::scope(|s| {
        let handles: Vec<_> = REGIONS
            .iter()
            .map(|spec| s.spawn(move || (*spec, compute_region_hashes(spec))))
            .collect();
        for hd in handles {
            results.push(hd.join().unwrap());
        }
    });

    for (spec, (fh, sh, min_h, mean_h, max_h)) in &results {
        if print_mode {
            eprintln!(
                "    RegionSpec {{ name: {:?}, world_seed: {}, cx0: {}, cz0: {}, rc_field_hash: {fh:#018x}, rc_surface_hash: {sh:#018x} }}, // h=[{min_h:.1}, {mean_h:.1}, {max_h:.1}]",
                spec.name, spec.world_seed, spec.cx0, spec.cz0
            );
        } else {
            eprintln!(
                "GATE1 GOLDEN {}: field={fh:#018x} surf={sh:#018x} h=[{min_h:.1}, mean={mean_h:.1}, {max_h:.1}]",
                spec.name
            );
            assert_eq!(
                *fh, spec.rc_field_hash,
                "F18 KeenisField height hash drifted on region {}",
                spec.name
            );
            assert_eq!(
                *sh, spec.rc_surface_hash,
                "F18 SurfaceRules top_block hash drifted on region {}",
                spec.name
            );
        }
    }
}

#[test]
fn gate1_upland_byte_identity_outside_water_mask() {
    let mut total_chunks = 0usize;
    let mut dry_upland_chunks = 0usize;
    let mut dry_upland_bit_identical_chunks = 0usize;
    let mut water_touched_chunks = 0usize;
    let mut legacy_gully_touched_chunks = 0usize;
    let mut unexplained_cols = 0usize;
    let mut unexplained_examples = Vec::new();

    // Group regions by world_seed to reuse KeenisHydro instances cleanly.
    let seeds = [42069u64, 1337, 99999, 20261213];
    for world_seed in seeds {
        let tseed = terrain_seed(world_seed);
        let hydro = KeenisHydro::shared(tseed);
        let field = hydro.field();

        let seed_regions: Vec<&RegionSpec> = REGIONS
            .iter()
            .filter(|r| r.world_seed == world_seed)
            .collect();

        for spec in seed_regions {
            let mut buf = [HydroColumn::default(); 256];
            for rcz in 0..REGION_CHUNKS {
                for rcx in 0..REGION_CHUNKS {
                    let bx0 = (spec.cx0 + rcx) * 16;
                    let bz0 = (spec.cz0 + rcz) * 16;
                    hydro.sample_chunk_16x16(bx0, bz0, &mut buf);

                    let mut chunk_has_water = false;
                    let mut chunk_is_upland = true;
                    let mut chunk_all_bit_identical = true;
                    let mut chunk_has_legacy_gully = false;

                    for dz in 0..16i32 {
                        for dx in 0..16i32 {
                            let idx = (dz as usize) * 16 + (dx as usize);
                            let hc = &buf[idx];
                            let wx = bx0 + dx;
                            let wz = bz0 + dz;
                            let f18_h = field.sample_column(f64::from(wx), f64::from(wz)).height;

                            let water_aff = is_water_affected(hc, f18_h);
                            if water_aff {
                                chunk_has_water = true;
                            }
                            if f18_h <= SEA_LEVEL as f32 + 25.0 {
                                chunk_is_upland = false;
                            }

                            let exact = hc.base.height.to_bits() == f18_h.to_bits();
                            if !exact {
                                chunk_all_bit_identical = false;
                                if !water_aff {
                                    if is_legacy_v11_gully(hc, f18_h) {
                                        chunk_has_legacy_gully = true;
                                    } else {
                                        unexplained_cols += 1;
                                        if unexplained_examples.len() < 12 {
                                            unexplained_examples.push((
                                                spec.name,
                                                wx,
                                                wz,
                                                f18_h,
                                                hc.base.height,
                                                hc.river_level,
                                                hc.river_distance,
                                            ));
                                        }
                                    }
                                }
                            }
                        }
                    }

                    total_chunks += 1;
                    if chunk_has_water {
                        water_touched_chunks += 1;
                    } else if chunk_is_upland {
                        dry_upland_chunks += 1;
                        if chunk_all_bit_identical {
                            dry_upland_bit_identical_chunks += 1;
                        }
                    }
                    if chunk_has_legacy_gully {
                        legacy_gully_touched_chunks += 1;
                    }
                }
            }
        }
    }

    let water_pct = 100.0 * water_touched_chunks as f64 / total_chunks.max(1) as f64;
    let dry_upland_exact_pct =
        100.0 * dry_upland_bit_identical_chunks as f64 / dry_upland_chunks.max(1) as f64;
    eprintln!(
        "GATE1 REPORT (HYDRO_VERSION={HYDRO_VERSION}): regions={} total_chunks={total_chunks} \
         water_touched_chunks={water_touched_chunks} ({water_pct:.2}%) \
         dry_upland_chunks={dry_upland_chunks} dry_upland_100pct_bit_identical={dry_upland_bit_identical_chunks} ({dry_upland_exact_pct:.2}%) \
         legacy_v11_gully_chunks={legacy_gully_touched_chunks} unexplained_modified_cols={unexplained_cols}",
        REGIONS.len()
    );
    if !unexplained_examples.is_empty() {
        eprintln!("GATE1 UNEXPLAINED EXAMPLES: {unexplained_examples:?}");
    }

    assert!(total_chunks >= 24 * 256, "expected at least 24x16x16 chunks");
    assert_eq!(
        unexplained_cols, 0,
        "found {unexplained_cols} columns modified outside the water-affected mask!"
    );

    // On Hydro v2.1 (HYDRO_VERSION >= 12), 100% of dry upland chunks outside water masks must be bit-identical.
    if HYDRO_VERSION >= 12 {
        assert_eq!(
            dry_upland_bit_identical_chunks, dry_upland_chunks,
            "Hydro v2.1 must preserve 100% of dry upland chunks bit-identically"
        );
    }
}
