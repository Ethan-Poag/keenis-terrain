// SPDX-License-Identifier: MIT
//! Microbenchmark and bit-exact parity harness for the three surface hot paths:
//! - `keenis_terrain::strata::strata_block_with_province` / `StrataColumnCursor`
//! - `keenis_terrain::surface_rules::SurfaceRules::vein` / `VeinColumnCursor`
//! - `keenis_terrain::dither::height_threshold_jitter` / `value_dither`
//!
//! Run benchmark with:
//! `cargo test --release --test perf_surface_bench -- --ignored --nocapture`

use std::hint::black_box;
use std::time::Instant;

use keenis_terrain::blocks::Block;
use keenis_terrain::dither::{
    JITTER_FINE_SCALE, JITTER_MAX, JITTER_WANDER_OFFSET, JITTER_WANDER_SCALE,
    JITTER_WANDER_WAVELENGTH, height_threshold_jitter, value_dither,
};
use keenis_terrain::hash::{hash3, mix64, unit};
use keenis_terrain::strata::{StrataColumnCursor, strata_block_with_province};
use keenis_terrain::surface_rules::{
    SALT_VEIN, SurfaceRules, VEIN_CELL, VEIN_KINDS, VEIN_PRESENCE, VEIN_RADIUS, surface_seed,
};

const TERRAIN_SEED: u64 = 4_931_252_210_149_886_305;

// Baseline golden hashes captured BEFORE any optimizations (commit 5e23593).
const GOLDEN_STRATA_HASH: u64 = 0xef81_5943_528c_618f;
const GOLDEN_VEIN_HASH: u64 = 0x5e4e_748e_b508_38f5;
const GOLDEN_JITTER_COL_HASH: u64 = 0x5f67_c5c7_dd43_2025;
const GOLDEN_JITTER_UNIQ_HASH: u64 = 0x8ebf_ceb2_250a_b72a;
const GOLDEN_DITHER_UNIQ_HASH: u64 = 0x0873_e8ee_6d87_1536;

#[inline]
fn fnv_u64(acc: &mut u64, v: u64) {
    *acc ^= v;
    *acc = acc.wrapping_mul(0x0000_0100_0000_01b3);
}

// --- Original unoptimized reference implementations for bit-exact parity checks ---

fn ref_fade(t: f32) -> f32 {
    t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
}

fn ref_hash01(ix: i32, iz: i32) -> f32 {
    let mut n = (ix as u32).wrapping_mul(0x8da6_b343) ^ (iz as u32).wrapping_mul(0xd816_3841);
    n = n.wrapping_mul(0x9e37_79b9) ^ (n >> 16);
    (n & 0x00ff_ffff) as f32 / 16_777_215.0
}

fn ref_value(x: f64, z: f64) -> f32 {
    let fx = x.floor();
    let fz = z.floor();
    let x0 = fx as i32;
    let z0 = fz as i32;
    let tx = ref_fade((x - fx) as f32);
    let tz = ref_fade((z - fz) as f32);
    let a = ref_hash01(x0, z0) * (1.0 - tx) + ref_hash01(x0.wrapping_add(1), z0) * tx;
    let b = ref_hash01(x0, z0.wrapping_add(1)) * (1.0 - tx)
        + ref_hash01(x0.wrapping_add(1), z0.wrapping_add(1)) * tx;
    a * (1.0 - tz) + b * tz
}

fn ref_value_dither(x: i32, z: i32) -> f32 {
    let xf = f64::from(x);
    let zf = f64::from(z);
    (0.65 * ref_value(xf / 16.0, zf / 16.0) + 0.35 * ref_value(xf / 32.0 + 17.0, zf / 32.0 + 9.0))
        .clamp(0.0, 1.0)
}

fn ref_height_threshold_jitter(x: i32, z: i32) -> f32 {
    let wander = ref_value(
        f64::from(x) / f64::from(JITTER_WANDER_WAVELENGTH) + f64::from(JITTER_WANDER_OFFSET.0),
        f64::from(z) / f64::from(JITTER_WANDER_WAVELENGTH) + f64::from(JITTER_WANDER_OFFSET.1),
    );
    ((wander - 0.5) * JITTER_WANDER_SCALE + (ref_value_dither(x, z) - 0.5) * JITTER_FINE_SCALE)
        .clamp(-JITTER_MAX, JITTER_MAX)
}

fn ref_sub(h: u64, i: u64) -> f32 {
    unit(mix64(h ^ i.wrapping_mul(0x9e37_79b9_7f4a_7c15)))
}

fn ref_vein(seed: u64, x: i32, y: i32, z: i32) -> Option<Block> {
    let (lx, ly, lz) = (
        x.rem_euclid(VEIN_CELL),
        y.rem_euclid(VEIN_CELL),
        z.rem_euclid(VEIN_CELL),
    );
    let (bx, by, bz) = (
        x.div_euclid(VEIN_CELL),
        y.div_euclid(VEIN_CELL),
        z.div_euclid(VEIN_CELL),
    );
    let total: u32 = VEIN_KINDS.iter().map(|k| k.1).sum();
    let mut best: Option<(f32, Block)> = None;
    let (ox_lo, ox_hi) = (if lx <= 2 { -1 } else { 0 }, if lx >= 5 { 1 } else { 0 });
    let (oy_lo, oy_hi) = (if ly <= 2 { -1 } else { 0 }, if ly >= 5 { 1 } else { 0 });
    let (oz_lo, oz_hi) = (if lz <= 2 { -1 } else { 0 }, if lz >= 5 { 1 } else { 0 });
    for oy in oy_lo..=oy_hi {
        for oz in oz_lo..=oz_hi {
            for ox in ox_lo..=ox_hi {
                let h = hash3(
                    seed,
                    SALT_VEIN,
                    bx.wrapping_add(ox),
                    by.wrapping_add(oy),
                    bz.wrapping_add(oz),
                );
                if unit(h) >= VEIN_PRESENCE {
                    continue;
                }
                let cell = VEIN_CELL as f32;
                let dx = (lx - VEIN_CELL * ox) as f32 + 0.5 - ref_sub(h, 1) * cell;
                let dy = (ly - VEIN_CELL * oy) as f32 + 0.5 - ref_sub(h, 2) * cell;
                let dz = (lz - VEIN_CELL * oz) as f32 + 0.5 - ref_sub(h, 3) * cell;
                let r = VEIN_RADIUS.0 + ref_sub(h, 4) * VEIN_RADIUS.1;
                let d2 = dx * dx + dy * dy + dz * dz;
                if d2 > r * r || best.is_some_and(|(b, _)| b <= d2) {
                    continue;
                }
                let mut t = (ref_sub(h, 5) * total as f32) as u32;
                let mut kind = VEIN_KINDS[0].0;
                for (block, w) in VEIN_KINDS {
                    kind = block;
                    if t < w {
                        break;
                    }
                    t -= w;
                }
                best = Some((d2, kind));
            }
        }
    }
    best.map(|b| b.1)
}

#[test]
fn bit_exact_parity_against_reference_150k() {
    let sseed = surface_seed(TERRAIN_SEED);
    let rules = SurfaceRules::new(TERRAIN_SEED);

    // 1. 120,000 random & extreme coordinates for dither + vein (0-ULP / 0-block-diff).
    let mut rng = 0x1234_5678_9abc_def0u64;
    let next = |r: &mut u64| -> u64 {
        *r = r.wrapping_add(0x9e37_79b9_7f4a_7c15);
        mix64(*r)
    };

    let anchors: &[(i32, i32)] = &[
        (0, 0),
        (110_350, 43_546),
        (-3_328, 7_776),
        (30_000_000, -29_999_900),
        (-30_000_000, 29_999_900),
        (-1, -1),
    ];

    // Dense local sweeps around anchors + 120k pseudo-random coords across ±30M.
    for &(ax, az) in anchors {
        for dz in -4..=4 {
            for dx in -4..=4 {
                let x = ax + dx;
                let z = az + dz;
                assert_eq!(
                    value_dither(x, z).to_bits(),
                    ref_value_dither(x, z).to_bits(),
                    "value_dither mismatch at ({x}, {z})"
                );
                assert_eq!(
                    height_threshold_jitter(x, z).to_bits(),
                    ref_height_threshold_jitter(x, z).to_bits(),
                    "height_threshold_jitter mismatch at ({x}, {z})"
                );
                let mut vcur = rules.vein_cursor(x, z);
                for y in (-32..=96).rev() {
                    let want = ref_vein(sseed, x, y, z);
                    assert_eq!(rules.vein(x, y, z), want, "vein mismatch at ({x},{y},{z})");
                    assert_eq!(vcur.vein_at(y), want, "vein_cursor mismatch at ({x},{y},{z})");
                }
            }
        }
    }

    for i in 0..120_000u32 {
        let r1 = next(&mut rng);
        let r2 = next(&mut rng);
        let (x, z) = if i % 4 == 0 {
            // ±30M extreme coordinates
            let sx = if (r1 & 1) == 0 { 30_000_000 } else { -30_000_000 };
            let sz = if (r2 & 1) == 0 { 30_000_000 } else { -30_000_000 };
            (sx + ((r1 >> 16) as i32 % 4096), sz + ((r2 >> 16) as i32 % 4096))
        } else {
            (((r1 as i32) % 2_000_000), ((r2 as i32) % 2_000_000))
        };
        let y = ((r1 >> 32) as i32 % 2048) - 256;

        assert_eq!(
            value_dither(x, z).to_bits(),
            ref_value_dither(x, z).to_bits(),
            "value_dither random mismatch at ({x}, {z})"
        );
        assert_eq!(
            height_threshold_jitter(x, z).to_bits(),
            ref_height_threshold_jitter(x, z).to_bits(),
            "height_threshold_jitter random mismatch at ({x}, {z})"
        );
        let want_v = ref_vein(sseed, x, y, z);
        assert_eq!(
            rules.vein(x, y, z),
            want_v,
            "vein random mismatch at ({x}, {y}, {z})"
        );
    }

    // 2. Verify exact golden hashes across the full 524,288-eval sweep (strata + cursor + vein + dither).
    let origins: &[(i32, i32, f32, f32)] = &[
        (110_350, 43_546, 320.0, 0.0),
        (110_350 + 64, 43_546, 1_450.0, 0.0),
        (-3_328, 7_776, 260.0, 0.85),
        (30_000_000, -29_999_900, 950.0, 0.25),
    ];
    let y_count: i32 = 128;

    let mut h_strata: u64 = 0xcbf2_9ce4_8422_2325;
    let mut h_cursor: u64 = 0xcbf2_9ce4_8422_2325;
    let mut h_vein: u64 = 0xcbf2_9ce4_8422_2325;
    let mut h_vcur: u64 = 0xcbf2_9ce4_8422_2325;
    let mut h_jitter: u64 = 0xcbf2_9ce4_8422_2325;
    let mut buf = [Block::Air; 128];

    for &(ox, oz, base_fh, sed) in origins {
        for dz in 0..32i32 {
            for dx in 0..32i32 {
                let x = ox + dx;
                let z = oz + dz;
                let fh = base_fh + ((dx * 3 - dz * 2) as f32) * 0.5;
                let y_top = fh as i32;
                let mut cur = StrataColumnCursor::new(sseed, x, z, fh, sed);
                cur.fill_descending(y_top, &mut buf);
                let y_top_v = (base_fh as i32) + (dx - dz);
                let mut vcur = rules.vein_cursor(x, z);
                for dy in 0..y_count {
                    let b = strata_block_with_province(sseed, x, y_top - dy, z, fh, sed);
                    assert_eq!(b, buf[dy as usize]);
                    fnv_u64(&mut h_strata, b as u64);
                    fnv_u64(&mut h_cursor, buf[dy as usize] as u64);

                    let yv = y_top_v - dy;
                    let v1 = rules.vein(x, yv, z);
                    let v2 = vcur.vein_at(yv);
                    assert_eq!(v1, v2);
                    fnv_u64(&mut h_vein, v1.map_or(0xffu64, |blk| blk as u64));
                    fnv_u64(&mut h_vcur, v2.map_or(0xffu64, |blk| blk as u64));

                    let j = height_threshold_jitter(x, z);
                    fnv_u64(&mut h_jitter, u64::from(j.to_bits()));
                }
            }
        }
    }

    assert_eq!(h_strata, GOLDEN_STRATA_HASH, "strata golden hash drifted!");
    assert_eq!(h_cursor, GOLDEN_STRATA_HASH, "strata cursor hash drifted!");
    assert_eq!(h_vein, GOLDEN_VEIN_HASH, "vein golden hash drifted!");
    assert_eq!(h_vcur, GOLDEN_VEIN_HASH, "vein cursor hash drifted!");
    assert_eq!(h_jitter, GOLDEN_JITTER_COL_HASH, "jitter col hash drifted!");
}

#[test]
#[ignore]
fn bench_surface_hot_paths() {
    let sseed = surface_seed(TERRAIN_SEED);
    let rules = SurfaceRules::new(TERRAIN_SEED);

    let origins: &[(i32, i32, f32, f32)] = &[
        (110_350, 43_546, 320.0, 0.0),
        (110_350 + 64, 43_546, 1_450.0, 0.0),
        (-3_328, 7_776, 260.0, 0.85),
        (30_000_000, -29_999_900, 950.0, 0.25),
    ];
    let cols_per_origin = 32 * 32;
    let y_count: i32 = 128;
    let total_evals = (origins.len() * cols_per_origin * y_count as usize) as f64;
    let evals_per_chunk_128 = 256.0 * 128.0;
    let evals_per_chunk_64 = 256.0 * 64.0;

    // Warm up CPU turbo frequency before timing.
    let mut warm: u64 = 0;
    for i in 0..200_000i32 {
        warm = warm.wrapping_add(strata_block_with_province(
            sseed,
            110_000 + (i >> 7),
            300 - (i & 127),
            43_000,
            300.0,
            0.0,
        ) as u64);
    }
    black_box(warm);

    // 1. strata_block_with_province
    let mut h_strata: u64 = 0xcbf2_9ce4_8422_2325;
    let t0 = Instant::now();
    for &(ox, oz, base_fh, sed) in origins {
        for dz in 0..32i32 {
            for dx in 0..32i32 {
                let x = ox + dx;
                let z = oz + dz;
                let fh = base_fh + ((dx * 3 - dz * 2) as f32) * 0.5;
                let y_top = fh as i32;
                for dy in 0..y_count {
                    let y = y_top - dy;
                    let b = strata_block_with_province(
                        black_box(sseed),
                        black_box(x),
                        black_box(y),
                        black_box(z),
                        black_box(fh),
                        black_box(sed),
                    );
                    fnv_u64(&mut h_strata, b as u64);
                }
            }
        }
    }
    let ns_strata = t0.elapsed().as_nanos() as f64 / total_evals;
    assert_eq!(h_strata, GOLDEN_STRATA_HASH, "strata hash mismatch!");

    // 2. StrataColumnCursor::block_at
    let mut h_cursor: u64 = 0xcbf2_9ce4_8422_2325;
    let t0 = Instant::now();
    for &(ox, oz, base_fh, sed) in origins {
        for dz in 0..32i32 {
            for dx in 0..32i32 {
                let x = ox + dx;
                let z = oz + dz;
                let fh = base_fh + ((dx * 3 - dz * 2) as f32) * 0.5;
                let y_top = fh as i32;
                let mut cur = StrataColumnCursor::new(
                    black_box(sseed),
                    black_box(x),
                    black_box(z),
                    black_box(fh),
                    black_box(sed),
                );
                for dy in 0..y_count {
                    let y = y_top - dy;
                    let b = cur.block_at(black_box(y));
                    fnv_u64(&mut h_cursor, b as u64);
                }
            }
        }
    }
    let ns_cursor = t0.elapsed().as_nanos() as f64 / total_evals;
    assert_eq!(h_cursor, GOLDEN_STRATA_HASH, "StrataColumnCursor hash mismatch!");

    // 3. SurfaceRules::vein
    let mut h_vein: u64 = 0xcbf2_9ce4_8422_2325;
    let t0 = Instant::now();
    for &(ox, oz, base_fh, _) in origins {
        for dz in 0..32i32 {
            for dx in 0..32i32 {
                let x = ox + dx;
                let z = oz + dz;
                let y_top = (base_fh as i32) + (dx - dz);
                for dy in 0..y_count {
                    let y = y_top - dy;
                    let v = rules.vein(black_box(x), black_box(y), black_box(z));
                    fnv_u64(&mut h_vein, v.map_or(0xffu64, |b| b as u64));
                }
            }
        }
    }
    let ns_vein = t0.elapsed().as_nanos() as f64 / total_evals;
    assert_eq!(h_vein, GOLDEN_VEIN_HASH, "vein hash mismatch!");

    // 4. VeinColumnCursor::vein_at
    let mut h_vcur: u64 = 0xcbf2_9ce4_8422_2325;
    let t0 = Instant::now();
    for &(ox, oz, base_fh, _) in origins {
        for dz in 0..32i32 {
            for dx in 0..32i32 {
                let x = ox + dx;
                let z = oz + dz;
                let y_top = (base_fh as i32) + (dx - dz);
                let mut vcur = rules.vein_cursor(black_box(x), black_box(z));
                for dy in 0..y_count {
                    let y = y_top - dy;
                    let v = vcur.vein_at(black_box(y));
                    fnv_u64(&mut h_vcur, v.map_or(0xffu64, |b| b as u64));
                }
            }
        }
    }
    let ns_vcur = t0.elapsed().as_nanos() as f64 / total_evals;
    assert_eq!(h_vcur, GOLDEN_VEIN_HASH, "VeinColumnCursor hash mismatch!");

    // 5. height_threshold_jitter (column sweep)
    let mut h_jitter: u64 = 0xcbf2_9ce4_8422_2325;
    let t0 = Instant::now();
    for &(ox, oz, _, _) in origins {
        for dz in 0..32i32 {
            for dx in 0..32i32 {
                let x = ox + dx;
                let z = oz + dz;
                for _dy in 0..y_count {
                    let j = height_threshold_jitter(black_box(x), black_box(z));
                    fnv_u64(&mut h_jitter, u64::from(j.to_bits()));
                }
            }
        }
    }
    let ns_jitter_col = t0.elapsed().as_nanos() as f64 / total_evals;
    assert_eq!(h_jitter, GOLDEN_JITTER_COL_HASH, "jitter col hash mismatch!");

    // 6. height_threshold_jitter (unique columns)
    let mut h_jitter_uniq: u64 = 0xcbf2_9ce4_8422_2325;
    let uniq_evals = (origins.len() * 256 * 256) as f64;
    let t0 = Instant::now();
    for &(ox, oz, _, _) in origins {
        for dz in 0..256i32 {
            for dx in 0..256i32 {
                let j = height_threshold_jitter(black_box(ox + dx), black_box(oz + dz));
                fnv_u64(&mut h_jitter_uniq, u64::from(j.to_bits()));
            }
        }
    }
    let ns_jitter_uniq = t0.elapsed().as_nanos() as f64 / uniq_evals;
    assert_eq!(h_jitter_uniq, GOLDEN_JITTER_UNIQ_HASH, "jitter uniq hash mismatch!");

    // 7. value_dither (unique columns)
    let mut h_dither_uniq: u64 = 0xcbf2_9ce4_8422_2325;
    let t0 = Instant::now();
    for &(ox, oz, _, _) in origins {
        for dz in 0..256i32 {
            for dx in 0..256i32 {
                let d = value_dither(black_box(ox + dx), black_box(oz + dz));
                fnv_u64(&mut h_dither_uniq, u64::from(d.to_bits()));
            }
        }
    }
    let ns_dither_uniq = t0.elapsed().as_nanos() as f64 / uniq_evals;
    assert_eq!(h_dither_uniq, GOLDEN_DITHER_UNIQ_HASH, "dither uniq hash mismatch!");

    println!("=== SURFACE HOT-PATH MICROBENCH (total_evals={total_evals:.0}) ===");
    println!(
        "strata_block_with_province : {:7.2} ns/call | {:6.3} ms/chunk(64Y) | {:6.3} ms/chunk(128Y) | hash={h_strata:#018x}",
        ns_strata,
        ns_strata * evals_per_chunk_64 / 1e6,
        ns_strata * evals_per_chunk_128 / 1e6,
    );
    println!(
        "StrataColumnCursor::block  : {:7.2} ns/call | {:6.3} ms/chunk(64Y) | {:6.3} ms/chunk(128Y) | hash={h_cursor:#018x}",
        ns_cursor,
        ns_cursor * evals_per_chunk_64 / 1e6,
        ns_cursor * evals_per_chunk_128 / 1e6,
    );
    println!(
        "SurfaceRules::vein         : {:7.2} ns/call | {:6.3} ms/chunk(64Y) | {:6.3} ms/chunk(128Y) | hash={h_vein:#018x}",
        ns_vein,
        ns_vein * evals_per_chunk_64 / 1e6,
        ns_vein * evals_per_chunk_128 / 1e6,
    );
    println!(
        "VeinColumnCursor::vein_at  : {:7.2} ns/call | {:6.3} ms/chunk(64Y) | {:6.3} ms/chunk(128Y) | hash={h_vcur:#018x}",
        ns_vcur,
        ns_vcur * evals_per_chunk_64 / 1e6,
        ns_vcur * evals_per_chunk_128 / 1e6,
    );
    println!(
        "height_threshold_jitter(Y) : {:7.2} ns/call | {:6.3} ms/chunk(64Y) | {:6.3} ms/chunk(128Y) | hash={h_jitter:#018x}",
        ns_jitter_col,
        ns_jitter_col * evals_per_chunk_64 / 1e6,
        ns_jitter_col * evals_per_chunk_128 / 1e6,
    );
    println!(
        "height_threshold_jitter(U) : {:7.2} ns/call | {:6.3} ms/chunk(64Y) | {:6.3} ms/chunk(128Y) | hash={h_jitter_uniq:#018x}",
        ns_jitter_uniq,
        ns_jitter_uniq * evals_per_chunk_64 / 1e6,
        ns_jitter_uniq * evals_per_chunk_128 / 1e6,
    );
    println!(
        "value_dither (unique)      : {:7.2} ns/call | {:6.3} ms/chunk(64Y) | {:6.3} ms/chunk(128Y) | hash={h_dither_uniq:#018x}",
        ns_dither_uniq,
        ns_dither_uniq * evals_per_chunk_64 / 1e6,
        ns_dither_uniq * evals_per_chunk_128 / 1e6,
    );
}
