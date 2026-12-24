// SPDX-License-Identifier: MIT
//! Adversarial Red-Team Fuzzer & Defect Hunter for `keenis-terrain` (Wave 2).
//!
//! Aggressively scans 50 diverse/extreme seeds (including 0, 1, 42, u64::MAX, negative i64
//! bit-patterns, and 30 random seeds) across random and extreme coordinates (`-30_000_000..=30_000_000`)
//! to hunt for 14 adversarial failure classes:
//!   1. Perched water / broken levees / extreme waterfalls
//!   2. Chunk-border seams & TLS cache order-dependence
//!   3. Straight / grid-aligned rivers & collapsed/dead deltas
//!   4. Geological eyesores & periodic aliasing / lowland pond spam
//!   5. Karst & 3D overhang anomalies (floating water, NaN/Inf, extreme cavities/density deltas)
//!   6. Worst-case chunk-gen latency spikes (`p50/p95/p99/max` + per-stage breakdown)
//!   7. Submerged alpine `GrassBlock`/`MossBlock`/`SnowBlock` (`y >= 260` & `!dry`) + `Relief` symmetry
//!   8. Gravity-falling `Gravel`/`Sand`/`RedSand` on overhang ceilings (`ceiling: true`)
//!   9. Karst `water_safety` continuity across narrow stream `c.reach` + `4x8x4` cliff roof integrity
//!  10. Post-CNN sea-level breach (`base_h > 62.0` dipping below `62.05` on dry land)
//!  11. Unfiltered `LakeKind::Spill` micro-basin pond spam & alpine tarn elevation floor
//!  12. Extreme-coordinate (`±10M..±30M`) `dither` 1b resolution, `strata` / `det_sin` & `f64` precision/NaN
//!  13. Worst-case `upstream_land_len` / `flux_at` DAG latency spikes & TLS tile-corner thrashing
//!  14. 600-pair chunk-border seam sweep (incl. `±30M`) + 200-chunk cold/warm latency benchmark
//!
//! Usage:
//!   ./target/release/examples/adversarial_fuzz [--threads N] [--json /path/to/cases.json]

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::too_many_lines,
    clippy::many_single_char_names,
    clippy::similar_names
)]

use keenis_terrain::blocks::{Biome, Block};
use keenis_terrain::dither;
use keenis_terrain::erosion_cnn::{self, KeenisErosion};
use keenis_terrain::hash;
use keenis_terrain::karst::{self, KarstField};
use keenis_terrain::seeds::terrain_seed;
use keenis_terrain::strata;
use keenis_terrain::surface_model::{self, FieldColumn};
use keenis_terrain::surface_rules::{Relief, SurfaceRules, TopInput};
use keenis_terrain::{KeenisField, KeenisHydro, SEA_LEVEL, SHORE_LEVEL};
use std::collections::VecDeque;
use std::fmt::Write as _;
use std::hint::black_box;
use std::sync::Arc;
use std::time::Instant;

/// Deterministic SplitMix64 PRNG for reproducible adversarial fuzzing.
#[derive(Clone)]
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn range_i32(&mut self, lo: i32, hi: i32) -> i32 {
        let span = (i64::from(hi) - i64::from(lo) + 1) as u64;
        (i64::from(lo) + (self.next_u64() % span) as i64) as i32
    }
}

/// 50 diverse & extreme terrain seeds (20 edge/bit-pattern seeds + 30 SplitMix64 random seeds).
fn adversarial_seeds() -> Vec<(&'static str, u64)> {
    let mut seeds: Vec<(&'static str, u64)> = vec![
        ("zero", 0),
        ("one", 1),
        ("forty_two", 42),
        ("raw_42069", 42069),
        ("world_42069", terrain_seed(42069)),
        ("u64_max", u64::MAX),
        ("u64_max_minus_1", u64::MAX - 1),
        ("i64_min_bits", i64::MIN as u64),
        ("i64_max_bits", i64::MAX as u64),
        ("neg_42_bits", (-42_i64) as u64),
        ("neg_1337_bits", (-1337_i64) as u64),
        ("neg_999999999_bits", (-999_999_999_i64) as u64),
        ("deadbeef_cafebabe", 0xDEAD_BEEF_CAFE_BABE),
        ("alt_5555", 0x5555_5555_5555_5555),
        ("alt_aaaa", 0xAAAA_AAAA_AAAA_AAAA),
        ("low_bits_only", 0x0000_0000_0000_00FF),
        ("high_bits_only", 0xFF00_0000_0000_0000),
        ("world_1337", terrain_seed(1337)),
        ("world_neg_777", terrain_seed((-777_i64) as u64)),
        ("world_987654321", terrain_seed(987_654_321)),
    ];
    let mut rng = Rng::new(0xA5A5_1234_5678_9ABC);
    let rand_names: [&'static str; 30] = [
        "rand_01", "rand_02", "rand_03", "rand_04", "rand_05", "rand_06", "rand_07", "rand_08",
        "rand_09", "rand_10", "rand_11", "rand_12", "rand_13", "rand_14", "rand_15", "rand_16",
        "rand_17", "rand_18", "rand_19", "rand_20", "rand_21", "rand_22", "rand_23", "rand_24",
        "rand_25", "rand_26", "rand_27", "rand_28", "rand_29", "rand_30",
    ];
    for name in rand_names {
        seeds.push((name, rng.next_u64()));
    }
    seeds
}

#[derive(Clone, Debug)]
struct Defect {
    class: &'static str,
    subtype: String,
    seed_label: &'static str,
    seed: u64,
    x: i32,
    z: i32,
    radius: i32,
    severity: f64,
    metric_value: f64,
    target_threshold: f64,
    notes: String,
}

#[derive(Clone, Debug)]
struct SeamFinding {
    kind: &'static str,
    seed_label: &'static str,
    seed: u64,
    x: i32,
    z: i32,
    severity: f64,
    detail: String,
}

#[derive(Clone, Debug)]
struct ChunkTiming {
    seed_label: &'static str,
    seed: u64,
    cx: i32,
    cz: i32,
    regime: &'static str,
    cold: bool,
    total_ms: f64,
    ns_per_col: f64,
    field_ms: f64,
    hydro_ms: f64,
    erosion_ms: f64,
    karst_ms: f64,
    surface_ms: f64,
    wet_cols: usize,
    max_h: f32,
    mean_mtn: f32,
    karst_cols: usize,
}

#[derive(Default)]
struct SeedAudit {
    defects: Vec<Defect>,
    seams: Vec<SeamFinding>,
    cache_order_mismatches: usize,
    seam_pairs_tested: usize,
    water_patches_scanned: usize,
    traced_edges_scanned: usize,
    mouths_scanned: usize,
    geo_patches_scanned: usize,
    karst_sites_scanned: usize,
    nan_inf_count: usize,
    // Wave-2 coverage counters (Classes 7-13)
    w2_submerged_alpine_cols: usize,
    w2_ceiling_probes: usize,
    w2_karst_reach_steps: usize,
    w2_sea_breach_cols: usize,
    w2_spill_windows: usize,
    w2_spill_lakes_total: usize,
    w2_spill_micro_lakes: usize,
    w2_extreme_probes: usize,
    w2_dag_windows: usize,
    w2_dag_max_ms: f64,
    w2_dag_ms_samples: Vec<f64>,
    w2_thrash_max_ms: f64,
}

fn par_map<T: Sync, R: Send>(items: &[T], threads: usize, f: impl Fn(usize, &T) -> R + Sync) -> Vec<R> {
    let next = std::sync::atomic::AtomicUsize::new(0);
    let out: Vec<std::sync::Mutex<Option<R>>> =
        (0..items.len()).map(|_| std::sync::Mutex::new(None)).collect();
    std::thread::scope(|s| {
        for _ in 0..threads.max(1) {
            s.spawn(|| loop {
                let idx = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if idx >= items.len() {
                    break;
                }
                let res = f(idx, &items[idx]);
                *out[idx].lock().unwrap() = Some(res);
            });
        }
    });
    out.into_iter()
        .map(|m| m.into_inner().unwrap().unwrap())
        .collect()
}

/// Choose a plausible biome from column channels for SurfaceRules testing.
fn approx_biome(height: f32, mountain: f32, coast: f32, continents: f32) -> Biome {
    if height < SEA_LEVEL as f32 - 2.0 {
        Biome::Ocean
    } else if coast > 0.55 && height < SEA_LEVEL as f32 + 6.0 {
        Biome::Beach
    } else if mountain > 0.65 && height > 220.0 {
        Biome::JaggedPeaks
    } else if mountain > 0.35 {
        Biome::StonyPeaks
    } else if continents < 0.05 {
        Biome::Swamp
    } else {
        Biome::Plains
    }
}

/// Build a 2D array of final heights and hydro columns over `[x0..x0+n) x [z0..z0+n)` at stride `step`.
struct Patch {
    x0: i32,
    z0: i32,
    n: usize,
    step: i32,
    h_final: Vec<f32>,
    h_hydro: Vec<f32>,
    water_y: Vec<f32>,
    is_lake: Vec<bool>,
    is_split: Vec<bool>,
    mountain: Vec<f32>,
    coast: Vec<f32>,
}

impl Patch {
    fn sample(erosion: &KeenisErosion, x0: i32, z0: i32, n: usize, step: i32) -> Self {
        let len = n * n;
        let mut h_final = Vec::with_capacity(len);
        let mut h_hydro = Vec::with_capacity(len);
        let mut water_y = Vec::with_capacity(len);
        let mut is_lake = Vec::with_capacity(len);
        let mut is_split = Vec::with_capacity(len);
        let mut mountain = Vec::with_capacity(len);
        let mut coast = Vec::with_capacity(len);

        let hydro = erosion.hydro();
        for j in 0..n {
            let z = z0 + j as i32 * step;
            for i in 0..n {
                let x = x0 + i as i32 * step;
                let hc = hydro.sample_column(f64::from(x), f64::from(z));
                let dh = erosion.delta_h_at_with_hydro(x, z, &hc);
                h_final.push(hc.base.height + dh);
                h_hydro.push(hc.base.height);
                water_y.push(hc.river_water_y);
                is_lake.push(hc.river_is_lake);
                is_split.push(hc.river_is_split);
                mountain.push(hc.base.mountain);
                coast.push(hc.base.coast);
            }
        }
        Self {
            x0,
            z0,
            n,
            step,
            h_final,
            h_hydro,
            water_y,
            is_lake,
            is_split,
            mountain,
            coast,
        }
    }

    #[inline]
    fn idx(&self, i: usize, j: usize) -> usize {
        j * self.n + i
    }
}

/// Class 1: Perched water, broken levees, buried water, extreme waterfalls.
fn check_water_patch(
    patch: &Patch,
    seed_label: &'static str,
    seed: u64,
    out: &mut Vec<Defect>,
    nan_inf_count: &mut usize,
) {
    let mut max_perch = 0.0_f64;
    let mut perch_pos = (0, 0);
    let mut perch_is_lake = false;
    let mut perch_hydro_only = 0.0_f64;
    let mut perch_w = 0.0_f64;
    let mut perch_hn = 0.0_f64;
    let mut perch_count = 0usize;

    let mut max_wdrop = 0.0_f64;
    let mut wdrop_pos = (0, 0);
    let mut wdrop_pair = (0.0_f64, 0.0_f64);
    let mut wdrop_count = 0usize;

    let mut max_buried = 0.0_f64;
    let mut buried_pos = (0, 0);

    for j in 0..patch.n {
        for i in 0..patch.n {
            let idx = patch.idx(i, j);
            let h = patch.h_final[idx];
            if !h.is_finite() {
                *nan_inf_count += 1;
                continue;
            }
            let w = patch.water_y[idx];
            if w.is_nan() {
                continue;
            }
            if !w.is_finite() {
                *nan_inf_count += 1;
                continue;
            }
            let x = patch.x0 + i as i32 * patch.step;
            let z = patch.z0 + j as i32 * patch.step;

            // Check water buried below terrain or below sea level
            let buried = f64::from(h) - f64::from(w);
            if buried > max_buried {
                max_buried = buried;
                buried_pos = (x, z);
            }
            if f64::from(w) < SEA_LEVEL - 0.05 {
                out.push(Defect {
                    class: "perched_water",
                    subtype: "water_below_sea_level".to_string(),
                    seed_label,
                    seed,
                    x,
                    z,
                    radius: 48,
                    severity: (SEA_LEVEL - f64::from(w)) * 10.0,
                    metric_value: f64::from(w),
                    target_threshold: SEA_LEVEL,
                    notes: format!("water_y={w:.2} < SEA_LEVEL={SEA_LEVEL:.1}, h_final={h:.2}"),
                });
            }

            // Check 4-neighbors
            let nbrs = [
                (i.wrapping_sub(1), j),
                (i + 1, j),
                (i, j.wrapping_sub(1)),
                (i, j + 1),
            ];
            for (ni, nj) in nbrs {
                if ni >= patch.n || nj >= patch.n {
                    continue;
                }
                let nidx = patch.idx(ni, nj);
                let wn = patch.water_y[nidx];
                let hn = patch.h_final[nidx];
                let hn_hydro = patch.h_hydro[nidx];
                if wn.is_nan() {
                    // Skip ocean neighbors beside sea-level mouths (ocean water sits at SEA_LEVEL).
                    if f64::from(w) <= SEA_LEVEL + 0.25 && f64::from(hn) < SEA_LEVEL {
                        continue;
                    }
                    // Dry neighbor: check perched water
                    let perch = f64::from(w) - f64::from(hn);
                    if perch > 2.5 {
                        perch_count += 1;
                        if perch > max_perch {
                            max_perch = perch;
                            perch_pos = (x, z);
                            perch_is_lake = patch.is_lake[idx];
                            perch_hydro_only = f64::from(w) - f64::from(hn_hydro);
                            perch_w = f64::from(w);
                            perch_hn = f64::from(hn);
                        }
                    }
                } else {
                    // Wet neighbor: check abrupt water drop
                    let drop = (f64::from(w) - f64::from(wn)).abs();
                    if drop > 6.0 {
                        wdrop_count += 1;
                        if drop > max_wdrop {
                            max_wdrop = drop;
                            wdrop_pos = (x, z);
                            wdrop_pair = (f64::from(w), f64::from(wn));
                        }
                    }
                }
            }
        }
    }

    if max_perch > 2.5 {
        out.push(Defect {
            class: "perched_water",
            subtype: if perch_is_lake {
                "broken_lake_rim".to_string()
            } else {
                "perched_river_levee".to_string()
            },
            seed_label,
            seed,
            x: perch_pos.0,
            z: perch_pos.1,
            radius: 64,
            severity: max_perch * (1.0 + (perch_count as f64).ln().max(0.0) * 0.2),
            metric_value: max_perch,
            target_threshold: 2.5,
            notes: format!(
                "w={perch_w:.2}, h_adj_final={perch_hn:.2}, perch_final={max_perch:.2}m, perch_hydro_only={perch_hydro_only:.2}m, count={perch_count}, is_lake={perch_is_lake}"
            ),
        });
    }
    if max_wdrop > 6.0 {
        out.push(Defect {
            class: "extreme_waterfall",
            subtype: "abrupt_water_drop".to_string(),
            seed_label,
            seed,
            x: wdrop_pos.0,
            z: wdrop_pos.1,
            radius: 64,
            severity: max_wdrop * 0.9,
            metric_value: max_wdrop,
            target_threshold: 6.0,
            notes: format!(
                "adjacent wet drop={max_wdrop:.2}m (w1={:.2}, w2={:.2}), drop_edges={wdrop_count}",
                wdrop_pair.0, wdrop_pair.1
            ),
        });
    }
    if max_buried > 2.0 {
        out.push(Defect {
            class: "perched_water",
            subtype: "water_buried_under_terrain".to_string(),
            seed_label,
            seed,
            x: buried_pos.0,
            z: buried_pos.1,
            radius: 48,
            severity: max_buried * 1.2,
            metric_value: max_buried,
            target_threshold: 0.5,
            notes: format!("h_final - river_water_y = {max_buried:.2}m (water beneath solid bed)"),
        });
    }
}

/// Class 2: Chunk-border seams + TLS cache order-dependence.
fn check_chunk_seams(
    erosion: &KeenisErosion,
    karst: &KarstField,
    rules: &SurfaceRules,
    seed_label: &'static str,
    seed: u64,
    rng: &mut Rng,
    audit: &mut SeedAudit,
) {
    // 12 random/extreme chunk pairs per seed * 50 seeds = 600 adjacent chunk pairs!
    let extreme_coords: [(i32, i32); 8] = [
        (0, 0),
        (3125, -3125),         // ~50k
        (-15625, 15625),       // ~250k
        (31250, -31250),       // ~500k
        (62500, 62500),        // ~1M
        (625_000, -625_000),   // ~10M
        (-1_048_576, 1_048_576), // ~16.77M (f32 ULP=2 boundary)
        (1_874_900, -1_874_900), // ~29.998M (world border)
    ];

    let hydro = erosion.hydro();
    let kbuf = karst.params().sinkhole_river_buffer;

    for pair_idx in 0..12 {
        let (cx, cz) = if pair_idx < extreme_coords.len() {
            let (bx, bz) = extreme_coords[pair_idx];
            (bx + rng.range_i32(-32, 32), bz + rng.range_i32(-32, 32))
        } else {
            (rng.range_i32(-31_250, 31_250), rng.range_i32(-31_250, 31_250))
        };
        let east_west = (pair_idx & 1) == 0;
        audit.seam_pairs_tested += 1;

        let x_b = cx * 16;
        let z_b = cz * 16;

        // Check height & water continuity along the 16-block border
        let mut max_d2_jump = 0.0_f64;
        let mut jump_pos = (x_b, z_b);
        let mut jump_detail = String::new();

        let mut max_w_jump = 0.0_f64;
        let mut w_jump_pos = (x_b, z_b);

        for k in 0..16 {
            let (p_m2, p_m1, p_0, p_p1) = if east_west {
                ((x_b - 2, z_b + k), (x_b - 1, z_b + k), (x_b, z_b + k), (x_b + 1, z_b + k))
            } else {
                ((x_b + k, z_b - 2), (x_b + k, z_b - 1), (x_b + k, z_b), (x_b + k, z_b + 1))
            };

            let sample_pt = |px: i32, pz: i32| {
                let hc = hydro.sample_column(f64::from(px), f64::from(pz));
                let dh = erosion.delta_h_at_with_hydro(px, pz, &hc);
                let h_fin = hc.base.height + dh;
                let sk = if karst.province(f64::from(px), f64::from(pz)) > 0.01 {
                    let ctx = karst::column_context_from_erosion(erosion, px, pz, kbuf);
                    karst.sinkhole_delta_h(f64::from(px), f64::from(pz), &ctx)
                } else {
                    0.0
                };
                (hc, dh, h_fin, h_fin + sk)
            };

            let (hc_m2, _, _, hk_m2) = sample_pt(p_m2.0, p_m2.1);
            let (hc_m1, dh_m1, hf_m1, hk_m1) = sample_pt(p_m1.0, p_m1.1);
            let (hc_0, dh_0, hf_0, hk_0) = sample_pt(p_0.0, p_0.1);
            let (_hc_p1, _, _, hk_p1) = sample_pt(p_p1.0, p_p1.1);

            if !hk_m1.is_finite() || !hk_0.is_finite() {
                audit.nan_inf_count += 1;
                continue;
            }

            let g_border = f64::from((hk_0 - hk_m1).abs());
            let g_left = f64::from((hk_m1 - hk_m2).abs());
            let g_right = f64::from((hk_p1 - hk_0).abs());
            let g_int = g_left.max(g_right);
            // Excess jump specifically at the chunk border over adjacent interior slopes
            let excess = g_border - g_int;
            if g_border > 3.5 && excess > 2.5 && g_border > g_int * 2.2 {
                if excess > max_d2_jump {
                    max_d2_jump = excess;
                    jump_pos = p_0;
                    let _ = write!(
                        jump_detail,
                        "border={} |dh|={g_border:.2}m vs interior_max={g_int:.2}m (hydro_m1={:.2}, hydro_0={:.2}, cnn_m1={dh_m1:.2}, cnn_0={dh_0:.2}, fin_m1={hf_m1:.2}, fin_0={hf_0:.2}, wet_m1={}, wet_0={})",
                        if east_west { "X%16==0" } else { "Z%16==0" },
                        hc_m1.base.height,
                        hc_0.base.height,
                        hc_m1.has_water(),
                        hc_0.has_water()
                    );
                }
            }

            if hc_m1.has_water() && hc_0.has_water() {
                let wj = f64::from((hc_0.river_water_y - hc_m1.river_water_y).abs());
                if wj > 1.5 && wj > max_w_jump {
                    max_w_jump = wj;
                    w_jump_pos = p_0;
                }
            }
            let _ = hc_m2;
        }

        if max_d2_jump > 2.5 {
            audit.seams.push(SeamFinding {
                kind: "height_border_seam",
                seed_label,
                seed,
                x: jump_pos.0,
                z: jump_pos.1,
                severity: max_d2_jump,
                detail: jump_detail,
            });
        }
        if max_w_jump > 1.5 {
            audit.seams.push(SeamFinding {
                kind: "water_border_seam",
                seed_label,
                seed,
                x: w_jump_pos.0,
                z: w_jump_pos.1,
                severity: max_w_jump,
                detail: format!("adjacent wet water_y jump={max_w_jump:.2}m across chunk border"),
            });
        }

        // TLS cache order-dependence test on first 4 pairs per seed (200 pairs total)
        if pair_idx < 4 {
            let chunk_b = if east_west { (cx + 1, cz) } else { (cx, cz + 1) };
            let sample_chunk_hash = |ccx: i32, ccz: i32| -> u64 {
                let mut h = 0xcbf2_9ce4_8422_2325_u64;
                let mut mix = |w: u32| {
                    h = (h ^ u64::from(w)).wrapping_mul(0x0000_0100_0000_01b3);
                };
                for lz in 0..16 {
                    for lx in 0..16 {
                        let wx = ccx * 16 + lx;
                        let wz = ccz * 16 + lz;
                        let hc = hydro.sample_column(f64::from(wx), f64::from(wz));
                        let dh = erosion.delta_h_at_with_hydro(wx, wz, &hc);
                        let hf = hc.base.height + dh;
                        for b in hc.to_bits() {
                            mix(b);
                        }
                        mix(dh.to_bits());
                        mix(hf.to_bits());
                        // Also test SurfaceRules determinism on border columns
                        if lx == 0 || lx == 15 || lz == 0 || lz == 15 {
                            let rel = Relief::from_final(erosion, wx, wz);
                            let bio = approx_biome(hf, hc.base.mountain, hc.base.coast, hc.base.continents);
                            let y = hf.floor() as i32;
                            let wd = if hc.has_water() {
                                Some(((hc.river_water_y.floor() as i32) - y).max(0))
                            } else if y < SEA_LEVEL as i32 {
                                Some(SEA_LEVEL as i32 - 1 - y)
                            } else {
                                None
                            };
                            let ti = TopInput {
                                x: wx,
                                z: wz,
                                y,
                                biome: bio,
                                relief: rel,
                                water_depth: wd,
                                field_height: hc.base.height,
                                ceiling: false,
                            };
                            let blk = rules.top_block_with_hydro(&ti, &hc);
                            mix(blk as u32);
                        }
                    }
                }
                h
            };

            erosion_cnn::clear_thread_cache();
            let ha_ab = sample_chunk_hash(cx, cz);
            let hb_ab = sample_chunk_hash(chunk_b.0, chunk_b.1);

            erosion_cnn::clear_thread_cache();
            let hb_ba = sample_chunk_hash(chunk_b.0, chunk_b.1);
            let ha_ba = sample_chunk_hash(cx, cz);

            if ha_ab != ha_ba || hb_ab != hb_ba {
                audit.cache_order_mismatches += 1;
                audit.seams.push(SeamFinding {
                    kind: "tls_cache_order_bug",
                    seed_label,
                    seed,
                    x: x_b,
                    z: z_b,
                    severity: 100.0,
                    detail: format!(
                        "A->B vs B->A mismatch after clear_thread_cache(): A({ha_ab:#x} vs {ha_ba:#x}), B({hb_ab:#x} vs {hb_ba:#x})"
                    ),
                });
            }
        }
    }
}

/// Class 3: Straight / grid-aligned rivers & collapsed/dead deltas.
fn check_rivers_and_deltas(
    erosion: &KeenisErosion,
    seed_label: &'static str,
    seed: u64,
    rng: &mut Rng,
    audit: &mut SeedAudit,
) {
    let hydro = erosion.hydro();

    // Scan 2 large 6km x 6km windows per seed (1 near origin/mid, 1 at large coords)
    let windows = [
        (rng.range_i32(-20_000, 20_000), rng.range_i32(-20_000, 20_000)),
        (rng.range_i32(-450_000, 450_000), rng.range_i32(-450_000, 450_000)),
    ];

    for (wx, wz) in windows {
        // Run 1 large 4km x 4km window + 1 extreme-coord 4km x 4km window
        let half = 2000.0;
        let x0 = f64::from(wx) - half;
        let z0 = f64::from(wz) - half;
        let x1 = f64::from(wx) + half;
        let z1 = f64::from(wz) + half;

        // 3a. Straight / grid-aligned rivers via trace_channels
        let edges = hydro.trace_channels(x0, z0, x1, z1, 16.0);
        audit.traced_edges_scanned += edges.len();

        let mut worst_rstr = 0.0_f64;
        let mut worst_edge_info: Option<(i32, i32, f64, f64, f64, u8, bool)> = None;
        let mut worst_jdrop = 0.0_f64;
        let mut worst_jpos = (0, 0);
        let mut worst_jdetail = String::new();

        for edge in &edges {
            if edge.points.len() < 12 {
                continue;
            }
            let mut arc = 0.0_f64;
            for w in edge.points.windows(2) {
                let dx = w[1].x - w[0].x;
                let dz = w[1].z - w[0].z;
                arc += (dx * dx + dz * dz).sqrt();
            }
            if arc >= 240.0 {
                let first = edge.points.first().unwrap();
                let last = edge.points.last().unwrap();
                let cdx = last.x - first.x;
                let cdz = last.z - first.z;
                let chord = (cdx * cdx + cdz * cdz).sqrt();
                let rstr = (chord / arc).min(1.0);
                let axis_align = (cdx.abs().max(cdz.abs()) / chord.max(1e-6)).min(1.0);
                // Prefer major rivers (higher flux / lower level) and long straight runs
                if rstr > 0.86 && rstr > worst_rstr {
                    worst_rstr = rstr;
                    let mid = &edge.points[edge.points.len() / 2];
                    worst_edge_info = Some((
                        mid.x.round() as i32,
                        mid.z.round() as i32,
                        arc,
                        axis_align,
                        mid.flux,
                        edge.level,
                        edge.is_split,
                    ));
                }
            }

            // Also check junction water drop along traced edges!
            if edge.junction && edge.parent_water_at_j.is_finite() {
                if let Some(last) = edge.points.last() {
                    let jdrop = (last.w - edge.parent_water_at_j).abs();
                    if jdrop > 6.0 && jdrop > worst_jdrop {
                        worst_jdrop = jdrop;
                        worst_jpos = (last.x.round() as i32, last.z.round() as i32);
                        worst_jdetail = format!(
                            "junction water mismatch={jdrop:.2}m (trib_w={:.2}, parent_w={:.2}, level={}, unwarp_fails={})",
                            last.w, edge.parent_water_at_j, edge.level, edge.unwarp_fails
                        );
                    }
                }
            }
        }

        if let Some((mx, mz, arc, axis_align, flux, level, is_split)) = worst_edge_info {
            audit.defects.push(Defect {
                class: "straight_river",
                subtype: if axis_align > 0.94 {
                    "grid_aligned_river".to_string()
                } else {
                    "overly_straight_river".to_string()
                },
                seed_label,
                seed,
                x: mx,
                z: mz,
                radius: 192,
                severity: (worst_rstr - 0.86) * 100.0 * (1.0 + (arc / 500.0).min(3.0)) * (1.0 + (flux / 50.0).min(2.0)),
                metric_value: worst_rstr,
                target_threshold: 0.86,
                notes: format!(
                    "Rstr={worst_rstr:.4}, arc={arc:.0}m, axis_align={axis_align:.3}, flux={flux:.1}, level={level}, split={is_split}"
                ),
            });
        }
        if worst_jdrop > 6.0 {
            audit.defects.push(Defect {
                class: "extreme_waterfall",
                subtype: "junction_water_cliff".to_string(),
                seed_label,
                seed,
                x: worst_jpos.0,
                z: worst_jpos.1,
                radius: 64,
                severity: worst_jdrop * 1.1,
                metric_value: worst_jdrop,
                target_threshold: 6.0,
                notes: worst_jdetail,
            });
        }

        // 3b. Collapsed / dead deltas & coastal headland domes at major mouths
        let mut mouths = hydro.mouths_in_rect(x0, z0, x1, z1);
        mouths.sort_by(|a, b| b.flux.total_cmp(&a.flux));
        for mouth in mouths.iter().take(2) {
            if mouth.flux < 4.0 {
                continue;
            }
            audit.mouths_scanned += 1;
            let mx = mouth.x.round() as i32;
            let mz = mouth.z.round() as i32;
            let patch = Patch::sample(erosion, mx - 64, mz - 64, 64, 2);

            let mut wet_river = 0usize;
            let mut split_cols = 0usize;
            let mut max_coastal_bump = 0.0_f32;
            let mut coastal_bump_pos = (mx, mz);

            for j in 0..patch.n {
                for i in 0..patch.n {
                    let idx = patch.idx(i, j);
                    if !patch.water_y[idx].is_nan() {
                        wet_river += 1;
                        if patch.is_split[idx] {
                            split_cols += 1;
                        }
                    } else if patch.coast[idx] > 0.45 && patch.h_final[idx] > SEA_LEVEL as f32 + 12.0 {
                        let bump = patch.h_final[idx] - SEA_LEVEL as f32;
                        if bump > max_coastal_bump {
                            max_coastal_bump = bump;
                            coastal_bump_pos = (patch.x0 + i as i32 * 2, patch.z0 + j as i32 * 2);
                        }
                    }
                }
            }

            let split_frac = if wet_river > 0 {
                split_cols as f64 / wet_river as f64
            } else {
                0.0
            };

            // Flag major mouths (high flux & long upstream) with zero split/distributaries
            if mouth.flux >= 12.0 && mouth.upstream_len >= 800.0 && split_cols == 0 && wet_river >= 10 {
                audit.defects.push(Defect {
                    class: "collapsed_delta",
                    subtype: "zero_distributary_major_mouth".to_string(),
                    seed_label,
                    seed,
                    x: mx,
                    z: mz,
                    radius: 128,
                    severity: mouth.flux.min(200.0) * 0.15 + (mouth.upstream_len / 1000.0).min(10.0),
                    metric_value: split_frac,
                    target_threshold: 0.05,
                    notes: format!(
                        "flux={:.1}, upstream_len={:.0}m, w_half={:.1}, level={}, wet_cols={wet_river}, split_cols=0",
                        mouth.flux, mouth.upstream_len, mouth.w_half, mouth.level
                    ),
                });
            }

            // Also check for perched water right at the estuary/mouth!
            check_water_patch(&patch, seed_label, seed, &mut audit.defects, &mut audit.nan_inf_count);

            if max_coastal_bump > 35.0 {
                audit.defects.push(Defect {
                    class: "collapsed_delta",
                    subtype: "coastal_headland_cliff_at_mouth".to_string(),
                    seed_label,
                    seed,
                    x: coastal_bump_pos.0,
                    z: coastal_bump_pos.1,
                    radius: 96,
                    severity: f64::from(max_coastal_bump) * 0.4,
                    metric_value: f64::from(max_coastal_bump),
                    target_threshold: 25.0,
                    notes: format!(
                        "steep coastal rise +{max_coastal_bump:.1}m above sea right beside river mouth (mouth_flux={:.1})",
                        mouth.flux
                    ),
                });
            }
        }
    }
}

/// Class 4: Geological eyesores, 2-4m periodic aliasing/striping, artificial domes, chopped cliffs, lowland pond spam.
fn check_geological_patch(
    patch: &Patch,
    seed_label: &'static str,
    seed: u64,
    out: &mut Vec<Defect>,
) {
    let n = patch.n;
    let mut checker_sum = 0.0_f64;
    let mut grad_sum = 0.0_f64;
    let mut stripe2_x = 0.0_f64;
    let mut stripe2_z = 0.0_f64;
    let mut stripe4_x = 0.0_f64;
    let mut stripe4_z = 0.0_f64;
    let mut land_cnt = 0usize;
    let mut mean_h = 0.0_f64;
    let mut mean_mtn = 0.0_f64;
    let mut mean_coast = 0.0_f64;

    let mut max_step = 0.0_f64;
    let mut step_pos = (patch.x0, patch.z0);
    let mut step_cnn = 0.0_f64;
    let mut step_hydro = 0.0_f64;

    for j in 0..n {
        for i in 0..n {
            let idx = patch.idx(i, j);
            let h = f64::from(patch.h_final[idx]);
            mean_h += h;
            mean_mtn += f64::from(patch.mountain[idx]);
            mean_coast += f64::from(patch.coast[idx]);
            if h > SEA_LEVEL + 1.0 && patch.water_y[idx].is_nan() {
                land_cnt += 1;
            }
            if i + 1 < n && j + 1 < n {
                let h00 = h;
                let h10 = f64::from(patch.h_final[patch.idx(i + 1, j)]);
                let h01 = f64::from(patch.h_final[patch.idx(i, j + 1)]);
                let h11 = f64::from(patch.h_final[patch.idx(i + 1, j + 1)]);
                let dx = (h10 - h00).abs();
                let dz = (h01 - h00).abs();
                grad_sum += dx + dz;
                checker_sum += (h00 - h10 - h01 + h11).abs();

                let s = dx.max(dz);
                if s > max_step {
                    max_step = s;
                    step_pos = (patch.x0 + i as i32 * patch.step, patch.z0 + j as i32 * patch.step);
                    let hh00 = f64::from(patch.h_hydro[idx]);
                    let hh10 = f64::from(patch.h_hydro[patch.idx(i + 1, j)]);
                    let hh01 = f64::from(patch.h_hydro[patch.idx(i, j + 1)]);
                    step_hydro = (hh10 - hh00).abs().max((hh01 - hh00).abs());
                    step_cnn = (s - step_hydro).abs();
                }
            }
        }
    }

    let total_cells = (n * n) as f64;
    mean_h /= total_cells;
    mean_mtn /= total_cells;
    mean_coast /= total_cells;

    // 2m and 4m periodic stripe energy along X and Z (detrended second difference)
    let mut denom_x = 1e-6_f64;
    let mut denom_z = 1e-6_f64;
    for j in 0..n {
        for i in 2..n - 2 {
            let h_m2 = f64::from(patch.h_final[patch.idx(i - 2, j)]);
            let h_m1 = f64::from(patch.h_final[patch.idx(i - 1, j)]);
            let h_0 = f64::from(patch.h_final[patch.idx(i, j)]);
            let h_p1 = f64::from(patch.h_final[patch.idx(i + 1, j)]);
            let h_p2 = f64::from(patch.h_final[patch.idx(i + 2, j)]);
            let d2 = h_m1 - 2.0 * h_0 + h_p1;
            let alt = if (i & 1) == 0 { 1.0 } else { -1.0 };
            stripe2_x += d2 * alt;
            let alt4 = match i & 3 {
                0 | 1 => 1.0,
                _ => -1.0,
            };
            stripe4_x += (h_m2 - 2.0 * h_0 + h_p2) * alt4;
            denom_x += d2.abs();
        }
    }
    for i in 0..n {
        for j in 2..n - 2 {
            let h_m2 = f64::from(patch.h_final[patch.idx(i, j - 2)]);
            let h_m1 = f64::from(patch.h_final[patch.idx(i, j - 1)]);
            let h_0 = f64::from(patch.h_final[patch.idx(i, j)]);
            let h_p1 = f64::from(patch.h_final[patch.idx(i, j + 1)]);
            let h_p2 = f64::from(patch.h_final[patch.idx(i, j + 2)]);
            let d2 = h_m1 - 2.0 * h_0 + h_p1;
            let alt = if (j & 1) == 0 { 1.0 } else { -1.0 };
            stripe2_z += d2 * alt;
            let alt4 = match j & 3 {
                0 | 1 => 1.0,
                _ => -1.0,
            };
            stripe4_z += (h_m2 - 2.0 * h_0 + h_p2) * alt4;
            denom_z += d2.abs();
        }
    }

    if land_cnt > n * n / 3 && grad_sum > 200.0 {
        let checker_ratio = checker_sum / grad_sum;
        let s2 = (stripe2_x.abs() / denom_x).max(stripe2_z.abs() / denom_z);
        let s4 = (stripe4_x.abs() / (denom_x * 2.0)).max(stripe4_z.abs() / (denom_z * 2.0));
        let alias_score = checker_ratio.max(s2).max(s4);
        if alias_score > 0.28 {
            out.push(Defect {
                class: "geological_aliasing",
                subtype: "periodic_grid_striping".to_string(),
                seed_label,
                seed,
                x: patch.x0 + (n as i32 * patch.step) / 2,
                z: patch.z0 + (n as i32 * patch.step) / 2,
                radius: 48,
                severity: alias_score * 30.0,
                metric_value: alias_score,
                target_threshold: 0.25,
                notes: format!(
                    "checker_ratio={checker_ratio:.3}, stripe2={s2:.3}, stripe4={s4:.3}, mean_h={mean_h:.1}, mean_mtn={mean_mtn:.2}"
                ),
            });
        }
    }

    // Extreme 1-block vertical cliff / chopped ledge
    if patch.step == 1 && max_step > 14.0 {
        out.push(Defect {
            class: "geological_aliasing",
            subtype: "extreme_1b_cliff_step".to_string(),
            seed_label,
            seed,
            x: step_pos.0,
            z: step_pos.1,
            radius: 48,
            severity: max_step,
            metric_value: max_step,
            target_threshold: 14.0,
            notes: format!(
                "1-block |dh|={max_step:.2}m (hydro_step={step_hydro:.2}m, cnn_contrib~={step_cnn:.2}m)"
            ),
        });
    }

    // Artificial circular dome check: scan interior local maxima at radius 10
    if patch.step == 1 && n >= 32 {
        let mut best_dome = 0.0_f64;
        let mut dome_pos = (0, 0);
        let mut dome_prom = 0.0_f64;
        let mut dome_sym = 0.0_f64;
        for j in 12..n - 12 {
            for i in 12..n - 12 {
                let hc = f64::from(patch.h_final[patch.idx(i, j)]);
                if hc < SEA_LEVEL + 10.0 {
                    continue;
                }
                // Check 8 points on ring r=10
                let ring_offs: [(isize, isize); 8] = [
                    (10, 0), (-10, 0), (0, 10), (0, -10),
                    (7, 7), (7, -7), (-7, 7), (-7, -7),
                ];
                let mut ring = [0.0_f64; 8];
                let mut sum = 0.0_f64;
                for (k, &(di, dj)) in ring_offs.iter().enumerate() {
                    let v = f64::from(patch.h_final[patch.idx((i as isize + di) as usize, (j as isize + dj) as usize)]);
                    ring[k] = v;
                    sum += v;
                }
                let avg = sum / 8.0;
                let prom = hc - avg;
                if prom < 12.0 {
                    continue;
                }
                let var = ring.iter().map(|v| (v - avg) * (v - avg)).sum::<f64>() / 8.0;
                let std = var.sqrt();
                let sym = 1.0 - (std / prom).min(1.0);
                // Very circular isolated pimple/dome
                if sym > 0.85 {
                    let score = prom * sym;
                    if score > best_dome {
                        best_dome = score;
                        dome_pos = (patch.x0 + i as i32, patch.z0 + j as i32);
                        dome_prom = prom;
                        dome_sym = sym;
                    }
                }
            }
        }
        if best_dome > 16.0 {
            out.push(Defect {
                class: "geological_aliasing",
                subtype: "artificial_circular_dome".to_string(),
                seed_label,
                seed,
                x: dome_pos.0,
                z: dome_pos.1,
                radius: 48,
                severity: best_dome * 0.7,
                metric_value: best_dome,
                target_threshold: 16.0,
                notes: format!(
                    "radial dome prominence={dome_prom:.1}m at r=10m, circularity={dome_sym:.3}"
                ),
            });
        }
    }

    // Lowland pond spam: count tiny disconnected wet components in lowland plains
    if mean_mtn < 0.15 && mean_coast < 0.25 && mean_h > SEA_LEVEL + 1.0 && mean_h < SEA_LEVEL + 55.0 {
        let mut vis = vec![false; n * n];
        let mut tiny_ponds = 0usize;
        let mut total_ponds = 0usize;
        let mut q = VecDeque::new();
        for j in 0..n {
            for i in 0..n {
                let idx = patch.idx(i, j);
                let is_wet = !patch.water_y[idx].is_nan() || f64::from(patch.h_final[idx]) < SEA_LEVEL;
                if !is_wet || vis[idx] {
                    continue;
                }
                vis[idx] = true;
                q.clear();
                q.push_back((i, j));
                let mut area = 0usize;
                while let Some((ci, cj)) = q.pop_front() {
                    area += 1;
                    for (ni, nj) in [
                        (ci.wrapping_sub(1), cj),
                        (ci + 1, cj),
                        (ci, cj.wrapping_sub(1)),
                        (ci, cj + 1),
                    ] {
                        if ni < n && nj < n {
                            let nidx = patch.idx(ni, nj);
                            if !vis[nidx]
                                && (!patch.water_y[nidx].is_nan()
                                    || f64::from(patch.h_final[nidx]) < SEA_LEVEL)
                            {
                                vis[nidx] = true;
                                q.push_back((ni, nj));
                            }
                        }
                    }
                }
                total_ponds += 1;
                if area < 36 {
                    tiny_ponds += 1;
                }
            }
        }
        if tiny_ponds >= 5 {
            out.push(Defect {
                class: "geological_aliasing",
                subtype: "lowland_pond_spam".to_string(),
                seed_label,
                seed,
                x: patch.x0 + (n as i32 * patch.step) / 2,
                z: patch.z0 + (n as i32 * patch.step) / 2,
                radius: 64,
                severity: tiny_ponds as f64 * 2.5,
                metric_value: tiny_ponds as f64,
                target_threshold: 4.0,
                notes: format!(
                    "tiny_ponds(<36b)={tiny_ponds}, total_wet_components={total_ponds} in {}x{} lowland patch (mean_h={mean_h:.1})",
                    n * patch.step as usize,
                    n * patch.step as usize
                ),
            });
        }
    }
}

/// Class 5: Karst & 3D overhang anomalies.
fn check_karst_anomalies(
    erosion: &KeenisErosion,
    karst: &KarstField,
    seed_label: &'static str,
    seed: u64,
    rng: &mut Rng,
    audit: &mut SeedAudit,
) {
    let hydro = erosion.hydro();
    let kbuf = karst.params().sinkhole_river_buffer;

    // Hunt for karst province + steep cliff sites
    let mut sites: Vec<(i32, i32)> = Vec::new();
    for _ in 0..160 {
        let x = rng.range_i32(-500_000, 500_000);
        let z = rng.range_i32(-500_000, 500_000);
        let prov = karst.province(f64::from(x), f64::from(z));
        if prov > 0.25 {
            let hc = hydro.sample_column(f64::from(x), f64::from(z));
            if hc.base.height > SEA_LEVEL as f32 + 12.0 {
                sites.push((x, z));
                if sites.len() >= 10 {
                    break;
                }
            }
        }
    }

    let mut worst_density_delta = 0.0_f32;
    let mut worst_density_pos = (0, 0, 0);
    let mut worst_sinkhole_step = 0.0_f32;
    let mut worst_sinkhole_pos = (0, 0);
    let mut worst_cavity_air = 0_i32;
    let mut worst_cavity_roof = 999_i32;
    let mut worst_cavity_pos = (0, 0, 0);
    let mut water_violations = 0usize;
    let mut water_viol_pos = (0, 0);
    let mut water_viol_detail = String::new();

    for (sx, sz) in sites.into_iter().take(6) {
        audit.karst_sites_scanned += 1;
        // Scan a 16x16 neighborhood at stride 2
        for dz in (-8..=8).step_by(2) {
            for dx in (-8..=8).step_by(2) {
                let x = sx + dx;
                let z = sz + dz;
                let hc = hydro.sample_column(f64::from(x), f64::from(z));
                let ctx = karst::column_context_from_erosion(erosion, x, z, kbuf);
                let sk = karst.sinkhole_delta_h(f64::from(x), f64::from(z), &ctx);

                if !sk.is_finite() || !ctx.height.is_finite() || !ctx.slope.is_finite() {
                    audit.nan_inf_count += 1;
                    continue;
                }

                // Check water safety invariant: if column has water, karst MUST be 0
                if hc.has_water() && sk != 0.0 {
                    water_violations += 1;
                    water_viol_pos = (x, z);
                    water_viol_detail = format!("sinkhole_delta_h={sk:.3} on wet column!");
                }

                // Check sinkhole 1-block steep rim
                if sk < -2.0 {
                    let ctx_n = karst::column_context_from_erosion(erosion, x + 1, z, kbuf);
                    let sk_n = karst.sinkhole_delta_h(f64::from(x + 1), f64::from(z), &ctx_n);
                    let step = (sk - sk_n).abs();
                    if step > worst_sinkhole_step {
                        worst_sinkhole_step = step;
                        worst_sinkhole_pos = (x, z);
                    }
                }

                // Sample 3D karst density in vertical slice below surface
                let top_y = (ctx.height + sk).floor() as i32;
                let y_lo = (top_y - 40).max(-60);
                let y_hi = (top_y + 4).min(1900);
                for y in (y_lo..=y_hi).step_by(2) {
                    let ks = karst.sample_3d(x, y, z, &ctx);
                    let dd = ks.total_density_delta();
                    if !dd.is_finite() {
                        audit.nan_inf_count += 1;
                        continue;
                    }
                    if hc.has_water() && dd != 0.0 {
                        water_violations += 1;
                        water_viol_pos = (x, z);
                        water_viol_detail = format!("3D karst density_delta={dd:.3} at y={y} on wet column!");
                    }
                    if dd.abs() > worst_density_delta {
                        worst_density_delta = dd.abs();
                        worst_density_pos = (x, y, z);
                    }
                }

                // Run full 3D cavity check on steep karst cliffs (pre-cache the 4 quart corners!)
                if ctx.slope > 0.45 && ctx.water_safety > 0.1 {
                    let x0 = x.div_euclid(4) * 4;
                    let z0 = z.div_euclid(4) * 4;
                    let c00 = karst::column_context_from_erosion(erosion, x0, z0, kbuf);
                    let c10 = karst::column_context_from_erosion(erosion, x0 + 4, z0, kbuf);
                    let c01 = karst::column_context_from_erosion(erosion, x0, z0 + 4, kbuf);
                    let c11 = karst::column_context_from_erosion(erosion, x0 + 4, z0 + 4, kbuf);
                    let s00 = karst.sinkhole_delta_h(f64::from(x0), f64::from(z0), &c00);
                    let s10 = karst.sinkhole_delta_h(f64::from(x0 + 4), f64::from(z0), &c10);
                    let s01 = karst.sinkhole_delta_h(f64::from(x0), f64::from(z0 + 4), &c01);
                    let s11 = karst.sinkhole_delta_h(f64::from(x0 + 4), f64::from(z0 + 4), &c11);
                    let pick_ctx = |cx: i32, cz: i32| -> (&karst::ColumnContext, f32) {
                        match (cx == x0, cz == z0) {
                            (true, true) => (&c00, s00),
                            (false, true) => (&c10, s10),
                            (true, false) => (&c01, s01),
                            (false, false) => (&c11, s11),
                        }
                    };
                    let (top_solid, cavities) = surface_model::column_cavities(
                        x,
                        z,
                        y_lo,
                        y_hi,
                        |cx, cz| -> FieldColumn {
                            let (c, s) = pick_ctx(cx, cz);
                            (f64::from(c.height + s), f64::from(c.mountain), f64::from(c.coast))
                        },
                        |_rx, _ry, _rz| 0.0,
                        |mx, my, mz| {
                            let (c, _) = pick_ctx(mx, mz);
                            karst.density_delta_3d(mx, my, mz, c)
                        },
                    );
                    if let Some(ts) = top_solid {
                        for cav in cavities {
                            let roof = ts - cav.ceiling_y + 1;
                            if cav.air_height > worst_cavity_air || (cav.air_height >= 6 && roof < worst_cavity_roof) {
                                if cav.air_height > worst_cavity_air {
                                    worst_cavity_air = cav.air_height;
                                    worst_cavity_roof = roof;
                                    worst_cavity_pos = (x, cav.ceiling_y, z);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    if water_violations > 0 {
        audit.defects.push(Defect {
            class: "karst_anomaly",
            subtype: "karst_water_safety_violation".to_string(),
            seed_label,
            seed,
            x: water_viol_pos.0,
            z: water_viol_pos.1,
            radius: 48,
            severity: 80.0 + water_violations as f64,
            metric_value: water_violations as f64,
            target_threshold: 0.0,
            notes: water_viol_detail,
        });
    }
    if worst_sinkhole_step > 6.0 {
        audit.defects.push(Defect {
            class: "karst_anomaly",
            subtype: "extreme_sinkhole_rim_step".to_string(),
            seed_label,
            seed,
            x: worst_sinkhole_pos.0,
            z: worst_sinkhole_pos.1,
            radius: 48,
            severity: f64::from(worst_sinkhole_step) * 2.0,
            metric_value: f64::from(worst_sinkhole_step),
            target_threshold: 6.0,
            notes: format!("1-block sinkhole_delta_h jump={worst_sinkhole_step:.2}m"),
        });
    }
    if worst_density_delta > 4.0 {
        audit.defects.push(Defect {
            class: "karst_anomaly",
            subtype: "extreme_3d_density_delta".to_string(),
            seed_label,
            seed,
            x: worst_density_pos.0,
            z: worst_density_pos.2,
            radius: 48,
            severity: f64::from(worst_density_delta) * 3.0,
            metric_value: f64::from(worst_density_delta),
            target_threshold: 4.0,
            notes: format!("|total_density_delta|={worst_density_delta:.2} at y={}", worst_density_pos.1),
        });
    }
    if worst_cavity_air >= 14 || (worst_cavity_air >= 6 && worst_cavity_roof <= 2) {
        audit.defects.push(Defect {
            class: "karst_anomaly",
            subtype: "unsupported_thin_roof_or_huge_overhang".to_string(),
            seed_label,
            seed,
            x: worst_cavity_pos.0,
            z: worst_cavity_pos.2,
            radius: 48,
            severity: f64::from(worst_cavity_air) * 1.5 + if worst_cavity_roof <= 2 { 15.0 } else { 0.0 },
            metric_value: f64::from(worst_cavity_air),
            target_threshold: 12.0,
            notes: format!(
                "3D cavity air_height={worst_cavity_air}m, roof_thickness={worst_cavity_roof}m at ceiling_y={}",
                worst_cavity_pos.1
            ),
        });
    }
}

/// Class 7: Submerged alpine GrassBlock/MossBlock/SnowBlock (`y >= 260` & `!dry`) + Relief symmetry.
fn check_submerged_alpine_and_relief(
    erosion: &KeenisErosion,
    rules: &SurfaceRules,
    seed_label: &'static str,
    seed: u64,
    rng: &mut Rng,
    river_sites: &[(i32, i32)],
    audit: &mut SeedAudit,
) {
    let hydro = erosion.hydro();
    let is_forbidden_wet = |b: Block| {
        matches!(
            b,
            Block::GrassBlock
                | Block::MossBlock
                | Block::SnowBlock
                | Block::PowderSnow
                | Block::Podzol
                | Block::Mycelium
        )
    };

    let mut violations = 0usize;
    let mut first_viol: Option<(i32, i32, i32, Block, String)> = None;

    // 7a. Sweep synthetic + real alpine wet columns (`y >= 260`, `!dry`) across biomes and reliefs
    let test_ys = [260_i32, 320, 480, 600, 900, 1350, 1750];
    let test_biomes = [
        Biome::JaggedPeaks,
        Biome::StonyPeaks,
        Biome::Meadow,
        Biome::SnowySlopes,
        Biome::Plains,
        Biome::Taiga,
    ];
    let test_reliefs = [
        Relief { d2: 0, d4: 0, steep: false },
        Relief { d2: 2, d4: 2, steep: false },
        Relief { d2: 6, d4: 8, steep: true },
    ];
    for &y in &test_ys {
        let x = rng.range_i32(-200_000, 200_000);
        let z = rng.range_i32(-200_000, 200_000);
        let mut hc = hydro.sample_column(f64::from(x), f64::from(z));
        hc.river_water_y = (y + 3) as f32;
        hc.river_is_lake = (y % 40) == 0;
        hc.river_distance = 1.0;
        hc.river_half_width = 6.0;
        for &bio in &test_biomes {
            for &rel in &test_reliefs {
                for wd in [1_i32, 3, 8] {
                    audit.w2_submerged_alpine_cols += 1;
                    let ti = TopInput {
                        x,
                        z,
                        y,
                        biome: bio,
                        relief: rel,
                        water_depth: Some(wd),
                        field_height: y as f32,
                        ceiling: false,
                    };
                    let blk = rules.top_block_with_hydro(&ti, &hc);
                    if is_forbidden_wet(blk) {
                        violations += 1;
                        if first_viol.is_none() {
                            first_viol = Some((
                                x,
                                z,
                                y,
                                blk,
                                format!("y={y}, wd={wd}, bio={bio:?}, d2={}, is_lake={}", rel.d2, hc.river_is_lake),
                            ));
                        }
                    }
                }
            }
        }
    }

    // 7b. Also scan real discovered river/tarn sites where terrain is wet at y >= 260
    for &(rx, rz) in river_sites {
        for dz in (-12..=12).step_by(4) {
            for dx in (-12..=12).step_by(4) {
                let x = rx + dx;
                let z = rz + dz;
                let hc = hydro.sample_column(f64::from(x), f64::from(z));
                if !hc.has_water() {
                    continue;
                }
                let hf = hc.base.height + erosion.delta_h_at_with_hydro(x, z, &hc);
                let y = hf.floor() as i32;
                if y < 260 {
                    continue;
                }
                let wd = ((hc.river_water_y.floor() as i32) - y).max(1);
                audit.w2_submerged_alpine_cols += 1;
                let rel = Relief::from_final(erosion, x, z);
                let bio = approx_biome(hf, hc.base.mountain, hc.base.coast, hc.base.continents);
                let ti = TopInput {
                    x,
                    z,
                    y,
                    biome: bio,
                    relief: rel,
                    water_depth: Some(wd),
                    field_height: hc.base.height,
                    ceiling: false,
                };
                let blk = rules.top_block_with_hydro(&ti, &hc);
                if is_forbidden_wet(blk) {
                    violations += 1;
                    if first_viol.is_none() {
                        first_viol = Some((
                            x,
                            z,
                            y,
                            blk,
                            format!("REAL alpine wet col: y={y}, wd={wd}, w={:.1}, is_lake={}", hc.river_water_y, hc.river_is_lake),
                        ));
                    }
                }
            }
        }
    }

    if let Some((vx, vz, vy, blk, detail)) = first_viol {
        audit.defects.push(Defect {
            class: "submerged_alpine_veg",
            subtype: "underwater_alpine_veg_or_snow".to_string(),
            seed_label,
            seed,
            x: vx,
            z: vz,
            radius: 48,
            severity: 60.0 + (violations as f64).min(50.0),
            metric_value: violations as f64,
            target_threshold: 0.0,
            notes: format!("block={blk:?} at y={vy}, count={violations} ({detail})"),
        });
    }

    // 7c. Relief::from_tops compass symmetry & 84-deg pinnacle check (run once on seed 0 to avoid 50x spam)
    if seed == 0 {
        // South-facing sheer cliff (h = 100 - 3*dz) vs North-facing sheer cliff (h = 100 + 3*dz)
        let r_north = Relief::from_tops(|_dx, dz| 100 + 3 * dz);
        let r_south = Relief::from_tops(|_dx, dz| 100 - 3 * dz);
        if r_north.steep != r_south.steep {
            audit.defects.push(Defect {
                class: "submerged_alpine_veg",
                subtype: "relief_compass_asymmetry".to_string(),
                seed_label,
                seed,
                x: 0,
                z: 0,
                radius: 16,
                severity: 12.0,
                metric_value: 1.0,
                target_threshold: 0.0,
                notes: format!(
                    "D2-P1-2: Relief::from_tops steep is compass-asymmetric (north_cliff.steep={} vs south_cliff.steep={})",
                    r_north.steep, r_south.steep
                ),
            });
        }
        // Symmetric 84-deg pinnacle: center=500, neighbors(±2)=480
        let r_pin = Relief::from_tops(|dx, dz| if dx == 0 && dz == 0 { 500 } else { 480 });
        let hc_dry = hydro.sample_column(0.0, 0.0);
        let ti_pin = TopInput {
            x: 0,
            z: 0,
            y: 500,
            biome: Biome::StonyPeaks,
            relief: r_pin,
            water_depth: None,
            field_height: 500.0,
            ceiling: false,
        };
        let pin_blk = rules.top_block_with_hydro(&ti_pin, &hc_dry);
        if matches!(pin_blk, Block::GrassBlock | Block::MossBlock) {
            audit.defects.push(Defect {
                class: "submerged_alpine_veg",
                subtype: "relief_pinnacle_grass".to_string(),
                seed_label,
                seed,
                x: 0,
                z: 0,
                radius: 16,
                severity: 10.0,
                metric_value: f64::from(r_pin.d2),
                target_threshold: 4.0,
                notes: format!(
                    "D2-P1-2: symmetric 84-deg pinnacle (center=500, nbrs=480) got d2={}, d4={} -> {pin_blk:?}",
                    r_pin.d2, r_pin.d4
                ),
            });
        }
    }
}

/// Class 8: Gravity-falling Gravel/Sand/RedSand on overhang ceilings (`ceiling: true`).
fn check_ceiling_falling_blocks(
    erosion: &KeenisErosion,
    rules: &SurfaceRules,
    seed_label: &'static str,
    seed: u64,
    rng: &mut Rng,
    audit: &mut SeedAudit,
) {
    let hydro = erosion.hydro();
    let is_falling = |b: Block| matches!(b, Block::Gravel | Block::Sand | Block::RedSand);
    let biomes = [
        Biome::Plains,
        Biome::Desert,
        Biome::Beach,
        Biome::Badlands,
        Biome::ErodedBadlands,
        Biome::StonyPeaks,
        Biome::JaggedPeaks,
        Biome::Swamp,
        Biome::River,
        Biome::Taiga,
    ];
    let ys = [64_i32, 72, 95, 160, 260, 420, 780, 1200];

    let mut violations = 0usize;
    let mut first_viol: Option<(i32, i32, i32, Block, Biome)> = None;

    for probe in 0..80 {
        let x = rng.range_i32(-500_000, 500_000);
        let z = rng.range_i32(-500_000, 500_000);
        let hc = hydro.sample_column(f64::from(x), f64::from(z));
        let y = ys[probe % ys.len()];
        let bio = biomes[probe % biomes.len()];
        let rel = Relief {
            d2: (probe % 7) as i32,
            d4: (probe % 9) as i32,
            steep: (probe & 1) == 0,
        };
        audit.w2_ceiling_probes += 1;
        let ti = TopInput {
            x,
            z,
            y,
            biome: bio,
            relief: rel,
            water_depth: None,
            field_height: y as f32,
            ceiling: true,
        };
        let blk = rules.top_block_with_hydro(&ti, &hc);
        if is_falling(blk) {
            violations += 1;
            if first_viol.is_none() {
                first_viol = Some((x, z, y, blk, bio));
            }
        }
    }

    if let Some((vx, vz, vy, blk, bio)) = first_viol {
        audit.defects.push(Defect {
            class: "ceiling_falling_block",
            subtype: "gravity_block_on_overhang_ceiling".to_string(),
            seed_label,
            seed,
            x: vx,
            z: vz,
            radius: 32,
            severity: 45.0 + (violations as f64).min(40.0),
            metric_value: violations as f64,
            target_threshold: 0.0,
            notes: format!("ceiling: true emitted {blk:?} at y={vy}, biome={bio:?} (count={violations}/80)"),
        });
    }
}

/// Class 9: Karst `water_safety` continuity across narrow stream `c.reach` + `4x8x4` cliff roof integrity.
fn check_karst_water_safety_and_roof(
    erosion: &KeenisErosion,
    karst: &KarstField,
    seed_label: &'static str,
    seed: u64,
    river_sites: &[(i32, i32)],
    audit: &mut SeedAudit,
) {
    let hydro = erosion.hydro();
    let kbuf = karst.params().sinkhole_river_buffer;

    let mut max_ws_jump = 0.0_f32;
    let mut jump_pos = (0, 0);
    let mut jump_detail = String::new();
    let mut wet_nonzero = 0usize;
    let mut wet_pos = (0, 0);

    // 9a. Walk 24-block transects across each discovered river site (especially narrow streams w_half <= 16)
    for &(rx, rz) in river_sites.iter().take(4) {
        let mut prev_ws: Option<(f32, f32, f32, bool)> = None;
        for dx in -20..=20 {
            let x = rx + dx;
            let z = rz;
            let hc = hydro.sample_column(f64::from(x), f64::from(z));
            let ctx = karst::column_context_from_erosion_with_hydro(erosion, x, z, &hc, kbuf);
            audit.w2_karst_reach_steps += 1;
            if hc.has_water() && ctx.water_safety > 0.0 {
                wet_nonzero += 1;
                wet_pos = (x, z);
            }
            if let Some((pws, pdist, pwh, pwet)) = prev_ws {
                let jump = (ctx.water_safety - pws).abs();
                if jump > max_ws_jump {
                    max_ws_jump = jump;
                    jump_pos = (x, z);
                    jump_detail = format!(
                        "|d(ws)|={jump:.3} ({pws:.3} -> {:.3}), dist=({pdist:.1} -> {:.1}), w_half=({pwh:.1} -> {:.1}), wet=({pwet} -> {})",
                        ctx.water_safety, hc.river_distance, hc.river_half_width, hc.has_water()
                    );
                }
            }
            prev_ws = Some((ctx.water_safety, hc.river_distance, hc.river_half_width, hc.has_water()));
        }
    }

    if wet_nonzero > 0 {
        audit.defects.push(Defect {
            class: "karst_water_safety",
            subtype: "wet_column_nonzero_water_safety".to_string(),
            seed_label,
            seed,
            x: wet_pos.0,
            z: wet_pos.1,
            radius: 48,
            severity: 75.0,
            metric_value: wet_nonzero as f64,
            target_threshold: 0.0,
            notes: format!("water_safety > 0 on {wet_nonzero} wet columns"),
        });
    }
    if max_ws_jump > 0.18 {
        audit.defects.push(Defect {
            class: "karst_water_safety",
            subtype: "water_safety_reach_discontinuity".to_string(),
            seed_label,
            seed,
            x: jump_pos.0,
            z: jump_pos.1,
            radius: 48,
            severity: f64::from(max_ws_jump) * 60.0,
            metric_value: f64::from(max_ws_jump),
            target_threshold: 0.18,
            notes: jump_detail,
        });
    }

    // 9b. 4x8x4 cliff roof integrity sweep across H mod 8 phases (D1-P0-2) on first 5 seeds
    if seed <= 42 || seed == terrain_seed(42069) {
        let mut max_roof_drop = 0_i32;
        let mut drop_h = 0.0_f32;
        let mut drop_pos = (0, 0);
        // Find a point with high karst province (prov > 0.7) for alcove/overhang test
        let mut test_pt = None;
        for step in 0..400 {
            let tx = step * 97 - 20_000;
            let tz = step * 131 + 10_000;
            if karst.province(f64::from(tx), f64::from(tz)) > 0.75 {
                test_pt = Some((tx, tz));
                break;
            }
        }
        if let Some((tx, tz)) = test_pt {
            for hi in 0..32 {
                let h_cliff = 112.0 + hi as f32 * 0.5;
                let ctx = karst::ColumnContext {
                    height: h_cliff,
                    slope: 1.35,
                    mountain: 0.7,
                    coast: 0.0,
                    water_safety: 1.0,
                };
                let y_lo = (h_cliff as i32 - 32).max(64);
                let y_hi = h_cliff as i32 + 4;
                let (top_base, _) = surface_model::column_cavities(
                    tx,
                    tz,
                    y_lo,
                    y_hi,
                    |_, _| (f64::from(h_cliff), 0.7, 0.0),
                    |_, _, _| 0.0,
                    |_, _, _| 0.0,
                );
                let (top_karst, _) = surface_model::column_cavities(
                    tx,
                    tz,
                    y_lo,
                    y_hi,
                    |_, _| (f64::from(h_cliff), 0.7, 0.0),
                    |_, _, _| 0.0,
                    |mx, my, mz| karst.density_delta_3d(mx, my, mz, &ctx),
                );
                if let (Some(tb), Some(tk)) = (top_base, top_karst) {
                    let drop = tb - tk;
                    if drop > max_roof_drop {
                        max_roof_drop = drop;
                        drop_h = h_cliff;
                        drop_pos = (tx, tz);
                    }
                }
            }
        }
        if max_roof_drop > 3 {
            audit.defects.push(Defect {
                class: "karst_water_safety",
                subtype: "trilinear_4x8x4_roof_collapse".to_string(),
                seed_label,
                seed,
                x: drop_pos.0,
                z: drop_pos.1,
                radius: 32,
                severity: f64::from(max_roof_drop) * 4.0,
                metric_value: f64::from(max_roof_drop),
                target_threshold: 3.0,
                notes: format!(
                    "D1-P0-2: 4x8x4 trilinear karst density dropped cliff top by {max_roof_drop}m at H={drop_h:.1} (H mod 8 = {:.1})",
                    drop_h.rem_euclid(8.0)
                ),
            });
        }
    }
}

/// Class 10: Post-CNN sea-level breach (`base_h > 62.0` dipping below `62.05` on dry land).
fn check_post_cnn_sea_breach(
    patch: &Patch,
    erosion: &KeenisErosion,
    seed_label: &'static str,
    seed: u64,
    audit: &mut SeedAudit,
) {
    let shore = SHORE_LEVEL as f32;
    let lo_floor = shore + 0.05;
    let mut breach_count = 0usize;
    let mut worst_dip = 0.0_f32;
    let mut worst_pos = (0, 0);
    let mut worst_detail = String::new();

    for j in 0..patch.n {
        for i in 0..patch.n {
            let idx = patch.idx(i, j);
            if !patch.water_y[idx].is_nan() {
                continue;
            }
            let base_h = patch.h_hydro[idx];
            if base_h <= shore {
                continue;
            }
            audit.w2_sea_breach_cols += 1;
            let h_fin = patch.h_final[idx];
            let target = if base_h >= lo_floor { lo_floor } else { shore };
            if h_fin < target - 1e-3 {
                let dip = target - h_fin;
                breach_count += 1;
                if dip > worst_dip {
                    worst_dip = dip;
                    let x = patch.x0 + i as i32 * patch.step;
                    let z = patch.z0 + j as i32 * patch.step;
                    worst_pos = (x, z);
                    let eroded_only = erosion.eroded_height_at(x, z);
                    worst_detail = format!(
                        "base_h={base_h:.3} > 62.0 dipped to h_final={h_fin:.3} (eroded_height_at={eroded_only:.3}, target>={target:.2})"
                    );
                }
            }
        }
    }

    if breach_count > 0 {
        audit.defects.push(Defect {
            class: "post_cnn_sea_breach",
            subtype: "dry_lowland_dipped_below_sea".to_string(),
            seed_label,
            seed,
            x: worst_pos.0,
            z: worst_pos.1,
            radius: 48,
            severity: 50.0 + f64::from(worst_dip) * 15.0,
            metric_value: f64::from(worst_dip),
            target_threshold: 0.0,
            notes: format!("{worst_detail}, count={breach_count}"),
        });
    }
}

/// Class 11: Unfiltered `LakeKind::Spill` micro-basin pond spam & alpine tarn elevation floor.
fn check_spill_micro_basin_spam(
    erosion: &KeenisErosion,
    seed_label: &'static str,
    seed: u64,
    rng: &mut Rng,
    audit: &mut SeedAudit,
) {
    let hydro = erosion.hydro();
    // Scan 2 random 4.8km x 4.8km L2 windows (12x12 = 144 L2 nodes = 23.04 km^2 each)
    for _ in 0..2 {
        let i0 = rng.range_i32(-800, 800);
        let j0 = rng.range_i32(-800, 800);
        audit.w2_spill_windows += 1;
        let lakes = hydro.lake_nodes(2, i0..=i0 + 11, j0..=j0 + 11);
        audit.w2_spill_lakes_total += lakes.len();

        let mut micro_spill_cnt = 0usize;
        let mut first_micro_pos = (0, 0);
        let mut first_micro_detail = String::new();
        for l in &lakes {
            // Isolated small lowland lake (r <= 20, level_y < 140)
            if l.radius <= 20.5 && l.level_y < 140.0 && l.level_y > SEA_LEVEL + 0.5 {
                let hc = hydro.sample_column(l.x, l.z);
                if hc.base.mountain < 0.20 && hc.base.coast < 0.30 {
                    micro_spill_cnt += 1;
                    if first_micro_detail.is_empty() {
                        first_micro_pos = (l.x.round() as i32, l.z.round() as i32);
                        first_micro_detail = format!(
                            "level_y={:.2}, r={:.1}, terminal={}, mtn={:.2}",
                            l.level_y, l.radius, l.terminal, hc.base.mountain
                        );
                    }
                }
            }
        }
        audit.w2_spill_micro_lakes += micro_spill_cnt;

        // Area is (12 * 400)^2 = 23.04 km^2; > 1.5 micro-basin lakes/km^2 (~35 lakes) is spam
        let density_per_km2 = micro_spill_cnt as f64 / 23.04;
        if density_per_km2 > 1.5 {
            audit.defects.push(Defect {
                class: "spill_micro_basin_spam",
                subtype: "excessive_l2_spill_micro_basins".to_string(),
                seed_label,
                seed,
                x: first_micro_pos.0,
                z: first_micro_pos.1,
                radius: 192,
                severity: density_per_km2 * 10.0,
                metric_value: density_per_km2,
                target_threshold: 1.5,
                notes: format!(
                    "micro_spill_lakes={micro_spill_cnt} ({density_per_km2:.2}/km^2, total_l2_lakes={}) in 4.8x4.8km window; sample: {first_micro_detail}",
                    lakes.len()
                ),
            });
        }
    }
}

/// Class 12: Extreme-coordinate (±10M..±30M) `dither` 1b resolution, `strata`/`det_sin` & `f64` precision/NaN.
fn check_extreme_coord_precision(
    erosion: &KeenisErosion,
    karst: &KarstField,
    rules: &SurfaceRules,
    seed_label: &'static str,
    seed: u64,
    audit: &mut SeedAudit,
) {
    let hydro = erosion.hydro();
    let kbuf = karst.params().sinkhole_river_buffer;
    let extreme_bases: [(i32, i32); 6] = [
        (10_000_000, -10_000_000),
        (-10_000_000, 10_000_000),
        (16_777_216, -16_777_216),
        (-16_777_216, 16_777_216),
        (29_999_968, -29_999_968),
        (-29_999_968, 29_999_968),
    ];

    let mut dither_collapse = false;
    let mut dither_pos = (0, 0);
    let mut dither_distinct = 16usize;

    let mut strata_collapse = false;
    let mut strata_pos = (0, 0);
    let mut strata_distinct = 16usize;

    for &(bx, bz) in &extreme_bases {
        // 12a. Dither 1b resolution over 16-block transect
        let mut d_dist = 0usize;
        let mut j_dist = 0usize;
        let mut s_dist = 0usize;
        let mut prev_d = dither::value_dither(bx, bz);
        let mut prev_j = dither::height_threshold_jitter(bx, bz);
        let mut prev_s = strata::strata_ledge_signal_antialiased(seed, bx, 320.0, bz, 320.0, 0.85);
        if !prev_d.is_finite() || !prev_j.is_finite() || !prev_s.is_finite() {
            audit.nan_inf_count += 1;
        }
        for dx in 1..=16 {
            let x = bx + dx;
            let vd = dither::value_dither(x, bz);
            let vj = dither::height_threshold_jitter(x, bz);
            let vs = strata::strata_ledge_signal_antialiased(seed, x, 320.0, bz, 320.0, 0.85);
            audit.w2_extreme_probes += 1;
            if !vd.is_finite() || !vj.is_finite() || !vs.is_finite() {
                audit.nan_inf_count += 1;
            }
            if (vd - prev_d).abs() > 1e-7 {
                d_dist += 1;
            }
            if (vj - prev_j).abs() > 1e-7 {
                j_dist += 1;
            }
            if (vs - prev_s).abs() > 1e-7 {
                s_dist += 1;
            }
            prev_d = vd;
            prev_j = vj;
            prev_s = vs;
        }
        if d_dist < 14 || j_dist < 14 {
            dither_collapse = true;
            dither_pos = (bx, bz);
            dither_distinct = d_dist.min(j_dist);
        }
        if s_dist < 12 && s_dist < strata_distinct {
            strata_collapse = true;
            strata_pos = (bx, bz);
            strata_distinct = s_dist;
        }

        // 12b. Full terrain pipeline NaN/Inf & finiteness check at ±10M..±30M
        let hc = hydro.sample_column(f64::from(bx), f64::from(bz));
        let dh = erosion.delta_h_at_with_hydro(bx, bz, &hc);
        let hf = hc.base.height + dh;
        let ctx = karst::column_context_from_erosion_with_hydro(erosion, bx, bz, &hc, kbuf);
        let sk = karst.sinkhole_delta_h(f64::from(bx), f64::from(bz), &ctx);
        let y = (hf + sk).floor() as i32;
        let ti = TopInput {
            x: bx,
            z: bz,
            y,
            biome: approx_biome(hf, hc.base.mountain, hc.base.coast, hc.base.continents),
            relief: Relief::from_field_slope(ctx.slope),
            water_depth: if hc.has_water() { Some(1) } else { None },
            field_height: hc.base.height,
            ceiling: false,
        };
        black_box(rules.top_block_with_hydro(&ti, &hc));
        if !hc.base.height.is_finite() || !dh.is_finite() || !hf.is_finite() || !sk.is_finite() || !ctx.slope.is_finite() {
            audit.nan_inf_count += 1;
            audit.defects.push(Defect {
                class: "extreme_coord_precision",
                subtype: "extreme_coord_nan_inf".to_string(),
                seed_label,
                seed,
                x: bx,
                z: bz,
                radius: 32,
                severity: 100.0,
                metric_value: 1.0,
                target_threshold: 0.0,
                notes: format!("NaN/Inf at ({bx},{bz}): base={}, dh={dh}, sk={sk}", hc.base.height),
            });
        }
    }

    if dither_collapse {
        audit.defects.push(Defect {
            class: "extreme_coord_precision",
            subtype: "dither_1b_resolution_collapse".to_string(),
            seed_label,
            seed,
            x: dither_pos.0,
            z: dither_pos.1,
            radius: 32,
            severity: 60.0,
            metric_value: dither_distinct as f64,
            target_threshold: 14.0,
            notes: format!("dither/jitter collapsed to {dither_distinct}/16 distinct steps at ({}, {})", dither_pos.0, dither_pos.1),
        });
    }
    if strata_collapse && seed == 0 {
        audit.defects.push(Defect {
            class: "extreme_coord_precision",
            subtype: "strata_f32_staircasing_at_30m".to_string(),
            seed_label,
            seed,
            x: strata_pos.0,
            z: strata_pos.1,
            radius: 32,
            severity: 22.0,
            metric_value: strata_distinct as f64,
            target_threshold: 12.0,
            notes: format!("D4-P0-2: strata_ledge_signal_antialiased had only {strata_distinct}/16 distinct 1b steps at ({}, {})", strata_pos.0, strata_pos.1),
        });
    }

    // 12c. det_sin phase accuracy at large angles (run once on seed 0)
    if seed == 0 {
        let mut max_err = 0.0_f64;
        let mut worst_arg = 0.0_f32;
        for &arg in &[10_000.0_f32, 100_000.0, 1_000_000.0] {
            let err = (f64::from(hash::det_sin(arg)) - f64::from(arg).sin()).abs();
            if err > max_err {
                max_err = err;
                worst_arg = arg;
            }
        }
        if max_err > 2e-4 {
            audit.defects.push(Defect {
                class: "extreme_coord_precision",
                subtype: "det_sin_large_angle_phase_drift".to_string(),
                seed_label,
                seed,
                x: worst_arg as i32,
                z: 0,
                radius: 16,
                severity: (max_err * 200.0).min(25.0),
                metric_value: max_err,
                target_threshold: 2e-4,
                notes: format!("D4-P1-3: |det_sin({worst_arg}) - f64::sin| = {max_err:.5} (> 2e-4)"),
            });
        }
    }
}

/// Class 13: Worst-case `upstream_land_len` / `flux_at` DAG latency spike & TLS tile-corner thrashing.
fn check_dag_and_thrash_latency(
    erosion: &KeenisErosion,
    seed_label: &'static str,
    seed: u64,
    rng: &mut Rng,
    audit: &mut SeedAudit,
) {
    let hydro = erosion.hydro();

    // 13a. Time `mouths_in_rect` (invokes `upstream_land_len` & `flux_at`) on 2 random 4km x 4km windows
    for _ in 0..2 {
        let wx = rng.range_i32(-250_000, 250_000);
        let wz = rng.range_i32(-250_000, 250_000);
        let t0 = Instant::now();
        let mouths = hydro.mouths_in_rect(
            f64::from(wx - 2000),
            f64::from(wz - 2000),
            f64::from(wx + 2000),
            f64::from(wz + 2000),
        );
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        black_box(mouths.len());
        audit.w2_dag_windows += 1;
        audit.w2_dag_ms_samples.push(ms);
        if ms > audit.w2_dag_max_ms {
            audit.w2_dag_max_ms = ms;
        }
        if ms > 150.0 {
            audit.defects.push(Defect {
                class: "dag_latency_spike",
                subtype: "mouths_in_rect_dag_spike".to_string(),
                seed_label,
                seed,
                x: wx,
                z: wz,
                radius: 256,
                severity: (ms / 10.0).min(80.0),
                metric_value: ms,
                target_threshold: 150.0,
                notes: format!("mouths_in_rect 4x4km took {ms:.2} ms (mouths={})", mouths.len()),
            });
        }
    }

    // 13b. Test direct-mapped `meso_slots`/`fine_slots` 2x2 corner ping-pong at (-20, -12) meso / (-20, 0) fine
    let corner_x = -20 * 64; // fine tile (-20, 0) border at x = -1280, z = 0
    let corner_z = 0;
    let t_th = Instant::now();
    for dz in -8..8 {
        for dx in -8..8 {
            black_box(erosion.delta_h_at(corner_x + dx, corner_z + dz));
        }
    }
    let thrash_ms = t_th.elapsed().as_secs_f64() * 1e3;
    if thrash_ms > audit.w2_thrash_max_ms {
        audit.w2_thrash_max_ms = thrash_ms;
    }
    if thrash_ms > 80.0 {
        audit.defects.push(Defect {
            class: "dag_latency_spike",
            subtype: "tls_tile_corner_thrash_spike".to_string(),
            seed_label,
            seed,
            x: corner_x,
            z: corner_z,
            radius: 32,
            severity: (thrash_ms / 8.0).min(60.0),
            metric_value: thrash_ms,
            target_threshold: 80.0,
            notes: format!("D5-P0-4: 16x16 chunk at fine tile corner (-20,0) took {thrash_ms:.2} ms"),
        });
    }
}

fn audit_one_seed(seed_idx: usize, seed_label: &'static str, seed: u64) -> SeedAudit {
    let mut audit = SeedAudit::default();
    let mut rng = Rng::new(seed ^ (seed_idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0x517C_C1B7);

    let field = Arc::new(KeenisField::new(seed));
    let hydro = Arc::new(KeenisHydro::from_field(Arc::clone(&field), Default::default()));
    let erosion = KeenisErosion::from_parts(seed, Arc::clone(&field), Arc::clone(&hydro));
    let karst = KarstField::new(seed);
    let rules = SurfaceRules::new(seed);

    // Clear thread cache before starting this seed
    erosion_cnn::clear_thread_cache();

    // 1. Discover targeted coordinates across regimes (rivers, mountains, gorges, lowlands, coasts, extreme coords)
    let mut river_sites: Vec<(i32, i32)> = Vec::new();
    let mut geo_sites: Vec<(i32, i32)> = Vec::new();

    // Probe 300 random + extreme coordinates per seed (10,800 probes total across 36 seeds!)
    for probe in 0..300 {
        let (x, z) = if probe < 40 {
            // Extreme coordinates: ±50k..±1M
            let mag = match probe % 4 {
                0 => 50_000,
                1 => 250_000,
                2 => 500_000,
                _ => 1_000_000,
            };
            let sx = if (probe & 4) == 0 { 1 } else { -1 };
            let sz = if (probe & 8) == 0 { 1 } else { -1 };
            (
                sx * mag + rng.range_i32(-8_000, 8_000),
                sz * mag + rng.range_i32(-8_000, 8_000),
            )
        } else {
            (rng.range_i32(-500_000, 500_000), rng.range_i32(-500_000, 500_000))
        };

        let hc = hydro.sample_column(f64::from(x), f64::from(z));
        if !hc.base.height.is_finite() {
            audit.nan_inf_count += 1;
            continue;
        }
        if hc.has_water() && river_sites.len() < 6 {
            river_sites.push((x, z));
        } else if hc.base.height > SEA_LEVEL as f32 + 2.0 && geo_sites.len() < 6 {
            // Collect mix of mountains, coasts, and lowlands
            let want_mtn = geo_sites.len() < 2 && hc.base.mountain > 0.45;
            let want_low = geo_sites.len() >= 2 && geo_sites.len() < 4 && hc.base.mountain < 0.12 && hc.base.coast < 0.25;
            let want_any = geo_sites.len() >= 4;
            if want_mtn || want_low || want_any {
                geo_sites.push((x, z));
            }
        }
        if river_sites.len() >= 6 && geo_sites.len() >= 6 {
            break;
        }
    }

    // Class 1 & 10: Perched water / broken levees / extreme waterfalls + post-CNN sea-level breach
    for (rx, rz) in &river_sites {
        audit.water_patches_scanned += 1;
        let patch = Patch::sample(&erosion, rx - 32, rz - 32, 64, 1);
        check_water_patch(&patch, seed_label, seed, &mut audit.defects, &mut audit.nan_inf_count);
        check_geological_patch(&patch, seed_label, seed, &mut audit.defects);
        check_post_cnn_sea_breach(&patch, &erosion, seed_label, seed, &mut audit);
    }

    // Class 4 & 10: Geological eyesores & aliasing + post-CNN sea-level breach on 64x64 stride-1 patches
    for (gx, gz) in &geo_sites {
        audit.geo_patches_scanned += 1;
        let patch = Patch::sample(&erosion, gx - 32, gz - 32, 64, 1);
        check_geological_patch(&patch, seed_label, seed, &mut audit.defects);
        check_water_patch(&patch, seed_label, seed, &mut audit.defects, &mut audit.nan_inf_count);
        check_post_cnn_sea_breach(&patch, &erosion, seed_label, seed, &mut audit);
    }

    // Class 2 & 14: Chunk-border seams + TLS cache order-dependence (600 pairs across 50 seeds)
    check_chunk_seams(&erosion, &karst, &rules, seed_label, seed, &mut rng, &mut audit);

    // Class 3: Straight rivers & collapsed deltas
    check_rivers_and_deltas(&erosion, seed_label, seed, &mut rng, &mut audit);

    // Class 5: Karst & 3D overhangs
    check_karst_anomalies(&erosion, &karst, seed_label, seed, &mut rng, &mut audit);

    // Class 7: Submerged alpine GrassBlock/MossBlock/SnowBlock + Relief symmetry
    check_submerged_alpine_and_relief(&erosion, &rules, seed_label, seed, &mut rng, &river_sites, &mut audit);

    // Class 8: Gravity-falling Gravel/Sand on overhang ceilings
    check_ceiling_falling_blocks(&erosion, &rules, seed_label, seed, &mut rng, &mut audit);

    // Class 9: Karst water_safety continuity across narrow stream c.reach + 4x8x4 cliff roof integrity
    check_karst_water_safety_and_roof(&erosion, &karst, seed_label, seed, &river_sites, &mut audit);

    // Class 11: Unfiltered LakeKind::Spill micro-basin pond spam count
    check_spill_micro_basin_spam(&erosion, seed_label, seed, &mut rng, &mut audit);

    // Class 12: Extreme-coordinate (±10M..±30M) dither 1b resolution & f64 precision/NaN
    check_extreme_coord_precision(&erosion, &karst, &rules, seed_label, seed, &mut audit);

    // Class 13: Worst-case upstream_land_len / flux_at DAG latency spike & TLS tile-corner thrash
    check_dag_and_thrash_latency(&erosion, seed_label, seed, &mut rng, &mut audit);

    audit
}

/// Class 6: Benchmark 200 diverse chunks (cold & warm) with full stage breakdown.
fn benchmark_latency(seeds: &[(&'static str, u64)]) -> Vec<ChunkTiming> {
    let mut timings = Vec::with_capacity(200);
    let mut rng = Rng::new(0xCAFE_BABE_1234_5678);

    // Benchmark across 10 diverse seeds, 20 chunks each (10 cold distant jumps + 10 warm adjacent steps)
    let bench_seeds = [0, 1, 4, 5, 7, 12, 17, 22, 35, 49];

    for &si in &bench_seeds {
        let (seed_label, seed) = seeds[si % seeds.len()];
        let field = Arc::new(KeenisField::new(seed));
        let hydro = Arc::new(KeenisHydro::from_field(Arc::clone(&field), Default::default()));
        let erosion = KeenisErosion::from_parts(seed, Arc::clone(&field), Arc::clone(&hydro));
        let karst = KarstField::new(seed);
        let rules = SurfaceRules::new(seed);
        let kbuf = karst.params().sinkhole_river_buffer;

        let mut base_cx = 0_i32;
        let mut base_cz = 0_i32;

        for ci in 0..20 {
            let cold = (ci % 2) == 0;
            let (cx, cz, regime) = if cold {
                erosion_cnn::clear_thread_cache();
                let (cx, cz, reg) = match ci / 2 {
                    0 => (rng.range_i32(-200, 200), rng.range_i32(-200, 200), "near_origin"),
                    1 => (rng.range_i32(-3000, 3000), rng.range_i32(-3000, 3000), "mid_range"),
                    2 => (rng.range_i32(3000, 4000), rng.range_i32(-4000, -3000), "far_50k"),
                    3 => (rng.range_i32(-32_000, -30_000), rng.range_i32(30_000, 32_000), "extreme_500k"),
                    4 => (rng.range_i32(60_000, 65_000), rng.range_i32(-65_000, -60_000), "extreme_1m"),
                    5 => (rng.range_i32(624_000, 626_000), rng.range_i32(-626_000, -624_000), "extreme_10m"),
                    6 => (rng.range_i32(1_874_000, 1_874_900), rng.range_i32(-1_874_900, -1_874_000), "extreme_30m"),
                    7 => (rng.range_i32(-5000, 5000), rng.range_i32(-5000, 5000), "random_80k"),
                    8 => (rng.range_i32(-25_000, 25_000), rng.range_i32(-25_000, 25_000), "random_400k"),
                    _ => (rng.range_i32(-500, 500), rng.range_i32(-500, 500), "random_8k"),
                };
                base_cx = cx;
                base_cz = cz;
                (cx, cz, reg)
            } else {
                (base_cx + 1, base_cz, "warm_adjacent")
            };

            let x0 = cx * 16;
            let z0 = cz * 16;

            // Stage 1: Field
            let t0 = Instant::now();
            let mut field_h = [0.0_f32; 256];
            for lz in 0..16 {
                for lx in 0..16 {
                    let c = field.sample_column(f64::from(x0 + lx), f64::from(z0 + lz));
                    field_h[(lz * 16 + lx) as usize] = black_box(c.height);
                }
            }
            let field_ms = t0.elapsed().as_secs_f64() * 1e3;

            // Stage 2: Hydro
            let t1 = Instant::now();
            let mut hcs = Vec::with_capacity(256);
            let mut wet_cols = 0usize;
            let mut max_h = -999.0_f32;
            let mut sum_mtn = 0.0_f32;
            for lz in 0..16 {
                for lx in 0..16 {
                    let hc = hydro.sample_column(f64::from(x0 + lx), f64::from(z0 + lz));
                    if hc.has_water() {
                        wet_cols += 1;
                    }
                    if hc.base.height > max_h {
                        max_h = hc.base.height;
                    }
                    sum_mtn += hc.base.mountain;
                    hcs.push(black_box(hc));
                }
            }
            let hydro_ms = t1.elapsed().as_secs_f64() * 1e3;

            // Stage 3: Erosion CNN + micro-relief
            let t2 = Instant::now();
            let mut h_final = [0.0_f32; 256];
            for lz in 0..16 {
                for lx in 0..16 {
                    let idx = (lz * 16 + lx) as usize;
                    let dh = erosion.delta_h_at_with_hydro(x0 + lx, z0 + lz, &hcs[idx]);
                    h_final[idx] = black_box(hcs[idx].base.height + dh);
                }
            }
            let erosion_ms = t2.elapsed().as_secs_f64() * 1e3;

            // Stage 4: Karst (province + sinkhole + 3D sample on active karst columns)
            let t3 = Instant::now();
            let mut karst_cols = 0usize;
            for lz in 0..16 {
                for lx in 0..16 {
                    let wx = x0 + lx;
                    let wz = z0 + lz;
                    let idx = (lz * 16 + lx) as usize;
                    let prov = karst.province(f64::from(wx), f64::from(wz));
                    if prov > 0.01 {
                        karst_cols += 1;
                        let ctx = karst::column_context_from_erosion(&erosion, wx, wz, kbuf);
                        let sk = karst.sinkhole_delta_h(f64::from(wx), f64::from(wz), &ctx);
                        h_final[idx] += black_box(sk);
                        if ctx.slope > 0.35 && ctx.water_safety > 0.0 {
                            let ty = h_final[idx].floor() as i32;
                            for y in ((ty - 24).max(-60)..=ty).step_by(4) {
                                black_box(karst.density_delta_3d(wx, y, wz, &ctx));
                            }
                        }
                    }
                }
            }
            let karst_ms = t3.elapsed().as_secs_f64() * 1e3;

            // Stage 5: Surface rules (using chunk-local height grid + Relief)
            let t4 = Instant::now();
            for lz in 0..16 {
                for lx in 0..16 {
                    let wx = x0 + lx;
                    let wz = z0 + lz;
                    let idx = (lz * 16 + lx) as usize;
                    let hc = &hcs[idx];
                    let hf = h_final[idx];
                    let y = hf.floor() as i32;
                    let rel = Relief::from_tops(|dx, dz| {
                        let nx = (lx + dx).clamp(0, 15);
                        let nz = (lz + dz).clamp(0, 15);
                        h_final[(nz * 16 + nx) as usize].floor() as i32
                    });
                    let bio = approx_biome(hf, hc.base.mountain, hc.base.coast, hc.base.continents);
                    let wd = if hc.has_water() {
                        Some(((hc.river_water_y.floor() as i32) - y).max(0))
                    } else if y < SEA_LEVEL as i32 {
                        Some(SEA_LEVEL as i32 - 1 - y)
                    } else {
                        None
                    };
                    let ti = TopInput {
                        x: wx,
                        z: wz,
                        y,
                        biome: bio,
                        relief: rel,
                        water_depth: wd,
                        field_height: field_h[idx],
                        ceiling: false,
                    };
                    black_box(rules.top_block_with_hydro(&ti, hc));
                }
            }
            let surface_ms = t4.elapsed().as_secs_f64() * 1e3;

            let total_ms = field_ms + hydro_ms + erosion_ms + karst_ms + surface_ms;
            timings.push(ChunkTiming {
                seed_label,
                seed,
                cx,
                cz,
                regime,
                cold,
                total_ms,
                ns_per_col: total_ms * 1e6 / 256.0,
                field_ms,
                hydro_ms,
                erosion_ms,
                karst_ms,
                surface_ms,
                wet_cols,
                max_h,
                mean_mtn: sum_mtn / 256.0,
                karst_cols,
            });
        }
    }

    timings
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((p / 100.0) * (sorted.len() - 1) as f64).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 8);
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out
}

fn write_cases_json(path: &str, top: &[&Defect]) {
    let mut out = String::from("[\n");
    for (i, d) in top.iter().enumerate() {
        let id = format!("adv_{:02}_{}", i + 1, d.class);
        let name = format!("{} ({}, {})", d.subtype, d.seed_label, d.class);
        let _ = writeln!(out, "  {{");
        let _ = writeln!(out, "    \"id\": \"{}\",", json_escape(&id));
        let _ = writeln!(out, "    \"name\": \"{}\",", json_escape(&name));
        let _ = writeln!(out, "    \"seed\": {},", d.seed);
        let _ = writeln!(out, "    \"x\": {},", d.x);
        let _ = writeln!(out, "    \"z\": {},", d.z);
        let _ = writeln!(out, "    \"radius\": {},", d.radius);
        let _ = writeln!(out, "    \"defect_class\": \"{}\",", json_escape(d.class));
        let _ = writeln!(out, "    \"metric_value\": {:.4},", d.metric_value);
        let _ = writeln!(out, "    \"target_threshold\": {:.4},", d.target_threshold);
        let _ = writeln!(out, "    \"notes\": \"{}\"", json_escape(&d.notes));
        if i + 1 < top.len() {
            out.push_str("  },\n");
        } else {
            out.push_str("  }\n");
        }
    }
    out.push_str("]\n");
    std::fs::write(path, out).expect("write adversarial cases json");
}

fn main() {
    let mut threads = 4usize;
    let mut json_path: Option<String> = None;
    let args: Vec<String> = std::env::args().collect();
    let mut ai = 1;
    while ai < args.len() {
        match args[ai].as_str() {
            "--threads" => {
                ai += 1;
                if ai < args.len() {
                    threads = args[ai].parse().unwrap_or(4);
                }
            }
            "--json" => {
                ai += 1;
                if ai < args.len() {
                    json_path = Some(args[ai].clone());
                }
            }
            _ => {}
        }
        ai += 1;
    }

    let t_start = Instant::now();
    let seeds = adversarial_seeds();
    println!(
        "=== keenis-terrain Adversarial Red-Team Fuzzer ({} seeds, {} threads) ===",
        seeds.len(),
        threads
    );

    let done_cnt = std::sync::atomic::AtomicUsize::new(0);
    let results = par_map(&seeds, threads, |idx, &(label, seed)| {
        let t_seed = Instant::now();
        let res = audit_one_seed(idx, label, seed);
        let n = done_cnt.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
        eprintln!(
            "  [{n:2}/{}] seed={label:<18} ({seed}) defects={} seams={} elapsed={:.1}s",
            seeds.len(),
            res.defects.len(),
            res.seams.len(),
            t_seed.elapsed().as_secs_f64()
        );
        res
    });

    let mut all_defects: Vec<Defect> = Vec::new();
    let mut all_seams: Vec<SeamFinding> = Vec::new();
    let mut total_cache_bugs = 0usize;
    let mut total_seam_pairs = 0usize;
    let mut total_water_patches = 0usize;
    let mut total_edges = 0usize;
    let mut total_mouths = 0usize;
    let mut total_geo_patches = 0usize;
    let mut total_karst_sites = 0usize;
    let mut total_nan_inf = 0usize;
    let mut total_w2_submerged = 0usize;
    let mut total_w2_ceiling = 0usize;
    let mut total_w2_karst_steps = 0usize;
    let mut total_w2_sea_cols = 0usize;
    let mut total_w2_spill_wins = 0usize;
    let mut total_w2_spill_lakes = 0usize;
    let mut total_w2_spill_micro = 0usize;
    let mut total_w2_extreme = 0usize;
    let mut total_w2_dag_wins = 0usize;
    let mut all_dag_ms: Vec<f64> = Vec::new();
    let mut max_thrash_ms = 0.0_f64;

    for r in results {
        all_defects.extend(r.defects);
        all_seams.extend(r.seams);
        total_cache_bugs += r.cache_order_mismatches;
        total_seam_pairs += r.seam_pairs_tested;
        total_water_patches += r.water_patches_scanned;
        total_edges += r.traced_edges_scanned;
        total_mouths += r.mouths_scanned;
        total_geo_patches += r.geo_patches_scanned;
        total_karst_sites += r.karst_sites_scanned;
        total_nan_inf += r.nan_inf_count;
        total_w2_submerged += r.w2_submerged_alpine_cols;
        total_w2_ceiling += r.w2_ceiling_probes;
        total_w2_karst_steps += r.w2_karst_reach_steps;
        total_w2_sea_cols += r.w2_sea_breach_cols;
        total_w2_spill_wins += r.w2_spill_windows;
        total_w2_spill_lakes += r.w2_spill_lakes_total;
        total_w2_spill_micro += r.w2_spill_micro_lakes;
        total_w2_extreme += r.w2_extreme_probes;
        total_w2_dag_wins += r.w2_dag_windows;
        all_dag_ms.extend(r.w2_dag_ms_samples);
        if r.w2_thrash_max_ms > max_thrash_ms {
            max_thrash_ms = r.w2_thrash_max_ms;
        }
    }
    all_dag_ms.sort_by(f64::total_cmp);

    println!("\n--- Coverage Summary (Wave 1 + Wave 2, 50 Seeds) ---");
    println!("seeds_scanned={}", seeds.len());
    println!("water_patches_scanned={total_water_patches}");
    println!("geo_patches_scanned={total_geo_patches}");
    println!("chunk_border_pairs_tested={total_seam_pairs}");
    println!("traced_river_edges_scanned={total_edges}");
    println!("major_river_mouths_scanned={total_mouths}");
    println!("karst_sites_scanned={total_karst_sites}");
    println!("w2_submerged_alpine_cols={total_w2_submerged}");
    println!("w2_ceiling_probes={total_w2_ceiling}");
    println!("w2_karst_reach_steps={total_w2_karst_steps}");
    println!("w2_post_cnn_sea_cols={total_w2_sea_cols}");
    println!(
        "w2_spill_windows={total_w2_spill_wins} (total_l2_lakes={total_w2_spill_lakes}, micro_lowland_lakes={total_w2_spill_micro}, avg={:.3}/km^2)",
        total_w2_spill_micro as f64 / (total_w2_spill_wins.max(1) as f64 * 23.04)
    );
    println!("w2_extreme_coord_probes={total_w2_extreme}");
    println!(
        "w2_dag_mouths_windows={total_w2_dag_wins} (p50={:.2} ms, p95={:.2} ms, max={:.2} ms) | thrash_corner_max={max_thrash_ms:.2} ms",
        percentile(&all_dag_ms, 50.0),
        percentile(&all_dag_ms, 95.0),
        *all_dag_ms.last().unwrap_or(&0.0),
    );
    println!("nan_inf_anomalies={total_nan_inf}");
    println!("tls_cache_order_mismatches={total_cache_bugs}");
    println!("total_defects_flagged={}", all_defects.len());
    println!("total_seams_flagged={}", all_seams.len());

    // Breakdown by defect class (Wave 1 + Wave 2 Classes 1-13)
    let classes = [
        "perched_water",
        "extreme_waterfall",
        "straight_river",
        "collapsed_delta",
        "geological_aliasing",
        "karst_anomaly",
        "submerged_alpine_veg",
        "ceiling_falling_block",
        "karst_water_safety",
        "post_cnn_sea_breach",
        "spill_micro_basin_spam",
        "extreme_coord_precision",
        "dag_latency_spike",
    ];
    println!("\n--- Defect Counts by Class (Classes 1-13) ---");
    for cls in classes {
        let count = all_defects.iter().filter(|d| d.class == cls).count();
        let max_sev = all_defects
            .iter()
            .filter(|d| d.class == cls)
            .map(|d| d.severity)
            .fold(0.0_f64, f64::max);
        println!("class={cls:<24} count={count:<5} max_severity={max_sev:.2}");
    }

    // Deduplicate nearby defects within same seed & class (keep highest severity)
    all_defects.sort_by(|a, b| b.severity.total_cmp(&a.severity));
    let mut deduped: Vec<Defect> = Vec::new();
    for d in all_defects {
        let dup = deduped.iter().any(|e| {
            e.seed == d.seed
                && e.class == d.class
                && (i64::from(e.x) - i64::from(d.x)).abs() < 256
                && (i64::from(e.z) - i64::from(d.z)).abs() < 256
        });
        if !dup {
            deduped.push(d);
        }
    }

    // Select Top 16 diverse worst-case defects (ensure representation across classes if available)
    let mut top_cases: Vec<&Defect> = Vec::new();
    for cls in classes {
        for d in deduped.iter().filter(|d| d.class == cls).take(2) {
            if top_cases.len() < 16 {
                top_cases.push(d);
            }
        }
    }
    for d in &deduped {
        if top_cases.len() >= 16 {
            break;
        }
        let already = top_cases.iter().any(|e| {
            e.seed == d.seed && e.x == d.x && e.z == d.z && e.class == d.class
        });
        if !already {
            top_cases.push(d);
        }
    }
    top_cases.sort_by(|a, b| b.severity.total_cmp(&a.severity));

    println!("\n--- Top {} Ugliest Discovered Failure Coordinates (Diverse Across Classes) ---", top_cases.len());
    for (i, d) in top_cases.iter().enumerate() {
        println!(
            "#{:02} [{}] {} | seed={} ({}) | pos=({}, {}) | sev={:.2} | val={:.3} (thresh={:.3}) | {}",
            i + 1,
            d.class,
            d.subtype,
            d.seed,
            d.seed_label,
            d.x,
            d.z,
            d.severity,
            d.metric_value,
            d.target_threshold,
            d.notes
        );
    }

    println!("\n--- Top 12 Raw Highest-Severity Defects Overall ---");
    for (i, d) in deduped.iter().take(12).enumerate() {
        println!(
            "RAW#{:02} [{}] {} | seed={} ({}) | pos=({}, {}) | sev={:.2} | val={:.3} | {}",
            i + 1,
            d.class,
            d.subtype,
            d.seed,
            d.seed_label,
            d.x,
            d.z,
            d.severity,
            d.metric_value,
            d.notes
        );
    }

    // Seams report
    all_seams.sort_by(|a, b| b.severity.total_cmp(&a.severity));
    println!("\n--- Class 14a: Chunk-Border Seams & TLS Cache Order Findings (Top 10 of {}) ---", all_seams.len());
    for (i, s) in all_seams.iter().take(10).enumerate() {
        println!(
            "SEAM#{:02} [{}] seed={} ({}) | pos=({}, {}) | sev={:.2} | {}",
            i + 1,
            s.kind,
            s.seed,
            s.seed_label,
            s.x,
            s.z,
            s.severity,
            s.detail
        );
    }

    if let Some(ref path) = json_path {
        write_cases_json(path, &top_cases);
        println!("\nWrote Top {} adversarial cases JSON to {path}", top_cases.len());
    }

    // Class 6 / 14b: Latency benchmark (single-threaded for accurate uncontended ms/chunk)
    println!("\n--- Class 14b: Chunk-Gen Latency Benchmark (200 diverse chunks: 100 cold + 100 warm, incl. +-10M/+-30M) ---");
    let mut timings = benchmark_latency(&seeds);

    let mut all_ms: Vec<f64> = timings.iter().map(|t| t.total_ms).collect();
    all_ms.sort_by(f64::total_cmp);
    let mut cold_ms: Vec<f64> = timings.iter().filter(|t| t.cold).map(|t| t.total_ms).collect();
    cold_ms.sort_by(f64::total_cmp);
    let mut warm_ms: Vec<f64> = timings.iter().filter(|t| !t.cold).map(|t| t.total_ms).collect();
    warm_ms.sort_by(f64::total_cmp);

    let report_dist = |label: &str, v: &[f64]| {
        let p50 = percentile(v, 50.0);
        let p95 = percentile(v, 95.0);
        let p99 = percentile(v, 99.0);
        let max = *v.last().unwrap_or(&0.0);
        println!(
            "LATENCY {label:<6} | p50={p50:.3} ms ({:.0} ns/col) | p95={p95:.3} ms ({:.0} ns/col) | p99={p99:.3} ms ({:.0} ns/col) | max={max:.3} ms ({:.0} ns/col)",
            p50 * 1e6 / 256.0,
            p95 * 1e6 / 256.0,
            p99 * 1e6 / 256.0,
            max * 1e6 / 256.0,
        );
    };
    report_dist("ALL", &all_ms);
    report_dist("COLD", &cold_ms);
    report_dist("WARM", &warm_ms);

    timings.sort_by(|a, b| b.total_ms.total_cmp(&a.total_ms));
    println!("\n--- Top 8 Slowest Outlier Chunks ---");
    for (i, t) in timings.iter().take(8).enumerate() {
        println!(
            "SLOW#{:02} seed={} ({}) chunk=({}, {}) [world=({}, {})] regime={} cold={} | total={:.3} ms ({:.0} ns/col) | field={:.3} hydro={:.3} erosion={:.3} karst={:.3} surf={:.3} | wet={} max_h={:.1} mtn={:.2} karst_cols={}",
            i + 1,
            t.seed,
            t.seed_label,
            t.cx,
            t.cz,
            t.cx * 16,
            t.cz * 16,
            t.regime,
            t.cold,
            t.total_ms,
            t.ns_per_col,
            t.field_ms,
            t.hydro_ms,
            t.erosion_ms,
            t.karst_ms,
            t.surface_ms,
            t.wet_cols,
            t.max_h,
            t.mean_mtn,
            t.karst_cols
        );
    }

    println!("\nTotal fuzzer wall time: {:.2}s", t_start.elapsed().as_secs_f64());
}
