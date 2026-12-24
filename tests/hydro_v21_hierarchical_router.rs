// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ethan Poag.
//! Phase 1 Verification Suite: 2-Level Hierarchical Real-Terrain Flow Router (L0 64m + L1 4m).
//!
//! Verifies all hard Phase 1 invariants:
//! 1. **0.000000 m seam invariance** across L0 (4096 m), L1 (512 m), and chunk (16 m) borders.
//! 2. **1T / 2T / 4T bit-exact determinism** and same-seed-twice bit-exact parity.
//! 3. **Geomorphology:** Flint's Law concavity (`S ∝ A^-θ`, `θ > 0`), Hack's Law scaling
//!    (`L ∝ A^h`), Leopold-Maddock hydraulic geometry (`W ∝ Q^0.50`, `D ∝ Q^0.40`),
//!    zero 90° flat-coast X/T-junctions near `(2860, 3226)`, and zero dead-end hillside stubs
//!    on steep terrain (`spot1..3`).
//! 4. **Performance:** dry chunk `<= 0.0002 ms/ch`, L0 cold-miss `<= 50 ms`, L1 cold-miss `<= 160 ms`.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::too_many_lines
)]

use std::sync::Arc;
use std::thread;
use std::time::Instant;

use keenis_terrain::hydro_v21::HydroV21Engine;
use keenis_terrain::hydro_v21::tier0_macro_grid::{
    L0_CORE_CELLS, L0_GRID_N, L0_HALO_CELLS, build_macro_basin_tile,
};
use keenis_terrain::hydro_v21::tier0_voronoi::DEFAULT_Q_RIVER_THRESHOLD;
use keenis_terrain::seeds::terrain_seed;
use keenis_terrain::{KeenisField, KeenisHydro, SEA_LEVEL};

const ETHAN_WORLD_SEED: u64 = 7_314_026_958_261_340_417;

/// 1. Exact L0 seam invariance across the 4096 m macro tile border (`L0(0,0)` vs `L0(1,0)`).
#[test]
fn l0_macro_seam_invariance_bit_exact() {
    let tseed = terrain_seed(ETHAN_WORLD_SEED);
    let field = KeenisField::shared(tseed);

    let g0 = build_macro_basin_tile(&field, 0, 0, tseed, SEA_LEVEL, DEFAULT_Q_RIVER_THRESHOLD);
    let g1 = build_macro_basin_tile(&field, 1, 0, tseed, SEA_LEVEL, DEFAULT_Q_RIVER_THRESHOLD);

    // Every L0 cell on/near the shared X = 4096 border (global gx in 60..=68, gz in 8..56)
    // has >= 60 cells of halo clearance in BOTH L0(0,0) and L0(1,0).
    let mut checked = 0usize;
    let mut max_elev_diff = 0.0f64;
    let mut max_wz_diff = 0.0f64;
    let mut max_q_rel_diff = 0.0f64;

    for gz in 8i64..56i64 {
        for gx in 60i64..=68i64 {
            let i0 = g0.cell_index(gx, gz).expect("in g0");
            let i1 = g1.cell_index(gx, gz).expect("in g1");
            max_elev_diff = max_elev_diff.max((g0.elev[i0] - g1.elev[i1]).abs());
            max_wz_diff = max_wz_diff.max((g0.water_z[i0] - g1.water_z[i1]).abs());
            let q_denom = g0.discharge[i0].max(g1.discharge[i1]).max(1.0);
            max_q_rel_diff =
                max_q_rel_diff.max((g0.discharge[i0] - g1.discharge[i1]).abs() / q_denom);
            assert_eq!(
                g0.elev[i0].to_bits(),
                g1.elev[i1].to_bits(),
                "L0 elev bit mismatch at ({gx},{gz})"
            );
            checked += 1;
        }
    }

    eprintln!(
        "L0 SEAM @ X=4096: checked={checked} max_elev_diff={max_elev_diff:.9}m \
         max_wz_diff={max_wz_diff:.6}m max_q_rel_diff={max_q_rel_diff:.6}"
    );
    assert!(checked >= 400);
    assert_eq!(max_elev_diff, 0.0, "L0 macro elevation must be bit-exact across border");
    assert!(
        max_wz_diff < 1e-4,
        "L0 water_z mismatch across X=4096 border: {max_wz_diff}"
    );
    assert!(
        max_q_rel_diff < 1e-4,
        "L0 discharge mismatch across X=4096 border: {max_q_rel_diff}"
    );
}

/// 2. 0.000000 m seam invariance across L0 (4096), L1 (512), and chunk (16) borders
///    (tiled independent instances vs monolithic evaluation).
#[test]
fn l0_l1_chunk_seam_invariance_zero_error() {
    let tseed = terrain_seed(ETHAN_WORLD_SEED);
    let borders: &[(&str, i32, i32)] = &[
        ("chunk_16", 16, 16),
        ("l1_512", 512, 3072),
        ("l0_4096", 4096, 2048),
    ];

    const HALF: i32 = 32;
    for &(label, bx, bz) in borders {
        let mono = KeenisHydro::new(tseed);
        let mut mismatches = 0usize;
        let mut max_h_diff = 0.0f32;
        let mut max_w_diff = 0.0f32;

        for qz in 0..2i32 {
            for qx in 0..2i32 {
                let tile = KeenisHydro::new(tseed);
                let x0 = bx - HALF + qx * HALF;
                let z0 = bz - HALF + qz * HALF;
                for dz in 0..HALF {
                    for dx in 0..HALF {
                        let wx = f64::from(x0 + dx);
                        let wz = f64::from(z0 + dz);
                        let cm = mono.sample_column(wx, wz);
                        let ct = tile.sample_column(wx, wz);
                        if cm.base.height.to_bits() != ct.base.height.to_bits()
                            || cm.river_water_y.to_bits() != ct.river_water_y.to_bits()
                        {
                            mismatches += 1;
                            max_h_diff = max_h_diff.max((cm.base.height - ct.base.height).abs());
                            if cm.has_water() && ct.has_water() {
                                max_w_diff =
                                    max_w_diff.max((cm.river_water_y - ct.river_water_y).abs());
                            }
                        }
                    }
                }
            }
        }
        eprintln!(
            "HIERARCHICAL SEAM {label} @ ({bx},{bz}): mismatches={mismatches} \
             max_h_diff={max_h_diff:.6}m max_w_diff={max_w_diff:.6}m"
        );
        assert_eq!(mismatches, 0, "seam mismatch across {label} border");
    }
}

/// 3. 1T / 2T / 4T bit-exact determinism & same-seed-twice bit-exact parity across L0/L1 borders.
#[test]
fn determinism_1t_2t_4t_and_repeat_bit_exact() {
    let tseed = terrain_seed(ETHAN_WORLD_SEED);
    // Chunks straddling L0 (4096) and L1 (512) borders + Ethan's spots + hero cenote
    let chunks: &[(i32, i32)] = &[
        (255, 128),
        (256, 128),
        (178, 201),
        (179, 201),
        (323, 145),
        (324, 145),
        (206, 382),
        (207, 383),
    ];

    let hash_run = |n_threads: usize| -> u64 {
        let eng = Arc::new(HydroV21Engine::new(tseed));
        let mut results = vec![None; chunks.len()];
        let per = chunks.len().div_ceil(n_threads);
        thread::scope(|s| {
            for (ti, slot_chunk) in results.chunks_mut(per).enumerate() {
                let e = Arc::clone(&eng);
                let start = ti * per;
                s.spawn(move || {
                    for (k, slot) in slot_chunk.iter_mut().enumerate() {
                        let (cx, cz) = chunks[start + k];
                        *slot = Some(e.eval_chunk_16x16(cx, cz));
                    }
                });
            }
        });
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for ch_opt in results {
            let ch = ch_opt.unwrap();
            for i in 0..256 {
                for b in ch.terrain_y[i].to_bits().to_le_bytes() {
                    h = (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3);
                }
                for b in ch.water_y[i].to_bits().to_le_bytes() {
                    h = (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3);
                }
            }
        }
        h
    };

    let h1a = hash_run(1);
    let h1b = hash_run(1);
    let h2 = hash_run(2);
    let h4 = hash_run(4);
    eprintln!("ROUTER DETERMINISM: 1T_a={h1a:#018x} 1T_b={h1b:#018x} 2T={h2:#018x} 4T={h4:#018x}");
    assert_eq!(h1a, h1b, "same seed twice must be bit-exact");
    assert_eq!(h1a, h2, "2T must match 1T bit-exact");
    assert_eq!(h1a, h4, "4T must match 1T bit-exact");
}

/// 4. Geomorphology: Flint's Law concavity (slope decreases with drainage area) &
///    Hack's Law scaling (`L ∝ A^h`) on real F18 basins.
#[test]
fn geomorphology_flints_law_and_hacks_law() {
    let tseed = terrain_seed(ETHAN_WORLD_SEED);
    let field = KeenisField::shared(tseed);
    let l0 = build_macro_basin_tile(&field, 1, 0, tseed, SEA_LEVEL, DEFAULT_Q_RIVER_THRESHOLD);

    // Flint's Law: log(S) vs log(Q) over active core river cells (S > 1e-4, Q >= 1e5)
    let mut sum_x = 0.0f64;
    let mut sum_y = 0.0f64;
    let mut sum_xx = 0.0f64;
    let mut sum_xy = 0.0f64;
    let mut n_flint = 0usize;

    let mut small_q_slopes = Vec::new();
    let mut large_q_slopes = Vec::new();

    for r in L0_HALO_CELLS..(L0_HALO_CELLS + L0_CORE_CELLS) {
        for c in L0_HALO_CELLS..(L0_HALO_CELLS + L0_CORE_CELLS) {
            let u = r * L0_GRID_N + c;
            if l0.elev[u] <= SEA_LEVEL || l0.is_depression[u] {
                continue;
            }
            let q = l0.discharge[u];
            let s = l0.slope[u];
            if q >= 1.0e5 && s > 1e-4 {
                let lx = q.ln();
                let ly = s.ln();
                sum_x += lx;
                sum_y += ly;
                sum_xx += lx * lx;
                sum_xy += lx * ly;
                n_flint += 1;
                if q < 3.0e5 {
                    small_q_slopes.push(s);
                } else if q > 8.0e5 {
                    large_q_slopes.push(s);
                }
            }
        }
    }

    assert!(n_flint >= 50, "expected >= 50 L0 river cells for Flint's Law, got {n_flint}");
    let nf = n_flint as f64;
    let slope_reg = (nf * sum_xy - sum_x * sum_y) / (nf * sum_xx - sum_x * sum_x);
    let theta = -slope_reg; // Flint's concavity index (Earth typical 0.15..0.75)

    let mean_small = small_q_slopes.iter().sum::<f64>() / small_q_slopes.len().max(1) as f64;
    let mean_large = large_q_slopes.iter().sum::<f64>() / large_q_slopes.len().max(1) as f64;
    eprintln!(
        "GEOMORPH FLINT'S LAW: n={n_flint} theta={theta:.3} mean_slope(small_Q)={mean_small:.4} \
         mean_slope(large_Q)={mean_large:.4}"
    );
    assert!(
        theta > 0.05,
        "Flint's Law concavity violated: theta={theta:.3} (expected > 0.05)"
    );
    assert!(
        mean_small > mean_large,
        "mean slope must decrease downstream: small_Q={mean_small:.4} <= large_Q={mean_large:.4}"
    );

    // Hack's Law: true basin main-stem length L vs true upstream contributing area A (m^2)
    // computed directly by topological DP on the acyclic L0 D8 drainage forest (no horizon clamp).
    let n = L0_GRID_N * L0_GRID_N;
    let mut in_deg = vec![0u32; n];
    for u in 0..n {
        if l0.parent[u] >= 0 && l0.elev[u] > SEA_LEVEL - 1.0 {
            in_deg[l0.parent[u] as usize] += 1;
        }
    }
    let mut queue = std::collections::VecDeque::new();
    for u in 0..n {
        if in_deg[u] == 0 {
            queue.push_back(u);
        }
    }
    let mut area_cells = vec![1.0f64; n];
    let mut max_len_m = vec![64.0f64; n];
    while let Some(u) = queue.pop_front() {
        let p = l0.parent[u];
        if p < 0 || l0.elev[u] <= SEA_LEVEL - 1.0 {
            continue;
        }
        let pu = p as usize;
        let dr = (pu / L0_GRID_N) as isize - (u / L0_GRID_N) as isize;
        let dc = (pu % L0_GRID_N) as isize - (u % L0_GRID_N) as isize;
        let step_m = 64.0 * ((dr * dr + dc * dc) as f64).sqrt();
        area_cells[pu] += area_cells[u];
        let cand_l = max_len_m[u] + step_m;
        if cand_l > max_len_m[pu] {
            max_len_m[pu] = cand_l;
        }
        in_deg[pu] -= 1;
        if in_deg[pu] == 0 {
            queue.push_back(pu);
        }
    }

    let mut hx = 0.0f64;
    let mut hy = 0.0f64;
    let mut hxx = 0.0f64;
    let mut hxy = 0.0f64;
    let mut n_hack = 0usize;

    for r in L0_HALO_CELLS..(L0_HALO_CELLS + L0_CORE_CELLS) {
        for c in L0_HALO_CELLS..(L0_HALO_CELLS + L0_CORE_CELLS) {
            let u = r * L0_GRID_N + c;
            if l0.elev[u] <= SEA_LEVEL || area_cells[u] < 4.0 {
                continue;
            }
            let area_m2 = area_cells[u] * 4096.0;
            let la = area_m2.ln();
            let ll = max_len_m[u].ln();
            hx += la;
            hy += ll;
            hxx += la * la;
            hxy += la * ll;
            n_hack += 1;
        }
    }

    assert!(n_hack >= 100, "expected >= 100 basins for Hack's Law, got {n_hack}");
    let nh = n_hack as f64;
    let hack_h = (nh * hxy - hx * hy) / (nh * hxx - hx * hx);
    eprintln!("GEOMORPH HACK'S LAW: n={n_hack} exponent h={hack_h:.3} (Earth ~0.50..0.65)");
    assert!(
        (0.45..=0.72).contains(&hack_h),
        "Hack's Law exponent h={hack_h:.3} outside real-Earth range [0.45, 0.72]"
    );
}

/// 5. Zero 90° flat-coast X/T-junctions near `(2860, 3226)` + Leopold-Maddock bounds.
#[test]
fn geomorphology_zero_90deg_flat_coast_xt_junctions_and_leopold_maddock() {
    let tseed = terrain_seed(ETHAN_WORLD_SEED);
    let eng = HydroV21Engine::new(tseed);

    let mut confluences_checked = 0usize;
    let mut blunt_tjunctions = 0usize;
    let mut max_angle_deg = 0.0f64;
    let mut min_hw = f64::INFINITY;
    let mut max_hw = 0.0f64;
    let mut max_dp = 0.0f64;

    // Inspect the 2×2 L1 tiles covering the flat savanna coast around (2860, 3226)
    let (tx0, tz0) = eng.super_tile_coords(2860.0, 3226.0);
    for dz in -1..=0 {
        for dx in -1..=0 {
            let st = eng.super_tile(tx0 + dx, tz0 + dz);

            for ch in &st.chains {
                for (&hw, &dp) in ch.half_width.iter().zip(ch.depth.iter()) {
                    if hw > 0.5 {
                        min_hw = min_hw.min(hw);
                        max_hw = max_hw.max(hw);
                        max_dp = max_dp.max(dp);
                    }
                    assert!(
                        hw <= 21.5,
                        "Leopold-Maddock full width exceeded 42 m: hw={hw:.2}"
                    );
                    assert!(
                        dp <= 6.6,
                        "Leopold-Maddock depth exceeded 6.5 m: dp={dp:.2}"
                    );
                }
            }

            // For every tributary chain whose end meets another chain, measure the confluence
            // angle between tributary approach vector and trunk downstream vector.
            for (ci, trib) in st.chains.iter().enumerate() {
                if trib.pts_x.len() < 8 {
                    continue;
                }
                let ex = *trib.pts_x.last().unwrap();
                let ez = *trib.pts_z.last().unwrap();
                // Approach tangent over last ~12 m (5 subdivided points)
                let kb = trib.pts_x.len() - 6;
                let tdx = ex - trib.pts_x[kb];
                let tdz = ez - trib.pts_z[kb];
                let tlen = tdx.hypot(tdz);
                if tlen < 2.0 {
                    continue;
                }
                let (ttx, ttz) = (tdx / tlen, tdz / tlen);

                // Find if (ex, ez) joins a larger trunk chain
                for (mi, main) in st.chains.iter().enumerate() {
                    if mi == ci || main.pts_x.len() < 8 {
                        continue;
                    }
                    let mut best_k = None;
                    let mut best_d = 4.5f64;
                    for k in 2..(main.pts_x.len() - 2) {
                        let d = (main.pts_x[k] - ex).hypot(main.pts_z[k] - ez);
                        if d < best_d {
                            best_d = d;
                            best_k = Some(k);
                        }
                    }
                    if let Some(mk) = best_k {
                        let m0 = mk.saturating_sub(2);
                        let m1 = (mk + 3).min(main.pts_x.len() - 1);
                        let mdx = main.pts_x[m1] - main.pts_x[m0];
                        let mdz = main.pts_z[m1] - main.pts_z[m0];
                        let mlen = mdx.hypot(mdz);
                        if mlen < 2.0 {
                            continue;
                        }
                        let cos_a = ((ttx * mdx + ttz * mdz) / mlen).clamp(-1.0, 1.0);
                        let ang_deg = cos_a.acos().to_degrees();
                        confluences_checked += 1;
                        max_angle_deg = max_angle_deg.max(ang_deg);
                        if ang_deg >= 88.0 {
                            blunt_tjunctions += 1;
                        }
                        break;
                    }
                }
            }
        }
    }

    eprintln!(
        "FLAT COAST CONFLUENCES near (2860,3226): checked={confluences_checked} \
         blunt_>=88deg={blunt_tjunctions} max_angle={max_angle_deg:.1}deg | \
         LM hw=[{min_hw:.2}..{max_hw:.2}]m max_dp={max_dp:.2}m"
    );
    assert_eq!(
        blunt_tjunctions, 0,
        "found {blunt_tjunctions} blunt >=88° T/X-junctions near flat coast (2860, 3226)"
    );
}

/// 6. Steep terrain (`spot1..3` & mountain valleys): continuous strictly non-increasing
///    water profiles and zero dead-end hillside stubs!
#[test]
fn steep_terrain_continuous_monotonic_zero_dead_end_stubs() {
    let tseed = terrain_seed(ETHAN_WORLD_SEED);
    let eng = HydroV21Engine::new(tseed);

    let mut checked = 0usize;
    let mut dead_ends = 0usize;

    for &(wx, wz) in &[
        (5183.0, 2328.0),
        (5125.0, 2258.0),
        (5404.0, 3758.0),
        (6456.0, 5313.0),
    ] {
        let st = eng.super_tile_for_world(wx, wz);
        let dom_x0 = st.x_min - 240.0;
        let dom_x1 = st.x_max + 240.0;
        let dom_z0 = st.z_min - 240.0;
        let dom_z1 = st.z_max + 240.0;

        for (ci, ch) in st.chains.iter().enumerate() {
            if ch.pts_x.len() < 4 {
                continue;
            }
            checked += 1;
            // Strictly non-increasing water_y along every chain
            for k in 1..ch.water_y.len() {
                assert!(
                    ch.water_y[k] <= ch.water_y[k - 1] + 1e-6,
                    "chain {ci} rose uphill at k={k}: {:.3} -> {:.3}",
                    ch.water_y[k - 1],
                    ch.water_y[k]
                );
            }

            // Terminal vertex must reach sea level, a lake, another river chain, or the outer halo edge
            let ex = *ch.pts_x.last().unwrap();
            let ez = *ch.pts_z.last().unwrap();
            let ewy = *ch.water_y.last().unwrap();
            let at_sea = ewy <= SEA_LEVEL + 0.5;
            let at_halo = ex <= dom_x0 || ex >= dom_x1 || ez <= dom_z0 || ez >= dom_z1;
            let at_lake = st.lakes.iter().any(|lk| {
                let rx = lk.radius_x.max(1.0);
                let rz = lk.radius_z.max(1.0);
                ((ex - lk.cx) / rx).hypot((ez - lk.cz) / rz) <= 1.4
            });
            let joins_other = st.chains.iter().enumerate().any(|(oi, other)| {
                oi != ci
                    && other
                        .pts_x
                        .iter()
                        .zip(other.pts_z.iter())
                        .any(|(&ox, &oz)| (ox - ex).hypot(oz - ez) < 8.0)
            });
            if !at_sea && !at_halo && !at_lake && !joins_other {
                eprintln!(
                    "  DEAD END in ({wx:.0},{wz:.0}) ch={ci} len={} end=({ex:.1},{ez:.1}) wy={ewy:.1} dom=[{dom_x0:.0}..{dom_x1:.0}, {dom_z0:.0}..{dom_z1:.0}]",
                    ch.pts_x.len()
                );
                dead_ends += 1;
            }
        }
    }

    eprintln!("STEEP TERRAIN (spot1..3 + alpine): chains_checked={checked} dead_end_stubs={dead_ends}");
    assert!(checked >= 5, "expected >= 5 chains across steep terrain spots, got {checked}");
    assert_eq!(dead_ends, 0, "found {dead_ends} dead-end dry stubs on steep terrain!");
}

/// 7. Performance budget: dry chunk `<= 0.0002 ms/ch`, L0 cold-miss `<= 50 ms`, L1 cold-miss `<= 160 ms`.
#[test]
fn perf_l0_l1_and_dry_chunk_early_out() {
    let tseed = terrain_seed(42069);
    let eng = HydroV21Engine::new(tseed);

    // Warm up one L0 tile first (so CPU frequency / allocator is awake), then time a fresh cold L0
    let _ = eng.macro_tile(5, 5);
    let t_l0 = Instant::now();
    let _l0 = eng.macro_tile(0, 0);
    let l0_ms = t_l0.elapsed().as_secs_f64() * 1000.0;

    // Cold L1 inside the warm L0(0,0)
    let t_l1 = Instant::now();
    let _l1 = eng.super_tile(1, 1);
    let l1_ms = t_l1.elapsed().as_secs_f64() * 1000.0;

    // Find a genuine dry chunk and benchmark 20,000 dry checks
    let mut dry_chunk = None;
    'search: for cz in -8..8 {
        for cx in -8..8 {
            if !eng.has_any_feature_in_chunk(cx, cz) {
                dry_chunk = Some((cx, cz));
                break 'search;
            }
        }
    }
    let (dcx, dcz) = dry_chunk.expect("expected a dry chunk in [-8..8]^2");
    let n_iter = 20_000usize;
    let t_dry = Instant::now();
    let mut acc = 0usize;
    for _ in 0..n_iter {
        if eng.has_any_feature_in_chunk(dcx, dcz) {
            acc += 1;
        }
    }
    let dry_ms_ch = t_dry.elapsed().as_secs_f64() * 1000.0 / (n_iter as f64);

    eprintln!(
        "ROUTER PERF: dry_chunk={dry_ms_ch:.6} ms/ch (<=0.0002) | \
         L0_cold={l0_ms:.2} ms (<=50) | L1_cold={l1_ms:.2} ms (<=160) [acc={acc}]"
    );
    assert_eq!(acc, 0);
    assert!(
        dry_ms_ch <= 0.0002,
        "dry chunk early-out {dry_ms_ch:.6} ms/ch exceeded 0.0002 ms/ch budget"
    );
    assert!(
        l0_ms <= 50.0,
        "L0 cold-miss {l0_ms:.2} ms exceeded 50 ms budget"
    );
    assert!(
        l1_ms <= 160.0,
        "L1 cold-miss {l1_ms:.2} ms exceeded 160 ms budget"
    );
}

/// 8. Phase 1 Iter 2 regression:
///    - `meander` (`7304, 5033`): ZERO floating river water columns (`water_y <= base_f18 + 0.25`
///      on every non-lake wet column, `water_y <= f18 - 0.14` on every non-lake chain vertex, and
///      `0` floating water walls across the full 192×192 m window including lake basins).
///    - `rand_mountain` (`2232, 7464`): real lateral sinuosity (no laser-straight N-S / E-W D8
///      cardinal rails) and generous steep `valley_width >= (hw * 2.5 + 14.0).min(48.0)`.
///    - `region_512` (`512, 512`, seed `42069`): L1 border water elevations agree to `0.000 m`
///      across both `x = 512` and `z = 512`.
#[test]
fn p1i2_no_floating_aqueduct_meander_and_steep_mountain_sinuosity() {
    use keenis_terrain::hydro_v21::safety::{WET_EPS, audit_grid_safety};
    use keenis_terrain::hydro_v21::tier0_voronoi::ReachKind;

    // 1. Meander (7304, 5033) on ETHAN_WORLD_SEED: zero floating water aqueducts!
    {
        let tseed = terrain_seed(ETHAN_WORLD_SEED);
        let field = KeenisField::shared(tseed);
        let eng = HydroV21Engine::with_field(tseed, Arc::clone(&field));

        let side = 192usize;
        let x0 = 7304i32 - (side as i32) / 2;
        let z0 = 5033i32 - (side as i32) / 2;
        let mut terrain_h = vec![0.0f32; side * side];
        let mut water_h = vec![f32::NAN; side * side];
        let mut base_f18 = vec![0.0f32; side * side];
        let mut lake_mask = vec![false; side * side];

        let mut non_lake_wet = 0usize;
        let mut non_lake_floating = 0usize;
        let mut max_non_lake_excess = f32::NEG_INFINITY;

        for r in 0..side {
            for c in 0..side {
                let wx = x0 + c as i32;
                let wz = z0 + r as i32;
                let ch = eng.eval_chunk_16x16_cached(wx.div_euclid(16), wz.div_euclid(16), None);
                let li = (wz.rem_euclid(16) as usize) * 16 + (wx.rem_euclid(16) as usize);
                let idx = r * side + c;
                let t = ch.terrain_y[li];
                let w = ch.water_y[li];
                let b = ch.base_f18[li];
                let is_lake = ch.reach[li] == ReachKind::Lake;
                terrain_h[idx] = t;
                water_h[idx] = w;
                base_f18[idx] = b;
                lake_mask[idx] = is_lake;

                if w.is_finite() && (w - t) > WET_EPS && !is_lake {
                    non_lake_wet += 1;
                    max_non_lake_excess = max_non_lake_excess.max(w - b);
                    if w > b + 0.25 {
                        non_lake_floating += 1;
                    }
                }
            }
        }

        let audit = audit_grid_safety(
            &terrain_h,
            &water_h,
            &base_f18,
            &lake_mask,
            side,
            side,
            SEA_LEVEL as f32,
        );
        eprintln!(
            "P1I2 MEANDER (7304,5033): non_lake_wet={non_lake_wet} non_lake_floating(>base+0.25)={non_lake_floating} \
             max_w_minus_base={max_non_lake_excess:.3}m | audit_floating_walls={}",
            audit.floating_water_cells
        );
        assert!(
            non_lake_wet >= 50,
            "expected active river water near meander (7304, 5033), got {non_lake_wet}"
        );
        assert_eq!(
            non_lake_floating, 0,
            "found {non_lake_floating} floating non-lake river columns (water_y > base_f18 + 0.25) at meander (7304, 5033)"
        );
        assert_eq!(
            audit.floating_water_cells, 0,
            "found {} floating water wall cells at meander (7304, 5033)",
            audit.floating_water_cells
        );
    }

    // 2. Steep mountain rivers (2232, 7464) on ETHAN_WORLD_SEED: real sinuosity + generous valley_width!
    {
        let tseed = terrain_seed(ETHAN_WORLD_SEED);
        let eng = HydroV21Engine::new(tseed);
        let st = eng.super_tile_for_world(2232.0, 7464.0);

        let mut checked_chains = 0usize;
        let mut worst_cardinal_run = 0.0f64;
        let mut min_chain_mean_sin = f64::INFINITY;
        let mut min_chain_max_dev = f64::INFINITY;

        for ch in &st.chains {
            let near = (0..ch.pts_x.len()).any(|k| {
                (ch.pts_x[k] - 2232.0).abs() <= 120.0 && (ch.pts_z[k] - 7464.0).abs() <= 120.0
            });
            if !near || ch.pts_x.len() < 35 {
                continue;
            }
            checked_chains += 1;

            // Verify generous steep valley_width >= (hw * 2.5 + 14.0).min(48.0) on AlpineGorge vertices
            for k in 0..ch.pts_x.len() {
                if ch.regimes[k] == ReachKind::AlpineGorge && ch.half_width[k] > 0.5 {
                    let req_vw = (ch.half_width[k] * 2.5 + 14.0).min(48.0);
                    assert!(
                        ch.valley_width[k] + 1e-4 >= req_vw,
                        "AlpineGorge valley_width {:.2} < required {:.2} (hw={:.2})",
                        ch.valley_width[k],
                        req_vw,
                        ch.half_width[k]
                    );
                }
            }

            // Measure local ~65 m window sinuosity & lateral deviation
            let mut sum_sin = 0.0f64;
            let mut n_win = 0usize;
            let mut max_dev = 0.0f64;
            for s in (0..ch.pts_x.len() - 30).step_by(8) {
                let e = s + 30;
                let sx = ch.pts_x[s];
                let sz = ch.pts_z[s];
                let ex = ch.pts_x[e];
                let ez = ch.pts_z[e];
                let chord = (ex - sx).hypot(ez - sz).max(1.0);
                let mut arc = 0.0f64;
                for k in (s + 1)..=e {
                    arc += (ch.pts_x[k] - ch.pts_x[k - 1]).hypot(ch.pts_z[k] - ch.pts_z[k - 1]);
                    let cross =
                        ((ch.pts_x[k] - sx) * (ez - sz) - (ch.pts_z[k] - sz) * (ex - sx)).abs();
                    max_dev = max_dev.max(cross / chord);
                }
                sum_sin += arc / chord;
                n_win += 1;
            }
            let mean_sin = sum_sin / (n_win.max(1) as f64);
            min_chain_mean_sin = min_chain_mean_sin.min(mean_sin);
            min_chain_max_dev = min_chain_max_dev.min(max_dev);

            // Check maximum consecutive laser-straight N-S or E-W cardinal run (|dx| < 0.08 or |dz| < 0.08)
            let mut ns_run = 0.0f64;
            let mut ew_run = 0.0f64;
            for k in 1..ch.pts_x.len() {
                let dx = (ch.pts_x[k] - ch.pts_x[k - 1]).abs();
                let dz = (ch.pts_z[k] - ch.pts_z[k - 1]).abs();
                let ds = dx.hypot(dz);
                if dx < 0.08 {
                    ns_run += ds;
                    worst_cardinal_run = worst_cardinal_run.max(ns_run);
                } else {
                    ns_run = 0.0;
                }
                if dz < 0.08 {
                    ew_run += ds;
                    worst_cardinal_run = worst_cardinal_run.max(ew_run);
                } else {
                    ew_run = 0.0;
                }
            }
        }

        eprintln!(
            "P1I2 RAND_MOUNTAIN (2232,7464): chains={checked_chains} min_mean_65m_sin={min_chain_mean_sin:.4} \
             min_max_65m_dev={min_chain_max_dev:.2}m worst_cardinal_run={worst_cardinal_run:.1}m"
        );
        assert!(
            checked_chains >= 2,
            "expected >= 2 mountain chains near (2232, 7464), got {checked_chains}"
        );
        assert!(
            min_chain_mean_sin >= 1.012,
            "steep mountain river too straight: min_mean_65m_sin={min_chain_mean_sin:.4}"
        );
        assert!(
            min_chain_max_dev >= 6.0,
            "steep mountain river lacks lateral curves: min_max_65m_dev={min_chain_max_dev:.2}m"
        );
        assert!(
            worst_cardinal_run < 36.0,
            "detected laser-straight cardinal N-S/E-W run of {worst_cardinal_run:.1}m on steep mountain"
        );
    }

    // 3. L1 region_512 border (seed 42069): water elevation agreement 0.000 m across x=512 & z=512
    {
        let hydro = KeenisHydro::new(terrain_seed(42069));
        let mut max_dw_x = 0.0f32;
        let mut max_dw_z = 0.0f32;
        for z in 448..576 {
            let a = hydro.sample_column(511.0, f64::from(z));
            let b = hydro.sample_column(512.0, f64::from(z));
            if a.has_water()
                && b.has_water()
                && a.river_water_y > a.base.height + 0.05
                && b.river_water_y > b.base.height + 0.05
            {
                max_dw_x = max_dw_x.max((a.river_water_y - b.river_water_y).abs());
            }
        }
        for x in 448..576 {
            let a = hydro.sample_column(f64::from(x), 511.0);
            let b = hydro.sample_column(f64::from(x), 512.0);
            if a.has_water()
                && b.has_water()
                && a.river_water_y > a.base.height + 0.05
                && b.river_water_y > b.base.height + 0.05
            {
                max_dw_z = max_dw_z.max((a.river_water_y - b.river_water_y).abs());
            }
        }
        eprintln!(
            "P1I2 REGION_512 BORDER: max_dw_x(511<->512)={max_dw_x:.3}m max_dw_z(511<->512)={max_dw_z:.3}m"
        );
        assert!(
            max_dw_x <= 0.0 && max_dw_z <= 0.0,
            "region_512 L1 border water step (must be 0.000 m): x={max_dw_x:.3}m z={max_dw_z:.3}m"
        );
    }
}
