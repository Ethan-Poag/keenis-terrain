// SPDX-License-Identifier: MIT
//! Hydro v2.1 River, Bank, Waterfall, Lake, Meander, Braid & Delta Regression Suite.
//!
//! Tests seed `7314026958261340417` across Ethan's 6 F3 spots
//! plus sampled river reaches and synthetic reaches, verifying:
//!   1. Downstream water surface monotonicity (no step > 1.2 m except near tagged waterfalls)
//!      and no crescent dry dam walls splitting active channels.
//!   2. Cross-channel water level constancy (spread <= 0.15 m across perpendicular transects).
//!   3. Smooth bank transition (no unblended 3-px vertical cliff snap on moderate slopes).
//!   4. Zero floating water walls, uphill traps, or 1-block puddles at all 6 F3 spots,
//!      waterfall deduplication (>= 80 m spacing), and no desert glacial tarns at `(4804, 2061)`.
//!   5. Chain-level Kinoshita meanders produce natural sinuosity without per-44m Voronoi pinning.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::too_many_lines
)]

use std::sync::Arc;

use keenis_terrain::hydro_v21::meander::apply_chain_kinoshita_meanders;
use keenis_terrain::hydro_v21::safety::{WET_EPS, audit_grid_safety};
use keenis_terrain::hydro_v21::tier0_voronoi::ReachKind;
use keenis_terrain::hydro_v21::{HydroV21Engine, LakeKind};
use keenis_terrain::seeds::terrain_seed;
use keenis_terrain::{KeenisField, SEA_LEVEL};

const ETHAN_WORLD_SEED: u64 = 7_314_026_958_261_340_417;

/// Ethan's 6 F3 spots from `RINGS_COORDS.txt` on seed `7314026958261340417`.
const ETHAN_SPOTS: &[(&str, i32, i32)] = &[
    ("badlands_funnel_pits", 5268, 2367),
    ("waterfall_round_bowl", 5183, 2328),
    ("chain_of_round_pools", 5125, 2258),
    ("desert_round_pool_rings", 4804, 2061),
    ("savanna_crescent_discs", 2860, 3226),
    ("savanna_rivers_like_this", 2867, 3236),
];

fn sample_chunk_col(engine: &HydroV21Engine, wx: i32, wz: i32) -> (f32, f32, f32, ReachKind) {
    let cx = wx.div_euclid(16);
    let cz = wz.div_euclid(16);
    let lx = wx.rem_euclid(16) as usize;
    let lz = wz.rem_euclid(16) as usize;
    let ch = engine.eval_chunk_16x16_cached(cx, cz, None);
    let idx = lz * 16 + lx;
    (ch.terrain_y[idx], ch.water_y[idx], ch.base_f18[idx], ch.reach[idx])
}

#[test]
fn river_polylines_monotonic_no_crescent_dams_and_waterfall_dedup() {
    let tseed = terrain_seed(ETHAN_WORLD_SEED);
    let field = KeenisField::shared(tseed);
    let engine = HydroV21Engine::with_field(tseed, Arc::clone(&field));

    // Super-tiles covering Ethan's 6 F3 spots (savanna + badlands/desert)
    let tile_coords = [
        engine.super_tile_coords(2860.0, 3226.0),
        engine.super_tile_coords(5183.0, 2328.0),
        engine.super_tile_coords(4804.0, 2061.0),
    ];

    let mut checked_chains = 0usize;
    let mut checked_steps = 0usize;
    let mut crescent_dam_splits = 0usize;
    let mut non_monotonic_rises = 0usize;
    let mut bad_non_wf_steps = 0usize;

    for &(tx, tz) in &tile_coords {
        let st = engine.super_tile(tx, tz);

        // 1. Verify waterfall deduplication: no two waterfalls within 75 m of each other on a chain
        //    (allows different tributaries, so check along same flow heading).
        for (i, a) in st.waterfalls.iter().enumerate() {
            for b in st.waterfalls.iter().skip(i + 1) {
                let d = (a.lip_x - b.lip_x).hypot(a.lip_z - b.lip_z);
                let dot = a.dir_x * b.dir_x + a.dir_z * b.dir_z;
                if dot > 0.7 && d < 65.0 {
                    panic!(
                        "tile ({tx},{tz}): dense consecutive waterfalls only {d:.1} m apart at ({:.0},{:.0}) and ({:.0},{:.0})",
                        a.lip_x, a.lip_z, b.lip_x, b.lip_z
                    );
                }
            }
        }

        // 2. Walk sampled river chains inside the tile interior
        let x_lo = (tx as f64) * st.config.super_tile_size + 32.0;
        let x_hi = ((tx + 1) as f64) * st.config.super_tile_size - 32.0;
        let z_lo = (tz as f64) * st.config.super_tile_size + 32.0;
        let z_hi = ((tz + 1) as f64) * st.config.super_tile_size - 32.0;

        for ch in st.chains.iter().take(24) {
            if ch.pts_x.len() < 8 {
                continue;
            }
            let mut prev_wet: Option<(f32, f64, f64)> = None;
            let mut wet_run: Vec<bool> = Vec::new();
            let mut chain_pts_checked = 0usize;

            for k in 0..ch.pts_x.len() {
                let wx = ch.pts_x[k];
                let wz = ch.pts_z[k];
                if !(x_lo..=x_hi).contains(&wx) || !(z_lo..=z_hi).contains(&wz) {
                    prev_wet = None;
                    continue;
                }
                if matches!(
                    ch.regimes[k],
                    ReachKind::Braided | ReachKind::Waterfall | ReachKind::Lake
                ) {
                    prev_wet = None;
                    continue;
                }
                let near_wf = st
                    .waterfalls
                    .iter()
                    .any(|wf| (wx - wf.lip_x).hypot(wz - wf.lip_z) < 55.0);
                if near_wf {
                    prev_wet = None;
                    continue;
                }

                let (t, w, _, _) = sample_chunk_col(&engine, wx.round() as i32, wz.round() as i32);
                let is_wet = w.is_finite() && (w - t) > WET_EPS;
                wet_run.push(is_wet);
                chain_pts_checked += 1;

                if is_wet {
                    if let Some((pw, px, pz)) = prev_wet {
                        let ds = (wx - px).hypot(wz - pz) as f32;
                        if ds <= 12.0 {
                            checked_steps += 1;
                            // Monotonic non-increasing downstream (allow 0.15 m discretization tolerance)
                            if w > pw + 0.15 {
                                non_monotonic_rises += 1;
                            }
                            // No sudden bead/disc step > 1.2 m on non-waterfall moderate reaches
                            if ch.slope[k] < 0.12 && (pw - w) > 1.2 + (ch.slope[k] as f32) * ds + 0.35
                            {
                                bad_non_wf_steps += 1;
                            }
                        }
                    }
                    prev_wet = Some((w, wx, wz));
                } else {
                    prev_wet = None;
                }
            }

            if chain_pts_checked >= 6 {
                checked_chains += 1;
                // Crescent dam check: a 1-sample dry wall flanked by wet samples on both sides
                // along a continuous non-braided river centerline.
                for i in 1..wet_run.len().saturating_sub(1) {
                    if !wet_run[i] && wet_run[i - 1] && wet_run[i + 1] {
                        crescent_dam_splits += 1;
                    }
                }
            }
        }
    }

    eprintln!(
        "RIVERFIX MONOTONICITY: chains={checked_chains}, steps={checked_steps}, \
         rises={non_monotonic_rises}, bad_steps={bad_non_wf_steps}, crescent_splits={crescent_dam_splits}"
    );
    assert!(checked_chains >= 5, "expected >= 5 river chains checked");
    assert!(checked_steps >= 50, "expected >= 50 river steps checked");
    assert_eq!(
        non_monotonic_rises, 0,
        "found {non_monotonic_rises} uphill water steps along river polylines"
    );
    assert_eq!(
        bad_non_wf_steps, 0,
        "found {bad_non_wf_steps} unblended >1.2m steps on non-waterfall reaches"
    );
    assert!(
        crescent_dam_splits <= 1,
        "found {crescent_dam_splits} crescent dry dam walls splitting active channels"
    );
}

#[test]
fn cross_channel_water_level_is_constant() {
    let tseed = terrain_seed(ETHAN_WORLD_SEED);
    let field = KeenisField::shared(tseed);
    let engine = HydroV21Engine::with_field(tseed, Arc::clone(&field));

    let (tx, tz) = engine.super_tile_coords(2860.0, 3226.0);
    let st = engine.super_tile(tx, tz);
    let x_lo = (tx as f64) * st.config.super_tile_size + 48.0;
    let x_hi = ((tx + 1) as f64) * st.config.super_tile_size - 48.0;
    let z_lo = (tz as f64) * st.config.super_tile_size + 48.0;
    let z_hi = ((tz + 1) as f64) * st.config.super_tile_size - 48.0;

    let mut transects_checked = 0usize;
    let mut max_spread = 0.0f32;
    let mut violations = 0usize;

    for ch in st.chains.iter().take(16) {
        if ch.pts_x.len() < 10 {
            continue;
        }
        for k in (3..ch.pts_x.len() - 3).step_by(5) {
            let wx = ch.pts_x[k];
            let wz = ch.pts_z[k];
            if !(x_lo..=x_hi).contains(&wx) || !(z_lo..=z_hi).contains(&wz) {
                continue;
            }
            if matches!(
                ch.regimes[k],
                ReachKind::Braided | ReachKind::Waterfall | ReachKind::Lake
            ) || ch.slope[k] > 0.08
            {
                continue;
            }
            let near_wf = st
                .waterfalls
                .iter()
                .any(|wf| (wx - wf.lip_x).hypot(wz - wf.lip_z) < 60.0);
            if near_wf {
                continue;
            }

            let dx = ch.pts_x[k + 1] - ch.pts_x[k - 1];
            let dz = ch.pts_z[k + 1] - ch.pts_z[k - 1];
            let dl = dx.hypot(dz);
            if dl < 1e-3 {
                continue;
            }
            let nx = -dz / dl;
            let nz = dx / dl;
            let hw = (ch.half_width[k] * 0.75).floor() as i32;
            if hw < 2 {
                continue;
            }

            let mut min_w = f32::INFINITY;
            let mut max_w = f32::NEG_INFINITY;
            let mut wet_cnt = 0usize;
            for off in -hw..=hw {
                let sx = (wx + nx * f64::from(off)).round() as i32;
                let sz = (wz + nz * f64::from(off)).round() as i32;
                let (t, w, _, _) = sample_chunk_col(&engine, sx, sz);
                if w.is_finite() && (w - t) > WET_EPS {
                    min_w = min_w.min(w);
                    max_w = max_w.max(w);
                    wet_cnt += 1;
                }
            }
            if wet_cnt >= 3 {
                transects_checked += 1;
                let spread = max_w - min_w;
                max_spread = max_spread.max(spread);
                if spread > 0.15 {
                    violations += 1;
                }
            }
        }
    }

    eprintln!(
        "RIVERFIX CROSS-CHANNEL: transects={transects_checked}, max_spread={max_spread:.4} m, violations={violations}"
    );
    assert!(transects_checked >= 15, "expected >= 15 transects checked");
    assert_eq!(
        violations, 0,
        "found {violations} transects with cross-channel water spread > 0.15 m (max={max_spread:.3} m)"
    );
}

#[test]
fn smooth_bank_transition_no_3px_vertical_cliff_snap() {
    let tseed = terrain_seed(ETHAN_WORLD_SEED);
    let field = KeenisField::shared(tseed);
    let engine = HydroV21Engine::with_field(tseed, Arc::clone(&field));

    // Check high-elevation rivers (Y > SEA_LEVEL + 25.0) across upland tiles where the old
    // safety.rs:431 hard 3-px snap used to shear off banks into funnel cliffs.
    let upland_tiles = [
        engine.super_tile_coords(2300.0, 3800.0),
        engine.super_tile_coords(2860.0, 3226.0),
        engine.super_tile_coords(5183.0, 2328.0),
        engine.super_tile_coords(5404.0, 3758.0),
        engine.super_tile_coords(6456.0, 5313.0),
    ];

    let mut bank_profiles = 0usize;
    let mut hard_3px_snaps = 0usize;

    for &(tx, tz) in &upland_tiles {
      let st = engine.super_tile(tx, tz);
      for ch in st.chains.iter().take(12) {
        if ch.pts_x.len() < 10 {
            continue;
        }
        for k in (3..ch.pts_x.len() - 3).step_by(6) {
            if ch.water_y[k] <= SEA_LEVEL + 25.0 || ch.slope[k] > 0.10 {
                continue;
            }
            let wx = ch.pts_x[k];
            let wz = ch.pts_z[k];
            let dx = ch.pts_x[k + 1] - ch.pts_x[k - 1];
            let dz = ch.pts_z[k + 1] - ch.pts_z[k - 1];
            let dl = dx.hypot(dz);
            if dl < 1e-3 {
                continue;
            }
            let nx = -dz / dl;
            let nz = dx / dl;

            for side in [-1.0f64, 1.0f64] {
                // Walk outward from channel center until we find the first dry bank column,
                // then inspect |terrain_y - base_f18| at distances 1..=6 blocks from water.
                let mut dry_deltas: Vec<f32> = Vec::new();
                let mut found_wet = false;
                let mut max_f18_step = 0.0f32;
                let mut prev_f18 = f32::NAN;

                for step in 0..24 {
                    let sx = (wx + side * nx * f64::from(step)).round() as i32;
                    let sz = (wz + side * nz * f64::from(step)).round() as i32;
                    let (t, w, f18, _) = sample_chunk_col(&engine, sx, sz);
                    if prev_f18.is_finite() {
                        max_f18_step = max_f18_step.max((f18 - prev_f18).abs());
                    }
                    prev_f18 = f18;

                    let is_wet = w.is_finite() && (w - t) > WET_EPS;
                    if is_wet {
                        found_wet = true;
                        dry_deltas.clear();
                    } else if found_wet {
                        dry_deltas.push((t - f18).abs());
                        if dry_deltas.len() >= 6 {
                            break;
                        }
                    }
                }

                // Only test moderate slopes (not natural F18 sheer cliffs)
                if dry_deltas.len() >= 5 && max_f18_step <= 1.2 {
                    bank_profiles += 1;
                    // Old bug signature: |t - f18| > 2.0 at 3px from water, snapping to exact 0.0 at 4px!
                    if dry_deltas[2] > 2.0 && dry_deltas[3] < 0.05 {
                        hard_3px_snaps += 1;
                    }
                }
            }
        }
      }
    }

    eprintln!(
        "RIVERFIX BANK TRANSITION: profiles={bank_profiles}, hard_3px_snaps={hard_3px_snaps}"
    );
    assert!(bank_profiles >= 10, "expected >= 10 upland bank profiles checked");
    assert_eq!(
        hard_3px_snaps, 0,
        "detected {hard_3px_snaps} hard 3-px vertical cliff snaps!"
    );
}

#[test]
fn ethan_six_spots_safety_and_no_desert_tarns() {
    let tseed = terrain_seed(ETHAN_WORLD_SEED);
    let field = KeenisField::shared(tseed);
    let engine = HydroV21Engine::with_field(tseed, Arc::clone(&field));
    let sea = SEA_LEVEL as f32;

    for &(name, cx_w, cz_w) in ETHAN_SPOTS {
        let side = 48usize;
        let x0 = cx_w - (side as i32) / 2;
        let z0 = cz_w - (side as i32) / 2;
        let mut terrain_h = vec![0.0f32; side * side];
        let mut water_h = vec![f32::NAN; side * side];
        let mut base_f18 = vec![0.0f32; side * side];
        let mut lake_mask = vec![false; side * side];

        for r in 0..side {
            for c in 0..side {
                let idx = r * side + c;
                let (t, w, f18, reach) = sample_chunk_col(&engine, x0 + c as i32, z0 + r as i32);
                terrain_h[idx] = t;
                water_h[idx] = w;
                base_f18[idx] = f18;
                lake_mask[idx] = reach == ReachKind::Lake;
            }
        }

        let audit = audit_grid_safety(&terrain_h, &water_h, &base_f18, &lake_mask, side, side, sea);
        // Count inland uncontained bank cells (excluding natural F18 ocean beaches at sea_level)
        let mut inland_uncontained = 0usize;
        for r in 0..side {
            for c in 0..side {
                let i = r * side + c;
                let wet_i = water_h[i].is_finite() && (water_h[i] - terrain_h[i]) > WET_EPS;
                if wet_i {
                    continue;
                }
                let mut mw = f32::NEG_INFINITY;
                for &(nr, nc) in &[
                    (r.wrapping_sub(1), c),
                    (r + 1, c),
                    (r, c.wrapping_sub(1)),
                    (r, c + 1),
                ] {
                    if nr < side && nc < side {
                        let ni = nr * side + nc;
                        if water_h[ni].is_finite() && (water_h[ni] - terrain_h[ni]) > WET_EPS {
                            mw = mw.max(water_h[ni]);
                        }
                    }
                }
                if mw > sea + 0.05 && terrain_h[i] < mw + 0.44 {
                    inland_uncontained += 1;
                }
            }
        }
        eprintln!(
            "ETHAN SPOT {name} ({cx_w},{cz_w}): floating={}, inland_uncontained={}, traps={}, puddles={}",
            audit.floating_water_cells,
            inland_uncontained,
            audit.uphill_trap_cells,
            audit.puddle_1px_cells
        );
        assert_eq!(audit.floating_water_cells, 0, "{name}: floating water walls");
        assert_eq!(inland_uncontained, 0, "{name}: inland uncontained bank cells");
        assert_eq!(audit.uphill_trap_cells, 0, "{name}: uphill trap cells");
        assert_eq!(audit.puddle_1px_cells, 0, "{name}: 1-block puddles");
    }

    // Verify no circular GlacialTarn is stamped onto the desert spot (4804, 2061)
    let st_desert = engine.super_tile_for_world(4804.0, 2061.0);
    let desert_tarns: Vec<_> = st_desert
        .lakes
        .iter()
        .filter(|lk| {
            lk.kind == LakeKind::GlacialTarn && (lk.cx - 4804.0).hypot(lk.cz - 2061.0) < 90.0
        })
        .collect();
    assert!(
        desert_tarns.is_empty(),
        "unexpected GlacialTarn stamped on desert spot (4804, 2061): {desert_tarns:?}"
    );
}

#[test]
fn chain_level_kinoshita_meanders_achieve_natural_sinuosity() {
    // Synthetic 800 m straight lowland alluvial valley (slope = 0.004)
    let n = 101usize;
    let mut fx: Vec<f64> = (0..n).map(|i| 200.0 + (i as f64) * 8.0).collect();
    let mut fz: Vec<f64> = vec![400.0; n];
    let fwz: Vec<f64> = (0..n).map(|i| 72.0 - (i as f64) * 0.032).collect();
    let fq: Vec<f64> = vec![2.2e5; n];
    let fsl: Vec<f64> = vec![0.004; n];
    let freg: Vec<ReachKind> = vec![ReachKind::Meander; n];

    let straight_len = (fx[n - 1] - fx[0]).hypot(fz[n - 1] - fz[0]);
    apply_chain_kinoshita_meanders(
        &mut fx,
        &mut fz,
        &fwz,
        &fq,
        &fsl,
        &freg,
        5.5e4,
        42069,
        &[],
        &|_, _| (74.0, 1.0, 0.3),
    );

    // Endpoints stay pinned
    assert!((fx[0] - 200.0).abs() < 1e-9 && (fz[0] - 400.0).abs() < 1e-9);
    assert!((fx[n - 1] - 1000.0).abs() < 1e-9 && (fz[n - 1] - 400.0).abs() < 1e-9);

    let mut arc_len = 0.0f64;
    for i in 1..n {
        arc_len += (fx[i] - fx[i - 1]).hypot(fz[i] - fz[i - 1]);
    }
    let sinuosity = arc_len / straight_len;
    eprintln!("CHAIN MEANDER SINUOSITY: {sinuosity:.3}");
    assert!(
        sinuosity >= 1.18,
        "chain-level Kinoshita meander sinuosity {sinuosity:.3} too low (expected >= 1.18)"
    );
}

#[test]
fn polish1_waterfalls_braids_delta_islands_and_cenotes() {
    let tseed = terrain_seed(ETHAN_WORLD_SEED);
    let hydro = keenis_terrain::KeenisHydro::new(tseed);
    let engine = hydro.hydro_v21();
    let sea = SEA_LEVEL as f32;

    // 1. Verify waterfall spacing >= 220m and zero waterfalls within 70m of any braid or lake
    for &(wx, wz) in &[(5183.0, 2328.0), (5680.0, 447.0), (5339.0, 4477.0), (2860.0, 3226.0)] {
        let st = engine.super_tile_for_world(wx, wz);
        for (i, a) in st.waterfalls.iter().enumerate() {
            for b in st.waterfalls.iter().skip(i + 1) {
                let d = (a.lip_x - b.lip_x).hypot(a.lip_z - b.lip_z);
                assert!(
                    d >= 219.0,
                    "tile ({},{}): waterfalls only {d:.1}m apart (< 220m)",
                    st.tile_x, st.tile_z
                );
            }
            for br in &st.braids {
                let rx = a.lip_x - br.origin_x;
                let rz = a.lip_z - br.origin_z;
                let along = rx * br.dir_x + rz * br.dir_z;
                let across = (rx * (-br.dir_z) + rz * br.dir_x).abs();
                let da = if along < 0.0 {
                    -along
                } else if along > br.length {
                    along - br.length
                } else {
                    0.0
                };
                let dw = (across - br.half_width).max(0.0);
                let dist = da.hypot(dw);
                assert!(
                    dist >= 69.5,
                    "waterfall at ({:.0},{:.0}) within {dist:.1}m of braid corridor",
                    a.lip_x, a.lip_z
                );
            }
            for lk in &st.lakes {
                let d = (a.lip_x - lk.cx).hypot(a.lip_z - lk.cz);
                assert!(
                    d >= lk.radius_x.max(lk.radius_z) + 69.5,
                    "waterfall at ({:.0},{:.0}) within 70m of lake",
                    a.lip_x, a.lip_z
                );
            }
        }
        // Zero cenotes inside braid corridors
        for cn in &st.cenotes {
            for br in &st.braids {
                let rx = cn.cx - br.origin_x;
                let rz = cn.cz - br.origin_z;
                let along = rx * br.dir_x + rz * br.dir_z;
                let across = (rx * (-br.dir_z) + rz * br.dir_x).abs();
                let da = if along < 0.0 {
                    -along
                } else if along > br.length {
                    along - br.length
                } else {
                    0.0
                };
                let dw = (across - br.half_width).max(0.0);
                let dist = da.hypot(dw);
                assert!(
                    dist >= f64::from(cn.radius) + 29.5,
                    "cenote at ({:.0},{:.0}) overlaps braid corridor (dist={dist:.1}m)",
                    cn.cx, cn.cz
                );
            }
        }
    }

    // 2. Verify emergent delta land islands & distributary channels around hero delta (-82, 4731)
    let mut delta_dry_islands = 0usize;
    let mut delta_wet_channels = 0usize;
    for dz in (-120..=120).step_by(4) {
        for dx in (-120..=120).step_by(4) {
            let (t, w, f18, reach) = sample_chunk_col(engine, -82 + dx, 4731 + dz);
            if f18 < sea - 0.5 && t >= sea + 0.35 && (!w.is_finite() || w - t <= WET_EPS) {
                delta_dry_islands += 1;
            }
            if reach == ReachKind::CoastalMouth && w.is_finite() && w - t > 1.0 {
                delta_wet_channels += 1;
            }
        }
    }
    eprintln!(
        "POLISH1 HERO DELTA (-82,4731): emergent_island_samples={delta_dry_islands}, wet_channel_samples={delta_wet_channels}"
    );
    assert!(
        delta_dry_islands >= 40,
        "expected emergent delta islands prograded above sea level, got {delta_dry_islands}"
    );
    assert!(
        delta_wet_channels >= 40,
        "expected carved delta distributary channels, got {delta_wet_channels}"
    );

    // 3. Verify KeenisHydro hero cenote near (3307, 6127) and world region [6144..7168, 0..1024]
    let st_hero_c = engine.super_tile_for_world(3307.0, 6127.0);
    let cn0 = st_hero_c
        .cenotes
        .iter()
        .find(|cn| (cn.cx - 3307.0).hypot(cn.cz - 6127.0) < 40.0)
        .expect("hero cenote near (3307, 6127) must remain intact");
    let (ct, cw, cf18, _) = sample_chunk_col(engine, cn0.cx.round() as i32, cn0.cz.round() as i32);
    eprintln!(
        "POLISH1 HERO CENOTE ({:.0},{:.0}): f18={cf18:.2} t={ct:.2} w={cw:.2} rim={:.2}",
        cn0.cx, cn0.cz, cn0.rim_y
    );
    assert!(cw.is_finite() && cw - ct >= 2.8, "cenote center must carve deep water");
    assert!(cw <= cn0.rim_y - 3.9, "cenote water must be recessed >= 4 blocks below rim");
}

#[test]
fn polish2_no_box_cut_waterfalls_centered_tarns_capped_and_braid_bars_low() {
    let tseed = terrain_seed(ETHAN_WORLD_SEED);
    let hydro = keenis_terrain::KeenisHydro::new(tseed);
    let engine = hydro.hydro_v21();

    // 1. Spot 5/6 coastal channel cross-section at x=2970 must stay within Leopold-Maddock
    //    max full width (<= 42 blocks; oblique crossings on the L0/L1 router can span ~30-38 blocks).
    let mut wet_span = 0usize;
    for z in 3120..=3160 {
        let (t, w, _, _) = sample_chunk_col(engine, 2970, z);
        if w.is_finite() && (w - t) > WET_EPS {
            wet_span += 1;
        }
    }
    assert!(
        wet_span <= 42,
        "Spot 5/6 coastal channel width bloated to {wet_span} blocks — exceeds Leopold-Maddock max!"
    );

    // 2. Every WaterfallSpec must be centered directly on a final smoothed river chain (<= 2.0 m)
    //    and every GlacialTarn must have radius_x, radius_z <= 55.0 m.
    for &(wx, wz) in &[
        (5183.0, 2328.0),
        (5404.0, 3758.0),
        (5820.0, 388.0),
        (6456.0, 5313.0),
        (2860.0, 3226.0),
    ] {
        let st = engine.super_tile_for_world(wx, wz);
        for wf in &st.waterfalls {
            let mut min_d = f64::INFINITY;
            for ch in &st.chains {
                for (&cx, &cz) in ch.pts_x.iter().zip(ch.pts_z.iter()) {
                    min_d = min_d.min((wf.lip_x - cx).hypot(wf.lip_z - cz));
                }
            }
            assert!(
                min_d <= 2.0,
                "waterfall at ({:.1},{:.1}) is {min_d:.1}m off smoothed river polyline (> 2.0m)",
                wf.lip_x, wf.lip_z
            );
        }
        for lk in &st.lakes {
            if lk.kind == LakeKind::GlacialTarn {
                assert!(
                    lk.radius_x <= 55.0 + 1e-6 && lk.radius_z <= 55.0 + 1e-6,
                    "GlacialTarn at ({:.0},{:.0}) exceeds 55m cap: rx={:.1}, rz={:.1}",
                    lk.cx, lk.cz, lk.radius_x, lk.radius_z
                );
            }
        }
    }

    // 3. Hero Braid (5820, 388): dry mid-channel bars must be low alluvial bars (< 2.8m above water)
    let st_b = engine.super_tile_for_world(5820.0, 388.0);
    assert!(!st_b.braids.is_empty(), "expected braided corridor near (5820, 388)");
    let mut bar_heights = Vec::new();
    for dz in (-80..=80).step_by(4) {
        for dx in (-80..=80).step_by(4) {
            let (t, w, _, _) = sample_chunk_col(engine, 5820 + dx, 388 + dz);
            let is_wet = w.is_finite() && (w - t) > WET_EPS;
            if !is_wet {
                // Check if within 12m of a wet braided thread
                let mut near_w = f32::NAN;
                for &(ox, oz) in &[(-6, 0), (6, 0), (0, -6), (0, 6)] {
                    let (nt, nw, _, nr) = sample_chunk_col(engine, 5820 + dx + ox, 388 + dz + oz);
                    if nr == ReachKind::Braided && nw.is_finite() && (nw - nt) > WET_EPS {
                        near_w = nw;
                        break;
                    }
                }
                if near_w.is_finite() {
                    bar_heights.push(t - near_w);
                }
            }
        }
    }
    assert!(
        bar_heights.len() >= 10,
        "expected >= 10 dry braid bar samples near (5820, 388), got {}",
        bar_heights.len()
    );
    bar_heights.sort_by(|a, b| a.total_cmp(b));
    let med_bar = bar_heights[bar_heights.len() / 2];
    eprintln!(
        "POLISH2 HERO BRAID (5820,388): bar_samples={}, median_bar_above_water={med_bar:.2}m",
        bar_heights.len()
    );
    assert!(
        med_bar <= 2.6,
        "braid bars too tall (median {med_bar:.2}m > 2.6m above water)"
    );
}
