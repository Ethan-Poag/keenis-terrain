//! Deterministic feature scouter for visual-critic-30 (R27–R30) on WORLD_SEED.
//!
//! Locates high-signal 1024x1024m windows for:
//! - R27 `alpine_cirque_tarn`: LakeKind::Tarn (L2 high-alpine glacial cirque tarn)
//! - R28 `paternoster_chain`: LakeKind::Paternoster (stepped alpine valley lake chain)
//! - R29 `lowland_wetland_bog`: LakeKind::Wetland (L2 even-even lowland bog/slough basin)
//! - R30 `arid_badlands_mesa`: Stepped sedimentary mesa/badlands/canyon province

use keenis_terrain::seeds::terrain_seed;
use keenis_terrain::{KeenisErosion, KeenisField, KeenisHydro, SEA_LEVEL};
use std::collections::HashMap;

const WORLD_SEED: u64 = 1375076194846733617;

/// Invert `hydro.world_to_level(level, wx, wz)` via damped fixed-point iteration.
fn level_to_world(hydro: &KeenisHydro, level: u8, lx: f64, lz: f64) -> (f64, f64) {
    let mut wx = lx;
    let mut wz = lz;
    for _ in 0..14 {
        let (cx, cz) = hydro.world_to_level(level, wx, wz);
        let dx = lx - cx;
        let dz = lz - cz;
        wx += dx * 0.85;
        wz += dz * 0.85;
        if dx * dx + dz * dz < 1e-4 {
            break;
        }
    }
    (wx, wz)
}

#[derive(Clone, Debug)]
struct WindowStats {
    h_min: f32,
    h_max: f32,
    h_mean: f32,
    lake_cells: usize,
    river_cells: usize,
    ocean_cells: usize,
    zero_flux_lake_cells: usize,
    perched_cells: usize,
    cliff_frac: f32,
    flat_top_frac: f32,
    mesa_erosion_frac: f32,
    distinct_lake_levels: usize,
    total: usize,
}

fn probe_window(
    cx: i32,
    cz: i32,
    n: usize,
    step: i32,
    hydro: &KeenisHydro,
    erosion: &KeenisErosion,
) -> WindowStats {
    let sea = SEA_LEVEL as f32;
    let x0 = cx - (n as i32 * step) / 2;
    let z0 = cz - (n as i32 * step) / 2;
    let total = n * n;

    let mut heights = vec![0.0f32; total];
    let mut water_y = vec![f32::NAN; total];
    let mut is_lake = vec![false; total];
    let mut is_river = vec![false; total];

    let mut h_min = f32::INFINITY;
    let mut h_max = f32::NEG_INFINITY;
    let mut h_sum = 0.0f64;
    let mut lake_cells = 0usize;
    let mut river_cells = 0usize;
    let mut ocean_cells = 0usize;
    let mut zero_flux_lake_cells = 0usize;
    let mut mesa_erosion_c = 0usize;
    let mut lake_levels: Vec<f32> = Vec::new();

    for iz in 0..n {
        let wz = z0 + iz as i32 * step;
        for ix in 0..n {
            let wx = x0 + ix as i32 * step;
            let idx = iz * n + ix;
            let hc = hydro.sample_column(wx as f64, wz as f64);
            let dh = erosion.delta_h_at(wx, wz);
            let h = hc.base.height + dh;
            heights[idx] = h;
            h_min = h_min.min(h);
            h_max = h_max.max(h);
            h_sum += h as f64;

            if hc.has_water() {
                water_y[idx] = hc.river_water_y;
                if hc.river_is_lake {
                    is_lake[idx] = true;
                    lake_cells += 1;
                    if hc.river_flux <= 1e-4 {
                        zero_flux_lake_cells += 1;
                    }
                    if !lake_levels.iter().any(|&ly| (ly - hc.river_water_y).abs() < 2.5) {
                        lake_levels.push(hc.river_water_y);
                    }
                } else {
                    is_river[idx] = true;
                    river_cells += 1;
                }
            } else if h < sea {
                ocean_cells += 1;
            }

            if (hc.base.erosion - (-0.05)).abs() < 0.14 && h >= 110.0 && h <= 620.0 {
                mesa_erosion_c += 1;
            }
        }
    }

    let mut cliff_c = 0usize;
    let mut flat_top_c = 0usize;
    let mut perched_cells = 0usize;
    let sf = step as f32;

    for iz in 0..n {
        for ix in 0..n {
            let idx = iz * n + ix;
            let h0 = heights[idx];
            let xm = ix.saturating_sub(1);
            let xp = (ix + 1).min(n - 1);
            let zm = iz.saturating_sub(1);
            let zp = (iz + 1).min(n - 1);
            let sl = ((heights[iz * n + xp] - h0).abs() / sf)
                .max((heights[iz * n + xm] - h0).abs() / sf)
                .max((heights[zp * n + ix] - h0).abs() / sf)
                .max((heights[zm * n + ix] - h0).abs() / sf);
            if sl >= 0.85 {
                cliff_c += 1;
            }
            if sl <= 0.22 && h0 >= 140.0 && h0 <= 620.0 && !is_lake[idx] && !is_river[idx] {
                flat_top_c += 1;
            }

            if is_lake[idx] || is_river[idx] {
                let wy = water_y[idx];
                let mut perched = false;
                for (nx, nz) in [(xp, iz), (xm, iz), (ix, zp), (ix, zm)] {
                    let ni = nz * n + nx;
                    if !is_lake[ni] && !is_river[ni] && heights[ni] >= sea && wy > heights[ni] + 1.5
                    {
                        perched = true;
                    }
                }
                if perched {
                    perched_cells += 1;
                }
            }
        }
    }

    WindowStats {
        h_min,
        h_max,
        h_mean: (h_sum / total as f64) as f32,
        lake_cells,
        river_cells,
        ocean_cells,
        zero_flux_lake_cells,
        perched_cells,
        cliff_frac: cliff_c as f32 / total as f32,
        flat_top_frac: flat_top_c as f32 / total as f32,
        mesa_erosion_frac: mesa_erosion_c as f32 / total as f32,
        distinct_lake_levels: lake_levels.len(),
        total,
    }
}

fn main() {
    let seed = terrain_seed(WORLD_SEED);
    let field = KeenisField::shared(seed);
    let hydro = KeenisHydro::shared(seed);
    let erosion = KeenisErosion::from_parts(seed, field.clone(), hydro.clone());

    // Search patches in world space: around origin and around Ethan's alpine region.
    let patches: &[(&str, f64, f64, i32)] = &[
        ("origin", 0.0, 0.0, 35),
        ("ethan", 252000.0, 348000.0, 35),
    ];

    // -------------------------------------------------------------------------
    // 1. SCOUT R27 (Tarn) & R29 (Wetland) from L2 lake_nodes
    // -------------------------------------------------------------------------
    let mut tarn_all_elevs: Vec<(f64, i32, i32, f64)> = Vec::new();
    let mut tarn_cands: Vec<(f32, i32, i32, f64, f64, WindowStats)> = Vec::new();
    let mut wetland_cands: Vec<(f32, i32, i32, f64, f64, WindowStats)> = Vec::new();

    for &(label, wx0, wz0, half_cells) in patches {
        let (lx0, lz0) = hydro.world_to_level(2, wx0, wz0);
        // L2 lattice spacing is 300 blocks (from field/hydro level 2).
        let ci = (lx0 / 300.0).round() as i32;
        let cj = (lz0 / 300.0).round() as i32;
        let nodes = hydro.lake_nodes(2, (ci - half_cells)..=(ci + half_cells), (cj - half_cells)..=(cj + half_cells));

        // Count occurrences per (i, j) so we separate Paternoster beads from single-node lakes.
        let mut counts: HashMap<(i32, i32), usize> = HashMap::new();
        for l in &nodes {
            *counts.entry((l.i, l.j)).or_insert(0) += 1;
        }

        for l in &nodes {
            if counts[&(l.i, l.j)] > 1 {
                continue; // paternoster beads handled below
            }
            let (wx, wz) = level_to_world(&hydro, 2, l.x, l.z);
            let wxi = wx.round() as i32;
            let wzi = wz.round() as i32;

            // Tarn candidate: L2, level_y in 130..=620, radius ~ 20..70
            if (130.0..=620.0).contains(&l.level_y) && l.radius >= 16.0 && l.radius <= 80.0 {
                let hc = hydro.sample_column(wx, wz);
                if hc.has_water() && hc.river_is_lake {
                    tarn_all_elevs.push((l.level_y, wxi, wzi, l.radius));
                    if l.level_y >= 240.0 && tarn_cands.len() < 40 {
                        let st = probe_window(wxi, wzi, 64, 16, &hydro, &erosion);
                        if st.lake_cells >= 8 && st.ocean_cells == 0 {
                            let relief = st.h_max - st.h_min;
                            let headwall = st.h_max - l.level_y as f32;
                            let score = (l.level_y as f32 - 200.0) * 0.02
                                + (headwall.min(450.0) / 100.0) * 2.0
                                + (relief.min(700.0) / 150.0)
                                + (st.lake_cells.min(80) as f32) * 0.05
                                - (st.perched_cells as f32) * 2.0;
                            tarn_cands.push((score, wxi, wzi, l.level_y, l.radius, st));
                        }
                    }
                }
            }

            // Wetland candidate: even-even L2 node, terminal, level_y in 63.5..=88.0, zero flux
            if l.i.rem_euclid(2) == 0
                && l.j.rem_euclid(2) == 0
                && l.terminal
                && (63.5..=88.0).contains(&l.level_y)
                && l.radius >= 45.0
                && wetland_cands.len() < 40
            {
                let st = probe_window(wxi, wzi, 64, 16, &hydro, &erosion);
                if st.zero_flux_lake_cells >= 25 && st.ocean_cells < 80 {
                    let wet_pct = st.zero_flux_lake_cells as f32 / st.total as f32 * 100.0;
                    // Prefer 2%..18% wetland water, flat lowland, zero perched
                    let score = (wet_pct.min(18.0)) * 0.8
                        - (st.ocean_cells as f32) * 0.1
                        - (st.perched_cells as f32) * 3.0
                        - ((st.h_max - st.h_min) / 50.0);
                    wetland_cands.push((score, wxi, wzi, l.level_y, l.radius, st));
                }
            }
        }
        println!("[{label}] scanned L2 lake_nodes: total={}", nodes.len());
    }

    // Print tarn elevation distribution to inform v17 compute_tarn_spec floor audit
    let n_low_tarn = tarn_all_elevs.iter().filter(|t| t.0 < 240.0).count();
    let n_mid_tarn = tarn_all_elevs.iter().filter(|t| t.0 >= 240.0 && t.0 < 320.0).count();
    let n_hi_tarn = tarn_all_elevs.iter().filter(|t| t.0 >= 320.0).count();
    println!(
        "\n=== TARN ELEVATION AUDIT (found {} verified L2 lakes in 130..=620m) ===",
        tarn_all_elevs.len()
    );
    println!(
        "  130..240m (foothill): {}  |  240..320m (subalpine): {}  |  320..620m (alpine): {}",
        n_low_tarn, n_mid_tarn, n_hi_tarn
    );

    tarn_cands.sort_by(|a, b| b.0.total_cmp(&a.0));
    println!("\n=== TOP R27 ALPINE CIRQUE TARN CANDIDATES (512x512 verification) ===");
    for &(score, cx, cz, ly, rad, _) in tarn_cands.iter().take(5) {
        let full = probe_window(cx, cz, 256, 4, &hydro, &erosion);
        println!(
            "  R27 ({:7},{:7}) water_y={:5.1} r={:4.1} score={:5.2} | H={:5.1}..{:6.1} lake={} riv={} perch={} cliff={:.1}%",
            cx, cz, ly, rad, score, full.h_min, full.h_max, full.lake_cells, full.river_cells, full.perched_cells, full.cliff_frac * 100.0
        );
    }

    wetland_cands.sort_by(|a, b| b.0.total_cmp(&a.0));
    println!("\n=== TOP R29 LOWLAND WETLAND BOG CANDIDATES (256x256@4 verification) ===");
    for &(score, cx, cz, ly, rad, _) in wetland_cands.iter().take(5) {
        let full = probe_window(cx, cz, 256, 4, &hydro, &erosion);
        let wpct = full.zero_flux_lake_cells as f32 / full.total as f32 * 100.0;
        println!(
            "  R29 ({:7},{:7}) water_y={:5.1} r={:4.1} score={:5.2} | H={:5.1}..{:5.1} wet={:.2}% lake={} riv={} ocn={} perch={}",
            cx, cz, ly, rad, score, full.h_min, full.h_max, wpct, full.lake_cells, full.river_cells, full.ocean_cells, full.perched_cells
        );
    }

    // -------------------------------------------------------------------------
    // 2. SCOUT R28 (Paternoster chain) from L1 & L2 lake_nodes
    // -------------------------------------------------------------------------
    let mut pater_cands: Vec<(f32, u8, usize, i32, i32, f64, f64, WindowStats)> = Vec::new();
    for &(label, wx0, wz0, half_cells) in patches {
        for &(level, spacing, hc_mul) in &[(1u8, 900.0f64, 15i32), (2u8, 300.0f64, half_cells)] {
            let (lx0, lz0) = hydro.world_to_level(level, wx0, wz0);
            let ci = (lx0 / spacing).round() as i32;
            let cj = (lz0 / spacing).round() as i32;
            let nodes = hydro.lake_nodes(level, (ci - hc_mul)..=(ci + hc_mul), (cj - hc_mul)..=(cj + hc_mul));
            let mut by_edge: HashMap<(i32, i32), Vec<(f64, f64, f64)>> = HashMap::new();
            for l in &nodes {
                by_edge.entry((l.i, l.j)).or_default().push((l.x, l.z, l.level_y));
            }
            for ((_ei, _ej), beads) in by_edge {
                if beads.len() < 2 {
                    continue;
                }
                let mean_lx = beads.iter().map(|b| b.0).sum::<f64>() / beads.len() as f64;
                let mean_lz = beads.iter().map(|b| b.1).sum::<f64>() / beads.len() as f64;
                let min_y = beads.iter().map(|b| b.2).fold(f64::INFINITY, f64::min);
                let max_y = beads.iter().map(|b| b.2).fold(f64::NEG_INFINITY, f64::max);
                if max_y - min_y < 4.0 {
                    continue;
                }
                let (wx, wz) = level_to_world(&hydro, level, mean_lx, mean_lz);
                let wxi = wx.round() as i32;
                let wzi = wz.round() as i32;
                if pater_cands.len() < 40 {
                    let st = probe_window(wxi, wzi, 64, 16, &hydro, &erosion);
                    if st.lake_cells >= 10 && st.distinct_lake_levels >= 2 && st.ocean_cells == 0 {
                        let score = (beads.len() as f32) * 3.0
                            + (st.distinct_lake_levels as f32) * 2.5
                            + ((max_y - min_y).min(120.0) as f32) * 0.05
                            + (st.lake_cells.min(120) as f32) * 0.04
                            - (st.perched_cells as f32) * 2.0;
                        pater_cands.push((score, level, beads.len(), wxi, wzi, min_y, max_y, st));
                    }
                }
            }
            let _ = label;
        }
    }
    pater_cands.sort_by(|a, b| b.0.total_cmp(&a.0));
    println!("\n=== TOP R28 PATERNOSTER CHAIN CANDIDATES (256x256@4 verification) ===");
    for &(score, level, n_beads, cx, cz, min_y, max_y, _) in pater_cands.iter().take(5) {
        let full = probe_window(cx, cz, 256, 4, &hydro, &erosion);
        println!(
            "  R28 L{} ({:7},{:7}) beads={} y={:5.1}..{:5.1} score={:5.2} | H={:5.1}..{:6.1} steps={} lake={} riv={} perch={}",
            level, cx, cz, n_beads, min_y, max_y, score, full.h_min, full.h_max, full.distinct_lake_levels, full.lake_cells, full.river_cells, full.perched_cells
        );
    }

    // -------------------------------------------------------------------------
    // 3. SCOUT R30 (Arid Badlands / Mesa / Canyon province)
    // -------------------------------------------------------------------------
    let mut arid_cands: Vec<(f32, i32, i32, WindowStats)> = Vec::new();
    let grids: &[(i32, i32, i32, i32, i32)] = &[
        (-28000, 28000, -28000, 28000, 3500),
        (224000, 280000, 320000, 376000, 3500),
    ];
    for &(x0, x1, z0, z1, stride) in grids {
        let mut z = z0;
        while z <= z1 {
            let mut x = x0;
            while x <= x1 {
                let col = field.sample_column(x as f64, z as f64);
                if col.height >= 120.0 && col.height <= 580.0 && col.mountain < 0.75 {
                    let st = probe_window(x, z, 64, 16, &hydro, &erosion);
                    let relief = st.h_max - st.h_min;
                    if st.ocean_cells == 0
                        && st.h_max < 900.0
                        && relief >= 110.0
                        && st.cliff_frac >= 0.06
                        && st.flat_top_frac >= 0.15
                        && st.mesa_erosion_frac >= 0.20
                    {
                        // Classic stepped mesa/badlands: strong bimodal cliff + flat caprock + mesa erosion band
                        let score = st.mesa_erosion_frac * 5.0
                            + (st.cliff_frac.min(0.35)) * 12.0
                            + (st.flat_top_frac.min(0.55)) * 4.0
                            + (relief.min(420.0) / 100.0)
                            - (st.perched_cells as f32) * 1.0;
                        arid_cands.push((score, x, z, st));
                    }
                }
                x += stride;
            }
            z += stride;
        }
    }
    arid_cands.sort_by(|a, b| b.0.total_cmp(&a.0));
    println!("\n=== TOP R30 ARID BADLANDS / MESA CANDIDATES (256x256@4 verification) ===");
    for &(score, cx, cz, _) in arid_cands.iter().take(5) {
        let full = probe_window(cx, cz, 256, 4, &hydro, &erosion);
        println!(
            "  R30 ({:7},{:7}) score={:5.2} | H={:5.1}..{:5.1} (mean {:5.1}) cliff={:.1}% flat_top={:.1}% mesa_er={:.1}% riv={} perch={}",
            cx, cz, score, full.h_min, full.h_max, full.h_mean,
            full.cliff_frac * 100.0, full.flat_top_frac * 100.0, full.mesa_erosion_frac * 100.0,
            full.river_cells, full.perched_cells
        );
    }
}
