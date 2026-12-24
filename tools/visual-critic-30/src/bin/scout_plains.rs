use keenis_terrain::seeds::terrain_seed;
use keenis_terrain::surface::{BiomeKind, TopBlock, classify};
use keenis_terrain::{KeenisErosion, KeenisField, KeenisHydro, SEA_LEVEL};
use std::collections::VecDeque;

const WORLD_SEED: u64 = 1375076194846733617;

struct Candidate {
    label: &'static str,
    cx: i32,
    cz: i32,
    h_min: f32,
    h_max: f32,
    h_mean: f32,
    grass_frac: f32,
    plains_frac: f32,
    ocean_frac: f32,
    lake_cells: usize,
    river_cells: usize,
    small_ponds: usize,
    large_lakes: usize,
    pond_area_pct: f32,
    score: f32,
}

fn probe_window(
    label: &'static str,
    cx: i32,
    cz: i32,
    n: usize,
    step: i32,
    hydro: &KeenisHydro,
    erosion: &KeenisErosion,
) -> Candidate {
    let sea = SEA_LEVEL as f32;
    let x0 = cx - (n as i32 * step) / 2;
    let z0 = cz - (n as i32 * step) / 2;
    let total = n * n;
    let mut h_min = f32::INFINITY;
    let mut h_max = f32::NEG_INFINITY;
    let mut h_sum = 0.0f64;
    let mut grass_c = 0usize;
    let mut plains_c = 0usize;
    let mut ocean_c = 0usize;
    let mut lake_c = 0usize;
    let mut river_c = 0usize;
    let mut heights = vec![0.0f32; total];
    let mut non_river_water = vec![false; total];
    let mut is_ocean_mask = vec![false; total];
    let mut is_lake_mask = vec![false; total];

    for iz in 0..n {
        let wz = z0 + iz as i32 * step;
        for ix in 0..n {
            let wx = x0 + ix as i32 * step;
            let idx = iz * n + ix;
            let hc = hydro.sample_column(wx as f64, wz as f64);
            let dh = erosion.delta_h_at(wx, wz);
            let mut col = hc.base;
            col.height += dh;
            let h = col.height;
            heights[idx] = h;
            h_min = h_min.min(h);
            h_max = h_max.max(h);
            h_sum += h as f64;
            let is_river = hc.has_water() && !hc.river_is_lake;
            let is_lake = hc.has_water() && hc.river_is_lake;
            let is_ocean = !hc.has_water() && h < sea;
            if is_river {
                river_c += 1;
            } else if is_lake {
                lake_c += 1;
                non_river_water[idx] = true;
                is_lake_mask[idx] = true;
            } else if is_ocean {
                ocean_c += 1;
                non_river_water[idx] = true;
                is_ocean_mask[idx] = true;
            }
            let top = classify(&col, 0.05, wx, wz);
            if matches!(top.block, TopBlock::Grass) {
                grass_c += 1;
                if matches!(top.biome, BiomeKind::Plains) {
                    plains_c += 1;
                }
            }
        }
    }

    // Connected components of non-river water bodies
    let cell_area = (step * step) as f64;
    let mut visited = vec![false; total];
    let mut queue = VecDeque::new();
    let mut small_ponds = 0usize;
    let mut large_lakes = 0usize;
    let mut pond_area_blocks = 0.0f64;

    for iz in 0..n {
        for ix in 0..n {
            let start = iz * n + ix;
            if !non_river_water[start] || visited[start] {
                continue;
            }
            visited[start] = true;
            queue.push_back((ix, iz));
            let mut comp_cells = 0usize;
            let mut touches_border = false;
            let mut has_lake = false;
            while let Some((cx_i, cz_i)) = queue.pop_front() {
                comp_cells += 1;
                if cx_i == 0 || cz_i == 0 || cx_i + 1 == n || cz_i + 1 == n {
                    touches_border = true;
                }
                if is_lake_mask[cz_i * n + cx_i] {
                    has_lake = true;
                }
                for (dx, dz) in [(1isize, 0isize), (-1, 0), (0, 1), (0, -1)] {
                    let nx = cx_i as isize + dx;
                    let nz = cz_i as isize + dz;
                    if nx < 0 || nz < 0 || nx >= n as isize || nz >= n as isize {
                        continue;
                    }
                    let ni = nz as usize * n + nx as usize;
                    if non_river_water[ni] && !visited[ni] {
                        visited[ni] = true;
                        queue.push_back((nx as usize, nz as usize));
                    }
                }
            }
            let area = comp_cells as f64 * cell_area;
            let is_major_ocean = !has_lake && touches_border && area > 20_000.0;
            if is_major_ocean {
                continue;
            }
            if area <= 400.0 {
                small_ponds += 1;
                pond_area_blocks += area;
            } else {
                large_lakes += 1;
            }
        }
    }

    let h_mean = (h_sum / total as f64) as f32;
    let grass_frac = grass_c as f32 / total as f32;
    let plains_frac = plains_c as f32 / total as f32;
    let ocean_frac = ocean_c as f32 / total as f32;
    let pond_area_pct = (pond_area_blocks / (total as f64 * cell_area) * 100.0) as f32;
    let relief = h_max - h_min;

    // Score: prefer flat green lowland plains away from oceans & mountains
    let flat_bonus = if relief < 65.0 && h_max < 150.0 { 2.0 } else { 0.0 };
    let score = plains_frac * 3.0 + grass_frac * 2.0 + flat_bonus
        - ocean_frac * 8.0
        - (relief / 100.0)
        + (small_ponds.min(20) as f32) * 0.15;

    Candidate {
        label,
        cx,
        cz,
        h_min,
        h_max,
        h_mean,
        grass_frac,
        plains_frac,
        ocean_frac,
        lake_cells: lake_c,
        river_cells: river_c,
        small_ponds,
        large_lakes,
        pond_area_pct,
        score,
    }
}

fn main() {
    let seed = terrain_seed(WORLD_SEED);
    let field = KeenisField::shared(seed);
    let hydro = KeenisHydro::shared(seed);
    let erosion = KeenisErosion::from_parts(seed, field.clone(), hydro.clone());

    // First check existing lowland macro regions R05, R07, R11 at full 512x512 step=2
    println!("=== EXISTING LOWLAND REGIONS (512x512, step=2 = 1024x1024m) ===");
    for &(label, cx, cz) in &[
        ("R05 meandering_river", 254674, 340787),
        ("R07 inland_lake", -8448, 9216),
        ("R11 rolling_plains", -6144, 6656),
    ] {
        let c = probe_window(label, cx, cz, 512, 2, &hydro, &erosion);
        println!(
            "{:<22} ({:7},{:7}) H={:5.1}..{:5.1} (mean {:5.1}) grass={:4.1}% plains={:4.1}% ocn={:4.1}% riv={} lake={} | small_ponds={} large_lakes={} pond_area={:.3}%",
            c.label, c.cx, c.cz, c.h_min, c.h_max, c.h_mean,
            c.grass_frac * 100.0, c.plains_frac * 100.0, c.ocean_frac * 100.0,
            c.river_cells, c.lake_cells, c.small_ponds, c.large_lakes, c.pond_area_pct
        );
    }

    // Coarse grid scan around origin and Ethan's region (64x64 step=16 -> 1024x1024m)
    let mut cands = Vec::new();
    let grids: &[(&str, i32, i32, i32, i32, i32)] = &[
        ("origin", -28000, 28000, -28000, 28000, 4000),
        ("ethan", 224000, 284000, 320000, 380000, 4000),
    ];
    for &(label, x0, x1, z0, z1, stride) in grids {
        let mut z = z0;
        while z <= z1 {
            let mut x = x0;
            while x <= x1 {
                // Fast center check first
                let col = hydro.sample_column(x as f64, z as f64).base;
                if col.height >= 64.0 && col.height <= 115.0 {
                    let c = probe_window(label, x, z, 64, 16, &hydro, &erosion);
                    if c.grass_frac >= 0.75
                        && c.plains_frac >= 0.35
                        && c.ocean_frac < 0.08
                        && c.h_max < 165.0
                        && (c.h_max - c.h_min) < 85.0
                    {
                        cands.push(c);
                    }
                }
                x += stride;
            }
            z += stride;
        }
    }

    cands.sort_by(|a, b| b.score.total_cmp(&a.score));
    println!("\n=== TOP 15 CANDIDATE LOWLAND PLAINS (coarse 64x64 -> verifying top 10 at 512x512) ===");
    for c in cands.iter().take(15) {
        println!(
            "[{:<6}] ({:7},{:7}) H={:5.1}..{:5.1} (mean {:5.1}) grass={:4.1}% plains={:4.1}% ocn={:4.1}% score={:.2}",
            c.label, c.cx, c.cz, c.h_min, c.h_max, c.h_mean,
            c.grass_frac * 100.0, c.plains_frac * 100.0, c.ocean_frac * 100.0, c.score
        );
    }

    println!("\n=== FULL-RES 512x512 VERIFICATION OF TOP 8 DISTINCT CANDIDATES ===");
    let mut picked: Vec<(i32, i32)> = vec![(254674, 340787), (-6144, 6656), (-8448, 9216)];
    let mut shown = 0usize;
    for c in &cands {
        if picked.iter().any(|&(px, pz)| ((px - c.cx) as f64).hypot((pz - c.cz) as f64) < 3500.0) {
            continue;
        }
        picked.push((c.cx, c.cz));
        let full = probe_window(c.label, c.cx, c.cz, 512, 2, &hydro, &erosion);
        println!(
            "[{:<6}] ({:7},{:7}) H={:5.1}..{:5.1} (mean {:5.1}) grass={:4.1}% plains={:4.1}% ocn={:4.1}% riv={} lake={} | small_ponds={} large_lakes={} pond_area={:.3}%",
            full.label, full.cx, full.cz, full.h_min, full.h_max, full.h_mean,
            full.grass_frac * 100.0, full.plains_frac * 100.0, full.ocean_frac * 100.0,
            full.river_cells, full.lake_cells, full.small_ponds, full.large_lakes, full.pond_area_pct
        );
        shown += 1;
        if shown >= 8 {
            break;
        }
    }
}
