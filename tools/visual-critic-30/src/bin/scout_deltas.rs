use keenis_terrain::seeds::terrain_seed;
use keenis_terrain::surface::{BiomeKind, TopBlock, classify};
use keenis_terrain::{KeenisErosion, KeenisField, KeenisHydro, SEA_LEVEL};

const WORLD_SEED: u64 = 1375076194846733617;

fn main() {
    let seed = terrain_seed(WORLD_SEED);
    let field = KeenisField::shared(seed);
    let hydro = KeenisHydro::shared(seed);
    let erosion = KeenisErosion::from_parts(seed, field.clone(), hydro.clone());

    // Search several wide rects across the world: around origin and around Ethan's area
    let rects: &[(&str, f64, f64, f64, f64)] = &[
        ("origin", -32000.0, -32000.0, 32000.0, 32000.0),
        ("ethan", 220000.0, 315000.0, 290000.0, 385000.0),
    ];

    let mut all_mouths = Vec::new();
    for &(label, x0, z0, x1, z1) in rects {
        let mouths = hydro.mouths_in_rect(x0, z0, x1, z1);
        eprintln!("Rect {label}: found {} mouths", mouths.len());
        for m in mouths {
            all_mouths.push((label, m));
        }
    }

    // Sort by flux descending
    all_mouths.sort_by(|a, b| b.1.flux.total_cmp(&a.1.flux));

    // Cluster nearby mouths (within 800 blocks) to identify multi-mouth deltas / distributary complexes
    let mut selected: Vec<(&str, keenis_terrain::HydroMouth, usize, usize)> = Vec::new();
    for &(label, m) in &all_mouths {
        // Skip very close to R8 river_estuary (1920, 5248)
        if (m.x - 1920.0).hypot(m.z - 5248.0) < 900.0 {
            continue;
        }
        // Check if already close to an accepted cluster
        if selected
            .iter()
            .any(|s| (s.1.x - m.x).hypot(s.1.z - m.z) < 1500.0)
        {
            continue;
        }
        // Count nearby mouths within 700 blocks and how many are splits
        let mut nearby = 0usize;
        let mut splits = 0usize;
        for &(_, other) in &all_mouths {
            if (other.x - m.x).hypot(other.z - m.z) < 700.0 {
                nearby += 1;
                if other.split {
                    splits += 1;
                }
            }
        }
        selected.push((label, m, nearby, splits));
        if selected.len() >= 25 {
            break;
        }
    }

    println!("=== TOP 25 HIGH-FLUX DELTA/ESTUARY CANDIDATES ===");
    for (idx, (label, m, nearby, splits)) in selected.iter().enumerate() {
        // Quick 64x64 coarse probe (step 16 -> 1024x1024) to measure land/ocean/river/flatness
        let cx = (m.x - m.dx * 120.0) as i32; // slightly inland of mouth
        let cz = (m.z - m.dz * 120.0) as i32;
        let mut river_c = 0usize;
        let mut split_c = 0usize;
        let mut ocean_c = 0usize;
        let mut flat_c = 0usize;
        let mut max_h = f32::NEG_INFINITY;
        for iz in 0..64 {
            let wz = cz - 512 + iz * 16;
            for ix in 0..64 {
                let wx = cx - 512 + ix * 16;
                let hc = hydro.sample_column(wx as f64, wz as f64);
                let h = hc.base.height;
                max_h = max_h.max(h);
                if hc.has_water() && !hc.river_is_lake {
                    river_c += 1;
                    if hc.river_is_split {
                        split_c += 1;
                    }
                } else if !hc.has_water() && h < SEA_LEVEL as f32 {
                    ocean_c += 1;
                } else if h >= SEA_LEVEL as f32 && h <= SEA_LEVEL as f32 + 8.0 {
                    flat_c += 1;
                }
            }
        }
        println!(
            "#{:02} [{:<6}] mouth=({:7.0},{:7.0}) center=({:7},{:7}) dir=({:+.2},{:+.2}) lv={} split={} flux={:6.1} w={:4.1} up={:5.0} nearby={} splits={} | coarse: riv={:3} spl={:2} ocn={:4} flat={:3} maxH={:5.0}",
            idx + 1,
            label,
            m.x,
            m.z,
            cx,
            cz,
            m.dx,
            m.dz,
            m.level,
            m.split as u8,
            m.flux,
            m.w_half,
            m.upstream_len,
            nearby,
            splits,
            river_c,
            split_c,
            ocean_c,
            flat_c,
            max_h
        );
    }

    // Also find split mouths specifically if not in top 25
    println!("\n=== TOP 10 SPLIT-CHANNEL MOUTHS ===");
    let mut split_mouths: Vec<_> = all_mouths.iter().filter(|(_, m)| m.split).copied().collect();
    split_mouths.sort_by(|a, b| b.1.flux.total_cmp(&a.1.flux));
    for (idx, (label, m)) in split_mouths.iter().take(10).enumerate() {
        let cx = (m.x - m.dx * 120.0) as i32;
        let cz = (m.z - m.dz * 120.0) as i32;
        println!(
            "S#{:02} [{:<6}] mouth=({:7.0},{:7.0}) center=({:7},{:7}) dir=({:+.2},{:+.2}) lv={} flux={:6.1} w={:4.1} up={:5.0}",
            idx + 1, label, m.x, m.z, cx, cz, m.dx, m.dz, m.level, m.flux, m.w_half, m.upstream_len
        );
    }

    // Scout 6 micro-relief crop centers (128x128 blocks) near existing regions to verify exact terrain traits
    println!("\n=== MICRO-RELIEF CANDIDATE PROBES (128x128) ===");
    let micro_candidates: &[(&str, i32, i32)] = &[
        ("alpine_ridge_r2", 250066, 352947),
        ("alpine_ridge_r12", 271570, 347315),
        ("canyon_cliff_r4", 253650, 338739),
        ("rolling_meadow_r11", -6144, 6656),
        ("foothill_forest_r3", 11264, -10240),
        ("foothill_forest_r1", 252850, 344620),
        ("coastal_bluff_r10", 244434, 357043),
    ];
    for &(name, cx, cz) in micro_candidates {
        let mut h_min = f32::INFINITY;
        let mut h_max = f32::NEG_INFINITY;
        let mut forest_c = 0usize;
        let mut plains_c = 0usize;
        let mut stone_c = 0usize;
        let mut snow_c = 0usize;
        let mut sand_c = 0usize;
        let mut wet_c = 0usize;
        for iz in (0..128).step_by(4) {
            let wz = cz - 64 + iz;
            for ix in (0..128).step_by(4) {
                let wx = cx - 64 + ix;
                let hc = hydro.sample_column(wx as f64, wz as f64);
                let dh = erosion.delta_h_at(wx, wz);
                let mut col = hc.base;
                col.height += dh;
                h_min = h_min.min(col.height);
                h_max = h_max.max(col.height);
                if hc.has_water() || col.height < SEA_LEVEL as f32 {
                    wet_c += 1;
                }
                let h_xp = hydro.sample_column((wx + 1) as f64, wz as f64).base.height
                    + erosion.delta_h_at(wx + 1, wz);
                let h_zp = hydro.sample_column(wx as f64, (wz + 1) as f64).base.height
                    + erosion.delta_h_at(wx, wz + 1);
                let sl = (h_xp - col.height).abs().max((h_zp - col.height).abs());
                let top = classify(&col, sl, wx, wz);
                match top.block {
                    TopBlock::Snow => snow_c += 1,
                    TopBlock::Stone => stone_c += 1,
                    TopBlock::Sand => sand_c += 1,
                    TopBlock::Grass => match top.biome {
                        BiomeKind::Forest => forest_c += 1,
                        BiomeKind::Plains => plains_c += 1,
                        _ => {}
                    },
                    TopBlock::SeaFloor => {}
                }
            }
        }
        println!(
            "{:<20} ({:7},{:7}) H={:5.1}..{:6.1} (relief={:5.1}) wet={:3} snow={:3} stone={:3} sand={:3} forest={:3} plains={:3}",
            name, cx, cz, h_min, h_max, h_max - h_min, wet_c, snow_c, stone_c, sand_c, forest_c, plains_c
        );
    }
}
