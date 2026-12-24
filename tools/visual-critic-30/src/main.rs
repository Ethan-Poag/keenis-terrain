mod diag;
mod features;
mod font;
mod ponds;
mod regions;
mod render;
mod spectrum;

use diag::{
    DELTA_PANEL_H, DELTA_PANEL_W, FEATURE_PANEL_H, FEATURE_PANEL_W, MICRO_PANEL_H, MICRO_PANEL_W,
    POND_PANEL_H, POND_PANEL_W, render_delta_diag_panel, render_feature_diag_panel,
    render_micro_diag_panel, render_pond_diag_panel,
};
use font::{draw_text, fill_rect_alpha};
use keenis_terrain::seeds::terrain_seed;
use keenis_terrain::{KeenisErosion, KeenisField, KeenisHydro};
use regions::{RegionGroup, WORLD_SEED, regions};
use render::{
    HILL_N, OBLIQUE_H, OBLIQUE_W, RegionMetrics, SampleGrid, compute_metrics, render_hillshade,
    render_oblique3d, resolve_camera,
};
use std::fs::{self, File};
use std::io::BufWriter;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

fn write_png(path: &Path, w: usize, h: usize, rgb: &[u8]) {
    let file = File::create(path).expect("create png");
    let bw = BufWriter::new(file);
    let mut enc = png::Encoder::new(bw, w as u32, h as u32);
    enc.set_color(png::ColorType::Rgb);
    enc.set_depth(png::BitDepth::Eight);
    let mut writer = enc.write_header().expect("png header");
    writer.write_image_data(rgb).expect("png data");
}

fn stitch_contact_sheet(
    tiles: &[Vec<u8>],
    tile_w: usize,
    tile_h: usize,
    cols: usize,
    rows: usize,
    banner: &str,
) -> (usize, usize, Vec<u8>) {
    let pad = 6usize;
    let header_h = 36usize;
    let total_w = cols * tile_w + (cols + 1) * pad;
    let total_h = header_h + rows * tile_h + (rows + 1) * pad;
    let mut sheet = vec![18u8; total_w * total_h * 3];

    fill_rect_alpha(
        &mut sheet,
        total_w,
        total_h,
        0,
        0,
        total_w,
        header_h,
        [10, 14, 20],
        1.0,
    );
    draw_text(&mut sheet, total_w, total_h, 14, 11, banner, [245, 248, 255], 2);

    for (i, tile) in tiles.iter().enumerate() {
        let r = i / cols;
        let c = i % cols;
        let ox = pad + c * (tile_w + pad);
        let oy = header_h + pad + r * (tile_h + pad);
        for y in 0..tile_h {
            let src_off = y * tile_w * 3;
            let dst_off = ((oy + y) * total_w + ox) * 3;
            sheet[dst_off..dst_off + tile_w * 3]
                .copy_from_slice(&tile[src_off..src_off + tile_w * 3]);
        }
    }
    (total_w, total_h, sheet)
}

fn mean_f32<I: Iterator<Item = f32>>(iter: I) -> f32 {
    let mut sum = 0.0f64;
    let mut n = 0usize;
    for v in iter {
        sum += v as f64;
        n += 1;
    }
    if n == 0 { 0.0 } else { (sum / n as f64) as f32 }
}

fn write_metrics_json(path: &Path, tag: &str, metrics: &[RegionMetrics]) {
    let mut out = String::new();
    out.push_str("{\n");
    out.push_str(&format!("  \"tag\": \"{tag}\",\n"));
    out.push_str(&format!("  \"world_seed\": {WORLD_SEED},\n"));
    out.push_str(&format!("  \"region_count\": {},\n", metrics.len()));

    // Group summaries for quick automated comparison
    let macro_m: Vec<&RegionMetrics> = metrics.iter().filter(|m| m.group == "macro").collect();
    let delta_m: Vec<&RegionMetrics> = metrics.iter().filter(|m| m.group == "delta").collect();
    let micro_m: Vec<&RegionMetrics> = metrics.iter().filter(|m| m.group == "micro").collect();
    let lowland_m: Vec<&RegionMetrics> = metrics
        .iter()
        .filter(|m| m.group == "lowland" || m.id == 5 || m.id == 11)
        .collect();
    let plains2_m: Vec<&RegionMetrics> = metrics.iter().filter(|m| m.group == "lowland").collect();
    let feat_m: Vec<&RegionMetrics> = metrics.iter().filter(|m| m.group == "features").collect();
    let tarn_perched = feat_m
        .iter()
        .find(|m| m.id == 27)
        .map(|m| m.perched_cells + m.feat_lake_perched)
        .unwrap_or(0);
    let pater_steps = feat_m
        .iter()
        .find(|m| m.id == 28)
        .map(|m| m.feat_lake_steps)
        .unwrap_or(0);
    let wetland_water_pct = feat_m
        .iter()
        .find(|m| m.id == 29)
        .map(|m| m.feat_wetland_water_pct)
        .unwrap_or(0.0);
    let arid_cliff_frac = feat_m
        .iter()
        .find(|m| m.id == 30)
        .map(|m| m.feat_arid_cliff_frac)
        .unwrap_or(0.0);

    out.push_str("  \"summary\": {\n");
    out.push_str(&format!(
        "    \"macro12\": {{\"mean_rstr\": {:.4}, \"mean_s95\": {:.4}, \"mean_dh_rms\": {:.4}, \"total_perched\": {}, \"total_wf_gt4m\": {}}},\n",
        mean_f32(macro_m.iter().filter(|m| m.river_cells > 50).map(|m| m.river_straightness)),
        mean_f32(macro_m.iter().map(|m| m.slope_p95)),
        mean_f32(macro_m.iter().map(|m| m.dh_rms)),
        macro_m.iter().map(|m| m.perched_cells).sum::<usize>(),
        macro_m.iter().map(|m| m.waterfalls_gt4m).sum::<usize>(),
    ));
    out.push_str(&format!(
        "    \"delta6\": {{\"mean_distributary_frac\": {:.4}, \"mean_flat_frac\": {:.4}, \"mean_intertidal_frac\": {:.4}, \"mean_branches\": {:.2}, \"mean_sinuosity\": {:.3}, \"mean_mouth_drop_m\": {:.3}, \"total_perched\": {}, \"total_wf_gt4m\": {}}},\n",
        mean_f32(delta_m.iter().map(|m| m.delta_distributary_frac)),
        mean_f32(delta_m.iter().map(|m| m.delta_flat_frac)),
        mean_f32(delta_m.iter().map(|m| m.delta_intertidal_frac)),
        mean_f32(delta_m.iter().map(|m| m.delta_channel_branches as f32)),
        mean_f32(delta_m.iter().map(|m| m.delta_shoreline_sinuosity)),
        mean_f32(delta_m.iter().map(|m| m.delta_mouth_drop_m)),
        delta_m.iter().map(|m| m.perched_cells).sum::<usize>(),
        delta_m.iter().map(|m| m.waterfalls_gt4m).sum::<usize>(),
    ));
    out.push_str(&format!(
        "    \"micro6\": {{\"mean_laplacian_rms\": {:.5}, \"mean_hp4_rms\": {:.5}, \"mean_hp16_rms\": {:.5}, \"mean_roughness_index\": {:.4}, \"mean_psd_2_4m\": {:.5}, \"mean_psd_4_8m\": {:.5}, \"mean_psd_8_16m\": {:.5}, \"mean_psd_hf_ratio\": {:.4}, \"mean_psd_slope\": {:.3}, \"max_chunk_seam_ratio\": {:.4}}},\n",
        mean_f32(micro_m.iter().map(|m| m.micro_laplacian_rms)),
        mean_f32(micro_m.iter().map(|m| m.micro_hp4_rms)),
        mean_f32(micro_m.iter().map(|m| m.micro_hp16_rms)),
        mean_f32(micro_m.iter().map(|m| m.micro_roughness_index)),
        mean_f32(micro_m.iter().map(|m| m.psd_band_2_4m)),
        mean_f32(micro_m.iter().map(|m| m.psd_band_4_8m)),
        mean_f32(micro_m.iter().map(|m| m.psd_band_8_16m)),
        mean_f32(micro_m.iter().map(|m| m.psd_hf_ratio)),
        mean_f32(micro_m.iter().map(|m| m.psd_spectral_slope)),
        micro_m.iter().map(|m| m.chunk_seam_ratio).fold(0.0f32, f32::max),
    ));
    out.push_str(&format!(
        "    \"lowland_ponds\": {{\"regions\": [\"R05\", \"R11\", \"R25\", \"R26\"], \"total_small_ponds\": {}, \"mean_pond_area_pct\": {:.4}, \"mean_circularity\": {:.4}, \"total_large_lakes\": {}, \"plains2_small_ponds\": {}, \"plains2_large_lakes\": {}}},\n",
        lowland_m.iter().map(|m| m.small_pond_count).sum::<usize>(),
        mean_f32(lowland_m.iter().map(|m| m.pond_area_pct)),
        mean_f32(lowland_m.iter().filter(|m| m.small_pond_count > 0).map(|m| m.mean_circularity)),
        lowland_m.iter().map(|m| m.large_lake_count).sum::<usize>(),
        plains2_m.iter().map(|m| m.small_pond_count).sum::<usize>(),
        plains2_m.iter().map(|m| m.large_lake_count).sum::<usize>(),
    ));
    out.push_str(&format!(
        "    \"features_summary\": {{\"tarn_perched\": {}, \"pater_steps\": {}, \"wetland_water_pct\": {:.4}, \"arid_cliff_frac\": {:.4}}}\n",
        tarn_perched, pater_steps, wetland_water_pct, arid_cliff_frac,
    ));
    out.push_str("  },\n");
    out.push_str(&format!(
        "  \"features_summary\": {{\"tarn_perched\": {}, \"pater_steps\": {}, \"wetland_water_pct\": {:.4}, \"arid_cliff_frac\": {:.4}}},\n",
        tarn_perched, pater_steps, wetland_water_pct, arid_cliff_frac,
    ));

    out.push_str("  \"regions\": [\n");
    for (i, m) in metrics.iter().enumerate() {
        let comma = if i + 1 < metrics.len() { "," } else { "" };
        out.push_str(&format!(
            "    {{\n\
             \x20     \"id\": {},\n\
             \x20     \"group\": \"{}\",\n\
             \x20     \"slug\": \"{}\",\n\
             \x20     \"title\": \"{}\",\n\
             \x20     \"cx\": {}, \"cz\": {}, \"grid_n\": {}, \"grid_step\": {},\n\
             \x20     \"h_min\": {:.2}, \"h_max\": {:.2}, \"h_mean\": {:.2}, \"relief\": {:.2},\n\
             \x20     \"slope_mean\": {:.4}, \"slope_p95\": {:.4}, \"slope_max\": {:.4}, \"cliff_frac\": {:.4},\n\
             \x20     \"dh_min\": {:.3}, \"dh_max\": {:.3}, \"dh_rms\": {:.3}, \"dh_p95_abs\": {:.3},\n\
             \x20     \"wet_frac\": {:.4}, \"river_cells\": {}, \"lake_cells\": {}, \"ocean_cells\": {},\n\
             \x20     \"max_water_drop\": {:.2}, \"waterfalls_gt4m\": {}, \"max_bank_wall\": {:.2}, \"perched_cells\": {},\n\
             \x20     \"river_straightness\": {:.4},\n\
             \x20     \"snow_frac\": {:.4}, \"stone_frac\": {:.4}, \"grass_frac\": {:.4}, \"sand_frac\": {:.4},\n\
             \x20     \"delta_split_cells\": {}, \"delta_distributary_frac\": {:.4}, \"delta_max_flux\": {:.2}, \"delta_max_half_width\": {:.2},\n\
             \x20     \"delta_flat_frac\": {:.4}, \"delta_intertidal_frac\": {:.4}, \"delta_channel_branches\": {}, \"delta_shoreline_sinuosity\": {:.3}, \"delta_mouth_drop_m\": {:.3},\n\
             \x20     \"micro_laplacian_rms\": {:.5}, \"micro_hp4_rms\": {:.5}, \"micro_hp16_rms\": {:.5}, \"micro_grad_rms\": {:.5}, \"micro_roughness_index\": {:.4},\n\
             \x20     \"psd_band_2_4m\": {:.5}, \"psd_band_4_8m\": {:.5}, \"psd_band_8_16m\": {:.5}, \"psd_band_16_32m\": {:.5}, \"psd_band_32_64m\": {:.5},\n\
             \x20     \"psd_hf_ratio\": {:.4}, \"psd_spectral_slope\": {:.3}, \"chunk_seam_ratio\": {:.4},\n\
             \x20     \"small_pond_count\": {}, \"pond_area_pct\": {:.4}, \"mean_circularity\": {:.4}, \"large_lake_count\": {}, \"large_lake_area_pct\": {:.4},\n\
             \x20     \"feat_lake_perched\": {}, \"feat_lake_steps\": {}, \"feat_wetland_water_pct\": {:.4}, \"feat_arid_cliff_frac\": {:.4}, \"feat_flat_mesa_frac\": {:.4},\n\
             \x20     \"camera\": {{\"x\": {:.1}, \"y\": {:.1}, \"z\": {:.1}, \"az\": {:.1}, \"pitch\": {:.1}}}\n\
             \x20   }}{}\n",
            m.id,
            m.group,
            m.slug,
            m.title,
            m.cx,
            m.cz,
            m.grid_n,
            m.grid_step,
            m.h_min,
            m.h_max,
            m.h_mean,
            m.relief,
            m.slope_mean,
            m.slope_p95,
            m.slope_max,
            m.cliff_frac,
            m.dh_min,
            m.dh_max,
            m.dh_rms,
            m.dh_p95_abs,
            m.wet_frac,
            m.river_cells,
            m.lake_cells,
            m.ocean_cells,
            m.max_water_drop,
            m.waterfalls_gt4m,
            m.max_bank_wall,
            m.perched_cells,
            m.river_straightness,
            m.snow_frac,
            m.stone_frac,
            m.grass_frac,
            m.sand_frac,
            m.delta_split_cells,
            m.delta_distributary_frac,
            m.delta_max_flux,
            m.delta_max_half_width,
            m.delta_flat_frac,
            m.delta_intertidal_frac,
            m.delta_channel_branches,
            m.delta_shoreline_sinuosity,
            m.delta_mouth_drop_m,
            m.micro_laplacian_rms,
            m.micro_hp4_rms,
            m.micro_hp16_rms,
            m.micro_grad_rms,
            m.micro_roughness_index,
            m.psd_band_2_4m,
            m.psd_band_4_8m,
            m.psd_band_8_16m,
            m.psd_band_16_32m,
            m.psd_band_32_64m,
            m.psd_hf_ratio,
            m.psd_spectral_slope,
            m.chunk_seam_ratio,
            m.small_pond_count,
            m.pond_area_pct,
            m.mean_circularity,
            m.large_lake_count,
            m.large_lake_area_pct,
            m.feat_lake_perched,
            m.feat_lake_steps,
            m.feat_wetland_water_pct,
            m.feat_arid_cliff_frac,
            m.feat_flat_mesa_frac,
            m.cam_x,
            m.cam_y,
            m.cam_z,
            m.cam_az,
            m.cam_pitch,
            comma
        ));
    }
    out.push_str("  ]\n}\n");
    fs::write(path, out).expect("write metrics json");
}

struct RegionOutput {
    hill: Vec<u8>,
    ob3d: Vec<u8>,
    delta_panel: Option<Vec<u8>>,
    micro_panel: Option<Vec<u8>>,
    pond_panel: Option<Vec<u8>>,
    feature_panel: Option<Vec<u8>>,
    metrics: RegionMetrics,
}

fn is_pond_diag_region(id: usize, group: RegionGroup) -> bool {
    matches!(group, RegionGroup::Lowland2) || id == 5 || id == 11
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut out_dir = String::from("out");
    let mut prefix = String::from("critic_30");
    let mut tag = String::from("swarm-v17");
    let mut threads: usize = 2;
    let mut save_tiles = false;
    let mut only_group: Option<String> = None;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--out-dir" => {
                i += 1;
                out_dir = args[i].clone();
            }
            "--prefix" => {
                i += 1;
                prefix = args[i].clone();
            }
            "--tag" => {
                i += 1;
                tag = args[i].clone();
            }
            "--threads" => {
                i += 1;
                threads = args[i].parse().expect("threads");
            }
            "--save-tiles" => {
                save_tiles = true;
            }
            "--group" => {
                i += 1;
                only_group = Some(args[i].clone());
            }
            other => {
                eprintln!("Unknown arg: {other}");
                std::process::exit(1);
            }
        }
        i += 1;
    }

    fs::create_dir_all(&out_dir).expect("mkdir out_dir");
    if save_tiles {
        fs::create_dir_all(Path::new(&out_dir).join("tiles")).expect("mkdir tiles");
    }

    let t0 = Instant::now();
    let seed = terrain_seed(WORLD_SEED);
    let field = KeenisField::shared(seed);
    let hydro = KeenisHydro::shared(seed);
    let erosion = Arc::new(KeenisErosion::from_parts(seed, field.clone(), hydro.clone()));

    let mut specs = regions();
    if let Some(ref grp) = only_group {
        specs.retain(|s| match (grp.as_str(), s.group) {
            ("macro", RegionGroup::Macro12) => true,
            ("delta", RegionGroup::Delta6) => true,
            ("micro", RegionGroup::Micro6) => true,
            ("lowland", _) => is_pond_diag_region(s.id, s.group),
            ("plains", RegionGroup::Lowland2) => true,
            ("features", RegionGroup::Feature4) => true,
            ("all", _) => true,
            _ => false,
        });
    }
    let n_regions = specs.len();

    let next_idx = AtomicUsize::new(0);
    let results: Vec<Mutex<Option<RegionOutput>>> =
        (0..n_regions).map(|_| Mutex::new(None)).collect();

    std::thread::scope(|s| {
        for _ in 0..threads.max(1) {
            let field = &field;
            let hydro = &hydro;
            let erosion = &erosion;
            let specs = &specs;
            let next_idx = &next_idx;
            let results = &results;
            s.spawn(move || loop {
                let idx = next_idx.fetch_add(1, Ordering::Relaxed);
                if idx >= n_regions {
                    break;
                }
                let spec = &specs[idx];
                let rt = Instant::now();
                let cam = resolve_camera(spec, field, hydro, erosion);
                let x0 = spec.cx - (spec.grid_n as i32 * spec.grid_step) / 2;
                let z0 = spec.cz - (spec.grid_n as i32 * spec.grid_step) / 2;
                let grid = SampleGrid::sample(x0, z0, spec.grid_n, spec.grid_step, hydro, erosion);
                let (metrics, sp, pond_metrics, feat_metrics) = compute_metrics(spec, &grid, cam);
                let hill = render_hillshade(spec, &grid, &metrics);
                let ob3d = render_oblique3d(spec, cam, hydro, erosion, &metrics);
                let delta_panel = if matches!(spec.group, RegionGroup::Delta6) {
                    Some(render_delta_diag_panel(spec, &grid, &hill, &metrics))
                } else {
                    None
                };
                let micro_panel = if matches!(spec.group, RegionGroup::Micro6) {
                    Some(render_micro_diag_panel(spec, &grid, &hill, &metrics, &sp))
                } else {
                    None
                };
                let pond_panel = if is_pond_diag_region(spec.id, spec.group) {
                    Some(render_pond_diag_panel(
                        spec,
                        &grid,
                        &hill,
                        &metrics,
                        &pond_metrics,
                    ))
                } else {
                    None
                };
                let feature_panel = if matches!(spec.group, RegionGroup::Feature4) {
                    Some(render_feature_diag_panel(
                        spec,
                        &grid,
                        &hill,
                        &metrics,
                        &feat_metrics,
                    ))
                } else {
                    None
                };

                match spec.group {
                    RegionGroup::Micro6 => eprintln!(
                        "  [R{:02} {}] 1:1 H={:.0}..{:.0} Lap={:.4} HP4={:.4} HP16={:.4} PSD(2-4/4-8/8-16)={:.3}/{:.3}/{:.3} HF/MF={:.2} B={:.2} Seam={:.2} ({:.1}s)",
                        spec.id,
                        spec.slug,
                        metrics.h_min,
                        metrics.h_max,
                        metrics.micro_laplacian_rms,
                        metrics.micro_hp4_rms,
                        metrics.micro_hp16_rms,
                        metrics.psd_band_2_4m,
                        metrics.psd_band_4_8m,
                        metrics.psd_band_8_16m,
                        metrics.psd_hf_ratio,
                        metrics.psd_spectral_slope,
                        metrics.chunk_seam_ratio,
                        rt.elapsed().as_secs_f32()
                    ),
                    RegionGroup::Delta6 => eprintln!(
                        "  [R{:02} {}] DELTA Flux={:.0} W={:.1} Split={:.0}% Br={} Flat={:.0}% Mdrop={:.1}m Sin={:.1} Perch={} ({:.1}s)",
                        spec.id,
                        spec.slug,
                        metrics.delta_max_flux,
                        metrics.delta_max_half_width,
                        metrics.delta_distributary_frac * 100.0,
                        metrics.delta_channel_branches,
                        metrics.delta_flat_frac * 100.0,
                        metrics.delta_mouth_drop_m,
                        metrics.delta_shoreline_sinuosity,
                        metrics.perched_cells,
                        rt.elapsed().as_secs_f32()
                    ),
                    RegionGroup::Macro12 => eprintln!(
                        "  [R{:02} {}] H={:.0}..{:.0} S95={:.2} Rstr={:.2} Wdrop={:.1}m Wall={:.0}m Perch={} Ponds={}({:.2}%) Lakes={} ({:.1}s)",
                        spec.id,
                        spec.slug,
                        metrics.h_min,
                        metrics.h_max,
                        metrics.slope_p95,
                        metrics.river_straightness,
                        metrics.max_water_drop,
                        metrics.max_bank_wall,
                        metrics.perched_cells,
                        metrics.small_pond_count,
                        metrics.pond_area_pct,
                        metrics.large_lake_count,
                        rt.elapsed().as_secs_f32()
                    ),
                    RegionGroup::Lowland2 => eprintln!(
                        "  [R{:02} {}] LOWLAND H={:.0}..{:.0} Grass={:.0}% Ponds={} Area={:.3}% Circ={:.3} Lakes={} Riv={} ({:.1}s)",
                        spec.id,
                        spec.slug,
                        metrics.h_min,
                        metrics.h_max,
                        metrics.grass_frac * 100.0,
                        metrics.small_pond_count,
                        metrics.pond_area_pct,
                        metrics.mean_circularity,
                        metrics.large_lake_count,
                        metrics.river_cells,
                        rt.elapsed().as_secs_f32()
                    ),
                    RegionGroup::Feature4 => eprintln!(
                        "  [R{:02} {}] FEATURE H={:.0}..{:.0} Lake={} Steps={} Wet={:.2}% Cliff={:.1}% Flat={:.1}% Perch={}+{} Wall={:.0}m ({:.1}s)",
                        spec.id,
                        spec.slug,
                        metrics.h_min,
                        metrics.h_max,
                        metrics.lake_cells,
                        metrics.feat_lake_steps,
                        metrics.feat_wetland_water_pct,
                        metrics.feat_arid_cliff_frac * 100.0,
                        metrics.feat_flat_mesa_frac * 100.0,
                        metrics.perched_cells,
                        metrics.feat_lake_perched,
                        metrics.max_bank_wall,
                        rt.elapsed().as_secs_f32()
                    ),
                }
                *results[idx].lock().unwrap() = Some(RegionOutput {
                    hill,
                    ob3d,
                    delta_panel,
                    micro_panel,
                    pond_panel,
                    feature_panel,
                    metrics,
                });
            });
        }
    });

    let mut hill_tiles = Vec::with_capacity(n_regions);
    let mut ob3d_tiles = Vec::with_capacity(n_regions);
    let mut delta_panels = Vec::new();
    let mut micro_panels = Vec::new();
    let mut pond_panels = Vec::new();
    let mut feature_panels = Vec::new();
    let mut all_metrics = Vec::with_capacity(n_regions);

    for slot in results {
        let out = slot.into_inner().unwrap().unwrap();
        let m = out.metrics;
        if save_tiles {
            let tile_dir = Path::new(&out_dir).join("tiles");
            write_png(
                &tile_dir.join(format!("r{:02}_{}_hillshade.png", m.id, m.slug)),
                HILL_N,
                HILL_N,
                &out.hill,
            );
            write_png(
                &tile_dir.join(format!("r{:02}_{}_oblique3d.png", m.id, m.slug)),
                OBLIQUE_W,
                OBLIQUE_H,
                &out.ob3d,
            );
            if let Some(ref dp) = out.delta_panel {
                write_png(
                    &tile_dir.join(format!("r{:02}_{}_delta_diag.png", m.id, m.slug)),
                    DELTA_PANEL_W,
                    DELTA_PANEL_H,
                    dp,
                );
            }
            if let Some(ref mp) = out.micro_panel {
                write_png(
                    &tile_dir.join(format!("r{:02}_{}_micro_diag.png", m.id, m.slug)),
                    MICRO_PANEL_W,
                    MICRO_PANEL_H,
                    mp,
                );
            }
            if let Some(ref pp) = out.pond_panel {
                write_png(
                    &tile_dir.join(format!("r{:02}_{}_pond_diag.png", m.id, m.slug)),
                    POND_PANEL_W,
                    POND_PANEL_H,
                    pp,
                );
            }
            if let Some(ref fp) = out.feature_panel {
                write_png(
                    &tile_dir.join(format!("r{:02}_{}_feature_diag.png", m.id, m.slug)),
                    FEATURE_PANEL_W,
                    FEATURE_PANEL_H,
                    fp,
                );
            }
        }
        hill_tiles.push(out.hill);
        ob3d_tiles.push(out.ob3d);
        if let Some(dp) = out.delta_panel {
            delta_panels.push(dp);
        }
        if let Some(mp) = out.micro_panel {
            micro_panels.push(mp);
        }
        if let Some(pp) = out.pond_panel {
            pond_panels.push(pp);
        }
        if let Some(fp) = out.feature_panel {
            feature_panels.push(fp);
        }
        all_metrics.push(m);
    }

    let (cols, rows) = if n_regions == 30 {
        (6, 5)
    } else if n_regions == 26 {
        (7, 4)
    } else if n_regions == 24 {
        (6, 4)
    } else if n_regions == 12 {
        (4, 3)
    } else if n_regions == 6 {
        (3, 2)
    } else if n_regions == 4 {
        (2, 2)
    } else {
        let c = (n_regions as f64).sqrt().ceil() as usize;
        let r = n_regions.div_ceil(c);
        (c, r)
    };

    let mut written = Vec::new();

    let hill_banner = format!(
        "KEENIS TERRAIN CRITIC-30 - {} HILLSHADES + HYDRO [{}] SEED {}",
        n_regions,
        tag.to_uppercase(),
        WORLD_SEED
    );
    let (hw, hh, hill_sheet) =
        stitch_contact_sheet(&hill_tiles, HILL_N, HILL_N, cols, rows, &hill_banner);
    let hill_path = Path::new(&out_dir).join(format!("{prefix}_hillshades.png"));
    write_png(&hill_path, hw, hh, &hill_sheet);
    written.push(hill_path);

    let ob_banner = format!(
        "KEENIS TERRAIN CRITIC-30 - {} OBLIQUE 3D PERSPECTIVES [{}] SEED {}",
        n_regions,
        tag.to_uppercase(),
        WORLD_SEED
    );
    let (ow, oh, ob_sheet) =
        stitch_contact_sheet(&ob3d_tiles, OBLIQUE_W, OBLIQUE_H, cols, rows, &ob_banner);
    let ob_path = Path::new(&out_dir).join(format!("{prefix}_oblique3d.png"));
    write_png(&ob_path, ow, oh, &ob_sheet);
    written.push(ob_path);

    if !delta_panels.is_empty() {
        let d_cols = 2;
        let d_rows = delta_panels.len().div_ceil(d_cols);
        let d_banner = format!(
            "KEENIS CRITIC-30 - 6 RIVER DELTAS & ESTUARIES: HILLSHADE + DISTRIBUTARY MASK + SEA PROFILE [{}]",
            tag.to_uppercase()
        );
        let (dw, dh, d_sheet) = stitch_contact_sheet(
            &delta_panels,
            DELTA_PANEL_W,
            DELTA_PANEL_H,
            d_cols,
            d_rows,
            &d_banner,
        );
        let d_path = Path::new(&out_dir).join(format!("{prefix}_deltas_diag.png"));
        write_png(&d_path, dw, dh, &d_sheet);
        written.push(d_path);
    }

    if !micro_panels.is_empty() {
        let m_cols = 2;
        let m_rows = micro_panels.len().div_ceil(m_cols);
        let m_banner = format!(
            "KEENIS CRITIC-30 - 6 CLOSE-UP 1:1 (128X128) MICRO-RELIEF & 2D FFT SPECTRUM [{}]",
            tag.to_uppercase()
        );
        let (mw, mh, m_sheet) = stitch_contact_sheet(
            &micro_panels,
            MICRO_PANEL_W,
            MICRO_PANEL_H,
            m_cols,
            m_rows,
            &m_banner,
        );
        let m_path = Path::new(&out_dir).join(format!("{prefix}_micro_1to1.png"));
        write_png(&m_path, mw, mh, &m_sheet);
        written.push(m_path);
    }

    if !pond_panels.is_empty() {
        let p_cols = 2;
        let p_rows = pond_panels.len().div_ceil(p_cols);
        let p_banner = format!(
            "KEENIS CRITIC-30 - LOWLAND POND DIAGNOSTICS (R05, R11, R25, R26) [{}]",
            tag.to_uppercase()
        );
        let (pw, ph, p_sheet) = stitch_contact_sheet(
            &pond_panels,
            POND_PANEL_W,
            POND_PANEL_H,
            p_cols,
            p_rows,
            &p_banner,
        );
        let p_path = Path::new(&out_dir).join(format!("{prefix}_ponds_diag.png"));
        write_png(&p_path, pw, ph, &p_sheet);
        written.push(p_path);
    }

    if !feature_panels.is_empty() {
        let f_cols = 2;
        let f_rows = feature_panels.len().div_ceil(f_cols);
        let f_banner = format!(
            "KEENIS CRITIC-30 - FEATURES DIAGNOSTICS (R27 TARN, R28 PATERNOSTER, R29 WETLAND, R30 ARID MESA) [{}]",
            tag.to_uppercase()
        );
        let (fw, fh, f_sheet) = stitch_contact_sheet(
            &feature_panels,
            FEATURE_PANEL_W,
            FEATURE_PANEL_H,
            f_cols,
            f_rows,
            &f_banner,
        );
        let f_path = Path::new(&out_dir).join(format!("{prefix}_features_diag.png"));
        write_png(&f_path, fw, fh, &f_sheet);
        written.push(f_path);
    }

    let json_path = Path::new(&out_dir).join(format!("{prefix}_metrics.json"));
    write_metrics_json(&json_path, &tag, &all_metrics);
    written.push(json_path);

    println!("Done in {:.2}s:", t0.elapsed().as_secs_f32());
    for p in written {
        println!("  {}", p.display());
    }
}
