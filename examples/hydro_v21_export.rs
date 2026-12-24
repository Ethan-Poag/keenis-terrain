// SPDX-License-Identifier: MIT
//! Rust-to-Python Critic Data & Preview Exporter for Keenis Hydro v2.1.
//!
//! Samples `KeenisField` + `KeenisHydro` on key showcase regions (alpine-to-delta, braided
//! floodplain, lake region, waterfall/karst region, super-tile seam crossing) plus the 24
//! Gate-1 F18 regions, and writes:
//!   - `f18_h.bin`      (raw little-endian `f32`, `H * W`, row-major z outer / x inner)
//!   - `final_h.bin`    (raw little-endian `f32`, `H * W`)
//!   - `water_y.bin`    (raw little-endian `f32`, `H * W`; `NaN` where dry)
//!   - `water_mask.bin` (raw `u8`, `H * W`; feature IDs compatible with `earth_metrics.py`:
//!                       0=dry, 1=ocean, 2=river, 3=lake, 4=delta/split channel)
//!   - `meta.json`      (region coordinates, step_m, sea_level, versions, hashes, summary stats)
//!   - `preview.png`    (hillshaded terrain + bathymetry/river/lake RGB preview)
//!
//! Usage:
//!   `cargo run --release --example hydro_v21_export --features test-support -- --out <dir> [--smoke]`

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::too_many_lines,
    clippy::similar_names
)]

use keenis_terrain::seeds::terrain_seed;
use keenis_terrain::{
    FORMULA_VERSION, HYDRO_VERSION, KeenisHydro, SEA_LEVEL, default_hydro_params_hash,
    default_params_hash,
};
use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::thread;
use std::time::Instant;

// Feature IDs matching `water-r4/shared/earth_metrics.py`
const FEAT_DRY: u8 = 0;
const FEAT_OCEAN: u8 = 1;
const FEAT_RIVER: u8 = 2;
const FEAT_LAKE: u8 = 3;
const FEAT_DELTA_CHANNEL: u8 = 4;

#[derive(Clone, Copy)]
struct ExportRegion {
    name: &'static str,
    kind: &'static str,
    world_seed: u64,
    x0: i32,
    z0: i32,
    grid_n: usize,
    step_m: i32,
}

const SHOWCASE_REGIONS: &[ExportRegion] = &[
    ExportRegion {
        name: "alpine_to_delta",
        kind: "showcase",
        world_seed: 42069,
        x0: 2048,
        z0: -768,
        grid_n: 512,
        step_m: 4,
    },
    ExportRegion {
        name: "braided_floodplain",
        kind: "showcase",
        world_seed: 42069,
        x0: -2560,
        z0: 0,
        grid_n: 512,
        step_m: 4,
    },
    ExportRegion {
        name: "lake_region",
        kind: "showcase",
        world_seed: 42069,
        x0: -768,
        z0: 5376,
        grid_n: 256,
        step_m: 4,
    },
    ExportRegion {
        name: "waterfall_karst",
        kind: "showcase",
        world_seed: 42069,
        x0: -1024,
        z0: 512,
        grid_n: 256,
        step_m: 4,
    },
    ExportRegion {
        name: "seam_crossing",
        kind: "showcase",
        world_seed: 42069,
        x0: 512,
        z0: 512,
        grid_n: 256,
        step_m: 4,
    },
];

/// Same 24 regions from Gate 1 (`tests/hydro_v21_f18_identity.rs`), exported at 64×64 @ 4 m/px
/// (covering each 16×16-chunk = 256×256-block region).
const F18_REGIONS: &[(&str, u64, i32, i32)] = &[
    ("f18_s42069_spawn_upland", 42069, 0, 0),
    ("f18_s42069_river_valley", 42069, -96 * 16, 24 * 16),
    ("f18_s42069_foothill_sw", 42069, -32 * 16, 64 * 16),
    ("f18_s42069_upland_west", 42069, -448 * 16, 320 * 16),
    ("f18_s42069_high_upland", 42069, -156 * 16, 112 * 16),
    ("f18_s42069_coastal_est", 42069, 556 * 16, -38 * 16),
    ("f18_s1337_origin", 1337, 0, 0),
    ("f18_s1337_ne_shelf", 1337, 128 * 16, -128 * 16),
    ("f18_s1337_sw_basin", 1337, -160 * 16, 128 * 16),
    ("f18_s1337_se_plain", 1337, 256 * 16, 256 * 16),
    ("f18_s1337_se_upland", 1337, 320 * 16, 320 * 16),
    ("f18_s1337_east_coast", 1337, 384 * 16, -64 * 16),
    ("f18_s99999_origin", 99999, 0, 0),
    ("f18_s99999_ne_upland", 99999, 160 * 16, -160 * 16),
    ("f18_s99999_sw_valley", 99999, -128 * 16, 192 * 16),
    ("f18_s99999_se_alpine", 99999, 320 * 16, 128 * 16),
    ("f18_s99999_nw_coast", 99999, -320 * 16, -128 * 16),
    ("f18_s99999_north_shelf", 99999, 64 * 16, -320 * 16),
    ("f18_s20261213_upland_a", 20261213, 256 * 16, -192 * 16),
    ("f18_s20261213_upland_b", 20261213, -192 * 16, 256 * 16),
    ("f18_s20261213_se_shelf", 20261213, 192 * 16, 128 * 16),
    ("f18_s20261213_ne_alpine", 20261213, 320 * 16, -256 * 16),
    ("f18_s20261213_sw_plain", 20261213, -256 * 16, 320 * 16),
    ("f18_s20261213_south_coast", 20261213, 128 * 16, 384 * 16),
];

fn write_f32_bin(path: &Path, data: &[f32]) -> std::io::Result<()> {
    let mut w = BufWriter::new(File::create(path)?);
    for &v in data {
        w.write_all(&v.to_le_bytes())?;
    }
    w.flush()
}

fn write_preview_png(
    path: &Path,
    n: usize,
    final_h: &[f32],
    water_y: &[f32],
    water_mask: &[u8],
    step_m: f32,
) -> std::io::Result<()> {
    let mut rgb = vec![0u8; n * n * 3];
    let sea = SEA_LEVEL as f32;

    for r in 0..n {
        let rm = r.saturating_sub(1);
        let rp = (r + 1).min(n - 1);
        for c in 0..n {
            let cm = c.saturating_sub(1);
            let cp = (c + 1).min(n - 1);
            let i = r * n + c;
            let h = final_h[i];
            let feat = water_mask[i];

            let (cr, cg, cb) = if feat != FEAT_DRY {
                let wy = if water_y[i].is_finite() { water_y[i] } else { sea };
                let depth = (wy - h).max(0.0);
                let d_t = (depth / 12.0).clamp(0.0, 1.0);
                match feat {
                    FEAT_OCEAN => (
                        (24.0 * (1.0 - 0.55 * d_t)) as u8,
                        (74.0 * (1.0 - 0.45 * d_t)) as u8,
                        (138.0 * (1.0 - 0.30 * d_t)) as u8,
                    ),
                    FEAT_LAKE => (
                        (28.0 * (1.0 - 0.3 * d_t)) as u8,
                        (135.0 * (1.0 - 0.25 * d_t)) as u8,
                        (192.0 * (1.0 - 0.15 * d_t)) as u8,
                    ),
                    FEAT_DELTA_CHANNEL => (36, 152, 208),
                    _ => (42, 168, 224),
                }
            } else {
                // Simple NW directional hillshade + hypsometric tint
                let gx = (final_h[r * n + cp] - final_h[r * n + cm]) / (2.0 * step_m);
                let gz = (final_h[rp * n + c] - final_h[rm * n + c]) / (2.0 * step_m);
                let nx = -gx;
                let nz = -gz;
                let ny = 1.0f32;
                let inv_l = 1.0 / (nx * nx + ny * ny + nz * nz).sqrt();
                let shade = ((nx * -0.55 + ny * 0.72 + nz * -0.42) * inv_l)
                    .clamp(0.25, 1.15);

                let (br, bg, bb) = if h < sea + 2.5 {
                    (212.0f32, 198.0, 148.0) // beach / coast
                } else if h < sea + 45.0 {
                    (78.0, 134.0, 72.0) // lowland green
                } else if h < sea + 110.0 {
                    (118.0, 128.0, 86.0) // foothills
                } else if h < sea + 165.0 {
                    (138.0, 134.0, 126.0) // alpine rock
                } else {
                    (236.0, 240.0, 246.0) // snow peaks
                };
                (
                    (br * shade).clamp(0.0, 255.0) as u8,
                    (bg * shade).clamp(0.0, 255.0) as u8,
                    (bb * shade).clamp(0.0, 255.0) as u8,
                )
            };

            rgb[i * 3] = cr;
            rgb[i * 3 + 1] = cg;
            rgb[i * 3 + 2] = cb;
        }
    }

    let file = File::create(path)?;
    let w = BufWriter::new(file);
    let mut enc = png::Encoder::new(w, n as u32, n as u32);
    enc.set_color(png::ColorType::Rgb);
    enc.set_depth(png::BitDepth::Eight);
    let mut writer = enc.write_header().map_err(std::io::Error::other)?;
    writer.write_image_data(&rgb).map_err(std::io::Error::other)?;
    Ok(())
}

struct ExportSummary {
    name: &'static str,
    kind: &'static str,
    world_seed: u64,
    grid_n: usize,
    step_m: i32,
    wet_pct: f64,
    inland_wet_pct: f64,
    upland_rmse: f64,
    elapsed_ms: f64,
}

fn export_region(
    out_root: &Path,
    reg: &ExportRegion,
    hydro: &Arc<KeenisHydro>,
) -> std::io::Result<ExportSummary> {
    let t0 = Instant::now();
    let n = reg.grid_n;
    let total = n * n;
    let mut f18_h = vec![0.0f32; total];
    let mut final_h = vec![0.0f32; total];
    let mut water_y = vec![f32::NAN; total];
    let mut water_mask = vec![FEAT_DRY; total];

    let threads = 4usize;
    let rows_per = n.div_ceil(threads);
    let sea = SEA_LEVEL as f32;

    thread::scope(|s| {
        let mut f18_chunks = f18_h.chunks_mut(rows_per * n);
        let mut fin_chunks = final_h.chunks_mut(rows_per * n);
        let mut wy_chunks = water_y.chunks_mut(rows_per * n);
        let mut wm_chunks = water_mask.chunks_mut(rows_per * n);

        for ti in 0..threads {
            let (Some(f18_c), Some(fin_c), Some(wy_c), Some(wm_c)) = (
                f18_chunks.next(),
                fin_chunks.next(),
                wy_chunks.next(),
                wm_chunks.next(),
            ) else {
                break;
            };
            let h_ref = Arc::clone(hydro);
            let x0 = reg.x0;
            let z0 = reg.z0;
            let step = reg.step_m;
            s.spawn(move || {
                let field = h_ref.field();
                for k in 0..f18_c.len() {
                    let gi = ti * rows_per * n + k;
                    let r = gi / n;
                    let c = gi % n;
                    let wx = f64::from(x0 + c as i32 * step);
                    let wz = f64::from(z0 + r as i32 * step);
                    let fh = field.sample_column(wx, wz).height;
                    let hc = h_ref.sample_column(wx, wz);

                    f18_c[k] = fh;
                    fin_c[k] = hc.base.height;

                    if hc.has_water() && hc.river_water_y > hc.base.height + 0.05 {
                        wy_c[k] = hc.river_water_y;
                        wm_c[k] = if hc.river_is_lake {
                            FEAT_LAKE
                        } else if hc.river_is_split {
                            FEAT_DELTA_CHANNEL
                        } else {
                            FEAT_RIVER
                        };
                    } else if hc.base.height < sea - 0.05 {
                        wy_c[k] = sea;
                        wm_c[k] = FEAT_OCEAN;
                    } else {
                        wy_c[k] = f32::NAN;
                        wm_c[k] = FEAT_DRY;
                    }
                }
            });
        }
    });

    // Compute quick summary metrics
    let mut wet_cnt = 0usize;
    let mut inland_wet_cnt = 0usize;
    let mut upland_cnt = 0usize;
    let mut upland_sq_err = 0.0f64;
    for i in 0..total {
        let m = water_mask[i];
        if m != FEAT_DRY {
            wet_cnt += 1;
            if m != FEAT_OCEAN {
                inland_wet_cnt += 1;
            }
        } else if f18_h[i] > sea + 25.0 {
            upland_cnt += 1;
            let d = f64::from(final_h[i] - f18_h[i]);
            upland_sq_err += d * d;
        }
    }
    let wet_pct = 100.0 * wet_cnt as f64 / total.max(1) as f64;
    let inland_wet_pct = 100.0 * inland_wet_cnt as f64 / total.max(1) as f64;
    let upland_rmse = if upland_cnt > 0 {
        (upland_sq_err / upland_cnt as f64).sqrt()
    } else {
        0.0
    };

    let rdir = out_root.join(reg.name);
    fs::create_dir_all(&rdir)?;
    write_f32_bin(&rdir.join("f18_h.bin"), &f18_h)?;
    write_f32_bin(&rdir.join("final_h.bin"), &final_h)?;
    write_f32_bin(&rdir.join("water_y.bin"), &water_y)?;
    fs::write(rdir.join("water_mask.bin"), &water_mask)?;
    write_preview_png(
        &rdir.join("preview.png"),
        n,
        &final_h,
        &water_y,
        &water_mask,
        reg.step_m as f32,
    )?;

    let hp_hash = default_hydro_params_hash();
    let p_hash = default_params_hash();
    let meta = format!(
        concat!(
            "{{\n",
            "  \"name\": \"{}\",\n",
            "  \"kind\": \"{}\",\n",
            "  \"world_seed\": {},\n",
            "  \"x0\": {},\n",
            "  \"z0\": {},\n",
            "  \"width\": {},\n",
            "  \"height\": {},\n",
            "  \"step_m\": {},\n",
            "  \"sea_level\": {:.1},\n",
            "  \"formula_version\": {},\n",
            "  \"hydro_version\": {},\n",
            "  \"hydro_params_hash\": \"{:#018x}\",\n",
            "  \"params_hash\": \"{:#018x}\",\n",
            "  \"wet_pct\": {:.4},\n",
            "  \"inland_wet_pct\": {:.4},\n",
            "  \"upland_rmse\": {:.6}\n",
            "}}\n"
        ),
        reg.name,
        reg.kind,
        reg.world_seed,
        reg.x0,
        reg.z0,
        n,
        n,
        reg.step_m,
        SEA_LEVEL,
        FORMULA_VERSION,
        HYDRO_VERSION,
        hp_hash,
        p_hash,
        wet_pct,
        inland_wet_pct,
        upland_rmse
    );
    fs::write(rdir.join("meta.json"), meta)?;

    Ok(ExportSummary {
        name: reg.name,
        kind: reg.kind,
        world_seed: reg.world_seed,
        grid_n: n,
        step_m: reg.step_m,
        wet_pct,
        inland_wet_pct,
        upland_rmse,
        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
    })
}

fn main() -> std::io::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let mut out_dir = PathBuf::from("/tmp/hv21_export");
    let mut smoke = false;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--out" => {
                i += 1;
                if i < args.len() {
                    out_dir = PathBuf::from(&args[i]);
                }
            }
            "--smoke" => {
                smoke = true;
            }
            _ => {}
        }
        i += 1;
    }

    fs::create_dir_all(&out_dir)?;
    let t_all = Instant::now();

    let mut regions: Vec<ExportRegion> = SHOWCASE_REGIONS
        .iter()
        .map(|r| {
            let mut r = *r;
            if smoke {
                r.grid_n = r.grid_n.min(128);
            }
            r
        })
        .collect();

    let f18_n = if smoke { 32 } else { 64 };
    let f18_step = if smoke { 8 } else { 4 };
    for &(name, world_seed, x0, z0) in F18_REGIONS {
        regions.push(ExportRegion {
            name,
            kind: "f18_identity",
            world_seed,
            x0,
            z0,
            grid_n: f18_n,
            step_m: f18_step,
        });
    }

    let mut hydro_cache: HashMap<u64, Arc<KeenisHydro>> = HashMap::new();
    let mut summaries = Vec::with_capacity(regions.len());

    for reg in &regions {
        let hydro = hydro_cache
            .entry(reg.world_seed)
            .or_insert_with(|| KeenisHydro::shared(terrain_seed(reg.world_seed)))
            .clone();
        let sum = export_region(&out_dir, reg, &hydro)?;
        eprintln!(
            "EXPORT {:28} ({:12}, seed={:<8} {}x{}@{}m): wet={:5.2}% inland={:5.2}% upland_rmse={:.4} ({:.0} ms)",
            sum.name,
            sum.kind,
            sum.world_seed,
            sum.grid_n,
            sum.grid_n,
            sum.step_m,
            sum.wet_pct,
            sum.inland_wet_pct,
            sum.upland_rmse,
            sum.elapsed_ms
        );
        summaries.push(sum);
    }

    // Write top-level manifest.json
    let mut manifest = String::from("{\n");
    manifest.push_str(&format!("  \"formula_version\": {FORMULA_VERSION},\n"));
    manifest.push_str(&format!("  \"hydro_version\": {HYDRO_VERSION},\n"));
    manifest.push_str(&format!(
        "  \"hydro_params_hash\": \"{:#018x}\",\n",
        default_hydro_params_hash()
    ));
    manifest.push_str(&format!(
        "  \"params_hash\": \"{:#018x}\",\n",
        default_params_hash()
    ));
    manifest.push_str(&format!("  \"smoke\": {smoke},\n"));
    manifest.push_str("  \"regions\": [\n");
    for (idx, s) in summaries.iter().enumerate() {
        let comma = if idx + 1 < summaries.len() { "," } else { "" };
        manifest.push_str(&format!(
            "    {{\"name\": \"{}\", \"kind\": \"{}\", \"world_seed\": {}, \"grid_n\": {}, \"step_m\": {}, \"wet_pct\": {:.4}, \"inland_wet_pct\": {:.4}, \"upland_rmse\": {:.6}}}{comma}\n",
            s.name, s.kind, s.world_seed, s.grid_n, s.step_m, s.wet_pct, s.inland_wet_pct, s.upland_rmse
        ));
    }
    manifest.push_str("  ]\n}\n");
    fs::write(out_dir.join("manifest.json"), manifest)?;

    eprintln!(
        "EXPORT COMPLETE: {} regions written to {} in {:.2}s",
        summaries.len(),
        out_dir.display(),
        t_all.elapsed().as_secs_f64()
    );
    Ok(())
}
