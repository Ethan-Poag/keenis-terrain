//! Specialized diagnostic visualizers for:
//! 1. Delta & Estuary regions (R13–R18): Hillshade + Water/Distributary Mask + Longitudinal Elevation Profile to Sea Level.
//! 2. Close-up 1:1 Micro-Relief crops (R19–R24): 1:1 Hillshade + High-Pass 16m Residual Heatmap + 5-Band 2D FFT PSD Chart.

use crate::features::{ARID_CLIFF_SLOPE, FeatureMetrics};
use crate::font::{draw_text, fill_rect_alpha};
use crate::ponds::{PondCellClass, PondMetrics};
use crate::regions::RegionSpec;
use crate::render::{HILL_N, RegionMetrics, SampleGrid};
use crate::spectrum::MicroSpectrumMetrics;
use keenis_terrain::SEA_LEVEL;

pub const DELTA_PANEL_W: usize = 1024;
pub const DELTA_PANEL_H: usize = 768;

pub const MICRO_PANEL_W: usize = 1024;
pub const MICRO_PANEL_H: usize = 512;

pub const POND_PANEL_W: usize = 1024;
pub const POND_PANEL_H: usize = 512;

pub const FEATURE_PANEL_W: usize = 1024;
pub const FEATURE_PANEL_H: usize = 512;

fn blit(dst: &mut [u8], dst_w: usize, src: &[u8], src_w: usize, src_h: usize, ox: usize, oy: usize) {
    for y in 0..src_h {
        let s = y * src_w * 3;
        let d = ((oy + y) * dst_w + ox) * 3;
        dst[d..d + src_w * 3].copy_from_slice(&src[s..s + src_w * 3]);
    }
}

fn draw_line(
    img: &mut [u8],
    w: usize,
    h: usize,
    x0: isize,
    y0: isize,
    x1: isize,
    y1: isize,
    color: [u8; 3],
    thickness: isize,
) {
    let dx = (x1 - x0).abs();
    let dy = (y1 - y0).abs();
    let steps = dx.max(dy).max(1);
    for s in 0..=steps {
        let t = s as f64 / steps as f64;
        let px = (x0 as f64 + (x1 - x0) as f64 * t).round() as isize;
        let py = (y0 as f64 + (y1 - y0) as f64 * t).round() as isize;
        for oy in -thickness..=thickness {
            for ox in -thickness..=thickness {
                let x = px + ox;
                let y = py + oy;
                if x >= 0 && y >= 0 && (x as usize) < w && (y as usize) < h {
                    let idx = (y as usize * w + x as usize) * 3;
                    img[idx] = color[0];
                    img[idx + 1] = color[1];
                    img[idx + 2] = color[2];
                }
            }
        }
    }
}

/// Render 512x512 water-channel & distributary mask for a delta region.
pub fn render_delta_mask(spec: &RegionSpec, grid: &SampleGrid, m: &RegionMetrics) -> Vec<u8> {
    let n = grid.n;
    let out_n = HILL_N;
    let mut img = vec![0u8; out_n * out_n * 3];
    let sea = SEA_LEVEL as f32;

    for iz in 0..n {
        for ix in 0..n {
            let c = &grid.cells[grid.idx(ix, iz)];
            let rgb: [u8; 3] = if c.is_ocean {
                if c.h < sea - 8.0 {
                    [14, 40, 86] // Deep ocean
                } else {
                    [34, 96, 154] // Shallow coastal shelf
                }
            } else if c.is_lake {
                [55, 130, 245] // Lake / lagoon
            } else if c.is_river {
                let mut max_drop = 0.0f32;
                let mut perched = false;
                for (dx, dz) in [(1isize, 0isize), (-1, 0), (0, 1), (0, -1)] {
                    let jx = (ix as isize + dx).clamp(0, (n - 1) as isize) as usize;
                    let jz = (iz as isize + dz).clamp(0, (n - 1) as isize) as usize;
                    let nb = &grid.cells[grid.idx(jx, jz)];
                    if nb.is_river {
                        max_drop = max_drop.max((c.water_y - nb.water_y).abs());
                    } else if !nb.has_water() && c.water_y > nb.h + 1.5 {
                        perched = true;
                    }
                }
                if max_drop > 3.5 {
                    [255, 45, 175] // Waterfall / drop
                } else if perched {
                    [255, 155, 30] // Perched
                } else if c.river_is_split {
                    [75, 255, 175] // Split / distributary channel
                } else {
                    [38, 210, 255] // Primary river channel
                }
            } else if c.h <= sea + 2.0 {
                [212, 192, 132] // Intertidal / mudflat / beach
            } else if c.h <= sea + 8.0 {
                [136, 174, 108] // Alluvial delta flat
            } else {
                let elev_t = ((c.h - (sea + 8.0)) / 120.0).clamp(0.0, 1.0);
                let v = (58.0 + elev_t * 62.0) as u8;
                [v, v, (v as u16 + 4).min(255) as u8] // Muted upland
            };

            let idx = (iz * out_n + ix) * 3;
            img[idx] = rgb[0];
            img[idx + 1] = rgb[1];
            img[idx + 2] = rgb[2];
        }
    }

    // Draw profile transect line on the mask if mouth_pos & mouth_dir are known
    if let (Some((mx, mz)), Some((dx, dz))) = (spec.mouth_pos, spec.mouth_dir) {
        let x_up = ((mx - dx * 450.0 - grid.x0 as f64) / grid.step as f64) as isize;
        let z_up = ((mz - dz * 450.0 - grid.z0 as f64) / grid.step as f64) as isize;
        let x_dn = ((mx + dx * 250.0 - grid.x0 as f64) / grid.step as f64) as isize;
        let z_dn = ((mz + dz * 250.0 - grid.z0 as f64) / grid.step as f64) as isize;
        draw_line(&mut img, out_n, out_n, x_up, z_up, x_dn, z_dn, [255, 235, 60], 1);
        // Mouth dot
        let mpx = ((mx - grid.x0 as f64) / grid.step as f64) as isize;
        let mpz = ((mz - grid.z0 as f64) / grid.step as f64) as isize;
        for oy in -4..=4 {
            for ox in -4..=4 {
                if ox * ox + oy * oy <= 16 {
                    let x = mpx + ox;
                    let y = mpz + oy;
                    if x >= 0 && y >= 0 && (x as usize) < out_n && (y as usize) < out_n {
                        let idx = (y as usize * out_n + x as usize) * 3;
                        img[idx] = 255;
                        img[idx + 1] = 60;
                        img[idx + 2] = 60;
                    }
                }
            }
        }
    }

    fill_rect_alpha(&mut img, out_n, out_n, 0, 0, out_n, 24, [12, 16, 22], 0.82);
    draw_text(
        &mut img,
        out_n,
        out_n,
        8,
        6,
        &format!("CHANNEL/DISTRIBUTARY MASK  BR:{}", m.delta_channel_branches),
        [240, 248, 255],
        2,
    );

    fill_rect_alpha(
        &mut img,
        out_n,
        out_n,
        0,
        out_n - 20,
        out_n,
        20,
        [12, 16, 22],
        0.84,
    );
    draw_text(
        &mut img,
        out_n,
        out_n,
        8,
        out_n - 14,
        "CYAN:MAIN  MINT:SPLIT  TAN:INTERTIDAL  SAGE:FLAT  YEL:PROFILE",
        [220, 235, 250],
        1,
    );
    img
}

/// Render 1024x256 longitudinal elevation profile to sea level along the mouth seaward vector.
pub fn render_delta_profile(spec: &RegionSpec, grid: &SampleGrid, m: &RegionMetrics) -> Vec<u8> {
    let w = DELTA_PANEL_W;
    let h = 256usize;
    let mut img = vec![16u8; w * h * 3];

    let (mx, mz) = spec.mouth_pos.unwrap_or((spec.cx as f64, spec.cz as f64));
    let (dx, dz) = spec.mouth_dir.unwrap_or((1.0, 0.0));
    let px = -dz;
    let pz = dx;
    let sea = SEA_LEVEL as f32;

    // Sample from s = -450m (upstream) to +250m (offshore)
    let s_min = -450.0f64;
    let s_max = 250.0f64;
    let n_pts = 350usize;
    let mut bed_h = vec![f32::NAN; n_pts];
    let mut wat_h = vec![f32::NAN; n_pts];
    let mut bank_h = vec![f32::NAN; n_pts];

    for k in 0..n_pts {
        let s = s_min + (s_max - s_min) * (k as f64 / (n_pts - 1) as f64);
        let bx = mx + dx * s;
        let bz = mz + dz * s;
        // Search +/- 44m perpendicular to capture the river thalweg even if meandering
        let mut min_bed = f32::INFINITY;
        let mut max_bank = f32::NEG_INFINITY;
        let mut best_wat = f32::NAN;
        let mut found_river = false;
        for off in (-44..=44).step_by(4) {
            let wx = bx + px * (off as f64);
            let wz = bz + pz * (off as f64);
            let fx = (wx - grid.x0 as f64) / grid.step as f64;
            let fz = (wz - grid.z0 as f64) / grid.step as f64;
            if fx < 0.0 || fz < 0.0 || fx >= grid.n as f64 || fz >= grid.n as f64 {
                continue;
            }
            let c = &grid.cells[grid.idx(fx as usize, fz as usize)];
            min_bed = min_bed.min(c.h);
            max_bank = max_bank.max(c.h);
            if c.is_river {
                found_river = true;
                if best_wat.is_nan() || c.water_y < best_wat {
                    best_wat = c.water_y;
                }
            } else if !found_river && c.has_water() && best_wat.is_nan() {
                best_wat = c.water_y;
            }
        }
        if min_bed.is_finite() {
            bed_h[k] = min_bed;
            bank_h[k] = max_bank;
            wat_h[k] = best_wat;
        }
    }

    // Determine Y axis bounds
    let mut y_lo = sea - 18.0;
    let mut y_hi = sea + 24.0;
    for k in 0..n_pts {
        if bed_h[k].is_finite() {
            y_lo = y_lo.min(bed_h[k] - 4.0);
            y_hi = y_hi.max(bed_h[k] + 6.0);
        }
        if wat_h[k].is_finite() {
            y_hi = y_hi.max(wat_h[k] + 6.0);
        }
    }
    y_hi = y_hi.min(sea + 160.0);
    y_lo = y_lo.max(sea - 45.0);

    let plot_x0 = 64usize;
    let plot_x1 = w - 20;
    let plot_y0 = 32usize;
    let plot_y1 = h - 30;
    let plot_w = plot_x1 - plot_x0;
    let plot_h = plot_y1 - plot_y0;

    // Background plot area
    fill_rect_alpha(&mut img, w, h, plot_x0, plot_y0, plot_w, plot_h, [24, 30, 38], 1.0);

    let y_to_px = |y_val: f32| -> isize {
        let t = ((y_val - y_lo) / (y_hi - y_lo).max(1.0)).clamp(0.0, 1.0);
        (plot_y1 as f32 - t * (plot_h as f32)).round() as isize
    };
    let s_to_px = |s_val: f64| -> isize {
        let t = ((s_val - s_min) / (s_max - s_min)).clamp(0.0, 1.0);
        (plot_x0 as f64 + t * (plot_w as f64)).round() as isize
    };

    // Draw horizontal sea level line (Y=63)
    let sea_py = y_to_px(sea);
    for px_i in (plot_x0..plot_x1).step_by(6) {
        for dx_i in 0..3 {
            let x = (px_i + dx_i).min(plot_x1 - 1);
            if sea_py >= plot_y0 as isize && sea_py < plot_y1 as isize {
                let idx = (sea_py as usize * w + x) * 3;
                img[idx] = 80;
                img[idx + 1] = 200;
                img[idx + 2] = 255;
            }
        }
    }

    // Draw vertical mouth line (s = 0m)
    let mouth_px = s_to_px(0.0);
    for py_i in (plot_y0..plot_y1).step_by(4) {
        let idx = (py_i * w + mouth_px as usize) * 3;
        img[idx] = 255;
        img[idx + 1] = 90;
        img[idx + 2] = 90;
    }

    // Fill bed & water columns
    for k in 0..n_pts {
        let s = s_min + (s_max - s_min) * (k as f64 / (n_pts - 1) as f64);
        let x = s_to_px(s) as usize;
        let x_next = if k + 1 < n_pts {
            let s2 = s_min + (s_max - s_min) * ((k + 1) as f64 / (n_pts - 1) as f64);
            (s_to_px(s2) as usize).max(x + 1).min(plot_x1)
        } else {
            (x + 2).min(plot_x1)
        };
        if bed_h[k].is_finite() {
            let by = y_to_px(bed_h[k]).clamp(plot_y0 as isize, plot_y1 as isize) as usize;
            // Water fill above bed
            if wat_h[k].is_finite() {
                let wy = y_to_px(wat_h[k]).clamp(plot_y0 as isize, plot_y1 as isize) as usize;
                if wy < by {
                    for py in wy..by {
                        for xx in x..x_next {
                            let idx = (py * w + xx) * 3;
                            img[idx] = 38;
                            img[idx + 1] = 132;
                            img[idx + 2] = 212;
                        }
                    }
                }
            }
            // Ground bed fill
            for py in by..plot_y1 {
                for xx in x..x_next {
                    let idx = (py * w + xx) * 3;
                    img[idx] = 112;
                    img[idx + 1] = 98;
                    img[idx + 2] = 76;
                }
            }
        }
    }

    // Draw bank envelope line (muted green-gray) and water surface line (bright cyan)
    for k in 0..(n_pts - 1) {
        let s1 = s_min + (s_max - s_min) * (k as f64 / (n_pts - 1) as f64);
        let s2 = s_min + (s_max - s_min) * ((k + 1) as f64 / (n_pts - 1) as f64);
        let x1 = s_to_px(s1);
        let x2 = s_to_px(s2);
        if bank_h[k].is_finite() && bank_h[k + 1].is_finite() {
            draw_line(
                &mut img,
                w,
                h,
                x1,
                y_to_px(bank_h[k]),
                x2,
                y_to_px(bank_h[k + 1]),
                [150, 175, 130],
                0,
            );
        }
        if wat_h[k].is_finite() && wat_h[k + 1].is_finite() {
            draw_line(
                &mut img,
                w,
                h,
                x1,
                y_to_px(wat_h[k]),
                x2,
                y_to_px(wat_h[k + 1]),
                [110, 235, 255],
                1,
            );
        }
    }

    // Labels
    draw_text(
        &mut img,
        w,
        h,
        12,
        8,
        &format!(
            "LONGITUDINAL PROFILE TO SEA LEVEL (Y=63)  |  FLUX:{:.0}  W:{:.1}  SPLIT:{:.0}%  MDROP:{:.1}M",
            m.delta_max_flux,
            m.delta_max_half_width,
            m.delta_distributary_frac * 100.0,
            m.delta_mouth_drop_m
        ),
        [235, 242, 255],
        1,
    );
    draw_text(&mut img, w, h, 8, plot_y0, &format!("{:.0}M", y_hi), [200, 210, 225], 1);
    draw_text(
        &mut img,
        w,
        h,
        8,
        (sea_py - 4).clamp(plot_y0 as isize, (plot_y1 - 8) as isize) as usize,
        "SEA63",
        [90, 210, 255],
        1,
    );
    draw_text(&mut img, w, h, 8, plot_y1 - 8, &format!("{:.0}M", y_lo), [200, 210, 225], 1);
    draw_text(&mut img, w, h, plot_x0, h - 18, "-450M UPSTREAM", [200, 210, 225], 1);
    draw_text(
        &mut img,
        w,
        h,
        (mouth_px - 28).max(plot_x0 as isize) as usize,
        h - 18,
        "0M MOUTH",
        [255, 120, 120],
        1,
    );
    draw_text(&mut img, w, h, plot_x1 - 110, h - 18, "+250M OFFSHORE", [200, 210, 225], 1);

    img
}

/// Compose the 1024x768 Delta Diagnostic Panel (Hillshade | Mask / Elevation Profile).
pub fn render_delta_diag_panel(
    spec: &RegionSpec,
    grid: &SampleGrid,
    hillshade: &[u8],
    m: &RegionMetrics,
) -> Vec<u8> {
    let mut panel = vec![14u8; DELTA_PANEL_W * DELTA_PANEL_H * 3];
    let mask = render_delta_mask(spec, grid, m);
    let prof = render_delta_profile(spec, grid, m);
    blit(&mut panel, DELTA_PANEL_W, hillshade, HILL_N, HILL_N, 0, 0);
    blit(&mut panel, DELTA_PANEL_W, &mask, HILL_N, HILL_N, 512, 0);
    blit(&mut panel, DELTA_PANEL_W, &prof, DELTA_PANEL_W, 256, 0, 512);
    panel
}

/// Compose the 1024x512 Micro-Relief Diagnostic Panel (1:1 Hillshade | HP16 Heatmap + PSD Chart).
pub fn render_micro_diag_panel(
    spec: &RegionSpec,
    grid: &SampleGrid,
    hillshade: &[u8],
    m: &RegionMetrics,
    sp: &MicroSpectrumMetrics,
) -> Vec<u8> {
    let mut panel = vec![14u8; MICRO_PANEL_W * MICRO_PANEL_H * 3];
    blit(&mut panel, MICRO_PANEL_W, hillshade, HILL_N, HILL_N, 0, 0);

    // Top-right (512x256): High-pass 16m residual heatmap (128x128 -> 2x2 centered or stretched 4x2;
    // let's render crisp 256x256 square on left half + legend & summary stats on right half of top-right!)
    let n = grid.n; // 128
    let hm_ox = 512usize;
    let hm_oy = 0usize;
    let clamp_m = 1.5f32;
    for iz in 0..n {
        for ix in 0..n {
            let v = (sp.hp16_field[iz * n + ix] / clamp_m).clamp(-1.0, 1.0);
            // Diverging blue (-1) -> neutral charcoal/white (0) -> warm red-orange (+1)
            let rgb = if v >= 0.0 {
                [
                    (235.0 + 20.0 * v) as u8,
                    (235.0 - 175.0 * v) as u8,
                    (235.0 - 195.0 * v) as u8,
                ]
            } else {
                let a = -v;
                [
                    (235.0 - 195.0 * a) as u8,
                    (235.0 - 125.0 * a) as u8,
                    (235.0 + 20.0 * a) as u8,
                ]
            };
            for sy in 0..2 {
                for sx in 0..2 {
                    let px = hm_ox + ix * 2 + sx;
                    let py = hm_oy + iz * 2 + sy;
                    let idx = (py * MICRO_PANEL_W + px) * 3;
                    panel[idx] = rgb[0];
                    panel[idx + 1] = rgb[1];
                    panel[idx + 2] = rgb[2];
                }
            }
        }
    }
    fill_rect_alpha(&mut panel, MICRO_PANEL_W, MICRO_PANEL_H, 512, 0, 256, 20, [12, 16, 22], 0.80);
    draw_text(
        &mut panel,
        MICRO_PANEL_W,
        MICRO_PANEL_H,
        518,
        6,
        "HP16 RESIDUAL (+/-1.5M)",
        [240, 246, 255],
        1,
    );

    // Top-far-right (768..1024, 0..256): Metrics card
    fill_rect_alpha(
        &mut panel,
        MICRO_PANEL_W,
        MICRO_PANEL_H,
        768,
        0,
        256,
        256,
        [20, 26, 34],
        1.0,
    );
    let lines = [
        format!("CROP: {}", spec.slug.to_uppercase()),
        format!("CENTER: ({},{})", spec.cx, spec.cz),
        format!("H: {:.1}..{:.1}M", m.h_min, m.h_max),
        format!("SLOPE MEAN: {:.3}", m.slope_mean),
        format!("SLOPE P95:  {:.3}", m.slope_p95),
        format!("LAP RMS:    {:.4}M", m.micro_laplacian_rms),
        format!("HP4 RMS:    {:.4}M", m.micro_hp4_rms),
        format!("HP16 RMS:   {:.4}M", m.micro_hp16_rms),
        format!("ROUGH IDX:  {:.3}", m.micro_roughness_index),
        format!("HF/MF RAT:  {:.3}", m.psd_hf_ratio),
        format!("PSD SLOPE:  {:.2}", m.psd_spectral_slope),
        format!("CHUNK SEAM: {:.3}", m.chunk_seam_ratio),
        format!("DH RMS:     {:.3}M", m.dh_rms),
    ];
    for (li, text) in lines.iter().enumerate() {
        let color = if li == 0 {
            [255, 230, 120]
        } else if li >= 5 && li <= 11 {
            [150, 235, 255]
        } else {
            [220, 230, 240]
        };
        draw_text(
            &mut panel,
            MICRO_PANEL_W,
            MICRO_PANEL_H,
            778,
            10 + li * 18,
            text,
            color,
            1,
        );
    }

    // Bottom-right (512..1024, 256..512): 5-band spatial PSD bar chart (log10 scale from 1e-3 to 1e+1 m)
    fill_rect_alpha(
        &mut panel,
        MICRO_PANEL_W,
        MICRO_PANEL_H,
        512,
        256,
        512,
        256,
        [18, 22, 30],
        1.0,
    );
    draw_text(
        &mut panel,
        MICRO_PANEL_W,
        MICRO_PANEL_H,
        524,
        266,
        "2D FFT RADIAL PSD - RMS AMPLITUDE BY WAVELENGTH (LOG SCALE)",
        [235, 242, 255],
        1,
    );

    let bands = [
        ("2-4M", m.psd_band_2_4m, [255, 110, 110]),
        ("4-8M", m.psd_band_4_8m, [255, 185, 85]),
        ("8-16M", m.psd_band_8_16m, [110, 235, 155]),
        ("16-32M", m.psd_band_16_32m, [85, 195, 255]),
        ("32-64M", m.psd_band_32_64m, [155, 140, 255]),
    ];
    let chart_x0 = 540usize;
    let chart_y0 = 290usize;
    let chart_y1 = 472usize;
    let chart_h = (chart_y1 - chart_y0) as f32;
    let bar_w = 64usize;
    let gap = 28usize;

    // Log scale: log10(amp) from -3.0 (0.001m) to +1.0 (10.0m)
    let log_lo = -3.0f32;
    let log_hi = 1.0f32;

    // Reference grid lines at 0.01m, 0.1m, 1.0m
    for &(val, lbl) in &[(0.01f32, ".01"), (0.1, "0.1"), (1.0, "1.0")] {
        let t = ((val.log10() - log_lo) / (log_hi - log_lo)).clamp(0.0, 1.0);
        let py = (chart_y1 as f32 - t * chart_h).round() as usize;
        for px in chart_x0..(chart_x0 + 450) {
            let idx = (py * MICRO_PANEL_W + px) * 3;
            panel[idx] = 44;
            panel[idx + 1] = 52;
            panel[idx + 2] = 66;
        }
        draw_text(&mut panel, MICRO_PANEL_W, MICRO_PANEL_H, 514, py.saturating_sub(3), lbl, [140, 155, 175], 1);
    }

    for (bi, &(label, val, color)) in bands.iter().enumerate() {
        let bx = chart_x0 + bi * (bar_w + gap);
        let lv = val.max(1e-4).log10();
        let t = ((lv - log_lo) / (log_hi - log_lo)).clamp(0.02, 1.0);
        let bh = (t * chart_h).round() as usize;
        let by = chart_y1.saturating_sub(bh);
        fill_rect_alpha(
            &mut panel,
            MICRO_PANEL_W,
            MICRO_PANEL_H,
            bx,
            by,
            bar_w,
            bh,
            color,
            0.92,
        );
        draw_text(
            &mut panel,
            MICRO_PANEL_W,
            MICRO_PANEL_H,
            bx + 4,
            by.saturating_sub(12),
            &format!("{:.3}M", val),
            [245, 248, 255],
            1,
        );
        draw_text(
            &mut panel,
            MICRO_PANEL_W,
            MICRO_PANEL_H,
            bx + 8,
            chart_y1 + 8,
            label,
            [210, 222, 238],
            1,
        );
    }

    panel
}

/// Render a 1024x512 lowland pond diagnostic panel:
/// Left 512x512: hillshade; Right 512x512: connected-component pond/lake/river mask + metrics HUD.
pub fn render_pond_diag_panel(
    spec: &RegionSpec,
    grid: &SampleGrid,
    hillshade: &[u8],
    m: &RegionMetrics,
    ponds: &PondMetrics,
) -> Vec<u8> {
    let mut panel = vec![16u8; POND_PANEL_W * POND_PANEL_H * 3];
    blit(&mut panel, POND_PANEL_W, hillshade, HILL_N, HILL_N, 0, 0);

    let n = grid.n;
    let out_n = HILL_N;
    let scale = (out_n / n).max(1);
    let mut mask_img = vec![0u8; out_n * out_n * 3];
    let sea = SEA_LEVEL as f32;

    for iz in 0..n {
        for ix in 0..n {
            let ci = grid.idx(ix, iz);
            let c = &grid.cells[ci];
            let rgb: [u8; 3] = match ponds.cell_class[ci] {
                PondCellClass::SmallPond => [255, 62, 110],
                PondCellClass::LargeLake => [45, 130, 255],
                PondCellClass::River => [42, 224, 255],
                PondCellClass::MajorOcean => [20, 48, 92],
                PondCellClass::Dry => {
                    let elev_t = ((c.h - sea) / 140.0).clamp(0.0, 1.0);
                    let r = (54.0 + elev_t * 52.0) as u8;
                    let g = (78.0 + (1.0 - elev_t) * 26.0 + elev_t * 34.0) as u8;
                    let b = (50.0 + elev_t * 48.0) as u8;
                    [r, g, b]
                }
            };
            for sy in 0..scale {
                let py = iz * scale + sy;
                for sx in 0..scale {
                    let px = ix * scale + sx;
                    let idx = (py * out_n + px) * 3;
                    mask_img[idx] = rgb[0];
                    mask_img[idx + 1] = rgb[1];
                    mask_img[idx + 2] = rgb[2];
                }
            }
        }
    }

    // Top banner + legend on the mask tile
    fill_rect_alpha(&mut mask_img, out_n, out_n, 0, 0, out_n, 38, [12, 16, 22], 0.84);
    draw_text(
        &mut mask_img,
        out_n,
        out_n,
        8,
        6,
        &format!("POND MASK: {} ({},{})", spec.slug.to_uppercase(), spec.cx, spec.cz),
        [245, 248, 255],
        2,
    );
    draw_text(
        &mut mask_img,
        out_n,
        out_n,
        8,
        24,
        "RED:POND<=400M2  BLUE:LAKE>400M2  CYAN:RIVER  NAVY:OCEAN",
        [210, 224, 240],
        1,
    );

    // Bottom metrics card
    fill_rect_alpha(
        &mut mask_img,
        out_n,
        out_n,
        0,
        out_n - 34,
        out_n,
        34,
        [12, 16, 22],
        0.86,
    );
    draw_text(
        &mut mask_img,
        out_n,
        out_n,
        8,
        out_n - 29,
        &format!(
            "SMALL PONDS:{}  AREA:{:.3}%  MEAN CIRC:{:.3}  LARGE LAKES:{}",
            m.small_pond_count, m.pond_area_pct, m.mean_circularity, m.large_lake_count
        ),
        [255, 195, 210],
        1,
    );
    draw_text(
        &mut mask_img,
        out_n,
        out_n,
        8,
        out_n - 15,
        &format!(
            "LAKE AREA:{:.3}%  RIV CELLS:{}  GRASS:{:.1}%  H:{:.0}..{:.0}M",
            m.large_lake_area_pct,
            m.river_cells,
            m.grass_frac * 100.0,
            m.h_min,
            m.h_max
        ),
        [185, 230, 255],
        1,
    );

    blit(&mut panel, POND_PANEL_W, &mask_img, HILL_N, HILL_N, HILL_N, 0);
    panel
}

/// Render a 1024x512 feature diagnostic panel (R27–R30):
/// Left 512x512: hillshade; Right 512x512: feature/water/rim diagnostic mask + metrics HUD.
pub fn render_feature_diag_panel(
    spec: &RegionSpec,
    grid: &SampleGrid,
    hillshade: &[u8],
    m: &RegionMetrics,
    feat: &FeatureMetrics,
) -> Vec<u8> {
    let mut panel = vec![16u8; FEATURE_PANEL_W * FEATURE_PANEL_H * 3];
    blit(&mut panel, FEATURE_PANEL_W, hillshade, HILL_N, HILL_N, 0, 0);

    let n = grid.n;
    let out_n = HILL_N;
    let scale = (out_n / n).max(1);
    let mut mask_img = vec![0u8; out_n * out_n * 3];
    let sea = SEA_LEVEL as f32;
    let lake_span = (feat.lake_y_max - feat.lake_y_min).max(1.0);

    for iz in 0..n {
        for ix in 0..n {
            let ci = grid.idx(ix, iz);
            let c = &grid.cells[ci];
            let sl = grid.slope_at(ix, iz);

            let mut perched = false;
            if c.is_lake || c.is_river {
                for (dx, dz) in [(1isize, 0isize), (-1, 0), (0, 1), (0, -1)] {
                    let jx = (ix as isize + dx).clamp(0, (n - 1) as isize) as usize;
                    let jz = (iz as isize + dz).clamp(0, (n - 1) as isize) as usize;
                    let nb = &grid.cells[grid.idx(jx, jz)];
                    if !nb.has_water() && c.water_y > nb.h + 1.5 {
                        perched = true;
                    }
                }
            }

            let rgb: [u8; 3] = if perched {
                [255, 45, 185] // Perched water defect
            } else if c.is_lake {
                if c.river_flux <= 1e-4 {
                    [44, 218, 168] // Zero-flux lowland wetland/bog slough
                } else if feat.distinct_lake_steps >= 2 {
                    // Color-code stepped paternoster beads by relative water elevation
                    let t = ((c.water_y - feat.lake_y_min) / lake_span).clamp(0.0, 1.0);
                    let r = (36.0 + t * 140.0) as u8;
                    let g = (210.0 - t * 95.0) as u8;
                    let b = (255.0 - t * 15.0) as u8;
                    [r, g, b]
                } else {
                    [45, 155, 255] // Alpine cirque tarn / lake
                }
            } else if c.is_river {
                [38, 224, 255] // Connecting mountain/valley stream
            } else if c.is_ocean {
                [18, 46, 92]
            } else if sl >= ARID_CLIFF_SLOPE {
                [235, 118, 52] // Steep rimrock cliff / cirque headwall
            } else if c.h >= 140.0 && sl <= 0.22 {
                [214, 184, 112] // Flat mesa caprock / sedimentary bench
            } else {
                let elev_t = ((c.h - sea) / 420.0).clamp(0.0, 1.0);
                let r = (48.0 + elev_t * 68.0) as u8;
                let g = (66.0 + (1.0 - elev_t) * 28.0 + elev_t * 42.0) as u8;
                let b = (48.0 + elev_t * 62.0) as u8;
                [r, g, b]
            };

            for sy in 0..scale {
                let py = iz * scale + sy;
                for sx in 0..scale {
                    let px = ix * scale + sx;
                    let idx = (py * out_n + px) * 3;
                    mask_img[idx] = rgb[0];
                    mask_img[idx + 1] = rgb[1];
                    mask_img[idx + 2] = rgb[2];
                }
            }
        }
    }

    // Top banner + legend
    fill_rect_alpha(&mut mask_img, out_n, out_n, 0, 0, out_n, 38, [12, 16, 22], 0.84);
    draw_text(
        &mut mask_img,
        out_n,
        out_n,
        8,
        6,
        &format!("FEATURE MASK: {} ({},{})", spec.slug.to_uppercase(), spec.cx, spec.cz),
        [245, 248, 255],
        2,
    );
    draw_text(
        &mut mask_img,
        out_n,
        out_n,
        8,
        24,
        "BLUE:TARN/STEP  TEAL:WETLAND  ORG:RIM/CLIFF  TAN:MESA  MAG:PERCH",
        [210, 224, 240],
        1,
    );

    // Bottom metrics HUD
    fill_rect_alpha(
        &mut mask_img,
        out_n,
        out_n,
        0,
        out_n - 34,
        out_n,
        34,
        [12, 16, 22],
        0.86,
    );
    draw_text(
        &mut mask_img,
        out_n,
        out_n,
        8,
        out_n - 29,
        &format!(
            "LAKE:{}  STEPS:{}  WET:{:.2}%  CLIFF:{:.1}%  FLAT:{:.1}%",
            m.lake_cells,
            feat.distinct_lake_steps,
            feat.wetland_water_pct,
            feat.arid_cliff_frac * 100.0,
            feat.flat_mesa_frac * 100.0
        ),
        [255, 225, 185],
        1,
    );
    draw_text(
        &mut mask_img,
        out_n,
        out_n,
        8,
        out_n - 15,
        &format!(
            "PERCH(RIV+LAKE):{}+{}  WALL:{:.0}M  RIV:{}  H:{:.0}..{:.0}M",
            m.perched_cells,
            feat.lake_perched_cells,
            m.max_bank_wall,
            m.river_cells,
            m.h_min,
            m.h_max
        ),
        [185, 230, 255],
        1,
    );

    blit(&mut panel, FEATURE_PANEL_W, &mask_img, HILL_N, HILL_N, HILL_N, 0);
    panel
}
