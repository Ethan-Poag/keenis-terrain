// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ethan Poag.
//! Diagnostic audit and before/after PNG renderer for surface karst sinkholes (dolines),
//! cliffside cave alcoves, and differential-erosion overhangs / rock shelters.
//!
//! Usage (from the crate root):
//!   `cargo run --release --features test-support --example karst_audit`
//! Optional flags:
//!   `--world-seed <u64>` (default 42069)
//!   `--out <dir>`        (default evidence)
//!   `--threads <usize>`  (default min(available_parallelism, 8))
//!
//! Outputs written to `--out`:
//! - `karst_topdown_before.png`  (512x512 hypsometric hillshade + water, before karst)
//! - `karst_topdown_after.png`   (512x512 hypsometric hillshade + water, after karst)
//! - `karst_topdown_diff.png`    (512x512 signed diff + 3D cavity markers + water outline)
//! - `karst_slice_sinkhole.png`  (128x96 @ 4x, 3 stacked panels: Before / After / Diff)
//! - `karst_slice_alcove.png`    (96x80 @ 4x, perpendicular to cliff face: Before / After / Diff)
//! - `karst_slice_overhang.png`  (96x80 @ 4x, perpendicular to cliff face: Before / After / Diff)
//! - `karst_metrics.txt`         (full verification metrics & performance timings)

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::too_many_lines,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::items_after_statements
)]

use std::collections::HashMap;
use std::fmt::Write as _;
use std::fs::File;
use std::hint::black_box;
use std::io::BufWriter;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use keenis_terrain::seeds::terrain_seed;
use keenis_terrain::surface_model::{
    CavitySpan, FieldColumn, column_cavities, column_density_slice, final_height_at,
    surface_y_with_mod,
};
use keenis_terrain::{
    ColumnContext, KarstField, KeenisErosion, KeenisField, SEA_LEVEL, column_context_from_erosion,
    final_height_with_karst, water_safety_from_hydro,
};

type Rgb = [f32; 3];

const SEA_F32: f32 = SEA_LEVEL as f32;
const SURVEY_SIZE: i32 = 1024;
const SURVEY_STRIDE: i32 = 4;
const BASIN_SIZE: usize = 512;
const SLICE_SCALE: usize = 4;
const PANEL_DIVIDER: usize = 4;

fn no_rough(_x: i32, _y: i32, _z: i32) -> f64 {
    0.0
}

fn lerp_rgb(a: Rgb, b: Rgb, t: f32) -> Rgb {
    let t = t.clamp(0.0, 1.0);
    [
        a[0] + (b[0] - a[0]) * t,
        a[1] + (b[1] - a[1]) * t,
        a[2] + (b[2] - a[2]) * t,
    ]
}

fn ramp(stops: &[(f32, Rgb)], v: f32) -> Rgb {
    if v <= stops[0].0 {
        return stops[0].1;
    }
    for w in stops.windows(2) {
        if v <= w[1].0 {
            return lerp_rgb(w[0].1, w[1].1, (v - w[0].0) / (w[1].0 - w[0].0));
        }
    }
    stops[stops.len() - 1].1
}

fn hypso(h: f32) -> Rgb {
    ramp(
        &[
            (63.0, [70.0, 140.0, 60.0]),
            (100.0, [105.0, 165.0, 72.0]),
            (180.0, [55.0, 110.0, 50.0]),
            (300.0, [140.0, 110.0, 70.0]),
            (500.0, [130.0, 120.0, 110.0]),
            (800.0, [170.0, 170.0, 170.0]),
            (1200.0, [250.0, 250.0, 250.0]),
        ],
        h,
    )
}

fn sea_colour(h: f32) -> Rgb {
    ramp(
        &[(0.0, [75.0, 135.0, 205.0]), (60.0, [8.0, 28.0, 100.0])],
        SEA_F32 - h,
    )
}

fn put_px(img: &mut [u8], w: usize, x: usize, y: usize, c: Rgb) {
    let o = (y * w + x) * 3;
    for k in 0..3 {
        img[o + k] = c[k].round().clamp(0.0, 255.0) as u8;
    }
}

fn write_png(path: &Path, w: usize, h: usize, rgb: &[u8]) -> std::io::Result<()> {
    let f = BufWriter::new(File::create(path)?);
    let mut enc = png::Encoder::new(
        f,
        u32::try_from(w).unwrap_or(0),
        u32::try_from(h).unwrap_or(0),
    );
    enc.set_color(png::ColorType::Rgb);
    enc.set_depth(png::BitDepth::Eight);
    let mut wr = enc.write_header().map_err(std::io::Error::other)?;
    wr.write_image_data(rgb).map_err(std::io::Error::other)?;
    wr.finish().map_err(std::io::Error::other)?;
    Ok(())
}

/// Parallel row helper using `std::thread::scope`.
fn par_rows<T: Send>(n: usize, threads: usize, f: impl Fn(usize) -> T + Sync) -> Vec<T> {
    let next = AtomicUsize::new(0);
    let slots: Vec<std::sync::Mutex<Option<T>>> =
        (0..n).map(|_| std::sync::Mutex::new(None)).collect();
    std::thread::scope(|s| {
        for _ in 0..threads.max(1) {
            s.spawn(|| loop {
                let r = next.fetch_add(1, Ordering::Relaxed);
                if r >= n {
                    break;
                }
                let v = f(r);
                *slots[r].lock().expect("row slot lock") = Some(v);
            });
        }
    });
    slots
        .into_iter()
        .map(|m| m.into_inner().expect("row slot").expect("row computed"))
        .collect()
}

struct Stats {
    n: usize,
    min: f32,
    p50: f32,
    p95: f32,
    max: f32,
}

fn compute_stats(mut vals: Vec<f32>) -> Stats {
    if vals.is_empty() {
        return Stats {
            n: 0,
            min: 0.0,
            p50: 0.0,
            p95: 0.0,
            max: 0.0,
        };
    }
    vals.sort_by(f32::total_cmp);
    let n = vals.len();
    let q = |p: f64| vals[((n - 1) as f64 * p).round() as usize];
    Stats {
        n,
        min: vals[0],
        p50: q(0.50),
        p95: q(0.95),
        max: vals[n - 1],
    }
}

/// Coarse `KeenisField` + `KarstField::province` survey over `[-8192, 8192]^2` at stride 64
/// to rapidly locate the strongest karst plateau tile (sinkholes) and steepest cliff tile
/// (alcoves + differential-erosion overhangs).
fn pick_survey_tiles(
    seed: u64,
    karst: &KarstField,
    threads: usize,
) -> ((i32, i32), (i32, i32)) {
    let field = KeenisField::new(seed);
    let origin = -8192_i32;
    let stride = 64_i32;
    let n = 256_usize; // 256 * 64 = 16384 blocks

    let rows = par_rows(n, threads, |rz| {
        let z = origin + rz as i32 * stride;
        let mut row = Vec::with_capacity(n);
        for rx in 0..n {
            let x = origin + rx as i32 * stride;
            let c = field.sample_column(f64::from(x), f64::from(z));
            let prov = karst.province(f64::from(x), f64::from(z));
            let h_px = field.sample_column(f64::from(x + 4), f64::from(z)).height;
            let h_mx = field.sample_column(f64::from(x - 4), f64::from(z)).height;
            let h_pz = field.sample_column(f64::from(x), f64::from(z + 4)).height;
            let h_mz = field.sample_column(f64::from(x), f64::from(z - 4)).height;
            let dhdx = (h_px - h_mx) * 0.125;
            let dhdz = (h_pz - h_mz) * 0.125;
            let slope = (dhdx * dhdx + dhdz * dhdz).sqrt();
            row.push((c.height, c.coast, prov, slope));
        }
        row
    });

    // Evaluate 1024x1024 tiles (16x16 coarse samples) at 512-block step (8 coarse samples).
    let tile_cells = (SURVEY_SIZE / stride) as usize; // 16
    let step_cells = tile_cells / 2; // 8

    let mut best_karst = (-1.0_f64, 0_i32, 0_i32);
    let mut best_cliff = (-1.0_f64, 0_i32, 0_i32);

    let mut gz0 = 0;
    while gz0 + tile_cells <= n {
        let mut gx0 = 0;
        while gx0 + tile_cells <= n {
            let mut karst_score = 0.0_f64;
            let mut cliff_score = 0.0_f64;
            let mut sea_or_low = 0_usize;

            for dz in 0..tile_cells {
                for dx in 0..tile_cells {
                    let (h, coast, prov, slope) = rows[gz0 + dz][gx0 + dx];
                    if h <= SEA_F32 + 6.0 {
                        sea_or_low += 1;
                        continue;
                    }
                    if coast < 0.15 && h >= 82.0 && h <= 650.0 && slope < 0.34 && prov > 0.35 {
                        karst_score += f64::from(prov) * f64::from(1.0 - slope / 0.38);
                    }
                    if coast < 0.20 && h >= 100.0 && slope >= 0.60 {
                        let s_w = f64::from((slope - 0.55).min(1.5));
                        cliff_score += s_w * (0.45 + 0.85 * f64::from(prov));
                    }
                }
            }

            // Slight bonus if the karst tile also has a bit of coastline/lowland nearby
            // so rivers/water appear in the tile, without letting ocean dominate.
            if sea_or_low > 4 && sea_or_low < 48 {
                karst_score *= 1.05;
            }

            let wx0 = origin + gx0 as i32 * stride;
            let wz0 = origin + gz0 as i32 * stride;
            if karst_score > best_karst.0 {
                best_karst = (karst_score, wx0, wz0);
            }
            if cliff_score > best_cliff.0 {
                best_cliff = (cliff_score, wx0, wz0);
            }
            gx0 += step_cells;
        }
        gz0 += step_cells;
    }

    ((best_karst.1, best_karst.2), (best_cliff.1, best_cliff.2))
}

#[derive(Clone, Copy)]
struct SurveyCell {
    x: i32,
    z: i32,
    ctx: ColumnContext,
    has_water: bool,
    is_sea: bool,
    sink_dh: f32,
    dhdx: f32,
    dhdz: f32,
}

struct TileSurvey {
    x0: i32,
    z0: i32,
    n: usize,
    cells: Vec<SurveyCell>,
}

/// Survey a `1024x1024` tile at stride 4 (`256x256` samples) with exact `ColumnContext`
/// (computed from a `258x258` height grid so `x +/- 4, z +/- 4` central differences are
/// bit-identical to `column_context_from_erosion` at 5x lower cost).
fn survey_tile(
    erosion: &KeenisErosion,
    karst: &KarstField,
    x0: i32,
    z0: i32,
    threads: usize,
) -> TileSurvey {
    let n = (SURVEY_SIZE / SURVEY_STRIDE) as usize; // 256
    let pad = n + 2; // 258
    let rbuf = karst.params().sinkhole_river_buffer;

    let raw_rows = par_rows(pad, threads, |rz| {
        let z = z0 + (rz as i32 - 1) * SURVEY_STRIDE;
        let hydro = erosion.hydro();
        let mut row = Vec::with_capacity(pad);
        for rx in 0..pad {
            let x = x0 + (rx as i32 - 1) * SURVEY_STRIDE;
            let hc = hydro.sample_column(f64::from(x), f64::from(z));
            let h = hc.base.height + erosion.delta_h_at(x, z);
            let ws = water_safety_from_hydro(&hc, rbuf);
            let is_sea = hc.base.height < SEA_F32;
            row.push((h, hc.base.mountain, hc.base.coast, ws, hc.has_water(), is_sea));
        }
        row
    });

    let cell_rows = par_rows(n, threads, |rz| {
        let pr = rz + 1;
        let z = z0 + rz as i32 * SURVEY_STRIDE;
        let mut row = Vec::with_capacity(n);
        for rx in 0..n {
            let pc = rx + 1;
            let x = x0 + rx as i32 * SURVEY_STRIDE;
            let (h, mountain, coast, ws, has_water, is_sea) = raw_rows[pr][pc];
            let dhdx = (raw_rows[pr][pc + 1].0 - raw_rows[pr][pc - 1].0) * 0.125;
            let dhdz = (raw_rows[pr + 1][pc].0 - raw_rows[pr - 1][pc].0) * 0.125;
            let slope = (dhdx * dhdx + dhdz * dhdz).sqrt();
            let ctx = ColumnContext {
                height: h,
                mountain,
                coast,
                slope,
                water_safety: ws,
            };
            let sink_dh = karst.sinkhole_delta_h(f64::from(x), f64::from(z), &ctx);
            row.push(SurveyCell {
                x,
                z,
                ctx,
                has_water,
                is_sea,
                sink_dh,
                dhdx,
                dhdz,
            });
        }
        row
    });

    let mut cells = Vec::with_capacity(n * n);
    for r in cell_rows {
        cells.extend(r);
    }
    TileSurvey { x0, z0, n, cells }
}

/// Cached quart-corner `ColumnContext` & `FieldColumn` provider for fast 3D density slices.
struct CornerCache<'a> {
    erosion: &'a KeenisErosion,
    karst: &'a KarstField,
    ctx_map: HashMap<(i32, i32), ColumnContext>,
    col_map: HashMap<(i32, i32), FieldColumn>,
}

impl<'a> CornerCache<'a> {
    fn new(erosion: &'a KeenisErosion, karst: &'a KarstField) -> Self {
        Self {
            erosion,
            karst,
            ctx_map: HashMap::new(),
            col_map: HashMap::new(),
        }
    }

    fn get_ctx(&mut self, cx: i32, cz: i32) -> ColumnContext {
        let erosion = self.erosion;
        let rbuf = self.karst.params().sinkhole_river_buffer;
        *self
            .ctx_map
            .entry((cx, cz))
            .or_insert_with(|| column_context_from_erosion(erosion, cx, cz, rbuf))
    }

    fn get_field_col(&mut self, cx: i32, cz: i32) -> FieldColumn {
        let erosion = self.erosion;
        let karst = self.karst;
        *self.col_map.entry((cx, cz)).or_insert_with(|| {
            let ctx = column_context_from_erosion(
                erosion,
                cx,
                cz,
                karst.params().sinkhole_river_buffer,
            );
            let h = ctx.height + karst.sinkhole_delta_h(f64::from(cx), f64::from(cz), &ctx);
            (f64::from(h), f64::from(ctx.mountain), f64::from(ctx.coast))
        })
    }

    fn cavities_3d(
        &mut self,
        x: i32,
        z: i32,
        y_min: i32,
        y_max: i32,
    ) -> (Option<i32>, Vec<CavitySpan>) {
        // Pre-populate the 4 quart corners so closures don't alias `self`.
        let x0 = x.div_euclid(4) * 4;
        let z0 = z.div_euclid(4) * 4;
        let corners = [(x0, z0), (x0 + 4, z0), (x0, z0 + 4), (x0 + 4, z0 + 4)];
        let fcols = corners.map(|(cx, cz)| self.get_field_col(cx, cz));
        let ctxs = corners.map(|(cx, cz)| self.get_ctx(cx, cz));
        let karst = self.karst;

        let idx_of = |cx: i32, cz: i32| -> usize {
            usize::from(cx != x0) + 2 * usize::from(cz != z0)
        };
        column_cavities(
            x,
            z,
            y_min,
            y_max,
            |cx, cz| fcols[idx_of(cx, cz)],
            no_rough,
            |cx, cy, cz| karst.density_delta_3d(cx, cy, cz, &ctxs[idx_of(cx, cz)]),
        )
    }

    fn density_slice_pair(
        &mut self,
        x: i32,
        z: i32,
        y_min: i32,
        y_max: i32,
        mode: Slice3dMode,
    ) -> (Vec<f32>, Vec<f32>) {
        let x0 = x.div_euclid(4) * 4;
        let z0 = z.div_euclid(4) * 4;
        let corners = [(x0, z0), (x0 + 4, z0), (x0, z0 + 4), (x0 + 4, z0 + 4)];
        let fcols = corners.map(|(cx, cz)| self.get_field_col(cx, cz));
        let ctxs = corners.map(|(cx, cz)| self.get_ctx(cx, cz));
        let karst = self.karst;
        let idx_of = |cx: i32, cz: i32| -> usize {
            usize::from(cx != x0) + 2 * usize::from(cz != z0)
        };

        let before = column_density_slice(
            x,
            z,
            y_min,
            y_max,
            |cx, cz| fcols[idx_of(cx, cz)],
            no_rough,
            |_, _, _| 0.0,
        );
        let after = column_density_slice(
            x,
            z,
            y_min,
            y_max,
            |cx, cz| fcols[idx_of(cx, cz)],
            no_rough,
            |cx, cy, cz| {
                let c = &ctxs[idx_of(cx, cz)];
                match mode {
                    Slice3dMode::Combined => karst.density_delta_3d(cx, cy, cz, c),
                    Slice3dMode::OverhangOnly => karst.overhang_density_delta(cx, cy, cz, c),
                }
            },
        );
        (before, after)
    }
}

#[derive(Clone, Copy)]
enum Slice3dMode {
    Combined,
    OverhangOnly,
}

/// Find the best `512x512` sub-window inside `tile` with highest total sinkhole depression area.
fn select_best_basin(tile: &TileSurvey) -> (i32, i32) {
    let n = tile.n; // 256
    let win = BASIN_SIZE / SURVEY_STRIDE as usize; // 128
    let s = n + 1;
    let mut integral = vec![0.0_f64; s * s];
    for z in 0..n {
        let mut row_sum = 0.0_f64;
        for x in 0..n {
            let d = (-tile.cells[z * n + x].sink_dh).max(0.0);
            row_sum += f64::from(d);
            integral[(z + 1) * s + x + 1] = integral[z * s + x + 1] + row_sum;
        }
    }
    let mut best = (-1.0_f64, 0_usize, 0_usize);
    for z0 in 0..=(n - win) {
        for x0 in 0..=(n - win) {
            let sum = integral[(z0 + win) * s + x0 + win] + integral[z0 * s + x0]
                - integral[z0 * s + x0 + win]
                - integral[(z0 + win) * s + x0];
            if sum > best.0 {
                best = (sum, x0, z0);
            }
        }
    }
    (
        tile.x0 + best.1 as i32 * SURVEY_STRIDE,
        tile.z0 + best.2 as i32 * SURVEY_STRIDE,
    )
}

#[derive(Clone, Copy)]
struct BasinPx {
    h_before: f32,
    h_after: f32,
    is_water: bool,
    is_lake: bool,
    is_sea: bool,
    cavity_kind: u8, // 0 = none, 1 = alcove, 2 = overhang
}

/// Render the 512x512 before, after, and diff PNGs for the selected sinkhole basin,
/// and return exact water/sinkhole stats inside the 512x512 basin.
fn render_topdown_basin(
    erosion: &KeenisErosion,
    karst: &KarstField,
    bx0: i32,
    bz0: i32,
    threads: usize,
    out_dir: &Path,
) -> std::io::Result<(usize, f32, usize, usize)> {
    let pad_lo = 4_i32;
    let pad_side = BASIN_SIZE + 8;
    let rbuf = karst.params().sinkhole_river_buffer;

    // 1. Evaluate 520x520 hydro + erosion heights in parallel.
    let raw_rows = par_rows(pad_side, threads, |rz| {
        let z = bz0 + rz as i32 - pad_lo;
        let hydro = erosion.hydro();
        let mut row = Vec::with_capacity(pad_side);
        for rx in 0..pad_side {
            let x = bx0 + rx as i32 - pad_lo;
            let hc = hydro.sample_column(f64::from(x), f64::from(z));
            let h = hc.base.height + erosion.delta_h_at(x, z);
            let ws = water_safety_from_hydro(&hc, rbuf);
            row.push((
                h,
                hc.base.mountain,
                hc.base.coast,
                ws,
                hc.has_water(),
                hc.river_is_lake,
                hc.base.height < SEA_F32,
            ));
        }
        row
    });

    // 2. Compute exact ColumnContext, sinkhole_delta_h, and 3D cavity markers in parallel.
    let px_rows = par_rows(BASIN_SIZE, threads, |rz| {
        let pr = rz + 4;
        let z = bz0 + rz as i32;
        let mut cache = CornerCache::new(erosion, karst);
        let mut row = Vec::with_capacity(BASIN_SIZE);
        for rx in 0..BASIN_SIZE {
            let pc = rx + 4;
            let x = bx0 + rx as i32;
            let (h, mountain, coast, ws, is_water, is_lake, is_sea) = raw_rows[pr][pc];
            let dhdx = (raw_rows[pr][pc + 4].0 - raw_rows[pr][pc - 4].0) * 0.125;
            let dhdz = (raw_rows[pr + 4][pc].0 - raw_rows[pr - 4][pc].0) * 0.125;
            let slope = (dhdx * dhdx + dhdz * dhdz).sqrt();
            let ctx = ColumnContext {
                height: h,
                mountain,
                coast,
                slope,
                water_safety: ws,
            };
            let sink_dh = karst.sinkhole_delta_h(f64::from(x), f64::from(z), &ctx);
            let mut cavity_kind = 0u8;
            if ws > 0.0 && slope > karst.params().alcove_min_slope {
                let y_hi = h.ceil() as i32 + 4;
                let y_lo = (y_hi - 32).max(SEA_LEVEL as i32);
                let (_top, cavs) = cache.cavities_3d(x, z, y_lo, y_hi);
                if !cavs.is_empty() {
                    let mid_y = cavs[0].ceiling_y - (cavs[0].air_height / 2).max(1);
                    let alc = karst.alcove_density_delta(x, mid_y, z, &ctx);
                    cavity_kind = if alc < -0.02 { 1 } else { 2 };
                }
            }
            row.push(BasinPx {
                h_before: h,
                h_after: h + sink_dh,
                is_water,
                is_lake,
                is_sea,
                cavity_kind,
            });
        }
        row
    });

    let mut grid = Vec::with_capacity(BASIN_SIZE * BASIN_SIZE);
    for r in px_rows {
        grid.extend(r);
    }

    let mut water_checked = 0_usize;
    let mut max_water_sink = 0.0_f32;
    let mut alcove_dots = 0_usize;
    let mut overhang_dots = 0_usize;
    for p in &grid {
        if p.is_water || p.is_sea {
            water_checked += 1;
            max_water_sink = max_water_sink.max((p.h_after - p.h_before).abs());
        }
        if p.cavity_kind == 1 {
            alcove_dots += 1;
        } else if p.cavity_kind == 2 {
            overhang_dots += 1;
        }
    }

    let render_hillshade = |use_after: bool| -> Vec<u8> {
        let mut img = vec![0u8; BASIN_SIZE * BASIN_SIZE * 3];
        let e = 2.0_f32;
        let l = [-0.5_f32, -0.5, 0.707];
        let ln = (l[0] * l[0] + l[1] * l[1] + l[2] * l[2]).sqrt();
        let h_at = |xx: usize, zz: usize| -> f32 {
            let p = &grid[zz.min(BASIN_SIZE - 1) * BASIN_SIZE + xx.min(BASIN_SIZE - 1)];
            if use_after { p.h_after } else { p.h_before }
        };
        for z in 0..BASIN_SIZE {
            for x in 0..BASIN_SIZE {
                let p = &grid[z * BASIN_SIZE + x];
                let c = if p.is_water {
                    if p.is_lake {
                        [20.0, 200.0, 225.0]
                    } else {
                        [35.0, 95.0, 225.0]
                    }
                } else if p.is_sea {
                    sea_colour(p.h_before)
                } else {
                    let dhdx = (h_at(x + 1, z) - h_at(x.saturating_sub(1), z)) * 0.5;
                    let dhdz = (h_at(x, z + 1) - h_at(x, z.saturating_sub(1))) * 0.5;
                    let (nx, nz, ny) = (-e * dhdx, -e * dhdz, 1.0_f32);
                    let nn = (nx * nx + nz * nz + ny * ny).sqrt();
                    let lam = (nx * l[0] + nz * l[1] + ny * l[2]) / (nn * ln);
                    let f = (lam / (0.707 / ln)).clamp(0.35, 1.5);
                    let h_val = if use_after { p.h_after } else { p.h_before };
                    let b = hypso(h_val);
                    [b[0] * f, b[1] * f, b[2] * f]
                };
                put_px(&mut img, BASIN_SIZE, x, z, c);
            }
        }
        img
    };

    let before_rgb = render_hillshade(false);
    let after_rgb = render_hillshade(true);

    // Diff image: neutral grey = 0, deep cyan/blue = sinkhole depression,
    // magenta/amber dots = 3D cavities, dark green outline = rivers/lakes/ocean.
    let mut diff_rgb = vec![0u8; BASIN_SIZE * BASIN_SIZE * 3];
    let grey: Rgb = [128.0, 128.0, 128.0];
    for z in 0..BASIN_SIZE {
        for x in 0..BASIN_SIZE {
            let p = &grid[z * BASIN_SIZE + x];
            let d = p.h_after - p.h_before;
            let mut c = if d < 0.0 {
                let t = (-d / 12.0).clamp(0.0, 1.0);
                if t < 0.5 {
                    lerp_rgb(grey, [20.0, 185.0, 235.0], t * 2.0)
                } else {
                    lerp_rgb([20.0, 185.0, 235.0], [10.0, 50.0, 215.0], (t - 0.5) * 2.0)
                }
            } else if d > 0.0 {
                lerp_rgb(grey, [235.0, 50.0, 35.0], d / 6.0)
            } else {
                grey
            };

            let wet = p.is_water || p.is_sea;
            if wet {
                let is_edge = [(1_i32, 0_i32), (-1, 0), (0, 1), (0, -1)]
                    .iter()
                    .any(|&(dx, dz)| {
                        let nx = x as i32 + dx;
                        let nz = z as i32 + dz;
                        if !(0..BASIN_SIZE as i32).contains(&nx)
                            || !(0..BASIN_SIZE as i32).contains(&nz)
                        {
                            return false;
                        }
                        let q = &grid[nz as usize * BASIN_SIZE + nx as usize];
                        !(q.is_water || q.is_sea)
                    });
                if is_edge {
                    c = [0.0, 105.0, 40.0];
                } else if d == 0.0 {
                    c = [116.0, 134.0, 122.0];
                }
            }
            put_px(&mut diff_rgb, BASIN_SIZE, x, z, c);
        }
    }

    // Overlay 3D cavity dots (2x2) in magenta (alcoves) and amber (overhangs).
    for z in 0..BASIN_SIZE {
        for x in 0..BASIN_SIZE {
            let kind = grid[z * BASIN_SIZE + x].cavity_kind;
            if kind == 0 {
                continue;
            }
            let dot_col: Rgb = if kind == 1 {
                [245.0, 35.0, 220.0]
            } else {
                [250.0, 175.0, 20.0]
            };
            for dz in 0..=1 {
                for dx in 0..=1 {
                    let nx = (x + dx).min(BASIN_SIZE - 1);
                    let nz = (z + dz).min(BASIN_SIZE - 1);
                    put_px(&mut diff_rgb, BASIN_SIZE, nx, nz, dot_col);
                }
            }
        }
    }

    write_png(
        &out_dir.join("karst_topdown_before.png"),
        BASIN_SIZE,
        BASIN_SIZE,
        &before_rgb,
    )?;
    write_png(
        &out_dir.join("karst_topdown_after.png"),
        BASIN_SIZE,
        BASIN_SIZE,
        &after_rgb,
    )?;
    write_png(
        &out_dir.join("karst_topdown_diff.png"),
        BASIN_SIZE,
        BASIN_SIZE,
        &diff_rgb,
    )?;

    Ok((water_checked, max_water_sink, alcove_dots, overhang_dots))
}

/// Count isolated 1-block solid floaters in a 2D vertical cross-section (`solid[col][row]`).
fn count_detached_floaters(solid: &[Vec<bool>]) -> usize {
    let w = solid.len();
    if w < 3 {
        return 0;
    }
    let h = solid[0].len();
    if h < 3 {
        return 0;
    }
    let mut floaters = 0_usize;
    for c in 1..(w - 1) {
        for r in 1..(h - 1) {
            if solid[c][r]
                && !solid[c - 1][r]
                && !solid[c + 1][r]
                && !solid[c][r - 1]
                && !solid[c][r + 1]
            {
                floaters += 1;
            }
        }
    }
    floaters
}

/// Render the 3-panel vertical cross-section for the deepest karst sinkhole (`128x96 @ 4x`).
fn render_sinkhole_slice(
    erosion: &KeenisErosion,
    karst: &KarstField,
    cx: i32,
    cz: i32,
    out_dir: &Path,
) -> std::io::Result<usize> {
    let w_blk: usize = 128;
    let h_blk: usize = 96;
    let half = (w_blk / 2) as i32;

    let mut h_before = Vec::with_capacity(w_blk);
    let mut h_after = Vec::with_capacity(w_blk);
    let mut max_h = f32::MIN;
    let mut min_h = f32::MAX;
    for s in 0..w_blk {
        let x = cx - half + s as i32;
        let hb = final_height_at(erosion, x, cz);
        let ha = final_height_with_karst(erosion, karst, x, cz);
        max_h = max_h.max(hb).max(ha);
        min_h = min_h.min(hb).min(ha);
        h_before.push(hb);
        h_after.push(ha);
    }

    let y_max = (max_h.ceil() as i32 + 18).max(min_h.floor() as i32 + h_blk as i32 - 12);
    let y_min = y_max - h_blk as i32 + 1;

    let mut after_solid = vec![vec![false; h_blk]; w_blk];
    for s in 0..w_blk {
        let top_a = h_after[s].floor() as i32;
        for row in 0..h_blk {
            let y = y_max - row as i32;
            after_solid[s][row] = y <= top_a;
        }
    }
    let floaters = count_detached_floaters(&after_solid);

    let panel_w = w_blk * SLICE_SCALE;
    let panel_h = h_blk * SLICE_SCALE;
    let total_h = 3 * panel_h + 2 * PANEL_DIVIDER;
    let mut img = vec![36u8; panel_w * total_h * 3];

    let fill_block = |img: &mut [u8], panel: usize, bx: usize, by: usize, c: Rgb| {
        let py0 = panel * (panel_h + PANEL_DIVIDER) + by * SLICE_SCALE;
        let px0 = bx * SLICE_SCALE;
        for dy in 0..SLICE_SCALE {
            for dx in 0..SLICE_SCALE {
                put_px(img, panel_w, px0 + dx, py0 + dy, c);
            }
        }
    };

    for s in 0..w_blk {
        let top_b = h_before[s].floor() as i32;
        let top_a = h_after[s].floor() as i32;
        let is_carved_col = (h_before[s] - h_after[s]) > 0.5;
        for row in 0..h_blk {
            let y = y_max - row as i32;
            let sb = y <= top_b;
            let sa = y <= top_a;

            // TOP = Before
            let col_before = if sb {
                let depth = top_b - y;
                if depth == 0 {
                    [78.0, 148.0, 62.0]
                } else if depth <= 3 {
                    [138.0, 108.0, 74.0]
                } else {
                    [102.0, 108.0, 118.0]
                }
            } else if y <= SEA_LEVEL as i32 {
                [42.0, 115.0, 215.0]
            } else {
                [238.0, 245.0, 252.0]
            };
            fill_block(&mut img, 0, s, row, col_before);

            // MIDDLE = After
            let col_after = if sa {
                let depth = top_a - y;
                if depth == 0 && is_carved_col && (h_before[s] - h_after[s]) >= 2.5 {
                    [74.0, 126.0, 66.0] // mossy doline floor
                } else if depth == 0 {
                    [78.0, 148.0, 62.0]
                } else if depth <= 3 && is_carved_col {
                    [188.0, 184.0, 172.0] // pale limestone wall
                } else if depth <= 3 {
                    [138.0, 108.0, 74.0]
                } else {
                    [102.0, 108.0, 118.0]
                }
            } else if y <= SEA_LEVEL as i32 {
                [42.0, 115.0, 215.0]
            } else {
                [238.0, 245.0, 252.0]
            };
            fill_block(&mut img, 1, s, row, col_after);

            // BOTTOM = Diff
            let col_diff = match (sb, sa) {
                (true, false) => [235.0, 78.0, 32.0],  // carved sinkhole rock
                (false, true) => [35.0, 210.0, 110.0], // added solid (unused for sinkholes)
                (true, true) => [106.0, 112.0, 124.0], // kept rock
                (false, false) => [250.0, 250.0, 252.0], // sky
            };
            fill_block(&mut img, 2, s, row, col_diff);
        }

        // Subtle red dashed Before-surface contour on MIDDLE panel
        if (s / 2).is_multiple_of(2) && top_b >= y_min && top_b <= y_max {
            let row_b = (y_max - top_b) as usize;
            let py0 = (panel_h + PANEL_DIVIDER) + row_b * SLICE_SCALE;
            let px0 = s * SLICE_SCALE;
            for dy in 0..2 {
                for dx in 0..SLICE_SCALE {
                    put_px(&mut img, panel_w, px0 + dx, py0 + dy, [220.0, 48.0, 42.0]);
                }
            }
        }
    }

    write_png(
        &out_dir.join("karst_slice_sinkhole.png"),
        panel_w,
        total_h,
        &img,
    )?;
    Ok(floaters)
}

/// Render a 3-panel 3D vertical cross-section (`96x80 @ 4x`) oriented perpendicular to the
/// cliff face (along `∇H`, rising left-to-right).
#[allow(clippy::too_many_arguments)]
fn render_3d_cliff_slice(
    erosion: &KeenisErosion,
    karst: &KarstField,
    cx: i32,
    cz: i32,
    ux: f32,
    uz: f32,
    center_y: i32,
    mode: Slice3dMode,
    filename: &Path,
) -> std::io::Result<(usize, usize, usize, usize)> {
    let w_blk: usize = 96;
    let h_blk: usize = 80;
    let half = (w_blk / 2) as f32;
    let y_max = center_y + (h_blk as i32 / 2);
    let y_min = y_max - h_blk as i32 + 1;

    let mut cache = CornerCache::new(erosion, karst);
    let mut before_solid = vec![vec![false; h_blk]; w_blk];
    let mut after_solid = vec![vec![false; h_blk]; w_blk];
    let mut before_top = vec![None::<i32>; w_blk];
    let mut after_top = vec![None::<i32>; w_blk];

    let mut carved_blocks = 0_usize;
    let mut added_blocks = 0_usize;
    let mut sub_roof_air_blocks = 0_usize;

    for s in 0..w_blk {
        let off = s as f32 - half;
        let wx = (cx as f32 + off * ux).round() as i32;
        let wz = (cz as f32 + off * uz).round() as i32;
        let (sb_vec, sa_vec) = cache.density_slice_pair(wx, wz, y_min, y_max, mode);
        for row in 0..h_blk {
            let y = y_max - row as i32;
            let idx = (y - y_min) as usize;
            let sb = sb_vec[idx] > 0.0;
            let sa = sa_vec[idx] > 0.0;
            before_solid[s][row] = sb;
            after_solid[s][row] = sa;
            if sb && before_top[s].is_none() {
                before_top[s] = Some(y);
            }
            if sa && after_top[s].is_none() {
                after_top[s] = Some(y);
            }
            if sb && !sa {
                carved_blocks += 1;
            } else if !sb && sa {
                added_blocks += 1;
            }
        }
        if let Some(ty) = after_top[s] {
            for row in 0..h_blk {
                let y = y_max - row as i32;
                if y < ty && !after_solid[s][row] {
                    sub_roof_air_blocks += 1;
                }
            }
        }
    }

    let floaters = count_detached_floaters(&after_solid);
    let panel_w = w_blk * SLICE_SCALE;
    let panel_h = h_blk * SLICE_SCALE;
    let total_h = 3 * panel_h + 2 * PANEL_DIVIDER;
    let mut img = vec![36u8; panel_w * total_h * 3];

    let fill_block = |img: &mut [u8], panel: usize, bx: usize, by: usize, c: Rgb| {
        let py0 = panel * (panel_h + PANEL_DIVIDER) + by * SLICE_SCALE;
        let px0 = bx * SLICE_SCALE;
        for dy in 0..SLICE_SCALE {
            for dx in 0..SLICE_SCALE {
                put_px(img, panel_w, px0 + dx, py0 + dy, c);
            }
        }
    };

    for s in 0..w_blk {
        let tb = before_top[s];
        let ta = after_top[s];
        for row in 0..h_blk {
            let y = y_max - row as i32;
            let sb = before_solid[s][row];
            let sa = after_solid[s][row];

            // Subtle horizontal limestone bedding bands for visual rock readability.
            let strata_shade = if (y.rem_euclid(10)) < 3 { 12.0 } else { 0.0 };

            // TOP = Before
            let col_before = if sb {
                if tb == Some(y) {
                    [78.0, 146.0, 62.0]
                } else {
                    [
                        108.0 + strata_shade,
                        112.0 + strata_shade,
                        120.0 + strata_shade,
                    ]
                }
            } else if tb.is_some_and(|t| y < t) {
                [34.0, 36.0, 58.0]
            } else {
                [238.0, 246.0, 254.0]
            };
            fill_block(&mut img, 0, s, row, col_before);

            // MIDDLE = After (sub-roof cave/overhang air in dark indigo/charcoal)
            let col_after = if sa {
                if ta == Some(y) {
                    [78.0, 146.0, 62.0]
                } else {
                    [
                        114.0 + strata_shade,
                        116.0 + strata_shade,
                        122.0 + strata_shade,
                    ]
                }
            } else if ta.is_some_and(|t| y < t) {
                [28.0, 30.0, 54.0] // dark indigo/charcoal sub-roof cave/overhang air
            } else {
                [238.0, 246.0, 254.0]
            };
            fill_block(&mut img, 1, s, row, col_after);

            // BOTTOM = Diff
            let col_diff = match (sb, sa) {
                (true, false) => [235.0, 62.0, 34.0],  // carved-to-air
                (false, true) => [28.0, 215.0, 168.0], // added overhang solid
                (true, true) => [110.0, 116.0, 126.0], // unchanged rock
                (false, false) => [250.0, 250.0, 252.0], // unchanged air
            };
            fill_block(&mut img, 2, s, row, col_diff);
        }

        // Dashed cyan contour of Before surface on MIDDLE panel
        if (s / 2).is_multiple_of(2)
            && let Some(ty) = tb
            && ty >= y_min
            && ty <= y_max
        {
            let row_b = (y_max - ty) as usize;
            let py0 = (panel_h + PANEL_DIVIDER) + row_b * SLICE_SCALE;
            let px0 = s * SLICE_SCALE;
            for dy in 0..2 {
                for dx in 0..SLICE_SCALE {
                    put_px(&mut img, panel_w, px0 + dx, py0 + dy, [0.0, 222.0, 240.0]);
                }
            }
        }
    }

    write_png(filename, panel_w, total_h, &img)?;
    Ok((carved_blocks, added_blocks, sub_roof_air_blocks, floaters))
}

#[derive(Clone, Copy)]
struct CliffSite {
    x: i32,
    z: i32,
    ux: f32,
    uz: f32,
    center_y: i32,
    score: f32,
}

/// Unit vector pointing upslope along `∇H` (so cliff rises left-to-right in cross-sections).
fn unit_grad(dhdx: f32, dhdz: f32) -> (f32, f32) {
    let mag = (dhdx * dhdx + dhdz * dhdz).sqrt();
    if mag > 1e-4 {
        (dhdx / mag, dhdz / mag)
    } else {
        (1.0, 0.0)
    }
}

fn main() -> std::io::Result<()> {
    let t_start = Instant::now();
    let args: Vec<String> = std::env::args().collect();
    let arg = |name: &str| {
        args.iter()
            .position(|a| a == name)
            .and_then(|i| args.get(i + 1))
    };
    let world_seed: u64 = arg("--world-seed")
        .and_then(|s| s.parse().ok())
        .unwrap_or(42069);
    let out_str = arg("--out").map_or("evidence", String::as_str);
    let threads: usize = arg("--threads")
        .and_then(|s| s.parse().ok())
        .unwrap_or_else(|| {
            std::thread::available_parallelism()
                .map_or(4, |n| n.get().min(8))
        });

    std::fs::create_dir_all(out_str)?;
    let out_dir = Path::new(out_str);

    let seed = terrain_seed(world_seed);
    let erosion = KeenisErosion::new(seed);
    let karst = KarstField::new(seed);
    let params = karst.params();

    // 1. Coarse pre-scan to pick a rich karst plateau tile and a rich steep-cliff tile.
    let (karst_tile_xy, cliff_tile_xy) = pick_survey_tiles(seed, &karst, threads);

    let karst_tile = survey_tile(&erosion, &karst, karst_tile_xy.0, karst_tile_xy.1, threads);
    let cliff_tile = if cliff_tile_xy == karst_tile_xy {
        survey_tile(
            &erosion,
            &karst,
            cliff_tile_xy.0 + 1024,
            cliff_tile_xy.1,
            threads,
        )
    } else {
        survey_tile(&erosion, &karst, cliff_tile_xy.0, cliff_tile_xy.1, threads)
    };

    // 2. Select best 512x512 karst sinkhole basin and render top-down before/after/diff PNGs.
    let (basin_x0, basin_z0) = select_best_basin(&karst_tile);
    let (basin_water_cols, basin_max_water_sink, basin_alcove_dots, basin_overhang_dots) =
        render_topdown_basin(&erosion, &karst, basin_x0, basin_z0, threads, out_dir)?;

    // 3. Aggregate sinkhole, water, flat-invariance, and 3D alcove/overhang stats across both tiles.
    let all_tiles = [&karst_tile, &cliff_tile];
    let mut water_columns_checked = basin_water_cols;
    let mut max_abs_water_sinkhole_delta = basin_max_water_sink;
    let mut max_abs_water_3d_delta = 0.0_f32;

    let mut dry_land_columns = 0_usize;
    let mut sinkhole_depths: Vec<f32> = Vec::new();
    let mut min_sinkhole_floor_above_sea = f32::INFINITY;
    let mut best_sinkhole = (0.0_f32, basin_x0 + 256, basin_z0 + 256);

    let mut alcove_candidates: Vec<(f32, &SurveyCell)> = Vec::new();
    let mut overhang_candidates: Vec<(f32, &SurveyCell)> = Vec::new();
    let mut steep_cells: Vec<&SurveyCell> = Vec::new();

    for tile in &all_tiles {
        for cell in &tile.cells {
            if cell.has_water || cell.is_sea {
                water_columns_checked += 1;
                max_abs_water_sinkhole_delta =
                    max_abs_water_sinkhole_delta.max(cell.sink_dh.abs());
                let y0 = cell.ctx.height.floor() as i32;
                for dy in [4, 8, 12, 16, 20] {
                    let d3 = karst.density_delta_3d(cell.x, y0 - dy, cell.z, &cell.ctx);
                    max_abs_water_3d_delta = max_abs_water_3d_delta.max(d3.abs());
                }
                continue;
            }
            dry_land_columns += 1;
            if cell.sink_dh < 0.0 {
                let depth = -cell.sink_dh;
                sinkhole_depths.push(depth);
                let floor_above_sea = (cell.ctx.height + cell.sink_dh) - SEA_F32;
                if floor_above_sea < min_sinkhole_floor_above_sea {
                    min_sinkhole_floor_above_sea = floor_above_sea;
                }
                if depth > best_sinkhole.0 {
                    best_sinkhole = (depth, cell.x, cell.z);
                }
            }
            if cell.ctx.water_safety > 0.0 && cell.ctx.slope > params.alcove_min_slope {
                steep_cells.push(cell);
                let h_i = cell.ctx.height.floor() as i32;
                let mut min_alc = 0.0_f32;
                let mut min_ov = 0.0_f32;
                let mut max_lip = 0.0_f32;
                for b in (4..=24).step_by(2) {
                    let y = h_i - b;
                    let a = karst.alcove_density_delta(cell.x, y, cell.z, &cell.ctx);
                    let o = karst.overhang_density_delta(cell.x, y, cell.z, &cell.ctx);
                    if a < min_alc {
                        min_alc = a;
                    }
                    if o < min_ov {
                        min_ov = o;
                    }
                    if o > max_lip {
                        max_lip = o;
                    }
                }
                if min_alc < -0.10 {
                    alcove_candidates.push((-min_alc, cell));
                }
                if min_alc.abs() < 1e-4 && (min_ov < -0.08 || max_lip > 0.02) {
                    overhang_candidates.push((-min_ov + max_lip * 1.5, cell));
                }
            }
        }
    }

    // Refine deepest sinkhole center to 1-block precision around the stride-4 maximum.
    let (mut sink_cx, mut sink_cz) = (best_sinkhole.1, best_sinkhole.2);
    let mut best_fine_depth = best_sinkhole.0;
    for dz in -4..=4 {
        for dx in -4..=4 {
            let x = best_sinkhole.1 + dx;
            let z = best_sinkhole.2 + dz;
            let ctx = column_context_from_erosion(&erosion, x, z, params.sinkhole_river_buffer);
            let d = -karst.sinkhole_delta_h(f64::from(x), f64::from(z), &ctx);
            if d > best_fine_depth {
                best_fine_depth = d;
                sink_cx = x;
                sink_cz = z;
            }
        }
    }

    // 4. Evaluate 3D cavities across steep cliff columns in parallel for accurate stats.
    let cavity_results = par_rows(steep_cells.len(), threads, |i| {
        let cell = steep_cells[i];
        let mut cache = CornerCache::new(&erosion, &karst);
        let y_hi = cell.ctx.height.ceil() as i32 + 4;
        let y_lo = (y_hi - 36).max(SEA_LEVEL as i32);
        let (top_opt, cavs) = cache.cavities_3d(cell.x, cell.z, y_lo, y_hi);
        let mut air_h = Vec::new();
        let mut roof_t = Vec::new();
        let mut has_alcove_cav = false;
        let mut has_overhang_cav = false;
        if let Some(top_y) = top_opt {
            for c in &cavs {
                air_h.push(c.air_height as f32);
                roof_t.push((top_y - c.ceiling_y + 1).max(0) as f32);
                let mid_y = c.ceiling_y - (c.air_height / 2).max(1);
                if karst.alcove_density_delta(cell.x, mid_y, cell.z, &cell.ctx) < -0.02 {
                    has_alcove_cav = true;
                } else {
                    has_overhang_cav = true;
                }
            }
        }
        (air_h, roof_t, has_alcove_cav, has_overhang_cav)
    });

    let mut alcove_cavity_cols = 0_usize;
    let mut overhang_cavity_cols = 0_usize;
    let mut all_air_clearances: Vec<f32> = Vec::new();
    let mut all_roof_thicknesses: Vec<f32> = Vec::new();
    for (ah, rt, has_a, has_o) in cavity_results {
        if has_a {
            alcove_cavity_cols += 1;
        }
        if has_o {
            overhang_cavity_cols += 1;
        }
        all_air_clearances.extend(ah);
        all_roof_thicknesses.extend(rt);
    }

    // 5. Auto-select the cleanest walkable cliffside cave alcove site (air_height >= 3, solid roof).
    alcove_candidates.sort_by(|a, b| b.0.total_cmp(&a.0));
    let mut best_alcove = CliffSite {
        x: cliff_tile.x0 + 512,
        z: cliff_tile.z0 + 512,
        ux: 1.0,
        uz: 0.0,
        center_y: 120,
        score: -1.0,
    };
    {
        let mut cache = CornerCache::new(&erosion, &karst);
        for &(_strength, cell) in alcove_candidates.iter().take(240) {
            let y_hi = cell.ctx.height.ceil() as i32 + 4;
            let y_lo = (y_hi - 36).max(SEA_LEVEL as i32);
            let (Some(top_y), cavs) = cache.cavities_3d(cell.x, cell.z, y_lo, y_hi) else {
                continue;
            };
            let Some(best_c) = cavs.iter().max_by_key(|c| c.air_height) else {
                continue;
            };
            let roof = top_y - best_c.ceiling_y + 1;
            if best_c.air_height < 3 || roof < 3 || best_c.floor_y.is_none() {
                continue;
            }
            let (ux, uz) = unit_grad(cell.dhdx, cell.dhdz);
            // Quick check along the cliff normal for clean portal opening & zero floaters.
            let mid_y = best_c.ceiling_y - best_c.air_height / 2;
            let mut carved = 0_usize;
            for off in -12..=12 {
                let wx = (cell.x as f32 + off as f32 * ux).round() as i32;
                let wz = (cell.z as f32 + off as f32 * uz).round() as i32;
                let (sb, sa) =
                    cache.density_slice_pair(wx, wz, mid_y - 12, mid_y + 12, Slice3dMode::Combined);
                for (&b, &a) in sb.iter().zip(sa.iter()) {
                    if b > 0.0 && a <= 0.0 {
                        carved += 1;
                    }
                }
            }
            let score =
                best_c.air_height as f32 * 25.0 + roof.min(10) as f32 * 8.0 + carved as f32 * 0.5;
            if score > best_alcove.score {
                best_alcove = CliffSite {
                    x: cell.x,
                    z: cell.z,
                    ux,
                    uz,
                    center_y: mid_y,
                    score,
                };
            }
        }
    }

    // 6. Auto-select the cleanest differential-erosion overhang / rock-shelter site.
    overhang_candidates.sort_by(|a, b| b.0.total_cmp(&a.0));
    let mut best_overhang = CliffSite {
        x: cliff_tile.x0 + 512,
        z: cliff_tile.z0 + 512,
        ux: 1.0,
        uz: 0.0,
        center_y: 120,
        score: -1.0,
    };
    {
        let mut cache = CornerCache::new(&erosion, &karst);
        for &(_strength, cell) in overhang_candidates.iter().take(240) {
            let (ux, uz) = unit_grad(cell.dhdx, cell.dhdz);
            let center_y = (cell.ctx.height - 10.0).round() as i32;
            let y_lo = (center_y - 18).max(SEA_LEVEL as i32);
            let y_hi = center_y + 18;
            let mut carved = 0_usize;
            let mut added = 0_usize;
            let mut sub_roof = 0_usize;
            for off in -8..=8 {
                let wx = (cell.x as f32 + off as f32 * ux).round() as i32;
                let wz = (cell.z as f32 + off as f32 * uz).round() as i32;
                let (sb, sa) =
                    cache.density_slice_pair(wx, wz, y_lo, y_hi, Slice3dMode::OverhangOnly);
                let top_idx = sa.iter().rposition(|&d| d > 0.0);
                for (i, (&b, &a)) in sb.iter().zip(sa.iter()).enumerate() {
                    if b > 0.0 && a <= 0.0 {
                        carved += 1;
                    } else if b <= 0.0 && a > 0.0 {
                        added += 1;
                    }
                    if a <= 0.0 && top_idx.is_some_and(|ti| i < ti) {
                        sub_roof += 1;
                    }
                }
            }
            if carved == 0 && added == 0 {
                continue;
            }
            let score = sub_roof as f32 * 12.0
                + carved as f32 * 3.0
                + added as f32 * 4.0
                + if carved > 0 && added > 0 { 40.0 } else { 0.0 };
            if score > best_overhang.score {
                best_overhang = CliffSite {
                    x: cell.x,
                    z: cell.z,
                    ux,
                    uz,
                    center_y,
                    score,
                };
            }
        }
    }

    // 7. Render the 3 vertical cross-section PNGs.
    let sink_floaters = render_sinkhole_slice(&erosion, &karst, sink_cx, sink_cz, out_dir)?;
    let (alc_carved, alc_added, alc_subroof, alc_floaters) = render_3d_cliff_slice(
        &erosion,
        &karst,
        best_alcove.x,
        best_alcove.z,
        best_alcove.ux,
        best_alcove.uz,
        best_alcove.center_y,
        Slice3dMode::Combined,
        &out_dir.join("karst_slice_alcove.png"),
    )?;
    let (ov_carved, ov_added, ov_subroof, ov_floaters) = render_3d_cliff_slice(
        &erosion,
        &karst,
        best_overhang.x,
        best_overhang.z,
        best_overhang.ux,
        best_overhang.uz,
        best_overhang.center_y,
        Slice3dMode::OverhangOnly,
        &out_dir.join("karst_slice_overhang.png"),
    )?;

    // 8. Flat/gentle terrain top-surface invariance check for 3D alcove+overhang hooks.
    //    Sample columns across both tiles where all 4 quart corners have slope <= 0.50.
    let mut flat_columns_checked = 0_usize;
    let mut top_surface_changed_count = 0_usize;
    {
        let mut cache = CornerCache::new(&erosion, &karst);
        for tile in &all_tiles {
            for cell in tile.cells.iter().step_by(3) {
                if cell.has_water || cell.is_sea || cell.ctx.slope > 0.50 {
                    continue;
                }
                let x0 = cell.x.div_euclid(4) * 4;
                let z0 = cell.z.div_euclid(4) * 4;
                let corners = [(x0, z0), (x0 + 4, z0), (x0, z0 + 4), (x0 + 4, z0 + 4)];
                let ctxs = corners.map(|(cx, cz)| cache.get_ctx(cx, cz));
                if ctxs.iter().any(|c| c.slope > 0.50) {
                    continue;
                }
                let fcols = corners.map(|(cx, cz)| cache.get_field_col(cx, cz));
                let idx_of = |cx: i32, cz: i32| -> usize {
                    usize::from(cx != x0) + 2 * usize::from(cz != z0)
                };
                let y_before = surface_y_with_mod(
                    cell.x,
                    cell.z,
                    |cx, cz| fcols[idx_of(cx, cz)],
                    no_rough,
                    |_, _, _| 0.0,
                );
                let y_after = surface_y_with_mod(
                    cell.x,
                    cell.z,
                    |cx, cz| fcols[idx_of(cx, cz)],
                    no_rough,
                    |cx, cy, cz| karst.density_delta_3d(cx, cy, cz, &ctxs[idx_of(cx, cz)]),
                );
                flat_columns_checked += 1;
                if y_before != y_after {
                    top_surface_changed_count += 1;
                }
            }
        }
    }

    // 9. Chunk-seam continuity check across 16-block chunk borders (both sinkholes & 3D density).
    let mut seam_sink_pairs = 0_usize;
    let mut max_seam_sink_step = 0.0_f32;
    let mut max_interior_sink_step = 0.0_f32;
    let mut seam_3d_pairs = 0_usize;
    let mut max_seam_3d_step = 0.0_f32;
    let mut max_interior_3d_step = 0.0_f32;

    let seam_x_start = (basin_x0.div_euclid(16) + 1) * 16;
    let seam_z_start = (basin_z0.div_euclid(16) + 1) * 16;
    for chunk_idx in 0..16 {
        let bx = seam_x_start + chunk_idx * 16 - 1;
        for dz in (0..256).step_by(4) {
            let z = seam_z_start + dz;
            let ca = column_context_from_erosion(&erosion, bx, z, params.sinkhole_river_buffer);
            let cb =
                column_context_from_erosion(&erosion, bx + 1, z, params.sinkhole_river_buffer);
            let cc =
                column_context_from_erosion(&erosion, bx + 2, z, params.sinkhole_river_buffer);
            let sa = karst.sinkhole_delta_h(f64::from(bx), f64::from(z), &ca);
            let sb = karst.sinkhole_delta_h(f64::from(bx + 1), f64::from(z), &cb);
            let sc = karst.sinkhole_delta_h(f64::from(bx + 2), f64::from(z), &cc);
            seam_sink_pairs += 1;
            max_seam_sink_step = max_seam_sink_step.max((sb - sa).abs());
            max_interior_sink_step = max_interior_sink_step.max((sc - sb).abs());
        }
    }

    let cliff_seam_x0 = (cliff_tile.x0.div_euclid(16) + 4) * 16;
    let cliff_seam_z0 = (cliff_tile.z0.div_euclid(16) + 4) * 16;
    for chunk_idx in 0..16 {
        let bx = cliff_seam_x0 + chunk_idx * 16 - 1;
        for dz in (0..256).step_by(4) {
            let z = cliff_seam_z0 + dz;
            let ca = column_context_from_erosion(&erosion, bx, z, params.sinkhole_river_buffer);
            let cb =
                column_context_from_erosion(&erosion, bx + 1, z, params.sinkhole_river_buffer);
            let cc =
                column_context_from_erosion(&erosion, bx + 2, z, params.sinkhole_river_buffer);
            let y = ca.height.floor() as i32 - 10;
            let da = karst.density_delta_3d(bx, y, z, &ca);
            let db = karst.density_delta_3d(bx + 1, y, z, &cb);
            let dc = karst.density_delta_3d(bx + 2, y, z, &cc);
            seam_3d_pairs += 1;
            max_seam_3d_step = max_seam_3d_step.max((db - da).abs());
            max_interior_3d_step = max_interior_3d_step.max((dc - db).abs());
        }
    }

    // 10. Performance timing (ns/column for sinkhole_delta_h and density_delta_3d).
    let bench_samples: Vec<(i32, i32, ColumnContext)> = karst_tile
        .cells
        .iter()
        .chain(cliff_tile.cells.iter())
        .take(50_000)
        .map(|c| (c.x, c.z, c.ctx))
        .collect();
    let bench_iters = 4_usize;

    let t_sink = Instant::now();
    let mut sink_acc = 0.0_f32;
    for _ in 0..bench_iters {
        for &(x, z, ref ctx) in &bench_samples {
            sink_acc += karst.sinkhole_delta_h(f64::from(x), f64::from(z), ctx);
        }
    }
    black_box(sink_acc);
    let sink_ns_per_col =
        t_sink.elapsed().as_nanos() as f64 / (bench_samples.len() * bench_iters) as f64;

    // 3D density_delta_3d timing: evaluate 4 Y-levels (8-block quart spacing) per column.
    let y_levels_per_col = 4_usize;
    let t_d3 = Instant::now();
    let mut d3_acc = 0.0_f32;
    for _ in 0..bench_iters {
        for &(x, z, ref ctx) in &bench_samples {
            let y0 = ctx.height.floor() as i32;
            for k in 1..=y_levels_per_col {
                d3_acc += karst.density_delta_3d(x, y0 - (k as i32) * 8, z, ctx);
            }
        }
    }
    black_box(d3_acc);
    let d3_total_ns = t_d3.elapsed().as_nanos() as f64;
    let d3_ns_per_col = d3_total_ns / (bench_samples.len() * bench_iters) as f64;
    let d3_ns_per_eval = d3_ns_per_col / y_levels_per_col as f64;

    // 11. Format and write `karst_metrics.txt` + print summary to stdout.
    let sink_stats = compute_stats(sinkhole_depths);
    let air_stats = compute_stats(all_air_clearances);
    let roof_stats = compute_stats(all_roof_thicknesses);
    let sink_frac = if dry_land_columns > 0 {
        sink_stats.n as f64 / dry_land_columns as f64
    } else {
        0.0
    };
    let total_s = t_start.elapsed().as_secs_f64();

    let mut report = String::new();
    let _ = writeln!(report, "=== Keenis Karst, Alcove & Overhang Audit ===");
    let _ = writeln!(report, "world_seed: {world_seed}, threads: {threads}");
    let _ = writeln!(
        report,
        "karst_survey_tile: ({}, {}) {}x{} @ stride {}",
        karst_tile.x0, karst_tile.z0, SURVEY_SIZE, SURVEY_SIZE, SURVEY_STRIDE
    );
    let _ = writeln!(
        report,
        "cliff_survey_tile: ({}, {}) {}x{} @ stride {}",
        cliff_tile.x0, cliff_tile.z0, SURVEY_SIZE, SURVEY_SIZE, SURVEY_STRIDE
    );
    let _ = writeln!(
        report,
        "topdown_basin_512: origin=({}, {}) size=512x512 (3D dots: alcove={}, overhang={})",
        basin_x0, basin_z0, basin_alcove_dots, basin_overhang_dots
    );
    let _ = writeln!(
        report,
        "sinkhole_slice: center=({}, {}) depth={:.2}b",
        sink_cx, sink_cz, best_fine_depth
    );
    let _ = writeln!(
        report,
        "alcove_slice: center=({}, {}, y={}) grad=({:.3}, {:.3}) carved={} added={} subroof_air={}",
        best_alcove.x,
        best_alcove.z,
        best_alcove.center_y,
        best_alcove.ux,
        best_alcove.uz,
        alc_carved,
        alc_added,
        alc_subroof
    );
    let _ = writeln!(
        report,
        "overhang_slice: center=({}, {}, y={}) grad=({:.3}, {:.3}) carved={} added={} subroof_air={}",
        best_overhang.x,
        best_overhang.z,
        best_overhang.center_y,
        best_overhang.ux,
        best_overhang.uz,
        ov_carved,
        ov_added,
        ov_subroof
    );
    let _ = writeln!(report);

    let _ = writeln!(report, "--- Water / Ocean / River / Lake Exact Zero Check ---");
    let _ = writeln!(report, "water_columns_checked: {water_columns_checked}");
    let _ = writeln!(
        report,
        "max_abs_water_sinkhole_delta: {:.6}",
        max_abs_water_sinkhole_delta
    );
    let _ = writeln!(
        report,
        "max_abs_water_3d_delta: {:.6}",
        max_abs_water_3d_delta
    );
    let _ = writeln!(report);

    let _ = writeln!(report, "--- Chunk-Seam Continuity Check (16-block borders) ---");
    let _ = writeln!(
        report,
        "sinkhole_seam_pairs: {seam_sink_pairs}, max_seam_step: {:.5}, max_interior_step: {:.5}",
        max_seam_sink_step, max_interior_sink_step
    );
    let _ = writeln!(
        report,
        "density_3d_seam_pairs: {seam_3d_pairs}, max_seam_step: {:.5}, max_interior_step: {:.5}",
        max_seam_3d_step, max_interior_3d_step
    );
    let _ = writeln!(report);

    let _ = writeln!(
        report,
        "--- Flat/Gentle Terrain Top-Surface Invariance (3D Alcove + Overhang) ---"
    );
    let _ = writeln!(report, "flat_columns_checked: {flat_columns_checked}");
    let _ = writeln!(
        report,
        "top_surface_changed_count: {top_surface_changed_count}"
    );
    let _ = writeln!(report);

    let _ = writeln!(report, "--- Surface Karst Sinkhole Stats ---");
    let _ = writeln!(
        report,
        "affected_columns: {} / {} dry_land ({:.3}%)",
        sink_stats.n,
        dry_land_columns,
        sink_frac * 100.0
    );
    let _ = writeln!(
        report,
        "depth_blocks: min={:.2} p50={:.2} p95={:.2} max={:.2}",
        sink_stats.min, sink_stats.p50, sink_stats.p95, sink_stats.max
    );
    let _ = writeln!(
        report,
        "min_floor_elevation_above_sea_level: {:.2}",
        if min_sinkhole_floor_above_sea.is_finite() {
            min_sinkhole_floor_above_sea
        } else {
            0.0
        }
    );
    let _ = writeln!(report);

    let _ = writeln!(report, "--- 3D Alcove & Overhang Cavity Stats ---");
    let _ = writeln!(
        report,
        "steep_columns_scanned: {}, alcove_cavity_columns: {}, overhang_cavity_columns: {}",
        steep_cells.len(),
        alcove_cavity_cols,
        overhang_cavity_cols
    );
    let _ = writeln!(
        report,
        "air_clearance_blocks: n={} min={:.1} p50={:.1} p95={:.1} max={:.1}",
        air_stats.n, air_stats.min, air_stats.p50, air_stats.p95, air_stats.max
    );
    let _ = writeln!(
        report,
        "roof_thickness_blocks: n={} min={:.1} p50={:.1} p95={:.1} max={:.1}",
        roof_stats.n, roof_stats.min, roof_stats.p50, roof_stats.p95, roof_stats.max
    );
    let _ = writeln!(
        report,
        "detached_1block_floaters: sinkhole_slice={}, alcove_slice={}, overhang_slice={}",
        sink_floaters, alc_floaters, ov_floaters
    );
    let _ = writeln!(report);

    let _ = writeln!(report, "--- Performance Timing ---");
    let _ = writeln!(
        report,
        "sinkhole_delta_h: {:.1} ns/column ({} samples x {} iters)",
        sink_ns_per_col,
        bench_samples.len(),
        bench_iters
    );
    let _ = writeln!(
        report,
        "density_delta_3d: {:.1} ns/column ({:.1} ns/eval @ {} Y-levels/column)",
        d3_ns_per_col, d3_ns_per_eval, y_levels_per_col
    );
    let _ = writeln!(report, "total_audit_wall_time: {:.2} s", total_s);

    std::fs::write(out_dir.join("karst_metrics.txt"), &report)?;
    print!("{report}");
    Ok(())
}
