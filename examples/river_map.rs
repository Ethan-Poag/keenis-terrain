// SPDX-License-Identifier: MIT
//! Offline proof: renders a square window (default the 4096 spawn window of phase 1) of the hydro
//! layer, writes relief and diff maps, a quarter-size overview and four 512 px crops, and a
//! statistics file with the phase 1 statistics and the phase 2 gate metrics (G6-G10, computed by
//! `tests/common/continuity.rs` over the traced centre lines of `KeenisHydro::trace_channels`).
//!
//! Usage (from the crate root):
//!   `cargo run --release --features test-support --example river_map -- --world-seed 42069 [--out evidence] [--threads 4] [--tag p2] [--window x0,z0,size] [--trace-step 1]`
//!
//! Outputs are `rivers-<tag>-*.png` and `rivers-<tag>-proof.txt` in `--out`.
//!
//! The world seed is taken on the command line (the dev world's `level.dat` seed was verified
//! by hand: 42069); terrain is keyed with `seeds::terrain_seed(world_seed)` exactly like the
//! server. The value of the derived terrain seed is never printed.

// Offline proof tool over a fixed 4096 window: pixel/world index casts are bounded and intended.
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

use keenis_terrain::hydro::{ColumnDebug, NO_LEVEL, NetEdge};
use keenis_terrain::seeds::terrain_seed;
use keenis_terrain::{Column, HydroColumn, KeenisField, KeenisHydro, Params};
use std::collections::HashMap;
use std::fmt::Write as _;
use std::fs::File;
use std::io::BufWriter;
use std::ops::RangeInclusive;
use std::path::Path;
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

#[path = "../tests/common/continuity.rs"]
mod continuity;

/// Window geometry, set once from the command line (`--window x0,z0,size`).
static WIN: OnceLock<(usize, i32, i32)> = OnceLock::new();

fn w() -> usize {
    WIN.get().map_or(4096, |v| v.0)
}
fn x0() -> i32 {
    WIN.get().map_or(-3584, |v| v.1)
}
fn z0() -> i32 {
    WIN.get().map_or(-512, |v| v.2)
}

const BAND_ROWS: usize = 32;
const SEA: f32 = 63.0;

const F_LAKE: u8 = 1;
const F_SPLIT: u8 = 2;
const F_CHANGED: u8 = 16;
const F_CORRIDOR: u8 = 32;
const F_OTHER: u8 = 64;

/// One window column.
#[derive(Clone, Copy)]
struct Px {
    /// Hydro height.
    h: f32,
    /// F9 height.
    f9: f32,
    /// River water surface, NaN if none.
    w: f32,
    /// Flags; bits 2-3 hold the level (3 = none).
    fl: u8,
    /// Debug flags: bit 0 perched, 1 in channel, 2 in bank.
    fl2: u8,
    flux: f32,
    dist: f32,
    half_width: f32,
}

impl Px {
    fn water(&self) -> bool {
        !self.w.is_nan()
    }
    fn lake(&self) -> bool {
        self.fl & F_LAKE != 0
    }
    fn split(&self) -> bool {
        self.fl & F_SPLIT != 0
    }
    fn level(&self) -> u8 {
        (self.fl >> 2) & 3
    }
    fn sea(&self) -> bool {
        self.f9 < SEA
    }
    fn desc(&self) -> String {
        let lv = if self.level() == 3 {
            "none".to_string()
        } else {
            self.level().to_string()
        };
        format!(
            "level={lv} flux={:.3} distance={:.3} half_width={:.3} perched={} lake={}",
            self.flux,
            self.dist,
            self.half_width,
            self.fl2 & 1 != 0,
            self.lake()
        )
    }
}

fn bits9(c: &Column) -> [u32; 9] {
    [
        c.height,
        c.continents,
        c.erosion,
        c.ridges,
        c.mountain,
        c.coast,
        c.river_distance,
        c.river_bed,
        c.valley_position,
    ]
    .map(f32::to_bits)
}

fn bank_of(lake: bool, half_width: f32) -> f32 {
    if lake {
        1.6 * half_width
    } else {
        2.4 * half_width
    }
}

/// Channel depth for a flux with the default hydro parameters.
fn hy_depth(flux: f32) -> f64 {
    (1.6 + 0.85 * f64::from(flux).sqrt()).clamp(1.6, 6.5)
}

fn scan(seed: u64, threads: usize) -> (Vec<Px>, Vec<HydroColumn>, Vec<ColumnDebug>) {
    let mut px = vec![
        Px {
            h: 0.0,
            f9: 0.0,
            w: f32::NAN,
            fl: 0,
            fl2: 0,
            flux: 0.0,
            dist: f32::INFINITY,
            half_width: 0.0
        };
        w() * w()
    ];
    let mut cols = vec![
        HydroColumn {
            base: Column::default(),
            river_water_y: f32::NAN,
            river_is_lake: false,
            river_is_split: false,
            river_flux: 0.0,
            river_half_width: 0.0,
            river_distance: f32::INFINITY,
            river_level: NO_LEVEL,
            river_bend_lat: 0.0,
            braid_activity: 0.0,
            is_waterfall_lip: false,
        };
        w() * w()
    ];
    let mut dbgs = vec![ColumnDebug::default(); w() * w()];
    let work = Mutex::new(
        px.chunks_mut(w() * BAND_ROWS)
            .zip(cols.chunks_mut(w() * BAND_ROWS))
            .zip(dbgs.chunks_mut(w() * BAND_ROWS))
            .enumerate(),
    );
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| {
                let hy = KeenisHydro::new(seed);
                let f9 = KeenisField::new(seed);
                loop {
                    let next = work.lock().expect("work lock").next();
                    let Some((band, ((rows, crows), drows))) = next else {
                        break;
                    };
                    for (k, p) in rows.iter_mut().enumerate() {
                        let iz = band * BAND_ROWS + k / w();
                        let ix = k % w();
                        let x = f64::from(x0() + i32::try_from(ix).unwrap_or(0));
                        let z = f64::from(z0() + i32::try_from(iz).unwrap_or(0));
                        let (hc, dbg) = hy.debug_column(x, z);
                        let fc = f9.sample_column(x, z);
                        let mut fl = 0u8;
                        if hc.river_is_lake {
                            fl |= F_LAKE;
                        }
                        if hc.river_is_split {
                            fl |= F_SPLIT;
                        }
                        let lv = if hc.river_level == NO_LEVEL {
                            3
                        } else {
                            hc.river_level.min(2)
                        };
                        fl |= lv << 2;
                        if hc.base.height.to_bits() != fc.height.to_bits() {
                            fl |= F_CHANGED;
                            if hc.river_level != NO_LEVEL
                                && hc.river_distance
                                    < bank_of(hc.river_is_lake, hc.river_half_width) + 2.0
                            {
                                fl |= F_CORRIDOR;
                            }
                        }
                        if bits9(&hc.base)[1..] != bits9(&fc)[1..] {
                            fl |= F_OTHER;
                        }
                        crows[k] = hc;
                        drows[k] = dbg;
                        *p = Px {
                            h: hc.base.height,
                            f9: fc.height,
                            w: hc.river_water_y,
                            fl,
                            fl2: u8::from(dbg.perched)
                                | u8::from(dbg.in_channel) << 1
                                | u8::from(dbg.in_bank) << 2,
                            flux: hc.river_flux,
                            dist: hc.river_distance,
                            half_width: hc.river_half_width,
                        };
                    }
                }
            });
        }
    });
    (px, cols, dbgs)
}

// ---------------------------------------------------------------------------------------------
// Rendering
// ---------------------------------------------------------------------------------------------

type Rgb = [f32; 3];

fn lerp(a: Rgb, b: Rgb, t: f32) -> Rgb {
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
            return lerp(w[0].1, w[1].1, (v - w[0].0) / (w[1].0 - w[0].0));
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

fn sea_colour(f9: f32) -> Rgb {
    ramp(
        &[(0.0, [75.0, 135.0, 205.0]), (60.0, [8.0, 28.0, 100.0])],
        SEA - f9,
    )
}

fn water_colour(p: &Px) -> Rgb {
    if p.lake() {
        [0.0, 230.0, 235.0]
    } else if p.split() {
        [235.0, 0.0, 235.0]
    } else if p.level() == 2 {
        [120.0, 175.0, 245.0]
    } else {
        [40.0, 90.0, 230.0]
    }
}

fn at(px: &[Px], x: usize, z: usize) -> &Px {
    &px[z * w() + x]
}

fn put(img: &mut [u8], x: usize, z: usize, c: Rgb) {
    let o = (z * w() + x) * 3;
    for k in 0..3 {
        img[o + k] = c[k].round().clamp(0.0, 255.0) as u8;
    }
}

fn cross(img: &mut [u8], cx: usize, cz: usize) {
    for d in -12_i32..=12 {
        for t in -1_i32..=1 {
            for (dx, dz) in [(d, t), (t, d)] {
                let x = cx as i32 + dx;
                let z = cz as i32 + dz;
                if (0..w() as i32).contains(&x) && (0..w() as i32).contains(&z) {
                    put(img, x as usize, z as usize, [255.0, 0.0, 0.0]);
                }
            }
        }
    }
}

fn render_relief(px: &[Px]) -> Vec<u8> {
    let mut img = vec![0u8; w() * w() * 3];
    let e = 2.0_f32;
    // Light from the north-west, 45 degrees up; image y points south.
    let l = [-0.5_f32, -0.5, 0.707];
    let ln = (l[0] * l[0] + l[1] * l[1] + l[2] * l[2]).sqrt();
    for z in 0..w() {
        for x in 0..w() {
            let p = at(px, x, z);
            let c = if p.water() {
                water_colour(p)
            } else if p.sea() {
                sea_colour(p.f9)
            } else {
                let h = |xx: usize, zz: usize| at(px, xx.min(w() - 1), zz.min(w() - 1)).h;
                let dhdx = (h(x + 1, z) - h(x.saturating_sub(1), z)) * 0.5;
                let dhdz = (h(x, z + 1) - h(x, z.saturating_sub(1))) * 0.5;
                let (nx, nz, ny) = (-e * dhdx, -e * dhdz, 1.0_f32);
                let nn = (nx * nx + nz * nz + ny * ny).sqrt();
                let lam = (nx * l[0] + nz * l[1] + ny * l[2]) / (nn * ln);
                let f = (lam / (0.707 / ln)).clamp(0.35, 1.5);
                let b = hypso(p.h);
                [b[0] * f, b[1] * f, b[2] * f]
            };
            put(&mut img, x, z, c);
        }
    }
    cross(
        &mut img,
        usize::try_from(-x0()).unwrap_or(0),
        usize::try_from(-z0()).unwrap_or(0),
    );
    img
}

fn render_diff(px: &[Px]) -> Vec<u8> {
    let mut img = vec![0u8; w() * w() * 3];
    let grey: Rgb = [128.0, 128.0, 128.0];
    for z in 0..w() {
        for x in 0..w() {
            let p = at(px, x, z);
            let d = p.h - p.f9;
            let mut c = if d < 0.0 {
                lerp(grey, [20.0, 60.0, 230.0], -d / 12.0)
            } else {
                lerp(grey, [230.0, 40.0, 30.0], d / 6.0)
            };
            if p.water() {
                c = lerp(c, [30.0, 230.0, 120.0], 0.6);
                let edge = [(1_i32, 0_i32), (-1, 0), (0, 1), (0, -1)]
                    .iter()
                    .any(|&(dx, dz)| {
                        let (nx, nz) = (x as i32 + dx, z as i32 + dz);
                        (0..w() as i32).contains(&nx)
                            && (0..w() as i32).contains(&nz)
                            && !at(px, nx as usize, nz as usize).water()
                    });
                if edge {
                    c = [0.0, 80.0, 40.0];
                }
            }
            put(&mut img, x, z, c);
        }
    }
    cross(
        &mut img,
        usize::try_from(-x0()).unwrap_or(0),
        usize::try_from(-z0()).unwrap_or(0),
    );
    img
}

fn downsample4(img: &[u8]) -> Vec<u8> {
    let n = w() / 4;
    let mut out = vec![0u8; n * n * 3];
    for z in 0..n {
        for x in 0..n {
            for k in 0..3 {
                let mut s = 0u32;
                for dz in 0..4 {
                    for dx in 0..4 {
                        s += u32::from(img[((z * 4 + dz) * w() + x * 4 + dx) * 3 + k]);
                    }
                }
                out[(z * n + x) * 3 + k] = ((s + 8) / 16) as u8;
            }
        }
    }
    out
}

fn crop(img: &[u8], x0: usize, z0: usize, size: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(size * size * 3);
    for z in z0..z0 + size {
        out.extend_from_slice(&img[(z * w() + x0) * 3..(z * w() + x0 + size) * 3]);
    }
    out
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

// ---------------------------------------------------------------------------------------------
// Crop selection
// ---------------------------------------------------------------------------------------------

/// Pick the pixel of `mask` whose 512 crop (clamped to the window) holds the most mask pixels.
fn best_centre(mask: &[bool]) -> Option<(usize, usize, usize)> {
    let s = w() + 1;
    let mut integral = vec![0u32; s * s];
    for z in 0..w() {
        let mut row = 0u32;
        for x in 0..w() {
            row += u32::from(mask[z * w() + x]);
            integral[(z + 1) * s + x + 1] = integral[z * s + x + 1] + row;
        }
    }
    let mut best: Option<(u32, usize, usize)> = None;
    for z in 0..w() {
        for x in 0..w() {
            if !mask[z * w() + x] {
                continue;
            }
            let (cx, cz) = crop_origin(x, z);
            let n = integral[(cz + 512) * s + cx + 512] + integral[cz * s + cx]
                - integral[cz * s + cx + 512]
                - integral[(cz + 512) * s + cx];
            if best.is_none_or(|b| n > b.0) {
                best = Some((n, x, z));
            }
        }
    }
    best.map(|(n, x, z)| (x, z, n as usize))
}

fn crop_origin(x: usize, z: usize) -> (usize, usize) {
    (
        x.saturating_sub(256).min(w() - 512),
        z.saturating_sub(256).min(w() - 512),
    )
}

fn near(px: &[Px], x: usize, z: usize, r: i32, f: impl Fn(&Px) -> bool) -> bool {
    for dz in -r..=r {
        for dx in -r..=r {
            let (nx, nz) = (x as i32 + dx, z as i32 + dz);
            if (0..w() as i32).contains(&nx)
                && (0..w() as i32).contains(&nz)
                && f(at(px, nx as usize, nz as usize))
            {
                return true;
            }
        }
    }
    false
}

// ---------------------------------------------------------------------------------------------
// Statistics
// ---------------------------------------------------------------------------------------------

struct Dist {
    n: usize,
    min: f32,
    max: f32,
    mean: f64,
    mean_abs: f64,
    p: [f32; 5],
}

fn dist(mut v: Vec<f32>) -> Dist {
    v.sort_by(f32::total_cmp);
    let n = v.len();
    if n == 0 {
        return Dist {
            n: 0,
            min: 0.0,
            max: 0.0,
            mean: 0.0,
            mean_abs: 0.0,
            p: [0.0; 5],
        };
    }
    let sum: f64 = v.iter().map(|&x| f64::from(x)).sum();
    let sabs: f64 = v.iter().map(|&x| f64::from(x.abs())).sum();
    let q = |p: f64| v[((n - 1) as f64 * p).round() as usize];
    Dist {
        n,
        min: v[0],
        max: v[n - 1],
        mean: sum / n as f64,
        mean_abs: sabs / n as f64,
        p: [q(0.01), q(0.05), q(0.5), q(0.95), q(0.99)],
    }
}

fn fmt_dist(out: &mut String, label: &str, d: &Dist) {
    let _ = writeln!(
        out,
        "{label}: n={} min={:.3} max={:.3} mean={:.4} p1={:.3} p5={:.3} p50={:.3} p95={:.3} p99={:.3} mean_abs={:.4}",
        d.n, d.min, d.max, d.mean, d.p[0], d.p[1], d.p[2], d.p[3], d.p[4], d.mean_abs
    );
}

fn node_range(p: &Params, level: usize, axis: usize) -> RangeInclusive<i32> {
    let sp = p.level_spacing[level];
    let (o, lo, hi) = if axis == 0 {
        (p.origin.0, f64::from(x0()), f64::from(x0()) + w() as f64)
    } else {
        (p.origin.1, f64::from(z0()), f64::from(z0()) + w() as f64)
    };
    let a = ((lo + o) / sp).floor() as i32 - 2;
    let b = ((hi + o) / sp).floor() as i32 + 2;
    a..=b
}

struct Longest {
    len: f64,
    hops: usize,
    capped: bool,
    start: (i32, i32),
    end: (i32, i32),
    end_kind: &'static str,
}

fn longest(
    hy: &KeenisHydro,
    level: u8,
    ir: &RangeInclusive<i32>,
    jr: &RangeInclusive<i32>,
) -> Longest {
    let mut cache: HashMap<(i32, i32), Option<NetEdge>> = HashMap::new();
    let mut best = Longest {
        len: 0.0,
        hops: 0,
        capped: false,
        start: (0, 0),
        end: (0, 0),
        end_kind: "none",
    };
    for j in jr.clone() {
        for i in ir.clone() {
            let (mut cur, mut len, mut hops, mut capped) = ((i, j), 0.0_f64, 0usize, false);
            loop {
                let e = *cache.entry(cur).or_insert_with(|| {
                    hy.network_edges(level, cur.0..=cur.0, cur.1..=cur.1)
                        .into_iter()
                        .find(|e| !e.is_split)
                });
                let Some(e) = e else { break };
                len += (e.bx - e.ax).hypot(e.bz - e.az);
                cur = e.to;
                hops += 1;
                if hops >= 500 {
                    capped = true;
                    break;
                }
            }
            if len > best.len {
                best = Longest {
                    len,
                    hops,
                    capped,
                    start: (i, j),
                    end: cur,
                    end_kind: "sink",
                };
            }
        }
    }
    let (ei, ej) = best.end;
    if hy.audit_network(level, ei..=ei, ej..=ej).sea_nodes == 1 {
        best.end_kind = "sea";
    } else if !hy.lake_nodes(level, ei..=ei, ej..=ej).is_empty() {
        best.end_kind = "lake";
    }
    if best.capped {
        best.end_kind = "cap (500 hops)";
    }
    best
}

fn main() -> std::io::Result<()> {
    let t_all = Instant::now();
    let args: Vec<String> = std::env::args().collect();
    let arg = |name: &str| {
        args.iter()
            .position(|a| a == name)
            .and_then(|i| args.get(i + 1))
    };
    let world_seed: u64 = arg("--world-seed")
        .and_then(|s| s.parse().ok())
        .expect("--world-seed <int>");
    let out_dir = arg("--out").map_or("evidence", String::as_str);
    let tag = arg("--tag").map_or("p2", String::as_str);
    let trace_step: f64 = arg("--trace-step")
        .and_then(|s| s.parse().ok())
        .unwrap_or(1.0);
    if let Some(v) = arg("--window") {
        let p: Vec<i32> = v.split(',').filter_map(|s| s.trim().parse().ok()).collect();
        assert!(
            p.len() == 3 && p[2] >= 1024 && p[2] % 4 == 0,
            "--window x0,z0,size (size a multiple of 4, at least 1024)"
        );
        let _ = WIN.set((p[2] as usize, p[0], p[1]));
    }
    let threads: usize = arg("--threads").and_then(|s| s.parse().ok()).unwrap_or(4);
    std::fs::create_dir_all(out_dir)?;
    let dir = Path::new(out_dir);
    let seed = terrain_seed(world_seed);

    let mut out = String::new();
    let _ = writeln!(
        out,
        "rivers {tag} proof: world_seed={world_seed} (level.dat seed verified separately), threads={threads}"
    );
    let _ = writeln!(
        out,
        "window: x in [{}, {}), z in [{}, {}), {}x{}, 1 px/block, spawn (0,0) at pixel ({}, {})",
        x0(),
        x0() + w() as i32,
        z0(),
        z0() + w() as i32,
        w(),
        w(),
        -x0(),
        -z0()
    );

    let t = Instant::now();
    let (px, hcols, dbgs) = scan(seed, threads);
    let scan_s = t.elapsed().as_secs_f64();

    // ---- column statistics ----
    let (mut land, mut sea, mut water, mut sea_water, mut lake, mut split) =
        (0usize, 0usize, 0usize, 0usize, 0usize, 0usize);
    let mut lvl = [0usize; 3];
    let (mut changed, mut corr, mut gully, mut other_mismatch) = (0usize, 0usize, 0usize, 0usize);
    let (mut water_ge, mut nonlake_low, mut steps2, mut pairs) = (0usize, 0usize, 0usize, 0usize);
    let mut max_step = 0.0_f32;
    let mut step_at = (0usize, 0usize, 0usize, 0usize);
    let mut step_list: Vec<(f32, usize, usize, usize, usize)> = Vec::new();
    let (mut perched_ch, mut perched_bank, mut in_ch, mut in_bank_n) =
        (0usize, 0usize, 0usize, 0usize);
    let mut max_up = (0.0_f32, 0usize, 0usize);
    let (mut d_up, mut d_down) = (Vec::new(), Vec::new());
    let mut d_changed = Vec::new();
    let mut d_land = Vec::new();
    for z in 0..w() {
        for x in 0..w() {
            let p = at(&px, x, z);
            if p.sea() {
                sea += 1;
            } else {
                land += 1;
                d_land.push(p.h - p.f9);
            }
            if p.fl2 & 2 != 0 {
                in_ch += 1;
                perched_ch += usize::from(p.fl2 & 1 != 0);
            }
            if p.fl2 & 4 != 0 {
                in_bank_n += 1;
                perched_bank += usize::from(p.fl2 & 1 != 0);
            }
            if !p.sea() {
                let d = p.h - p.f9;
                if d > max_up.0 {
                    max_up = (d, x, z);
                }
                if d > 0.0 {
                    d_up.push(d);
                } else if d < 0.0 {
                    d_down.push(d);
                }
            }
            if p.fl & F_OTHER != 0 {
                other_mismatch += 1;
            }
            if p.fl & F_CHANGED != 0 {
                changed += 1;
                d_changed.push(p.h - p.f9);
                if p.fl & F_CORRIDOR != 0 {
                    corr += 1;
                } else {
                    gully += 1;
                }
            }
            if p.water() {
                water += 1;
                sea_water += usize::from(p.sea());
                lake += usize::from(p.lake());
                split += usize::from(p.split());
                if p.level() < 3 {
                    lvl[p.level() as usize] += 1;
                }
                water_ge += usize::from(p.h >= p.w);
                nonlake_low += usize::from(!p.lake() && p.w < SEA);
                for (nx, nz) in [(x + 1, z), (x, z + 1)] {
                    if nx < w() && nz < w() {
                        let q = at(&px, nx, nz);
                        if q.water() {
                            pairs += 1;
                            let d = (p.w - q.w).abs();
                            if d > max_step {
                                max_step = d;
                                step_at = (x, z, nx, nz);
                            }
                            steps2 += usize::from(d > 2.0);
                            if d > 2.0 {
                                step_list.push((d, x, z, nx, nz));
                            }
                        }
                    }
                }
            }
        }
    }
    // Pairs whose first element is not water but whose right/down neighbour is are not pairs
    // (both must be water), so the loop above counts every unordered water pair exactly once.
    let cols = w() * w();
    let _ = writeln!(out, "columns: {cols}");
    let _ = writeln!(out, "land columns (F9 height >= {SEA}): {land}");
    let _ = writeln!(out, "sea columns: {sea}");
    let _ = writeln!(out, "water columns: {water}");
    let _ = writeln!(out, "water columns on F9 sea (expect 0): {sea_water}");
    let _ = writeln!(
        out,
        "fraction of land with water: {:.5}",
        water as f64 / land as f64
    );
    let _ = writeln!(
        out,
        "water columns by level: L0={} L1={} L2={}",
        lvl[0], lvl[1], lvl[2]
    );
    let _ = writeln!(out, "lake columns: {lake}");
    let _ = writeln!(out, "split columns: {split}");
    let _ = writeln!(out, "changed columns (hydro height bits != F9): {changed}");
    let _ = writeln!(
        out,
        "  corridor (river_level set and river_distance < bank + 2; bank = 2.4*half_width, lakes 1.6*radius): {corr}"
    );
    let _ = writeln!(out, "  gully (otherwise): {gully}");
    let _ = writeln!(
        out,
        "columns whose non-height F9 fields differ (expect 0): {other_mismatch}"
    );
    fmt_dist(
        &mut out,
        "delta hydro-F9 over changed columns",
        &dist(d_changed),
    );
    fmt_dist(
        &mut out,
        "delta hydro-F9 over all land columns",
        &dist(d_land),
    );
    let _ = writeln!(
        out,
        "(percentiles: nearest rank, index round((n-1)*p) of the sorted values)"
    );
    let _ = writeln!(
        out,
        "water columns with height >= water (must be 0): {water_ge}"
    );
    let _ = writeln!(
        out,
        "non-lake water columns with water < 63 (must be 0): {nonlake_low}"
    );
    let _ = writeln!(
        out,
        "4-neighbour water pairs: {pairs}; water steps > 2 (|water diff| > 2 blocks): {steps2}; max step: {max_step:.3}"
    );

    let _ = writeln!(
        out,
        "perched columns (land, channel step ran): in-channel {perched_ch} of {in_ch}, in-bank {perched_bank} of {in_bank_n}"
    );
    {
        // Phase 2 step 1: perch firing per level, trench and ponding depth in L0/L1 channels.
        let mut per = [(0usize, 0usize, 0usize, 0usize); 3]; // in-channel, perched, in-bank, perched bank
        let mut trench: [Vec<f32>; 2] = [Vec::new(), Vec::new()];
        let mut pond: [Vec<f64>; 2] = [Vec::new(), Vec::new()];
        let mut max_trench = (0.0_f32, 0usize);
        for (k, p) in px.iter().enumerate() {
            let lv = p.level() as usize;
            if lv > 2 || p.sea() {
                continue;
            }
            let d = &dbgs[k];
            if p.fl2 & 2 != 0 {
                per[lv].0 += 1;
                per[lv].1 += usize::from(p.fl2 & 1 != 0);
                if lv < 2 && !p.lake() {
                    trench[lv].push(p.f9 - p.h);
                    if p.f9 - p.h > max_trench.0 {
                        max_trench = (p.f9 - p.h, k);
                    }
                    if p.fl2 & 1 == 0 && p.water() {
                        let depth = hy_depth(hcols[k].river_flux);
                        if d.h_pre < d.water - depth {
                            pond[lv].push(d.water - d.h_pre);
                        }
                    }
                }
            }
            if p.fl2 & 4 != 0 {
                per[lv].2 += 1;
                per[lv].3 += usize::from(p.fl2 & 1 != 0);
            }
        }
        {
            let k = max_trench.1;
            let (mx, mz) = (x0() + (k % w()) as i32, z0() + (k / w()) as i32);
            let _ = writeln!(
                out,
                "p2 max trench {:.3} at world x={mx} z={mz}: {}; h_pre={:.3} water={:.3}",
                max_trench.0,
                px[k].desc(),
                dbgs[k].h_pre,
                dbgs[k].water
            );
        }
        for (l, v) in per.iter().enumerate() {
            let _ = writeln!(
                out,
                "p2 perch L{l}: in-channel {} of {} perched, in-bank {} of {} perched",
                v.1, v.0, v.3, v.2
            );
        }
        for l in 0..2 {
            let mut t: Vec<f64> = trench[l].iter().map(|&v| f64::from(v)).collect();
            t.sort_by(f64::total_cmp);
            let mut q = pond[l].clone();
            q.sort_by(f64::total_cmp);
            let pick = |v: &[f64], pr: f64| {
                if v.is_empty() {
                    0.0
                } else {
                    v[((v.len() - 1) as f64 * pr).round() as usize]
                }
            };
            let _ = writeln!(
                out,
                "p2 L{l} trench (F9 h - hydro h, in-channel non-lake land): n={} (> 10: {}, > 30: {}) max={:.3} p99={:.3} p50={:.3}; ponding (W - h_pre where h_pre < W - depth, wet in-channel): n={} max={:.3} p99={:.3} p50={:.3}",
                t.len(),
                t.iter().filter(|&&v| v > 10.0).count(),
                t.iter().filter(|&&v| v > 30.0).count(),
                pick(&t, 1.0),
                pick(&t, 0.99),
                pick(&t, 0.5),
                q.len(),
                pick(&q, 1.0),
                pick(&q, 0.99),
                pick(&q, 0.5)
            );
        }
        let _ = writeln!(
            out,
            "p2 changed fraction of columns: {:.5}; profile unwarp fallbacks (main thread only): {}",
            changed as f64 / (w() * w()) as f64,
            KeenisHydro::profile_unwarp_fallbacks()
        );
    }
    fmt_dist(&mut out, "delta over land columns raised (>0)", &dist(d_up));
    fmt_dist(&mut out, "delta over land columns cut (<0)", &dist(d_down));
    let wx = |x: usize| x0() + x as i32;
    let wz = |z: usize| z0() + z as i32;
    {
        let p = at(&px, max_up.1, max_up.2);
        let _ = writeln!(
            out,
            "max raise {:.3} at world x={} z={}: hydro h={:.3} f9 h={:.3} water={:.3}; {}",
            max_up.0,
            wx(max_up.1),
            wz(max_up.2),
            p.h,
            p.f9,
            p.w,
            p.desc()
        );
        step_list.sort_by(|a, b| b.0.total_cmp(&a.0));
        for &(d, ax, az, bx, bz) in step_list.iter().take(40) {
            let (a, b) = (at(&px, ax, az), at(&px, bx, bz));
            let _ = writeln!(
                out,
                "step>2 {d:.3}: A ({},{}) w={:.2} [{}] B ({},{}) w={:.2} [{}]",
                wx(ax),
                wz(az),
                a.w,
                a.desc(),
                wx(bx),
                wz(bz),
                b.w,
                b.desc()
            );
        }
        let (ax, az, bx, bz) = step_at;
        let (a, b) = (at(&px, ax, az), at(&px, bx, bz));
        let _ = writeln!(
            out,
            "largest water step {max_step:.3}: A world x={} z={} water={:.3} h={:.3} [{}]; B world x={} z={} water={:.3} h={:.3} [{}]",
            wx(ax),
            wz(az),
            a.w,
            a.h,
            a.desc(),
            wx(bx),
            wz(bz),
            b.w,
            b.h,
            b.desc()
        );
    }

    // ---- phase 2: traced centre lines and gate metrics ----
    let t = Instant::now();
    let hy = KeenisHydro::new(seed);
    let (fx0, fz0) = (f64::from(x0()), f64::from(z0()));
    let edges = hy.trace_channels(fx0, fz0, fx0 + w() as f64, fz0 + w() as f64, trace_step);
    let trace_s = t.elapsed().as_secs_f64();
    let t = Instant::now();
    let f9h: Vec<f32> = px.iter().map(|p| p.f9).collect();
    let grid = continuity::Grid {
        x0: x0(),
        z0: z0(),
        size: w(),
        cols: &hcols,
        f9h: &f9h,
        dbg: &dbgs,
    };
    let metrics = continuity::compute(&hy, &grid, &edges);
    let metrics_s = t.elapsed().as_secs_f64();
    let _ = writeln!(
        out,
        "-- phase 2 gate metrics (trace step {trace_step} block(s)) --"
    );
    out.push_str(&metrics.report());
    drop((hcols, dbgs, f9h));

    // ---- images ----
    let t = Instant::now();
    let relief = render_relief(&px);
    let diff = render_diff(&px);
    write_png(
        &dir.join(format!("rivers-{tag}-{}.png", w())),
        w(),
        w(),
        &relief,
    )?;
    write_png(
        &dir.join(format!("rivers-{tag}-diff-{}.png", w())),
        w(),
        w(),
        &diff,
    )?;
    write_png(
        &dir.join(format!("rivers-{tag}-{}.png", w() / 4)),
        w() / 4,
        w() / 4,
        &downsample4(&relief),
    )?;
    write_png(
        &dir.join(format!("rivers-{tag}-diff-{}.png", w() / 4)),
        w() / 4,
        w() / 4,
        &downsample4(&diff),
    )?;
    {
        let (ox, oz) = crop_origin(step_at.0, step_at.1);
        write_png(
            &dir.join(format!("rivers-{tag}-crop-step.png")),
            512,
            512,
            &crop(&relief, ox, oz, 512),
        )?;
        let _ = writeln!(
            out,
            "step crop: centre x={} z={}, crop x [{}, {}) z [{}, {})",
            wx(step_at.0),
            wz(step_at.1),
            wx(ox),
            wx(ox) + 512,
            wz(oz),
            wz(oz) + 512
        );
    }

    type Pred = fn(&[Px], usize, usize, &Px) -> bool;
    let types: [(&str, Pred, Pred, &str); 4] = [
        (
            "junction",
            |px, x, z, p| {
                p.water()
                    && !p.lake()
                    && p.level() >= 1
                    && p.level() < 3
                    && near(px, x, z, 2, |q| q.water() && !q.lake() && q.level() == 0)
            },
            |_, _, _, p| p.water() && !p.lake() && p.level() >= 1 && p.level() < 3,
            "any L1/L2 river water",
        ),
        (
            "mouth",
            |px, x, z, p| p.water() && !p.lake() && near(px, x, z, 3, Px::sea),
            |_, _, _, p| p.water() && !p.lake(),
            "any river water",
        ),
        (
            "lake",
            |_, _, _, p| p.water() && p.lake(),
            |_, _, _, p| p.water(),
            "any water",
        ),
        (
            "split",
            |_, _, _, p| p.water() && p.split() && !p.lake(),
            |_, _, _, p| p.water() && !p.lake() && p.level() == 2,
            "any L2 river water",
        ),
    ];
    let _ = writeln!(
        out,
        "crops (512x512 1:1 of the 4096 relief; centre = chosen pixel as world x,z; crop origin clamped to window):"
    );
    for (name, pred, fallback, fb_name) in types {
        let mut mask: Vec<bool> = (0..w() * w())
            .map(|k| pred(&px, k % w(), k / w(), &px[k]))
            .collect();
        let mut note = String::new();
        if !mask.iter().any(|&m| m) {
            mask = (0..w() * w())
                .map(|k| fallback(&px, k % w(), k / w(), &px[k]))
                .collect();
            note = format!(" [NONE in window; fallback: {fb_name}]");
        }
        let (cx, cz, n) = best_centre(&mask).unwrap_or((w() / 2, w() / 2, 0));
        if n == 0 && note.is_empty() {
            note = " [NONE in window and no fallback; window centre]".into();
        } else if n == 0 {
            note.push_str(" [fallback also empty; window centre]");
        }
        let (ox, oz) = crop_origin(cx, cz);
        write_png(
            &dir.join(format!("rivers-{tag}-crop-{name}.png")),
            512,
            512,
            &crop(&relief, ox, oz, 512),
        )?;
        let _ = writeln!(
            out,
            "  {name}: centre x={} z={} (candidate pixels in crop: {n}), crop x [{}, {}) z [{}, {}){note}",
            x0() + cx as i32,
            z0() + cz as i32,
            x0() + ox as i32,
            x0() + ox as i32 + 512,
            z0() + oz as i32,
            z0() + oz as i32 + 512
        );
    }
    let img_s = t.elapsed().as_secs_f64();
    drop((relief, diff, px));

    // ---- network ----
    let t = Instant::now();
    let p = Params::default();
    let _ = writeln!(
        out,
        "network audit windows (node coords in warped, origin-offset field space; origin ({}, {}); window columns mapped to field space, then floor(/spacing) +-2 cells margin for warp):",
        p.origin.0, p.origin.1
    );
    for level in 0..3u8 {
        let ir = node_range(&p, level as usize, 0);
        let jr = node_range(&p, level as usize, 1);
        let a = hy.audit_network(level, ir.clone(), jr.clone());
        let lg = longest(&hy, level, &ir, &jr);
        let _ = writeln!(
            out,
            "L{level}: spacing {} nodes i {}..={} j {}..={}: nodes={} sea={} land={} lakes={} terminal_lakes={} promoted_sinks={} unexpected_sinks={} splits={} cycles={} uphill_edges={} key_violations={} seg_violations={} walk_cap_hits={} raised_nodes={}",
            p.level_spacing[level as usize],
            ir.start(),
            ir.end(),
            jr.start(),
            jr.end(),
            a.nodes,
            a.sea_nodes,
            a.land_nodes,
            a.lakes,
            a.terminal_lakes,
            a.promoted_sinks,
            a.unexpected_sinks,
            a.splits,
            a.cycles,
            a.uphill_edges,
            a.key_violations,
            a.seg_violations,
            a.walk_cap_hits,
            a.raised_nodes
        );
        let _ = writeln!(
            out,
            "L{level} longest river (primary edges, sum of segment lengths in field-space blocks, from any window node, path may leave window, cap 500 hops): {:.0} blocks, {} hops, from node {:?} to node {:?}, ends at {}",
            lg.len, lg.hops, lg.start, lg.end, lg.end_kind
        );
    }
    let net_s = t.elapsed().as_secs_f64();
    let _ = writeln!(
        out,
        "runtime: scan {scan_s:.1} s, trace {trace_s:.1} s, metrics {metrics_s:.1} s, images {img_s:.1} s, network {net_s:.1} s, total {:.1} s",
        t_all.elapsed().as_secs_f64()
    );
    print!("{out}");
    std::fs::write(dir.join(format!("rivers-{tag}-proof.txt")), out)?;
    Ok(())
}
