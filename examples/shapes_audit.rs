// SPDX-License-Identifier: MIT
//! Offline audit for the river carve-depth model and the mountain forms (`docs/HYDRO.md` section
//! 14, `docs/MOUNTAINS.md`). Pure crate maths, no server. Modes:
//!
//! * `survey x0,z0,size,stride`: mountain fraction and highest point of every 4096 tile.
//! * `mask x0,z0,size,stride out.bin`: F9 mountain mask `m`, height and form selector shares on a
//!   grid, written to `out.bin`, and the statistics of the grid printed.
//! * `cmp before.bin after.bin`: bit-identity of `m` and the statistics side by side.
//! * `carve x0,z0,size out.tsv`: full-resolution hydro window; for every wet river centre column
//!   (stride 2) the uncarved ground, the hydro ground, the water, the bank wall height, the local
//!   slope, the height above sea and the flux, as a TSV for binning (`tools/carve_tables.py`).
//!
//! Usage: `cargo run --release --features test-support --example shapes_audit -- <mode> ...`
//! (`--threads N`, default 4, before the mode). World seed 42069, keyed like the server; the
//! derived terrain seed is never printed.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::too_many_lines,
    clippy::many_single_char_names,
    clippy::similar_names
)]

use keenis_terrain::seeds::terrain_seed;
use keenis_terrain::{KeenisField, KeenisHydro};
use std::fmt::Write as _;
use std::io::Write as _;
use std::sync::Arc;

const SEA: f64 = 63.0;
const MAGIC: u32 = 0x5348_5031; // "SHP1"

fn parse4(s: &str) -> Vec<i64> {
    s.split(',')
        .map(|v| v.trim().parse().expect("number"))
        .collect()
}

fn par_rows<T: Send>(n: usize, threads: usize, f: impl Fn(usize) -> T + Sync) -> Vec<T> {
    let next = std::sync::atomic::AtomicUsize::new(0);
    let out: Vec<std::sync::Mutex<Option<T>>> =
        (0..n).map(|_| std::sync::Mutex::new(None)).collect();
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| {
                loop {
                    let r = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if r >= n {
                        break;
                    }
                    let v = f(r);
                    *out[r].lock().unwrap() = Some(v);
                }
            });
        }
    });
    out.into_iter()
        .map(|m| m.into_inner().unwrap().unwrap())
        .collect()
}

struct Grid {
    x0: i64,
    z0: i64,
    n: usize,
    stride: i64,
    m: Vec<f32>,
    h: Vec<f32>,
    /// Form selector weights per sample (`FORMS` each), empty for a baseline dump.
    sel: Vec<f32>,
}

/// Mountain forms the selector blends (after the change), for the share table.
const FORM_NAMES: [&str; 6] = ["rounded", "arete", "horn", "mesa", "terraced", "badlands"];

fn mask_grid(
    field: &KeenisField,
    x0: i64,
    z0: i64,
    size: i64,
    stride: i64,
    threads: usize,
) -> Grid {
    let n = (size / stride) as usize;
    let rows = par_rows(n, threads, |r| {
        let z = z0 + r as i64 * stride;
        let mut m = Vec::with_capacity(n);
        let mut h = Vec::with_capacity(n);
        let mut sel = Vec::new();
        for c in 0..n {
            let x = x0 + c as i64 * stride;
            let col = field.sample_column(x as f64, z as f64);
            m.push(col.mountain);
            h.push(col.height);
            if let Some(w) = form_weights(field, x as f64, z as f64) {
                sel.extend(w.iter().map(|&v| v as f32));
            }
        }
        (m, h, sel)
    });
    let mut g = Grid {
        x0,
        z0,
        n,
        stride,
        m: Vec::new(),
        h: Vec::new(),
        sel: Vec::new(),
    };
    for (m, h, s) in rows {
        g.m.extend(m);
        g.h.extend(h);
        g.sel.extend(s);
    }
    g
}

/// The form selector at a world column, if this build has one.
fn form_weights(field: &KeenisField, x: f64, z: f64) -> Option<[f64; 6]> {
    field.audit_form_weights(x, z)
}

fn write_grid(g: &Grid, path: &str) {
    let mut b: Vec<u8> = Vec::new();
    for v in [
        MAGIC,
        g.n as u32,
        g.stride as u32,
        u32::from(!g.sel.is_empty()),
    ] {
        b.extend_from_slice(&v.to_le_bytes());
    }
    b.extend_from_slice(&g.x0.to_le_bytes());
    b.extend_from_slice(&g.z0.to_le_bytes());
    for v in g.m.iter().chain(&g.h).chain(&g.sel) {
        b.extend_from_slice(&v.to_bits().to_le_bytes());
    }
    std::fs::write(path, b).expect("write grid");
}

fn read_grid(path: &str) -> Grid {
    let b = std::fs::read(path).expect("read grid");
    let u = |i: usize| u32::from_le_bytes(b[i * 4..i * 4 + 4].try_into().unwrap());
    assert_eq!(u(0), MAGIC);
    let (n, stride, has_sel) = (u(1) as usize, i64::from(u(2)), u(3) == 1);
    let x0 = i64::from_le_bytes(b[16..24].try_into().unwrap());
    let z0 = i64::from_le_bytes(b[24..32].try_into().unwrap());
    let f = |k: usize| {
        f32::from_bits(u32::from_le_bytes(
            b[32 + k * 4..36 + k * 4].try_into().unwrap(),
        ))
    };
    let nn = n * n;
    let m = (0..nn).map(f).collect();
    let h = (nn..2 * nn).map(f).collect();
    let sel = if has_sel {
        (2 * nn..(2 + 6) * nn).map(f).collect()
    } else {
        Vec::new()
    };
    Grid {
        x0,
        z0,
        n,
        stride,
        m,
        h,
        sel,
    }
}

/// 8-connected components of `mask` on an `n` x `n` grid, with their sizes.
fn components(mask: &[bool], n: usize) -> Vec<usize> {
    let mut lab = vec![0u32; n * n];
    let mut sizes = Vec::new();
    let mut stack = Vec::new();
    for s in 0..n * n {
        if !mask[s] || lab[s] != 0 {
            continue;
        }
        let id = sizes.len() as u32 + 1;
        lab[s] = id;
        stack.push(s);
        let mut size = 0;
        while let Some(p) = stack.pop() {
            size += 1;
            let (r, c) = ((p / n) as i64, (p % n) as i64);
            for dr in -1..=1 {
                for dc in -1..=1 {
                    let (rr, cc) = (r + dr, c + dc);
                    if rr < 0 || cc < 0 || rr >= n as i64 || cc >= n as i64 {
                        continue;
                    }
                    let q = (rr as usize) * n + cc as usize;
                    if mask[q] && lab[q] == 0 {
                        lab[q] = id;
                        stack.push(q);
                    }
                }
            }
        }
        sizes.push(size);
    }
    sizes
}

fn pct(v: &mut [f32], p: f64) -> f32 {
    if v.is_empty() {
        return f32::NAN;
    }
    v.sort_by(f32::total_cmp);
    v[((v.len() - 1) as f64 * p).round() as usize]
}

/// Statistics of a mask grid as `(name, value)` rows.
fn stats(g: &Grid) -> Vec<(String, String)> {
    let n = g.n;
    let cell = (g.stride * g.stride) as f64 / 1e6; // km^2 per sample
    let mut out = Vec::new();
    let mut row = |k: &str, v: String| out.push((k.to_string(), v));
    let inm: Vec<bool> = g.m.iter().map(|&m| m > 0.5).collect();
    row(
        "samples",
        format!("{} ({} x {}, stride {})", n * n, n, n, g.stride),
    );
    row(
        "area m>0.5 km2",
        format!("{:.2}", inm.iter().filter(|&&b| b).count() as f64 * cell),
    );
    row(
        "area m>0 km2",
        format!(
            "{:.2}",
            g.m.iter().filter(|&&m| m > 0.0).count() as f64 * cell
        ),
    );
    // Components bigger than ~0.1 km^2 (single-sample specks are noise of the grid).
    let min_size = ((0.1 / cell).ceil() as usize).max(1);
    let cm = components(&inm, n);
    row(
        "mountain components (m>0.5)",
        format!(
            "{} ({} >= 0.1 km2)",
            cm.len(),
            cm.iter().filter(|&&s| s >= min_size).count()
        ),
    );
    for thr in [200.0f32, 600.0, 1180.0] {
        let hp: Vec<bool> = g.h.iter().map(|&h| h > thr).collect();
        let c = components(&hp, n);
        row(
            &format!("components h>{thr}"),
            format!(
                "{} ({} >= 0.1 km2)",
                c.len(),
                c.iter().filter(|&&s| s >= min_size).count()
            ),
        );
    }
    for thr in [120.0f32, 150.0, 200.0, 400.0, 800.0, 1180.0, 1500.0] {
        let a = g.h.iter().filter(|&&h| h > thr).count() as f64 * cell;
        row(&format!("area h>{thr} km2"), format!("{a:.2}"));
    }
    let mut hm: Vec<f32> =
        g.h.iter()
            .zip(&inm)
            .filter(|(_, b)| **b)
            .map(|(h, _)| *h)
            .collect();
    let mean = hm.iter().map(|&h| f64::from(h)).sum::<f64>() / hm.len().max(1) as f64;
    row("mask height mean", format!("{mean:.1}"));
    for p in [0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 1.0] {
        row(
            &format!("mask height p{}", (p * 100.0) as u32),
            format!("{:.1}", pct(&mut hm, p)),
        );
    }
    // Slope (central differences over the grid) and curvature classes inside the mask.
    let s = g.stride as f32;
    let mut sl = [0usize; 6];
    let mut curv = [0usize; 3];
    let mut tot = 0usize;
    for r in 1..n - 1 {
        for c in 1..n - 1 {
            let i = r * n + c;
            if !inm[i] {
                continue;
            }
            let gx = (g.h[i + 1] - g.h[i - 1]) / (2.0 * s);
            let gz = (g.h[i + n] - g.h[i - n]) / (2.0 * s);
            let slope = gx.hypot(gz);
            let k = [0.1, 0.25, 0.5, 0.8, 1.2]
                .iter()
                .position(|&t| slope < t)
                .unwrap_or(5);
            sl[k] += 1;
            let lap = (g.h[i + 1] + g.h[i - 1] + g.h[i + n] + g.h[i - n] - 4.0 * g.h[i]) / (s * s);
            let kc = if lap < -0.002 {
                0
            } else if lap > 0.002 {
                2
            } else {
                1
            };
            curv[kc] += 1;
            tot += 1;
        }
    }
    let f = |v: usize| format!("{:.1}%", 100.0 * v as f64 / tot.max(1) as f64);
    row(
        "slope <0.1 / .25 / .5 / .8 / 1.2 / >1.2 (mask)",
        sl.iter().map(|&v| f(v)).collect::<Vec<_>>().join(" "),
    );
    row(
        "curvature convex / flat / concave (mask)",
        curv.iter().map(|&v| f(v)).collect::<Vec<_>>().join(" "),
    );
    // Ruggedness: mean |laplacian| in the mask (higher = more dissected).
    if !g.sel.is_empty() {
        let mut share = [0.0f64; 6];
        let mut dom = [0usize; 6];
        let mut cnt = 0usize;
        for i in 0..n * n {
            if !inm[i] {
                continue;
            }
            let w = &g.sel[i * 6..i * 6 + 6];
            for k in 0..6 {
                share[k] += f64::from(w[k]);
            }
            let best = (0..6).max_by(|&a, &b| w[a].total_cmp(&w[b])).unwrap();
            dom[best] += 1;
            cnt += 1;
        }
        let c = cnt.max(1) as f64;
        row(
            "form weight share (mask)",
            (0..6)
                .map(|k| format!("{} {:.1}%", FORM_NAMES[k], 100.0 * share[k] / c))
                .collect::<Vec<_>>()
                .join(", "),
        );
        row(
            "dominant form share (mask)",
            (0..6)
                .map(|k| format!("{} {:.1}%", FORM_NAMES[k], 100.0 * dom[k] as f64 / c))
                .collect::<Vec<_>>()
                .join(", "),
        );
    }
    out
}

fn cmd_survey(field: &KeenisField, a: &[i64], threads: usize) {
    let (x0, z0, size, stride) = (a[0], a[1], a[2], a[3]);
    let g = mask_grid(field, x0, z0, size, stride, threads);
    let tile = (4096 / stride) as usize;
    let t = g.n / tile;
    println!("tile_x0\ttile_z0\tfrac_m>0.5\tmax_h\tfrac_h>600");
    for tr in 0..t {
        for tc in 0..t {
            let (mut c, mut mx, mut hi) = (0usize, f32::MIN, 0usize);
            for r in tr * tile..(tr + 1) * tile {
                for cc in tc * tile..(tc + 1) * tile {
                    let i = r * g.n + cc;
                    c += usize::from(g.m[i] > 0.5);
                    hi += usize::from(g.h[i] > 600.0);
                    mx = mx.max(g.h[i]);
                }
            }
            let nn = (tile * tile) as f64;
            println!(
                "{}\t{}\t{:.3}\t{:.0}\t{:.3}",
                x0 + (tc * tile) as i64 * stride,
                z0 + (tr * tile) as i64 * stride,
                c as f64 / nn,
                mx,
                hi as f64 / nn
            );
        }
    }
}

fn print_stats(rows: &[(String, String)]) {
    for (k, v) in rows {
        println!("{k:50} {v}");
    }
}

fn cmd_cmp(a: &str, b: &str) {
    let (ga, gb) = (read_grid(a), read_grid(b));
    assert_eq!(
        (ga.n, ga.stride, ga.x0, ga.z0),
        (gb.n, gb.stride, gb.x0, gb.z0),
        "grids differ"
    );
    let diff =
        ga.m.iter()
            .zip(&gb.m)
            .filter(|(x, y)| x.to_bits() != y.to_bits())
            .count();
    let mx =
        ga.m.iter()
            .zip(&gb.m)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
    println!(
        "window x0 {} z0 {} size {} stride {}",
        ga.x0,
        ga.z0,
        ga.n as i64 * ga.stride,
        ga.stride
    );
    println!(
        "m bit-identical: {} of {} samples differ (max |dm| {mx})",
        diff,
        ga.m.len()
    );
    let (sa, sb) = (stats(&ga), stats(&gb));
    println!("| metric | before | after |\n|---|---|---|");
    for ((k, va), (_, vb)) in sa.iter().zip(&sb) {
        println!("| {k} | {va} | {vb} |");
    }
    for (k, v) in sb.iter().skip(sa.len()) {
        println!("| {k} | - | {v} |");
    }
}

/// Full-resolution hydro window; one TSV row per wet river centre column on a stride-2 lattice.
fn cmd_carve(hydro: &KeenisHydro, a: &[i64], out: &str, threads: usize) {
    let (x0, z0, size) = (a[0], a[1], a[2] as usize);
    // Pad for the bank ring (12) and the slope stencil (8).
    let pad = 16usize;
    let n = size + 2 * pad;
    let field = hydro.field();
    let rows = par_rows(n, threads, |r| {
        let z = (z0 - pad as i64 + r as i64) as f64;
        let mut v = Vec::with_capacity(n);
        for c in 0..n {
            let x = (x0 - pad as i64 + c as i64) as f64;
            let hc = hydro.sample_column(x, z);
            let f9 = field.sample_column(x, z).height;
            v.push((
                f9,
                hc.base.height,
                hc.river_water_y,
                hc.river_flux,
                hc.river_level,
                hc.river_is_lake,
                hc.river_distance,
                hc.river_half_width,
            ));
        }
        v
    });
    let at = |r: usize, c: usize| &rows[r][c];
    let mut s = String::from(
        "x\tz\tlevel\tflux\thw\tf9\thyd\twater\tslope\tabove_sea\twall_hyd\twall_f9\tring_min_hyd\n",
    );
    let mut nrows = 0usize;
    for r in (pad..pad + size).step_by(2) {
        for c in (pad..pad + size).step_by(2) {
            let &(f9, hyd, w, flux, level, lake, d, hw) = at(r, c);
            if lake || w.is_nan() || level > 2 || d > 0.5 * hw.max(1.0) {
                continue;
            }
            // Local slope of the uncarved ground: central differences over +-8 blocks.
            let gx = (at(r, c + 8).0 - at(r, c - 8).0) / 16.0;
            let gz = (at(r + 8, c).0 - at(r - 8, c).0) / 16.0;
            let slope = gx.hypot(gz);
            // Bank walls: highest ground 6..=12 blocks from this column, minus the water.
            let (mut mh, mut mf, mut lo) = (f32::MIN, f32::MIN, f32::MAX);
            for dr in -12i64..=12 {
                for dc in -12i64..=12 {
                    let d2 = dr * dr + dc * dc;
                    if !(36..=144).contains(&d2) {
                        continue;
                    }
                    let p = at((r as i64 + dr) as usize, (c as i64 + dc) as usize);
                    mh = mh.max(p.1);
                    mf = mf.max(p.0);
                    lo = lo.min(p.1);
                }
            }
            let _ = writeln!(
                s,
                "{}\t{}\t{}\t{:.3}\t{:.2}\t{:.2}\t{:.2}\t{:.2}\t{:.4}\t{:.2}\t{:.2}\t{:.2}\t{:.2}",
                x0 - pad as i64 + c as i64,
                z0 - pad as i64 + r as i64,
                level,
                flux,
                hw,
                f9,
                hyd,
                w,
                slope,
                f64::from(w) - SEA,
                mh - w,
                mf - f9,
                lo - w
            );
            nrows += 1;
        }
    }
    std::fs::File::create(out)
        .and_then(|mut f| f.write_all(s.as_bytes()))
        .expect("write tsv");
    eprintln!("carve: {nrows} centre columns -> {out}");
}

fn main() {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let mut threads = 4usize;
    if args.first().is_some_and(|a| a == "--threads") {
        threads = args[1].parse().expect("threads");
        args.drain(0..2);
    }
    let seed = terrain_seed(42069);
    let t = std::time::Instant::now();
    match args[0].as_str() {
        "survey" => cmd_survey(&KeenisField::new(seed), &parse4(&args[1]), threads),
        "mask" => {
            let a = parse4(&args[1]);
            let field = KeenisField::new(seed);
            let g = mask_grid(&field, a[0], a[1], a[2], a[3], threads);
            write_grid(&g, &args[2]);
            print_stats(&stats(&g));
        }
        "cmp" => cmd_cmp(&args[1], &args[2]),
        "carve" => {
            let hydro = Arc::new(KeenisHydro::new(seed));
            cmd_carve(&hydro, &parse4(&args[1]), &args[2], threads);
        }
        "probe" => {
            // probe x,z,r: water (or '.' dry, 'K' knick gap) of a (2r+1)^2 patch, row = z.
            let a = parse4(&args[1]);
            let hydro = KeenisHydro::new(seed);
            for z in a[1] - a[2]..=a[1] + a[2] {
                let mut line = format!("{z:6} ");
                for x in a[0] - a[2]..=a[0] + a[2] {
                    let (c, d) = hydro.debug_column(x as f64, z as f64);
                    if d.knick {
                        line.push_str("   K  ");
                    } else if c.river_water_y.is_nan() {
                        line.push_str(if c.river_distance < c.river_half_width {
                            "   d  "
                        } else {
                            "   .  "
                        });
                    } else {
                        let _ = write!(line, "{:5.1}{}", c.river_water_y, c.river_level);
                    }
                }
                println!("{line}");
            }
        }
        "probe2" => {
            // probe2 x0,z,x1: per column the chosen edge, arc, water, knick flag and the
            // edge's cumulative knick drop.
            let a = parse4(&args[1]);
            let hydro = KeenisHydro::new(seed);
            for x in a[0]..=a[2] {
                let (c, d) = hydro.debug_column(x as f64, a[1] as f64);
                let (l, i, j, sp) = d.edge;
                let len = hydro.audit_profile(l, i, j, sp).map_or(1.0, |p| p.0);
                let (kc, gap) = hydro.audit_knick_at(l, i, j, sp, 0.0, 0.0, d.arc / len);
                println!(
                    "x {x} z {} edge {:?} arc {:.3}/{len:.1} water {:.2} knick {} kc {kc} gap0 {gap} d {:.2} hw {:.2}",
                    a[1],
                    d.edge,
                    d.arc,
                    c.river_water_y,
                    d.knick,
                    c.river_distance,
                    c.river_half_width
                );
            }
        }
        "steps" => {
            // steps x0,z0,size: four-neighbour water pairs with |dW| > 2, with both columns' edges.
            let a = parse4(&args[1]);
            let hydro = KeenisHydro::new(seed);
            let n = a[2] as usize;
            let rows = par_rows(n, threads, |r| {
                (0..n)
                    .map(|c| {
                        hydro
                            .sample_column((a[0] + c as i64) as f64, (a[1] + r as i64) as f64)
                            .river_water_y
                    })
                    .collect::<Vec<f32>>()
            });
            for r in 0..n {
                for c in 0..n {
                    let w = rows[r][c];
                    for (rr, cc) in [(r, c + 1), (r + 1, c)] {
                        if rr >= n || cc >= n {
                            continue;
                        }
                        let v = rows[rr][cc];
                        if !w.is_nan() && !v.is_nan() && (w - v).abs() > 2.0 {
                            let (x1, z1) = (a[0] + c as i64, a[1] + r as i64);
                            let (x2, z2) = (a[0] + cc as i64, a[1] + rr as i64);
                            let (c1, d1) = hydro.debug_column(x1 as f64, z1 as f64);
                            let (c2, d2) = hydro.debug_column(x2 as f64, z2 as f64);
                            println!(
                                "({x1},{z1}) {w:.2} {:?} arc {:.2} lake {} split {} | ({x2},{z2}) {v:.2} {:?} arc {:.2} lake {} split {}",
                                d1.edge,
                                d1.arc,
                                c1.river_is_lake,
                                c1.river_is_split,
                                d2.edge,
                                d2.arc,
                                c2.river_is_lake,
                                c2.river_is_split
                            );
                        }
                    }
                }
            }
        }
        "hashes" => {
            println!("params {:#018x}", keenis_terrain::default_params_hash());
            println!(
                "hydro {:#018x}",
                keenis_terrain::default_hydro_params_hash()
            );
            println!("feather {:#018x}", keenis_terrain::feather_params_hash());
            println!("parity {:#018x}", keenis_terrain::parity_hash());
        }
        "golden" => {
            // Bits of the raw-seed 42069 field height at the `GOLDEN` points of `lib.rs`.
            let f = KeenisField::new(42069);
            for p in args[1].split(';') {
                let a = parse4(p);
                let h = f.sample_column(a[0] as f64, a[1] as f64).height;
                println!("({}.0, {}.0) 0x{:08x} // {h}", a[0], a[1], h.to_bits());
            }
        }
        "dry" => {
            // dry x0,z0,size: L0/L1 river centre columns (d < 1) with no water on land.
            let a = parse4(&args[1]);
            let hydro = KeenisHydro::new(seed);
            let n = a[2] as usize;
            let rows = par_rows(n, threads, |r| {
                let mut v = Vec::new();
                for c in 0..n {
                    let (x, z) = ((a[0] + c as i64) as f64, (a[1] + r as i64) as f64);
                    let (hc, d) = hydro.debug_column(x, z);
                    if hc.river_level <= 1
                        && !hc.river_is_lake
                        && hc.river_distance < 1.0
                        && hc.river_water_y.is_nan()
                        && hydro.field().sample_column(x, z).height >= 63.0
                    {
                        v.push(format!(
                            "({x},{z}) L{} edge {:?} arc {:.1} knick {} perched {} h_pre {:.1} water {:.1}",
                            hc.river_level, d.edge, d.arc, d.knick, d.perched, d.h_pre, d.water
                        ));
                    }
                }
                v
            });
            for l in rows.into_iter().flatten() {
                println!("{l}");
            }
        }
        "trace" => {
            // trace x0,z0,size: dry runs (> 2 samples) along traced L0/L1 centre lines.
            let a = parse4(&args[1]);
            let hydro = KeenisHydro::new(seed);
            let (x0, z0, x1, z1) = (
                a[0] as f64,
                a[1] as f64,
                (a[0] + a[2]) as f64,
                (a[1] + a[2]) as f64,
            );
            for e in hydro.trace_channels(x0, z0, x1, z1, 1.0) {
                if e.level > 1 {
                    continue;
                }
                let mut run: Vec<(f64, f64)> = Vec::new();
                for p in &e.points {
                    if p.x < x0 || p.z < z0 || p.x >= x1 || p.z >= z1 {
                        continue;
                    }
                    let (cx, cz) = (p.x.round(), p.z.round());
                    let (c, d) = hydro.debug_column(cx, cz);
                    let land = hydro.field().sample_column(cx, cz).height >= 63.0;
                    if c.river_water_y.is_nan() && land {
                        run.push((cx, cz));
                        if run.len() >= 3 {
                            println!(
                                "edge L{} ({},{}) dry run {} at ({cx},{cz}) best {:?} level {} knick {} perched {} d {:.2} hw {:.2}",
                                e.level,
                                e.i,
                                e.j,
                                run.len(),
                                d.edge,
                                c.river_level,
                                d.knick,
                                d.perched,
                                c.river_distance,
                                c.river_half_width
                            );
                        }
                    } else {
                        run.clear();
                    }
                }
            }
        }
        "forms" => {
            // forms x0,z0,size,stride: points deep in the mask where one form dominates.
            let a = parse4(&args[1]);
            let field = KeenisField::new(seed);
            let n = (a[2] / a[3]) as usize;
            for r in 0..n {
                for c in 0..n {
                    let (x, z) = (
                        (a[0] + c as i64 * a[3]) as f64,
                        (a[1] + r as i64 * a[3]) as f64,
                    );
                    let col = field.sample_column(x, z);
                    if col.mountain < 0.7 {
                        continue;
                    }
                    let w = field.audit_form_weights(x, z).unwrap_or([0.0; 6]);
                    let (k, best) = w
                        .iter()
                        .enumerate()
                        .fold((0, 0.0), |b, (k, &v)| if v > b.1 { (k, v) } else { b });
                    if best > 0.8 {
                        println!(
                            "{}\t{x}\t{z}\t{:.2}\t{:.0}",
                            FORM_NAMES[k], best, col.height
                        );
                    }
                }
            }
        }
        "snow" => {
            // snow x,z,h;...: rows of the server's GOLDEN_SNOW_BAND for the current formula.
            use keenis_terrain::snow_band::{SLOPE_STEP, column_snows, slope, snow_coverage};
            let field = KeenisField::new(seed);
            for p in args[1].split(';') {
                let a = parse4(p);
                let (x, z, h) = (a[0] as i32, a[1] as i32, a[2] as i32);
                let here = field.sample_column(f64::from(x), f64::from(z)).height;
                let s = slope(&field, f64::from(x), f64::from(z), SLOPE_STEP, here);
                let cov = snow_coverage(h as f32, s);
                println!(
                    "    ({x}, {z}, {h}, 0x{:08x}, 0x{:08x}, 0x{:08x}, {}),",
                    here.to_bits(),
                    s.to_bits(),
                    cov.to_bits(),
                    column_snows(&field, x, z, h)
                );
            }
        }
        m => panic!("unknown mode {m}"),
    }
    eprintln!("done in {:.1} s", t.elapsed().as_secs_f64());
}
