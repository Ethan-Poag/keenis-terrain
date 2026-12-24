// SPDX-License-Identifier: MIT
//! Gates of formula 11 (mountain forms, `docs/MOUNTAINS.md`) and hydro 5 (carve depth,
//! `docs/HYDRO.md` section 14), seed 42069 keyed like the server.
//!
//! * The mountain mask `m` is bit-identical to formula 10: a pinned hash of `m` over a
//!   32 km square (the same value formula 10 gives; the stride-4 and stride-16 audits of
//!   `examples/shapes_audit.rs` compared 12.6 M samples, 0 differ).
//! * About the same mountains: components of `m > 0.5`, high-peak components and the areas above
//!   y150 and the snowline (y1180) against the formula 10 numbers of the same grid (+-10 %), and
//!   every form takes a share of the mask.
//! * Carve depth (the stream-power hump): on a steep mountain creek, a moderate-slope river and a
//!   flat floodplain near sea level, the water's depth below the uncarved ground and the bank walls.
#![cfg(feature = "test-support")]
#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap
)]

use keenis_terrain::seeds::terrain_seed;
use keenis_terrain::{KeenisField, KeenisHydro};

/// The 32 km grid of the count gates: x, z in [-16384, 16384), stride 16 (2048 x 2048).
const GRID: (i64, i64, usize, i64) = (-16384, -16384, 2048, 16);
/// FNV-1a of the bits of `m` over the stride-64 subgrid of `GRID`. Formula 10 (keenis-terrain
/// 0f63406) gives the same value; computed there with the same loop.
const M_HASH: u64 = 0x93d5_9581_2492_a896;
/// Formula 10 on `GRID` (stride 16, `examples/shapes_audit.rs mask`, before the change).
const F10_COMPONENTS: usize = 15;
const F10_AREA_150_KM2: f64 = 345.14;
const F10_AREA_1180_KM2: f64 = 5.74;
const F10_MASK_MEAN: f64 = 633.6;

fn grid(field: &KeenisField, stride_mul: i64) -> (usize, Vec<f32>, Vec<f32>) {
    let (x0, z0, n0, s0) = GRID;
    let s = s0 * stride_mul;
    let n = n0 / stride_mul as usize;
    let rows: Vec<(Vec<f32>, Vec<f32>)> = std::thread::scope(|sc| {
        let hs: Vec<_> = (0..4)
            .map(|t| {
                sc.spawn(move || {
                    (t..n)
                        .step_by(4)
                        .map(|r| {
                            let z = (z0 + r as i64 * s) as f64;
                            (0..n)
                                .map(|c| field.sample_column((x0 + c as i64 * s) as f64, z))
                                .map(|col| (col.mountain, col.height))
                                .unzip()
                        })
                        .collect::<Vec<(Vec<f32>, Vec<f32>)>>()
                })
            })
            .collect();
        let parts: Vec<_> = hs.into_iter().map(|h| h.join().unwrap()).collect();
        (0..n).map(|r| parts[r % 4][r / 4].clone()).collect()
    });
    let (mut m, mut h) = (Vec::new(), Vec::new());
    for (a, b) in rows {
        m.extend(a);
        h.extend(b);
    }
    (n, m, h)
}

fn components(mask: &[bool], n: usize) -> usize {
    let mut seen = vec![false; n * n];
    let mut count = 0;
    let mut stack = Vec::new();
    for s in 0..n * n {
        if !mask[s] || seen[s] {
            continue;
        }
        count += 1;
        seen[s] = true;
        stack.push(s);
        while let Some(p) = stack.pop() {
            let (r, c) = ((p / n) as i64, (p % n) as i64);
            for dr in -1..=1 {
                for dc in -1..=1 {
                    let (rr, cc) = (r + dr, c + dc);
                    if rr < 0 || cc < 0 || rr >= n as i64 || cc >= n as i64 {
                        continue;
                    }
                    let q = rr as usize * n + cc as usize;
                    if mask[q] && !seen[q] {
                        seen[q] = true;
                        stack.push(q);
                    }
                }
            }
        }
    }
    count
}

#[test]
fn mountain_mask_is_bit_identical_to_formula_10() {
    let field = KeenisField::new(terrain_seed(42069));
    let (_, m, _) = grid(&field, 4);
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for v in &m {
        for b in v.to_bits().to_le_bytes() {
            h = (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    eprintln!("m hash over {} samples = {h:#018x}", m.len());
    assert_eq!(h, M_HASH);
}

#[test]
fn about_the_same_mountains_in_more_forms() {
    let field = KeenisField::new(terrain_seed(42069));
    let (n, m, h) = grid(&field, 1);
    let cell = (GRID.3 * GRID.3) as f64 / 1e6;
    let inm: Vec<bool> = m.iter().map(|&v| v > 0.5).collect();
    let comps = components(&inm, n);
    let a150 = h.iter().filter(|&&v| v > 150.0).count() as f64 * cell;
    let a1180 = h.iter().filter(|&&v| v > 1180.0).count() as f64 * cell;
    let (sum, cnt) = h
        .iter()
        .zip(&inm)
        .filter(|(_, b)| **b)
        .fold((0.0, 0usize), |(s, c), (v, _)| (s + f64::from(*v), c + 1));
    let mean = sum / cnt as f64;
    // Form shares over the mask (stride 64 is plenty for a 9 km selector).
    let mut share = [0.0f64; 6];
    let mut k = 0usize;
    for r in (0..n).step_by(4) {
        for c in (0..n).step_by(4) {
            if !inm[r * n + c] {
                continue;
            }
            let x = (GRID.0 + c as i64 * GRID.3) as f64;
            let z = (GRID.1 + r as i64 * GRID.3) as f64;
            let w = field
                .audit_form_weights(x, z)
                .expect("formula 11 has forms");
            for (s, v) in share.iter_mut().zip(w) {
                *s += v;
            }
            k += 1;
        }
    }
    for s in &mut share {
        *s /= k as f64;
    }
    eprintln!(
        "components {comps} (f10 {F10_COMPONENTS}), area>150 {a150:.2} (f10 {F10_AREA_150_KM2}), area>1180 {a1180:.2} (f10 {F10_AREA_1180_KM2}), mask mean {mean:.1} (f10 {F10_MASK_MEAN}), form shares {share:.3?}"
    );
    assert_eq!(
        comps, F10_COMPONENTS,
        "the mask is unchanged, so are its components"
    );
    assert!(
        (a150 / F10_AREA_150_KM2 - 1.0).abs() <= 0.10,
        "area > y150 {a150}"
    );
    assert!(
        (a1180 / F10_AREA_1180_KM2 - 1.0).abs() <= 0.10,
        "area > y1180 {a1180}"
    );
    assert!(
        (mean / F10_MASK_MEAN - 1.0).abs() <= 0.05,
        "mask mean {mean}"
    );
    assert!(
        share.iter().all(|&s| s > 0.08),
        "every form appears: {share:?}"
    );
}

/// Wet river centre columns of a window: (uncarved F9 ground - water, hydro ground - water at the
/// highest column 6..=12 blocks away, F9 ground there - F9 ground here).
fn river_columns(h: &KeenisHydro, x0: i64, z0: i64, size: usize) -> Vec<(f64, f64, f64)> {
    let pad = 12usize;
    let n = size + 2 * pad;
    let field = h.field();
    let cols: Vec<Vec<(f64, f64, f64, bool)>> = (0..n)
        .map(|r| {
            (0..n)
                .map(|c| {
                    let (x, z) = (
                        (x0 - pad as i64 + c as i64) as f64,
                        (z0 - pad as i64 + r as i64) as f64,
                    );
                    let hc = h.sample_column(x, z);
                    let centre = !hc.river_is_lake
                        && !hc.river_water_y.is_nan()
                        && hc.river_distance <= 0.5 * hc.river_half_width.max(1.0);
                    (
                        f64::from(field.sample_column(x, z).height),
                        f64::from(hc.base.height),
                        f64::from(hc.river_water_y),
                        centre,
                    )
                })
                .collect()
        })
        .collect();
    let mut out = Vec::new();
    for r in pad..pad + size {
        for c in pad..pad + size {
            let (f9, _, w, centre) = cols[r][c];
            if !centre {
                continue;
            }
            let (mut mh, mut mf) = (f64::MIN, f64::MIN);
            for dr in -12i64..=12 {
                for dc in -12i64..=12 {
                    if (36..=144).contains(&(dr * dr + dc * dc)) {
                        let p = cols[(r as i64 + dr) as usize][(c as i64 + dc) as usize];
                        mh = mh.max(p.1);
                        mf = mf.max(p.0);
                    }
                }
            }
            out.push((f9 - w, mh - w, mf - f9));
        }
    }
    out
}

fn pct(v: &mut [f64], p: f64) -> f64 {
    v.sort_by(f64::total_cmp);
    v[((v.len() - 1) as f64 * p).round() as usize]
}

/// The carve-depth hump on three fixtures of seed 42069 (`docs/HYDRO.md` section 14): a steep
/// mountain creek (ground slope ~2.5, formula 10 trench ~276 blocks), a moderate-slope river
/// (slope ~0.13, 135 above sea) and a flat floodplain 2 blocks above sea.
#[test]
fn carve_depth_is_a_hump_of_slope() {
    let h = KeenisHydro::new(terrain_seed(42069));
    let mut stats = Vec::new();
    for (name, x0, z0) in [
        ("steep", 1600, 4140),
        ("moderate", 290, 1096),
        ("flat", -3530, 2104),
    ] {
        let cols = river_columns(&h, x0, z0, 256);
        assert!(cols.len() > 100, "{name}: {} river columns", cols.len());
        let mut depth: Vec<f64> = cols.iter().map(|c| c.0).collect();
        // Bank wall the river adds beyond the natural valley side: hydro wall minus the F9 wall
        // and the depth (positive only where the river cuts a slot of its own).
        let mut wall: Vec<f64> = cols.iter().map(|c| c.1).collect();
        let mut slot: Vec<f64> = cols.iter().map(|c| c.1 - c.2 - c.0).collect();
        let (d50, d95, dmax) = (
            pct(&mut depth, 0.5),
            pct(&mut depth, 0.95),
            pct(&mut depth, 1.0),
        );
        let (w95, s95) = (pct(&mut wall, 0.95), pct(&mut slot, 0.95));
        eprintln!(
            "{name}: {} columns, depth p50 {d50:.1} p95 {d95:.1} max {dmax:.1}, wall p95 {w95:.1}, wall beyond the valley side p95 {s95:.1}",
            cols.len()
        );
        stats.push((d50, d95, dmax, w95, s95));
    }
    let (steep, moderate, flat) = (stats[0], stats[1], stats[2]);
    // Steep: no canyon, at most the incision cap plus one knickpoint.
    assert!(steep.1 <= 20.0 && steep.2 <= 30.0, "steep depth {steep:?}");
    // Moderate: incised, the deepest of the three.
    assert!(moderate.0 >= 6.0, "moderate depth {moderate:?}");
    assert!(
        moderate.0 > steep.0 && moderate.0 > flat.0,
        "hump: {stats:?}"
    );
    // Flat near sea: the water sits at the ground, low banks.
    assert!(flat.1 <= 1.0 && flat.3 <= 3.0, "flat {flat:?}");
    // Nowhere does the river add a slot wall beyond the natural valley side.
    for s in &stats {
        assert!(s.4 <= 2.0, "slot wall {stats:?}");
    }
}
