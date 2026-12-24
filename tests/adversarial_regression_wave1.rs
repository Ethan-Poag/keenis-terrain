//! Regression suite for all 12 adversarial worst-case failures discovered by
//! `v17-adversarial-fuzzer-hunter` (Wave 1).

#![cfg(feature = "test-support")]

use keenis_terrain::erosion_cnn::KeenisErosion;
use keenis_terrain::karst::{self, KarstField};
use keenis_terrain::SEA_LEVEL;

struct Patch {
    x0: i32,
    z0: i32,
    n: usize,
    h_final: Vec<f32>,
    h_hydro: Vec<f32>,
    water_y: Vec<f32>,
    is_split: Vec<bool>,
}

impl Patch {
    fn sample(erosion: &KeenisErosion, x0: i32, z0: i32, n: usize, step: i32) -> Self {
        let len = n * n;
        let mut h_final = Vec::with_capacity(len);
        let mut h_hydro = Vec::with_capacity(len);
        let mut water_y = Vec::with_capacity(len);
        let mut is_split = Vec::with_capacity(len);
        let hydro = erosion.hydro();
        for j in 0..n {
            let z = z0 + j as i32 * step;
            for i in 0..n {
                let x = x0 + i as i32 * step;
                let hc = hydro.sample_column(f64::from(x), f64::from(z));
                let dh = erosion.delta_h_at_with_hydro(x, z, &hc);
                h_final.push(hc.base.height + dh);
                h_hydro.push(hc.base.height);
                water_y.push(hc.river_water_y);
                is_split.push(hc.river_is_split);
            }
        }
        Self {
            x0,
            z0,
            n,
            h_final,
            h_hydro,
            water_y,
            is_split,
        }
    }

    #[inline]
    fn idx(&self, i: usize, j: usize) -> usize {
        j * self.n + i
    }
}

fn measure_chunk_border_step(seed: u64, x: i32, z: i32) -> (f64, f64) {
    let erosion = KeenisErosion::new(seed);
    let hydro = erosion.hydro();
    let karst = KarstField::new(seed);
    let kbuf = karst.params().sinkhole_river_buffer;
    let sample_h = |px: i32, pz: i32| -> f64 {
        let hc = hydro.sample_column(f64::from(px), f64::from(pz));
        let dh = erosion.delta_h_at_with_hydro(px, pz, &hc);
        let hf = hc.base.height + dh;
        let sk = if karst.province(f64::from(px), f64::from(pz)) > 0.01 {
            let ctx = karst::column_context_from_erosion(&erosion, px, pz, kbuf);
            karst.sinkhole_delta_h(f64::from(px), f64::from(pz), &ctx)
        } else {
            0.0
        };
        f64::from(hf + sk)
    };
    // adv_01 is on Z%16 == 0: check z-2, z-1, z, z+1 across the 16-block chunk border
    let cx = x.div_euclid(16) * 16;
    let mut max_border = 0.0_f64;
    let mut max_excess = 0.0_f64;
    for k in 0..16 {
        let px = cx + k;
        let hm2 = sample_h(px, z - 2);
        let hm1 = sample_h(px, z - 1);
        let h0 = sample_h(px, z);
        let hp1 = sample_h(px, z + 1);
        let g_border = (h0 - hm1).abs();
        let g_int = (hm1 - hm2).abs().max((hp1 - h0).abs());
        if g_border > max_border {
            max_border = g_border;
        }
        let excess = g_border - g_int;
        if excess > max_excess {
            max_excess = excess;
        }
    }
    (max_border, max_excess)
}

fn measure_max_1b_step(seed: u64, cx: i32, cz: i32, half: i32) -> (f64, f64, (i32, i32)) {
    let erosion = KeenisErosion::new(seed);
    let n = (half * 2) as usize;
    let patch = Patch::sample(&erosion, cx - half, cz - half, n, 1);
    let mut max_step = 0.0_f64;
    let mut max_hydro_step = 0.0_f64;
    let mut pos = (cx, cz);
    for j in 0..n - 1 {
        for i in 0..n - 1 {
            let idx = patch.idx(i, j);
            let h00 = f64::from(patch.h_final[idx]);
            let h10 = f64::from(patch.h_final[patch.idx(i + 1, j)]);
            let h01 = f64::from(patch.h_final[patch.idx(i, j + 1)]);
            let s = (h10 - h00).abs().max((h01 - h00).abs());
            if s > max_step {
                max_step = s;
                let hh00 = f64::from(patch.h_hydro[idx]);
                let hh10 = f64::from(patch.h_hydro[patch.idx(i + 1, j)]);
                let hh01 = f64::from(patch.h_hydro[patch.idx(i, j + 1)]);
                max_hydro_step = (hh10 - hh00).abs().max((hh01 - hh00).abs());
                pos = (patch.x0 + i as i32, patch.z0 + j as i32);
            }
        }
    }
    (max_step, max_hydro_step, pos)
}

fn measure_perch_and_wdrop(seed: u64, cx: i32, cz: i32, half: i32) -> (f64, f64, usize, usize) {
    let erosion = KeenisErosion::new(seed);
    let n = (half * 2) as usize;
    let patch = Patch::sample(&erosion, cx - half, cz - half, n, 1);
    let mut max_perch = 0.0_f64;
    let mut perch_cnt = 0usize;
    let mut max_wdrop = 0.0_f64;
    let mut wdrop_cnt = 0usize;
    for j in 0..n {
        for i in 0..n {
            let idx = patch.idx(i, j);
            let w = patch.water_y[idx];
            if w.is_nan() {
                continue;
            }
            for (ni, nj) in [
                (i.wrapping_sub(1), j),
                (i + 1, j),
                (i, j.wrapping_sub(1)),
                (i, j + 1),
            ] {
                if ni >= n || nj >= n {
                    continue;
                }
                let nidx = patch.idx(ni, nj);
                let wn = patch.water_y[nidx];
                let hn = patch.h_final[nidx];
                if wn.is_nan() {
                    if f64::from(w) <= SEA_LEVEL + 0.25 && f64::from(hn) < SEA_LEVEL {
                        continue;
                    }
                    let perch = f64::from(w) - f64::from(hn);
                    if perch > 2.5 {
                        perch_cnt += 1;
                    }
                    if perch > max_perch {
                        max_perch = perch;
                    }
                } else {
                    let drop = (f64::from(w) - f64::from(wn)).abs();
                    if drop > 6.0 {
                        wdrop_cnt += 1;
                    }
                    if drop > max_wdrop {
                        max_wdrop = drop;
                    }
                }
            }
        }
    }
    (max_perch, max_wdrop, perch_cnt, wdrop_cnt)
}

fn measure_straight_river(seed: u64, cx: i32, cz: i32) -> (f64, f64, f64) {
    let erosion = KeenisErosion::new(seed);
    let hydro = erosion.hydro();
    let half = 2000.0;
    let edges = hydro.trace_channels(
        f64::from(cx) - half,
        f64::from(cz) - half,
        f64::from(cx) + half,
        f64::from(cz) + half,
        16.0,
    );
    let mut worst_rstr = 0.0_f64;
    let mut worst_align = 0.0_f64;
    let mut worst_arc = 0.0_f64;
    for edge in &edges {
        if edge.points.len() < 12 {
            continue;
        }
        // Only inspect edges passing near (cx, cz) (within 600m)
        let near = edge
            .points
            .iter()
            .any(|p| (p.x - f64::from(cx)).hypot(p.z - f64::from(cz)) < 600.0);
        if !near {
            continue;
        }
        let mut arc = 0.0_f64;
        for w in edge.points.windows(2) {
            arc += (w[1].x - w[0].x).hypot(w[1].z - w[0].z);
        }
        if arc < 240.0 {
            continue;
        }
        let first = edge.points.first().unwrap();
        let last = edge.points.last().unwrap();
        let cdx = last.x - first.x;
        let cdz = last.z - first.z;
        let chord = cdx.hypot(cdz);
        let rstr = (chord / arc).min(1.0);
        let align = (cdx.abs().max(cdz.abs()) / chord.max(1e-6)).min(1.0);
        if rstr > worst_rstr {
            worst_rstr = rstr;
            worst_align = align;
            worst_arc = arc;
        }
    }
    (worst_rstr, worst_align, worst_arc)
}

fn measure_periodic_striping(seed: u64, cx: i32, cz: i32) -> (f64, f64, f64) {
    let erosion = KeenisErosion::new(seed);
    let n = 64usize;
    let patch = Patch::sample(&erosion, cx - 32, cz - 32, n, 1);
    let mut checker_sum = 0.0_f64;
    let mut grad_sum = 0.0_f64;
    for j in 0..n - 1 {
        for i in 0..n - 1 {
            let h00 = f64::from(patch.h_final[patch.idx(i, j)]);
            let h10 = f64::from(patch.h_final[patch.idx(i + 1, j)]);
            let h01 = f64::from(patch.h_final[patch.idx(i, j + 1)]);
            let h11 = f64::from(patch.h_final[patch.idx(i + 1, j + 1)]);
            grad_sum += (h10 - h00).abs() + (h01 - h00).abs();
            checker_sum += (h00 - h10 - h01 + h11).abs();
        }
    }
    let mut stripe2_x = 0.0_f64;
    let mut stripe2_z = 0.0_f64;
    let mut stripe4_x = 0.0_f64;
    let mut stripe4_z = 0.0_f64;
    let mut denom_x = 1e-6_f64;
    let mut denom_z = 1e-6_f64;
    for j in 0..n {
        for i in 2..n - 2 {
            let h_m2 = f64::from(patch.h_final[patch.idx(i - 2, j)]);
            let h_m1 = f64::from(patch.h_final[patch.idx(i - 1, j)]);
            let h_0 = f64::from(patch.h_final[patch.idx(i, j)]);
            let h_p1 = f64::from(patch.h_final[patch.idx(i + 1, j)]);
            let h_p2 = f64::from(patch.h_final[patch.idx(i + 2, j)]);
            let d2 = h_m1 - 2.0 * h_0 + h_p1;
            let alt = if (i & 1) == 0 { 1.0 } else { -1.0 };
            stripe2_x += d2 * alt;
            let alt4 = match i & 3 {
                0 | 1 => 1.0,
                _ => -1.0,
            };
            stripe4_x += (h_m2 - 2.0 * h_0 + h_p2) * alt4;
            denom_x += d2.abs();
        }
    }
    for i in 0..n {
        for j in 2..n - 2 {
            let h_m2 = f64::from(patch.h_final[patch.idx(i, j - 2)]);
            let h_m1 = f64::from(patch.h_final[patch.idx(i, j - 1)]);
            let h_0 = f64::from(patch.h_final[patch.idx(i, j)]);
            let h_p1 = f64::from(patch.h_final[patch.idx(i, j + 1)]);
            let h_p2 = f64::from(patch.h_final[patch.idx(i, j + 2)]);
            let d2 = h_m1 - 2.0 * h_0 + h_p1;
            let alt = if (j & 1) == 0 { 1.0 } else { -1.0 };
            stripe2_z += d2 * alt;
            let alt4 = match j & 3 {
                0 | 1 => 1.0,
                _ => -1.0,
            };
            stripe4_z += (h_m2 - 2.0 * h_0 + h_p2) * alt4;
            denom_z += d2.abs();
        }
    }
    let checker = checker_sum / grad_sum.max(1e-6);
    let s2 = (stripe2_x.abs() / denom_x).max(stripe2_z.abs() / denom_z);
    let s4 = (stripe4_x.abs() / (denom_x * 2.0)).max(stripe4_z.abs() / (denom_z * 2.0));
    (checker, s2, s4)
}

fn measure_delta_split_frac(seed: u64, mx: i32, mz: i32) -> (f64, usize, usize) {
    let erosion = KeenisErosion::new(seed);
    let hydro = erosion.hydro();
    // Locate the actual mouth within 256m (meandering can shift the exact mouth coordinate along the coast).
    let mouths = hydro.mouths_in_rect(
        f64::from(mx - 128),
        f64::from(mz - 128),
        f64::from(mx + 128),
        f64::from(mz + 128),
    );
    let (cx, cz) = mouths
        .into_iter()
        .filter(|m| m.flux >= 6.0)
        .min_by(|a, b| {
            let da = (a.x - f64::from(mx)).hypot(a.z - f64::from(mz));
            let db = (b.x - f64::from(mx)).hypot(b.z - f64::from(mz));
            da.total_cmp(&db)
        })
        .map_or((mx, mz), |m| (m.x.round() as i32, m.z.round() as i32));
    let patch = Patch::sample(&erosion, cx - 64, cz - 64, 64, 2);
    let mut wet = 0usize;
    let mut split = 0usize;
    for idx in 0..patch.water_y.len() {
        if !patch.water_y[idx].is_nan() {
            wet += 1;
            if patch.is_split[idx] {
                split += 1;
            }
        }
    }
    let frac = if wet > 0 {
        split as f64 / wet as f64
    } else {
        0.0
    };
    (frac, split, wet)
}

#[test]
fn adv_01_chunk_border_seam() {
    let (border_dh, excess) = measure_chunk_border_step(1_213_964_324_722_194_147, -493_904, -323_888);
    eprintln!("adv_01_chunk_border_seam: border_dh={border_dh:.3}m excess={excess:.3}m");
    assert!(
        border_dh < 3.5,
        "adv_01 border |dh|={border_dh:.3}m >= 3.5m (excess={excess:.3}m)"
    );
}

#[test]
fn adv_02_geological_aliasing_1b_cliff() {
    let (max_step, hydro_step, pos) = measure_max_1b_step(42, -268_866, -158_992, 32);
    eprintln!("adv_02_geological_aliasing: max_1b_step={max_step:.3}m hydro_step={hydro_step:.3}m at {pos:?}");
    assert!(
        max_step < 14.0,
        "adv_02 1-block |dh|={max_step:.3}m >= 14.0m (hydro_step={hydro_step:.3}m at {pos:?})"
    );
}

#[test]
fn adv_03_04_perched_water_and_waterfall_high_bits() {
    let (max_perch, max_wdrop, perch_cnt, wdrop_cnt) =
        measure_perch_and_wdrop(18_374_686_479_671_623_680, -245_340, 250_248, 32);
    eprintln!(
        "adv_03_04: max_perch={max_perch:.3}m (cnt={perch_cnt}), max_wdrop={max_wdrop:.3}m (cnt={wdrop_cnt})"
    );
    assert!(
        max_perch < 2.5,
        "adv_03 perched water={max_perch:.3}m >= 2.5m (cnt={perch_cnt})"
    );
    assert!(
        max_wdrop < 6.0,
        "adv_04 extreme waterfall={max_wdrop:.3}m >= 6.0m (cnt={wdrop_cnt})"
    );
}

#[test]
fn adv_05_extreme_waterfall_u64_max() {
    let (max_perch, max_wdrop, perch_cnt, wdrop_cnt) =
        measure_perch_and_wdrop(18_446_744_073_709_551_615, -253_187, 256_207, 32);
    eprintln!(
        "adv_05: max_perch={max_perch:.3}m (cnt={perch_cnt}), max_wdrop={max_wdrop:.3}m (cnt={wdrop_cnt})"
    );
    assert!(
        max_wdrop < 6.0,
        "adv_05 extreme waterfall={max_wdrop:.3}m >= 6.0m (cnt={wdrop_cnt})"
    );
    assert!(
        max_perch < 2.5,
        "adv_05 perched water={max_perch:.3}m >= 2.5m (cnt={perch_cnt})"
    );
}

#[test]
fn adv_06_straight_river() {
    let (rstr, align, arc) = measure_straight_river(18_374_686_479_671_623_680, 316_020, 209_329);
    eprintln!("adv_06: Rstr={rstr:.4}, axis_align={align:.3}, arc={arc:.0}m");
    assert!(rstr < 0.86, "adv_06 Rstr={rstr:.4} >= 0.86 (align={align:.3}, arc={arc:.0}m)");
}

#[test]
fn adv_07_straight_river() {
    let (rstr, align, arc) = measure_straight_river(16_041_099_698_183_788_883, 14_420, -14_833);
    eprintln!("adv_07: Rstr={rstr:.4}, axis_align={align:.3}, arc={arc:.0}m");
    assert!(rstr < 0.86, "adv_07 Rstr={rstr:.4} >= 0.86 (align={align:.3}, arc={arc:.0}m)");
}

#[test]
fn adv_08_straight_river() {
    let (rstr, align, arc) = measure_straight_river(15_687_393_766_750_311_318, 656, 4_864);
    eprintln!("adv_08: Rstr={rstr:.4}, axis_align={align:.3}, arc={arc:.0}m");
    assert!(rstr < 0.86, "adv_08 Rstr={rstr:.4} >= 0.86 (align={align:.3}, arc={arc:.0}m)");
}

#[test]
fn adv_09_straight_river() {
    let (rstr, align, arc) = measure_straight_river(7_307_865_178_231_738_687, -10_518, -10_323);
    eprintln!("adv_09: Rstr={rstr:.4}, axis_align={align:.3}, arc={arc:.0}m");
    assert!(rstr < 0.86, "adv_09 Rstr={rstr:.4} >= 0.86 (align={align:.3}, arc={arc:.0}m)");
}

#[test]
fn adv_10_periodic_grid_striping() {
    let (checker, s2, s4) = measure_periodic_striping(3_861_164_984_031_637_300, 202_888, -76_532);
    let score = checker.max(s2).max(s4);
    eprintln!("adv_10: checker={checker:.3}, stripe2={s2:.3}, stripe4={s4:.3}, score={score:.3}");
    assert!(
        score < 0.25,
        "adv_10 aliasing score={score:.3} >= 0.25 (checker={checker:.3}, s2={s2:.3}, s4={s4:.3})"
    );
}

#[test]
fn adv_11_collapsed_delta() {
    let (frac, split, wet) = measure_delta_split_frac(18_446_744_073_709_551_574, -11_160, -71);
    eprintln!("adv_11: split_frac={frac:.4} ({split}/{wet})");
    assert!(
        frac >= 0.05,
        "adv_11 split_frac={frac:.4} < 0.05 ({split}/{wet})"
    );
}

#[test]
fn adv_12_collapsed_delta() {
    let (frac, split, wet) = measure_delta_split_frac(18_446_744_073_709_550_279, 10_696, -13_161);
    eprintln!("adv_12: split_frac={frac:.4} ({split}/{wet})");
    assert!(
        frac >= 0.05,
        "adv_12 split_frac={frac:.4} < 0.05 ({split}/{wet})"
    );
}
