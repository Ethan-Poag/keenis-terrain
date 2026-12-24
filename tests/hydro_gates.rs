// SPDX-License-Identifier: MIT
//! Hydro phase 1 gate suite: downhill/cycles, determinism, F9 untouched, outside-corridor,
//! flux/sea/lakes, water containment. Run with `--features test-support -- --nocapture`.
#![cfg(feature = "test-support")]
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::float_cmp,
    clippy::too_many_lines,
    clippy::similar_names,
    clippy::many_single_char_names
)]

use keenis_terrain::hydro::NO_LEVEL;
use keenis_terrain::{
    EXPECTED_HYDRO_PARAMS_HASH, FORMULA_VERSION, HYDRO_VERSION, HydroColumn, KeenisField,
    KeenisHydro, SEA_LEVEL, SHORE_LEVEL, default_hydro_params_hash, default_params_hash,
};
use std::collections::HashMap;
use std::sync::{Arc, OnceLock};
use std::thread;

const SEED: u64 = 42069;

/// Pinned FNV-1a over all 15 output words of `HydroColumn::to_bits` for the gate-2 grid,
/// seed 42069. Computed 2026-11-25 on branch `rivers-f10` (phase 1, hydro v1); re-pinned 2026-11-25:
/// perched-channel and levee fix; re-pinned again for phase 2 step 1 (hydro v2, ground-following
/// water profile); re-pinned 2026-12-06 for hydro v5 (carve depth, knickpoints) on formula 11
/// (mountain forms); re-pinned 2026-12-07 for hydro v6 (mouths clipped at `SHORE_LEVEL` 62).
const HYDRO_GOLDEN_HASH: u64 = 0x5cd0_2f75_a6a2_f904;

const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

fn fnv_words(h: &mut u64, words: &[u32]) {
    for w in words {
        for b in w.to_le_bytes() {
            *h = (*h ^ u64::from(b)).wrapping_mul(FNV_PRIME);
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Gate 1 / 5a: windows
// ---------------------------------------------------------------------------------------------

/// (level, i range, j range) windows around node (0,0).
fn windows() -> [(
    u8,
    std::ops::RangeInclusive<i32>,
    std::ops::RangeInclusive<i32>,
); 3] {
    [
        (0, -20..=19, -20..=19),
        (1, -15..=14, -15..=14),
        (2, -15..=14, -15..=14),
    ]
}

/// Kahn's topological sort over an edge list; returns (nodes, unconsumed nodes).
fn kahn(edges: &[keenis_terrain::hydro::NetEdge]) -> (usize, usize) {
    let mut indeg: HashMap<(i32, i32), usize> = HashMap::new();
    let mut out: HashMap<(i32, i32), Vec<(i32, i32)>> = HashMap::new();
    for e in edges {
        indeg.entry(e.from).or_insert(0);
        *indeg.entry(e.to).or_insert(0) += 1;
        out.entry(e.from).or_default().push(e.to);
    }
    let total = indeg.len();
    let mut ready: Vec<(i32, i32)> = indeg
        .iter()
        .filter(|(_, d)| **d == 0)
        .map(|(k, _)| *k)
        .collect();
    let mut consumed = 0;
    while let Some(n) = ready.pop() {
        consumed += 1;
        if let Some(v) = out.get(&n) {
            for t in v {
                let d = indeg.get_mut(t).unwrap();
                *d -= 1;
                if *d == 0 {
                    ready.push(*t);
                }
            }
        }
    }
    (total, total - consumed)
}

#[test]
fn gate1_downhill_and_cycles() {
    let mut total_nodes = 0;
    let mut sums = [0usize; 9]; // land, lakes, terminal, promoted, splits, raised, fast_all, matches, edges
    let handles: Vec<_> = [SEED, 12345, 0]
        .into_iter()
        .map(|seed| {
            thread::spawn(move || {
                let h = KeenisHydro::new(seed);
                let mut rows = Vec::new();
                for (level, i, j) in windows() {
                    let a = h.audit_network(level, i.clone(), j.clone());
                    let edges = h.network_edges(level, i, j);
                    let (kn, kleft) = kahn(&edges);
                    rows.push((seed, level, a, edges.len(), kn, kleft));
                }
                rows
            })
        })
        .collect();
    for hd in handles {
        for (seed, level, a, ne, kn, kleft) in hd.join().unwrap() {
            eprintln!(
                "GATE gate1: seed={seed} L{level} {a:?} edges={ne} kahn_nodes={kn} kahn_unconsumed={kleft}"
            );
            total_nodes += a.nodes;
            for (s, v) in sums.iter_mut().zip([
                a.land_nodes,
                a.lakes,
                a.terminal_lakes,
                a.promoted_sinks,
                a.splits,
                a.raised_nodes,
                a.fast_path_all,
                a.primary_matches_f9,
                ne,
            ]) {
                *s += v;
            }
            assert_eq!(a.cycles, 0, "cycles seed={seed} L{level}");
            assert_eq!(a.key_violations, 0, "key seed={seed} L{level}");
            assert_eq!(a.uphill_edges, 0, "uphill seed={seed} L{level}");
            assert_eq!(a.seg_violations, 0, "seg seed={seed} L{level}");
            assert_eq!(
                a.unexpected_sinks, 0,
                "unexpected sinks seed={seed} L{level}"
            );
            assert_eq!(a.walk_cap_hits, 0, "walk cap seed={seed} L{level}");
            assert!(a.max_share_err <= 1e-12, "share err {}", a.max_share_err);
            assert_eq!(kleft, 0, "Kahn left nodes seed={seed} L{level}");
        }
    }
    eprintln!(
        "GATE gate1: TOTAL nodes={total_nodes} land={} lakes={} terminal_lakes={} promoted_sinks={} splits={} raised={} fast_path_all={} primary_matches_f9={} edges={}",
        sums[0], sums[1], sums[2], sums[3], sums[4], sums[5], sums[6], sums[7], sums[8]
    );
    assert!(total_nodes >= 10_000);
}

// ---------------------------------------------------------------------------------------------
// Gate 2: determinism
// ---------------------------------------------------------------------------------------------

fn gate2_grid() -> Vec<(f64, f64)> {
    let mut v = Vec::with_capacity(128 * 128 + 64 * 64);
    for j in 0..128 {
        for i in 0..128 {
            v.push((f64::from(-448 + 7 * i), f64::from(-448 + 7 * j)));
        }
    }
    for j in 0..64 {
        for i in 0..64 {
            v.push((f64::from(-2000 + 61 * i), f64::from(-2000 + 61 * j)));
        }
    }
    v
}

fn hash_all(cols: &[[u32; 15]]) -> u64 {
    let mut h = FNV_OFFSET;
    for c in cols {
        fnv_words(&mut h, c);
    }
    h
}

#[test]
fn gate2_determinism() {
    assert_eq!(HYDRO_VERSION, 11);
    assert_eq!(default_hydro_params_hash(), EXPECTED_HYDRO_PARAMS_HASH);
    let grid = Arc::new(gate2_grid());
    let n = grid.len();

    // (a) forward, fresh instance, fresh thread; keep the instance for (d).
    let g = grid.clone();
    let (a, inst) = thread::spawn(move || {
        let h = KeenisHydro::new(SEED);
        let v: Vec<[u32; 15]> = g
            .iter()
            .map(|&(x, z)| h.sample_column(x, z).to_bits())
            .collect();
        (v, h)
    })
    .join()
    .unwrap();
    // (b) reversed on a fresh instance in a fresh thread.
    let g = grid.clone();
    let b = thread::spawn(move || {
        let h = KeenisHydro::new(SEED);
        let mut v = vec![[0u32; 15]; g.len()];
        for k in (0..g.len()).rev() {
            v[k] = h.sample_column(g[k].0, g[k].1).to_bits();
        }
        v
    })
    .join()
    .unwrap();
    // (c) 4 threads, interleaved, shared instance.
    let shared = Arc::new(KeenisHydro::new(SEED));
    let hs: Vec<_> = (0..4)
        .map(|t| {
            let g = grid.clone();
            let s = shared.clone();
            thread::spawn(move || {
                (t..g.len())
                    .step_by(4)
                    .map(|k| (k, s.sample_column(g[k].0, g[k].1).to_bits()))
                    .collect::<Vec<_>>()
            })
        })
        .collect();
    let mut c = vec![[0u32; 15]; n];
    for hd in hs {
        for (k, v) in hd.join().unwrap() {
            c[k] = v;
        }
    }
    // (d) forward again, warm caches, same instance as (a), on a thread that already ran
    // (a)'s columns would be a different thread; run it on the main test thread (cold TLS) and
    // again after warming it.
    let d1: Vec<[u32; 15]> = grid
        .iter()
        .map(|&(x, z)| inst.sample_column(x, z).to_bits())
        .collect();
    let d2: Vec<[u32; 15]> = grid
        .iter()
        .map(|&(x, z)| inst.sample_column(x, z).to_bits())
        .collect();

    let (ha, hb, hc, hd1, hd2) = (
        hash_all(&a),
        hash_all(&b),
        hash_all(&c),
        hash_all(&d1),
        hash_all(&d2),
    );
    eprintln!(
        "GATE gate2: columns={n} hash a={ha:#018x} b={hb:#018x} c={hc:#018x} d1={hd1:#018x} d2={hd2:#018x} golden={HYDRO_GOLDEN_HASH:#018x}"
    );
    for (name, v) in [("b", &b), ("c", &c), ("d1", &d1), ("d2", &d2)] {
        let bad = (0..n).filter(|&k| v[k] != a[k]).count();
        eprintln!("GATE gate2: run {name} differing columns vs a: {bad}");
        assert_eq!(bad, 0, "run {name} differs from forward run");
    }
    assert_eq!(ha, HYDRO_GOLDEN_HASH, "golden hash mismatch");
}

// ---------------------------------------------------------------------------------------------
// Gate 3: F9 untouched
// ---------------------------------------------------------------------------------------------

fn f9_grid_hash(f: &KeenisField) -> u64 {
    let mut h = FNV_OFFSET;
    for z in 0..256 {
        for x in 0..256 {
            let c = f.sample_column(f64::from(x), f64::from(z));
            let w = [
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
            .map(f32::to_bits);
            fnv_words(&mut h, &w);
        }
    }
    h
}

#[test]
fn gate3_f9_untouched() {
    assert_eq!(default_params_hash(), keenis_terrain::EXPECTED_PARAMS_HASH);
    assert_eq!(FORMULA_VERSION, 18);
    let h = KeenisHydro::new(SEED);
    // Hydro pass over the same grid on this thread first.
    let mut changed = 0usize;
    for z in 0..256 {
        for x in 0..256 {
            let c = h.sample_column(f64::from(x), f64::from(z));
            changed += usize::from(c.has_water());
        }
    }
    let hash = f9_grid_hash(h.field());
    eprintln!(
        "GATE gate3: F9 grid hash after hydro pass = {hash:#018x} (water cols in pass: {changed})"
    );
    assert_eq!(hash, 0x8a88_e411_3cdd_97b4);

    // Non-height base fields equal F9 bitwise on the gate-2 grid.
    let grid = gate2_grid();
    let mut bad = 0usize;
    for &(x, z) in &grid {
        let hc = h.sample_column(x, z).base;
        let fc = h.field().sample_column(x, z);
        let a = [
            hc.continents,
            hc.erosion,
            hc.ridges,
            hc.mountain,
            hc.coast,
            hc.river_distance,
            hc.river_bed,
            hc.valley_position,
        ]
        .map(f32::to_bits);
        let b = [
            fc.continents,
            fc.erosion,
            fc.ridges,
            fc.mountain,
            fc.coast,
            fc.river_distance,
            fc.river_bed,
            fc.valley_position,
        ]
        .map(f32::to_bits);
        bad += usize::from(a != b);
    }
    eprintln!(
        "GATE gate3: gate-2 grid columns={} non-height field mismatches={bad}",
        grid.len()
    );
    assert_eq!(bad, 0);
}

// ---------------------------------------------------------------------------------------------
// Big window scan (gates 4, 5b, 6)
// ---------------------------------------------------------------------------------------------

const WIN_N: i32 = 1024;
const WIN_STEP: i32 = 4;
const WIN_X0: i32 = -2048;

struct Scan {
    cols: Vec<(HydroColumn, f32)>, // hydro column, F9 height
    perched: Vec<bool>,
}

fn scan() -> &'static Scan {
    static S: OnceLock<Scan> = OnceLock::new();
    S.get_or_init(|| {
        let hs: Vec<_> = (0..4)
            .map(|t| {
                thread::spawn(move || {
                    let h = KeenisHydro::new(SEED);
                    let mut out = Vec::new();
                    for r in (t..WIN_N).step_by(4) {
                        let z = f64::from(WIN_X0 + r * WIN_STEP);
                        let mut row = Vec::with_capacity(WIN_N as usize);
                        let mut prow = Vec::with_capacity(WIN_N as usize);
                        for q in 0..WIN_N {
                            let x = f64::from(WIN_X0 + q * WIN_STEP);
                            let (c, dbg) = h.debug_column(x, z);
                            let f9 = h.field().sample_column(x, z).height;
                            row.push((c, f9));
                            prow.push(dbg.perched);
                        }
                        out.push((r, row, prow));
                    }
                    out
                })
            })
            .collect();
        let mut rows: Vec<Option<Vec<(HydroColumn, f32)>>> = vec![None; WIN_N as usize];
        let mut prows: Vec<Option<Vec<bool>>> = vec![None; WIN_N as usize];
        for hd in hs {
            for (r, row, prow) in hd.join().unwrap() {
                rows[r as usize] = Some(row);
                prows[r as usize] = Some(prow);
            }
        }
        Scan {
            cols: rows.into_iter().flat_map(|r| r.unwrap()).collect(),
            perched: prows.into_iter().flat_map(|r| r.unwrap()).collect(),
        }
    })
}

fn bank_of(c: &HydroColumn) -> f32 {
    if c.river_is_lake {
        1.6 * c.river_half_width
    } else {
        2.4 * c.river_half_width
    }
}

#[test]
fn gate4_outside_corridor() {
    let s = scan();
    let n = s.cols.len();
    let (mut changed, mut by_corr, mut gully_only, mut bad) = (0usize, 0usize, 0usize, 0usize);
    let (mut water, mut lake, mut split, mut land, mut land_water) =
        (0usize, 0usize, 0usize, 0usize, 0usize);
    let mut gully_elig = 0usize;
    let mut block = [[0usize; 8]; 8];
    let mut examples = Vec::new();
    for (idx, (c, f9)) in s.cols.iter().enumerate() {
        let q = idx % WIN_N as usize;
        let r = idx / WIN_N as usize;
        let ch = c.base.height.to_bits() != f9.to_bits();
        let corridor = c.river_level != NO_LEVEL && c.river_distance < bank_of(c) + 2.0;
        let gully = c.base.mountain > 0.04;
        if ch {
            changed += 1;
            block[r * WIN_STEP as usize / 512][q * WIN_STEP as usize / 512] += 1;
            if corridor {
                by_corr += 1;
            } else if gully {
                gully_only += 1;
            } else {
                bad += 1;
                if examples.len() < 8 {
                    examples.push((
                        WIN_X0 + q as i32 * WIN_STEP,
                        WIN_X0 + r as i32 * WIN_STEP,
                        c.base.height,
                        *f9,
                    ));
                }
            }
        }
        gully_elig += usize::from(gully);
        water += usize::from(c.has_water());
        lake += usize::from(c.has_water() && c.river_is_lake);
        split += usize::from(c.has_water() && c.river_is_split);
        if *f9 >= SEA_LEVEL as f32 {
            land += 1;
            land_water += usize::from(c.has_water());
        }
    }
    let p = |v: usize| 100.0 * v as f64 / n as f64;
    eprintln!(
        "GATE gate4: columns={n} changed={changed} ({:.3}%) by_corridor={by_corr} ({:.3}%) gully_only={gully_only} ({:.3}%) unexplained={bad}",
        p(changed),
        p(by_corr),
        p(gully_only)
    );
    eprintln!(
        "GATE gate4: gully_eligible={gully_elig} ({:.3}%) water={water} ({:.3}%) lake_water={lake} ({:.3}%) split_water={split} ({:.3}%)",
        p(gully_elig),
        p(water),
        p(lake),
        p(split)
    );
    eprintln!(
        "GATE gate4: land={land} ({:.2}%) water_fraction_of_land={:.4}%",
        p(land),
        100.0 * land_water as f64 / land.max(1) as f64
    );
    eprintln!(
        "GATE gate4: changed fraction per 512x512 block (rows z from -2048, cols x from -2048), percent:"
    );
    for row in &block {
        let line: Vec<String> = row
            .iter()
            .map(|&v| format!("{:6.2}", 100.0 * v as f64 / (128.0 * 128.0)))
            .collect();
        eprintln!("GATE gate4:   {}", line.join(" "));
    }
    eprintln!("GATE gate4: unexplained examples (x,z,hydro_h,f9_h): {examples:?}");
    assert_eq!(
        bad, 0,
        "changed columns outside corridor and not gully-eligible"
    );
}

// ---------------------------------------------------------------------------------------------
// Gate 5
// ---------------------------------------------------------------------------------------------

#[test]
fn gate5_flux_sea_lakes() {
    // (a) share sums over outgoing edges.
    let h = KeenisHydro::new(SEED);
    let mut nodes = 0usize;
    let mut max_err = 0.0f64;
    let mut multi = 0usize;
    for (level, i, j) in windows() {
        let edges = h.network_edges(level, i, j);
        let mut sum: HashMap<(i32, i32), (f64, usize)> = HashMap::new();
        for e in &edges {
            let s = sum.entry(e.from).or_insert((0.0, 0));
            s.0 += e.share;
            s.1 += 1;
        }
        for (_, (s, k)) in sum {
            nodes += 1;
            multi += usize::from(k > 1);
            max_err = max_err.max((s - 1.0).abs());
        }
    }
    eprintln!(
        "GATE gate5a: nodes with edges={nodes} split nodes={multi} max |sum(share)-1|={max_err:e}"
    );
    assert!(max_err <= 1e-12);

    // (b) water >= sea level for non-lake water over the gate-4 window (full 1M columns).
    let s = scan();
    let mut checked = 0usize;
    let mut low = 0usize;
    let mut minw = f32::INFINITY;
    for (c, _) in &s.cols {
        if c.has_water() && !c.river_is_lake {
            checked += 1;
            minw = minw.min(c.river_water_y);
            low += usize::from(c.river_water_y < 63.0);
        }
    }
    eprintln!(
        "GATE gate5b: river (non-lake) water columns={checked} below 63.0: {low} min water y={minw}"
    );
    assert_eq!(low, 0);

    // (c) lakes flat. The lattice lives in warped, origin-offset space (node positions are
    // thousands of blocks from the world position of the lake), so a lake cannot be located from
    // its node position. Instead: every lake-water column of the gate-4 window is grouped into
    // 8-connected components of equal (level, radius); each component is one lake (or a clipped
    // part of one) and must have a single water value, equal to `level_y as f32` of some lake of
    // that level and radius in the lake-node windows (L0 radii are nearly unique; L1/L2 share one
    // capped radius, so there the component-flat check carries the weight). Where exactly one
    // lake of that level and radius exists, its level is required.
    // The gate-4 window sits about (+34700, -1900) blocks away in node space, so use wider
    // lake-node windows there than the gate-1 ones (L1 spacing 1150, L2 spacing 400).
    let lake_windows = [
        (0u8, -20..=19, -20..=19),
        (1, -5..=70, -25..=25),
        (2, 40..=140, -40..=40),
    ];
    let mut lakes = Vec::new();
    for (level, i, j) in lake_windows {
        for l in h.lake_nodes(level, i, j) {
            lakes.push((level, l));
        }
    }
    let n = WIN_N as usize;
    let is_lake = |k: usize| s.cols[k].0.river_is_lake && s.cols[k].0.has_water();
    let mut comp = vec![u32::MAX; s.cols.len()];
    let mut ncomp = 0usize;
    let (mut cols_checked, mut flat_bad, mut level_bad, mut unique_checked) =
        (0usize, 0usize, 0usize, 0usize);
    let mut bad_examples = Vec::new();
    let mut comps_per_level = [0usize; 3];
    let mut max_comp = 0usize;
    for start in 0..s.cols.len() {
        if !is_lake(start) || comp[start] != u32::MAX {
            continue;
        }
        let key = (
            s.cols[start].0.river_level,
            s.cols[start].0.river_half_width.to_bits(),
        );
        let id = ncomp as u32;
        ncomp += 1;
        comp[start] = id;
        let mut stack = vec![start];
        let mut members = 0usize;
        let mut bad_here = false;
        let water0 = s.cols[start].0.river_water_y.to_bits();
        while let Some(k) = stack.pop() {
            members += 1;
            if s.cols[k].0.river_water_y.to_bits() != water0 {
                flat_bad += 1;
                bad_here = true;
            }
            let (q, r) = ((k % n) as i32, (k / n) as i32);
            for dr in -1..=1 {
                for dq in -1..=1 {
                    let (q2, r2) = (q + dq, r + dr);
                    if q2 < 0 || r2 < 0 || q2 >= WIN_N || r2 >= WIN_N {
                        continue;
                    }
                    let k2 = r2 as usize * n + q2 as usize;
                    if comp[k2] == u32::MAX
                        && is_lake(k2)
                        && (
                            s.cols[k2].0.river_level,
                            s.cols[k2].0.river_half_width.to_bits(),
                        ) == key
                    {
                        comp[k2] = id;
                        stack.push(k2);
                    }
                }
            }
        }
        cols_checked += members;
        max_comp = max_comp.max(members);
        comps_per_level[key.0 as usize] += 1;
        let cands: Vec<_> = lakes
            .iter()
            .filter(|(lv, l)| *lv == key.0 && (l.radius as f32).to_bits() == key.1)
            .collect();
        let ok = cands
            .iter()
            .any(|(_, l)| (l.level_y as f32).to_bits() == water0);
        if cands.len() == 1 {
            unique_checked += members;
        }
        if !ok || bad_here {
            level_bad += usize::from(!ok);
            if bad_examples.len() < 8 {
                bad_examples.push((
                    key.0,
                    f32::from_bits(key.1),
                    f32::from_bits(water0),
                    members,
                    cands.len(),
                ));
            }
        }
    }
    eprintln!(
        "GATE gate5c: lakes in lake-node windows (seed {SEED})={} lake components in gate-4 window={ncomp} (L0={} L1={} L2={}) lake columns checked={cols_checked} (largest component {max_comp}) columns in unique-candidate components={unique_checked} non-flat columns={flat_bad} components with no matching lake level={level_bad}",
        lakes.len(),
        comps_per_level[0],
        comps_per_level[1],
        comps_per_level[2]
    );
    eprintln!("GATE gate5c: examples (level,radius,water,members,candidates): {bad_examples:?}");
    assert_eq!(flat_bad, 0);
    assert_eq!(level_bad, 0);
    assert!(cols_checked > 0);
}

// ---------------------------------------------------------------------------------------------
// Gate 6
// ---------------------------------------------------------------------------------------------

#[test]
fn gate6_water_containment() {
    let s = scan();
    let (mut water, mut not_below) = (0usize, 0usize);
    let (mut inside, mut inside_nowater, mut inside_notbelow) = (0usize, 0usize, 0usize);
    let mut ex = Vec::new();
    let mut ex2 = Vec::new();
    let mut rim_ulp = 0usize;
    let mut perched = 0usize;
    for (idx, (c, f9)) in s.cols.iter().enumerate() {
        let x = WIN_X0 + (idx % WIN_N as usize) as i32 * WIN_STEP;
        let z = WIN_X0 + (idx / WIN_N as usize) as i32 * WIN_STEP;
        if c.has_water() {
            water += 1;
            if c.base.height >= c.river_water_y {
                not_below += 1;
                if ex.len() < 8 {
                    ex.push((x, z, c.base.height, c.river_water_y));
                }
            }
        }
        if c.river_level != NO_LEVEL
            && c.river_distance < c.river_half_width
            && *f9 >= SEA_LEVEL as f32
        {
            inside += 1;
            if s.perched[idx] {
                perched += 1;
            } else if !c.has_water() {
                inside_nowater += 1;
                if ex2.len() < 8 {
                    ex2.push((
                        x,
                        z,
                        c.base.height,
                        *f9,
                        c.river_distance,
                        c.river_half_width,
                        c.river_level,
                    ));
                }
            } else if c.base.height >= c.river_water_y {
                inside_notbelow += 1;
                if c.base.height.to_bits() == c.river_water_y.to_bits() + 1 {
                    rim_ulp += 1;
                }
            }
        }
    }
    eprintln!(
        "GATE gate6: window columns={} water columns={water} height>=water={not_below}",
        s.cols.len()
    );
    eprintln!(
        "GATE gate6: inside-channel land columns (d<half_width, F9 h>=63)={inside} perched={perched} unperched without water={inside_nowater} water but height>=water={inside_notbelow} (1-ulp rim cases among them={rim_ulp})"
    );
    eprintln!("GATE gate6: examples water: {ex:?}");
    eprintln!("GATE gate6: examples no-water (x,z,h,f9h,d,hw,level): {ex2:?}");
    assert_eq!(not_below, 0);
    assert_eq!(inside_nowater + inside_notbelow, 0);
}

// ---------------------------------------------------------------------------------------------
// Gate 7: mouths on the server's sea line
// ---------------------------------------------------------------------------------------------

/// Every drawn mouth is the crossing of F9 ground height `SHORE_LEVEL` (62, the server's sea
/// line: Pumpkin plans no column whose natural top is below 62): the ground 2 blocks landward is
/// at least 62 and the ground 2 blocks seaward is below it. At hydro v5 every mouth sat on 63,
/// so on flat coasts the river stopped on the dry 62-high shelf and the delta threads closed into
/// a ring around its end (gallery 2026-12-07, stills 11-13, world seed 1375076194846733617).
#[test]
fn gate7_mouths_on_the_server_sea_line() {
    let gallery = keenis_terrain::seeds::terrain_seed(1_375_076_194_846_733_617);
    for (name, seed) in [("42069", SEED), ("gallery", gallery)] {
        let h = KeenisHydro::new(seed);
        let f = h.field();
        let mouths = h.mouths_in_rect(-6144.0, -6144.0, 6144.0, 6144.0);
        let ground = |x: f64, z: f64| f64::from(f.sample_column(x, z).height);
        let bad: Vec<_> = mouths
            .iter()
            .filter(|m| {
                ground(m.x - 2.0 * m.dx, m.z - 2.0 * m.dz) < SHORE_LEVEL
                    || ground(m.x + 2.0 * m.dx, m.z + 2.0 * m.dz) >= SHORE_LEVEL
            })
            .map(|m| (m.x, m.z, m.level))
            .collect();
        println!(
            "GATE gate7 {name}: mouths {} off the sea line {}",
            mouths.len(),
            bad.len()
        );
        assert!(mouths.len() >= 10, "{name}: only {} mouths", mouths.len());
        assert!(bad.is_empty(), "{name}: mouths off the sea line: {bad:?}");
    }
    // Still 12: the main river of the deltaA window reaches the water at x ~1884, not the shelf
    // edge at x ~2028 where v5 clipped it.
    let h = KeenisHydro::new(gallery);
    let m: Vec<_> = h
        .mouths_in_rect(1792.0, 4608.0, 2304.0, 5120.0)
        .into_iter()
        .filter(|m| m.level == 0)
        .collect();
    assert_eq!(m.len(), 1);
    assert!(
        m[0].x < 1900.0 && (m[0].z - 4805.0).abs() < 20.0,
        "deltaA mouth at ({}, {})",
        m[0].x,
        m[0].z
    );
}
