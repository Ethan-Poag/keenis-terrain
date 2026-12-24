use super::*;

use keenis_terrain::{KeenisErosion, KeenisHydro};

const SEEDS: [u64; 3] = [1, 0x5eed_1234, 0xdead_beef_cafe];

/// Cell size the scan sizes below were chosen for (the 8fa07d5c lattice).
const SCAN_CELL: f64 = 288.0;

/// Cells in a square spiral around `(0, 0)`, so a scan stays near the origin, covering about the
/// area of `n` cells of [`SCAN_CELL`] blocks (the same world area whatever [`CELL`] is).
fn spiral(n: usize) -> Vec<(i32, i32)> {
    let n = (n as f64 * (SCAN_CELL / f64::from(CELL)).powi(2)).ceil() as usize;
    let mut out = vec![(0, 0)];
    let (mut x, mut z) = (0i32, 0i32);
    let mut leg = 1;
    'outer: loop {
        for (dx, dz, len) in [(1, 0, leg), (0, 1, leg), (-1, 0, leg + 1), (0, -1, leg + 1)] {
            for _ in 0..len {
                x += dx;
                z += dz;
                out.push((x, z));
                if out.len() >= n {
                    break 'outer;
                }
            }
        }
        leg += 2;
    }
    out
}

type Found = ((i32, i32), Layout, Arc<[Island]>);

/// The kept (accepted and not displaced by an overlap) layout of a cell, if any.
fn accepted_at(isl: &Islands, cell: (i32, i32)) -> Option<Found> {
    let c = isl.kept(cell)?;
    Some((cell, c.layout.clone(), c.islands.clone()))
}

/// The first `want` accepted clusters of a world, with their accepted (tapered) layouts.
fn accepted(isl: &Islands, want: usize) -> Vec<Found> {
    let mut out = Vec::new();
    for cell in spiral(4000) {
        if let Some(found) = accepted_at(isl, cell) {
            out.push(found);
            if out.len() >= want {
                return out;
            }
        }
    }
    panic!("only {} accepted clusters found", out.len());
}

/// The first `want` accepted clusters of a world that were tapered (clearance below `D_FULL`).
fn tapered_clusters(isl: &Islands, want: usize) -> Vec<Found> {
    let mut out = Vec::new();
    for cell in spiral(4000) {
        let Some(found) = accepted_at(isl, cell) else {
            continue;
        };
        if isl.clearance(found.1.cx, found.1.cz) < D_FULL {
            out.push(found);
            if out.len() >= want {
                return out;
            }
        }
    }
    panic!("only {} tapered clusters found", out.len());
}

/// Every column of an island at `stride`, with its shape.
fn island_columns(isl: &Islands, i: &Island, stride: usize) -> Vec<(i32, i32, IslandColumn)> {
    let r = i.reach().ceil() as i32 + 1;
    let (cx, cz) = (i.cx.floor() as i32, i.cz.floor() as i32);
    let mut out = Vec::new();
    for z in (cz - r..=cz + r).step_by(stride) {
        for x in (cx - r..=cx + r).step_by(stride) {
            if let Some(c) = i.column(isl.seed, x, z) {
                out.push((x, z, c));
            }
        }
    }
    out
}

/// The `want` kept clusters of a world nearest the coast (clearance below `BINS[0]`).
fn fringe_clusters(isl: &Islands, want: usize) -> Vec<Found> {
    let mut out: Vec<(f64, Found)> = Vec::new();
    for cell in spiral(4000) {
        let Some(found) = accepted_at(isl, cell) else {
            continue;
        };
        let d = isl.clearance(found.1.cx, found.1.cz);
        if d < BINS[0] {
            out.push((d, found));
        }
    }
    assert!(
        out.len() >= want,
        "only {} fringe clusters found",
        out.len()
    );
    out.sort_by(|a, b| a.0.total_cmp(&b.0));
    out.into_iter().take(want).map(|(_, f)| f).collect()
}

/// Whether any lattice point within `extent + BUFFER` of the cluster centre asks for the fine
/// footprint check (coastal-geometry band or hydro features).
fn fine_checked(isl: &Islands, layout: &Layout) -> bool {
    let r = layout.extent + BUFFER;
    let l = f64::from(LATTICE);
    let lo = |c: f64| ((c - r) / l).floor() as i32;
    let hi = |c: f64| ((c + r) / l).ceil() as i32;
    (lo(layout.cz)..=hi(layout.cz)).any(|j| {
        (lo(layout.cx)..=hi(layout.cx)).any(|i| {
            let (dx, dz) = (
                f64::from(i * LATTICE) - layout.cx,
                f64::from(j * LATTICE) - layout.cz,
            );
            dx * dx + dz * dz <= r * r && isl.open_point(i, j).1
        })
    })
}

/// Up to `want` kept clusters near stacks and islets (fine-checked, with field ground above
/// `Y 40` on the lattice within 200 blocks) and up to `want` with hydro features within 200
/// blocks of their islands (river mouths).
fn stack_and_river_clusters(isl: &Islands, want: usize) -> (Vec<Found>, Vec<Found>) {
    let (mut stacks, mut rivers) = (Vec::new(), Vec::new());
    for cell in spiral(4000) {
        if stacks.len() >= want && rivers.len() >= want {
            break;
        }
        let Some(found) = accepted_at(isl, cell) else {
            continue;
        };
        let layout = &found.1;
        if !fine_checked(isl, layout) {
            continue;
        }
        let [x0, z0, x1, z1] = layout.bbox;
        if rivers.len() < want
            && isl.hydro.hydro_v21().has_any_feature_in_box(
                x0 as i32 - 200,
                z0 as i32 - 200,
                x1 as i32 + 200,
                z1 as i32 + 200,
            )
        {
            rivers.push(found);
            continue;
        }
        if stacks.len() < want && isl.clearance(layout.cx, layout.cz) < layout.extent + 200.0 {
            stacks.push(found);
        }
    }
    (stacks, rivers)
}

#[test]
fn clusters_float_strictly_over_open_ocean() {
    for seed in SEEDS {
        let isl = Islands::new(seed);
        let ts = keenis_terrain::seeds::terrain_seed(seed);
        let hydro = KeenisHydro::shared(ts);
        let erosion = KeenisErosion::shared(ts);
        let mut violations = Vec::new();
        let (mut checked, mut highest, mut coast) = (0usize, f32::MIN, 0.0f32);
        let mut check = |x: i32, z: i32| {
            let hc = hydro.sample_column_coarse_surface_only(f64::from(x), f64::from(z));
            let h = hc.base.height + erosion.delta_h_at_with_hydro(x, z, &hc);
            let col = isl.field.sample_column(f64::from(x), f64::from(z));
            checked += 1;
            highest = highest.max(h).max(col.height);
            coast = coast.max(col.coast);
            // Strictly over the sea: no land, beach, cliff, stack, islet, bar, levee or delta
            // (the eroded hydro surface and the field are both below the sea surface), and no
            // river or lake water above the sea. The shallow shelf is allowed.
            // (`river_water_y` is NaN without water; a channel running out to sea has its
            // surface at the sea surface, `SEA_TOP + 1`, which is still the sea.)
            let inland_water = hc.has_water() && hc.river_water_y > (SEA_TOP + 1) as f32;
            if inland_water || h >= SEA_TOP as f32 || col.height >= SEA_TOP as f32 {
                violations.push((x, z, h, col.height, col.coast, hc.river_water_y));
            }
        };
        // The first clusters near the origin, coastal (tapered) ones, the fringe clusters
        // nearest the coast, and clusters by sea stacks and islets and by river mouths.
        let mut found = accepted(&isl, 6);
        found.extend(tapered_clusters(&isl, 6));
        found.extend(fringe_clusters(&isl, 12));
        let (stacks, rivers) = stack_and_river_clusters(&isl, 6);
        let (n_stacks, n_rivers) = (stacks.len(), rivers.len());
        found.extend(stacks);
        found.extend(rivers);
        let mut columns = 0usize;
        for (_, _, islands) in found {
            // Every island column (stride 1).
            for i in islands.iter() {
                for (x, z, _) in island_columns(&isl, i, 1) {
                    columns += 1;
                    check(x, z);
                }
            }
            // A ring around every island, halfway through the open-ocean buffer (inside the
            // fine check's shore margin), about every 8 blocks.
            for i in islands.iter() {
                let r = i.reach() + 0.5 * BUFFER;
                let steps = (2.0 * std::f64::consts::PI * r / 8.0) as i32;
                for k in 0..steps {
                    let a = f64::from(k) / f64::from(steps) * std::f64::consts::TAU;
                    check(
                        (i.cx + r * a.cos()).floor() as i32,
                        (i.cz + r * a.sin()).floor() as i32,
                    );
                }
            }
        }
        println!(
            "seed {seed}: {checked} columns under and around islands ({columns} island columns, \
             {n_stacks} clusters by stacks/islets, {n_rivers} by river mouths), highest ground \
             {highest:.1}, largest coast factor {coast:.2}"
        );
        assert!(
            checked > 10_000 && n_stacks > 0,
            "seed {seed}: only {checked} columns checked, {n_stacks} by stacks"
        );
        assert!(
            violations.is_empty(),
            "seed {seed}: {} of {checked} columns not over open ocean, e.g. {:?}",
            violations.len(),
            &violations[..violations.len().min(8)]
        );
    }
}

#[test]
fn altitude_is_right_skewed_around_y500() {
    // The inverse CDF: ends, mode and monotonicity.
    assert_eq!(primary_level(0.0), LEVEL_MIN);
    let f = (LEVEL_MODE - LEVEL_MIN) / (LEVEL_MAX - LEVEL_MIN);
    assert!((primary_level(f) - LEVEL_MODE).abs() < 1e-9);
    assert!(primary_level(1.0 - 1e-9) <= LEVEL_MAX);
    let mut last = 0.0;
    for k in 0..1000 {
        let l = primary_level(f64::from(k) / 1000.0);
        assert!(l >= last, "not monotone at {k}");
        last = l;
    }

    // Neighbouring 100-block bins around the mode differ by only ~1.5% of the mass, so the
    // modal bin needs a large sample: hash-only layouts of three seeds.
    let mut bins = [0usize; 16];
    let (mut n, mut high, mut sum, mut max) = (0usize, 0usize, 0.0f64, 0.0f64);
    let mut rendered = 0usize;
    let cells = spiral(12_000);
    for seed in SEEDS {
        let isl = Islands::new(seed);
        for &cell in &cells {
            let Some(layout) = isl.layout(cell) else {
                continue;
            };
            let p = &layout.islands[0];
            assert!(p.primary);
            let t = p.level;
            assert!((LEVEL_MIN..=LEVEL_MAX).contains(&t), "level {t}");
            assert!(layout.islands.iter().all(|i| i.level >= LEVEL_MIN));
            bins[(t / 100.0) as usize] += 1;
            high += usize::from(t > 1200.0);
            sum += t;
            max = max.max(t);
            n += 1;
            // Rendered bounds on a subset of shapes plus every high one (shape only, no ocean
            // check needed): nothing above `MAX_TOP = 1600`, nothing below `MIN_BOTTOM`.
            if rendered < 300 || t > 1450.0 {
                rendered += 1;
                for i in &layout.islands {
                    for (_, _, c) in island_columns(&isl, i, 3) {
                        assert!(c.top <= MAX_TOP, "top {} > {MAX_TOP}", c.top);
                        assert!(c.bottom >= MIN_BOTTOM, "bottom {} < {MIN_BOTTOM}", c.bottom);
                        assert!(c.top - c.bottom >= 3);
                    }
                }
            }
        }
    }
    assert!(n >= 10_000, "only {n} primaries");
    let mode = (0..bins.len()).max_by_key(|&b| bins[b]).unwrap();
    assert!(
        (4..=5).contains(&mode),
        "modal bin {}..{}: {bins:?}",
        mode * 100,
        mode * 100 + 100
    );
    let tail = high as f64 / n as f64;
    assert!(
        (0.02..0.10).contains(&tail),
        "{:.1}% above 1200",
        100.0 * tail
    );
    // Right-skewed: the mean sits well above the mode, and the tail reaches high.
    let mean = sum / n as f64;
    assert!(mean > 650.0, "mean level {mean}");
    assert!(max > 1350.0, "highest level {max}");
    assert_eq!(MAX_TOP, 1600);
}

#[test]
fn island_bottoms_leave_an_air_gap_over_the_sea() {
    let isl = Islands::new(SEEDS[1]);
    let mut n = 0usize;
    for (_, _, islands) in accepted(&isl, 6) {
        for i in islands.iter() {
            let (cx, cz) = (i.cx.floor() as i32, i.cz.floor() as i32);
            assert!(isl.column(cx, cz).is_some(), "island centre not solid");
            for (x, z, c) in island_columns(&isl, i, 1) {
                let got = isl.column(x, z).unwrap();
                assert!(!got.fall);
                if got.water_top.is_some() {
                    // A pond column: the top moves down to the bed, which stays 3 thick.
                    assert!(got.top - got.bottom >= 3);
                    assert!(got.top <= c.top && got.bottom == c.bottom && got.style == c.style);
                } else {
                    assert_eq!(got, c);
                }
                assert!(
                    c.bottom >= SEA_TOP + 40 && c.bottom >= 102,
                    "bottom {}",
                    c.bottom
                );
                assert!(c.top - c.bottom >= 3);
                assert!(c.top <= MAX_TOP);
                n += 1;
            }
        }
    }
    assert!(n > 10_000, "only {n} columns");
}

#[test]
fn islands_are_deterministic_and_seed_dependent() {
    let a = Islands::new(SEEDS[2]);
    let b = Islands::new(SEEDS[2]);
    let found = accepted(&a, 3);
    // Query `b` in reverse order, chunk by chunk from the far side: no order dependence.
    for (cell, layout, islands) in found.iter().rev() {
        assert_eq!(
            accepted_at(&b, *cell).map(|(_, l, i)| (l.islands, i)),
            Some((layout.islands.clone(), islands.clone()))
        );
        let [x0, z0, x1, z1] = layout.bbox;
        for z in (z0.floor() as i32..=z1.ceil() as i32).rev().step_by(2) {
            for x in (x0.floor() as i32..=x1.ceil() as i32).rev().step_by(2) {
                assert_eq!(a.column(x, z), b.column(x, z), "({x}, {z})");
                assert_eq!(a.style_near(x, z), b.style_near(x, z), "({x}, {z})");
            }
        }
    }
    let c = Islands::new(SEEDS[0]);
    let cells = spiral(64);
    let la: Vec<_> = cells
        .iter()
        .map(|&k| a.layout(k).map(|l| l.islands))
        .collect();
    let lc: Vec<_> = cells
        .iter()
        .map(|&k| c.layout(k).map(|l| l.islands))
        .collect();
    assert_ne!(la, lc);
    let (_, layout, _) = &found[0];
    let (x, z) = (layout.cx.floor() as i32, layout.cz.floor() as i32);
    assert_ne!(a.column(x, z), c.column(x, z));
}

/// The per-column [`Islands::column`] as it was before the shared chunk cluster lists: a fresh
/// cluster list of the column's chunk, first column in priority order.
fn column_reference(isl: &Islands, x: i32, z: i32) -> Option<IslandColumn> {
    isl.chunk_clusters(x.div_euclid(16), z.div_euclid(16))
        .iter()
        .find_map(|c| write::cluster_column(isl.seed, c, x, z))
        .map(|(_, c)| c)
}

/// The per-column [`Islands::style_near`] as it was before batching: one cell scan per column.
fn style_near_reference(isl: &Islands, x: i32, z: i32) -> Option<IslandStyle> {
    let (px, pz) = (f64::from(x) + 0.5, f64::from(z) + 0.5);
    let mut near = Vec::new();
    for cell in Islands::cells_around(px, pz, px, pz) {
        let cand = isl.candidate(cell);
        let Some(layout) = &cand.layout else {
            continue;
        };
        let (dx, dz) = (px - layout.cx, pz - layout.cz);
        let r = NEAR_RHO * layout.extent;
        if dx * dx + dz * dz >= r * r {
            continue;
        }
        if let Some(c) = isl.kept(cell) {
            near.push(c);
        }
    }
    isl.by_priority(&mut near);
    let within = |limit: f64| {
        near.iter().find_map(|c| {
            c.islands
                .iter()
                .find(|i| i.rho(isl.seed, x, z) < limit)
                .map(|i| i.style)
        })
    };
    within(1.0).or_else(|| within(NEAR_RHO))
}

#[test]
fn chunk_columns_match_per_column_queries() {
    for seed in SEEDS {
        let isl = Islands::new(seed);
        let mut found = accepted(&isl, 2);
        found.extend(tapered_clusters(&isl, 1));
        // Every chunk the clusters touch, plus a ring of chunks around them.
        let mut chunks = std::collections::BTreeSet::new();
        for (_, layout, _) in &found {
            let [x0, z0, x1, z1] = layout.bbox;
            let c = |v: f64| (v.floor() as i32).div_euclid(16);
            for cz in c(z0) - 1..=c(z1) + 1 {
                for cx in c(x0) - 1..=c(x1) + 1 {
                    chunks.insert((cx, cz));
                }
            }
        }
        let chunks: Vec<(i32, i32)> = chunks.into_iter().collect();
        let reference = Islands::new(seed);
        let (mut solid, mut styled, mut rim) = (0usize, 0usize, 0usize);
        let mut grids = Vec::with_capacity(chunks.len());
        for &(cx, cz) in &chunks {
            let grid = isl.chunk_columns(cx, cz);
            let quarts = isl.style_near_quarts(cx, cz);
            for (gz, row) in grid.iter().enumerate() {
                for (gx, got) in row.iter().enumerate() {
                    let (x, z) = (cx * 16 + gx as i32 - 1, cz * 16 + gz as i32 - 1);
                    let want = column_reference(&reference, x, z);
                    assert_eq!(*got, want, "seed {seed} chunk ({cx}, {cz}) ({x}, {z})");
                    assert_eq!(isl.column(x, z), want, "seed {seed} ({x}, {z})");
                    solid += usize::from(want.is_some());
                }
            }
            for (k, got) in quarts.iter().enumerate() {
                let (x, z) = (cx * 16 + 4 * (k % 4) as i32, cz * 16 + 4 * (k / 4) as i32);
                let want = style_near_reference(&reference, x, z);
                assert_eq!(*got, want, "seed {seed} quart ({x}, {z})");
                assert_eq!(isl.style_near(x, z), want, "seed {seed} ({x}, {z})");
                styled += usize::from(want.is_some());
                rim += usize::from(want.is_some() && column_reference(&reference, x, z).is_none());
            }
            // Off-quart columns of the single-point query too.
            for (x, z) in [(cx * 16 + 3, cz * 16 + 7), (cx * 16 + 13, cz * 16 + 10)] {
                assert_eq!(
                    isl.style_near(x, z),
                    style_near_reference(&reference, x, z),
                    "seed {seed} ({x}, {z})"
                );
            }
            grids.push((grid, quarts));
        }
        assert!(solid > 1000, "seed {seed}: {solid} columns");
        assert!(styled > 50 && rim > 0, "seed {seed}: {styled} styled quarts, {rim} on rims");

        // Tiny caches (constant eviction), cold, from two threads in opposite orders: the same
        // grids and quart styles.
        let small = Islands::with_cache_capacity(seed, 2, 2);
        std::thread::scope(|s| {
            for rev in [false, true] {
                let (small, chunks, grids) = (&small, &chunks, &grids);
                s.spawn(move || {
                    let order: Vec<usize> = if rev {
                        (0..chunks.len()).rev().collect()
                    } else {
                        (0..chunks.len()).collect()
                    };
                    for k in order {
                        let (cx, cz) = chunks[k];
                        let (grid, quarts) = &grids[k];
                        let at = format!("seed {seed} ({cx}, {cz})");
                        assert_eq!(&small.chunk_columns(cx, cz), grid, "{at}");
                        assert_eq!(&small.style_near_quarts(cx, cz), quarts, "{at}");
                    }
                });
            }
        });
        assert!(small.cache.len() <= cache::SHARDS * 2);
        assert!(small.open.len() <= cache::SHARDS * 2);
    }
}

#[test]
fn clusters_stay_within_their_candidates_reach_and_queries_find_every_island() {
    // The neighbourhood constants hold the documented bounds.
    assert!(JITTER < f64::from(CELL) / 2.0);
    assert!(
        f64::from((CONFLICT_CELLS + 1) * CELL) - 2.0 * JITTER > 2.0 * CLUSTER_MAX_R + GAP,
        "candidates {} cells apart could still conflict",
        CONFLICT_CELLS + 1
    );

    let isl = Islands::new(SEEDS[0]);
    // Hash-only layouts: the centre stays inside its own cell, and every outline and the
    // `style_near` rim stay within `CELL_REACH` of the cell centre, which is what the queries
    // scan for.
    let (mut n, mut tapered) = (0, 0);
    for cell in spiral(3000) {
        let Some(layout) = isl.layout(cell) else {
            continue;
        };
        n += 1;
        assert!(layout.extent <= CLUSTER_MAX_R, "extent {}", layout.extent);
        let (mx, mz) = (
            f64::from(cell.0 * CELL + CELL / 2),
            f64::from(cell.1 * CELL + CELL / 2),
        );
        assert!((layout.cx - mx).abs() <= JITTER && (layout.cz - mz).abs() <= JITTER);
        let [bx0, bz0, bx1, bz1] = layout.bbox;
        let near = NEAR_RHO * layout.extent;
        for (lo, hi, m) in [(bx0, bx1, mx), (bz0, bz1, mz)] {
            // The box holds the outlines plus the decoration reach just outside them.
            let r = JITTER + CLUSTER_MAX_R + DECOR_REACH;
            assert!(lo >= m - r && hi <= m + r);
        }
        assert!((layout.cx - mx).abs() + near <= CELL_REACH);
        assert!((layout.cz - mz).abs() + near <= CELL_REACH);
        // Every block the cluster or its rim can touch lists this cell.
        for (x, z) in [
            (layout.cx - near, layout.cz - near),
            (layout.cx + near, layout.cz + near),
            (layout.cx - near, layout.cz + near),
            (layout.cx + near, layout.cz - near),
        ] {
            let (x, z) = (x.floor(), z.floor());
            assert!(
                Islands::cells_around(x, z, x + 1.0, z + 1.0).any(|c| c == cell),
                "{cell:?} not scanned from ({x}, {z})"
            );
            let (cx, cz) = ((x as i32).div_euclid(16), (z as i32).div_euclid(16));
            let (x0, z0) = (f64::from(cx * 16), f64::from(cz * 16));
            assert!(Islands::cells_around(x0, z0, x0 + 16.0, z0 + 16.0).any(|c| c == cell));
        }
        assert!((1..=5).contains(&layout.islands.len()));
        assert_no_overlap(&layout.islands);
        // The kept (possibly tapered) cluster only shrinks towards the same centre: it stays
        // inside the hash-only box `chunk()` pre-rejects with, and its outlines never overlap.
        if let Some((_, acc, islands)) = accepted_at(&isl, cell) {
            tapered += usize::from(acc.islands != layout.islands);
            assert_eq!(&acc.islands[..], &islands[..]);
            assert_eq!((acc.cx, acc.cz), (layout.cx, layout.cz));
            assert!(acc.extent <= layout.extent, "{cell:?}");
            let [ax0, az0, ax1, az1] = acc.bbox;
            assert!(
                ax0 >= bx0 && az0 >= bz0 && ax1 <= bx1 && az1 <= bz1,
                "{cell:?}"
            );
            assert!(acc.islands[0].primary && acc.islands[0].radius >= MIN_PRIMARY_R);
            assert!(acc.islands[1..].iter().all(|i| i.radius >= MIN_SAT_R));
            assert_no_overlap(&acc.islands);
        }
    }
    assert!(n > 1000, "only {n} candidates");
    assert!(tapered > 0, "no tapered cluster");

    // Queries find every island of the first kept clusters: `column()` at every outline column,
    // `chunk()` hands the island out, `style_near()` reports its style. A chunk `chunk()`
    // rejects has no columns.
    for (_, layout, islands) in accepted(&isl, 6) {
        for i in islands.iter() {
            for (x, z, c) in island_columns(&isl, i, 2) {
                let got = isl
                    .column(x, z)
                    .unwrap_or_else(|| panic!("({x}, {z}) not found"));
                assert_eq!((got.style, got.bottom), (c.style, c.bottom), "({x}, {z})");
                let chunk = isl.chunk(x.div_euclid(16), z.div_euclid(16)).unwrap();
                assert!(chunk.contains(i));
                assert_eq!(isl.style_near(x, z), Some(i.style));
            }
        }
        let [x0, z0, x1, z1] = layout.bbox;
        let c = |v: f64| (v.floor() as i32).div_euclid(16);
        for cz in c(z0) - 2..=c(z1) + 2 {
            for cx in c(x0) - 2..=c(x1) + 2 {
                if isl.chunk(cx, cz).is_some() {
                    continue;
                }
                for z in cz * 16..cz * 16 + 16 {
                    for x in cx * 16..cx * 16 + 16 {
                        assert_eq!(isl.column(x, z), None, "({x}, {z})");
                    }
                }
            }
        }
    }
}

#[test]
fn overlapping_candidates_resolve_by_priority() {
    let isl = Islands::new(SEEDS[1]);
    let cells = spiral(2500);
    let (mut kept, mut displaced) = (0usize, 0usize);
    for &cell in &cells {
        let Some(mine) = isl.accepted(cell) else {
            assert!(isl.kept(cell).is_none());
            continue;
        };
        // Every accepted, higher-priority candidate nearby that comes too close.
        let mut winners = Vec::new();
        for dz in -CONFLICT_CELLS - 1..=CONFLICT_CELLS + 1 {
            for dx in -CONFLICT_CELLS - 1..=CONFLICT_CELLS + 1 {
                let other = (cell.0 + dx, cell.1 + dz);
                let Some(theirs) = isl.accepted(other).filter(|_| other != cell) else {
                    continue;
                };
                let conflict = isl.conflict(&mine.islands, &theirs.islands);
                // Nothing beyond `CONFLICT_CELLS` ever conflicts.
                assert!(
                    !conflict || (dx.abs() <= CONFLICT_CELLS && dz.abs() <= CONFLICT_CELLS),
                    "{cell:?} conflicts with {other:?}"
                );
                if conflict && isl.priority(other) > isl.priority(cell) {
                    winners.push(other);
                }
            }
        }
        // Kept exactly when no conflicting higher-priority candidate is kept; two kept clusters
        // never conflict.
        let beaten = winners.iter().any(|&w| isl.kept(w).is_some());
        assert_eq!(isl.kept(cell).is_some(), !beaten, "{cell:?}");
        if beaten {
            displaced += 1;
        } else {
            kept += 1;
        }
    }
    assert!(
        kept > 100 && displaced > 5,
        "{kept} kept, {displaced} displaced"
    );

    // The verdicts do not depend on the order cells are asked in.
    let fresh = Islands::new(SEEDS[1]);
    for &cell in cells.iter().rev() {
        assert_eq!(
            fresh.kept(cell).map(|c| c.islands.clone()),
            isl.kept(cell).map(|c| c.islands.clone()),
            "{cell:?}"
        );
    }
}

#[test]
fn kept_clusters_keep_their_columns_apart() {
    // In a dense patch, kept clusters nest closely (the column-exact conflict test lets them
    // into each other's bays), yet no column belongs to two clusters and columns of different
    // clusters stay at least `GAP` apart, so every column is single-valued.
    let isl = Islands::new(SEEDS[0]);
    let cells = spiral(4000);
    let mut owner: FxHashMap<(i32, i32), (i32, i32)> = FxHashMap::default();
    let (mut clusters, mut near_pairs, mut exact) = (0usize, 0usize, 0usize);
    for &cell in &cells {
        let Some(c) = isl.kept(cell) else {
            continue;
        };
        clusters += 1;
        for i in c.islands.iter() {
            for (x, z, _) in island_columns(&isl, i, 1) {
                let prev = owner.insert((x, z), cell);
                assert!(
                    prev.is_none_or(|p| p == cell),
                    "({x}, {z}) in {prev:?} and {cell:?}"
                );
            }
        }
    }
    let g = GAP.ceil() as i32;
    for (&(x, z), &cell) in &owner {
        for oz in -g..=g {
            for ox in -g..=g {
                if f64::from(ox * ox + oz * oz) >= GAP * GAP {
                    continue;
                }
                if let Some(&other) = owner.get(&(x + ox, z + oz)) {
                    assert_eq!(other, cell, "({x}, {z}) is {ox}, {oz} from {other:?}");
                }
            }
        }
    }
    // The bounds-only test would have rejected some of these pairs.
    for &cell in &cells {
        let Some(a) = isl.kept(cell) else { continue };
        for dz in -CONFLICT_CELLS..=CONFLICT_CELLS {
            for dx in -CONFLICT_CELLS..=CONFLICT_CELLS {
                let other = (cell.0 + dx, cell.1 + dz);
                if other <= cell {
                    continue;
                }
                let Some(b) = isl.kept(other) else { continue };
                assert!(!isl.conflict(&a.islands, &b.islands));
                for i in a.islands.iter() {
                    near_pairs += usize::from(!Islands::clear_of(&b.islands, i.cx, i.cz, i.radius));
                    exact += b
                        .islands
                        .iter()
                        .filter(|j| isl.columns_conflict(i, j) || isl.islands_conflict(i, j))
                        .count();
                }
            }
        }
    }
    println!("{clusters} kept clusters, {near_pairs} island pairs inside the old circle bound");
    assert!(clusters > 300, "{clusters} clusters");
    assert!(near_pairs > 20, "{near_pairs} close pairs");
    assert_eq!(exact, 0);
}

/// Outlines never overlap.
fn assert_no_overlap(islands: &[Island]) {
    for (k, a) in islands.iter().enumerate() {
        for b in &islands[k + 1..] {
            let (dx, dz) = (a.cx - b.cx, a.cz - b.cz);
            assert!((dx * dx + dz * dz).sqrt() >= a.reach() + b.reach());
        }
    }
}

/// Bins of the distance to actual land: five 200-block coastal bands and deep ocean.
const BINS: [f64; 5] = [200.0, 400.0, 600.0, 800.0, 1000.0];
/// How far [`Islands::nearest_land`] looks for the bins.
const BIN_SEARCH: f64 = 1100.0;

fn bin_of(d: f64) -> usize {
    BINS.iter().position(|&b| d < b).unwrap_or(BINS.len())
}

/// Whether block `(x, z)` is actual land: field or hydro ground at or above the sea surface, or
/// river or lake water above it.
fn actual_land(isl: &Islands, x: i32, z: i32) -> bool {
    if isl
        .field
        .sample_surface_only(f64::from(x), f64::from(z))
        .height
        >= SEA_TOP as f32
    {
        return true;
    }
    if !isl.hydro_chunk(x.div_euclid(16), z.div_euclid(16)) {
        return false;
    }
    let hc = isl
        .hydro
        .sample_column_coarse_surface_only(f64::from(x), f64::from(z));
    hc.base.height >= SEA_TOP as f32 || (hc.has_water() && hc.river_water_y > (SEA_TOP + 1) as f32)
}

/// Distance from the island outlines (every island column) to the nearest actual land on a
/// 4-block grid within `r` of the cluster centre, or infinity.
fn outline_to_land(isl: &Islands, layout: &Layout, islands: &[Island], r: f64) -> f64 {
    let (cx, cz) = (layout.cx.floor() as i32, layout.cz.floor() as i32);
    let k = (r / 4.0).ceil() as i32;
    let mut land = Vec::new();
    for j in -k..=k {
        for i in -k..=k {
            let (x, z) = ((cx / 4 + i) * 4, (cz / 4 + j) * 4);
            let (dx, dz) = (f64::from(x) - layout.cx, f64::from(z) - layout.cz);
            if dx * dx + dz * dz <= r * r && actual_land(isl, x, z) {
                land.push((x, z));
            }
        }
    }
    let mut best = i64::MAX;
    for i in islands {
        for (x, z, _) in island_columns(isl, i, 1) {
            for &(lx, lz) in &land {
                let (dx, dz) = (i64::from(lx - x), i64::from(lz - z));
                best = best.min(dx * dx + dz * dz);
            }
        }
    }
    if best == i64::MAX {
        f64::INFINITY
    } else {
        (best as f64).sqrt()
    }
}

#[test]
fn clusters_fade_gradually_towards_the_coast() {
    // Per bin of the distance from the centre to actual land (the clearance lattice, searched
    // out to `BIN_SEARCH`): candidates (a hashed layout centred over the sea past the buffer),
    // accepted clusters and islands, the sums of accepted and untapered primary radii,
    // satellites and levels.
    const N: usize = BINS.len() + 1;
    let mut cand = [0usize; N];
    let mut acc = [0usize; N];
    let mut isles = [0usize; N];
    let mut radii = [0.0f64; N];
    let mut full_radii = [0.0f64; N];
    let mut sats = [0usize; N];
    let mut levels = [0.0f64; N];
    let mut clear = Vec::new();
    let mut outline = f64::INFINITY;
    let mut fringe_outlines = Vec::new();
    for seed in SEEDS {
        let isl = Islands::new(seed);
        for cell in spiral(4000) {
            let Some(layout) = isl.layout(cell) else {
                continue;
            };
            let d = isl.nearest_land(layout.cx, layout.cz, BIN_SEARCH);
            let clearance = isl.clearance(layout.cx, layout.cz);
            assert!(
                clearance == d || (d >= D_FULL + LATTICE as f64 && clearance.is_infinite()),
                "{d} {clearance}"
            );
            if d <= BUFFER {
                assert!(isl.accepted(cell).is_none());
                continue;
            }
            let b = bin_of(d);
            cand[b] += 1;
            // The coastal taper decides acceptance; overlap resolution comes after it.
            let Some(cluster) = isl.accepted(cell) else {
                // Beyond the fade, drops are exactly what the untapered open-ocean check drops.
                if d >= D_FULL {
                    assert!(!isl.open_ocean(&layout), "seed {seed} {cell:?}");
                }
                continue;
            };
            let (tapered, islands) = (&cluster.layout, &cluster.islands);
            acc[b] += 1;
            isles[b] += islands.len();
            radii[b] += islands[0].radius;
            full_radii[b] += layout.islands[0].radius;
            sats[b] += islands.len() - 1;
            levels[b] += islands[0].level;
            clear.push(d);
            // Fringe primaries drop, but never below the lowest level.
            assert!(islands.iter().all(|i| i.level >= LEVEL_MIN));
            // Every accepted outline plus the buffer fits inside the clearance.
            assert!(tapered.extent + BUFFER < d, "seed {seed} {cell:?}");
            if d >= D_FULL {
                // Beyond the fade: exactly the untapered (3c45fa6) cluster.
                assert_eq!(tapered.islands, layout.islands, "seed {seed} {cell:?}");
            } else {
                assert!(islands[0].radius < layout.islands[0].radius);
                assert!(islands.len() <= layout.islands.len());
            }
            if d < 200.0 {
                let o = outline_to_land(&isl, tapered, islands, d + 160.0);
                fringe_outlines.push(o);
                outline = outline.min(o);
            }
        }
    }
    let share: Vec<f64> = (0..N).map(|b| acc[b] as f64 / cand[b] as f64).collect();
    let mean: Vec<f64> = (0..N).map(|b| radii[b] / acc[b] as f64).collect();
    let size: Vec<f64> = (0..N).map(|b| radii[b] / full_radii[b]).collect();
    let sat: Vec<f64> = (0..N).map(|b| sats[b] as f64 / acc[b] as f64).collect();
    let level: Vec<f64> = (0..N).map(|b| levels[b] / acc[b] as f64).collect();
    clear.sort_by(f64::total_cmp);
    fringe_outlines.sort_by(f64::total_cmp);
    let fmt = |v: &[f64]| {
        v.iter()
            .map(|x| format!("{x:.3}"))
            .collect::<Vec<_>>()
            .join(", ")
    };
    let info = format!(
        "bins by distance to land <{BINS:?}: candidates {cand:?} accepted {acc:?} islands \
         {isles:?} kept share [{}] mean primary R [{}] size vs untapered [{}] satellites [{}] \
         mean level [{}]",
        fmt(&share),
        fmt(&mean),
        fmt(&size),
        fmt(&sat),
        fmt(&level)
    );
    println!("{info}");
    println!(
        "accepted centres: nearest land min {:.0}, p10 {:.0}, median {:.0}; fringe clusters \
         (centre < 200 from land): {}, island outline to actual land min {:.0}, median {:.0}",
        clear[0],
        quantile(&clear, 0.1),
        quantile(&clear, 0.5),
        fringe_outlines.len(),
        outline,
        quantile(&fringe_outlines, 0.5),
    );
    // Enough clusters in every bin for the comparisons (the samples are deterministic).
    assert!(acc[0] >= 15 && acc[1..].iter().all(|&a| a >= 100), "{info}");
    // A monotone fade over the whole ~1 km coastal zone: the share of candidates kept and the
    // island size grow from bin to bin, and so do satellites and levels across the fade.
    for b in 1..N {
        assert!(share[b - 1] < share[b], "kept share, bin {b}: {info}");
        assert!(size[b - 1] < size[b], "size, bin {b}: {info}");
    }
    for b in 1..N - 1 {
        assert!(mean[b - 1] < mean[b], "mean R, bin {b}: {info}");
    }
    // `sat_count * (SATS_FRINGE + (1 - SATS_FRINGE) * t)` rounds identically below d ~= 323,
    // so bins 0 and 1 have nearly the same expected satellite count; check growth from bin 1 on
    // and that both near-shore bins sit well below deep ocean.
    for b in 2..N - 1 {
        assert!(sat[b - 1] < sat[b], "satellites, bin {b}: {info}");
    }
    assert!(
        sat[0] < sat[2] && sat[0] < sat[N - 1] && sat[1] < sat[N - 1],
        "satellites, near-shore vs deep: {info}"
    );
    assert!(
        level[0] < level[N - 1] && level[1] < level[N - 1],
        "{info}"
    );
    // Near-shore clusters are sparser and mildly smaller than deep ocean, not tiny specks;
    // full density in the deep ocean.
    assert!(
        share[0] > 0.10 && share[0] < 0.35 && mean[0] >= 20.0,
        "{info}"
    );
    assert!(
        share[N - 2] > 0.80 && share[N - 1] > 0.99 && size[N - 1] == 1.0,
        "{info}"
    );
    // The fringe reaches close to the real shoreline, never onto it.
    let min_outline = SHORE_MARGIN - f64::from(FINE) * std::f64::consts::SQRT_2 - 2.0;
    assert!(
        outline > min_outline && outline < 200.0,
        "nearest outline {outline} (min {min_outline:.1}): {info}"
    );
}

#[test]
fn coastal_island_density_falls_linearly_to_shore() {
    // Measure actual island density per unit ocean area in 5 equal 200-block coastal bands
    // (0-200, 200-400, 400-600, 600-800, 800-1000) plus deep ocean (1000+) on seeds 42069 and 1.
    const BANDS: [f64; 5] = [200.0, 400.0, 600.0, 800.0, 1000.0];
    const NB: usize = BANDS.len() + 1;
    let band_of = |d: f64| BANDS.iter().position(|&b| d < b).unwrap_or(BANDS.len());

    // Eight well-separated 8.192 km x 8.192 km windows (537 km^2 total) across the world so
    // large-scale patch noise averages out across independent coastlines; ocean area sampled on
    // a 64-block grid.
    const WIN: i32 = 8_192;
    const STEP: i32 = 64;
    const WINDOWS: [(i32, i32); 8] = [
        (-WIN / 2, -WIN / 2),
        (16_384, -WIN / 2),
        (-WIN / 2, 16_384),
        (16_384, 16_384),
        (-24_576, -WIN / 2),
        (-WIN / 2, -24_576),
        (-24_576, -24_576),
        (16_384, -24_576),
    ];
    let cell_area_km2 = f64::from(STEP) * f64::from(STEP) / 1e6;

    for seed in [42069u64, 1u64] {
        let isl = Islands::new(seed);
        let ts = keenis_terrain::seeds::terrain_seed(seed);
        let hydro = KeenisHydro::shared(ts);
        let erosion = KeenisErosion::shared(ts);

        let mut ocean_pts = [0usize; NB];
        let mut band_islands = [0usize; NB];
        let mut band_clusters = [0usize; NB];
        let mut near_shore_clusters: Vec<(f64, Arc<[Island]>)> = Vec::new();

        for (wx0, wz0) in WINDOWS {
            let (wx1, wz1) = (wx0 + WIN, wz0 + WIN);
            for z in (wz0..wz1).step_by(STEP as usize) {
                for x in (wx0..wx1).step_by(STEP as usize) {
                    if !isl.open_point(x / LATTICE, z / LATTICE).0 {
                        continue;
                    }
                    let d = isl.nearest_land(f64::from(x), f64::from(z), 1000.0 + f64::from(LATTICE));
                    ocean_pts[band_of(d)] += 1;
                }
            }

            let ci0 = (wx0 - JITTER as i32 - CELL).div_euclid(CELL);
            let ci1 = (wx1 + JITTER as i32).div_euclid(CELL);
            let cj0 = (wz0 - JITTER as i32 - CELL).div_euclid(CELL);
            let cj1 = (wz1 + JITTER as i32).div_euclid(CELL);
            let (fx0, fx1, fz0, fz1) = (
                f64::from(wx0),
                f64::from(wx1),
                f64::from(wz0),
                f64::from(wz1),
            );
            for j in cj0..=cj1 {
                for i in ci0..=ci1 {
                    let Some(cluster) = isl.kept((i, j)) else {
                        continue;
                    };
                    let (cx, cz) = (cluster.layout.cx, cluster.layout.cz);
                    if !(fx0 <= cx && cx < fx1 && fz0 <= cz && cz < fz1) {
                        continue;
                    }
                    let cd = isl.nearest_land(cx, cz, 1000.0 + f64::from(LATTICE));
                    band_clusters[band_of(cd)] += 1;
                    if cd < 200.0 {
                        near_shore_clusters.push((cd, cluster.islands.clone()));
                    }
                    for island in cluster.islands.iter() {
                        let (ix, iz) = (island.cx, island.cz);
                        if fx0 <= ix && ix < fx1 && fz0 <= iz && iz < fz1 {
                            let d = isl.nearest_land(ix, iz, 1000.0 + f64::from(LATTICE));
                            band_islands[band_of(d)] += 1;
                        }
                    }
                }
            }
        }

        let mut density = [0.0f64; NB];
        let mut area_km2 = [0.0f64; NB];
        for b in 0..NB {
            area_km2[b] = ocean_pts[b] as f64 * cell_area_km2;
            density[b] = 100.0 * band_islands[b] as f64 / area_km2[b];
        }
        let deep = density[NB - 1];
        let mut ratio = [0.0f64; NB];
        for b in 0..NB {
            ratio[b] = density[b] / deep;
        }

        let labels = ["0-200", "200-400", "400-600", "600-800", "800-1000", "1000+"];
        println!("seed {seed} coastal island density per 100 km^2 of ocean:");
        for b in 0..NB {
            println!(
                "  {:>8}: {:6.1} isl/100km2 ({:5.1}% of deep) | {:5} islands, {:4} clusters, {:5.1} km2",
                labels[b],
                density[b],
                100.0 * ratio[b],
                band_islands[b],
                band_clusters[b],
                area_km2[b],
            );
        }

        // (a) Strictly increasing density across all 5 coastal bands and into deep ocean. The
        // 800-1000 band (taper t >= 0.79, ~250 islands, Poisson noise ~6%) sits within 1% of
        // the deep ocean (99.2% on 0ccd4d88), so that last step gets 1% of slack.
        for b in 1..NB {
            let slack = if b == NB - 1 { 0.01 * density[b] } else { 0.0 };
            assert!(
                density[b - 1] < density[b] + slack,
                "seed {seed}: density not strictly increasing at {}: {:.1} >= {:.1}",
                labels[b],
                density[b - 1],
                density[b]
            );
        }

        // (b) Near-linear progression, not an S-curve cliff.
        assert!(
            (0.05..=0.25).contains(&ratio[0]),
            "seed {seed}: 0-200 ratio {:.3} outside [0.05, 0.25]",
            ratio[0]
        );
        assert!(
            ratio[1] >= 0.30,
            "seed {seed}: 200-400 ratio {:.3} < 0.30",
            ratio[1]
        );
        assert!(
            ratio[2] >= 0.50,
            "seed {seed}: 400-600 ratio {:.3} < 0.50",
            ratio[2]
        );
        assert!(
            ratio[3] >= 0.70,
            "seed {seed}: 600-800 ratio {:.3} < 0.70",
            ratio[3]
        );
        // No band jump may exceed ~2x the average per-band step from band 0 to deep ocean.
        let avg_step = (1.0 - ratio[0]) / 5.0;
        for b in 1..NB {
            let step = ratio[b] - ratio[b - 1];
            assert!(
                step <= 2.0 * avg_step,
                "seed {seed}: jump into {} is {:.3} > 2 * avg_step ({:.3})",
                labels[b],
                step,
                2.0 * avg_step
            );
        }

        // (c) Zero islands overlapping land, sea stacks, offshore islets, or hydro deltas/levees
        // among the closest coastal clusters.
        near_shore_clusters.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut violations = Vec::new();
        let mut checked = 0usize;
        for (_, islands) in near_shore_clusters.iter().take(40) {
            for island in islands.iter() {
                for (x, z, _) in island_columns(&isl, island, 1) {
                    let hc = hydro.sample_column_coarse_surface_only(f64::from(x), f64::from(z));
                    let h = hc.base.height + erosion.delta_h_at_with_hydro(x, z, &hc);
                    let col = isl.field.sample_column(f64::from(x), f64::from(z));
                    checked += 1;
                    let inland_water = hc.has_water() && hc.river_water_y > (SEA_TOP + 1) as f32;
                    if inland_water || h >= SEA_TOP as f32 || col.height >= SEA_TOP as f32 {
                        violations.push((x, z, h, col.height, hc.river_water_y));
                    }
                }
            }
        }
        assert!(
            checked > 10_000,
            "seed {seed}: only {checked} near-shore columns checked"
        );
        assert!(
            violations.is_empty(),
            "seed {seed}: {} of {checked} near-shore island columns over land/hydro, e.g. {:?}",
            violations.len(),
            &violations[..violations.len().min(8)]
        );

        // (d) Deep open-ocean density (1000+ blocks) stays ~1.5x baseline (~2,800-3,000/100 km^2).
        let d = survey(seed);
        let full_density = 100.0 * d.full_islands as f64 / d.full_km2;
        println!(
            "seed {seed} deep-ocean survey (>={D_FULL:.0}): {full_density:.1} isl/100km2 \
             (local 1000+ band: {deep:.1} isl/100km2)"
        );
        assert!(
            (2700.0..=3100.0).contains(&full_density),
            "seed {seed}: deep-ocean density {full_density:.1} outside [2700, 3100]"
        );
    }
}

/// `p`-quantile of a sorted sample.
fn quantile(sorted: &[f64], p: f64) -> f64 {
    sorted[((sorted.len() - 1) as f64 * p).round() as usize]
}

#[test]
fn taper_is_monotone_in_the_clearance() {
    assert_eq!(taper(0.0), 0.0);
    assert_eq!(taper(D_ZERO), 0.0);
    assert_eq!(taper(D_FULL), 1.0);
    assert_eq!(taper(f64::INFINITY), 1.0);
    let mut last = 0.0;
    for k in 0..=10_000 {
        let d = f64::from(k) * 0.1;
        let t = taper(d);
        assert!(
            (0.0..=1.0).contains(&t) && t >= last,
            "t({d}) = {t} < {last}"
        );
        last = t;
    }
    // Tapered size and satellites shrink monotonically with `t` too, on real layouts.
    let isl = Islands::new(SEEDS[0]);
    let mut n = 0;
    for cell in spiral(400) {
        let Some(layout) = isl.layout(cell) else {
            continue;
        };
        n += 1;
        let mut last: Option<Layout> = None;
        for k in 0..=10 {
            let l = isl.tapered(cell, &layout, f64::from(k) / 10.0, 1.0);
            if let Some(p) = &last {
                assert!(l.islands[0].radius >= p.islands[0].radius);
                assert!(l.extent >= p.extent - 1e-9 || l.islands.len() < p.islands.len());
            }
            last = Some(l);
        }
        // `t = 1` with no extra shrink is the untapered layout.
        let full = last.unwrap();
        assert_eq!(full.islands, layout.islands);
        assert_eq!(full.bbox, layout.bbox);
    }
    assert!(n > 100);
}

#[test]
fn tapered_columns_are_seam_free_and_order_independent() {
    for seed in SEEDS {
        let a = Islands::new(seed);
        let b = Islands::new(seed);
        let found = tapered_clusters(&a, 3);
        // `b` sees the cells in the reverse order, column by column from the far corner.
        for (cell, layout, islands) in found.iter().rev() {
            let [x0, z0, x1, z1] = layout.bbox;
            let (x0, z0) = (x0.floor() as i32 - 16, z0.floor() as i32 - 16);
            let (x1, z1) = (x1.ceil() as i32 + 16, z1.ceil() as i32 + 16);
            let mut solid = 0usize;
            for z in (z0..=z1).rev() {
                for x in (x0..=x1).rev() {
                    let got = a.column(x, z);
                    assert_eq!(got, b.column(x, z), "seed {seed} ({x}, {z})");
                    // The islands `chunk()` hands out give the same column as `column()`.
                    let from_chunk = a
                        .chunk(x.div_euclid(16), z.div_euclid(16))
                        .and_then(|is| is.iter().find_map(|i| i.column(a.seed, x, z)));
                    assert!(got.is_none_or(|c| !c.fall));
                    let solid_col = got;
                    assert_eq!(
                        from_chunk.is_some(),
                        solid_col.is_some(),
                        "seed {seed} ({x}, {z})"
                    );
                    if let (Some(c), Some(g)) = (from_chunk, solid_col) {
                        solid += 1;
                        assert_eq!((c.style, c.bottom), (g.style, g.bottom));
                        if g.water_top.is_none() {
                            assert_eq!(g, c, "seed {seed} ({x}, {z})");
                        } else {
                            assert!(g.top <= c.top, "seed {seed} ({x}, {z})");
                        }
                    }
                }
            }
            assert!(solid > 100, "seed {seed} {cell:?}: {solid} columns");
            assert_eq!(&b.kept(*cell).unwrap().islands[..], &islands[..]);
        }
    }
}

#[test]
fn styles_follow_their_weights_and_map_to_biomes() {
    let isl = Islands::new(SEEDS[1]);
    let mut counts = FxHashMap::default();
    let mut n = 0usize;
    for cell in spiral(6000) {
        if let Some(layout) = isl.layout(cell) {
            *counts.entry(layout.islands[0].style).or_insert(0usize) += 1;
            n += 1;
        }
    }
    for (style, want, biome) in [
        (IslandStyle::Plains, 22.0, Biome::Plains),
        (IslandStyle::Meadow, 18.0, Biome::Meadow),
        (IslandStyle::Forest, 25.0, Biome::Forest),
        (IslandStyle::Jungle, 12.0, Biome::Jungle),
        (IslandStyle::Savanna, 12.0, Biome::Savanna),
        (IslandStyle::Cherry, 11.0, Biome::CherryGrove),
    ] {
        let p = 100.0 * counts.get(&style).copied().unwrap_or(0) as f64 / n as f64;
        assert!((p - want).abs() <= 3.0, "{style:?}: {p:.1}% vs {want}%");
        assert_eq!(style.biome(), biome);
    }
}

// ---------------------------------------------------------------------------------------------
// Block writing and ponds.

use crate::host::{BlockPalette, ChunkWriter, OreKind, StateId, VineSide};
use keenis_terrain::blocks::Block;
use write::Cell;

/// Lowest y and height of the mock chunks (the Keenis overworld, `-64..=2031`).
const MIN_Y: i32 = -64;
const HEIGHT: i32 = 2096;
/// Mock sea floor: stone up to here, water above it up to `SEA_TOP`.
const FLOOR: i32 = 30;
const WATER0: StateId = 200;
/// A pre-existing solid the writer must leave alone.
const MARKER: StateId = 999;

/// Mock ids of the weathering blocks and plants (see [`MockPalette`]).
const COBBLE: StateId = 150;
const MOSSY_COBBLE: StateId = 151;
const ROOTED: StateId = 152;
const ROOTS: StateId = 153;
/// Cave vines are `CAVE + 2 * berries + tip`, vines `VINE + side` (`N, S, E, W`).
const CAVE: StateId = 160;
const VINE: StateId = 170;

fn is_plant(id: StateId) -> bool {
    id == ROOTS || id == CANE || (CAVE..CAVE + 4).contains(&id) || (VINE..VINE + 4).contains(&id)
}

/// Minimal palette: air is 0, blocks are `1 + index`, water levels are `200 + level`, the
/// weathering blocks and plants have the distinct ids above (plants are not solid).
struct MockPalette;

impl BlockPalette for MockPalette {
    fn state(&self, block: Block) -> StateId {
        if block == Block::Air {
            0
        } else {
            1 + StateId::from(block as u8)
        }
    }
    fn water(&self, level: u8) -> StateId {
        WATER0 + StateId::from(level)
    }
    fn is_solid(&self, id: StateId) -> bool {
        id != 0 && !self.is_water(id) && !is_plant(id)
    }
    fn is_water(&self, id: StateId) -> bool {
        id == self.state(Block::Water) || (WATER0..=WATER0 + 8).contains(&id)
    }
    fn default_state_of(&self, id: StateId) -> StateId {
        id
    }
    fn is_stone(&self, id: StateId) -> bool {
        id == self.state(Block::Stone)
    }
    fn cobblestone(&self) -> StateId {
        COBBLE
    }
    fn mossy_cobblestone(&self) -> StateId {
        MOSSY_COBBLE
    }
    fn rooted_dirt(&self) -> StateId {
        ROOTED
    }
    fn hanging_roots(&self) -> Option<StateId> {
        Some(ROOTS)
    }
    fn cave_vines(&self, berries: bool, tip: bool) -> Option<StateId> {
        Some(CAVE + 2 * StateId::from(berries) + StateId::from(tip))
    }
    fn vine(&self, support: VineSide) -> Option<StateId> {
        Some(
            VINE + match support {
                VineSide::North => 0,
                VineSide::South => 1,
                VineSide::East => 2,
                VineSide::West => 3,
            },
        )
    }
    fn is_terracotta_or_red_sandstone(&self, _: StateId) -> bool {
        false
    }
    fn is_cliff_rock(&self, _: StateId) -> bool {
        false
    }
    fn is_soil(&self, _: StateId) -> bool {
        false
    }
    fn is_red_sandstone(&self, _: StateId) -> bool {
        false
    }
}

/// The mock world before the islands: stone sea floor, sea water up to `SEA_TOP`, air above.
fn initial(y: i32) -> StateId {
    if y <= FLOOR {
        MockPalette.state(Block::Stone)
    } else if y <= SEA_TOP {
        MockPalette.water(0)
    } else {
        0
    }
}

/// Dense mock chunk, indexed `[(lz * 16 + lx) * HEIGHT + (y - MIN_Y)]`.
struct MockChunk {
    cx: i32,
    cz: i32,
    data: Vec<StateId>,
}

impl MockChunk {
    fn new(cx: i32, cz: i32) -> Self {
        let column: Vec<StateId> = (MIN_Y..MIN_Y + HEIGHT).map(initial).collect();
        Self {
            cx,
            cz,
            data: column.repeat(256),
        }
    }

    fn column(&self, lx: i32, lz: i32) -> &[StateId] {
        let k = ((lz * 16 + lx) * HEIGHT) as usize;
        &self.data[k..k + HEIGHT as usize]
    }

    fn at(&self, lx: i32, y: i32, lz: i32) -> StateId {
        self.column(lx, lz)[(y - MIN_Y) as usize]
    }

    fn digest(&self) -> u64 {
        self.data.iter().enumerate().fold(0, |h, (k, &v)| {
            keenis_terrain::hash::mix64(h ^ ((k as u64) << 16 | u64::from(v)))
        })
    }
}

impl ChunkWriter for MockChunk {
    fn chunk_x(&self) -> i32 {
        self.cx
    }
    fn chunk_z(&self) -> i32 {
        self.cz
    }
    fn biome(&self, _: i32, _: i32, _: i32) -> Biome {
        Biome::Plains
    }
    fn min_y(&self) -> i32 {
        MIN_Y
    }
    fn height(&self) -> i32 {
        HEIGHT
    }
    fn get(&self, x: i32, y: i32, z: i32) -> StateId {
        assert!((0..16).contains(&x) && (0..16).contains(&z) && (0..HEIGHT).contains(&y));
        self.data[((z * 16 + x) * HEIGHT + y) as usize]
    }
    fn set(&mut self, x: i32, y: i32, z: i32, id: StateId) {
        let ly = y - MIN_Y;
        if (0..HEIGHT).contains(&ly) {
            self.data[(((z & 15) * 16 + (x & 15)) * HEIGHT + ly) as usize] = id;
        }
    }
}

/// The expected column of a mock chunk at block `(x, z)`: the initial fill with the column's
/// cells (whole-area reference, decorations included) placed wherever it is air; a hanging
/// chain stops at its first blocked block.
fn expected_column(oracle: &Islands, x: i32, z: i32) -> Vec<StateId> {
    expected_with(oracle, x, z, &MockPalette)
}

/// [`expected_column`] for palette `p`.
fn expected_with(oracle: &Islands, x: i32, z: i32, p: &impl BlockPalette) -> Vec<StateId> {
    let mut col: Vec<StateId> = (MIN_Y..MIN_Y + HEIGHT).map(initial).collect();
    let mut chain = true;
    for (y, cell) in oracle.stack_at(x, z, p.sugar_cane().is_some()) {
        if cell.hangs() && !chain {
            break;
        }
        let k = (y - MIN_Y) as usize;
        if col[k] == 0 {
            col[k] = cell.id(p).unwrap();
        } else {
            chain = false;
        }
    }
    col
}

/// The chunks covering a cluster's bounding box.
fn cluster_chunks(layout: &Layout) -> Vec<(i32, i32)> {
    let [x0, z0, x1, z1] = layout.bbox;
    let c = |v: f64| (v.floor() as i32).div_euclid(16);
    let mut out = Vec::new();
    for cz in c(z0)..=c(z1) {
        for cx in c(x0)..=c(x1) {
            out.push((cx, cz));
        }
    }
    out
}

/// Accepted clusters with a pond, across seeds: `(seed, layout)`.
fn pond_clusters(want: usize) -> Vec<(u64, Layout)> {
    let mut out = Vec::new();
    for seed in SEEDS {
        let isl = Islands::new(seed);
        for cell in spiral(4000) {
            let Some(cluster) = isl.kept(cell) else {
                continue;
            };
            if !cluster.ponds.is_empty() {
                out.push((seed, cluster.layout.clone()));
                if out.len() >= want {
                    return out;
                }
            }
        }
    }
    panic!("only {} pond clusters found", out.len());
}

#[test]
fn ponds_are_planned_on_about_a_third_of_large_primaries() {
    let isl = Islands::new(SEEDS[0]);
    let (mut large, mut ponds) = (0usize, 0usize);
    for cell in spiral(4000) {
        let Some(cluster) = isl.kept(cell) else {
            continue;
        };
        if cluster.islands[0].radius >= 26.0 {
            large += 1;
        }
        assert!(cluster.ponds.len() <= 1);
        for p in cluster.ponds.iter() {
            ponds += 1;
            let i = &cluster.islands[p.island];
            assert!(i.primary && i.radius >= 26.0);
            let ((px, pz), rp2) = ((p.x, p.z), p.rp2);
            assert!((9.0..49.0).contains(&rp2), "rp² {rp2}");
            // Well inside the plain outline, with the shore ring inside the eroded one.
            let s = 1.0 - i.rho(isl.seed, px, pz);
            assert!(s > 0.15, "pond centre at s {s}");
            let ring = rp2.sqrt() + 1.5;
            let r = ring.ceil() as i32;
            for oz in -r..=r {
                for ox in -r..=r {
                    if f64::from(ox * ox + oz * oz) < ring * ring {
                        assert!(i.column(isl.seed, px + ox, pz + oz).is_some(), "ring outside");
                    }
                }
            }
        }
    }
    assert!(large >= 40, "only {large} large primaries");
    let p = ponds as f64 / large as f64;
    // 0ccd4d88: 110 ponds on 319 large primaries (0.345).
    println!("{ponds} ponds on {large} large primaries ({p:.3}; 0ccd4d88: 0.345)");
    assert!(
        (0.2..=0.45).contains(&p),
        "{ponds} ponds on {large} large primaries"
    );
}

#[test]
fn chunk_writes_match_column_stacks_in_any_order_and_cache_state() {
    let (seed, layout) = pond_clusters(1).remove(0);
    // The kept cluster of the third seed with the largest primary among its first 20, so the
    // check is not run on a tiny coastal one.
    let other = accepted(&Islands::new(SEEDS[2]), 20)
        .into_iter()
        .max_by(|a, b| a.2[0].radius.total_cmp(&b.2[0].radius))
        .unwrap()
        .1;
    for (seed, layout) in [(seed, layout), (SEEDS[2], other)] {
        let oracle = Islands::new(seed);
        let chunks = cluster_chunks(&layout);
        let mut reversed = chunks.clone();
        reversed.reverse();
        // Interleaved: odd columns first, then even, bottom row up.
        let mut shuffled = chunks.clone();
        shuffled.sort_by_key(|&(cx, cz)| (cx.rem_euclid(2), -cz, cx));

        let warm = Islands::new(seed);
        let passes = [
            (&warm, &chunks),                 // cold cache
            (&warm, &reversed),               // warm cache, other order
            (&Islands::new(seed), &shuffled), // cold cache, third order
        ];
        let mut digests: Vec<FxHashMap<(i32, i32), u64>> = Vec::new();
        let mut written = 0usize;
        let blank: Vec<StateId> = (MIN_Y..MIN_Y + HEIGHT).map(initial).collect();
        // Vine blocks in the outermost columns of a chunk (curtains reaching across borders).
        let mut border_vines = 0usize;
        for (isl, order) in passes {
            let mut d = FxHashMap::default();
            for &(cx, cz) in order {
                let mut chunk = MockChunk::new(cx, cz);
                let wrote = isl.write_chunk(&mut chunk, &MockPalette);
                let mut any = false;
                for lz in 0..16 {
                    for lx in 0..16 {
                        let (x, z) = (cx * 16 + lx, cz * 16 + lz);
                        let want = expected_column(&oracle, x, z);
                        let got = chunk.column(lx, lz);
                        if got != want.as_slice() {
                            let y = (0..HEIGHT as usize).find(|&k| got[k] != want[k]).unwrap();
                            panic!(
                                "seed {seed} chunk ({cx}, {cz}) column ({x}, {z}) y {}: {} vs {}",
                                y as i32 + MIN_Y,
                                got[y],
                                want[y]
                            );
                        }
                        any |= want != blank;
                        if lx == 0 || lx == 15 || lz == 0 || lz == 15 {
                            border_vines +=
                                got.iter().filter(|&&id| (VINE..VINE + 4).contains(&id)).count();
                        }
                    }
                }
                // Decorations can reach a chunk no island column is in.
                assert_eq!(wrote, any, "chunk ({cx}, {cz})");
                written += usize::from(wrote);
                d.insert((cx, cz), chunk.digest());
            }
            digests.push(d);
        }
        assert!(written > 30, "seed {seed}: only {written} chunks written");
        assert!(border_vines > 0, "seed {seed}: no vines in chunk border columns");
        assert_eq!(digests[0], digests[1]);
        assert_eq!(digests[0], digests[2]);

        // Across every chunk border the island continues: the columns either side are both
        // island or both not, except at the outline itself, and their tops differ as little as
        // anywhere inside a chunk.
        let [x0, z0, x1, z1] = layout.bbox;
        let (mut border, mut inner) = (0i32, 0i32);
        for z in z0.floor() as i32..=z1.ceil() as i32 {
            for x in x0.floor() as i32..=x1.ceil() as i32 {
                let (Some(a), Some(b)) = (oracle.column(x, z), oracle.column(x + 1, z)) else {
                    continue;
                };
                let step = (a.top - b.top).abs();
                if (x + 1).rem_euclid(16) == 0 {
                    border = border.max(step);
                } else {
                    inner = inner.max(step);
                }
            }
        }
        assert!(border <= inner, "border step {border} > inner step {inner}");
    }
}

#[test]
fn writing_leaves_the_sea_and_existing_solids_untouched() {
    for (seed, layout) in pond_clusters(2) {
        let isl = Islands::new(seed);
        let oracle = Islands::new(seed);
        let mut writes = 0usize;
        for (cx, cz) in cluster_chunks(&layout) {
            let mut chunk = MockChunk::new(cx, cz);
            // Scatter pre-existing solids through the island's height range.
            let mut markers = Vec::new();
            for k in 0..64 {
                let h = hash3(7, 7, cx, k, cz);
                let (lx, lz) = ((h & 15) as i32, ((h >> 4) & 15) as i32);
                let Some(c) = oracle.column(cx * 16 + lx, cz * 16 + lz) else {
                    continue;
                };
                let span = (c.water_top.unwrap_or(c.top) - c.bottom + 1) as u64;
                let y = c.bottom + ((h >> 8) % span) as i32;
                chunk.set(lx, y, lz, MARKER);
                markers.push((lx, y, lz));
            }
            let before = chunk.data.clone();
            isl.write_chunk(&mut chunk, &MockPalette);
            for &(lx, y, lz) in &markers {
                assert_eq!(chunk.at(lx, y, lz), MARKER);
            }
            for lz in 0..16 {
                for lx in 0..16 {
                    let k = ((lz * 16 + lx) * HEIGHT) as usize;
                    for ly in 0..HEIGHT {
                        let (old, new) = (before[k + ly as usize], chunk.data[k + ly as usize]);
                        if old != new {
                            let y = ly + MIN_Y;
                            // Island blocks only, well above the sea.
                            assert!(y >= MIN_BOTTOM, "write at y {y}");
                            assert_eq!(old, 0, "overwrote {old} at y {y}");
                            writes += 1;
                        }
                    }
                    // The sea and its floor stay bit-identical.
                    let sea = (SEA_TOP + 1 - MIN_Y) as usize;
                    assert_eq!(chunk.data[k..k + sea], before[k..k + sea]);
                }
            }
        }
        assert!(writes > 20_000, "only {writes} blocks written");
    }
    // A chunk with no island writes nothing.
    let isl = Islands::new(SEEDS[0]);
    let cell = spiral(4000)
        .into_iter()
        .find(|&c| isl.chunk(c.0 * CELL_CHUNKS, c.1 * CELL_CHUNKS).is_none())
        .unwrap();
    let (cx, cz) = (cell.0 * CELL_CHUNKS, cell.1 * CELL_CHUNKS);
    let mut chunk = MockChunk::new(cx, cz);
    assert!(!isl.write_chunk(&mut chunk, &MockPalette));
    assert_eq!(chunk.digest(), MockChunk::new(cx, cz).digest());
}

#[test]
fn pond_water_is_contained_and_rests_on_solid_ground() {
    let mut ponds = 0;
    for (seed, layout) in pond_clusters(6) {
        let isl = Islands::new(seed);
        let (cx, cz) = (layout.cx.floor() as i32, layout.cz.floor() as i32);
        for pond in isl.chunk_ponds(cx.div_euclid(16), cz.div_euclid(16)) {
            ponds += 1;
            let ((px, pz), rp2, level) = ((pond.x, pond.z), pond.rp2, pond.level);
            let r = rp2.sqrt().ceil() as i32 + 2;
            let mut chunks: FxHashMap<(i32, i32), MockChunk> = FxHashMap::default();
            for z in (pz - r - 1).div_euclid(16)..=(pz + r + 1).div_euclid(16) {
                for x in (px - r - 1).div_euclid(16)..=(px + r + 1).div_euclid(16) {
                    let mut chunk = MockChunk::new(x, z);
                    assert!(isl.write_chunk(&mut chunk, &MockPalette));
                    chunks.insert((x, z), chunk);
                }
            }
            let at = |x: i32, y: i32, z: i32| {
                chunks[&(x.div_euclid(16), z.div_euclid(16))].at(
                    x.rem_euclid(16),
                    y,
                    z.rem_euclid(16),
                )
            };
            let p = MockPalette;
            let mut water = 0;
            for z in pz - r..=pz + r {
                for x in px - r..=px + r {
                    let mut rests = None;
                    for y in level - 12..=level + 3 {
                        if !p.is_water(at(x, y, z)) {
                            continue;
                        }
                        water += 1;
                        assert!(
                            y <= level,
                            "water above the pond surface at ({x}, {y}, {z})"
                        );
                        assert!(y >= 102);
                        for (dx, dz) in [(1, 0), (-1, 0), (0, 1), (0, -1)] {
                            let n = at(x + dx, y, z + dz);
                            assert!(
                                p.is_water(n) || p.is_solid(n),
                                "pond leaks at ({x}, {y}, {z}) towards ({dx}, {dz})"
                            );
                        }
                        let below = at(x, y - 1, z);
                        assert!(p.is_water(below) || p.is_solid(below));
                        rests.get_or_insert(below);
                    }
                    if let Some(below) = rests {
                        assert!(p.is_solid(below), "water column at ({x}, {z}) floats");
                        // Open to the sky above the surface.
                        assert_eq!(at(x, level + 1, z), 0);
                    }
                }
            }
            assert!(
                water as f64 >= 0.5 * std::f64::consts::PI * rp2,
                "only {water} water blocks"
            );
            assert!(p.is_water(at(px, level, pz)));
            assert_eq!(isl.column(px, pz).unwrap().water_top, Some(level));
        }
    }
    assert!(ponds >= 6);
}

#[test]
fn written_blocks_are_deterministic() {
    let (seed, layout) = pond_clusters(1).remove(0);
    let a = Islands::new(seed);
    let b = Islands::new(seed);
    let mut chunks = cluster_chunks(&layout);
    let da: Vec<u64> = chunks
        .iter()
        .map(|&(cx, cz)| {
            let mut c = MockChunk::new(cx, cz);
            a.write_chunk(&mut c, &MockPalette);
            c.digest()
        })
        .collect();
    chunks.reverse();
    let mut db: Vec<u64> = chunks
        .iter()
        .map(|&(cx, cz)| {
            let mut c = MockChunk::new(cx, cz);
            b.write_chunk(&mut c, &MockPalette);
            c.digest()
        })
        .collect();
    db.reverse();
    assert_eq!(da, db);
    // The layering uses every block of the scheme somewhere.
    let mut seen = FxHashMap::default();
    for (cx, cz) in &chunks {
        for lz in 0..16 {
            for lx in 0..16 {
                for (_, cell) in a.stack_at(cx * 16 + lx, cz * 16 + lz, false) {
                    if let Cell::Block(blk) = cell {
                        *seen.entry(blk).or_insert(0usize) += 1;
                    }
                }
            }
        }
    }
    for blk in [
        Block::GrassBlock,
        Block::Dirt,
        Block::Stone,
        Block::Andesite,
        Block::Tuff,
        Block::Deepslate,
        Block::Water,
    ] {
        assert!(seen.contains_key(&blk), "{blk:?} never placed: {seen:?}");
    }
}

// ---------------------------------------------------------------------------------------------
// No dripping water: no waterfalls, and pond water only ever sits on an island's solid.

/// Whether a written water block at `(x, y, z)` (taken from the island columns) is held on all
/// four sides by solid island ground or more water at the same `y`.
fn held_at(isl: &Islands, x: i32, y: i32, z: i32) -> bool {
    isl.column(x, z)
        .is_some_and(|n| n.bottom <= y && y <= n.water_top.unwrap_or(n.top))
}

#[test]
fn no_waterfalls_and_pond_water_only_sits_on_island_solid() {
    let p = MockPalette;
    let (mut ponds, mut low, mut jungle, mut water_blocks, mut columns) = (0, 0, 0, 0usize, 0usize);
    for seed in [SEEDS[0], SEEDS[1], SEEDS[2], 42069] {
        let isl = Islands::new(seed);
        let mut written_here = 0;
        for cell in spiral(4000) {
            // Hash-only prefilter: low islands and jungles always, the rest for a few clusters.
            let Some(layout) = isl.layout(cell) else {
                continue;
            };
            let interesting = layout
                .islands
                .iter()
                .any(|i| i.level < 300.0 || i.style == IslandStyle::Jungle);
            if !interesting && written_here >= 2 {
                continue;
            }
            let Some(cluster) = isl.kept(cell) else {
                continue;
            };
            // Column level, every island column: never a fall column, and every pond column is
            // held by island ground (or pond water) on all four sides up to its surface and
            // rests on a bed at least 3 thick.
            for i in cluster.islands.iter() {
                for (x, z, _) in island_columns(&isl, i, 1) {
                    let c = isl.column(x, z).unwrap();
                    assert!(!c.fall, "seed {seed} fall column at ({x}, {z})");
                    columns += 1;
                    let Some(level) = c.water_top else {
                        continue;
                    };
                    assert!(c.top - c.bottom >= 3 && level > c.top);
                    for y in c.top + 1..=level {
                        for (dx, dz) in [(1, 0), (-1, 0), (0, 1), (0, -1)] {
                            assert!(
                                held_at(&isl, x + dx, y, z + dz),
                                "seed {seed} water at ({x}, {y}, {z}) open towards ({dx}, {dz})"
                            );
                        }
                    }
                }
            }
            if cluster.ponds.is_empty() {
                continue;
            }
            for pond in cluster.ponds.iter() {
                let i = &cluster.islands[pond.island];
                ponds += 1;
                low += usize::from(i.level < 300.0);
                jungle += usize::from(i.style == IslandStyle::Jungle);
            }
            // Block level, every chunk the cluster touches: each water block above the sea is
            // pond water of its column, rests on solid or water, and is held on all four sides.
            written_here += 1;
            for (cx, cz) in cluster_chunks(&cluster.layout) {
                let mut chunk = MockChunk::new(cx, cz);
                isl.write_chunk(&mut chunk, &p);
                for lz in 0..16 {
                    for lx in 0..16 {
                        let (x, z) = (cx * 16 + lx, cz * 16 + lz);
                        let col = chunk.column(lx, lz);
                        let sea = (SEA_TOP + 1 - MIN_Y) as usize;
                        for (k, &id) in col.iter().enumerate().skip(sea) {
                            if !p.is_water(id) {
                                continue;
                            }
                            let y = k as i32 + MIN_Y;
                            water_blocks += 1;
                            let c = isl.column(x, z).unwrap_or_else(|| {
                                panic!("seed {seed} water off the islands at ({x}, {y}, {z})")
                            });
                            assert!(
                                c.water_top.is_some_and(|w| c.top < y && y <= w),
                                "seed {seed} stray water at ({x}, {y}, {z}): {c:?}"
                            );
                            assert!(y > c.bottom, "water below the island at ({x}, {y}, {z})");
                            let below = col[k - 1];
                            assert!(p.is_solid(below) || p.is_water(below));
                            for (dx, dz) in [(1, 0), (-1, 0), (0, 1), (0, -1)] {
                                let (nx, nz) = (lx + dx, lz + dz);
                                let held = if (0..16).contains(&nx) && (0..16).contains(&nz) {
                                    let n = chunk.at(nx, y, nz);
                                    p.is_solid(n) || p.is_water(n)
                                } else {
                                    held_at(&isl, x + dx, y, z + dz)
                                };
                                assert!(held, "seed {seed} leak at ({x}, {y}, {z}) ({dx}, {dz})");
                            }
                        }
                    }
                }
            }
        }
    }
    assert!(columns > 100_000, "only {columns} columns");
    assert!(
        ponds >= 10 && water_blocks > 500,
        "{ponds} ponds, {water_blocks} water"
    );
    assert!(
        low >= 1 && jungle >= 2,
        "{low} low and {jungle} jungle ponds"
    );
}

// ---------------------------------------------------------------------------------------------
// Density and patchiness.

/// The survey region: the ab4d2fb 640-block cells `-47..=48` on both axes, in blocks.
const SURVEY: (i32, i32) = (-47 * 640, 49 * 640);
/// Survey tile size for the open-ocean density and patchiness check.
const TILE: i32 = 2048;

/// Kept clusters and islands of one world over the deep-ocean tiles of [`SURVEY`].
#[derive(Clone, Copy, Debug)]
struct Density {
    /// Deep-ocean tiles of the survey, and the kept clusters and islands centred in them.
    tiles: usize,
    ocean_clusters: usize,
    ocean_islands: usize,
    /// Mean kept clusters per tile of the sparsest and densest quartile, and lowest decile.
    sparse: f64,
    dense: f64,
    decile: f64,
    /// Mean primary radius of the kept clusters in the deep-ocean tiles.
    primary_r: f64,
    /// The part of the deep-ocean tiles beyond the coastal fade (clearance at least `D_FULL`),
    /// and the kept clusters and islands centred there.
    full_km2: f64,
    full_clusters: usize,
    full_islands: usize,
}

impl Density {
    fn ocean_km2(&self) -> f64 {
        self.tiles as f64 * f64::from(TILE) * f64::from(TILE) / 1e6
    }

    /// Kept clusters per 100 km^2 of open (deep) ocean.
    fn clusters_per_100km2(&self) -> f64 {
        100.0 * self.ocean_clusters as f64 / self.ocean_km2()
    }

    /// Kept islands per 100 km^2 of open (deep) ocean.
    fn islands_per_100km2(&self) -> f64 {
        100.0 * self.ocean_islands as f64 / self.ocean_km2()
    }

    fn patchiness(&self) -> f64 {
        self.dense / self.sparse
    }

    fn report(&self) -> String {
        format!(
            "{:.1} clusters/100km2, {:.1} islands/100km2 over {:.0} km2 open ocean \
             ({} tiles, {} clusters, {} islands); \
             densest/sparsest quartile {:.2} / {:.2} = {:.2}x, lowest decile {:.2}; {:.2} islands per cluster, mean primary R {:.2}",
            self.clusters_per_100km2(),
            self.islands_per_100km2(),
            self.ocean_km2(),
            self.tiles,
            self.ocean_clusters,
            self.ocean_islands,
            self.dense,
            self.sparse,
            self.patchiness(),
            self.decile,
            self.ocean_islands as f64 / self.ocean_clusters as f64,
            self.primary_r,
        )
    }
}

/// Surveys the kept clusters of a world over [`SURVEY`].
///
/// Open ocean is measured on deep-ocean tiles: [`TILE`]-sized tiles where every lattice point on
/// a 128-block grid over the tile plus a `D_FULL`-sized margin is open ocean, so the coastal
/// taper plays no part.
fn survey(seed: u64) -> Density {
    let (x0, x1) = SURVEY;
    let isl = Islands::new(seed);
    // Kept clusters centred in the tile at `(tx, tz)` (only the deep-ocean tiles are surveyed,
    // so the coastal hydro never needs sampling here): every cell whose jittered centre can
    // fall inside it.
    let mut radii = Vec::new();
    let mut kept_in = |tx: i32, tz: i32| {
        let cells = |v: i32| {
            (v - JITTER as i32 - CELL).div_euclid(CELL)
                ..=(v + TILE + JITTER as i32).div_euclid(CELL)
        };
        let (fx, fz, t) = (f64::from(tx), f64::from(tz), f64::from(TILE));
        let mut out = Vec::new();
        for j in cells(tz) {
            for i in cells(tx) {
                let Some(c) = isl.kept((i, j)) else {
                    continue;
                };
                let (x, z) = (c.layout.cx, c.layout.cz);
                if fx <= x && x < fx + t && fz <= z && z < fz + t {
                    out.push((x, z, c.islands.len()));
                    radii.push(c.islands[0].radius);
                }
            }
        }
        out
    };
    let step = 4 * LATTICE;
    let margin = 352;
    // The 3c45fa6 / 8fa07d5c open-ocean test, so the deep-ocean tiles are exactly the ones
    // `BEFORE` was measured on.
    let old_open = |i: i32, j: i32| {
        let ((ti, tj), bit) = Islands::tile_bit(i * 4, j * 4);
        isl.tile_mask(ti, tj, bit).old_fails & bit == 0
    };
    let (mut tiles, mut ocean_clusters, mut ocean_islands) = (0, 0, 0);
    let (mut full_area, mut full_clusters, mut full_islands) = (0usize, 0usize, 0usize);
    let mut per_tile = Vec::new();
    for tz in (x0..x1).step_by(TILE as usize) {
        for tx in (x0..x1).step_by(TILE as usize) {
            let g = |v: i32| (v - margin).div_euclid(step)..=(v + TILE + margin).div_euclid(step);
            let deep = g(tz).all(|j| g(tx).all(|i| old_open(i, j)));
            if !deep {
                continue;
            }
            // The part of the tile beyond the coastal fade (clearance at least `D_FULL`), on a
            // 64-block grid, and the kept clusters centred there.
            for z in (tz + 32..tz + TILE).step_by(64) {
                for x in (tx + 32..tx + TILE).step_by(64) {
                    full_area += usize::from(isl.clearance(f64::from(x), f64::from(z)) >= D_FULL);
                }
            }
            let mut n = 0;
            for (x, z, k) in kept_in(tx, tz) {
                n += 1;
                ocean_islands += k;
                if isl.clearance(x, z) >= D_FULL {
                    full_clusters += 1;
                    full_islands += k;
                }
            }
            tiles += 1;
            ocean_clusters += n;
            per_tile.push(n as f64);
        }
    }
    per_tile.sort_by(f64::total_cmp);
    let k = per_tile.len();
    assert!(k >= 12, "seed {seed}: only {k} deep-ocean tiles");
    let avg = |s: &[f64]| s.iter().sum::<f64>() / s.len() as f64;
    let q = k / 4;
    Density {
        tiles,
        ocean_clusters,
        ocean_islands,
        sparse: avg(&per_tile[..q]),
        dense: avg(&per_tile[k - q..]),
        decile: avg(&per_tile[..k.div_ceil(10)]),
        primary_r: avg(&radii),
        full_km2: full_area as f64 * 64.0 * 64.0 / 1e6,
        full_clusters,
        full_islands,
    }
}

/// Open-ocean survey of 8fa07d5c (`CELL` 288, `P_BASE` 0.54, `JITTER` 128, `CONFLICT_CELLS` 2,
/// circle-bound conflicts), measured with exactly [`survey`]:
/// `(world seed, deep-ocean tiles, kept clusters, kept islands, densest/sparsest quartile)`.
///
/// Seed 42069: 524.5 clusters and 1852.2 islands per 100 km^2, 4.81x patchiness; seed 1:
/// 573.8 clusters and 2024.9 islands per 100 km^2, 6.15x patchiness.
const BEFORE: [(u64, usize, usize, usize, f64); 2] = [
    (42069, 16, 352, 1243, 38.50 / 8.00),
    (1, 29, 698, 2463, 41.29 / 6.71),
];

#[test]
fn open_ocean_density_is_about_one_and_a_half_times_8fa07d5c_and_patchy() {
    for (seed, tiles, clusters, islands, patchiness) in BEFORE {
        let d = survey(seed);
        let before_km2 = tiles as f64 * f64::from(TILE) * f64::from(TILE) / 1e6;
        let (bc, bi) = (
            100.0 * clusters as f64 / before_km2,
            100.0 * islands as f64 / before_km2,
        );
        let (rc, ri) = (d.clusters_per_100km2() / bc, d.islands_per_100km2() / bi);
        println!(
            "seed {seed} before (8fa07d5c): {bc:.1} clusters/100km2, {bi:.1} islands/100km2 \
             over {before_km2:.0} km2 open ocean ({tiles} tiles, {clusters} clusters, \
             {islands} islands), densest/sparsest quartile {patchiness:.2}x"
        );
        println!("seed {seed} after: {}", d.report());
        println!("seed {seed} ratio: {rc:.2}x clusters, {ri:.2}x islands per km2 of open ocean");
        let (fc, fi) = (
            100.0 * d.full_clusters as f64 / d.full_km2 / bc,
            100.0 * d.full_islands as f64 / d.full_km2 / bi,
        );
        println!(
            "seed {seed} beyond D_FULL: {:.1} km2 of the tiles, {} clusters, {} islands: \
             {fc:.2}x clusters, {fi:.2}x islands per km2",
            d.full_km2, d.full_clusters, d.full_islands
        );
        // Beyond the coastal fade the density is untouched: still about 1.5x.
        assert!(
            d.full_km2 > 0.8 * d.ocean_km2(),
            "seed {seed}: {:.1} km2",
            d.full_km2
        );
        assert!(
            (1.35..=1.65).contains(&fc),
            "seed {seed}: {fc:.2}x clusters beyond D_FULL"
        );
        assert!(
            (1.35..=1.65).contains(&fi),
            "seed {seed}: {fi:.2}x islands beyond D_FULL"
        );
        // The deep-ocean tiles depend on the terrain only, so both surveys cover the same area.
        assert_eq!(d.tiles, tiles, "seed {seed}");
        assert!((1.35..=1.65).contains(&rc), "seed {seed}: {rc:.2}x clusters");
        assert!((1.35..=1.65).contains(&ri), "seed {seed}: {ri:.2}x islands");
        // Organic patchiness: clear denser archipelagos and sparser stretches of open sky,
        // without binary walls.
        let mean = d.ocean_clusters as f64 / d.tiles as f64;
        let info = d.report();
        assert!(
            (1.8..=2.8).contains(&d.patchiness()),
            "seed {seed}: patchiness {:.2}x; {info}",
            d.patchiness()
        );
        assert!(
            d.decile < 0.7 * mean,
            "lowest decile {:.2} vs mean {mean:.1} ({:.2}x); {info}",
            d.decile,
            d.decile / mean
        );
    }
}

#[test]
fn patch_multiplier_spans_its_range_with_mean_one() {
    let isl = Islands::new(SEEDS[0]);
    let (mut sum, mut n, mut lo, mut hi) = (0.0, 0usize, f64::INFINITY, 0.0f64);
    let (mut sparse, mut dense) = (0usize, 0usize);
    for j in -120..120 {
        for i in -120..120 {
            let m = isl.patch((i, j));
            assert!((PATCH_MIN..=PATCH_MAX).contains(&m), "m {m}");
            sum += m;
            n += 1;
            lo = lo.min(m);
            hi = hi.max(m);
            sparse += usize::from(m < 0.65);
            dense += usize::from(m > 1.35);
        }
    }
    let mean = sum / n as f64;
    let (sparse, dense) = (sparse as f64 / n as f64, dense as f64 / n as f64);
    println!(
        "patch multiplier: mean {mean:.3}, range {lo:.3}..{hi:.3}, \
         sparse (<0.65) {:.1}%, dense (>1.35) {:.1}%",
        100.0 * sparse,
        100.0 * dense
    );
    assert!((0.85..=1.15).contains(&mean), "mean m {mean}");
    // Covers a healthy part of the range without piling up on the clamp extremes.
    assert!(
        lo < PATCH_MIN + 0.30 && hi > PATCH_MAX - 0.30,
        "range {lo:.3}..{hi:.3} too narrow"
    );
    assert!(
        lo > PATCH_MIN + 0.01 && hi < PATCH_MAX - 0.01,
        "range {lo:.3}..{hi:.3} hits the extremes"
    );
    assert!(
        sparse > 0.15 && dense > 0.15,
        "sparse {sparse:.3}, dense {dense:.3}"
    );
}

#[test]
fn patch_multiplier_is_smooth_without_sharp_cutoffs() {
    const HALF: i32 = 120;
    let span = PATCH_MAX - PATCH_MIN;
    let extreme_margin = 0.03 * span;
    for seed in [42069u64, 1u64] {
        let isl = Islands::new(seed);
        let side = (2 * HALF) as usize;
        let mut grid = vec![0.0f64; side * side];
        let (mut lo, mut hi, mut sum) = (f64::INFINITY, 0.0f64, 0.0f64);
        let mut near_extreme = 0usize;
        for j in 0..side {
            for i in 0..side {
                let m = isl.patch((i as i32 - HALF, j as i32 - HALF));
                assert!((PATCH_MIN..=PATCH_MAX).contains(&m), "seed {seed}: m {m}");
                grid[j * side + i] = m;
                lo = lo.min(m);
                hi = hi.max(m);
                sum += m;
                if m <= PATCH_MIN + extreme_margin || m >= PATCH_MAX - extreme_margin {
                    near_extreme += 1;
                }
            }
        }
        let n = grid.len();
        let mean = sum / n as f64;
        let extreme_share = near_extreme as f64 / n as f64;

        let mut diffs = Vec::with_capacity(2 * side * (side - 1));
        for j in 0..side {
            for i in 0..side {
                let m = grid[j * side + i];
                if i + 1 < side {
                    diffs.push((m - grid[j * side + i + 1]).abs());
                }
                if j + 1 < side {
                    diffs.push((m - grid[(j + 1) * side + i]).abs());
                }
            }
        }
        diffs.sort_by(f64::total_cmp);
        let diff_mean = diffs.iter().sum::<f64>() / diffs.len() as f64;
        let p50 = quantile(&diffs, 0.50);
        let p95 = quantile(&diffs, 0.95);
        let p99 = quantile(&diffs, 0.99);
        let max_diff = *diffs.last().unwrap();
        let large_jumps = diffs.iter().filter(|&&d| d > 0.25).count() as f64 / diffs.len() as f64;

        println!(
            "seed {seed} patch smoothness: mean {mean:.3}, range {lo:.3}..{hi:.3}, \
             near-extreme (within 3% of bounds) {:.2}%, \
             adjacent |dm| mean {diff_mean:.4}, p50 {p50:.4}, p95 {p95:.4}, p99 {p99:.4}, \
             max {max_diff:.4}, >0.25 {:.3}%",
            100.0 * extreme_share,
            100.0 * large_jumps,
        );

        assert!(
            extreme_share < 0.02,
            "seed {seed}: {:.2}% of cells near extremes",
            100.0 * extreme_share
        );
        assert!(
            max_diff < 0.38,
            "seed {seed}: max adjacent |dm| = {max_diff:.4} >= 0.38"
        );
        assert!(
            p99 < 0.25,
            "seed {seed}: p99 adjacent |dm| = {p99:.4} >= 0.25"
        );
        assert!(
            large_jumps < 0.01,
            "seed {seed}: {:.3}% of adjacent pairs jump > 0.25",
            100.0 * large_jumps
        );
    }
}

// ---------------------------------------------------------------------------------------------
// Erosion: jagged rims, stepped ledges, sculpted undersides.

/// Erosion measurements of one shape (eroded or plain).
#[derive(Default, Debug)]
struct Relief {
    /// Sum of `|second difference|` of interior bottoms along rows, and the number of triples.
    d2: f64,
    triples: usize,
    /// Sum of `|step|` of the outline's first column between neighbouring rows, the number of
    /// row pairs, and the steps of at least 3 blocks.
    edge: f64,
    edge_pairs: usize,
    big_edge: usize,
    /// Neighbouring rim column pairs (plain `s < 0.2`), and those whose tops differ by at least
    /// 2 (shelf risers).
    rim_pairs: usize,
    rim_steps: usize,
    /// Ledges: a flat run of at least 3 equal bottoms ending in a step of at least 2.
    ledges: usize,
}

impl Relief {
    fn row(&mut self, cols: &[Option<(IslandColumn, f64)>]) {
        for w in cols.windows(3) {
            let [Some(l), Some(m), Some(r)] = w else {
                continue;
            };
            if m.1 > 0.25 && l.1 > 0.25 && r.1 > 0.25 {
                self.d2 += f64::from((l.0.bottom - 2 * m.0.bottom + r.0.bottom).abs());
                self.triples += 1;
            }
        }
        for w in cols.windows(2) {
            if let [Some(a), Some(b)] = w
                && a.1 < 0.2
                && b.1 < 0.2
            {
                self.rim_pairs += 1;
                self.rim_steps += usize::from((a.0.top - b.0.top).abs() >= 2);
            }
        }
        let mut run = 0;
        for w in cols.windows(2) {
            let [Some(a), Some(b)] = w else {
                run = 0;
                continue;
            };
            if a.0.bottom == b.0.bottom {
                run += 1;
            } else {
                if run >= 2 && (a.0.bottom - b.0.bottom).abs() >= 2 {
                    self.ledges += 1;
                }
                run = 0;
            }
        }
    }
}

#[test]
fn rims_and_undersides_are_eroded_stepped_and_inside_the_old_outline() {
    let (mut new, mut old) = (Relief::default(), Relief::default());
    let (mut islands_checked, mut removed, mut niches) = (0, 0usize, 0usize);
    for seed in SEEDS {
        let isl = Islands::new(seed);
        for (_, _, islands) in accepted(&isl, 6) {
            for i in islands.iter() {
                islands_checked += 1;
                let r = i.reach().ceil() as i32 + 1;
                let (cx, cz) = (i.cx.floor() as i32, i.cz.floor() as i32);
                let amp = (ROUGH_K * i.depth).min(ROUGH_MAX);
                let (mut first_new, mut first_old) = (None::<i32>, None::<i32>);
                for z in cz - r..=cz + r {
                    let (mut rn, mut ro) = (Vec::new(), Vec::new());
                    let (mut fn_, mut fo) = (None, None);
                    for x in cx - r..=cx + r {
                        let eroded = i.shape(isl.seed, x, z, true);
                        let plain = i.shape(isl.seed, x, z, false);
                        let s = 1.0 - i.rho(isl.seed, x, z);
                        if let Some(a) = eroded {
                            // Inward only: nothing outside the plain outline.
                            let b = plain.unwrap_or_else(|| panic!("({x}, {z}) outside"));
                            assert!(a.top <= b.top && a.top >= b.top - 2, "top at ({x}, {z})");
                            assert!(a.bottom >= MIN_BOTTOM && a.top - a.bottom >= 3);
                            // Bounded underside detail.
                            let bound = SCULPT_K * amp + SCULPT_PAD + 4.0 + amp;
                            assert!(
                                f64::from(b.bottom - a.bottom) <= bound + 1.0,
                                "underside at ({x}, {z}) {} below {}",
                                a.bottom,
                                b.bottom
                            );
                            niches += usize::from(i.primary && a.bottom >= b.bottom + 3 && s > 0.12);
                            fn_.get_or_insert(x);
                        } else if plain.is_some() {
                            removed += 1;
                        }
                        if plain.is_some() {
                            fo.get_or_insert(x);
                        }
                        rn.push(eroded.map(|c| (c, s)));
                        ro.push(plain.map(|c| (c, s)));
                    }
                    new.row(&rn);
                    old.row(&ro);
                    for (first, cur, rel) in [
                        (&mut first_new, fn_, &mut new),
                        (&mut first_old, fo, &mut old),
                    ] {
                        if let (Some(a), Some(b)) = (*first, cur) {
                            let step = (a - b).abs();
                            rel.edge += f64::from(step);
                            rel.edge_pairs += 1;
                            rel.big_edge += usize::from(step >= 3);
                        }
                        *first = cur;
                    }
                }
            }
        }
    }
    let mean = |r: &Relief| {
        (
            r.d2 / r.triples as f64,
            r.edge / r.edge_pairs as f64,
            r.rim_steps as f64 / r.rim_pairs as f64,
        )
    };
    let ((d2n, en, rsn), (d2o, eo, rso)) = (mean(&new), mean(&old));
    println!(
        "erosion over {islands_checked} islands: mean |d2 bottom| {d2n:.3} vs {d2o:.3} plain; \
         outline step {en:.3} vs {eo:.3} ({} vs {} steps >= 3); rim top risers >= 2 per pair \
         {rsn:.4} vs {rso:.4}; ledges {} vs {}; {removed} rim columns eroded away; {niches} \
         primary columns cut back 3+ (lips and niches)",
        new.big_edge, old.big_edge, new.ledges, old.ledges
    );
    assert!(islands_checked > 30 && new.triples > 20_000);
    assert!(d2n >= 1.3 * d2o, "underside relief {d2n:.3} vs {d2o:.3}");
    assert!(en > 1.1 * eo && new.big_edge > old.big_edge, "outline not jagged");
    assert!(rsn > 1.5 * rso, "rim tops not stepped: {rsn:.4} vs {rso:.4}");
    assert!(new.ledges > 2 * old.ledges.max(50), "too few ledges");
    assert!(removed > 1000 && niches > 100);
}

// ---------------------------------------------------------------------------------------------
// Weathering and hanging vegetation.

/// Written blocks of a set of chunks in a `y` band, for neighbour lookups across borders.
struct Written {
    y0: i32,
    y1: i32,
    chunks: FxHashMap<(i32, i32), Vec<StateId>>,
}

impl Written {
    fn at(&self, x: i32, y: i32, z: i32) -> StateId {
        if !(self.y0..=self.y1).contains(&y) {
            return 0;
        }
        let Some(c) = self.chunks.get(&(x.div_euclid(16), z.div_euclid(16))) else {
            return 0;
        };
        let h = (self.y1 - self.y0 + 1) as usize;
        c[(z.rem_euclid(16) * 16 + x.rem_euclid(16)) as usize * h + (y - self.y0) as usize]
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn weathered_blocks_and_hanging_plants_appear_and_are_supported() {
    let p = MockPalette;
    // Per style: island columns, and moss plus hanging plants on them and their faces.
    let mut cols: FxHashMap<IslandStyle, (usize, usize)> = FxHashMap::default();
    let mut seen: FxHashMap<StateId, usize> = FxHashMap::default();
    let mut taken: FxHashMap<IslandStyle, usize> = FxHashMap::default();
    let mut rim_moss = 0usize;
    for seed in SEEDS {
        let isl = Islands::new(seed);
        for cell in spiral(4000) {
            if taken.len() == 6 && taken.values().all(|&n| n >= 2) {
                break;
            }
            let Some(cluster) = isl.kept(cell) else {
                continue;
            };
            let style = cluster.islands[0].style;
            if taken.get(&style).copied().unwrap_or(0) >= 2 || cluster.layout.extent > 110.0 {
                continue;
            }
            *taken.entry(style).or_insert(0) += 1;
            let (mut y0, mut y1) = (i32::MAX, i32::MIN);
            for i in cluster.islands.iter() {
                for (_, _, c) in island_columns(&isl, i, 1) {
                    y0 = y0.min(c.bottom - 24);
                    y1 = y1.max(c.top + 2);
                }
            }
            let mut w = Written {
                y0,
                y1,
                chunks: FxHashMap::default(),
            };
            for (cx, cz) in cluster_chunks(&cluster.layout) {
                let mut chunk = MockChunk::new(cx, cz);
                isl.write_chunk(&mut chunk, &p);
                let mut band = Vec::new();
                for k in 0..256 {
                    let col = &chunk.data[k * HEIGHT as usize..(k + 1) * HEIGHT as usize];
                    band.extend_from_slice(&col[(y0 - MIN_Y) as usize..=(y1 - MIN_Y) as usize]);
                }
                w.chunks.insert((cx, cz), band);
            }
            let [bx0, bz0, bx1, bz1] = cluster.layout.bbox;
            let (gx0, gz0, gx1, gz1) = (
                bx0.floor() as i32 - 1,
                bz0.floor() as i32 - 1,
                bx1.ceil() as i32 + 1,
                bz1.ceil() as i32 + 1,
            );
            let gw = (gx1 - gx0 + 1) as usize;
            let grid: Vec<Option<IslandColumn>> = (gz0..=gz1)
                .flat_map(|z| (gx0..=gx1).map(move |x| (x, z)))
                .map(|(x, z)| isl.column(x, z))
                .collect();
            let col_at = |x: i32, z: i32| grid[(z - gz0) as usize * gw + (x - gx0) as usize];
            for z in gz0 + 1..gz1 {
                for x in gx0 + 1..gx1 {
                    let here = col_at(x, z);
                    let near = here.or_else(|| {
                        NEIGHBOURS_T
                            .iter()
                            .find_map(|&(dx, dz)| col_at(x + dx, z + dz))
                    });
                    let Some(near) = near else {
                        // No decoration reaches further than one block from an island.
                        assert!((y0..=y1).all(|y| w.at(x, y, z) == 0), "({x}, {z})");
                        continue;
                    };
                    let tally = cols.entry(near.style).or_insert((0, 0));
                    tally.0 += usize::from(here.is_some());
                    for y in y0..=y1 {
                        let id = w.at(x, y, z);
                        if id == 0 || p.is_water(id) {
                            continue;
                        }
                        *seen.entry(id).or_insert(0) += 1;
                        let moss = id == p.state(Block::MossBlock);
                        if moss || is_plant(id) {
                            tally.1 += 1;
                        }
                        if moss && here.is_some_and(|c| y < c.top) {
                            rim_moss += 1;
                        }
                        if !is_plant(id) {
                            continue;
                        }
                        let (above, below) = (w.at(x, y + 1, z), w.at(x, y - 1, z));
                        assert!(y >= MIN_BOTTOM, "plant in the sea gap at ({x}, {y}, {z})");
                        assert!(!p.is_water(above), "plant under water at ({x}, {y}, {z})");
                        assert!(
                            !p.is_solid(below),
                            "plant on a surface at ({x}, {y}, {z})"
                        );
                        if id == ROOTS {
                            assert!(p.is_solid(above), "loose roots at ({x}, {y}, {z})");
                        } else if (CAVE..CAVE + 4).contains(&id) {
                            let tip = (id - CAVE) & 1 == 1;
                            let body_above = (CAVE..CAVE + 4).contains(&above) && (above - CAVE) & 1 == 0;
                            assert!(p.is_solid(above) || body_above, "loose cave vine at ({x}, {y}, {z})");
                            assert_eq!(tip, !(CAVE..CAVE + 4).contains(&below), "({x}, {y}, {z})");
                        } else {
                            let (dx, dz) = [(0, -1), (0, 1), (1, 0), (-1, 0)][usize::from(id - VINE)];
                            assert!(
                                p.is_solid(w.at(x + dx, y, z + dz)) || above == id,
                                "loose vine at ({x}, {y}, {z})"
                            );
                        }
                    }
                }
            }
        }
    }
    let count = |id: StateId| seen.get(&id).copied().unwrap_or(0);
    let vines: usize = (VINE..VINE + 4).map(count).sum();
    let caves: usize = (CAVE..CAVE + 4).map(count).sum();
    let berries = count(CAVE + 2) + count(CAVE + 3);
    let rate = |s: IslandStyle| {
        let (c, d) = cols.get(&s).copied().unwrap_or((0, 0));
        d as f64 / c.max(1) as f64
    };
    println!(
        "weathering: {} cobble, {} mossy cobble, {} rooted dirt, {rim_moss} moss below tops, \
         {vines} vines, {caves} cave vines ({berries} with berries), {} hanging roots; \
         moss+plants per column: {:?}",
        count(COBBLE),
        count(MOSSY_COBBLE),
        count(ROOTED),
        count(ROOTS),
        [
            IslandStyle::Jungle,
            IslandStyle::Forest,
            IslandStyle::Meadow,
            IslandStyle::Cherry,
            IslandStyle::Plains,
            IslandStyle::Savanna
        ]
        .map(|s| (s, (1000.0 * rate(s)).round() / 1000.0))
    );
    assert!(taken.len() == 6, "styles sampled: {taken:?}");
    for (id, what) in [
        (COBBLE, "cobblestone"),
        (MOSSY_COBBLE, "mossy cobblestone"),
        (ROOTED, "rooted dirt"),
        (ROOTS, "hanging roots"),
    ] {
        assert!(count(id) > 20, "too little {what}: {}", count(id));
    }
    assert!(rim_moss > 100 && vines > 200 && caves > 20 && berries > 0);
    assert!(
        rate(IslandStyle::Savanna) < 0.3 * rate(IslandStyle::Jungle),
        "savanna {} vs jungle {}",
        rate(IslandStyle::Savanna),
        rate(IslandStyle::Jungle)
    );
}

const NEIGHBOURS_T: [(i32, i32); 4] = [(1, 0), (-1, 0), (0, 1), (0, -1)];

// ---------------------------------------------------------------------------------------------
// Ore veins and pond-shore sugar cane.

/// [`FullPalette`] ids: ores are `ORE + 2 * kind + deepslate` (solid), sugar cane is `CANE` (a
/// plant, not solid).
const ORE: StateId = 300;
const CANE: StateId = 180;
const ORES: [OreKind; 7] = [
    OreKind::Coal,
    OreKind::Copper,
    OreKind::Iron,
    OreKind::Gold,
    OreKind::Redstone,
    OreKind::Lapis,
    OreKind::Diamond,
];

/// The ore kind and deepslate flag of a [`FullPalette`] id.
fn ore_of(id: StateId) -> Option<(OreKind, bool)> {
    (ORE..ORE + 14)
        .contains(&id)
        .then(|| (ORES[usize::from(id - ORE) / 2], (id - ORE) % 2 == 1))
}

/// [`MockPalette`] with ores and sugar cane.
struct FullPalette;

impl BlockPalette for FullPalette {
    fn state(&self, block: Block) -> StateId {
        MockPalette.state(block)
    }
    fn water(&self, level: u8) -> StateId {
        MockPalette.water(level)
    }
    fn is_solid(&self, id: StateId) -> bool {
        MockPalette.is_solid(id)
    }
    fn is_water(&self, id: StateId) -> bool {
        MockPalette.is_water(id)
    }
    fn default_state_of(&self, id: StateId) -> StateId {
        id
    }
    fn is_stone(&self, id: StateId) -> bool {
        MockPalette.is_stone(id)
    }
    fn cobblestone(&self) -> StateId {
        COBBLE
    }
    fn mossy_cobblestone(&self) -> StateId {
        MOSSY_COBBLE
    }
    fn rooted_dirt(&self) -> StateId {
        ROOTED
    }
    fn hanging_roots(&self) -> Option<StateId> {
        MockPalette.hanging_roots()
    }
    fn cave_vines(&self, berries: bool, tip: bool) -> Option<StateId> {
        MockPalette.cave_vines(berries, tip)
    }
    fn vine(&self, support: VineSide) -> Option<StateId> {
        MockPalette.vine(support)
    }
    fn is_terracotta_or_red_sandstone(&self, _: StateId) -> bool {
        false
    }
    fn is_cliff_rock(&self, _: StateId) -> bool {
        false
    }
    fn is_soil(&self, _: StateId) -> bool {
        false
    }
    fn is_red_sandstone(&self, _: StateId) -> bool {
        false
    }
    fn ore(&self, kind: OreKind, deepslate: bool) -> Option<StateId> {
        Some(ORE + 2 * kind as StateId + StateId::from(deepslate))
    }
    fn sugar_cane(&self) -> Option<StateId> {
        Some(CANE)
    }
}

/// `chunks` written with palette `p`, kept in the `y0..=y1` band.
fn write_band(
    isl: &Islands,
    chunks: &[(i32, i32)],
    p: &impl BlockPalette,
    y0: i32,
    y1: i32,
) -> Written {
    let mut w = Written {
        y0,
        y1,
        chunks: FxHashMap::default(),
    };
    for &(cx, cz) in chunks {
        let mut chunk = MockChunk::new(cx, cz);
        isl.write_chunk(&mut chunk, p);
        let mut band = Vec::new();
        for k in 0..256 {
            let col = &chunk.data[k * HEIGHT as usize..(k + 1) * HEIGHT as usize];
            band.extend_from_slice(&col[(y0 - MIN_Y) as usize..=(y1 - MIN_Y) as usize]);
        }
        w.chunks.insert((cx, cz), band);
    }
    w
}

/// The planned ponds of the kept clusters of [`SEEDS`] (spiral scan), with their clusters and the
/// number of their shore columns with sugar cane (from the column stacks), until `done` holds.
fn ponds_until(
    mut done: impl FnMut(&[(u64, Arc<Cluster>, write::Pond, usize)]) -> bool,
) -> Vec<(u64, Arc<Cluster>, write::Pond, usize)> {
    let mut out = Vec::new();
    for seed in SEEDS {
        let isl = Islands::new(seed);
        for cell in spiral(4000) {
            let Some(cluster) = isl.kept(cell) else {
                continue;
            };
            for &pond in cluster.ponds.iter() {
                let r = pond.rp2.sqrt().ceil() as i32 + 1;
                let mut stalks = 0;
                for z in pond.z - r..=pond.z + r {
                    for x in pond.x - r..=pond.x + r {
                        stalks += usize::from(
                            isl.stack_at(x, z, true)
                                .iter()
                                .any(|&(_, c)| c == Cell::SugarCane),
                        );
                    }
                }
                out.push((seed, cluster.clone(), pond, stalks));
                if done(&out) {
                    return out;
                }
            }
        }
    }
    out
}

#[test]
fn ores_and_sugar_cane_match_column_stacks_in_any_chunk_order() {
    let (seed, cluster, ..) = ponds_until(|p| p.last().is_some_and(|p| p.3 > 0))
        .pop()
        .filter(|p| p.3 > 0)
        .expect("a pond with sugar cane");
    let chunks = cluster_chunks(&cluster.layout);
    let mut reversed = chunks.clone();
    reversed.reverse();
    let mut shuffled = chunks.clone();
    shuffled.sort_by_key(|&(cx, cz)| (cx.rem_euclid(3), -cz, cx));
    let oracle = Islands::new(seed);
    let warm = Islands::new(seed);
    let (mut ores, mut cane) = (0usize, 0usize);
    let mut digests: Vec<Vec<((i32, i32), u64)>> = Vec::new();
    for (isl, order) in [
        (&warm, &chunks),
        (&warm, &reversed),
        (&Islands::new(seed), &shuffled),
    ] {
        let mut d = Vec::new();
        for &(cx, cz) in order {
            let mut chunk = MockChunk::new(cx, cz);
            isl.write_chunk(&mut chunk, &FullPalette);
            for lz in 0..16 {
                for lx in 0..16 {
                    let (x, z) = (cx * 16 + lx, cz * 16 + lz);
                    let got = chunk.column(lx, lz);
                    let want = expected_with(&oracle, x, z, &FullPalette);
                    if let Some(k) = (0..HEIGHT as usize).find(|&k| got[k] != want[k]) {
                        panic!(
                            "seed {seed} column ({x}, {z}) y {}: {} vs {}",
                            k as i32 + MIN_Y,
                            got[k],
                            want[k]
                        );
                    }
                    ores += got.iter().filter(|&&id| ore_of(id).is_some()).count();
                    cane += got.iter().filter(|&&id| id == CANE).count();
                }
            }
            d.push(((cx, cz), chunk.digest()));
        }
        d.sort_unstable();
        digests.push(d);
    }
    assert!(ores > 300 && cane > 0, "{ores} ores, {cane} sugar cane");
    assert_eq!(digests[0], digests[1]);
    assert_eq!(digests[0], digests[2]);
}

#[test]
#[allow(clippy::too_many_lines)]
fn ores_replace_only_island_rock_and_follow_their_rarity() {
    let fp = FullPalette;
    let rocks = [Block::Stone, Block::Andesite, Block::Tuff, Block::Deepslate].map(|b| fp.state(b));
    let deepslate = fp.state(Block::Deepslate);
    let mut count: FxHashMap<OreKind, usize> = FxHashMap::default();
    let (mut rock, mut deep, mut low_deep, mut underside, mut cliff) = (0usize, 0, 0, 0, 0);
    // Vein sizes: 6-connected same-kind pockets of coal.
    let mut pockets: Vec<usize> = Vec::new();
    let mut clusters = 0;
    for seed in SEEDS {
        let isl = Islands::new(seed);
        let mut here = 0;
        for cell in spiral(4000) {
            if here == 2 {
                break;
            }
            let Some(cluster) = isl.kept(cell) else {
                continue;
            };
            if cluster.ponds.is_empty() {
                continue;
            }
            here += 1;
            clusters += 1;
            let (mut y0, mut y1) = (i32::MAX, i32::MIN);
            for i in cluster.islands.iter() {
                for (_, _, c) in island_columns(&isl, i, 1) {
                    y0 = y0.min(c.bottom - 1);
                    y1 = y1.max(c.top + 4);
                }
            }
            let chunks = cluster_chunks(&cluster.layout);
            let base = write_band(&isl, &chunks, &MockPalette, y0, y1);
            let full = write_band(&isl, &chunks, &fp, y0, y1);
            let [bx0, bz0, bx1, bz1] = cluster.layout.bbox;
            let mut seen_coal = rustc_hash::FxHashSet::default();
            for z in bz0.floor() as i32..=bz1.ceil() as i32 {
                for x in bx0.floor() as i32..=bx1.ceil() as i32 {
                    let notch = (y0..=y1).any(|y| full.at(x, y, z) == CANE);
                    let wet =
                        |x: i32, z: i32| isl.column(x, z).is_some_and(|c| c.water_top.is_some());
                    let by_pond =
                        wet(x, z) || NEIGHBOURS_T.iter().any(|&(dx, dz)| wet(x + dx, z + dz));
                    for y in y0..=y1 {
                        let (a, b) = (base.at(x, y, z), full.at(x, y, z));
                        rock += usize::from(rocks.contains(&a));
                        let Some((kind, ds)) = ore_of(b) else {
                            // Only the sugar cane notches change anything else.
                            assert!(a == b || notch, "({x}, {y}, {z}): {a} -> {b}");
                            continue;
                        };
                        assert!(rocks.contains(&a), "ore over {a} at ({x}, {y}, {z})");
                        assert!(!by_pond && !notch, "ore by a pond at ({x}, {y}, {z})");
                        assert_eq!(ds, a == deepslate, "({x}, {y}, {z})");
                        *count.entry(kind).or_insert(0) += 1;
                        let c = isl.column(x, z).unwrap();
                        if ds {
                            deep += 1;
                            low_deep += usize::from(
                                f64::from(y - c.bottom) < 0.35 * f64::from(c.top - c.bottom),
                            );
                        }
                        let open = |dx: i32, dy: i32, dz: i32| {
                            !fp.is_solid(full.at(x + dx, y + dy, z + dz))
                        };
                        let side = NEIGHBOURS_T.iter().any(|&(dx, dz)| open(dx, 0, dz));
                        let exposed = side || open(0, 1, 0) || open(0, -1, 0);
                        if matches!(kind, OreKind::Coal | OreKind::Copper | OreKind::Iron) {
                            underside += usize::from(open(0, -1, 0));
                            cliff += usize::from(side);
                        } else {
                            assert!(!exposed, "exposed {kind:?} at ({x}, {y}, {z})");
                            let primary = isl
                                .chunk_clusters(x.div_euclid(16), z.div_euclid(16))
                                .iter()
                                .find_map(|cl| {
                                    write::cluster_column(isl.seed, cl, x, z)
                                        .map(|(n, _)| cl.islands[n].primary)
                                })
                                .unwrap();
                            assert!(
                                primary
                                    && c.top - y >= 3
                                    && y - c.bottom >= 2
                                    && c.top - c.bottom + 1 >= 12,
                                "{kind:?} outside the deep core at ({x}, {y}, {z}): {c:?}"
                            );
                        }
                        if kind == OreKind::Coal && seen_coal.insert((x, y, z)) {
                            let (mut stack, mut n) = (vec![(x, y, z)], 0);
                            while let Some((px, py, pz)) = stack.pop() {
                                n += 1;
                                for (dx, dy, dz) in [
                                    (1, 0, 0),
                                    (-1, 0, 0),
                                    (0, 1, 0),
                                    (0, -1, 0),
                                    (0, 0, 1),
                                    (0, 0, -1),
                                ] {
                                    let q = (px + dx, py + dy, pz + dz);
                                    if ore_of(full.at(q.0, q.1, q.2))
                                        .is_some_and(|o| o.0 == OreKind::Coal)
                                        && seen_coal.insert(q)
                                    {
                                        stack.push(q);
                                    }
                                }
                            }
                            pockets.push(n);
                        }
                    }
                }
            }
        }
    }
    let n = |k: OreKind| count.get(&k).copied().unwrap_or(0);
    let mean = pockets.iter().sum::<usize>() as f64 / pockets.len().max(1) as f64;
    let single = pockets.iter().filter(|&&n| n == 1).count() as f64 / pockets.len().max(1) as f64;
    println!(
        "ores in {rock} rock blocks of {clusters} clusters: {:?}; {deep} deepslate ({low_deep} low), \
         {underside} on undersides, {cliff} on side faces; coal pockets: mean {mean:.2}, \
         {:.0}% single, max {}",
        ORES.map(|k| (
            k,
            n(k),
            format!("{:.4}%", 100.0 * n(k) as f64 / rock as f64)
        )),
        100.0 * single,
        pockets.iter().max().unwrap_or(&0)
    );
    let rare = [OreKind::Gold, OreKind::Redstone, OreKind::Lapis];
    assert!(ORES.iter().all(|&k| n(k) > 0), "{count:?}");
    assert!(n(OreKind::Coal) > n(OreKind::Copper) && n(OreKind::Coal) > n(OreKind::Iron));
    for k in rare {
        assert!(
            n(OreKind::Copper).min(n(OreKind::Iron)) > 4 * n(k),
            "{k:?} not rare: {count:?}"
        );
        assert!(
            n(k) > n(OreKind::Diamond),
            "{k:?} rarer than diamond: {count:?}"
        );
    }
    let share = n(OreKind::Coal) as f64 / rock as f64;
    assert!((0.004..0.02).contains(&share), "coal share {share}");
    assert!(low_deep > 50, "{low_deep} deepslate ores in low keels");
    assert!(
        underside > 20 && cliff > 100,
        "{underside} underside, {cliff} cliff ores"
    );
    assert!(
        (2.0..8.0).contains(&mean) && single < 0.4,
        "coal pockets {mean} ({single} single)"
    );
}

#[test]
fn sugar_cane_stands_beside_pond_water_and_ponds_stay_held() {
    let fp = FullPalette;
    let ponds = ponds_until(|_| false);
    let with = ponds.iter().filter(|p| p.3 > 0).count();
    let share = with as f64 / ponds.len() as f64;
    println!("sugar cane on {with} of {} ponds", ponds.len());
    assert!(ponds.len() >= 20, "only {} ponds", ponds.len());
    assert!(
        (0.3..=0.6).contains(&share),
        "sugar cane on {with} of {} ponds",
        ponds.len()
    );
    for p in &ponds {
        assert!(p.3 <= 4, "{} stalks at pond {:?}", p.3, p.2);
    }
    let supports = [
        Block::GrassBlock,
        Block::Dirt,
        Block::CoarseDirt,
        Block::Podzol,
        Block::MossBlock,
        Block::Sand,
    ]
    .map(|b| fp.state(b));
    let (mut stalks, mut checked) = (0usize, 0usize);
    // Every pond with cane, and a few without, written out.
    for (seed, _, pond, n) in ponds
        .iter()
        .filter(|p| p.3 > 0)
        .take(12)
        .chain(ponds.iter().filter(|p| p.3 == 0).take(4))
    {
        checked += 1;
        let isl = Islands::new(*seed);
        let r = pond.rp2.sqrt().ceil() as i32 + 2;
        let (px, pz, level) = (pond.x, pond.z, pond.level);
        let mut chunks = Vec::new();
        for z in (pz - r - 1).div_euclid(16)..=(pz + r + 1).div_euclid(16) {
            for x in (px - r - 1).div_euclid(16)..=(px + r + 1).div_euclid(16) {
                chunks.push((x, z));
            }
        }
        let w = write_band(&isl, &chunks, &fp, level - 40, level + 10);
        let mut here = 0;
        for z in pz - r..=pz + r {
            for x in px - r..=px + r {
                for y in level - 39..=level + 9 {
                    let id = w.at(x, y, z);
                    if fp.is_water(id) {
                        assert!(y <= level, "water above the pond at ({x}, {y}, {z})");
                        for (dx, dy, dz) in
                            [(1, 0, 0), (-1, 0, 0), (0, 0, 1), (0, 0, -1), (0, -1, 0)]
                        {
                            let n = w.at(x + dx, y + dy, z + dz);
                            assert!(
                                fp.is_water(n) || fp.is_solid(n),
                                "pond leaks at ({x}, {y}, {z})"
                            );
                        }
                    }
                    if id != CANE || w.at(x, y - 1, z) == CANE {
                        continue;
                    }
                    // The bottom of a stalk: on a support beside water at the same height.
                    here += 1;
                    let ground = w.at(x, y - 1, z);
                    assert!(
                        supports.contains(&ground) || ground == ROOTED,
                        "cane on {ground} at ({x}, {y}, {z})"
                    );
                    assert!(
                        NEIGHBOURS_T.iter().any(|&(dx, dz)| fp.is_water(w.at(
                            x + dx,
                            y - 1,
                            z + dz
                        ))),
                        "cane support without water at ({x}, {}, {z})",
                        y - 1
                    );
                    assert_eq!(y, level + 1);
                    let len = (y..).take_while(|&y| w.at(x, y, z) == CANE).count();
                    assert!((1..=3).contains(&len), "stalk of {len} at ({x}, {y}, {z})");
                    assert_eq!(w.at(x, y + len as i32, z), 0);
                }
            }
        }
        assert_eq!(here, *n, "pond {pond:?}");
        stalks += here;
    }
    assert!(checked == 16 && stalks >= 12, "{stalks} stalks");
}

// ---------------------------------------------------------------------------------------------
// Shape variety.

/// Plain-shape measurements of one island.
#[derive(Debug, Default, Clone)]
struct Form {
    /// `sqrt(l2 / l1)` of the column covariance.
    elong: f64,
    /// Column count over the lattice points of the columns' convex hull.
    convex: f64,
    /// Centroid offset from the centre, over `R`.
    asym: f64,
    /// Gradient of the least-squares plane through the tops (blocks per block).
    tilt: f64,
    /// Separate peaks of the top and roots of the underside (6-block cell maxima / minima in
    /// the upper / lower half of the relief).
    peaks: usize,
    roots: usize,
    /// Share of interior columns (`s > 0.3`) within 1 of the modal top.
    flat: f64,
    /// Offset of the lowest bottom from the centroid, over `R`.
    keel: f64,
    /// Highest top minus lowest bottom, over `R`.
    depth: f64,
    /// Share of columns in the largest 4-connected component.
    connected: f64,
}

/// Lattice points inside the convex hull of `pts` (Pick: `A + B / 2 + 1`, with the hull
/// perimeter for `B`).
fn hull_points(pts: &[(i32, i32)]) -> f64 {
    let mut p: Vec<(i64, i64)> = pts.iter().map(|&(x, z)| (i64::from(x), i64::from(z))).collect();
    p.sort_unstable();
    p.dedup();
    if p.len() < 3 {
        return p.len() as f64;
    }
    let cross = |o: (i64, i64), a: (i64, i64), b: (i64, i64)| {
        (a.0 - o.0) * (b.1 - o.1) - (a.1 - o.1) * (b.0 - o.0)
    };
    let mut hull: Vec<(i64, i64)> = Vec::new();
    for pass in 0..2 {
        let start = hull.len();
        let iter: Box<dyn Iterator<Item = &(i64, i64)>> =
            if pass == 0 { Box::new(p.iter()) } else { Box::new(p.iter().rev()) };
        for &q in iter {
            while hull.len() >= start + 2 && cross(hull[hull.len() - 2], hull[hull.len() - 1], q) <= 0 {
                hull.pop();
            }
            hull.push(q);
        }
        hull.pop();
    }
    let (mut area2, mut perim) = (0i64, 0.0f64);
    for k in 0..hull.len() {
        let (a, b) = (hull[k], hull[(k + 1) % hull.len()]);
        area2 += a.0 * b.1 - b.0 * a.1;
        perim += (((b.0 - a.0).pow(2) + (b.1 - a.1).pow(2)) as f64).sqrt();
    }
    area2.abs() as f64 / 2.0 + perim / 2.0 + 1.0
}

/// Cell extrema of a field over 6-block cells fully inside the island: how many cells are
/// strict extrema of their 8 neighbours within the outer half of the relief (`sign` 1 for
/// maxima of tops, -1 for minima of bottoms).
fn cell_extrema(cols: &FxHashMap<(i32, i32), (i32, i32)>, x0: i32, z0: i32, n: i32, sign: f64, top: bool) -> usize {
    const C: i32 = 6;
    let w = n / C + 1;
    let mut cells = vec![None::<f64>; (w * w) as usize];
    for j in 0..w {
        for i in 0..w {
            let mut sum = 0.0;
            let mut full = true;
            'cell: for dz in 0..C {
                for dx in 0..C {
                    let Some(&(t, b)) = cols.get(&(x0 + i * C + dx, z0 + j * C + dz)) else {
                        full = false;
                        break 'cell;
                    };
                    sum += f64::from(if top { t } else { b });
                }
            }
            if full {
                cells[(j * w + i) as usize] = Some(sign * sum / f64::from(C * C));
            }
        }
    }
    let vals: Vec<f64> = cells.iter().flatten().copied().collect();
    if vals.is_empty() {
        return 0;
    }
    let hi = vals.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let lo = vals.iter().copied().fold(f64::INFINITY, f64::min);
    let mut count = 0;
    for j in 1..w - 1 {
        for i in 1..w - 1 {
            let Some(v) = cells[(j * w + i) as usize] else {
                continue;
            };
            if v < lo + 0.5 * (hi - lo) || hi - lo < 3.0 {
                continue;
            }
            let peak = (-1..=1).all(|dj| {
                (-1..=1).all(|di| {
                    (di == 0 && dj == 0)
                        || cells[((j + dj) * w + i + di) as usize].is_some_and(|u| u < v)
                })
            });
            count += usize::from(peak);
        }
    }
    count
}

/// Plain-shape measurements of island `i`.
fn form_of(seed: u64, i: &Island) -> Form {
    let r = i.reach().ceil() as i32 + 1;
    let (cx, cz) = (i.cx.floor() as i32, i.cz.floor() as i32);
    let mut cols = FxHashMap::default();
    for z in cz - r..=cz + r {
        for x in cx - r..=cx + r {
            if let Some(c) = i.shape(seed, x, z, false) {
                cols.insert((x, z), (c.top, c.bottom));
            }
        }
    }
    let n = cols.len() as f64;
    let (mut mx, mut mz) = (0.0, 0.0);
    for &(x, z) in cols.keys() {
        mx += f64::from(x) + 0.5;
        mz += f64::from(z) + 0.5;
    }
    let (mx, mz) = (mx / n, mz / n);
    let (mut sxx, mut szz, mut sxz, mut sxt, mut szt, mut st) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    let (mut lowest, mut top_max, mut bot_min) = ((0.0, 0.0), i32::MIN, i32::MAX);
    for (&(x, z), &(t, b)) in &cols {
        let (dx, dz) = (f64::from(x) + 0.5 - mx, f64::from(z) + 0.5 - mz);
        sxx += dx * dx;
        szz += dz * dz;
        sxz += dx * dz;
        sxt += dx * f64::from(t);
        szt += dz * f64::from(t);
        st += f64::from(t);
        top_max = top_max.max(t);
        if b < bot_min {
            bot_min = b;
            lowest = (dx, dz);
        }
    }
    let _ = st;
    let (a, c, b) = (sxx / n, szz / n, sxz / n);
    let tr = 0.5 * (a + c);
    let disc = (0.25 * (a - c) * (a - c) + b * b).sqrt();
    let elong = ((tr - disc).max(0.0) / (tr + disc)).sqrt();
    let det = sxx * szz - sxz * sxz;
    let (gx, gz) = ((sxt * szz - szt * sxz) / det, (szt * sxx - sxt * sxz) / det);
    let pts: Vec<(i32, i32)> = cols.keys().copied().collect();
    let convex = n / hull_points(&pts);
    // Modal top of the interior.
    let mut hist: FxHashMap<i32, usize> = FxHashMap::default();
    let mut interior = Vec::new();
    for (&(x, z), &(t, _)) in &cols {
        if 1.0 - i.rho(seed, x, z) > 0.3 {
            *hist.entry(t).or_default() += 1;
            interior.push(t);
        }
    }
    let flat = hist.iter().max_by_key(|&(t, k)| (*k, *t)).map_or(0.0, |(&m, _)| {
        interior.iter().filter(|&&t| (t - m).abs() <= 1).count() as f64 / interior.len() as f64
    });
    // Largest 4-connected component.
    let mut seen: FxHashMap<(i32, i32), bool> = FxHashMap::default();
    let mut best = 0usize;
    for &start in cols.keys() {
        if seen.contains_key(&start) {
            continue;
        }
        let (mut stack, mut size) = (vec![start], 0usize);
        seen.insert(start, true);
        while let Some((x, z)) = stack.pop() {
            size += 1;
            for (dx, dz) in [(1, 0), (-1, 0), (0, 1), (0, -1)] {
                let q = (x + dx, z + dz);
                if cols.contains_key(&q) && !seen.contains_key(&q) {
                    seen.insert(q, true);
                    stack.push(q);
                }
            }
        }
        best = best.max(size);
    }
    let (x0, z0, w) = (cx - r, cz - r, 2 * r + 1);
    Form {
        elong,
        convex,
        asym: ((mx - i.cx).powi(2) + (mz - i.cz).powi(2)).sqrt() / i.radius,
        tilt: (gx * gx + gz * gz).sqrt(),
        peaks: cell_extrema(&cols, x0, z0, w, 1.0, true),
        roots: cell_extrema(&cols, x0, z0, w, -1.0, false),
        flat,
        keel: (lowest.0 * lowest.0 + lowest.1 * lowest.1).sqrt() / i.radius,
        depth: f64::from(top_max - bot_min) / i.radius,
        connected: best as f64 / n,
    }
}

/// The primaries of the first `want` candidate layouts of every seed (hash-only, no ocean
/// check), with their seeds.
fn sample_primaries(want: usize) -> Vec<(u64, Island)> {
    let mut out = Vec::new();
    for seed in SEEDS {
        let isl = Islands::new(seed);
        let mut found = 0;
        for cell in spiral(4000) {
            if let Some(l) = isl.layout(cell) {
                out.push((isl.seed, l.islands[0]));
                found += 1;
                if found >= want {
                    break;
                }
            }
        }
    }
    out
}

#[test]
fn island_shapes_vary_widely() {
    let sample = sample_primaries(150);
    let forms: Vec<Form> = sample.iter().map(|(s, i)| form_of(*s, i)).collect();
    let n = forms.len() as f64;
    let q = |f: &dyn Fn(&Form) -> f64| {
        let mut v: Vec<f64> = forms.iter().map(f).collect();
        v.sort_by(f64::total_cmp);
        (quantile(&v, 0.1), quantile(&v, 0.5), quantile(&v, 0.9))
    };
    let share = |f: &dyn Fn(&Form) -> bool| forms.iter().filter(|x| f(x)).count() as f64 / n;
    let elong = q(&|f| f.elong);
    let convex = q(&|f| f.convex);
    let asym = q(&|f| f.asym);
    let tilt = q(&|f| f.tilt);
    let keel = q(&|f| f.keel);
    let depth = q(&|f| f.depth);
    let flat = q(&|f| f.flat);
    let nonconvex = share(&|f| f.convex < 0.85);
    let peaks = share(&|f| f.peaks >= 2);
    let roots = share(&|f| f.roots >= 2);
    let flats = share(&|f| f.flat > 0.6);
    let tilted = share(&|f| f.tilt > 0.08);
    let crumbs = share(&|f| f.connected < 0.97);
    let roots3 = share(&|f| f.roots >= 3);
    let spread = |q: (f64, f64, f64)| q.2 - q.0;
    for ((_, i), f) in sample.iter().zip(&forms) {
        if f.connected < 0.97 {
            println!("broken {:?} R {:.1}: {:.3} connected", i.archetype(), i.radius, f.connected);
        }
    }
    println!(
        "shape variety over {n} primaries (p10/p50/p90): elongation {elong:.3?}, convexity \
         {convex:.3?}, centroid offset {asym:.3?}, top tilt {tilt:.3?}, keel offset {keel:.3?}, \
         depth/R {depth:.3?}, interior flatness {flat:.3?}; shares: non-convex (< 0.85) \
         {nonconvex:.3}, multi-peak {peaks:.3}, multi-root {roots:.3}, mesa-flat (> 0.6) \
         {flats:.3}, tilted (> 0.08) {tilted:.3}, broken (< 97% connected) {crumbs:.3}, \
         3+ roots {roots3:.3}"
    );
    // 0ccd4d88 over the same sample: elongation (0.704, 0.825, 0.934), convexity (0.900,
    // 0.933, 0.955), centroid offset (0.022, 0.056, 0.102), top tilt (0.008, 0.024, 0.052),
    // keel offset (0.028, 0.081, 0.186), depth/R (1.256, 1.468, 1.673), interior flatness
    // (0.502, 0.659, 0.832); non-convex 0.000, multi-peak 0.033, multi-root 0.384, tilted
    // 0.009, broken 0.000.
    assert!(n >= 400.0);
    assert!(elong.0 <= 0.55 && spread(elong) >= 0.33, "elongation {elong:?}");
    assert!(nonconvex >= 0.15, "non-convex share {nonconvex}");
    assert!(asym.2 >= 0.12, "centroid offset {asym:?}");
    assert!(tilted >= 0.2 && tilt.2 >= 0.1, "tilt {tilt:?}, share {tilted}");
    assert!(peaks >= 0.15, "multi-peak share {peaks}");
    assert!(flat.2 >= 0.95, "flatness {flat:?}");
    assert!(keel.2 >= 0.3, "keel offset {keel:?}");
    assert!(roots >= 0.43, "multi-root share {roots}");
    assert!(spread(depth) >= 0.5, "depth spread {depth:?}");
    assert!(crumbs == 0.0, "broken share {crumbs}");
}

#[test]
fn archetypes_follow_their_weights_and_outlines_keep_their_bounds() {
    let sample = sample_primaries(150);
    let mut counts: FxHashMap<Archetype, usize> = FxHashMap::default();
    let (mut large, mut rim, mut clipped, mut inner_pts) = (0usize, 0usize, 0usize, 0usize);
    for (seed, i) in &sample {
        if i.radius >= LARGE_R {
            large += 1;
            *counts.entry(i.archetype()).or_default() += 1;
        }
        let r = i.reach().ceil() as i32 + 1;
        let (cx, cz) = (i.cx.floor() as i32, i.cz.floor() as i32);
        for z in cz - r..=cz + r {
            for x in cx - r..=cx + r {
                let (dx, dz) = (f64::from(x) + 0.5 - i.cx, f64::from(z) + 0.5 - i.cz);
                let a = (dx * i.axis.0 + dz * i.axis.1) / i.radius;
                let c = (-dx * i.axis.1 + dz * i.axis.0) / (i.radius * i.aspect);
                let e = (a * a + c * c).sqrt();
                let rho = i.rho(*seed, x, z);
                if rho < 1.0 {
                    // Inside the bounding ellipse `reach`, `support` and the layout rely on.
                    assert!(e < OUTLINE_K, "{:?} column outside its ellipse", i.archetype());
                    if rho > 0.9 {
                        rim += 1;
                        clipped += usize::from(rho == e / OUTLINE_K);
                    }
                }
                // The certain-conflict shortcut never claims a column that is not there.
                if e < i.dials.inner {
                    inner_pts += 1;
                    assert!(rho < 1.0, "{:?} inner point outside", i.archetype());
                }
            }
        }
    }
    let mut table: Vec<_> = counts.iter().map(|(a, k)| (format!("{a:?}"), *k)).collect();
    table.sort();
    let clip = clipped as f64 / rim as f64;
    println!(
        "archetypes of {large} large primaries: {table:?}; clip active on {:.2}% of {rim} rim \
         columns; {inner_pts} inner points checked",
        100.0 * clip
    );
    let weights = [
        (Archetype::Blob, 0.22),
        (Archetype::Ridge, 0.15),
        (Archetype::Crescent, 0.13),
        (Archetype::Lobed, 0.15),
        (Archetype::Mesa, 0.12),
        (Archetype::Tilted, 0.13),
        (Archetype::Split, 0.10),
    ];
    for (a, w) in weights {
        let p = counts.get(&a).copied().unwrap_or(0) as f64 / large as f64;
        assert!(p > 0.4 * w && p < 0.35, "{a:?}: {p:.3} of large primaries (weight {w})");
    }
    assert!(clip < 0.03, "clip active on {clip:.4} of rim columns");
    assert!(inner_pts > 100_000);
}
