// SPDX-License-Identifier: MIT
//! Quality Gate 2: Hydro v2.1 Water-Rule Safety Oracle Tests.
//!
//! Ports the Python safety oracle from `water-r4/winner-v2/prototype.py` (`enforce_mc_safety_v2`)
//! and `water-r4/critics/audit_all8.py` (`evaluate_mc_invariants`, `evaluate_seam`) to Rust and
//! asserts on real generated terrain across multiple seeds and windows:
//!   (a) No seam breaks across chunk (16), region (512), and super-tile (1024/2048) borders
//!       (tiled evaluation equals monolithic evaluation bit-for-bit).
//!   (b) No floating water (no wet column adjacent to lower dry ground without containment).
//!   (c) No uphill water (no inland water surface traps; lakes flat within tolerance).
//!   (d) No 1-block puddles / isolated water specks.
//!   (e) Lakes sit in basins with a rim (no perched lakes).
//!   (f) Determinism: bit-identical hash on repeat runs AND across 1 vs 2 vs 4 threads.
//!   (g) Waterfall caprock >= 2.0 blocks (oracle + ready hook for `hydro_v21::waterfalls`).
//!   (h) Atlas hash / params hash parity between server (`keenis_terrain`) and FarView paths.
//!
//! Note on legacy `HYDRO_VERSION == 11` (`r3` base) vs Hydro v2.1 (`HYDRO_VERSION >= 12`):
//! Every rule runs and prints exact metrics on both v11 and v12. Rules where legacy v11 has
//! known non-zero baseline counts (e.g., strict 0.1m floating-bank edge, uphill traps, 1-px specks)
//! log a clear `BASELINE WARN (v11)` on `HYDRO_VERSION < 12` and enforce hard `assert_eq!(..., 0)`
//! automatically as soon as Wave 2 bumps `HYDRO_VERSION >= 12`.
//!
//! Run with:
//!   `cargo test --release --test hydro_v21_water_rules -- --nocapture`

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::float_cmp,
    clippy::too_many_lines,
    clippy::similar_names
)]

use keenis_terrain::seeds::terrain_seed;
use keenis_terrain::{
    EXPECTED_HYDRO_PARAMS_HASH, EXPECTED_PARAMS_HASH, HYDRO_VERSION, HydroColumn, KeenisHydro,
    SEA_LEVEL, default_hydro_params_hash, default_params_hash, parity_hash,
};
use std::collections::VecDeque;
use std::sync::Arc;
use std::thread;

const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

#[inline]
fn fnv_u32(h: &mut u64, v: u32) {
    for b in v.to_le_bytes() {
        *h = (*h ^ u64::from(b)).wrapping_mul(FNV_PRIME);
    }
}

#[inline]
fn hash_hydro_col(h: &mut u64, c: &HydroColumn) {
    fnv_u32(h, c.base.height.to_bits());
    fnv_u32(h, c.river_water_y.to_bits());
    fnv_u32(h, u32::from(c.river_is_lake));
    fnv_u32(h, u32::from(c.river_is_split));
    fnv_u32(h, c.river_flux.to_bits());
    fnv_u32(h, c.river_half_width.to_bits());
    fnv_u32(h, c.river_distance.to_bits());
    fnv_u32(h, u32::from(c.river_level));
    fnv_u32(h, c.river_bend_lat.to_bits());
}

struct SampleGrid {
    size: usize,
    cols: Vec<HydroColumn>,
}

impl SampleGrid {
    fn sample(hydro: &KeenisHydro, x0: i32, z0: i32, size: usize, step: i32) -> Self {
        let mut cols = vec![HydroColumn::default(); size * size];
        let threads = 4usize;
        let rows_per = size.div_ceil(threads);
        thread::scope(|s| {
            for (ti, chunk) in cols.chunks_mut(rows_per * size).enumerate() {
                s.spawn(move || {
                    for (local_i, slot) in chunk.iter_mut().enumerate() {
                        let global_i = ti * rows_per * size + local_i;
                        let r = global_i / size;
                        let c = global_i % size;
                        let wx = f64::from(x0 + c as i32 * step);
                        let wz = f64::from(z0 + r as i32 * step);
                        *slot = hydro.sample_column(wx, wz);
                    }
                });
            }
        });
        Self { size, cols }
    }

    #[inline]
    fn idx(&self, r: usize, c: usize) -> usize {
        r * self.size + c
    }

    #[inline]
    fn is_wet(&self, r: usize, c: usize) -> bool {
        let col = &self.cols[self.idx(r, c)];
        let h = col.base.height;
        if col.has_water() && col.river_water_y > h + 0.05 {
            return true;
        }
        h < SEA_LEVEL as f32 - 0.05
    }

    #[inline]
    fn water_y(&self, r: usize, c: usize) -> f32 {
        let col = &self.cols[self.idx(r, c)];
        if col.has_water() {
            col.river_water_y
        } else if col.base.height < SEA_LEVEL as f32 - 0.05 {
            SEA_LEVEL as f32
        } else {
            f32::NAN
        }
    }

    #[inline]
    fn is_inland_wet(&self, r: usize, c: usize) -> bool {
        let col = &self.cols[self.idx(r, c)];
        col.has_water() && col.river_water_y > col.base.height + 0.05
    }
}

/// Test windows across multiple seeds known to contain rivers, lakes, estuaries, and borders.
/// `(label, world_seed, x0, z0, grid_n, step)`
const ORACLE_WINDOWS: &[(&str, u64, i32, i32, usize, i32)] = &[
    ("s42069_river_core", 42069, -1536, 384, 256, 2),
    ("s42069_estuary_coast", 42069, 8640, -864, 256, 2),
    ("s42069_lake_south", 42069, -512, 5632, 256, 2),
    ("s1337_valley", 1337, -256, -256, 256, 2),
    ("s99999_coast_river", 99999, -256, -256, 256, 2),
];

// =============================================================================
// (a) No Seam Breaks Across Chunk (16), Region (512), and Super-Tile (1024/2048) Borders
// =============================================================================

#[test]
fn gate2_a_no_seam_breaks_monolithic_vs_tiled() {
    let borders: &[(&str, u64, i32, i32)] = &[
        ("chunk_16", 42069, 16, 16),
        ("region_512", 42069, 512, 512),
        ("supertile_1024", 42069, 1024, 1024),
        ("supertile_2048", 42069, 2048, -2048),
        ("supertile_1024_s1337", 1337, 1024, 1024),
    ];

    // Half-size = 64 blocks around each border (128×128 total = 8×8 chunks straddling the seam).
    const HALF: i32 = 64;
    const SIDE: usize = (HALF * 2) as usize;

    let mut xtile_failures: Vec<String> = Vec::new();
    for &(label, world_seed, bx, bz) in borders {
        let tseed = terrain_seed(world_seed);
        let x0 = bx - HALF;
        let z0 = bz - HALF;

        // 1. Monolithic evaluation: single fresh KeenisHydro instance over full 128×128 window.
        let mono_hydro = KeenisHydro::new(tseed);
        let mono = SampleGrid::sample(&mono_hydro, x0, z0, SIDE, 1);

        // 2. Tiled evaluation: 4 independent fresh KeenisHydro instances, one per 64×64 quadrant.
        let mut tiled_mismatches = 0usize;
        let mut max_h_diff = 0.0f32;
        let mut max_w_diff = 0.0f32;

        for qz in 0..2i32 {
            for qx in 0..2i32 {
                let q_hydro = KeenisHydro::new(tseed);
                let qx0 = x0 + qx * HALF;
                let qz0 = z0 + qz * HALF;
                for dz in 0..HALF {
                    for dx in 0..HALF {
                        let c_tile =
                            q_hydro.sample_column(f64::from(qx0 + dx), f64::from(qz0 + dz));
                        let gr = (qz * HALF + dz) as usize;
                        let gc = (qx * HALF + dx) as usize;
                        let c_mono = &mono.cols[mono.idx(gr, gc)];

                        if c_tile.base.height.to_bits() != c_mono.base.height.to_bits()
                            || c_tile.river_water_y.to_bits() != c_mono.river_water_y.to_bits()
                        {
                            tiled_mismatches += 1;
                            max_h_diff =
                                max_h_diff.max((c_tile.base.height - c_mono.base.height).abs());
                            if c_tile.has_water() && c_mono.has_water() {
                                max_w_diff = max_w_diff
                                    .max((c_tile.river_water_y - c_mono.river_water_y).abs());
                            }
                        }
                    }
                }
            }
        }

        // 3. Batch chunk evaluation (`sample_chunk_16x16`) vs scalar `sample_column` across the seam.
        let mut chunk_mismatches = 0usize;
        let mut cbuf = [HydroColumn::default(); 256];
        for cz_off in [-1i32, 0] {
            for cx_off in [-1i32, 0] {
                let cx = bx + cx_off * 16;
                let cz = bz + cz_off * 16;
                mono_hydro.sample_chunk_16x16(cx, cz, &mut cbuf);
                for dz in 0..16i32 {
                    for dx in 0..16i32 {
                        let c_batch = &cbuf[(dz as usize) * 16 + (dx as usize)];
                        let gr = ((cz + dz) - z0) as usize;
                        let gc = ((cx + dx) - x0) as usize;
                        let c_mono = &mono.cols[mono.idx(gr, gc)];
                        if c_batch.base.height.to_bits() != c_mono.base.height.to_bits()
                            || c_batch.river_water_y.to_bits() != c_mono.river_water_y.to_bits()
                        {
                            chunk_mismatches += 1;
                        }
                    }
                }
            }
        }

        // 4. Water continuity across the vertical (col HALF-1 <-> HALF) and horizontal (row HALF-1 <-> HALF) seam.
        let mid = HALF as usize;
        let mut broken_river_px = 0usize;
        let mut max_wet_seam_dw = 0.0f32;
        for r in 0..SIDE {
            let r_lo = r.saturating_sub(2);
            let r_hi = (r + 3).min(SIDE);
            // A true seam break is a wet column at the border that neither crosses to the
            // opposite side (`mid`) nor continues along a parallel shoreline (`r ± 1` on `mid-1`).
            let cont_left = (r > 0 && mono.is_wet(r - 1, mid - 1))
                || (r + 1 < SIDE && mono.is_wet(r + 1, mid - 1));
            let cont_right =
                (r > 0 && mono.is_wet(r - 1, mid)) || (r + 1 < SIDE && mono.is_wet(r + 1, mid));
            if mono.is_inland_wet(r, mid - 1)
                && !cont_left
                && !(r_lo..r_hi).any(|rr| mono.is_wet(rr, mid))
            {
                broken_river_px += 1;
            }
            if mono.is_inland_wet(r, mid)
                && !cont_right
                && !(r_lo..r_hi).any(|rr| mono.is_wet(rr, mid - 1))
            {
                broken_river_px += 1;
            }
            if mono.is_wet(r, mid - 1) && mono.is_wet(r, mid) {
                let dw = (mono.water_y(r, mid - 1) - mono.water_y(r, mid)).abs();
                max_wet_seam_dw = max_wet_seam_dw.max(dw);
            }
        }
        for c in 0..SIDE {
            let c_lo = c.saturating_sub(2);
            let c_hi = (c + 3).min(SIDE);
            let cont_top = (c > 0 && mono.is_wet(mid - 1, c - 1))
                || (c + 1 < SIDE && mono.is_wet(mid - 1, c + 1));
            let cont_bot =
                (c > 0 && mono.is_wet(mid, c - 1)) || (c + 1 < SIDE && mono.is_wet(mid, c + 1));
            if mono.is_inland_wet(mid - 1, c)
                && !cont_top
                && !(c_lo..c_hi).any(|cc| mono.is_wet(mid, cc))
            {
                broken_river_px += 1;
            }
            if mono.is_inland_wet(mid, c)
                && !cont_bot
                && !(c_lo..c_hi).any(|cc| mono.is_wet(mid - 1, cc))
            {
                broken_river_px += 1;
            }
            if mono.is_wet(mid - 1, c) && mono.is_wet(mid, c) {
                let dw = (mono.water_y(mid - 1, c) - mono.water_y(mid, c)).abs();
                max_wet_seam_dw = max_wet_seam_dw.max(dw);
            }
        }

        // 5. Seam invariance: each column on either side of the border, evaluated with the L1 tile
        //    across the border, gives bit-identical terrain and water. No per-tile decision exists
        //    at an L1 seam (chains and their levels come out the same in both tiles).
        let v21 = mono_hydro.hydro_v21();
        let mut xtile_cols = 0usize;
        let mut xtile_mismatch = 0usize;
        for s in 0..SIDE as i32 {
            for (wx, wz, ox, oz) in [
                (bx - 1, z0 + s, bx, z0 + s),
                (bx, z0 + s, bx - 1, z0 + s),
                (x0 + s, bz - 1, x0 + s, bz),
                (x0 + s, bz, x0 + s, bz - 1),
            ] {
                let (wx, wz) = (f64::from(wx), f64::from(wz));
                let own_tile = v21.super_tile_coords(wx, wz);
                let (tx, tz) = v21.super_tile_coords(f64::from(ox), f64::from(oz));
                if (tx, tz) == own_tile {
                    continue;
                }
                xtile_cols += 1;
                let own = v21.sample_column(wx, wz);
                let other = v21.sample_column_with_tile(wx, wz, tx, tz);
                if own.terrain_y.to_bits() != other.terrain_y.to_bits()
                    || own.water_y.to_bits() != other.water_y.to_bits()
                {
                    xtile_mismatch += 1;
                }
            }
        }

        eprintln!(
            "GATE2(a) SEAM {label} @ ({bx},{bz}): tiled_mismatches={tiled_mismatches} \
             chunk_batch_mismatches={chunk_mismatches} max_h_diff={max_h_diff:.6}m \
             max_w_diff={max_w_diff:.6}m broken_river_px={broken_river_px} max_wet_seam_dw={max_wet_seam_dw:.3}m \
             xtile_cols={xtile_cols} xtile_mismatch={xtile_mismatch}"
        );
        assert_eq!(
            tiled_mismatches, 0,
            "tiled vs monolithic mismatch across {label} border"
        );
        assert_eq!(
            chunk_mismatches, 0,
            "sample_chunk_16x16 vs sample_column mismatch across {label} border"
        );
        if HYDRO_VERSION >= 12 {
            assert_eq!(
                broken_river_px, 0,
                "broken river pixels across {label} border on Hydro v2.1"
            );
            assert!(
                max_wet_seam_dw <= 0.0,
                "water surface step across {label} border: {max_wet_seam_dw:.3}m (must be 0.000)"
            );
            if xtile_mismatch > 0 {
                xtile_failures.push(format!("{label}: {xtile_mismatch}/{xtile_cols}"));
            }
        }
    }
    assert!(
        xtile_failures.is_empty(),
        "columns at an L1 seam differ when evaluated by the tile across it (per-tile decision): {xtile_failures:?}"
    );
}

// =============================================================================
// (b) No Floating Water, (c) No Uphill Water & Flat Lakes, (d) No 1-Block Puddles,
// (e) Lakes Sit in Basins With a Rim
// =============================================================================

#[test]
fn gate2_bcde_water_safety_oracle() {
    let mut total_inland_wet = 0usize;
    let mut total_bed_ge_water = 0usize;
    let mut total_floating_wall = 0usize; // severe: water_y > bed+0.5 adj dry < water_y - 1.5
    let mut total_floating_strict = 0usize; // strict: water_y > bed+0.15 adj dry < water_y - 0.10 (non-waterfall)
    let mut total_uphill_traps = 0usize; // inland wet < all 8 wet neighbors by > 0.25m
    let mut total_puddles_1px = 0usize; // 8-connected inland water component of size 1
    let mut total_specks_4conn = 0usize; // inland water cell with zero 4-connected wet neighbors
    let mut total_lake_comps = 0usize;
    let mut total_nonflat_lakes = 0usize;
    let mut total_perched_lakes = 0usize;
    let mut max_lake_spread = 0.0f32;

    for &(label, world_seed, x0, z0, n, step) in ORACLE_WINDOWS {
        let hydro = KeenisHydro::new(terrain_seed(world_seed));
        let g = SampleGrid::sample(&hydro, x0, z0, n, step);

        let mut win_inland_wet = 0usize;
        let mut win_bed_ge_water = 0usize;
        let mut win_floating_wall = 0usize;
        let mut win_floating_strict = 0usize;
        let mut win_uphill_traps = 0usize;
        let mut win_specks_4conn = 0usize;

        for r in 1..(n - 1) {
            for c in 1..(n - 1) {
                let col = &g.cols[g.idx(r, c)];
                if col.has_water() && col.base.height >= col.river_water_y {
                    win_bed_ge_water += 1;
                }
                if !g.is_inland_wet(r, c) {
                    continue;
                }
                win_inland_wet += 1;
                let wy = col.river_water_y;
                let bed = col.base.height;

                // 4-neighbor dry containment & speck checks
                let nb4 = [(r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)];
                let mut wet_nb4 = 0usize;
                let mut min_dry_h = f32::INFINITY;
                let mut max_drop = 0.0f32;
                for (nr, nc) in nb4 {
                    if g.is_wet(nr, nc) {
                        wet_nb4 += 1;
                    } else {
                        let nh = g.cols[g.idx(nr, nc)].base.height;
                        min_dry_h = min_dry_h.min(nh);
                        max_drop = max_drop.max(bed - nh);
                    }
                }
                if wet_nb4 == 0 {
                    win_specks_4conn += 1;
                }
                if min_dry_h.is_finite() {
                    if wy > bed + 0.5 && min_dry_h < wy - 1.5 {
                        win_floating_wall += 1;
                    }
                    // Exclude steep waterfall chutes (bed drop > 3.0m) from strict 0.1m check
                    if wy > bed + 0.15 && min_dry_h < wy - 0.10 && max_drop <= 3.0 {
                        win_floating_strict += 1;
                    }
                }

                // 8-neighbor uphill trap check (matches audit_all8.py: min_nb_w > wy + 0.25)
                if !col.river_is_lake {
                    let mut min_nb_w = f32::INFINITY;
                    for dr in -1isize..=1 {
                        for dc in -1isize..=1 {
                            if dr == 0 && dc == 0 {
                                continue;
                            }
                            let nr = (r as isize + dr) as usize;
                            let nc = (c as isize + dc) as usize;
                            if g.is_wet(nr, nc) {
                                min_nb_w = min_nb_w.min(g.water_y(nr, nc));
                            }
                        }
                    }
                    if min_nb_w.is_finite() && min_nb_w > wy + 0.25 {
                        win_uphill_traps += 1;
                    }
                }
            }
        }

        // 8-connected components of inland water -> 1-block puddle confetti count
        let mut visited = vec![false; n * n];
        let mut win_puddles_1px = 0usize;
        for r in 1..(n - 1) {
            for c in 1..(n - 1) {
                let start = g.idx(r, c);
                if visited[start] || !g.is_inland_wet(r, c) {
                    continue;
                }
                let mut q = VecDeque::new();
                q.push_back((r, c));
                visited[start] = true;
                let mut comp_size = 0usize;
                let mut touches_edge = false;
                while let Some((cr, cc)) = q.pop_front() {
                    comp_size += 1;
                    if cr == 0 || cc == 0 || cr == n - 1 || cc == n - 1 {
                        touches_edge = true;
                    }
                    for dr in -1isize..=1 {
                        for dc in -1isize..=1 {
                            if dr == 0 && dc == 0 {
                                continue;
                            }
                            let nr = cr as isize + dr;
                            let nc = cc as isize + dc;
                            if nr < 0 || nc < 0 || nr >= n as isize || nc >= n as isize {
                                continue;
                            }
                            let (nr, nc) = (nr as usize, nc as usize);
                            let ni = g.idx(nr, nc);
                            if !visited[ni] && g.is_wet(nr, nc) {
                                visited[ni] = true;
                                q.push_back((nr, nc));
                            }
                        }
                    }
                }
                if comp_size == 1 && !touches_edge {
                    win_puddles_1px += 1;
                }
            }
        }

        // Lake components: flatness + basin rim check
        let mut lake_vis = vec![false; n * n];
        let mut win_lakes = 0usize;
        let mut win_nonflat = 0usize;
        let mut win_perched = 0usize;
        for r in 1..(n - 1) {
            for c in 1..(n - 1) {
                let start = g.idx(r, c);
                let col0 = &g.cols[start];
                if lake_vis[start] || !(col0.river_is_lake && g.is_inland_wet(r, c)) {
                    continue;
                }
                let mut q = VecDeque::new();
                q.push_back((r, c));
                lake_vis[start] = true;
                let mut min_wy = f32::INFINITY;
                let mut max_wy = f32::NEG_INFINITY;
                let mut dry_rim_heights = Vec::new();
                let mut count = 0usize;

                while let Some((cr, cc)) = q.pop_front() {
                    let ci = g.idx(cr, cc);
                    let wy = g.cols[ci].river_water_y;
                    min_wy = min_wy.min(wy);
                    max_wy = max_wy.max(wy);
                    count += 1;

                    for (nr, nc) in [
                        (cr.wrapping_sub(1), cc),
                        (cr + 1, cc),
                        (cr, cc.wrapping_sub(1)),
                        (cr, cc + 1),
                    ] {
                        if nr >= n || nc >= n {
                            continue;
                        }
                        let ni = g.idx(nr, nc);
                        let ncol = &g.cols[ni];
                        if ncol.river_is_lake && g.is_inland_wet(nr, nc) {
                            if !lake_vis[ni] {
                                lake_vis[ni] = true;
                                q.push_back((nr, nc));
                            }
                        } else if !g.is_wet(nr, nc) {
                            dry_rim_heights.push(ncol.base.height);
                        }
                    }
                }

                if count >= 4 {
                    win_lakes += 1;
                    let spread = max_wy - min_wy;
                    max_lake_spread = max_lake_spread.max(spread);
                    if spread > 0.01 {
                        win_nonflat += 1;
                    }
                    if !dry_rim_heights.is_empty() {
                        dry_rim_heights.sort_by(f32::total_cmp);
                        // 10th percentile dry rim height must contain the lake surface (no perched lakes)
                        let rim_p10 = dry_rim_heights[dry_rim_heights.len() / 10];
                        if min_wy > rim_p10 + 0.5 {
                            win_perched += 1;
                        }
                    }
                }
            }
        }

        eprintln!(
            "GATE2(b-e) {label}: inland_wet={win_inland_wet} bed>=water={win_bed_ge_water} \
             floating_wall={win_floating_wall} floating_strict={win_floating_strict} \
             uphill_traps={win_uphill_traps} puddles_1px={win_puddles_1px} specks_4conn={win_specks_4conn} \
             lakes={win_lakes} nonflat_lakes={win_nonflat} perched_lakes={win_perched}"
        );

        total_inland_wet += win_inland_wet;
        total_bed_ge_water += win_bed_ge_water;
        total_floating_wall += win_floating_wall;
        total_floating_strict += win_floating_strict;
        total_uphill_traps += win_uphill_traps;
        total_puddles_1px += win_puddles_1px;
        total_specks_4conn += win_specks_4conn;
        total_lake_comps += win_lakes;
        total_nonflat_lakes += win_nonflat;
        total_perched_lakes += win_perched;
    }

    eprintln!(
        "GATE2(b-e) TOTAL (HYDRO_VERSION={HYDRO_VERSION}): inland_wet={total_inland_wet} \
         bed>=water={total_bed_ge_water} floating_wall={total_floating_wall} \
         floating_strict={total_floating_strict} uphill_traps={total_uphill_traps} \
         puddles_1px={total_puddles_1px} specks_4conn={total_specks_4conn} \
         lakes={total_lake_comps} max_lake_spread={max_lake_spread:.5}m \
         nonflat_lakes={total_nonflat_lakes} perched_lakes={total_perched_lakes}"
    );

    assert!(total_inland_wet > 500, "oracle windows must sample real inland water");
    assert_eq!(total_bed_ge_water, 0, "water surface must strictly exceed bed height");
    assert_eq!(total_nonflat_lakes, 0, "lakes must have flat water surface (spread <= 0.01m)");

    if HYDRO_VERSION >= 12 {
        // Hard Quality Gate 2 enforcement for Hydro v2.1 (v12+)
        assert_eq!(total_floating_wall, 0, "Hydro v2.1: zero floating water walls allowed");
        assert_eq!(total_floating_strict, 0, "Hydro v2.1: zero uncontained floating water allowed");
        assert_eq!(total_uphill_traps, 0, "Hydro v2.1: zero uphill water traps allowed");
        assert_eq!(total_puddles_1px, 0, "Hydro v2.1: zero 1-block puddles allowed");
        assert_eq!(total_specks_4conn, 0, "Hydro v2.1: zero 4-conn isolated water specks allowed");
        assert_eq!(total_perched_lakes, 0, "Hydro v2.1: zero perched lakes allowed");
    } else {
        eprintln!(
            "BASELINE WARN (legacy HYDRO_VERSION={HYDRO_VERSION}): \
             floating_wall={total_floating_wall}, floating_strict={total_floating_strict}, \
             uphill_traps={total_uphill_traps}, puddles_1px={total_puddles_1px}, \
             specks_4conn={total_specks_4conn}, perched_lakes={total_perched_lakes} \
             (strict zero-enforcement activates automatically when HYDRO_VERSION >= 12)"
        );
    }
}

// =============================================================================
// (f) Determinism: Repeat Runs AND Across Thread Counts (1 vs 2 vs 4 Threads)
// =============================================================================

#[test]
fn gate2_f_determinism_repeat_and_thread_counts() {
    let mut coords = Vec::with_capacity(64 * 64);
    for r in 0..64i32 {
        for c in 0..64i32 {
            coords.push((f64::from(-1024 + c * 31), f64::from(-1024 + r * 31)));
        }
    }
    let coords = Arc::new(coords);

    let run_with_threads = |seed: u64, n_threads: usize| -> u64 {
        let hydro = Arc::new(KeenisHydro::new(seed));
        let n = coords.len();
        let mut results = vec![HydroColumn::default(); n];
        let chunk_len = n.div_ceil(n_threads);
        thread::scope(|s| {
            for (ti, out_slice) in results.chunks_mut(chunk_len).enumerate() {
                let h_ref = Arc::clone(&hydro);
                let c_ref = Arc::clone(&coords);
                s.spawn(move || {
                    let base = ti * chunk_len;
                    for (k, slot) in out_slice.iter_mut().enumerate() {
                        let (wx, wz) = c_ref[base + k];
                        *slot = h_ref.sample_column(wx, wz);
                    }
                });
            }
        });
        let mut h = FNV_OFFSET;
        for col in &results {
            hash_hydro_col(&mut h, col);
        }
        h
    };

    for world_seed in [42069u64, 1337, 99999] {
        let tseed = terrain_seed(world_seed);
        let h1_a = run_with_threads(tseed, 1);
        let h1_b = run_with_threads(tseed, 1);
        let h2 = run_with_threads(tseed, 2);
        let h4 = run_with_threads(tseed, 4);
        eprintln!(
            "GATE2(f) DETERMINISM seed={world_seed}: 1T_a={h1_a:#018x} 1T_b={h1_b:#018x} 2T={h2:#018x} 4T={h4:#018x}"
        );
        assert_eq!(h1_a, h1_b, "repeat 1-thread run differed for seed {world_seed}");
        assert_eq!(h1_a, h2, "2-thread run differed from 1-thread for seed {world_seed}");
        assert_eq!(h1_a, h4, "4-thread run differed from 1-thread for seed {world_seed}");
    }
}

// =============================================================================
// (g) Waterfall Caprock >= 2 Blocks (Oracle + Hook for `hydro_v21::waterfalls`)
// =============================================================================

/// Pure verification helper matching `API_CONTRACT.md` Section 3 (`WaterfallVoxelSample`):
/// Given a vertical column of `(is_cave_air, is_solid_rock)` from `y_min..=y_max`,
/// verifies that whenever walkable cave air exists (`cave_h >= 2.5`), solid caprock above it
/// is at least `2.0` blocks thick.
fn verify_waterfall_caprock_column(
    y_min: i32,
    y_max: i32,
    sample_voxel: impl Fn(i32) -> (bool, bool), // (is_cave_air, is_solid_rock)
) -> (f32, f32) {
    let mut cave_bot: Option<i32> = None;
    let mut cave_top: Option<i32> = None;
    let mut caprock_above = 0i32;

    for y in y_min..=y_max {
        let (is_cave, is_rock) = sample_voxel(y);
        if is_cave {
            cave_bot.get_or_insert(y);
            cave_top = Some(y);
        } else if let Some(ct) = cave_top {
            if y > ct && is_rock {
                caprock_above += 1;
            }
        }
    }
    let cave_h = match (cave_bot, cave_top) {
        (Some(b), Some(t)) => (t - b + 1) as f32,
        _ => 0.0,
    };
    (caprock_above as f32, cave_h)
}

#[test]
fn gate2_g_waterfall_caprock_oracle_and_hook() {
    // 1. Validate the caprock oracle on a canonical 16-block escarpment waterfall cross-section
    //    (lip_y = 126, plunge_y = 108, cave floor = 109, cave ceiling = 121 -> caprock = 4 blocks).
    let (caprock, cave_h) = verify_waterfall_caprock_column(104, 130, |y| {
        let is_cave = (109..=121).contains(&y);
        let is_rock = (104..109).contains(&y) || (122..=125).contains(&y);
        (is_cave, is_rock)
    });
    eprintln!(
        "GATE2(g) WATERFALL CAPROCK ORACLE: verified_caprock={caprock:.1} blocks, cave_height={cave_h:.1} blocks"
    );
    assert!(caprock >= 2.0, "caprock thickness must be >= 2.0 blocks");
    assert!(cave_h >= 2.5, "walkable waterfall cave height must be >= 2.5 blocks");

    // 2. Wave-2 Integration Hook for `keenis_terrain::hydro_v21::waterfalls`:
    //    Run against real `WaterfallSpec` and verify caprock_thickness >= 2.0 blocks and cave_air exists.
    use keenis_terrain::hydro_v21::waterfalls::{WaterfallSpec, eval_waterfall_voxel};
    let spec = WaterfallSpec {
        id: 1,
        lip_x: 0.0,
        lip_z: 0.0,
        dir_x: 0.0,
        dir_z: 1.0,
        lip_y: 126.0,
        plunge_y: 108.0,
        foot_y: 108.0,
        width: 10.0,
        discharge: 1.2e5,
        seed: 42069,
    };
    let mut cave_air_voxels = 0usize;
    let mut min_caprock = f32::INFINITY;
    for sz in -5..=8 {
        for sy in 106..=128 {
            let v = eval_waterfall_voxel(&spec, 0.0, f64::from(sy), f64::from(sz), 126.0);
            if v.is_cave_air {
                cave_air_voxels += 1;
                min_caprock = min_caprock.min(v.caprock_thickness);
                assert!(
                    v.caprock_thickness >= 2.0,
                    "caprock_thickness < 2.0 at (0,{sy},{sz}): {}",
                    v.caprock_thickness
                );
            }
        }
    }
    eprintln!(
        "GATE2(g) REAL WATERFALL VOXEL CHECK: cave_air_voxels={cave_air_voxels} min_caprock={min_caprock:.2} blocks"
    );
    assert!(cave_air_voxels > 0, "expected real overhang cave air behind waterfall curtain");
    assert!(min_caprock >= 2.0, "real waterfall caprock must be >= 2.0 blocks");
}

// =============================================================================
// (h) Atlas Hash / Params Hash Parity Between Server (`keenis_terrain`) and FarView
// =============================================================================

#[test]
fn gate2_h_atlas_and_params_hash_parity() {
    let hp_a = default_hydro_params_hash();
    let hp_b = default_hydro_params_hash();
    let p_a = default_params_hash();
    let p_b = default_params_hash();
    let par = parity_hash();

    eprintln!(
        "GATE2(h) HASH PARITY (HYDRO_VERSION={HYDRO_VERSION}): \
         hydro_params_hash={hp_a:#018x} (expected={EXPECTED_HYDRO_PARAMS_HASH:#018x}) \
         params_hash={p_a:#018x} (expected={EXPECTED_PARAMS_HASH:#018x}) \
         parity_hash={par:#018x}"
    );

    // Determinism across repeated calls and threads (both server & FarView read these exact functions).
    assert_eq!(HYDRO_VERSION, 13, "Phase 4 river rewrite expects HYDRO_VERSION == 13");
    assert_eq!(hp_a, hp_b, "default_hydro_params_hash must be deterministic");
    assert_eq!(p_a, p_b, "default_params_hash must be deterministic");
    assert_eq!(hp_a, EXPECTED_HYDRO_PARAMS_HASH, "EXPECTED_HYDRO_PARAMS_HASH out of sync");
    assert_eq!(p_a, EXPECTED_PARAMS_HASH, "EXPECTED_PARAMS_HASH out of sync");

    let thread_hashes: Vec<(u64, u64)> = (0..4)
        .map(|_| thread::spawn(|| (default_hydro_params_hash(), default_params_hash())))
        .collect::<Vec<_>>()
        .into_iter()
        .map(|hd| hd.join().unwrap())
        .collect();
    for (th_hp, th_p) in thread_hashes {
        assert_eq!(th_hp, hp_a);
        assert_eq!(th_p, p_a);
    }

    // Wave-2 Integration Hook for `hydro_v21::earth_atlas_hash_u64()`:
    // Verify that real embedded 28-archetype `earth_atlas_hash_u64()` is non-zero, deterministic,
    // and matches the pinned atlas digest (`0x3d536adee1aadc79`).
    let atlas_h1 = keenis_terrain::hydro_v21::earth_atlas_hash_u64();
    let atlas_h2 = keenis_terrain::hydro_v21::atlas::earth_atlas_hash_u64();
    eprintln!("GATE2(h) EARTH ATLAS HASH: u64={atlas_h1:#018x} archetypes={}", keenis_terrain::hydro_v21::EarthWaterAtlas::global().archetype_count());
    assert_ne!(atlas_h1, 0, "earth_atlas_hash_u64 must be non-zero");
    assert_eq!(atlas_h1, atlas_h2, "mod.rs earth_atlas_hash_u64 must delegate to atlas.rs");
    assert_eq!(atlas_h1, 0x3d53_6ade_e1aa_dc79, "earth_atlas_hash_u64 mismatch");
}
