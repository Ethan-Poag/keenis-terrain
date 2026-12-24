// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ethan Poag.
//! Border river-continuity gate (p5 fix7, spot B "region cuts off river").
//!
//! Every world column reads only the hydro super tile that owns it, so a river that one tile has
//! and its neighbour lacks shows up as a straight cut on the super-tile grid. This gate compares
//! the river chains of neighbouring super tiles along their shared core border:
//!
//! - for every chain vertex of tile `A` within `BORDER_BAND_M` of a core border it shares with
//!   tile `B`, `B` must have a chain within `max(2 * half_width, MIN_TOL_M)` of that vertex (and
//!   vice versa);
//! - at every matched vertex the water levels are compared too (reported, and the number of
//!   matched vertices whose levels differ by more than `LEVEL_TOL_M` is asserted to be 0, so a
//!   level change that one tile makes and its neighbour does not, e.g. a confluence pin carried
//!   across a border, fails here).
//!
//! The tiles are the 2x2 blocks around the nearest super-tile corner of the 8 gate-dump spots and
//! of spots 5, A, B and 11 (seed 7314026958261340417). Data only (chains), no blocks.
//!
//! It also reports the inverted confluences left in the final chains: a chain whose last vertex
//! lies on another chain's vertex, with its water more than `INV_EPS_M` below that chain's water
//! there (the trunk crosses the junction above its own tributary, spot 11).
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::too_many_lines
)]

use std::collections::BTreeSet;

use keenis_terrain::KeenisHydro;
use keenis_terrain::hydro_v21::tier0_voronoi::RiverChain;
use keenis_terrain::hydro_v21::tier1_fine_route::{
    confluence_pin_braided, confluence_pin_stats, owner_routing_stats,
};
use keenis_terrain::seeds::terrain_seed;

const ETHAN_WORLD_SEED: u64 = 7_314_026_958_261_340_417;
/// Chain vertices this close to a core border are checked.
const BORDER_BAND_M: f64 = 8.0;
/// Minimum match tolerance (one L1 cell), for tapered headwaters with `half_width` near 0.
const MIN_TOL_M: f64 = 4.0;
/// Matched vertices whose levels differ by more than this are a level break.
const LEVEL_TOL_M: f64 = 0.5;
/// A tributary end more than this below its trunk is an inverted confluence.
const INV_EPS_M: f64 = 0.05;

/// (name, world seed, x, z): the 8 gate dumps (`run_gates.sh`) and spots 5, A, B, 11 on Ethan's
/// seed, and the gate2_a seam borders (`hydro_v21_water_rules.rs`).
const SPOTS: &[(&str, u64, f64, f64)] = &[
    ("desert1", ETHAN_WORLD_SEED, 4570.0, 2062.0),
    ("desert2", ETHAN_WORLD_SEED, 5663.0, 1465.0),
    ("dip", ETHAN_WORLD_SEED, 6983.0, 6777.0),
    ("ethan_lake", ETHAN_WORLD_SEED, -2381.0, 5976.0),
    ("snowy", ETHAN_WORLD_SEED, 3780.0, 8726.0),
    ("snowy_lake", ETHAN_WORLD_SEED, 7279.0, 5090.0),
    ("stone", ETHAN_WORLD_SEED, 7716.0, 7502.0),
    ("waterfall", ETHAN_WORLD_SEED, 6718.0, 6666.0),
    ("spot5", ETHAN_WORLD_SEED, 6833.0, 6796.0),
    ("spotA", ETHAN_WORLD_SEED, 6991.0, 2664.0),
    ("spotB", ETHAN_WORLD_SEED, 7675.0, 2558.0),
    ("spot11", ETHAN_WORLD_SEED, 5658.0, 3319.0),
    ("gate2a_region_512", 42069, 512.0, 512.0),
    ("gate2a_supertile_1024", 42069, 1024.0, 1024.0),
    ("gate2a_supertile_2048", 42069, 2048.0, -2048.0),
    ("gate2a_supertile_1024_s1337", 1337, 1024.0, 1024.0),
];

/// Distance from `(x, z)` to the nearest segment of `ch`, with the water level there.
fn nearest_on_chain(ch: &RiverChain, x: f64, z: f64) -> Option<(f64, f64)> {
    let n = ch.pts_x.len();
    if n == 0 {
        return None;
    }
    if n == 1 {
        return Some(((ch.pts_x[0] - x).hypot(ch.pts_z[0] - z), ch.water_y[0]));
    }
    let mut best: Option<(f64, f64)> = None;
    for k in 1..n {
        let (xa, za, xb, zb) = (ch.pts_x[k - 1], ch.pts_z[k - 1], ch.pts_x[k], ch.pts_z[k]);
        let (dx, dz) = (xb - xa, zb - za);
        let t = (((x - xa) * dx + (z - za) * dz) / (dx * dx + dz * dz).max(1e-9)).clamp(0.0, 1.0);
        let d = (x - xa - t * dx).hypot(z - za - t * dz);
        let wy = ch.water_y[k - 1] + t * (ch.water_y[k] - ch.water_y[k - 1]);
        if best.is_none_or(|(bd, _)| d < bd) {
            best = Some((d, wy));
        }
    }
    best
}

#[derive(Default)]
struct Side {
    checked: usize,
    breaks: usize,
    level_breaks: usize,
    max_level_diff: f64,
    /// 32 m clusters of the break vertices (for the report).
    break_sites: BTreeSet<(i64, i64)>,
    level_sites: BTreeSet<(i64, i64)>,
}

/// Checks `a`'s vertices near the border against `b`'s chains. The border is the line
/// `x = line` (`vertical`) or `z = line`, over `[lo, hi]` along it.
fn check_side(
    a: &[RiverChain],
    b: &[RiverChain],
    vertical: bool,
    line: f64,
    lo: f64,
    hi: f64,
) -> Side {
    let mut s = Side::default();
    for ch in a {
        for k in 0..ch.pts_x.len() {
            let (x, z) = (ch.pts_x[k], ch.pts_z[k]);
            let (across, along) = if vertical { (x, z) } else { (z, x) };
            if (across - line).abs() > BORDER_BAND_M || along < lo || along > hi {
                continue;
            }
            s.checked += 1;
            let tol = (2.0 * ch.half_width[k]).max(MIN_TOL_M);
            let mut best: Option<(f64, f64)> = None;
            for other in b {
                if let Some((d, wy)) = nearest_on_chain(other, x, z) {
                    if d <= tol
                        && best.is_none_or(|(_, bw)| {
                            (wy - ch.water_y[k]).abs() < (bw - ch.water_y[k]).abs()
                        })
                    {
                        best = Some((d, wy));
                    }
                }
            }
            let site = (
                (x / 32.0).floor() as i64 * 32,
                (z / 32.0).floor() as i64 * 32,
            );
            match best {
                None => {
                    s.breaks += 1;
                    s.break_sites.insert(site);
                }
                Some((_, wy)) => {
                    let dl = (wy - ch.water_y[k]).abs();
                    s.max_level_diff = s.max_level_diff.max(dl);
                    if dl > LEVEL_TOL_M {
                        s.level_breaks += 1;
                        s.level_sites.insert(site);
                    }
                }
            }
        }
    }
    s
}

/// Tributary ends lying on another chain's vertex with water more than `INV_EPS_M` below it.
fn inverted_confluences(
    chains: &[RiverChain],
    x0: f64,
    x1: f64,
    z0: f64,
    z1: f64,
) -> Vec<(f64, f64, f64, f64)> {
    let mut out = Vec::new();
    for (ti, t) in chains.iter().enumerate() {
        let Some(e) = t.pts_x.len().checked_sub(1) else {
            continue;
        };
        let (ex, ez, ew) = (t.pts_x[e], t.pts_z[e], t.water_y[e]);
        if ex < x0 || ex >= x1 || ez < z0 || ez >= z1 {
            continue;
        }
        for (ci, c) in chains.iter().enumerate() {
            if ci == ti {
                continue;
            }
            for k in 0..c.pts_x.len() {
                if (c.pts_x[k] - ex).abs() < 0.05
                    && (c.pts_z[k] - ez).abs() < 0.05
                    && k + 1 < c.pts_x.len()
                {
                    if ew < c.water_y[k] - INV_EPS_M {
                        out.push((ex, ez, ew, c.water_y[k]));
                    }
                }
            }
        }
    }
    out
}

#[test]
fn border_river_continuity() {
    let seeds: BTreeSet<u64> = SPOTS.iter().map(|s| s.1).collect();
    let (mut checked, mut breaks, mut level_breaks, mut max_dl) = (0usize, 0usize, 0usize, 0.0f64);
    let (mut n_tiles, mut n_pairs, mut tot_inv) = (0usize, 0usize, 0usize);
    let mut tot_pin_before = confluence_pin_stats();
    for seed in seeds {
        let hydro = KeenisHydro::shared(terrain_seed(seed));
        let v21 = hydro.hydro_v21();
        let size = v21.config().super_tile_size;
        println!("SEED {seed}");
        let mut tiles: BTreeSet<(i32, i32)> = BTreeSet::new();
        let mut pairs: BTreeSet<((i32, i32), (i32, i32))> = BTreeSet::new();
        for &(_, _, x, z) in SPOTS.iter().filter(|s| s.1 == seed) {
            let cx = (x / size).round() as i32;
            let cz = (z / size).round() as i32;
            let t = [(cx - 1, cz - 1), (cx, cz - 1), (cx - 1, cz), (cx, cz)];
            tiles.extend(t);
            pairs.insert((t[0], t[1]));
            pairs.insert((t[2], t[3]));
            pairs.insert((t[0], t[2]));
            pairs.insert((t[1], t[3]));
        }

        let mut chains = std::collections::BTreeMap::new();
        for &(tx, tz) in &tiles {
            let st = v21.super_tile(tx, tz);
            let (x0, z0) = (f64::from(tx) * size, f64::from(tz) * size);
            let inv = inverted_confluences(&st.chains, x0, x0 + size, z0, z0 + size);
            let pin_now = confluence_pin_stats();
            println!(
                "TILE ({tx},{tz}) chains {} inverted_confluences_in_core {} | pin stats since last tile: inverted {} pinned_vertices {} max_pin_run_m {:.1}",
                st.chains.len(),
                inv.len(),
                pin_now.0 - tot_pin_before.0,
                pin_now.1 - tot_pin_before.1,
                pin_now.2,
            );
            for (x, z, w, tw) in &inv {
                println!(
                    "  INV ({x:.2},{z:.2}) trib {w:.2} trunk {tw:.2} (dz {:.2})",
                    tw - w
                );
            }
            tot_pin_before = pin_now;
            tot_inv += inv.len();
            chains.insert((tx, tz), st.chains.clone());
        }

        n_tiles += tiles.len();
        n_pairs += pairs.len();
        for &(a, b) in &pairs {
            let vertical = a.1 == b.1;
            let (line, lo, hi) = if vertical {
                (
                    f64::from(b.0) * size,
                    f64::from(a.1) * size,
                    f64::from(a.1 + 1) * size,
                )
            } else {
                (
                    f64::from(b.1) * size,
                    f64::from(a.0) * size,
                    f64::from(a.0 + 1) * size,
                )
            };
            let sa = check_side(&chains[&a], &chains[&b], vertical, line, lo, hi);
            let sb = check_side(&chains[&b], &chains[&a], vertical, line, lo, hi);
            let kind = if vertical { "x" } else { "z" };
            println!(
                "PAIR {a:?}|{b:?} {kind}={line:.0}: checked {}+{} breaks {}+{} level_breaks {}+{} max_dlevel {:.3}",
                sa.checked,
                sb.checked,
                sa.breaks,
                sb.breaks,
                sa.level_breaks,
                sb.level_breaks,
                sa.max_level_diff.max(sb.max_level_diff)
            );
            for (who, s) in [(a, &sa), (b, &sb)] {
                if !s.break_sites.is_empty() {
                    println!("  BREAK only in {who:?} near {:?}", s.break_sites);
                }
                if !s.level_sites.is_empty() {
                    println!("  LEVEL differs from {who:?} near {:?}", s.level_sites);
                }
            }
            checked += sa.checked + sb.checked;
            breaks += sa.breaks + sb.breaks;
            level_breaks += sa.level_breaks + sb.level_breaks;
            max_dl = max_dl.max(sa.max_level_diff).max(sb.max_level_diff);
        }
    }
    let pins = confluence_pin_stats();
    println!(
        "BORDER_CONTINUITY tiles {} pairs {} checked {checked} breaks {breaks} level_breaks {level_breaks} max_dlevel {max_dl:.3} inverted_confluences {tot_inv} | pins: inverted {} pinned_vertices {} max_pin_run_m {:.1}",
        n_tiles, n_pairs, pins.0, pins.1, pins.2
    );
    let (ov, rev) = owner_routing_stats();
    println!("OWNER_ROUTING halo_overrides {ov} cycle_guard_reverts {rev}");
    println!("PINNED_BRAIDED_VERTICES {}", confluence_pin_braided());
    assert!(checked > 0, "no chain vertex near the checked borders");
    assert_eq!(
        breaks, 0,
        "rivers cut at a super-tile border (see BREAK lines)"
    );
    assert_eq!(
        level_breaks, 0,
        "river levels differ across a super-tile border (see LEVEL lines)"
    );
}
