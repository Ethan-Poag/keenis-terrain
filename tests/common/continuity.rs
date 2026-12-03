// SPDX-License-Identifier: MIT
//! Phase 2 gate metrics (G6 wet, G7 continuity, G8 steps and junctions, G9 parallel creeks,
//! G10 estuaries) over a computed column grid and the traced centre lines.
//!
//! Shared by the tests (`mod common;`) and by `examples/river_map.rs`
//! (`#[path = "../tests/common/continuity.rs"] mod continuity;`). The definitions are the phase 2
//! gate definitions; each is repeated in the doc comment of its metrics struct.
#![allow(
    dead_code,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::float_cmp,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::too_many_lines,
    clippy::doc_markdown
)]

use keenis_terrain::hydro::{ColumnDebug, NO_LEVEL, TracedEdge, TracedPoint};
use keenis_terrain::{HydroColumn, KeenisHydro};
use std::collections::BTreeMap;
use std::fmt::Write as _;

const SEA: f32 = 63.0;

/// The column grid of a square window (row-major, `z` rows of `size` columns).
pub struct Grid<'a> {
    pub x0: i32,
    pub z0: i32,
    pub size: usize,
    pub cols: &'a [HydroColumn],
    /// F9 height of every column.
    pub f9h: &'a [f32],
    pub dbg: &'a [ColumnDebug],
}

impl Grid<'_> {
    fn idx(&self, x: i32, z: i32) -> Option<usize> {
        let (dx, dz) = (
            i64::from(x) - i64::from(self.x0),
            i64::from(z) - i64::from(self.z0),
        );
        let n = self.size as i64;
        ((0..n).contains(&dx) && (0..n).contains(&dz)).then(|| (dz * n + dx) as usize)
    }
}

struct Ctx<'a, 'g> {
    hy: &'a KeenisHydro,
    g: &'a Grid<'g>,
}

impl Ctx<'_, '_> {
    /// The hydro column at integer (x, z): from the grid inside the window, computed outside.
    fn col(&self, x: i32, z: i32) -> HydroColumn {
        match self.g.idx(x, z) {
            Some(k) => self.g.cols[k],
            None => self.hy.sample_column(f64::from(x), f64::from(z)),
        }
    }

    /// Wet: river or lake water, or hydro height below sea level (63).
    fn wet(&self, x: i32, z: i32) -> bool {
        let c = self.col(x, z);
        c.has_water() || c.base.height < SEA
    }

    fn in_window(&self, p: &TracedPoint) -> bool {
        self.g.idx(p.x.round() as i32, p.z.round() as i32).is_some()
    }

    #[allow(clippy::unused_self)]
    fn at(&self, p: &TracedPoint) -> (i32, i32) {
        (p.x.round() as i32, p.z.round() as i32)
    }

    /// The maximal runs of consecutive in-window samples of an edge.
    fn runs<'e>(&self, e: &'e TracedEdge) -> Vec<&'e [TracedPoint]> {
        let mut v = Vec::new();
        let mut start = None;
        for (k, p) in e.points.iter().enumerate() {
            match (self.in_window(p), start) {
                (true, None) => start = Some(k),
                (false, Some(s)) => {
                    v.push(&e.points[s..k]);
                    start = None;
                }
                _ => {}
            }
        }
        if let Some(s) = start {
            v.push(&e.points[s..]);
        }
        v
    }
}

fn arc(a: &TracedPoint, b: &TracedPoint) -> f64 {
    (b.x - a.x).hypot(b.z - a.z)
}

fn median(v: &mut [f64]) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    v.sort_by(f64::total_cmp);
    v[(v.len() - 1) / 2]
}

/// G6: wetness of channel columns plus the phase 1 water checks.
///
/// - wet: for L in {0, 1}: columns with `river_level == L`, `!river_is_lake`,
///   `river_distance < river_half_width` and F9 height >= 63; `(count, with has_water())`.
/// - `water_l01`: water columns with `river_level` in {0, 1}; `water_by_level`: water columns
///   by level (L0, L1, L2).
/// - p1 checks: water columns with height >= water, non-lake water with water < 63, water
///   columns on F9 sea (all must be 0).
/// - levee (strict, phase 2): columns where hydro height > F9 height + 1e-3 AND hydro height >
///   `debug.water` + 0.5 + 1e-3 (`debug.water` is 0 when no channel step ran), whatever else
///   (must be 0). `levee_not_perched` is the same count without the perched columns,
///   `levee_bank_raise` counts the levee columns whose final height is above the height right
///   before the channel step (`debug.h_pre`); both are info only.
#[derive(Clone, Debug, Default)]
pub struct G6 {
    pub wet: [(usize, usize); 2],
    pub water_l01: usize,
    pub water_by_level: [usize; 3],
    pub water_ge_height: usize,
    pub nonlake_low: usize,
    pub sea_water: usize,
    pub levee: usize,
    pub levee_not_perched: usize,
    pub levee_bank_raise: usize,
}

fn g6(g: &Grid) -> G6 {
    let mut m = G6::default();
    for (k, c) in g.cols.iter().enumerate() {
        let f9 = g.f9h[k];
        let d = &g.dbg[k];
        let lv = c.river_level;
        if c.has_water() {
            if lv < 3 {
                m.water_by_level[lv as usize] += 1;
            }
            if lv < 2 {
                m.water_l01 += 1;
            }
            m.water_ge_height += usize::from(c.base.height >= c.river_water_y);
            m.nonlake_low += usize::from(!c.river_is_lake && c.river_water_y < SEA);
            m.sea_water += usize::from(f9 < SEA);
        }
        if f64::from(c.base.height) > f64::from(f9) + 1e-3
            && f64::from(c.base.height) > d.water + 0.5 + 1e-3
        {
            m.levee += 1;
            m.levee_not_perched += usize::from(!d.perched);
            m.levee_bank_raise += usize::from(f64::from(c.base.height) > d.h_pre + 1e-3);
        }
        if lv < 2 && !c.river_is_lake && c.river_distance < c.river_half_width && f9 >= SEA {
            let w = &mut m.wet[lv as usize];
            w.0 += 1;
            w.1 += usize::from(c.has_water());
        }
    }
    m
}

/// G7: continuity of every traced L0 and L1 edge (primary and split), over its in-window samples
/// in order (trace step about 1 block). A sample is wet if the hydro column at (round x, round z)
/// has water (lakes included), or its hydro height is below 63 (sea).
///
/// - `edges`: edges with at least one in-window sample; `length`: total in-window centre line
///   (world arc length of consecutive in-window samples).
/// - A dry stretch is a maximal run of consecutive dry samples; its length is the world arc length
///   from its first to its last dry sample. `longest_dry` is the longest, `dry_gt2` counts
///   stretches longer than 2 blocks, `dry_samples` counts all dry samples.
/// - Monotonicity: consecutive in-window pairs with `W[k+1] > W[k]` (tolerance 0) and the largest
///   violation.
/// - Node continuity: for each traced edge whose target node has a traced primary edge of the same
///   level, `|W(end of edge) - W(start of that primary edge)|`; count and max. Captured edges
///   (junction edges) end at their junction, not at the target node, and are skipped.
#[derive(Clone, Debug, Default)]
pub struct G7 {
    pub edges: usize,
    pub length: f64,
    pub longest_dry: f64,
    pub dry_gt2: usize,
    pub dry_samples: usize,
    pub samples: usize,
    pub w_rises: usize,
    pub w_max_rise: f64,
    pub node_pairs: usize,
    pub node_max_diff: f64,
    pub node_diff_gt_half: usize,
}

fn g7(cx: &Ctx, edges: &[TracedEdge]) -> G7 {
    let mut m = G7::default();
    let mut prim: BTreeMap<(u8, i32, i32), &TracedEdge> = BTreeMap::new();
    for e in edges.iter().filter(|e| e.level <= 1 && !e.is_split) {
        prim.insert((e.level, e.i, e.j), e);
    }
    for e in edges.iter().filter(|e| e.level <= 1) {
        let runs = cx.runs(e);
        if runs.iter().any(|r| !r.is_empty()) {
            m.edges += 1;
        }
        for r in runs {
            let mut dry_len: Option<f64> = None;
            for (k, p) in r.iter().enumerate() {
                m.samples += 1;
                if k > 0 {
                    let a = arc(&r[k - 1], p);
                    m.length += a;
                    let rise = p.w - r[k - 1].w;
                    if rise > 0.0 {
                        m.w_rises += 1;
                        m.w_max_rise = m.w_max_rise.max(rise);
                    }
                }
                let (x, z) = cx.at(p);
                if cx.wet(x, z) {
                    if let Some(l) = dry_len.take() {
                        m.longest_dry = m.longest_dry.max(l);
                        m.dry_gt2 += usize::from(l > 2.0);
                    }
                } else {
                    m.dry_samples += 1;
                    dry_len = Some(dry_len.map_or(0.0, |l| l + arc(&r[k - 1], p)));
                }
            }
            if let Some(l) = dry_len {
                m.longest_dry = m.longest_dry.max(l);
                m.dry_gt2 += usize::from(l > 2.0);
            }
        }
        if !e.junction
            && let (Some(last), Some(t)) = (
                e.points.last(),
                prim.get(&(e.level, e.target.0, e.target.1)),
            )
            && let Some(first) = t.points.first()
        {
            let d = (last.w - first.w).abs();
            m.node_pairs += 1;
            m.node_max_diff = m.node_max_diff.max(d);
            m.node_diff_gt_half += usize::from(d > 0.5);
        }
    }
    m
}

/// G8: steps and junctions.
///
/// - Steps: four-neighbour pairs of water columns over the window: total, `|dW| > 2`, max `|dW|`;
///   `primary_*` over pairs where both columns are level 0 or 1, non-lake and non-split;
///   `split_*` over pairs with at least one split column.
/// - Junctions (phase 2 step 2): for every drawn captured L1/L2 edge (`e.junction`) whose final
///   centre-line point J lies in the window: (i) the column at J or within 2 blocks of it is a
///   parent water column (`river_level == parent level`, has water, or hydro height below sea
///   level when the parent runs into the sea at J) -- failures are counted in
///   `junction_far_from_parent`; (ii) `|W_trib(end) - W_parent(J)| <= 1`, where `W_parent(J)` is
///   the parent channel's water from an independent nearest-channel query at J -- failures are
///   counted in `junction_diff_gt1`, max in `junction_max_diff`. `junction_fail` counts edges
///   failing either; `junctions` is the number of junction edges checked. Also reported:
///   `junction_edges_all` (drawn junction edges, in or out of the window) and `undrawn`-free
///   because undrawn edges are not traced.
#[derive(Clone, Debug, Default)]
pub struct G8 {
    pub pairs: usize,
    pub steps_gt2: usize,
    pub max_step: f64,
    pub primary_pairs: usize,
    pub primary_gt2: usize,
    pub primary_max: f64,
    /// Info: primary pairs of the same level (L0-L0 or L1-L1): count above 1 and max.
    pub primary_same_gt1: usize,
    pub primary_same_max: f64,
    /// Info: primary pairs with `|dW| > 2` by level pair (L0-L0, L0-L1, L1-L1), and the grid
    /// index (x, z, relative to the window) and levels of the largest primary step.
    pub primary_gt2_by_levels: [usize; 3],
    pub primary_max_at: (usize, usize),
    pub primary_max_levels: (u8, u8),
    pub split_pairs: usize,
    pub split_gt2: usize,
    pub split_max: f64,
    pub junctions: usize,
    pub junction_diff_gt1: usize,
    pub junction_max_diff: f64,
    pub junction_far_from_parent: usize,
    pub junction_fail: usize,
    pub junction_edges_all: usize,
}

fn g8(cx: &Ctx, edges: &[TracedEdge]) -> G8 {
    let mut m = G8::default();
    let g = cx.g;
    let n = g.size;
    let primary = |c: &HydroColumn| c.river_level < 2 && !c.river_is_lake && !c.river_is_split;
    for z in 0..n {
        for x in 0..n {
            let a = &g.cols[z * n + x];
            if !a.has_water() {
                continue;
            }
            for (nx, nz) in [(x + 1, z), (x, z + 1)] {
                if nx >= n || nz >= n {
                    continue;
                }
                let b = &g.cols[nz * n + nx];
                if !b.has_water() {
                    continue;
                }
                let d = f64::from((a.river_water_y - b.river_water_y).abs());
                m.pairs += 1;
                m.steps_gt2 += usize::from(d > 2.0);
                m.max_step = m.max_step.max(d);
                if primary(a) && primary(b) {
                    m.primary_pairs += 1;
                    m.primary_gt2 += usize::from(d > 2.0);
                    if d > m.primary_max {
                        m.primary_max = d;
                        m.primary_max_at = (x, z);
                        m.primary_max_levels = (a.river_level, b.river_level);
                    }
                    if d > 2.0 {
                        m.primary_gt2_by_levels[(a.river_level + b.river_level) as usize] += 1;
                    }
                    if a.river_level == b.river_level {
                        m.primary_same_gt1 += usize::from(d > 1.0);
                        m.primary_same_max = m.primary_same_max.max(d);
                    }
                }
                if a.river_is_split || b.river_is_split {
                    m.split_pairs += 1;
                    m.split_gt2 += usize::from(d > 2.0);
                    m.split_max = m.split_max.max(d);
                }
            }
        }
    }
    for e in edges.iter().filter(|e| e.junction) {
        m.junction_edges_all += 1;
        let (Some(last), Some(pid)) = (e.points.last(), e.parent_id) else {
            continue;
        };
        if !cx.in_window(last) {
            continue;
        }
        m.junctions += 1;
        let d = (last.w - e.parent_water_at_j).abs();
        let bad_w = d.is_nan() || d > 1.0;
        m.junction_diff_gt1 += usize::from(bad_w);
        if d.is_finite() {
            m.junction_max_diff = m.junction_max_diff.max(d);
        } else {
            m.junction_max_diff = f64::INFINITY;
        }
        let (cx0, cz0) = cx.at(last);
        let mut near = false;
        for dz in -2..=2_i32 {
            for dx in -2..=2_i32 {
                if dx * dx + dz * dz <= 4 {
                    let c = cx.col(cx0 + dx, cz0 + dz);
                    near |= (c.has_water() || c.base.height < SEA) && c.river_level == pid.level;
                }
            }
        }
        m.junction_far_from_parent += usize::from(!near);
        m.junction_fail += usize::from(bad_w || !near);
    }
    m
}

/// G9: parallel creeks. For each traced L1/L2 edge, a run is a maximal sequence of consecutive
/// in-window samples where the nearest higher-level channel has `d < bank`. All traced samples
/// are of drawn (active) edges, over the drawn polyline only (undrawn edges are not traced). The
/// connector of a captured edge is part of the merge: it lies inside the parent corridor, so its
/// samples form the trailing run of the edge and that run counts if it is >= 64 blocks. `long_runs` counts runs with world arc length >= 64;
/// `long_blocks` is the arc length summed over those runs and `long_samples` their sample count
/// ("parallel-creek blocks"); `runs`/`blocks` are the same over all runs.
///
/// The gate metric (`Metrics::g9`) also requires the tributary to flow within 30 degrees of its
/// parent (`|cos| >= cos 30`, tangents of the traced polylines at the sample and at the parent's
/// nearest point); `Metrics::g9_old` is the plain `d < bank` metric. A tributary that joins an
/// estuary at a T (about 76 degrees to the parent) crosses the estuary-widened bank band without
/// ever running parallel, which the old metric counted as a parallel creek.
#[derive(Clone, Debug, Default)]
pub struct G9 {
    pub runs: usize,
    pub blocks: f64,
    pub long_runs: usize,
    pub long_blocks: f64,
    pub long_samples: usize,
}

/// Tangent (unit vector) of a traced polyline at sample `k`, from the samples two before and two
/// after (clamped to the ends). `None` when the span is degenerate.
fn tangent(pts: &[TracedPoint], k: usize) -> Option<(f64, f64)> {
    let a = &pts[k.saturating_sub(2)];
    let b = &pts[(k + 2).min(pts.len() - 1)];
    let (dx, dz) = (b.x - a.x, b.z - a.z);
    let n = dx.hypot(dz);
    (n > 1e-9).then(|| (dx / n, dz / n))
}

/// Cosine of the parallel threshold of the directional G9: 30 degrees.
const PARALLEL_COS: f64 = 0.866_025_403_784_438_6;

/// Whether the tributary sample `k` of `e` flows within 30 degrees (either way) of its parent's
/// polyline at the parent's point nearest to the sample. A parent that is a lake, is not among
/// the traced edges or has no direction counts as parallel (the old metric's verdict stands).
fn flows_parallel(edges: &[TracedEdge], e: &TracedEdge, k: usize) -> bool {
    let p = &e.points[k];
    let Some(pid) = p.parent.map(|q| q.edge) else {
        return true;
    };
    if pid.lake {
        return true;
    }
    let Some(pe) = edges
        .iter()
        .find(|c| c.level == pid.level && c.i == pid.i && c.j == pid.j && c.is_split == pid.split)
    else {
        return true;
    };
    let Some(kp) = (0..pe.points.len()).min_by(|&a, &b| {
        let da = (pe.points[a].x - p.x).hypot(pe.points[a].z - p.z);
        let db = (pe.points[b].x - p.x).hypot(pe.points[b].z - p.z);
        da.total_cmp(&db)
    }) else {
        return true;
    };
    match (tangent(&e.points, k), tangent(&pe.points, kp)) {
        (Some(a), Some(b)) => (a.0 * b.0 + a.1 * b.1).abs() >= PARALLEL_COS,
        _ => true,
    }
}

/// G9 over all traced L1/L2 edges. `directional` adds the 30 degree flow test to `d < bank`.
fn g9_with(cx: &Ctx, edges: &[TracedEdge], directional: bool) -> G9 {
    let mut m = G9::default();
    let mut close = |run: &[&TracedPoint]| {
        if run.is_empty() {
            return;
        }
        let len: f64 = run.windows(2).map(|w| arc(w[0], w[1])).sum();
        m.runs += 1;
        m.blocks += len;
        if len >= 64.0 {
            m.long_runs += 1;
            m.long_blocks += len;
            m.long_samples += run.len();
        }
    };
    for e in edges.iter().filter(|e| e.level >= 1) {
        let mut cur: Vec<&TracedPoint> = Vec::new();
        for (k, p) in e.points.iter().enumerate() {
            let near = p.parent.is_some_and(|par| par.d < par.bank)
                && cx.in_window(p)
                && (!directional || flows_parallel(edges, e, k));
            if near {
                cur.push(p);
            } else {
                close(&cur);
                cur.clear();
            }
        }
        close(&cur);
    }
    m
}

fn g9(cx: &Ctx, edges: &[TracedEdge]) -> G9 {
    g9_with(cx, edges, true)
}

/// G10: estuaries (phase 2 step 3).
///
/// **Mouth.** Every traced L0 edge (primary or delta split; each branch is its own mouth) whose
/// target is a sea node. Samples are ~1 block apart and run source to sea. In each run of
/// consecutive in-window samples, the shoreline sample `s` is the first sample whose F9 ground
/// height is `<= 63` (F9 sea or beach level) that follows a sample with F9 ground `> 63` in the
/// same run; the last land sample is `s - 1`. Sea-ending traces are clipped at their shoreline
/// crossing `s_sea`, so they may have no post-shoreline F9 sea sample: a run that includes the
/// last sample of such an edge and has no F9 crossing still takes that last sample as `s` when
/// the previous sample is land. A run that starts at sea has no mouth in the window, and only
/// the first crossing of an edge is a mouth. Mouths whose shoreline lies outside the window are
/// not counted (`candidates` counts the L0 sea edges).
///
/// **Half width.** `hw` is the unwidened half width of the channel at the last land sample,
/// `clamp(width_base + width_k * sqrt(flux), width_base, width_cap[0])` (no estuary factor), and
/// `U = max(16, 8 * hw)`.
///
/// **Centre-line column level.** The centre-line columns are the distinct integer columns
/// `round(x), round(z)` of the samples, in order. The level of a column is its river water
/// surface when it has water, 63 when it has none and its F9 ground is `<= 63` (sea), and absent
/// (dry) otherwise.
///
/// - **reaches 63 / step** (surface): over the centre-line columns from `U` arc-blocks upstream of
///   the last land sample up to and including the shoreline column, the largest `|level
///   difference|` between consecutive columns that both have a level. Must be `<= 1`. The
///   shoreline column carries 63 or the water level, so the last land column's water surface is
///   at most 1 above the sea level iff the step into the sea is `<= 1`. `w_last_minus_sea` is the
///   water level of the last land column minus 63.
/// - **open** (dry gap): count of centre-line columns in that same stretch with no level (dry).
///   Must be 0.
/// - **width** at sample `k`: the number of contiguous *channel columns* through the centre-line
///   column along the perpendicular of the local centre-line direction (tangent from samples
///   `k-1` and `k+1`, rounded 1-block steps, at most `+-6 * hw` from the centre). 0 if the
///   centre column itself has no water.
/// - **width ratio**: width at the last land sample divided by the width at the sample `8 * hw`
///   arc-blocks upstream of it. Needs that sample in the same in-window run and a non-zero
///   upstream width, else the mouth is `ratio_skipped`. Must be `>= 1.5`; report median and min.
/// - **narrows toward the sea**: widths at the samples `i * hw` upstream of the last land sample
///   for `i = 8 .. 0` (9 samples, upstream first); the mouth narrows if the width at the last
///   land sample is below the width at `8 * hw` (ratio < 1), or any step of that sequence toward
///   the sea decreases by more than `NARROW_TOL` = 2 columns (the perpendicular is rounded to
///   whole columns, which alone moves a width by up to 2). Must be 0 mouths.
#[derive(Clone, Debug, Default)]
pub struct G10 {
    /// L0 edges (primary or split) to a sea node that reach the window.
    pub candidates: usize,
    pub mouths: usize,
    pub rows: Vec<MouthRow>,
    pub max_step: f64,
    pub dry: usize,
    pub mouths_with_dry: usize,
    pub steps_gt1: usize,
    pub w_last_minus_sea_max: f64,
    pub ratios: usize,
    pub ratio_median: f64,
    pub ratio_min: f64,
    pub ratio_lt_1_5: usize,
    pub ratio_skipped: usize,
    pub narrowing: usize,
}

/// One mouth of [`G10`].
#[derive(Clone, Debug, Default)]
pub struct MouthRow {
    /// World position of the shoreline sample.
    pub x: i32,
    pub z: i32,
    pub split: bool,
    pub hw: f64,
    pub w_last: usize,
    pub w_up: usize,
    /// NaN when skipped.
    pub ratio: f64,
    pub max_step: f64,
    pub dry: usize,
    pub w_last_minus_sea: f64,
    pub narrows: bool,
}

/// Width decrease (columns) toward the sea that still counts as noise, see [`G10`].
const NARROW_TOL: usize = 2;

/// Wet channel column (see [`G10`]).
fn channel(cx: &Ctx, x: i32, z: i32) -> bool {
    let c = cx.col(x, z);
    c.river_level == 0
        && !c.river_is_lake
        && f64::from(c.river_distance) < f64::from(c.river_half_width)
        && (c.has_water() || c.base.height < SEA)
}

/// Channel width through sample `k` along the perpendicular (see [`G10`]).
fn width(cx: &Ctx, run: &[TracedPoint], k: usize, hw: f64) -> usize {
    let (a, b) = (run[k.saturating_sub(1)], run[(k + 1).min(run.len() - 1)]);
    let (tx, tz) = (b.x - a.x, b.z - a.z);
    let n = tx.hypot(tz);
    if n == 0.0 {
        return 0;
    }
    let (px, pz) = (-tz / n, tx / n);
    let p = &run[k];
    let (x0, z0) = cx.at(p);
    if !channel(cx, x0, z0) {
        return 0;
    }
    let maxs = (6.0 * hw).ceil() as i32;
    let mut w = 1;
    for sign in [1.0, -1.0] {
        for s in 1..=maxs {
            let (x, z) = (
                (p.x + sign * f64::from(s) * px).round() as i32,
                (p.z + sign * f64::from(s) * pz).round() as i32,
            );
            if !channel(cx, x, z) {
                break;
            }
            w += 1;
        }
    }
    w
}

fn g10(cx: &Ctx, edges: &[TracedEdge]) -> G10 {
    let mut m = G10::default();
    let hp = cx.hy.params();
    let f9 = |x: i32, z: i32| cx.g.idx(x, z).map(|k| cx.g.f9h[k]);
    let mut ratios = Vec::new();
    for e in edges.iter().filter(|e| e.level == 0 && e.target_sea) {
        m.candidates += 1;
        for r in cx.runs(e) {
            let ground = |p: &TracedPoint| {
                let (x, z) = cx.at(p);
                f9(x, z).unwrap_or(f32::MAX)
            };
            // Sea-ending traces are clipped at s_sea, so the last sample is the shoreline
            // and may not be followed by a post-crossing F9 sea point.
            let f9_cross = (1..r.len()).find(|&k| ground(&r[k]) <= SEA && ground(&r[k - 1]) > SEA);
            let clipped_mouth = e.target_sea
                && r.len() >= 2
                && e.points.last().is_some_and(|p| {
                    let q = r[r.len() - 1];
                    p.x == q.x && p.z == q.z && p.t == q.t
                })
                && ground(&r[r.len() - 2]) > SEA;
            let Some(s) = f9_cross.or_else(|| clipped_mouth.then_some(r.len() - 1)) else {
                continue;
            };
            m.mouths += 1;
            let last = s - 1;
            let hw = (hp.width_base + hp.width_k * r[last].flux.sqrt())
                .max(hp.width_base)
                .min(hp.width_cap[0]);
            let u = (8.0 * hw).max(16.0);
            // Centre-line column levels from `u` blocks upstream of `last` to the shoreline.
            let mut lo = last;
            let mut acc = 0.0;
            while lo > 0 && acc < u {
                acc += arc(&r[lo - 1], &r[lo]);
                lo -= 1;
            }
            let level = |p: &TracedPoint| {
                let (x, z) = cx.at(p);
                let c = cx.col(x, z);
                if c.has_water() {
                    Some(f64::from(c.river_water_y))
                } else if f9(x, z).is_some_and(|h| h <= SEA) || cx.at(p) == cx.at(&r[s]) {
                    // The clipped shoreline column carries 63 even when F9 at the rounded
                    // sample is still slightly above sea level.
                    Some(f64::from(SEA))
                } else {
                    None
                }
            };
            let (mut prev, mut prev_col): (Option<f64>, Option<(i32, i32)>) = (None, None);
            let (mut step, mut dry) = (0.0f64, 0usize);
            for p in &r[lo..=s] {
                let col = cx.at(p);
                if prev_col == Some(col) {
                    continue;
                }
                prev_col = Some(col);
                let l = level(p);
                dry += usize::from(l.is_none());
                if let (Some(a), Some(b)) = (prev, l) {
                    step = step.max((b - a).abs());
                }
                prev = l;
            }
            let w_last_minus_sea = level(&r[last]).map_or(f64::NAN, |l| l - f64::from(SEA));
            // Widths at i * hw upstream of the last land sample, i = 8..0.
            let mut ws = Vec::new();
            let mut ok = true;
            for i in (0..=8).rev() {
                let target = f64::from(i) * hw;
                // Walk upstream until `back` reaches `i * hw` from the last sample.
                let mut k = last;
                let mut back = 0.0;
                while back < target {
                    if k == 0 {
                        ok = false;
                        break;
                    }
                    back += arc(&r[k - 1], &r[k]);
                    k -= 1;
                }
                if !ok {
                    break;
                }
                ws.push(width(cx, r, k, hw));
            }
            let (w_last, w_up) = if ok { (ws[8], ws[0]) } else { (0, 0) };
            let narrows = ok && (w_last < w_up || ws.windows(2).any(|p| p[1] + NARROW_TOL < p[0]));
            let ratio = if ok && w_up > 0 {
                let q = w_last as f64 / w_up as f64;
                ratios.push(q);
                q
            } else {
                m.ratio_skipped += 1;
                f64::NAN
            };
            m.max_step = m.max_step.max(step);
            m.steps_gt1 += usize::from(step > 1.0 + 1e-9);
            m.dry += dry;
            m.mouths_with_dry += usize::from(dry > 0);
            m.narrowing += usize::from(narrows);
            if w_last_minus_sea.is_finite() {
                m.w_last_minus_sea_max = m.w_last_minus_sea_max.max(w_last_minus_sea);
            }
            let (sx, sz) = cx.at(&r[s]);
            m.rows.push(MouthRow {
                x: sx,
                z: sz,
                split: e.is_split,
                hw,
                w_last,
                w_up,
                ratio,
                max_step: step,
                dry,
                w_last_minus_sea,
                narrows,
            });
            break;
        }
    }
    m.ratios = ratios.len();
    m.ratio_lt_1_5 = ratios.iter().filter(|&&r| r < 1.5).count();
    m.ratio_min = ratios.iter().copied().fold(f64::MAX, f64::min);
    if ratios.is_empty() {
        m.ratio_min = 0.0;
    }
    m.ratio_median = median(&mut ratios);
    m
}

/// All gate metrics of one window.
#[derive(Clone, Debug, Default)]
pub struct Metrics {
    pub g6: G6,
    pub g7: G7,
    pub g8: G8,
    /// G9 with the 30 degree flow test (the gate metric).
    pub g9: G9,
    /// The original G9 (`d < bank` only), kept for comparison.
    pub g9_old: G9,
    pub g10: G10,
    /// Traced edges per level and points per level.
    pub edges_by_level: [usize; 3],
    pub points_by_level: [usize; 3],
    pub unwarp_fails: u32,
}

/// Compute every metric for `grid` and the traced `edges` (see [`KeenisHydro::trace_channels`]).
#[must_use]
pub fn compute(hy: &KeenisHydro, grid: &Grid, edges: &[TracedEdge]) -> Metrics {
    let cx = Ctx { hy, g: grid };
    let mut m = Metrics {
        g6: g6(grid),
        g7: g7(&cx, edges),
        g8: g8(&cx, edges),
        g9: g9(&cx, edges),
        g9_old: g9_with(&cx, edges, false),
        g10: g10(&cx, edges),
        ..Metrics::default()
    };
    for e in edges {
        if e.level != NO_LEVEL && e.level < 3 {
            m.edges_by_level[e.level as usize] += 1;
            m.points_by_level[e.level as usize] += e.points.len();
        }
        m.unwarp_fails += e.unwarp_fails;
    }
    m
}

impl Metrics {
    /// The proof text lines of every metric.
    #[must_use]
    pub fn report(&self) -> String {
        let mut o = String::new();
        let (a, b, c, d, e) = (&self.g6, &self.g7, &self.g8, &self.g9, &self.g10);
        let o9 = &self.g9_old;
        let frac = |n: usize, t: usize| if t == 0 { 0.0 } else { n as f64 / t as f64 };
        let _ = writeln!(
            o,
            "traced edges (active primary+split, reaching the window, incl. out-of-window parts): L0={} L1={} L2={}; points L0={} L1={} L2={}; unwarp failures {}",
            self.edges_by_level[0],
            self.edges_by_level[1],
            self.edges_by_level[2],
            self.points_by_level[0],
            self.points_by_level[1],
            self.points_by_level[2],
            self.unwarp_fails
        );
        let _ = writeln!(
            o,
            "G6 wet (level, non-lake, distance < half_width, F9 height >= 63):"
        );
        for (l, &(n, w)) in a.wet.iter().enumerate() {
            let _ = writeln!(
                o,
                "  L{l}: columns {n}, with water {w}, fraction {:.4}",
                frac(w, n)
            );
        }
        let _ = writeln!(
            o,
            "  water columns with river_level in {{0,1}}: {}; by level L0={} L1={} L2={}",
            a.water_l01, a.water_by_level[0], a.water_by_level[1], a.water_by_level[2]
        );
        let _ = writeln!(
            o,
            "  p1 checks (all must be 0): height>=water {}, non-lake water<63 {}, water on F9 sea {}; levee {} (not perched: {}, raised by the bank step: {})",
            a.water_ge_height,
            a.nonlake_low,
            a.sea_water,
            a.levee,
            a.levee_not_perched,
            a.levee_bank_raise
        );
        let _ = writeln!(
            o,
            "G7 continuity (traced L0+L1 edges, in-window samples ~1 block apart): edges {}, samples {}, centre-line length {:.0} blocks, longest dry stretch {:.1}, dry stretches > 2 blocks {}, dry samples {}",
            b.edges, b.samples, b.length, b.longest_dry, b.dry_gt2, b.dry_samples
        );
        let _ = writeln!(
            o,
            "  W monotonicity: pairs with W[k+1] > W[k]: {}, max violation {:.4}; node continuity: {} edge->primary pairs, max |dW| {:.4}, > 0.5: {}",
            b.w_rises, b.w_max_rise, b.node_pairs, b.node_max_diff, b.node_diff_gt_half
        );
        let _ = writeln!(
            o,
            "G8 steps: 4-neighbour water pairs {}, |dW| > 2: {}, max {:.3}; primary (L0/L1, non-lake, non-split) pairs {} (> 2: {}) max {:.3}; split-involved pairs {} (> 2: {}) max {:.3}; primary same-level pairs > 1: {}, max {:.3}",
            c.pairs,
            c.steps_gt2,
            c.max_step,
            c.primary_pairs,
            c.primary_gt2,
            c.primary_max,
            c.split_pairs,
            c.split_gt2,
            c.split_max,
            c.primary_same_gt1,
            c.primary_same_max
        );
        let _ = writeln!(
            o,
            "G8 primary pairs > 2 by levels (L0-L0, L0-L1, L1-L1): {:?}; largest primary step at window offset (x {}, z {}) levels {:?}",
            c.primary_gt2_by_levels, c.primary_max_at.0, c.primary_max_at.1, c.primary_max_levels
        );
        let _ = writeln!(
            o,
            "G8 junctions (drawn captured L1/L2 edges, end point J in window; {} junction edges in all): {}, failures {} (|W_trib - W_parent| > 1: {}, no parent water column within 2 blocks of J: {}), max diff {:.3}",
            c.junction_edges_all,
            c.junctions,
            c.junction_fail,
            c.junction_diff_gt1,
            c.junction_far_from_parent,
            c.junction_max_diff
        );
        let _ = writeln!(
            o,
            "G9 old (d<bank) parallel creeks (L1/L2 samples with parent d < bank): runs {} ({:.0} blocks); runs >= 64 blocks: {}, parallel-creek blocks in them {:.0} ({} samples)",
            o9.runs, o9.blocks, o9.long_runs, o9.long_blocks, o9.long_samples
        );
        let _ = writeln!(
            o,
            "G9 (d<bank and parallel within 30°) parallel creeks: runs {} ({:.0} blocks); runs >= 64 blocks: {}, parallel-creek blocks in them {:.0} ({} samples)",
            d.runs, d.blocks, d.long_runs, d.long_blocks, d.long_samples
        );
        let _ = writeln!(
            o,
            "G10 estuaries: L0 edges to sea {}, mouths (shoreline in window) {}; surface: max centre-line step {:.3}, mouths with step > 1: {}, last-land water - 63 max {:.3}; open: dry centre-line columns {} ({} mouths)",
            e.candidates,
            e.mouths,
            e.max_step,
            e.steps_gt1,
            e.w_last_minus_sea_max,
            e.dry,
            e.mouths_with_dry
        );
        let _ = writeln!(
            o,
            "  width ratio (last land / 8 hw upstream, river-water columns): n {}, median {:.3}, min {:.3}, < 1.5: {}, skipped {}; mouths narrowing toward the sea: {}",
            e.ratios, e.ratio_median, e.ratio_min, e.ratio_lt_1_5, e.ratio_skipped, e.narrowing
        );
        for (k, r) in e.rows.iter().enumerate() {
            let _ = writeln!(
                o,
                "  mouth {k}: shoreline (x {}, z {}){} hw {:.2}: width {} vs {} upstream, ratio {:.3}, max step {:.3}, dry {}, last-land water - 63 {:.3}, narrows {}",
                r.x,
                r.z,
                if r.split { " split" } else { "" },
                r.hw,
                r.w_last,
                r.w_up,
                r.ratio,
                r.max_step,
                r.dry,
                r.w_last_minus_sea,
                r.narrows
            );
        }
        o
    }
}
