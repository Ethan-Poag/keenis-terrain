// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ethan Poag.
//! Tier-2 Minecraft playability & safety projection (`Keenis Hydro v2.1`).
//!
//! With Level-0/Level-1 real-terrain flow routing, Priority-Flood lakes, and grounded
//! long-profile grading live, Tier-2 safety projection only needs lightweight single-pass
//! delta/braid speck cleanup (plus `quadratic_relief_damp` and test-only `audit_grid_safety`).

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap
)]

use super::tier0_voronoi::ReachKind;

/// Quadratic F18 relief damping factor: `1 / (1 + (delta_h / 26.0)^2)`.
/// Suppresses river carving and overbank modifications on steep F18 upland slopes.
#[inline]
#[must_use]
pub fn quadratic_relief_damp(delta_h: f32) -> f32 {
    let x = delta_h.max(0.0) / 26.0;
    1.0 / (1.0 + x * x)
}

/// Minimum freeboard (blocks) enforced on dry bank columns adjacent to water (`t_dry >= water_y + 0.45`).
pub const BANK_CONTAINMENT_FREEBOARD: f32 = 0.45;
/// Valley carve bench height above the river water level (PROPOSAL §3 rule 6).
pub const BENCH_RISE_M: f32 = 0.5;
/// Width of the flat floodplain bench beyond the channel edge (rule 6).
pub const BENCH_WIDTH_M: f32 = 4.0;
/// The valley wall reaches at least this far beyond the channel edge (rule 6), matching the
/// `8..16 m` valley-floor window of the chain model.
pub const VALLEY_WALL_MIN_M: f32 = 16.0;
/// Wet depth threshold (`water_y - terrain_y > WET_EPS`).
pub const WET_EPS: f32 = 0.15;

/// Diagnostic counts from [`audit_grid_safety`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SafetyAudit {
    /// Wet cells adjacent (4-connected) to a dry cell with `t_dry < water_y - 1.5` (floating wall).
    pub floating_water_cells: usize,
    /// Dry bank cells adjacent (4-connected) to a wet cell with `t_dry < water_y + 0.44`.
    pub uncontained_bank_cells: usize,
    /// Inland non-lake wet cells whose lowest 8-connected wet neighbor is `> water_y + 0.25`.
    pub uphill_trap_cells: usize,
    /// Wet cells with zero 4-connected wet neighbors (isolated 1-block puddles).
    pub puddle_1px_cells: usize,
    /// Maximum `|terrain_h - base_f18|` on upland cells (`base_f18 > sea_level + 25` & > 3 px from water).
    pub max_upland_diff: f32,
}

#[inline]
fn is_wet_cell(t: f32, w: f32) -> bool {
    w.is_finite() && (w - t) > WET_EPS
}

/// The one wet test that the chunk projection, its output and the column API share.
///
/// Sloped water (rivers, braids, the sea fill) is wet when it is more than [`WET_EPS`] deep.
/// Flat standing water (`flat_water`: a lake, Priority-Flood depression or cenote surface,
/// `ReachKind::Lake`) is wet at any positive depth. Its level is the Priority-Flood level, and
/// on the block grid any `w > t` already holds a water block: the topmost water block is
/// `water_surface_block(w) = ceil(w) - 1`, which is `>= floor(t)` whenever `w > t`, so the
/// column is carved one block and filled. An epsilon there only turns a film the model calls
/// part of the lake into a dry bank exactly at water level (FIX5_DIAG spot 1).
#[inline]
#[must_use]
pub fn is_wet_column(t: f32, w: f32, flat_water: bool) -> bool {
    if flat_water {
        w.is_finite() && w > t
    } else {
        is_wet_cell(t, w)
    }
}

/// Removes connected components (8-connected) of `is_water` with size `<= max_size`
/// (real 1–2 block delta/braid specks) by setting `water_h[i] = f32::NAN` and clearing
/// `is_water[i]`.
///
/// A removed speck never un-carves to F18: its terrain is raised only to its lowest dry
/// 4-neighbour (a dry carved floor beside it), bounded by `base_f18`, so the deleted pothole
/// blends into the carved valley floor around it instead of standing up as a pillar.
/// Reads at most 2 cells away from a removed cell (window-invariant for cells `>= 2` from the
/// padded window's border). Zero heap allocations for standard `24×24` padded chunks.
fn remove_tiny_components_8(
    is_water: &mut [bool],
    terrain_h: &mut [f32],
    water_h: &mut [f32],
    base_f18: &[f32],
    width: usize,
    height: usize,
    max_size: usize,
) {
    let n = width * height;
    let mut visited_stack = [false; 1024];
    let mut visited_heap = Vec::new();
    let visited: &mut [bool] = if n <= visited_stack.len() {
        &mut visited_stack[..n]
    } else {
        visited_heap.resize(n, false);
        &mut visited_heap
    };
    let mut stack_buf = [0usize; 1024];
    let mut stack_heap = Vec::new();
    let stack: &mut [usize] = if n <= stack_buf.len() {
        &mut stack_buf[..n]
    } else {
        stack_heap.resize(n, 0);
        &mut stack_heap
    };
    let mut comp = [0usize; 4];

    for start in 0..n {
        if !is_water[start] || visited[start] {
            continue;
        }
        visited[start] = true;
        let mut comp_len = 0usize;
        let mut sp = 1usize;
        stack[0] = start;
        while sp > 0 {
            sp -= 1;
            let u = stack[sp];
            if comp_len < comp.len() {
                comp[comp_len] = u;
            }
            comp_len += 1;
            let r = u / width;
            let c = u % width;
            for nr in r.saturating_sub(1)..=(r + 1).min(height - 1) {
                let row = nr * width;
                for nc in c.saturating_sub(1)..=(c + 1).min(width - 1) {
                    let v = row + nc;
                    if is_water[v] && !visited[v] {
                        visited[v] = true;
                        stack[sp] = v;
                        sp += 1;
                    }
                }
            }
        }

        if comp_len <= max_size {
            // Restore heights first (they read the still-wet mask so the partner cell of a
            // 2-cell speck is not taken as a dry floor), then clear the cells.
            let mut new_t = [0.0f32; 4];
            for (k, &u) in comp[..comp_len].iter().enumerate() {
                let r = u / width;
                let c = u % width;
                let mut floor = f32::INFINITY;
                let nbs = [
                    (r > 0).then(|| u - width),
                    (r + 1 < height).then(|| u + width),
                    (c > 0).then(|| u - 1),
                    (c + 1 < width).then(|| u + 1),
                ];
                for v in nbs.into_iter().flatten() {
                    if !is_water[v] {
                        floor = floor.min(terrain_h[v]);
                    }
                }
                new_t[k] = if floor.is_finite() {
                    terrain_h[u].max(floor.min(base_f18[u]))
                } else {
                    terrain_h[u]
                };
            }
            for (k, &u) in comp[..comp_len].iter().enumerate() {
                is_water[u] = false;
                water_h[u] = f32::NAN;
                terrain_h[u] = new_t[k];
            }
        }
    }
}

/// Makes every diagonal (D8) water contact 4-connected, the way vanilla water needs it.
///
/// Two wet cells `p`, `q` that touch only at a corner (both shared 4-neighbours `a`, `b` dry)
/// are joined by wetting one shared neighbour: the one with the lower terrain (the smaller
/// carve), ties to the lower row-major index. The bridge takes the lower of the two model water
/// levels and the shallowest of the two thread beds that still holds that level, so it is
/// carve-only (`t` only goes down) and uses the model's own level and reach. A contact where both
/// cells are the sea fill (`w <= sea_level`) is left alone: the sea belongs to the vanilla ocean.
///
/// One pass over the input mask; each bridge reads only cells within 1 of itself, so it is
/// decided identically in every padded chunk window (the `PAD = 4` halo covers it).
#[allow(clippy::too_many_arguments)]
fn bridge_diagonal_contacts(
    is_water: &mut [bool],
    terrain_h: &mut [f32],
    water_h: &mut [f32],
    flat_water: &[bool],
    mut reach: Option<&mut [ReachKind]>,
    width: usize,
    height: usize,
    sea_level: f32,
) {
    // (cell, water, bed, source cell): collected first, applied after, so the pass reads only
    // the input mask.
    let mut found: Vec<(usize, f32, f32, usize)> = Vec::new();
    for r in 0..height {
        for c in 0..width {
            let a = r * width + c;
            if is_water[a] {
                continue;
            }
            let mut best: Option<(f32, f32, usize)> = None;
            for (dr, dc) in [(-1i32, -1i32), (-1, 1), (1, -1), (1, 1)] {
                let rr = r as i32 + dr;
                let cc = c as i32 + dc;
                if rr < 0 || cc < 0 || rr >= height as i32 || cc >= width as i32 {
                    continue;
                }
                let (rr, cc) = (rr as usize, cc as usize);
                let p = rr * width + c;
                let q = r * width + cc;
                let b = rr * width + cc;
                if !is_water[p] || !is_water[q] || is_water[b] {
                    continue;
                }
                if water_h[p] <= sea_level && water_h[q] <= sea_level {
                    continue;
                }
                // Bridge through the lower of the two shared cells; ties to the lower index.
                let a_wins = terrain_h[a] < terrain_h[b] || (terrain_h[a] == terrain_h[b] && a < b);
                if !a_wins {
                    continue;
                }
                // The lower water level of the pair (ties to the lower index) ...
                let (lo, hi) = if water_h[p] < water_h[q] || (water_h[p] == water_h[q] && p < q) {
                    (p, q)
                } else {
                    (q, p)
                };
                let w = water_h[lo];
                // ... on the shallowest of the two beds that holds it.
                let bed = if terrain_h[hi] > terrain_h[lo]
                    && is_wet_column(terrain_h[hi], w, flat_water[lo])
                {
                    terrain_h[hi]
                } else {
                    terrain_h[lo]
                };
                let cand = (w, bed, lo);
                best = match best {
                    None => Some(cand),
                    Some(cur) => {
                        let better = cand.0 < cur.0
                            || (cand.0 == cur.0 && (cand.1 > cur.1 || (cand.1 == cur.1 && cand.2 < cur.2)));
                        Some(if better { cand } else { cur })
                    }
                };
            }
            if let Some((w, bed, src)) = best {
                found.push((a, w, bed, src));
            }
        }
    }
    for (a, w, bed, src) in found {
        is_water[a] = true;
        water_h[a] = w;
        terrain_h[a] = terrain_h[a].min(bed);
        if let Some(reach) = reach.as_deref_mut() {
            reach[a] = reach[src];
        }
    }
}

/// Applies the slimmed Keenis Hydro v2.1 Tier-2 safety projection in-place on a `width × height`
/// row-major grid (`idx = r * width + c`).
///
/// Strictly carve-only above `sea_level` (`Z_final <= Z_0` everywhere above sea level):
/// only performs sea fill, canonical wet/NaN masking, 1–2 px isolated speck cleanup and the
/// D8 → 4-connected bridge of diagonal water contacts. `flat_water` marks flat standing water
/// (see [`is_wet_column`]).
#[allow(clippy::too_many_arguments)]
pub fn project_chunk_safety(
    terrain_h: &mut [f32],
    water_h: &mut [f32],
    base_f18: &[f32],
    flat_water: &[bool],
    lake_spill: &[f32],
    width: usize,
    height: usize,
    sea_level: f32,
) {
    project_chunk_safety_with_reach(
        terrain_h, water_h, base_f18, flat_water, lake_spill, None, width, height, sea_level,
    );
}

/// [`project_chunk_safety`] that also gives every bridge cell its source cell's reach, so the
/// column API classifies it like the water it joins.
#[allow(clippy::too_many_arguments)]
pub fn project_chunk_safety_with_reach(
    terrain_h: &mut [f32],
    water_h: &mut [f32],
    base_f18: &[f32],
    flat_water: &[bool],
    _lake_spill: &[f32],
    reach: Option<&mut [ReachKind]>,
    width: usize,
    height: usize,
    sea_level: f32,
) {
    let n = width * height;
    debug_assert_eq!(terrain_h.len(), n);
    debug_assert_eq!(water_h.len(), n);
    debug_assert_eq!(base_f18.len(), n);
    debug_assert_eq!(flat_water.len(), n);
    debug_assert_eq!(_lake_spill.len(), n);

    // 0. Sea fill, carve-only clamp above sea level, & canonical wet/NaN mask
    let mut is_water_stack = [false; 1024];
    let mut is_water_heap = Vec::new();
    let is_water: &mut [bool] = if n <= is_water_stack.len() {
        &mut is_water_stack[..n]
    } else {
        is_water_heap.resize(n, false);
        &mut is_water_heap
    };
    let mut any_water = false;
    for i in 0..n {
        if base_f18[i] >= sea_level && terrain_h[i] > base_f18[i] {
            terrain_h[i] = base_f18[i];
        }
        if terrain_h[i] < sea_level - 0.05 {
            water_h[i] = if water_h[i].is_finite() {
                water_h[i].max(sea_level)
            } else {
                sea_level
            };
        }
        let wet = is_wet_column(terrain_h[i], water_h[i], flat_water[i]);
        is_water[i] = wet;
        if wet {
            any_water = true;
        } else {
            water_h[i] = f32::NAN;
        }
    }
    if !any_water {
        water_h.copy_from_slice(terrain_h);
        return;
    }

    // 1. Real 1–2 px specks go (8-connected), restored to the dry floor beside them, never to F18.
    remove_tiny_components_8(is_water, terrain_h, water_h, base_f18, width, height, 2);
    // 2. Every remaining water cell with an 8-neighbour now gets a 4-neighbour: diagonal threads
    //    are bridged, not deleted.
    bridge_diagonal_contacts(
        is_water, terrain_h, water_h, flat_water, reach, width, height, sea_level,
    );

    // 3. Canonicalize dry water_h = terrain_h
    for i in 0..n {
        if !is_water[i] {
            water_h[i] = terrain_h[i];
        }
    }
}

/// Audits a projected grid for floating water walls, uncontained banks, uphill traps,
/// 1-block puddles, and F18 upland drift.
#[must_use]
pub fn audit_grid_safety(
    terrain_h: &[f32],
    water_h: &[f32],
    base_f18: &[f32],
    lake_mask: &[bool],
    width: usize,
    height: usize,
    sea_level: f32,
) -> SafetyAudit {
    let n = width * height;
    let is_water: Vec<bool> = (0..n)
        .map(|i| is_wet_cell(terrain_h[i], water_h[i]))
        .collect();

    let mut audit = SafetyAudit::default();

    for r in 0..height {
        for c in 0..width {
            let i = r * width + c;
            if is_water[i] {
                let w = water_h[i];
                // 4-connected checks: floating water & 1-px puddles
                let mut nb4_wet = 0u8;
                let mut has_floating = false;
                let dirs = [
                    (r > 0).then(|| (r - 1) * width + c),
                    (r + 1 < height).then(|| (r + 1) * width + c),
                    (c > 0).then(|| r * width + (c - 1)),
                    (c + 1 < width).then(|| r * width + (c + 1)),
                ];
                for nb in dirs.into_iter().flatten() {
                    if is_water[nb] {
                        nb4_wet += 1;
                    } else if w > terrain_h[nb] + 1.5 {
                        has_floating = true;
                    }
                }
                if has_floating {
                    audit.floating_water_cells += 1;
                }
                if nb4_wet == 0 {
                    audit.puddle_1px_cells += 1;
                }

                // 8-connected uphill trap check (inland non-lake)
                if !lake_mask[i] && !(w <= sea_level + 0.05 && terrain_h[i] < sea_level) {
                    let mut min_nb = f32::INFINITY;
                    let r0 = r.saturating_sub(1);
                    let r1 = (r + 1).min(height - 1);
                    let c0 = c.saturating_sub(1);
                    let c1 = (c + 1).min(width - 1);
                    for nr in r0..=r1 {
                        for nc in c0..=c1 {
                            if nr == r && nc == c {
                                continue;
                            }
                            let v = nr * width + nc;
                            if is_water[v] {
                                min_nb = min_nb.min(water_h[v]);
                            }
                        }
                    }
                    if min_nb.is_finite() && min_nb > w + 0.25 {
                        audit.uphill_trap_cells += 1;
                    }
                }
            } else {
                // Dry bank containment check
                let t = terrain_h[i];
                let dirs = [
                    (r > 0).then(|| (r - 1) * width + c),
                    (r + 1 < height).then(|| (r + 1) * width + c),
                    (c > 0).then(|| r * width + (c - 1)),
                    (c + 1 < width).then(|| r * width + (c + 1)),
                ];
                let mut max_w = f32::NEG_INFINITY;
                for nb in dirs.into_iter().flatten() {
                    if is_water[nb] {
                        max_w = max_w.max(water_h[nb]);
                    }
                }
                if max_w.is_finite() && t < max_w + (BANK_CONTAINMENT_FREEBOARD - 0.01) {
                    audit.uncontained_bank_cells += 1;
                }
            }
        }
    }

    // 3-px water dilation for upland check
    let mut near_w = is_water;
    let mut tmp = vec![false; n];
    for _ in 0..3 {
        tmp.copy_from_slice(&near_w);
        for r in 0..height {
            for c in 0..width {
                let i = r * width + c;
                if near_w[i] {
                    continue;
                }
                if (r > 0 && near_w[(r - 1) * width + c])
                    || (r + 1 < height && near_w[(r + 1) * width + c])
                    || (c > 0 && near_w[r * width + (c - 1)])
                    || (c + 1 < width && near_w[r * width + (c + 1)])
                {
                    tmp[i] = true;
                }
            }
        }
        near_w.copy_from_slice(&tmp);
    }

    for i in 0..n {
        if base_f18[i] > sea_level + 25.0 && !near_w[i] {
            audit.max_upland_diff = audit.max_upland_diff.max((terrain_h[i] - base_f18[i]).abs());
        }
    }

    audit
}

#[cfg(test)]
mod tests {
    use super::*;

    const SEA: f32 = 63.0;

    /// A 1-wide diagonal (D8) braid thread in a carved valley, the FIX5_DIAG spot 2/4 shape.
    fn diagonal_thread(w: usize, h: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let n = w * h;
        let base_f18 = vec![132.2f32; n];
        let mut terrain_h = vec![128.6f32; n]; // valley floor, carved, dry
        let mut water_h = vec![f32::NAN; n];
        for k in 2..(w.min(h) - 2) {
            let i = k * w + k;
            terrain_h[i] = 126.5;
            water_h[i] = 128.1;
        }
        (base_f18, terrain_h, water_h)
    }

    fn wet4_components(is_wet: &[bool], w: usize, h: usize) -> usize {
        let mut seen = vec![false; w * h];
        let mut comps = 0;
        for s in 0..w * h {
            if !is_wet[s] || seen[s] {
                continue;
            }
            comps += 1;
            seen[s] = true;
            let mut st = vec![s];
            while let Some(u) = st.pop() {
                let (r, c) = (u / w, u % w);
                let nbs = [
                    (r > 0).then(|| u - w),
                    (r + 1 < h).then(|| u + w),
                    (c > 0).then(|| u - 1),
                    (c + 1 < w).then(|| u + 1),
                ];
                for v in nbs.into_iter().flatten() {
                    if is_wet[v] && !seen[v] {
                        seen[v] = true;
                        st.push(v);
                    }
                }
            }
        }
        comps
    }

    #[test]
    fn diagonal_thread_is_bridged_not_deleted() {
        let (w, h) = (24usize, 24usize);
        let (base_f18, mut t, mut wy) = diagonal_thread(w, h);
        let t0 = t.clone();
        let flat = vec![false; w * h];
        let spill = vec![f32::NAN; w * h];
        project_chunk_safety(&mut t, &mut wy, &base_f18, &flat, &spill, w, h, SEA);
        let wet: Vec<bool> = (0..w * h).map(|i| is_wet_cell(t[i], wy[i])).collect();
        // Every thread cell survives, at its own level and bed.
        for k in 2..(w - 2) {
            let i = k * w + k;
            assert!(wet[i], "thread cell ({k},{k}) deleted");
            assert_eq!(wy[i], 128.1);
            assert_eq!(t[i], 126.5);
        }
        // One 4-connected thread, nothing un-carved, nothing raised.
        assert_eq!(wet4_components(&wet, w, h), 1);
        for i in 0..w * h {
            assert!(t[i] <= t0[i], "raised at {i}: {} > {}", t[i], t0[i]);
            if wet[i] {
                assert_eq!(wy[i], 128.1, "bridge off the model level at {i}");
            }
        }
        let audit = audit_grid_safety(&t, &wy, &base_f18, &flat, w, h, SEA);
        assert_eq!(audit.puddle_1px_cells, 0);
    }

    #[test]
    fn bridge_is_window_invariant() {
        // Two random-ish diagonal webs evaluated in every 24x24 window offset of a 40x40 field:
        // the inner 16x16 of each window must match the full-field result.
        let (fw, fh) = (40usize, 40usize);
        let mut base = vec![0.0f32; fw * fh];
        let mut t = vec![0.0f32; fw * fh];
        let mut wy = vec![f32::NAN; fw * fh];
        let mut flat = vec![false; fw * fh];
        for r in 0..fh {
            for c in 0..fw {
                let i = r * fw + c;
                let hsh = (r as u32).wrapping_mul(73_856_093) ^ (c as u32).wrapping_mul(19_349_663);
                base[i] = 100.0 + (hsh % 7) as f32 * 0.3;
                t[i] = base[i] - (hsh % 3) as f32 * 0.5;
                if (r + c) % 5 == 0 || (r * 3 + c) % 11 == 0 || hsh % 13 == 0 {
                    wy[i] = t[i] + 0.05 + (hsh % 5) as f32 * 0.07;
                    flat[i] = hsh % 2 == 0;
                }
            }
        }
        let spill = vec![f32::NAN; fw * fh];
        let (mut ft, mut fwy) = (t.clone(), wy.clone());
        project_chunk_safety(&mut ft, &mut fwy, &base, &flat, &spill, fw, fh, SEA);
        let side = 24usize;
        for oz in 0..=(fh - side) {
            for ox in 0..=(fw - side) {
                let mut wt = vec![0.0f32; side * side];
                let mut ww = vec![0.0f32; side * side];
                let mut wb = vec![0.0f32; side * side];
                let mut wf = vec![false; side * side];
                for r in 0..side {
                    for c in 0..side {
                        let src = (oz + r) * fw + ox + c;
                        wt[r * side + c] = t[src];
                        ww[r * side + c] = wy[src];
                        wb[r * side + c] = base[src];
                        wf[r * side + c] = flat[src];
                    }
                }
                let ws = vec![f32::NAN; side * side];
                project_chunk_safety(&mut wt, &mut ww, &wb, &wf, &ws, side, side, SEA);
                for r in 4..20 {
                    for c in 4..20 {
                        let src = (oz + r) * fw + ox + c;
                        let i = r * side + c;
                        assert_eq!(wt[i].to_bits(), ft[src].to_bits(), "t at window ({ox},{oz}) cell ({c},{r})");
                        assert_eq!(ww[i].to_bits(), fwy[src].to_bits(), "w at window ({ox},{oz}) cell ({c},{r})");
                    }
                }
            }
        }
    }

    #[test]
    fn shallow_flat_water_film_is_wet() {
        // FIX5_DIAG spot 1: a 0.11 m Priority-Flood film between a stream and a pond.
        assert!(is_wet_column(64.66, 64.77, true));
        assert!(!is_wet_column(64.66, 64.77, false));
        assert!(!is_wet_column(64.77, 64.77, true));
        assert!(!is_wet_column(64.0, f32::NAN, true));
        // Equivalent to "the topmost water block is at or above the ground block".
        for k in 0..400 {
            let t = 60.0 + k as f32 * 0.0137;
            let w = t + 0.01 + (k % 13) as f32 * 0.011;
            assert!(super::super::block_fill::water_surface_block(w) >= t.floor() as i32);
        }
    }

    #[test]
    fn removed_speck_keeps_the_carved_floor() {
        let (w, h) = (24usize, 24usize);
        let n = w * h;
        let base_f18 = vec![132.2f32; n];
        let mut t = vec![128.6f32; n];
        let mut wy = vec![f32::NAN; n];
        t[10 * w + 10] = 126.5;
        wy[10 * w + 10] = 128.1;
        let flat = vec![false; n];
        let spill = vec![f32::NAN; n];
        project_chunk_safety(&mut t, &mut wy, &base_f18, &flat, &spill, w, h, SEA);
        assert!(!is_wet_cell(t[10 * w + 10], wy[10 * w + 10]));
        assert_eq!(t[10 * w + 10], 128.6, "speck must blend into the carved floor, not F18");
    }
}
