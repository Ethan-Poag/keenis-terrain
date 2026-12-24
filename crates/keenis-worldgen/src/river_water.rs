//! Vanilla-spread river water: exact steady-state solver for arbitrary integer water tops.
//!
//! Each wet footprint column `i` has an arbitrary integer body top `t[i]` (both even and odd Y —
//! no 2-block parity quantization!) and a solid bed `bed[i] < t[i]`.
//!
//! * **Flat pool interiors** (`top[i] == t[i]`): place a vanilla source (`level = 0`, `amount = 8,
//!   falling = false`) at the surface `y = t[i]` and falling water (`level = 8`) below it
//!   (`bed[i] + 1 .. t[i]`).
//! * **1-block elevation transitions** (`t_hi -> t_lo = t_hi - 1`): place vanilla flowing water
//!   (`level = 1..=7`, i.e. `amount = 7..=1`) at `y = t_lo + 1` forming a smooth sloped ramp up
//!   to 7 blocks long over falling water (`level = 8`) below.
//! * **Multi-block drops / waterfalls** (`hh[i] - t[i] >= 2`): place a vertical falling curtain
//!   (`level = 8`) for `t[i] + 1 .. hh[i]`, a flowing cap (`level = 1`, `amount = 7`) at `hh[i]`,
//!   and a smooth flowing apron (`level = 1..=7`) at `t[i] + 1` beyond the curtain.
//! * **Exact vanilla fixed-point closure**: runs bottom-up infinite-source closure (`>= 2`
//!   horizontal source neighbours over solid or source below, including adjacent sea water up to
//!   `SEA_TOP = 62`) so every single water block equals Pumpkin's real vanilla `FlowingWater`
//!   steady state (`get_new_liquid` + `try_flow` + `check_infinite_source_formation`).
//!
//! Compact encoding for [`crate::generation::river_carve`]: [`body_level`] returns `8` (falling
//! water) for every `y <= exact.water_top`, and [`Solution::cells`] stores all water cells above
//! the lowest non-falling cell (always at least the top surface cell at `top[i]`).

use std::cmp::Reverse;
use std::collections::{BTreeMap, BinaryHeap, VecDeque};

/// Longest flowing ramp, in cells, counted from amount 7 (`level = 1`) down to 1 (`level = 7`).
pub const RAMP_LEN: u8 = 7;

/// Maximum horizontal reach (in columns) a higher body can feed a ramp:
/// 1 film column beside the higher body + up to [`RAMP_LEN`] flowing ramp columns.
pub const RAMP_REACH: usize = 1 + RAMP_LEN as usize;

/// Sea water surface Y (vanilla sea fills `natural + 1 ..= SEA_TOP` with source blocks).
pub const SEA_TOP: i32 = 62;

/// Marks "not in the footprint" (or "not a sea column") in grid slices.
pub const NONE: i32 = i32::MIN;

/// One explicitly encoded water cell in a column.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Cell {
    pub y: i32,
    /// `1..=7` for flowing water, `8` for falling water (`falling = true`) or a source
    /// (`falling = false`).
    pub amount: u8,
    pub falling: bool,
}

impl Cell {
    /// Source water block (`level = 0`).
    #[must_use]
    pub const fn source(y: i32) -> Self {
        Self {
            y,
            amount: 8,
            falling: false,
        }
    }

    /// Falling water block (`level = 8`).
    #[must_use]
    pub const fn falling(y: i32) -> Self {
        Self {
            y,
            amount: 8,
            falling: true,
        }
    }

    /// Flowing water block with fluid `amount` in `1..=7` (block `level = 8 - amount` in `1..=7`).
    #[must_use]
    pub const fn flowing(y: i32, amount: u8) -> Self {
        Self {
            y,
            amount,
            falling: false,
        }
    }

    /// Whether this cell is a vanilla water source (`level = 0`).
    #[must_use]
    pub const fn is_source(self) -> bool {
        self.amount == 8 && !self.falling
    }

    /// The water block's `level` property: `0` source, `1..=7` flowing (`8 - amount`), `8` falling.
    #[must_use]
    pub const fn level(self) -> u8 {
        if self.falling { 8 } else { 8 - self.amount }
    }
}

/// The `level` of an implicit sub-surface body cell placed by `river_carve`: always falling water
/// (`level = 8`). Explicit source and flowing cells are emitted in [`Solution::cells`].
#[must_use]
pub const fn body_level(_y: i32) -> u8 {
    8
}

/// Solved water cells for a grid of columns, and the highest water Y per column.
#[derive(Clone, Debug, Default)]
pub struct Solution {
    /// Explicit water cells for each column, ascending `y`, starting from the lowest non-falling
    /// cell (or the top cell when every cell below it is falling `level = 8`). Every cell strictly
    /// below `cells[i][0].y` (down to `bed[i] + 1`) is implicit falling water (`level = 8`).
    pub cells: Vec<Vec<Cell>>,
    /// Highest water Y of each footprint column (`None` outside the footprint).
    pub top: Vec<Option<i32>>,
    /// Effective body top `eff_t[i]` after lip-gated 1-Lipschitz smoothing and infinite-source
    /// promotion (`NONE` when outside the footprint or dried out into a non-lip barrier).
    pub body_top: Vec<i32>,
}

#[inline]
fn neighbours(w: usize, h: usize, i: usize) -> impl Iterator<Item = usize> {
    let (x, z) = (i % w, i / w);
    [
        (x + 1 < w).then(|| i + 1),
        (x > 0).then(|| i - 1),
        (z + 1 < h).then(|| i + w),
        (z > 0).then(|| i - w),
    ]
    .into_iter()
    .flatten()
}

/// Max-plus fill of level `y` over the columns `eligible` (which hold no water at `y` yet):
/// every cell gets `max(neighbour amounts at y) - 1` while `>= 1`.
#[expect(clippy::too_many_arguments)]
fn fill_level_with_scratch(
    w: usize,
    h: usize,
    y: i32,
    eligible: &[usize],
    amount_at: impl Fn(usize, i32) -> u8,
    best: &mut [u8],
    marks: &mut [u32],
    epoch: &mut u32,
    heap: &mut BinaryHeap<(u8, usize)>,
    touched: &mut Vec<usize>,
    out: &mut Vec<(usize, u8)>,
) {
    *epoch = epoch.wrapping_add(1);
    if *epoch == 0 {
        marks.fill(0);
        *epoch = 1;
    }
    let g = *epoch;
    heap.clear();
    touched.clear();
    out.clear();
    for &i in eligible {
        marks[i] = g;
    }
    for &i in eligible {
        let a = neighbours(w, h, i)
            .map(|n| amount_at(n, y))
            .max()
            .unwrap_or(0);
        if a >= 2 {
            best[i] = a - 1;
            touched.push(i);
            heap.push((a - 1, i));
        }
    }
    while let Some((a, i)) = heap.pop() {
        if best[i] != a || a < 2 {
            continue;
        }
        for n in neighbours(w, h, i) {
            if marks[n] == g && best[n] < a - 1 {
                if best[n] == 0 {
                    touched.push(n);
                }
                best[n] = a - 1;
                heap.push((a - 1, n));
            }
        }
    }
    for &i in touched.iter() {
        let a = best[i];
        if a > 0 {
            out.push((i, a));
            best[i] = 0;
        }
    }
    out.sort_unstable();
}

/// The 1-Lipschitz pass over wet columns: every wet pair `t[u] >= t[v] + 2` whose step is not
/// `held(u, v, t[u], t[v])` lowers `u` to a spill level, lowest `v` first, to a fixed point (a
/// lowered column can expose the next one upstream). Without `keep_wet` the spill level is
/// `t[v] + 1` and a column whose spill level reaches its bed is dried (`NONE`); with `keep_wet` it
/// is `max(t[v] + 1, bed[u] + 1)`, so a column is never dried.
fn clamp_steps(
    w: usize,
    h: usize,
    t: &mut [i32],
    bed: &[i32],
    keep_wet: bool,
    held: impl Fn(usize, usize, i32, i32) -> bool,
) {
    let mut heap: BinaryHeap<Reverse<(i32, usize)>> = BinaryHeap::new();
    for v in 0..w * h {
        let tv = t[v];
        if tv == NONE {
            continue;
        }
        if neighbours(w, h, v).any(|u| t[u] != NONE && t[u] >= tv + 2 && !held(u, v, t[u], tv)) {
            heap.push(Reverse((tv, v)));
        }
    }
    while let Some(Reverse((tv, v))) = heap.pop() {
        if t[v] != tv {
            continue;
        }
        for u in neighbours(w, h, v) {
            let tu = t[u];
            if tu == NONE || tu <= tv + 1 || held(u, v, tu, tv) {
                continue;
            }
            let spill = if keep_wet { (tv + 1).max(bed[u] + 1) } else { tv + 1 };
            if spill >= tu {
                continue;
            }
            if spill <= bed[u] {
                t[u] = NONE;
            } else {
                t[u] = spill;
                heap.push(Reverse((spill, u)));
            }
        }
    }
}

/// p5-fix7 B1b: a fall needs a rock sill. A step between 4-adjacent wet columns `u` (level
///
/// `t_u`, bed `bed_u`) and `v` (level `t_v <= t_u - 2`) is a waterfall when the rock face of the
/// step stands at least as tall as the water on top of it: `bed_u - t_v >= t_u - bed_u` (water
/// flowing over a rock step, not a wall of water beside a lower one). Otherwise nothing holds
/// `u`'s water on `v`'s side: it spills to `max(t_v + 1, bed_u + 1)`, which keeps `u` wet.
/// Repeated to a fixed point, lowest water first (Priority-Flood at block scale). Never raises a
/// level and never dries a column.
pub fn spill_unsupported_steps(w: usize, h: usize, t: &mut [i32], bed: &[i32]) {
    debug_assert_eq!(t.len(), w * h);
    debug_assert_eq!(bed.len(), w * h);
    clamp_steps(w, h, t, bed, true, |u, _, tu, tv| is_sill_fall(tu, bed[u], tv));
}

/// Whether the step from wet column `u` down to wet column `v` is a waterfall over a rock sill
///
/// (B1b): `t_u >= t_v + 2` and the rock face `bed_u - t_v` is at least the water depth
/// `t_u - bed_u` standing on it. After [`spill_unsupported_steps`] every step of two blocks or
/// more is one.
#[must_use]
pub const fn is_sill_fall(t_u: i32, bed_u: i32, t_v: i32) -> bool {
    t_u != NONE && t_v != NONE && t_u >= t_v + 2 && bed_u - t_v >= t_u - bed_u
}

/// p5-fix7 F2: a pour-over brink at a sill fall. The fall from `u` (level `t_up`) onto the lower
///
/// water at `v` moves one column out: `v` keeps its rock up to `t_up - 2` (never above its
/// natural top), holds water one block below `u`, so a vanilla flowing ramp at `t_up` pours over
/// it, and the curtain stands in `w`, the next column out, falling from `t_up - 1`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Brink {
    /// The brink column (the lower column of the original fall).
    pub v: usize,
    /// The upper column of the fall (its rock sill holds `t_up`).
    pub u: usize,
    /// The column one further out (`2 v - u`), where the curtain stands.
    pub w: usize,
    /// Level of `u`.
    pub t_up: i32,
    /// Level and bed of `v` before it became a brink.
    pub t_v: i32,
    pub bed_v: i32,
}

impl Brink {
    /// Level of the brink water (one block below the upper water).
    #[must_use]
    pub const fn level(&self) -> i32 {
        self.t_up - 1
    }

    /// Bed of the brink (its rock sill).
    #[must_use]
    pub const fn bed(&self) -> i32 {
        self.t_up - 2
    }
}

/// The pour-over brinks of a grid whose steps are all sill falls (after
///
/// [`spill_unsupported_steps`]), read from one snapshot of the levels so the result does not
/// depend on scan order. Column `v` becomes a brink when:
/// * exactly one 4-neighbour `u` is two or more blocks higher (one fall direction), and every
///   other wet neighbour is at most at `v`'s level;
/// * `w = 2 v - u` is wet, at `v`'s pool (`t[v] - 1 ..= t[v]`), and stays at least two blocks
///   below the brink (`t_up >= t[w] + 3`), so a curtain still falls in `w`;
/// * `v`'s natural top reaches the brink rock (`natural(v) >= t_up - 2`): carve-only.
#[must_use]
pub fn pour_over_brinks(
    gw: usize,
    gh: usize,
    t: &[i32],
    bed: &[i32],
    mut natural: impl FnMut(usize) -> i32,
) -> Vec<Brink> {
    debug_assert_eq!(t.len(), gw * gh);
    let mut out = Vec::new();
    if gw < 3 || gh < 3 {
        return out;
    }
    for gz in 1..gh - 1 {
        for gx in 1..gw - 1 {
            let v = gz * gw + gx;
            let tv = t[v];
            if tv == NONE || tv <= SEA_TOP {
                continue;
            }
            let mut up = None;
            let mut ok = true;
            for n in [v - 1, v + 1, v - gw, v + gw] {
                let tn = t[n];
                if tn == NONE || tn <= tv {
                    continue;
                }
                if tn >= tv + 2 && up.is_none() {
                    up = Some(n);
                } else {
                    ok = false;
                }
            }
            let Some(u) = up.filter(|_| ok) else { continue };
            let w = 2 * v - u;
            let (tu, tw) = (t[u], t[w]);
            if tw == NONE || tw > tv || tw < tv - 1 || tu < tw + 3 {
                continue;
            }
            debug_assert!(is_sill_fall(tu, bed[u], tv));
            if natural(v) < tu - 2 {
                continue;
            }
            out.push(Brink {
                v,
                u,
                w,
                t_up: tu,
                t_v: tv,
                bed_v: bed[v],
            });
        }
    }
    out
}

/// Whether solved column `i` holds water at `y` that could spread sideways into air beside it:
/// anything but a falling curtain cell above its body (body cells sit on its bed or on water and
/// are written as sources or `level = 8` over solid ground).
fn spreading_water_at(sol: &Solution, bed: &[i32], i: usize, y: i32) -> bool {
    let Some(top) = sol.top[i] else { return false };
    if y <= bed[i] || y > top {
        return false;
    }
    if y <= sol.body_top[i] {
        return true;
    }
    sol.cells[i].iter().find(|c| c.y == y).map_or_else(
        || sol.cells[i].first().is_none_or(|c| c.y < y),
        |c| !c.falling,
    )
}

/// p5-fix7 F2 plunge notch: the air the brink `b` can have carved under its rock, behind the
///
/// curtain in `w`, as `(y_lo, y_hi)`. It keeps two blocks of caprock under the brink water
/// (`y_hi <= t_up - 4`), stays within the rock under the upper water (`y_hi <= bed[u]`), and
/// only reaches down while no 4-neighbour holds water at that height other than a falling
/// curtain, so no water can spread into it.
#[must_use]
pub fn plunge_notch(gw: usize, sol: &Solution, bed: &[i32], b: &Brink) -> Option<(i32, i32)> {
    let v = b.v;
    let y_hi = (b.t_up - 4).min(bed[b.u]);
    let floor = sol.body_top[b.w].max(SEA_TOP);
    let mut y_lo = None;
    let mut y = y_hi;
    while y > floor {
        if [v - 1, v + 1, v - gw, v + gw]
            .into_iter()
            .any(|n| spreading_water_at(sol, bed, n, y))
        {
            break;
        }
        y_lo = Some(y);
        y -= 1;
    }
    y_lo.map(|lo| (lo, y_hi))
}

/// Solves exact vanilla-spread water states on a `w` × `h` grid (index `z * w + x`) without
///
/// external sea columns. `t[i]` is the desired integer body top of footprint column `i` (any
/// integer, even or odd) or [`NONE`]; `bed[i]` is its topmost solid Y (`< t[i]`).
#[must_use]
pub fn solve(w: usize, h: usize, t: &[i32], bed: &[i32]) -> Solution {
    solve_with_sea(w, h, t, bed, &[])
}

/// Solves exact vanilla-spread water states on a `w` × `h` grid, also accounting for adjacent
/// vanilla sea columns whose water sources occupy `sea_floor[i] + 1 ..= SEA_TOP`.
///
/// Pass an empty `sea_floor` slice when no sea columns are present; otherwise `sea_floor.len()`
/// must equal `w * h`, with `sea_floor[i] < SEA_TOP` (and `!= NONE`) for sea columns and `NONE`
/// for non-sea columns.
#[must_use]
pub fn solve_with_sea(w: usize, h: usize, t: &[i32], bed: &[i32], sea_floor: &[i32]) -> Solution {
    solve_with_sea_and_lips(w, h, t, bed, sea_floor, &[])
}

/// Solves exact vanilla-spread water states on a `w` × `h` grid with optional sea columns and
/// explicit flow-path knickpoint waterfall-lip gating.
///
/// When `waterfall_lip` is non-empty (`waterfall_lip.len() == w * h`):
/// * A 1-block step (`eff_t[nb] == eff_t[i] + 1`) is a normal river-gradient smooth vanilla ramp
///   (`RAMP_LEN = 7`), allowed anywhere on flowing channels.
/// * A multi-block vertical falling curtain (`eff_t[nb] - eff_t[i] >= 2`) is ONLY generated when
///   the drop crosses an explicit waterfall lip (`waterfall_lip[i] || waterfall_lip[nb]`).
/// * Any non-lip wet-to-wet edge with `eff_t[u] - eff_t[v] >= 2` is clamped via a 1-Lipschitz
///   Dijkstra pass (`eff_t[u] <= eff_t[v] + 1`, turning `u` dry if `eff_t[v] + 1 <= bed[u]`),
///   preventing freestanding lateral water walls while keeping exact vanilla fluid equilibrium.
///
/// Pass an empty `waterfall_lip` slice (`&[]`) to allow multi-block drops on all edges (legacy
/// unit-test behavior).
#[must_use]
#[expect(clippy::too_many_lines, reason = "one fixed-point solver; kept whole so the pass order stays easy to audit")]
pub fn solve_with_sea_and_lips(
    w: usize,
    h: usize,
    t: &[i32],
    bed: &[i32],
    sea_floor: &[i32],
    waterfall_lip: &[bool],
) -> Solution {
    let n = w * h;
    debug_assert_eq!(t.len(), n);
    debug_assert_eq!(bed.len(), n);
    let has_sea = !sea_floor.is_empty();
    debug_assert!(!has_sea || sea_floor.len() == n);
    let has_lips = !waterfall_lip.is_empty();
    debug_assert!(!has_lips || waterfall_lip.len() == n);

    let mut eff_t = t.to_vec();

    // Enforce non-lip 1-Lipschitz constraint: multi-block vertical curtains (`eff_t[u] - eff_t[v] >= 2`)
    // are only physically valid across explicit flow-path knickpoint waterfall lips. On any non-lip
    // wet-to-wet edge, clamp `eff_t[u] <= eff_t[v] + 1` (or dry `u` into a solid rock barrier if
    // `eff_t[v] + 1 <= bed[u]`) so vanilla fluid rules remain at exact steady state (0 diffs).
    let enforce_non_lip_lipschitz = |eff_t: &mut [i32]| {
        if !has_lips {
            return;
        }
        clamp_steps(w, h, eff_t, bed, false, |u, v, _, _| {
            waterfall_lip[u] || waterfall_lip[v]
        });
    };
    enforce_non_lip_lipschitz(&mut eff_t);

    // Reusable buffers across outer fixed-point iterations (normally executes once).
    let mut hh = vec![NONE; n];
    let mut top_y = vec![NONE; n];
    let mut top_amt = vec![0u8; n];
    let mut top_is_src = vec![false; n];
    let mut src_lo = vec![NONE; n];

    let mut best_scratch = vec![0u8; n];
    let mut marks_scratch = vec![0u32; n];
    let mut epoch = 0u32;
    let mut heap_scratch: BinaryHeap<(u8, usize)> = BinaryHeap::new();
    let mut touched_scratch: Vec<usize> = Vec::new();
    let mut fill_out: Vec<(usize, u8)> = Vec::new();
    let mut queue: VecDeque<usize> = VecDeque::new();
    let mut in_queue = vec![false; n];

    // Outer loop: normally runs 1 pass; only repeats if bottom-up infinite-source closure on a
    // shallow 1-block-deep bed promotes a flowing top cell into a source (raising eff_t[i]).
    for _pass in 0..16 {
        let mut any_film = false;

        // Phase 1: Forced film over elevation drops (hh[i] > eff_t[i]).
        for i in 0..n {
            let ti = eff_t[i];
            if ti == NONE {
                hh[i] = NONE;
                top_y[i] = NONE;
                top_amt[i] = 0;
                top_is_src[i] = false;
                continue;
            }
            let h_nb = neighbours(w, h, i)
                .filter_map(|nb| {
                    let tn = eff_t[nb];
                    if tn == NONE || tn <= ti {
                        return None;
                    }
                    (tn - ti == 1 || !has_lips || waterfall_lip[i] || waterfall_lip[nb]).then_some(tn)
                })
                .max()
                .unwrap_or(NONE);
            hh[i] = h_nb;
            if h_nb > ti {
                any_film = true;
                top_y[i] = h_nb;
                top_amt[i] = RAMP_LEN;
                top_is_src[i] = false;
            } else {
                top_y[i] = ti;
                top_amt[i] = 8;
                top_is_src[i] = true;
            }
        }

        // Phase 2: Smooth vanilla-spread flowing ramps at y = eff_t[i] + 1 over columns without
        // a forced film.
        if any_film {
            let mut by_level: BTreeMap<i32, Vec<usize>> = BTreeMap::new();
            for i in 0..n {
                if eff_t[i] != NONE && hh[i] <= eff_t[i] {
                    by_level.entry(eff_t[i] + 1).or_default().push(i);
                }
            }
            let mut ramp_updates: Vec<(usize, i32, u8)> = Vec::new();
            for (&y, eligible) in &by_level {
                // Existing water at level `y` before ramps are added:
                // - body column with eff_t[k] >= y -> amount 8 (source or falling)
                // - film column with eff_t[k] < y < hh[k] -> amount 8 (falling curtain)
                // - film cap column with hh[k] == y > eff_t[k] -> amount 7 (flowing cap)
                let amount_at = |k: usize, qy: i32| -> u8 {
                    let tk = eff_t[k];
                    if tk == NONE || qy <= bed[k] {
                        return 0;
                    }
                    if qy <= tk {
                        return 8;
                    }
                    if hh[k] > tk && qy <= hh[k] {
                        return if qy < hh[k] { 8 } else { RAMP_LEN };
                    }
                    0
                };
                fill_level_with_scratch(
                    w,
                    h,
                    y,
                    eligible,
                    amount_at,
                    &mut best_scratch,
                    &mut marks_scratch,
                    &mut epoch,
                    &mut heap_scratch,
                    &mut touched_scratch,
                    &mut fill_out,
                );
                for &(i, a) in &fill_out {
                    ramp_updates.push((i, y, a.min(RAMP_LEN)));
                }
            }
            for (i, y, a) in ramp_updates {
                top_y[i] = y;
                top_amt[i] = a;
                top_is_src[i] = false;
            }
        }

        // Phase 3: Exact vanilla bottom-up infinite-source closure.
        //
        // Every wet column starts with sources ONLY at `y == top_y[i]` when `top_is_src[i]`.
        // Sub-surface cells start as Falling(8). Any non-source cell `(i, y)` with `src_nb >= 2`
        // and `(y == bed[i] + 1 || is_source(i, y - 1))` converts to a source in vanilla, so
        // promoted sources always form a contiguous prefix `bed[i] + 1 ..= src_lo[i]`.
        queue.clear();
        for i in 0..n {
            src_lo[i] = if eff_t[i] == NONE { NONE } else { bed[i] };
            in_queue[i] = false;
        }

        let is_src = |k: usize, qy: i32, src_lo: &[i32], top_is_src: &[bool], top_y: &[i32]| -> bool {
            if src_lo[k] != NONE {
                (qy > bed[k] && qy <= src_lo[k]) || (top_is_src[k] && qy == top_y[k])
            } else if has_sea && sea_floor[k] != NONE {
                qy > sea_floor[k] && qy <= SEA_TOP
            } else {
                false
            }
        };

        let src_nb_count =
            |k: usize, qy: i32, src_lo: &[i32], top_is_src: &[bool], top_y: &[i32]| -> usize {
                neighbours(w, h, k)
                    .filter(|&nb| is_src(nb, qy, src_lo, top_is_src, top_y))
                    .count()
            };

        for i in 0..n {
            if eff_t[i] == NONE {
                continue;
            }
            let cand_y = src_lo[i] + 1;
            if cand_y <= top_y[i]
                && !(top_is_src[i] && cand_y == top_y[i])
                && src_nb_count(i, cand_y, &src_lo, &top_is_src, &top_y) >= 2
            {
                in_queue[i] = true;
                queue.push_back(i);
            }
        }

        let mut top_promoted = false;
        while let Some(i) = queue.pop_front() {
            in_queue[i] = false;
            loop {
                let y = src_lo[i] + 1;
                if y > top_y[i] || (top_is_src[i] && y == top_y[i]) {
                    break;
                }
                if src_nb_count(i, y, &src_lo, &top_is_src, &top_y) < 2 {
                    break;
                }
                src_lo[i] = y;
                if y == top_y[i] {
                    top_is_src[i] = true;
                    top_amt[i] = 8;
                    if eff_t[i] < y {
                        eff_t[i] = y;
                        top_promoted = true;
                    }
                }
                // Notify horizontal wet neighbours whose next promotion level is `y`.
                for nb in neighbours(w, h, i) {
                    if eff_t[nb] != NONE && !in_queue[nb] {
                        let nb_y = src_lo[nb] + 1;
                        if nb_y == y
                            && nb_y <= top_y[nb]
                            && !(top_is_src[nb] && nb_y == top_y[nb])
                            && src_nb_count(nb, nb_y, &src_lo, &top_is_src, &top_y) >= 2
                        {
                            in_queue[nb] = true;
                            queue.push_back(nb);
                        }
                    }
                }
            }
        }

        if !top_promoted {
            break;
        }
        enforce_non_lip_lipschitz(&mut eff_t);
    }

    // Phase 4: Build compact `Solution`.
    let mut cells = vec![Vec::new(); n];
    let mut top = vec![None; n];
    for i in 0..n {
        if eff_t[i] == NONE {
            continue;
        }
        let m = top_y[i];
        top[i] = Some(m);
        let col = &mut cells[i];
        if src_lo[i] > bed[i] {
            // Explicit encoding from bed[i] + 1 ..= m because promoted sources sit below falling
            // or surface cells.
            for y in bed[i] + 1..=src_lo[i] {
                col.push(Cell::source(y));
            }
            for y in src_lo[i] + 1..m {
                col.push(Cell::falling(y));
            }
            if src_lo[i] < m {
                col.push(if top_is_src[i] {
                    Cell::source(m)
                } else {
                    Cell::flowing(m, top_amt[i])
                });
            }
        } else {
            // Common case: every cell in bed[i] + 1 .. m is implicit Falling(8); emit only `m`.
            col.push(if top_is_src[i] {
                Cell::source(m)
            } else {
                Cell::flowing(m, top_amt[i])
            });
        }
    }

    Solution {
        cells,
        top,
        body_top: eff_t,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    /// Returns `(amount, falling)` at `(i, y)` from a [`Solution`] (matching `river_carve`'s
    /// reconstruction with `body_level(y) = 8` below `cells[i][0].y`).
    fn cell_at(
        s: &Solution,
        t: &[i32],
        bed: &[i32],
        sea_floor: &[i32],
        i: usize,
        y: i32,
    ) -> Option<(u8, bool)> {
        if t[i] == NONE {
            if !sea_floor.is_empty() && sea_floor[i] != NONE && y > sea_floor[i] && y <= SEA_TOP {
                return Some((8, false));
            }
            return None;
        }
        let top = s.top[i]?;
        if y <= bed[i] || y > top {
            return None;
        }
        let first_explicit = s.cells[i].first().map_or(top + 1, |c| c.y);
        if y < first_explicit {
            return Some((8, true));
        }
        s.cells[i]
            .iter()
            .find(|c| c.y == y)
            .map(|c| (c.amount, c.falling))
    }

    /// Asserts EVERY rule of Pumpkin's real vanilla `FlowingWater` (`get_new_liquid`,
    /// `check_infinite_source_formation`, and `try_flow` horizontal spread quiescence) across
    /// every wet cell of the grid. Assumes dry non-sea banks are solid up to `>= max(adjacent top)`.
    fn assert_exact_vanilla_fixed_point(
        w: usize,
        h: usize,
        t: &[i32],
        bed: &[i32],
        sea_floor: &[i32],
        s: &Solution,
    ) -> usize {
        let mut checked = 0usize;
        for i in 0..w * h {
            if t[i] == NONE {
                continue;
            }
            let top = s.top[i].expect("wet column must have top");
            assert!(top >= t[i], "top {top} < t {}", t[i]);
            for y in bed[i] + 1..=top {
                let (amount, falling) = cell_at(s, t, bed, sea_floor, i, y)
                    .expect("water column must be contiguous from bed+1..=top");
                let is_source = amount == 8 && !falling;
                let above = cell_at(s, t, bed, sea_floor, i, y + 1).is_some();
                let below_water = cell_at(s, t, bed, sea_floor, i, y - 1);
                let below_solid = y - 1 == bed[i];
                let below_source = matches!(below_water, Some((8, false)));

                // 1. Downward containment: never air directly below water.
                assert!(
                    below_solid || below_water.is_some(),
                    "air below water at ({i}, {y})"
                );

                let mut src_nb = 0usize;
                let mut hi_nb = 0u8;
                for nb in neighbours(w, h, i) {
                    if let Some((na, nf)) = cell_at(s, t, bed, sea_floor, nb, y) {
                        if na == 8 && !nf {
                            src_nb += 1;
                        }
                        hi_nb = hi_nb.max(if nf { 8 } else { na });
                    }
                }

                // 2. Non-source `get_new_liquid` + infinite-source check.
                if !is_source {
                    checked += 1;
                    assert!(
                        !(src_nb >= 2 && (below_solid || below_source)),
                        "infinite source conversion would trigger at ({i}, {y}): src_nb={src_nb}, below_solid={below_solid}, below_source={below_source}"
                    );
                    if above {
                        assert!(falling, "({i}, {y}) has water above but is not falling");
                    } else {
                        assert!(!falling, "({i}, {y}) is falling without water above");
                        assert!(hi_nb >= 2, "({i}, {y}) would drain: hi_nb={hi_nb}");
                        assert_eq!(
                            amount,
                            hi_nb - 1,
                            "({i}, {y}) flowing amount mismatch: got {amount}, expected {}",
                            hi_nb - 1
                        );
                    }
                }

                // 3. Horizontal spread quiescence (`try_flow` -> `flow_to_sides`).
                let can_spread_sideways = if is_source {
                    below_solid || src_nb >= 3
                } else {
                    below_solid && (falling || amount >= 2)
                };
                if can_spread_sideways {
                    for nb in neighbours(w, h, i) {
                        if t[nb] == NONE {
                            // Dry bank is assumed solid up to `lim >= top`, sea is source <= SEA_TOP.
                            if !sea_floor.is_empty() && sea_floor[nb] != NONE {
                                assert!(
                                    y <= SEA_TOP,
                                    "water at ({i}, {y}) would spill above sea onto ({nb}, {y})"
                                );
                            }
                            continue;
                        }
                        // Wet neighbour must not be air at `y` (either solid bed or water).
                        let nb_solid = y <= bed[nb];
                        let nb_water = cell_at(s, t, bed, sea_floor, nb, y).is_some();
                        assert!(
                            nb_solid || nb_water,
                            "({i}, {y}) (source={is_source}, below_solid={below_solid}) would spread sideways into air at ({nb}, {y})"
                        );
                    }
                }
            }
        }
        checked
    }

    #[test]
    fn flat_pool_supports_both_even_and_odd_y() {
        for y_top in [62, 63, 64, 65, 71, 100] {
            let t = vec![y_top; 5 * 3];
            let bed = vec![y_top - 3; 5 * 3];
            let s = solve(5, 3, &t, &bed);
            for i in 0..15 {
                assert_eq!(s.top[i], Some(y_top));
                assert_eq!(s.cells[i], vec![Cell::source(y_top)]);
            }
            assert_exact_vanilla_fixed_point(5, 3, &t, &bed, &[], &s);
        }
    }

    #[test]
    fn one_block_drop_creates_smooth_seven_block_flowing_ramp() {
        // 1-block drop from odd y=65 to even y=64 (12 columns).
        let n = 12;
        let mut t = vec![64; n];
        t[0] = 65;
        let bed = vec![60; n];
        let s = solve(n, 1, &t, &bed);
        // Column 0: flat pool source at 65.
        assert_eq!(s.cells[0], vec![Cell::source(65)]);
        assert_eq!(s.top[0], Some(65));
        // Columns 1..=7: smooth flowing ramp level=1..=7 (amounts 7..=1) at y=65.
        for (k, i) in (1..=7).enumerate() {
            let amount = 7 - k as u8;
            assert_eq!(s.cells[i], vec![Cell::flowing(65, amount)], "col {i}");
            assert_eq!(s.top[i], Some(65));
        }
        // Columns 8..=11: flat downstream pool source at y=64.
        for i in 8..n {
            assert_eq!(s.cells[i], vec![Cell::source(64)], "col {i}");
            assert_eq!(s.top[i], Some(64));
        }
        assert_exact_vanilla_fixed_point(n, 1, &t, &bed, &[], &s);
    }

    #[test]
    fn multi_block_waterfall_drop_gets_curtain_and_apron_ramp() {
        // 5-block drop from y=70 to y=65 (odd!).
        let n = 12;
        let mut t = vec![65; n];
        t[0] = 70;
        let bed = vec![60; n];
        let s = solve(n, 1, &t, &bed);
        // Column 1: cap at 70 (amount 7), implicit falling curtain 61..=69.
        assert_eq!(s.cells[1], vec![Cell::flowing(70, 7)]);
        assert_eq!(s.top[1], Some(70));
        // Columns 2..=8: smooth apron ramp at y=66 (amounts 7..=1) fed by column 1's falling 66.
        for (k, i) in (2..=8).enumerate() {
            let amount = 7 - k as u8;
            assert_eq!(s.cells[i], vec![Cell::flowing(66, amount)], "col {i}");
            assert_eq!(s.top[i], Some(66));
        }
        // Columns 9..=11: flat pool at y=65.
        for (i, cells) in s.cells.iter().enumerate().take(n).skip(9) {
            assert_eq!(*cells, vec![Cell::source(65)], "col {i}");
        }
        assert_exact_vanilla_fixed_point(n, 1, &t, &bed, &[], &s);
    }

    #[test]
    fn diagonal_one_block_step_has_zero_infinite_source_cascade() {
        // Diagonal boundary between t=65 (upper-left triangle) and t=64 (lower-right triangle).
        let (w, h) = (16, 16);
        let mut t = vec![64; w * h];
        for z in 0..h {
            for x in 0..w {
                if x + z < 10 {
                    t[z * w + x] = 65;
                }
            }
        }
        let bed = vec![60; w * h];
        let s = solve(w, h, &t, &bed);
        // Far lower-right corner (15, 15) must remain at y=64 (no infinite-source flood to 65).
        assert_eq!(s.top[15 * w + 15], Some(64));
        assert_eq!(s.cells[15 * w + 15], vec![Cell::source(64)]);
        assert_exact_vanilla_fixed_point(w, h, &t, &bed, &[], &s);
    }

    #[test]
    fn shallow_bed_and_sea_mouth_satisfy_exact_vanilla_rules() {
        // River at t=62..64 meeting sea columns (`sea_floor = 58`) with shallow depth=1 beds.
        let (w, h) = (16, 12);
        let mut t = vec![NONE; w * h];
        let mut bed = vec![0; w * h];
        let mut sea = vec![NONE; w * h];
        for z in 0..h {
            for x in 0..w {
                let i = z * w + x;
                if x < 3 {
                    sea[i] = 58;
                } else if (2..10).contains(&z) {
                    let ti = if x < 7 {
                        62
                    } else if x < 12 {
                        63
                    } else {
                        64
                    };
                    t[i] = ti;
                    // Shallow depth 1 near edges, depth 3 in channel center.
                    bed[i] = if z == 2 || z == 9 { ti - 1 } else { ti - 3 };
                }
            }
        }
        let s = solve_with_sea(w, h, &t, &bed, &sea);
        assert_exact_vanilla_fixed_point(w, h, &t, &bed, &sea, &s);
    }

    #[test]
    fn solver_cells_satisfy_vanilla_rules_on_noisy_arbitrary_parity_grid() {
        let (w, h) = (28usize, 24usize);
        let mut t = vec![NONE; w * h];
        let mut bed = vec![0i32; w * h];
        let mut seed = 12345u64;
        for z in 0..h {
            for x in 0..w {
                seed = seed
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                if (x as i32 - 14).abs() <= 7 + (seed >> 60) as i32 / 8 {
                    // Arbitrary even AND odd integer water tops + mix of shallow (depth 1) & deep beds.
                    let ti = 62 + ((seed >> 40) % 7) as i32 + (x as i32 / 3);
                    let depth = 1 + ((seed >> 32) % 4) as i32;
                    t[z * w + x] = ti;
                    bed[z * w + x] = ti - depth;
                }
            }
        }
        let s = solve(w, h, &t, &bed);
        let checked = assert_exact_vanilla_fixed_point(w, h, &t, &bed, &[], &s);
        assert!(checked > 100, "checked={checked}");
    }

    #[test]
    fn steep_cascade_face_connects_cleanly_with_zero_floating_sources() {
        // Multi-tier steep cascade (drops of 6 and 4 blocks across a 3-wide waterfall chute).
        let (w, h) = (12usize, 5usize);
        let mut t = vec![NONE; w * h];
        let mut bed = vec![0i32; w * h];
        for z in 1..4 {
            for x in 0..w {
                let i = z * w + x;
                let ti = if x < 3 {
                    82
                } else if x < 5 {
                    76
                } else if x < 7 {
                    72
                } else {
                    68
                };
                t[i] = ti;
                bed[i] = ti - 2;
            }
        }
        let s = solve(w, h, &t, &bed);
        assert_exact_vanilla_fixed_point(w, h, &t, &bed, &[], &s);

        // Verify every drop column (`|Δwater_y| >= 2`) connects continuously from upper lip to bed.
        for z in 1..4 {
            let i_drop1 = z * w + 3;
            assert_eq!(s.top[i_drop1], Some(82));
            assert_eq!(s.cells[i_drop1], vec![Cell::flowing(82, 7)]);
            let i_drop2 = z * w + 5;
            assert_eq!(s.top[i_drop2], Some(76));
            assert_eq!(s.cells[i_drop2], vec![Cell::flowing(76, 7)]);
        }
    }

    #[test]
    fn smooth_steep_rapid_emits_continuous_flowing_water_with_zero_source_banding() {
        // Steep gorge rapid dropping 1 block every 4 columns (slope 0.25, arbitrary even/odd Y).
        // Every column inside the rapid must be smooth vanilla flowing water (levels 1..=7) with
        // ZERO interior Source blocks (preventing staircase ice/water banding).
        let (w, h) = (20usize, 5usize);
        let mut t = vec![NONE; w * h];
        let mut bed = vec![0i32; w * h];
        for z in 1..4 {
            for x in 0..w {
                let i = z * w + x;
                let ti = 90 - (x as i32 / 4);
                t[i] = ti;
                bed[i] = ti - 2;
            }
        }
        let s = solve(w, h, &t, &bed);
        assert_exact_vanilla_fixed_point(w, h, &t, &bed, &[], &s);
        for z in 1..4 {
            for x in 4..w {
                let i = z * w + x;
                let top_cell = s.cells[i].last().expect("rapid column must have top cell");
                assert!(
                    !top_cell.is_source(),
                    "steep rapid column ({x},{z}) emitted flat Source instead of flowing water: {top_cell:?}"
                );
                assert!(
                    (1..=7).contains(&top_cell.level()),
                    "rapid column ({x},{z}) expected flowing level 1..=7, got {}",
                    top_cell.level()
                );
            }
        }
    }

    #[test]
    fn crisp_waterfall_drop_has_single_curtain_and_smooth_apron_with_zero_mid_bands() {
        // 20-block crisp waterfall drop (110 -> 90) into a plunge pool.
        let (w, h) = (16usize, 5usize);
        let mut t = vec![NONE; w * h];
        let mut bed = vec![0i32; w * h];
        for z in 1..4 {
            for x in 0..w {
                let i = z * w + x;
                let ti = if x < 3 { 110 } else { 90 };
                t[i] = ti;
                bed[i] = if x < 3 { 108 } else { 85 };
            }
        }
        let s = solve(w, h, &t, &bed);
        assert_exact_vanilla_fixed_point(w, h, &t, &bed, &[], &s);
        for z in 1..4 {
            // Column 3: single continuous falling curtain 86..=109 capped by Flowing(110, 7).
            let i_curtain = z * w + 3;
            assert_eq!(s.top[i_curtain], Some(110));
            assert_eq!(s.cells[i_curtain], vec![Cell::flowing(110, 7)]);
            // Columns 4..=10: smooth 7-block flowing apron at y=91 (amounts 7..=1).
            for (k, x) in (4..=10).enumerate() {
                let i = z * w + x;
                assert_eq!(s.top[i], Some(91));
                assert_eq!(s.cells[i], vec![Cell::flowing(91, 7 - k as u8)]);
            }
            // Columns 11..16: calm plunge pool at y=90.
            for x in 11..w {
                let i = z * w + x;
                assert_eq!(s.top[i], Some(90));
                assert_eq!(s.cells[i], vec![Cell::source(90)]);
            }
        }
    }

    #[test]
    fn non_lip_multi_block_drop_never_emits_vertical_curtain_and_stays_in_equilibrium() {
        // Two side-by-side channels at y=110 (bed=108) and y=90 (bed=85) with NO waterfall lip.
        // The solver must NOT sprout a 20-block freestanding vertical curtain along the lateral seam;
        // instead, the upper seam column dries into a solid rock barrier and equilibrium holds.
        let (w, h) = (10usize, 6usize);
        let mut t = vec![NONE; w * h];
        let mut bed = vec![0i32; w * h];
        let lips = vec![false; w * h];
        for z in 1..5 {
            for x in 0..w {
                let i = z * w + x;
                if x < 4 {
                    t[i] = 110;
                    bed[i] = 108;
                } else {
                    t[i] = 90;
                    bed[i] = 85;
                }
            }
        }
        let s = solve_with_sea_and_lips(w, h, &t, &bed, &[], &lips);
        assert_exact_vanilla_fixed_point(w, h, &s.body_top, &bed, &[], &s);
        for z in 1..5 {
            // Seam column x=3 dried out into a barrier (no freestanding curtain at x=4).
            assert_eq!(s.top[z * w + 3], None);
            assert_eq!(s.top[z * w + 4], Some(90));
            assert_eq!(s.cells[z * w + 4], vec![Cell::source(90)]);
        }
    }

    #[test]
    fn waterfall_lip_allows_curtain_only_at_lip_and_stays_in_equilibrium() {
        // 20-block drop where ONLY z=2 is marked as a flow-path knickpoint waterfall lip.
        let (w, h) = (12usize, 5usize);
        let mut t = vec![NONE; w * h];
        let mut bed = vec![0i32; w * h];
        let mut lips = vec![false; w * h];
        for z in 1..4 {
            for x in 0..w {
                let i = z * w + x;
                if x < 3 {
                    t[i] = 110;
                    bed[i] = 108;
                } else {
                    t[i] = 90;
                    bed[i] = 85;
                }
            }
        }
        // Only the central thalweg lip (x=2, z=2) is a knickpoint waterfall lip.
        lips[2 * w + 2] = true;
        let s = solve_with_sea_and_lips(w, h, &t, &bed, &[], &lips);
        assert_exact_vanilla_fixed_point(w, h, &s.body_top, &bed, &[], &s);
        // Central lip column x=3, z=2 gets the 20-block falling curtain.
        assert_eq!(s.top[2 * w + 3], Some(110));
        assert_eq!(s.cells[2 * w + 3], vec![Cell::flowing(110, 7)]);
        // Flanking non-lip columns (z=1, z=3 at x=2) do NOT sprout lateral vertical walls.
        assert_eq!(s.top[w + 2], None);
        assert_eq!(s.top[3 * w + 2], None);
    }

    /// Marks the upper column of every step of two blocks or more a lip (as `compute_plan` does).
    fn step_lips(w: usize, h: usize, t: &[i32]) -> Vec<bool> {
        let mut lips = vec![false; w * h];
        for i in 0..w * h {
            if t[i] != NONE && neighbours(w, h, i).any(|n| t[n] != NONE && t[i] >= t[n] + 2) {
                lips[i] = true;
            }
        }
        lips
    }

    #[test]
    fn b1b_no_sill_step_spills_to_lower_water_plus_one_and_stays_wet() {
        // Spot A: a river line kept high (311) over a canyon (beds 284) that a lower line (287)
        // runs in. The cliff column x1 has rock up to 300: 18 blocks of water over a 10-block
        // face spill to 301, one block over the rock; x0 (rock 316) is the fall's sill.
        let (w, h) = (8usize, 3usize);
        let mut t = vec![NONE; w * h];
        let mut bed = vec![0i32; w * h];
        let row = [(318, 316), (318, 300), (311, 284), (311, 284), (311, 284), (287, 283), (287, 283), (287, 283)];
        for z in 0..h {
            for (x, &(tx, bx)) in row.iter().enumerate() {
                t[z * w + x] = tx;
                bed[z * w + x] = bx;
            }
        }
        spill_unsupported_steps(w, h, &mut t, &bed);
        for z in 0..h {
            let got: Vec<i32> = (0..w).map(|x| t[z * w + x]).collect();
            assert_eq!(got, vec![318, 301, 290, 289, 288, 287, 287, 287]);
        }
        for i in 0..w * h {
            assert!(t[i] > bed[i], "column {i} dried or below its bed");
            for n in neighbours(w, h, i) {
                if t[i] >= t[n] + 2 {
                    assert!(is_sill_fall(t[i], bed[i], t[n]), "unsupported fall {i} -> {n}");
                }
            }
        }
        let lips = step_lips(w, h, &t);
        let s = solve_with_sea_and_lips(w, h, &t, &bed, &[], &lips);
        assert_eq!(s.body_top, t, "the solve must not change B1b levels");
        assert_exact_vanilla_fixed_point(w, h, &s.body_top, &bed, &[], &s);
        // The only curtain is at the rock edge (x1 -> x2), nothing stands over the canyon.
        for z in 0..h {
            for x in 3..w {
                assert!(s.top[z * w + x].unwrap() <= 290);
            }
        }
    }

    #[test]
    fn b1b_sill_step_stays_a_lip() {
        // Spot 8: upper pool 255 on rock 253, lower pool 243.
        let (w, h) = (8usize, 3usize);
        let mut t = vec![NONE; w * h];
        let mut bed = vec![0i32; w * h];
        for z in 0..h {
            for x in 0..w {
                let i = z * w + x;
                (t[i], bed[i]) = if x < 3 { (255, 253) } else { (243, 238) };
            }
        }
        let before = t.clone();
        spill_unsupported_steps(w, h, &mut t, &bed);
        assert_eq!(t, before);
        assert!(is_sill_fall(255, 253, 243));
        assert!(!is_sill_fall(255, 242, 243));
        // Spot A as planned: 313 on rock 288 beside canyon water 286 is a wall of water.
        assert!(!is_sill_fall(313, 288, 286));
        // Spot 3: a 2-block step on a 1-deep stream whose rock only reaches the lower water.
        assert!(!is_sill_fall(168, 166, 166));
        assert!(is_sill_fall(169, 168, 167));
        assert!(!is_sill_fall(244, 238, 243));
    }

    #[test]
    fn b1b_never_dries_and_a_fixed_point_needs_no_second_pass() {
        // Noisy steep grid: spill only lowers, never dries, and is idempotent.
        let (w, h) = (9usize, 9usize);
        let mut t = vec![NONE; w * h];
        let mut bed = vec![0i32; w * h];
        for z in 0..h {
            for x in 0..w {
                let i = z * w + x;
                let k = ((x * 7 + z * 13 + x * z * 5) % 11) as i32;
                t[i] = 200 - 3 * x as i32 + k;
                bed[i] = t[i] - 1 - ((x + 2 * z) % 6) as i32;
            }
        }
        let orig = t.clone();
        spill_unsupported_steps(w, h, &mut t, &bed);
        for i in 0..w * h {
            assert!(t[i] != NONE && t[i] > bed[i] && t[i] <= orig[i]);
        }
        let once = t.clone();
        spill_unsupported_steps(w, h, &mut t, &bed);
        assert_eq!(t, once);
        let lips = step_lips(w, h, &t);
        let s = solve_with_sea_and_lips(w, h, &t, &bed, &[], &lips);
        assert_eq!(s.body_top.iter().filter(|&&v| v == NONE).count(), 0);
        assert_exact_vanilla_fixed_point(w, h, &s.body_top, &bed, &[], &s);
    }

    /// Spot 8 grid: upper pool 255 on rock 253 (x < 3), lower pool 243 on 238, rows z 1..=3.
    fn spot8_grid() -> (usize, usize, Vec<i32>, Vec<i32>) {
        let (w, h) = (10usize, 5usize);
        let mut t = vec![NONE; w * h];
        let mut bed = vec![0i32; w * h];
        for z in 1..4 {
            for x in 0..w {
                let i = z * w + x;
                (t[i], bed[i]) = if x < 3 { (255, 253) } else { (243, 238) };
            }
        }
        (w, h, t, bed)
    }

    #[test]
    fn f2_pour_over_brink_moves_the_curtain_one_column_out() {
        let (w, h, mut t, mut bed) = spot8_grid();
        let brinks = pour_over_brinks(w, h, &t, &bed, |_| 260);
        let vs: Vec<usize> = brinks.iter().map(|b| b.v).collect();
        assert_eq!(vs, vec![w + 3, 2 * w + 3, 3 * w + 3]);
        for b in &brinks {
            assert_eq!((b.u, b.w, b.t_up, b.t_v, b.bed_v), (b.v - 1, b.v + 1, 255, 243, 238));
            t[b.v] = b.level();
            bed[b.v] = b.bed();
        }
        let lips = step_lips(w, h, &t);
        let s = solve_with_sea_and_lips(w, h, &t, &bed, &[], &lips);
        assert_eq!(s.body_top, t);
        assert_exact_vanilla_fixed_point(w, h, &s.body_top, &bed, &[], &s);
        for z in 1..4 {
            let (u, v, x4) = (z * w + 2, z * w + 3, z * w + 4);
            // The upper column keeps its source.
            assert_eq!(s.cells[u], vec![Cell::source(255)]);
            // The brink: rock to 253, its water at 254, a flowing lip at 255 pouring over it.
            assert_eq!(s.top[v], Some(255));
            let cap = *s.cells[v].last().unwrap();
            assert_eq!((cap.y, cap.is_source(), cap.falling), (255, false, false));
            // The curtain stands one column out, falling from 253 with its cap at 254.
            assert_eq!(s.top[x4], Some(254));
            assert_eq!(s.cells[x4].last().map(|c| c.level()), Some(1));
            assert!(!spreading_water_at(&s, &bed, x4, 253));
            assert!(!spreading_water_at(&s, &bed, x4, 244));
        }
        // The plunge notch under every brink: 2 blocks of caprock (252, 253), down to the pool.
        for b in &brinks {
            let notch = plunge_notch(w, &s, &bed, b);
            assert_eq!(notch, Some((244, 251)));
            let (lo, hi) = notch.unwrap();
            for y in lo..=hi {
                for n in [b.v - 1, b.v + 1, b.v - w, b.v + w] {
                    assert!(!spreading_water_at(&s, &bed, n, y), "water beside the notch at {n},{y}");
                }
            }
        }
    }

    #[test]
    fn f2_brink_needs_natural_rock_one_fall_direction_and_a_curtain_left() {
        let (w, h, t, bed) = spot8_grid();
        // Natural top below the brink rock: carve-only, no brink.
        assert!(pour_over_brinks(w, h, &t, &bed, |_| 252).is_empty());
        // A 3-block fall would leave no curtain under the brink.
        let mut t3 = t.clone();
        for v in &mut t3 {
            if *v == 255 {
                *v = 245;
            }
        }
        let bed3: Vec<i32> = bed.iter().zip(&t3).map(|(&b, &tt)| if tt == 245 { 243 } else { b }).collect();
        assert!(pour_over_brinks(w, h, &t3, &bed3, |_| 260).is_empty());
        // A column under two different falls (a corner) is no brink.
        let mut tc = t;
        let mut bc = bed;
        tc[3] = 255;
        bc[3] = 253;
        let brinks = pour_over_brinks(w, h, &tc, &bc, |_| 260);
        assert!(!brinks.iter().any(|b| b.v == w + 3), "x3 z1 sees two higher neighbours");
        assert!(brinks.iter().any(|b| b.v == 2 * w + 3));
    }
}
