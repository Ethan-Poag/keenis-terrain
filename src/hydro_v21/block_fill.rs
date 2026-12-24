//! Block-grid standing-water fill (p5 item 2): the single owner of every water body's integer
//! level and footprint on the written block terrain.
//!
//! The model gives every wet column a continuous water level `w`. [`water_surface_block`] is the
//! one conversion of `w` to the Y of the topmost water block, for lakes and rivers alike. A
//! *body* is a 4-connected set of model-wet columns with the same integer level: a lake, pond,
//! tarn, plunge pool, braid pool, or one flat stretch of river between two steps.
//!
//! [`fill_body`] then decides the body's footprint and level on the integer block heightmap the
//! writer leaves (`ground`, the top solid block after carving, before structures), Priority-Flood
//! style:
//!
//! 1. Start at `Y = y0`, the body's own integer level.
//! 2. Flood from the body's columns whose ground is below `Y` across every column whose ground is
//!    below `Y`. The fill stops only at columns whose ground is `>= Y` and at columns that hold
//!    other water (a higher body, the sea, or a lower body where that body's base fill keeps the
//!    column wet, see [`BlockGrid::holds_water`]): those hold their own water, and the vanilla
//!    solve turns any level difference there into flowing water.
//! 3. If the fill escapes (it spreads more than [`FillLimits::land_reach`] steps from the body's
//!    own columns, or past [`FillLimits::max_land`] extra columns), the block terrain does not hold
//!    `Y`: lower `Y` by one block and refill, down to the spill however deep it is. This is
//!    carve-only; terrain is never raised to close a rim.
//!
//!    A body's own *channel* columns ([`BlockGrid::is_channel`]: river, braid and step-pool water,
//!    not a lake or plunge-pool basin) always hold the body's water: the writer carves their bed
//!    to `Y - 1` whatever `Y` the fill settles at, the same rule that already puts a wet column's
//!    bed at least one block below the model's level. A river stretch the fill lowers therefore
//!    stays a continuous channel (it incises) instead of drying out between the stretches above
//!    and below it, and a lower stretch's channel always holds water, so a fill never escapes
//!    down a river through a stretch that dried. Basin columns keep the shoreline rule: a basin
//!    column above `Y` is dry shore (a lowered lake shrinks; a body whose every own column is
//!    basin above `Y` is dry). A basin column whose top block is exactly at `Y` holds the water:
//!    the writer carves that one block (bed `Y - 1`), as it already does for a bank beside a
//!    flowing ramp (see `flood_at`), so a lake lowered by one block keeps the model's footprint and
//!    the rivers that run into and out of it, and a lake lowered further keeps the ring at its
//!    new shoreline instead of a strip of land flush with the water.
//! 4. The result is exactly the set of columns that get water, all with surface `Y`. Every
//!    column next to it holds ground `>= Y` or water, so no surface water block has air beside it
//!    at its own Y.
//!
//! Where a neighbouring body's water stands above `Y`, vanilla puts a flowing ramp over the
//! body's edge and the fill takes in the banks that ramp would spill onto (see `flood_at`). "Stands
//! above" is the neighbour's *settled* level, the level its own fill ends at, never its model
//! level (C1-c, p5-fix7, spot 6: a wadi stretch whose model level is one block up but whose fill
//! settled level with the stretch below puts no ramp on it, so the stretch below does not flood a
//! flat desert floor into a square pond). The settled levels of all the bodies a fill touches come
//! from one Priority-Flood over those bodies by level, run with the same fill (see
//! [`fill_body`]), so a body's assumed neighbour level and that neighbour's real level are the
//! same thing.
//!
//! The fill only reads the grid, whose answers are pure functions of world position, and it
//! always covers the whole body (and the neighbouring bodies whose settled level it needs), so it
//! is identical whichever chunk asks for it (deterministic and seamless across chunk and region
//! edges). Callers cache it by [`BodyFill::key`].

use std::collections::{HashMap, HashSet, VecDeque};
use std::rc::Rc;

/// Y of the sea surface's top water block.
pub const SEA_TOP: i32 = 62;

/// The one conversion from a model water level (m) to the Y of the topmost water block: the
/// highest block whose top face (`y + 1`) is at or below the level. Lakes and rivers both use it.
#[inline]
#[must_use]
pub fn water_surface_block(w: f32) -> i32 {
    (f64::from(w).ceil() as i32 - 1).max(SEA_TOP)
}

/// Bounds of one fill.
#[derive(Clone, Copy, Debug)]
pub struct FillLimits {
    /// Largest body (own columns) that is filled; larger bodies return `None`.
    pub max_body: usize,
    /// Largest number of steps (4-connected) a filled column may be from the body's own columns.
    pub land_reach: u32,
    /// Largest number of extra (non-body) columns a fill may add.
    pub max_land: usize,
    /// Tripwire only: a fill lowered by more than this many blocks is flagged `escaped` (it still
    /// settles at its spill).
    pub max_lower: i32,
}

impl Default for FillLimits {
    fn default() -> Self {
        Self {
            max_body: 1 << 18,
            land_reach: 16,
            max_land: 1 << 14,
            max_lower: 8,
        }
    }
}

/// What the fill needs to know about a column.
pub trait BlockGrid {
    /// The column's integer water level from the model ([`water_surface_block`]), the sea's
    /// `SEA_TOP` on sea columns, or `None` on dry land.
    fn level(&mut self, x: i32, z: i32) -> Option<i32>;
    /// The top solid block the writer leaves on the column if it holds no water of a body.
    fn ground(&mut self, x: i32, z: i32) -> i32;
    /// Whether a model-wet column is a channel (river, braid or step-pool water) rather than a
    /// lake or plunge-pool basin. A body's own channel columns hold whatever level the fill
    /// settles at (see the module docs).
    fn is_channel(&mut self, x: i32, z: i32) -> bool;
    /// Whether a column of another body with the lower level `level` keeps its water. Callers
    /// answer from that body's *base* fill (the fill computed with every lower body as a wall), so
    /// a fill depends on its lower neighbours one level deep only and stays local.
    fn holds_water(&mut self, x: i32, z: i32, level: i32) -> bool;
    /// The floor of the model's valley on a column the model keeps dry but carves (the integer
    /// model ground), or `i32::MAX` on every other column (the default). Land whose valley floor
    /// is below the bed a fill would give it belongs to a lower valley: see `flood_at`.
    fn valley_floor(&mut self, _x: i32, _z: i32) -> i32 {
        i32::MAX
    }
    /// The level the body on column (x, z) settles at in the consistent settled-level
    /// Priority-Flood over the bodies (C1-c), or `None` on a column with no body / unknown.
    /// Default: unknown, so other grids keep their current behaviour.
    ///
    /// This is a cache only: the fill computes the same value itself when the grid answers
    /// `None` (see [`fill_body`], "settled levels"). A grid that answers must return exactly
    /// [`BodyFill::y`] of [`fill_body`] run on this same grid for the body owning the column (for
    /// a grid whose other bodies are walls, the fill on that walls grid), and must answer only
    /// from fills it already has: never start a fill from inside this method.
    fn settled_level(&mut self, _x: i32, _z: i32) -> Option<i32> {
        None
    }
}

/// One body's water on the block grid.
#[derive(Clone, Debug)]
pub struct BodyFill {
    /// Smallest `(x, z)` of the body's own columns (lexicographic): the body's id.
    pub key: (i32, i32),
    /// The body's own integer level (from the model).
    pub y0: i32,
    /// The level the fill settled at (`<= y0`). Meaningless when [`Self::is_dry`].
    pub y: i32,
    /// Own (model) columns of the body.
    pub own_count: usize,
    /// Columns that get water (own and extra).
    pub wet_count: usize,
    /// Blocks the level was lowered by because the fill escaped at higher levels.
    pub lowered: i32,
    /// Tripwire: the block terrain held the body more than [`FillLimits::max_lower`] blocks below
    /// its model level (e.g. a carved river valley breaches its rim). The fill is still exact.
    pub escaped: bool,
    /// The body has more than [`FillLimits::max_body`] columns and was not filled; `own` holds the
    /// part found from the start column, `wet` is empty. The caller keeps the model's footprint.
    pub oversize: bool,
    x0: i32,
    z0: i32,
    w: i32,
    h: i32,
    /// Bitsets over the bounding box (`(z - z0) * w + (x - x0)`).
    own: Vec<u64>,
    wet: Vec<u64>,
}

#[inline]
fn bit(set: &[u64], i: usize) -> bool {
    set[i >> 6] >> (i & 63) & 1 != 0
}

impl BodyFill {
    #[inline]
    fn index(&self, x: i32, z: i32) -> Option<usize> {
        let (dx, dz) = (x - self.x0, z - self.z0);
        (dx >= 0 && dz >= 0 && dx < self.w && dz < self.h).then(|| (dz * self.w + dx) as usize)
    }

    /// Whether `(x, z)` is one of the body's own (model) columns.
    #[must_use]
    pub fn is_own(&self, x: i32, z: i32) -> bool {
        self.index(x, z).is_some_and(|i| bit(&self.own, i))
    }

    /// Whether `(x, z)` gets this body's water (at [`Self::y`]).
    #[must_use]
    pub fn is_wet(&self, x: i32, z: i32) -> bool {
        self.index(x, z).is_some_and(|i| bit(&self.wet, i))
    }

    /// The body holds no water on the block grid.
    #[must_use]
    pub const fn is_dry(&self) -> bool {
        self.wet_count == 0
    }

    /// World bounding box `(x0, z0, x1, z1)` (inclusive) of the own and wet columns.
    #[must_use]
    pub const fn bounds(&self) -> (i32, i32, i32, i32) {
        (self.x0, self.z0, self.x0 + self.w - 1, self.z0 + self.h - 1)
    }
}

const NB4: [(i32, i32); 4] = [(1, 0), (-1, 0), (0, 1), (0, -1)];

/// Finds the body that owns `(x, z)` and fills it on the block grid (see the module docs).
/// Returns `None` if `(x, z)` holds no model water above the sea.
///
/// **Settled levels (C1-c).** The flowing ramp in `flood_at` exists only where a neighbouring
/// body's water really stands above this body's: the neighbour's *settled* level (the level its
/// own fill ends at), not its model level, which a lowered neighbour no longer holds. Every body's
/// settled level comes from the same fill as its real water, so the level one fill assumes for a
/// neighbour is by construction the level that neighbour's fill ends at; there is no separate base
/// or "one level deep" estimate that could disagree with it.
///
/// The fill tries a body's levels top-down (`y0`, `y0 - 1`, ...) and stops at the first that holds,
/// so "the neighbour settles above `y`" is "some level of the neighbour above `y` holds". The
/// attempt of this body at `y` asks that only for neighbours whose ramp would actually join a bank
/// (a land column of ground exactly `y` within reach of the ramp), and answers it by running the
/// neighbour's attempts above `y` (or from [`BlockGrid::settled_level`] when the grid already knows
/// it). Those attempts ask in turn only about levels above their own, so every nested question is
/// about a strictly higher level than the one asking it: the recursion is a Priority-Flood over
/// the bodies by level, it always ends, and a body's level reads only levels settled above the one
/// it is trying. Each body's attempts are memoised for the call, so a body is tried at most once
/// per level.
pub fn fill_body(x: i32, z: i32, grid: &mut impl BlockGrid, lim: &FillLimits) -> Option<BodyFill> {
    let body = discover(x, z, grid, lim)?;
    if body.oversize {
        // Too large to fill here: the caller keeps the model's footprint for these columns.
        return Some(pack(body.key, body.y0, body.y0, &body.own, &[], 0, false, true));
    }
    let mut ctx = Settle::default();
    let idx = ctx.insert(body);
    let body = Rc::clone(&ctx.bodies[idx].body);
    // 2./3. Flood at Y, lowering while it escapes, down to the spill. This always ends: the land
    // around the body is finite, so once Y is at or below the ground of every column within
    // `land_reach` of it, nothing floods and the fill is contained (a body of basin columns only
    // is dry once Y is below all of them).
    let wet = loop {
        if let Some(w) = ctx.step(idx, grid, lim) {
            break w;
        }
    };
    let y = ctx.bodies[idx].settled.expect("the step that returned water settled the body");
    let escaped = body.y0 - y > lim.max_lower;
    Some(pack(body.key, body.y0, y, &body.own, &wet, body.y0 - y, escaped, false))
}

/// A body: the 4-connected model-wet columns sharing one integer level.
struct Body {
    key: (i32, i32),
    y0: i32,
    /// Sorted own columns.
    own: Vec<(i32, i32)>,
    own_set: HashSet<(i32, i32)>,
    /// Per own column: the Y at and above which it holds water (its ground; `i32::MIN` on a
    /// channel column, which holds water at every Y).
    own_ground: Vec<i32>,
    oversize: bool,
}

/// 1. The body owning `(x, z)`: 4-connected columns with its level. `None` on dry land and the sea.
fn discover(x: i32, z: i32, grid: &mut impl BlockGrid, lim: &FillLimits) -> Option<Body> {
    let y0 = grid.level(x, z)?;
    if y0 <= SEA_TOP {
        return None;
    }
    let mut own: Vec<(i32, i32)> = vec![(x, z)];
    let mut own_set: HashSet<(i32, i32)> = HashSet::new();
    own_set.insert((x, z));
    let mut head = 0;
    let mut oversize = false;
    'discover: while head < own.len() {
        let (cx, cz) = own[head];
        head += 1;
        for (dx, dz) in NB4 {
            let p = (cx + dx, cz + dz);
            if !own_set.contains(&p) && grid.level(p.0, p.1) == Some(y0) {
                if own.len() >= lim.max_body {
                    oversize = true;
                    break 'discover;
                }
                own_set.insert(p);
                own.push(p);
            }
        }
    }
    own.sort_unstable();
    // An own column holds water at Y when its ground is <= Y (the writer carves it to Y - 1); a
    // channel column holds it at every Y: ground -inf here.
    let own_ground: Vec<i32> = if oversize {
        Vec::new()
    } else {
        own.iter()
            .map(|&(ox, oz)| if grid.is_channel(ox, oz) { i32::MIN } else { grid.ground(ox, oz) })
            .collect()
    };
    Some(Body { key: own[0], y0, own, own_set, own_ground, oversize })
}

/// One body's progress in the settled-level Priority-Flood of one [`fill_body`] call.
struct BodyState {
    body: Rc<Body>,
    /// Every level above `next` was tried and escaped; `next` is the next level to try.
    next: i32,
    /// The level the body settled at, once a step held.
    settled: Option<i32>,
    /// A step of this body is running (its attempt at `next`).
    busy: bool,
}

/// The bodies one [`fill_body`] call has looked at, and their settled levels so far.
#[derive(Default)]
struct Settle {
    bodies: Vec<BodyState>,
    /// Own column -> index into `bodies`.
    col: HashMap<(i32, i32), usize>,
}

impl Settle {
    fn insert(&mut self, body: Body) -> usize {
        let idx = self.bodies.len();
        for &p in &body.own {
            self.col.insert(p, idx);
        }
        let (next, settled) = (body.y0, body.oversize.then_some(body.y0));
        self.bodies.push(BodyState { body: Rc::new(body), next, settled, busy: false });
        idx
    }

    /// Tries body `idx` at its next level: its water if the level holds (the body is settled
    /// there), else `None` (the level escaped; the next step tries one block lower).
    fn step(&mut self, idx: usize, grid: &mut impl BlockGrid, lim: &FillLimits) -> Option<Vec<(i32, i32)>> {
        let body = Rc::clone(&self.bodies[idx].body);
        let y = self.bodies[idx].next;
        self.bodies[idx].busy = true;
        let r = attempt(&body, y, grid, lim, self);
        let st = &mut self.bodies[idx];
        st.busy = false;
        if r.is_some() {
            st.settled = Some(y);
        } else {
            st.next = y - 1;
        }
        r
    }

    /// Whether body `idx` settles above `y`: some level of it above `y` holds.
    fn holds_above(&mut self, idx: usize, y: i32, grid: &mut impl BlockGrid, lim: &FillLimits) -> bool {
        loop {
            let st = &self.bodies[idx];
            if let Some(s) = st.settled {
                return s > y;
            }
            if st.next <= y {
                return false; // every level above y escaped
            }
            if st.busy {
                // Cannot happen: a question asked from inside the attempt at `next` is about a
                // level >= `next` (see `fill_body`), answered above.
                debug_assert!(false, "settled-level query below a running attempt");
                return false;
            }
            self.step(idx, grid, lim);
        }
    }

    /// Whether the water on column `n` (level `l > y`, a different body) settles above `y`.
    fn settled_above(
        &mut self,
        n: (i32, i32),
        l: i32,
        y: i32,
        grid: &mut impl BlockGrid,
        lim: &FillLimits,
    ) -> bool {
        if l <= SEA_TOP {
            return SEA_TOP > y; // the sea stands at its level
        }
        if let Some(s) = grid.settled_level(n.0, n.1) {
            return s > y;
        }
        let idx = match self.col.get(&n) {
            Some(&i) => i,
            None => match discover(n.0, n.1, grid, lim) {
                Some(b) => self.insert(b),
                None => return true, // unreachable (l > SEA_TOP): keep the model's level
            },
        };
        self.holds_above(idx, y, grid, lim)
    }
}

/// The body's water at level `y`, or `None` if `y` escapes.
///
/// At each Y, a wet part that holds channel water but is cut off from the body's water (the body
/// settled below its model level, so the basin columns between them are dry ground) is joined to
/// it by a channel of its own width through the body's footprint (see [`join_cut_off_channels`]);
/// those columns then hold the water too and the flood repeats.
fn attempt(
    body: &Body,
    y: i32,
    grid: &mut impl BlockGrid,
    lim: &FillLimits,
    ctx: &mut Settle,
) -> Option<Vec<(i32, i32)>> {
    let is_chan: Vec<bool> = body.own_ground.iter().map(|&g| g == i32::MIN).collect();
    let mut holds = body.own_ground.clone();
    loop {
        let w = flood_at(y, body, &holds, grid, lim, ctx)?;
        let path = join_cut_off_channels(y, body.y0, &w, &body.own, &body.own_set, &is_chan, grid);
        if path.is_empty() {
            return Some(w);
        }
        for k in path {
            holds[k] = i32::MIN;
        }
    }
}

/// One body, one water surface. A body the fill settles below its model level can split: its
/// channel columns hold the water at any `y` (they incise), but basin columns whose ground is
/// above `y` are dry, so a river that runs into its lake, or the inlet of a lake that drained, ends
/// in a wet part cut off from the rest by a strip of the body's own dry basin: a dam.
///
/// The model routes that water across those columns (they are the body's own water), so it is
/// joined back the way carve-only hydrological conditioning breaches a depression, as a channel
/// of the cut-off water's own width: a square brush as wide as the widest the cut-off part holds
/// (its Chebyshev inscribed radius) and the body's footprint (own columns and wet parts) admits
/// along the way, swept from inside the cut-off part along the least-carve route (the cost of a
/// column being the blocks the writer must carve to put its bed at `y - 1`) until it touches the
/// joined water. A river opens into its lake at the river's width instead of through a one-block
/// slot; a one-block stream stays one block wide. A wet part is *joined* when it borders other
/// water at or below `y` (the sea, a lower body that keeps the column wet) or is the body's main
/// part: a joined part if there is one, otherwise the largest. Parts with no channel water (basin
/// pockets) stay ponds.
///
/// Returns the own-column indices (into `own`) to add as water-holding, empty when every part
/// holding channel water is joined.
fn join_cut_off_channels(
    y: i32,
    y0: i32,
    wet: &[(i32, i32)],
    own: &[(i32, i32)],
    own_set: &HashSet<(i32, i32)>,
    is_chan: &[bool],
    grid: &mut impl BlockGrid,
) -> Vec<usize> {
    use std::cmp::Reverse;
    use std::collections::BinaryHeap;
    if wet.is_empty() {
        return Vec::new();
    }
    let own_idx: HashMap<(i32, i32), usize> = own.iter().enumerate().map(|(k, &p)| (p, k)).collect();
    // Wet parts (4-connected), labelled in sorted order so labels do not depend on the caller.
    let mut sorted: Vec<(i32, i32)> = wet.to_vec();
    sorted.sort_unstable();
    let mut part: HashMap<(i32, i32), usize> = HashMap::new();
    let mut parts: Vec<Vec<(i32, i32)>> = Vec::new();
    for &s in &sorted {
        if part.contains_key(&s) {
            continue;
        }
        let id = parts.len();
        let mut cells = vec![s];
        part.insert(s, id);
        let mut h = 0;
        while h < cells.len() {
            let c = cells[h];
            h += 1;
            for (dx, dz) in NB4 {
                let n = (c.0 + dx, c.1 + dz);
                if !part.contains_key(&n) && sorted.binary_search(&n).is_ok() {
                    part.insert(n, id);
                    cells.push(n);
                }
            }
        }
        parts.push(cells);
    }
    let chan_part: Vec<bool> = parts
        .iter()
        .map(|cells| cells.iter().any(|p| own_idx.get(p).is_some_and(|&k| is_chan[k])))
        .collect();
    // Other water at or below `y` beside column `p` (not this body's own column).
    let drain_beside = |grid: &mut _, p: (i32, i32)| -> bool {
        NB4.iter().any(|&(dx, dz)| {
            let n = (p.0 + dx, p.1 + dz);
            if own_set.contains(&n) || part.contains_key(&n) {
                return false;
            }
            match BlockGrid::level(grid, n.0, n.1) {
                Some(l) => l <= y && l < y0 && (l <= SEA_TOP || BlockGrid::holds_water(grid, n.0, n.1, l)),
                None => false,
            }
        })
    };
    let mut joined: Vec<bool> = parts
        .iter()
        .map(|cells| cells.iter().any(|&p| drain_beside(grid, p)))
        .collect();
    if chan_part.iter().zip(&joined).all(|(&c, &j)| !c || j) {
        return Vec::new();
    }
    // Blocks the writer carves to put a dry own column's bed at `y - 1` (0 on water).
    let carve = |grid: &mut _, p: (i32, i32)| -> u64 {
        if part.contains_key(&p) {
            0
        } else {
            (BlockGrid::ground(grid, p.0, p.1) - (y - 1)).max(0) as u64
        }
    };
    if !joined.iter().any(|&j| j) {
        let main = (0..parts.len()).max_by_key(|&i| (parts[i].len(), Reverse(parts[i][0]))).unwrap();
        joined[main] = true;
    }
    // Chebyshev distance from each cell of `inside` to the nearest cell not in it (1 at its edge).
    let depth = |inside: &dyn Fn(&(i32, i32)) -> bool, seeds: &[(i32, i32)]| {
        let mut d: HashMap<(i32, i32), u32> = HashMap::new();
        let mut q: VecDeque<(i32, i32)> = VecDeque::new();
        for &c in seeds {
            let edge = (-1..=1).any(|dx| (-1..=1).any(|dz| !inside(&(c.0 + dx, c.1 + dz))));
            if edge && !d.contains_key(&c) {
                d.insert(c, 1);
                q.push_back(c);
            }
        }
        while let Some(c) = q.pop_front() {
            let dc = d[&c];
            for dx in -1..=1 {
                for dz in -1..=1 {
                    let n = (c.0 + dx, c.1 + dz);
                    if inside(&n) && !d.contains_key(&n) {
                        d.insert(n, dc + 1);
                        q.push_back(n);
                    }
                }
            }
        }
        d
    };
    // The body's footprint: its own columns and every wet part.
    let body = |p: &(i32, i32)| own_set.contains(p) || part.contains_key(p);
    let all: Vec<(i32, i32)> = {
        let mut v: Vec<(i32, i32)> = own.iter().copied().chain(sorted.iter().copied()).collect();
        v.sort_unstable();
        v.dedup();
        v
    };
    let room = depth(&body, &all);
    let mut add: Vec<usize> = Vec::new();
    // Every channel part not yet joined is opened to the joined water by the widest channel the
    // body's own footprint admits, up to the cut-off water's own width: a square brush of radius
    // `r` that starts inside the cut-off part, stays inside the body, and is swept along the
    // least-carve route until it touches the joined water.
    for i in 0..parts.len() {
        if !chan_part[i] || joined[i] {
            continue;
        }
        let in_i = |p: &(i32, i32)| part.get(p) == Some(&i);
        let own_depth = depth(&in_i, &parts[i]);
        let r_max = own_depth.values().copied().max().unwrap_or(1) - 1;
        // Chebyshev distance to the joined water, out to `r_max`.
        let mut to_j: HashMap<(i32, i32), u32> = HashMap::new();
        let mut q: VecDeque<(i32, i32)> = VecDeque::new();
        for &c in &sorted {
            if part.get(&c).is_some_and(|&id| joined[id]) {
                to_j.insert(c, 0);
                q.push_back(c);
            }
        }
        while let Some(c) = q.pop_front() {
            let dc = to_j[&c];
            if dc >= r_max {
                continue;
            }
            for dx in -1..=1 {
                for dz in -1..=1 {
                    let n = (c.0 + dx, c.1 + dz);
                    if !to_j.contains_key(&n) {
                        to_j.insert(n, dc + 1);
                        q.push_back(n);
                    }
                }
            }
        }
        // Least-carve sweep of the brush of radius `r` (centre line cost); the centres on it.
        let sweep = |grid: &mut _, r: u32| -> Option<Vec<(i32, i32)>> {
            let fits = |c: &(i32, i32)| room.get(c).is_some_and(|&d| d > r);
            let mut dist: HashMap<(i32, i32), (u64, (i32, i32))> = HashMap::new();
            let mut heap: BinaryHeap<Reverse<(u64, (i32, i32))>> = BinaryHeap::new();
            for &c in &parts[i] {
                if own_depth.get(&c).is_some_and(|&d| d > r) {
                    dist.insert(c, (0, c));
                    heap.push(Reverse((0, c)));
                }
            }
            while let Some(Reverse((d, c))) = heap.pop() {
                if dist.get(&c).is_some_and(|&(bd, _)| bd < d) {
                    continue;
                }
                if to_j.get(&c).is_some_and(|&t| t <= r) {
                    let mut line = vec![c];
                    let mut p = c;
                    while dist[&p].1 != p {
                        p = dist[&p].1;
                        line.push(p);
                    }
                    return Some(line);
                }
                for (dx, dz) in NB4 {
                    let n = (c.0 + dx, c.1 + dz);
                    if !fits(&n) {
                        continue;
                    }
                    let nd = d + if part.contains_key(&n) { 0 } else { carve(grid, n) * 1024 + 1 };
                    if dist.get(&n).is_none_or(|&(bd, _)| nd < bd) {
                        dist.insert(n, (nd, c));
                        heap.push(Reverse((nd, n)));
                    }
                }
            }
            None
        };
        // The widest brush that gets through (binary search; radius 0 is the plain least-carve
        // path through the body's own columns).
        let Some(mut best) = sweep(grid, 0).map(|l| (0u32, l)) else { continue };
        let (mut lo, mut hi) = (1u32, r_max);
        while lo <= hi {
            let mid = lo + (hi - lo) / 2;
            if let Some(l) = sweep(grid, mid) {
                best = (mid, l);
                lo = mid + 1;
            } else {
                hi = mid - 1;
            }
        }
        let (r, line) = best;
        let r = r as i32;
        for c in line {
            for dx in -r..=r {
                for dz in -r..=r {
                    let p = (c.0 + dx, c.1 + dz);
                    if !part.contains_key(&p)
                        && let Some(&k) = own_idx.get(&p)
                    {
                        add.push(k);
                    }
                }
            }
        }
        joined[i] = true;
    }
    add.sort_unstable();
    add.dedup();
    add
}

/// Last column of a flowing ramp, counted from the film column next to the higher water (fluid
/// amount 7 there, one less per column, amount 1 six columns out).
const RAMP_SPREAD: u32 = 6;

/// A film candidate: a wet column, the other water's column beside it, and that water's level.
type Film = ((i32, i32), (i32, i32), i32);

/// Other water holds its own level (the vanilla solve turns the difference into flowing water):
/// higher bodies, the sea, and lower bodies where their base fill keeps the column wet. A lower
/// body's column its fill left dry is land.
fn other_water(grid: &mut impl BlockGrid, p: (i32, i32), y0: i32, own_set: &HashSet<(i32, i32)>) -> bool {
    match grid.level(p.0, p.1) {
        Some(l) if !own_set.contains(&p) => l > y0 || l <= SEA_TOP || grid.holds_water(p.0, p.1, l),
        _ => false,
    }
}

/// The land columns a flowing ramp at `y + 1` spreads onto: those of ground exactly `y` beside a
/// ramp cell or beside a converted cell (sorted). The ramp starts at amount 7 on the film columns
/// `sources` and on every wet column beside a `converted` column (a source at `y + 1`, see
/// [`converted_cells`]), and loses one per column.
fn ramp_joins(
    y: i32,
    y0: i32,
    sources: &[(i32, i32)],
    converted: &HashSet<(i32, i32)>,
    wet_set: &HashSet<(i32, i32)>,
    own_set: &HashSet<(i32, i32)>,
    grid: &mut impl BlockGrid,
) -> Vec<(i32, i32)> {
    let mut dist: HashMap<(i32, i32), u32> = HashMap::new();
    let mut rq: VecDeque<(i32, i32)> = VecDeque::new();
    let mut joined: Vec<(i32, i32)> = Vec::new();
    let mut conv: Vec<(i32, i32)> = converted.iter().copied().collect();
    conv.sort_unstable();
    for &c in &conv {
        dist.insert(c, u32::MAX); // a source: never a ramp cell
    }
    let mut starts: Vec<(i32, i32)> = sources.to_vec();
    for &c in &conv {
        for (dx, dz) in NB4 {
            let n = (c.0 + dx, c.1 + dz);
            if converted.contains(&n) {
                continue;
            }
            if wet_set.contains(&n) {
                starts.push(n);
            } else if grid.ground(n.0, n.1) == y && !other_water(grid, n, y0, own_set) && !joined.contains(&n) {
                joined.push(n);
            }
        }
    }
    for c in starts {
        if let std::collections::hash_map::Entry::Vacant(e) = dist.entry(c) {
            e.insert(0);
            rq.push_back(c);
        }
    }
    while let Some(c) = rq.pop_front() {
        let d = dist[&c];
        if d > RAMP_SPREAD {
            continue;
        }
        for (dx, dz) in NB4 {
            let n = (c.0 + dx, c.1 + dz);
            if dist.contains_key(&n) {
                continue;
            }
            if wet_set.contains(&n) {
                dist.insert(n, d + 1);
                rq.push_back(n);
            } else if grid.ground(n.0, n.1) == y && !other_water(grid, n, y0, own_set) && !joined.contains(&n) {
                joined.push(n);
            }
        }
    }
    joined.sort_unstable();
    joined
}

/// Vanilla's infinite-source rule at the foot of a one-block step: a wet column one block deep
/// (bed `y - 1`, so its water at `y` is a source) whose flowing cell at `y + 1` has two source
/// neighbours at `y + 1` becomes a source there itself. `upper` are the other water's columns
/// that stand exactly at `y + 1`; the rule repeats with the converted columns as sources (the
/// solve's bottom-up closure). The ramp then starts one column further out, beside them.
fn converted_cells(
    y: i32,
    upper: &HashSet<(i32, i32)>,
    wet_set: &HashSet<(i32, i32)>,
    grid: &mut impl BlockGrid,
) -> HashSet<(i32, i32)> {
    let mut conv: HashSet<(i32, i32)> = HashSet::new();
    if upper.is_empty() {
        return conv;
    }
    let mut seeds: Vec<(i32, i32)> = Vec::new();
    for &u in upper {
        for (dx, dz) in NB4 {
            seeds.push((u.0 + dx, u.1 + dz));
        }
    }
    seeds.sort_unstable();
    seeds.dedup();
    let mut q: VecDeque<(i32, i32)> = seeds.into_iter().collect();
    while let Some(c) = q.pop_front() {
        if conv.contains(&c) || !wet_set.contains(&c) || grid.ground(c.0, c.1) < y - 1 {
            continue;
        }
        let srcs = NB4
            .iter()
            .filter(|&&(dx, dz)| {
                let n = (c.0 + dx, c.1 + dz);
                upper.contains(&n) || conv.contains(&n)
            })
            .count();
        if srcs >= 2 {
            conv.insert(c);
            for (dx, dz) in NB4 {
                q.push_back((c.0 + dx, c.1 + dz));
            }
        }
    }
    conv
}

/// One fill attempt at level `y`: the columns that get water, or `None` if the fill escapes.
///
/// First the still-water flood: every column with ground below `y` connected to the body's own
/// columns that hold water at `y` (ground at or below `y`, or a channel column). Then the flowing
/// water: where another body's water stands above `y` beside this one, vanilla puts a flowing ramp
/// at `y + 1` over this body's columns, up to [`RAMP_SPREAD`] columns out. A ramp cell beside a
/// neighbour whose ground is exactly `y` (one block below the ramp) would have air beside it at its
/// own Y (and amount >= 2 spreads onto it), so that neighbour joins the body too (the writer carves
/// its top block: bed `y - 1`), and the still-water flood continues from it. Repeat until nothing
/// joins.
///
/// "Stands above `y`" is the neighbour's *settled* level (C1-c, see [`fill_body`]), not its model
/// level: a higher body whose own fill settled at `y` (it escaped above) is level with this water,
/// and puts no ramp on it. It is only asked where the ramp would join a bank: a film beside water
/// whose ramp reaches no bank of ground `y` changes nothing whatever that water's level is.
///
/// Where this body is one block deep in a concave corner of water standing exactly at `y + 1`,
/// vanilla's infinite-source rule makes the corner a source at `y + 1` (the solve's bottom-up
/// closure), and the ramp starts one column further out ([`converted_cells`]); the fill follows
/// it, so the banks the real ramp reaches are the banks that join.
///
/// Land the model carves into a lower valley (its [`BlockGrid::valley_floor`] is below the bed
/// `y - 1` the fill would give it) is not a shore of this body: the model routes the water down
/// that valley, and flooding it would cancel the carve and perch the body on the valley's rim. The
/// fill does not hold `y` there (it escapes, so `y` is lowered).
fn flood_at(
    y: i32,
    body: &Body,
    own_ground: &[i32],
    grid: &mut impl BlockGrid,
    lim: &FillLimits,
    ctx: &mut Settle,
) -> Option<Vec<(i32, i32)>> {
    let (y0, own, own_set) = (body.y0, &body.own, &body.own_set);
    let mut wet: Vec<(i32, i32)> = Vec::new();
    let mut wet_set: HashSet<(i32, i32)> = HashSet::new();
    let mut seen: HashSet<(i32, i32)> = HashSet::new();
    let mut queue: VecDeque<((i32, i32), u32)> = VecDeque::new();
    for (k, &p) in own.iter().enumerate() {
        seen.insert(p);
        if own_ground[k] <= y {
            wet.push(p);
            wet_set.insert(p);
            queue.push_back((p, 0));
        }
    }
    if wet.is_empty() {
        return Some(wet);
    }
    let mut land = 0usize;
    let mut depth: HashMap<(i32, i32), u32> = HashMap::new();
    for _round in 0..8 {
        // Still water at y.
        while let Some(((cx, cz), d)) = queue.pop_front() {
            for (dx, dz) in NB4 {
                let p = (cx + dx, cz + dz);
                if seen.contains(&p) {
                    continue;
                }
                seen.insert(p);
                if grid.ground(p.0, p.1) >= y || other_water(grid, p, y0, own_set) {
                    continue; // rim, or other water
                }
                if grid.valley_floor(p.0, p.1) < y - 1 {
                    return None; // a lower valley's land
                }
                land += 1;
                if d + 1 > lim.land_reach || land > lim.max_land {
                    return None;
                }
                wet.push(p);
                wet_set.insert(p);
                depth.insert(p, d + 1);
                queue.push_back((p, d + 1));
            }
        }
        // Flowing water at y + 1 next to other water above y, and what it spreads onto. Film
        // candidates: wet columns beside other water whose model level is above y.
        // (film column, the other water's column beside it, that water's model level)
        let mut film: Vec<Film> = Vec::new();
        for &c in &wet {
            for (dx, dz) in NB4 {
                let n = (c.0 + dx, c.1 + dz);
                if wet_set.contains(&n) || own_set.contains(&n) {
                    continue;
                }
                if let Some(l) = grid.level(n.0, n.1)
                    && l > y
                    && other_water(grid, n, y0, own_set)
                {
                    film.push((c, n, l));
                }
            }
        }
        // First as if every such water stood exactly one block up (the most ramp it can make):
        // if even that ramp joins no bank, their real levels do not matter.
        let all: Vec<(i32, i32)> = film.iter().map(|f| f.0).collect();
        let upper_all: HashSet<(i32, i32)> = film.iter().map(|f| f.1).collect();
        let conv = converted_cells(y, &upper_all, &wet_set, grid);
        let mut joined = ramp_joins(y, y0, &all, &conv, &wet_set, own_set, grid);
        if !joined.is_empty() {
            // The ramp would join a bank: keep only the films beside water that settles above y,
            // and convert only beside water that settles exactly at y + 1.
            let mut real: Vec<(i32, i32)> = Vec::new();
            let mut upper: HashSet<(i32, i32)> = HashSet::new();
            let mut asked: HashMap<(i32, i32), (bool, bool)> = HashMap::new();
            for &(c, n, l) in &film {
                let (above, at1) = match asked.get(&n) {
                    Some(&a) => a,
                    None => {
                        let above = ctx.settled_above(n, l, y, grid, lim);
                        let a = (above, above && !ctx.settled_above(n, l, y + 1, grid, lim));
                        asked.insert(n, a);
                        a
                    }
                };
                if above {
                    real.push(c);
                }
                if at1 {
                    upper.insert(n);
                }
            }
            if real.len() != all.len() || upper.len() != upper_all.len() {
                let conv = converted_cells(y, &upper, &wet_set, grid);
                joined = ramp_joins(y, y0, &real, &conv, &wet_set, own_set, grid);
            }
        }
        if joined.is_empty() {
            return Some(wet);
        }
        for n in joined {
            if grid.valley_floor(n.0, n.1) < y - 1 {
                return None; // a lower valley's land
            }
            let d = NB4
                .iter()
                .filter_map(|&(dx, dz)| depth.get(&(n.0 + dx, n.1 + dz)).copied())
                .min()
                .unwrap_or(0);
            land += 1;
            if d + 1 > lim.land_reach || land > lim.max_land {
                return None;
            }
            seen.insert(n);
            wet.push(n);
            wet_set.insert(n);
            depth.insert(n, d + 1);
            queue.push_back((n, d + 1));
        }
    }
    Some(wet)
}

#[expect(clippy::too_many_arguments)]
fn pack(
    key: (i32, i32),
    y0: i32,
    y: i32,
    own: &[(i32, i32)],
    wet: &[(i32, i32)],
    lowered: i32,
    escaped: bool,
    oversize: bool,
) -> BodyFill {
    let (mut x0, mut z0, mut x1, mut z1) = (i32::MAX, i32::MAX, i32::MIN, i32::MIN);
    for &(px, pz) in own.iter().chain(wet.iter()) {
        x0 = x0.min(px);
        z0 = z0.min(pz);
        x1 = x1.max(px);
        z1 = z1.max(pz);
    }
    let (w, h) = (x1 - x0 + 1, z1 - z0 + 1);
    let n = (w as usize) * (h as usize);
    let mut own_bits = vec![0u64; n.div_ceil(64)];
    let mut wet_bits = vec![0u64; n.div_ceil(64)];
    let at = |px: i32, pz: i32| ((pz - z0) * w + (px - x0)) as usize;
    for &(px, pz) in own {
        let i = at(px, pz);
        own_bits[i >> 6] |= 1 << (i & 63);
    }
    for &(px, pz) in wet {
        let i = at(px, pz);
        wet_bits[i >> 6] |= 1 << (i & 63);
    }
    BodyFill {
        key,
        y0,
        y,
        own_count: own.len(),
        wet_count: wet.len(),
        lowered,
        escaped,
        oversize,
        x0,
        z0,
        w,
        h,
        own: own_bits,
        wet: wet_bits,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Grid from closures over a small map; `None` level outside `water`.
    struct G<'a> {
        water: &'a dyn Fn(i32, i32) -> Option<i32>,
        ground: &'a dyn Fn(i32, i32) -> i32,
        holds: &'a dyn Fn(i32, i32) -> bool,
    }
    impl BlockGrid for G<'_> {
        fn level(&mut self, x: i32, z: i32) -> Option<i32> {
            (self.water)(x, z)
        }
        fn ground(&mut self, x: i32, z: i32) -> i32 {
            (self.ground)(x, z)
        }
        /// These grids model lake basins: no channel columns.
        fn is_channel(&mut self, _x: i32, _z: i32) -> bool {
            false
        }
        fn holds_water(&mut self, x: i32, z: i32, _level: i32) -> bool {
            (self.holds)(x, z)
        }
    }

    /// A lake (basin) lowered by one block: its model level 95 escapes through a gap at 94, so it
    /// settles at 94. Its shallow ring (own columns of ground 94, the block at the new surface)
    /// holds the water (the writer carves that block); own columns of ground 95 would be shore.
    #[test]
    fn lowered_lake_keeps_its_flush_ring() {
        let r = |x: i32, z: i32| f64::from(x * x + z * z).sqrt();
        let ground = |x: i32, z: i32| {
            if x >= 5 && z == 0 {
                return if x <= 7 { 94 } else { 93 - (x - 8) / 4 }; // gap + valley falling away
            }
            if r(x, z) < 3.0 { 90 } else if r(x, z) < 5.0 { 94 } else { 99 }
        };
        let water = |x: i32, z: i32| (r(x, z) < 5.0).then_some(95);
        let f = fill_body(0, 0, &mut G { water: &water, ground: &ground, holds: &|_, _| true }, &FillLimits::default()).unwrap();
        assert_eq!((f.y, f.lowered), (94, 1));
        for x in -6..=6 {
            for z in -6..=6 {
                assert_eq!(f.is_wet(x, z), r(x, z) < 5.0, "({x},{z}) the model footprint at 94");
            }
        }
        assert!(!f.is_wet(5, 0) && !f.is_wet(6, 0), "the gap (ground 94, not own) is shore");
    }

    /// A river: three stretches stepping down 95 / 94 / 93 along x in a 3-wide channel
    /// (z 0..3), every column of them channel water. The banks of the middle stretch are low on
    /// one side for a long way (ground 93 at z = 3, falling away along x), so the middle stretch
    /// cannot stand at 94 and the fill lowers it. Its channel must stay wet at the settled level
    /// (no dry gap between the stretches above and below), every wet column must have ground
    /// `>= y` or water beside it, and the stretch above, whose own banks hold it, must keep its
    /// model level (no cascade through a stretch that dried).
    #[test]
    fn lowered_river_stretch_stays_a_continuous_channel() {
        struct R;
        impl BlockGrid for R {
            fn level(&mut self, x: i32, z: i32) -> Option<i32> {
                ((0..3).contains(&z) && (0..30).contains(&x)).then(|| 95 - x / 10)
            }
            fn ground(&mut self, x: i32, z: i32) -> i32 {
                if (0..3).contains(&z) && (0..30).contains(&x) {
                    return 95 - x / 10 - 1; // the model's carve: one block below its level
                }
                if z == 3 && (10..20).contains(&x) {
                    return 93; // low bank beside the middle stretch ...
                }
                if z == 4 && x >= 10 {
                    return 93 - (x - 10) / 3; // ... draining along a side valley
                }
                99
            }
            fn is_channel(&mut self, _x: i32, _z: i32) -> bool {
                true
            }
            fn holds_water(&mut self, _x: i32, _z: i32, _level: i32) -> bool {
                true
            }
        }
        let lim = FillLimits::default();
        let mid = fill_body(15, 1, &mut R, &lim).unwrap();
        assert!(mid.y < 94, "the low bank does not hold 94 (y {})", mid.y);
        for x in 10..20 {
            for z in 0..3 {
                assert!(mid.is_wet(x, z), "channel ({x},{z}) dry at y {}", mid.y);
            }
        }
        let (x0, z0, x1, z1) = mid.bounds();
        for z in z0..=z1 {
            for x in x0..=x1 {
                if mid.is_wet(x, z) {
                    for (dx, dz) in NB4 {
                        let (nx, nz) = (x + dx, z + dz);
                        let other = R.level(nx, nz).is_some_and(|l| l != 94);
                        assert!(mid.is_wet(nx, nz) || other || R.ground(nx, nz) >= mid.y, "air beside ({x},{z})");
                    }
                }
            }
        }
        let up = fill_body(5, 1, &mut R, &lim).unwrap();
        assert_eq!((up.y, up.lowered), (95, 0), "the stretch above keeps its level");
        assert_eq!(up.wet_count, 30);
    }

    #[test]
    fn conversion_is_the_block_below_the_level() {
        assert_eq!(water_surface_block(100.3), 100);
        assert_eq!(water_surface_block(100.0), 99);
        assert_eq!(water_surface_block(100.99), 100);
        assert_eq!(water_surface_block(63.0), SEA_TOP);
        assert_eq!(water_surface_block(40.0), SEA_TOP);
    }

    /// A bowl: ground 90 inside r < 6, rising 1 block per column outside. The model drew the lake
    /// at r < 3 only, at level 95: the fill must extend to every column below 95 (r < 10) and stop
    /// at ground >= 95, with no column of ground < 95 left dry next to it.
    #[test]
    fn fill_extends_to_the_rim_at_its_level() {
        let r = |x: i32, z: i32| f64::from(x * x + z * z).sqrt();
        let ground = |x: i32, z: i32| if r(x, z) < 6.0 { 90 } else { 84 + r(x, z) as i32 };
        let water = |x: i32, z: i32| (r(x, z) < 3.0).then_some(95);
        let f = fill_body(0, 0, &mut G { water: &water, ground: &ground, holds: &|_, _| true }, &FillLimits::default()).unwrap();
        assert_eq!(f.y, 95);
        assert!(!f.escaped);
        for x in -15..=15 {
            for z in -15..=15 {
                assert_eq!(f.is_wet(x, z), ground(x, z) < 95, "({x},{z})");
            }
        }
    }

    /// A bowl whose rim has a gap at 93 leading to a long valley: Y = 95 escapes, the fill lowers
    /// to the gap (93: the gap column with ground 93 holds) and stays inside the bowl.
    #[test]
    fn escaping_fill_lowers_to_the_spill() {
        let r = |x: i32, z: i32| f64::from(x * x + z * z).sqrt();
        let ground = |x: i32, z: i32| {
            if x >= 5 && z == 0 {
                return if x <= 7 { 93 } else { 92 - (x - 8) / 4 }; // gap + valley falling away
            }
            if r(x, z) < 5.0 { 90 } else { 99 }
        };
        let water = |x: i32, z: i32| (r(x, z) < 3.0).then_some(95);
        let lim = FillLimits { land_reach: 16, ..FillLimits::default() };
        let f = fill_body(0, 0, &mut G { water: &water, ground: &ground, holds: &|_, _| true }, &lim).unwrap();
        assert_eq!(f.y, 93, "lowered to the gap");
        assert_eq!(f.lowered, 2);
        assert!(!f.is_wet(5, 0) && !f.is_wet(9, 0));
        assert!(f.is_wet(4, 0) && f.is_wet(0, 4));
    }

    /// A rim breached far below the model level (a carved valley cuts the bowl's side down to 80):
    /// the fill settles at the breach however deep it is, never at the model footprint with air
    /// beside it.
    #[test]
    fn deep_breach_settles_at_the_spill_not_the_footprint() {
        let r = |x: i32, z: i32| f64::from(x * x + z * z).sqrt();
        let ground = |x: i32, z: i32| {
            if x >= 4 && z.abs() <= 1 {
                return 80 - x / 8; // valley through the rim, falling away
            }
            if r(x, z) < 5.0 { 78 - (5.0 - r(x, z)) as i32 } else { 99 }
        };
        let water = |x: i32, z: i32| (r(x, z) < 4.0).then_some(95);
        let lim = FillLimits { max_lower: 8, ..FillLimits::default() };
        let f = fill_body(0, 0, &mut G { water: &water, ground: &ground, holds: &|_, _| true }, &lim).unwrap();
        assert!(f.y <= 80 && f.escaped, "settles below the breach, flagged (y {})", f.y);
        // Every wet column's 4-neighbours are wet or hold ground >= y: no air beside the water.
        let (x0, z0, x1, z1) = f.bounds();
        for z in z0..=z1 {
            for x in x0..=x1 {
                if f.is_wet(x, z) {
                    for (dx, dz) in NB4 {
                        let (nx, nz) = (x + dx, z + dz);
                        assert!(f.is_wet(nx, nz) || ground(nx, nz) >= f.y, "air beside ({x},{z})");
                    }
                }
            }
        }
    }

    /// Other water is a wall: the fill never floods a neighbouring body's columns, and the result
    /// is the same from every start column of the body.
    #[test]
    fn other_water_is_a_wall_and_start_does_not_matter() {
        let ground = |x: i32, _z: i32| if x < 10 { 80 } else { 70 };
        let water = |x: i32, z: i32| {
            if (0..10).contains(&x) && (0..6).contains(&z) {
                Some(90)
            } else if x >= 10 && (0..6).contains(&z) {
                Some(85)
            } else {
                None
            }
        };
        let ground2 = |x: i32, z: i32| if x >= 10 || (x >= 0 && (0..6).contains(&z)) { ground(x, z) } else { 95 };
        let mut g = G { water: &water, ground: &ground2, holds: &|_, _| true };
        let a = fill_body(0, 0, &mut g, &FillLimits::default()).unwrap();
        let b = fill_body(9, 5, &mut g, &FillLimits::default()).unwrap();
        assert_eq!(a.key, b.key);
        assert_eq!((a.y, a.wet_count), (b.y, b.wet_count));
        assert_eq!(a.y, 90);
        assert!(!a.is_wet(10, 0));
    }

    /// A lower body's column that its own fill leaves dry is land for a higher body: the higher
    /// body floods it if its ground is below the higher level, so it never borders air.
    #[test]
    fn lower_body_column_left_dry_is_land() {
        // A: x 0..4 at 96 on ground 94. B: x 5..9 at 95; B's column x=5 has ground 95 (B leaves it
        // dry), the rest of B ground 93. Rim everywhere else 97.
        let ground = |x: i32, z: i32| {
            if z != 0 || !(0..10).contains(&x) {
                97
            } else if x < 5 {
                94
            } else if x == 5 {
                95
            } else {
                93
            }
        };
        let water = |x: i32, z: i32| match (x, z) {
            (0..=4, 0) => Some(96),
            (5..=9, 0) => Some(95),
            _ => None,
        };
        let holds = |x: i32, _z: i32| x != 5;
        let f = fill_body(0, 0, &mut G { water: &water, ground: &ground, holds: &holds }, &FillLimits::default()).unwrap();
        assert_eq!(f.y, 96);
        assert!(f.is_wet(5, 0), "dry column of the lower body is flooded at 96");
        assert!(!f.is_wet(6, 0), "wet column of the lower body is a wall");
    }

    /// A step: body B at 95 directly below a higher body H at 96. Vanilla puts a flowing ramp at 96
    /// over B's first columns; a bank column of ground exactly 95 beside the ramp joins B (bed 94),
    /// a bank of 96 holds it, and a bank of 95 far past the ramp's reach stays dry.
    #[test]
    fn ramp_spreads_onto_banks_one_block_below_it() {
        // H: x < 0 on row z = 0. B: x 0..20 on row z = 0, ground 93. Banks z = +-1: ground 95 at
        // x = 2 and x = 15 (z = 1 only), else 96. Everything else 99.
        let ground = |x: i32, z: i32| match (x, z) {
            (_, 0) if x < 0 && x > -10 => 94,
            (0..=20, 0) => 93,
            (2, 1) | (15, 1) => 95,
            (_, 1) | (_, -1) => 96,
            _ => 99,
        };
        let water = |x: i32, z: i32| match (x, z) {
            (_, 0) if x < 0 && x > -10 => Some(96),
            (0..=20, 0) => Some(95),
            _ => None,
        };
        let f = fill_body(5, 0, &mut G { water: &water, ground: &ground, holds: &|_, _| true }, &FillLimits::default()).unwrap();
        assert_eq!(f.y, 95);
        assert!(f.is_wet(2, 1), "bank at 95 within the ramp joins");
        assert!(!f.is_wet(15, 1), "bank at 95 past the ramp's reach stays dry");
        assert!(!f.is_wet(3, 1), "bank at 96 holds");
    }

    /// Spot 4 (p5-fix2): a lake (basin, model level 95) and the river running into it (channel,
    /// also 95, so one body). The lake leaks through a trench on its far side and settles at 93;
    /// its deep centre holds the water, its ring (ground 96) is dry shore, and the river's channel
    /// incises to 93. The channel must reach the lake across the ring (carved to 92), not end in
    /// a dam of the body's own dry basin.
    #[test]
    fn lowered_lake_and_its_inlet_stay_one_water() {
        struct L;
        let r = |x: i32, z: i32| f64::from((x - 20) * (x - 20) + z * z).sqrt();
        impl BlockGrid for L {
            fn level(&mut self, x: i32, z: i32) -> Option<i32> {
                let r = f64::from((x - 20) * (x - 20) + z * z).sqrt();
                (r < 8.0 || (z == 0 && (0..13).contains(&x))).then_some(95)
            }
            fn ground(&mut self, x: i32, z: i32) -> i32 {
                let r = f64::from((x - 20) * (x - 20) + z * z).sqrt();
                if z == 0 && (0..13).contains(&x) {
                    return 94; // the model's channel bed
                }
                if z == 0 && x > 20 {
                    return if x < 31 { 93 } else { 93 - (x - 30) / 3 }; // leak trench + valley
                }
                if r < 4.0 { 90 } else if r < 8.0 { 96 } else { 99 }
            }
            fn is_channel(&mut self, x: i32, z: i32) -> bool {
                z == 0 && (0..13).contains(&x)
            }
            fn holds_water(&mut self, _x: i32, _z: i32, _level: i32) -> bool {
                true
            }
        }
        let f = fill_body(20, 0, &mut L, &FillLimits::default()).unwrap();
        assert_eq!(f.y, 93, "the leak holds the lake at 93");
        for x in 0..20 {
            assert!(f.is_wet(x, 0), "({x},0) dry: the inlet is cut off from its lake");
        }
        for (x, z) in [(20, 6), (14, 3), (26, -3)] {
            assert!(r(x, z) >= 4.0 && !f.is_wet(x, z), "({x},{z}) ring away from the inlet stays shore");
        }
    }

    #[test]
    fn fill_does_not_perch_on_a_carved_valley_rim() {
        // A channel at level 100 (x 0..=2, z 0) beside a rim whose top is 99 (x 3..=6) that the
        // model carves down to 70: a valley below. Without the valley floor the fill floods the
        // rim at 100 (a perched pool); with it, the rim is the lower valley's land and the channel
        // settles where the rim holds it.
        struct V(bool);
        impl BlockGrid for V {
            fn level(&mut self, x: i32, z: i32) -> Option<i32> {
                (z == 0 && (0..=2).contains(&x)).then_some(100)
            }
            fn ground(&mut self, x: i32, z: i32) -> i32 {
                if z == 0 && (3..=6).contains(&x) { 99 } else { 120 }
            }
            fn is_channel(&mut self, _x: i32, _z: i32) -> bool {
                true
            }
            fn holds_water(&mut self, _x: i32, _z: i32, _level: i32) -> bool {
                true
            }
            fn valley_floor(&mut self, x: i32, z: i32) -> i32 {
                if self.0 && z == 0 && (3..=6).contains(&x) { 70 } else { i32::MAX }
            }
        }
        let lim = FillLimits::default();
        let perched = fill_body(0, 0, &mut V(false), &lim).unwrap();
        assert_eq!(perched.y, 100);
        assert!(perched.is_wet(4, 0));
        let f = fill_body(0, 0, &mut V(true), &lim).unwrap();
        assert_eq!(f.y, 99);
        assert!((0..=2).all(|x| f.is_wet(x, 0)));
        assert!((3..=6).all(|x| !f.is_wet(x, 0)));
    }

    /// p5-fix5: a 3-wide river (channel, model level 95) runs into its lake; the lake drains to 93
    /// and its ring (ground 96) is dry shore. The river must open into the lake at its own width
    /// (3 columns), not through a one-block slot, and the ring away from the mouth stays shore.
    #[test]
    fn cut_off_river_opens_at_its_own_width() {
        struct L;
        fn river(x: i32, z: i32) -> bool {
            (-1..=1).contains(&z) && (0..13).contains(&x)
        }
        fn r(x: i32, z: i32) -> f64 {
            f64::from((x - 20) * (x - 20) + z * z).sqrt()
        }
        impl BlockGrid for L {
            fn level(&mut self, x: i32, z: i32) -> Option<i32> {
                (r(x, z) < 8.0 || river(x, z)).then_some(95)
            }
            fn ground(&mut self, x: i32, z: i32) -> i32 {
                if river(x, z) {
                    return 94;
                }
                if z == 0 && x > 20 {
                    return if x < 31 { 93 } else { 93 - (x - 30) / 3 };
                }
                if r(x, z) < 4.0 { 90 } else if r(x, z) < 8.0 { 96 } else { 99 }
            }
            fn is_channel(&mut self, x: i32, z: i32) -> bool {
                river(x, z)
            }
            fn holds_water(&mut self, _x: i32, _z: i32, _level: i32) -> bool {
                true
            }
        }
        let f = fill_body(20, 0, &mut L, &FillLimits::default()).unwrap();
        assert_eq!(f.y, 93, "the leak holds the lake at 93");
        for x in 0..17 {
            for z in -1..=1 {
                assert!(f.is_wet(x, z), "({x},{z}) dry: the river does not open at its width");
            }
        }
        for (x, z) in [(20, 6), (14, 4), (26, -3)] {
            assert!(r(x, z) >= 4.0 && !f.is_wet(x, z), "({x},{z}) ring away from the mouth stays shore");
        }
    }

    /// C1-c: grids that do not override `settled_level` answer `None` (the fill then computes the
    /// settled levels itself).
    #[test]
    fn settled_level_defaults_to_none() {
        let mut g = G { water: &|_, _| Some(100), ground: &|_, _| 90, holds: &|_, _| true };
        assert_eq!(g.settled_level(0, 0), None);
        assert_eq!(g.settled_level(-7, 12), None);
    }

    /// A wadi on a dead-flat desert floor (every natural top 233) as rows z 0..3 along x: stretch
    /// A (x 0..10) at model level 233, bed 232, and stretch B (x 10..20) one block up at 234, bed
    /// 233. Every column is channel water. `settled`: answer `settled_level` for B's columns
    /// (`Some(y)`) or not (`None`).
    struct Wadi {
        settled_b: Option<i32>,
    }
    impl BlockGrid for Wadi {
        fn level(&mut self, x: i32, z: i32) -> Option<i32> {
            if !(0..3).contains(&z) {
                return None;
            }
            match x {
                0..=9 => Some(233),
                10..=19 => Some(234),
                _ => None,
            }
        }
        fn ground(&mut self, x: i32, z: i32) -> i32 {
            match self.level(x, z) {
                Some(l) => l - 1,
                None => 233,
            }
        }
        fn is_channel(&mut self, _x: i32, _z: i32) -> bool {
            true
        }
        fn holds_water(&mut self, _x: i32, _z: i32, _level: i32) -> bool {
            true
        }
        fn settled_level(&mut self, x: i32, z: i32) -> Option<i32> {
            (self.level(x, z) == Some(234)).then_some(self.settled_b?)
        }
    }

    /// Spot 6 (p5-fix7, "the desert ponds are still square postage stamps", e11 4745 2297): B
    /// cannot stand at 234 (the flat floor at 233 lets it escape), so its fill settles at 233,
    /// level with A. There is no step between them, so no flowing ramp spills off B onto A's banks:
    /// A keeps its own 30 columns. Before C1-c the ramp test read B's model level (234), built an
    /// imaginary ramp at 234 over A, and joined every floor column of ground 233 within its reach,
    /// round after round: a square pond of phantom water around the wadi.
    #[test]
    fn spot6_level_neighbour_puts_no_ramp_on_a_flat_floor() {
        let lim = FillLimits::default();
        let b = fill_body(15, 1, &mut Wadi { settled_b: None }, &lim).unwrap();
        assert_eq!((b.y0, b.y, b.lowered), (234, 233, 1), "B escapes at 234 across the floor");
        assert_eq!(b.wet_count, 30, "B keeps its channel at 233");
        let a = fill_body(0, 0, &mut Wadi { settled_b: None }, &lim).unwrap();
        assert_eq!((a.y, a.lowered), (233, 0));
        assert_eq!(a.wet_count, 30, "no phantom ramp floods the floor around A");
        for x in -8..30 {
            for z in -8..12 {
                assert_eq!(a.is_wet(x, z), (0..10).contains(&x) && (0..3).contains(&z), "({x},{z})");
            }
        }
        // The grid's own answer (the level B's fill really settled at) gives the same fill: the
        // result does not depend on whether the grid caches settled levels.
        let a2 = fill_body(0, 0, &mut Wadi { settled_b: Some(b.y) }, &lim).unwrap();
        assert_eq!((a2.y, a2.wet_count), (a.y, a.wet_count));
        // A B that really stands above A (settled 234) does put a ramp on A's banks.
        let a3 = fill_body(0, 0, &mut Wadi { settled_b: Some(234) }, &lim).unwrap();
        assert_eq!(a3.y, 233);
        assert!(a3.wet_count > 30 && a3.is_wet(9, 3) && a3.is_wet(9, -1), "ramp joins A's banks");
    }

    /// C1-c is consistent through a chain, not one level deep: three channel stretches A 233
    /// (x 0..10), B 234 (x 10..20), C 235 (x 20..30) along rows z 0..3.
    /// * C sits on a flat floor at 233: it escapes at 235 and 234 and settles at 233.
    /// * B's banks (z -1 and 3) are 234 with the 233 floor behind them. A ramp from C onto B would
    ///   join those banks and let B escape to 233 (that is what the model-level ramp rule, which a
    ///   base fill used, decides); C really settles below B, so B holds 234.
    /// * A's banks are 233 behind a 240 rim. B really stands at 234, one above A, so its ramp
    ///   joins A's banks: the level A assumes for B is the level B's own fill ends at. (The
    ///   one-level-deep prototype read B's base fill, 233, left A's banks dry, and the vanilla ramp
    ///   then stood beside air: the fix6 float regression.)
    #[test]
    fn settled_levels_are_consistent_along_a_chain() {
        struct Chain(bool);
        impl BlockGrid for Chain {
            fn level(&mut self, x: i32, z: i32) -> Option<i32> {
                ((0..3).contains(&z) && (0..30).contains(&x)).then(|| 233 + x / 10)
            }
            fn ground(&mut self, x: i32, z: i32) -> i32 {
                if let Some(l) = self.level(x, z) {
                    return l - 1;
                }
                match x {
                    ..0 => 240,
                    0..=9 => if z == -1 || z == 3 { 233 } else { 240 },
                    10..=19 => if z == -1 || z == 3 { 234 } else { 233 },
                    _ => 233,
                }
            }
            fn is_channel(&mut self, _x: i32, _z: i32) -> bool {
                true
            }
            fn holds_water(&mut self, _x: i32, _z: i32, _level: i32) -> bool {
                true
            }
            fn settled_level(&mut self, x: i32, z: i32) -> Option<i32> {
                // Cached answers: the levels the fills below settle at.
                if !self.0 {
                    return None;
                }
                self.level(x, z).map(|l| [233, 234, 233][(l - 233) as usize])
            }
        }
        let lim = FillLimits::default();
        for cached in [false, true] {
            let c = fill_body(25, 1, &mut Chain(cached), &lim).unwrap();
            assert_eq!(c.y, 233, "C settles on the floor (cached {cached})");
            let b = fill_body(15, 1, &mut Chain(cached), &lim).unwrap();
            assert_eq!((b.y, b.wet_count), (234, 30), "C puts no ramp on B (cached {cached})");
            let a = fill_body(5, 1, &mut Chain(cached), &lim).unwrap();
            assert_eq!(a.y, 233);
            assert!(a.is_wet(9, 3) && a.is_wet(9, -1) && a.is_wet(4, 3), "B's ramp joins A's banks");
            assert!(!a.is_wet(1, 3), "past the ramp's reach the bank stays dry");
        }
    }

    /// The foot of a one-block step in a concave corner (p5-fix7, e11 4702 2190): a strip B at 95
    /// (x 1..=12, z 1) whose first column (1, 1) has higher water H at 96 on two sides. Vanilla
    /// makes that column a source at 96 when B is one block deep there (its water at 95 is a
    /// source), so the ramp starts one column further out and reaches a bank one column further:
    /// the bank of ground 95 at (8, 2) is 7 columns from the film column but 6 from the
    /// converted one, so it joins. A deep B (no source under the corner's flowing cell) does not
    /// convert, and the same bank stays dry.
    #[test]
    fn ramp_starts_past_a_converted_corner() {
        struct C {
            bed: i32,
        }
        impl BlockGrid for C {
            fn level(&mut self, x: i32, z: i32) -> Option<i32> {
                match (x, z) {
                    (0, 1) | (1, 0) => Some(96),
                    (1..=12, 1) => Some(95),
                    _ => None,
                }
            }
            fn ground(&mut self, x: i32, z: i32) -> i32 {
                match (x, z) {
                    (0, 1) | (1, 0) => 95,
                    (1..=12, 1) => self.bed,
                    (8, 2) => 95,
                    (1..=13, 0..=2) => 96,
                    _ => 99,
                }
            }
            fn is_channel(&mut self, _x: i32, _z: i32) -> bool {
                true
            }
            fn holds_water(&mut self, _x: i32, _z: i32, _level: i32) -> bool {
                true
            }
        }
        let lim = FillLimits::default();
        let shallow = fill_body(5, 1, &mut C { bed: 94 }, &lim).unwrap();
        assert_eq!(shallow.y, 95);
        assert!(shallow.is_wet(8, 2), "bank 6 columns past the converted corner joins");
        let deep = fill_body(5, 1, &mut C { bed: 90 }, &lim).unwrap();
        assert_eq!(deep.y, 95);
        assert!(!deep.is_wet(8, 2), "a deep corner does not convert: the bank is past the ramp");
    }
}
