# KeenisHydro (rivers), phase 1 — design and implementation spec

Status: phase 1 (offline formula and invariants) plus phase 2 step 1 (section 8) plus graph-based heads/mouths plus the carve-depth model of section 14 (`HYDRO_VERSION = 6`, `EXPECTED_HYDRO_PARAMS_HASH = 0xd3d5_e84a_2c3d_e351`, `EXPECTED_PARAMS_HASH = 0xc84f_67d2_00b7_1214` at `FORMULA_VERSION = 11`, see `docs/MOUNTAINS.md`). Non-spring river heads require `HEAD_MIN_SEA_DIST = 64` blocks from sea and `HEAD_MIN_ELEV = 67` (`has_valid_source`, cached in `H_SRC`); uncaptured sea-ending edges on levels `0..=2` clip at their bisected shoreline crossing `s_sea` (F9 height `SHORE_LEVEL = 62`, section 15) (`mouths_in_rect` / `heads_in_rect`). Formula 11 changes only the mountain height profile inside the unchanged mask (`docs/MOUNTAINS.md`).

Source of the ideas: `rivers-proto/src/hydro.rs` (clean-room MIT prototype, same author/project)
and `rivers-proto/RIVERS-DESIGN.md`. No code from GPL/LGPL/MPL projects.

## 1. Layering (why hydro sits on top of Formula 9)

The prototype re-implemented the whole F9 height formula and carved valleys from its own DAG. In
the crate that would move valleys everywhere and break "outside the river corridors the terrain is
Formula 9". So:

```
HydroColumn = KeenisHydro::sample_column(x, z):
  base   = KeenisField::sample_column(x, z)          // F9, verbatim
  chan   = nearest hydro channel (levels 0..2, lakes) in F9's own per-level warped coords
  if chan is None (no corridor) and no gully applies: return base unchanged (bit-identical)
  else: damp rock detail, add gully, carve channel cross-section / lake bowl; only base.height changes
```

* The DAG lives on **F9's lattice nodes** (same positions, same `elev`, same `NODES` cache), read
  through `field::hooks` (a child module of `field`, so `field.rs` only gains one `mod` line).
* Channels are located in exactly the coordinates F9's `carve()` uses for that level (top warp
  `warp(x + origin)`, then the per-level bend warp), so a hydro segment that is also an F9 segment
  runs down the centre of the F9 valley.
* Water sits on the **F9 valley floor** (`bed(level, node, order)`), so the channel cut is only
  the channel depth (1.6..6.5 blocks), not a slot canyon.

## 2. Network (per level, f64, integer tie-breaks)

All of this is in `f64`; only `HydroColumn` outputs are rounded to `f32`. No `HashMap` is ever
iterated to influence a result; neighbour loops are always `for dj in -1..=1 { for di in -1..=1 }`
(dj outer, di inner, same as F9), and "best" means strictly greater, so the first in that order wins
ties.

### 2.1 `spill_info(level, i, j) -> SpillInfo { spill_elev, hop_dist, is_lake, terminal }`

Elevation-only (never calls `spill_info` of other nodes, so no recursion):

* `elev <= SEA_LEVEL`: `{ elev, 0, false, false }` (sea node).
* fast path: any 8-neighbour has `n.elev < elev`: `{ elev, 0, false, false }`.
* sink path (local minimum above sea): bounded priority flood over the 9x9 window
  `|ni-i| <= 4, |nj-j| <= 4` with a `BinaryHeap` ordered by `(elev.total_cmp, dist, i, j)` (min
  first). Pushed elevation is `max(n.elev, cur.elev)`; stop at the first popped node other than the
  centre with `n.elev < centre.elev`, or with `n.elev <= SEA_LEVEL` (rim = `max(rim, SEA_LEVEL)`).
  `rim` = max popped elevation so far.
  * found, `rim - elev <= MAX_LAKE_RISE (28)`: `{ rim, d, is_lake: true, terminal: false }`.
  * found but rise > 28, or not found in the window: terminal lake
    `{ min(rim, elev + 10) (or elev + 8 if none), 0, is_lake: true, terminal: true }`.

### 2.2 Key and `down_pair(level, i, j) -> DownPair { primary, secondary, primary_share }`

Strict total order `key(u) = (spill_elev, hop_dist, elev, i, j)` compared with `total_cmp` on the
floats then the integers. An edge `u -> v` is allowed only if `key(v) < key(u)`. Because the key
strictly decreases along every edge, the network has **no cycles**, anywhere, regardless of cache
or call order.

* Sea nodes and **terminal** lakes: `primary = None` (terminal lakes are expected sinks).
* Otherwise rank every neighbour with `key(v) < key(u)` by
  `drop = (sa.spill_elev - sn.spill_elev) / d * sp`, `d = sqrt((n.x-a.x)^2 + (n.z-a.z)^2)` —
  written exactly like F9's `down()` (`(a - b) / d * sp`, `.powi(2)`, `.sqrt()`), so when `u` and
  all its candidates are fast-path nodes the primary equals F9's `down()` bit for bit (water stays
  in F9's valleys). The prototype's `+ 0.01 * elev drop` tie term is dropped for that reason.
  Best and second best are tracked as in the prototype (`best_drop` starts at `-inf`).
* A non-sea, non-terminal node with no candidate is a **promoted sink**: `primary = None`, and it
  is treated as a terminal lake for output. These are counted by `audit_network` and reported; the
  expectation is 0 or very few.
* Splits (levels 0 and 1 only), as the prototype: with `best` and `second` both present and
  `second_drop > 0`:
  `near_coast = spill_elev < SEA_LEVEL + 48`, `low_slope = best_drop < 0.035 * sp`,
  `nearly_equal = second_drop >= best_drop * (near_coast ? 0.40 : 0.58)`,
  `p = near_coast ? 0.70 : (low_slope ? 0.35 : 0)`, `h = unit(hash2(hydro_salt(300 + level), i, j))`;
  if `nearly_equal && h < p`: `secondary = second`,
  `primary_share = (best_drop / (best_drop + second_drop)).clamp(0.55, 0.78)`. Otherwise
  `primary_share = 1.0`. Shares are `primary_share` and `1.0 - primary_share` (sum 1 within 1e-12).

### 2.3 `flux(level, i, j)`

As the prototype: `flux = 1 + sum over the 8 neighbours n that drain into (i, j) of
flux(n, depth - 1) * share(n -> (i,j)) * 0.92`, `MAX_FLUX_HOPS = 10`, cached only at full depth.

### 2.4 Water level of a node, `water(level, i, j)` — monotone by construction

* `raw(u)`: sea node -> `SEA_LEVEL`. Otherwise F9's own valley floor at the node,
  `floor = field.bed(level, node, field.order(level, i, j, 3))`; lakes (spill `is_lake` or
  promoted) add the rise mapped into the floor frame:
  `floor + (spill_elev - elev) * [floor_fraction, 1 - level_depth[1], 1 - level_depth[2]][level]`.
  `raw = max(that, SEA_LEVEL)`.
* `water(u) = max(raw(u), water(primary), water(secondary))` — the closure downstream, computed
  iteratively (explicit stack, no recursion) with a per-thread memo. So `water(v) <= water(u)` for
  **every** edge `u -> v`: no uphill water edges, exactly, by construction. Where F9's floor steps up
  downstream the water upstream ponds to the step (rare; counted as `raised` nodes by the audit).
  Walks are finite (keys strictly decrease); a hard cap of 4096 nodes per walk guards against a
  pathological chain and is counted if ever hit (expected 0).

### 2.5 Segments

For node `a` with target `b` (primary, or secondary in the `H_SPLITS` side table, which only
holds the ~5–15% of nodes that split): `wa = water(a)`, `wb = water(b)` (`<= wa`), flux at each
end (`flux(a) * share`, `flux(b)`), tight AABB, `is_split`. Lakes are separate disks around the lake
node: centre `(a.x, a.z)`, level `water(a)` (flat), radius
`R = min(45 + 30 * sqrt(flux), cap_l)` with caps L0 140, L1 60, L2 18.

## 3. Column (`sample_column`)

1. `(base, trace) = field.hk_column_traced(x, z)`: a lockstep copy of F9's column path (in `field/hooks.rs`, bit-identical to `sample_column`, tested on >= 20k columns and two seeds) that also returns the origin-offset and warped coordinates, each level's bend-warped coordinates and F9's rock term (`pre_rock`, `rock`, `rock_noise`), so hydro recomputes no warps.
2. For each level: per-level warped coords exactly as F9's `carve()`, cell `(ci, cj)`, and a
   **3x3** search of segments starting at cells `ci-1..=ci+1, cj-1..=cj+1`. 3x3 is exact when the
   reach (bank width + margin) is below `0.1 * spacing`, because nodes are jittered inside
   `[0.1, 0.9]` of their cell and edges only join 8-neighbours: any segment or lake starting two
   cells away stays at least `0.1 * sp` from the cell. Reaches: L0 rivers 62.4 + lakes 1.6 * 140 =
   224 < 300; L1 62.4 / 96 < 115; L2 (w_half capped at 12) 28.8 / 28.8 < 40. AABB reject first
   (4 compares), then `seg_dist`.
   Active channels: L0 always (water >= sea, node above sea); L1 when segment flux >= 1.5; L2 when
   >= 2.2. Lakes always.
3. Per channel at the column: `w_half = clamp(2.8 + 4 sqrt(flux), 2.8, cap)` (cap 26, L2 12); lakes
   `R`. `bank = 2.4 * w_half` (lakes `1.6 * R`). Choose the channel minimising `d - w_half`
   (the water edge nearest the column).
4. If no channel has `d < bank` and gully does not apply: return `base` unchanged.
5. Otherwise, starting from `h = base.height`:
   * roughness damping (inside `bank`): `rock_damp = smoothstep(d, 0.8 w_half, bank)`; exact from
     the traced F9 path: `h = pre_rock + rock * rock_noise * rock_damp` (so damp 0 removes the
     rock detail entirely and damp 1 is F9's height); applied on land when `rock > 0` and
     `rock_damp < 1`, otherwise `h` starts from `base.height`.
   * gullies when `mountain > 0.04 && h > SEA_LEVEL + 10`: prototype formula with an analytical
     1-octave `gnoise_deriv(hydro_salt(88), wx / 280, wz / 280)`, damped by
     `smoothstep(d_nearest, 40, 180)` (d = INFINITY when no channel in reach).
   * channel (`h > SEA_LEVEL - 1`, water `W = lerp(t, wa, wb)` or lake level; `h_pre` is `h` here,
     `depth = clamp(1.6 + 0.85 sqrt(flux), 1.6, 6.5)`):
     **perched** when `h_pre < W - depth - perch_tol` (`perch_tol = 2`): the segment's level sits
     far above ground that another level carved lower. A perched column gets no water and no
     bank shaping (`h = h_pre`); the `river_*` fields still describe the channel.
     Otherwise, inside `w_half`: `bed = W - depth * (1 - (d / w_half)^2)`, `h = min(h, bed)`;
     water is `W` where `h < W` (as f32).
     In `w_half..bank`: `tb = (d - w_half) / (bank - w_half)`. If `h > W + 0.5` the ground is
     lowered like the prototype: `h = lerp(tb^2, min(W + 0.5 + 8 tb^2, h), h)`. Otherwise (ground
     at or below `W + 0.5`) it is raised only toward just above the water:
     `h = lerp(tb^2, W + 0.5, h)`. The bank never raises ground above `W + 0.5`, so there are no
     levees on plains and no aqueduct walls.
6. Only `base.height` changes; every other `Column` field is F9's.

## 4. Outputs

```rust
pub struct HydroColumn {
    pub base: Column,          // F9 column; only `height` differs, and only in corridors/gullies
    pub river_water_y: f32,    // river/lake water surface, or NO_WATER (= f32::NAN) if none
    pub river_is_lake: bool,
    pub river_is_split: bool,  // on a delta/anabranch secondary channel
    pub river_flux: f32,       // 0 when none
    pub river_half_width: f32, // 0 when none
    pub river_distance: f32,   // to the chosen channel centre line / lake centre; f32::INFINITY if none in reach
    pub river_level: u8,       // 0..=2, NO_LEVEL (u8::MAX) if none
}
```

Sea water is still "height < SEA_LEVEL" as in F9; `river_water_y` is only river and lake water.
`river_water_y >= SEA_LEVEL` always when present.

## 5. Caches

Per-thread, capped (`clear()` at the cap, values are pure so this never changes results), keyed
by `(hydro id, level, i, j)` with F9's fast hasher: `H_SPILL`, `H_DOWN`, `H_FLUX`, `H_WATER`,
`H_SEGS` (primary segment + lake disk), `H_SPLITS`, and `H_COLS` (integer-coordinate column cache: a lazily allocated direct-mapped array of 65,536
slots per thread, index `((z & 255) << 8) | (x & 255)`, slot = id, x, z, column). Node positions/elevations come from F9's `NODES`. `cache_bytes()`
reports `len * size_of::<(K, V)>()` per table (lower bound; excludes hashbrown control bytes).

Two small per-thread stream windows (`WIN_COL` for the column path, `WIN_PROF` for profile samples; 3 levels x 25 `Seg`, about 11 KB, not in `cache_bytes()`) keep the 5x5 F9 streams
of the last cell so consecutive columns or profile samples skip the 75 `seg()` lookups of `carve`; a hit returns the same values, so output is bit-identical. `build_cell` reads the cached
`NodeChans` in place instead of copying them. (Phase 2 step 5: survey +36% -> about +8% vs F9, cold -10%.)

## 6. Versioning

`HYDRO_VERSION = 2` (1 in phase 1), `HydroParams` (every hydro constant), `hydro_params_hash(&HydroParams)` (FNV-1a
over `HYDRO_VERSION` and the param bit patterns, never the seed), `default_hydro_params_hash()`,
`EXPECTED_HYDRO_PARAMS_HASH` pinned by a test (current pins: `EXPECTED_HYDRO_PARAMS_HASH = 0xbde6_8a0e_1ac0_5aa7` (HYDRO_VERSION 3; was 0xc3b7_b970_bbd4_f2e0 at 2), `HYDRO_GOLDEN_HASH = 0x21ad_6758_2e68_2df7` (was 0x92e3_5d89_808b_cc00) in `tests/hydro_gates.rs`; phase 2 params: `water_slope` 0.97, `blend_reach` 40, `blend_slope` 0.8, `blend_band` 2.5, `blend_step` 1.5, `estuary_width` 3, `estuary_cap` 40, `estuary_ramp` 12, `estuary_depth` 1.5). F9's `params_hash` is not touched. The Formula 10
bump is documented in `docs/F10-BUMP.md`.

## 7. Later phases (not in phase 1)

Tributary warp alignment at junctions (`junction_snap`), estuary widening, `rock_damp` in
`surface_model`, server integration (phase 3), client far-view parity (phase 4).

## 8. Phase 2: ground-following water (`HYDRO_VERSION = 2`)

Problem in phase 1: a node's water was F9's bed `raw_water`, lerped along the segment, but the final
ground under the centre line is much lower (F9 samples node elevations in shape coordinates but
draws valleys in level-warped coordinates, so L1/L2 carve below the L0 floor). Columns with ground
below `W - depth - perch_tol` were perched (dry): L0 and L1 were 20% and 13% wet, and W at the
mouths was 28-168 above sea level. Phase 2 makes the water follow the ground that is actually
there. Everything below is `f64`, deterministic, W-independent where noted. New `HydroParams`:
`profile_step = 8.0`, `water_slope = 1.0` (0.97, world-metric, from r2: section 11), `pond_tol = 1.5` (all in `hydro_params_hash`).

1. **Edge ground samples (W-independent).** For every active edge (level, node a -> target b;
   primary or split) the centre line, straight in level coordinates, is sampled at
   `K = ceil(len / profile_step)` equal steps `t_k = k / K`. Each sample is unwarped to shape
   coordinates with `hk_level_unwarp` (guess = previous sample; retry without guess; last resort the
   forward-offset estimate, counted in a thread-local counter, expected 0) and `G_k` is
   `hk_shape_height` there. At the centre line the rock and gully damping are 0, so `G` is exactly
   the pre-channel hydro ground.
2. **Slope-limited envelope.** With `ds = len / K`: `back_K = G_K`,
   `back_k = min(G_k, back_{k+1} + water_slope * ds)`, `f_k = min(prefix_min_{j<=k} G_j, back_k)`.
   `f` is non-increasing and drops at most `water_slope` per block. Stored as `f32` with
   `Gmin = min_k G_k` in a per-thread bounded cache (`H_PROF`, cap 20k edges / 6 MiB, cleared at
   the cap) keyed by (id, level, i, j, is_split).
3. **Node raw level.** Land non-lake node a: `R(a) = min(raw_water_old(a), f_e(0) for each active
   outgoing edge e, Gmin(e') + pond_tol for each active incoming edge e')`, then
   `max(SEA_LEVEL)`. Sea nodes: `SEA_LEVEL`. Lake nodes (spill or promoted): `raw_water_old`.
4. **Node water.** `W(a) = max(R(a), W(primary), W(secondary))`, the same iterative explicit-stack
   closure as phase 1 (`water_old` is kept for the audit and as a pruning bound: `R <= raw_old`
   everywhere, so `W <= W_old`, and a child with `W_old(child) <= ` the running max is never walked;
   `W_old` is only ever used as a bound). Own cache tables `H_WATER`, `H_RAW`. Raised nodes are the
   nodes with `W > R`.
5. **Edge water profile** (edge a -> b, `t` in 0..1, `s = t * len`):
   `P(t) = min(lerp(t, W(a), W(b)), max(W(b), f(t), W(a) - water_slope * s))`, `f` linear between
   samples; `P(0) = W(a)` and `P(1) = W(b)` exactly, `P` is non-increasing, and
   `|dP/ds| <= max(water_slope, lerp slope)`. Used for every channel water level (columns, trace,
   audit). The column search keeps only the position `t`, the node levels and the edge key of its
   best channel and looks the profile up once, for that channel.
6. **Rock damping never raises**: `h = (pre_rock + rock * rock_noise * rock_damp).min(base height)`,
   so hydro cannot lift ground by damping a negative rock term (the step-0 "levee" false positives).
7. The perch rule (`perch_tol`) stays as a safety net.

Known limits (numbers in `NOTES.md`): `P` is non-increasing, so a pit in the ground upstream pulls
the water down for the rest of the edge, and ground that falls faster than `water_slope` leaves
water far below the ground upstream; the channel is cut down to `W - depth` there (trench up to
~140 blocks on steep L1 edges in the spawn window, p99 110). **Superseded by section 14** (version 5):
the slope-limited back envelope is replaced by the incision ceiling and knickpoints. Per-column cost: one profile lookup
for the best channel. Profile construction costs about K F9 shape evaluations per edge, which
dominates the survey bench.

## 9. Phase 2 step 2: tributary capture and junction snap (`HYDRO_VERSION = 2`)

Problem after section 8: an L1/L2 channel knew nothing of higher levels. It crossed a parent valley
and climbed out the far side (water held at the valley floor, trench into the hillside), or ran
parallel to the parent with its own water level (L0 and L1 water side by side, steps up to 3.7 in
the 4096 spawn window). Each level's centre lines live in their own bend-warped coordinates, so
"parallel" cannot be fixed by the water profile alone. New `HydroParams`: `capture_step = 24.0`,
`capture_margin = 1.0`, and `profile_step` is now an array per level (`[48, 16, 48]`); all are in
`hydro_params_hash`.

1. **Capture test (geometric, per edge, cached).** For every edge `e` (level `L >= 1`, node `a ->
   target`, primary or split, active or not) the centre line (straight in level-`L` coordinates)
   is walked from `t = 0` in `K = ceil(len / capture_step)` equal steps. Each sample is unwarped to
   shape coordinates `q` (`hk_level_unwarp`, guess = previous solution shifted by the step) and
   re-warped with every higher level `L' < L`; the nearest ACTIVE drawn channel of `L'` (segment,
   connector or lake disk; same candidate set and ranking as the column search, own cell cache
   `CAPCELLS`) is queried at that point. The edge is captured at the first sample `k` where some
   `L'` has `d' < bank' + margin` (`bank' = 2.4 * w_half'` for rivers; lakes: `1.25 * radius`;
   `margin = capture_margin * w_half(level, active_flux[L])`, the narrowest active half width of
   the tributary, so that the tributary's own water does not overlap the parent's corridor);
   several levels at the same sample: the smallest `L'` wins. Result `Capture { k, parent channel,
   t', junction, arc lengths }`, cache `H_CAP` (60k entries).
   With `capture_margin = 0` (the plain bank test) the 4096 window kept 37 L0/L1 primary pairs with
   `|dW| > 2` (an L1 channel running 5 blocks outside the L0 bank with its own water inside the
   L0 channel's reach); with `1.0` there are none.
2. **No cycles.** `capture(L, e)` reads only the edge's own nodes and levels `< L` (their
   activity, flux, water and drawn geometry); it never reads level `L`'s flux or water. Level `L`
   flux and water read captures of level `L` edges; those read lower levels only. Level 0 is
   never captured. The calls recurse downwards in level, and within a level upstream along the
   drainage DAG, so no loop exists. `nearest_active` never touches the column search's `CELLS`.
3. **Junction.** `J` = the parent channel's centre-line point nearest the trigger sample (lakes:
   the point on the circle of radius `radius - 1` towards the sample), found in parent
   coordinates, unwarped to shape coordinates (guess `q`) and warped into level `L`'s coordinates.
   `W_J` is the parent's water profile at the parent position `t'` (lakes: the lake level),
   evaluated on demand (`junction_water`). A connector longer than `conn_max` (1.5 times the
   widest parent catch distance plus the margin) is refused and counted
   (`KeenisHydro::capture_rejects()`, 0 on every window tested); `gather` includes `conn_max`, so a
   connector can never lie outside the nodes a column cell gathers.
4. **Drawn tributary.** `k == 0` (the edge starts inside the parent corridor): not drawn. Otherwise
   the polyline is the original segment from `a` to the sample `k` point `c_k` (`t = k / K`) plus
   the straight connector `c_k -> J_L`, stored as two `Chan`s with the same edge key, `piece` 0 and
   1 and arc ranges `[s0, s1]`; the flux along the polyline is the node's own (constant). The
   ground samples `G` and the envelope `f` are taken along the whole polyline with one arc
   parameter `s` (`K_p = ceil(S / profile_step)` equal steps) and the water profile is
   `P(s) = min(lerp(s/S, W(a), W_J), max(W_J, f(s), W(a) - water_slope * s))`; columns use the arc
   position of the nearest point (`arc_of(s0, s1, t)`). `Profile::len` is `S`.
5. **Node levels.** For a node with a captured, drawn outgoing edge the child term of the closure
   is `W_J` (not `W(target)`): `W(a) = max(R(a), W_J, W(other non-captured children))`. An undrawn
   or inactive captured edge contributes nothing. A captured incoming edge adds no `pond_tol`
   ground term at its old target. The `W_old` pruning bound only holds at level 0 and is dropped
   at levels `>= 1`; `W_J` is computed directly (the parent profile is cached).
6. **Flux exclusion.** In `flux_at(level >= 1)` a neighbour whose edge into `(i, j)` is captured
   (including `k == 0`) contributes nothing, so the parallel continuation below a junction mostly
   falls below `active_flux` and disappears. An edge is drawn if `k > 0` and its own flux (no
   downstream flux, the edge ends at `J`) is active.
7. **Selection** is unchanged: the column picks the channel minimising `d - w_half` over all
   levels. Where the tributary is wider than its parent at `J` (a small L0 headwater against an
   L1 creek) the tributary also wins at `J` itself.
8. **Traced shape.** `hk_shape_traced(wx, wz) -> (height, [level warps; 3])` (bit-identical to
   `hk_shape_height`, tested) is available for callers that need both.
9. **Cost.** Per-level `profile_step` and `capture_step` trade ground samples (one F9 shape
   evaluation, about 5 us each, dominating) against profile resolution; see `NOTES.md` for the
   measured splits. `H_PROF` and `H_CAP` stay bounded per thread.

Known limits: the capture corridor is the parent's water bank, not its carved valley (kilometres
wide), so a creek that crosses a wide valley and climbs the far side outside the corridor is not
captured; on steep edges the water still lags the ground by the slope limit (trench).

## 10. Phase 2 r2: junction parent tie-break and cross-channel water blend (`HYDRO_VERSION = 2`)

- **Connector taper.** The connector of a captured edge narrows linearly from the edge's own half width to the parent's half width at the junction (`Chan::wend`, never wider than the edge's own). The parent (lower level) is scanned first and wins ties, so the column at the junction is a parent column, not the tributary's.
- **Water blend** (`blend_reach`, `blend_slope`, `blend_band`, `blend_step`). A column's water is its best channel's own level, pulled down by every other channel of the same or a higher priority (level number not above the best's) within its gather reach: `W = min(W_best, min_c(W_c + blend_slope * max(0, d_c - w_c)))`. Each term is about 1-Lipschitz in the column position, so adjacent columns that choose different channels differ by at most about `1 + blend_slope` instead of by the difference of two unrelated profiles. Where such a pull stops at the other channel's gather reach (outer `blend_band` blocks, pull larger than `blend_step`) the column stays dry (treated like a perched column: no water, no cross-section), so no step is left at the reach boundary.
- Trace and junction metrics report the edge profile water; the column water can only be lower than the profile where another channel pulls it down.

## 11. Phase 2 r2: world-metric slope limit (`HYDRO_VERSION = 2`)

The slope limit of the edge profile (section 8) is no longer `water_slope` per level-coordinate block but per world column step. `water_slope` is now `0.97` (was `1.0`): the largest difference of the water of two four-neighbour columns of one channel.

- For every profile sample the world-to-level Jacobian `J` is taken by forward differences (`JAC_H = 0.5` block) at the sample's world position (`hk_unwarp_top` of the shape point). For the interval `n -> n+1` (level chord length `d`, unit level tangent `t`) the water changes between adjacent columns by `r * max(|(J^T t)_x|, |(J^T t)_z|)` for a fall of `r` per level block, so the interval may drop at most `allow_n = water_slope * d / m_n`, `m_n` the larger of that max at the two ends (floor `1e-3`).
- `Profile::a` stores the cumulative allowance `A` per sample (f32). The recurrences use it: `back_k = min(G_k, back_{k+1} + allow_k)`; the water is `P(s) = min(lerp(A(s)/A(S), W(a), W(b)), max(W(b), f(s), W(a) - A(s)))` (the lerp is taken over the allowance so its local slope never exceeds the local limit).
- Effect: diagonal and warp-stretched stretches fall faster per level block, axis-aligned ones are limited to `water_slope` per block. L1 trench (4096 window, seed 42069) max 142.5 -> 76.8, p99 120.8 -> 49.0. Primary column steps stay <= 1.0 (max 0.992).
- Limit: a ground that falls faster than `water_slope` per column over hundreds of blocks (mountain escarpments, 1.3-1.5 blocks per block) still leaves a trench that grows by the excess; with `water_slope <= 1` and no dry stretch this cannot be removed. Raising the slope to 1.9 (steps up to 1.9) still leaves max 39.7 (node levels pinned by pits in incoming edges, lerp). Falls steeper than one block per column would need a step budget above the G8 primary limit of 1.0.

## 12. Phase 2 step 3: estuaries (`HYDRO_VERSION = 2`)

A level 0 river that ends in the sea opens up toward its mouth instead of narrowing across the beach.

- **Shoreline arc.** `Profile::s_sea` (level 0, uncaptured edges whose target node is a sea node): the arc position where the centre line crosses F9 ground height `SEA_LEVEL`. It is found from the profile's ground samples (the last sample above 63 is followed by one at or below it), then bisected 8 times between the two samples (an inverse warp plus F9 shape height per step; a few microseconds, once per such edge). Every other edge has `s_sea = infinity`. It is carried to the column search in `Chan::s_sea`, set in `make_seg`.
- **Ramp.** `e = smoothstep(s, s_sea - estuary_ramp * w, s_sea)` with `s` the profile arc of the column's nearest centre-line point and `w` the unwidened half width (flux based). Half width `w_e = lerp(e, w, min(estuary_width * w, max(estuary_cap, w)))`; depth `depth(flux) * (1 + (estuary_depth - 1) * e)` (`Best::est` carries `e`). Past the shoreline `e = 1`. Defaults: `estuary_width` 3.0, `estuary_cap` 40, `estuary_ramp` 12 half widths, `estuary_depth` 1.5; all four are in the params hash.
- **Corridor.** The channel's gather reach (`Chan::reach`) uses `max(w, estuary_cap)` for these edges and the level 0 gather radius uses `max(width_cap[0], estuary_cap)`. A column reports the widened half width as `river_half_width`, so the corridor definition of the outside-corridor gate (`river_distance < bank + 2`, `bank = 2.4 * river_half_width`) already includes the widened mouth and is unchanged; `tests/rivers_metrics.rs::estuary_columns_stay_inside_the_corridor` checks it on an estuary window. Tributary capture sees the wider corridor through `nearest_active`.
- **Water level.** Unchanged: the ground-following profile already reaches 63 at the shoreline (largest centre-line step 0.89 and mostly < 0.3 over 14 mouths); no extra cone was needed.
- **Metric.** G10 (`tests/common/continuity.rs`, doc comment of `G10`): mouth = shoreline sample of a traced L0 sea edge in the window (first F9 ground <= 63 after land), surface step along the centre-line columns over `max(16, 8 hw)` blocks up to the shoreline (<= 1), no dry centre-line column, width = contiguous wet channel columns (river water, or height < 63, with `river_distance < river_half_width`, level 0) along the perpendicular, ratio = width at the last land sample / width `8 hw` upstream (>= 1.5), narrowing = ratio < 1 or any 1-hw step toward the sea losing more than 2 columns.
- Window note: the 4096 spawn window holds no L0 shoreline (the 4 L0 sea edges end outside it), so G10 is measured on 2048 windows around 14 mouths of seeds 42069/12345/0 (NOTES.md).

## 13. Phase 2 fix: lake level capped at the real rim, capture on the un-widened bank (`HYDRO_VERSION = 3`)

- Lake water level (`raw_water`, hence `water()`, edge profile ends, `lake_nodes`, junction water): `min(bed + (spill_elev - elev) * frac, rim)` where `rim` is the lowest F9 ground over 16 fixed points on the disk edge (radius R) and 16 on the outer bank edge (`lake_bank * R`), computed once per lake node (`lake_rim_ground`, cached in `H_RIM`). The lattice `spill_elev` still orders the network (keys, edge directions); only the surface changes. Terminal and promoted lakes no longer float above flat ground, so no lip and no perch flips around them.
- `compute_capture`: a tributary's capture reach uses the parent's bank before estuary widening (`bank * half_width(level, flux)`), so connectors into an estuary start at a normal distance.
- Lake pull in the blend (`blended_water`): a lake alternative pulls neighbouring channel water down at `0.5 * blend_slope` per level block instead of `blend_slope`. A lake disk is measured in level coordinates, which the warp stretches against the world, so the full slope gave a 1.010 world step (2 primary same-level pairs above 1) where an incoming channel (water 247.40) meets the lower lake (246.25); at half slope the lake window primary maximum is 0.976 again (p2 value). Not a `HydroParams` field (the params hash is unaffected by it).
- G9 refined (`tests/common/continuity.rs`): `Metrics::g9` counts a tributary sample only if `d < bank` AND the tributary flows within 30 degrees (either way, `|cos| >= cos 30`) of its parent (tangents of the traced polylines over +-2 samples, at the sample and at the parent's nearest point; a lake parent, an untraced parent or a degenerate tangent count as parallel). `Metrics::g9_old` is the plain `d < bank` metric, kept and printed as "G9 old (d<bank)"; `g9_no_parallel_creeks` asserts both on the three gate windows. Reason: in the estuary window (8900,-600,2048, seed 42069) the L2 edge (112,-5)->(111,-6) joins the L0 estuary (hw 23.9, bank 57.4 level blocks, about 97 world blocks) at a T, about 76 degrees to the parent's flow (L2 heading (-102,+3), L0 flow (-17,-61)). The old metric counted the 103-block approach across the widened bank band as one parallel creek; a creek that must reach the centre line crosses that band whatever its direction. With the fix its connector is about 48 world blocks (was about 118); the new metric has 0 runs, the old one still 1 run of 103 blocks. `g9_estuary_window_has_no_parallel_creeks` (hydro_continuity) pins the new metric at 0 long runs on that window.

## 14. Carve depth by slope: stream-power incision and knickpoints (`HYDRO_VERSION = 5`)

**Problem (measured on seed 42069, 4096 mountain window at (-2048, 2048), wet river centre
columns).** The water of an edge was the slope-limited envelope of section 8: where the ground
fell faster than `water_slope` (about one block per column) the backward recurrence
`back_k = min(G_k, back_{k+1} + allow_k)` held the water far below the ground upstream of the drop,
and the column step cut the channel and its bank down to it. Uncarved ground minus water on
reaches with ground slope > 1.5: p50 98, p95 307, max 517 blocks, a slot canyon about one bank wide
(built world: Pumpkin's carver takes hydro's height and water and adds only about 4 blocks,
`INCISE` 3 plus even-y layering; F9's own valleys give the ordinary valley sides, p95 18-48 blocks
of rise 6-12 blocks from the river). Moderate slopes were barely incised (p50 0.1-0.3).

**Model.** Detachment-limited bedrock incision follows the stream-power law (Howard and Kerby
1983; Whipple and Tucker 1999), `E = K A^m S^n` with `A` the drainage area, `S` the channel slope,
`m / n` about 0.5. Incision is bounded by the relief above base level: near sea level a river is
transport-limited and alluvial (wide, shallow, aggrading floodplain). On reaches steeper than
incision keeps up with, the bed does not cut a slot; it steps down at knickpoints (waterfalls,
step-pool cascades) with a short notch (Whipple, Hancock and Anderson 2000 on knickpoint
retreat; Montgomery and Buffington 1997 on step-pool channels). Here this becomes a depth, not a
rate: the water of a river sits `D` below the uncarved ground,

```
D = incise_max * carve_scale(S, z, flux)
carve_scale = hump(S / incise_slope_peak) * base(z) * area(flux)
hump(x)  = ((1 - c) 3x + c x^3) / (2 + x^3),   c = incise_steep        (0 at x=0, 1 - 2c/3 at x=1, -> c)
base(z)  = smoothstep(z, 0, incise_base_ramp),  z = ground height above sea
area(f)  = min(1, sqrt(f / incise_flux_ref))                            (A^m, m = 0.5, flux as A)
```

`hump` rises linearly from flat ground (`n = 1`), peaks near `incise_slope_peak` and falls to the
steep floor `c` (rational, so the function is bit-identical on every platform: only `*`, `/` and
`sqrt`). Curve at `z >= 48`, `flux >= 16` (D in blocks, `incise_max = 24`):

| S (blocks/block) | 0 | 0.05 | 0.15 | 0.3 | 0.5 | 0.75 | 1.0 | 1.5 | 2.5 | 6 |
|---|---|---|---|---|---|---|---|---|---|---|
| carve_scale | 0 | 0.21 | 0.61 | 0.90 | 0.75 | 0.49 | 0.36 | 0.25 | 0.19 | 0.16 |
| D | 0 | 5.1 | 14.6 | 21.6 | 17.9 | 11.9 | 8.6 | 6.0 | 4.5 | 3.8 |

**Profile (`compute_profile`, `Profile`).** `S_k` is the ground's fall per world column around
sample `k`: per interval `water_slope * max(0, G_n - G_{n+1}) / allow_n` (the same world metric as
the allowance of section 11), averaged over the intervals `k-2 ..= k+1`. `flux` is the edge's own
(`flux(a) * share`). The incision ceiling is `u_k = G_k - D_k`. The water is then built
**forward** (no backward envelope):

* `f_0 = u_0`. In interval `n` the ceiling falls at `sigma = (u_n - u_{n+1}) / ds` and the water may
  fall at `alpha = allow_n / ds` (level blocks).
* `sigma <= alpha`: `f_{n+1} = min(f_n, u_{n+1})`, linear between samples (as before; with `D = 0` this
  is exactly the old envelope on such ground).
* `sigma > alpha`: the water falls at `alpha` and, each time it meets the ceiling, drops
  `knick_lag` at a **knickpoint**: positions `x_j = (g0 + j lag) / (sigma - alpha)`, `g0 = u_n - f_n`,
  `j = 0, 1, ...`, so the water never lies more than `lag` below the ceiling. `Profile::kc` holds
  the cumulative knickpoint drop at each sample; the positions are closed-form, a lookup is O(1).
* Edge water: `P(s) = min(L(s), max(wb, f(s), wa - A(s) - K(s)))`, `K` the cumulative knickpoint
  drop; `L` is the node-to-node interpolation that takes each knickpoint whole and spreads the rest
  of `wa - wb` over `A` (if the knickpoints exceed `wa - wb` they are scaled down). `P(0) = wa`,
  `P(len) = wb`, non-increasing, continuous slope within the allowance, steps only at knickpoints.
* Trench bound: on any reach the water is within `D + lag` of the ceiling `G`, except where it holds
  level behind a rise of the ground downstream (pits, unchanged limit).

**Falls (columns).** A column whose arc lies in the band `[s_k, s_k + knick_gap * water_slope /
alpha)` below a knickpoint where `P` really steps down (> 0.5) is dry (`ColumnDebug::knick`, treated
like a perched column: no water, no cross-section); the band reaches into the next interval. One
world column changes the arc by at most `water_slope / alpha`, so with `knick_gap = 1.5` no two wet
four-neighbours straddle a fall, and the centre line is dry for at most 1.5 blocks (G7 allows 2).
Pumpkin's `waterfall_lips` turns such a gap above a jump of `FALL_MIN` or more into a waterfall
(the knickpoint drop `knick_lag = 8` keeps the jump at 6 or more after even flooring).

**Blend (section 10) changes.** (1) A column is also dry when an alternative channel that pulls it
(term below the own level plus `lag`) has the column's nearest point in its knickpoint band (a
knickpoint at a node is seen by the neighbouring edges). (2) The dry band of the gather reach also
applies at the `blend_reach` cut-off (`score > blend_reach - blend_band`): with water no longer lagging
in trenches, a creek high on a valley side met a big pull there. (3) `blend_step` 1.5 -> 1.0, so a
pull that stops without a dry band adds at most 1.0 to a channel step of up to `water_slope`.
(4) Symmetric lift (creeks, level 2, not lakes, only): a river of a smaller level number holds the column up to
`W_parent - blend_slope * score`, so a tributary running beside its parent before the junction
never sits below it (uncapped: a lift capped at the ground follows the rough ground and leaves
steps; water above the pre-channel ground is deeper water, the bank step keeps the banks at or
below `W + 0.5`, and the perch rule still dries a column far below it); the lift has the same dry
band as the pull where it stops at the reach or at `blend_reach`.

**Constants** (`HydroParams`, all in `hydro_params_hash` in this order after `estuary_depth`):
`incise_max` 24, `incise_slope_peak` 0.3, `incise_steep` 0.15, `incise_base_ramp` 48,
`incise_flux_ref` 16, `knick_lag` 8, `knick_gap` 1.5; changed: `blend_step` 1.0 (was 1.5).

**Measured (same window, after formula 11):** ground slope > 1.5: depth p50 5.0, p95 14.4, max 39
(was 98 / 307 / 394); slope 1-1.5: 5.2 / 15.1 / 34 (was 37 / 207 / 517); overall p95 22.7, max 73
(was 133 / 517). Median depth by slope 0..0.05 / 0.15..0.3 / 0.3..0.5 / 0.75..1 / >1.5:
1.7 / 5.0 / 6.8 / 6.0 / 5.0. Fixtures (`tests/shapes_gates.rs::carve_depth_is_a_hump_of_slope`):
steep creek (1600, 4140) p50 4.4 p95 10.4; moderate river (290, 1096) p50 10.6; floodplain
(-3530, 2104) p95 0.0. G8 on the gate windows: all pairs `|dW| <= 2` (max 1.28), primary max 0.992.
Remaining limit: pits along an edge (ground rising downstream) still hold the water low for the
rest of the edge (low-slope p95 24-30, max 73 in the mountain window).

## 15. Mouths on the server's sea line (`HYDRO_VERSION = 6`)

`s_sea` (and so `mouths_in_rect` and the clip of every uncaptured sea-ending edge) splits land from
sea at F9 height `SHORE_LEVEL = SEA_LEVEL - 1 = 62` (land `>= 62`, sea `< 62`) instead of
`SEA_LEVEL` (land `> 63`). Pumpkin's sea is natural top `< 62` and it plans no sea column, so a
mouth clipped at 63 stopped on the dry 62-high beach shelf of flat coasts, up to ~160 blocks short
of the water, and Pumpkin's delta side threads (unsigned distance to the clipped segment) closed
into a ring around the end cap (gallery 2026-12-07, stills 11-13, world seed
1375076194846733617). Only the seven comparisons of the `s_sea` block change; node and graph
tests (`elev <= SEA_LEVEL`) are unchanged. Steep coasts, where 62 and 63 cross at the same
place, do not move.

**Measured** (world seed 1375076194846733617, `mouths_in_rect` over [-6144, 6144]^2): 64 -> 65
mouths, all 65 with F9 `>= 62` two blocks landward and `< 62` two blocks seaward (v5: 0 of 64,
every mouth sat on 63); mouths moved p50 31, p90 101, max 168 blocks seaward. Still 12's main
mouth (2028.3, 4817.3) -> (1883.5, 4805.5). Gate: `tests/hydro_gates.rs::gate7_mouths_on_the_server_sea_line`
(both seeds). `HYDRO_GOLDEN_HASH` is unchanged: the gate-2 grid has no mouth. The G10 window tests
`hydro_continuity::g10_estuaries` and `rivers_metrics::g10_estuaries_open_and_widen`, which found
no mouth in their windows at v5, pass again.

