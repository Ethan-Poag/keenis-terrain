// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ethan Poag. Clean-room spillway/DAG drainage layer over Formula 9.
//! `KeenisHydro`: rivers and lakes as a layer over Formula 9 (see `docs/HYDRO.md`).
//!
//! `HydroColumn = KeenisHydro::sample_column(x, z)` first takes the Formula 9 column verbatim,
//! then looks for hydro channels near it. The channels live on F9's own lattice nodes (same
//! positions, same routing elevations, read through `field::hooks`) and are located in exactly
//! the coordinates F9's `carve()` uses for each level, so a hydro channel that is also an F9
//! stream runs down the middle of the F9 valley. Where no channel and no mountain gully applies,
//! the F9 column is returned bit for bit; otherwise only `base.height` changes.
//!
//! # Network (per level, `f64`, integer tie-breaks)
//! - `spill_info`: elevation-only; sea nodes and nodes with a lower neighbour spill at their own
//!   elevation, a local minimum above sea runs a bounded 9x9 priority flood to find its rim and
//!   becomes a lake (or a terminal lake if the rise is too big or no exit is in the window).
//! - `key` = `(spill_elev, hop_dist, elev, i, j)`, a strict total order. An edge `u -> v` needs
//!   `key(v) < key(u)`, so the network has no cycles whatever the call or cache order.
//! - `down_pair`: the neighbours below `u` in key order are ranked by F9's own drop expression, so
//!   among ordinary nodes the primary equals F9's `down()`. Levels 0 and 1 may split into a second
//!   (anabranch / delta) channel with a flow share.
//! - `flux`: 1 plus the tapered, share-weighted flux of the neighbours that drain into the node,
//!   at most `max_flux_hops` hops upstream.
//! - `water`: the node's water level, closed downstream (`water(u) >= water(v)` on every edge)
//!   with an iterative walk, so there is never uphill water.
//! - Channels: one segment per node (plus a side table for split secondaries) and a disk per lake.
//!
//! # Column
//! A 3x3 search (5x5 where the gully damping reach needs it) per level in each level's warped
//! coordinates picks the channel with the smallest `d - half_width`. Inside its bank the rock
//! detail is damped and the cross-section carved (cut inside `w_half`, bank ramp out to
//! `bank * w_half`); on mountain slopes an analytic gully term is added, damped near channels.
//! Channel shaping only applies where F9 is at or above sea level.
//!
//! # Versioning
//! [`HYDRO_VERSION`], [`HydroParams`] and [`hydro_params_hash`] / [`EXPECTED_HYDRO_PARAMS_HASH`]
//! pin every constant; Formula 9's own hash is not touched.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::cast_lossless,
    clippy::cast_possible_wrap,
    clippy::float_cmp,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::suboptimal_flops,
    clippy::too_many_lines,
    clippy::too_many_arguments,
    clippy::struct_excessive_bools
)]

use crate::field::hooks::{self, HkNode};
use crate::field::{Column, KeenisField, Params, SEA_LEVEL};
use std::cell::{Cell, RefCell};
use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap as StdHashMap};
use std::hash::{BuildHasherDefault, Hash, Hasher};
use std::rc::Rc;
use std::sync::{Arc, Mutex, PoisonError};

/// Version of the hydro layer (the formulas below plus the meaning of [`HydroParams`]).
pub const HYDRO_VERSION: u32 = 4;
/// Minimum world-space distance (blocks) from the sea (`height < SEA_LEVEL`) for a non-spring
/// river head.
pub const HEAD_MIN_SEA_DIST: f64 = 64.0;
/// Minimum elevation (blocks) for a non-spring river head (`SEA_LEVEL + 4`).
pub const HEAD_MIN_ELEV: f64 = SEA_LEVEL + 4.0;
/// `river_water_y` of a column with no river or lake water on it.
pub const NO_WATER: f32 = f32::NAN;
/// `river_level` of a column with no channel in the search.
pub const NO_LEVEL: u8 = u8::MAX;

/// [`hydro_params_hash`] of the default parameters at [`HYDRO_VERSION`] 4. Pinned by a test.
pub const EXPECTED_HYDRO_PARAMS_HASH: u64 = 0x7919_8fb1_e893_4af2;

/// Every hydro constant. Field names follow `docs/HYDRO.md`; `[a, b, c]` arrays are indexed by
/// level 0..=2.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct HydroParams {
    /// Half-size of the spill flood window in lattice steps (4 = 9x9). At most 8.
    pub spill_radius: i32,
    /// A lake whose rim is more than this above its floor becomes a terminal lake.
    pub max_lake_rise: f64,
    /// Terminal lake surface above its floor when a rim was found but too high.
    pub terminal_rise: f64,
    /// Terminal lake surface above its floor when the window holds no exit.
    pub no_rim_rise: f64,
    /// Upstream hops summed by `flux`.
    pub max_flux_hops: u8,
    /// Per-hop flux taper.
    pub flux_taper: f64,
    /// Minimum segment flux for a channel of level 0, 1, 2 to be active.
    pub active_flux: [f64; 3],
    /// Split: a node whose spill elevation is below `SEA_LEVEL + margin` is near the coast.
    pub split_coast_margin: f64,
    /// Split: the best drop is "low slope" below `low_slope * spacing`.
    pub split_low_slope: f64,
    /// Split: second drop must reach this fraction of the best (near coast, inland).
    pub split_nearly_equal: (f64, f64),
    /// Split probability (near coast, low slope inland).
    pub split_prob: (f64, f64),
    /// Clamp of the primary's flow share.
    pub split_share: (f64, f64),
    /// River half width `base + k * sqrt(flux)`, capped per level.
    pub width_base: f64,
    pub width_k: f64,
    pub width_cap: [f64; 3],
    /// Channel depth `base + k * sqrt(flux)`, at most `max`.
    pub depth_base: f64,
    pub depth_k: f64,
    pub depth_max: f64,
    /// Bank width as a multiple of the half width.
    pub bank: f64,
    /// Lake radius `base + k * sqrt(flux)`, capped per level.
    pub lake_radius_base: f64,
    pub lake_radius_k: f64,
    pub lake_radius_cap: [f64; 3],
    /// Lake bank width as a multiple of its radius.
    pub lake_bank: f64,
    /// Gullies need `mountain > gully_mountain_min` and a height above sea plus `gully_min_above_sea`.
    pub gully_mountain_min: f64,
    pub gully_min_above_sea: f64,
    /// Wavelength (blocks) of the gully noise and gully depth scale.
    pub gully_wavelength: f64,
    pub gully_amp: f64,
    /// Noise gradient magnitudes between which gullies fade in.
    pub gully_grad_lo: f64,
    pub gully_grad_hi: f64,
    /// Gullies fade out within this distance (inner, outer) of an active channel.
    pub gully_damp: (f64, f64),
    /// Gully wave phase coefficients (x, z, noise value).
    pub gully_wave: (f64, f64, f64),
    /// Rock detail is fully damped inside `rock_damp_inner * w_half`.
    pub rock_damp_inner: f64,
    /// Bank profile: rise above the water at the channel edge, and the extra rise at the bank.
    pub bank_rise: (f64, f64),
    /// Hard cap on the nodes of one water-closure walk.
    pub walk_cap: u32,
    /// A channel is perched (no water, no bank shaping) where the column height before the
    /// channel step is below `water - depth - perch_tol`.
    pub perch_tol: f64,
    /// Phase 2: arc spacing (blocks) of the ground samples of an edge's profile, per level.
    pub profile_step: [f64; 3],
    /// Phase 2: largest water drop per block of the slope-limited ground envelope.
    pub water_slope: f64,
    /// Phase 2: how far above the lowest ground of an incoming edge a node's level may sit.
    pub pond_tol: f64,
    /// Phase 2 step 2: spacing (blocks, level coordinates) of the tributary-capture samples.
    pub capture_step: f64,
    /// Phase 2 step 2: an edge is also captured when its centre line comes within this multiple
    /// of the level's narrowest active half width of the parent's bank (0: bank only).
    pub capture_margin: f64,
    /// Phase 2 r2: another channel within `blend_reach` of a column's own channel edge pulls the
    /// column's water down to its own water plus `blend_slope` per block outside its channel, so
    /// neighbouring columns of different channels never differ by more than about
    /// `1 + blend_slope`.
    pub blend_reach: f64,
    pub blend_slope: f64,
    /// A column within `blend_band` blocks of another channel's gather reach that this channel
    /// would pull down by more than `blend_step` stays dry.
    pub blend_band: f64,
    pub blend_step: f64,
    /// Phase 2 step 3 (estuaries): a level 0 channel that ends in the sea widens from its normal
    /// half width over `estuary_ramp` half widths upstream of its shoreline (smoothstep) to
    /// `estuary_width` times that at the shoreline and beyond (never above `estuary_cap` blocks
    /// unless the channel is already wider), and deepens to `estuary_depth` times its depth.
    pub estuary_width: f64,
    pub estuary_cap: f64,
    pub estuary_ramp: f64,
    pub estuary_depth: f64,
}

impl Default for HydroParams {
    fn default() -> Self {
        Self {
            spill_radius: 4,
            max_lake_rise: 28.0,
            terminal_rise: 10.0,
            no_rim_rise: 8.0,
            max_flux_hops: 10,
            flux_taper: 0.92,
            active_flux: [0.0, 1.5, 2.2],
            split_coast_margin: 48.0,
            split_low_slope: 0.035,
            split_nearly_equal: (0.40, 0.58),
            split_prob: (0.70, 0.35),
            split_share: (0.55, 0.78),
            width_base: 2.8,
            width_k: 4.0,
            width_cap: [26.0, 26.0, 12.0],
            depth_base: 1.6,
            depth_k: 0.85,
            depth_max: 6.5,
            bank: 2.4,
            lake_radius_base: 45.0,
            lake_radius_k: 30.0,
            lake_radius_cap: [140.0, 60.0, 18.0],
            lake_bank: 1.6,
            gully_mountain_min: 0.04,
            gully_min_above_sea: 10.0,
            gully_wavelength: 280.0,
            gully_amp: 20.0,
            gully_grad_lo: 0.05,
            gully_grad_hi: 0.6,
            gully_damp: (40.0, 180.0),
            gully_wave: (1.6, 1.1, 1.2),
            rock_damp_inner: 0.8,
            bank_rise: (0.5, 8.0),
            walk_cap: 4096,
            perch_tol: 2.0,
            profile_step: [48.0, 16.0, 48.0],
            water_slope: 0.97,
            pond_tol: 1.5,
            capture_step: 24.0,
            capture_margin: 1.0,
            blend_reach: 40.0,
            blend_slope: 0.8,
            blend_band: 2.5,
            blend_step: 1.5,
            estuary_width: 3.0,
            estuary_cap: 40.0,
            estuary_ramp: 12.0,
            estuary_depth: 1.5,
        }
    }
}

const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

#[inline]
fn fnv(hash: &mut u64, bytes: &[u8]) {
    for b in bytes {
        *hash ^= u64::from(*b);
        *hash = hash.wrapping_mul(FNV_PRIME);
    }
}

#[inline]
fn fnv_f(h: &mut u64, v: f64) {
    fnv(h, &v.to_bits().to_le_bytes());
}

/// Stable FNV-1a over [`HYDRO_VERSION`] and every parameter, in declaration order (floats by
/// bit pattern, integers little-endian). Never contains the seed.
#[must_use]
pub fn hydro_params_hash(p: &HydroParams) -> u64 {
    let mut h = FNV_OFFSET;
    fnv(&mut h, &HYDRO_VERSION.to_le_bytes());
    fnv(&mut h, &p.spill_radius.to_le_bytes());
    fnv_f(&mut h, p.max_lake_rise);
    fnv_f(&mut h, p.terminal_rise);
    fnv_f(&mut h, p.no_rim_rise);
    fnv(&mut h, &[p.max_flux_hops]);
    fnv_f(&mut h, p.flux_taper);
    p.active_flux.iter().for_each(|&v| fnv_f(&mut h, v));
    fnv_f(&mut h, p.split_coast_margin);
    fnv_f(&mut h, p.split_low_slope);
    fnv_f(&mut h, p.split_nearly_equal.0);
    fnv_f(&mut h, p.split_nearly_equal.1);
    fnv_f(&mut h, p.split_prob.0);
    fnv_f(&mut h, p.split_prob.1);
    fnv_f(&mut h, p.split_share.0);
    fnv_f(&mut h, p.split_share.1);
    fnv_f(&mut h, p.width_base);
    fnv_f(&mut h, p.width_k);
    p.width_cap.iter().for_each(|&v| fnv_f(&mut h, v));
    fnv_f(&mut h, p.depth_base);
    fnv_f(&mut h, p.depth_k);
    fnv_f(&mut h, p.depth_max);
    fnv_f(&mut h, p.bank);
    fnv_f(&mut h, p.lake_radius_base);
    fnv_f(&mut h, p.lake_radius_k);
    p.lake_radius_cap.iter().for_each(|&v| fnv_f(&mut h, v));
    fnv_f(&mut h, p.lake_bank);
    fnv_f(&mut h, p.gully_mountain_min);
    fnv_f(&mut h, p.gully_min_above_sea);
    fnv_f(&mut h, p.gully_wavelength);
    fnv_f(&mut h, p.gully_amp);
    fnv_f(&mut h, p.gully_grad_lo);
    fnv_f(&mut h, p.gully_grad_hi);
    fnv_f(&mut h, p.gully_damp.0);
    fnv_f(&mut h, p.gully_damp.1);
    fnv_f(&mut h, p.gully_wave.0);
    fnv_f(&mut h, p.gully_wave.1);
    fnv_f(&mut h, p.gully_wave.2);
    fnv_f(&mut h, p.rock_damp_inner);
    fnv_f(&mut h, p.bank_rise.0);
    fnv_f(&mut h, p.bank_rise.1);
    fnv(&mut h, &p.walk_cap.to_le_bytes());
    fnv_f(&mut h, p.perch_tol);
    p.profile_step.iter().for_each(|&v| fnv_f(&mut h, v));
    fnv_f(&mut h, p.water_slope);
    fnv_f(&mut h, p.pond_tol);
    fnv_f(&mut h, p.capture_step);
    fnv_f(&mut h, p.capture_margin);
    fnv_f(&mut h, p.blend_reach);
    fnv_f(&mut h, p.blend_slope);
    fnv_f(&mut h, p.blend_band);
    fnv_f(&mut h, p.blend_step);
    fnv_f(&mut h, p.estuary_width);
    fnv_f(&mut h, p.estuary_cap);
    fnv_f(&mut h, p.estuary_ramp);
    fnv_f(&mut h, p.estuary_depth);
    h
}

/// [`hydro_params_hash`] of the default parameters.
#[must_use]
pub fn default_hydro_params_hash() -> u64 {
    hydro_params_hash(&HydroParams::default())
}

/// One column of the hydro layer: the Formula 9 column (only `height` may differ) and the
/// river/lake channel the column was matched to.
#[derive(Clone, Copy, Debug)]
pub struct HydroColumn {
    /// F9 column; only `height` differs, and only in corridors and on gullies.
    pub base: Column,
    /// River/lake water surface, or [`NO_WATER`] (NaN) if none. Always `>= SEA_LEVEL` when present.
    pub river_water_y: f32,
    pub river_is_lake: bool,
    /// On a delta/anabranch secondary channel.
    pub river_is_split: bool,
    /// Flux of the chosen channel at this column; 0 when none.
    pub river_flux: f32,
    /// Half width (lakes: radius) of the chosen channel; 0 when none.
    pub river_half_width: f32,
    /// Distance to the chosen channel's centre line (lakes: centre); `INFINITY` if none in reach.
    pub river_distance: f32,
    /// 0..=2, or [`NO_LEVEL`] if none.
    pub river_level: u8,
}

impl HydroColumn {
    /// Whether river or lake water sits on this column.
    #[must_use]
    #[inline]
    pub fn has_water(&self) -> bool {
        !self.river_water_y.is_nan()
    }

    /// Every output as raw bits, for hashing and bit-exact comparison: the nine F9 fields, then
    /// water y, flags (bit 0 lake, bit 1 split), flux, half width, distance, level.
    #[must_use]
    pub fn to_bits(&self) -> [u32; 15] {
        let b = &self.base;
        [
            b.height.to_bits(),
            b.continents.to_bits(),
            b.erosion.to_bits(),
            b.ridges.to_bits(),
            b.mountain.to_bits(),
            b.coast.to_bits(),
            b.river_distance.to_bits(),
            b.river_bed.to_bits(),
            b.valley_position.to_bits(),
            self.river_water_y.to_bits(),
            u32::from(self.river_is_lake) | (u32::from(self.river_is_split) << 1),
            self.river_flux.to_bits(),
            self.river_half_width.to_bits(),
            self.river_distance.to_bits(),
            u32::from(self.river_level),
        ]
    }
}

// ---------------------------------------------------------------------------------------------
// Caches
// ---------------------------------------------------------------------------------------------

/// Multiply-rotate hasher for the per-thread caches: small integer keys, not attacker controlled.
#[derive(Default, Clone, Copy)]
struct FastHasher(u64);

impl Hasher for FastHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.write_u64(u64::from(b));
        }
    }
    #[inline]
    fn write_u8(&mut self, n: u8) {
        self.write_u64(u64::from(n));
    }
    #[inline]
    fn write_u32(&mut self, n: u32) {
        self.write_u64(u64::from(n));
    }
    #[inline]
    fn write_u64(&mut self, n: u64) {
        self.0 = (self.0.rotate_left(5) ^ n).wrapping_mul(0x51_7c_c1_b7_27_22_0a_95);
    }
}

type HashMap<K, V> = StdHashMap<K, V, BuildHasherDefault<FastHasher>>;
type Cache<K, V> = RefCell<HashMap<K, V>>;

/// Cache key of a lattice node: hydro id, level, i, j.
type GridKey = (u64, u8, i32, i32);

/// Last solution of a walk's inverse warp: shape point and the level point it solved.
type UnwarpPrev = Option<((f64, f64), (f64, f64))>;

/// Cache key of an edge profile: hydro id, level, source node, split secondary.
type ProfKey = (u64, u8, i32, i32, bool);

/// Ground profile of one edge (see `docs/HYDRO.md`, phases 2 and 3): the slope-limited envelope `f`
/// of the pre-channel ground under the drawn centre line, sampled at `f.len() - 1` equal arc
/// steps, and the lowest ground sample.
struct Profile {
    /// Drawn length in level coordinates: the straight edge, or for a captured edge the
    /// truncated part plus the connector to the junction.
    len: f64,
    f: Vec<f32>,
    /// Cumulative water drop allowed from the start to each sample (see `compute_profile`).
    a: Vec<f32>,
    /// Total allowed drop of the edge.
    a_tot: f64,
    gmin: f64,
    /// Arc position (level blocks) where the centre line of a level 0 edge that ends in the sea
    /// crosses F9 ground height `SEA_LEVEL` (the shoreline); infinity for every other edge.
    s_sea: f64,
}

impl Profile {
    fn bytes(&self) -> usize {
        std::mem::size_of::<Self>() + (self.f.capacity() + self.a.capacity()) * 4 + 48
    }

    /// Envelope value at `t` (linear between samples).
    fn f_at(&self, t: f64) -> f64 {
        let k = self.f.len() - 1;
        let pos = t.clamp(0.0, 1.0) * k as f64;
        let i = (pos.floor() as usize).min(k.saturating_sub(1));
        let fr = pos - i as f64;
        let (a, b) = (f64::from(self.f[i]), f64::from(self.f[(i + 1).min(k)]));
        // `a >= b`; the clamp keeps the result exactly monotone across sample boundaries.
        (a + (b - a) * fr).clamp(b, a)
    }

    /// Cumulative allowed drop at `t` (linear between samples).
    fn a_at(&self, t: f64) -> f64 {
        let k = self.a.len() - 1;
        let pos = t.clamp(0.0, 1.0) * k as f64;
        let i = (pos.floor() as usize).min(k.saturating_sub(1));
        let fr = pos - i as f64;
        let (a, b) = (f64::from(self.a[i]), f64::from(self.a[(i + 1).min(k)]));
        a + (b - a) * fr
    }

    /// The water level of an edge from level `wa` to `wb` (`wb <= wa`) at arc position `s`:
    /// `min(lerp(A(s) / A(S), wa, wb), max(wb, f(s), wa - A(s)))`, `A` the cumulative allowed drop.
    fn water(&self, wa: f64, wb: f64, s: f64) -> f64 {
        if s <= 0.0 {
            return wa;
        }
        if s >= self.len {
            return wb;
        }
        let t = s / self.len;
        let at = self.a_at(t);
        let u = if self.a_tot > 0.0 { at / self.a_tot } else { t };
        let lerp = (wa + (wb - wa) * u).clamp(wb, wa);
        let floor = wb.max(self.f_at(t)).max(wa - at);
        lerp.min(floor)
    }
}

/// Step (blocks) of the forward differences of the world-to-level Jacobian in profiles.
const JAC_H: f64 = 0.5;

/// Profile cache cap: entries and bytes (cleared when either is exceeded).
const PROF_CAP: usize = 20_000;
const PROF_BYTES_CAP: usize = 6 << 20;

/// Entries per cache table before it is cleared (values are pure, so this never changes results).
const CACHE_CAP: usize = 200_000;
/// Slots of the direct-mapped integer-coordinate column cache (256 x 256 columns per thread).
const COLS_SLOTS: usize = 65_536;
/// Side of the spill flood's visited grid (radius at most 8).
const MAXW: usize = 17;
/// Points on the lake rim ring whose lowest ground caps the lake water level.
const LAKE_RIM_POINTS: u32 = 16;
/// Direct-mapped candidate-cell slots per thread.
const CELL_SLOTS: usize = 256;
/// Direct-mapped cell slots of the capture / nearest-channel queries per thread.
const CAP_CELL_SLOTS: usize = 128;
/// Entries of the capture table before it is cleared.
const CAP_CAP: usize = 60_000;

thread_local! {
    static H_SPILL: Cache<GridKey, SpillInfo> = RefCell::new(HashMap::default());
    static H_DOWN: Cache<GridKey, DownPair> = RefCell::new(HashMap::default());
    static H_FLUX: Cache<GridKey, f64> = RefCell::new(HashMap::default());
    static H_WATER_OLD: Cache<GridKey, f64> = RefCell::new(HashMap::default());
    static H_WATER: Cache<GridKey, f64> = RefCell::new(HashMap::default());
    static H_RIM: Cache<GridKey, Option<f64>> = RefCell::new(HashMap::default());
    static H_RAW: Cache<GridKey, f64> = RefCell::new(HashMap::default());
    static H_PROF: RefCell<HashMap<ProfKey, Rc<Profile>>> = RefCell::new(HashMap::default());
    static H_PROF_BYTES: Cell<usize> = const { Cell::new(0) };
    static PROFILE_FALLBACKS: Cell<u64> = const { Cell::new(0) };
    static H_SEGS: Cache<GridKey, NodeChans> = RefCell::new(HashMap::default());
    static H_SPLITS: Cache<GridKey, SplitChans> = RefCell::new(HashMap::default());
    static H_SRC: Cache<GridKey, bool> = RefCell::new(HashMap::default());
    static H_CAP: Cache<ProfKey, Option<Capture>> = RefCell::new(HashMap::default());
    static CAPCELLS: RefCell<Vec<CellSlot>> = const { RefCell::new(Vec::new()) };
    static STAT_SAMPLES: Cell<[u64; 8]> = const { Cell::new([0; 8]) };
    static CAPTURE_REJECTS: Cell<u64> = const { Cell::new(0) };
    static H_COLS: RefCell<Vec<ColSlot>> = const { RefCell::new(Vec::new()) };
    static CELLS: RefCell<Vec<CellSlot>> = const { RefCell::new(Vec::new()) };
    static WALK_CAP_HITS: Cell<u64> = const { Cell::new(0) };
}

#[inline]
fn put<K: Eq + Hash, V>(m: &Cache<K, V>, cap: usize, k: K, v: V) {
    let mut m = m.borrow_mut();
    if m.len() > cap {
        m.clear();
    }
    m.insert(k, v);
}

#[inline]
fn get<K: Eq + Hash, V: Copy>(m: &'static std::thread::LocalKey<Cache<K, V>>, k: &K) -> Option<V> {
    m.with(|m| m.borrow().get(k).copied())
}

fn table_stat<K, V>(
    name: &'static str,
    m: &'static std::thread::LocalKey<Cache<K, V>>,
) -> (&'static str, usize, usize) {
    let len = m.with(|m| m.borrow().len());
    (name, len, len * std::mem::size_of::<(K, V)>())
}

// ---------------------------------------------------------------------------------------------
// Network types
// ---------------------------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
struct SpillInfo {
    spill_elev: f64,
    hop_dist: u16,
    is_lake: bool,
    terminal: bool,
}

#[derive(Clone, Copy, Debug)]
struct DownPair {
    primary: Option<(i32, i32)>,
    secondary: Option<(i32, i32)>,
    primary_share: f64,
    /// A land, non-terminal node that found no lower key: treated as a terminal lake.
    promoted: bool,
}

/// Strict total order of the network: water only flows to a smaller key.
#[derive(Clone, Copy, Debug)]
struct Key {
    spill: f64,
    hop: u16,
    elev: f64,
    i: i32,
    j: i32,
}

impl Key {
    #[inline]
    fn cmp(&self, o: &Self) -> Ordering {
        self.spill
            .total_cmp(&o.spill)
            .then(self.hop.cmp(&o.hop))
            .then(self.elev.total_cmp(&o.elev))
            .then(self.i.cmp(&o.i))
            .then(self.j.cmp(&o.j))
    }
}

#[derive(Clone, Copy)]
struct HeapItem {
    fill: f64,
    raw: f64,
    dist: u16,
    i: i32,
    j: i32,
}

impl Ord for HeapItem {
    /// Reversed, so `BinaryHeap` (a max-heap) pops the smallest `(fill, dist, i, j)` first.
    fn cmp(&self, o: &Self) -> Ordering {
        o.fill
            .total_cmp(&self.fill)
            .then_with(|| o.dist.cmp(&self.dist))
            .then_with(|| o.i.cmp(&self.i))
            .then_with(|| o.j.cmp(&self.j))
    }
}
impl PartialOrd for HeapItem {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}
impl PartialEq for HeapItem {
    fn eq(&self, o: &Self) -> bool {
        self.cmp(o) == Ordering::Equal
    }
}
impl Eq for HeapItem {}

/// One channel as the column search sees it: a river segment (`a -> b`) or a lake disk
/// (`a == b`, `radius > 0`), in its level's warped coordinates.
#[derive(Clone, Copy)]
struct Chan {
    ax: f64,
    az: f64,
    bx: f64,
    bz: f64,
    /// Water level at each end.
    wa: f64,
    wb: f64,
    /// Flux at each end.
    fa: f64,
    fb: f64,
    min_x: f64,
    max_x: f64,
    min_z: f64,
    max_z: f64,
    /// Bank reach: the farthest a column can be and still be shaped.
    reach: f64,
    /// Reach of the gully damping distance (the damping upper edge, plus the radius for lakes).
    reach_damp: f64,
    radius: f64,
    lake: bool,
    split: bool,
    /// Source node (level, ei, ej); with `split` it keys the edge profile.
    ei: i32,
    ej: i32,
    /// Arc range of this piece along the edge's drawn polyline (profile arc position `s`).
    s0: f64,
    s1: f64,
    /// 0: the edge, or the truncated part of a captured edge; 1: the connector to the junction.
    piece: u8,
    /// Half width at the end of a connector (tapers from the edge's own width, never wider);
    /// infinity for every other piece.
    wend: f64,
    /// Shoreline arc of the edge profile (`Profile::s_sea`) for estuary widening; infinity if none.
    s_sea: f64,
}

#[derive(Clone, Copy)]
struct NodeChans {
    seg: Option<Chan>,
    /// Connector of a captured primary edge.
    conn: Option<Chan>,
    lake: Option<Chan>,
    has_split: bool,
}

/// The split secondary's channels of a node (side table).
#[derive(Clone, Copy)]
struct SplitChans {
    seg: Chan,
    conn: Option<Chan>,
}

impl NodeChans {
    /// Every channel of the node in a fixed order: primary, its connector, split, its connector,
    /// lake disk.
    #[inline]
    fn all(&self, split: Option<&SplitChans>) -> [Option<Chan>; 5] {
        [
            self.seg,
            self.conn,
            split.map(|s| s.seg),
            split.and_then(|s| s.conn),
            self.lake,
        ]
    }
}

/// `(k, junction in level coordinates, parent level, arc length of the truncated part, total
/// drawn length)` of a capture, for tests.
#[cfg(any(test, feature = "test-support"))]
pub type CaptureAudit = (u32, (f64, f64), u8, f64, f64);

/// Where a captured edge ends: the parent channel it joins and the junction point.
#[derive(Clone, Copy)]
struct Capture {
    /// Index of the first capture sample inside the parent's corridor (0: the edge starts inside
    /// the corridor and is not drawn).
    k: u32,
    /// End of the truncated part (level coordinates).
    cx: f64,
    cz: f64,
    /// The junction in the tributary's level coordinates.
    jx: f64,
    jz: f64,
    /// Arc length of the truncated part and of the whole polyline.
    s1: f64,
    s: f64,
    /// Parent channel: level, source node, split, lake, piece; and the position on it.
    plevel: u8,
    pi: i32,
    pj: i32,
    psplit: bool,
    plake: bool,
    ppiece: u8,
    tp: f64,
}

/// One slot of the direct-mapped column cache. `id == 0` means empty (hydro ids start at 1).
#[derive(Clone, Copy)]
struct ColSlot {
    id: u64,
    xi: i32,
    zi: i32,
    col: HydroColumn,
}

/// Direct-mapped slot of a column: low 8 bits of z and x.
#[inline]
const fn col_slot_index(xi: i32, zi: i32) -> usize {
    (((zi & 255) << 8) | (xi & 255)) as usize
}

/// Result of [`KeenisHydro::nearest_active`].
#[derive(Clone, Copy)]
struct Near {
    d: f64,
    t: f64,
    w_half: f64,
    bank: f64,
    /// Read only by the test-support `nearest_chan`.
    #[cfg_attr(not(any(test, feature = "test-support")), allow(dead_code))]
    flux: f64,
    chan: Chan,
}

struct CellSlot {
    key: GridKey,
    chans: Vec<Chan>,
}

#[inline]
fn seg_dist(px: f64, pz: f64, s: &Chan) -> (f64, f64) {
    let (dx, dz) = (s.bx - s.ax, s.bz - s.az);
    let len2 = dx * dx + dz * dz;
    let t = if len2 > 0.0 {
        (((px - s.ax) * dx + (pz - s.az) * dz) / len2).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let (cx, cz) = (s.ax + t * dx - px, s.az + t * dz - pz);
    #[allow(clippy::imprecise_flops, reason = "plain distance, no overflow risk")]
    let d = (cx * cx + cz * cz).sqrt();
    (d, t)
}

/// Analytic-derivative 2D gradient noise: `(value, d/dx, d/dz)`, same lattice and scale as
/// `gnoise` (range about -1..1).
fn gnoise_deriv(seed: u64, x: f64, z: f64) -> (f64, f64, f64) {
    let xi = x.floor();
    let zi = z.floor();
    let (fx, fz) = (x - xi, z - zi);
    let (i, j) = (xi as i64, zi as i64);
    let grad = |di: i64, dj: i64| -> (f64, f64) {
        let a = hooks::unit(hooks::hash2(seed, i + di, j + dj)) * std::f64::consts::TAU;
        (a.cos(), a.sin())
    };
    let (g00x, g00z) = grad(0, 0);
    let (g10x, g10z) = grad(1, 0);
    let (g01x, g01z) = grad(0, 1);
    let (g11x, g11z) = grad(1, 1);

    let v00 = g00x * fx + g00z * fz;
    let v10 = g10x * (fx - 1.0) + g10z * fz;
    let v01 = g01x * fx + g01z * (fz - 1.0);
    let v11 = g11x * (fx - 1.0) + g11z * (fz - 1.0);

    let u = fx * fx * fx * (fx * (fx * 6.0 - 15.0) + 10.0);
    let du = 30.0 * fx * fx * (fx - 1.0) * (fx - 1.0);
    let v = fz * fz * fz * (fz * (fz * 6.0 - 15.0) + 10.0);
    let dv = 30.0 * fz * fz * (fz - 1.0) * (fz - 1.0);

    let k1 = v10 - v00;
    let k2 = v01 - v00;
    let k3 = v00 - v10 - v01 + v11;

    let val = v00 + k1 * u + k2 * v + k3 * u * v;
    let gx = g00x + (g10x - g00x) * u + (g01x - g00x) * v + (g00x - g10x - g01x + g11x) * u * v;
    let gz = g00z + (g10z - g00z) * u + (g01z - g00z) * v + (g00z - g10z - g01z + g11z) * u * v;

    let dx = gx + du * (k1 + k3 * v);
    let dz = gz + dv * (k2 + k3 * u);
    (1.45 * val, 1.45 * dx, 1.45 * dz)
}

// ---------------------------------------------------------------------------------------------
// KeenisHydro
// ---------------------------------------------------------------------------------------------

/// Per-level constants derived from the field and hydro parameters at construction.
#[derive(Clone, Copy, Debug)]
struct LevelInfo {
    spacing: f64,
    /// Start cells searched around a column's cell: exact for every reach, see `from_field`.
    gather: i32,
    /// Longest connector of a captured edge (level coordinates); longer ones are not captured.
    conn_max: f64,
}

/// Salt base of hydro's own noise (`"HY"`), so it can never collide with F9's salts.
const SALT_BASE: u64 = 0x4859_0000;
/// Split hash salt is `SPLIT_SALT + level`; gully noise salt.
const SPLIT_SALT: u64 = 300;
const GULLY_SALT: u64 = 88;

static NEXT_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
static SHARED: Mutex<Vec<(u64, Arc<KeenisHydro>)>> = Mutex::new(Vec::new());

/// Rivers and lakes over Formula 9. See the module docs and `docs/HYDRO.md`.
pub struct KeenisHydro {
    field: Arc<KeenisField>,
    hp: HydroParams,
    id: u64,
    lv: [LevelInfo; 3],
}

/// The best channel found so far for a column.
#[derive(Clone, Copy)]
struct Best {
    score: f64,
    d: f64,
    w_half: f64,
    bank: f64,
    /// Position along the segment and the node levels at its ends (water is looked up lazily).
    t: f64,
    wa: f64,
    wb: f64,
    ei: i32,
    ej: i32,
    s0: f64,
    s1: f64,
    flux: f64,
    lake: bool,
    split: bool,
    level: u8,
    /// Distance limit of the channel's gather reach (`Chan::reach`).
    lim: f64,
    /// Estuary ramp value in 0..1 (0 outside estuaries).
    est: f64,
}

/// Most channels other than the best one that can pull a column's water level down.
const ALTS: usize = 8;

struct Acc {
    best: Option<Best>,
    /// Distance to the nearest active channel edge for the gully damping.
    nearest: f64,
    /// Channels (including the best one) whose score is below `blend_reach`; the `ALTS` lowest.
    alts: [Option<Best>; ALTS],
}

impl Acc {
    fn push_alt(&mut self, c: Best) {
        let mut worst = 0;
        for (k, a) in self.alts.iter().enumerate() {
            match a {
                None => {
                    self.alts[k] = Some(c);
                    return;
                }
                Some(a) => {
                    if self.alts[worst].is_some_and(|w| a.score > w.score) {
                        worst = k;
                    }
                }
            }
        }
        if self.alts[worst].is_some_and(|w| c.score < w.score) {
            self.alts[worst] = Some(c);
        }
    }
}

impl KeenisHydro {
    /// Hydro over a fresh F9 field and the default parameters.
    #[must_use]
    pub fn new(seed: u64) -> Self {
        Self::with_params(seed, Params::default(), HydroParams::default())
    }

    #[must_use]
    pub fn with_params(seed: u64, p: Params, hp: HydroParams) -> Self {
        Self::from_field(Arc::new(KeenisField::with_params(seed, p)), hp)
    }

    #[must_use]
    pub fn from_field(field: Arc<KeenisField>, hp: HydroParams) -> Self {
        let id = NEXT_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let mut lv = [LevelInfo {
            spacing: 0.0,
            gather: 1,
            conn_max: 0.0,
        }; 3];
        for (l, info) in lv.iter_mut().enumerate() {
            let sp = field.hk_params().level_spacing[l];
            // The farthest any channel of this level can matter: river bank, lake bank, and the
            // gully damping distance (measured to a lake's edge, so radius + damp).
            let widest = if l == 0 {
                hp.width_cap[0].max(hp.estuary_cap)
            } else {
                hp.width_cap[l]
            };
            let river = hp.bank * widest + 1.0;
            let lake = hp.lake_bank * hp.lake_radius_cap[l] + 1.0;
            let damp = hp.gully_damp.1 + hp.lake_radius_cap[l] + 1.0;
            let reach = river.max(lake).max(damp);
            // A captured edge's connector reaches into a parent corridor: at most 1.5 times the
            // widest parent catch distance (river bank or 1.25 lake radius) from the edge.
            let conn_max = if l == 0 {
                0.0
            } else {
                let parent = (0..l)
                    .map(|p| (hp.bank * hp.width_cap[p]).max(1.25 * hp.lake_radius_cap[p]))
                    .fold(0.0, f64::max);
                let narrow = (hp.width_base + hp.width_k * hp.active_flux[l].sqrt())
                    .max(hp.width_base)
                    .min(hp.width_cap[l]);
                1.5 * parent + hp.capture_margin * narrow
            };
            // Nodes sit in [0.1, 0.9] of their cell and edges join 8-neighbours, so a segment
            // starting `g + 1` cells away is at least `(g - 0.9) * sp` from the cell.
            let gather = (((reach + conn_max) / sp + 0.9).ceil() as i32).max(1);
            *info = LevelInfo {
                spacing: sp,
                gather,
                conn_max,
            };
        }
        Self { field, hp, id, lv }
    }

    /// Hydro for a world seed with default parameters, shared by every caller (so all of them
    /// hit the same caches); built on [`KeenisField::shared`].
    #[must_use]
    pub fn shared(seed: u64) -> Arc<Self> {
        let mut v = SHARED.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some((_, h)) = v.iter().find(|(s, _)| *s == seed) {
            return h.clone();
        }
        let h = Arc::new(Self::from_field(
            KeenisField::shared(seed),
            HydroParams::default(),
        ));
        v.push((seed, h.clone()));
        h
    }

    /// The Formula 9 field underneath.
    #[must_use]
    pub fn field(&self) -> &KeenisField {
        &self.field
    }

    #[must_use]
    pub fn params(&self) -> &HydroParams {
        &self.hp
    }

    /// Bytes held by the hydro caches on the calling thread (see [`Self::cache_stats`]).
    #[must_use]
    pub fn cache_bytes() -> usize {
        Self::cache_stats().iter().map(|s| s.2).sum()
    }

    /// `(table, entries, bytes)` of each per-thread hydro cache on the calling thread.
    /// Bytes are `entries * size_of::<(K, V)>()`, a lower bound (`H_COLS`: slots in use times the
    /// slot size; see [`Self::cols_allocated_bytes`] for the whole array).
    #[must_use]
    pub fn cache_stats() -> [(&'static str, usize, usize); 13] {
        let (cells, cell_bytes) = CELLS.with(|c| {
            let c = c.borrow();
            let used = c.iter().filter(|s| s.key.0 != 0).count();
            let bytes = c.len() * std::mem::size_of::<CellSlot>()
                + c.iter()
                    .map(|s| s.chans.capacity() * std::mem::size_of::<Chan>())
                    .sum::<usize>();
            (used, bytes)
        });
        let cols_used = H_COLS.with(|c| c.borrow().iter().filter(|s| s.id != 0).count());
        [
            table_stat("H_SPILL", &H_SPILL),
            table_stat("H_DOWN", &H_DOWN),
            table_stat("H_FLUX", &H_FLUX),
            table_stat("H_WATER_OLD", &H_WATER_OLD),
            table_stat("H_WATER", &H_WATER),
            table_stat("H_RAW", &H_RAW),
            (
                "H_PROF",
                H_PROF.with(|m| m.borrow().len()),
                H_PROF_BYTES.with(Cell::get),
            ),
            table_stat("H_SEGS", &H_SEGS),
            table_stat("H_SPLITS", &H_SPLITS),
            table_stat("H_SRC", &H_SRC),
            table_stat("H_CAP", &H_CAP),
            (
                "H_COLS",
                cols_used,
                cols_used * std::mem::size_of::<ColSlot>(),
            ),
            ("CELLS", cells, cell_bytes),
        ]
    }

    /// Allocated bytes of the direct-mapped column cache on the calling thread (0 until first use).
    #[must_use]
    pub fn cols_allocated_bytes() -> usize {
        H_COLS.with(|c| c.borrow().len() * std::mem::size_of::<ColSlot>())
    }

    #[inline]
    fn hydro_salt(&self, n: u64) -> u64 {
        self.field.hk_salt(SALT_BASE + n)
    }

    #[inline]
    fn node(&self, level: u8, i: i32, j: i32) -> HkNode {
        self.field.hk_node(level, i, j)
    }

    // ----- spill -----------------------------------------------------------------------------

    fn spill_info(&self, level: u8, i: i32, j: i32) -> SpillInfo {
        let key = (self.id, level, i, j);
        if let Some(s) = get(&H_SPILL, &key) {
            return s;
        }
        let s = self.compute_spill(level, i, j);
        H_SPILL.with(|m| put(m, CACHE_CAP, key, s));
        s
    }

    fn compute_spill(&self, level: u8, i: i32, j: i32) -> SpillInfo {
        let hp = &self.hp;
        let c = self.node(level, i, j);
        let plain = SpillInfo {
            spill_elev: c.elev,
            hop_dist: 0,
            is_lake: false,
            terminal: false,
        };
        if c.elev <= SEA_LEVEL {
            return plain;
        }
        for dj in -1..=1 {
            for di in -1..=1 {
                if (di != 0 || dj != 0) && self.node(level, i + di, j + dj).elev < c.elev {
                    return plain;
                }
            }
        }
        // A local minimum above sea: bounded priority flood over the window.
        let r = hp.spill_radius.clamp(1, 8);
        let mut visited = [[false; MAXW]; MAXW];
        let idx = |ni: i32, nj: i32| ((ni - i + r) as usize, (nj - j + r) as usize);
        let mut heap = BinaryHeap::new();
        let (cx, cz) = idx(i, j);
        visited[cx][cz] = true;
        heap.push(HeapItem {
            fill: c.elev,
            raw: c.elev,
            dist: 0,
            i,
            j,
        });
        let mut rim = c.elev;
        let mut found: Option<(f64, u16)> = None;
        while let Some(cur) = heap.pop() {
            rim = rim.max(cur.fill);
            if (cur.i != i || cur.j != j) && cur.raw < c.elev {
                found = Some((rim, cur.dist));
                break;
            }
            if cur.raw <= SEA_LEVEL {
                found = Some((rim.max(SEA_LEVEL), cur.dist));
                break;
            }
            for dj in -1..=1 {
                for di in -1..=1 {
                    let (ni, nj) = (cur.i + di, cur.j + dj);
                    if (ni - i).abs() > r || (nj - j).abs() > r {
                        continue;
                    }
                    let (vx, vz) = idx(ni, nj);
                    if visited[vx][vz] {
                        continue;
                    }
                    visited[vx][vz] = true;
                    let ne = self.node(level, ni, nj).elev;
                    heap.push(HeapItem {
                        fill: ne.max(cur.fill),
                        raw: ne,
                        dist: cur.dist.saturating_add(1),
                        i: ni,
                        j: nj,
                    });
                }
            }
        }
        match found {
            Some((rim, d)) if rim - c.elev <= hp.max_lake_rise => SpillInfo {
                spill_elev: rim,
                hop_dist: d,
                is_lake: true,
                terminal: false,
            },
            Some((rim, _)) => SpillInfo {
                spill_elev: rim.min(c.elev + hp.terminal_rise),
                hop_dist: 0,
                is_lake: true,
                terminal: true,
            },
            None => SpillInfo {
                spill_elev: c.elev + hp.no_rim_rise,
                hop_dist: 0,
                is_lake: true,
                terminal: true,
            },
        }
    }

    // ----- key and down ----------------------------------------------------------------------

    #[cfg(any(test, feature = "test-support"))]
    fn key(&self, level: u8, i: i32, j: i32) -> Key {
        let s = self.spill_info(level, i, j);
        Key {
            spill: s.spill_elev,
            hop: s.hop_dist,
            elev: self.node(level, i, j).elev,
            i,
            j,
        }
    }

    fn down_pair(&self, level: u8, i: i32, j: i32) -> DownPair {
        let gk = (self.id, level, i, j);
        if let Some(d) = get(&H_DOWN, &gk) {
            return d;
        }
        let dp = self.compute_down(level, i, j);
        H_DOWN.with(|m| put(m, CACHE_CAP, gk, dp));
        dp
    }

    fn compute_down(&self, level: u8, i: i32, j: i32) -> DownPair {
        let hp = &self.hp;
        let none = DownPair {
            primary: None,
            secondary: None,
            primary_share: 1.0,
            promoted: false,
        };
        let a = self.node(level, i, j);
        if a.elev <= SEA_LEVEL {
            return none;
        }
        let sa = self.spill_info(level, i, j);
        if sa.terminal {
            return none;
        }
        let ka = Key {
            spill: sa.spill_elev,
            hop: sa.hop_dist,
            elev: a.elev,
            i,
            j,
        };
        let sp = self.lv[level as usize].spacing;
        let mut best: Option<(i32, i32)> = None;
        let mut best_drop = f64::NEG_INFINITY;
        let mut second: Option<(i32, i32)> = None;
        let mut second_drop = f64::NEG_INFINITY;
        for dj in -1..=1 {
            for di in -1..=1 {
                if di == 0 && dj == 0 {
                    continue;
                }
                let (ni, nj) = (i + di, j + dj);
                let n = self.node(level, ni, nj);
                let sn = self.spill_info(level, ni, nj);
                let kn = Key {
                    spill: sn.spill_elev,
                    hop: sn.hop_dist,
                    elev: n.elev,
                    i: ni,
                    j: nj,
                };
                if kn.cmp(&ka) != Ordering::Less {
                    continue;
                }
                // Written exactly like F9's `down()` so ordinary nodes pick the same neighbour.
                #[allow(clippy::imprecise_flops, reason = "bit-identical to F9's drop")]
                let d = ((n.x - a.x).powi(2) + (n.z - a.z).powi(2)).sqrt();
                let drop = (sa.spill_elev - sn.spill_elev) / d * sp;
                if drop > best_drop {
                    second = best;
                    second_drop = best_drop;
                    best = Some((ni, nj));
                    best_drop = drop;
                } else if drop > second_drop {
                    second = Some((ni, nj));
                    second_drop = drop;
                }
            }
        }
        if best.is_none() {
            return DownPair {
                promoted: true,
                ..none
            };
        }
        let mut secondary = None;
        let mut primary_share = 1.0;
        if level <= 1 && second.is_some() && second_drop > 0.0 {
            let near_coast = sa.spill_elev < SEA_LEVEL + hp.split_coast_margin;
            let low_slope = best_drop < hp.split_low_slope * sp;
            let ne = if near_coast {
                hp.split_nearly_equal.0
            } else {
                hp.split_nearly_equal.1
            };
            let nearly_equal = second_drop >= best_drop * ne;
            let h = hooks::unit(hooks::hash2(
                self.hydro_salt(SPLIT_SALT + u64::from(level)),
                i64::from(i),
                i64::from(j),
            ));
            let prob = if near_coast {
                hp.split_prob.0
            } else if low_slope {
                hp.split_prob.1
            } else {
                0.0
            };
            if nearly_equal && h < prob {
                secondary = second;
                let total = best_drop + second_drop;
                primary_share = (best_drop / total).clamp(hp.split_share.0, hp.split_share.1);
            }
        }
        DownPair {
            primary: best,
            secondary,
            primary_share,
            promoted: false,
        }
    }

    // ----- flux ------------------------------------------------------------------------------

    fn flux(&self, level: u8, i: i32, j: i32) -> f64 {
        self.flux_at(level, i, j, self.hp.max_flux_hops)
    }

    fn flux_at(&self, level: u8, i: i32, j: i32, depth: u8) -> f64 {
        if depth == 0 {
            return 0.0;
        }
        let full = depth == self.hp.max_flux_hops;
        let key = (self.id, level, i, j);
        if full && let Some(f) = get(&H_FLUX, &key) {
            return f;
        }
        let mut total = 1.0f64;
        let taper = self.hp.flux_taper;
        for dj in -1..=1 {
            for di in -1..=1 {
                if di == 0 && dj == 0 {
                    continue;
                }
                let (ni, nj) = (i + di, j + dj);
                let dp = self.down_pair(level, ni, nj);
                // A captured tributary edge ends at its junction in the parent's corridor, not
                // here: it adds nothing to this node (phase 2 step 2, levels >= 1).
                if dp.primary == Some((i, j)) {
                    if !self.captured(level, ni, nj, false) {
                        total += self.flux_at(level, ni, nj, depth - 1) * dp.primary_share * taper;
                    }
                } else if dp.secondary == Some((i, j)) && !self.captured(level, ni, nj, true) {
                    total +=
                        self.flux_at(level, ni, nj, depth - 1) * (1.0 - dp.primary_share) * taper;
                }
            }
        }
        if full {
            H_FLUX.with(|m| put(m, CACHE_CAP, key, total));
        }
        total
    }

    // ----- water -----------------------------------------------------------------------------

    /// Water level of a node before the downstream closure.
    fn raw_water(&self, level: u8, i: i32, j: i32) -> f64 {
        let n = self.node(level, i, j);
        if n.elev <= SEA_LEVEL {
            return SEA_LEVEL;
        }
        let floor = self.field.hk_bed(level, i, j);
        let sp = self.spill_info(level, i, j);
        let lake = sp.is_lake || self.down_pair(level, i, j).promoted;
        let w = if lake {
            let p = self.field.hk_params();
            let frac = match level {
                0 => p.floor_fraction,
                l => 1.0 - p.level_depth[l as usize],
            };
            let spill_level = floor + (sp.spill_elev - n.elev) * frac;
            // The topology keys keep the lattice spill elevation; the water surface is capped at
            // the lowest real ground on the lake's rim so it never floats above the terrain.
            self.lake_rim_ground(level, i, j)
                .map_or(spill_level, |rim| spill_level.min(rim))
        } else {
            floor
        };
        w.max(SEA_LEVEL)
    }

    /// Radius (level coordinates) of the lake disk of node (level, i, j).
    fn lake_radius(&self, level: u8, i: i32, j: i32) -> f64 {
        let hp = &self.hp;
        let fa = self.flux(level, i, j);
        (hp.lake_radius_base + hp.lake_radius_k * fa.sqrt()).min(hp.lake_radius_cap[level as usize])
    }

    /// Lowest F9 ground over `LAKE_RIM_POINTS` fixed points on the radius-R ring of the lake disk
    /// of node (level, i, j) (cached; a pure function of the seed and the node).
    fn lake_rim_ground(&self, level: u8, i: i32, j: i32) -> Option<f64> {
        let key = (self.id, level, i, j);
        if let Some(r) = get(&H_RIM, &key) {
            return r;
        }
        let a = self.node(level, i, j);
        let radius = self.lake_radius(level, i, j);
        let mut rim: Option<f64> = None;
        // The disk edge and the outer bank edge: on a slope the downhill bank sits below the
        // disk edge, and a surface above it would need a dam there.
        for k in 0..2 * LAKE_RIM_POINTS {
            let th =
                std::f64::consts::TAU * f64::from(k % LAKE_RIM_POINTS) / f64::from(LAKE_RIM_POINTS);
            let r = if k < LAKE_RIM_POINTS {
                radius
            } else {
                self.hp.lake_bank * radius
            };
            let (lx, lz) = (a.x + r * th.cos(), a.z + r * th.sin());
            let Some(q) = self.field.hk_level_unwarp(level, lx, lz, None) else {
                continue;
            };
            let Some(wp) = self.field.hk_unwarp_top(q.0, q.1, None) else {
                continue;
            };
            let h = f64::from(self.field.hk_column_traced(wp.0, wp.1).0.height);
            rim = Some(rim.map_or(h, |m: f64| m.min(h)));
        }
        H_RIM.with(|m| put(m, CACHE_CAP, key, rim));
        rim
    }

    // ----- phase 2: ground profiles and node levels ------------------------------------------

    /// Whether lattice node `(level, i, j)` qualifies as an inland river head: above
    /// `HEAD_MIN_ELEV` (67) in lattice, shape and field height, and at least `HEAD_MIN_SEA_DIST`
    /// (64 blocks) away from the sea (`height < SEA_LEVEL`).
    fn is_valid_head(&self, level: u8, i: i32, j: i32) -> bool {
        let a = self.node(level, i, j);
        if a.elev < HEAD_MIN_ELEV {
            return false;
        }
        let Some(q) = self.field.hk_level_unwarp(level, a.x, a.z, None) else {
            return false;
        };
        if self.field.hk_shape_height(q.0, q.1) < HEAD_MIN_ELEV {
            return false;
        }
        let Some((wx, wz)) = self.field.hk_unwarp_top(q.0, q.1, None) else {
            return false;
        };
        for &(r, n) in &[(22.0f64, 8usize), (44.0, 12), (HEAD_MIN_SEA_DIST, 16)] {
            for k in 0..n {
                let ang = k as f64 * (std::f64::consts::TAU / n as f64);
                let (sx, sz) = self
                    .field
                    .hk_world_to_shape(wx + r * ang.cos(), wz + r * ang.sin());
                if self.field.hk_shape_height(sx, sz) < SEA_LEVEL {
                    return false;
                }
            }
        }
        true
    }

    /// Raw activity test for the edge leaving `(level, i, j)` before head/shoreline filtering.
    fn raw_active_edge(&self, level: u8, i: i32, j: i32, split: bool) -> Option<(i32, i32)> {
        if self.node(level, i, j).elev <= SEA_LEVEL {
            return None;
        }
        let dp = self.down_pair(level, i, j);
        let (t, share) = if split {
            (dp.secondary?, 1.0 - dp.primary_share)
        } else {
            (dp.primary?, dp.primary_share)
        };
        let fa = self.flux(level, i, j) * share;
        if let Some(c) = self.capture(level, i, j, split) {
            // Captured: drawn (and so active) only past the first sample, with its own flux.
            (c.k > 0 && self.active(level, fa, fa)).then_some(t)
        } else {
            let fb = self.flux(level, t.0, t.1);
            self.active(level, fa, fb).then_some(t)
        }
    }

    /// Whether lattice node `(level, i, j)` is either a valid inland river head or fed by an
    /// active, uncaptured upstream edge whose source is valid. Cached in `H_SRC`.
    ///
    /// Acyclic because every upstream neighbour `(ni, nj)` has strictly larger `key` than `(i, j)`.
    fn has_valid_source(&self, level: u8, i: i32, j: i32) -> bool {
        let key = (self.id, level, i, j);
        if let Some(v) = get(&H_SRC, &key) {
            return v;
        }
        let valid = if self.node(level, i, j).elev <= SEA_LEVEL {
            false
        } else if self.is_valid_head(level, i, j) {
            true
        } else {
            let mut found = false;
            'outer: for dj in -1..=1 {
                for di in -1..=1 {
                    if di == 0 && dj == 0 {
                        continue;
                    }
                    let (ni, nj) = (i + di, j + dj);
                    if self.node(level, ni, nj).elev <= SEA_LEVEL {
                        continue;
                    }
                    let dp = self.down_pair(level, ni, nj);
                    for (split, target) in [(false, dp.primary), (true, dp.secondary)] {
                        if target != Some((i, j)) {
                            continue;
                        }
                        if self.captured(level, ni, nj, split) {
                            continue;
                        }
                        if self.raw_active_edge(level, ni, nj, split).is_none() {
                            continue;
                        }
                        // If the upstream edge already reached the sea before `(i, j)`, it ended
                        // at its shoreline crossing and does not feed `(i, j)`.
                        if self
                            .profile(level, ni, nj, split)
                            .is_some_and(|p| p.s_sea.is_finite())
                        {
                            continue;
                        }
                        if self.has_valid_source(level, ni, nj) {
                            found = true;
                            break 'outer;
                        }
                    }
                }
            }
            found
        };
        H_SRC.with(|m| put(m, CACHE_CAP, key, valid));
        valid
    }

    /// Target node of the edge leaving (level, i, j) as its primary (`split == false`) or split
    /// secondary, if that edge exists, has a valid inland river source, has positive land length,
    /// is not swallowed by a parent corridor, and is an active channel.
    fn active_edge(&self, level: u8, i: i32, j: i32, split: bool) -> Option<(i32, i32)> {
        let t = self.raw_active_edge(level, i, j, split)?;
        if !self.has_valid_source(level, i, j) {
            return None;
        }
        if self.capture(level, i, j, split).is_none()
            && self
                .profile(level, i, j, split)
                .is_some_and(|p| p.s_sea <= 1.0)
        {
            return None;
        }
        Some(t)
    }

    /// The ground profile of the edge leaving (level, i, j) (primary or split secondary).
    fn profile(&self, level: u8, i: i32, j: i32, split: bool) -> Option<Rc<Profile>> {
        let key = (self.id, level, i, j, split);
        if let Some(p) = H_PROF.with(|m| m.borrow().get(&key).cloned()) {
            return Some(p);
        }
        let dp = self.down_pair(level, i, j);
        let t = if split { dp.secondary } else { dp.primary }?;
        let cap = self.capture(level, i, j, split);
        if cap.is_some_and(|c| c.k == 0) {
            return None;
        }
        let p = Rc::new(self.compute_profile(level, (i, j), t, cap));
        let bytes = p.bytes();
        let used = H_PROF_BYTES.with(Cell::get);
        H_PROF.with(|m| {
            let mut m = m.borrow_mut();
            if m.len() >= PROF_CAP || used + bytes > PROF_BYTES_CAP {
                m.clear();
                H_PROF_BYTES.with(|b| b.set(0));
            }
            m.insert(key, p.clone());
            H_PROF_BYTES.with(|b| b.set(b.get() + bytes));
        });
        Some(p)
    }

    /// Shape coordinates of the level point `(lx, lz)`, continuing from the previous solution of
    /// a walk along a curve (`prev` = last shape point and the level point it solved): the guess
    /// is the previous solution shifted by the step. Retries without a guess, then falls back to
    /// the forward-offset estimate (counted in `PROFILE_FALLBACKS`, expected 0).
    fn unwarp_walk(&self, level: u8, lx: f64, lz: f64, prev: &mut UnwarpPrev) -> (f64, f64) {
        let guess = prev.map(|(q, l)| (q.0 + (lx - l.0), q.1 + (lz - l.1)));
        let q = self
            .field
            .hk_level_unwarp(level, lx, lz, guess)
            .or_else(|| self.field.hk_level_unwarp(level, lx, lz, None))
            .unwrap_or_else(|| {
                PROFILE_FALLBACKS.with(|c| c.set(c.get() + 1));
                let (fx, fz) = self.field.hk_level_warp(level, lx, lz);
                (lx - (fx - lx), lz - (fz - lz))
            });
        *prev = Some((q, (lx, lz)));
        q
    }

    fn stat_add(slot: usize, n: u64) {
        STAT_SAMPLES.with(|c| {
            let mut v = c.get();
            v[slot] += n;
            c.set(v);
        });
    }

    fn compute_profile(
        &self,
        level: u8,
        from: (i32, i32),
        to: (i32, i32),
        cap: Option<Capture>,
    ) -> Profile {
        let hp = &self.hp;
        let a = self.node(level, from.0, from.1);
        let b = self.node(level, to.0, to.1);
        let (dx, dz) = (b.x - a.x, b.z - a.z);
        let (len, s1, p1, p2) = match cap {
            Some(c) => (c.s, c.s1, (c.cx, c.cz), (c.jx, c.jz)),
            None => (dx.hypot(dz), 0.0, (b.x, b.z), (b.x, b.z)),
        };
        let k = ((len / hp.profile_step[level as usize]).ceil() as usize).max(1);
        Self::stat_add(level as usize, k as u64 + 1);
        let mut g: Vec<f64> = Vec::with_capacity(k + 1);
        let mut lv: Vec<(f64, f64)> = Vec::with_capacity(k + 1);
        // d(level coords)/d(world) at each sample, row major (forward differences).
        let mut jac: Vec<[f64; 4]> = Vec::with_capacity(k + 1);
        let mut qs: Vec<(f64, f64)> = Vec::with_capacity(k + 1);
        let mut wprev = None;
        let mut prev = None;
        for n in 0..=k {
            let t = n as f64 / k as f64;
            let (lx, lz) = if cap.is_none() {
                (a.x + t * dx, a.z + t * dz)
            } else {
                let s = len * t;
                if s <= s1 {
                    let u = s / s1;
                    (a.x + u * (p1.0 - a.x), a.z + u * (p1.1 - a.z))
                } else {
                    let u = (s - s1) / (len - s1);
                    (p1.0 + u * (p2.0 - p1.0), p1.1 + u * (p2.1 - p1.1))
                }
            };
            let q = self.unwarp_walk(level, lx, lz, &mut prev);
            qs.push(q);
            g.push(self.field.hk_shape_height(q.0, q.1));
            lv.push((lx, lz));
            // The world-to-level Jacobian, for the slope limit below.
            let w = self.field.hk_unwarp_top(q.0, q.1, wprev).unwrap_or(q);
            wprev = Some(w);
            let ex = self.world_to_level(level, w.0 + JAC_H, w.1);
            let ez = self.world_to_level(level, w.0, w.1 + JAC_H);
            jac.push([
                (ex.0 - lx) / JAC_H,
                (ez.0 - lx) / JAC_H,
                (ex.1 - lz) / JAC_H,
                (ez.1 - lz) / JAC_H,
            ]);
        }
        let gmin = g.iter().copied().fold(f64::INFINITY, f64::min);
        // Allowed drop over interval n (level arc `d`, unit tangent `t`): a column's position
        // along the edge changes by `(J^T t) . e` for a world step `e`, so water falling at `r`
        // per level block steps by `r * max(|J^T t|_x, |J^T t|_z)` between four-neighbour columns.
        // `water_slope` bounds that step, so the drop of the interval is
        // `water_slope * d / m`, with `m` the larger value at the interval's two ends.
        let allow: Vec<f64> = (0..k)
            .map(|n| {
                let (ux, uz) = (lv[n + 1].0 - lv[n].0, lv[n + 1].1 - lv[n].1);
                let d = ux.hypot(uz);
                if d < 1e-9 {
                    return 0.0;
                }
                let (tx, tz) = (ux / d, uz / d);
                let m = |j: &[f64; 4]| {
                    (tx * j[0] + tz * j[2])
                        .abs()
                        .max((tx * j[1] + tz * j[3]).abs())
                };
                let mm = m(&jac[n]).max(m(&jac[n + 1])).max(1e-3);
                hp.water_slope * d / mm
            })
            .collect();
        let mut cum = Vec::with_capacity(k + 1);
        let mut acc = 0.0;
        cum.push(0.0f32);
        for al in &allow {
            acc += al;
            cum.push(acc as f32);
        }
        let mut back = vec![0.0f64; k + 1];
        back[k] = g[k];
        for n in (0..k).rev() {
            back[n] = g[n].min(back[n + 1] + allow[n]);
        }
        let mut prefix = f64::INFINITY;
        let f = (0..=k)
            .map(|n| {
                prefix = prefix.min(g[n]);
                prefix.min(back[n]) as f32
            })
            .collect();
        let a_tot = f64::from(cum[k]);
        // Shoreline of any uncaptured edge that starts underwater or reaches the sea: bisect
        // between the land sample and the sea sample along the straight level-space segment.
        let s_sea = if cap.is_none() {
            if g[0] <= SEA_LEVEL {
                0.0
            } else if b.elev <= SEA_LEVEL || g[k] <= SEA_LEVEL {
                // First sustained crossing into the sea (so a barrier island offshore does not
                // pull the mouth across open ocean), falling back to the last land sample.
                let cross = (0..k)
                    .find(|&n| {
                        g[n] > SEA_LEVEL
                            && g[n + 1] <= SEA_LEVEL
                            && (n + 1 == k
                                || g[(n + 2)..=(n + 3).min(k)]
                                    .iter()
                                    .any(|&h| h <= SEA_LEVEL))
                    })
                    .or_else(|| (0..k).rev().find(|&n| g[n] > SEA_LEVEL));
                match cross {
                    Some(n) => {
                        let (mut lo, mut hi) =
                            (n as f64 / k as f64, (n + 1) as f64 / k as f64);
                        let mut pv = Some((qs[n], lv[n]));
                        for _ in 0..8 {
                            let mid = f64::midpoint(lo, hi);
                            let (lx, lz) = (a.x + mid * dx, a.z + mid * dz);
                            let q = self.unwarp_walk(level, lx, lz, &mut pv);
                            if self.field.hk_shape_height(q.0, q.1) > SEA_LEVEL {
                                lo = mid;
                            } else {
                                hi = mid;
                            }
                        }
                        f64::midpoint(lo, hi) * len
                    }
                    None => 0.0,
                }
            } else {
                f64::INFINITY
            }
        } else {
            f64::INFINITY
        };
        Profile {
            len,
            f,
            a: cum,
            a_tot,
            gmin,
            s_sea,
        }
    }

    // ----- phase 2 step 2: tributary capture -------------------------------------------------

    /// Whether the edge leaving (level, i, j) is captured by a higher level's corridor (including
    /// the undrawn `k == 0` case). Always false at level 0.
    #[inline]
    fn captured(&self, level: u8, i: i32, j: i32, split: bool) -> bool {
        level >= 1 && self.capture(level, i, j, split).is_some()
    }

    /// The capture of the edge leaving (level, i, j) (primary or split secondary), cached.
    /// Geometric: depends on the edge's own position and on levels below `level` only (their
    /// activity, flux, water and geometry), never on this level's flux, so flux can use it
    /// without a cycle. Level 0 has no parent and is never captured.
    fn capture(&self, level: u8, i: i32, j: i32, split: bool) -> Option<Capture> {
        if level == 0 {
            return None;
        }
        let key = (self.id, level, i, j, split);
        if let Some(c) = get(&H_CAP, &key) {
            return c;
        }
        let c = self.compute_capture(level, i, j, split);
        H_CAP.with(|m| put(m, CAP_CAP, key, c));
        c
    }

    fn compute_capture(&self, level: u8, i: i32, j: i32, split: bool) -> Option<Capture> {
        let dp = self.down_pair(level, i, j);
        let t = if split { dp.secondary } else { dp.primary }?;
        let a = self.node(level, i, j);
        if a.elev <= SEA_LEVEL {
            return None;
        }
        let b = self.node(level, t.0, t.1);
        let (dx, dz) = (b.x - a.x, b.z - a.z);
        let len = dx.hypot(dz);
        let n = ((len / self.hp.capture_step).ceil() as usize).max(1);
        let margin =
            self.hp.capture_margin * self.half_width(level, self.hp.active_flux[level as usize]);
        let mut prev = None;
        for k in 0..=n {
            let f = k as f64 / n as f64;
            let (lx, lz) = (a.x + f * dx, a.z + f * dz);
            let q = self.unwarp_walk(level, lx, lz, &mut prev);
            Self::stat_add(3 + level as usize, 1);
            for pl in 0..level {
                let (px, pz) = self.field.hk_level_warp(pl, q.0, q.1);
                let Some(nr) = self.nearest_active(pl, px, pz) else {
                    continue;
                };
                // The parent's bank before any estuary widening: a tributary joins at a normal
                // distance and its connector stays short (the widened bank of an estuary would
                // make it cross a bank band tens of blocks wide).
                let reach = margin
                    + if nr.chan.lake {
                        1.25 * nr.w_half
                    } else {
                        nr.bank
                            .min(self.hp.bank * self.half_width(pl, nr.flux).max(0.0))
                    };
                if nr.d >= reach {
                    continue;
                }
                Self::stat_add(6, 1);
                let mut cap = Capture {
                    k: k as u32,
                    cx: lx,
                    cz: lz,
                    jx: lx,
                    jz: lz,
                    s1: 0.0,
                    s: 0.0,
                    plevel: pl,
                    pi: nr.chan.ei,
                    pj: nr.chan.ej,
                    psplit: nr.chan.split,
                    plake: nr.chan.lake,
                    ppiece: nr.chan.piece,
                    tp: nr.t,
                };
                if k == 0 {
                    return Some(cap);
                }
                // Junction: the parent's centre line point nearest the sample (lakes: on the
                // circle one block inside the shore), in parent coordinates, unwarped to shape
                // coordinates and re-warped into this level's coordinates.
                let c = &nr.chan;
                let (jpx, jpz) = if c.lake {
                    let (ux, uz) = (px - c.ax, pz - c.az);
                    let d = ux.hypot(uz);
                    let r = (c.radius - 1.0).max(0.0);
                    if d > 1e-9 {
                        (c.ax + ux / d * r, c.az + uz / d * r)
                    } else {
                        (c.ax + r, c.az)
                    }
                } else {
                    (c.ax + nr.t * (c.bx - c.ax), c.az + nr.t * (c.bz - c.az))
                };
                let jq = self
                    .field
                    .hk_level_unwarp(pl, jpx, jpz, Some(q))
                    .or_else(|| self.field.hk_level_unwarp(pl, jpx, jpz, None))
                    .unwrap_or_else(|| {
                        PROFILE_FALLBACKS.with(|c| c.set(c.get() + 1));
                        let (fx, fz) = self.field.hk_level_warp(pl, jpx, jpz);
                        (jpx - (fx - jpx), jpz - (fz - jpz))
                    });
                let (jx, jz) = self.field.hk_level_warp(level, jq.0, jq.1);
                let conn = (jx - lx).hypot(jz - lz);
                if conn > self.lv[level as usize].conn_max {
                    // Beyond the gather bound the connector could be missed by a column search.
                    CAPTURE_REJECTS.with(|c| c.set(c.get() + 1));
                    return None;
                }
                cap.jx = jx;
                cap.jz = jz;
                cap.s1 = f * len;
                cap.s = cap.s1 + conn;
                return Some(cap);
            }
        }
        None
    }

    /// Water level of the parent channel at the junction of a captured edge.
    fn junction_water(&self, cap: &Capture) -> f64 {
        self.junction_water_half(cap).0
    }

    /// Water level and half width of the parent channel at the junction (infinite half width
    /// for a lake parent: no taper).
    fn junction_water_half(&self, cap: &Capture) -> (f64, f64) {
        let (nc, split) = self.node_chans(cap.plevel, cap.pi, cap.pj);
        let c = nc
            .all(split.as_ref())
            .into_iter()
            .flatten()
            .find(|c| c.split == cap.psplit && c.lake == cap.plake && c.piece == cap.ppiece);
        if let Some(c) = c {
            let half = if c.lake {
                f64::INFINITY
            } else {
                self.half_width(cap.plevel, hooks::lerp(cap.tp, c.fa, c.fb))
            };
            (self.chan_water(cap.plevel, &c, cap.tp), half)
        } else {
            debug_assert!(false, "junction parent channel missing");
            (SEA_LEVEL, f64::INFINITY)
        }
    }

    /// Level of node (level, i, j) before the downstream closure (phase 2): the old raw level
    /// lowered to the ground envelope at the start of every active outgoing edge and to the
    /// lowest ground of every active incoming edge plus `pond_tol`; sea nodes sit at sea level and
    /// lake nodes keep their old level.
    fn raw_level(&self, level: u8, i: i32, j: i32) -> f64 {
        let key = (self.id, level, i, j);
        if let Some(r) = get(&H_RAW, &key) {
            return r;
        }
        let r = self.compute_raw_level(level, i, j);
        H_RAW.with(|m| put(m, CACHE_CAP, key, r));
        r
    }

    fn compute_raw_level(&self, level: u8, i: i32, j: i32) -> f64 {
        let old = self.raw_water(level, i, j);
        if self.node(level, i, j).elev <= SEA_LEVEL {
            return SEA_LEVEL;
        }
        if self.spill_info(level, i, j).is_lake || self.down_pair(level, i, j).promoted {
            return old;
        }
        let mut r = old;
        for split in [false, true] {
            if self.active_edge(level, i, j, split).is_some()
                && let Some(p) = self.profile(level, i, j, split)
            {
                r = r.min(f64::from(p.f[0]));
            }
        }
        for dj in -1..=1 {
            for di in -1..=1 {
                if di == 0 && dj == 0 {
                    continue;
                }
                let (ni, nj) = (i + di, j + dj);
                let dp = self.down_pair(level, ni, nj);
                for split in [false, true] {
                    let t = if split { dp.secondary } else { dp.primary };
                    // A captured edge ends at its junction, not at this node.
                    if t == Some((i, j))
                        && !self.captured(level, ni, nj, split)
                        && self.active_edge(level, ni, nj, split).is_some()
                        && let Some(p) = self.profile(level, ni, nj, split)
                    {
                        r = r.min(p.gmin + self.hp.pond_tol);
                    }
                }
            }
        }
        r.max(SEA_LEVEL)
    }

    /// Water level of a point on a channel at position `t` along it: the edge profile, or the
    /// flat level of a lake.
    fn chan_water(&self, level: u8, c: &Chan, t: f64) -> f64 {
        Self::water_at(
            self.profile_of(level, c.lake, c.ei, c.ej, c.split)
                .as_deref(),
            c.wa,
            c.wb,
            Self::arc_of(c.s0, c.s1, t),
        )
    }

    /// Profile arc position of position `t` (0..1) on a piece spanning arcs `s0..s1`.
    #[inline]
    fn arc_of(s0: f64, s1: f64, t: f64) -> f64 {
        if t >= 1.0 { s1 } else { s0 + t * (s1 - s0) }
    }

    fn profile_of(
        &self,
        level: u8,
        lake: bool,
        i: i32,
        j: i32,
        split: bool,
    ) -> Option<Rc<Profile>> {
        if lake {
            None
        } else {
            self.profile(level, i, j, split)
        }
    }

    #[inline]
    fn water_at(p: Option<&Profile>, wa: f64, wb: f64, s: f64) -> f64 {
        match p {
            Some(p) => p.water(wa, wb, s),
            // Lakes: flat.
            None => wa.min(wb),
        }
    }

    // ----- water closure ---------------------------------------------------------------------

    /// Phase 1 node water: `max(raw_water(u), water_old(primary), water_old(secondary))`. Kept as
    /// the pruning bound of [`Self::water`] (`water <= water_old` everywhere) and for the audit.
    fn water_old(&self, level: u8, i: i32, j: i32) -> f64 {
        self.water_walk(level, i, j, false)
    }

    /// Node water `W(u) = max(R(u), W(primary), W(secondary))` (phase 2), computed iteratively.
    fn water(&self, level: u8, i: i32, j: i32) -> f64 {
        self.water_walk(level, i, j, true)
    }

    /// The closure walk. `new` selects the phase 2 base level `R` (and the old-water pruning
    /// bound) instead of the phase 1 `raw_water`.
    fn water_walk(&self, level: u8, i: i32, j: i32, new: bool) -> f64 {
        let table: &'static std::thread::LocalKey<Cache<GridKey, f64>> =
            if new { &H_WATER } else { &H_WATER_OLD };
        let gk = |i: i32, j: i32| (self.id, level, i, j);
        let base = |i: i32, j: i32| {
            if new {
                self.raw_level(level, i, j)
            } else {
                self.raw_water(level, i, j)
            }
        };
        if let Some(w) = get(table, &gk(i, j)) {
            return w;
        }
        // Values found during this walk live in `local`, so a clear of the shared table in the
        // middle of it can neither lose them nor make the walk loop.
        let mut local: HashMap<(i32, i32), f64> = HashMap::default();
        let mut stack: Vec<(i32, i32)> = vec![(i, j)];
        let cap = self.hp.walk_cap as usize;
        let mut pushes = 0usize;
        let mut capped = false;
        let lookup = |local: &HashMap<(i32, i32), f64>, n: (i32, i32)| -> Option<f64> {
            local.get(&n).copied().or_else(|| get(table, &gk(n.0, n.1)))
        };
        while let Some(&(ci, cj)) = stack.last() {
            if local.contains_key(&(ci, cj)) {
                stack.pop();
                continue;
            }
            if let Some(w) = get(table, &gk(ci, cj)) {
                local.insert((ci, cj), w);
                stack.pop();
                continue;
            }
            let dp = self.down_pair(level, ci, cj);
            let mut pending = false;
            let mut down_max = base(ci, cj);
            for (child, split) in [(dp.primary, false), (dp.secondary, true)] {
                let Some(child) = child else { continue };
                if new
                    && level >= 1
                    && let Some(cap) = self.capture(level, ci, cj, split)
                {
                    // A captured edge ends at its junction: the node is held up by the parent's
                    // water there, not by the target node (and an undrawn one by nothing).
                    if self.active_edge(level, ci, cj, split).is_some() {
                        down_max = down_max.max(self.junction_water(&cap));
                    }
                    continue;
                }
                match lookup(&local, child) {
                    Some(w) => down_max = down_max.max(w),
                    None if capped => down_max = down_max.max(base(child.0, child.1)),
                    // W(child) <= W_old(child) <= down_max: the child cannot raise this node.
                    // Only valid at level 0: higher levels also carry junction terms.
                    None if new
                        && level == 0
                        && down_max >= self.water_old(level, child.0, child.1) => {}
                    None => {
                        pending = true;
                        pushes += 1;
                        stack.push(child);
                    }
                }
            }
            if pending {
                if pushes > cap && !capped {
                    capped = true;
                    WALK_CAP_HITS.with(|c| c.set(c.get() + 1));
                }
                continue;
            }
            local.insert((ci, cj), down_max);
            if !capped {
                table.with(|m| put(m, CACHE_CAP, gk(ci, cj), down_max));
            }
            stack.pop();
        }
        local[&(i, j)]
    }

    // ----- channels --------------------------------------------------------------------------

    #[inline]
    fn half_width(&self, level: u8, flux: f64) -> f64 {
        let hp = &self.hp;
        (hp.width_base + hp.width_k * flux.sqrt())
            .max(hp.width_base)
            .min(hp.width_cap[level as usize])
    }

    /// Half width of channel piece `c` at position `t`: from the flux, tapering down to the
    /// parent's width at the end of a connector, widened in an estuary (see [`Self::chan_width_est`]).
    #[inline]
    fn chan_half_width(&self, level: u8, c: &Chan, flux: f64, t: f64) -> f64 {
        self.chan_width_est(level, c, flux, t).0
    }

    /// Half width and estuary ramp value (0..1, smoothstep of the arc position over the
    /// `estuary_ramp * half_width` blocks that end at the shoreline) of piece `c` at `t`.
    #[inline]
    fn chan_width_est(&self, level: u8, c: &Chan, flux: f64, t: f64) -> (f64, f64) {
        let w = self.half_width(level, flux);
        if c.piece == 1 && c.wend < w {
            return (hooks::lerp(t, w, c.wend), 0.0);
        }
        if level != 0 || !c.s_sea.is_finite() {
            return (w, 0.0);
        }
        let hp = &self.hp;
        let s = Self::arc_of(c.s0, c.s1, t);
        let e = hooks::smoothstep(s, c.s_sea - hp.estuary_ramp * w, c.s_sea);
        let wide = (w * hp.estuary_width).min(hp.estuary_cap.max(w));
        (hooks::lerp(e, w, wide), e)
    }

    #[inline]
    fn depth(&self, flux: f64) -> f64 {
        let hp = &self.hp;
        (hp.depth_base + hp.depth_k * flux.sqrt())
            .max(hp.depth_base)
            .min(hp.depth_max)
    }

    fn make_seg(
        &self,
        level: u8,
        (ai, aj): (i32, i32),
        a: &HkNode,
        wa: f64,
        flux_a: f64,
        target: (i32, i32),
        split: bool,
    ) -> Chan {
        let b = self.node(level, target.0, target.1);
        let wb = self.water(level, target.0, target.1).min(wa);
        let flux_b = self.flux(level, target.0, target.1);
        // Any uncaptured edge that reaches the sea is clipped at its shoreline crossing `s_sea`
        // so channels never extend out into the ocean. Level 0 also widens into an estuary.
        let s_sea = self
            .profile(level, ai, aj, split)
            .map_or(f64::INFINITY, |p| p.s_sea);
        let full_len = (b.x - a.x).hypot(b.z - a.z);
        let (bx, bz, s1, fb) = if s_sea.is_finite() && full_len > 1e-6 && s_sea < full_len {
            let frac = (s_sea / full_len).clamp(0.0, 1.0);
            (
                a.x + frac * (b.x - a.x),
                a.z + frac * (b.z - a.z),
                s_sea,
                hooks::lerp(frac, flux_a, flux_b),
            )
        } else {
            (b.x, b.z, full_len, flux_b)
        };
        let w = self.half_width(level, flux_a.max(fb));
        let w_reach = if level == 0 && s_sea.is_finite() {
            w.max(self.hp.estuary_cap)
        } else {
            w
        };
        Chan {
            ax: a.x,
            az: a.z,
            bx,
            bz,
            wa,
            wb,
            fa: flux_a,
            fb,
            min_x: a.x.min(bx),
            max_x: a.x.max(bx),
            min_z: a.z.min(bz),
            max_z: a.z.max(bz),
            reach: self.hp.bank * w_reach + 0.5,
            reach_damp: self.hp.gully_damp.1 + 0.5,
            radius: 0.0,
            lake: false,
            split,
            ei: ai,
            ej: aj,
            s0: 0.0,
            s1,
            piece: 0,
            wend: f64::INFINITY,
            s_sea,
        }
    }

    /// The two channels of a captured edge: the truncated segment (node to the end of the last
    /// sample before the corridor) and the straight connector to the junction. Both carry the
    /// edge key; the water runs from the node level `wa` to the parent's level at the junction.
    fn make_polyline(
        &self,
        level: u8,
        (ai, aj): (i32, i32),
        a: &HkNode,
        wa: f64,
        flux: f64,
        split: bool,
        cap: &Capture,
    ) -> (Chan, Chan) {
        let (jw, jhalf) = self.junction_water_half(cap);
        let wb = jw.min(wa);
        let w = self.half_width(level, flux);
        let piece = |ax: f64, az: f64, bx: f64, bz: f64, s0: f64, s1: f64, piece: u8| Chan {
            ax,
            az,
            bx,
            bz,
            wa,
            wb,
            fa: flux,
            fb: flux,
            min_x: ax.min(bx),
            max_x: ax.max(bx),
            min_z: az.min(bz),
            max_z: az.max(bz),
            reach: self.hp.bank * w + 0.5,
            reach_damp: self.hp.gully_damp.1 + 0.5,
            radius: 0.0,
            lake: false,
            split,
            ei: ai,
            ej: aj,
            s0,
            s1,
            piece,
            wend: if piece == 1 { jhalf } else { f64::INFINITY },
            s_sea: f64::INFINITY,
        };
        (
            piece(a.x, a.z, cap.cx, cap.cz, 0.0, cap.s1, 0),
            piece(cap.cx, cap.cz, cap.jx, cap.jz, cap.s1, cap.s, 1),
        )
    }

    /// Whether a segment with these end fluxes is an active channel at `level`.
    #[inline]
    fn active(&self, level: u8, fa: f64, fb: f64) -> bool {
        fa.max(fb) >= self.hp.active_flux[level as usize]
    }

    /// The channels that start at lattice node (level, i, j): its primary segment (plus the
    /// connector of a captured one), its lake disk, and (via the side table) its split secondary.
    /// A captured edge that starts inside the parent corridor is not drawn at all.
    fn node_chans(&self, level: u8, i: i32, j: i32) -> (NodeChans, Option<SplitChans>) {
        let key = (self.id, level, i, j);
        if let Some(nc) = get(&H_SEGS, &key) {
            let split = if nc.has_split {
                get(&H_SPLITS, &key)
            } else {
                None
            };
            return (nc, split);
        }
        let hp = &self.hp;
        let a = self.node(level, i, j);
        let mut nc = NodeChans {
            seg: None,
            conn: None,
            lake: None,
            has_split: false,
        };
        let mut split_chan = None;
        if a.elev > SEA_LEVEL {
            let sa = self.spill_info(level, i, j);
            let dp = self.down_pair(level, i, j);
            let fa = self.flux(level, i, j);
            let wa = self.water(level, i, j);
            for (split, target, share) in [
                (false, dp.primary, dp.primary_share),
                (true, dp.secondary, 1.0 - dp.primary_share),
            ] {
                let Some(t) = target else { continue };
                if self.active_edge(level, i, j, split).is_none() {
                    continue;
                }
                let flux_a = fa * share;
                let (seg, conn) = match self.capture(level, i, j, split) {
                    None => {
                        let c = self.make_seg(level, (i, j), &a, wa, flux_a, t, split);
                        (Some(c), None)
                    }
                    Some(cap) => {
                        let (c1, c2) =
                            self.make_polyline(level, (i, j), &a, wa, flux_a, split, &cap);
                        (Some(c1), Some(c2))
                    }
                };
                if split {
                    if let Some(seg) = seg {
                        nc.has_split = true;
                        split_chan = Some(SplitChans { seg, conn });
                    }
                } else {
                    nc.seg = seg;
                    nc.conn = conn;
                }
            }
            if sa.is_lake || dp.promoted {
                let radius = self.lake_radius(level, i, j);
                nc.lake = Some(Chan {
                    ax: a.x,
                    az: a.z,
                    bx: a.x,
                    bz: a.z,
                    wa,
                    wb: wa,
                    fa,
                    fb: fa,
                    min_x: a.x,
                    max_x: a.x,
                    min_z: a.z,
                    max_z: a.z,
                    reach: hp.lake_bank * radius + 0.5,
                    reach_damp: hp.gully_damp.1 + radius + 0.5,
                    radius,
                    lake: true,
                    split: false,
                    ei: i,
                    ej: j,
                    s0: 0.0,
                    s1: 0.0,
                    piece: 0,
                    wend: f64::INFINITY,
                    s_sea: f64::INFINITY,
                });
            }
        }
        H_SEGS.with(|m| put(m, CACHE_CAP, key, nc));
        if let Some(s) = split_chan {
            H_SPLITS.with(|m| put(m, CACHE_CAP, key, s));
        }
        (nc, split_chan)
    }

    /// Fill `out` with every channel of `level` that can matter to a column in cell (ci, cj).
    fn build_cell(&self, level: u8, ci: i32, cj: i32, out: &mut Vec<Chan>) {
        out.clear();
        let lv = self.lv[level as usize];
        let sp = lv.spacing;
        let (x0, x1) = (f64::from(ci) * sp, f64::from(ci + 1) * sp);
        let (z0, z1) = (f64::from(cj) * sp, f64::from(cj + 1) * sp);
        let g = lv.gather;
        for dj in -g..=g {
            for di in -g..=g {
                let (ni, nj) = (ci + di, cj + dj);
                let key = (self.id, level, ni, nj);
                // Fill the cache first (building recurses), then read the channels in place:
                // `Chan` is large and most of them fail the box test below.
                if !H_SEGS.with(|m| m.borrow().contains_key(&key)) {
                    let _ = self.node_chans(level, ni, nj);
                }
                let mut push = |c: &Chan| {
                    let e = c.reach.max(c.reach_damp);
                    if c.max_x + e >= x0
                        && c.min_x - e <= x1
                        && c.max_z + e >= z0
                        && c.min_z - e <= z1
                    {
                        out.push(*c);
                    }
                };
                H_SEGS.with(|m| {
                    let m = m.borrow();
                    let Some(nc) = m.get(&key) else { return };
                    // Same order as `NodeChans::all`: primary, its connector, split, its
                    // connector, lake disk.
                    nc.seg.iter().for_each(&mut push);
                    nc.conn.iter().for_each(&mut push);
                    if nc.has_split {
                        H_SPLITS.with(|sm| {
                            if let Some(sc) = sm.borrow().get(&key) {
                                push(&sc.seg);
                                sc.conn.iter().for_each(&mut push);
                            }
                        });
                    }
                    nc.lake.iter().for_each(&mut push);
                });
            }
        }
    }

    /// The nearest active channel (primary or split segment, connector, or lake disk) of `level`
    /// at level coordinates `(lx, lz)`: the same candidate set, reach test and ranking
    /// (smallest `d - w_half`, first wins ties) as `scan_level`'s non-gully path. Uses its own
    /// cell cache (`CAPCELLS`), never `CELLS`, so it can be called from anywhere, also from
    /// inside the column search or while another cell is being built.
    fn nearest_active(&self, level: u8, lx: f64, lz: f64) -> Option<Near> {
        let sp = self.lv[level as usize].spacing;
        let (ci, cj) = ((lx / sp).floor() as i32, (lz / sp).floor() as i32);
        let key = (self.id, level, ci, cj);
        let ix = self.cell_slot(level, ci, cj) % CAP_CELL_SLOTS;
        let hit = CAPCELLS.with(|c| c.borrow().get(ix).is_some_and(|s| s.key == key));
        if !hit {
            // Built outside any borrow: building recurses into lower levels' queries.
            let mut chans = Vec::new();
            self.build_cell(level, ci, cj, &mut chans);
            CAPCELLS.with(|c| {
                let mut c = c.borrow_mut();
                if c.is_empty() {
                    c.extend((0..CAP_CELL_SLOTS).map(|_| CellSlot {
                        key: (0, 0, 0, 0),
                        chans: Vec::new(),
                    }));
                }
                c[ix] = CellSlot { key, chans };
            });
        }
        CAPCELLS.with(|c| {
            let c = c.borrow();
            let mut best: Option<(f64, Near)> = None;
            for ch in &c[ix].chans {
                let e = ch.reach;
                if lx < ch.min_x - e || lx > ch.max_x + e || lz < ch.min_z - e || lz > ch.max_z + e
                {
                    continue;
                }
                let (d, t) = seg_dist(lx, lz, ch);
                let flux = hooks::lerp(t, ch.fa, ch.fb);
                let w_half = if ch.lake {
                    ch.radius
                } else {
                    self.chan_half_width(level, ch, flux, t)
                };
                let score = d - w_half;
                if best.is_none_or(|b| score < b.0) {
                    let bank = if ch.lake {
                        self.hp.lake_bank * w_half
                    } else {
                        self.hp.bank * w_half
                    };
                    best = Some((
                        score,
                        Near {
                            d,
                            t,
                            w_half,
                            bank,
                            flux,
                            chan: *ch,
                        },
                    ));
                }
            }
            best.map(|b| b.1)
        })
    }

    #[inline]
    fn cell_slot(&self, level: u8, ci: i32, cj: i32) -> usize {
        hooks::mix(
            (ci as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
                ^ (cj as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F)
                ^ (u64::from(level) << 56)
                ^ self.id,
        ) as usize
    }

    /// Water level at the chosen channel's closest point (profile lookup; lakes are flat).
    fn best_water(&self, b: &Best) -> f64 {
        Self::water_at(
            self.profile_of(b.level, b.lake, b.ei, b.ej, b.split)
                .as_deref(),
            b.wa,
            b.wb,
            Self::arc_of(b.s0, b.s1, b.t),
        )
    }

    /// The column's water level and whether the column must stay dry.
    ///
    /// Water: the best channel's own level, pulled down by the level of every other channel of
    /// the same or a higher priority (level number not above the best's) within its gather
    /// reach, plus `blend_slope` per block the column lies outside that channel. A minimum of
    /// functions that are each about 1-Lipschitz in the column position, so adjacent columns
    /// that choose different channels differ by at most about `1 + blend_slope`.
    ///
    /// Dry: such a pull stops at the channel's gather reach, which would leave a step. Columns in
    /// the outer `blend_band` blocks of that reach that the channel would pull down by more than
    /// `blend_step` get no water (and no cross-section) instead.
    fn blended_water(&self, b: &Best, acc: &Acc) -> (f64, bool) {
        let hp = &self.hp;
        let mut w = self.best_water(b);
        let w_own = w;
        let mut dry = false;
        for a in acc.alts.iter().flatten() {
            let same = a.level == b.level
                && a.ei == b.ei
                && a.ej == b.ej
                && a.split == b.split
                && a.lake == b.lake
                && a.s0.to_bits() == b.s0.to_bits();
            if same || a.level > b.level {
                continue;
            }
            // A lake disk is measured in level coordinates, which a warp stretches against the
            // world metric: its pull is half as steep so a world step stays within the limit.
            let slope = if a.lake {
                0.5 * hp.blend_slope
            } else {
                hp.blend_slope
            };
            let term = self.best_water(a) + slope * a.score.max(0.0);
            if term < w_own - hp.blend_step && a.d > a.lim - hp.blend_band {
                dry = true;
            }
            w = w.min(term);
        }
        (w, dry)
    }

    /// Search one level's candidate channels for a column at (lx, lz) in that level's coords.
    #[inline]
    fn scan_level(
        &self,
        level: u8,
        lx: f64,
        lz: f64,
        ci: i32,
        cj: i32,
        gully: bool,
        acc: &mut Acc,
        cells: &mut [CellSlot],
    ) {
        let key = (self.id, level, ci, cj);
        let slot_ix = self.cell_slot(level, ci, cj) % CELL_SLOTS;
        {
            let slot = &mut cells[slot_ix];
            if slot.key != key {
                // Ids start at 1, so a slot with key.0 == 0 has never been filled.
                self.build_cell(level, ci, cj, &mut slot.chans);
                slot.key = key;
            }
            let hp = &self.hp;
            for c in &slot.chans {
                let e = if gully {
                    c.reach.max(c.reach_damp)
                } else {
                    c.reach
                };
                if lx < c.min_x - e || lx > c.max_x + e || lz < c.min_z - e || lz > c.max_z + e {
                    continue;
                }
                let (d, t) = seg_dist(lx, lz, c);
                if gully {
                    let edge = if c.lake { (d - c.radius).max(0.0) } else { d };
                    if edge < acc.nearest {
                        acc.nearest = edge;
                    }
                    if lx < c.min_x - c.reach
                        || lx > c.max_x + c.reach
                        || lz < c.min_z - c.reach
                        || lz > c.max_z + c.reach
                    {
                        continue;
                    }
                }
                let flux = hooks::lerp(t, c.fa, c.fb);
                let (w_half, est) = if c.lake {
                    (c.radius, 0.0)
                } else {
                    self.chan_width_est(level, c, flux, t)
                };
                let score = d - w_half;
                let better = acc.best.is_none_or(|b| score < b.score);
                if better || (d < c.reach && score < hp.blend_reach) {
                    let cand = Best {
                        score,
                        d,
                        w_half,
                        bank: if c.lake {
                            hp.lake_bank * w_half
                        } else {
                            hp.bank * w_half
                        },
                        t,
                        wa: c.wa,
                        wb: c.wb,
                        ei: c.ei,
                        ej: c.ej,
                        s0: c.s0,
                        s1: c.s1,
                        flux,
                        lake: c.lake,
                        split: c.split,
                        level,
                        lim: c.reach,
                        est,
                    };
                    if d < c.reach && score < hp.blend_reach {
                        acc.push_alt(cand);
                    }
                    if better {
                        acc.best = Some(cand);
                    }
                }
            }
        }
    }

    // ----- columns ---------------------------------------------------------------------------

    /// The Formula 9 column at (x, z) with rivers, lakes and gullies applied. Pure function of
    /// the seed, parameters and position; cheap after the first call in an area (per-thread
    /// caches, see [`Self::cache_stats`]).
    #[must_use]
    pub fn sample_column(&self, x: f64, z: f64) -> HydroColumn {
        let integer = x.fract() == 0.0 && z.fract() == 0.0;
        if !integer {
            return self.compute_column(x, z);
        }
        let (xi, zi) = (x as i32, z as i32);
        let ix = col_slot_index(xi, zi);
        let hit = H_COLS.with(|m| {
            let m = m.borrow();
            m.get(ix)
                .filter(|s| s.id == self.id && s.xi == xi && s.zi == zi)
                .map(|s| s.col)
        });
        if let Some(c) = hit {
            return c;
        }
        let c = self.compute_column(x, z);
        H_COLS.with(|m| {
            let mut m = m.borrow_mut();
            if m.is_empty() {
                m.resize(
                    COLS_SLOTS,
                    ColSlot {
                        id: 0,
                        xi: 0,
                        zi: 0,
                        col: c,
                    },
                );
            }
            m[ix] = ColSlot {
                id: self.id,
                xi,
                zi,
                col: c,
            };
        });
        c
    }

    fn compute_column(&self, x: f64, z: f64) -> HydroColumn {
        self.compute_column_dbg(x, z).0
    }

    /// The column plus how the channel step treated it. Same code path as `sample_column`.
    #[cfg(any(test, feature = "test-support"))]
    #[must_use]
    pub fn debug_column(&self, x: f64, z: f64) -> (HydroColumn, ColumnDebug) {
        self.compute_column_dbg(x, z)
    }

    #[inline]
    fn compute_column_dbg(&self, x: f64, z: f64) -> (HydroColumn, ColumnDebug) {
        let mut dbg = ColumnDebug::default();
        let hp = &self.hp;
        let (base, tr) = self.field.hk_column_traced_cached(x, z);
        let (wx, wz) = (tr.wx, tr.wz);
        let m = f64::from(base.mountain);
        let h0 = f64::from(base.height);
        // Superset of the real gully test (which runs on the damped height, up to a couple of
        // blocks lower): decides whether the search must reach out to the damping distance.
        let gully_cand = m > hp.gully_mountain_min && h0 > SEA_LEVEL + hp.gully_min_above_sea - 2.0;

        let mut acc = Acc {
            best: None,
            nearest: f64::INFINITY,
            alts: [None; ALTS],
        };
        CELLS.with(|cells| {
            let mut cells = cells.borrow_mut();
            if cells.is_empty() {
                cells.extend((0..CELL_SLOTS).map(|_| CellSlot {
                    key: (0, 0, 0, 0),
                    chans: Vec::new(),
                }));
            }
            for level in 0..3u8 {
                let (lx, lz) = tr.lw[level as usize];
                let sp = self.lv[level as usize].spacing;
                let (ci, cj) = ((lx / sp).floor() as i32, (lz / sp).floor() as i32);
                self.scan_level(level, lx, lz, ci, cj, gully_cand, &mut acc, &mut cells);
            }
        });

        let in_bank = acc.best.is_some_and(|b| b.d < b.bank);
        let mut out = HydroColumn {
            base,
            river_water_y: NO_WATER,
            river_is_lake: false,
            river_is_split: false,
            river_flux: 0.0,
            river_half_width: 0.0,
            river_distance: f32::INFINITY,
            river_level: NO_LEVEL,
        };
        if let Some(b) = acc.best {
            out.river_is_lake = b.lake;
            out.river_is_split = b.split;
            out.river_flux = b.flux as f32;
            out.river_half_width = b.w_half as f32;
            out.river_distance = b.d as f32;
            out.river_level = b.level;
        }
        if !in_bank && !gully_cand {
            dbg.h_pre = h0;
            return (out, dbg);
        }

        let mut h = h0;
        let land = h0 >= SEA_LEVEL;
        // Roughness damping inside the bank.
        if land && let Some(b) = acc.best.filter(|b| b.d < b.bank) {
            let rock_damp = hooks::smoothstep(b.d, hp.rock_damp_inner * b.w_half, b.bank);
            if tr.rock > 0.0 && rock_damp < 1.0 {
                // Exact: F9's own pre-rock height and rock term from the trace.
                // Damping never raises the ground (no levees).
                h = (tr.pre_rock + tr.rock * tr.rock_noise * rock_damp).min(h);
            }
        }
        // Gullies on mountain slopes, damped near channels.
        if m > hp.gully_mountain_min && h > SEA_LEVEL + hp.gully_min_above_sea {
            let wl = hp.gully_wavelength;
            let (nv, gx, gz) = gnoise_deriv(self.hydro_salt(GULLY_SALT), wx / wl, wz / wl);
            let grad_mag = (gx * gx + gz * gz).sqrt();
            if grad_mag > hp.gully_grad_lo {
                let inv = 1.0 / grad_mag;
                let (nx, nz) = (gx * inv, gz * inv);
                let (wc0, wc1, wc2) = hp.gully_wave;
                let wave = 0.5 + 0.5 * (nx * wc0 + nz * wc1 + wc2 * nv).cos();
                let gully = -hp.gully_amp
                    * m
                    * hooks::smoothstep(grad_mag, hp.gully_grad_lo, hp.gully_grad_hi)
                    * wave
                    * wave;
                h += gully * hooks::smoothstep(acc.nearest, hp.gully_damp.0, hp.gully_damp.1);
            }
        }
        // Channel cross-section, on land only. Perched channels (ground far below the water)
        // get neither water nor bank shaping.
        dbg.h_pre = h;
        if land
            && h > SEA_LEVEL - 1.0
            && let Some(b) = acc.best.filter(|b| b.d < b.bank)
        {
            let (w, blend_dry) = self.blended_water(&b, &acc);
            dbg.water = w;
            let depth = self.depth(b.flux) * (1.0 + (hp.estuary_depth - 1.0) * b.est);
            dbg.perched = h < w - depth - hp.perch_tol || blend_dry;
            if b.d < b.w_half {
                dbg.in_channel = true;
                if !dbg.perched {
                    let t = b.d / b.w_half;
                    let bed = w - depth * (1.0 - t * t);
                    h = h.min(bed);
                    let (h32, w32) = (h as f32, w as f32);
                    if h32 < w32 {
                        out.river_water_y = w32;
                    }
                }
            } else {
                dbg.in_bank = true;
                if !dbg.perched {
                    let tb = ((b.d - b.w_half) / (b.bank - b.w_half)).clamp(0.0, 1.0);
                    let tb2 = tb * tb;
                    if h > w + hp.bank_rise.0 {
                        let target = w + hp.bank_rise.0 + hp.bank_rise.1 * tb2;
                        h = hooks::lerp(tb2, target.min(h), h);
                    } else {
                        h = hooks::lerp(tb2, w + hp.bank_rise.0, h);
                    }
                }
            }
        }
        out.base.height = h as f32;
        (out, dbg)
    }
}

// ---------------------------------------------------------------------------------------------
// Audit API (tests and the proof example)
// ---------------------------------------------------------------------------------------------

/// How the channel step treated a column (proof example and tests).
#[derive(Clone, Copy, Debug, Default)]
pub struct ColumnDebug {
    /// The channel here is perched: no water, no bank shaping.
    pub perched: bool,
    /// Land column inside the channel half width.
    pub in_channel: bool,
    /// Land column in the bank.
    pub in_bank: bool,
    /// Height right before the channel step.
    pub h_pre: f64,
    /// Chosen channel water level (0 if no channel step ran).
    pub water: f64,
}

/// A lake of the network, for the proof example and tests.
#[cfg(any(test, feature = "test-support"))]
#[derive(Clone, Copy, Debug)]
pub struct LakeInfo {
    pub i: i32,
    pub j: i32,
    pub x: f64,
    pub z: f64,
    pub level_y: f64,
    pub radius: f64,
    pub terminal: bool,
}

/// An edge of the network, `from -> to`, with its segment data.
#[cfg(any(test, feature = "test-support"))]
#[derive(Clone, Copy, Debug)]
pub struct NetEdge {
    pub from: (i32, i32),
    pub to: (i32, i32),
    pub ax: f64,
    pub az: f64,
    pub bx: f64,
    pub bz: f64,
    pub wa: f64,
    pub wb: f64,
    pub is_split: bool,
    pub share: f64,
    pub flux_a: f64,
    /// The edge is captured by a higher level's corridor (`wb` is then the parent's water at the
    /// junction, not the target node's level).
    pub captured: bool,
    /// The edge is drawn: not captured at its start (`k == 0`) and active.
    pub drawn: bool,
}

/// Counts from [`KeenisHydro::audit_network`] over a window of lattice nodes.
#[cfg(any(test, feature = "test-support"))]
#[derive(Clone, Debug, Default)]
pub struct NetworkAudit {
    pub nodes: usize,
    pub sea_nodes: usize,
    pub land_nodes: usize,
    /// Land nodes that are lakes (spill lakes, terminal lakes and promoted sinks).
    pub lakes: usize,
    pub terminal_lakes: usize,
    /// Land nodes with no lower key (lakes by promotion).
    pub promoted_sinks: usize,
    /// Land nodes with no primary that are not lakes in any sense.
    pub unexpected_sinks: usize,
    /// Nodes with a split secondary edge.
    pub splits: usize,
    /// Back-edges found by DFS over primary and secondary edges.
    pub cycles: usize,
    /// Edges `u -> v` where `key(v) < key(u)` does not hold.
    pub key_violations: usize,
    /// Edges where `water(v) > water(u)`.
    pub uphill_edges: usize,
    /// Segments whose `wa < wb`.
    pub seg_violations: usize,
    /// Land nodes whose water is above their own raw level (ponded by a downstream step).
    pub raised_nodes: usize,
    /// Water-closure walks that hit the node cap on this thread since the audit started.
    pub walk_cap_hits: u64,
    pub max_share_err: f64,
    pub max_flux: f64,
    /// Land nodes where the node and its 8 neighbours are all fast-path and the hydro primary
    /// equals F9's `down()`, and the number of such nodes.
    pub primary_matches_f9: usize,
    pub fast_path_all: usize,
}

/// DFS frame: a node and its outgoing edges still to visit.
#[cfg(any(test, feature = "test-support"))]
type DfsFrame = ((i32, i32), Vec<(i32, i32)>);

#[cfg(any(test, feature = "test-support"))]
impl KeenisHydro {
    /// Profile samples whose inverse warp failed twice (forward-offset estimate used), calling
    /// thread, so far. Expected 0.
    #[must_use]
    pub fn profile_unwarp_fallbacks() -> u64 {
        PROFILE_FALLBACKS.with(Cell::get)
    }

    /// The (level, edge) ground profile as `(len, f samples, gmin)`, for tests.
    #[must_use]
    pub fn audit_profile(
        &self,
        level: u8,
        i: i32,
        j: i32,
        split: bool,
    ) -> Option<(f64, Vec<f64>, f64, Vec<f64>)> {
        // `len` is the drawn polyline length (captured edges: truncated part plus connector).
        let p = self.profile(level, i, j, split)?;
        Some((
            p.len,
            p.f.iter().map(|&v| f64::from(v)).collect(),
            p.gmin,
            p.a.iter().map(|&v| f64::from(v)).collect(),
        ))
    }

    /// Edge water at position `t` for the edge `(level, i, j, split)` between node levels
    /// `wa >= wb`, as the columns see it.
    #[must_use]
    pub fn audit_edge_water(
        &self,
        level: u8,
        i: i32,
        j: i32,
        split: bool,
        wa: f64,
        wb: f64,
        t: f64,
    ) -> f64 {
        Self::water_at(
            self.profile(level, i, j, split).as_deref(),
            wa,
            wb,
            // `t` is the fraction of the drawn polyline.
            self.profile(level, i, j, split)
                .map_or(0.0, |p| if t >= 1.0 { p.len } else { t * p.len }),
        )
    }

    /// Captures computed on the calling thread whose connector exceeded the gather bound (and
    /// were therefore refused). Expected 0.
    #[must_use]
    pub fn capture_rejects() -> u64 {
        CAPTURE_REJECTS.with(Cell::get)
    }

    /// Sample counters of the calling thread: ground samples of profiles per level (0..3),
    /// capture samples per level (3..6), captures found, 0.
    #[must_use]
    pub fn sample_stats() -> [u64; 8] {
        STAT_SAMPLES.with(Cell::get)
    }

    /// Capture data of an edge for tests: `(k, junction in level coordinates, parent level,
    /// arc length of the truncated part, total drawn length)`.
    #[must_use]
    pub fn audit_capture(&self, level: u8, i: i32, j: i32, split: bool) -> Option<CaptureAudit> {
        let c = self.capture(level, i, j, split)?;
        Some((c.k, (c.jx, c.jz), c.plevel, c.s1, c.s))
    }

    /// Water level of node (level, i, j) (phase 2 closure) and the phase 1 one.
    #[must_use]
    pub fn audit_node_water(&self, level: u8, i: i32, j: i32) -> (f64, f64) {
        (self.water(level, i, j), self.water_old(level, i, j))
    }

    /// Hits of the water-closure walk cap on the calling thread so far.
    #[must_use]
    pub fn walk_cap_hits() -> u64 {
        WALK_CAP_HITS.with(Cell::get)
    }

    /// Check the network over lattice nodes `i` x `j` of `level` (and everything downstream).
    #[must_use]
    pub fn audit_network(
        &self,
        level: u8,
        i: std::ops::RangeInclusive<i32>,
        j: std::ops::RangeInclusive<i32>,
    ) -> NetworkAudit {
        let mut a = NetworkAudit::default();
        let hits0 = Self::walk_cap_hits();
        for nj in j.clone() {
            for ni in i.clone() {
                a.nodes += 1;
                let n = self.node(level, ni, nj);
                if n.elev <= SEA_LEVEL {
                    a.sea_nodes += 1;
                    continue;
                }
                a.land_nodes += 1;
                let sp = self.spill_info(level, ni, nj);
                let dp = self.down_pair(level, ni, nj);
                let lake = sp.is_lake || dp.promoted;
                a.lakes += usize::from(lake);
                a.terminal_lakes += usize::from(sp.terminal);
                a.promoted_sinks += usize::from(dp.promoted);
                if dp.primary.is_none() && !lake {
                    a.unexpected_sinks += 1;
                }
                a.splits += usize::from(dp.secondary.is_some());
                a.max_flux = a.max_flux.max(self.flux(level, ni, nj));
                let wu = self.water(level, ni, nj);
                if wu > self.raw_level(level, ni, nj) {
                    a.raised_nodes += 1;
                }
                let ku = self.key(level, ni, nj);
                let share_err = match dp.secondary {
                    Some(_) => (dp.primary_share + (1.0 - dp.primary_share) - 1.0).abs(),
                    None => (dp.primary_share - 1.0).abs(),
                };
                a.max_share_err = a.max_share_err.max(share_err);
                for (t, split) in [(dp.primary, false), (dp.secondary, true)] {
                    let Some(t) = t else { continue };
                    if self.key(level, t.0, t.1).cmp(&ku) != Ordering::Less {
                        a.key_violations += 1;
                    }
                    // A captured edge ends at its junction; an undrawn or inactive one holds
                    // its node up by nothing.
                    let end = match self.capture(level, ni, nj, split) {
                        None => self.water(level, t.0, t.1),
                        Some(c) if self.active_edge(level, ni, nj, split).is_some() => {
                            self.junction_water(&c)
                        }
                        Some(_) => f64::NEG_INFINITY,
                    };
                    if end > wu {
                        a.uphill_edges += 1;
                    }
                }
                // Segment data (inactive channels are skipped by `node_chans`; check anyway).
                let b = self.node(level, ni, nj);
                for (t, share) in [
                    (dp.primary, dp.primary_share),
                    (dp.secondary, 1.0 - dp.primary_share),
                ] {
                    if let Some(t) = t {
                        let c = self.make_seg(
                            level,
                            (ni, nj),
                            &b,
                            wu,
                            self.flux(level, ni, nj) * share,
                            t,
                            false,
                        );
                        if c.wa < c.wb {
                            a.seg_violations += 1;
                        }
                    }
                }
                // F9 agreement on ordinary neighbourhoods.
                let mut all_fast = true;
                for dj in -1..=1 {
                    for di in -1..=1 {
                        all_fast &= !self.spill_info(level, ni + di, nj + dj).is_lake;
                    }
                }
                if all_fast {
                    a.fast_path_all += 1;
                    if dp.primary == self.field.hk_down(level, ni, nj) {
                        a.primary_matches_f9 += 1;
                    }
                }
            }
        }
        a.cycles = self.count_cycles(level, &i, &j);
        a.walk_cap_hits = Self::walk_cap_hits() - hits0;
        a
    }

    /// Back-edges of a DFS (white/grey/black) from every node of the window, following primary
    /// and secondary edges, at most 4096 nodes per root.
    fn count_cycles(
        &self,
        level: u8,
        i: &std::ops::RangeInclusive<i32>,
        j: &std::ops::RangeInclusive<i32>,
    ) -> usize {
        let mut colour: StdHashMap<(i32, i32), u8> = StdHashMap::new();
        let mut cycles = 0;
        for nj in j.clone() {
            for ni in i.clone() {
                if colour.contains_key(&(ni, nj)) {
                    continue;
                }
                let mut visited = 0;
                let mut stack: Vec<DfsFrame> = Vec::new();
                colour.insert((ni, nj), 1);
                stack.push(((ni, nj), self.edges_of(level, ni, nj)));
                while let Some((node, todo)) = stack.last_mut() {
                    let node = *node;
                    if let Some(next) = todo.pop() {
                        match colour.get(&next).copied() {
                            None if visited < 4096 => {
                                visited += 1;
                                colour.insert(next, 1);
                                let e = self.edges_of(level, next.0, next.1);
                                stack.push((next, e));
                            }
                            Some(1) => cycles += 1,
                            _ => {}
                        }
                    } else {
                        colour.insert(node, 2);
                        stack.pop();
                    }
                }
            }
        }
        cycles
    }

    fn edges_of(&self, level: u8, i: i32, j: i32) -> Vec<(i32, i32)> {
        let dp = self.down_pair(level, i, j);
        [dp.primary, dp.secondary].into_iter().flatten().collect()
    }

    /// Network edges starting at the nodes of the window.
    #[must_use]
    pub fn network_edges(
        &self,
        level: u8,
        i: std::ops::RangeInclusive<i32>,
        j: std::ops::RangeInclusive<i32>,
    ) -> Vec<NetEdge> {
        let mut v = Vec::new();
        for nj in j {
            for ni in i.clone() {
                let a = self.node(level, ni, nj);
                if a.elev <= SEA_LEVEL {
                    continue;
                }
                let dp = self.down_pair(level, ni, nj);
                let fa = self.flux(level, ni, nj);
                let wa = self.water(level, ni, nj);
                for (t, share, split) in [
                    (dp.primary, dp.primary_share, false),
                    (dp.secondary, 1.0 - dp.primary_share, true),
                ] {
                    if let Some(t) = t {
                        let b = self.node(level, t.0, t.1);
                        let cap = self.capture(level, ni, nj, split);
                        v.push(NetEdge {
                            from: (ni, nj),
                            to: t,
                            ax: a.x,
                            az: a.z,
                            bx: b.x,
                            bz: b.z,
                            wa,
                            wb: cap.map_or_else(
                                || self.water(level, t.0, t.1),
                                |c| self.junction_water(&c).min(wa),
                            ),
                            is_split: split,
                            share,
                            flux_a: fa,
                            captured: cap.is_some(),
                            drawn: self.active_edge(level, ni, nj, split).is_some(),
                        });
                    }
                }
            }
        }
        v
    }

    /// Lake nodes (spill lakes, terminal lakes, promoted sinks) of the window.
    #[must_use]
    pub fn lake_nodes(
        &self,
        level: u8,
        i: std::ops::RangeInclusive<i32>,
        j: std::ops::RangeInclusive<i32>,
    ) -> Vec<LakeInfo> {
        let mut v = Vec::new();
        for nj in j {
            for ni in i.clone() {
                let (nc, _) = self.node_chans(level, ni, nj);
                if let Some(l) = nc.lake {
                    let sp = self.spill_info(level, ni, nj);
                    let dp = self.down_pair(level, ni, nj);
                    v.push(LakeInfo {
                        i: ni,
                        j: nj,
                        x: l.ax,
                        z: l.az,
                        level_y: l.wa,
                        radius: l.radius,
                        terminal: sp.terminal || dp.promoted,
                    });
                }
            }
        }
        v
    }
}

// ---------------------------------------------------------------------------------------------
// Channel lookup and centreline tracing (phase 2 audit API)
// ---------------------------------------------------------------------------------------------

/// Which channel: the lattice node it starts at, its level and its kind.
#[cfg(any(test, feature = "test-support"))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChanId {
    pub level: u8,
    pub i: i32,
    pub j: i32,
    /// A split secondary of node (i, j).
    pub split: bool,
    /// The lake disk of node (i, j).
    pub lake: bool,
    /// 0: the edge (or the truncated part of a captured edge), 1: the connector to the junction.
    pub piece: u8,
}

/// The nearest active channel of one level at a point, as `scan_level` would rank it
/// (smallest `d - w_half`, same tie-breaks).
#[cfg(any(test, feature = "test-support"))]
#[derive(Clone, Copy, Debug)]
pub struct NearChan {
    /// Distance to the centre line (lakes: to the centre), level coordinates.
    pub d: f64,
    /// Position along the segment, 0 at the source node.
    pub t: f64,
    pub w_half: f64,
    /// Bank reach (`bank * w_half`, lakes `lake_bank * radius`).
    pub bank: f64,
    /// Water level of the edge profile at `t` (lakes: the lake level).
    pub water: f64,
    pub flux: f64,
    pub lake: bool,
    pub split: bool,
    pub level: u8,
    pub edge: ChanId,
}

/// A river mouth on the hydro graph: the exact shoreline crossing (`s_sea`) of a drawn
/// sea-ending channel edge, mapped to world coordinates.
#[derive(Clone, Copy, Debug)]
pub struct HydroMouth {
    /// World coordinates of the shoreline crossing.
    pub x: f64,
    pub z: f64,
    /// Unit seaward direction vector in world coordinates.
    pub dx: f64,
    pub dz: f64,
    /// Hydro level (`0..=2`).
    pub level: u8,
    /// Starting lattice node of the sea-ending edge.
    pub i: i32,
    pub j: i32,
    /// Whether this mouth comes from a split secondary edge.
    pub split: bool,
    /// Flux at the shoreline crossing.
    pub flux: f64,
    /// Hydro channel half-width at the shoreline crossing (before estuary widening).
    pub w_half: f64,
    /// Total upstream land arc length (blocks) from the farthest drawn head to this mouth.
    pub upstream_len: f64,
}

/// A drawn river head on the hydro graph (a node with a drawn outgoing edge and no drawn
/// uncaptured incoming edge on the same level).
#[derive(Clone, Copy, Debug)]
pub struct HydroHead {
    /// World coordinates of the head node.
    pub x: f64,
    pub z: f64,
    /// World field elevation at the head.
    pub elev: f64,
    /// Hydro level (`0..=2`).
    pub level: u8,
    pub i: i32,
    pub j: i32,
    /// Whether this head was explicitly flagged as a coastal spring.
    pub is_spring: bool,
}

impl KeenisHydro {
    /// World (x, z) to `level`'s warped coordinates (origin, top warp, the level's bend warp).
    #[must_use]
    pub fn world_to_level(&self, level: u8, x: f64, z: f64) -> (f64, f64) {
        let (sx, sz) = self.field.hk_world_to_shape(x, z);
        self.field.hk_level_warp(level, sx, sz)
    }

    /// Map a level-space point `(lx, lz)` back to world coordinates `(wx, wz)`.
    fn level_to_world(&self, level: u8, lx: f64, lz: f64) -> Option<(f64, f64)> {
        let q = self.field.hk_level_unwarp(level, lx, lz, None)?;
        self.field.hk_unwarp_top(q.0, q.1, None)
    }

    /// Longest continuous upstream land arc length (level-space blocks) feeding node
    /// `(level, i, j)` along drawn, uncaptured edges.
    fn upstream_land_len(&self, level: u8, i: i32, j: i32, depth: u8) -> f64 {
        if depth == 0 {
            return 0.0;
        }
        let mut best = 0.0f64;
        let a = self.node(level, i, j);
        for dj in -1..=1 {
            for di in -1..=1 {
                if di == 0 && dj == 0 {
                    continue;
                }
                let (ni, nj) = (i + di, j + dj);
                let p = self.node(level, ni, nj);
                if p.elev <= SEA_LEVEL {
                    continue;
                }
                let dp = self.down_pair(level, ni, nj);
                for (split, target) in [(false, dp.primary), (true, dp.secondary)] {
                    if target != Some((i, j)) {
                        continue;
                    }
                    if self.captured(level, ni, nj, split) {
                        continue;
                    }
                    if self.active_edge(level, ni, nj, split).is_none() {
                        continue;
                    }
                    if self
                        .profile(level, ni, nj, split)
                        .is_some_and(|pr| pr.s_sea.is_finite())
                    {
                        continue;
                    }
                    let seg_len = (a.x - p.x).hypot(a.z - p.z);
                    let total = seg_len + self.upstream_land_len(level, ni, nj, depth - 1);
                    best = best.max(total);
                }
            }
        }
        best
    }

    /// Bounding lattice index range `(i0, i1, j0, j1)` for `level` covering world rectangle
    /// `[x0, x1) x [z0, z1)`.
    fn rect_lattice_bounds(&self, level: u8, x0: f64, z0: f64, x1: f64, z1: f64) -> (i32, i32, i32, i32) {
        let sp = self.lv[level as usize].spacing;
        let nx = (((x1 - x0) / 256.0).ceil() as usize).max(1);
        let nz = (((z1 - z0) / 256.0).ceil() as usize).max(1);
        let (mut bx0, mut bx1, mut bz0, mut bz1) = (f64::MAX, f64::MIN, f64::MAX, f64::MIN);
        let mut add = |x: f64, z: f64| {
            let (lx, lz) = self.world_to_level(level, x, z);
            bx0 = bx0.min(lx);
            bx1 = bx1.max(lx);
            bz0 = bz0.min(lz);
            bz1 = bz1.max(lz);
        };
        for k in 0..=nx {
            let x = x0 + (x1 - x0) * k as f64 / nx as f64;
            add(x, z0);
            add(x, z1);
        }
        for k in 0..=nz {
            let z = z0 + (z1 - z0) * k as f64 / nz as f64;
            add(x0, z);
            add(x1, z);
        }
        let pad = 0.35 * sp;
        (
            ((bx0 - pad) / sp).floor() as i32 - 1,
            ((bx1 + pad) / sp).floor() as i32 + 1,
            ((bz0 - pad) / sp).floor() as i32 - 1,
            ((bz1 + pad) / sp).floor() as i32 + 1,
        )
    }

    /// All drawn river mouths (exact shoreline crossings of drawn sea-ending hydro edges) whose
    /// world position lies in `[x0, x1) x [z0, z1)`.
    #[must_use]
    pub fn mouths_in_rect(&self, x0: f64, z0: f64, x1: f64, z1: f64) -> Vec<HydroMouth> {
        let mut out = Vec::new();
        for level in 0..3u8 {
            let (i0, i1, j0, j1) = self.rect_lattice_bounds(level, x0, z0, x1, z1);
            for j in j0..=j1 {
                for i in i0..=i1 {
                    let (nc, split) = self.node_chans(level, i, j);
                    for chan in [nc.seg, split.map(|s| s.seg)].into_iter().flatten() {
                        if !chan.s_sea.is_finite() || chan.s1 <= 1.0 {
                            continue;
                        }
                        let Some((mx, mz)) = self.level_to_world(level, chan.bx, chan.bz) else {
                            continue;
                        };
                        if mx < x0 || mx >= x1 || mz < z0 || mz >= z1 {
                            continue;
                        }
                        let seg_dx = chan.bx - chan.ax;
                        let seg_dz = chan.bz - chan.az;
                        let seg_len = seg_dx.hypot(seg_dz);
                        if seg_len < 1e-6 {
                            continue;
                        }
                        let back = seg_len.min(12.0);
                        let ux = chan.bx - seg_dx * (back / seg_len);
                        let uz = chan.bz - seg_dz * (back / seg_len);
                        let (dx, dz) = self
                            .level_to_world(level, ux, uz)
                            .and_then(|(px, pz)| {
                                let (vx, vz) = (mx - px, mz - pz);
                                let vl = vx.hypot(vz);
                                (vl > 1e-6).then_some((vx / vl, vz / vl))
                            })
                            .unwrap_or((seg_dx / seg_len, seg_dz / seg_len));
                        let upstream_len = chan.s1 + self.upstream_land_len(level, i, j, 32);
                        let w_half = self.half_width(level, chan.fb);
                        out.push(HydroMouth {
                            x: mx,
                            z: mz,
                            dx,
                            dz,
                            level,
                            i,
                            j,
                            split: chan.split,
                            flux: chan.fb,
                            w_half,
                            upstream_len,
                        });
                    }
                }
            }
        }
        out
    }

    /// All drawn river heads whose world position lies in `[x0, x1) x [z0, z1)`.
    #[must_use]
    pub fn heads_in_rect(&self, x0: f64, z0: f64, x1: f64, z1: f64) -> Vec<HydroHead> {
        let mut out = Vec::new();
        for level in 0..3u8 {
            let (i0, i1, j0, j1) = self.rect_lattice_bounds(level, x0, z0, x1, z1);
            for j in j0..=j1 {
                for i in i0..=i1 {
                    let (nc, split) = self.node_chans(level, i, j);
                    if nc.seg.is_none() && split.is_none() {
                        continue;
                    }
                    // Check whether any drawn, uncaptured upstream edge feeds `(i, j)`.
                    let mut has_in = false;
                    'in_check: for dj in -1..=1 {
                        for di in -1..=1 {
                            if di == 0 && dj == 0 {
                                continue;
                            }
                            let (ni, nj) = (i + di, j + dj);
                            let dp = self.down_pair(level, ni, nj);
                            for (is_sp, target) in [(false, dp.primary), (true, dp.secondary)] {
                                if target == Some((i, j))
                                    && !self.captured(level, ni, nj, is_sp)
                                    && self.active_edge(level, ni, nj, is_sp).is_some()
                                    && self
                                        .profile(level, ni, nj, is_sp)
                                        .is_none_or(|p| !p.s_sea.is_finite())
                                {
                                    has_in = true;
                                    break 'in_check;
                                }
                            }
                        }
                    }
                    if has_in {
                        continue;
                    }
                    let a = self.node(level, i, j);
                    let Some((wx, wz)) = self.level_to_world(level, a.x, a.z) else {
                        continue;
                    };
                    if wx < x0 || wx >= x1 || wz < z0 || wz >= z1 {
                        continue;
                    }
                    let elev = f64::from(self.field.sample_column(wx, wz).height);
                    out.push(HydroHead {
                        x: wx,
                        z: wz,
                        elev,
                        level,
                        i,
                        j,
                        is_spring: false,
                    });
                }
            }
        }
        out
    }
}

#[cfg(any(test, feature = "test-support"))]
impl KeenisHydro {
    /// The nearest active channel (primary or split segment, or lake disk) of `level` at level
    /// coordinates `(lx, lz)`: the same gather window, reach test and ranking as `build_cell` +
    /// `scan_level`'s non-gully path, so it returns the channel the column search would pick
    /// among this level's channels. It never touches the `CELLS` cache, so it can be called from
    /// anywhere (also from inside column code).
    pub(crate) fn nearest_chan(&self, level: u8, lx: f64, lz: f64) -> Option<NearChan> {
        let n = self.nearest_active(level, lx, lz)?;
        let c = n.chan;
        Some(NearChan {
            d: n.d,
            t: n.t,
            w_half: n.w_half,
            bank: n.bank,
            water: self.chan_water(level, &c, n.t),
            flux: n.flux,
            lake: c.lake,
            split: c.split,
            level,
            edge: ChanId {
                level,
                i: c.ei,
                j: c.ej,
                split: c.split,
                lake: c.lake,
                piece: c.piece,
            },
        })
    }

    /// Test-support wrapper of the crate-internal `nearest_chan`.
    #[must_use]
    pub fn audit_nearest_chan(&self, level: u8, lx: f64, lz: f64) -> Option<NearChan> {
        self.nearest_chan(level, lx, lz)
    }

    /// F9's shape height after all three carves (before the rock term) at world (x, z).
    #[must_use]
    pub fn f9_shape_height(&self, x: f64, z: f64) -> f64 {
        let (sx, sz) = self.field.hk_world_to_shape(x, z);
        self.field.hk_shape_height(sx, sz)
    }

    /// Every active primary and split channel of levels 0..=2 that can reach the world window
    /// `[x0, x1) x [z0, z1)`, with its centre line sampled every `step` level-coordinate blocks
    /// (plus both end points) and mapped back to world coordinates by the inverse warps.
    ///
    /// The window is mapped to each level's coordinates (forward warps of the corners and of
    /// boundary points every 256 blocks, bounding box, padded by `0.35 * spacing`), and every
    /// node whose cell lies in that range, plus one cell around it, is visited. Each edge keeps
    /// its full ordered point list (points outside the window are flagged `inside = false`).
    /// Lakes are not traced. Samples whose unwarp fails are dropped and counted in
    /// [`TracedEdge::unwarp_fails`]. Output order: level, then node `j`, `i`, primary before split.
    ///
    /// # Panics
    /// Panics if `step` is not positive.
    #[must_use]
    pub fn trace_channels(&self, x0: f64, z0: f64, x1: f64, z1: f64, step: f64) -> Vec<TracedEdge> {
        assert!(step > 0.0, "step must be positive");
        let mut border: Vec<(f64, f64)> = Vec::new();
        let nx = (((x1 - x0) / 256.0).ceil() as usize).max(1);
        let nz = (((z1 - z0) / 256.0).ceil() as usize).max(1);
        for k in 0..=nx {
            let x = x0 + (x1 - x0) * k as f64 / nx as f64;
            border.push((x, z0));
            border.push((x, z1));
        }
        for k in 0..=nz {
            let z = z0 + (z1 - z0) * k as f64 / nz as f64;
            border.push((x0, z));
            border.push((x1, z));
        }
        let mut out = Vec::new();
        for level in 0..3u8 {
            let sp = self.lv[level as usize].spacing;
            let (mut bx0, mut bx1, mut bz0, mut bz1) = (f64::MAX, f64::MIN, f64::MAX, f64::MIN);
            for &(x, z) in &border {
                let (lx, lz) = self.world_to_level(level, x, z);
                bx0 = bx0.min(lx);
                bx1 = bx1.max(lx);
                bz0 = bz0.min(lz);
                bz1 = bz1.max(lz);
            }
            let pad = 0.35 * sp;
            let (bx0, bx1, bz0, bz1) = (bx0 - pad, bx1 + pad, bz0 - pad, bz1 + pad);
            let (i0, i1) = ((bx0 / sp).floor() as i32 - 1, (bx1 / sp).floor() as i32 + 1);
            let (j0, j1) = ((bz0 / sp).floor() as i32 - 1, (bz1 / sp).floor() as i32 + 1);
            for j in j0..=j1 {
                for i in i0..=i1 {
                    let (nc, split) = self.node_chans(level, i, j);
                    let dp = self.down_pair(level, i, j);
                    for (chan, conn, target) in [
                        (nc.seg, nc.conn, dp.primary),
                        (
                            split.map(|s| s.seg),
                            split.and_then(|s| s.conn),
                            dp.secondary,
                        ),
                    ] {
                        let (Some(c), Some(t)) = (chan, target) else {
                            continue;
                        };
                        let (mnx, mxx, mnz, mxz) =
                            conn.map_or((c.min_x, c.max_x, c.min_z, c.max_z), |k| {
                                (
                                    c.min_x.min(k.min_x),
                                    c.max_x.max(k.max_x),
                                    c.min_z.min(k.min_z),
                                    c.max_z.max(k.max_z),
                                )
                            });
                        if mxx < bx0 || mnx > bx1 || mxz < bz0 || mnz > bz1 {
                            continue;
                        }
                        out.push(self.trace_edge(
                            level,
                            (i, j),
                            t,
                            (&c, conn.as_ref()),
                            (x0, z0, x1, z1),
                            step,
                        ));
                    }
                }
            }
        }
        out
    }

    fn trace_edge(
        &self,
        level: u8,
        from: (i32, i32),
        target: (i32, i32),
        (c, conn): (&Chan, Option<&Chan>),
        win: (f64, f64, f64, f64),
        step: f64,
    ) -> TracedEdge {
        let tn = self.node(level, target.0, target.1);
        let target_sea = tn.elev <= SEA_LEVEL;
        let target_lake = !target_sea
            && (self.spill_info(level, target.0, target.1).is_lake
                || self.down_pair(level, target.0, target.1).promoted);
        let cap = self.capture(level, from.0, from.1, c.split);
        let mut edge = TracedEdge {
            level,
            i: from.0,
            j: from.1,
            target,
            is_split: c.split,
            target_sea,
            target_lake,
            junction: conn.is_some(),
            parent_id: cap.map(|k| ChanId {
                level: k.plevel,
                i: k.pi,
                j: k.pj,
                split: k.psplit,
                lake: k.plake,
                piece: k.ppiece,
            }),
            parent_water_at_j: f64::NAN,
            unwarp_fails: 0,
            points: Vec::new(),
        };
        let mut gq: Option<(f64, f64)> = None;
        let mut gw: Option<(f64, f64)> = None;
        let total = conn.map_or(c.s1, |k| k.s1);
        for (piece, ch) in [Some(c), conn].into_iter().flatten().enumerate() {
            let (dx, dz) = (ch.bx - ch.ax, ch.bz - ch.az);
            let len = dx.hypot(dz);
            let n = ((len / step).ceil() as usize).max(1);
            let first = usize::from(piece == 1);
            for k in first..=n {
                let t = k as f64 / n as f64;
                let (lx, lz) = (ch.ax + t * dx, ch.az + t * dz);
                let Some(q) = self.field.hk_level_unwarp(level, lx, lz, gq) else {
                    edge.unwarp_fails += 1;
                    continue;
                };
                let Some(w) = self.field.hk_unwarp_top(q.0, q.1, gw) else {
                    edge.unwarp_fails += 1;
                    continue;
                };
                gq = Some(q);
                gw = Some(w);
                let flux = hooks::lerp(t, ch.fa, ch.fb);
                let mut parent: Option<NearChan> = None;
                for pl in 0..level {
                    let (px, pz) = self.field.hk_level_warp(pl, q.0, q.1);
                    if let Some(nc) = self.nearest_chan(pl, px, pz)
                        && parent.is_none_or(|b| nc.d - nc.w_half < b.d - b.w_half)
                    {
                        parent = Some(nc);
                    }
                }
                // Position along the whole drawn polyline (0 at the node, 1 at the end).
                let tt = if total > 0.0 {
                    Self::arc_of(ch.s0, ch.s1, t) / total
                } else {
                    t
                };
                if conn.is_some()
                    && piece == 1
                    && k == n
                    && let Some(cp) = cap
                {
                    let (px, pz) = self.field.hk_level_warp(cp.plevel, q.0, q.1);
                    if let Some(nc) = self.nearest_chan(cp.plevel, px, pz) {
                        edge.parent_water_at_j = nc.water;
                    }
                }
                edge.points.push(TracedPoint {
                    x: w.0,
                    z: w.1,
                    t: tt,
                    w: self.chan_water(level, ch, t),
                    flux,
                    w_half: self.chan_half_width(level, ch, flux, t),
                    level,
                    split: c.split,
                    inside: w.0 >= win.0 && w.0 < win.2 && w.1 >= win.1 && w.1 < win.3,
                    parent,
                });
            }
        }
        edge
    }
}

/// One sample of a traced centre line.
#[cfg(any(test, feature = "test-support"))]
#[derive(Clone, Copy, Debug)]
pub struct TracedPoint {
    /// World position.
    pub x: f64,
    pub z: f64,
    /// Position along the segment, 0 at the source node, 1 at the target.
    pub t: f64,
    /// Water level of the edge profile at `t`.
    pub w: f64,
    pub flux: f64,
    pub w_half: f64,
    pub level: u8,
    pub split: bool,
    /// Whether the point lies in the traced world window.
    pub inside: bool,
    /// For level >= 1: the nearest active channel among the lower levels (smallest `d - w_half`,
    /// lower level wins ties), looked up in that level's coordinates.
    pub parent: Option<NearChan>,
}

/// One traced network edge (level `level`, from node `(i, j)` to `target`).
#[cfg(any(test, feature = "test-support"))]
#[derive(Clone, Debug)]
pub struct TracedEdge {
    pub level: u8,
    pub i: i32,
    pub j: i32,
    pub target: (i32, i32),
    pub is_split: bool,
    /// The target node is a sea node (`elev <= SEA_LEVEL`).
    pub target_sea: bool,
    /// The target node is a lake node (spill lake, terminal lake or promoted sink).
    pub target_lake: bool,
    /// A captured edge: the polyline is the truncated edge plus the connector to the junction
    /// (its last point), and `parent_id` is the channel it joins.
    pub junction: bool,
    pub parent_id: Option<ChanId>,
    /// Water level of the parent channel at the junction (nearest-channel query at the last
    /// point, independent of the capture's own bookkeeping); NaN when not a junction.
    pub parent_water_at_j: f64,
    /// Samples dropped because an inverse warp did not converge.
    pub unwarp_fails: u32,
    /// Ordered from the source node to the target node.
    pub points: Vec<TracedPoint>,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn keep_pair(seed: u64) -> (KeenisHydro, KeenisHydro) {
        let off = KeenisHydro::new(seed);
        let on = KeenisHydro::new(seed);
        on.field().keep_traces(true);
        (off, on)
    }

    /// Integer columns over a few thousand points (river and lake country included) plus some
    /// fractional ones.
    fn keep_points() -> Vec<(f64, f64)> {
        let mut v = Vec::new();
        // The hydro gate window (its lakes are known to be in reach), strided.
        for k in 0..8000 {
            v.push((
                f64::from(k % 100) * 40.0 - 2048.0,
                f64::from(k / 100) * 50.0 - 2048.0,
            ));
        }
        for k in 0..4000 {
            v.push((
                f64::from(k % 80) * 37.0 - 3500.0,
                f64::from(k / 80) * 41.0 - 400.0,
            ));
        }
        for k in 0..400 {
            v.push((
                f64::from(k % 20) * 211.5 + 0.25,
                f64::from(k / 20) * 173.0 - 0.5,
            ));
        }
        v
    }

    #[test]
    fn keep_traces_flag_changes_nothing() {
        let (off, on) = keep_pair(42069);
        let (mut rivers, mut lakes) = (0, 0);
        for (x, z) in keep_points() {
            let a = format!("{:?}", off.field().sample_column(x, z));
            let b = format!("{:?}", on.field().sample_column(x, z));
            assert_eq!(a, b, "F9 ({x},{z})");
            let ha = off.sample_column(x, z);
            let hb = on.sample_column(x, z);
            assert_eq!(format!("{ha:?}"), format!("{hb:?}"), "hydro ({x},{z})");
            rivers += usize::from(ha.river_water_y.is_finite() && !ha.river_is_lake);
            lakes += usize::from(ha.river_is_lake);
        }
        assert!(rivers > 100, "only {rivers} river columns");
        assert!(lakes > 0, "no lake columns");
        eprintln!("keep_traces: {rivers} river columns, {lakes} lake columns");
    }

    #[test]
    fn trace_cache_hit_matches_miss() {
        let (off, on) = keep_pair(42069);
        let mut hits = 0;
        for (x, z) in keep_points() {
            // Sampling the field stores the trace; the very next lookup must hit.
            let _ = on.field().sample_column(x, z);
            let integer = x.fract() == 0.0 && z.fract() == 0.0;
            let hit = crate::field::hooks::trace_cache_get(on.field().hk_id(), x, z);
            assert_eq!(hit.is_some(), integer, "({x},{z})");
            hits += usize::from(hit.is_some());
            let (ca, da) = off.debug_column(x, z);
            let (cb, db) = on.debug_column(x, z);
            assert_eq!(format!("{ca:?}"), format!("{cb:?}"), "col ({x},{z})");
            assert_eq!(format!("{da:?}"), format!("{db:?}"), "dbg ({x},{z})");
        }
        assert!(hits >= 4000);
        // A cached trace equals a fresh one.
        let (c, t) = on.field().hk_column_traced_cached(-3500.0, -400.0);
        let (c2, t2) = on.field().hk_column_traced(-3500.0, -400.0);
        assert_eq!(format!("{c:?}{t:?}"), format!("{c2:?}{t2:?}"));
    }

    #[test]
    fn hydro_params_hash_is_stable_and_pinned() {
        let a = HydroParams::default();
        assert_eq!(hydro_params_hash(&a), hydro_params_hash(&a.clone()));
        let mut b = a.clone();
        b.bank += 0.1;
        assert_ne!(hydro_params_hash(&a), hydro_params_hash(&b));
        let mut c = a.clone();
        c.walk_cap += 1;
        assert_ne!(hydro_params_hash(&a), hydro_params_hash(&c));
        eprintln!("hydro params hash = {:#018x}", default_hydro_params_hash());
        assert_eq!(default_hydro_params_hash(), EXPECTED_HYDRO_PARAMS_HASH);
    }

    #[test]
    fn two_instances_agree_on_1000_columns() {
        let a = KeenisHydro::new(42069);
        let b = KeenisHydro::new(42069);
        for k in 0..1000 {
            let (x, z) = (
                f64::from(k % 40) * 311.3 - 6000.0,
                f64::from(k / 40) * 297.9 - 3000.0,
            );
            assert_eq!(
                a.sample_column(x, z).to_bits(),
                b.sample_column(x, z).to_bits()
            );
            // And a second, cached call equals the first.
            assert_eq!(
                a.sample_column(x, z).to_bits(),
                b.sample_column(x, z).to_bits()
            );
        }
    }

    #[test]
    fn outside_corridors_the_column_is_formula_9() {
        let h = KeenisHydro::new(42069);
        let (mut plain, mut touched) = (0, 0);
        for k in 0..3000 {
            let (x, z) = (
                f64::from(k % 60) * 523.1 - 15000.0,
                f64::from(k / 60) * 487.7 - 12000.0,
            );
            let c = h.sample_column(x, z);
            let f9 = h.field().sample_column(x, z);
            if c.river_level == NO_LEVEL && f64::from(f9.mountain) <= 0.04 {
                assert_eq!(c.base.height.to_bits(), f9.height.to_bits(), "({x},{z})");
                assert!(!c.has_water());
                plain += 1;
            }
            if c.base.height.to_bits() != f9.height.to_bits() {
                touched += 1;
            }
            // Only the height can differ.
            assert_eq!(c.base.continents.to_bits(), f9.continents.to_bits());
            assert_eq!(c.base.river_distance.to_bits(), f9.river_distance.to_bits());
            if c.has_water() {
                assert!(c.river_water_y >= SEA_LEVEL as f32);
                assert!(c.base.height < c.river_water_y);
            }
        }
        eprintln!("plain={plain} touched={touched}");
        assert!(plain > 100);
    }

    #[test]
    fn level0_network_audit_seed_42069() {
        let h = KeenisHydro::new(42069);
        let a = h.audit_network(0, -4..=25, -15..=14);
        eprintln!("{a:#?}");
        assert!(a.land_nodes > 50, "window has no land");
        assert_eq!(a.cycles, 0);
        assert_eq!(a.uphill_edges, 0);
        assert_eq!(a.key_violations, 0);
        assert_eq!(a.unexpected_sinks, 0);
        assert_eq!(a.seg_violations, 0);
        assert!(a.max_share_err <= 1e-12);
        assert_eq!(a.walk_cap_hits, 0);
        assert!(a.fast_path_all > 0);
    }

    /// Phase 2: edge profile properties on real edges of all three levels (both seeds classes).
    #[test]
    fn edge_profiles_are_monotone_slope_limited_and_pinned_to_the_nodes() {
        let h = KeenisHydro::new(crate::seeds::terrain_seed(42069));
        let fb0 = KeenisHydro::profile_unwarp_fallbacks();
        let wins = [
            (0u8, 8..=13, -3..=2),
            (1, 25..=32, -5..=3),
            (2, 80..=87, -4..=1),
        ];
        let (mut edges, mut tight) = (0, 0);
        for (level, wi, wj) in wins {
            for e in h.network_edges(level, wi, wj) {
                if !e.drawn {
                    continue;
                }
                let (wa, wb) = (e.wa, e.wb);
                assert!(wa >= wb, "uphill edge {e:?}");
                let (nw, old) = h.audit_node_water(level, e.from.0, e.from.1);
                assert!(nw == wa, "node water at {e:?}");
                if level == 0 {
                    assert!(nw <= old + 1e-12, "W_new <= W_old at {e:?}");
                }
                let (len, f, gmin, am) = h
                    .audit_profile(level, e.from.0, e.from.1, e.is_split)
                    .expect("profile of a network edge");
                let k = f.len() - 1;
                let ds = len / k as f64;
                assert!(len > 0.0 && ds <= h.params().profile_step[level as usize] + 1e-9);
                for (w, a2) in f.windows(2).zip(am.windows(2)) {
                    assert!(w[1] <= w[0], "envelope rises");
                    assert!(
                        w[0] - w[1] <= a2[1] - a2[0] + 1e-3,
                        "envelope drops too fast"
                    );
                }
                let a_at = |t: f64| {
                    let pos = t * k as f64;
                    let i = (pos.floor() as usize).min(k - 1);
                    am[i] + (am[i + 1] - am[i]) * (pos - i as f64)
                };
                assert!(f[0] >= gmin - 1e-3 || f[k] <= gmin + 1e-3);
                let p =
                    |t: f64| h.audit_edge_water(level, e.from.0, e.from.1, e.is_split, wa, wb, t);
                assert_eq!(p(0.0), wa);
                assert_eq!(p(1.0), wb);
                let lerp_rel = (wa - wb) / am[k];
                let n = 400;
                let mut prev = p(0.0);
                for q in 1..=n {
                    let t = f64::from(q) / f64::from(n);
                    let cur = p(t);
                    assert!(cur <= prev, "non-increasing at t={t}");
                    assert!(cur >= wb, "below the end level");
                    let ds_t = len / f64::from(n);
                    assert!(
                        prev - cur
                            <= lerp_rel.max(1.0) * (a_at(t) - a_at(t - 1.0 / f64::from(n))) + 2e-3, // f is stored as f32
                        "slope bound at t={t}: {}",
                        (prev - cur) / ds_t
                    );
                    prev = cur;
                }
                edges += 1;
                tight += usize::from(wa > f[0] + 1e-3);
            }
        }
        eprintln!("profiles checked on {edges} edges ({tight} with W(a) above the envelope start)");
        assert!(edges >= 90, "expected >= 90 edges, got {edges}");
        assert_eq!(
            KeenisHydro::profile_unwarp_fallbacks(),
            fb0,
            "unwarp fallbacks"
        );
    }

    /// Phase 2 step 2: captured edges end on a parent channel; their water agrees with the
    /// parent's there, they hold their node up by exactly the junction level, no connector
    /// exceeds the gather bound, level 0 is never captured, undrawn edges are not traced.
    #[test]
    fn captures_end_on_the_parent_with_matching_water() {
        let h = KeenisHydro::new(crate::seeds::terrain_seed(42069));
        assert!(h.capture(0, 9, 0, false).is_none());
        let wins = [
            (1u8, 25..=32, -5..=3),
            (1, 26..=30, 0..=4),
            (2, 76..=90, -9..=5),
        ];
        let (mut drawn, mut undrawn, mut checked) = (0, 0, 0);
        for (level, wi, wj) in wins {
            for e in h.network_edges(level, wi, wj) {
                let Some(c) = h.capture(level, e.from.0, e.from.1, e.is_split) else {
                    assert!(!e.captured);
                    continue;
                };
                assert!(e.captured && c.plevel < level);
                if c.k == 0 {
                    assert!(!e.drawn, "an edge starting in the corridor is not drawn");
                    undrawn += 1;
                    continue;
                }
                assert!(c.s > c.s1 && c.s1 > 0.0);
                let conn = (c.jx - c.cx).hypot(c.jz - c.cz);
                assert!(conn <= h.lv[level as usize].conn_max);
                if e.drawn {
                    drawn += 1;
                    let wj = h.junction_water(&c);
                    assert!(e.wa >= wj, "node below its junction");
                    assert_eq!(e.wb.to_bits(), wj.min(e.wa).to_bits());
                    let (_, _, gmin, _) = h
                        .audit_profile(level, e.from.0, e.from.1, e.is_split)
                        .expect("profile of a drawn captured edge");
                    assert!(gmin.is_finite());
                    let p = |t: f64| {
                        h.audit_edge_water(level, e.from.0, e.from.1, e.is_split, e.wa, e.wb, t)
                    };
                    assert_eq!(p(0.0), e.wa);
                    assert_eq!(p(1.0), e.wb);
                }
            }
        }
        let (x0, z0) = (-3584.0, -512.0);
        for e in h
            .trace_channels(x0, z0, x0 + 4096.0, z0 + 4096.0, 2.0)
            .iter()
            .filter(|e| e.junction)
        {
            let last = e.points.last().expect("points");
            assert!(
                (last.w - e.parent_water_at_j).abs() <= 1.0,
                "junction water {} vs parent {}",
                last.w,
                e.parent_water_at_j
            );
            checked += 1;
        }
        eprintln!(
            "captures: {drawn} drawn captured edges, {undrawn} undrawn, {checked} junctions traced"
        );
        assert!(drawn >= 3 && undrawn >= 1 && checked >= 5);
        assert_eq!(KeenisHydro::capture_rejects(), 0);
    }

    #[test]
    fn nearest_chan_matches_the_column_choice() {
        let h = KeenisHydro::new(crate::seeds::terrain_seed(42069));
        let (mut n, mut with_chan) = (0, 0);
        for k in 0..4000 {
            let (x, z) = (
                f64::from(k % 80) * 37.7 - 3500.0,
                f64::from(k / 80) * 41.3 - 400.0,
            );
            let (col, _) = h.debug_column(x, z);
            let (_, tr) = h.field().hk_column_traced(x, z);
            let mut best: Option<NearChan> = None;
            for level in 0..3u8 {
                let (lx, lz) = tr.lw[level as usize];
                if let Some(c) = h.nearest_chan(level, lx, lz)
                    && best.is_none_or(|b| c.d - c.w_half < b.d - b.w_half)
                {
                    best = Some(c);
                }
            }
            n += 1;
            match best {
                None => assert_eq!(col.river_level, NO_LEVEL, "({x},{z})"),
                Some(b) => {
                    with_chan += 1;
                    assert_eq!(b.level, col.river_level, "({x},{z})");
                    assert_eq!((b.d as f32).to_bits(), col.river_distance.to_bits());
                    assert_eq!((b.w_half as f32).to_bits(), col.river_half_width.to_bits());
                    assert_eq!(b.lake, col.river_is_lake);
                    assert_eq!(b.split, col.river_is_split);
                }
            }
        }
        eprintln!(
            "nearest_chan agreed with the column on {with_chan} of {n} points that have a channel"
        );
        assert!(with_chan > 500);
    }

    #[test]
    fn traced_points_round_trip_and_hit_their_level() {
        let seed = crate::seeds::terrain_seed(42069);
        let h = KeenisHydro::new(seed);
        let (x0, z0, size) = (-3584.0, -512.0, 2048.0);
        let edges = h.trace_channels(x0, z0, x0 + size, z0 + size, 2.0);
        let mut fails = 0;
        for level in 0..3u8 {
            let pts: Vec<(&TracedEdge, &TracedPoint)> = edges
                .iter()
                .filter(|e| e.level == level)
                .flat_map(|e| e.points.iter().map(move |p| (e, p)))
                .filter(|(_, p)| p.inside)
                .collect();
            assert!(
                pts.len() >= 200,
                "level {level}: {} inside points",
                pts.len()
            );
            let stride = pts.len() / 200;
            let (mut max_res, mut chosen, mut close, mut n) = (0.0_f64, 0, 0, 0);
            for &(e, p) in pts.iter().step_by(stride).take(200) {
                if e.junction {
                    continue;
                }
                let (nc, sp) = h.node_chans(level, e.i, e.j);
                let ch = if e.is_split {
                    sp.expect("split edge").seg
                } else {
                    nc.seg.expect("primary edge")
                };
                let (lx, lz) = (
                    ch.ax + p.t * (ch.bx - ch.ax),
                    ch.az + p.t * (ch.bz - ch.az),
                );
                let (wx, wz) = h.world_to_level(level, p.x, p.z);
                let res = (wx - lx).hypot(wz - lz);
                max_res = max_res.max(res);
                assert!(res < 1e-3, "level {level} residual {res}");
                let col = h.sample_column(p.x.round(), p.z.round());
                n += 1;
                if col.river_level == level {
                    chosen += 1;
                    if f64::from(col.river_distance) <= 1.5 {
                        close += 1;
                    }
                }
            }
            eprintln!(
                "trace L{level}: {} inside points, max round-trip residual {max_res:.2e}; of {n} sampled: column picks this level on {chosen}, of those distance <= 1.5 on {close}",
                pts.len()
            );
        }
        for e in &edges {
            fails += e.unwarp_fails;
        }
        eprintln!("trace: {} edges, unwarp failures {fails}", edges.len());
        assert_eq!(fails, 0);
    }
}
