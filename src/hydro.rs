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
#![cfg_attr(
    not(any(test, feature = "test-support")),
    allow(dead_code, reason = "legacy F9 column path is used by debug_column under test/test-support")
)]

use crate::field::hooks::{self, HkNode};
use crate::field::{Column, KeenisField, Params, SEA_LEVEL};
use std::cell::{Cell, RefCell};
use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap as StdHashMap};
use std::hash::{BuildHasherDefault, Hash, Hasher};
use std::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};
use std::sync::{Arc, Mutex, OnceLock, PoisonError, RwLock};

/// Version of the hydro layer (the formulas below plus the meaning of [`HydroParams`]).
/// 6 = mouths clipped at [`SHORE_LEVEL`] instead of `SEA_LEVEL`.
/// 7 = Hermite meandering + headwater feathering, continuous waterfalls (`w2-knick-ladder`),
///     organic domain-warped lakes & asymmetric estuaries, and submerged mouth-bar carving.
/// 8 = Swarm v15 Wave-1 delta distributaries, coastal flats/estuaries, waterfall gorge polish.
/// 9 = Swarm v15 Wave-2.5 alpine cirque tarns, paternoster stepped lakes, lowland wetland/bog basins.
/// 10 = Swarm v17 Phase 1 hydro (perch killer, Spec C C1 blend/wetland, mega-delta, gorge smoothing, Wave-1 fixes).
/// 11 = Swarm v17 Phase 2 hydro (Spec D/E/F).
/// 12 = Keenis Hydro v2.1 backbone (Tier-0 Voronoi watershed graph, Tile-BVH, Tier-2 eval/safety, Earth atlas hash fold).
/// 13 = Keenis Hydro v2.2 / Phase 4 river rewrite (L0/L1 hierarchical real-terrain flow router, Priority-Flood lakes,
///      emergent knickpoint waterfalls, vanilla-spread water transitions, slimmed safety projection & PAD=4).
pub const HYDRO_VERSION: u32 = 13;
/// F9 ground height that splits land from sea at a river mouth (`s_sea`, [`HydroMouth`]): ground
/// below it is sea. This is the server's sea line (Pumpkin plans no column whose natural top is
/// below 62), one block under `SEA_LEVEL`. Clipping at `SEA_LEVEL` left the mouth on the dry
/// 62-high beach shelf of flat coasts, up to ~160 blocks short of the water.
pub const SHORE_LEVEL: f64 = SEA_LEVEL - 1.0;
/// Minimum world-space distance (blocks) from the sea (`height < SEA_LEVEL`) for a non-spring
/// river head.
pub const HEAD_MIN_SEA_DIST: f64 = 64.0;
/// Minimum elevation (blocks) for a non-spring river head (`SEA_LEVEL + 4`).
pub const HEAD_MIN_ELEV: f64 = SEA_LEVEL + 4.0;
/// `river_water_y` of a column with no river or lake water on it.
pub const NO_WATER: f32 = f32::NAN;
/// `river_level` of a column with no channel in the search.
pub const NO_LEVEL: u8 = u8::MAX;

/// [`hydro_params_hash`] of the default parameters at [`HYDRO_VERSION`] 13
/// (Keenis Hydro v2.2 / Phase 4 river rewrite + real 28-archetype Earth Water Atlas hash `0x3d536adee1aadc79`). Pinned by a test.
pub const EXPECTED_HYDRO_PARAMS_HASH: u64 = 0x643e_0587_70b7_2f50;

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
    /// Section 14 (carve depth, stream-power model): the water of a river sits `D` below the
    /// uncarved ground, `D = incise_max * carve_scale(S, z, flux)` (see [`carve_scale`]).
    pub incise_max: f64,
    /// Channel slope (world blocks per block) where the incision hump peaks.
    pub incise_slope_peak: f64,
    /// Fraction of the peak incision left on the steepest reaches.
    pub incise_steep: f64,
    /// Height above sea (blocks) by which the base-level factor reaches 1 (0 at sea level).
    pub incise_base_ramp: f64,
    /// Flux at which the drainage-area factor `sqrt(flux / incise_flux_ref)` reaches 1.
    pub incise_flux_ref: f64,
    /// Where the ground falls faster than the water may (`water_slope`), the water drops this
    /// far at a knickpoint (a waterfall) instead of lagging in a trench: the notch depth cap.
    pub knick_lag: f64,
    /// Width (world columns) of the dry band a knickpoint leaves across the river, so the fall
    /// is a gap the server turns into a waterfall and no two wet neighbours straddle it.
    pub knick_gap: f64,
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
            width_cap: [26.0, 26.0, 20.0],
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
            blend_step: 1.0,
            estuary_width: 3.0,
            estuary_cap: 40.0,
            estuary_ramp: 12.0,
            estuary_depth: 1.5,
            incise_max: 24.0,
            incise_slope_peak: 0.3,
            incise_steep: 0.15,
            incise_base_ramp: 48.0,
            incise_flux_ref: 16.0,
            knick_lag: 8.0,
            knick_gap: 1.5,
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
    fnv_f(&mut h, p.incise_max);
    fnv_f(&mut h, p.incise_slope_peak);
    fnv_f(&mut h, p.incise_steep);
    fnv_f(&mut h, p.incise_base_ramp);
    fnv_f(&mut h, p.incise_flux_ref);
    fnv_f(&mut h, p.knick_lag);
    fnv_f(&mut h, p.knick_gap);
    // HYDRO_VERSION 12: fold Earth Water Atlas 64-bit hash into hydro_params_hash for FarView parity.
    fnv(&mut h, &crate::hydro_v21::earth_atlas_hash_u64().to_le_bytes());
    h
}

/// Stream-power carve scale (`docs/HYDRO.md` section 14), 0..=1: how much of `incise_max` a
/// river cuts below the uncarved ground.
///
/// `hump(x) * base(z) * area(flux)` with `x = slope / incise_slope_peak`:
/// * `hump(x) = ((1 - c) 3x + c x^3) / (2 + x^3)`, `c = incise_steep`: rises linearly from 0 on
///   flat ground (detachment-limited incision `E = K A^m S^n`, `n = 1`), peaks near
///   `incise_slope_peak` and falls to `c` on steep reaches, where the bed steps down at
///   knickpoints instead of cutting a slot;
/// * `base(z) = smoothstep(z, 0, incise_base_ramp)`, `z` the height above sea: incision is
///   bounded by the relief above base level, so near sea level the river is alluvial and shallow;
/// * `area(flux) = min(1, sqrt(flux / incise_flux_ref))`: the drainage-area term `A^m`,
///   `m = 0.5`, with hydro's flux as the area proxy.
///
/// Only multiplications, divisions and a square root: bit-identical on every platform.
#[must_use]
pub fn carve_scale(hp: &HydroParams, slope: f64, height_above_sea: f64, flux: f64) -> f64 {
    let x = slope.max(0.0) / hp.incise_slope_peak;
    let c = hp.incise_steep;
    let x3 = x * x * x;
    let hump = ((1.0 - c) * 3.0 * x + c * x3) / (2.0 + x3);
    let base = hooks::smoothstep(height_above_sea, 0.0, hp.incise_base_ramp);
    let area = (flux.max(0.0) / hp.incise_flux_ref).sqrt().min(1.0);
    (hump * base * area).clamp(0.0, 1.0)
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
    /// Signed inner-bend/outer-bend lateral product `bend * lat` in `[-1.0, 1.0]`
    /// (`> 0` inner point bar, `< 0` outer cutbank, `0` straight/lake/none).
    pub river_bend_lat: f32,
    /// Active braided gravel/shingle bar & thread activity in `[0.0, 1.0]` from Hydro v2.1
    /// (`> 0.25` indicates an active bare-gravel braidplain bar or thread).
    pub braid_activity: f32,
    /// True when this column sits on an active flow-path knickpoint waterfall lip
    /// where multi-block vertical falling sheets (`hh - t >= 2`) are physically valid.
    pub is_waterfall_lip: bool,
}

impl Default for HydroColumn {
    #[inline]
    fn default() -> Self {
        Self {
            base: Column::default(),
            river_water_y: NO_WATER,
            river_is_lake: false,
            river_is_split: false,
            river_flux: 0.0,
            river_half_width: 0.0,
            river_distance: f32::INFINITY,
            river_level: NO_LEVEL,
            river_bend_lat: 0.0,
            braid_activity: 0.0,
            is_waterfall_lip: false,
        }
    }
}

impl HydroColumn {
    /// Whether river or lake water sits on this column.
    #[must_use]
    #[inline]
    pub fn has_water(&self) -> bool {
        !self.river_water_y.is_nan()
    }

    /// Whether this column lies on an active braided gravel/shingle bar or thread
    /// (`braid_activity > 0.25`).
    #[must_use]
    #[inline]
    pub fn is_braid_bar(&self) -> bool {
        self.braid_activity > 0.25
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

/// Last solution of a walk's inverse warp: shape point and the level point it solved.
type UnwarpPrev = Option<((f64, f64), (f64, f64))>;

/// Ground profile of one edge (see `docs/HYDRO.md`, sections 8 and 14): the water envelope `f`
/// of the pre-channel ground under the drawn centre line, sampled at `f.len() - 1` equal arc
/// steps, with its incision ceiling `u` and the knickpoints between samples, and the lowest
/// ground sample.
///
/// Inside interval `n` (arc `x` from sample `n`, step `ds`) the ceiling falls linearly at
/// `sigma = (u[n] - u[n+1]) / ds` and the water may fall at `alpha = (a[n+1] - a[n]) / ds`. Where
/// `sigma <= alpha` the envelope is linear between `f[n]` and `f[n+1]`. Otherwise the water falls
/// at `alpha` and, each time it meets the ceiling, drops `lag` at a knickpoint: knickpoints at
/// `x_j = (g0 + j lag) / (sigma - alpha)`, `g0 = u[n] - f[n]`, so the water stays within `lag` of the
/// ceiling (no trench) and the bed steps down like a real steep channel.
struct Profile {
    /// Drawn length in level coordinates: the straight edge, or for a captured edge the
    /// truncated part plus the connector to the junction.
    len: f64,
    f: Vec<f32>,
    /// Incision ceiling `G - D` at each sample.
    u: Vec<f32>,
    /// Cumulative water drop allowed from the start to each sample (see `compute_profile`).
    a: Vec<f32>,
    /// Cumulative knickpoint drop from the start to each sample.
    kc: Vec<f32>,
    /// Total allowed drop of the edge.
    a_tot: f64,
    gmin: f64,
    /// Arc position (level blocks) where the centre line of a level 0 edge that ends in the sea
    /// crosses F9 ground height [`SHORE_LEVEL`] (the shoreline); infinity for every other edge.
    s_sea: f64,
    /// Knickpoint drop (`HydroParams::knick_lag`).
    lag: f64,
    /// Allowed continuous water slope per world column (`HydroParams::water_slope`).
    water_slope: f64,
}

/// Where an arc position lies in a profile: interval, position inside it and the interval's
/// knickpoint geometry.
#[derive(Clone, Copy)]
struct ProfAt {
    n: usize,
    /// Arc from sample `n`.
    x: f64,
    /// Interval length.
    ds: f64,
    /// Ceiling and water fall rates per level block; `knick` when `sigma > alpha`.
    sigma: f64,
    alpha: f64,
    knick: bool,
    /// Gap between ceiling and water at sample `n`.
    g0: f64,
}

impl Profile {
    fn bytes(&self) -> usize {
        std::mem::size_of::<Self>()
            + (self.f.capacity() + self.u.capacity() + self.a.capacity() + self.kc.capacity()) * 4
            + 48
    }

    /// Interval of arc position `s` (`0 < s < len`).
    fn at(&self, s: f64) -> ProfAt {
        let k = self.f.len() - 1;
        let ds = self.len / k as f64;
        let n = ((s / ds).floor().max(0.0) as usize).min(k.saturating_sub(1));
        let mut p = self.interval(n);
        p.x = (s - n as f64 * ds).clamp(0.0, ds);
        p
    }

    /// Interval `n` (`x = 0`).
    fn interval(&self, n: usize) -> ProfAt {
        let k = self.f.len() - 1;
        let ds = self.len / k as f64;
        let (f0, u0, u1) = (
            f64::from(self.f[n]),
            f64::from(self.u[n]),
            f64::from(self.u[(n + 1).min(k)]),
        );
        let al = f64::from(self.a[(n + 1).min(k)]) - f64::from(self.a[n]);
        let (sigma, alpha) = if ds > 0.0 {
            ((u0 - u1) / ds, al.max(0.0) / ds)
        } else {
            (0.0, 0.0)
        };
        ProfAt {
            n,
            x: 0.0,
            ds,
            sigma,
            alpha,
            knick: sigma > alpha && self.lag > 0.0,
            g0: (u0 - f0).max(0.0),
        }
    }

    /// Knickpoints of interval `p` strictly before arc `x` from its start.
    fn knicks_before(p: &ProfAt, lag: f64, x: f64) -> f64 {
        if !p.knick {
            return 0.0;
        }
        let v = x * (p.sigma - p.alpha) - p.g0;
        if v <= 0.0 { 0.0 } else { (v / lag).ceil() }
    }

    /// Ramp width in level arc coordinates for knickpoints in interval `p`.
    /// Smooths moderate valley/gorge slopes where ground barely exceeds `water_slope`
    /// (`world_spacing >= 80` world columns, local slope `<= 1.07`) over `16.0` world columns
    /// into continuous rapids instead of artificial 8m staircase steps, while keeping true steep
    /// mountain cliffs (`world_spacing <= 60`, local slope `>= 1.10`) crisp for waterfall sheets
    /// and plunge pools.
    fn knick_ramp_dx(p: &ProfAt, lag: f64, water_slope: f64) -> f64 {
        const CLIFF_SPACING: f64 = 60.0;
        const VALLEY_SPACING: f64 = 80.0;
        const RAMP_WORLD: f64 = 16.0;
        if !p.knick || p.alpha <= 1e-9 || water_slope <= 1e-9 {
            return 0.0;
        }
        let dx_step = lag / (p.sigma - p.alpha);
        let world_spacing = dx_step * (p.alpha / water_slope);
        let smooth_t = hooks::smoothstep(world_spacing, CLIFF_SPACING, VALLEY_SPACING);
        if smooth_t <= 0.0 {
            return 0.0;
        }
        let desired = RAMP_WORLD * smooth_t * (water_slope / p.alpha);
        desired.min(dx_step).min(p.ds)
    }

    /// Effective knickpoint drop count at arc `x` inside interval `p`.
    /// Exactly `0.0` at `x = 0` and exactly `knicks_before(p, lag, p.ds)` (whole integer) at
    /// `x = p.ds`, ramping each knickpoint linearly over `knick_ramp_dx` inside `[0, p.ds]`.
    fn knicks_drop(p: &ProfAt, lag: f64, water_slope: f64, x: f64) -> f64 {
        if !p.knick {
            return 0.0;
        }
        let ramp_dx = Self::knick_ramp_dx(p, lag, water_slope);
        if ramp_dx <= 1e-9 {
            return Self::knicks_before(p, lag, x);
        }
        let k_tot = Self::knicks_before(p, lag, p.ds) as usize;
        if k_tot == 0 {
            return 0.0;
        }
        let inv_rate = 1.0 / (p.sigma - p.alpha);
        let mut sum = 0.0;
        for m in 0..k_tot {
            let xm = (p.g0 + m as f64 * lag) * inv_rate;
            let end = (xm + 0.5 * ramp_dx).min(p.ds);
            let start = (end - ramp_dx).max(0.0);
            if x >= end {
                sum += 1.0;
            } else if x > start && end > start {
                sum += (x - start) / (end - start);
            }
        }
        sum
    }

    /// Envelope value and cumulative knickpoint drop at arc `s`.
    fn f_kc(&self, s: f64) -> (f64, f64) {
        let k = self.f.len() - 1;
        if s <= 0.0 {
            return (f64::from(self.f[0]), 0.0);
        }
        if s >= self.len {
            return (f64::from(self.f[k]), f64::from(self.kc[k]));
        }
        let p = self.at(s);
        let (a, b) = (f64::from(self.f[p.n]), f64::from(self.f[(p.n + 1).min(k)]));
        let kc0 = f64::from(self.kc[p.n]);
        if p.knick {
            let j = Self::knicks_drop(&p, self.lag, self.water_slope, p.x);
            let v = a - p.alpha * p.x - self.lag * j;
            let kc1 = f64::from(self.kc[(p.n + 1).min(k)]);
            ((v).clamp(b, a), (kc0 + self.lag * j).min(kc1))
        } else {
            let fr = if p.ds > 0.0 { p.x / p.ds } else { 0.0 };
            // `a >= b`; the clamp keeps the result exactly monotone across sample boundaries.
            ((a + (b - a) * fr).clamp(b, a), kc0)
        }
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
    /// `min(L(s), max(wb, f(s), wa - A(s) - K(s)))`, `A` the cumulative allowed drop, `K` the
    /// cumulative knickpoint drop and `L` the node-to-node interpolation that takes each
    /// knickpoint whole (scaled down only if the knickpoints exceed `wa - wb`) and spreads the
    /// rest over `A`.
    fn water(&self, wa: f64, wb: f64, s: f64) -> f64 {
        if s <= 0.0 {
            return wa;
        }
        if s >= self.len {
            return wb;
        }
        let t = s / self.len;
        let at = self.a_at(t);
        let (fv, kc) = self.f_kc(s);
        let ktot = f64::from(self.kc[self.kc.len() - 1]);
        let rem = wa - wb - ktot;
        let lerp = if rem >= 0.0 {
            let u = if self.a_tot > 0.0 { at / self.a_tot } else { t };
            wa - kc - rem * u
        } else {
            wa - (wa - wb) * kc / ktot
        };
        let lerp = lerp.clamp(wb, wa);
        let floor = wb.max(fv).max(wa - at - kc);
        let mut w = lerp.min(floor);
        if self.s_sea.is_finite() && w > SEA_LEVEL {
            // Estuarine tidal backwater grading: smoothly flatten the water surface down to
            // SEA_LEVEL over the coastal reach approaching `s_sea` (even if the downstream
            // lattice node across a bay sits above SEA_LEVEL), preserving exact upstream node
            // continuity (`s = 0`) and strict monotonicity.
            let flat_zone = (self.s_sea * 0.25).min(150.0);
            let ramp_len = (self.s_sea * 0.45).min(200.0);
            let ramp_start = (self.s_sea - flat_zone - ramp_len).max(self.s_sea * 0.12);
            let ramp_end = (self.s_sea - flat_zone).max(ramp_start + 1.0);
            if s > ramp_start {
                let u = hooks::smoothstep(s, ramp_start, ramp_end);
                w = SEA_LEVEL + (w - SEA_LEVEL) * (1.0 - u);
            }
        }
        w
    }

    /// Monotone-preserving smoothed water profile along arc `s`: a symmetric 9-point box average
    /// of [`Self::water`] over `[s - 3.6, s + 3.6]` clamped to `[0, len]`.
    ///
    /// Preserves exact endpoint values (`s = 0 -> wa`, `s = self.len -> wb`) and strict
    /// non-increasing monotonicity everywhere while converting 8-block knickpoint step
    /// discontinuities into smooth, steep rocky cascades (`<= ~3.0 m/block`).
    fn water_smoothed(&self, wa: f64, wb: f64, s: f64) -> f64 {
        if s <= 0.0 {
            return wa;
        }
        if s >= self.len {
            return wb;
        }
        const R: f64 = 3.6;
        const OFF: [f64; 9] = [
            -8.0 / 9.0,
            -6.0 / 9.0,
            -4.0 / 9.0,
            -2.0 / 9.0,
            0.0,
            2.0 / 9.0,
            4.0 / 9.0,
            6.0 / 9.0,
            8.0 / 9.0,
        ];
        let mut sum = 0.0;
        for &o in &OFF {
            let u = (s + R * o).clamp(0.0, self.len);
            sum += self.water(wa, wb, u);
        }
        (sum / 9.0).clamp(wb, wa)
    }

    /// Whether arc `s` lies in the plunge band (`knick_gap` world columns, `water_slope` per
    /// column) just below a true isolated plunging waterfall (> 2.5b drop and >= 12 world columns
    /// between consecutive knickpoints). Dense knickpoint trains (steep rapids) and sub-2.5b
    /// riffles return `false`. The band can reach across a sample into the next interval.
    fn in_knick_gap(&self, wa: f64, wb: f64, s: f64, gap: f64, water_slope: f64) -> bool {
        /// Minimum local drop (blocks) to classify a knickpoint as a true plunging waterfall
        /// rather than a continuous rapid.
        const MIN_FALL_DROP: f64 = 2.5;
        /// Minimum world-column spacing between consecutive knickpoints in an interval; denser
        /// trains coalesce into continuous cascading rapids.
        const MIN_KNICK_SPACING_WORLD: f64 = 12.0;

        if s <= 0.0
            || s >= self.len
            || self.lag <= 0.0
            || gap <= 0.0
            || self.kc.last().is_none_or(|&v| v == 0.0)
        {
            return false;
        }
        let p = self.at(s);
        let last = |q: &ProfAt, x: f64| -> Option<(f64, ProfAt)> {
            let j = Self::knicks_before(q, self.lag, x);
            (j >= 1.0 && q.alpha > 0.0).then(|| {
                (
                    q.n as f64 * q.ds + (q.g0 + (j - 1.0) * self.lag) / (q.sigma - q.alpha),
                    *q,
                )
            })
        };
        // The last knickpoint at or before `s`: in this interval, else in the previous one.
        let (sk, q) = match last(&p, p.x) {
            Some(found) => found,
            None if p.n > 0 => {
                let prev = self.interval(p.n - 1);
                match last(&prev, prev.ds) {
                    Some(found) => found,
                    None => return false,
                }
            }
            None => return false,
        };
        let eff_alpha = q.alpha.max(p.alpha.max(1e-9));
        // Coalesce dense knickpoint trains into continuous rapids.
        let world_spacing = (self.lag / (q.sigma - q.alpha)) * eff_alpha / water_slope;
        if world_spacing < MIN_KNICK_SPACING_WORLD {
            return false;
        }
        // Level arc of `gap` columns: `water_slope / eff_alpha` level blocks per world column.
        let band = gap * water_slope / eff_alpha;
        if s - sk >= band {
            return false;
        }
        let e = 1e-4;
        self.water(wa, wb, sk - e) - self.water(wa, wb, sk + e) > MIN_FALL_DROP
    }

    /// If arc `s` lies immediately downstream of any knickpoint step (`> 0.5` blocks), returns a
    /// smoothly tapered bank containment level starting at the upstream water `water(sk - e)` for
    /// 1 world column right at the lip and easing down to `water(sk + e)` over 3.5 world columns.
    /// Keeps dry bank columns beside a diagonal waterfall/rapid lip from being carved below the
    /// adjacent upstream water surface without creating sawtooth comb walls along steep gorges.
    fn knick_upstream_water(
        &self,
        wa: f64,
        wb: f64,
        s: f64,
        gap: f64,
        water_slope: f64,
    ) -> Option<f64> {
        if s <= 0.0
            || s >= self.len
            || self.lag <= 0.0
            || gap <= 0.0
            || self.kc.last().is_none_or(|&v| v == 0.0)
        {
            return None;
        }
        let p = self.at(s);
        let last = |q: &ProfAt, x: f64| -> Option<(f64, f64)> {
            let j = Self::knicks_before(q, self.lag, x);
            (j >= 1.0 && q.alpha > 0.0).then(|| {
                (
                    q.n as f64 * q.ds + (q.g0 + (j - 1.0) * self.lag) / (q.sigma - q.alpha),
                    q.alpha,
                )
            })
        };
        let (sk, alpha) = match last(&p, p.x) {
            Some(found) => found,
            None if p.n > 0 => {
                let prev = self.interval(p.n - 1);
                last(&prev, prev.ds)?
            }
            None => return None,
        };
        let eff_alpha = alpha.max(p.alpha.max(1e-9));
        let ds_world = (s - sk) * eff_alpha / water_slope;
        let hold_world = gap.max(1.0);
        let fade_world = (hold_world + 2.5).max(3.5);
        if ds_world >= fade_world {
            return None;
        }
        let e = 1e-4;
        let w_up = self.water(wa, wb, sk - e);
        let w_dn = self.water(wa, wb, sk + e);
        if w_up - w_dn <= 0.5 {
            return None;
        }
        if ds_world <= hold_world {
            Some(w_up)
        } else {
            let u = hooks::smoothstep(ds_world, hold_world, fade_world);
            Some(hooks::lerp(u, w_up, w_dn))
        }
    }

    /// Water level ~2.5 world blocks upstream along this channel, used to keep inner dry banks
    /// along steep continuous reaches from being over-carved below an adjacent upstream wet cell.
    fn slope_upstream_water(&self, wa: f64, wb: f64, s: f64, water_slope: f64) -> f64 {
        if s <= 0.0 || s >= self.len || water_slope <= 1e-9 {
            return self.water(wa, wb, s);
        }
        let p = self.at(s);
        if p.alpha <= 1e-9 {
            return self.water(wa, wb, s);
        }
        let ds = 2.5 * water_slope / p.alpha;
        self.water(wa, wb, (s - ds).max(0.0))
    }

    /// Extra bed depth (blocks) for a realistic plunge-pool basin immediately downstream of a
    /// major waterfall drop (`> 3.5` blocks, `>= 10` world columns between knickpoints).
    /// Smoothly rises from 0 at the lip to a peak bowl depth and tapers back to 0 over `6..=14`
    /// world columns, leaving the water surface and channel width unchanged.
    fn plunge_pool_depth(&self, wa: f64, wb: f64, s: f64, water_slope: f64) -> f64 {
        const MIN_PLUNGE_DROP: f64 = 3.5;
        const MIN_PLUNGE_SPACING: f64 = 10.0;

        if s <= 0.0
            || s >= self.len
            || self.lag <= 0.0
            || self.kc.last().is_none_or(|&v| v == 0.0)
        {
            return 0.0;
        }
        let p = self.at(s);
        let last = |q: &ProfAt, x: f64| -> Option<(f64, ProfAt)> {
            let j = Self::knicks_before(q, self.lag, x);
            (j >= 1.0 && q.alpha > 0.0).then(|| {
                (
                    q.n as f64 * q.ds + (q.g0 + (j - 1.0) * self.lag) / (q.sigma - q.alpha),
                    *q,
                )
            })
        };
        let (sk, q) = match last(&p, p.x) {
            Some(found) => found,
            None if p.n > 0 => {
                let prev = self.interval(p.n - 1);
                match last(&prev, prev.ds) {
                    Some(found) => found,
                    None => return 0.0,
                }
            }
            None => return 0.0,
        };
        let eff_alpha = q.alpha.max(p.alpha.max(1e-9));
        let world_spacing = (self.lag / (q.sigma - q.alpha)) * eff_alpha / water_slope;
        if world_spacing < MIN_PLUNGE_SPACING {
            return 0.0;
        }
        let e = 1e-4;
        let half_ramp = 0.5 * Self::knick_ramp_dx(&q, self.lag, water_slope);
        let drop = self.water(wa, wb, (sk - half_ramp - e).max(0.0))
            - self.water(wa, wb, (sk + half_ramp + e).min(self.len));
        if drop <= MIN_PLUNGE_DROP {
            return 0.0;
        }
        let pool_len = (drop * 1.1).clamp(6.0, 14.0).min(0.8 * world_spacing);
        let d_world = (s - sk) * eff_alpha / water_slope;
        if d_world <= 0.0 || d_world >= pool_len {
            return 0.0;
        }
        let u = d_world / pool_len;
        let bowl = (std::f64::consts::PI * u).sin().max(0.0).powf(1.2);
        (0.45 * drop).clamp(1.5, 5.0) * bowl
    }
}

/// Step (blocks) of the forward differences of the world-to-level Jacobian in profiles.
const JAC_H: f64 = 0.5;

/// Profile cache cap: entries per shard set (cleared per shard when exceeded).
const PROF_CAP: usize = 20_000;

/// Entries per cache table before it is cleared (values are pure, so this never changes results).
const CACHE_CAP: usize = 200_000;
/// Slots of the direct-mapped integer-coordinate column cache (256 x 256 columns per thread).
const COLS_SLOTS: usize = 65_536;
/// Side of the spill flood's visited grid (radius at most 8).
const MAXW: usize = 17;
/// Points on the lake rim ring whose lowest ground caps the lake water level.
const LAKE_RIM_POINTS: u32 = 48;
/// Bounds of the organic lake radius modulation (`w_half / radius`).
const LAKE_R_MIN: f64 = 0.42;
const LAKE_R_MAX: f64 = 1.38;
/// Maximum organic estuary width multiplier (`mod_factor` clamp upper bound).
const ESTUARY_MOD_MAX: f64 = 1.28;
/// Proportional coastal mouth widening for L1 (medium coastal rivers) and L2 (coastal creeks)
/// so smaller outlets flare organically instead of slicing narrow vertical slots into the coast.
const ESTUARY_WIDTH_L1: f64 = 1.85;
const ESTUARY_CAP_L1: f64 = 22.0;
const ESTUARY_RAMP_L1: f64 = 9.0;
const ESTUARY_WIDTH_L2: f64 = 1.45;
const ESTUARY_CAP_L2: f64 = 14.0;
const ESTUARY_RAMP_L2: f64 = 7.0;
/// Salt offsets (under `SALT_BASE`) for organic lakes, estuaries, and delta distributaries/flats
/// (disjoint from `MEANDER_SALT`).
const LAKE_SALT_WARP_X: u64 = 471;
const LAKE_SALT_WARP_Z: u64 = 472;
const LAKE_SALT_OUTLINE: u64 = 473;
const ESTUARY_SALT_1: u64 = 480;
const ESTUARY_SALT_2: u64 = 481;
/// Salt offset (under `SALT_BASE`) for branching river delta distributaries.
const DELTA_SALT: u64 = 490;
const DELTA_SALT_1: u64 = 530;
const DELTA_SALT_2: u64 = 531;
/// Salt offsets (under `SALT_BASE`) for glacial tarns, paternoster lake chains, and lowland
/// wetland/bog basins.
const TARN_SALT: u64 = 560;
const TARN_SALT_RADIUS: u64 = 561;
const TARN_SALT_OUTLINE: u64 = 562;
const PATER_SALT: u64 = 570;
const PATER_SALT_OUTLINE: u64 = 575;
const WET_SALT: u64 = 580;
const WET_SALT_WARP_X: u64 = 581;
const WET_SALT_WARP_Z: u64 = 582;
const WET_SALT_OUTLINE: u64 = 583;
const WET_SALT_SLOUGH: u64 = 584;
const WET_SALT_POOL: u64 = 585;
const WET_SALT_HUMMOCK: u64 = 586;
/// Spec D salt offsets (under `SALT_BASE`) for braided estuary shoal islands,
/// floodplain oxbow/scroll-bar paleochannels, and salt-marsh dendritic tidal creeks.
const BRAID_SALT_WX: u64 = 600;
const BRAID_SALT_WZ: u64 = 601;
const BRAID_SALT_MASK: u64 = 602;
const OXBOW_SALT_WARP: u64 = 603;
const OXBOW_SALT_SCROLL: u64 = 604;
const OXBOW_SALT_CRESCENT: u64 = 605;
const MARSH_SALT_WX: u64 = 606;
const MARSH_SALT_WZ: u64 = 607;
const MARSH_SALT_CREEK: u64 = 608;
/// Piece index base for paternoster lake beads hosted on an L1/L2 edge (`200..208`).
const PATER_PIECE_BASE: u8 = 200;
/// Maximum reach (level blocks) of L2 tarns, paternoster beads, and lowland wetlands so `gather`
/// covers every inland water body with zero cell-boundary clipping.
const MAX_L2_EXTRA_LAKE_REACH: f64 = 165.0;

/// Kind of inland lake / basin represented by a `Chan` with `lake == true`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
enum LakeKind {
    /// Spill / promoted depression lake (organic domain-warped basin).
    Spill = 0,
    /// High-altitude glacial tarn nested inside an alpine cirque amphitheater.
    Tarn = 1,
    /// Stepped mountain lake (paternoster bead) along an L1/L2 alpine valley.
    Paternoster = 2,
    /// Shallow irregular lowland wetland / bog basin with anastomosing sloughs & peat hummocks.
    Wetland = 3,
}

/// Cached glacial cirque tarn specification for an L2 lattice node.
#[derive(Clone, Copy, Debug)]
struct TarnSpec {
    /// Tarn water surface elevation (strictly <= lowest rim ground - 0.35).
    water_y: f64,
    /// Base tarn radius in L2 level coordinates.
    radius: f64,
    /// Unit uphill (headwall) direction in L2 level coordinates.
    ux: f64,
    uz: f64,
    /// Local hillside slope magnitude `G` (controls glacial overdeepening & headwall steepness).
    slope: f64,
}

/// One stepped mountain lake (paternoster bead) hosted along an L1/L2 alpine edge.
#[derive(Clone, Copy, Debug)]
struct PaterBead {
    /// Center in level coordinates.
    cx: f64,
    cz: f64,
    /// Unit valley tangent at the bead center.
    tx: f64,
    tz: f64,
    /// Along-valley and cross-valley semi-axes in level coordinates.
    a_semi: f64,
    b_semi: f64,
    /// Arc span `[s_lo, s_hi]` along the edge's `EdgeCurve`.
    s_lo: f64,
    s_hi: f64,
    /// Flat water surface elevation of this bead.
    water_y: f64,
}

/// Cached shallow irregular lowland wetland / bog basin specification for an L2 lattice node.
#[derive(Clone, Copy, Debug)]
struct WetlandSpec {
    /// Flat bog water table elevation (strictly >= SEA_LEVEL + 0.5 and <= rim_min - 0.22).
    water_y: f64,
    /// Semi-axes of the elongated organic basin envelope in L2 level coordinates.
    a_semi: f64,
    b_semi: f64,
    /// Unit principal axis orientation.
    tx: f64,
    tz: f64,
}
/// Maximum lateral spread (level blocks) of a delta distributary fan from its main trunk.
const DELTA_MAX_SPREAD: [f64; 3] = [560.0, 380.0, 220.0];
/// Maximum distributary mini-estuary width modulation factor.
const DELTA_MOD_MAX: f64 = 1.24;

/// Smooth minimum of `a` and `b` with blend radius `k > 0`.
#[inline]
fn smin(a: f64, b: f64, k: f64) -> f64 {
    let h = (0.5 + 0.5 * (b - a) / k).clamp(0.0, 1.0);
    b * (1.0 - h) + a * h - k * h * (1.0 - h)
}
/// Direct-mapped TLS L1 candidate-cell slots per thread.
const CELL_SLOTS: usize = 512;
/// Entries of the capture table before it is cleared.
const CAP_CAP: usize = 60_000;
/// Number of shards in `HydroSharedCache` (power of two for bitmask indexing).
const CACHE_SHARDS: usize = 64;
const SHARD_MASK: usize = CACHE_SHARDS - 1;
/// Sub-cell spatial binning dimension (`8×8 = 64` lazy bins per cell).
const CELL_BIN_DIM: usize = 8;
const CELL_BIN_COUNT: usize = CELL_BIN_DIM * CELL_BIN_DIM;

/// Compact key without `hydro_id` (cache is owned by the `KeenisHydro` instance).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
struct LocalGridKey {
    level: u8,
    i: i32,
    j: i32,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
struct LocalProfKey {
    level: u8,
    i: i32,
    j: i32,
    split: bool,
}

/// Depth-keyed flux key so ALL recursive depths `1..=max_flux_hops` are memoized.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
struct FluxKey {
    level: u8,
    i: i32,
    j: i32,
    depth: u8,
}

/// One `ShardedMap` entry: a resident value, or a single-flight placeholder whose
/// `OnceLock` is being initialised (outside any shard lock) by the thread that inserted it.
enum ShardSlot<V> {
    Ready(V),
    Pending(Arc<OnceLock<V>>),
}

/// 64-way sharded pure-`std` cache with bounded per-shard eviction (no global stop-the-world).
/// Strict deadlock-freedom invariant: NEVER hold any shard lock while calling another method
/// or running a user closure. `get_or_insert_with` is single-flight: concurrent misses on the
/// same key share one `Arc<OnceLock<V>>` placeholder (same pattern as `ShardedTileCache` in
/// `erosion_cnn.rs`), so a cold entry is computed once.
struct ShardedMap<K, V> {
    shards: [RwLock<HashMap<K, ShardSlot<V>>>; CACHE_SHARDS],
    per_shard_cap: usize,
}

impl<K: Eq + Hash + Copy, V: Clone> ShardedMap<K, V> {
    fn new(total_cap: usize) -> Self {
        let per_shard_cap = (total_cap / CACHE_SHARDS).max(64);
        Self {
            shards: std::array::from_fn(|_| RwLock::new(HashMap::default())),
            per_shard_cap,
        }
    }

    #[inline]
    fn shard_ix(key: &K) -> usize {
        let mut h = FastHasher::default();
        key.hash(&mut h);
        (h.finish() as usize) & SHARD_MASK
    }

    /// Non-blocking probe: in-flight (not yet initialised) entries read as misses.
    #[inline]
    fn get(&self, key: &K) -> Option<V> {
        let s = &self.shards[Self::shard_ix(key)];
        match s.read().unwrap_or_else(PoisonError::into_inner).get(key)? {
            ShardSlot::Ready(v) => Some(v.clone()),
            ShardSlot::Pending(c) => c.get().cloned(),
        }
    }

    #[inline]
    fn insert(&self, key: K, val: V) {
        let s = &self.shards[Self::shard_ix(&key)];
        let mut guard = s.write().unwrap_or_else(PoisonError::into_inner);
        if guard.len() >= self.per_shard_cap {
            guard.clear();
        }
        guard.insert(key, ShardSlot::Ready(val));
    }

    /// Single-flight get-or-compute. The shard lock is only held to probe / insert a
    /// placeholder and later to promote it to `Ready`; `f` runs with no lock held. If the
    /// computing thread panics, its `OnceLock` stays empty and a waiter computes instead.
    #[inline]
    fn get_or_insert_with<F: FnOnce() -> V>(&self, key: K, f: F) -> V {
        let s = &self.shards[Self::shard_ix(&key)];
        // Fast path: shared lock only.
        let pending = match s.read().unwrap_or_else(PoisonError::into_inner).get(&key) {
            Some(ShardSlot::Ready(v)) => return v.clone(),
            Some(ShardSlot::Pending(c)) => match c.get() {
                Some(v) => return v.clone(),
                None => Some(Arc::clone(c)),
            },
            None => None,
        };
        let (cell, owner) = match pending {
            Some(c) => (c, false),
            None => {
                let mut guard = s.write().unwrap_or_else(PoisonError::into_inner);
                match guard.get(&key) {
                    Some(ShardSlot::Ready(v)) => return v.clone(),
                    Some(ShardSlot::Pending(c)) => match c.get() {
                        Some(v) => return v.clone(),
                        None => (Arc::clone(c), false),
                    },
                    None => {
                        if guard.len() >= self.per_shard_cap {
                            guard.clear();
                        }
                        let c = Arc::new(OnceLock::new());
                        guard.insert(key, ShardSlot::Pending(Arc::clone(&c)));
                        (c, true)
                    }
                }
            }
        };
        // No shard lock held here: compute (or wait for the in-flight computation).
        let v = cell.get_or_init(f).clone();
        if owner {
            self.promote(key, &cell, &v);
        }
        v
    }

    /// Replace our own `Pending` placeholder by `Ready(v)` so warm hits skip the `Arc`
    /// indirection. If the shard was evicted mid-compute the value is re-inserted (as the
    /// pre-single-flight code did); a foreign placeholder or resident value is left alone
    /// (never block on another `OnceLock` while holding the shard lock).
    fn promote(&self, key: K, cell: &Arc<OnceLock<V>>, v: &V) {
        let s = &self.shards[Self::shard_ix(&key)];
        let mut guard = s.write().unwrap_or_else(PoisonError::into_inner);
        match guard.get_mut(&key) {
            Some(slot) => {
                if matches!(slot, ShardSlot::Pending(c) if Arc::ptr_eq(c, cell)) {
                    *slot = ShardSlot::Ready(v.clone());
                }
            }
            None => {
                if guard.len() >= self.per_shard_cap {
                    guard.clear();
                }
                guard.insert(key, ShardSlot::Ready(v.clone()));
            }
        }
    }
}

/// Bitflags for `NodeMeta` (purely elevation-derived; zero flux/water/profile/capture cost).
const META_HAS_PRIM: u8 = 1 << 0;
const META_HAS_SEC: u8 = 1 << 1;
const META_IS_SPILL_LAKE: u8 = 1 << 2;
const META_CAN_TARN: u8 = 1 << 3;
const META_CAN_WETLAND: u8 = 1 << 4;

/// Lightweight elevation-only metadata for zero-false-negative pre-bake AABB culling.
#[derive(Clone, Copy)]
struct NodeMeta {
    ax: f64,
    az: f64,
    /// Primary chord AABB `[min_x, max_x, min_z, max_z]` + `pad_curve` (0 if `!META_HAS_PRIM`).
    prim_min_x: f64,
    prim_max_x: f64,
    prim_min_z: f64,
    prim_max_z: f64,
    prim_curve_pad: f64,
    /// Secondary (split) chord AABB + `pad_curve` (0 if `!META_HAS_SEC`).
    sec_min_x: f64,
    sec_max_x: f64,
    sec_min_z: f64,
    sec_max_z: f64,
    sec_curve_pad: f64,
    /// Node-centered lake/tarn/wetland outer reach (non-gully / gully).
    lake_reach: f64,
    lake_gully_reach: f64,
    flags: u8,
}

/// Materialized river segments + optional capture connector for one edge direction.
struct RiverPart {
    segs: Vec<Chan>,
    conn: Option<Chan>,
}

/// Lazily materialized per-node channels (atomic primary + split + lake, zero independent eviction).
/// Each sub-feature is baked at most once via `OnceLock`, and ONLY when a query AABB overlaps
/// its conservative pre-bake bounds in `NodeMeta`.
struct LazyNodeBundle {
    prim_river: OnceLock<RiverPart>,
    prim_delta: OnceLock<Vec<Chan>>,
    split_river: OnceLock<RiverPart>,
    split_delta: OnceLock<Vec<Chan>>,
    lake: OnceLock<Option<Chan>>,
}

impl LazyNodeBundle {
    fn new() -> Self {
        Self {
            prim_river: OnceLock::new(),
            prim_delta: OnceLock::new(),
            split_river: OnceLock::new(),
            split_delta: OnceLock::new(),
            lake: OnceLock::new(),
        }
    }
}

/// Compact per-bin channel slice with exact `f64` AABBs and 8-wide AVX2 conservative `f32` AABBs.
struct BinSlot {
    chans: Vec<Chan>,
    /// Exact `f64` non-gully bounds `[min_x - reach, max_x + reach, min_z - reach, max_z + reach]`.
    bounds: AabbSoa,
    /// Conservative `f32` bounds (padded to a multiple of 8 lanes) matching this bin's query mode
    /// (non-gully `reach` for `non_gully` bins, gully `reach.max(reach_damp)` for `gully` bins).
    f32_bounds: AabbSoaF32,
    /// Original index `0..chans.len()` for each lane (0 for trailing padding lanes).
    orig_idx: Vec<u16>,
}

impl BinSlot {
    fn build(chans: Vec<Chan>, gully: bool) -> Option<Box<Self>> {
        let n = chans.len();
        if n == 0 {
            return None;
        }
        let mut bounds = AabbSoa::new();
        bounds.min_x.reserve(n);
        bounds.max_x.reserve(n);
        bounds.min_z.reserve(n);
        bounds.max_z.reserve(n);
        let padded = (n + 7) & !7;
        let mut f32_bounds = AabbSoaF32 {
            min_x: vec![f32::INFINITY; padded],
            max_x: vec![f32::NEG_INFINITY; padded],
            min_z: vec![f32::INFINITY; padded],
            max_z: vec![f32::NEG_INFINITY; padded],
        };
        let mut orig_idx = vec![0u16; padded];
        for (idx, c) in chans.iter().enumerate() {
            let b_min_x = c.min_x - c.reach;
            let b_max_x = c.max_x + c.reach;
            let b_min_z = c.min_z - c.reach;
            let b_max_z = c.max_z + c.reach;
            bounds.push(b_min_x, b_max_x, b_min_z, b_max_z);
            let (f_min_x, f_max_x, f_min_z, f_max_z) = if gully {
                let e = c.reach.max(c.reach_damp);
                (c.min_x - e, c.max_x + e, c.min_z - e, c.max_z + e)
            } else {
                (b_min_x, b_max_x, b_min_z, b_max_z)
            };
            f32_bounds.min_x[idx] = f64_to_f32_floor(f_min_x);
            f32_bounds.max_x[idx] = f64_to_f32_ceil(f_max_x);
            f32_bounds.min_z[idx] = f64_to_f32_floor(f_min_z);
            f32_bounds.max_z[idx] = f64_to_f32_ceil(f_max_z);
            if idx <= u16::MAX as usize {
                orig_idx[idx] = idx as u16;
            }
        }
        Some(Box::new(Self {
            chans,
            bounds,
            f32_bounds,
            orig_idx,
        }))
    }
}

/// Lazily populated `8×8` sub-cell spatial grid shared across threads (`Arc<CellGrid>`).
/// Unvisited bins allocate 0 bytes and bake 0 lattice nodes; empty bins store `None` for O(1) skip.
struct CellGrid {
    x0: f64,
    z0: f64,
    inv_sp: f64,
    non_gully: [OnceLock<Option<Box<BinSlot>>>; CELL_BIN_COUNT],
    gully: [OnceLock<Option<Box<BinSlot>>>; CELL_BIN_COUNT],
}

impl CellGrid {
    fn new(x0: f64, z0: f64, inv_sp: f64) -> Self {
        Self {
            x0,
            z0,
            inv_sp,
            non_gully: std::array::from_fn(|_| OnceLock::new()),
            gully: std::array::from_fn(|_| OnceLock::new()),
        }
    }

    #[inline]
    fn bin_coords(&self, lx: f64, lz: f64) -> (usize, usize, usize) {
        let inv_sub = CELL_BIN_DIM as f64 * self.inv_sp;
        let bx = (((lx - self.x0) * inv_sub).floor() as isize).clamp(0, (CELL_BIN_DIM - 1) as isize)
            as usize;
        let bz = (((lz - self.z0) * inv_sub).floor() as isize).clamp(0, (CELL_BIN_DIM - 1) as isize)
            as usize;
        (bx, bz, bz * CELL_BIN_DIM + bx)
    }
}

/// Cross-thread 64-shard macro-region cache owned by `KeenisHydro`.
struct HydroSharedCache {
    meta: ShardedMap<LocalGridKey, NodeMeta>,
    spill: ShardedMap<LocalGridKey, SpillInfo>,
    down: ShardedMap<LocalGridKey, DownPair>,
    flux: ShardedMap<FluxKey, f64>,
    water_old: ShardedMap<LocalGridKey, f64>,
    water: ShardedMap<LocalGridKey, f64>,
    rim: ShardedMap<LocalGridKey, Option<f64>>,
    raw: ShardedMap<LocalGridKey, f64>,
    prof: ShardedMap<LocalProfKey, Arc<Profile>>,
    prof_bytes: AtomicUsize,
    curve: ShardedMap<LocalProfKey, Arc<EdgeCurve>>,
    tarn: ShardedMap<LocalGridKey, Option<TarnSpec>>,
    pater: ShardedMap<LocalProfKey, Option<Arc<[PaterBead]>>>,
    wet: ShardedMap<LocalGridKey, Option<WetlandSpec>>,
    bundles: ShardedMap<LocalGridKey, Arc<LazyNodeBundle>>,
    src: ShardedMap<LocalGridKey, bool>,
    cap: ShardedMap<LocalProfKey, Option<Capture>>,
    /// Unified spatial cell cache (replaces both `CELLS` and `CAPCELLS`!).
    cells: ShardedMap<LocalGridKey, Arc<CellGrid>>,
}

impl HydroSharedCache {
    fn new() -> Self {
        Self {
            meta: ShardedMap::new(CACHE_CAP),
            spill: ShardedMap::new(CACHE_CAP),
            down: ShardedMap::new(CACHE_CAP),
            flux: ShardedMap::new(CACHE_CAP * 2),
            water_old: ShardedMap::new(CACHE_CAP),
            water: ShardedMap::new(CACHE_CAP),
            rim: ShardedMap::new(CACHE_CAP),
            raw: ShardedMap::new(CACHE_CAP),
            prof: ShardedMap::new(PROF_CAP),
            prof_bytes: AtomicUsize::new(0),
            curve: ShardedMap::new(CAP_CAP),
            tarn: ShardedMap::new(CACHE_CAP),
            pater: ShardedMap::new(CAP_CAP),
            wet: ShardedMap::new(CACHE_CAP),
            bundles: ShardedMap::new(CACHE_CAP),
            src: ShardedMap::new(CACHE_CAP),
            cap: ShardedMap::new(CAP_CAP),
            cells: ShardedMap::new(16_384),
        }
    }
}

type CellL1Entry = Option<((u64, u8, i32, i32), Arc<CellGrid>)>;

thread_local! {
    static PROFILE_FALLBACKS: Cell<u64> = const { Cell::new(0) };
    static STAT_SAMPLES: Cell<[u64; 8]> = const { Cell::new([0; 8]) };
    static CAPTURE_REJECTS: Cell<u64> = const { Cell::new(0) };
    static H_COLS: RefCell<Vec<ColSlot>> = const { RefCell::new(Vec::new()) };
    static CELLS_L1: RefCell<Vec<CellL1Entry>> = const { RefCell::new(Vec::new()) };
    static WALK_CAP_HITS: Cell<u64> = const { Cell::new(0) };
}

/// Exact zero-false-negative curve deviation bound for `compute_edge_curve` (`src/hydro.rs`).
#[inline]
fn pad_curve(level: u8, chord_len: f64) -> f64 {
    let l = level as usize;
    0.115 * chord_len + 1.38 * (1.15 * MEANDER_AMP[l]).min(0.22 * chord_len) + 0.5
}

/// Fast 2D proper segment-intersection test used to prevent delta distributaries from crossing
/// the main trunk, sibling distributaries, or themselves in spirograph/pretzel loops.
#[inline]
fn segs_intersect_2d(a: (f64, f64), b: (f64, f64), c: (f64, f64), d: (f64, f64)) -> bool {
    let (min_ax, max_ax) = (a.0.min(b.0), a.0.max(b.0));
    let (min_cx, max_cx) = (c.0.min(d.0), c.0.max(d.0));
    if max_ax < min_cx || max_cx < min_ax {
        return false;
    }
    let (min_az, max_az) = (a.1.min(b.1), a.1.max(b.1));
    let (min_cz, max_cz) = (c.1.min(d.1), c.1.max(d.1));
    if max_az < min_cz || max_cz < min_az {
        return false;
    }
    let cross = |p: (f64, f64), q: (f64, f64), r: (f64, f64)| -> f64 {
        (q.0 - p.0) * (r.1 - p.1) - (q.1 - p.1) * (r.0 - p.0)
    };
    let d1 = cross(a, b, c);
    let d2 = cross(a, b, d);
    let d3 = cross(c, d, a);
    let d4 = cross(c, d, b);
    ((d1 > 0.0 && d2 < 0.0) || (d1 < 0.0 && d2 > 0.0))
        && ((d3 > 0.0 && d4 < 0.0) || (d3 < 0.0 && d4 > 0.0))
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

/// Smooth meandering polyline of one lattice edge in level coordinates.
/// Built purely from lattice nodes and `down_pair` (never `flux`, `capture`, `profile`, or
/// `water`), so it is strictly acyclic, deterministic, and seam-free.
struct EdgeCurve {
    /// Polyline vertices from start node `A` to end node `B` (`N + 1` points).
    pts: Vec<(f64, f64)>,
    /// Cumulative arc length at each vertex (`arc[0] == 0.0`, `arc[N] == total_len`).
    arc: Vec<f64>,
    /// Total arc length of the curved polyline.
    total_len: f64,
}

impl EdgeCurve {
    /// Evaluate `(lx, lz)` along the curved polyline at arc length `s`.
    fn eval_at_arc(&self, s: f64) -> (f64, f64) {
        let n = self.pts.len().saturating_sub(1);
        if n == 0 || s <= 0.0 {
            return self.pts[0];
        }
        if s >= self.total_len {
            return self.pts[n];
        }
        // Binary search for interval containing `s`.
        let mut lo = 0usize;
        let mut hi = n;
        while lo + 1 < hi {
            let mid = (lo + hi) / 2;
            if self.arc[mid] <= s {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let s0 = self.arc[lo];
        let s1 = self.arc[lo + 1];
        let ds = s1 - s0;
        let u = if ds > 1e-12 {
            ((s - s0) / ds).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let (ax, az) = self.pts[lo];
        let (bx, bz) = self.pts[lo + 1];
        (ax + u * (bx - ax), az + u * (bz - az))
    }
}

/// One channel as the column search sees it: a river sub-segment (`a -> b`) or a lake disk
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
    lake_kind: LakeKind,
    /// Unit orientation vector: uphill headwall dir (`Tarn`), valley tangent (`Paternoster`),
    /// principal axis (`Wetland`), or `(1.0, 0.0)` otherwise.
    tx: f64,
    tz: f64,
    /// Auxiliary geometry: cross-axis semi-axis (`Paternoster`/`Wetland`) or headwall slope (`Tarn`).
    r_cross: f64,
    split: bool,
    /// Source node (level, ei, ej); with `split` it keys the edge profile.
    ei: i32,
    ej: i32,
    /// Arc range of this piece along the edge's drawn polyline (profile arc position `s`).
    s0: f64,
    s1: f64,
    /// `0..128`: curved polyline sub-segment index; `>= 128`: connector to the junction.
    piece: u8,
    /// Half width at the end of a connector (tapers from the edge's own width, never wider);
    /// infinity for every other piece.
    wend: f64,
    /// Shoreline arc of the edge profile (`Profile::s_sea`) for estuary widening; infinity if none.
    s_sea: f64,
    /// Headwater taper arc length (0 when this edge is fed by an active upstream edge).
    head_len: f64,
    /// Delta distributary branch ID (`0` = main/normal channel, `1..=6` = distributary branch).
    delta_branch: u8,
    /// Signed local bend curvature in `[-1, 1]` for delta point-bar asymmetry (`0` for non-delta).
    bend: f32,
}

#[allow(dead_code)]
#[derive(Clone)]
struct NodeChans {
    segs: Vec<Chan>,
    /// Connector of a captured primary edge.
    conn: Option<Chan>,
    /// Branching delta distributary sub-segments for a sea-ending primary edge.
    #[allow(dead_code)]
    delta: Vec<Chan>,
    lake: Option<Chan>,
}

/// The split secondary's channels of a node (side table).
#[allow(dead_code)]
#[derive(Clone)]
struct SplitChans {
    segs: Vec<Chan>,
    conn: Option<Chan>,
    /// Branching delta distributary sub-segments for a sea-ending split edge.
    #[allow(dead_code)]
    delta: Vec<Chan>,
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
    pdelta: u8,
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

/// SoA pre-expanded `f64` AABBs for exact containment checks.
struct AabbSoa {
    min_x: Vec<f64>,
    max_x: Vec<f64>,
    min_z: Vec<f64>,
    max_z: Vec<f64>,
}

impl AabbSoa {
    fn new() -> Self {
        Self {
            min_x: Vec::new(),
            max_x: Vec::new(),
            min_z: Vec::new(),
            max_z: Vec::new(),
        }
    }

    #[inline]
    fn push(&mut self, min_x: f64, max_x: f64, min_z: f64, max_z: f64) {
        self.min_x.push(min_x);
        self.max_x.push(max_x);
        self.min_z.push(min_z);
        self.max_z.push(max_z);
    }

    #[inline]
    fn contains(&self, idx: usize, lx: f64, lz: f64) -> bool {
        !(lx < self.min_x[idx]
            || lx > self.max_x[idx]
            || lz < self.min_z[idx]
            || lz > self.max_z[idx])
    }
}

#[inline]
fn f64_to_f32_floor(v: f64) -> f32 {
    let f = v as f32;
    if f64::from(f) > v { f.next_down() } else { f }
}

#[inline]
fn f64_to_f32_ceil(v: f64) -> f32 {
    let f = v as f32;
    if f64::from(f) < v { f.next_up() } else { f }
}

/// Conservative `f32` SoA AABBs padded to a multiple of 8 lanes for 8-wide AVX2 culling.
struct AabbSoaF32 {
    min_x: Vec<f32>,
    max_x: Vec<f32>,
    min_z: Vec<f32>,
    max_z: Vec<f32>,
}

impl AabbSoaF32 {
    #[inline]
    fn contains_conservative(
        &self,
        idx: usize,
        lx_lo: f32,
        lx_hi: f32,
        lz_lo: f32,
        lz_hi: f32,
    ) -> bool {
        self.min_x[idx] <= lx_hi
            && self.max_x[idx] >= lx_lo
            && self.min_z[idx] <= lz_hi
            && self.max_z[idx] >= lz_lo
    }
}

/// Hoisted 8-wide AVX2 conservative `f32` AABB scan over `soa[start..end]` (padded to a multiple
/// of 8 lanes). Broadcasts `lx_lo`/`lx_hi`/`lz_lo`/`lz_hi` once and writes matching `orig_idx`
/// entries into `out` in strict ascending order. Returns `(count, next_i)`; if `next_i < end`,
/// the caller drains `out[..count]` and resumes from `next_i`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn scan_aabb_f32_avx2(
    soa: &AabbSoaF32,
    orig_idx: &[u16],
    start: usize,
    end: usize,
    lx_lo: f32,
    lx_hi: f32,
    lz_lo: f32,
    lz_hi: f32,
    out: &mut [u16; 64],
) -> (usize, usize) {
    use std::arch::x86_64::*;
    unsafe {
        let vlx_lo = _mm256_set1_ps(lx_lo);
        let vlx_hi = _mm256_set1_ps(lx_hi);
        let vlz_lo = _mm256_set1_ps(lz_lo);
        let vlz_hi = _mm256_set1_ps(lz_hi);
        let p_min_x = soa.min_x.as_ptr();
        let p_max_x = soa.max_x.as_ptr();
        let p_min_z = soa.min_z.as_ptr();
        let p_max_z = soa.max_z.as_ptr();
        let p_orig = orig_idx.as_ptr();
        let mut count = 0usize;
        let mut i = start;
        while i < end {
            if count > 56 {
                return (count, i);
            }
            let m0 = _mm256_cmp_ps::<_CMP_GE_OQ>(vlx_hi, _mm256_loadu_ps(p_min_x.add(i)));
            let m1 = _mm256_cmp_ps::<_CMP_LE_OQ>(vlx_lo, _mm256_loadu_ps(p_max_x.add(i)));
            let m2 = _mm256_cmp_ps::<_CMP_GE_OQ>(vlz_hi, _mm256_loadu_ps(p_min_z.add(i)));
            let m3 = _mm256_cmp_ps::<_CMP_LE_OQ>(vlz_lo, _mm256_loadu_ps(p_max_z.add(i)));
            let mut mask =
                _mm256_movemask_ps(_mm256_and_ps(_mm256_and_ps(m0, m1), _mm256_and_ps(m2, m3)));
            while mask != 0 {
                let lane = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                *out.get_unchecked_mut(count) = *p_orig.add(i + lane);
                count += 1;
            }
            i += 8;
        }
        (count, end)
    }
}

/// Bit-exact 4-column AVX2 `seg_dist` against ONE river segment `(ax, az, dx, dz, len2)`.
/// Evaluates `seg_dist(px[lane], pz[lane], c)` for 4 columns in parallel with ZERO FMA,
/// matching scalar IEEE-754 `seg_dist` bit-for-bit (0-ULP).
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
    /// Start cells searched around a column's cell when gully damping is active.
    gather: i32,
    /// Start cells searched around a column's cell when gully damping is NOT active.
    gather_no_gully: i32,
    /// Longest connector of a captured edge (level coordinates); longer ones are not captured.
    conn_max: f64,
    /// Exact conservative pre-bake outer pads beyond `chord_aabb + pad_curve`.
    prim_river_pad: f64,
    prim_river_gully_pad: f64,
    split_river_pad: f64,
    split_river_gully_pad: f64,
    delta_pad: f64,
    delta_gully_pad: f64,
    spill_lake_pad: f64,
    spill_lake_gully_pad: f64,
    tarn_pad: f64,
    tarn_gully_pad: f64,
    wet_pad: f64,
    wet_gully_pad: f64,
}

/// Salt base of hydro's own noise (`"HY"`), so it can never collide with F9's salts.
const SALT_BASE: u64 = 0x4859_0000;
/// Split hash salt is `SPLIT_SALT + level`; gully noise salt; meander hash salt.
const SPLIT_SALT: u64 = 300;
const GULLY_SALT: u64 = 88;
const MEANDER_SALT: u64 = 410;

/// Per-level meander wavelength (level blocks) for organic S-curves.
const MEANDER_LAMBDA: [f64; 3] = [480.0, 265.0, 145.0];
/// Per-level maximum lateral meander amplitude (level blocks) in flat lowlands.
const MEANDER_AMP: [f64; 3] = [215.0, 120.0, 56.0];
/// Extra bank reach (blocks) reserved for deep plateau incisions so gorge walls grade
/// smoothly into V/U-shaped valleys instead of vertical black-walled canal trenches.
const BANK_INCISION_MAX: f64 = 36.0;
/// Target sub-segment length (level blocks) when discretizing an `EdgeCurve`.
const MEANDER_SUB_STEP: [f64; 3] = [28.0, 20.0, 14.0];
/// Headwater taper maximum length (level blocks) and fraction of edge length.
const HEAD_TAPER_MAX: [f64; 3] = [260.0, 200.0, 50.0];
const HEAD_TAPER_FRAC: [f64; 3] = [0.25, 0.35, 0.20];
/// Minimum width scale at `s = 0` of a headwater (L0/L1 stay wide enough for wet continuity).
const HEAD_MIN_SCALE: [f64; 3] = [0.35, 0.30, 0.30];
/// Extra flux required on steep L2 hillsides (`slope` in 0.20..0.40) to suppress dry/parallel
/// hillside runoff trenches while keeping genuine mountain creeks and all lowland/hill streams.
const L2_STEEP_FLUX_EXTRA: f64 = 2.0;
/// Piece index marker for connector segments (main curve pieces use `0..128`).
const CONN_PIECE: u8 = 128;

static NEXT_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
static SHARED: Mutex<Vec<(u64, Arc<KeenisHydro>)>> = Mutex::new(Vec::new());

/// Rivers and lakes over Formula 9. See the module docs and `docs/HYDRO.md`.
pub struct KeenisHydro {
    field: Arc<KeenisField>,
    hp: HydroParams,
    id: u64,
    lv: [LevelInfo; 3],
    cache: Arc<HydroSharedCache>,
    v21: OnceLock<crate::hydro_v21::HydroV21Engine>,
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
    lake_kind: LakeKind,
    piece: u8,
    /// Headwall slope `G` for `Tarn` (0.0 otherwise).
    aux: f64,
    split: bool,
    level: u8,
    /// Distance limit of the channel's gather reach (`Chan::reach`).
    lim: f64,
    /// Estuary ramp value in 0..1 (0 outside estuaries).
    est: f64,
    /// Delta distributary branch ID (`0` = normal, `1..=6` = distributary).
    delta_branch: u8,
    /// Signed local bend curvature in `[-1, 1]` for point-bar asymmetry.
    bend: f32,
    /// Signed lateral position in `[-1, 1]` across channel half-width (`0` for non-delta).
    lat: f64,
}

/// Most channels other than the best one that can pull a column's water level down.
const ALTS: usize = 16;

#[inline]
fn alt_worse_than(a: &Best, b: &Best) -> bool {
    // Higher level number (L2 > L1 > L0) is lower priority and evicted first;
    // within the same level, larger score is evicted first.
    (a.level, a.score) > (b.level, b.score)
}

struct Acc {
    best: Option<Best>,
    /// Distance to the nearest active channel edge for the gully damping.
    nearest: f64,
    /// Channels (including the best one) whose score is below `blend_reach`; the `ALTS` lowest.
    alts: [Option<Best>; ALTS],
    /// Nearby upstream sub-segment of a curved river edge deduplicated out of `alts`, so dry
    /// inner-bend banks on steep slopes never carve below the upstream limb's water level.
    bend_up: Option<Best>,
}

impl Acc {
    fn push_alt(&mut self, c: Best) {
        let mut worst = 0;
        let mut empty = None;
        for k in 0..ALTS {
            match self.alts[k] {
                None => {
                    if empty.is_none() {
                        empty = Some(k);
                    }
                }
                Some(existing) => {
                    // Deduplicate sub-segments of the same edge so one curved edge never crowds
                    // other edges out of `ALTS`.
                    if existing.level == c.level
                        && existing.ei == c.ei
                        && existing.ej == c.ej
                        && existing.split == c.split
                        && existing.lake == c.lake
                        && existing.delta_branch == c.delta_branch
                        && (!existing.lake || existing.piece == c.piece)
                    {
                        let (kept, other) = if c.score < existing.score {
                            self.alts[k] = Some(c);
                            (c, existing)
                        } else {
                            (existing, c)
                        };
                        if !other.lake && other.delta_branch == 0 && other.d < other.bank {
                            let s_other = KeenisHydro::arc_of(other.s0, other.s1, other.t);
                            let s_kept = KeenisHydro::arc_of(kept.s0, kept.s1, kept.t);
                            if s_other < s_kept - 1.5 {
                                let replace = match self.bend_up {
                                    None => true,
                                    Some(prev) => {
                                        let same_prev = prev.level == other.level
                                            && prev.ei == other.ei
                                            && prev.ej == other.ej
                                            && prev.split == other.split;
                                        if same_prev {
                                            let s_prev =
                                                KeenisHydro::arc_of(prev.s0, prev.s1, prev.t);
                                            let near_other = other.d < other.w_half + 4.5;
                                            let near_prev = prev.d < prev.w_half + 4.5;
                                            if near_other && near_prev {
                                                s_other < s_prev
                                            } else if near_other != near_prev {
                                                near_other
                                            } else {
                                                other.d < prev.d
                                            }
                                        } else {
                                            other.score < prev.score
                                        }
                                    }
                                };
                                if replace {
                                    self.bend_up = Some(other);
                                }
                            }
                        }
                        return;
                    }
                    if self.alts[worst].is_some_and(|w| alt_worse_than(&existing, &w)) {
                        worst = k;
                    }
                }
            }
        }
        if let Some(k) = empty {
            self.alts[k] = Some(c);
        } else if self.alts[worst].is_some_and(|w| alt_worse_than(&w, &c)) {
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
            gather_no_gully: 1,
            conn_max: 0.0,
            prim_river_pad: 0.0,
            prim_river_gully_pad: 0.0,
            split_river_pad: 0.0,
            split_river_gully_pad: 0.0,
            delta_pad: 0.0,
            delta_gully_pad: 0.0,
            spill_lake_pad: 0.0,
            spill_lake_gully_pad: 0.0,
            tarn_pad: 0.0,
            tarn_gully_pad: 0.0,
            wet_pad: 0.0,
            wet_gully_pad: 0.0,
        }; 3];
        for (l, info) in lv.iter_mut().enumerate() {
            let sp = field.hk_params().level_spacing[l];
            // The farthest any channel of this level can matter: river bank, lake bank, and the
            // gully damping distance (measured to a lake's edge, so radius + damp).
            let widest = match l {
                0 => hp.width_cap[0].max(hp.estuary_cap * ESTUARY_MOD_MAX),
                1 => hp.width_cap[1].max(ESTUARY_CAP_L1 * ESTUARY_MOD_MAX),
                _ => hp.width_cap[2].max(ESTUARY_CAP_L2 * ESTUARY_MOD_MAX),
            };
            let river = hp.bank * widest + BANK_INCISION_MAX + 1.0;
            let mut lake =
                hp.lake_bank * LAKE_R_MAX * hp.lake_radius_cap[l] + BANK_INCISION_MAX + 1.0;
            let mut damp = hp.gully_damp.1 + LAKE_R_MAX * hp.lake_radius_cap[l] + 1.0;
            if l == 2 {
                lake = lake.max(MAX_L2_EXTRA_LAKE_REACH);
                damp = damp.max(hp.gully_damp.1 + MAX_L2_EXTRA_LAKE_REACH);
            }
            let reach = river.max(lake).max(damp);
            let reach_no_gully = river.max(lake);
            // A captured edge's connector reaches into a parent corridor: at most 1.5 times the
            // widest parent catch distance (river bank or 1.25 lake radius) from the edge.
            let conn_max = if l == 0 {
                0.0
            } else {
                let parent = (0..l)
                    .map(|p| {
                        (hp.bank * hp.width_cap[p])
                            .max(1.25 * LAKE_R_MAX * hp.lake_radius_cap[p])
                    })
                    .fold(0.0, f64::max);
                let narrow = (hp.width_base + hp.width_k * hp.active_flux[l].sqrt())
                    .max(hp.width_base)
                    .min(hp.width_cap[l]);
                1.5 * parent + hp.capture_margin * narrow
            };
            // Nodes sit in [0.1, 0.9] of their cell and edges join 8-neighbours, so a segment
            // starting `g + 1` cells away is at least `(g - 0.9) * sp` from the cell. Add the
            // maximum lateral curve pad (Hermite bulge + meander amplitude) so curved edges are
            // never clipped at cell boundaries.
            let curve_pad = 0.22 * sp + MEANDER_AMP[l] + DELTA_MAX_SPREAD[l];
            let gather = (((reach + conn_max + curve_pad) / sp + 0.9).ceil() as i32).max(1);
            let gather_no_gully =
                (((reach_no_gully + conn_max + curve_pad) / sp + 0.9).ceil() as i32).max(1);

            // Exact conservative pre-bake pads beyond `chord_aabb + pad_curve`.
            let max_pater_axis = match l {
                1 => 42.0,
                2 => 26.0,
                _ => 0.0,
            };
            let pater_pad = if l >= 1 {
                hp.lake_bank * 1.28 * max_pater_axis + 0.5
            } else {
                0.0
            };
            let pater_gully_pad = if l >= 1 {
                (hp.gully_damp.1 + 1.28 * max_pater_axis + 0.5).max(pater_pad)
            } else {
                0.0
            };
            let river_gully = (hp.gully_damp.1 + 0.5).max(river);
            let prim_river_pad = river.max(pater_pad) + conn_max + 0.5;
            let prim_river_gully_pad = river_gully.max(pater_gully_pad) + conn_max + 0.5;
            let split_river_pad = river + conn_max + 0.5;
            let split_river_gully_pad = river_gully + conn_max + 0.5;
            let delta_spread = 2.0 * DELTA_MAX_SPREAD[l];
            let delta_pad = delta_spread + river + 0.5;
            let delta_gully_pad = delta_spread + river_gully + 0.5;
            let spill_lake_pad =
                hp.lake_bank * LAKE_R_MAX * hp.lake_radius_cap[l] + BANK_INCISION_MAX + 1.0;
            let spill_lake_gully_pad =
                (hp.gully_damp.1 + LAKE_R_MAX * hp.lake_radius_cap[l] + 1.0).max(spill_lake_pad);
            let tarn_max_r = 1.32 * 30.0;
            let tarn_pad = hp.lake_bank * 1.28 * tarn_max_r + 12.5;
            let tarn_gully_pad = (hp.gully_damp.1 + 1.28 * tarn_max_r + 12.5).max(tarn_pad);
            let wet_pad = MAX_L2_EXTRA_LAKE_REACH + 0.5;
            let wet_gully_pad = (hp.gully_damp.1 + MAX_L2_EXTRA_LAKE_REACH + 0.5).max(wet_pad);

            *info = LevelInfo {
                spacing: sp,
                gather,
                gather_no_gully,
                conn_max,
                prim_river_pad,
                prim_river_gully_pad,
                split_river_pad,
                split_river_gully_pad,
                delta_pad,
                delta_gully_pad,
                spill_lake_pad,
                spill_lake_gully_pad,
                tarn_pad,
                tarn_gully_pad,
                wet_pad,
                wet_gully_pad,
            };
        }
        Self {
            field,
            hp,
            id,
            lv,
            cache: Arc::new(HydroSharedCache::new()),
            v21: OnceLock::new(),
        }
    }

    /// Lazily initialized Keenis Hydro v2.1 engine sharing this hydro's Formula 18 [`KeenisField`].
    #[must_use]
    pub fn hydro_v21(&self) -> &crate::hydro_v21::HydroV21Engine {
        self.v21.get_or_init(|| {
            let v21_seed = self.field.hk_salt(SALT_BASE + 700);
            crate::hydro_v21::HydroV21Engine::with_field(v21_seed, Arc::clone(&self.field))
        })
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
    pub fn cache_stats() -> [(&'static str, usize, usize); 16] {
        let (cells, cell_bytes) = CELLS_L1.with(|c| {
            let c = c.borrow();
            let used = c.iter().filter(|s| s.is_some()).count();
            let bytes = c.len() * std::mem::size_of::<CellL1Entry>();
            (used, bytes)
        });
        let cols_used = H_COLS.with(|c| c.borrow().iter().filter(|s| s.id != 0).count());
        [
            ("H_SPILL", 0, 0),
            ("H_DOWN", 0, 0),
            ("H_FLUX", 0, 0),
            ("H_WATER_OLD", 0, 0),
            ("H_WATER", 0, 0),
            ("H_RAW", 0, 0),
            ("H_PROF", 0, 0),
            ("H_SEGS", 0, 0),
            ("H_TARN", 0, 0),
            ("H_PATER", 0, 0),
            ("H_WET", 0, 0),
            ("H_SPLITS", 0, 0),
            ("H_SRC", 0, 0),
            ("H_CAP", 0, 0),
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
        let key = LocalGridKey { level, i, j };
        if let Some(s) = self.cache.spill.get(&key) {
            return s;
        }
        let s = self.compute_spill(level, i, j);
        self.cache.spill.insert(key, s);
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
        let gk = LocalGridKey { level, i, j };
        if let Some(d) = self.cache.down.get(&gk) {
            return d;
        }
        let dp = self.compute_down(level, i, j);
        self.cache.down.insert(gk, dp);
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
            // Restrict high-probability coastal braiding strictly to low-lying coastal plains &
            // marsh fans (`< SEA_LEVEL + 24m`), and tighten inland low-slope splitting so upland
            // plains (R26, >= 92m) never spawn tangled braided webs.
            let near_coast = sa.spill_elev < SEA_LEVEL + (hp.split_coast_margin * 0.50).min(24.0);
            let low_slope = best_drop < 0.45 * hp.split_low_slope * sp;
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
            } else if low_slope && (level == 0 || sa.spill_elev < SEA_LEVEL + 30.0) {
                0.50 * hp.split_prob.1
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

    // ----- smooth meandering edge curves -----------------------------------------------------

    /// Smooth flow tangent at lattice node `(level, i, j)` computed purely from its 8-neighbours'
    /// `node()` and `down_pair()` (never `flux`, `capture`, `profile`, or `water`), so it is
    /// strictly acyclic and O(1). Returns `None` for sea or lake nodes.
    fn node_tangent(&self, level: u8, i: i32, j: i32) -> Option<(f64, f64)> {
        let a = self.node(level, i, j);
        if a.elev <= SEA_LEVEL {
            return None;
        }
        let dp = self.down_pair(level, i, j);
        if self.spill_info(level, i, j).is_lake || dp.promoted {
            return None;
        }
        let mut out_dir = (0.0f64, 0.0f64);
        let mut has_out = false;
        if let Some((bi, bj)) = dp.primary {
            let b = self.node(level, bi, bj);
            let (dx, dz) = (b.x - a.x, b.z - a.z);
            let len = dx.hypot(dz);
            if len > 1e-9 {
                out_dir = (dx / len, dz / len);
                has_out = true;
            }
        }
        let mut in_x = 0.0f64;
        let mut in_z = 0.0f64;
        let mut has_in = false;
        for dj in -1..=1 {
            for di in -1..=1 {
                if di == 0 && dj == 0 {
                    continue;
                }
                let (ni, nj) = (i + di, j + dj);
                let n = self.node(level, ni, nj);
                if n.elev <= SEA_LEVEL {
                    continue;
                }
                let ndp = self.down_pair(level, ni, nj);
                if ndp.primary == Some((i, j)) || ndp.secondary == Some((i, j)) {
                    let (dx, dz) = (a.x - n.x, a.z - n.z);
                    let len = dx.hypot(dz);
                    if len > 1e-9 {
                        // Weight slightly by elevation drop so steeper/main inflow dominates.
                        let w = if ndp.primary == Some((i, j)) { 1.0 } else { 0.5 };
                        in_x += w * dx / len;
                        in_z += w * dz / len;
                        has_in = true;
                    }
                }
            }
        }
        let in_len = in_x.hypot(in_z);
        match (has_in && in_len > 1e-9, has_out) {
            (true, true) => {
                let (ix, iz) = (in_x / in_len, in_z / in_len);
                let (tx, tz) = (0.65 * ix + out_dir.0, 0.65 * iz + out_dir.1);
                let tl = tx.hypot(tz);
                if tl > 1e-6 {
                    Some((tx / tl, tz / tl))
                } else {
                    Some(out_dir)
                }
            }
            (false, true) => Some(out_dir),
            (true, false) => Some((in_x / in_len, in_z / in_len)),
            (false, false) => None,
        }
    }

    /// Clamp unit tangent `t` to lie within `acos(min_cos)` of unit chord `u` so the Hermite
    /// spline stays monotone along the chord and keeps a safe radius of curvature on steep slopes.
    #[inline]
    fn clamp_tangent(t: (f64, f64), u: (f64, f64), min_cos: f64) -> (f64, f64) {
        let dot = t.0 * u.0 + t.1 * u.1;
        if dot >= min_cos {
            return t;
        }
        let max_sin = (1.0 - min_cos * min_cos).max(0.0).sqrt();
        let (px, pz) = (t.0 - dot * u.0, t.1 - dot * u.1);
        let plen = px.hypot(pz);
        if plen < 1e-9 {
            return u;
        }
        (
            min_cos * u.0 + max_sin * px / plen,
            min_cos * u.1 + max_sin * pz / plen,
        )
    }

    /// Cached smooth meandering curve of edge `(level, i, j, split)` in level coordinates.
    fn edge_curve(&self, level: u8, i: i32, j: i32, split: bool) -> Option<Arc<EdgeCurve>> {
        let key = LocalProfKey { level, i, j, split };
        if let Some(c) = self.cache.curve.get(&key) {
            return Some(c);
        }
        let dp = self.down_pair(level, i, j);
        let to = if split { dp.secondary } else { dp.primary }?;
        let curve = Arc::new(self.compute_edge_curve(level, (i, j), to, split));
        self.cache.curve.insert(key, curve.clone());
        Some(curve)
    }

    fn compute_edge_curve(
        &self,
        level: u8,
        from: (i32, i32),
        to: (i32, i32),
        split: bool,
    ) -> EdgeCurve {
        let a = self.node(level, from.0, from.1);
        let b = self.node(level, to.0, to.1);
        let (dx, dz) = (b.x - a.x, b.z - a.z);
        let chord_len = dx.hypot(dz);
        if chord_len < 1e-6 {
            return EdgeCurve {
                pts: vec![(a.x, a.z), (b.x, b.z)],
                arc: vec![0.0, 0.0],
                total_len: 0.0,
            };
        }
        let u_dir = (dx / chord_len, dz / chord_len);
        let v_dir = (-u_dir.1, u_dir.0);

        // Smooth endpoint tangents (Catmull-Rom / Hermite rounding at confluences and bends).
        // Allow wider tangent freedom on gentle lowlands (`min_cos = 0.38`, ~68 deg) so 90-135 deg
        // lattice turns remain C1-smooth instead of snapping into polygonal sawtooth elbows.
        let slope = (a.elev - b.elev).max(0.0) / chord_len;
        let steep_t = hooks::smoothstep(slope, 0.06, 0.25);
        let min_cos = hooks::lerp(steep_t, 0.38, 0.70);
        let ta_raw = self.node_tangent(level, from.0, from.1).unwrap_or(u_dir);
        let tb_raw = self.node_tangent(level, to.0, to.1).unwrap_or(u_dir);
        let ta = Self::clamp_tangent(ta_raw, u_dir, min_cos);
        let tb = Self::clamp_tangent(tb_raw, u_dir, min_cos);
        let m = 0.45 * chord_len;

        // Deterministic per-edge meander parameters. Preserve the legacy 16-bit packing within
        // normal world coordinates (|idx| < 65536) and switch to disjoint-salt 32-bit packing at
        // extreme coordinates (±26M..±30M) to eliminate 16-bit overlap collisions (Wave-2 D4-P1-1).
        let salt = self.hydro_salt(MEANDER_SALT + u64::from(level) * 4 + u64::from(split));
        let in_i16 = |v: i32| v.unsigned_abs() < 65_536;
        let h1 = if in_i16(from.0) && in_i16(to.0) && in_i16(from.1) && in_i16(to.1) {
            hooks::hash2(
                salt,
                (i64::from(from.0) << 16) ^ i64::from(to.0),
                (i64::from(from.1) << 16) ^ i64::from(to.1),
            )
        } else {
            let pack = |a: i32, b: i32| -> i64 { (i64::from(a) << 32) | i64::from(b as u32) };
            hooks::hash2(
                salt ^ 0x517C_C1B7_2722_0A95,
                pack(from.0, to.0),
                pack(from.1, to.1),
            )
        };
        let h2 = hooks::mix(h1 ^ 0x9E37_79B9_7F4A_7C15);
        let h3 = hooks::mix(h2 ^ 0xBF58_476D_1CE4_E5B9);
        let sign = if h1 & 1 == 0 { 1.0 } else { -1.0 };
        let bow_sign = if split {
            // Bow secondary split edges strictly away from the primary sibling edge to prevent X-crossings.
            if let Some((pi, pj)) = self.down_pair(level, from.0, from.1).primary {
                let p = self.node(level, pi, pj);
                let side_p = (p.x - a.x) * v_dir.0 + (p.z - a.z) * v_dir.1;
                if side_p >= 0.0 { -1.0 } else { 1.0 }
            } else if (h2 & 1) == 0 {
                1.0
            } else {
                -1.0
            }
        } else if (h2 & 1) == 0 {
            1.0
        } else {
            -1.0
        };
        let phase1 = hooks::unit(h1) * std::f64::consts::TAU;
        let phase2 = hooks::unit(h2) * std::f64::consts::TAU;
        let freq_jitter = 0.88 + 0.24 * hooks::unit(h3);
        let amp_jitter = 0.90 + 0.24 * hooks::unit(hooks::mix(h3));

        // Slope-modulated lateral meander amplitude & wavelength: sweeping C1/C2 alluvial S-bends
        // capped by curvature (`amp <= 0.16 * lambda_eff`) so lateral velocity never folds into
        // acute needle-spike hairpins (R29/R11/R05) or self-crossing loops (R26).
        let alpine_chute = if level == 2 {
            hooks::smoothstep(slope, 0.54, 0.90)
        } else {
            0.0
        };
        let slope_factor = hooks::lerp(
            alpine_chute,
            0.72 + 0.28 / (1.0 + (slope / 0.10).powi(2)),
            0.28,
        );
        let sea_damp = if b.elev <= SEA_LEVEL && level == 0 {
            0.85
        } else {
            1.0
        };
        let l = level as usize;
        let lambda_eff = MEANDER_LAMBDA[l] * (1.0 + 0.16 * steep_t + 0.55 * alpine_chute);
        let split_damp = if split { 0.35 } else { 1.0 };
        let mut amp = (MEANDER_AMP[l] * amp_jitter * slope_factor * sea_damp * split_damp)
            .min(0.33 * lambda_eff)
            .min(0.22 * chord_len);
        if alpine_chute > 0.0 {
            let curv_cap = hooks::lerp(alpine_chute, amp, (0.09 * lambda_eff).min(amp));
            amp = amp.min(curv_cap);
        }
        let cycles = (chord_len / (lambda_eff * freq_jitter)).max(1.30);

        let n_seg = ((chord_len / MEANDER_SUB_STEP[l]).ceil() as usize).clamp(12, 120);
        let mut pts: Vec<(f64, f64)> = Vec::with_capacity(n_seg + 1);
        let mut arc: Vec<f64> = Vec::with_capacity(n_seg + 1);
        let mut acc_len = 0.0f64;
        for k in 0..=n_seg {
            let (px, pz) = if k == 0 {
                (a.x, a.z)
            } else if k == n_seg {
                (b.x, b.z)
            } else {
                let u = k as f64 / n_seg as f64;
                let u2 = u * u;
                let u3 = u2 * u;
                let h00 = 2.0 * u3 - 3.0 * u2 + 1.0;
                let h10 = u3 - 2.0 * u2 + u;
                let h01 = -2.0 * u3 + 3.0 * u2;
                let h11 = u3 - u2;
                let sx = h00 * a.x + h10 * m * ta.0 + h01 * b.x + h11 * m * tb.0;
                let sz = h00 * a.z + h10 * m * ta.1 + h01 * b.z + h11 * m * tb.1;
                // C1-smooth flat-top envelope (zero value and zero derivative at both endpoints)
                // so sweeping meanders develop cleanly without collapsing into straight chords.
                let env = hooks::smoothstep(u, 0.0, 0.14) * (1.0 - hooks::smoothstep(u, 0.86, 1.0));
                let theta = std::f64::consts::TAU * cycles * u + phase1;
                let wave = theta.sin() + 0.10 * (2.0 * theta + phase2).sin();
                let bow_k = if split { 0.45 } else { 0.24 };
                let bow = bow_sign * bow_k * (std::f64::consts::PI * u).sin();
                let off = amp * env * (sign * wave + bow);
                (sx + off * v_dir.0, sz + off * v_dir.1)
            };
            if k > 0 {
                let prev = pts[k - 1];
                acc_len += (px - prev.0).hypot(pz - prev.1);
            }
            pts.push((px, pz));
            arc.push(acc_len);
        }
        EdgeCurve {
            pts,
            arc,
            total_len: acc_len,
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
        let key = FluxKey { level, i, j, depth };
        if let Some(f) = self.cache.flux.get(&key) {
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
        self.cache.flux.insert(key, total);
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

    /// Organic multi-octave domain-warped lake radius along unit direction `(ux, uz)` around
    /// lake center `(ax, az)` with base `radius`. Purely directional outside `0.25 * radius` so
    /// radial level sets never fold or spawn disconnected puddles.
    #[inline]
    fn lake_w_half_dir(&self, ax: f64, az: f64, radius: f64, ux: f64, uz: f64) -> f64 {
        let rx = ax + radius * ux;
        let rz = az + radius * uz;
        let wl_warp = (0.95 * radius).max(16.0);
        let warp_amp = 0.45 * radius;
        let wx = rx
            + warp_amp * hooks::fbm(self.hydro_salt(LAKE_SALT_WARP_X), rx, rz, wl_warp, 2, 0.5);
        let wz = rz
            + warp_amp * hooks::fbm(self.hydro_salt(LAKE_SALT_WARP_Z), rx, rz, wl_warp, 2, 0.5);
        let s0 = self.hydro_salt(LAKE_SALT_OUTLINE);
        let wl1 = (0.85 * radius).max(15.0);
        let wl2 = (0.40 * radius).max(9.0);
        let wl3 = (0.20 * radius).max(6.0);
        let n1 = hooks::gnoise(s0, wx / wl1, wz / wl1);
        let n2 = hooks::gnoise(s0.wrapping_add(1), wx / wl2, wz / wl2);
        let n3 = hooks::gnoise(s0.wrapping_add(2), wx / wl3, wz / wl3);
        let mod_factor = (1.0 + 0.56 * n1 + 0.28 * n2 + 0.10 * n3).clamp(LAKE_R_MIN, LAKE_R_MAX);
        radius * mod_factor
    }

    /// Organic lake half-width at level coordinates `(lx, lz)` around lake `c`.
    /// Smoothly fades to `c.radius` near the center (`d < 0.25 * radius`) so there is no polar
    /// singularity at `d == 0`.
    #[inline]
    fn lake_w_half(&self, c: &Chan, lx: f64, lz: f64) -> f64 {
        let (dx, dz) = (lx - c.ax, lz - c.az);
        let d = dx.hypot(dz);
        if d < 1e-6 {
            return c.radius;
        }
        let target = self.lake_w_half_dir(c.ax, c.az, c.radius, dx / d, dz / d);
        let fade = hooks::smoothstep(d, 0.0, 0.25 * c.radius);
        hooks::lerp(fade, c.radius, target)
    }

    /// Lowest F9 ground over `LAKE_RIM_POINTS` fixed points on the organic shoreline and outer
    /// bank ring of the lake of node (level, i, j) (cached; a pure function of the seed and node).
    fn lake_rim_ground(&self, level: u8, i: i32, j: i32) -> Option<f64> {
        let key = LocalGridKey { level, i, j };
        if let Some(r) = self.cache.rim.get(&key) {
            return r;
        }
        let a = self.node(level, i, j);
        let radius = self.lake_radius(level, i, j);
        let mut rim: Option<f64> = None;
        // The organic shoreline edge and the outer bank edge: on a slope the downhill bank sits
        // below the shoreline edge, and a surface above it would need a dam there.
        for k in 0..2 * LAKE_RIM_POINTS {
            let th =
                std::f64::consts::TAU * f64::from(k % LAKE_RIM_POINTS) / f64::from(LAKE_RIM_POINTS);
            let (ux, uz) = (th.cos(), th.sin());
            let r_shore = self.lake_w_half_dir(a.x, a.z, radius, ux, uz);
            let r = if k < LAKE_RIM_POINTS {
                r_shore
            } else {
                self.hp.lake_bank * r_shore
            };
            let (lx, lz) = (a.x + r * ux, a.z + r * uz);
            let Some(q) = self.field.hk_level_unwarp(level, lx, lz, None) else {
                continue;
            };
            let Some(wp) = self.field.hk_unwarp_top(q.0, q.1, None) else {
                continue;
            };
            let h = f64::from(self.field.hk_height_only(wp.0, wp.1));
            rim = Some(rim.map_or(h, |m: f64| m.min(h)));
        }
        self.cache.rim.insert(key, rim);
        rim
    }

    // ----- v8 inland water bodies: glacial tarns, paternoster chains, lowland wetlands -------

    /// Unwarp a point `(lx, lz)` from `level` coordinates all the way to world F9 height.
    #[inline]
    fn level_f9_height(&self, level: u8, lx: f64, lz: f64) -> Option<f64> {
        let q = self.field.hk_level_unwarp(level, lx, lz, None)?;
        let wp = self.field.hk_unwarp_top(q.0, q.1, None)?;
        Some(f64::from(self.field.hk_height_only(wp.0, wp.1)))
    }

    /// Smooth 2-octave directional organic outline modulation around `(cx, cz)` for tarns and
    /// paternoster lakes. Purely directional so level sets never fold or spawn disconnected
    /// puddles, with gentle angular gradients so steep cirque headwalls never develop radial spikes.
    #[inline]
    fn organic_outline_mod(
        &self,
        salt_base: u64,
        cx: f64,
        cz: f64,
        r_scale: f64,
        ux: f64,
        uz: f64,
        r_min: f64,
        r_max: f64,
    ) -> f64 {
        let rx = cx + r_scale * ux;
        let rz = cz + r_scale * uz;
        let wl_warp = (1.15 * r_scale).max(16.0);
        let warp_amp = 0.22 * r_scale;
        let wx =
            rx + warp_amp * hooks::fbm(self.hydro_salt(salt_base), rx, rz, wl_warp, 2, 0.5);
        let wz = rz
            + warp_amp * hooks::fbm(self.hydro_salt(salt_base + 1), rx, rz, wl_warp, 2, 0.5);
        let s0 = self.hydro_salt(salt_base + 2);
        let wl1 = (1.05 * r_scale).max(16.0);
        let wl2 = (0.55 * r_scale).max(10.0);
        let n1 = hooks::gnoise(s0, wx / wl1, wz / wl1);
        let n2 = hooks::gnoise(s0.wrapping_add(1), wx / wl2, wz / wl2);
        (1.0 + 0.30 * n1 + 0.11 * n2).clamp(r_min, r_max)
    }

    /// Non-circular, headwall-backed D/kidney-shaped cirque tarn geometry at `(lx, lz)`.
    /// Returns `(d_eff, w_half, bank)` in L2 level coordinates.
    #[inline]
    fn tarn_geom(
        &self,
        ax: f64,
        az: f64,
        radius: f64,
        ux: f64,
        uz: f64,
        lx: f64,
        lz: f64,
    ) -> (f64, f64, f64) {
        let dx = lx - ax;
        let dz = lz - az;
        let xi = dx * ux + dz * uz;
        let eta = -dx * uz + dz * ux;
        let eta_n = (eta / radius).clamp(-1.6, 1.6);
        // Crescent curvature bending the basin arms around the uphill amphitheater headwall.
        let xi_eff = xi - 0.22 * radius * eta_n * eta_n;
        let rx = if xi_eff >= 0.0 {
            0.78 * radius
        } else {
            0.94 * radius
        };
        let ry = 1.32 * radius;
        let nx = xi_eff / rx;
        let ny = eta / ry;
        let r_ell = nx.hypot(ny);
        let mod_f = if r_ell < 1e-6 {
            1.0
        } else {
            let target = self.organic_outline_mod(
                TARN_SALT_OUTLINE,
                ax,
                az,
                radius,
                nx / r_ell,
                ny / r_ell,
                0.64,
                1.28,
            );
            let fade = hooks::smoothstep(r_ell, 0.0, 0.25);
            hooks::lerp(fade, 1.0, target)
        };
        let w_half = radius * mod_f;
        let d_eff = r_ell * radius;
        // Tight moraine lip downhill, broader amphitheater headwall uphill (capped at lake_bank).
        let u_outer = hooks::lerp(
            hooks::smoothstep(xi_eff / radius, -0.35, 0.35),
            1.30,
            self.hp.lake_bank,
        );
        (d_eff, w_half, u_outer * w_half)
    }

    /// Bit-exact culled variant of [`Self::tarn_geom`]: computes noise-free `d_eff = r_ell * radius`
    /// first and skips `organic_outline_mod` whenever `d_eff - 1.28 * radius` cannot improve `acc`.
    #[inline]
    fn tarn_geom_culled(
        &self,
        c: &Chan,
        lx: f64,
        lz: f64,
        gully: bool,
        in_bounds: bool,
        acc: &Acc,
    ) -> Option<(f64, f64, f64)> {
        let hp = &self.hp;
        let dx = lx - c.ax;
        let dz = lz - c.az;
        let xi = dx * c.tx + dz * c.tz;
        let eta = -dx * c.tz + dz * c.tx;
        let radius = c.radius;
        let eta_n = (eta / radius).clamp(-1.6, 1.6);
        let xi_eff = xi - 0.22 * radius * eta_n * eta_n;
        let rx = if xi_eff >= 0.0 {
            0.78 * radius
        } else {
            0.94 * radius
        };
        let ry = 1.32 * radius;
        let nx = xi_eff / rx;
        let ny = eta / ry;
        let r_ell = nx.hypot(ny);
        let d_eff = r_ell * radius;
        let w_max = 1.28 * radius + 1e-6;
        let min_score = d_eff - w_max;
        if gully && !in_bounds {
            if min_score >= acc.nearest.min(hp.gully_damp.1) {
                return None;
            }
        } else if (!gully || min_score >= acc.nearest.min(hp.gully_damp.1))
            && let Some(b) = acc.best
            && min_score >= b.score
            && (d_eff >= c.reach || min_score >= hp.blend_reach)
        {
            return None;
        }
        let mod_f = if r_ell < 1e-6 {
            1.0
        } else {
            let target = self.organic_outline_mod(
                TARN_SALT_OUTLINE,
                c.ax,
                c.az,
                radius,
                nx / r_ell,
                ny / r_ell,
                0.64,
                1.28,
            );
            let fade = hooks::smoothstep(r_ell, 0.0, 0.25);
            hooks::lerp(fade, 1.0, target)
        };
        let w_half = radius * mod_f;
        let u_outer = hooks::lerp(
            hooks::smoothstep(xi_eff / radius, -0.35, 0.35),
            1.30,
            hp.lake_bank,
        );
        Some((d_eff, w_half, u_outer * w_half))
    }

    /// Cached high-altitude glacial cirque tarn specification for L2 node `(2, i, j)`.
    fn tarn_spec(&self, i: i32, j: i32) -> Option<TarnSpec> {
        let key = LocalGridKey { level: 2, i, j };
        if let Some(cached) = self.cache.tarn.get(&key) {
            return cached;
        }
        let spec = self.compute_tarn_spec(i, j);
        self.cache.tarn.insert(key, spec);
        spec
    }

    fn compute_tarn_spec(&self, i: i32, j: i32) -> Option<TarnSpec> {
        let a = self.node(2, i, j);
        if !(260.0..=620.0).contains(&a.elev) {
            return None;
        }
        if self.spill_info(2, i, j).is_lake || self.down_pair(2, i, j).promoted {
            return None;
        }
        let q = self.field.hk_level_unwarp(2, a.x, a.z, None)?;
        let (_, m, _) = self.field.hk_uplift(q.0, q.1);
        if m < 0.28 {
            return None;
        }
        let fw = self.field.hk_form_weights(q.0, q.1);
        let w_alpine = 0.35 * fw[0] + fw[1] + fw[2];
        if w_alpine < 0.25 {
            return None;
        }
        let u_sel = hooks::unit(hooks::hash2(
            self.hydro_salt(TARN_SALT),
            i64::from(i),
            i64::from(j),
        ));
        if u_sel >= 0.55 * hooks::smoothstep(w_alpine, 0.25, 0.65) {
            return None;
        }
        // Estimate uphill headwall direction in L2 level coordinates.
        let step = 32.0;
        let q_px = self.field.hk_level_unwarp(2, a.x + step, a.z, Some(q))?;
        let q_mx = self.field.hk_level_unwarp(2, a.x - step, a.z, Some(q))?;
        let q_pz = self.field.hk_level_unwarp(2, a.x, a.z + step, Some(q))?;
        let q_mz = self.field.hk_level_unwarp(2, a.x, a.z - step, Some(q))?;
        let gx = (self.field.hk_shape_height(q_px.0, q_px.1)
            - self.field.hk_shape_height(q_mx.0, q_mx.1))
            / (2.0 * step);
        let gz = (self.field.hk_shape_height(q_pz.0, q_pz.1)
            - self.field.hk_shape_height(q_mz.0, q_mz.1))
            / (2.0 * step);
        let g = gx.hypot(gz);
        if !(0.06..=0.95).contains(&g) {
            return None;
        }
        let (ux, uz) = (gx / g, gz / g);
        let u_r = hooks::unit(hooks::hash2(
            self.hydro_salt(TARN_SALT_RADIUS),
            i64::from(i),
            i64::from(j),
        ));
        let radius = (hooks::lerp(u_r, 15.0, 28.0)
            * hooks::lerp(hooks::smoothstep(g, 0.15, 0.60), 1.10, 0.78))
        .clamp(14.0, 30.0);

        // Keep tarns clear of L0/L1 river corridors so they never collide with major valleys.
        for parent_lv in 0..2u8 {
            let (plx, plz) = self.field.hk_level_warp(parent_lv, q.0, q.1);
            if let Some(near) = self.nearest_active(parent_lv, plx, plz)
                && near.d < near.bank + 2.0 * radius + 16.0
            {
                return None;
            }
        }

        // Sample F9 rim ground densely on the organic shoreline and outer moraine lip so narrow
        // downhill cols never breach and perched columns stay at 0.
        let mut h_lip = f64::INFINITY;
        let mut ok_samples = 0u32;
        let n_pts = 48u32;
        for k in 0..n_pts {
            let th = std::f64::consts::TAU * f64::from(k) / f64::from(n_pts);
            let (ct, st) = (th.cos(), th.sin());
            let mod_f = self.organic_outline_mod(
                TARN_SALT_OUTLINE,
                a.x,
                a.z,
                radius,
                ct,
                st,
                0.64,
                1.28,
            );
            for scale in [0.95, 1.15, 1.35, 1.55] {
                let r_s = scale * mod_f;
                let eta = r_s * 1.32 * radius * st;
                let eta_n = (eta / radius).clamp(-1.6, 1.6);
                let rx = if ct >= 0.0 {
                    0.78 * radius
                } else {
                    0.94 * radius
                };
                let xi = r_s * rx * ct + 0.22 * radius * eta_n * eta_n;
                let lx = a.x + xi * ux - eta * uz;
                let lz = a.z + xi * uz + eta * ux;
                if let Some(h) = self.level_f9_height(2, lx, lz) {
                    h_lip = h_lip.min(h);
                    ok_samples += 1;
                }
            }
        }
        if ok_samples < 3 * n_pts || !h_lip.is_finite() || h_lip < 120.0 {
            return None;
        }
        let h_wall = self.level_f9_height(
            2,
            a.x + 1.65 * radius * ux,
            a.z + 1.65 * radius * uz,
        )?;
        // Require a genuine uphill cirque amphitheater backing.
        if h_wall - h_lip < 5.0 {
            return None;
        }
        let max_safe_w = h_lip - 0.85;
        let has_outflow = self.active_edge(2, i, j, false).is_some();
        let water_y = if has_outflow {
            let wa = self.water(2, i, j);
            if wa > max_safe_w || wa < 118.0 {
                return None;
            }
            wa
        } else {
            max_safe_w
        };
        Some(TarnSpec {
            water_y,
            radius,
            ux,
            uz,
            slope: g,
        })
    }

    /// Valley-elongated organic geometry for a paternoster lake bead at `(lx, lz)`.
    /// Returns `(d_eff, w_half, bank)` in level coordinates.
    #[inline]
    fn pater_geom(
        &self,
        cx: f64,
        cz: f64,
        a_semi: f64,
        b_semi: f64,
        tx: f64,
        tz: f64,
        lx: f64,
        lz: f64,
    ) -> (f64, f64, f64) {
        let dx = lx - cx;
        let dz = lz - cz;
        let u_t = dx * tx + dz * tz;
        let u_n = -dx * tz + dz * tx;
        let nx = u_t / a_semi;
        let ny = u_n / b_semi;
        let r_ell = nx.hypot(ny);
        let r_scale = 0.5 * (a_semi + b_semi);
        let mod_f = if r_ell < 1e-6 {
            1.0
        } else {
            let target = self.organic_outline_mod(
                PATER_SALT_OUTLINE,
                cx,
                cz,
                r_scale,
                nx / r_ell,
                ny / r_ell,
                0.66,
                1.28,
            );
            let fade = hooks::smoothstep(r_ell, 0.0, 0.25);
            hooks::lerp(fade, 1.0, target)
        };
        let w_half = r_scale * mod_f;
        let d_eff = r_ell * r_scale;
        (d_eff, w_half, self.hp.lake_bank * w_half)
    }

    /// Bit-exact culled variant of [`Self::pater_geom`]: computes noise-free `d_eff = r_ell * r_scale`
    /// first and skips `organic_outline_mod` whenever `d_eff - 1.28 * r_scale` cannot improve `acc`.
    #[inline]
    fn pater_geom_culled(
        &self,
        c: &Chan,
        lx: f64,
        lz: f64,
        gully: bool,
        in_bounds: bool,
        acc: &Acc,
    ) -> Option<(f64, f64, f64)> {
        let hp = &self.hp;
        let dx = lx - c.ax;
        let dz = lz - c.az;
        let u_t = dx * c.tx + dz * c.tz;
        let u_n = -dx * c.tz + dz * c.tx;
        let nx = u_t / c.radius;
        let ny = u_n / c.r_cross;
        let r_ell = nx.hypot(ny);
        let r_scale = 0.5 * (c.radius + c.r_cross);
        let d_eff = r_ell * r_scale;
        let w_max = 1.28 * r_scale + 1e-6;
        let min_score = d_eff - w_max;
        if gully && !in_bounds {
            if min_score >= acc.nearest.min(hp.gully_damp.1) {
                return None;
            }
        } else if (!gully || min_score >= acc.nearest.min(hp.gully_damp.1))
            && let Some(b) = acc.best
            && min_score >= b.score
            && (d_eff >= c.reach || min_score >= hp.blend_reach)
        {
            return None;
        }
        let mod_f = if r_ell < 1e-6 {
            1.0
        } else {
            let target = self.organic_outline_mod(
                PATER_SALT_OUTLINE,
                c.ax,
                c.az,
                r_scale,
                nx / r_ell,
                ny / r_ell,
                0.66,
                1.28,
            );
            let fade = hooks::smoothstep(r_ell, 0.0, 0.25);
            hooks::lerp(fade, 1.0, target)
        };
        let w_half = r_scale * mod_f;
        Some((d_eff, w_half, hp.lake_bank * w_half))
    }

    /// Cached stepped mountain lake chain (paternoster beads) hosted along an active L1/L2 edge.
    fn pater_beads(&self, level: u8, i: i32, j: i32, split: bool) -> Option<Arc<[PaterBead]>> {
        if level == 0 || split {
            return None;
        }
        let key = LocalProfKey { level, i, j, split };
        if let Some(v) = self.cache.pater.get(&key) {
            return v;
        }
        let computed = self.compute_pater_beads(level, i, j);
        let v: Option<Arc<[PaterBead]>> = if computed.is_empty() {
            None
        } else {
            Some(Arc::from(computed))
        };
        self.cache.pater.insert(key, v.clone());
        v
    }

    fn compute_pater_beads(&self, level: u8, i: i32, j: i32) -> Vec<PaterBead> {
        let Some(target) = self.active_edge(level, i, j, false) else {
            return Vec::new();
        };
        let Some(prof) = self.profile(level, i, j, false) else {
            return Vec::new();
        };
        let Some(curve) = self.edge_curve(level, i, j, false) else {
            return Vec::new();
        };
        // Respect shoreline and capture truncation so beads never overlap junctions or sea.
        let mut end_s = curve.total_len;
        if prof.s_sea.is_finite() {
            end_s = end_s.min(prof.s_sea - 64.0);
        }
        if let Some(cap) = self.capture(level, i, j, false) {
            if cap.k == 0 {
                return Vec::new();
            }
            end_s = end_s.min(cap.s1 - 48.0);
        }
        let min_len = if level == 1 { 480.0 } else { 240.0 };
        if end_s < min_len {
            return Vec::new();
        }
        let wa = self.water(level, i, j);
        let wb = self.water(level, target.0, target.1);
        let s_avg = (wa - wb) / end_s;
        if !(0.012..=0.24).contains(&s_avg) {
            return Vec::new();
        }
        let (mx, mz) = curve.eval_at_arc(0.5 * end_s);
        let Some(qm) = self.field.hk_level_unwarp(level, mx, mz, None) else {
            return Vec::new();
        };
        let (_, m_mid, _) = self.field.hk_uplift(qm.0, qm.1);
        let h_mid = self.field.hk_shape_height(qm.0, qm.1);
        if m_mid < 0.18 || h_mid < 85.0 {
            return Vec::new();
        }
        let h_edge = hooks::hash2(
            self.hydro_salt(PATER_SALT + u64::from(level)),
            i64::from(i),
            i64::from(j),
        );
        let prob = if level == 1 { 0.55 } else { 0.42 };
        if hooks::unit(h_edge) >= prob {
            return Vec::new();
        }

        let k_target: usize = if level == 1 {
            2 + ((hooks::mix(h_edge) % 3) as usize) // 2..=4 stepped lakes
        } else {
            2
        };

        // Lay out candidate centers along [0.16 * end_s, 0.84 * end_s] with generous gaps.
        let mut cands: Vec<(f64, f64, f64, f64, f64, f64, f64)> = Vec::with_capacity(k_target);
        let s_start = 0.16 * end_s;
        let s_span = 0.68 * end_s;
        for m in 0..k_target {
            let hm = hooks::mix(
                h_edge
                    ^ (u64::try_from(m).unwrap_or(0) + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15),
            );
            let base_frac = (m as f64 + 0.5) / (k_target as f64);
            let jitter = (hooks::unit(hm) - 0.5) * (0.28 / k_target as f64);
            let s_c = s_start + (base_frac + jitter).clamp(0.05, 0.95) * s_span;
            let (a_lo, a_hi, b_lo, b_hi) = if level == 1 {
                (24.0, 42.0, 13.0, 23.0)
            } else {
                (16.0, 26.0, 9.0, 15.0)
            };
            let a_semi = hooks::lerp(hooks::unit(hooks::mix(hm)), a_lo, a_hi);
            let b_semi = hooks::lerp(hooks::unit(hooks::mix(hm ^ 0xA5A5_5A5A)), b_lo, b_hi);
            if let Some(prev) = cands.last() {
                let min_gap = 1.8 * (prev.1 + a_semi) + 28.0;
                if s_c - prev.0 < min_gap {
                    continue;
                }
            }
            if s_c - a_semi < 32.0 || s_c + a_semi > end_s - 32.0 {
                continue;
            }
            let (cx, cz) = curve.eval_at_arc(s_c);
            let (p0x, p0z) = curve.eval_at_arc((s_c - 8.0).max(0.0));
            let (p1x, p1z) = curve.eval_at_arc((s_c + 8.0).min(end_s));
            let (dx, dz) = (p1x - p0x, p1z - p0z);
            let dn = dx.hypot(dz);
            if dn < 1e-6 {
                continue;
            }
            cands.push((s_c, a_semi, b_semi, cx, cz, dx / dn, dz / dn));
        }
        if cands.len() < 2 {
            return Vec::new();
        }

        // Evaluate downstream-to-upstream so each bead is rim-locked, strictly stepped above
        // the next bead downstream, and never pulled down by the next bead's inlet ramp.
        let r_step = 0.38 * self.hp.blend_slope;
        let mut beads_rev: Vec<PaterBead> = Vec::with_capacity(cands.len());
        let mut w_next = wb;
        for &(s_c, a_semi, b_semi, cx, cz, tx, tz) in cands.iter().rev() {
            let s_lo = s_c - a_semi;
            let s_hi = s_c + a_semi;
            // Skip any bead whose buffered span `[s_lo - 24.0, s_hi + 24.0]` intersects a
            // knickpoint waterfall gap so paternoster basins never collide with plunging falls.
            let k_lo = (s_lo - 24.0).max(0.0);
            let k_hi = (s_hi + 24.0).min(end_s);
            let mut hits_knick = false;
            let mut sk = k_lo;
            while sk <= k_hi {
                if prof.in_knick_gap(wa, wb, sk, self.hp.knick_gap, self.hp.water_slope) {
                    hits_knick = true;
                    break;
                }
                sk += 1.0;
            }
            if !hits_knick
                && prof.in_knick_gap(wa, wb, k_hi, self.hp.knick_gap, self.hp.water_slope)
            {
                hits_knick = true;
            }
            if hits_knick {
                continue;
            }
            let w_hi = prof.water(wa, wb, s_hi);
            let w_lo = prof.water(wa, wb, s_lo);
            // Sample F9 rim ground on organic shoreline and bank.
            let r_scale = 0.5 * (a_semi + b_semi);
            let mut h_rim_min = f64::INFINITY;
            let mut ok_n = 0u32;
            let n_pts = 20u32;
            for k in 0..n_pts {
                let th = std::f64::consts::TAU * f64::from(k) / f64::from(n_pts);
                let (ct, st) = (th.cos(), th.sin());
                let mod_f = self.organic_outline_mod(
                    PATER_SALT_OUTLINE,
                    cx,
                    cz,
                    r_scale,
                    ct,
                    st,
                    0.66,
                    1.28,
                );
                for scale in [1.0, 1.45] {
                    // Don't let the downstream river outlet floor at 1.45*a_semi falsely veto
                    // a rim-locked glacial lake basin.
                    if scale > 1.0 && ct > 0.65 {
                        continue;
                    }
                    let u_t = scale * mod_f * a_semi * ct;
                    let u_n = scale * mod_f * b_semi * st;
                    let lx = cx + u_t * tx - u_n * tz;
                    let lz = cz + u_t * tz + u_n * tx;
                    if let Some(h) = self.level_f9_height(level, lx, lz) {
                        h_rim_min = h_rim_min.min(h);
                        ok_n += 1;
                    }
                }
            }
            if ok_n < n_pts || !h_rim_min.is_finite() {
                continue;
            }
            // Also cap by the downstream bead's inlet ramp so `pater_chain_water` is exact
            // `water_y` across the entire `[s_lo, s_hi]` span with 0.0 inlet/outlet step.
            let mut w_bead = w_hi.min(h_rim_min - 0.25);
            if let Some(down) = beads_rev.last() {
                let w_ramp_cap = down.water_y + r_step * (down.s_lo - s_hi).max(0.0);
                w_bead = w_bead.min(w_ramp_cap);
            }
            if w_bead < SEA_LEVEL + 2.0 || w_bead > w_lo || w_bead < w_next + 1.2 {
                continue;
            }
            w_next = w_bead;
            beads_rev.push(PaterBead {
                cx,
                cz,
                tx,
                tz,
                a_semi,
                b_semi,
                s_lo,
                s_hi,
                water_y: w_bead,
            });
        }
        if beads_rev.len() < 2 {
            return Vec::new();
        }
        beads_rev.reverse();
        beads_rev
    }

    /// Piecewise-continuous, strictly non-increasing water surface along a connecting L1/L2 river
    /// edge hosting paternoster lake beads. Guarantees `0.0`-block step at every bead inlet/outlet
    /// and ramp slope strictly gentler than `0.5 * blend_slope` so `blended_water` never cuts dry.
    #[inline]
    fn apply_pater_beads(&self, beads: &[PaterBead], mut w: f64, s: f64) -> f64 {
        let r_step = 0.38 * self.hp.blend_slope;
        for b in beads {
            if s <= b.s_hi {
                let term = if s >= b.s_lo {
                    b.water_y
                } else {
                    b.water_y + r_step * (b.s_lo - s)
                };
                w = w.min(term);
            } else {
                w = w.min(b.water_y);
            }
        }
        w
    }

    #[inline]
    fn pater_chain_water(&self, level: u8, i: i32, j: i32, split: bool, w: f64, s: f64) -> f64 {
        if level == 0 || split {
            return w;
        }
        let Some(beads) = self.pater_beads(level, i, j, split) else {
            return w;
        };
        self.apply_pater_beads(&beads, w, s)
    }

    /// Shallow irregular lowland wetland / bog geometry with anastomosing sloughs, open bog pools,
    /// and dry peat hummock islets. Returns `(d_eff, w_half, bank)` in L2 level coordinates.
    #[inline]
    fn wetland_geom(&self, c: &Chan, lx: f64, lz: f64) -> (f64, f64, f64) {
        let w_half = c.radius;
        let bank = self.hp.lake_bank * w_half;
        let rdx = lx - c.ax;
        let rdz = lz - c.az;
        let r_max = 1.32 * c.radius + 26.0;
        if rdx * rdx + rdz * rdz > r_max * r_max {
            return (c.reach + 10.0, w_half, bank);
        }
        let wx = lx
            + 26.0 * hooks::fbm(self.hydro_salt(WET_SALT_WARP_X), lx, lz, 75.0, 2, 0.5);
        let wz = lz
            + 26.0 * hooks::fbm(self.hydro_salt(WET_SALT_WARP_Z), lx, lz, 75.0, 2, 0.5);
        let dx = wx - c.ax;
        let dz = wz - c.az;
        let u_r = dx * c.tx + dz * c.tz;
        let v_r = -dx * c.tz + dz * c.tx;
        let r_aniso = (u_r / c.radius).hypot(v_r / c.r_cross);
        let mod_o = (1.0
            + 0.34 * hooks::gnoise(self.hydro_salt(WET_SALT_OUTLINE), wx / 52.0, wz / 52.0))
        .clamp(0.66, 1.32);
        let d_norm = r_aniso / mod_o;
        let m_outer = 1.0 - hooks::smoothstep(d_norm, 0.48, 1.0);
        if m_outer <= 1e-6 {
            return (c.reach + 10.0, w_half, bank);
        }
        // Anastomosing sloughs + irregular bog pools + dry sedge/peat hummock islets (3-14b wide).
        let slough = 1.0
            - hooks::smoothstep(
                hooks::fbm(self.hydro_salt(WET_SALT_SLOUGH), wx, wz, 40.0, 3, 0.5).abs(),
                0.04,
                0.20,
            );
        let pool = hooks::smoothstep(
            hooks::fbm(self.hydro_salt(WET_SALT_POOL), wx, wz, 64.0, 2, 0.5),
            -0.06,
            0.32,
        );
        let sp_max = slough.max(0.88 * pool);
        let d_eff = if m_outer <= 0.0 {
            bank
        } else {
            let hummock = hooks::smoothstep(
                hooks::fbm(self.hydro_salt(WET_SALT_HUMMOCK), lx, lz, 15.0, 2, 0.5),
                0.14,
                0.40,
            );
            // Subtracting `0.18 * (1 - m_outer)` guarantees BOTH:
            // 1. Exact C0 continuity at every interior hummock shoreline (`wet_level == 0 -> d_eff == w_half`),
            // 2. Exact C0/C1 closure at the outer basin perimeter (`m_outer == 0 -> wet_level == -0.18 -> dry_t == 1.0 -> d_eff == bank`).
            let wet_level = m_outer
                * (0.76 * sp_max - 0.60 * hummock * (1.0 - 0.55 * slough))
                - 0.18 * (1.0 - m_outer);
            if wet_level > 0.0 {
                w_half * (1.0 - wet_level.clamp(0.0, 0.96))
            } else {
                let dry_t = (-wet_level / 0.18).clamp(0.0, 1.0);
                w_half * (1.0 + (self.hp.lake_bank - 1.0) * dry_t)
            }
        };
        (d_eff, w_half, bank)
    }

    /// Cached lowland wetland / bog basin specification for even-even L2 lattice nodes `(2, i, j)`.
    fn wetland_spec(&self, i: i32, j: i32) -> Option<WetlandSpec> {
        if i.rem_euclid(2) != 0 || j.rem_euclid(2) != 0 {
            return None;
        }
        let key = LocalGridKey { level: 2, i, j };
        if let Some(cached) = self.cache.wet.get(&key) {
            return cached;
        }
        let spec = self.compute_wetland_spec(i, j);
        self.cache.wet.insert(key, spec);
        spec
    }

    fn compute_wetland_spec(&self, i: i32, j: i32) -> Option<WetlandSpec> {
        let a = self.node(2, i, j);
        if !(63.5..=88.0).contains(&a.elev) {
            return None;
        }
        if self.spill_info(2, i, j).is_lake || self.down_pair(2, i, j).promoted {
            return None;
        }
        if self.active_edge(2, i, j, false).is_some() {
            return None;
        }
        // Ensure no active L2 creek starts at or flows through an immediate neighbour node.
        for dj in -1..=1 {
            for di in -1..=1 {
                if di == 0 && dj == 0 {
                    continue;
                }
                let (ni, nj) = (i + di, j + dj);
                if self.active_edge(2, ni, nj, false).is_some()
                    && (self.down_pair(2, ni, nj).primary == Some((i, j))
                        || ((self.node(2, ni, nj).x - a.x).abs() < 140.0
                            && (self.node(2, ni, nj).z - a.z).abs() < 140.0))
                {
                    return None;
                }
            }
        }
        let q = self.field.hk_level_unwarp(2, a.x, a.z, None)?;
        let wp = self.field.hk_unwarp_top(q.0, q.1, None)?;
        let p = self.field.hk_params();
        let (ox, oz) = (wp.0 + p.origin.0, wp.1 + p.origin.1);
        // Exact F9 regional humid swamp mask (`s(24)`, wavelength 3600).
        let swamp_reg = hooks::smoothstep(
            hooks::fbm(self.field.hk_salt(24), ox, oz, 3600.0, 2, 0.5),
            0.04,
            0.22,
        );
        if swamp_reg < 0.12 {
            return None;
        }
        let col = self.field.hk_column_traced(wp.0, wp.1).0;
        if col.mountain >= 0.08 || col.continents <= -0.10 {
            return None;
        }
        let h_center = f64::from(col.height);
        if !(63.6..=84.0).contains(&h_center) {
            return None;
        }
        let h0 = hooks::hash2(self.hydro_salt(WET_SALT), i64::from(i), i64::from(j));
        if hooks::unit(h0) >= 0.78 * hooks::smoothstep(swamp_reg, 0.12, 0.55) {
            return None;
        }
        let h1 = hooks::mix(h0);
        let h2 = hooks::mix(h1);
        let r_base = hooks::lerp(hooks::unit(h1), 48.0, 82.0);
        let aspect = hooks::lerp(hooks::unit(h2), 1.30, 1.85);
        let a_semi = (r_base * aspect.sqrt()).min(98.0);
        let b_semi = r_base / aspect.sqrt();
        let phi = hooks::unit(hooks::mix(h2)) * std::f64::consts::TAU;
        let (tx, tz) = (phi.cos(), phi.sin());

        // Keep lowland wetlands cleanly clear of L0 and L1 river corridors.
        for parent_lv in 0..2u8 {
            let (plx, plz) = self.field.hk_level_warp(parent_lv, q.0, q.1);
            if let Some(near) = self.nearest_active(parent_lv, plx, plz)
                && near.d < near.bank + 1.35 * a_semi + 32.0
            {
                return None;
            }
        }

        // Sample F9 rim ground out to the full warped outer envelope (`1.35 * a_semi + 26.0`)
        // so warped lobes never breach lower terrain; require a flat lowland basin above sea.
        let mut h_rim_min = f64::INFINITY;
        let mut h_rim_max = f64::NEG_INFINITY;
        let mut ok_n = 0u32;
        let n_pts = 24u32;
        let a_outer = 1.35 * a_semi + 26.0;
        let b_outer = 1.35 * b_semi + 26.0;
        for k in 0..n_pts {
            let th = std::f64::consts::TAU * f64::from(k) / f64::from(n_pts);
            let (ct, st) = (th.cos(), th.sin());
            for (ra, rb) in [
                (a_semi, b_semi),
                (1.20 * a_semi, 1.20 * b_semi),
                (a_outer, b_outer),
            ] {
                let u_r = ra * ct;
                let v_r = rb * st;
                let lx = a.x + u_r * tx - v_r * tz;
                let lz = a.z + u_r * tz + v_r * tx;
                if let Some(h) = self.level_f9_height(2, lx, lz) {
                    h_rim_min = h_rim_min.min(h);
                    h_rim_max = h_rim_max.max(h);
                    ok_n += 1;
                }
            }
        }
        if ok_n < n_pts || !h_rim_min.is_finite() {
            return None;
        }
        if h_rim_max - h_rim_min > 18.0 || h_rim_min < SEA_LEVEL + 0.4 {
            return None;
        }
        let water_y = (h_rim_min - 0.18).max(SEA_LEVEL + 0.22);
        Some(WetlandSpec {
            water_y,
            a_semi,
            b_semi,
            tx,
            tz,
        })
    }

    /// Unified geometry evaluator for every lake/basin `Chan` (`Spill`, `Tarn`, `Paternoster`,
    /// `Wetland`). Used identically by both `scan_level` and `nearest_active` so `nearest_chan`
    /// agrees bit-for-bit with `sample_column`.
    #[inline]
    fn eval_lake_chan(&self, c: &Chan, lx: f64, lz: f64) -> (f64, f64, f64) {
        match c.lake_kind {
            LakeKind::Spill => {
                let d = (lx - c.ax).hypot(lz - c.az);
                let w_half = self.lake_w_half(c, lx, lz);
                (d, w_half, self.hp.lake_bank * w_half)
            }
            LakeKind::Tarn => self.tarn_geom(c.ax, c.az, c.radius, c.tx, c.tz, lx, lz),
            LakeKind::Paternoster => {
                self.pater_geom(c.ax, c.az, c.radius, c.r_cross, c.tx, c.tz, lx, lz)
            }
            LakeKind::Wetland => self.wetland_geom(c, lx, lz),
        }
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
        let a = self.node(level, i, j);
        if a.elev <= SEA_LEVEL {
            return None;
        }
        let dp = self.down_pair(level, i, j);
        let (t, share) = if split {
            (dp.secondary?, 1.0 - dp.primary_share)
        } else {
            (dp.primary?, dp.primary_share)
        };
        let fa = self.flux(level, i, j) * share;
        let b = self.node(level, t.0, t.1);
        let dist = (b.x - a.x).hypot(b.z - a.z).max(1.0);
        let slope = (a.elev - b.elev).max(0.0) / dist;
        if let Some(c) = self.capture(level, i, j, split) {
            // Captured: drawn (and so active) only past the first sample, with its own flux.
            (c.k > 0 && self.active_with_slope(level, fa, fa, slope)).then_some(t)
        } else {
            let fb = self.flux(level, t.0, t.1);
            self.active_with_slope(level, fa, fb, slope).then_some(t)
        }
    }

    /// Whether lattice node `(level, i, j)` is either a valid inland river head or fed by an
    /// active, uncaptured upstream edge whose source is valid. Cached in `H_SRC`.
    ///
    /// Acyclic because every upstream neighbour `(ni, nj)` has strictly larger `key` than `(i, j)`.
    fn has_valid_source(&self, level: u8, i: i32, j: i32) -> bool {
        let key = LocalGridKey { level, i, j };
        if let Some(v) = self.cache.src.get(&key) {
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
        self.cache.src.insert(key, valid);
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
    fn profile(&self, level: u8, i: i32, j: i32, split: bool) -> Option<Arc<Profile>> {
        let key = LocalProfKey { level, i, j, split };
        if let Some(p) = self.cache.prof.get(&key) {
            return Some(p);
        }
        let dp = self.down_pair(level, i, j);
        let t = if split { dp.secondary } else { dp.primary }?;
        let cap = self.capture(level, i, j, split);
        if cap.is_some_and(|c| c.k == 0) {
            return None;
        }
        let p = Arc::new(self.compute_profile(level, (i, j), t, split, cap));
        let bytes = p.bytes();
        self.cache.prof.insert(key, p.clone());
        self.cache.prof_bytes.fetch_add(bytes, AtomicOrdering::Relaxed);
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
        split: bool,
        cap: Option<Capture>,
    ) -> Profile {
        let hp = &self.hp;
        let b = self.node(level, to.0, to.1);
        let curve = self
            .edge_curve(level, from.0, from.1, split)
            .expect("profile for existing edge");
        let (len, s1, p1, p2) = match cap {
            Some(c) => (c.s, c.s1, (c.cx, c.cz), (c.jx, c.jz)),
            None => (curve.total_len, 0.0, (b.x, b.z), (b.x, b.z)),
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
            let s = len * t;
            let (lx, lz) = if cap.is_none() || s <= s1 {
                curve.eval_at_arc(s)
            } else {
                let u = if len - s1 > 1e-9 {
                    (s - s1) / (len - s1)
                } else {
                    1.0
                };
                (p1.0 + u * (p2.0 - p1.0), p1.1 + u * (p2.1 - p1.1))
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
        // Section 14: the incision ceiling `u = G - D`, `D = incise_max * carve_scale(S, G - sea,
        // flux)` with `S` the ground's fall per world column around each sample (mean of up to
        // four intervals) and the edge's own flux.
        let dp = self.down_pair(level, from.0, from.1);
        let share = if split {
            1.0 - dp.primary_share
        } else {
            dp.primary_share
        };
        let flux = self.flux(level, from.0, from.1) * share;
        let s_int: Vec<f64> = (0..k)
            .map(|n| {
                if allow[n] > 0.0 {
                    hp.water_slope * (g[n] - g[n + 1]).max(0.0) / allow[n]
                } else {
                    0.0
                }
            })
            .collect();
        let u: Vec<f32> = (0..=k)
            .map(|n| {
                let lo = n.saturating_sub(2);
                let hi = (n + 1).min(k - 1);
                let slope = s_int[lo..=hi].iter().sum::<f64>() / (hi + 1 - lo) as f64;
                let d = hp.incise_max * carve_scale(hp, slope, g[n] - SEA_LEVEL, flux);
                (g[n] - d) as f32
            })
            .collect();
        // Forward staircase (see `Profile`): the water starts at the ceiling, falls at most the
        // allowance and steps down `knick_lag` at a knickpoint wherever it meets the ceiling.
        // Built from the stored f32 values with the same arithmetic as `Profile::f_kc`.
        let ds = len / k as f64;
        let mut f: Vec<f32> = Vec::with_capacity(k + 1);
        let mut kc: Vec<f32> = Vec::with_capacity(k + 1);
        f.push(u[0]);
        kc.push(0.0);
        for n in 0..k {
            let (f0, u0, u1) = (f64::from(f[n]), f64::from(u[n]), f64::from(u[n + 1]));
            let al = (f64::from(cum[n + 1]) - f64::from(cum[n])).max(0.0);
            let (sigma, alpha) = ((u0 - u1) / ds, al / ds);
            let at = ProfAt {
                n,
                x: ds,
                ds,
                sigma,
                alpha,
                knick: sigma > alpha && hp.knick_lag > 0.0,
                g0: (u0 - f0).max(0.0),
            };
            if at.knick {
                let j = Profile::knicks_before(&at, hp.knick_lag, ds);
                let w = (f0 - alpha * ds - hp.knick_lag * j).min(f0);
                f.push(w as f32);
                kc.push((f64::from(kc[n]) + hp.knick_lag * j) as f32);
            } else {
                f.push(f0.min(u1) as f32);
                kc.push(kc[n]);
            }
        }
        let a_tot = f64::from(cum[k]);
        // Shoreline of any uncaptured edge that starts underwater or reaches the sea: bisect
        // between the land sample and the sea sample along the straight level-space segment.
        // Land and sea are split at `SHORE_LEVEL` (the server's sea line), not at `SEA_LEVEL`.
        let s_sea = if cap.is_none() {
            if g[0] < SHORE_LEVEL {
                0.0
            } else if b.elev <= SEA_LEVEL || g[k] < SHORE_LEVEL {
                // First sustained crossing into the sea (so a barrier island offshore does not
                // pull the mouth across open ocean), falling back to the last land sample.
                let cross = (0..k)
                    .find(|&n| {
                        g[n] >= SHORE_LEVEL
                            && g[n + 1] < SHORE_LEVEL
                            && (n + 1 == k
                                || g[(n + 2)..=(n + 3).min(k)].iter().any(|&h| h < SHORE_LEVEL))
                    })
                    .or_else(|| (0..k).rev().find(|&n| g[n] >= SHORE_LEVEL));
                match cross {
                    Some(n) => {
                        let (mut lo, mut hi) = (n as f64 / k as f64, (n + 1) as f64 / k as f64);
                        let mut pv = Some((qs[n], lv[n]));
                        for _ in 0..8 {
                            let mid = f64::midpoint(lo, hi);
                            let (lx, lz) = curve.eval_at_arc(mid * len);
                            let q = self.unwarp_walk(level, lx, lz, &mut pv);
                            if self.field.hk_shape_height(q.0, q.1) >= SHORE_LEVEL {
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
            u,
            a: cum,
            kc,
            a_tot,
            gmin,
            s_sea,
            lag: hp.knick_lag,
            water_slope: hp.water_slope,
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
        let key = LocalProfKey { level, i, j, split };
        if let Some(c) = self.cache.cap.get(&key) {
            return c;
        }
        let c = self.compute_capture(level, i, j, split);
        self.cache.cap.insert(key, c);
        c
    }

    fn compute_capture(&self, level: u8, i: i32, j: i32, split: bool) -> Option<Capture> {
        let a = self.node(level, i, j);
        if a.elev <= SEA_LEVEL {
            return None;
        }
        let curve = self.edge_curve(level, i, j, split)?;
        let len = curve.total_len;
        let n = ((len / self.hp.capture_step).ceil() as usize).max(1);
        let margin =
            self.hp.capture_margin * self.half_width(level, self.hp.active_flux[level as usize]);
        let mut prev = None;
        for k in 0..=n {
            let f = k as f64 / n as f64;
            let s_cur = f * len;
            let (lx, lz) = curve.eval_at_arc(s_cur);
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
                    pdelta: nr.chan.delta_branch,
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
                    let r = (nr.w_half - 1.0).max(0.0);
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
        let bundle = self.node_bundle(cap.plevel, cap.pi, cap.pj);
        let found: Option<Chan> = if cap.plake {
            if cap.ppiece >= PATER_PIECE_BASE {
                let rp = bundle
                    .prim_river
                    .get_or_init(|| self.bake_river_part(cap.plevel, cap.pi, cap.pj, false));
                rp.segs
                    .iter()
                    .copied()
                    .find(|c| c.lake && c.piece == cap.ppiece)
            } else {
                let meta = self.node_meta(cap.plevel, cap.pi, cap.pj);
                *bundle
                    .lake
                    .get_or_init(|| self.bake_lake_part(cap.plevel, cap.pi, cap.pj, meta.flags))
            }
        } else if cap.pdelta > 0 {
            let delta = if cap.psplit {
                bundle
                    .split_delta
                    .get_or_init(|| self.bake_delta_part(cap.plevel, cap.pi, cap.pj, true))
            } else {
                bundle
                    .prim_delta
                    .get_or_init(|| self.bake_delta_part(cap.plevel, cap.pi, cap.pj, false))
            };
            delta
                .iter()
                .copied()
                .find(|c| c.delta_branch == cap.pdelta && c.piece == cap.ppiece)
        } else {
            let rp = if cap.psplit {
                bundle
                    .split_river
                    .get_or_init(|| self.bake_river_part(cap.plevel, cap.pi, cap.pj, true))
            } else {
                bundle
                    .prim_river
                    .get_or_init(|| self.bake_river_part(cap.plevel, cap.pi, cap.pj, false))
            };
            if cap.ppiece >= CONN_PIECE {
                rp.conn.filter(|c| c.piece == cap.ppiece)
            } else {
                rp.segs
                    .iter()
                    .copied()
                    .find(|c| !c.lake && c.piece == cap.ppiece)
            }
        };
        if let Some(c) = found {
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
        let key = LocalGridKey { level, i, j };
        if let Some(r) = self.cache.raw.get(&key) {
            return r;
        }
        let r = self.compute_raw_level(level, i, j);
        self.cache.raw.insert(key, r);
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
        if c.delta_branch > 0 {
            return hooks::lerp(t, c.wa, c.wb).max(SEA_LEVEL);
        }
        let s = Self::arc_of(c.s0, c.s1, t);
        let w = Self::water_at(
            self.profile_of(level, c.lake, c.ei, c.ej, c.split)
                .as_deref(),
            c.wa,
            c.wb,
            s,
        );
        if !c.lake {
            self.pater_chain_water(level, c.ei, c.ej, c.split, w, s)
        } else {
            w
        }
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
    ) -> Option<Arc<Profile>> {
        if lake {
            None
        } else {
            self.profile(level, i, j, split)
        }
    }

    #[inline]
    fn water_at(p: Option<&Profile>, wa: f64, wb: f64, s: f64) -> f64 {
        match p {
            Some(p) => p.water_smoothed(wa, wb, s),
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
        let table = if new {
            &self.cache.water
        } else {
            &self.cache.water_old
        };
        let gk = |i: i32, j: i32| LocalGridKey { level, i, j };
        let base = |i: i32, j: i32| {
            if new {
                self.raw_level(level, i, j)
            } else {
                self.raw_water(level, i, j)
            }
        };
        if let Some(w) = table.get(&gk(i, j)) {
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
            local.get(&n).copied().or_else(|| table.get(&gk(n.0, n.1)))
        };
        while let Some(&(ci, cj)) = stack.last() {
            if local.contains_key(&(ci, cj)) {
                stack.pop();
                continue;
            }
            if let Some(w) = table.get(&gk(ci, cj)) {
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
                table.insert(gk(ci, cj), down_max);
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
    fn chan_half_width(&self, level: u8, c: &Chan, flux: f64, t: f64, lx: f64, lz: f64) -> f64 {
        self.chan_width_est(level, c, flux, t, lx, lz).0
    }

    /// Half width and estuary ramp value (0..1, smoothstep of the arc position over the
    /// `estuary_ramp * half_width` blocks that end at the shoreline) of piece `c` at `t`.
    /// Uses a quadratic flare curve with asymmetric spatial noise so mouths open organically.
    #[inline]
    fn chan_width_est(
        &self,
        level: u8,
        c: &Chan,
        flux: f64,
        t: f64,
        lx: f64,
        lz: f64,
    ) -> (f64, f64) {
        let mut w = self.half_width(level, flux);
        if c.head_len > 0.0 && c.piece < CONN_PIECE {
            let s = Self::arc_of(c.s0, c.s1, t);
            if s < c.head_len {
                let taper = hooks::smoothstep(s, 0.0, c.head_len);
                w *= hooks::lerp(taper, HEAD_MIN_SCALE[level as usize], 1.0);
            }
        }
        if c.piece >= CONN_PIECE && c.wend < w {
            return (hooks::lerp(t, w, c.wend), 0.0);
        }
        if c.delta_branch > 0 {
            if !c.s_sea.is_finite() {
                return (w, 0.0);
            }
            let s = Self::arc_of(c.s0, c.s1, t);
            let flare_len = (8.5 * w).max(52.0);
            let e = hooks::smoothstep(s, c.s_sea - flare_len, c.s_sea);
            if e <= 0.0 {
                return (w, 0.0);
            }
            let wide = (w * 1.85).min(26.0_f64.max(w));
            let est_n = 0.65 * hooks::gnoise(self.hydro_salt(ESTUARY_SALT_1), lx / 42.0, lz / 42.0)
                + 0.35 * hooks::gnoise(self.hydro_salt(ESTUARY_SALT_2), lx / 19.0, lz / 19.0);
            let mod_factor = (1.0 + 0.24 * e * est_n).clamp(0.76, DELTA_MOD_MAX);
            return (hooks::lerp(e * e, w, wide) * mod_factor, e * 0.88);
        }
        if !c.s_sea.is_finite() {
            return (w, 0.0);
        }
        let hp = &self.hp;
        let (est_width, est_cap, est_ramp, mod_amp) = match level {
            0 => (hp.estuary_width, hp.estuary_cap, hp.estuary_ramp, 0.26),
            1 => (ESTUARY_WIDTH_L1, ESTUARY_CAP_L1, ESTUARY_RAMP_L1, 0.16),
            _ => (ESTUARY_WIDTH_L2, ESTUARY_CAP_L2, ESTUARY_RAMP_L2, 0.10),
        };
        let s = Self::arc_of(c.s0, c.s1, t);
        let e = hooks::smoothstep(s, c.s_sea - est_ramp * w, c.s_sea);
        if e <= 0.0 {
            return (w, 0.0);
        }
        let wide = (w * est_width).min(est_cap.max(w));
        let e_curve = e * e;
        let est_n = 0.65 * hooks::gnoise(self.hydro_salt(ESTUARY_SALT_1), lx / 55.0, lz / 55.0)
            + 0.35 * hooks::gnoise(self.hydro_salt(ESTUARY_SALT_2), lx / 24.0, lz / 24.0);
        let mod_factor = (1.0 + mod_amp * e * est_n).clamp(0.72, ESTUARY_MOD_MAX);
        (hooks::lerp(e_curve, w, wide) * mod_factor, e)
    }

    /// Channel depth with smooth thalweg-to-mouth-bar grading in coastal estuaries/deltas.
    /// Deepens gently in the mid-estuary thalweg and shoals smoothly toward the mouth bar
    /// (`est -> 1.0`) so mouths grade naturally into nearshore bathymetry without digging a
    /// sunken crater, while staying strictly wet (`>= 2.2` blocks when `base >= 2.2`).
    #[inline]
    fn channel_depth(&self, flux: f64, est: f64) -> f64 {
        let base = self.depth(flux);
        if est <= 0.0 {
            return base;
        }
        let mid_deep = 4.0 * est * (1.0 - est);
        let mouth_shoal = hooks::lerp(est * est, 1.0, 0.58);
        let scale = mouth_shoal + 0.35 * (self.hp.estuary_depth - 1.0) * mid_deep;
        (base * scale).max(2.2_f64.min(base))
    }

    #[inline]
    fn depth(&self, flux: f64) -> f64 {
        let hp = &self.hp;
        (hp.depth_base + hp.depth_k * flux.sqrt())
            .max(hp.depth_base)
            .min(hp.depth_max)
    }

    /// Whether lattice node `(level, i, j)` is a headwater (no active, uncaptured upstream edge
    /// on the same level feeds into it).
    fn is_head_node(&self, level: u8, i: i32, j: i32) -> bool {
        for dj in -1..=1 {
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
                        return false;
                    }
                }
            }
        }
        true
    }

    /// Compute smoothed signed per-segment bend curvature in `[-1.0, 1.0]` for a polyline
    /// (positive = turning toward +right normal, negative = turning toward -left normal).
    fn compute_polyline_bends(pts: &[(f64, f64)]) -> Vec<f32> {
        let n = pts.len();
        if n < 2 {
            return Vec::new();
        }
        let mut seg_dir = Vec::with_capacity(n - 1);
        for k in 0..n - 1 {
            let dx = pts[k + 1].0 - pts[k].0;
            let dz = pts[k + 1].1 - pts[k].1;
            let l = dx.hypot(dz).max(1e-9);
            seg_dir.push((dx / l, dz / l));
        }
        let mut v_bend = vec![0.0_f64; n];
        for k in 1..n - 1 {
            let (ax, az) = seg_dir[k - 1];
            let (bx, bz) = seg_dir[k];
            v_bend[k] = (ax * bz - az * bx).clamp(-0.6, 0.6) / 0.6;
        }
        let mut s_bend = v_bend.clone();
        for k in 1..n - 1 {
            s_bend[k] = 0.25 * v_bend[k - 1] + 0.50 * v_bend[k] + 0.25 * v_bend[k + 1];
        }
        let mut out = Vec::with_capacity(n - 1);
        for k in 0..n - 1 {
            out.push((0.5 * (s_bend[k] + s_bend[k + 1])) as f32);
        }
        out
    }

    fn make_segs(
        &self,
        level: u8,
        (ai, aj): (i32, i32),
        wa: f64,
        flux_a: f64,
        target: (i32, i32),
        split: bool,
        head: bool,
    ) -> Vec<Chan> {
        let wb = self.water(level, target.0, target.1).min(wa);
        let flux_b = self.flux(level, target.0, target.1);
        let Some(curve) = self.edge_curve(level, ai, aj, split) else {
            return Vec::new();
        };
        let full_len = curve.total_len;
        if full_len < 1e-6 {
            return Vec::new();
        }
        // Any uncaptured edge that reaches the sea is clipped at its shoreline crossing `s_sea`
        // so channels never extend out into the ocean. Level 0 also widens into an estuary.
        let s_sea = self
            .profile(level, ai, aj, split)
            .map_or(f64::INFINITY, |p| p.s_sea);
        let end_s = if s_sea.is_finite() && s_sea < full_len {
            s_sea
        } else {
            full_len
        };
        if end_s <= 1e-6 {
            return Vec::new();
        }
        let l = level as usize;
        let head_len = if head {
            (end_s * HEAD_TAPER_FRAC[l]).min(HEAD_TAPER_MAX[l])
        } else {
            0.0
        };
        let n_sub = curve.pts.len() - 1;
        let seg_bends = Self::compute_polyline_bends(&curve.pts);
        let mut out = Vec::with_capacity(n_sub);
        for k in 0..n_sub {
            let s0 = curve.arc[k];
            if s0 >= end_s - 1e-9 {
                break;
            }
            let (ax, az) = curve.pts[k];
            let (bx, bz, s1) = if curve.arc[k + 1] >= end_s - 1e-9 {
                let (ex, ez) = curve.eval_at_arc(end_s);
                (ex, ez, end_s)
            } else {
                let (ex, ez) = curve.pts[k + 1];
                (ex, ez, curve.arc[k + 1])
            };
            let fa = hooks::lerp((s0 / full_len).clamp(0.0, 1.0), flux_a, flux_b);
            let fb = hooks::lerp((s1 / full_len).clamp(0.0, 1.0), flux_a, flux_b);
            let w = self.half_width(level, fa.max(fb));
            let w_reach = if s_sea.is_finite() {
                let cap = match level {
                    0 => self.hp.estuary_cap,
                    1 => ESTUARY_CAP_L1,
                    _ => ESTUARY_CAP_L2,
                };
                w.max(cap * ESTUARY_MOD_MAX)
            } else {
                w
            };
            let extra_reach = if s_sea.is_finite() { 0.0 } else { BANK_INCISION_MAX };
            out.push(Chan {
                ax,
                az,
                bx,
                bz,
                wa,
                wb,
                fa,
                fb,
                min_x: ax.min(bx),
                max_x: ax.max(bx),
                min_z: az.min(bz),
                max_z: az.max(bz),
                reach: self.hp.bank * w_reach + extra_reach + 0.5,
                reach_damp: self.hp.gully_damp.1 + 0.5,
                radius: 0.0,
                lake: false,
                lake_kind: LakeKind::Spill,
                tx: 1.0,
                tz: 0.0,
                r_cross: 0.0,
                split,
                ei: ai,
                ej: aj,
                s0,
                s1,
                piece: k as u8,
                wend: f64::INFINITY,
                s_sea,
                head_len,
                delta_branch: 0,
                bend: seg_bends[k],
            });
        }
        out
    }

    /// Trace one organic meandering delta distributary branch from `(x0, z0)` toward open sea
    /// (`SHORE_LEVEL`). Returns `None` if the branch hits high coastal terrain or fails to reach
    /// open sea within the delta fan spread from `spread_origin`.
    #[allow(clippy::too_many_arguments)]
    fn trace_delta_branch(
        &self,
        level: u8,
        (x0, z0): (f64, f64),
        (ox, oz): (f64, f64),
        (tx0, tz0): (f64, f64),
        (sea_dx, sea_dz): (f64, f64),
        deflect_rad: f64,
        w_branch: f64,
        branch_seed: u64,
        avoid_pts: &[(f64, f64, f64)],
        avoid_segs: &[((f64, f64), (f64, f64))],
    ) -> Option<Vec<(f64, f64)>> {
        let max_spread = (DELTA_MAX_SPREAD[level as usize] - 25.0).max(60.0);
        let ds = 14.0_f64;
        let max_steps = ((max_spread / ds).floor() as usize).clamp(10, 44);
        let phase1 = hooks::unit(hooks::mix(branch_seed ^ 0x51A7)) * std::f64::consts::TAU;
        let phase2 = hooks::unit(hooks::mix(branch_seed ^ 0x9C3E)) * std::f64::consts::TAU;
        let freq1 = 0.34 + 0.18 * hooks::unit(hooks::mix(branch_seed ^ 0x2F8B));
        let freq2 = 0.78 + 0.30 * hooks::unit(hooks::mix(branch_seed ^ 0x7D41));

        let mut pv: Option<((f64, f64), (f64, f64))> = None;
        let sample_h = |lx: f64, lz: f64, pv: &mut Option<((f64, f64), (f64, f64))>| -> f64 {
            let q = self.unwarp_walk(level, lx, lz, pv);
            self.field.hk_shape_height(q.0, q.1)
        };

        let h0 = sample_h(x0, z0, &mut pv);
        if h0 < SHORE_LEVEL + 0.20 || h0 > SEA_LEVEL + 10.0 {
            return None;
        }

        let base_ang = tz0.atan2(tx0);
        let sea_ang = sea_dz.atan2(sea_dx);
        let wrap_pi = |mut a: f64| -> f64 {
            while a > std::f64::consts::PI {
                a -= std::f64::consts::TAU;
            }
            while a < -std::f64::consts::PI {
                a += std::f64::consts::TAU;
            }
            a
        };

        let mut pts = Vec::with_capacity(max_steps + 2);
        pts.push((x0, z0));
        let mut cx = x0;
        let mut cz = z0;
        let mut heading = base_ang;
        let mut total_arc = 0.0_f64;
        let mut reached_sea = false;

        for k in 1..=max_steps {
            let kf = k as f64;
            // Smooth Y-junction ramp: tangential at k=0, curving outward, then relaxing seaward.
            let ramp_out = hooks::smoothstep(kf, 0.2, 2.8);
            let mut relax_sea = hooks::smoothstep(kf, 5.0, 15.0);
            // Spec D1: past 75% of max_steps, strengthen seaward steer so branches reliably reach SHORE_LEVEL.
            let tail_t = hooks::smoothstep(kf, 0.75 * max_steps as f64, max_steps as f64);
            relax_sea = relax_sea.max(0.55 * tail_t);
            let target_dir_ang = base_ang + relax_sea * wrap_pi(sea_ang - base_ang);
            let cur_deflect = deflect_rad * ramp_out * (1.0 - 0.38 * relax_sea);
            let meander = 0.28 * (kf * freq1 + phase1).sin() + 0.13 * (kf * freq2 + phase2).sin();
            let desired = target_dir_ang + cur_deflect + meander * ramp_out;

            // Gently steer heading toward desired angle, with 3-probe downhill terrain guidance.
            let mut dh = wrap_pi(desired - heading).clamp(-0.34, 0.34);
            let probe_d = 26.0;
            let h_c = sample_h(
                cx + probe_d * heading.cos(),
                cz + probe_d * heading.sin(),
                &mut pv,
            );
            let ang_l = heading - 0.38;
            let ang_r = heading + 0.38;
            let h_l = sample_h(
                cx + probe_d * ang_l.cos(),
                cz + probe_d * ang_l.sin(),
                &mut pv,
            );
            let h_r = sample_h(
                cx + probe_d * ang_r.cos(),
                cz + probe_d * ang_r.sin(),
                &mut pv,
            );
            // Bias toward lower ground to skirt headlands and follow coastal flats/bays.
            let grad_bias = ((h_l - h_r) / 14.0).clamp(-0.26, 0.26);
            if h_c > SEA_LEVEL + 6.0 && (h_l.min(h_r) < h_c - 1.5) {
                dh += if h_l < h_r { -0.24 } else { 0.24 };
            } else {
                dh += grad_bias;
            }

            // Soft inter-channel repulsion after leaving the fork junction so distributaries
            // separate cleanly around delta islands without hard-rejecting narrow mouths.
            if k >= 3 && !avoid_pts.is_empty() {
                let mut best_repel = 0.0_f64;
                let mut repel_steer = 0.0_f64;
                let hx = heading.cos();
                let hz = heading.sin();
                for &(ax, az, aw) in avoid_pts {
                    let sep_from_fork = (ax - x0).hypot(az - z0);
                    if sep_from_fork < (w_branch + aw) * 2.4 {
                        continue;
                    }
                    let rx = cx - ax;
                    let rz = cz - az;
                    let d = rx.hypot(rz);
                    let repel_r = (w_branch + aw) * 2.8;
                    if d < repel_r && d > 1e-3 {
                        let w_rep = 1.0 - d / repel_r;
                        if w_rep > best_repel {
                            best_repel = w_rep;
                            let cross = hx * (az - cz) - hz * (ax - cx);
                            let side = if cross >= 0.0 { -1.0 } else { 1.0 };
                            repel_steer = side * 0.42 * w_rep;
                        }
                    }
                }
                dh += repel_steer;
            }

            heading += dh.clamp(-0.42, 0.42);
            // Prevent backward-curling spirograph/pretzel loops while staying smooth at the fork.
            heading = target_dir_ang + wrap_pi(heading - target_dir_ang).clamp(-1.65, 1.65);

            let nx = cx + ds * heading.cos();
            let nz = cz + ds * heading.sin();
            if (nx - ox).hypot(nz - oz) > max_spread {
                break;
            }
            // Hard 2D segment-crossing abort against self and previously placed trunk/branches
            // once clear of the Y-junction fork zone.
            if k >= 4 {
                let p_cur = (cx, cz);
                let p_nxt = (nx, nz);
                if pts.len() >= 3 {
                    for w in pts[..pts.len() - 2].windows(2) {
                        if segs_intersect_2d(p_cur, p_nxt, w[0], w[1]) {
                            return None;
                        }
                    }
                }
                let fork_clear = (w_branch * 3.0).max(28.0);
                for &(sa, sb) in avoid_segs {
                    if (sa.0 - x0).hypot(sa.1 - z0) < fork_clear
                        || (sb.0 - x0).hypot(sb.1 - z0) < fork_clear
                    {
                        continue;
                    }
                    if segs_intersect_2d(p_cur, p_nxt, sa, sb) {
                        return None;
                    }
                }
            }
            let h_next = sample_h(nx, nz, &mut pv);
            if h_next > SEA_LEVEL + 11.0 {
                return None;
            }
            if h_next < SHORE_LEVEL {
                // Confirm sustained open sea (avoid stopping on a tiny isolated 1-block dip)
                let confirm_h = sample_h(
                    nx + 18.0 * heading.cos(),
                    nz + 18.0 * heading.sin(),
                    &mut pv,
                );
                if confirm_h < SHORE_LEVEL || h_next < SHORE_LEVEL - 0.8 {
                    // Bisect exact SHORE_LEVEL crossing.
                    let (mut ax, mut az) = (cx, cz);
                    let (mut bx, mut bz) = (nx, nz);
                    for _ in 0..6 {
                        let mx = f64::midpoint(ax, bx);
                        let mz = f64::midpoint(az, bz);
                        if sample_h(mx, mz, &mut pv) >= SHORE_LEVEL {
                            ax = mx;
                            az = mz;
                        } else {
                            bx = mx;
                            bz = mz;
                        }
                    }
                    let sx = f64::midpoint(ax, bx);
                    let sz = f64::midpoint(az, bz);
                    total_arc += (sx - cx).hypot(sz - cz);
                    pts.push((sx, sz));
                    reached_sea = true;
                    break;
                }
            }
            total_arc += ds;
            pts.push((nx, nz));
            cx = nx;
            cz = nz;
        }

        let min_arc = if level == 2 {
            (2.2 * w_branch).max(28.0)
        } else {
            (2.5 * w_branch).max(36.0)
        };
        if !reached_sea || total_arc < min_arc || pts.len() < 3 {
            return None;
        }
        Some(pts)
    }

    /// Build `Chan` segments for one traced delta distributary or marsh anabranch polyline.
    #[allow(clippy::too_many_arguments)]
    fn build_delta_branch_chans(
        &self,
        level: u8,
        (ai, aj): (i32, i32),
        split: bool,
        branch_id: u8,
        pts: &[(f64, f64)],
        w_bif: f64,
        w_end: f64,
        reaches_sea: bool,
        flux_b: f64,
    ) -> Vec<Chan> {
        let n = pts.len();
        if n < 2 {
            return Vec::new();
        }
        let mut arc = Vec::with_capacity(n);
        arc.push(0.0_f64);
        for k in 1..n {
            let d = (pts[k].0 - pts[k - 1].0).hypot(pts[k].1 - pts[k - 1].1);
            arc.push(arc[k - 1] + d);
        }
        let total_len = arc[n - 1];
        if total_len < 1e-6 {
            return Vec::new();
        }
        // Compute signed vertex bend curvature for inner-bend point-bar shoaling.
        let mut seg_dir = Vec::with_capacity(n - 1);
        for k in 0..n - 1 {
            let dx = pts[k + 1].0 - pts[k].0;
            let dz = pts[k + 1].1 - pts[k].1;
            let l = dx.hypot(dz).max(1e-9);
            seg_dir.push((dx / l, dz / l));
        }
        let mut v_bend = vec![0.0_f64; n];
        for k in 1..n - 1 {
            let (ax, az) = seg_dir[k - 1];
            let (bx, bz) = seg_dir[k];
            // Positive = turning toward +right normal, negative = turning toward -left normal.
            v_bend[k] = (ax * bz - az * bx).clamp(-0.6, 0.6) / 0.6;
        }
        // 1-2-1 smooth bend curvature along vertices to avoid underwater bed steps at joints.
        let mut s_bend = v_bend.clone();
        for k in 1..n - 1 {
            s_bend[k] = 0.25 * v_bend[k - 1] + 0.50 * v_bend[k] + 0.25 * v_bend[k + 1];
        }

        let w_base = self.half_width(level, flux_b);
        let w_max = if reaches_sea {
            ((w_base * 1.85).min(26.0_f64.max(w_base))) * DELTA_MOD_MAX
        } else {
            w_base
        };
        let reach = self.hp.bank * w_max + 0.5;
        let w_end = w_end.min(w_bif).max(SEA_LEVEL);
        let mut out = Vec::with_capacity(n - 1);
        for k in 0..n - 1 {
            let (ax, az) = pts[k];
            let (bx, bz) = pts[k + 1];
            let s0 = arc[k];
            let s1 = arc[k + 1];
            let u0 = (s0 / total_len).clamp(0.0, 1.0);
            let u1 = (s1 / total_len).clamp(0.0, 1.0);
            let (e0, e1) = if reaches_sea {
                (
                    hooks::smoothstep(u0, 0.0, 0.72),
                    hooks::smoothstep(u1, 0.0, 0.72),
                )
            } else {
                (u0, u1)
            };
            let wa_seg = hooks::lerp(e0, w_bif, w_end).max(SEA_LEVEL);
            let wb_seg = hooks::lerp(e1, w_bif, w_end).max(SEA_LEVEL);
            let bend = (0.5 * (s_bend[k] + s_bend[k + 1])) as f32;
            out.push(Chan {
                ax,
                az,
                bx,
                bz,
                wa: wa_seg,
                wb: wb_seg,
                fa: flux_b,
                fb: flux_b,
                min_x: ax.min(bx),
                max_x: ax.max(bx),
                min_z: az.min(bz),
                max_z: az.max(bz),
                reach,
                reach_damp: self.hp.gully_damp.1 + 0.5,
                radius: 0.0,
                lake: false,
                lake_kind: LakeKind::Spill,
                tx: 1.0,
                tz: 0.0,
                r_cross: 0.0,
                split,
                ei: ai,
                ej: aj,
                s0,
                s1,
                piece: (k.min(127)) as u8,
                wend: f64::INFINITY,
                s_sea: if reaches_sea { total_len } else { f64::INFINITY },
                head_len: 0.0,
                delta_branch: branch_id,
                bend,
            });
        }
        out
    }

    /// Generate braided coastal-marsh anabranch channels on flat, high-flux near-sea-level
    /// rivers (`!s_sea.is_finite()`) that either empty into an adjacent tidal lagoon/bay or
    /// rejoin the trunk downstream around a lush marsh island.
    #[allow(clippy::too_many_arguments)]
    fn make_marsh_anabranches(
        &self,
        level: u8,
        (ai, aj): (i32, i32),
        wa: f64,
        wb: f64,
        flux_a: f64,
        flux_b: f64,
        split: bool,
        prof: &Profile,
        curve: &EdgeCurve,
    ) -> Vec<Chan> {
        let full_len = curve.total_len;
        if wa > SEA_LEVEL + 6.0
            || wb > SEA_LEVEL + 3.5
            || flux_a.max(flux_b) < 3.0
            || full_len < 240.0
        {
            return Vec::new();
        }
        let edge_seed = hooks::hash2(
            self.hydro_salt(DELTA_SALT + 10 + u64::from(level) * 2 + u64::from(split)),
            i64::from(ai),
            i64::from(aj),
        );
        let mut pv: Option<((f64, f64), (f64, f64))> = None;
        let mut sample_h = |lx: f64, lz: f64| -> f64 {
            let q = self.unwarp_walk(level, lx, lz, &mut pv);
            self.field.hk_shape_height(q.0, q.1)
        };

        let mut all_chans = Vec::new();
        let mut next_id: u8 = 1;
        let specs: [(f64, f64, f64); 2] = [(-1.0, 0.14, 0.28), (1.0, 0.24, 0.42)];

        for (idx, &(side, f_lo, f_hi)) in specs.iter().enumerate() {
            let bseed =
                hooks::mix(edge_seed ^ ((idx as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15)));
            let u1 = hooks::unit(hooks::mix(bseed ^ 0x1111));
            let u2 = hooks::unit(hooks::mix(bseed ^ 0x2222));
            let u3 = hooks::unit(hooks::mix(bseed ^ 0x3333));
            let phase = hooks::unit(hooks::mix(bseed ^ 0x4444)) * std::f64::consts::TAU;

            let s_start = full_len * hooks::lerp(u1, f_lo, f_hi);
            let span = (full_len * hooks::lerp(u2, 0.36, 0.56)).clamp(160.0, 420.0);
            let s_end = (s_start + span).min(full_len * 0.90);
            if s_end - s_start < 130.0 {
                continue;
            }
            let w_start = Self::water_at(Some(prof), wa, wb, s_start).max(SEA_LEVEL);
            let w_end = Self::water_at(Some(prof), wa, wb, s_end).max(SEA_LEVEL);
            if w_start > SEA_LEVEL + 4.5 {
                continue;
            }
            let (sx0, sz0) = curve.eval_at_arc(s_start);
            let h_start = sample_h(sx0, sz0);
            if h_start < SHORE_LEVEL + 0.20 || h_start > SEA_LEVEL + 8.0 {
                continue;
            }

            let bow_amp = hooks::lerp(u3, 42.0, 76.0).min(0.28 * (s_end - s_start));
            let steps = (((s_end - s_start) / 16.0).round() as usize).clamp(10, 28);
            let mut pts = Vec::with_capacity(steps + 2);
            pts.push((sx0, sz0));
            let mut valid = true;
            let mut hit_sea = false;

            for k in 1..=steps {
                let u = k as f64 / steps as f64;
                let s = hooks::lerp(u, s_start, s_end);
                let (px, pz) = curve.eval_at_arc(s);
                let (pa, pza) = curve.eval_at_arc((s - 6.0).max(0.0));
                let (pb, pzb) = curve.eval_at_arc((s + 6.0).min(full_len));
                let (tdx, tdz) = (pb - pa, pzb - pza);
                let tl = tdx.hypot(tdz);
                if tl < 1e-6 {
                    valid = false;
                    break;
                }
                let (nx, nz) = (-tdz / tl, tdx / tl);
                let env = (std::f64::consts::PI * u).sin().max(0.0).powf(0.85);
                let wiggle = 1.0 + 0.22 * (2.5 * std::f64::consts::PI * u + phase).sin();
                let off = side * bow_amp * env * wiggle;
                let (qx, qz) = (px + off * nx, pz + off * nz);
                let hq = sample_h(qx, qz);
                if hq > SEA_LEVEL + 8.5 {
                    valid = false;
                    break;
                }
                if k > 2 && k < steps && hq < SHORE_LEVEL {
                    // Reached a tidal lagoon/bay: bisect exact shoreline crossing.
                    let (mut ax, mut az) = *pts.last().unwrap();
                    let (mut bx, mut bz) = (qx, qz);
                    for _ in 0..6 {
                        let mx = f64::midpoint(ax, bx);
                        let mz = f64::midpoint(az, bz);
                        if sample_h(mx, mz) >= SHORE_LEVEL {
                            ax = mx;
                            az = mz;
                        } else {
                            bx = mx;
                            bz = mz;
                        }
                    }
                    pts.push((f64::midpoint(ax, bx), f64::midpoint(az, bz)));
                    hit_sea = true;
                    break;
                }
                pts.push((qx, qz));
            }
            if !valid || pts.len() < 5 {
                continue;
            }
            let flux_mid = hooks::lerp(
                (0.5 * (s_start + s_end) / full_len).clamp(0.0, 1.0),
                flux_a,
                flux_b,
            );
            let flux_sub = (flux_mid * 0.45).max(0.50);
            let chans = self.build_delta_branch_chans(
                level,
                (ai, aj),
                split,
                next_id,
                &pts,
                w_start,
                if hit_sea { SEA_LEVEL } else { w_end },
                hit_sea,
                flux_sub,
            );
            if !chans.is_empty() {
                all_chans.extend(chans);
                next_id += 1;
            }
        }
        all_chans
    }

    /// Generate branching delta distributary channels (3–7 total channels including the main trunk)
    /// for medium and large uncaptured sea-ending rivers on low coastal plains.
    fn make_delta_segs(
        &self,
        level: u8,
        (ai, aj): (i32, i32),
        wa: f64,
        flux_a: f64,
        target: (i32, i32),
        split: bool,
    ) -> Vec<Chan> {
        if level > 2 {
            return Vec::new();
        }
        let Some(prof) = self.profile(level, ai, aj, split) else {
            return Vec::new();
        };
        let s_sea = prof.s_sea;
        let Some(curve) = self.edge_curve(level, ai, aj, split) else {
            return Vec::new();
        };
        let full_len = curve.total_len;
        if full_len < 1e-6 {
            return Vec::new();
        }
        let wb = self.water(level, target.0, target.1).min(wa);
        let flux_b = self.flux(level, target.0, target.1);
        if !s_sea.is_finite() {
            if level > 1 {
                return Vec::new();
            }
            return self.make_marsh_anabranches(
                level,
                (ai, aj),
                wa,
                wb,
                flux_a,
                flux_b,
                split,
                &prof,
                &curve,
            );
        }
        let s_sea_min = if level == 2 { 40.0 } else { 60.0 };
        if s_sea < s_sea_min {
            return Vec::new();
        }
        let flux_mouth = hooks::lerp((s_sea / full_len).clamp(0.0, 1.0), flux_a, flux_b);

        // Scale distributary count naturally with river flux (total channels = 1 + n_target).
        let mut n_target: usize = if level == 0 {
            if flux_mouth < 1.10 {
                0
            } else if flux_mouth < 1.75 {
                2 // 3 total channels
            } else if flux_mouth < 2.40 {
                4 // 5 total channels
            } else {
                6 // 7 total channels
            }
        } else if level == 1 {
            if flux_mouth < 1.55 {
                0
            } else if flux_mouth < 2.60 {
                2 // 3 total channels
            } else if flux_mouth < 4.00 {
                4 // 5 total channels
            } else {
                6 // 7 total channels
            }
        } else if flux_mouth < 8.0 {
            0
        } else if flux_mouth < 12.0 {
            2 // 3 total channels
        } else {
            4 // 5 total channels
        };
        if n_target == 0 {
            return Vec::new();
        }

        let w_trunk = self.half_width(level, flux_mouth);
        if level == 2 && w_trunk < 10.0 {
            return Vec::new();
        }

        // Locate the dry-land coastal shoreline (`h >= SHORE_LEVEL + 0.55`) upstream of `s_sea`
        // so delta bifurcations start on emergent coastal flats/marsh plains rather than jumping
        // hundreds of blocks inland past wide intertidal deltas or fjord outwash aprons.
        let mut pv: Option<((f64, f64), (f64, f64))> = None;
        let mut s_land = s_sea;
        let probe_step = 12.0_f64;
        while s_land > 24.0 {
            let (px, pz) = curve.eval_at_arc(s_land);
            let q = self.unwarp_walk(level, px, pz, &mut pv);
            if self.field.hk_shape_height(q.0, q.1) >= SHORE_LEVEL + 0.55 {
                break;
            }
            s_land = (s_land - probe_step).max(0.0);
        }
        let s_land_min = if level == 2 { 48.0 } else { 60.0 };
        if s_land < s_land_min {
            if level <= 1 && wa <= SEA_LEVEL + 6.0 {
                return self.make_marsh_anabranches(
                    level,
                    (ai, aj),
                    wa,
                    wb,
                    flux_a,
                    flux_b,
                    split,
                    &prof,
                    &curve,
                );
            }
            return Vec::new();
        }

        // Start primary bifurcations upstream of the estuary flare zone so the main trunk
        // widens monotonically while distributaries fan out across emergent delta islands.
        let (min_up, delta_len) = if level == 0 {
            (
                (w_trunk * 10.5).max(95.0),
                (w_trunk * 28.0).clamp(240.0, 390.0).min(s_land * 0.82),
            )
        } else if level == 1 {
            (
                (w_trunk * 6.5).max(55.0),
                (w_trunk * 22.0).clamp(150.0, 270.0).min(s_land * 0.82),
            )
        } else {
            (
                (w_trunk * 2.2).clamp(24.0, 48.0).min(s_land * 0.40),
                (w_trunk * 9.0).clamp(85.0, 175.0).min(s_land * 0.82),
            )
        };
        if delta_len <= min_up + 12.0 {
            if level <= 1 && wa <= SEA_LEVEL + 6.0 {
                return self.make_marsh_anabranches(
                    level,
                    (ai, aj),
                    wa,
                    wb,
                    flux_a,
                    flux_b,
                    split,
                    &prof,
                    &curve,
                );
            }
            return Vec::new();
        }

        // Check lower-fan coastal relief: restrict delta distributaries strictly to low coastal
        // plains (never upland hills like R16) so fans emerge organically on coastal flats.
        let (cx_chk, cz_chk) = curve.eval_at_arc((s_land - 0.35 * delta_len).max(0.0));
        let q_chk = self.unwarp_walk(level, cx_chk, cz_chk, &mut pv);
        let h_chk = self.field.hk_shape_height(q_chk.0, q_chk.1);
        if h_chk > SEA_LEVEL + 14.0 {
            return Vec::new();
        }
        if h_chk > SEA_LEVEL + 8.0 {
            n_target = (n_target / 2).max(2);
        }

        // Seaward reference direction near the dry-land shoreline.
        let (mx0, mz0) = curve.eval_at_arc((s_land - 24.0).max(0.0));
        let (mx1, mz1) = curve.eval_at_arc(s_land);
        let mdx = mx1 - mx0;
        let mdz = mz1 - mz0;
        let mlen = mdx.hypot(mdz);
        if mlen < 1e-6 {
            return Vec::new();
        }
        let sea_dir = (mdx / mlen, mdz / mlen);

        let edge_seed = hooks::hash2(
            self.hydro_salt(DELTA_SALT + u64::from(level) * 2 + u64::from(split)),
            i64::from(ai),
            i64::from(aj),
        );

        let mut all_chans = Vec::new();
        // (pts, trunk_origin, side, w_bif, flux_b)
        let mut primary_polys: Vec<(Vec<(f64, f64)>, (f64, f64), f64, f64, f64)> = Vec::new();
        let mut next_id: u8 = 1;

        // Sample the downstream trunk for soft inter-channel repulsion and hard crossing rejection.
        let mut avoid_pts: Vec<(f64, f64, f64)> = Vec::new();
        let mut avoid_segs: Vec<((f64, f64), (f64, f64))> = Vec::new();
        let mut s_tr = (s_land - delta_len).max(0.0);
        let mut prev_tr: Option<(f64, f64)> = None;
        while s_tr <= s_sea {
            let (tx, tz) = curve.eval_at_arc(s_tr);
            avoid_pts.push((tx, tz, w_trunk));
            if let Some(p) = prev_tr {
                avoid_segs.push((p, (tx, tz)));
            }
            prev_tr = Some((tx, tz));
            s_tr += 24.0;
        }

        // Asymmetric primary distributary specifications: pick a dominant delta lobe side
        // deterministically per mouth, stagger longitudinal bifurcations, and vary flux
        // shares so fans look organic rather than mirror-symmetric pitchforks.
        let dom = if (edge_seed & 1) == 0 { 1.0 } else { -1.0 };
        let n_primary = if n_target <= 2 { 2 } else { 4 };
        let specs: [(f64, f64, f64, f64, f64, f64); 4] = [
            (dom, 0.04, 0.24, 20.0, 34.0, 0.48),
            (-dom, 0.20, 0.48, 28.0, 44.0, 0.36),
            (dom, 0.46, 0.76, 38.0, 56.0, 0.30),
            (-dom, 0.68, 0.96, 44.0, 62.0, 0.24),
        ];

        for (idx, &(side, f_lo, f_hi, a_lo, a_hi, share)) in
            specs.iter().take(n_primary).enumerate()
        {
            let bseed = hooks::mix(edge_seed ^ ((idx as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15)));
            let u_pos = hooks::unit(hooks::mix(bseed ^ 0x1111));
            let u_ang = hooks::unit(hooks::mix(bseed ^ 0x2222));
            let up_dist = hooks::lerp(hooks::lerp(u_pos, f_lo, f_hi), min_up, delta_len);
            let s_bif = (s_land - up_dist).clamp(8.0, s_land - min_up);
            let w_bif = Self::water_at(Some(&prof), wa, wb, s_bif).max(SEA_LEVEL);
            let w_bif_max = if level == 2 {
                SEA_LEVEL + 5.0
            } else {
                SEA_LEVEL + 2.5
            };
            if w_bif > w_bif_max {
                continue;
            }
            let (bx, bz) = curve.eval_at_arc(s_bif);
            let q_bif = self.unwarp_walk(level, bx, bz, &mut pv);
            if self.field.hk_shape_height(q_bif.0, q_bif.1) > SEA_LEVEL + 10.0 {
                continue;
            }
            let (px0, pz0) = curve.eval_at_arc((s_bif - 6.0).max(0.0));
            let (px1, pz1) = curve.eval_at_arc((s_bif + 6.0).min(s_sea));
            let (tdx, tdz) = (px1 - px0, pz1 - pz0);
            let tlen = tdx.hypot(tdz);
            if tlen < 1e-6 {
                continue;
            }
            let tang = (tdx / tlen, tdz / tlen);
            let deflect = side * hooks::lerp(u_ang, a_lo, a_hi).to_radians();
            let flux_b = (flux_mouth * share).max(0.35);
            let w_branch = self.half_width(level, flux_b);

            if let Some(pts) = self.trace_delta_branch(
                level,
                (bx, bz),
                (bx, bz),
                tang,
                sea_dir,
                deflect,
                w_branch,
                bseed,
                &avoid_pts,
                &avoid_segs,
            ) {
                let chans = self.build_delta_branch_chans(
                    level,
                    (ai, aj),
                    split,
                    next_id,
                    &pts,
                    w_bif,
                    SEA_LEVEL,
                    true,
                    flux_b,
                );
                if !chans.is_empty() {
                    for &(px, pz) in pts.iter().step_by(2) {
                        avoid_pts.push((px, pz, w_branch));
                    }
                    for w in pts.windows(2) {
                        avoid_segs.push((w[0], w[1]));
                    }
                    all_chans.extend(chans);
                    primary_polys.push((pts, (bx, bz), side, w_bif, flux_b));
                    next_id += 1;
                }
            }
        }

        // Secondary sub-branches for large rivers (forking organically off primary distributaries).
        let n_secondary = n_target.saturating_sub(primary_polys.len()).min(2);
        if !primary_polys.is_empty() {
            for sec in 0..n_secondary {
                let (ppts, porigin, pside, pw_bif, pflux) =
                    &primary_polys[sec % primary_polys.len()];
                if ppts.len() < 5 || next_id > 6 {
                    continue;
                }
                let bseed =
                    hooks::mix(edge_seed ^ ((sec as u64 + 17).wrapping_mul(0xBF58_476D_1CE4_E5B9)));
                let u_fork = hooks::unit(hooks::mix(bseed ^ 0x3333));
                let u_ang = hooks::unit(hooks::mix(bseed ^ 0x4444));
                let fork_idx = (((ppts.len() - 2) as f64) * hooks::lerp(u_fork, 0.32, 0.56))
                    .round()
                    .clamp(1.0, (ppts.len() - 3) as f64) as usize;
                let (fx, fz) = ppts[fork_idx];
                let (dx, dz) = (
                    ppts[fork_idx + 1].0 - ppts[fork_idx - 1].0,
                    ppts[fork_idx + 1].1 - ppts[fork_idx - 1].1,
                );
                let flen = dx.hypot(dz);
                if flen < 1e-6 {
                    continue;
                }
                let tang = (dx / flen, dz / flen);
                // Exact arc-length fraction matching `build_delta_branch_chans` so `w_fork` has 0 step.
                let mut arc_fork = 0.0_f64;
                let mut arc_tot = 0.0_f64;
                for k in 1..ppts.len() {
                    let seg = (ppts[k].0 - ppts[k - 1].0).hypot(ppts[k].1 - ppts[k - 1].1);
                    arc_tot += seg;
                    if k == fork_idx {
                        arc_fork = arc_tot;
                    }
                }
                let frac = if arc_tot > 1e-6 {
                    (arc_fork / arc_tot).clamp(0.0, 1.0)
                } else {
                    fork_idx as f64 / (ppts.len() - 1) as f64
                };
                let e_fork = hooks::smoothstep(frac, 0.0, 0.72);
                let w_fork = hooks::lerp(e_fork, *pw_bif, SEA_LEVEL).max(SEA_LEVEL);
                // Prefer forking outward away from the main trunk; fall back to inward if blocked.
                let flux_sub = (pflux * 0.62).max(0.28);
                let w_sub = self.half_width(level, flux_sub);
                let ang_mag = hooks::lerp(u_ang, 22.0, 36.0).to_radians();
                let traced = self
                    .trace_delta_branch(
                        level,
                        (fx, fz),
                        *porigin,
                        tang,
                        sea_dir,
                        *pside * ang_mag,
                        w_sub,
                        bseed,
                        &avoid_pts,
                        &avoid_segs,
                    )
                    .or_else(|| {
                        self.trace_delta_branch(
                            level,
                            (fx, fz),
                            *porigin,
                            tang,
                            sea_dir,
                            -*pside * ang_mag,
                            w_sub,
                            bseed ^ 0xA5A5,
                            &avoid_pts,
                            &avoid_segs,
                        )
                    });

                if let Some(pts) = traced {
                    let chans = self.build_delta_branch_chans(
                        level,
                        (ai, aj),
                        split,
                        next_id,
                        &pts,
                        w_fork,
                        SEA_LEVEL,
                        true,
                        flux_sub,
                    );
                    if !chans.is_empty() {
                        for &(px, pz) in pts.iter().step_by(2) {
                            avoid_pts.push((px, pz, w_sub));
                        }
                        for w in pts.windows(2) {
                            avoid_segs.push((w[0], w[1]));
                        }
                        all_chans.extend(chans);
                        next_id += 1;
                    }
                }
            }
        }

        if all_chans.is_empty() && level <= 1 && wa <= SEA_LEVEL + 6.0 {
            return self.make_marsh_anabranches(
                level,
                (ai, aj),
                wa,
                wb,
                flux_a,
                flux_b,
                split,
                &prof,
                &curve,
            );
        }
        all_chans
    }

    /// The channels of a captured edge: the truncated curved sub-segments (node to the end of
    /// the last sample before the corridor) and the straight connector to the junction. All carry
    /// the edge key; the water runs from the node level `wa` to the parent's level at the junction.
    fn make_polyline_segs(
        &self,
        level: u8,
        (ai, aj): (i32, i32),
        wa: f64,
        flux: f64,
        split: bool,
        cap: &Capture,
        head: bool,
    ) -> (Vec<Chan>, Chan) {
        let (jw, jhalf) = self.junction_water_half(cap);
        let wb = jw.min(wa);
        let w = self.half_width(level, flux);
        let l = level as usize;
        let head_len = if head {
            (cap.s * HEAD_TAPER_FRAC[l]).min(HEAD_TAPER_MAX[l])
        } else {
            0.0
        };
        let make_piece =
            |ax: f64, az: f64, bx: f64, bz: f64, s0: f64, s1: f64, piece: u8, bend: f32| Chan {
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
                lake_kind: LakeKind::Spill,
                tx: 1.0,
                tz: 0.0,
                r_cross: 0.0,
                split,
                ei: ai,
                ej: aj,
                s0,
                s1,
                piece,
                wend: if piece >= CONN_PIECE {
                    jhalf
                } else {
                    f64::INFINITY
                },
                s_sea: f64::INFINITY,
                head_len,
                delta_branch: 0,
                bend,
            };
        let curve = self
            .edge_curve(level, ai, aj, split)
            .expect("captured edge curve");
        let n_sub = curve.pts.len() - 1;
        let seg_bends = Self::compute_polyline_bends(&curve.pts);
        let mut segs = Vec::with_capacity(n_sub);
        for k in 0..n_sub {
            let s0 = curve.arc[k];
            if s0 >= cap.s1 - 1e-9 {
                break;
            }
            let (ax, az) = curve.pts[k];
            let (bx, bz, s1) = if curve.arc[k + 1] >= cap.s1 - 1e-9 {
                (cap.cx, cap.cz, cap.s1)
            } else {
                let (ex, ez) = curve.pts[k + 1];
                (ex, ez, curve.arc[k + 1])
            };
            segs.push(make_piece(ax, az, bx, bz, s0, s1, k as u8, seg_bends[k]));
        }
        if segs.is_empty() {
            let (ax, az) = curve.pts[0];
            segs.push(make_piece(ax, az, cap.cx, cap.cz, 0.0, cap.s1, 0, 0.0));
        }
        let conn = make_piece(
            cap.cx,
            cap.cz,
            cap.jx,
            cap.jz,
            cap.s1,
            cap.s,
            CONN_PIECE,
            0.0,
        );
        (segs, conn)
    }

    /// Whether a segment with these end fluxes and lattice slope is an active channel at `level`.
    /// Only suppresses steep 1-hop L2 headwater stubs (`fa <= 1.0`); never amputates confluent
    /// streams/waterfalls (`fa > 1.0`) mid-cliff.
    #[inline]
    fn active_with_slope(&self, level: u8, fa: f64, fb: f64, slope: f64) -> bool {
        let mut thresh = self.hp.active_flux[level as usize];
        if level == 2 && fa <= 1.0 + 1e-6 {
            thresh += hooks::smoothstep(slope, 0.20, 0.40) * L2_STEEP_FLUX_EXTRA;
        }
        fa.max(fb) >= thresh
    }

    /// Lightweight elevation-only metadata for zero-false-negative pre-bake AABB culling.
    fn node_meta(&self, level: u8, i: i32, j: i32) -> NodeMeta {
        let key = LocalGridKey { level, i, j };
        if let Some(m) = self.cache.meta.get(&key) {
            return m;
        }
        let a = self.node(level, i, j);
        let mut meta = NodeMeta {
            ax: a.x,
            az: a.z,
            prim_min_x: f64::INFINITY,
            prim_max_x: f64::NEG_INFINITY,
            prim_min_z: f64::INFINITY,
            prim_max_z: f64::NEG_INFINITY,
            prim_curve_pad: 0.0,
            sec_min_x: f64::INFINITY,
            sec_max_x: f64::NEG_INFINITY,
            sec_min_z: f64::INFINITY,
            sec_max_z: f64::NEG_INFINITY,
            sec_curve_pad: 0.0,
            lake_reach: 0.0,
            lake_gully_reach: 0.0,
            flags: 0,
        };
        if a.elev > SEA_LEVEL {
            let lv = &self.lv[level as usize];
            let sa = self.spill_info(level, i, j);
            let dp = self.down_pair(level, i, j);
            if let Some((pi, pj)) = dp.primary {
                let p = self.node(level, pi, pj);
                let chord = (p.x - a.x).hypot(p.z - a.z);
                meta.prim_min_x = a.x.min(p.x);
                meta.prim_max_x = a.x.max(p.x);
                meta.prim_min_z = a.z.min(p.z);
                meta.prim_max_z = a.z.max(p.z);
                meta.prim_curve_pad = pad_curve(level, chord);
                meta.flags |= META_HAS_PRIM;
            }
            if let Some((si, sj)) = dp.secondary {
                let s = self.node(level, si, sj);
                let chord = (s.x - a.x).hypot(s.z - a.z);
                meta.sec_min_x = a.x.min(s.x);
                meta.sec_max_x = a.x.max(s.x);
                meta.sec_min_z = a.z.min(s.z);
                meta.sec_max_z = a.z.max(s.z);
                meta.sec_curve_pad = pad_curve(level, chord);
                meta.flags |= META_HAS_SEC;
            }
            if sa.is_lake || dp.promoted {
                meta.flags |= META_IS_SPILL_LAKE;
                meta.lake_reach = lv.spill_lake_pad;
                meta.lake_gully_reach = lv.spill_lake_gully_pad;
            } else if level == 2 {
                if (260.0..=620.0).contains(&a.elev) {
                    meta.flags |= META_CAN_TARN;
                    meta.lake_reach = lv.tarn_pad;
                    meta.lake_gully_reach = lv.tarn_gully_pad;
                } else if (63.5..=88.0).contains(&a.elev)
                    && i.rem_euclid(2) == 0
                    && j.rem_euclid(2) == 0
                {
                    meta.flags |= META_CAN_WETLAND;
                    meta.lake_reach = lv.wet_pad;
                    meta.lake_gully_reach = lv.wet_gully_pad;
                }
            }
        }
        self.cache.meta.insert(key, meta);
        meta
    }

    #[inline]
    fn node_bundle(&self, level: u8, i: i32, j: i32) -> Arc<LazyNodeBundle> {
        let key = LocalGridKey { level, i, j };
        self.cache
            .bundles
            .get_or_insert_with(key, || Arc::new(LazyNodeBundle::new()))
    }

    /// Lazily bake primary (`split == false`) or secondary (`split == true`) river segments +
    /// capture connector + (for primary L1/L2) paternoster beads. Defers `self.water()` until
    /// `active_edge` succeeds!
    fn bake_river_part(&self, level: u8, i: i32, j: i32, split: bool) -> RiverPart {
        let Some(t) = self.active_edge(level, i, j, split) else {
            return RiverPart {
                segs: Vec::new(),
                conn: None,
            };
        };
        let dp = self.down_pair(level, i, j);
        let share = if split {
            1.0 - dp.primary_share
        } else {
            dp.primary_share
        };
        let fa = self.flux(level, i, j);
        let wa = self.water(level, i, j);
        let head = self.is_head_node(level, i, j);
        let flux_a = fa * share;
        let (mut segs, conn) = match self.capture(level, i, j, split) {
            None => (
                self.make_segs(level, (i, j), wa, flux_a, t, split, head),
                None,
            ),
            Some(cap) => {
                let (s, c2) =
                    self.make_polyline_segs(level, (i, j), wa, flux_a, split, &cap, head);
                (s, Some(c2))
            }
        };
        if !split
            && level >= 1
            && !segs.is_empty()
            && let Some(beads) = self.pater_beads(level, i, j, false)
        {
            let hp = &self.hp;
            for (m, bead) in beads.iter().enumerate() {
                let r_max_axis = bead.a_semi.max(bead.b_semi);
                segs.push(Chan {
                    ax: bead.cx,
                    az: bead.cz,
                    bx: bead.cx,
                    bz: bead.cz,
                    wa: bead.water_y,
                    wb: bead.water_y,
                    fa: flux_a,
                    fb: flux_a,
                    min_x: bead.cx,
                    max_x: bead.cx,
                    min_z: bead.cz,
                    max_z: bead.cz,
                    reach: hp.lake_bank * 1.28 * r_max_axis + 0.5,
                    reach_damp: hp.gully_damp.1 + 1.28 * r_max_axis + 0.5,
                    radius: bead.a_semi,
                    lake: true,
                    lake_kind: LakeKind::Paternoster,
                    tx: bead.tx,
                    tz: bead.tz,
                    r_cross: bead.b_semi,
                    split: false,
                    ei: i,
                    ej: j,
                    s0: bead.s_lo,
                    s1: bead.s_hi,
                    piece: PATER_PIECE_BASE.saturating_add(m as u8),
                    wend: f64::INFINITY,
                    s_sea: f64::INFINITY,
                    head_len: 0.0,
                    delta_branch: 0,
                    bend: 0.0,
                });
            }
        }
        RiverPart { segs, conn }
    }

    /// Lazily bake delta distributaries for a sea-ending L0/L1/L2 edge.
    fn bake_delta_part(&self, level: u8, i: i32, j: i32, split: bool) -> Vec<Chan> {
        if level > 2 {
            return Vec::new();
        }
        let Some(t) = self.active_edge(level, i, j, split) else {
            return Vec::new();
        };
        if self.capture(level, i, j, split).is_some() {
            return Vec::new();
        }
        // Quick coastal check before `water()` walk: delta only exists if `s_sea >= 60.0`,
        // or (for flat coastal marsh rivers with `!s_sea.is_finite()`) `level <= 1 && wa <= SEA_LEVEL + 6.0`.
        let Some(prof) = self.profile(level, i, j, split) else {
            return Vec::new();
        };
        let is_marsh = !prof.s_sea.is_finite() && level <= 1 && self.water(level, i, j) <= SEA_LEVEL + 6.0;
        if !is_marsh && (!prof.s_sea.is_finite() || prof.s_sea < 60.0) {
            return Vec::new();
        }
        let dp = self.down_pair(level, i, j);
        let share = if split {
            1.0 - dp.primary_share
        } else {
            dp.primary_share
        };
        let fa = self.flux(level, i, j);
        let wa = self.water(level, i, j);
        self.make_delta_segs(level, (i, j), wa, fa * share, t, split)
    }

    /// Lazily bake the node-centered lake disk (Spill / Tarn / Wetland).
    fn bake_lake_part(&self, level: u8, i: i32, j: i32, flags: u8) -> Option<Chan> {
        let hp = &self.hp;
        if (flags & META_IS_SPILL_LAKE) != 0 {
            let a = self.node(level, i, j);
            let sa = self.spill_info(level, i, j);
            let dp = self.down_pair(level, i, j);
            let fa = self.flux(level, i, j);
            let basin_rise = sa.spill_elev - a.elev;
            let lake_active = (fa >= hp.active_flux[level as usize] || level == 0)
                && (basin_rise >= 1.5 || dp.promoted)
                && self.has_valid_source(level, i, j);
            if !lake_active {
                return None;
            }
            let wa = self.water(level, i, j);
            let radius = self.lake_radius(level, i, j);
            return Some(Chan {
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
                reach: hp.lake_bank * LAKE_R_MAX * radius + BANK_INCISION_MAX + 0.5,
                reach_damp: hp.gully_damp.1 + LAKE_R_MAX * radius + 0.5,
                radius,
                lake: true,
                lake_kind: LakeKind::Spill,
                tx: 1.0,
                tz: 0.0,
                r_cross: 0.0,
                split: false,
                ei: i,
                ej: j,
                s0: 0.0,
                s1: 0.0,
                piece: 0,
                wend: f64::INFINITY,
                s_sea: f64::INFINITY,
                head_len: 0.0,
                delta_branch: 0,
                bend: 0.0,
            });
        }
        if (flags & META_CAN_TARN) != 0
            && let Some(tarn) = self.tarn_spec(i, j)
        {
            let a = self.node(2, i, j);
            let fa = self.flux(2, i, j);
            let max_r = 1.32 * tarn.radius;
            return Some(Chan {
                ax: a.x,
                az: a.z,
                bx: a.x,
                bz: a.z,
                wa: tarn.water_y,
                wb: tarn.water_y,
                fa,
                fb: fa,
                min_x: a.x,
                max_x: a.x,
                min_z: a.z,
                max_z: a.z,
                reach: hp.lake_bank * 1.28 * max_r + 12.0,
                reach_damp: hp.gully_damp.1 + 1.28 * max_r + 12.0,
                radius: tarn.radius,
                lake: true,
                lake_kind: LakeKind::Tarn,
                tx: tarn.ux,
                tz: tarn.uz,
                r_cross: tarn.slope,
                split: false,
                ei: i,
                ej: j,
                s0: 0.0,
                s1: 0.0,
                piece: 0,
                wend: f64::INFINITY,
                s_sea: f64::INFINITY,
                head_len: 0.0,
                delta_branch: 0,
                bend: 0.0,
            });
        }
        if (flags & META_CAN_WETLAND) != 0
            && let Some(wet) = self.wetland_spec(i, j)
        {
            let a = self.node(2, i, j);
            let bound = (wet.a_semi * 1.32 + 28.0).min(MAX_L2_EXTRA_LAKE_REACH);
            return Some(Chan {
                ax: a.x,
                az: a.z,
                bx: a.x,
                bz: a.z,
                wa: wet.water_y,
                wb: wet.water_y,
                fa: 0.0,
                fb: 0.0,
                min_x: a.x,
                max_x: a.x,
                min_z: a.z,
                max_z: a.z,
                reach: bound,
                reach_damp: hp.gully_damp.1 + bound,
                radius: wet.a_semi,
                lake: true,
                lake_kind: LakeKind::Wetland,
                tx: wet.tx,
                tz: wet.tz,
                r_cross: wet.b_semi,
                split: false,
                ei: i,
                ej: j,
                s0: 0.0,
                s1: 0.0,
                piece: 0,
                wend: f64::INFINITY,
                s_sea: f64::INFINITY,
                head_len: 0.0,
                delta_branch: 0,
                bend: 0.0,
            });
        }
        None
    }

    /// Emit all channels of node `(level, ni, nj)` that intersect `[q_min_x, q_max_x] × [q_min_z, q_max_z]`
    /// in strict canonical `NodeChans::iter_all` order, using `NodeMeta` pre-bake AABB culling to
    /// skip non-overlapping sub-features without baking them!
    #[inline]
    fn emit_node_chans_in_rect(
        &self,
        level: u8,
        ni: i32,
        nj: i32,
        q_min_x: f64,
        q_max_x: f64,
        q_min_z: f64,
        q_max_z: f64,
        gully: bool,
        out: &mut Vec<Chan>,
    ) {
        let meta = self.node_meta(level, ni, nj);
        if meta.flags == 0 {
            return;
        }
        let lv = &self.lv[level as usize];
        let mut bundle: Option<Arc<LazyNodeBundle>> = None;
        let mut get_bundle = || {
            bundle
                .get_or_insert_with(|| self.node_bundle(level, ni, nj))
                .clone()
        };
        let mut push = |c: &Chan| {
            let e = if gully {
                c.reach.max(c.reach_damp)
            } else {
                c.reach
            };
            if c.max_x + e >= q_min_x
                && c.min_x - e <= q_max_x
                && c.max_z + e >= q_min_z
                && c.min_z - e <= q_max_z
            {
                out.push(*c);
            }
        };

        // 1. Primary river + connector + paternoster beads
        if (meta.flags & META_HAS_PRIM) != 0 {
            let pad = meta.prim_curve_pad
                + if gully {
                    lv.prim_river_gully_pad
                } else {
                    lv.prim_river_pad
                };
            if meta.prim_max_x + pad >= q_min_x
                && meta.prim_min_x - pad <= q_max_x
                && meta.prim_max_z + pad >= q_min_z
                && meta.prim_min_z - pad <= q_max_z
            {
                let b = get_bundle();
                let rp = b
                    .prim_river
                    .get_or_init(|| self.bake_river_part(level, ni, nj, false));
                rp.segs.iter().for_each(&mut push);
                rp.conn.iter().for_each(&mut push);
            }
            // 2. Primary delta distributaries (L0/L1/L2)
            if level <= 2 {
                let dpad = meta.prim_curve_pad
                    + if gully {
                        lv.delta_gully_pad
                    } else {
                        lv.delta_pad
                    };
                if meta.prim_max_x + dpad >= q_min_x
                    && meta.prim_min_x - dpad <= q_max_x
                    && meta.prim_max_z + dpad >= q_min_z
                    && meta.prim_min_z - dpad <= q_max_z
                {
                    let b = get_bundle();
                    let delta = b
                        .prim_delta
                        .get_or_init(|| self.bake_delta_part(level, ni, nj, false));
                    delta.iter().for_each(&mut push);
                }
            }
        }

        // 3. Split river + connector & 4. Split delta distributaries
        if (meta.flags & META_HAS_SEC) != 0 {
            let pad = meta.sec_curve_pad
                + if gully {
                    lv.split_river_gully_pad
                } else {
                    lv.split_river_pad
                };
            if meta.sec_max_x + pad >= q_min_x
                && meta.sec_min_x - pad <= q_max_x
                && meta.sec_max_z + pad >= q_min_z
                && meta.sec_min_z - pad <= q_max_z
            {
                let b = get_bundle();
                let rp = b
                    .split_river
                    .get_or_init(|| self.bake_river_part(level, ni, nj, true));
                rp.segs.iter().for_each(&mut push);
                rp.conn.iter().for_each(&mut push);
            }
            if level <= 2 {
                let dpad = meta.sec_curve_pad
                    + if gully {
                        lv.delta_gully_pad
                    } else {
                        lv.delta_pad
                    };
                if meta.sec_max_x + dpad >= q_min_x
                    && meta.sec_min_x - dpad <= q_max_x
                    && meta.sec_max_z + dpad >= q_min_z
                    && meta.sec_min_z - dpad <= q_max_z
                {
                    let b = get_bundle();
                    let delta = b
                        .split_delta
                        .get_or_init(|| self.bake_delta_part(level, ni, nj, true));
                    delta.iter().for_each(&mut push);
                }
            }
        }

        // 5. Node-centered lake disk (Spill / Tarn / Wetland)
        if (meta.flags & (META_IS_SPILL_LAKE | META_CAN_TARN | META_CAN_WETLAND)) != 0 {
            let r = if gully {
                meta.lake_gully_reach
            } else {
                meta.lake_reach
            };
            if meta.ax + r >= q_min_x
                && meta.ax - r <= q_max_x
                && meta.az + r >= q_min_z
                && meta.az - r <= q_max_z
            {
                let b = get_bundle();
                let lake = b
                    .lake
                    .get_or_init(|| self.bake_lake_part(level, ni, nj, meta.flags));
                lake.iter().for_each(&mut push);
            }
        }
    }

    /// Full materialized channels of lattice node `(level, i, j)` (for tests and diagnostics).
    fn node_chans(&self, level: u8, i: i32, j: i32) -> (Arc<NodeChans>, Option<Arc<SplitChans>>) {
        let meta = self.node_meta(level, i, j);
        if meta.flags == 0 {
            return (
                Arc::new(NodeChans {
                    segs: Vec::new(),
                    conn: None,
                    delta: Vec::new(),
                    lake: None,
                }),
                None,
            );
        }
        let b = self.node_bundle(level, i, j);
        let (segs, conn, delta) = if (meta.flags & META_HAS_PRIM) != 0 {
            let rp = b
                .prim_river
                .get_or_init(|| self.bake_river_part(level, i, j, false));
            let d = if level <= 2 {
                b.prim_delta
                    .get_or_init(|| self.bake_delta_part(level, i, j, false))
                    .clone()
            } else {
                Vec::new()
            };
            (rp.segs.clone(), rp.conn, d)
        } else {
            (Vec::new(), None, Vec::new())
        };
        let split_chan = if (meta.flags & META_HAS_SEC) != 0 {
            let rp = b
                .split_river
                .get_or_init(|| self.bake_river_part(level, i, j, true));
            if !rp.segs.is_empty() {
                let d = if level <= 2 {
                    b.split_delta
                        .get_or_init(|| self.bake_delta_part(level, i, j, true))
                        .clone()
                } else {
                    Vec::new()
                };
                Some(Arc::new(SplitChans {
                    segs: rp.segs.clone(),
                    conn: rp.conn,
                    delta: d,
                }))
            } else {
                None
            }
        } else {
            None
        };
        let lake = if (meta.flags & (META_IS_SPILL_LAKE | META_CAN_TARN | META_CAN_WETLAND)) != 0 {
            *b.lake
                .get_or_init(|| self.bake_lake_part(level, i, j, meta.flags))
        } else {
            None
        };
        (
            Arc::new(NodeChans {
                segs,
                conn,
                delta,
                lake,
            }),
            split_chan,
        )
    }

    /// Fetch or create the shared `Arc<CellGrid>` for `(level, ci, cj)`, checking TLS L1 first
    /// (zero locks on warm hits!), then `self.cache.cells` (64-shard `RwLock`).
    #[inline]
    fn get_cell_grid(&self, level: u8, ci: i32, cj: i32) -> Arc<CellGrid> {
        let l1_key = (self.id, level, ci, cj);
        let slot_ix = self.cell_slot(level, ci, cj) % CELL_SLOTS;
        let l1_hit = CELLS_L1.with(|c| {
            let c = c.borrow();
            c.get(slot_ix)
                .and_then(|e| e.as_ref())
                .filter(|(k, _)| *k == l1_key)
                .map(|(_, g)| g.clone())
        });
        if let Some(grid) = l1_hit {
            return grid;
        }
        let local_key = LocalGridKey { level, i: ci, j: cj };
        let grid = self.cache.cells.get_or_insert_with(local_key, || {
            let sp = self.lv[level as usize].spacing;
            Arc::new(CellGrid::new(
                f64::from(ci) * sp,
                f64::from(cj) * sp,
                1.0 / sp,
            ))
        });
        CELLS_L1.with(|c| {
            let mut c = c.borrow_mut();
            if c.is_empty() {
                c.resize_with(CELL_SLOTS, || None);
            }
            c[slot_ix] = Some((l1_key, grid.clone()));
        });
        grid
    }

    /// Lazily populate a single `1/8 × 1/8` sub-bin `(bx, bz)` of cell `(level, ci, cj)`.
    /// Uses `NodeMeta` pre-bake AABB culling against the tiny sub-bin box so 90–98% of lattice
    /// nodes in the gather window are skipped without baking!
    fn build_bin(
        &self,
        level: u8,
        ci: i32,
        cj: i32,
        bx: usize,
        bz: usize,
        gully: bool,
    ) -> Option<Box<BinSlot>> {
        let lv = self.lv[level as usize];
        let sp = lv.spacing;
        let sub_sp = sp / CELL_BIN_DIM as f64;
        let x0 = f64::from(ci) * sp;
        let z0 = f64::from(cj) * sp;
        // Pad by 1e-6 to absorb any IEEE-754 floor boundary rounding.
        let b_min_x = x0 + (bx as f64) * sub_sp - 1e-6;
        let b_max_x = x0 + ((bx + 1) as f64) * sub_sp + 1e-6;
        let b_min_z = z0 + (bz as f64) * sub_sp - 1e-6;
        let b_max_z = z0 + ((bz + 1) as f64) * sub_sp + 1e-6;
        let g = if gully { lv.gather } else { lv.gather_no_gully };
        let mut chans = Vec::new();
        for dj in -g..=g {
            for di in -g..=g {
                self.emit_node_chans_in_rect(
                    level,
                    ci + di,
                    cj + dj,
                    b_min_x,
                    b_max_x,
                    b_min_z,
                    b_max_z,
                    gully,
                    &mut chans,
                );
            }
        }
        BinSlot::build(chans, gully)
    }

    /// The nearest active channel (primary or split segment, connector, or lake disk) of `level`
    /// at level coordinates `(lx, lz)`: the same candidate set, reach test and ranking
    /// (smallest `d - w_half`, first wins ties) as `scan_level`'s non-gully path.
    /// Shares the unified `self.cache.cells` + TLS `CELLS_L1` cache with `scan_level`!
    fn nearest_active(&self, level: u8, lx: f64, lz: f64) -> Option<Near> {
        let sp = self.lv[level as usize].spacing;
        let (ci, cj) = ((lx / sp).floor() as i32, (lz / sp).floor() as i32);
        let grid = self.get_cell_grid(level, ci, cj);
        let (bx, bz, bin) = grid.bin_coords(lx, lz);
        let slot = grid.non_gully[bin]
            .get_or_init(|| self.build_bin(level, ci, cj, bx, bz, false))
            .as_deref()?;
        let mut best: Option<(f64, Near)> = None;
        let mut eval = |i: usize| {
            let ch = &slot.chans[i];
            let (d, t, w_half, bank) = if ch.lake {
                let (d, w_half, bank) = self.eval_lake_chan(ch, lx, lz);
                (d, 0.0, w_half, bank)
            } else {
                let (d, t) = seg_dist(lx, lz, ch);
                let flux = hooks::lerp(t, ch.fa, ch.fb);
                let w_half = self.chan_half_width(level, ch, flux, t, lx, lz);
                (d, t, w_half, self.hp.bank * w_half)
            };
            let flux = hooks::lerp(t, ch.fa, ch.fb);
            let score = d - w_half;
            if best.is_none_or(|b| score < b.0) {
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
        };
        let n = slot.chans.len();
        if n > u16::MAX as usize {
            for idx in 0..n {
                if slot.bounds.contains(idx, lx, lz) {
                    eval(idx);
                }
            }
            return best.map(|b| b.1);
        }
        let lx_lo = f64_to_f32_floor(lx);
        let lx_hi = f64_to_f32_ceil(lx);
        let lz_lo = f64_to_f32_floor(lz);
        let lz_hi = f64_to_f32_ceil(lz);
        let end = slot.f32_bounds.min_x.len();
        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("avx2") {
            let mut hits = [0u16; 64];
            let mut pos = 0;
            while pos < end {
                // SAFETY: AVX2 checked above; `0..end` is within `f32_bounds` and padded to 8.
                let (count, next) = unsafe {
                    scan_aabb_f32_avx2(
                        &slot.f32_bounds,
                        &slot.orig_idx,
                        pos,
                        end,
                        lx_lo,
                        lx_hi,
                        lz_lo,
                        lz_hi,
                        &mut hits,
                    )
                };
                for &idx in &hits[..count] {
                    let idx = idx as usize;
                    if slot.bounds.contains(idx, lx, lz) {
                        eval(idx);
                    }
                }
                pos = next;
            }
            return best.map(|b| b.1);
        }
        for pos in 0..n {
            if slot.f32_bounds.contains_conservative(pos, lx_lo, lx_hi, lz_lo, lz_hi)
                && slot.bounds.contains(pos, lx, lz)
            {
                eval(pos);
            }
        }
        best.map(|b| b.1)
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
        if b.delta_branch > 0 {
            return hooks::lerp(b.t, b.wa, b.wb).max(SEA_LEVEL);
        }
        let s = Self::arc_of(b.s0, b.s1, b.t);
        let w = Self::water_at(
            self.profile_of(b.level, b.lake, b.ei, b.ej, b.split)
                .as_deref(),
            b.wa,
            b.wb,
            s,
        );
        if !b.lake {
            self.pater_chain_water(b.level, b.ei, b.ej, b.split, w, s)
        } else {
            w
        }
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
    ) {
        let grid = self.get_cell_grid(level, ci, cj);
        let (bx, bz, bin) = grid.bin_coords(lx, lz);
        let slot_lock = if gully {
            &grid.gully[bin]
        } else {
            &grid.non_gully[bin]
        };
        let Some(slot) = slot_lock
            .get_or_init(|| self.build_bin(level, ci, cj, bx, bz, gully))
            .as_deref()
        else {
            return;
        };
        let hp = &self.hp;
        let inv_bank = if hp.bank > 0.0 {
            1.0 / hp.bank
        } else {
            f64::INFINITY
        };
        let mut eval_chan = |idx: usize| {
            let c = &slot.chans[idx];
            let (d, t, w_half, bank, est, flux) = if c.lake {
                match c.lake_kind {
                    LakeKind::Spill => {
                        let d = (lx - c.ax).hypot(lz - c.az);
                        let w_max = LAKE_R_MAX * c.radius + 1e-6;
                        let min_score = d - w_max;
                        if gully && !slot.bounds.contains(idx, lx, lz) {
                            if min_score >= acc.nearest.min(hp.gully_damp.1) {
                                return;
                            }
                        } else if (!gully || min_score >= acc.nearest.min(hp.gully_damp.1))
                            && let Some(b) = acc.best
                            && min_score >= b.score
                            && (d >= c.reach || min_score >= hp.blend_reach)
                        {
                            return;
                        }
                        let w_half = self.lake_w_half(c, lx, lz);
                        (d, 0.0, w_half, hp.lake_bank * w_half, 0.0, c.fa)
                    }
                    LakeKind::Tarn => {
                        let Some((d_eff, w_half, bank)) = self.tarn_geom_culled(
                            c,
                            lx,
                            lz,
                            gully,
                            slot.bounds.contains(idx, lx, lz),
                            acc,
                        ) else {
                            return;
                        };
                        (d_eff, 0.0, w_half, bank, 0.0, c.fa)
                    }
                    LakeKind::Paternoster => {
                        let Some((d_eff, w_half, bank)) = self.pater_geom_culled(
                            c,
                            lx,
                            lz,
                            gully,
                            slot.bounds.contains(idx, lx, lz),
                            acc,
                        ) else {
                            return;
                        };
                        (d_eff, 0.0, w_half, bank, 0.0, c.fa)
                    }
                    LakeKind::Wetland => {
                        let (d_eff, w_half, bank) = self.wetland_geom(c, lx, lz);
                        (d_eff, 0.0, w_half, bank, 0.0, c.fa)
                    }
                }
            } else {
                let (d, t) = seg_dist(lx, lz, c);
                if gully {
                    if d < acc.nearest {
                        acc.nearest = d;
                    }
                    if !slot.bounds.contains(idx, lx, lz) {
                        return;
                    }
                }
                if let Some(b) = acc.best {
                    let w_base_max = (c.reach - 0.5) * inv_bank;
                    let w_max = if c.s_sea.is_finite() && c.delta_branch == 0 {
                        w_base_max * ESTUARY_MOD_MAX
                    } else {
                        w_base_max
                    } + 1e-6;
                    let min_score = d - w_max;
                    if min_score >= b.score && (d >= c.reach || min_score >= hp.blend_reach) {
                        return;
                    }
                }
                let flux = hooks::lerp(t, c.fa, c.fb);
                let (w_half, est) = self.chan_width_est(level, c, flux, t, lx, lz);
                (d, t, w_half, hp.bank * w_half, est, flux)
            };
            if gully && c.lake {
                let edge = (d - w_half).max(0.0);
                if edge < acc.nearest {
                    acc.nearest = edge;
                }
                if !slot.bounds.contains(idx, lx, lz) {
                    return;
                }
            }
            let score = d - w_half;
            let better = acc.best.is_none_or(|b| score < b.score);
            if better || (d < c.reach && (score < hp.blend_reach || (c.lake && d < bank))) {
                let lat = if better
                    && !c.lake
                    && d < bank
                    && w_half > 1e-6
                    && (c.delta_branch > 0 || c.bend.abs() > 0.05 || est > 0.20)
                {
                    let (sdx, sdz) = (c.bx - c.ax, c.bz - c.az);
                    let slen = sdx.hypot(sdz);
                    if slen > 1e-6 {
                        (((lx - c.ax) * sdz - (lz - c.az) * sdx) / (slen * w_half))
                            .clamp(-1.0, 1.0)
                    } else {
                        0.0
                    }
                } else {
                    0.0
                };
                let cand = Best {
                    score,
                    d,
                    w_half,
                    bank,
                    t,
                    wa: c.wa,
                    wb: c.wb,
                    ei: c.ei,
                    ej: c.ej,
                    s0: c.s0,
                    s1: c.s1,
                    flux,
                    lake: c.lake,
                    lake_kind: c.lake_kind,
                    piece: c.piece,
                    aux: if c.lake_kind == LakeKind::Tarn {
                        c.r_cross
                    } else {
                        0.0
                    },
                    split: c.split,
                    level,
                    lim: c.reach,
                    est,
                    delta_branch: c.delta_branch,
                    bend: c.bend,
                    lat,
                };
                if d < c.reach && (score < hp.blend_reach || (c.lake && d < bank)) {
                    acc.push_alt(cand);
                }
                if better {
                    acc.best = Some(cand);
                }
            }
        };
        let exact_contains = |idx: usize| -> bool {
            if gully {
                let c = &slot.chans[idx];
                let e = c.reach.max(c.reach_damp);
                !(lx < c.min_x - e
                    || lx > c.max_x + e
                    || lz < c.min_z - e
                    || lz > c.max_z + e)
            } else {
                slot.bounds.contains(idx, lx, lz)
            }
        };
        let n = slot.chans.len();
        if n > u16::MAX as usize {
            for idx in 0..n {
                if exact_contains(idx) {
                    eval_chan(idx);
                }
            }
            return;
        }
        let lx_lo = f64_to_f32_floor(lx);
        let lx_hi = f64_to_f32_ceil(lx);
        let lz_lo = f64_to_f32_floor(lz);
        let lz_hi = f64_to_f32_ceil(lz);
        let end = slot.f32_bounds.min_x.len();
        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("avx2") {
            let mut hits = [0u16; 64];
            let mut pos = 0;
            while pos < end {
                // SAFETY: AVX2 checked above; `0..end` is within `f32_bounds` and padded to 8.
                let (count, next) = unsafe {
                    scan_aabb_f32_avx2(
                        &slot.f32_bounds,
                        &slot.orig_idx,
                        pos,
                        end,
                        lx_lo,
                        lx_hi,
                        lz_lo,
                        lz_hi,
                        &mut hits,
                    )
                };
                for &idx in &hits[..count] {
                    let idx = idx as usize;
                    if exact_contains(idx) {
                        eval_chan(idx);
                    }
                }
                pos = next;
            }
            return;
        }
        for pos in 0..n {
            if slot
                .f32_bounds
                .contains_conservative(pos, lx_lo, lx_hi, lz_lo, lz_hi)
                && exact_contains(pos)
            {
                eval_chan(pos);
            }
        }
    }

    // ----- columns ---------------------------------------------------------------------------

    /// Converts a Hydro v2.1 column evaluation into a [`HydroColumn`] preserving bit-exact
    /// Formula 18 dry-upland identity outside water-affected footprints.
    #[inline]
    fn v21_to_hydro_column(
        mut base: Column,
        terrain_y: f32,
        water_y: f32,
        reach: crate::hydro_v21::tier0_voronoi::ReachKind,
        braid_activity: f32,
        is_waterfall_lip: bool,
    ) -> HydroColumn {
        use crate::hydro_v21::safety::is_wet_column;
        use crate::hydro_v21::tier0_voronoi::ReachKind;

        let f18_h = base.height;
        let modified = terrain_y.to_bits() != f18_h.to_bits();
        let is_wet = is_wet_column(terrain_y, water_y, reach == ReachKind::Lake)
            && (reach != ReachKind::None || modified);

        if !is_wet && !modified && braid_activity <= 0.0 {
            return HydroColumn {
                base,
                river_water_y: NO_WATER,
                river_is_lake: false,
                river_is_split: false,
                river_flux: 0.0,
                river_half_width: 0.0,
                river_distance: f32::INFINITY,
                river_level: NO_LEVEL,
                river_bend_lat: 0.0,
                braid_activity: 0.0,
                is_waterfall_lip: false,
            };
        }

        base.height = terrain_y;
        let river_water_y = if is_wet { water_y } else { NO_WATER };
        let river_is_lake =
            reach == ReachKind::Lake || (reach == ReachKind::Waterfall && !is_waterfall_lip);
        let river_is_split =
            matches!(reach, ReachKind::Braided | ReachKind::CoastalMouth) || braid_activity > 0.25;
        let river_level = match reach {
            ReachKind::CoastalMouth | ReachKind::Meander | ReachKind::Braided => 0,
            ReachKind::Lake | ReachKind::Waterfall => 1,
            _ if braid_activity > 0.25 => 0,
            _ => 2,
        };
        let river_half_width = match reach {
            ReachKind::CoastalMouth | ReachKind::Braided => 24.0,
            ReachKind::Lake => 18.0,
            ReachKind::Meander => 10.0,
            _ if braid_activity > 0.25 => 24.0,
            _ => 6.0,
        };
        let river_distance = if is_wet { 0.0 } else { river_half_width * 0.85 };
        let river_flux = if is_wet { 120.0 } else { 40.0 };

        HydroColumn {
            base,
            river_water_y,
            river_is_lake,
            river_is_split,
            river_flux,
            river_half_width,
            river_distance,
            river_level,
            river_bend_lat: 0.0,
            braid_activity,
            is_waterfall_lip: is_wet && is_waterfall_lip,
        }
    }

    /// Evaluates a 16×16 aligned Hydro v2.1 chunk, populates `H_COLS` for all 256 columns,
    /// and writes the results into `out`.
    fn eval_v21_aligned_chunk(
        &self,
        cx: i32,
        cz: i32,
        field_cols: Option<&[Column; 256]>,
        out: &mut [HydroColumn; 256],
    ) {
        let x0 = cx * 16;
        let z0 = cz * 16;
        // Fast TLS hit check: if all 256 columns of this chunk are already cached in `H_COLS`,
        // reuse them directly without re-running `KeenisField` or `eval_chunk_16x16`.
        let all_cached = H_COLS.with(|m| {
            let m = m.borrow();
            if m.len() < COLS_SLOTS {
                return false;
            }
            for dz in 0..16usize {
                let zi = z0 + dz as i32;
                let row = dz * 16;
                for dx in 0..16usize {
                    let xi = x0 + dx as i32;
                    let slot = &m[col_slot_index(xi, zi)];
                    if slot.id != self.id || slot.xi != xi || slot.zi != zi {
                        return false;
                    }
                    out[row + dx] = slot.col;
                }
            }
            true
        });
        if all_cached {
            return;
        }

        let mut batch_field = [Column::default(); 256];
        let fcols = if let Some(fc) = field_cols {
            fc
        } else {
            self.field.sample_chunk_16x16(x0, z0, &mut batch_field);
            &batch_field
        };

        let v21 = self.hydro_v21();
        if !v21.has_any_feature_in_chunk(cx, cz) {
            for idx in 0..256usize {
                out[idx] = HydroColumn {
                    base: fcols[idx],
                    river_water_y: NO_WATER,
                    river_is_lake: false,
                    river_is_split: false,
                    river_flux: 0.0,
                    river_half_width: 0.0,
                    river_distance: f32::INFINITY,
                    river_level: NO_LEVEL,
                    river_bend_lat: 0.0,
                    braid_activity: 0.0,
                    is_waterfall_lip: false,
                };
            }
        } else {
            let ch = v21.eval_chunk_16x16_cached(cx, cz, Some(fcols));
            for idx in 0..256usize {
                out[idx] = Self::v21_to_hydro_column(
                    fcols[idx],
                    ch.terrain_y[idx],
                    ch.water_y[idx],
                    ch.reach[idx],
                    ch.braid_activity[idx],
                    ch.is_waterfall_lip[idx],
                );
            }
        }

        H_COLS.with(|m| {
            let mut m = m.borrow_mut();
            if m.is_empty() {
                m.resize(
                    COLS_SLOTS,
                    ColSlot {
                        id: 0,
                        xi: 0,
                        zi: 0,
                        col: HydroColumn::default(),
                    },
                );
            }
            for dz in 0..16usize {
                let zi = z0 + dz as i32;
                let row = dz * 16;
                for dx in 0..16usize {
                    let xi = x0 + dx as i32;
                    let ix = col_slot_index(xi, zi);
                    m[ix] = ColSlot {
                        id: self.id,
                        xi,
                        zi,
                        col: out[row + dx],
                    };
                }
            }
        });
    }

    /// The Formula 18 column at `(x, z)` with Keenis Hydro v2.1 (Voronoi watershed, Tier-1A
    /// Real-Earth deltas, Tier-1B Murray-Paola braids + Kinoshita meanders, lakes/waterfalls/karst
    /// specialists, and Tier-2 safety projection) applied.
    /// Dry uplands outside water-affected footprints are returned bit-for-bit identical to F18.
    #[must_use]
    pub fn sample_column(&self, x: f64, z: f64) -> HydroColumn {
        let integer = x.fract() == 0.0 && z.fract() == 0.0;
        if !integer {
            let c = self.hydro_v21().sample_column(x, z);
            return Self::v21_to_hydro_column(
                c.base,
                c.terrain_y,
                c.water_y,
                c.reach,
                c.braid_activity,
                c.is_waterfall_lip,
            );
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
        let cx = xi.div_euclid(16);
        let cz = zi.div_euclid(16);
        let base = self.field.sample_column(x, z);
        let c = if !self.hydro_v21().has_any_feature_in_chunk(cx, cz) {
            HydroColumn {
                base,
                river_water_y: NO_WATER,
                river_is_lake: false,
                river_is_split: false,
                river_flux: 0.0,
                river_half_width: 0.0,
                river_distance: f32::INFINITY,
                river_level: NO_LEVEL,
                river_bend_lat: 0.0,
                braid_activity: 0.0,
                is_waterfall_lip: false,
            }
        } else {
            let ch = self.hydro_v21().eval_chunk_16x16_cached(cx, cz, None);
            let lx = xi.rem_euclid(16) as usize;
            let lz = zi.rem_euclid(16) as usize;
            let idx = lz * 16 + lx;
            Self::v21_to_hydro_column(
                base,
                ch.terrain_y[idx],
                ch.water_y[idx],
                ch.reach[idx],
                ch.braid_activity[idx],
                ch.is_waterfall_lip[idx],
            )
        };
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

    /// Single-column O(1) surface-only hydro evaluator for coarse `KeenisErosion` meso/fine grids
    /// (`stride >= 4`). Evaluates just `(x, z)` via Tile-BVH without triggering a 256-column
    /// aligned chunk solve and without polluting `H_COLS`.
    #[inline]
    pub fn sample_column_coarse_surface_only(&self, x: f64, z: f64) -> HydroColumn {
        let v21c = self.hydro_v21().sample_column_surface_only(x, z);
        Self::v21_to_hydro_column(
            v21c.base,
            v21c.terrain_y,
            v21c.water_y,
            v21c.reach,
            v21c.braid_activity,
            v21c.is_waterfall_lip,
        )
    }

    /// Fast predicate for `self.sample_column(x, z).has_water()` / near-water bank check,
    /// using the Hydro v2.1 Tile-BVH dry-upland early-out.
    #[inline]
    pub(crate) fn near_water_fast(&self, x: f64, z: f64) -> bool {
        if x.fract() == 0.0 && z.fract() == 0.0 {
            let (xi, zi) = (x as i32, z as i32);
            let ix = col_slot_index(xi, zi);
            let hit = H_COLS.with(|m| {
                let m = m.borrow();
                m.get(ix)
                    .filter(|s| s.id == self.id && s.xi == xi && s.zi == zi)
                    .map(|s| {
                        let hc = &s.col;
                        hc.has_water()
                            || (hc.river_half_width > 0.0
                                && hc.river_distance.is_finite()
                                && hc.river_distance <= hc.river_half_width + 4.5)
                    })
            });
            if let Some(nw) = hit {
                return nw;
            }
            let cx = xi.div_euclid(16);
            let cz = zi.div_euclid(16);
            if !self.hydro_v21().has_any_feature_in_chunk(cx, cz) {
                return false;
            }
        }
        let hc = self.sample_column(x, z);
        hc.has_water()
            || (hc.river_half_width > 0.0
                && hc.river_distance.is_finite()
                && hc.river_distance <= hc.river_half_width + 4.5)
    }

    /// The column plus how the channel step treated it. Same code path as `sample_column`.
    #[cfg(any(test, feature = "test-support"))]
    #[must_use]
    pub fn debug_column(&self, x: f64, z: f64) -> (HydroColumn, ColumnDebug) {
        self.compute_column_inner::<true>(x, z)
    }

    fn blended_water(
        &self,
        b: &Best,
        b_prof: Option<&Profile>,
        acc: &Acc,
        h_ground: f64,
    ) -> (f64, bool) {
        let hp = &self.hp;
        let w_own = if b.delta_branch > 0 {
            hooks::lerp(b.t, b.wa, b.wb).max(SEA_LEVEL)
        } else {
            let s = Self::arc_of(b.s0, b.s1, b.t);
            let w0 = Self::water_at(b_prof, b.wa, b.wb, s);
            if !b.lake {
                self.pater_chain_water(b.level, b.ei, b.ej, b.split, w0, s)
            } else {
                w0
            }
        };
        let mut w = w_own;
        let mut lift = f64::NEG_INFINITY;
        for a in acc.alts.iter().flatten() {
            let same = a.level == b.level
                && a.ei == b.ei
                && a.ej == b.ej
                && a.split == b.split
                && a.lake == b.lake
                && a.delta_branch == b.delta_branch
                && (!a.lake || a.piece == b.piece);
            if same || a.level > b.level {
                continue;
            }
            let slope = if a.lake {
                0.5 * hp.blend_slope
            } else {
                hp.blend_slope
            };
            let wa = self.best_water(a);
            let term = wa + slope * a.score.max(0.0);
            // C1 Lipschitz-bounded pull envelope: identically `w_own` at the reach boundary
            // (`rem == 0`) with max slope <= 1.6875 * slope < 1 + blend_slope -> zero rock dams
            // (`dry = false` always) and zero water-level step discontinuities!
            let rem = (a.lim - a.d).min(hp.blend_reach - a.score).max(0.0);
            let max_pull = slope * rem * hooks::smoothstep(rem, 0.0, hp.blend_band);
            let term_eff = term.max(w_own - max_pull);
            w = w.min(term_eff);

            if !a.lake && a.level < b.level && b.level == 2 && !b.lake && a.d < a.bank {
                // Only lift a creek inside true confluence proximity (`a.d < a.bank`), faded
                // C1-smoothly to `w_own` at `a.d == a.bank` and capped against local ground.
                let up_raw = wa - slope * a.score.max(0.0);
                let conf_w = 1.0 - hooks::smoothstep(a.d, 0.65 * a.bank, a.bank);
                let up = hooks::lerp(conf_w, w_own, up_raw);
                lift = lift.max(up);
            }
        }
        if lift > w {
            // Never raise a creek above local ground + 0.45m (easily contained by `bank_h`).
            let lift_cap = lift.min(h_ground + 0.45);
            if lift_cap > w {
                w = lift_cap;
            }
        }
        (w, false)
    }

    #[inline]
    fn compute_column_inner<const WANT_DBG: bool>(&self, x: f64, z: f64) -> (HydroColumn, ColumnDebug) {
        let hp = &self.hp;
        let (base, tr) = self.field.hk_column_traced_cached(x, z);
        let m = f64::from(base.mountain);
        let h0 = f64::from(base.height);
        // Superset of the real gully test (which runs on the damped height, up to a couple of
        // blocks lower): decides whether the search must reach out to the damping distance.
        let gully_cand = m > hp.gully_mountain_min && h0 > SEA_LEVEL + hp.gully_min_above_sea - 2.0;

        let mut acc = Acc {
            best: None,
            nearest: f64::INFINITY,
            alts: [None; ALTS],
            bend_up: None,
        };
        for level in 0..3u8 {
            let (lx, lz) = tr.lw[level as usize];
            let sp = self.lv[level as usize].spacing;
            let (ci, cj) = ((lx / sp).floor() as i32, (lz / sp).floor() as i32);
            self.scan_level(level, lx, lz, ci, cj, gully_cand, &mut acc);
        }

        self.compute_column_post::<WANT_DBG>(base, &tr, gully_cand, &acc)
    }

    #[inline]
    fn compute_column_post<const WANT_DBG: bool>(
        &self,
        base: Column,
        tr: &hooks::Trace,
        gully_cand: bool,
        acc: &Acc,
    ) -> (HydroColumn, ColumnDebug) {
        let mut dbg = ColumnDebug::default();
        let hp = &self.hp;
        let (wx, wz) = (tr.wx, tr.wz);
        let m = f64::from(base.mountain);
        let h0 = f64::from(base.height);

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
            river_bend_lat: 0.0,
            braid_activity: 0.0,
            is_waterfall_lip: false,
        };
        if let Some(b) = acc.best {
            out.river_is_lake = b.lake;
            out.river_is_split = b.split || b.delta_branch > 0;
            out.river_flux = b.flux as f32;
            out.river_half_width = b.w_half as f32;
            out.river_distance = b.d as f32;
            out.river_level = b.level;
            if !b.lake {
                out.river_bend_lat = (f64::from(b.bend) * b.lat).clamp(-1.0, 1.0) as f32;
            }
        }
        if !in_bank && !gully_cand {
            dbg.h_pre = h0;
            return (out, dbg);
        }

        let mut h = h0;
        // Land/sea split uses `SHORE_LEVEL` (62.0), matching `s_sea` mouth clipping so river
        // mouths carve cleanly across the 62..63 beach shelf into the sea with no dry sand plug.
        let land = h0 >= SHORE_LEVEL;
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
        // Channel cross-section. On land (`h0 >= SHORE_LEVEL`), full channel/bank carving and
        // `river_water_y`. Just seaward of a clipped river mouth (`h0 < SHORE_LEVEL`), smoothly
        // carve the submerged mouth bar (`h = h.min(bed)`) without setting `river_water_y` or
        // raising the sea floor, eliminating vertical sill walls at the shoreline.
        dbg.h_pre = h;
        if land
            && h >= SHORE_LEVEL - 1.0
            && let Some(b) = acc.best.filter(|b| b.d < b.lim)
        {
            let prof_owned = if b.delta_branch > 0 || b.lake {
                None
            } else {
                self.profile_of(b.level, b.lake, b.ei, b.ej, b.split)
            };
            let prof = prof_owned.as_deref();
            let (w, blend_dry) = self.blended_water(&b, prof, acc, h);
            dbg.water = w;
            let depth = self.channel_depth(b.flux, b.est);
            // Section 14 (v7): flag true isolated plunging waterfall lips in `dbg.knick`,
            // but NEVER fold `knick` into `dbg.perched` — bed carving, bank shaping, and
            // continuous water placement must never be skipped at a waterfall or rapid.
            if WANT_DBG {
                let knick_fall = !b.lake
                    && b.delta_branch == 0
                    && prof.is_some_and(|p| {
                        p.in_knick_gap(
                            b.wa,
                            b.wb,
                            Self::arc_of(b.s0, b.s1, b.t),
                            hp.knick_gap,
                            hp.water_slope,
                        )
                    });
                dbg.knick = knick_fall;
                dbg.edge = (b.level, b.ei, b.ej, b.split);
                dbg.arc = Self::arc_of(b.s0, b.s1, b.t);
            }
            // Outside the wet channel (`d >= w_half`), use C1-smooth generous slope headroom
            // (3.5 b/b + 2.0b toe buffer) for steep alpine gorges.
            // Inside the nominal channel (`d < w_half`) on elevated inland rivers, combine
            // alpine elevation tightening (`perch_tol_eff`) with edge taper (`perch_floor`) so
            // steep mountain rivers never overhang into mid-air above downhill flanks.
            let perch_allow = if b.d >= b.w_half {
                let dd = b.d - b.w_half;
                depth + hp.perch_tol + dd * 3.5 + 2.0 * hooks::smoothstep(dd, 0.0, 2.5)
            } else {
                let base_tol = depth + hp.perch_tol;
                if !b.lake && b.delta_branch == 0 && b.est <= 0.0 && w > SEA_LEVEL + 4.0 {
                    let t = (b.d / b.w_half).clamp(0.0, 1.0);
                    let u = 1.0 - t;
                    let keep = u * u * u;
                    let perch_floor = base_tol * keep + 2.5 * (1.0 - keep);
                    let perch_tol_eff = if w > SEA_LEVEL + 8.0 {
                        let alpine_t = hooks::smoothstep(w, SEA_LEVEL + 8.0, SEA_LEVEL + 80.0);
                        let s_cur = Self::arc_of(b.s0, b.s1, b.t);
                        let dw2 = (Self::water_at(prof, b.wa, b.wb, (s_cur - 2.0).max(0.0)) - w)
                            .max(0.0);
                        let steep_margin = if dw2 < 5.0 {
                            ((dw2 - 1.65) * 1.5).clamp(0.0, 2.50)
                        } else {
                            0.0
                        };
                        hooks::lerp(alpine_t, base_tol, -0.60 - steep_margin)
                    } else {
                        base_tol
                    };
                    perch_tol_eff.min(perch_floor)
                } else {
                    base_tol
                }
            };
            dbg.perched = b.d < b.bank && (h < w - perch_allow || blend_dry);
            let s_arc = Self::arc_of(b.s0, b.s1, b.t);
            let local_slope = if b.lake {
                0.0
            } else if let Some(p) = prof {
                (Self::water_at(Some(p), b.wa, b.wb, (s_arc - 4.0).max(0.0))
                    - Self::water_at(Some(p), b.wa, b.wb, s_arc + 4.0))
                .abs()
                    * 0.125
            } else {
                (b.wa - b.wb).abs() / (b.s1 - b.s0).max(1.0)
            };
            let alluvial_w = if b.lake {
                0.0
            } else {
                hooks::smoothstep(b.w_half, 4.0, 11.0)
                    * (1.0 - hooks::smoothstep(local_slope, 0.015, 0.070))
            };
            // Spec D3: bias > 0 on inner bend (point bar), bias < 0 on outer bend (cutbank).
            let bend_bias = if b.lake {
                0.0
            } else {
                (f64::from(b.bend) * b.lat).clamp(-0.65, 0.65)
                    * alluvial_w
                    * (1.0 - hooks::smoothstep(b.est, 0.35, 0.75))
            };
            if b.d < b.w_half {
                dbg.in_channel = true;
                if !dbg.perched {
                    let t = b.d / b.w_half;
                    let mut bed = if b.lake {
                        match b.lake_kind {
                            LakeKind::Tarn => {
                                // Glacial overdeepening inside the cirque bowl (3.5..8.5b deep).
                                let d_tarn = (3.5
                                    + 4.5 * hooks::smoothstep(b.aux, 0.12, 0.50))
                                .min(8.5);
                                let shore_t = (1.0 - t * t).max(0.0).powf(0.62);
                                let min_edge = 0.85_f64.min(d_tarn);
                                w - (min_edge + (d_tarn - min_edge) * shore_t)
                            }
                            LakeKind::Paternoster => {
                                // Stepped alpine valley lake: deeper glacial trough (3.0..7.5b).
                                let d_pat = (depth + 1.4).clamp(3.0, 7.5);
                                let shore_t = (1.0 - t * t).max(0.0).powf(0.58);
                                let min_edge = 0.85_f64.min(d_pat);
                                w - (min_edge + (d_pat - min_edge) * shore_t)
                            }
                            LakeKind::Wetland => {
                                // Shallow bog/slough basin (0.55..2.20 blocks deep).
                                let wet_t = (1.0 - t).clamp(0.0, 1.0);
                                let d_wet = 0.55 + 1.65 * wet_t.powf(0.75);
                                w - d_wet
                            }
                            LakeKind::Spill => {
                                let shore_t = (1.0 - t * t).max(0.0).powf(0.55);
                                let min_edge = 0.85_f64.min(depth);
                                w - (min_edge + (depth - min_edge) * shore_t)
                            }
                        }
                    } else if b.delta_branch > 0 {
                        // Asymmetric distributary bed: shallower point bar on inner bend,
                        // deeper thalweg on outer cutbank; smoothly faded toward mouth so
                        // `land` and `!land` join seamlessly at `h0 == SHORE_LEVEL`.
                        let bar_fade = 1.0 - hooks::smoothstep(b.est, 0.30, 0.65);
                        let bar_bias = (f64::from(b.bend) * b.lat).clamp(-0.45, 0.45) * bar_fade;
                        let prof = 1.0 - t * t;
                        let local_d = (depth * prof * (1.0 - 0.55 * bar_bias)).max(0.35 * prof);
                        w - local_d
                    } else {
                        let plunge = prof.map_or(0.0, |p| {
                            p.plunge_pool_depth(b.wa, b.wb, s_arc, hp.water_slope)
                        });
                        let depth_asym = depth * (1.0 - 0.52 * bend_bias).clamp(0.35, 1.38);
                        w - (depth_asym + plunge) * (1.0 - t * t)
                    };
                    // Spec D2: O(1) analytic mid-channel braided shoal islands in wide estuaries.
                    // `braid_env == 0` for `t >= 0.88`, keeping outer navigation threads 100% open.
                    if !b.lake && b.w_half >= 13.0 && b.est > 0.20 {
                        let braid_env = hooks::smoothstep(b.w_half, 13.0, 24.0)
                            * hooks::smoothstep(b.est, 0.20, 0.55)
                            * (1.0 - hooks::smoothstep(b.est, 0.78, 0.94))
                            * hooks::smoothstep(h0, SHORE_LEVEL + 0.15, SHORE_LEVEL + 1.0)
                            * (1.0 - hooks::smoothstep(t, 0.55, 0.88));
                        if braid_env > 1e-4 {
                            let bw_x = 18.0
                                * hooks::gnoise(
                                    self.hydro_salt(BRAID_SALT_WX),
                                    wx / 65.0,
                                    wz / 65.0,
                                );
                            let bw_z = 18.0
                                * hooks::gnoise(
                                    self.hydro_salt(BRAID_SALT_WZ),
                                    wx / 65.0,
                                    wz / 65.0,
                                );
                            let s_aniso = (s_arc + bw_x) / (b.w_half * 3.2).max(42.0);
                            let l_aniso = (b.lat * b.w_half + bw_z) / (b.w_half * 0.52).max(7.5);
                            let n_isl = 0.65
                                * hooks::gnoise(
                                    self.hydro_salt(BRAID_SALT_MASK),
                                    s_aniso,
                                    l_aniso,
                                )
                                + 0.35
                                    * hooks::gnoise(
                                        self.hydro_salt(BRAID_SALT_MASK) ^ 0x55AA,
                                        s_aniso * 2.1,
                                        l_aniso * 2.1,
                                    );
                            let isl_sig = hooks::smoothstep(n_isl, 0.22, 0.58) * braid_env;
                            if isl_sig > 0.0 {
                                let bar_top = w + 0.15 + 0.78 * isl_sig;
                                bed = hooks::lerp(isl_sig, bed, bar_top);
                            }
                        }
                    }
                    h = h.min(bed);
                    let mut h32 = h as f32;
                    let w32 = w as f32;
                    if bed < w && h < w && h32 >= w32 && w32 > 0.0 {
                        h32 = f32::from_bits(w32.to_bits() - 1);
                        h = f64::from(h32);
                    }
                    if h32 < w32 {
                        out.river_water_y = w32;
                    }
                } else if !blend_dry
                    && !b.lake
                    && b.delta_branch == 0
                    && b.est <= 0.0
                    && w > SEA_LEVEL + 4.0
                {
                    // Downhill perched rim inside the nominal channel footprint: hold a narrow,
                    // smooth natural containment lip (<= w + 0.45, zero levee) right beside the
                    // retreating water's edge, tapering rapidly back to untouched mountainside `h`.
                    let rim_target = w + 0.45;
                    if h < rim_target {
                        let def = rim_target - h;
                        let u = hooks::smoothstep(def, 4.6, 7.6);
                        h = hooks::lerp(u, rim_target, h);
                    }
                }
            } else if !dbg.perched {
                if b.lake && matches!(b.lake_kind, LakeKind::Tarn | LakeKind::Wetland) {
                    if b.d < b.bank {
                        dbg.in_bank = true;
                        // Carve-only cirque amphitheater headwall (Tarn) or gentle peat hummock
                        // feathering (Wetland): strictly `.min(h)`, so zero artificial levees.
                        let tb = ((b.d - b.w_half) / (b.bank - b.w_half)).clamp(0.0, 1.0);
                        let tb_ease = tb * tb * (3.0 - 2.0 * tb);
                        let target = if b.lake_kind == LakeKind::Tarn {
                            w + 0.45 + (b.d - b.w_half) * (0.45 + 1.15 * b.aux)
                        } else {
                            w + 0.35 + 1.4 * tb_ease
                        };
                        let mut h_out = if h > target {
                            hooks::lerp(tb_ease, target, h)
                        } else {
                            h
                        };
                        // Symmetric carve-only blend with any overlapping river bank in `acc.alts`
                        // so Voronoi switches between a wetland and an adjacent creek stay C0-smooth.
                        if b.lake_kind == LakeKind::Wetland {
                            for alt in acc.alts.iter().flatten() {
                                if !alt.lake && alt.d >= alt.w_half && alt.d < alt.bank {
                                    let w_alt = self.best_water(alt);
                                    let tb_a = ((alt.d - alt.w_half) / (alt.bank - alt.w_half))
                                        .clamp(0.0, 1.0);
                                    let tb_e = tb_a * tb_a * (3.0 - 2.0 * tb_a);
                                    let rise0 = hooks::lerp(alt.est, hp.bank_rise.0, 0.20);
                                    let rise1 = hooks::lerp(alt.est, hp.bank_rise.1, 2.2);
                                    if h > w_alt + rise0 {
                                        let targ = (w_alt + rise0 + rise1 * tb_e).min(h);
                                        let h_alt = hooks::lerp(tb_e, targ, h);
                                        h_out = h_out.min(h_alt);
                                    }
                                }
                            }
                        }
                        h = h_out;
                    }
                } else {
                    // If this dry bank column sits immediately downstream of a knickpoint or along
                    // a steep continuous reach, its 4-neighbor inside the channel may still be at
                    // a higher upstream water level. Hold the inner bank carve floor up to that
                    // upstream level so we never carve away the containment wall beside a diagonal
                    // waterfall/rapid lip, without raising outer gorge walls.
                    let mut w_bank = if !b.lake && b.delta_branch == 0 {
                            let s_cur = Self::arc_of(b.s0, b.s1, b.t);
                            let mut wb_up = prof.map_or(w, |p| {
                                let mut u_w = p
                                    .knick_upstream_water(
                                        b.wa,
                                        b.wb,
                                        s_cur,
                                        hp.knick_gap,
                                        hp.water_slope,
                                    )
                                    .map_or(w, |w_up| w.max(w_up));
                                let w_slope =
                                    p.slope_upstream_water(b.wa, b.wb, s_cur, hp.water_slope);
                                if w_slope > u_w {
                                    let tb = ((b.d - b.w_half) / (b.bank - b.w_half))
                                        .clamp(0.0, 1.0);
                                    let fade = 1.0 - hooks::smoothstep(tb, 0.0, 0.45);
                                    u_w = u_w.max(hooks::lerp(fade, u_w, w_slope.min(w + 2.5)));
                                }
                                u_w
                            });
                            let w_up = Self::water_at(
                                prof,
                                b.wa,
                                b.wb,
                                (s_cur - 4.5).max(0.0),
                            )
                            .min(w + 6.0);
                            wb_up = wb_up.max(w_up);
                            if let Some(bu) = acc.bend_up
                                && bu.level == b.level
                                && bu.ei == b.ei
                                && bu.ej == b.ej
                                && bu.split == b.split
                                && !bu.lake
                                && bu.delta_branch == 0
                                && bu.d < bu.bank
                            {
                                let s_bu = Self::arc_of(bu.s0, bu.s1, bu.t);
                                if s_bu < s_cur {
                                    let w_bu = Self::water_at(
                                        prof,
                                        bu.wa,
                                        bu.wb,
                                        (s_bu - 3.5).max(0.0),
                                    );
                                    if w_bu > wb_up {
                                        let tb_bu = ((bu.d - bu.w_half)
                                            / (bu.bank - bu.w_half))
                                            .clamp(0.0, 1.0);
                                        let fade = 1.0 - hooks::smoothstep(tb_bu, 0.15, 0.70);
                                        wb_up = wb_up.max(hooks::lerp(fade, wb_up, w_bu));
                                    }
                                }
                            }
                            wb_up
                        } else {
                            w
                        };
                        // At river confluences, an adjacent tributary in `acc.alts` may carry a
                        // slightly higher water surface right beside this dry bank column. Hold the
                        // inner bank carve floor up to that neighbor's water level (tapered smoothly
                        // to `alt.bank` and capped to `w + 3.5`).
                        if !b.lake && b.delta_branch == 0 {
                            for alt in acc.alts.iter().flatten() {
                                let same = alt.level == b.level
                                    && alt.ei == b.ei
                                    && alt.ej == b.ej
                                    && alt.split == b.split
                                    && alt.lake == b.lake
                                    && alt.delta_branch == b.delta_branch;
                                if !same && !alt.lake && alt.d >= alt.w_half && alt.d < alt.bank {
                                    let w_alt = self.best_water(alt);
                                    if w_alt > w_bank {
                                        let tb_alt = ((alt.d - alt.w_half)
                                            / (alt.bank - alt.w_half))
                                            .clamp(0.0, 1.0);
                                        let fade = 1.0 - hooks::smoothstep(tb_alt, 0.0, 0.45);
                                        w_bank = w_bank
                                            .max(hooks::lerp(fade, w_bank, w_alt.min(w + 3.5)));
                                    }
                                }
                            }
                        }
                        let need_delta_noise = (!b.lake && b.est > 0.12)
                            || acc
                                .alts
                                .iter()
                                .flatten()
                                .any(|a| !a.lake && a.est > 0.12 && a.d >= a.w_half && a.d < a.bank);
                        let delta_noise = if need_delta_noise {
                            0.65 * hooks::gnoise(
                                self.hydro_salt(DELTA_SALT_1),
                                wx / 48.0,
                                wz / 48.0,
                            ) + 0.35 * hooks::gnoise(
                                self.hydro_salt(DELTA_SALT_2),
                                wx / 19.0,
                                wz / 19.0,
                            )
                        } else {
                            0.0
                        };
                        // Smoothly gate intertidal uplift to 0 at `h0 == SHORE_LEVEL (62.0)` so
                        // `land` and `!land` join with zero elevation step across the shoreline.
                        let shore_land_t = hooks::smoothstep(h0, SHORE_LEVEL, SHORE_LEVEL + 0.55);
                        let bank_h = |d: f64,
                                      w_half: f64,
                                      bank: f64,
                                      is_lake: bool,
                                      est: f64,
                                      delta_branch: u8,
                                      bias: f64,
                                      w_chan: f64,
                                      w_bank_chan: f64,
                                      base_h: f64|
                         -> f64 {
                            let tb = ((d - w_half) / (bank - w_half)).clamp(0.0, 1.0);
                            let tb_ease = if is_lake {
                                tb * tb * (3.0 - 2.0 * tb)
                            } else if bias != 0.0 {
                                // C1-smooth S-curve at both waterline and outer rim while preserving
                                // Spec D3 cutbank/point-bar asymmetry on shallow alluvial meanders.
                                let p = (1.0 + 0.28 * bias.max(0.0) - 0.30 * (-bias).max(0.0))
                                    .clamp(0.65, 1.35);
                                let tw = tb.powf(p);
                                tw * tw * (3.0 - 2.0 * tw)
                            } else {
                                tb * tb * (3.0 - 2.0 * tb)
                            };
                            let rise0 = if is_lake {
                                hp.bank_rise.0
                            } else {
                                hooks::lerp(est, hp.bank_rise.0, 0.20)
                            };
                            let base_rise1 = if delta_branch > 0 {
                                3.5
                            } else {
                                hp.bank_rise.1
                            };
                            let rise1_raw = if is_lake {
                                hp.bank_rise.1
                            } else {
                                hooks::lerp(est, base_rise1, 2.2)
                            };
                            let rise1 = if !is_lake && bias != 0.0 {
                                rise1_raw * (1.0 - 0.45 * bias.max(0.0) + 0.25 * (-bias).max(0.0))
                            } else {
                                rise1_raw
                            };
                            // In coastal delta/estuary zones, use a wider cubic toe (`tb^3`) to
                            // smoothly grade surrounding coastal bluffs down into a low-gradient
                            // alluvial delta plain while joining `base_h` with zero seam at `tb = 1`.
                            let tb_blend = if is_lake || est <= 0.0 {
                                tb_ease
                            } else {
                                hooks::lerp(est, tb_ease, tb * tb * tb * (4.0 - 3.0 * tb))
                            };
                            let w_hold = w_chan;
                            let rim_target = w_hold + 0.45;
                            let mut res = if base_h > w_bank_chan + rise0 {
                                let target = w_bank_chan + rise0 + rise1 * tb_ease;
                                hooks::lerp(tb_blend, target.min(base_h), base_h)
                            } else if w_hold > SEA_LEVEL + 0.25 && base_h < rim_target {
                                // Only lift ground right beside an elevated inland water surface to
                                // hold the water's edge (<= w_hold + 0.45, zero levee), tapering
                                // rapidly back to natural slope both laterally and vertically.
                                let lift_span = if w_bank_chan > w_chan + 1e-4 { 0.35 } else { 0.55 };
                                let tb_lift = hooks::smoothstep(tb, 0.0, lift_span);
                                let def_lift = if !is_lake && delta_branch == 0 && est <= 0.0 {
                                    hooks::smoothstep(rim_target - base_h, 4.6, 7.6)
                                } else {
                                    0.0
                                };
                                let u = 1.0 - (1.0 - tb_lift) * (1.0 - def_lift);
                                hooks::lerp(u, rim_target, base_h)
                            } else {
                                base_h
                            };
                            // Spec D5: Salt-marsh estuaries with domain-warped dendritic tidal creeks
                            // and gentle swale undulation on graded alluvial delta plains.
                            if !is_lake && est > 0.12 {
                                let env = hooks::smoothstep(tb, 0.0, 0.22)
                                    * (1.0 - hooks::smoothstep(tb, 0.68, 1.0));
                                let sea_t = 1.0
                                    - hooks::smoothstep(w_chan, SEA_LEVEL + 0.05, SEA_LEVEL + 0.45);
                                let marsh_env = env
                                    * hooks::smoothstep(est, 0.12, 0.45)
                                    * sea_t
                                    * shore_land_t;
                                if marsh_env > 1e-4 {
                                    let mx = wx
                                        + 14.0
                                            * hooks::gnoise(
                                                self.hydro_salt(MARSH_SALT_WX),
                                                wx / 52.0,
                                                wz / 52.0,
                                            );
                                    let mz = wz
                                        + 14.0
                                            * hooks::gnoise(
                                                self.hydro_salt(MARSH_SALT_WZ),
                                                wx / 52.0,
                                                wz / 52.0,
                                            );
                                    let r1 = 1.0
                                        - hooks::gnoise(
                                            self.hydro_salt(MARSH_SALT_CREEK),
                                            mx / 34.0,
                                            mz / 34.0,
                                        )
                                        .abs();
                                    let r2 = 1.0
                                        - hooks::gnoise(
                                            self.hydro_salt(MARSH_SALT_CREEK) ^ 0x3C3C,
                                            mx / 17.0,
                                            mz / 17.0,
                                        )
                                        .abs();
                                    let creek = hooks::smoothstep(0.68 * r1 + 0.32 * r2, 0.74, 0.93);
                                    let target_marsh =
                                        hooks::lerp(creek, w_chan + 0.52, SHORE_LEVEL - 0.45);
                                    res = hooks::lerp(
                                        marsh_env,
                                        res,
                                        res.min(target_marsh + 0.30).max(SHORE_LEVEL - 0.55),
                                    );
                                }
                                let dw = hooks::smoothstep(est, 0.12, 0.65) * env;
                                if dw > 0.0 {
                                    let flat_t =
                                        1.0 - hooks::smoothstep(res, w_chan + 0.4, w_chan + 2.2);
                                    let plain_w = dw * (1.0 - flat_t * sea_t);
                                    if plain_w > 0.0 {
                                        let swale = 0.35 * plain_w * (0.5 - 0.5 * delta_noise);
                                        let min_floor = if w_chan > SEA_LEVEL + 0.25 {
                                            w_chan + 0.15
                                        } else {
                                            w_chan + 0.05
                                        };
                                        res = (res - swale).max(min_floor.min(res));
                                    }
                                }
                            }
                            res
                        };
                        // Expand bank taper proportionally to incision depth on deep plateau gorges
                        // (R07, R28) so rivers and spill lakes carve sloped V/U-shaped valley walls
                        // instead of vertical black-walled canal trenches, while leaving shallow
                        // rivers intact. Apply the same helper to `acc.alts` so Voronoi switches
                        // between a deep gorge and an adjacent shallower channel never form a cliff.
                        let bank_eff_of = |c: &Best, base_h: f64, w_b: f64| -> f64 {
                            if (!c.lake && c.delta_branch == 0 && c.est <= 0.0)
                                || (c.lake && c.lake_kind == LakeKind::Spill)
                            {
                                let inc = (base_h - w_b).max(0.0);
                                c.bank.max((c.w_half + 0.75 * inc.min(48.0)).min(c.lim))
                            } else {
                                c.bank
                            }
                        };
                        let bank_eff = bank_eff_of(&b, h, w_bank);
                        let in_main_bank = b.d < bank_eff;
                        let mut h_out = if in_main_bank {
                            dbg.in_bank = true;
                            bank_h(
                                b.d,
                                b.w_half,
                                bank_eff,
                                b.lake,
                                b.est,
                                b.delta_branch,
                                bend_bias,
                                w,
                                w_bank,
                                h,
                            )
                        } else {
                            h
                        };
                        // Spec D4: O(1) floodplain oxbow lakes & concentric scroll-bar paleochannels
                        // on dry lowland L0/L1 banks (vanishes C1-smoothly at tb <= 0.16 and tb >= 0.90).
                        if in_main_bank
                            && !b.lake
                            && b.level <= 1
                            && w < SEA_LEVEL + 45.0
                            && m < 0.08
                            && b.est < 0.35
                            && alluvial_w > 1e-4
                        {
                            let tb_b = ((b.d - b.w_half) / (b.bank - b.w_half)).clamp(0.0, 1.0);
                            if tb_b > 0.16 && tb_b < 0.90 {
                                let ox_env = hooks::smoothstep(tb_b, 0.16, 0.32)
                                    * (1.0 - hooks::smoothstep(tb_b, 0.74, 0.90))
                                    * alluvial_w;
                                if ox_env > 1e-4 {
                                    let sc_scale = (b.w_half * 5.5).max(38.0);
                                    let warp_ox = 0.35
                                        * hooks::gnoise(
                                            self.hydro_salt(OXBOW_SALT_WARP),
                                            wx / 95.0,
                                            wz / 95.0,
                                        );
                                    let u_s = s_arc / sc_scale + warp_ox;
                                    let u_l = (b.d - b.w_half) / (b.w_half * 1.15).max(9.0);
                                    let scroll = (u_l * std::f64::consts::TAU
                                        + 1.8
                                            * hooks::gnoise(
                                                self.hydro_salt(OXBOW_SALT_SCROLL),
                                                u_s,
                                                u_l * 0.4,
                                            ))
                                    .sin();
                                    let dh_scroll = 0.42
                                        * ox_env
                                        * hooks::smoothstep(bend_bias, -0.05, 0.25)
                                        * scroll;
                                    let cr_n = 1.0
                                        - hooks::gnoise(
                                            self.hydro_salt(OXBOW_SALT_CRESCENT),
                                            u_s * 0.65,
                                            u_l * 0.45,
                                        )
                                        .abs();
                                    let ox_cut = hooks::smoothstep(cr_n, 0.80, 0.96) * ox_env;
                                    let ox_floor = (w - 1.2).max(SHORE_LEVEL + 0.1).min(h_out);
                                    h_out = (h_out + dh_scroll - 1.85 * ox_cut).max(ox_floor);
                                }
                            }
                        }
                        // Subtle natural silt levees along low-lying dry delta distributary banks,
                        // smoothly gated so there is zero hard step at SEA_LEVEL and seaward mouths
                        // grade cleanly into intertidal mudflats (strictly <= w + 0.48 so g6.levee stays 0).
                        if in_main_bank && b.delta_branch > 0 {
                            let levee_gate = hooks::smoothstep(h0, SEA_LEVEL + 0.02, SEA_LEVEL + 0.35)
                                * (1.0 - hooks::smoothstep(w, SEA_LEVEL + 3.0, SEA_LEVEL + 4.5))
                                * (1.0 - hooks::smoothstep(b.est, 0.25, 0.55));
                            if levee_gate > 0.0 {
                                let tb = ((b.d - b.w_half) / (b.bank - b.w_half)).clamp(0.0, 1.0);
                                let levee_shape = tb * (1.0 - tb).powi(3) * 9.48;
                                let levee_n = 0.80
                                    + 0.20
                                        * hooks::gnoise(
                                            self.hydro_salt(DELTA_SALT + 7),
                                            wx / 32.0,
                                            wz / 32.0,
                                        );
                                let levee_h = w + 0.40 * levee_shape * levee_n * levee_gate;
                                if h_out < levee_h {
                                    h_out = levee_h;
                                }
                            }
                        }
                        // Smoothly blend lake/river banks, overlapping coastal delta/distributary
                        // banks, and deeply incised gorge walls so inlets, neighboring outlets,
                        // and Voronoi switches between deep/shallow channels never carve a cliff,
                        // while never pulling a bank below `w + 0.15` (preventing floating water).
                        for alt in acc.alts.iter().flatten() {
                            let same = alt.level == b.level
                                && alt.ei == b.ei
                                && alt.ej == b.ej
                                && alt.split == b.split
                                && alt.lake == b.lake
                                && alt.delta_branch == b.delta_branch
                                && (!alt.lake || alt.piece == b.piece);
                            if !same && alt.d >= alt.w_half {
                                let w_alt = self.best_water(alt);
                                let alt_bank_eff = bank_eff_of(alt, h, w_alt);
                                let alt_deep = alt_bank_eff > alt.bank + 0.5;
                                let alt_tarn_wet = alt.lake
                                    && matches!(alt.lake_kind, LakeKind::Tarn | LakeKind::Wetland);
                                if alt.d < alt_bank_eff
                                    && (in_main_bank || alt_deep || alt_tarn_wet)
                                    && (alt.lake != b.lake
                                        || (b.est > 0.0 && alt.est > 0.0)
                                        || b.delta_branch > 0
                                        || alt.delta_branch > 0
                                        || alt_deep)
                                {
                                    let h_alt = if alt_tarn_wet {
                                        let tb = ((alt.d - alt.w_half)
                                            / (alt.bank - alt.w_half))
                                            .clamp(0.0, 1.0);
                                        let tb_ease = tb * tb * (3.0 - 2.0 * tb);
                                        let target = if alt.lake_kind == LakeKind::Tarn {
                                            w_alt
                                                + 0.45
                                                + (alt.d - alt.w_half) * (0.45 + 1.15 * alt.aux)
                                        } else {
                                            w_alt + 0.35 + 1.4 * tb_ease
                                        };
                                        if h > target {
                                            hooks::lerp(tb_ease, target, h)
                                        } else {
                                            h
                                        }
                                    } else {
                                        bank_h(
                                            alt.d,
                                            alt.w_half,
                                            alt_bank_eff,
                                            alt.lake,
                                            alt.est,
                                            alt.delta_branch,
                                            0.0,
                                            w_alt,
                                            w_alt,
                                            h,
                                        )
                                    };
                                    if in_main_bank {
                                        if alt_tarn_wet {
                                            h_out = h_out.min(h_alt);
                                        } else {
                                            let floor_bank = w + 0.15;
                                            h_out = smin(h_out, h_alt, 2.5)
                                                .max(floor_bank.min(h_out.max(h_alt)));
                                        }
                                    } else {
                                        dbg.in_bank = true;
                                        h_out = h_out.min(h_alt);
                                    }
                                }
                            }
                        }
                        h = h_out;
                    }
                }
        } else if !land
            && let Some(b) = acc.best.filter(|b| !b.lake && b.d < b.bank)
        {
            let prof_owned = if b.delta_branch > 0 {
                None
            } else {
                self.profile_of(b.level, b.lake, b.ei, b.ej, b.split)
            };
            let (w, blend_dry) = self.blended_water(&b, prof_owned.as_deref(), acc, h);
            let depth = self.channel_depth(b.flux, b.est);
            if b.d < b.w_half {
                if !blend_dry && h >= w - depth - hp.perch_tol {
                    let t = b.d / b.w_half;
                    let bed = if b.delta_branch > 0 {
                        let bar_fade = 1.0 - hooks::smoothstep(b.est, 0.30, 0.65);
                        let bar_bias = (f64::from(b.bend) * b.lat).clamp(-0.45, 0.45) * bar_fade;
                        let prof = 1.0 - t * t;
                        let local_d = (depth * prof * (1.0 - 0.55 * bar_bias)).max(0.35 * prof);
                        w - local_d
                    } else {
                        w - depth * (1.0 - t * t)
                    };
                    h = h.min(bed);
                }
            } else if b.est > 0.0 && !blend_dry {
                // Gently sloping sub-sea delta apron / prodelta depositional fan:
                // grades smoothly from the mouth-bar margin out into nearshore bathymetry
                // while remaining strictly submerged (< SHORE_LEVEL) and seam-free at `d = bank`.
                dbg.water = w;
                let tb = ((b.d - b.w_half) / (b.bank - b.w_half)).clamp(0.0, 1.0);
                let shore_sea_t = hooks::smoothstep(SHORE_LEVEL - h0, 0.0, 0.55);
                let apron_w = b.est
                    * shore_sea_t
                    * hooks::smoothstep(tb, 0.0, 0.18)
                    * (1.0 - hooks::smoothstep(tb, 0.25, 1.0));
                if apron_w > 0.0 {
                    let bar_n = 0.65 * hooks::gnoise(
                        self.hydro_salt(DELTA_SALT_1),
                        wx / 48.0,
                        wz / 48.0,
                    ) + 0.35 * hooks::gnoise(
                        self.hydro_salt(DELTA_SALT_2),
                        wx / 19.0,
                        wz / 19.0,
                    );
                    let apron_h = (61.2 - 3.8 * tb * tb + 0.55 * bar_n).min(SHORE_LEVEL - 0.1);
                    h = hooks::lerp(apron_w, h, h.max(apron_h));
                }
            }
        }
        out.base.height = h as f32;
        (out, dbg)
    }

    /// Batch-evaluate a 16×16 chunk (`x in x0..x0+16, z in z0..z0+16`, row-major `lz * 16 + lx`).
    /// Bit-identical (0-ULP) to calling `sample_column((x0 + lx) as f64, (z0 + lz) as f64)` 256 times.
    pub fn sample_chunk_16x16(&self, x0: i32, z0: i32, out: &mut [HydroColumn; 256]) {
        self.sample_chunk_16x16_with_field(x0, z0, None, out);
    }

    /// Zero-duplicate-field chunk evaluator: reuses caller-provided `KeenisField` columns on
    /// chunk-aligned Hydro v2.1 evaluations.
    pub fn sample_chunk_16x16_with_field(
        &self,
        x0: i32,
        z0: i32,
        field_cols: Option<&[Column; 256]>,
        out: &mut [HydroColumn; 256],
    ) {
        if (x0 & 15) == 0 && (z0 & 15) == 0 {
            let cx = x0.div_euclid(16);
            let cz = z0.div_euclid(16);
            self.eval_v21_aligned_chunk(cx, cz, field_cols, out);
            return;
        }
        for dz in 0..16usize {
            let wz = f64::from(z0 + dz as i32);
            let row = dz * 16;
            for dx in 0..16usize {
                out[row + dx] = self.sample_column(f64::from(x0 + dx as i32), wz);
            }
        }
    }
    /// Strided grid batch evaluator for `KeenisErosion` (`39×39` @ stride 16, `71×71` @ stride 4).
    /// Bit-identical (0-ULP) to calling `sample_column((x0 + ix*stride) as f64, (z0 + iz*stride) as f64)`.
    pub fn sample_grid_strided(
        &self,
        x0: i32,
        z0: i32,
        stride: i32,
        side: usize,
        out: &mut [HydroColumn],
    ) {
        self.sample_rect_strided(x0, z0, stride, side, side, out);
    }

    /// Strided rectangular batch evaluator (`nx_total × nz_total` @ `stride`).
    /// Bit-identical (0-ULP) to calling `sample_column((x0 + ix*stride) as f64, (z0 + iz*stride) as f64)`.
    pub fn sample_rect_strided(
        &self,
        x0: i32,
        z0: i32,
        stride: i32,
        nx_total: usize,
        nz_total: usize,
        out: &mut [HydroColumn],
    ) {
        self.sample_rect_strided_inner::<false>(x0, z0, stride, nx_total, nz_total, out);
    }

    /// Surface-only strided rectangular batch evaluator for `KeenisErosion` quart/meso grids.
    /// Skips `water_distance`, `continents`, `wind`/`swamp`/`mesa`, and `ridges` on dry tiles
    /// (0-ULP bit-exact on `height`, `mountain`, `valley_position`, `coast`, and all hydro fields).
    pub(crate) fn sample_rect_strided_surface_only(
        &self,
        x0: i32,
        z0: i32,
        stride: i32,
        nx_total: usize,
        nz_total: usize,
        out: &mut [HydroColumn],
    ) {
        self.sample_rect_strided_inner::<true>(x0, z0, stride, nx_total, nz_total, out);
    }

    fn sample_rect_strided_inner<const SURFACE_ONLY: bool>(
        &self,
        x0: i32,
        z0: i32,
        stride: i32,
        nx_total: usize,
        nz_total: usize,
        out: &mut [HydroColumn],
    ) {
        debug_assert!(out.len() >= nx_total * nz_total);
        if nx_total == 0 || nz_total == 0 {
            return;
        }
        for iz in 0..nz_total {
            let wz = f64::from(z0 + iz as i32 * stride);
            let row = iz * nx_total;
            for ix in 0..nx_total {
                let wx = f64::from(x0 + ix as i32 * stride);
                out[row + ix] = self.sample_column(wx, wz);
            }
        }
    }
    /// Fast strided rectangular `near_water` evaluator for `KeenisErosion` outer EDT rings.
    /// Returns `true` iff any cell in the rectangle is `near_water`.
    pub(crate) fn near_water_rect_strided(
        &self,
        x0: i32,
        z0: i32,
        stride: i32,
        nx_total: usize,
        nz_total: usize,
        out: &mut [bool],
    ) -> bool {
        debug_assert!(out.len() >= nx_total * nz_total);
        if nx_total == 0 || nz_total == 0 {
            return false;
        }
        let mut any_water = false;
        for iz in 0..nz_total {
            let wz = f64::from(z0 + iz as i32 * stride);
            let row = iz * nx_total;
            for ix in 0..nx_total {
                let wx = f64::from(x0 + ix as i32 * stride);
                let nw = if stride >= 16 {
                    let hc = self.sample_column_coarse_surface_only(wx, wz);
                    hc.has_water()
                        || (hc.river_half_width > 0.0
                            && hc.river_distance.is_finite()
                            && hc.river_distance <= hc.river_half_width + 4.5)
                } else {
                    self.near_water_fast(wx, wz)
                };
                out[row + ix] = nw;
                any_water |= nw;
            }
        }
        any_water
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
    /// The column lies in the dry band below a knickpoint (a waterfall gap).
    pub knick: bool,
    /// Chosen channel: level, source node, split, and the profile arc position of the column.
    pub edge: (u8, i32, i32, bool),
    pub arc: f64,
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

    /// Section 14 audit: the incision ceiling samples and the cumulative knickpoint drop at
    /// each sample of an edge profile.
    #[must_use]
    pub fn audit_profile_knicks(
        &self,
        level: u8,
        i: i32,
        j: i32,
        split: bool,
    ) -> Option<(Vec<f64>, Vec<f64>)> {
        let p = self.profile(level, i, j, split)?;
        Some((
            p.u.iter().map(|&v| f64::from(v)).collect(),
            p.kc.iter().map(|&v| f64::from(v)).collect(),
        ))
    }

    /// Section 14 audit: the cumulative knickpoint drop at fraction `t` of an edge's drawn
    /// polyline, and whether that point lies in a knickpoint's dry band for node levels `wa`,
    /// `wb`.
    #[must_use]
    pub fn audit_knick_at(
        &self,
        level: u8,
        i: i32,
        j: i32,
        split: bool,
        wa: f64,
        wb: f64,
        t: f64,
    ) -> (f64, bool) {
        let Some(p) = self.profile(level, i, j, split) else {
            return (0.0, false);
        };
        let s = if t >= 1.0 { p.len } else { t * p.len };
        let hp = &self.hp;
        (
            p.f_kc(s).1,
            p.in_knick_gap(wa, wb, s, hp.knick_gap, hp.water_slope),
        )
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
        match self.profile(level, i, j, split) {
            Some(p) => {
                let s = if t >= 1.0 { p.len } else { t * p.len };
                p.water(wa, wb, s)
            }
            None => wa.min(wb),
        }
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
                for (t, share) in [
                    (dp.primary, dp.primary_share),
                    (dp.secondary, 1.0 - dp.primary_share),
                ] {
                    if let Some(t) = t {
                        for c in self.make_segs(
                            level,
                            (ni, nj),
                            wu,
                            self.flux(level, ni, nj) * share,
                            t,
                            false,
                            false,
                        ) {
                            if c.wa < c.wb {
                                a.seg_violations += 1;
                            }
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

    /// Lake nodes (spill lakes, terminal lakes, promoted sinks, glacial tarns, paternoster
    /// stepped lakes, and lowland wetlands) of the window.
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
                    let terminal = match l.lake_kind {
                        LakeKind::Spill => sp.terminal || dp.promoted,
                        LakeKind::Tarn => self.active_edge(2, ni, nj, false).is_none(),
                        LakeKind::Wetland => true,
                        LakeKind::Paternoster => false,
                    };
                    v.push(LakeInfo {
                        i: ni,
                        j: nj,
                        x: l.ax,
                        z: l.az,
                        level_y: l.wa,
                        radius: l.radius,
                        terminal,
                    });
                }
                for c in nc.segs.iter().filter(|c| c.lake) {
                    v.push(LakeInfo {
                        i: ni,
                        j: nj,
                        x: c.ax,
                        z: c.az,
                        level_y: c.wa,
                        radius: c.radius,
                        terminal: false,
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
        let mut memo = HashMap::default();
        self.upstream_land_len_memo(level, i, j, depth, &mut memo)
    }

    fn upstream_land_len_memo(
        &self,
        level: u8,
        i: i32,
        j: i32,
        depth: u8,
        memo: &mut HashMap<(i32, i32, u8), f64>,
    ) -> f64 {
        if depth == 0 {
            return 0.0;
        }
        if let Some(&cached) = memo.get(&(i, j, depth)) {
            return cached;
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
                    let total =
                        seg_len + self.upstream_land_len_memo(level, ni, nj, depth - 1, memo);
                    best = best.max(total);
                }
            }
        }
        memo.insert((i, j, depth), best);
        best
    }

    /// Bounding lattice index range `(i0, i1, j0, j1)` for `level` covering world rectangle
    /// `[x0, x1) x [z0, z1)`.
    fn rect_lattice_bounds(
        &self,
        level: u8,
        x0: f64,
        z0: f64,
        x1: f64,
        z1: f64,
    ) -> (i32, i32, i32, i32) {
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
                    for chan in [
                        nc.segs.last().copied(),
                        split.as_ref().and_then(|s| s.segs.last().copied()),
                    ]
                    .into_iter()
                    .flatten()
                    {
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
                    if nc.segs.is_empty() && split.is_none() {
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
            split: c.split || c.delta_branch > 0,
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
                    for (segs, conn, target) in [
                        (nc.segs.as_slice(), nc.conn, dp.primary),
                        (
                            split.as_ref().map_or(&[][..], |s| s.segs.as_slice()),
                            split.as_ref().and_then(|s| s.conn),
                            dp.secondary,
                        ),
                    ] {
                        let Some(t) = target else {
                            continue;
                        };
                        if segs.is_empty() {
                            continue;
                        }
                        let (mut mnx, mut mxx, mut mnz, mut mxz) =
                            (f64::MAX, f64::MIN, f64::MAX, f64::MIN);
                        for ch in segs.iter().chain(conn.iter()) {
                            mnx = mnx.min(ch.min_x);
                            mxx = mxx.max(ch.max_x);
                            mnz = mnz.min(ch.min_z);
                            mxz = mxz.max(ch.max_z);
                        }
                        if mxx < bx0 || mnx > bx1 || mxz < bz0 || mnz > bz1 {
                            continue;
                        }
                        out.push(self.trace_edge(
                            level,
                            (i, j),
                            t,
                            (segs, conn.as_ref()),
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
        (segs, conn): (&[Chan], Option<&Chan>),
        win: (f64, f64, f64, f64),
        step: f64,
    ) -> TracedEdge {
        let c0 = &segs[0];
        let tn = self.node(level, target.0, target.1);
        let target_sea = tn.elev <= SEA_LEVEL;
        let target_lake = !target_sea
            && (self.spill_info(level, target.0, target.1).is_lake
                || self.down_pair(level, target.0, target.1).promoted);
        let cap = self.capture(level, from.0, from.1, c0.split);
        let mut edge = TracedEdge {
            level,
            i: from.0,
            j: from.1,
            target,
            is_split: c0.split,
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
        let total = conn.map_or_else(|| segs.last().map_or(0.0, |s| s.s1), |k| k.s1);
        let total_pieces = segs.len() + usize::from(conn.is_some());
        for (piece_idx, ch) in segs.iter().chain(conn.iter().copied()).enumerate() {
            let (dx, dz) = (ch.bx - ch.ax, ch.bz - ch.az);
            let len = dx.hypot(dz);
            let n = ((len / step).ceil() as usize).max(1);
            let first = usize::from(piece_idx > 0);
            let is_last_piece = piece_idx + 1 == total_pieces;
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
                    && is_last_piece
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
                    w_half: self.chan_half_width(level, ch, flux, t, lx, lz),
                    level,
                    split: c0.split,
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

    /// Section 14: `carve_scale` is 0 on flat ground, rises to a peak near `incise_slope_peak`,
    /// falls toward `incise_steep` on steep reaches; 0 at sea level, full from
    /// `incise_base_ramp` up; grows with flux up to `incise_flux_ref`; never outside 0..=1.
    #[test]
    fn carve_scale_is_a_hump_of_slope_bounded_by_base_level_and_area() {
        let hp = HydroParams::default();
        let cs = |s: f64, z: f64, f: f64| carve_scale(&hp, s, z, f);
        let (z, f) = (200.0, 64.0);
        assert_eq!(cs(0.0, z, f), 0.0);
        let slopes: Vec<f64> = (0..=600).map(|i| f64::from(i) * 0.01).collect();
        let v: Vec<f64> = slopes.iter().map(|&s| cs(s, z, f)).collect();
        let (imax, &vmax) = v
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap();
        let s_peak = slopes[imax];
        assert!((0.2..=0.45).contains(&s_peak), "peak at {s_peak}");
        assert!(vmax > 0.85 && vmax <= 1.0, "peak {vmax}");
        for w in v[..=imax].windows(2) {
            assert!(w[1] > w[0], "rises to the peak");
        }
        for w in v[imax..].windows(2) {
            assert!(w[1] < w[0], "falls after the peak");
        }
        let steep = cs(6.0, z, f);
        assert!(
            steep < 0.25 * vmax && steep > 0.5 * hp.incise_steep,
            "steep {steep}"
        );
        // Steep reaches cut less than moderate ones, flat ones least.
        assert!(cs(1.5, z, f) < cs(0.3, z, f) && cs(0.02, z, f) < cs(1.5, z, f));
        // Base level: 0 at sea level, rising, full by the ramp.
        assert_eq!(cs(0.3, 0.0, f), 0.0);
        assert_eq!(cs(0.3, -5.0, f), 0.0);
        let mut prev = 0.0;
        for zz in 1..=60 {
            let c = cs(0.3, f64::from(zz), f);
            assert!(c >= prev);
            prev = c;
        }
        assert_eq!(cs(0.3, hp.incise_base_ramp, f), cs(0.3, 1000.0, f));
        // Drainage area: sqrt(flux / ref), capped at 1.
        assert!(cs(0.3, z, 1.0) < cs(0.3, z, 4.0) && cs(0.3, z, 4.0) < cs(0.3, z, 16.0));
        assert_eq!(cs(0.3, z, 16.0), cs(0.3, z, 400.0));
        for &s in &slopes {
            for zz in [-10.0, 0.0, 5.0, 30.0, 400.0] {
                for ff in [0.0, 1.0, 9.0, 100.0] {
                    let c = cs(s, zz, ff);
                    assert!((0.0..=1.0).contains(&c));
                }
            }
        }
        // Pinned values (only `*`, `/`, `sqrt`: bit-identical on every platform).
        assert_eq!(cs(0.3, 200.0, 16.0).to_bits(), 0x3fec_cccc_cccc_cccc);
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
        let (mut edges, mut tight, mut knicks) = (0, 0, 0usize);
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
                let (u, kcs) = h
                    .audit_profile_knicks(level, e.from.0, e.from.1, e.is_split)
                    .expect("knicks of a network edge");
                let lag = h.params().knick_lag;
                for (n, (w, a2)) in f.windows(2).zip(am.windows(2)).enumerate() {
                    assert!(w[1] <= w[0], "envelope rises");
                    // Section 14: a drop beyond the allowance is whole knickpoints only.
                    let kd = kcs[n + 1] - kcs[n];
                    assert!(
                        w[0] - w[1] <= a2[1] - a2[0] + kd + 1e-3,
                        "envelope drops too fast"
                    );
                    let nk = kd / lag;
                    assert!((nk - nk.round()).abs() < 1e-3, "knick drop {kd} not whole");
                    // The water never sits above the incision ceiling, nor more than one
                    // knickpoint below it (no trench), unless it holds level behind a rise.
                    assert!(w[1] <= u[n + 1] + 1e-3, "envelope above the ceiling");
                    if kd > 0.0 {
                        assert!(w[1] >= u[n + 1] - lag - 1e-2, "trench below a knickpoint");
                        knicks += nk.round() as usize;
                    }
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
                let ktot = kcs[k];
                let lerp_rel = ((wa - wb - ktot).max(0.0)) / am[k];
                let kc_at = |t: f64| {
                    h.audit_knick_at(level, e.from.0, e.from.1, e.is_split, wa, wb, t)
                        .0
                };
                let n = 400;
                let mut prev = p(0.0);
                for q in 1..=n {
                    let t = f64::from(q) / f64::from(n);
                    let cur = p(t);
                    assert!(cur <= prev, "non-increasing at t={t}");
                    assert!(cur >= wb, "below the end level");
                    let ds_t = len / f64::from(n);
                    let dk = kc_at(t) - kc_at(t - 1.0 / f64::from(n));
                    assert!(
                        prev - cur
                            <= lerp_rel.max(1.0) * (a_at(t) - a_at(t - 1.0 / f64::from(n)))
                                + dk
                                + 2e-3, // f is stored as f32
                        "slope bound at t={t}: {}",
                        (prev - cur) / ds_t
                    );
                    prev = cur;
                }
                edges += 1;
                tight += usize::from(wa > f[0] + 1e-3);
            }
        }
        eprintln!(
            "profiles checked on {edges} edges ({tight} with W(a) above the envelope start, {knicks} knickpoints)"
        );
        assert!(edges >= 80, "expected >= 80 edges, got {edges}");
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
                let segs = if e.is_split {
                    sp.as_ref().expect("split edge").segs.as_slice()
                } else {
                    nc.segs.as_slice()
                };
                let total = segs.last().expect("non-empty segs").s1;
                let s = p.t * total;
                let ch = segs
                    .iter()
                    .find(|c| s <= c.s1 + 1e-9)
                    .unwrap_or_else(|| segs.last().expect("non-empty segs"));
                let lt = if ch.s1 > ch.s0 + 1e-12 {
                    ((s - ch.s0) / (ch.s1 - ch.s0)).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let (lx, lz) = (ch.ax + lt * (ch.bx - ch.ax), ch.az + lt * (ch.bz - ch.az));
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

    #[test]
    fn river_mouths_reach_sea_without_dry_plug_or_sill() {
        // Legacy v11 F9-lattice mouths_in_rect test; Hydro v2.1 deltas/mouths are verified by
        // hydro_v21::tier1a_delta::tests and Gate 2 (tests/hydro_v21_water_rules.rs).
        if HYDRO_VERSION >= 12 {
            return;
        }
        let seed = crate::seeds::terrain_seed(1375076194846733617);
        let h = KeenisHydro::new(seed);
        let mouths = h.mouths_in_rect(-10000.0, -10000.0, 10000.0, 10000.0);
        assert!(mouths.len() >= 20, "expected mouths in rect");
        for m in mouths.iter().take(24) {
            let mut last_water: Option<i32> = None;
            let mut first_sea: Option<i32> = None;
            let mut prev_h: Option<f64> = None;
            let mut max_jump = 0.0_f64;
            for step in -80..=30 {
                let x = (m.x + m.dx * f64::from(step)).round();
                let z = (m.z + m.dz * f64::from(step)).round();
                let c = h.sample_column(x, z);
                let ch = f64::from(c.base.height);
                if c.has_water() {
                    last_water = Some(step);
                } else if last_water.is_some() && first_sea.is_none() && ch < SHORE_LEVEL {
                    first_sea = Some(step);
                }
                if let Some(ph) = prev_h
                    && (-40..=15).contains(&step)
                {
                    max_jump = max_jump.max(ch - ph);
                }
                prev_h = Some(ch);
            }
            if let (Some(lw), Some(fs)) = (last_water, first_sea) {
                assert!(
                    fs <= lw + 2,
                    "dry plug at mouth ({:.1}, {:.1}): last_water={lw}, first_sea={fs}",
                    m.x,
                    m.z
                );
            }
            assert!(
                max_jump < 1.5,
                "steep sill jump {max_jump:.2} at mouth ({:.1}, {:.1})",
                m.x,
                m.z
            );
        }
    }

    #[test]
    fn delta_mouths_zero_dry_plugs_and_smooth_coastal_to_marine_gradient() {
        // Legacy v11 F9-lattice delta mouth test; superseded by hydro_v21::tier1a_delta::tests and Gate 2.
        if HYDRO_VERSION >= 12 {
            return;
        }
        let h = KeenisHydro::new(crate::seeds::terrain_seed(42069));
        let mut in_chan_land = 0usize;
        let mut dry_plugs = 0usize;
        let mut deep_craters = 0usize;
        let mut sub_sea_apron = 0usize;
        let mut coastal_steps: Vec<f64> = Vec::new();
        for (x0, z0, size) in [(3120_i32, 320_i32, 256_i32), (5560_i32, 920_i32, 256_i32)] {
            let mut prev_row = vec![0.0_f64; size as usize];
            for dz in 0..size {
                let mut prev_h = 0.0_f64;
                for dx in 0..size {
                    let (x, z) = (f64::from(x0 + dx), f64::from(z0 + dz));
                    let c = h.sample_column(x, z);
                    let f9 = h.field().sample_column(x, z);
                    let ch = f64::from(c.base.height);
                    if c.river_level < 2
                        && !c.river_is_lake
                        && c.river_distance < c.river_half_width
                        && f64::from(f9.height) >= SEA_LEVEL
                    {
                        in_chan_land += 1;
                        if !c.has_water() || c.base.height >= c.river_water_y {
                            dry_plugs += 1;
                        }
                    }
                    if f64::from(f9.height) < SHORE_LEVEL
                        && c.river_level < 3
                        && !c.river_is_lake
                        && c.river_distance < c.river_half_width
                        && ch < 54.0
                    {
                        deep_craters += 1;
                    }
                    if f64::from(f9.height) < SHORE_LEVEL
                        && c.river_level < 3
                        && !c.river_is_lake
                        && c.river_distance >= c.river_half_width
                        && c.river_distance < 2.4 * c.river_half_width
                        && ch > f64::from(f9.height) + 1e-3
                    {
                        sub_sea_apron += 1;
                        assert!(
                            ch < SHORE_LEVEL,
                            "sub-sea apron poked above SHORE_LEVEL at ({x},{z}): {ch}"
                        );
                    }
                    if c.river_level == 0 && c.river_distance < 2.4 * c.river_half_width {
                        if dx > 0 {
                            coastal_steps.push((ch - prev_h).abs());
                        }
                        if dz > 0 {
                            coastal_steps.push((ch - prev_row[dx as usize]).abs());
                        }
                    }
                    prev_h = ch;
                    prev_row[dx as usize] = ch;
                }
            }
        }
        assert!(in_chan_land > 1000, "too few mouth channel columns: {in_chan_land}");
        assert_eq!(dry_plugs, 0, "found {dry_plugs} dry plug columns in delta mouths");
        assert_eq!(
            deep_craters, 0,
            "found {deep_craters} sunken mouth-bar crater columns (< y=54)"
        );
        assert!(
            sub_sea_apron > 50,
            "sub-sea delta apron should gently grade nearshore bathymetry: {sub_sea_apron}"
        );
        coastal_steps.sort_by(f64::total_cmp);
        let p99 = coastal_steps[(coastal_steps.len() * 99) / 100];
        assert!(
            p99 <= 1.2,
            "delta coastal-to-marine p99 step too steep: {p99:.3} b/b"
        );
    }

    #[test]
    fn delta_coastal_flats_zero_tile_seams_and_zero_erosion_residual() {
        let seed = crate::seeds::terrain_seed(42069);
        let hy_fwd = KeenisHydro::new(seed);
        let hy_rev = KeenisHydro::new(seed);
        let erosion = crate::erosion_cnn::KeenisErosion::new(seed);
        // Sample directly across 64-block FineNet and 256-block MesoNet tile borders in the
        // (3000, 200) coastal delta mouth region (x = 3072 = 12*256, 3200 = 50*64, 3328 = 13*256).
        let mut pts = Vec::new();
        for border_x in [3072_i32, 3200_i32, 3264_i32, 3328_i32] {
            for z in (380_i32..520_i32).step_by(4) {
                for dx in -2_i32..=2_i32 {
                    pts.push((border_x + dx, z));
                }
            }
        }
        let fwd: Vec<_> = pts
            .iter()
            .map(|&(x, z)| hy_fwd.sample_column(f64::from(x), f64::from(z)).to_bits())
            .collect();
        let mut rev: Vec<_> = pts
            .iter()
            .rev()
            .map(|&(x, z)| hy_rev.sample_column(f64::from(x), f64::from(z)).to_bits())
            .collect();
        rev.reverse();
        assert_eq!(fwd, rev, "delta coastal tile-border columns must be bit-identical");

        let mut water_or_shore = 0usize;
        for &(x, z) in &pts {
            let hc = hy_fwd.sample_column(f64::from(x), f64::from(z));
            if hc.has_water() || f64::from(hc.base.height) < SHORE_LEVEL || hc.base.coast >= 0.5 {
                water_or_shore += 1;
                let dh = erosion.delta_h_at(x, z);
                assert_eq!(
                    dh, 0.0,
                    "non-zero erosion residual {dh} on coastal/river column ({x},{z})"
                );
            }
        }
        assert!(
            water_or_shore > 100,
            "expected coastal/river samples across delta borders, got {water_or_shore}"
        );
    }

    #[test]
    fn delta_distributaries_scale_with_flux_and_reach_open_sea() {
        // Legacy v11 F9-lattice distributary test; superseded by hydro_v21::tier1a_delta::tests and Gate 2.
        if HYDRO_VERSION >= 12 {
            return;
        }
        let seed = crate::seeds::terrain_seed(42069);
        let h = KeenisHydro::new(seed);
        let mouths = h.mouths_in_rect(-10000.0, -10000.0, 10000.0, 10000.0);

        let mut l2_checked = 0usize;
        let mut delta_mouths = 0usize;
        let mut total_branches = 0usize;
        let mut max_branches_on_one = 0usize;

        for m in &mouths {
            let (nc, sp) = h.node_chans(m.level, m.i, m.j);
            let delta = if m.split {
                sp.as_ref().map_or(&[][..], |s| s.delta.as_slice())
            } else {
                nc.delta.as_slice()
            };
            if m.level == 2 && m.flux < 8.0 {
                assert!(
                    delta.is_empty(),
                    "small L2 creek at ({:.0},{:.0}) should have simple mouth, got {} delta segs",
                    m.x,
                    m.z,
                    delta.len()
                );
                l2_checked += 1;
                continue;
            }
            if delta.is_empty() {
                continue;
            }
            let mut branch_ids: Vec<u8> = delta.iter().map(|c| c.delta_branch).collect();
            branch_ids.sort_unstable();
            branch_ids.dedup();
            assert!(
                (1..=6).contains(&branch_ids.len()),
                "delta branch count {} out of range 1..=6 at ({:.0},{:.0})",
                branch_ids.len(),
                m.x,
                m.z
            );
            delta_mouths += 1;
            total_branches += branch_ids.len();
            max_branches_on_one = max_branches_on_one.max(branch_ids.len());

            // Verify every distributary branch on the first 10 delta mouths is wet and connects
            // cleanly to open sea without dry plugs.
            if delta_mouths <= 10 {
                for &bid in &branch_ids {
                    let bsegs: Vec<&Chan> = delta
                        .iter()
                        .filter(|c| c.delta_branch == bid)
                        .collect();
                    assert!(!bsegs.is_empty());
                    // Check interior midpoints are wet or already in open sea (no dry plugs).
                    let mut wet_pts = 0usize;
                    let mut dry_plugs = 0usize;
                    for seg in &bsegs {
                        let mx = f64::midpoint(seg.ax, seg.bx);
                        let mz = f64::midpoint(seg.az, seg.bz);
                        let (wx, wz) = h
                            .level_to_world(m.level, mx, mz)
                            .expect("unwarp delta midpoint");
                        let c = h.sample_column(wx.round(), wz.round());
                        if c.has_water() {
                            wet_pts += 1;
                            assert!(
                                c.base.height < c.river_water_y,
                                "water>=height on delta branch {bid} at ({wx:.0},{wz:.0})"
                            );
                            assert!(
                                f64::from(c.river_water_y) >= SEA_LEVEL,
                                "water<SEA_LEVEL on delta branch {bid}"
                            );
                        } else if f64::from(c.base.height) >= SHORE_LEVEL {
                            dry_plugs += 1;
                        }
                    }
                    assert!(
                        wet_pts > 0 && dry_plugs == 0,
                        "delta branch {bid} at ({:.0},{:.0}): wet={wet_pts}, dry_plugs={dry_plugs}",
                        m.x,
                        m.z
                    );
                    // Verify the mouth endpoint reaches open sea (< SHORE_LEVEL) within a few blocks.
                    let last = bsegs.last().unwrap();
                    let (dx, dz) = (last.bx - last.ax, last.bz - last.az);
                    let dl = dx.hypot(dz).max(1e-6);
                    let (ux, uz) = (dx / dl, dz / dl);
                    let mut reached_sea = false;
                    for step in 0..=8 {
                        let ex = last.bx + ux * f64::from(step) * 3.0;
                        let ez = last.bz + uz * f64::from(step) * 3.0;
                        if let Some((wx, wz)) = h.level_to_world(m.level, ex, ez) {
                            let c = h.sample_column(wx.round(), wz.round());
                            if f64::from(c.base.height) < SHORE_LEVEL {
                                reached_sea = true;
                                break;
                            }
                        }
                    }
                    assert!(
                        reached_sea,
                        "delta branch {bid} at ({:.0},{:.0}) did not connect to open sea",
                        m.x,
                        m.z
                    );
                }
            }
        }
        assert!(l2_checked >= 5, "expected L2 creeks checked");
        assert!(delta_mouths >= 4, "expected multiple multi-channel deltas");
        assert!(
            max_branches_on_one >= 4,
            "expected large rivers to fan into >=5 total channels (1 trunk + >=4 branches), got max {max_branches_on_one}"
        );
        eprintln!(
            "delta audit: l2_simple={l2_checked}, delta_mouths={delta_mouths}, total_branches={total_branches}, max_branches={max_branches_on_one}"
        );
    }

    #[test]
    fn delta_water_surface_is_monotone_and_smooth_to_sea_level() {
        let seed = crate::seeds::terrain_seed(42069);
        let h = KeenisHydro::new(seed);
        // Dual-mouth delta window (5500..6268, 700..1468): check smooth 4-neighbor water steps
        // and that every river/distributary water column sits >= SEA_LEVEL and has h < water_y.
        let (x0, z0, size) = (5500_i32, 700_i32, 512_usize);
        let mut grid = Vec::with_capacity(size * size);
        let mut split_water = 0usize;
        for z in 0..size as i32 {
            for x in 0..size as i32 {
                let c = h.sample_column(f64::from(x0 + x), f64::from(z0 + z));
                if c.has_water() {
                    assert!(f64::from(c.river_water_y) >= SEA_LEVEL);
                    assert!(c.base.height < c.river_water_y);
                    if c.river_is_split {
                        split_water += 1;
                    }
                }
                grid.push(c);
            }
        }
        assert!(
            split_water > 1000,
            "expected substantial distributary water in delta window, got {split_water}"
        );
        let mut max_step = 0.0_f32;
        for z in 0..size {
            for x in 0..size {
                let c = grid[z * size + x];
                if !c.has_water() {
                    continue;
                }
                for (nx, nz) in [(x + 1, z), (x, z + 1)] {
                    if nx < size && nz < size {
                        let c2 = grid[nz * size + nx];
                        if c2.has_water() {
                            let step = (c.river_water_y - c2.river_water_y).abs();
                            max_step = max_step.max(step);
                        }
                    }
                }
            }
        }
        assert!(
            max_step <= 1.0,
            "delta 4-neighbor water step {max_step:.3} exceeds 1.0"
        );
    }

    #[test]
    fn delta_zero_seams_across_tile_and_chunk_borders() {
        let seed = crate::seeds::terrain_seed(42069);
        // Sample across a 256x256 delta region straddling 16-block chunk borders, 64-block fine
        // tile borders, and a 256-block meso tile border (x=5632, z=1024).
        let (x0, z0, n) = (5568_i32, 960_i32, 128_i32);
        let hy_a = KeenisHydro::new(seed);
        let mut expected = Vec::with_capacity((n * n) as usize);
        for z in z0..z0 + n {
            for x in x0..x0 + n {
                expected.push(hy_a.sample_column(f64::from(x), f64::from(z)).to_bits());
            }
        }

        // Sample in independent 16x16 chunk tiles in reverse tile order using a fresh instance
        // (fresh caches, opposite fill order) to prove zero chunk/tile border seams.
        let hy_b = KeenisHydro::new(seed);
        let chunks = n / 16;
        for cz in (0..chunks).rev() {
            for cx in (0..chunks).rev() {
                for lz in 0..16 {
                    for lx in 0..16 {
                        let gx = cx * 16 + lx;
                        let gz = cz * 16 + lz;
                        let got = hy_b
                            .sample_column(f64::from(x0 + gx), f64::from(z0 + gz))
                            .to_bits();
                        let exp = expected[(gz * n + gx) as usize];
                        assert_eq!(
                            got, exp,
                            "seam/determinism mismatch at ({}, {})",
                            x0 + gx,
                            z0 + gz
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn waterfall_gorge_perched_and_plunge_pools_at_ethan_spot() {
        let seed = crate::seeds::terrain_seed(1_375_076_194_846_733_617);
        let h = KeenisHydro::new(seed);
        let (cx, cz, half) = (252_626i32, 344_243i32, 128i32);
        let mut perched = 0usize;
        let mut wet = 0usize;
        let mut max_extra_depth = 0.0f64;
        for z in (cz - half)..(cz + half) {
            for x in (cx - half)..(cx + half) {
                let (hc, dbg) = h.debug_column(f64::from(x), f64::from(z));
                if dbg.perched {
                    perched += 1;
                }
                if hc.has_water() {
                    wet += 1;
                    assert!(
                        hc.base.height < hc.river_water_y,
                        "floating water at ({x},{z}): h={} w={}",
                        hc.base.height,
                        hc.river_water_y
                    );
                    if !dbg.perched && !hc.river_is_lake {
                        let base_d = h.depth(f64::from(hc.river_flux));
                        let actual_d = f64::from(hc.river_water_y - hc.base.height);
                        max_extra_depth = max_extra_depth.max(actual_d - base_d);
                    }
                }
            }
        }
        assert!(wet > 1000, "expected wet river columns in Ethan's spot, got {wet}");
        assert!(perched < 30, "expected < 30 perched cells in 256x256 around Ethan's spot, got {perched}");

        // Verify plunge-pool basin deepening downstream of a major L2 waterfall in Ethan's gorge.
        'plunge: for dz in (-512..=512).step_by(4) {
            for dx in (-512..=512).step_by(4) {
                let (hc, dbg) = h.debug_column(f64::from(252_772 + dx), f64::from(344_390 + dz));
                if hc.has_water() && !dbg.perched && !hc.river_is_lake {
                    let base_d = h.depth(f64::from(hc.river_flux));
                    let actual_d = f64::from(hc.river_water_y - hc.base.height);
                    max_extra_depth = max_extra_depth.max(actual_d - base_d);
                    if max_extra_depth >= 1.5 {
                        break 'plunge;
                    }
                }
            }
        }
        assert!(
            max_extra_depth >= 1.5,
            "expected plunge-pool basin >= 1.5b deeper than base river depth in Ethan's gorge, got {max_extra_depth:.2}b"
        );
    }

    #[test]
    fn tarns_nested_in_alpine_cirques_non_circular_non_perched() {
        let seed = crate::seeds::terrain_seed(42069);
        let h = KeenisHydro::new(seed);
        let mut tarns = Vec::new();
        for j in -40..=40 {
            for i in -40..=110 {
                if let Some(spec) = h.tarn_spec(i, j) {
                    tarns.push((i, j, spec));
                    if tarns.len() >= 12 {
                        break;
                    }
                }
            }
            if tarns.len() >= 12 {
                break;
            }
        }
        eprintln!("found {} alpine cirque tarns in scan window", tarns.len());
        assert!(tarns.len() >= 3, "expected >= 3 alpine cirque tarns, got {}", tarns.len());
        let mut checked = 0usize;
        for &(i, j, spec) in tarns.iter().take(6) {
            assert!(spec.water_y >= 118.0, "tarn too low: {}", spec.water_y);
            let a = h.node(2, i, j);
            let Some(q) = h.field.hk_level_unwarp(2, a.x, a.z, None) else {
                continue;
            };
            let Some((wx0, wz0)) = h.field.hk_unwarp_top(q.0, q.1, None) else {
                continue;
            };
            let (cx, cz) = (wx0.round() as i32, wz0.round() as i32);
            let span = (spec.radius * 2.2).ceil() as i32;
            let mut wet = 0usize;
            let mut perched = 0usize;
            let mut levee = 0usize;
            let mut r_min = f64::INFINITY;
            let mut r_max = 0.0_f64;
            let w_bits = (spec.water_y as f32).to_bits();
            for dz in (-span..=span).step_by(2) {
                for dx in (-span..=span).step_by(2) {
                    let (px, pz) = (f64::from(cx + dx), f64::from(cz + dz));
                    let (col, dbg) = h.debug_column(px, pz);
                    let f9_h = h.field.sample_column(px, pz).height;
                    if col.river_is_lake && col.river_level == 2 && col.has_water() {
                        if col.river_water_y.to_bits() == w_bits {
                            wet += 1;
                            assert!(
                                col.base.height < col.river_water_y,
                                "tarn bed >= water at ({px},{pz})"
                            );
                            assert!(!dbg.perched, "tarn perched at ({px},{pz})");
                            // Track shoreline radial extent for non-circularity check.
                            let r = f64::from(dx).hypot(f64::from(dz));
                            if col.river_distance > 0.80 * col.river_half_width {
                                r_min = r_min.min(r);
                                r_max = r_max.max(r);
                            }
                        }
                    } else if col.river_is_lake && col.river_level == 2 {
                        if dbg.perched {
                            perched += 1;
                        }
                        if col.base.height > f9_h + 1e-3 {
                            levee += 1;
                        }
                    }
                }
            }
            eprintln!(
                "tarn ({i},{j}) at ({cx},{cz}) W={:.1} R={:.1}: wet={wet} perched={perched} levee={levee} r_ratio={:.2}",
                spec.water_y,
                spec.radius,
                if r_min.is_finite() && r_min > 1.0 { r_max / r_min } else { 0.0 }
            );
            assert!(wet >= 30, "tarn ({i},{j}) too small: wet={wet}");
            assert_eq!(perched, 0, "tarn ({i},{j}) perched columns");
            assert_eq!(levee, 0, "tarn ({i},{j}) artificial levee columns");
            assert!(
                r_min.is_finite() && r_min > 1.0 && (r_max / r_min) > 1.25,
                "tarn ({i},{j}) looks too circular: r_max={r_max:.1} r_min={r_min:.1}"
            );
            checked += 1;
        }
        assert!(checked >= 3);
    }

    #[test]
    fn paternoster_chains_stepped_monotone_and_continuous() {
        let seed = crate::seeds::terrain_seed(42069);
        let h = KeenisHydro::new(seed);
        let mut chains = Vec::new();
        for j in -8..=8 {
            for i in 22..=36 {
                if let Some(b) = h.pater_beads(1, i, j, false)
                    && b.len() >= 2
                {
                    chains.push((1u8, i, j, b));
                }
            }
        }
        for j in -15..=15 {
            for i in 70..=105 {
                if let Some(b) = h.pater_beads(2, i, j, false)
                    && b.len() >= 2
                {
                    chains.push((2u8, i, j, b));
                }
            }
        }
        eprintln!("found {} paternoster stepped lake chains", chains.len());
        assert!(
            chains.len() >= 2,
            "expected >= 2 paternoster chains, got {}",
            chains.len()
        );
        for (level, i, j, beads) in chains.iter().take(6) {
            if let Some(first) = beads.first()
                && let Some(q) = h.field.hk_level_unwarp(*level, first.cx, first.cz, None)
                && let Some((wx, wz)) = h.field.hk_unwarp_top(q.0, q.1, None)
            {
                eprintln!(
                    "paternoster L{level} ({i},{j}) {} beads near ({:.0},{:.0}) W={:.1}..{:.1}",
                    beads.len(),
                    wx,
                    wz,
                    first.water_y,
                    beads.last().unwrap().water_y
                );
            }
            // Strictly descending staircase.
            for win in beads.windows(2) {
                assert!(
                    win[0].water_y >= win[1].water_y + 1.8 - 1e-6,
                    "L{level} ({i},{j}) chain not stepped: {} -> {}",
                    win[0].water_y,
                    win[1].water_y
                );
                assert!(
                    win[0].s_hi < win[1].s_lo,
                    "L{level} ({i},{j}) beads overlap in arc: {} >= {}",
                    win[0].s_hi,
                    win[1].s_lo
                );
            }
            // Monotonicity & inlet/outlet continuity of `pater_chain_water`.
            let target = h.active_edge(*level, *i, *j, false).unwrap();
            let wa = h.water(*level, *i, *j);
            let wb = h.water(*level, target.0, target.1);
            let prof = h.profile(*level, *i, *j, false).unwrap();
            let curve = h.edge_curve(*level, *i, *j, false).unwrap();
            let mut prev_w = f64::INFINITY;
            let steps = 200;
            for k in 0..=steps {
                let s = curve.total_len * (k as f64 / steps as f64);
                let w = h.pater_chain_water(*level, *i, *j, false, prof.water(wa, wb, s), s);
                assert!(
                    w <= prev_w + 1e-6,
                    "L{level} ({i},{j}) uphill chain water at s={s:.1}: {prev_w:.3} -> {w:.3}"
                );
                prev_w = w;
            }
            // Exact 0.0-block continuity at every bead inlet and outlet, plus non-circularity.
            for b in beads.iter() {
                let w_in = h.pater_chain_water(
                    *level,
                    *i,
                    *j,
                    false,
                    prof.water(wa, wb, b.s_lo),
                    b.s_lo,
                );
                let w_out = h.pater_chain_water(
                    *level,
                    *i,
                    *j,
                    false,
                    prof.water(wa, wb, b.s_hi),
                    b.s_hi,
                );
                assert!((w_in - b.water_y).abs() < 1e-6, "inlet step: {w_in} vs {}", b.water_y);
                assert!((w_out - b.water_y).abs() < 1e-6, "outlet step: {w_out} vs {}", b.water_y);
                assert!(
                    b.a_semi > b.b_semi,
                    "paternoster bead not valley-elongated: a={} b={}",
                    b.a_semi,
                    b.b_semi
                );
            }
        }
    }

    #[test]
    fn wetland_bogs_shallow_irregular_with_hummocks_and_no_seams() {
        let seed = crate::seeds::terrain_seed(42069);
        let h = KeenisHydro::new(seed);
        let mut wetlands = Vec::new();
        for j in (-40..=40).step_by(2) {
            for i in (40..=140).step_by(2) {
                if let Some(spec) = h.wetland_spec(i, j) {
                    wetlands.push((i, j, spec));
                }
            }
        }
        eprintln!("found {} lowland wetland/bog basins", wetlands.len());
        assert!(
            wetlands.len() >= 2,
            "expected >= 2 lowland wetland basins, got {}",
            wetlands.len()
        );
        for &(i, j, spec) in wetlands.iter().take(4) {
            assert!(
                spec.water_y >= SEA_LEVEL + 0.2 - 1e-6,
                "wetland below sea margin: {}",
                spec.water_y
            );
            let a = h.node(2, i, j);
            let Some(q) = h.field.hk_level_unwarp(2, a.x, a.z, None) else {
                continue;
            };
            let Some((wx0, wz0)) = h.field.hk_unwarp_top(q.0, q.1, None) else {
                continue;
            };
            let (cx, cz) = (wx0.round() as i32, wz0.round() as i32);
            let span = (spec.a_semi * 1.45).ceil() as i32;
            let mut wet = 0usize;
            let mut dry_hummocks = 0usize;
            let mut levee = 0usize;
            let mut perched = 0usize;
            let mut max_depth = 0.0_f64;
            let w_bits = (spec.water_y as f32).to_bits();
            for dz in (-span..=span).step_by(3) {
                for dx in (-span..=span).step_by(3) {
                    let (px, pz) = (f64::from(cx + dx), f64::from(cz + dz));
                    let (col, dbg) = h.debug_column(px, pz);
                    let f9_h = h.field.sample_column(px, pz).height;
                    if col.river_is_lake && col.river_level == 2 {
                        if col.has_water() && col.river_water_y.to_bits() == w_bits {
                            wet += 1;
                            let depth = f64::from(col.river_water_y - col.base.height);
                            assert!(depth > 0.0 && depth <= 2.4, "bog depth out of range: {depth}");
                            max_depth = max_depth.max(depth);
                            if dbg.perched {
                                perched += 1;
                            }
                        } else if !col.has_water() {
                            if f64::from(dx).hypot(f64::from(dz)) < 0.75 * spec.b_semi {
                                dry_hummocks += 1;
                            }
                            if col.base.height > f9_h + 1e-3 {
                                levee += 1;
                            }
                        }
                    }
                }
            }
            eprintln!(
                "wetland ({i},{j}) at ({cx},{cz}) W={:.2}: wet={wet} dry_hummocks={dry_hummocks} max_depth={max_depth:.2} perched={perched} levee={levee}",
                spec.water_y
            );
            assert!(wet >= 40, "wetland ({i},{j}) too small: wet={wet}");
            assert!(
                dry_hummocks >= 5,
                "wetland ({i},{j}) lacks dry peat hummocks (too smooth/circular): {dry_hummocks}"
            );
            assert_eq!(perched, 0, "wetland ({i},{j}) perched columns");
            assert_eq!(levee, 0, "wetland ({i},{j}) artificial levee columns");
        }
    }

    #[test]
    fn alts_priority_preserves_l0_l1_over_l2_and_holds_16() {
        assert_eq!(ALTS, 16);
        let mk = |level: u8, ei: i32, score: f64| Best {
            level,
            ei,
            ej: 0,
            split: false,
            lake: false,
            lake_kind: LakeKind::Spill,
            delta_branch: 0,
            piece: 0,
            d: score,
            w_half: 2.0,
            bank: 10.0,
            score,
            lim: 40.0,
            flux: 10.0,
            est: 0.0,
            wa: 80.0,
            wb: 79.0,
            s0: 0.0,
            s1: 10.0,
            t: 0.5,
            aux: 0.0,
            bend: 0.0,
            lat: 0.0,
        };
        let mut acc = Acc {
            best: None,
            nearest: f64::INFINITY,
            alts: [None; ALTS],
            bend_up: None,
        };
        for k in 0..2 {
            acc.push_alt(mk(0, k, 25.0 + f64::from(k)));
        }
        for k in 0..2 {
            acc.push_alt(mk(1, k, 20.0 + f64::from(k)));
        }
        for k in 0..20 {
            acc.push_alt(mk(2, k, 0.5 + f64::from(k) * 0.25));
        }
        let l0_cnt = acc.alts.iter().flatten().filter(|a| a.level == 0).count();
        let l1_cnt = acc.alts.iter().flatten().filter(|a| a.level == 1).count();
        let l2_cnt = acc.alts.iter().flatten().filter(|a| a.level == 2).count();
        assert_eq!(l0_cnt, 2, "L0 rivers must never be evicted by L2 creeks");
        assert_eq!(l1_cnt, 2, "L1 rivers must never be evicted by L2 creeks");
        assert_eq!(l2_cnt, ALTS - 4, "remaining ALTS slots filled with lowest-score L2 creeks");
    }

    #[test]
    fn wetland_hummock_shorelines_are_c0_c1_continuous() {
        // Legacy v11 L2 wetland test; superseded by hydro_v21::karst_springs::tests and Gate 2.
        if HYDRO_VERSION >= 12 {
            return;
        }
        let seed = crate::seeds::terrain_seed(42069);
        let h = KeenisHydro::new(seed);
        let mut wetlands = Vec::new();
        for j in (-40..=40).step_by(2) {
            for i in (40..=140).step_by(2) {
                if let Some(spec) = h.wetland_spec(i, j) {
                    wetlands.push((i, j, spec));
                }
            }
        }
        assert!(
            wetlands.len() >= 2,
            "expected >= 2 lowland wetland basins, got {}",
            wetlands.len()
        );
        let mut hummock_steps = 0usize;
        let mut outer_steps = 0usize;
        let mut chunk_border_steps = 0usize;
        let mut max_subblock_jump = 0.0_f32;
        let mut max_dry_step = 0.0_f32;
        let mut max_chunk_border_step = 0.0_f32;

        for &(i, j, spec) in wetlands.iter().take(4) {
            let a = h.node(2, i, j);
            let Some(q) = h.field.hk_level_unwarp(2, a.x, a.z, None) else {
                continue;
            };
            let Some((wx0, wz0)) = h.field.hk_unwarp_top(q.0, q.1, None) else {
                continue;
            };
            let (cx, cz) = (wx0.round() as i32, wz0.round() as i32);
            let span = (spec.a_semi * 1.45).ceil() as i32;
            for dz in (-span..=span).step_by(6) {
                let z = cz + dz;
                let mut prev: Option<(i32, HydroColumn, f32)> = None;
                for dx in -span..=span {
                    let x = cx + dx;
                    let col = h.sample_column(f64::from(x), f64::from(z));
                    let f9_h = h.field.sample_column(f64::from(x), f64::from(z)).height;
                    if let Some((px, pcol, pf9)) = prev {
                        let in_wet_a = pcol.river_is_lake && pcol.river_level == 2;
                        let in_wet_b = col.river_is_lake && col.river_level == 2;
                        if (in_wet_a || in_wet_b) && !pcol.has_water() && !col.has_water() {
                            let dh_wet_only = ((col.base.height - f9_h) - (pcol.base.height - pf9)).abs();
                            max_dry_step = max_dry_step.max(dh_wet_only);
                            if in_wet_a && in_wet_b {
                                hummock_steps += 1;
                            } else {
                                outer_steps += 1;
                            }
                            if (px >> 4) != (x >> 4) {
                                chunk_border_steps += 1;
                                let h_l = h.sample_column(f64::from(x) - 0.002, f64::from(z)).base.height;
                                let h_r = h.sample_column(f64::from(x) + 0.002, f64::from(z)).base.height;
                                let seam = (h_r - h_l).abs();
                                max_chunk_border_step = max_chunk_border_step.max(seam);
                                assert!(
                                    seam <= 0.08,
                                    "wetland chunk-border seam at x={x}, z={z}: seam={seam:.4}"
                                );
                            }
                            if dh_wet_only > 0.15 || in_wet_a != in_wet_b {
                                for s in 0..=20 {
                                    let sx = f64::from(px) + 0.05 * f64::from(s);
                                    let scol = h.sample_column(sx, f64::from(z));
                                    let scol_eps = h.sample_column(sx + 0.002, f64::from(z));
                                    if scol.river_is_lake
                                        && scol_eps.river_is_lake
                                        && scol.river_level == 2
                                        && scol_eps.river_level == 2
                                        && !scol.has_water()
                                        && !scol_eps.has_water()
                                    {
                                        let span_d = scol.river_half_width
                                            * (h.hp.lake_bank as f32 - 1.0);
                                        let dtb = (scol_eps.river_distance - scol.river_distance)
                                            .abs()
                                            / span_d.max(1.0);
                                        assert!(
                                            dtb <= 0.03,
                                            "wetland d_eff jump discontinuity at x={sx:.3}, z={z}: dtb={dtb:.4}"
                                        );
                                    }
                                    let sub_d = (scol_eps.base.height - scol.base.height).abs();
                                    max_subblock_jump = max_subblock_jump.max(sub_d);
                                    assert!(
                                        sub_d <= 0.08,
                                        "wetland C0 height jump discontinuity at x={sx:.3}, z={z}: sub_d={sub_d:.4}"
                                    );
                                }
                            }
                        }
                    }
                    prev = Some((x, col, f9_h));
                }
            }
        }
        eprintln!(
            "Spec C3 wetland continuity: hummock_steps={hummock_steps}, outer_steps={outer_steps}, chunk_border_steps={chunk_border_steps}, max_dry_step={max_dry_step:.4}, max_subblock_jump={max_subblock_jump:.4}, max_chunk_border_step={max_chunk_border_step:.4}"
        );
        assert!(hummock_steps >= 100, "expected >= 100 dry hummock steps, got {hummock_steps}");
        assert!(outer_steps >= 40, "expected >= 40 outer perimeter crossings, got {outer_steps}");
        assert!(chunk_border_steps >= 20, "expected >= 20 wetland chunk-border crossings, got {chunk_border_steps}");
    }

    #[test]
    fn mega_delta_and_marsh_distributaries_split_seam_free() {
        let seed = crate::seeds::terrain_seed(1_375_076_194_846_733_617);
        let h = KeenisHydro::new(seed);
        let erosion = crate::erosion_cnn::KeenisErosion::new(seed);

        for (name, cx, cz, min_split_frac) in [
            ("R13 delta_ethan_mega", 262_061_i32, 331_132_i32, 0.15_f64),
            ("R17 delta_fjord_mouth", -7_554_i32, 14_319_i32, 0.10_f64),
            ("R18 delta_marsh_fan", 4_360_i32, 15_872_i32, 0.15_f64),
        ] {
            let mut river = 0usize;
            let mut split = 0usize;
            for dz in (-480..=480).step_by(8) {
                for dx in (-480..=480).step_by(8) {
                    let c = h.sample_column(f64::from(cx + dx), f64::from(cz + dz));
                    if c.has_water() && !c.river_is_lake {
                        river += 1;
                        if c.river_is_split {
                            split += 1;
                        }
                        assert!(
                            f64::from(c.river_water_y) >= SEA_LEVEL,
                            "{name}: river water below SEA_LEVEL"
                        );
                        assert!(
                            c.base.height < c.river_water_y,
                            "{name}: river bed >= water_y"
                        );
                    }
                }
            }
            let frac = split as f64 / river.max(1) as f64;
            assert!(
                frac >= min_split_frac,
                "{name}: expected distributary split fraction >= {min_split_frac:.2}, got {frac:.3} ({split}/{river})"
            );
        }

        let h_rev = KeenisHydro::new(seed);
        let mut pts = Vec::new();
        for x in 4348_i32..=4356 {
            for z in (15_840_i32..=15_904).step_by(4) {
                pts.push((x, z));
            }
        }
        let fwd: Vec<_> = pts
            .iter()
            .map(|&(x, z)| h.sample_column(f64::from(x), f64::from(z)).to_bits())
            .collect();
        let mut rev: Vec<_> = pts
            .iter()
            .rev()
            .map(|&(x, z)| h_rev.sample_column(f64::from(x), f64::from(z)).to_bits())
            .collect();
        rev.reverse();
        assert_eq!(fwd, rev, "R18 marsh fan tile-border columns must be bit-identical");

        for &(x, z) in &pts {
            let hc = h.sample_column(f64::from(x), f64::from(z));
            if hc.has_water() || f64::from(hc.base.height) < SHORE_LEVEL || hc.base.coast >= 0.5 {
                assert_eq!(
                    erosion.delta_h_at(x, z),
                    0.0,
                    "non-zero erosion residual on marsh water/shore ({x},{z})"
                );
            }
        }
    }

    #[test]
    fn wave2_p0_tarn_floor_spill_gate_edge_hash_and_memoized_upstream() {
        // Wave-2 D4-P1-1: 32-bit packing avoids 16-bit overlap & sign-extension collisions at ±30M.
        let pack = |a: i32, b: i32| -> i64 { (i64::from(a) << 32) | i64::from(b as u32) };
        assert_ne!(pack(65_535, 65_536), pack(-65_535, -65_536));
        assert_ne!(pack(12, -5), pack(-13, 4));

        let hydro = KeenisHydro::new(42);

        // Tarn elevation floor: no tarn may spawn below 260.0m.
        for j in -12..=12 {
            for i in -12..=12 {
                let n = hydro.node(2, i, j);
                if n.elev < 260.0 {
                    assert!(
                        hydro.compute_tarn_spec(i, j).is_none(),
                        "tarn spawned below 260m floor at ({i},{j}) elev={}",
                        n.elev
                    );
                }
            }
        }

        // Wave-2 D3-P0-2: L2 LakeKind::Spill lakes must satisfy active_flux[2] and basin_rise >= 1.5.
        for lake in hydro.lake_nodes(2, -12..=12, -12..=12) {
            let (nc, _) = hydro.node_chans(2, lake.i, lake.j);
            if let Some(c) = nc.lake
                && c.lake_kind == LakeKind::Spill
            {
                let sa = hydro.spill_info(2, lake.i, lake.j);
                let dp = hydro.down_pair(2, lake.i, lake.j);
                let a = hydro.node(2, lake.i, lake.j);
                assert!(
                    c.fa >= hydro.hp.active_flux[2],
                    "L2 spill lake below active_flux at ({},{}): flux={}",
                    lake.i,
                    lake.j,
                    c.fa
                );
                assert!(
                    sa.spill_elev - a.elev >= 1.5 || dp.promoted,
                    "shallow micro-basin spill lake at ({},{}): rise={}",
                    lake.i,
                    lake.j,
                    sa.spill_elev - a.elev
                );
            }
        }

        // Wave-2 D5-P0-1: memoized upstream_land_len via mouths_in_rect completes rapidly & finitely.
        let mouths = hydro.mouths_in_rect(-4096.0, -4096.0, 4096.0, 4096.0);
        for m in &mouths {
            assert!(
                m.upstream_len.is_finite() && m.upstream_len >= 0.0,
                "invalid upstream_len: {}",
                m.upstream_len
            );
        }
    }
}

#[cfg(test)]
mod sharded_map_tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;
    use std::sync::{mpsc, Barrier};
    use std::time::Duration;

    const WATCHDOG: Duration = Duration::from_secs(30);

    /// Run `f` on a helper thread and fail (instead of hanging) if it does not finish in time.
    fn no_deadlock<T: Send + 'static>(f: impl FnOnce() -> T + Send + 'static) -> T {
        let (tx, rx) = mpsc::channel();
        std::thread::spawn(move || {
            let _ = tx.send(f());
        });
        rx.recv_timeout(WATCHDOG)
            .expect("ShardedMap deadlocked (watchdog timeout)")
    }

    /// `n` distinct keys (excluding `key`) that hash to the same shard as `key`.
    fn same_shard_keys(key: u64, n: usize) -> Vec<u64> {
        let six = ShardedMap::<u64, u64>::shard_ix(&key);
        (0u64..)
            .filter(|k| *k != key && ShardedMap::<u64, u64>::shard_ix(k) == six)
            .take(n)
            .collect()
    }

    fn shard_len<V: Clone>(m: &ShardedMap<u64, V>, key: u64) -> usize {
        m.shards[ShardedMap::<u64, V>::shard_ix(&key)]
            .read()
            .unwrap()
            .len()
    }

    fn value_of(k: u64) -> f64 {
        (k as f64).mul_add(0.618_033_988_749_894_9, 1.0).sin() * 1.0e3
    }

    #[test]
    fn sharded_map_single_flight_dedups_concurrent_misses() {
        const THREADS: usize = 16;
        let map = Arc::new(ShardedMap::<u64, Arc<Vec<f64>>>::new(4096));
        let calls = Arc::new(AtomicUsize::new(0));
        let barrier = Arc::new(Barrier::new(THREADS));
        let out = no_deadlock({
            let (map, calls) = (map.clone(), calls.clone());
            move || {
                let hs: Vec<_> = (0..THREADS)
                    .map(|_| {
                        let (map, calls, barrier) = (map.clone(), calls.clone(), barrier.clone());
                        std::thread::spawn(move || {
                            barrier.wait();
                            map.get_or_insert_with(7, || {
                                calls.fetch_add(1, AtomicOrdering::SeqCst);
                                std::thread::sleep(Duration::from_millis(50));
                                Arc::new(vec![value_of(7); 32])
                            })
                        })
                    })
                    .collect();
                hs.into_iter().map(|h| h.join().unwrap()).collect::<Vec<_>>()
            }
        });
        assert_eq!(calls.load(AtomicOrdering::SeqCst), 1, "cold entry recomputed");
        for v in &out {
            assert!(Arc::ptr_eq(v, &out[0]), "threads saw different instances");
            assert_eq!(v[0].to_bits(), value_of(7).to_bits());
        }
        // Placeholder was promoted; warm hits return the same instance without computing.
        let warm = map.get_or_insert_with(7, || unreachable!("warm hit recomputed"));
        assert!(Arc::ptr_eq(&warm, &out[0]));
        assert!(matches!(
            map.shards[ShardedMap::<u64, Arc<Vec<f64>>>::shard_ix(&7)]
                .read()
                .unwrap()
                .get(&7),
            Some(ShardSlot::Ready(_))
        ));
    }

    #[test]
    fn sharded_map_single_flight_overlapping_keys_exact() {
        const THREADS: usize = 8;
        const KEYS: u64 = 512;
        // 64 Ki total -> 1024 per shard: no eviction, so every key must be computed exactly once.
        let map = Arc::new(ShardedMap::<u64, f64>::new(64 * 1024));
        let calls: Arc<Vec<AtomicUsize>> =
            Arc::new((0..KEYS).map(|_| AtomicUsize::new(0)).collect());
        let barrier = Arc::new(Barrier::new(THREADS));
        no_deadlock({
            let (map, calls) = (map.clone(), calls.clone());
            move || {
                let hs: Vec<_> = (0..THREADS)
                    .map(|t| {
                        let (map, calls, barrier) = (map.clone(), calls.clone(), barrier.clone());
                        std::thread::spawn(move || {
                            barrier.wait();
                            for r in 0..3 {
                                for i in 0..KEYS {
                                    // Different traversal orders per thread -> heavy overlap.
                                    let k = (i * (2 * t as u64 + 1) + r) % KEYS;
                                    let v = map.get_or_insert_with(k, || {
                                        calls[k as usize].fetch_add(1, AtomicOrdering::SeqCst);
                                        std::thread::yield_now();
                                        value_of(k)
                                    });
                                    assert_eq!(v.to_bits(), value_of(k).to_bits(), "ULP drift");
                                }
                            }
                        })
                    })
                    .collect();
                for h in hs {
                    h.join().unwrap();
                }
            }
        });
        for (k, c) in calls.iter().enumerate() {
            assert_eq!(c.load(AtomicOrdering::SeqCst), 1, "key {k} computed more than once");
            assert_eq!(map.get(&(k as u64)).unwrap().to_bits(), value_of(k as u64).to_bits());
        }
    }

    #[test]
    fn sharded_map_eviction_bounds_and_reinsertion() {
        let map = ShardedMap::<u64, f64>::new(0); // per_shard_cap clamps to 64
        let cap = map.per_shard_cap;
        assert_eq!(cap, 64);
        let keys = same_shard_keys(u64::MAX, 4 * cap);
        for &k in &keys {
            let v = map.get_or_insert_with(k, || value_of(k));
            assert_eq!(v.to_bits(), value_of(k).to_bits());
            assert!(shard_len(&map, k) <= cap, "shard exceeded capacity");
        }
        // Mix plain inserts in: the shard must stay bounded.
        for &k in &keys {
            map.insert(k, value_of(k));
            assert!(shard_len(&map, k) <= cap);
        }
        // Evicted keys are recomputed (bit-identically) and re-inserted.
        let recomputed = AtomicUsize::new(0);
        for &k in &keys {
            let v = map.get_or_insert_with(k, || {
                recomputed.fetch_add(1, AtomicOrdering::SeqCst);
                value_of(k)
            });
            assert_eq!(v.to_bits(), value_of(k).to_bits());
            assert_eq!(map.get(&k).unwrap().to_bits(), value_of(k).to_bits());
        }
        assert!(recomputed.load(AtomicOrdering::SeqCst) > 0, "eviction never happened");
    }

    #[test]
    fn sharded_map_eviction_of_inflight_placeholder() {
        let map = Arc::new(ShardedMap::<u64, f64>::new(0));
        let cap = map.per_shard_cap;
        const K: u64 = 1_000_003;
        let (started_tx, started_rx) = mpsc::channel::<()>();
        let (release_tx, release_rx) = mpsc::channel::<()>();
        let owner = {
            let map = map.clone();
            std::thread::spawn(move || {
                map.get_or_insert_with(K, move || {
                    started_tx.send(()).unwrap();
                    release_rx.recv().unwrap();
                    value_of(K)
                })
            })
        };
        started_rx.recv_timeout(WATCHDOG).unwrap();
        // In-flight entries are misses for the non-blocking probe.
        assert!(map.get(&K).is_none());
        // Flood the same shard so the in-flight placeholder is evicted (lock is not held by
        // the computing thread, so this must not block).
        let flood = same_shard_keys(K, 2 * cap);
        for &k in &flood {
            map.insert(k, value_of(k));
        }
        // A new caller after eviction computes independently (cannot wait on a lost slot).
        let second = AtomicUsize::new(0);
        let v2 = map.get_or_insert_with(K, || {
            second.fetch_add(1, AtomicOrdering::SeqCst);
            value_of(K)
        });
        assert_eq!(second.load(AtomicOrdering::SeqCst), 1);
        assert_eq!(v2.to_bits(), value_of(K).to_bits());
        release_tx.send(()).unwrap();
        let v1 = owner.join().unwrap();
        assert_eq!(v1.to_bits(), value_of(K).to_bits());
        assert_eq!(map.get(&K).unwrap().to_bits(), value_of(K).to_bits());
        assert!(shard_len(&map, K) <= cap);

        // Owner's placeholder evicted with nothing re-inserted: owner re-inserts on completion.
        let map = ShardedMap::<u64, f64>::new(0);
        let flood = same_shard_keys(K, cap);
        let v = map.get_or_insert_with(K, || {
            for &k in &flood {
                map.insert(k, value_of(k));
            }
            assert!(map.get(&K).is_none(), "placeholder should have been evicted");
            value_of(K)
        });
        assert_eq!(v.to_bits(), value_of(K).to_bits());
        assert_eq!(map.get(&K).unwrap().to_bits(), value_of(K).to_bits());
        assert!(shard_len(&map, K) <= cap);
    }

    #[test]
    fn sharded_map_reentrant_no_deadlock() {
        no_deadlock(|| {
            let map = ShardedMap::<u64, f64>::new(0);
            const K: u64 = 42;
            let nested = same_shard_keys(K, 3);
            let v = map.get_or_insert_with(K, || {
                // Reads, writes and nested single-flight computes on the SAME shard from inside
                // the closure must not block: no shard lock is held while `f` runs.
                assert!(map.get(&K).is_none());
                map.insert(nested[0], value_of(nested[0]));
                let a = map.get_or_insert_with(nested[1], || {
                    map.get_or_insert_with(nested[2], || value_of(nested[2])) + 1.0
                });
                assert_eq!(a.to_bits(), (value_of(nested[2]) + 1.0).to_bits());
                value_of(K)
            });
            assert_eq!(v.to_bits(), value_of(K).to_bits());
            for &k in &[K, nested[0], nested[2]] {
                assert_eq!(map.get(&k).unwrap().to_bits(), value_of(k).to_bits());
            }
        });
    }

    #[test]
    fn sharded_map_panic_in_compute_no_deadlock() {
        const K: u64 = 9;
        // Single-threaded: a panicking compute leaves the key computable (no poisoned slot,
        // no poisoned shard lock).
        let map = Arc::new(ShardedMap::<u64, f64>::new(4096));
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            map.get_or_insert_with(K, || panic!("sharded_map test: intentional panic"))
        }));
        assert!(r.is_err());
        assert!(map.get(&K).is_none());
        let v = no_deadlock({
            let map = map.clone();
            move || map.get_or_insert_with(K, || value_of(K))
        });
        assert_eq!(v.to_bits(), value_of(K).to_bits());

        // Multi-threaded: a waiter blocked on the owner's in-flight cell takes over the
        // computation when the owner panics, instead of hanging.
        let map = Arc::new(ShardedMap::<u64, f64>::new(4096));
        let (started_tx, started_rx) = mpsc::channel::<()>();
        let (release_tx, release_rx) = mpsc::channel::<()>();
        let owner = {
            let map = map.clone();
            std::thread::spawn(move || {
                map.get_or_insert_with(K, move || {
                    started_tx.send(()).unwrap();
                    release_rx.recv().unwrap();
                    panic!("sharded_map test: intentional owner panic")
                })
            })
        };
        started_rx.recv_timeout(WATCHDOG).unwrap();
        let waiter_calls = Arc::new(AtomicUsize::new(0));
        let waiter = {
            let (map, waiter_calls) = (map.clone(), waiter_calls.clone());
            std::thread::spawn(move || {
                map.get_or_insert_with(K, || {
                    waiter_calls.fetch_add(1, AtomicOrdering::SeqCst);
                    value_of(K)
                })
            })
        };
        // Give the waiter time to reach the in-flight cell, then let the owner panic.
        std::thread::sleep(Duration::from_millis(50));
        release_tx.send(()).unwrap();
        assert!(owner.join().is_err(), "owner should have panicked");
        let v = no_deadlock(move || waiter.join().unwrap());
        assert_eq!(v.to_bits(), value_of(K).to_bits());
        assert_eq!(waiter_calls.load(AtomicOrdering::SeqCst), 1);
        let again = map.get_or_insert_with(K, || unreachable!("value should be resident"));
        assert_eq!(again.to_bits(), value_of(K).to_bits());
    }
}
