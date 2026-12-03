// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ethan Poag. Keenis terrain v7 macro height field (see keenis/LICENSE).
//! Keenis macro height field (terrain v7).
//!
//! A pure, deterministic function of the world seed and a column position that gives the
//! surface height of the overworld and the climate inputs the biome picker sees there. It
//! replaces the large datapack density-function tree that v2-v6 used for the 2D surface.
//!
//! Layout, from large to small:
//! - A continent signal `c` (0 at the shoreline). Its height curve is gentle on both sides of
//!   the shore, so most coasts are low and get beaches.
//! - An uplift: lowland rise and rolling hills, plus broad massifs inland (`mountain`).
//! - Drainage: three levels of streams. At each level, points on a jittered grid each drain
//!   to their lowest neighbour, so streams run downhill and join the level above, down to the
//!   sea. Each stream carves a valley whose floor follows the stream and whose walls get
//!   steeper toward the crest (a concave valley profile). Where two valleys meet, the ridge
//!   between them comes to a sharp crest.
//! - A little rock detail, stronger on high ground.
//!
//! There is no state apart from per-thread caches of grid points; values never depend on the
//! order of calls. The code is original work for this project (MIT), written from general
//! descriptions of drainage-network terrain; it copies no other generator.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::cast_lossless,
    clippy::cast_possible_wrap,
    clippy::float_cmp,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::suboptimal_flops
)]

use std::cell::RefCell;
use std::collections::HashMap as StdHashMap;
use std::hash::{BuildHasherDefault, Hasher};

/// Multiply-rotate hasher for the per-thread caches below: their keys are small integer tuples
/// and are not attacker controlled, so `SipHash`'s cost buys nothing.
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

pub const SEA_LEVEL: f64 = 63.0;

/// Everything the field knows about one column.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Column {
    /// Surface height in blocks.
    pub height: f32,
    /// Biome inputs on the game's scales.
    pub continents: f32,
    pub erosion: f32,
    pub ridges: f32,
    /// 0 in lowlands, 1 in the heart of a massif.
    pub mountain: f32,
    /// 1 on beaches and the near-shore sea floor, 0 elsewhere.
    pub coast: f32,
    /// Distance in blocks to the nearest main (level-0) stream, and that stream's bed height
    /// there. For river carvers.
    pub river_distance: f32,
    pub river_bed: f32,
    /// 0 on a valley floor, 1 on the crest above it.
    pub valley_position: f32,
}

/// The outputs a datapack can read with `{"type": "keenis:field", "channel": "..."}`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[repr(u8)]
pub enum Channel {
    Height = 0,
    Continents = 1,
    Erosion = 2,
    Ridges = 3,
    Mountain = 4,
    Coast = 5,
    ValleyPosition = 6,
}

impl Channel {
    #[must_use]
    pub fn from_name(name: &str) -> Option<Self> {
        Some(match name {
            "height" => Self::Height,
            "continents" => Self::Continents,
            "erosion" => Self::Erosion,
            "ridges" => Self::Ridges,
            "mountain" => Self::Mountain,
            "coast" => Self::Coast,
            "valley_position" => Self::ValleyPosition,
            _ => return None,
        })
    }

    #[must_use]
    pub const fn from_u8(v: u8) -> Self {
        match v {
            0 => Self::Height,
            1 => Self::Continents,
            2 => Self::Erosion,
            3 => Self::Ridges,
            4 => Self::Mountain,
            5 => Self::Coast,
            _ => Self::ValleyPosition,
        }
    }

    /// The range of this channel's values.
    #[must_use]
    pub const fn range(self) -> (f32, f32) {
        match self {
            Self::Height => (-64.0, 2032.0),
            Self::Continents | Self::Erosion | Self::Ridges => (-1.0, 1.0),
            Self::Mountain | Self::Coast | Self::ValleyPosition => (0.0, 1.0),
        }
    }
}

impl Column {
    #[must_use]
    #[inline]
    pub const fn get(&self, channel: Channel) -> f32 {
        match channel {
            Channel::Height => self.height,
            Channel::Continents => self.continents,
            Channel::Erosion => self.erosion,
            Channel::Ridges => self.ridges,
            Channel::Mountain => self.mountain,
            Channel::Coast => self.coast,
            Channel::ValleyPosition => self.valley_position,
        }
    }
}

#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Params {
    pub continent_wavelength: f64,
    pub continent_bias: f64,
    pub mountain_wavelength: f64,
    pub mountain_height: f64,
    pub level_spacing: [f64; 3],
    pub level_width: [f64; 3],
    pub level_depth: [f64; 3],
    pub level_power: [f64; 3],
    pub floor_fraction: f64,
    pub warp: f64,
    pub detail: f64,
    pub crown: f64,
    /// Which part of the field lies under world (0, 0).
    pub origin: (f64, f64),
    /// Mountains fade out inside this ring around spawn (inner, outer radius in blocks).
    pub spawn_hold: (f64, f64),
    /// Shoreline warp at the cove/headland scale: amplitude and wavelength in blocks.
    pub coast_warp: (f64, f64),
    /// Small continent noise (~1.5 km) that makes bays and points along the shore.
    pub coast_detail: f64,
    /// Bend of each stream between grid points, as a fraction of the level spacing.
    pub bend: f64,
    /// Smooth-min radius in blocks where valleys meet each other and the uncarved ground.
    pub blend: f64,
    /// Lower smoothstep edge of the range belts (`belt`, 0.25 in v7.2, 0.75 in v7.3) and of the round
    /// massifs (`blob`, 0.08 in v7.2, 0.32 in v7.3). Raising them narrows the mountain area; the upper edges stay, so
    /// the summits keep their height.
    pub range_edges: (f64, f64),
    /// Rolling hills (v7.3): amplitude in blocks and wavelength in blocks of the swell, and the
    /// amplitude of broad uplands (plateaus that rise from the plains).
    pub hill_amp: f64,
    pub hill_wavelength: f64,
    pub upland_amp: f64,
}

impl Default for Params {
    fn default() -> Self {
        Self {
            continent_wavelength: 14000.0,
            continent_bias: 0.15,
            mountain_wavelength: 8000.0,
            mountain_height: 1450.0,
            level_spacing: [3000.0, 1150.0, 400.0],
            level_width: [1.0, 1.0, 0.8],
            level_depth: [0.72, 0.5, 0.15],
            level_power: [1.3, 1.1, 1.0],
            floor_fraction: 0.2,
            warp: 280.0,
            detail: 1.0,
            crown: 500.0,
            // Re-picked after the terrain re-key (v7.2) by a 1 km-step survey of 80 x 80 km for
            // terrain_seed(42069): spawn on low ground (field 66) about 100 blocks from the sea,
            // ~46% sea within 2.5 km, summits to ~1.6 km 3-4 km out.
            origin: (34816.0, -2048.0),
            spawn_hold: (900.0, 2200.0),
            coast_warp: (260.0, 750.0),
            coast_detail: 0.03,
            bend: 0.08,
            blend: 24.0,
            range_edges: (0.75, 0.32),
            hill_amp: 160.0,
            hill_wavelength: 2600.0,
            upland_amp: 140.0,
        }
    }
}

pub struct KeenisField {
    seed: u64,
    p: Params,
    id: u64,
    /// Opt-in: `sample_column` misses on integer columns also record F9's trace for hydro.
    /// Not a parameter: never hashed and it cannot change any output.
    keep_traces: std::sync::atomic::AtomicBool,
}

#[derive(Clone, Copy)]
struct Node {
    x: f64,
    z: f64,
    /// Height used to route water (the field one level up, at this point).
    elev: f64,
    /// Main-valley floor under this point (for depth scaling).
    base_floor: f64,
}

#[derive(Clone, Copy)]
struct Seg {
    ax: f64,
    az: f64,
    bx: f64,
    bz: f64,
    fa: f64,
    fb: f64,
    oa: u8,
    ob: u8,
}

/// Cache key of a grid point: field id, level, grid i, grid j.
type GridKey = (u64, u8, i32, i32);

thread_local! {
    static NODES: RefCell<HashMap<(u64, u8, i32, i32), Node>> = RefCell::new(HashMap::default());
    static SEGS: RefCell<HashMap<(u64, u8, i32, i32), Seg>> = RefCell::new(HashMap::default());
    static DOWN: RefCell<HashMap<GridKey, Option<(i32, i32)>>> = RefCell::new(HashMap::default());
    static ORDER: RefCell<HashMap<(u64, u8, i32, i32), u8>> = RefCell::new(HashMap::default());
    static COLS: RefCell<HashMap<(u64, i32, i32), Column>> = RefCell::new(HashMap::default());
    static SHORE_GRID: RefCell<HashMap<(u64, i32, i32), f32>> = RefCell::new(HashMap::default());
}

const CACHE_CAP: usize = 400_000;

#[inline]
const fn mix(mut h: u64) -> u64 {
    h ^= h >> 33;
    h = h.wrapping_mul(0xff51_afd7_ed55_8ccd);
    h ^= h >> 33;
    h = h.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
    h ^ (h >> 33)
}

#[inline]
const fn hash2(seed: u64, i: i64, j: i64) -> u64 {
    mix(seed
        ^ mix((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ (j as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F)))
}

#[inline]
fn unit(h: u64) -> f64 {
    (h >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
}

#[inline]
fn smoothstep(x: f64, a: f64, b: f64) -> f64 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Height of the waterline on the shore curve.
const SHORE: f64 = 62.5;
/// Lattice step and search radius (blocks) for the distance to open water behind beaches.
const SHORE_STEP: i32 = 24;
const SHORE_REACH: f64 = 96.0;

/// Polynomial smooth minimum: equal to `a.min(b)` once they differ by `k` or more.
#[inline]
fn smin(a: f64, b: f64, k: f64) -> f64 {
    if k <= 0.0 {
        return a.min(b);
    }
    let h = (k - (a - b).abs()).max(0.0) / k;
    a.min(b) - h * h * k * 0.25
}

#[inline]
fn lerp(t: f64, a: f64, b: f64) -> f64 {
    a + t * (b - a)
}

/// Piecewise-linear curve through `pts` (sorted by x), flat beyond the ends.
fn curve(pts: &[(f64, f64)], x: f64) -> f64 {
    if x <= pts[0].0 {
        return pts[0].1;
    }
    for w in pts.windows(2) {
        if x <= w[1].0 {
            return lerp((x - w[0].0) / (w[1].0 - w[0].0), w[0].1, w[1].1);
        }
    }
    pts[pts.len() - 1].1
}

const GRADIENT_SLOTS: usize = 4096;

thread_local! {
    /// Direct-mapped: the gradient (cos, sin) of a lattice hash. The angle is a function of the
    /// hash alone, so a hit is bit-exact. Neighbouring columns share most lattice points.
    static GRADIENTS: RefCell<Vec<(u64, f64, f64)>> =
        // Empty slot i holds key i^1, whose low 12 bits are never i, so no hash can hit it.
        RefCell::new((0..GRADIENT_SLOTS).map(|i| ((i as u64) ^ 1, 0.0, 0.0)).collect());
}

/// `(cos, sin)` of the lattice angle `unit(h) * TAU`.
#[inline]
fn gradient(h: u64) -> (f64, f64) {
    let slot = (h as usize) & (GRADIENT_SLOTS - 1);
    GRADIENTS.with(|g| {
        let mut g = g.borrow_mut();
        let e = g[slot];
        if e.0 == h {
            return (e.1, e.2);
        }
        let a = unit(h) * std::f64::consts::TAU;
        let (c, s) = (a.cos(), a.sin());
        g[slot] = (h, c, s);
        (c, s)
    })
}

/// Gradient noise, range about -1..1.
fn gnoise(seed: u64, x: f64, z: f64) -> f64 {
    let xi = x.floor();
    let zi = z.floor();
    let (fx, fz) = (x - xi, z - zi);
    let (i, j) = (xi as i64, zi as i64);
    let g = |di: i64, dj: i64, dx: f64, dz: f64| {
        let (cos, sin) = gradient(hash2(seed, i + di, j + dj));
        cos * dx + sin * dz
    };
    let u = fx * fx * fx * (fx * (fx * 6.0 - 15.0) + 10.0);
    let v = fz * fz * fz * (fz * (fz * 6.0 - 15.0) + 10.0);
    let n00 = g(0, 0, fx, fz);
    let n10 = g(1, 0, fx - 1.0, fz);
    let n01 = g(0, 1, fx, fz - 1.0);
    let n11 = g(1, 1, fx - 1.0, fz - 1.0);
    1.45 * lerp(v, lerp(u, n00, n10), lerp(u, n01, n11))
}

/// Fractal sum, normalised to about -1..1. Each octave is rotated so no grid shows.
fn fbm(seed: u64, x: f64, z: f64, wavelength: f64, octaves: u32, gain: f64) -> f64 {
    let (mut sum, mut amp, mut norm) = (0.0, 1.0, 0.0);
    let (mut px, mut pz) = (x / wavelength, z / wavelength);
    for o in 0..octaves {
        sum += amp * gnoise(seed.wrapping_add(o as u64 * 0x632B_E59B), px, pz);
        norm += amp;
        amp *= gain;
        let (c, s) = (0.8, 0.6);
        let (nx, nz) = (c * px - s * pz, s * px + c * pz);
        px = nx * 2.03 + 17.3;
        pz = nz * 2.03 - 9.1;
    }
    sum / norm
}

fn seg_dist(px: f64, pz: f64, s: &Seg) -> (f64, f64) {
    let (dx, dz) = (s.bx - s.ax, s.bz - s.az);
    let len2 = dx * dx + dz * dz;
    let t = if len2 > 0.0 {
        (((px - s.ax) * dx + (pz - s.az) * dz) / len2).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let (cx, cz) = (s.ax + t * dx - px, s.az + t * dz - pz);
    #[allow(
        clippy::imprecise_flops,
        reason = "keeps the measured v7 field bit-identical"
    )]
    let d = (cx * cx + cz * cz).sqrt();
    (d, t)
}

static NEXT_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

/// Where the uplift stands and how the levels above have shaped it, at one point.
#[derive(Clone, Copy)]
struct Shape {
    height: f64,
    uplift: f64,
    floor0: f64,
    dist0: f64,
    mountain: f64,
    c: f64,
}

static SHARED: std::sync::Mutex<Vec<(u64, std::sync::Arc<KeenisField>)>> =
    std::sync::Mutex::new(Vec::new());

impl KeenisField {
    /// The field for a world seed with default parameters, shared by every caller (density
    /// functions, river carvers, tile bakers), so all of them hit the same caches.
    #[must_use]
    pub fn shared(seed: u64) -> std::sync::Arc<Self> {
        let mut v = SHARED
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some((_, f)) = v.iter().find(|(s, _)| *s == seed) {
            return f.clone();
        }
        let f = std::sync::Arc::new(Self::new(seed));
        v.push((seed, f.clone()));
        f
    }

    #[must_use]
    pub fn new(seed: u64) -> Self {
        Self::with_params(seed, Params::default())
    }

    #[must_use]
    pub fn with_params(seed: u64, p: Params) -> Self {
        // Each field gets its own cache namespace, so fields with other seeds or parameters
        // never read each other's points.
        let id = NEXT_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Self {
            seed: mix(seed ^ 0x6B65_656E_6973),
            p,
            id,
            keep_traces: std::sync::atomic::AtomicBool::new(false),
        }
    }

    /// Opt in (or out) of keeping each integer column's trace in a per-thread cache when
    /// `sample_column` misses, so [`crate::hydro::KeenisHydro`] can reuse it instead of re-running
    /// F9's column path. Output is bit-identical either way; default off.
    pub fn keep_traces(&self, on: bool) {
        self.keep_traces
            .store(on, std::sync::atomic::Ordering::Relaxed);
    }

    const fn s(&self, salt: u64) -> u64 {
        mix(self.seed ^ salt.wrapping_mul(0x9E37_79B9_7F4A_7C15))
    }

    /// Surface height in blocks.
    #[must_use]
    #[inline]
    pub fn sample_height(&self, x: f64, z: f64) -> f64 {
        self.sample_column(x, z).height as f64
    }

    /// Height and climate of one column. Cheap after the first call in an area: grid points
    /// are cached per thread.
    #[must_use]
    #[inline]
    pub fn sample_column(&self, x: f64, z: f64) -> Column {
        let key = (self.id, x.floor() as i32, z.floor() as i32);
        if x.fract() == 0.0
            && z.fract() == 0.0
            && let Some(c) = COLS.with(|m| m.borrow().get(&key).copied())
        {
            return c;
        }
        let int_col = x.fract() == 0.0 && z.fract() == 0.0;
        let c = if int_col && self.keep_traces.load(std::sync::atomic::Ordering::Relaxed) {
            let (c, tr) = self.hk_column_traced(x, z);
            hooks::trace_cache_put(self.id, x, z, c, tr);
            c
        } else {
            self.compute_column(x, z)
        };
        if int_col {
            COLS.with(|m| {
                let mut m = m.borrow_mut();
                if m.len() > 65_536 {
                    m.clear();
                }
                m.insert(key, c);
            });
        }
        c
    }

    fn warp(&self, x: f64, z: f64) -> (f64, f64) {
        let w = self.p.warp;
        (
            x + w * fbm(self.s(11), x, z, 2600.0, 3, 0.5),
            z + w * fbm(self.s(12), x, z, 2600.0, 3, 0.5),
        )
    }

    fn spawn_hold(&self, x: f64, z: f64) -> f64 {
        let (x, z) = (x - self.p.origin.0, z - self.p.origin.1);
        #[allow(
            clippy::imprecise_flops,
            reason = "keeps the measured v7 field bit-identical"
        )]
        let r = (x * x + z * z).sqrt();
        smoothstep(r, self.p.spawn_hold.0, self.p.spawn_hold.1)
    }

    fn continent(&self, x: f64, z: f64) -> f64 {
        let wx = x + 900.0 * fbm(self.s(1), x, z, 5000.0, 3, 0.5);
        let wz = z + 900.0 * fbm(self.s(2), x, z, 5000.0, 3, 0.5);
        // A second, smaller warp bends the shoreline into coves and headlands.
        let (cw, cl) = self.p.coast_warp;
        let wx2 = wx + cw * fbm(self.s(13), wx, wz, cl, 2, 0.5);
        let wz2 = wz + cw * fbm(self.s(14), wx, wz, cl, 2, 0.5);
        fbm(self.s(3), wx2, wz2, self.p.continent_wavelength, 5, 0.5) * 1.3
            + self.p.continent_bias
            + self.p.coast_detail * fbm(self.s(15), wx2, wz2, 1500.0, 2, 0.5)
    }

    /// Height of the shore curve for a continent value: gentle shelf and coastal plain.
    fn shore_height(c: f64) -> f64 {
        curve(
            &[
                (-0.5, -34.0),
                (-0.28, 8.0),
                (-0.12, 40.0),
                (-0.035, 55.0),
                (0.0, 62.5),
                (0.025, 68.0),
                (0.1, 82.0),
                (0.3, 120.0),
                (0.6, 170.0),
            ],
            c,
        )
    }

    fn uplift(&self, x: f64, z: f64) -> (f64, f64, f64) {
        let c = self.continent(x, z);
        let inland = smoothstep(c, 0.05, 0.3);
        let hold = self.spawn_hold(x, z);
        // Ranges: long belts along the zero lines of a broad noise, plus a few round massifs.
        let wl = self.p.mountain_wavelength;
        let bx = x + 0.25 * wl * fbm(self.s(8), x, z, wl, 2, 0.5);
        let bz = z + 0.25 * wl * fbm(self.s(9), x, z, wl, 2, 0.5);
        let belt = 1.0 - fbm(self.s(4), bx, bz, 2.2 * wl, 3, 0.45).abs() * 3.2;
        let blob = fbm(self.s(10), x, z, wl, 3, 0.5);
        let core = smoothstep(belt, self.p.range_edges.0, 0.8).max(smoothstep(
            blob,
            self.p.range_edges.1,
            0.38,
        ));
        let m = core * inland * hold;
        let foot = smoothstep(belt, -0.3, 0.4).max(smoothstep(blob, -0.1, 0.2)) * inland * hold;
        let body = 0.75 + 0.25 * fbm(self.s(5), x, z, 3400.0, 3, 0.5);
        let rolling = 0.55 + 0.45 * fbm(self.s(7), x, z, 1100.0, 3, 0.5);
        let hills = smoothstep(c, 0.015, 0.2)
            * (30.0 + 25.0 * fbm(self.s(6), x, z, 6000.0, 2, 0.5) + 190.0 * foot)
            * rolling;
        // The cores of the biggest ranges rise further, to snowy summits.
        let crown = self.p.crown * (m * m * m) * smoothstep(body, 0.7, 0.95);
        // Rolling hills: a broad swell (about a wavelength between crests), present in some
        // regions and absent in others, and uplands: plateaus that rise from the plains.
        let hill_mask = smoothstep(fbm(self.s(30), x, z, 7000.0, 2, 0.5), 0.08, 0.4);
        let swell = 0.5 + 0.5 * fbm(self.s(31), x, z, self.p.hill_wavelength, 3, 0.45);
        let upland = smoothstep(fbm(self.s(32), x, z, 9000.0, 2, 0.5), 0.12, 0.3);
        let rolling_hills = (self.p.hill_amp * hill_mask * swell * smoothstep(c, 0.03, 0.25)
            + self.p.upland_amp * upland * smoothstep(c, 0.1, 0.4))
            * hold;
        let u = Self::shore_height(c)
            + (hills.max(0.0) + rolling_hills) * (1.0 - m)
            + m * self.p.mountain_height * body
            + crown;
        (u, m, c)
    }

    fn node(&self, level: u8, i: i32, j: i32) -> Node {
        let key = (self.id, level, i, j);
        if let Some(n) = NODES.with(|m| m.borrow().get(&key).copied()) {
            return n;
        }
        let sp = self.p.level_spacing[level as usize];
        let h = hash2(self.s(100 + level as u64), i as i64, j as i64);
        let x = (i as f64 + 0.1 + 0.8 * unit(h)) * sp;
        let z = (j as f64 + 0.1 + 0.8 * unit(mix(h))) * sp;
        let n = if level == 0 {
            let (u, _, _) = self.uplift(x, z);
            Node {
                x,
                z,
                elev: u,
                base_floor: SEA_LEVEL,
            }
        } else {
            let s = self.shape(x, z, level);
            Node {
                x,
                z,
                elev: s.height,
                base_floor: s.floor0,
            }
        };
        NODES.with(|m| {
            let mut m = m.borrow_mut();
            if m.len() > CACHE_CAP {
                m.clear();
            }
            m.insert(key, n);
        });
        n
    }

    /// Where water from grid point (i, j) goes: the neighbour with the steepest drop, or
    /// `None` at a sink.
    fn down(&self, level: u8, i: i32, j: i32) -> Option<(i32, i32)> {
        let key = (self.id, level, i, j);
        if let Some(d) = DOWN.with(|m| m.borrow().get(&key).copied()) {
            return d;
        }
        let a = self.node(level, i, j);
        let sp = self.p.level_spacing[level as usize];
        let (mut best, mut best_drop) = (None, 0.0);
        for dj in -1..=1 {
            for di in -1..=1 {
                if di == 0 && dj == 0 {
                    continue;
                }
                let n = self.node(level, i + di, j + dj);
                #[allow(
                    clippy::imprecise_flops,
                    reason = "keeps the measured v7 field bit-identical"
                )]
                let d = ((n.x - a.x).powi(2) + (n.z - a.z).powi(2)).sqrt();
                let drop = (a.elev - n.elev) / d * sp;
                if drop > best_drop {
                    best_drop = drop;
                    best = Some((i + di, j + dj));
                }
            }
        }
        DOWN.with(|m| {
            let mut m = m.borrow_mut();
            if m.len() > CACHE_CAP {
                m.clear();
            }
            m.insert(key, best);
        });
        best
    }

    /// Stream order of a grid point, 0 (a valley head) to 3: one more than the largest stream
    /// flowing into it, looking at most three steps upstream.
    fn order(&self, level: u8, i: i32, j: i32, depth: u8) -> u8 {
        if depth == 0 {
            return 1;
        }
        let key = (self.id, level, i, j);
        if depth == 3
            && let Some(o) = ORDER.with(|m| m.borrow().get(&key).copied())
        {
            return o;
        }
        let mut o = 0u8;
        let mut inflow = 0;
        for dj in -1..=1 {
            for di in -1..=1 {
                if (di != 0 || dj != 0) && self.down(level, i + di, j + dj) == Some((i, j)) {
                    inflow += 1;
                    o = o.max(1 + self.order(level, i + di, j + dj, depth - 1));
                }
            }
        }
        if inflow >= 2 {
            o += 1; // two streams joining make a bigger one
        }
        let o = o.min(3);
        if depth == 3 {
            ORDER.with(|m| {
                let mut m = m.borrow_mut();
                if m.len() > CACHE_CAP {
                    m.clear();
                }
                m.insert(key, o);
            });
        }
        o
    }

    /// Stream bed height at a grid point: shallow at valley heads, down to the level's full
    /// floor for big streams.
    fn bed(&self, level: u8, n: &Node, order: u8) -> f64 {
        let full = if level == 0 {
            SEA_LEVEL
                + (n.elev - SEA_LEVEL).max(0.0) * self.p.floor_fraction
                + (n.elev - SEA_LEVEL).min(0.0)
        } else {
            n.elev - self.p.level_depth[level as usize] * (n.elev - n.base_floor).max(0.0)
        };
        let k = [0.45, 0.75, 0.92, 1.0][order as usize];
        n.elev - k * (n.elev - full)
    }

    /// The stream from grid point (i, j) to where its water goes.
    fn seg(&self, level: u8, i: i32, j: i32) -> Seg {
        let key = (self.id, level, i, j);
        if let Some(s) = SEGS.with(|m| m.borrow().get(&key).copied()) {
            return s;
        }
        let a = self.node(level, i, j);
        let s = match self.down(level, i, j) {
            None => Seg {
                ax: a.x,
                az: a.z,
                bx: a.x,
                bz: a.z,
                fa: a.elev,
                fb: a.elev,
                oa: 0,
                ob: 0,
            },
            Some((bi, bj)) => {
                let b = self.node(level, bi, bj);
                let (oa, ob) = (self.order(level, i, j, 3), self.order(level, bi, bj, 3));
                let fa = self.bed(level, &a, oa);
                let fb = self.bed(level, &b, ob).min(fa);
                Seg {
                    ax: a.x,
                    az: a.z,
                    bx: b.x,
                    bz: b.z,
                    fa,
                    fb,
                    oa,
                    ob,
                }
            }
        };
        SEGS.with(|m| {
            let mut m = m.borrow_mut();
            if m.len() > CACHE_CAP {
                m.clear();
            }
            m.insert(key, s);
        });
        s
    }

    /// Carve one level into `h` at (x, z): every stream nearby cuts its own valley and the
    /// lowest cut wins, so the surface stays continuous and ridges form where two valleys meet.
    /// Returns the new height, and the distance to and bed height of the nearest stream.
    fn carve(&self, level: u8, x: f64, z: f64, h: f64) -> (f64, f64, f64) {
        let l = level as usize;
        let sp = self.p.level_spacing[l];
        // Bend the streams: each level samples its grid through its own gentle warp.
        let a = 0.22 * sp;
        let x = x + a * gnoise(self.s(40 + level as u64), x / (1.3 * sp), z / (1.3 * sp));
        let z = z + a * gnoise(self.s(50 + level as u64), x / (1.3 * sp), z / (1.3 * sp));
        // A finer bend, so a stream is not a straight line between two grid points.
        let b = self.p.bend * sp;
        let x = x + b * gnoise(self.s(60 + level as u64), x / (0.4 * sp), z / (0.4 * sp));
        let z = z + b * gnoise(self.s(70 + level as u64), x / (0.4 * sp), z / (0.4 * sp));
        let k = self.p.blend;
        let (ci, cj) = ((x / sp).floor() as i32, (z / sp).floor() as i32);
        let w = self.p.level_width[l] * sp;
        let flat = 0.04 * w;
        let (mut out, mut bd, mut bf) = (h, f64::MAX, h);
        for dj in -2..=2 {
            for di in -2..=2 {
                let s = self.seg(level, ci + di, cj + dj);
                if s.ax == s.bx && s.az == s.bz {
                    continue; // a sink: no stream leaves it
                }
                let (d, t) = seg_dist(x, z, &s);
                let bed = lerp(t, s.fa, s.fb);
                if d < bd {
                    bd = d;
                    bf = bed;
                }
                // Wider valleys for bigger streams; valley heads narrow to a point.
                let head = 1.0;
                let ow = w * (0.55 + 0.15 * lerp(t, s.oa as f64, s.ob as f64)) * head;
                if bed < h && d < ow {
                    let t = ((d - flat) / (ow - flat)).clamp(0.0, 1.0);
                    // The wall eases up to `k` above the ground at the valley's edge, so the
                    // smooth-min below meets the uncarved ground without a crease.
                    // Shallow valleys blend less, so they don't leave a groove of their own.
                    let kk = k.min(0.5 * (h - bed));
                    let cut = bed
                        + (h - bed) * t.powf(self.p.level_power[l])
                        + kk * smoothstep(t, 0.75, 1.0);
                    out = smin(out, cut, kk);
                }
            }
        }
        (out, bd, bf)
    }

    /// Carve the levels above `upto` (exclusive) into the uplift, in warped coordinates.
    fn shape(&self, x: f64, z: f64, upto: u8) -> Shape {
        let (u, m, c) = self.uplift(x, z);
        let mut h = u;
        let (mut floor0, mut dist0) = (u, f64::MAX);
        for level in 0..upto {
            let (nh, d, bed) = self.carve(level, x, z, h);
            if level == 0 {
                floor0 = bed.min(u);
                dist0 = d;
            }
            h = nh;
        }
        Shape {
            height: h,
            uplift: u,
            floor0,
            dist0,
            mountain: m,
            c,
        }
    }

    /// Carved shape and final height at a field position (already offset by the origin).
    fn surface(&self, x: f64, z: f64) -> (Shape, f64) {
        let (wx, wz) = self.warp(x, z);
        let s = self.shape(wx, wz, 3);
        let above = (s.height - SEA_LEVEL).max(0.0);
        let rock = self.p.detail * (0.3 + 0.7 * s.mountain) * (above / 400.0).min(1.0);
        let h = s.height + rock * fbm(self.s(20), x, z, 150.0, 3, 0.45);
        (s, h)
    }

    /// Height at a point of a coarse lattice (field coordinates), cached per thread.
    fn shore_grid_height(&self, i: i32, j: i32) -> f64 {
        let key = (self.id, i, j);
        if let Some(h) = SHORE_GRID.with(|m| m.borrow().get(&key).copied()) {
            return f64::from(h);
        }
        let step = f64::from(SHORE_STEP);
        let h = self.surface(f64::from(i) * step, f64::from(j) * step).1;
        SHORE_GRID.with(|m| {
            let mut m = m.borrow_mut();
            if m.len() > CACHE_CAP {
                m.clear();
            }
            m.insert(key, h as f32);
        });
        h
    }

    /// Distance to the nearest open water on the coarse lattice, up to `SHORE_REACH` blocks.
    fn water_distance(&self, x: f64, z: f64) -> f64 {
        let step = f64::from(SHORE_STEP);
        let (ci, cj) = ((x / step).round() as i32, (z / step).round() as i32);
        let r = (SHORE_REACH / step).ceil() as i32;
        let mut best = SHORE_REACH;
        for i in ci - r..=ci + r {
            for j in cj - r..=cj + r {
                let (dx, dz) = (f64::from(i) * step - x, f64::from(j) * step - z);
                #[allow(clippy::imprecise_flops, reason = "plain distance, no overflow risk")]
                let d = (dx * dx + dz * dz).sqrt();
                if d < best && self.shore_grid_height(i, j) < SHORE - 0.5 {
                    best = d;
                }
            }
        }
        best
    }

    fn compute_column(&self, x: f64, z: f64) -> Column {
        let (x, z) = (x + self.p.origin.0, z + self.p.origin.1);
        let (s, h) = self.surface(x, z);
        let rel = ((h - s.floor0) / (s.uplift - s.floor0).max(1.0)).clamp(0.0, 1.0);
        let c = s.c;
        let continents = curve(
            &[
                (-0.45, -0.75),
                (-0.12, -0.3),
                (-0.02, -0.2),
                (0.0, -0.175),
                (0.013, -0.11),
                (0.1, 0.0),
                (0.3, 0.3),
                (0.6, 0.6),
            ],
            c,
        );
        // Carved bays and coves below sea level read as ocean too, deepening with the water;
        // the last couple of blocks of shallows are beach, so the sand meets the water.
        let continents = if h < SHORE {
            continents.min(curve(
                &[
                    (0.0, -0.7),
                    (25.0, -0.5),
                    (40.0, -0.38),
                    (55.0, -0.24),
                    (59.5, -0.2),
                    (SHORE, -0.185),
                ],
                h,
            ))
        } else {
            // Dry land is coast (beach) only within a few tens of blocks of the water
            // and below y 72, so flat coastal plains do not turn into wide sand flats.
            let inland = continents.max(-0.1);
            if h < 72.0 {
                let width = 50.0 + 40.0 * fbm(self.s(23), x, z, 400.0, 2, 0.5).clamp(-1.0, 1.0);
                let d = self.water_distance(x, z) / width.max(15.0);
                let lift = smoothstep(h, 66.0, 72.0);
                inland.min(curve(
                    &[(0.0, -0.185), (0.8, -0.13), (1.0, -0.1)],
                    d.max(lift),
                ))
            } else {
                inland
            }
        };
        let high = smoothstep(h, 250.0, 1100.0);
        let erosion =
            (0.42 - 1.25 * high * (0.35 + 0.65 * rel) - 0.25 * s.mountain).clamp(-1.0, 1.0);
        // Patches of exposed foothills read as windswept (erosion band 0.45..0.55).
        let wind = smoothstep(h, 140.0, 260.0)
            * (1.0 - smoothstep(h, 600.0, 760.0))
            * (1.0 - smoothstep(s.mountain, 0.5, 0.8))
            * smoothstep(fbm(self.s(22), x, z, 4500.0, 2, 0.5), 0.0, 0.08);
        let erosion = erosion + (0.5 - erosion) * wind;
        // Regional variety (v7.3): low wet flats go to the flat end of the erosion scale (swamps
        // and, where hot, mangroves), and some rolling uplands to the eroded-hills end (where it
        // is hot and dry that reads as badlands). Both stay out of the mountains.
        let calm = 1.0 - smoothstep(s.mountain, 0.0, 0.2);
        let swamp = smoothstep(fbm(self.s(24), x, z, 3600.0, 2, 0.5), 0.08, 0.26)
            * (1.0 - smoothstep(h, 72.0, 100.0))
            * calm;
        let erosion = erosion + (0.72 - erosion) * swamp;
        let mesa = smoothstep(fbm(self.s(25), x, z, 4200.0, 2, 0.5), -0.08, 0.12)
            * smoothstep(h, 90.0, 130.0)
            * (1.0 - smoothstep(h, 420.0, 520.0))
            * (1.0 - wind)
            * calm;
        let erosion = erosion + (-0.05 - erosion) * mesa;
        // Windswept biomes sit inland, so those patches count as mid-inland.
        let continents = continents.max(continents + (0.12 - continents) * wind);
        // Peaks and valleys; windswept patches sit in the mid/high slice like real exposed hills.
        let pv = -0.75 + 1.7 * rel * (0.3 + 0.7 * high.max(s.mountain));
        let pv = pv.max(pv + (0.05 + 0.4 * rel - pv) * wind);
        let sign = if fbm(self.s(21), x, z, 3000.0, 2, 0.5) < 0.0 {
            -1.0
        } else {
            1.0
        };
        let ridges = sign * (1.0 + pv) / 3.0;
        let coast = if c >= 0.0 {
            1.0 - smoothstep(c, 0.03, 0.08)
        } else {
            1.0 - smoothstep(-c, 0.08, 0.14)
        };
        Column {
            height: h as f32,
            continents: continents as f32,
            erosion: erosion as f32,
            ridges: ridges as f32,
            mountain: s.mountain as f32,
            coast: coast as f32,
            river_distance: s.dist0 as f32,
            river_bed: s.floor0.min(h) as f32,
            valley_position: rel as f32,
        }
    }
}

pub(crate) mod hooks;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_gradient_cache_returns_each_hash_its_own_angle() {
        // Two hashes in one slot evict each other but never swap values.
        let (a, b) = (
            0x1234_5678_9abc_def0_u64,
            0x0fed_cba9_8765_4000_u64 | (0xdef0 & 4095),
        );
        assert_eq!(a as usize & 4095, b as usize & 4095);
        let exact = |h: u64| {
            let t = unit(h) * std::f64::consts::TAU;
            (t.cos().to_bits(), t.sin().to_bits())
        };
        for h in [a, b, a, a, b] {
            let (c, s) = gradient(h);
            assert_eq!((c.to_bits(), s.to_bits()), exact(h));
        }
        // Cold cache: hashes that equal an empty slot's old or naive key must still miss.
        std::thread::spawn(move || {
            for h in [u64::MAX, 0, 1, 4095, 4094] {
                let (c, s) = gradient(h);
                assert_eq!((c.to_bits(), s.to_bits()), exact(h), "hash {h}");
            }
        })
        .join()
        .unwrap();
    }

    #[test]
    fn field_is_deterministic_and_bounded() {
        let a = KeenisField::new(42069);
        let b = KeenisField::new(42069);
        for i in 0..200 {
            let (x, z) = (i as f64 * 137.0 - 9000.0, i as f64 * -91.0 + 4000.0);
            let (ca, cb) = (a.sample_column(x, z), b.sample_column(x, z));
            assert_eq!(ca, cb);
            assert!(ca.height > -64.0 && ca.height < 2000.0, "{ca:?}");
            assert!((-1.0..=1.0).contains(&ca.erosion));
        }
    }

    #[test]
    fn streams_run_downhill_under_the_surface() {
        let f = KeenisField::new(42069);
        let mut land = 0;
        for i in 0..400 {
            let (x, z) = (
                f64::from(i % 20) * 397.0 - 4000.0,
                f64::from(i / 20) * 411.0 - 4000.0,
            );
            let c = f.sample_column(x, z);
            assert!(c.river_bed <= c.height + 3.0, "bed above ground: {c:?}");
            assert!(c.river_distance >= 0.0 && (0.0..=1.0).contains(&c.valley_position));
            land += i32::from(c.height > 63.0);
        }
        assert!(land > 40, "too little land near spawn: {land}");
    }
}
