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
    /// Mountain forms (formula 11, `docs/MOUNTAINS.md`): wavelength (blocks) of the two selector
    /// noises and the sharpness (power) of the six-way blend between forms.
    pub form_wavelength: f64,
    pub form_power: f64,
    /// Arete ranges: amplitude of the ridged multiplier and its wavelength (blocks).
    pub form_arete: (f64, f64),
    /// Horn peaks: power of the relief profile and its scale.
    pub form_horn: (f64, f64),
    /// Mesas: relief where the rim starts and ends, plateau level, plateau rise to the core.
    pub form_mesa: [f64; 4],
    /// Terraces: number of steps over the relief and the slope share of a tread.
    pub form_terrace: (f64, f64),
    /// Badlands: depth of the dissection (share of the relief) and its wavelength (blocks).
    pub form_badlands: (f64, f64),
    /// Relief band (`q`) over which the forms fade in from the rounded relief.
    pub form_fade: (f64, f64),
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
            form_wavelength: 9000.0,
            form_power: 4.0,
            form_arete: (0.42, 1400.0),
            form_horn: (1.35, 1.08),
            form_mesa: [0.18, 0.48, 0.48, 0.36],
            form_terrace: (5.0, 0.35),
            form_badlands: (0.28, 700.0),
            form_fade: (0.05, 0.3),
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
    /// Shared 64-shard `16b`-stride Catmull-Rom macro tiles in origin-offset `(ox, oz)` space.
    world_cache: macro_tile::ShardedFieldCache<macro_tile::MacroWorldTile>,
    /// Shared 64-shard `16b`-stride Catmull-Rom macro tiles in warped shape `(wx, wz)` space.
    shape_cache: macro_tile::ShardedFieldCache<macro_tile::MacroShapeTile>,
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
pub(crate) struct Seg {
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

/// Direct-mapped column cache: 256×256 wrap, ~3.5 MiB per thread (lazily allocated).
const COL_SLOTS: usize = 65_536;

#[derive(Clone, Copy)]
struct ColSlot {
    id: u64,
    xi: i32,
    zi: i32,
    col: Column,
}

/// Precomputed segment bounding box + max valley half-width for fast AABB culling in `carve`.
#[derive(Clone, Copy)]
pub(super) struct PreSeg {
    pub(super) seg: Seg,
    pub(super) min_x: f64,
    pub(super) max_x: f64,
    pub(super) min_z: f64,
    pub(super) max_z: f64,
    pub(super) ow_max: f64,
    pub(super) min_bed: f64,
}

impl PreSeg {
    pub(super) const EMPTY: Self = Self {
        seg: Seg {
            ax: 0.0,
            az: 0.0,
            bx: 0.0,
            bz: 0.0,
            fa: 0.0,
            fb: 0.0,
            oa: 0,
            ob: 0,
        },
        min_x: 0.0,
        max_x: 0.0,
        min_z: 0.0,
        max_z: 0.0,
        ow_max: 0.0,
        min_bed: 0.0,
    };
}

/// 5x5 window of F9 streams around one grid cell of one level, used by `carve` to avoid 25
/// `SEGS` HashMap lookups per level per column. Non-sink segments are compacted into `pre[..n_pre]`
/// with precomputed AABBs and `ow_max` for fast culling.
#[derive(Clone, Copy)]
struct CarveWin {
    id: u64,
    ci: i32,
    cj: i32,
    segs: [Seg; 25],
    pre: [PreSeg; 25],
    n_pre: usize,
}

/// Direct-mapped cache of cell-local cirque uphill vectors `(ux, uz, slope_ok)` keyed by
/// `(field_id, gi, gj)`. Strictly a pure function of cell coordinates so results are bit-exact
/// and seam-free while avoiding repeated 4-tap finite-difference `macro_mountain_core` calls.
const CIRQUE_GRAD_SLOTS: usize = 256;

#[derive(Clone, Copy)]
struct CirqueGradSlot {
    id: u64,
    gi: i64,
    gj: i64,
    ux: f64,
    uz: f64,
    slope_ok: f64,
}

thread_local! {
    static NODES: RefCell<HashMap<(u64, u8, i32, i32), Node>> = RefCell::new(HashMap::default());
    static SEGS: RefCell<HashMap<(u64, u8, i32, i32), Seg>> = RefCell::new(HashMap::default());
    static DOWN: RefCell<HashMap<GridKey, Option<(i32, i32)>>> = RefCell::new(HashMap::default());
    static ORDER: RefCell<HashMap<(u64, u8, i32, i32), u8>> = RefCell::new(HashMap::default());
    static COLS: RefCell<Vec<ColSlot>> = const { RefCell::new(Vec::new()) };
    static SHORE_GRID: RefCell<HashMap<(u64, i32, i32), f32>> = RefCell::new(HashMap::default());
    static WIN_F9: RefCell<[Option<CarveWin>; 3]> = const { RefCell::new([None, None, None]) };
    static CIRQUE_GRAD: RefCell<[CirqueGradSlot; CIRQUE_GRAD_SLOTS]> = const {
        RefCell::new([CirqueGradSlot {
            id: 0,
            gi: 0,
            gj: 0,
            ux: 0.0,
            uz: 0.0,
            slope_ok: 0.0,
        }; CIRQUE_GRAD_SLOTS])
    };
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

/// Bounded smooth maximum for `[0, 1]` masks: blends creases where two masks meet while
/// preserving exact `0.0` outside both masks and staying strictly `<= 1.0`.
#[inline]
fn smax_unit(a: f64, b: f64, k: f64) -> f64 {
    let kk = k.min(a.min(b)).min(1.0 - a.max(b)).max(0.0);
    -smin(-a, -b, kk)
}

/// Bounded smooth maximum for non-negative heights: blends overlapping peaks smoothly while
/// preserving exact `0.0` when either operand is `0.0` so compact-support features never jump.
#[inline]
fn smax_pos(a: f64, b: f64, k: f64) -> f64 {
    let kk = k.min(a.min(b)).max(0.0);
    -smin(-a, -b, kk)
}

/// C1-smooth marine terrace bench at elevation `y0` with half-height `hw` and flattening `s`.
/// Strictly monotonic for `s < 1.0`, vanishing with zero value and derivative at `|h - y0| >= hw`.
#[inline]
fn terrace_delta(h: f64, y0: f64, hw: f64, s: f64) -> f64 {
    let q = (h - y0) / hw;
    if q.abs() >= 1.0 {
        return 0.0;
    }
    let v = 1.0 - q * q;
    -s * hw * q * v * v
}

/// Smooth hyperbolic ridge term `1 - sqrt(n^2 + eps)` clamped to `[0, 1]`: replaces the
/// non-differentiable V-cusp `1 - |n|` with a finite-curvature rocky crest / ravine floor.
#[inline]
fn smooth_ridge(n: f64, eps: f64) -> f64 {
    (1.0 - (n * n + eps).sqrt()).max(0.0)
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

/// Compile-time Fritsch-Carlson PCHIP tangents (zero at endpoints), bit-identical to the
/// runtime `tangent` closure in `smooth_curve`.
const fn pchip_tangents<const N: usize>(pts: &[(f64, f64); N]) -> [f64; N] {
    let mut m = [0.0; N];
    let mut k = 1;
    while k + 1 < N {
        let hl = pts[k].0 - pts[k - 1].0;
        let hr = pts[k + 1].0 - pts[k].0;
        let dl = (pts[k].1 - pts[k - 1].1) / hl;
        let dr = (pts[k + 1].1 - pts[k].1) / hr;
        if dl * dr <= 0.0 {
            m[k] = 0.0;
        } else {
            let w1 = 2.0 * hr + hl;
            let w2 = hr + 2.0 * hl;
            m[k] = (w1 + w2) / (w1 / dl + w2 / dr);
        }
        k += 1;
    }
    m
}

const SHORE_PTS: [(f64, f64); 11] = [
    (-0.50, -34.0),
    (-0.28, 8.0),
    (-0.14, 38.0),
    (-0.06, 55.0),
    (-0.025, 59.8),
    (0.00, 62.5),
    (0.025, 65.8),
    (0.065, 73.5),
    (0.14, 88.5),
    (0.30, 120.0),
    (0.60, 170.0),
];

const SHORE_TANGENTS: [f64; 11] = pchip_tangents(&SHORE_PTS);

/// C1-smooth monotone cubic Hermite (Fritsch-Carlson PCHIP) curve through `pts` (sorted by x),
/// flat with zero tangent beyond the ends. Eliminates piecewise-linear coastal creases while
/// guaranteeing strict monotonicity and zero overshoot.
#[cfg(test)]
fn smooth_curve(pts: &[(f64, f64)], x: f64) -> f64 {
    let n = pts.len();
    if x <= pts[0].0 {
        return pts[0].1;
    }
    if x >= pts[n - 1].0 {
        return pts[n - 1].1;
    }
    let mut i = 0;
    while i + 2 < n && x > pts[i + 1].0 {
        i += 1;
    }
    let tangent = |k: usize| -> f64 {
        if k == 0 || k + 1 >= n {
            return 0.0;
        }
        let hl = pts[k].0 - pts[k - 1].0;
        let hr = pts[k + 1].0 - pts[k].0;
        let dl = (pts[k].1 - pts[k - 1].1) / hl;
        let dr = (pts[k + 1].1 - pts[k].1) / hr;
        if dl * dr <= 0.0 {
            0.0
        } else {
            let w1 = 2.0 * hr + hl;
            let w2 = hr + 2.0 * hl;
            (w1 + w2) / (w1 / dl + w2 / dr)
        }
    };
    let h = pts[i + 1].0 - pts[i].0;
    let t = (x - pts[i].0) / h;
    let t2 = t * t;
    let t3 = t2 * t;
    let m0 = tangent(i);
    let m1 = tangent(i + 1);
    (2.0 * t3 - 3.0 * t2 + 1.0) * pts[i].1
        + (t3 - 2.0 * t2 + t) * h * m0
        + (-2.0 * t3 + 3.0 * t2) * pts[i + 1].1
        + (t3 - t2) * h * m1
}

const GRADIENT_SLOTS: usize = 32_768;

thread_local! {
    /// Direct-mapped: the gradient (cos, sin) of a lattice hash. The angle is a function of the
    /// hash alone, so a hit is bit-exact. Neighbouring columns share most lattice points.
    static GRADIENTS: RefCell<Vec<(u64, f64, f64)>> =
        // Empty slot i holds key i^1, whose low 15 bits are never i, so no hash can hit it.
        RefCell::new((0..GRADIENT_SLOTS).map(|i| ((i as u64) ^ 1, 0.0, 0.0)).collect());
}

/// `(cos, sin)` of the lattice angle `unit(h) * TAU`, using a caller-borrowed cache slice.
#[inline(always)]
fn gradient_in(g: &mut [(u64, f64, f64)], h: u64) -> (f64, f64) {
    let slot = (h as usize) & (GRADIENT_SLOTS - 1);
    // SAFETY: callers always pass the `GRADIENT_SLOTS`-length `GRADIENTS` table.
    let e = unsafe { g.get_unchecked_mut(slot) };
    if e.0 == h {
        return (e.1, e.2);
    }
    let a = unit(h) * std::f64::consts::TAU;
    let (c, s) = (a.cos(), a.sin());
    *e = (h, c, s);
    (c, s)
}

/// `(cos, sin)` of the lattice angle `unit(h) * TAU`.
#[cfg(test)]
#[inline]
fn gradient(h: u64) -> (f64, f64) {
    GRADIENTS.with(|g| {
        let mut g = g.borrow_mut();
        gradient_in(&mut g, h)
    })
}

/// Gradient noise using a caller-borrowed `GRADIENTS` slice (avoids 4 TLS+RefCell borrows/call).
#[inline]
fn gnoise_in(g: &mut [(u64, f64, f64)], seed: u64, x: f64, z: f64) -> f64 {
    let xi = x.floor();
    let zi = z.floor();
    let (fx, fz) = (x - xi, z - zi);
    let (i, j) = (xi as i64, zi as i64);
    let hi0 = (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    let hi1 = (i.wrapping_add(1) as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    let hj0 = (j as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F);
    let hj1 = (j.wrapping_add(1) as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F);
    let h00 = mix(seed ^ mix(hi0 ^ hj0));
    let h10 = mix(seed ^ mix(hi1 ^ hj0));
    let h01 = mix(seed ^ mix(hi0 ^ hj1));
    let h11 = mix(seed ^ mix(hi1 ^ hj1));
    let (c00, s00) = gradient_in(g, h00);
    let (c10, s10) = gradient_in(g, h10);
    let (c01, s01) = gradient_in(g, h01);
    let (c11, s11) = gradient_in(g, h11);
    let u = fx * fx * fx * (fx * (fx * 6.0 - 15.0) + 10.0);
    let v = fz * fz * fz * (fz * (fz * 6.0 - 15.0) + 10.0);
    let n00 = c00 * fx + s00 * fz;
    let n10 = c10 * (fx - 1.0) + s10 * fz;
    let n01 = c01 * fx + s01 * (fz - 1.0);
    let n11 = c11 * (fx - 1.0) + s11 * (fz - 1.0);
    1.45 * lerp(v, lerp(u, n00, n10), lerp(u, n01, n11))
}

/// Gradient noise, range about -1..1.
#[inline]
fn gnoise(seed: u64, x: f64, z: f64) -> f64 {
    GRADIENTS.with(|g| {
        let mut g = g.borrow_mut();
        debug_assert_eq!(g.len(), GRADIENT_SLOTS);
        gnoise_in(&mut g, seed, x, z)
    })
}

/// Fractal sum using a caller-borrowed `GRADIENTS` slice, skipping trailing rotation on the last octave.
#[inline]
fn fbm_in(
    g: &mut [(u64, f64, f64)],
    seed: u64,
    x: f64,
    z: f64,
    wavelength: f64,
    octaves: u32,
    gain: f64,
) -> f64 {
    let (mut sum, mut amp, mut norm) = (0.0, 1.0, 0.0);
    let (mut px, mut pz) = (x / wavelength, z / wavelength);
    for o in 0..octaves {
        sum += amp * gnoise_in(g, seed.wrapping_add(o as u64 * 0x632B_E59B), px, pz);
        norm += amp;
        if o + 1 < octaves {
            amp *= gain;
            let (c, s) = (0.8, 0.6);
            let (nx, nz) = (c * px - s * pz, s * px + c * pz);
            px = nx * 2.03 + 17.3;
            pz = nz * 2.03 - 9.1;
        }
    }
    sum / norm
}

/// Fractal sum, normalised to about -1..1. Each octave is rotated so no grid shows.
fn fbm(seed: u64, x: f64, z: f64, wavelength: f64, octaves: u32, gain: f64) -> f64 {
    GRADIENTS.with(|g| {
        let mut g = g.borrow_mut();
        debug_assert_eq!(g.len(), GRADIENT_SLOTS);
        fbm_in(&mut g, seed, x, z, wavelength, octaves, gain)
    })
}

/// Squared distance and parameter `t` from `(px, pz)` to segment `s`.
/// Preserves the exact `(cx * cx + cz * cz)` operation order of [`seg_dist`].
#[inline]
fn seg_dist_sq(px: f64, pz: f64, s: &Seg) -> (f64, f64) {
    let (dx, dz) = (s.bx - s.ax, s.bz - s.az);
    let len2 = dx * dx + dz * dz;
    let t = if len2 > 0.0 {
        (((px - s.ax) * dx + (pz - s.az) * dz) / len2).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let (cx, cz) = (s.ax + t * dx - px, s.az + t * dz - pz);
    (cx * cx + cz * cz, t)
}

#[cfg(test)]
#[inline]
fn seg_dist(px: f64, pz: f64, s: &Seg) -> (f64, f64) {
    let (d2, t) = seg_dist_sq(px, pz, s);
    #[allow(
        clippy::imprecise_flops,
        reason = "keeps the measured v7 field bit-identical"
    )]
    let d = d2.sqrt();
    (d, t)
}

static NEXT_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

/// Where the uplift stands and how the levels above have shaped it, at one point.
#[derive(Clone, Copy)]
pub(crate) struct Shape {
    height: f64,
    uplift: f64,
    floor0: f64,
    dist0: f64,
    mountain: f64,
    c: f64,
}

/// Output of [`KeenisField::uplift_smooth_in`]: smooth non-mountain uplift without high-frequency
/// coastal dunes (`s28,s29`), nearshore bathymetry (`s130,s131`), `upland_plateau_in` scarps,
/// or `mountain_form`.
#[derive(Clone, Copy)]
pub(super) struct UpliftSmoothOut {
    pub u_non_mtn: f64,
    pub relief: f64,
    pub m: f64,
    pub c: f64,
    pub upland_raw: Option<f64>,
    pub upland_m_raw: Option<f64>,
    pub bluff: Option<f64>,
    pub fjord: f64,
    pub fjord_eval: bool,
}

/// Output of [`KeenisField::uplift_full`], carrying cached `fbm(s(32), 9000m)` and `form_weights`
/// when already evaluated so `canyon_zone` and `dry_wash_carve` do not recompute them.
#[derive(Clone, Copy)]
pub(super) struct UpliftOut {
    pub u: f64,
    pub m: f64,
    pub c: f64,
    pub upland_raw: Option<f64>,
    pub form_w: Option<[f64; 6]>,
    pub bluff: Option<f64>,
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
            world_cache: macro_tile::ShardedFieldCache::new(8),
            shape_cache: macro_tile::ShardedFieldCache::new(8),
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

    /// Surface-only column sample (`height`, `mountain`, `valley_position`, `coast`) for
    /// `KeenisErosion` quart/meso grids. Checks `COLS` first; on miss skips `water_distance`,
    /// `continents`, `wind`/`swamp`/`mesa`, and climate channels (0-ULP bit-exact on all
    /// geometric fields).
    #[must_use]
    #[inline]
    pub fn sample_surface_only(&self, x: f64, z: f64) -> Column {
        let int_col = x.fract() == 0.0 && z.fract() == 0.0;
        if int_col {
            let (xi, zi) = (x.floor() as i32, z.floor() as i32);
            let slot = (((zi & 255) as usize) << 8) | ((xi & 255) as usize);
            if let Some(c) = COLS.with(|m| {
                let m = m.borrow();
                if m.is_empty() {
                    return None;
                }
                let e = m[slot];
                if e.id == self.id && e.xi == xi && e.zi == zi {
                    Some(e.col)
                } else {
                    None
                }
            }) {
                return c;
            }
        }
        let (ox, oz) = (x + self.p.origin.0, z + self.p.origin.1);
        let (s, h) = self.surface(ox, oz);
        let rel = ((h - s.floor0) / (s.uplift - s.floor0).max(1.0)).clamp(0.0, 1.0);
        let c = s.c;
        let coast = if c >= 0.0 {
            1.0 - smoothstep(c, 0.03, 0.08)
        } else {
            1.0 - smoothstep(-c, 0.08, 0.14)
        };
        Column {
            height: h as f32,
            continents: 0.0,
            erosion: 0.0,
            ridges: 0.0,
            mountain: s.mountain as f32,
            coast: coast as f32,
            river_distance: s.dist0 as f32,
            river_bed: s.floor0.min(h) as f32,
            valley_position: rel as f32,
        }
    }

    /// Height and climate of one column. Cheap after the first call in an area: grid points
    /// are cached per thread.
    #[must_use]
    #[inline]
    pub fn sample_column(&self, x: f64, z: f64) -> Column {
        let int_col = x.fract() == 0.0 && z.fract() == 0.0;
        let (xi, zi) = (x.floor() as i32, z.floor() as i32);
        let slot = if int_col {
            (((zi & 255) as usize) << 8) | ((xi & 255) as usize)
        } else {
            0
        };
        if int_col
            && let Some(c) = COLS.with(|m| {
                let m = m.borrow();
                if m.is_empty() {
                    return None;
                }
                let e = m[slot];
                if e.id == self.id && e.xi == xi && e.zi == zi {
                    Some(e.col)
                } else {
                    None
                }
            })
        {
            return c;
        }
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
                if m.is_empty() {
                    m.resize(
                        COL_SLOTS,
                        ColSlot {
                            id: 0,
                            xi: 0,
                            zi: 0,
                            col: c,
                        },
                    );
                }
                m[slot] = ColSlot {
                    id: self.id,
                    xi,
                    zi,
                    col: c,
                };
            });
        }
        c
    }

    #[inline]
    fn warp_in(&self, g: &mut [(u64, f64, f64)], x: f64, z: f64) -> (f64, f64) {
        let w = self.p.warp;
        (
            x + w * fbm_in(g, self.s(11), x, z, 2600.0, 3, 0.5),
            z + w * fbm_in(g, self.s(12), x, z, 2600.0, 3, 0.5),
        )
    }

    #[inline]
    pub(super) fn level_warp_exact_in(
        &self,
        g: &mut [(u64, f64, f64)],
        level: u8,
        x: f64,
        z: f64,
    ) -> (f64, f64) {
        let sp = self.p.level_spacing[level as usize];
        let a = 0.22 * sp;
        let x = x + a * gnoise_in(g, self.s(40 + level as u64), x / (1.3 * sp), z / (1.3 * sp));
        let z = z + a * gnoise_in(g, self.s(50 + level as u64), x / (1.3 * sp), z / (1.3 * sp));
        let b = self.p.bend * sp;
        let x = x + b * gnoise_in(g, self.s(60 + level as u64), x / (0.4 * sp), z / (0.4 * sp));
        let z = z + b * gnoise_in(g, self.s(70 + level as u64), x / (0.4 * sp), z / (0.4 * sp));
        (x, z)
    }

    #[inline]
    fn warp(&self, x: f64, z: f64) -> (f64, f64) {
        GRADIENTS.with(|g| {
            let mut g = g.borrow_mut();
            debug_assert_eq!(g.len(), GRADIENT_SLOTS);
            self.warp_in(&mut g, x, z)
        })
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

    fn continent_in(&self, g: &mut [(u64, f64, f64)], x: f64, z: f64) -> f64 {
        let wx = x + 900.0 * fbm_in(g, self.s(1), x, z, 5000.0, 3, 0.5);
        let wz = z + 900.0 * fbm_in(g, self.s(2), x, z, 5000.0, 3, 0.5);
        // A second, smaller warp bends the shoreline into coves and headlands.
        let (cw, cl) = self.p.coast_warp;
        let wx2 = wx + cw * fbm_in(g, self.s(13), wx, wz, cl, 2, 0.5);
        let wz2 = wz + cw * fbm_in(g, self.s(14), wx, wz, cl, 2, 0.5);
        fbm_in(g, self.s(3), wx2, wz2, self.p.continent_wavelength, 5, 0.5) * 1.3
            + self.p.continent_bias
            + self.p.coast_detail * fbm_in(g, self.s(15), wx2, wz2, 1500.0, 2, 0.5)
    }

    /// Height of the shore curve for a continent value: C1-smooth nearshore shelf,
    /// low-gradient coastal plain, and continental slope.
    /// Uses compile-time PCHIP tangents and an unrolled binary search, bit-identical to
    /// `smooth_curve(&SHORE_PTS, c)`.
    #[inline]
    fn shore_height(c: f64) -> f64 {
        if c <= SHORE_PTS[0].0 {
            return SHORE_PTS[0].1;
        }
        if c >= SHORE_PTS[10].0 {
            return SHORE_PTS[10].1;
        }
        let i = if c <= SHORE_PTS[5].0 {
            if c <= SHORE_PTS[2].0 {
                if c <= SHORE_PTS[1].0 { 0 } else { 1 }
            } else if c <= SHORE_PTS[4].0 {
                if c <= SHORE_PTS[3].0 { 2 } else { 3 }
            } else {
                4
            }
        } else if c <= SHORE_PTS[7].0 {
            if c <= SHORE_PTS[6].0 { 5 } else { 6 }
        } else if c <= SHORE_PTS[9].0 {
            if c <= SHORE_PTS[8].0 { 7 } else { 8 }
        } else {
            9
        };
        let h = SHORE_PTS[i + 1].0 - SHORE_PTS[i].0;
        let t = (c - SHORE_PTS[i].0) / h;
        let t2 = t * t;
        let t3 = t2 * t;
        let m0 = SHORE_TANGENTS[i];
        let m1 = SHORE_TANGENTS[i + 1];
        (2.0 * t3 - 3.0 * t2 + 1.0) * SHORE_PTS[i].1
            + (t3 - 2.0 * t2 + t) * h * m0
            + (-2.0 * t3 + 3.0 * t2) * SHORE_PTS[i + 1].1
            + (t3 - t2) * h * m1
    }

    /// Regional alpine fjord province in `[0, 1]`: active only where fjord province noise
    /// (`self.s(165)`), rocky bluff coast (`self.s(26)`), and Orogenic tectonic province
    /// (`1 - tectonic_sedimentary_in`) coincide. Identically `0.0` on sandy beaches and flat estuaries.
    #[inline]
    fn fjord_province_in(&self, g: &mut [(u64, f64, f64)], x: f64, z: f64) -> f64 {
        let raw = fbm_in(g, self.s(165), x, z, 6500.0, 2, 0.5);
        let f_reg = smoothstep(raw, 0.08, 0.35);
        if f_reg <= 0.0 {
            return 0.0;
        }
        let bluff = smoothstep(fbm_in(g, self.s(26), x, z, 2000.0, 2, 0.5), 0.05, 0.35);
        if bluff <= 0.0 {
            return 0.0;
        }
        let oro = 1.0 - self.tectonic_sedimentary_in(g, x, z);
        f_reg * bluff * oro
    }

    #[inline]
    pub(super) fn fjord_province(&self, x: f64, z: f64) -> f64 {
        GRADIENTS.with(|g| self.fjord_province_in(&mut g.borrow_mut(), x, z))
    }

    /// High-frequency coastal dunes (`s28,s29`, `λ_min = 16.7b`) and nearshore bathymetry
    /// (`s130,s131`, `λ_min = 40.4b`), evaluated per-column only in narrow coastal bands.
    #[inline]
    pub(super) fn coastal_dunes_and_bathy(
        &self,
        x: f64,
        z: f64,
        c: f64,
        m: f64,
        bluff: f64,
    ) -> f64 {
        let need_dunes = c > 0.0005 && c < 0.20 && bluff < 1.0 && m < 1.0;
        let need_bathy = c < -0.002 && c > -0.34;
        if !need_dunes && !need_bathy {
            return 0.0;
        }
        GRADIENTS.with(|g| {
            let mut g = g.borrow_mut();
            debug_assert_eq!(g.len(), GRADIENT_SLOTS);
            let base_shore = Self::shore_height(c);
            let mut delta = 0.0;
            if need_dunes {
                let inv_inland_coast = 1.0 - smoothstep(c, 0.07, 0.20);
                let coast_band = smoothstep(c, 0.0005, 0.008) * inv_inland_coast;
                if coast_band > 0.0 {
                    let dune_primary = 4.2 * fbm_in(&mut g, self.s(28), x, z, 85.0, 3, 0.5);
                    let dune_berm = 1.8 * fbm_in(&mut g, self.s(29), x, z, 34.0, 2, 0.5);
                    let foredune =
                        2.5 * smoothstep(c, 0.003, 0.010) * (1.0 - smoothstep(c, 0.022, 0.050));
                    let raw_dunes = coast_band
                        * (1.0 - bluff)
                        * (1.0 - m)
                        * (dune_primary + dune_berm + foredune);
                    delta += if raw_dunes >= 0.0 {
                        raw_dunes
                    } else {
                        let floor = (62.6 - base_shore).min(0.0);
                        if floor >= 0.0 {
                            0.0
                        } else {
                            raw_dunes * floor / (floor + raw_dunes)
                        }
                    };
                }
            }
            if need_bathy {
                let shelf_band =
                    smoothstep(-c, 0.002, 0.018) * (1.0 - smoothstep(-c, 0.16, 0.34));
                let shoal = 2.2 * fbm_in(&mut g, self.s(130), x, z, 280.0, 3, 0.5);
                let bar = 0.85 * fbm_in(&mut g, self.s(131), x, z, 82.0, 2, 0.5);
                let raw_bathy = shelf_band * (shoal + bar);
                delta += if raw_bathy <= 0.0 {
                    raw_bathy
                } else {
                    let ceil = (61.85 - base_shore).max(0.0);
                    if ceil <= 0.0 {
                        0.0
                    } else {
                        raw_bathy * ceil / (ceil + raw_bathy)
                    }
                };
            }
            delta
        })
    }

    /// Smooth (`λ_min >= 126b`) portion of `uplift_full`, evaluated at `16b` `MacroShapeTile` nodes.
    pub(super) fn uplift_smooth_in(
        &self,
        g: &mut [(u64, f64, f64)],
        x: f64,
        z: f64,
    ) -> UpliftSmoothOut {
        let c = self.continent_in(g, x, z);
        let (fjord, fjord_eval) = if c > -0.05 && c < 0.35 {
            (self.fjord_province_in(g, x, z), true)
        } else {
            (0.0, false)
        };
        let inland = smoothstep(c, 0.05 - 0.07 * fjord, 0.30 - 0.24 * fjord);
        let hold = self.spawn_hold(x, z);
        let (m, foot) = if inland > 0.0 && hold > 0.0 {
            let wl = self.p.mountain_wavelength;
            let spur_wx = 260.0 * fbm_in(g, self.s(91), x, z, 1200.0, 2, 0.5);
            let spur_wz = 260.0 * fbm_in(g, self.s(92), x, z, 1200.0, 2, 0.5);
            let sx = x + spur_wx;
            let sz = z + spur_wz;
            let bx = sx + 0.25 * wl * fbm_in(g, self.s(8), sx, sz, wl, 2, 0.5);
            let bz = sz + 0.25 * wl * fbm_in(g, self.s(9), sx, sz, wl, 2, 0.5);
            let belt_raw = fbm_in(g, self.s(4), bx, bz, 2.2 * wl, 3, 0.45);
            let belt_abs = (belt_raw * belt_raw + 0.000_064).sqrt() - 0.008;
            let belt = 1.0 - belt_abs * 3.2;
            let blob = fbm_in(g, self.s(10), sx, sz, wl, 3, 0.5);
            let lo_belt = self.p.range_edges.0 - 0.16;
            let span_belt = (1.0 - lo_belt).max(0.20);
            let t_belt = ((belt - lo_belt) / span_belt).clamp(0.0, 1.0);
            let belt_core = t_belt.powf(1.55);
            let u_blob = ((blob - (self.p.range_edges.1 - 0.16)) / 0.30).max(0.0);
            let p_blob = u_blob.powf(1.65);
            let blob_core = p_blob / (0.45 + p_blob);
            let core = smax_unit(belt_core, blob_core, 0.08);
            let m = core * inland * hold;
            let foot = smax_unit(
                smoothstep(belt, -0.3, 0.4),
                smoothstep(blob, -0.1, 0.2),
                0.08,
            ) * inland
                * hold;
            (m, foot)
        } else {
            (0.0, 0.0)
        };
        let (relief, apron) = if m > 0.0 {
            let body = 0.75 + 0.25 * fbm_in(g, self.s(5), x, z, 3400.0, 3, 0.5);
            let crown = self.p.crown * (m * m * m) * smoothstep(body, 0.7, 0.95);
            let relief = m * self.p.mountain_height * body + crown;
            let apron = if m < 0.45 {
                let apron_env = smoothstep(m, 0.0, 0.14) * (1.0 - smoothstep(m, 0.16, 0.45));
                let fan = 0.5 + 0.5 * fbm_in(g, self.s(88), x, z, 520.0, 3, 0.45);
                48.0 * body * apron_env * (0.25 + 0.75 * fan * fan)
            } else {
                0.0
            };
            (relief, apron)
        } else {
            (0.0, 0.0)
        };
        let one_minus_m2 = 1.0 - m * m;
        let mut upland_raw: Option<f64> = None;
        let mut upland_m_raw: Option<f64> = None;
        let lowland_part = if one_minus_m2 > 0.0 && c > 0.015 {
            let sc_hills = smoothstep(c, 0.015, 0.2);
            let hills_base = if sc_hills > 0.0 {
                let rolling = 0.55 + 0.45 * fbm_in(g, self.s(7), x, z, 1100.0, 3, 0.5);
                sc_hills
                    * (30.0
                        + 25.0 * fbm_in(g, self.s(6), x, z, 6000.0, 2, 0.5)
                        + 190.0 * foot)
                    * rolling
            } else {
                0.0
            };
            let hills = if foot > 0.0 && m < 1.0 {
                let foot_ridge =
                    smooth_ridge(fbm_in(g, self.s(96), x, z, 750.0, 2, 0.5), 0.03);
                hills_base + 42.0 * foot * (1.0 - m) * (foot_ridge - 0.5)
            } else {
                hills_base
            };
            let sc_hill = smoothstep(c, 0.03, 0.25);
            let hill_term = if sc_hill > 0.0 && hold > 0.0 {
                let hill_mask =
                    smoothstep(fbm_in(g, self.s(30), x, z, 7000.0, 2, 0.5), 0.06, 0.40);
                if hill_mask > 0.0 {
                    let swell = 0.5
                        + 0.5 * fbm_in(g, self.s(31), x, z, self.p.hill_wavelength, 3, 0.45);
                    self.p.hill_amp * hill_mask * swell * sc_hill
                } else {
                    0.0
                }
            } else {
                0.0
            };
            let sc_upland = smoothstep(c, 0.1, 0.4);
            if sc_upland > 0.0 && hold > 0.0 {
                let raw = fbm_in(g, self.s(32), x, z, 9000.0, 2, 0.5);
                upland_raw = Some(raw);
                let upland_prov = smoothstep(raw, 0.08, 0.30);
                if upland_prov > 1e-5 {
                    let ux = x + 160.0 * fbm_in(g, self.s(110), x, z, 1100.0, 2, 0.5);
                    let uz = z + 160.0 * fbm_in(g, self.s(111), x, z, 1100.0, 2, 0.5);
                    let m_raw = fbm_in(g, self.s(112), ux, uz, 850.0, 2, 0.5)
                        + 0.10 * fbm_in(g, self.s(113), ux, uz, 340.0, 2, 0.5);
                    upland_m_raw = Some(m_raw);
                }
            }
            let sc_low = smoothstep(c, 0.03, 0.18);
            let low_term = if sc_low > 0.0 {
                let low_region = 0.45
                    + 0.55
                        * smoothstep(
                            fbm_in(g, self.s(94), x, z, 3200.0, 2, 0.5),
                            -0.2,
                            0.35,
                        );
                let low_roll = fbm_in(g, self.s(93), x, z, 650.0, 2, 0.5) * low_region;
                22.0 * low_roll * sc_low * (0.2 + 0.8 * hold)
            } else {
                0.0
            };
            let sc_div = smoothstep(c, 0.04, 0.22);
            let div_term = if sc_div > 0.0 && hold > 0.0 {
                let divide = smooth_ridge(fbm_in(g, self.s(95), x, z, 1400.0, 2, 0.5), 0.03);
                30.0 * (divide * divide - 0.35) * sc_div * hold
            } else {
                0.0
            };
            let lowland_relief = low_term + div_term;
            let rolling_hills = hill_term * hold + lowland_relief;
            (hills.max(0.0) + rolling_hills) * one_minus_m2
        } else {
            0.0
        };
        let base_shore = Self::shore_height(c);
        let mut bluff_cached: Option<f64> = None;
        let bluff_lift = if c > 0.0005 && c < 0.20 {
            let inv_inland_coast = 1.0 - smoothstep(c, 0.07, 0.20);
            let bluff = if m < 1.0 {
                let b = smoothstep(fbm_in(g, self.s(26), x, z, 2000.0, 2, 0.5), 0.05, 0.35);
                bluff_cached = Some(b);
                b
            } else {
                0.0
            };
            if bluff > 0.0 && c > 0.001 && one_minus_m2 > 0.0 {
                let bluff_var =
                    20.0 + 18.0 * (0.5 + 0.5 * fbm_in(g, self.s(27), x, z, 800.0, 2, 0.5));
                bluff
                    * bluff_var
                    * smoothstep(c, 0.001, 0.018)
                    * inv_inland_coast
                    * one_minus_m2
            } else {
                0.0
            }
        } else {
            0.0
        };
        let u_non_mtn = base_shore + bluff_lift + lowland_part + apron;
        UpliftSmoothOut {
            u_non_mtn,
            relief,
            m,
            c,
            upland_raw,
            upland_m_raw,
            bluff: bluff_cached,
            fjord,
            fjord_eval,
        }
    }

    fn uplift(&self, x: f64, z: f64) -> (f64, f64, f64) {
        let o = self.uplift_full(x, z);
        (o.u, o.m, o.c)
    }

    pub(super) fn uplift_full(&self, x: f64, z: f64) -> UpliftOut {
        // Borrow `GRADIENTS` once across all uplift + mountain_form noise calls.
        GRADIENTS.with(|g| {
            let mut g = g.borrow_mut();
            debug_assert_eq!(g.len(), GRADIENT_SLOTS);
            let c = self.continent_in(&mut g, x, z);
            let fjord = if c > -0.05 && c < 0.35 {
                self.fjord_province_in(&mut g, x, z)
            } else {
                0.0
            };
            let inland = smoothstep(c, 0.05 - 0.07 * fjord, 0.30 - 0.24 * fjord);
            let hold = self.spawn_hold(x, z);
            let (m, foot) = if inland > 0.0 && hold > 0.0 {
                let wl = self.p.mountain_wavelength;
                let spur_wx = 260.0 * fbm_in(&mut g, self.s(91), x, z, 1200.0, 2, 0.5);
                let spur_wz = 260.0 * fbm_in(&mut g, self.s(92), x, z, 1200.0, 2, 0.5);
                let sx = x + spur_wx;
                let sz = z + spur_wz;
                let bx = sx + 0.25 * wl * fbm_in(&mut g, self.s(8), sx, sz, wl, 2, 0.5);
                let bz = sz + 0.25 * wl * fbm_in(&mut g, self.s(9), sx, sz, wl, 2, 0.5);
                // Hyperbolic smooth-abs (eps = 0.008) is C^inf everywhere with zero derivative
                // ONLY on the 1D crest line (belt_raw == 0), eliminating the 400-800m flat dome.
                let belt_raw = fbm_in(&mut g, self.s(4), bx, bz, 2.2 * wl, 3, 0.45);
                let belt_abs = (belt_raw * belt_raw + 0.000_064).sqrt() - 0.008;
                let belt = 1.0 - belt_abs * 3.2;
                let blob = fbm_in(&mut g, self.s(10), sx, sz, wl, 3, 0.5);
                let lo_belt = self.p.range_edges.0 - 0.16;
                let span_belt = (1.0 - lo_belt).max(0.20);
                let t_belt = ((belt - lo_belt) / span_belt).clamp(0.0, 1.0);
                // Concave piedmont toe (f'(0) = 0) with crisp peaked arête spine (f'(1) = 1.55 > 0).
                let belt_core = t_belt.powf(1.55);
                // C1 asymptotic rational crest for round massifs: strictly in [0, 1), never flat-topped.
                let u_blob = ((blob - (self.p.range_edges.1 - 0.16)) / 0.30).max(0.0);
                let p_blob = u_blob.powf(1.65);
                let blob_core = p_blob / (0.45 + p_blob);
                let core = smax_unit(belt_core, blob_core, 0.08);
                let m = core * inland * hold;
                let foot = smax_unit(
                    smoothstep(belt, -0.3, 0.4),
                    smoothstep(blob, -0.1, 0.2),
                    0.08,
                ) * inland
                    * hold;
                (m, foot)
            } else {
                (0.0, 0.0)
            };
            let (relief, apron) = if m > 0.0 {
                let body = 0.75 + 0.25 * fbm_in(&mut g, self.s(5), x, z, 3400.0, 3, 0.5);
                let crown = self.p.crown * (m * m * m) * smoothstep(body, 0.7, 0.95);
                let relief = m * self.p.mountain_height * body + crown;
                // Piedmont talus cones & coalescing alluvial fans (bajada) along mountain bases:
                // strictly 0.0 where `m == 0` (lowlands untouched) and C1-smooth at both ends.
                let apron = if m < 0.45 {
                    let apron_env = smoothstep(m, 0.0, 0.14) * (1.0 - smoothstep(m, 0.16, 0.45));
                    let fan = 0.5 + 0.5 * fbm_in(&mut g, self.s(88), x, z, 520.0, 3, 0.45);
                    48.0 * body * apron_env * (0.25 + 0.75 * fan * fan)
                } else {
                    0.0
                };
                (relief, apron)
            } else {
                (0.0, 0.0)
            };
            let one_minus_m2 = 1.0 - m * m;
            let mut upland_raw: Option<f64> = None;
            let lowland_part = if one_minus_m2 > 0.0 && c > 0.015 {
                let sc_hills = smoothstep(c, 0.015, 0.2);
                let hills_base = if sc_hills > 0.0 {
                    let rolling = 0.55 + 0.45 * fbm_in(&mut g, self.s(7), x, z, 1100.0, 3, 0.5);
                    sc_hills
                        * (30.0
                            + 25.0 * fbm_in(&mut g, self.s(6), x, z, 6000.0, 2, 0.5)
                            + 190.0 * foot)
                        * rolling
                } else {
                    0.0
                };
                let hills = if foot > 0.0 && m < 1.0 {
                    let foot_ridge =
                        smooth_ridge(fbm_in(&mut g, self.s(96), x, z, 750.0, 2, 0.5), 0.03);
                    hills_base + 42.0 * foot * (1.0 - m) * (foot_ridge - 0.5)
                } else {
                    hills_base
                };
                let sc_hill = smoothstep(c, 0.03, 0.25);
                let hill_term = if sc_hill > 0.0 && hold > 0.0 {
                    let hill_mask =
                        smoothstep(fbm_in(&mut g, self.s(30), x, z, 7000.0, 2, 0.5), 0.06, 0.40);
                    if hill_mask > 0.0 {
                        let swell = 0.5
                            + 0.5
                                * fbm_in(&mut g, self.s(31), x, z, self.p.hill_wavelength, 3, 0.45);
                        self.p.hill_amp * hill_mask * swell * sc_hill
                    } else {
                        0.0
                    }
                } else {
                    0.0
                };
                let sc_upland = smoothstep(c, 0.1, 0.4);
                let upland_term = if sc_upland > 0.0 && hold > 0.0 {
                    let raw = fbm_in(&mut g, self.s(32), x, z, 9000.0, 2, 0.5);
                    upland_raw = Some(raw);
                    let upland_prov = smoothstep(raw, 0.08, 0.30);
                    let upland = self.upland_plateau_in(&mut g, x, z, upland_prov);
                    self.p.upland_amp * upland * sc_upland
                } else {
                    0.0
                };
                let sc_low = smoothstep(c, 0.03, 0.18);
                let low_term = if sc_low > 0.0 {
                    let low_region = 0.45
                        + 0.55
                            * smoothstep(
                                fbm_in(&mut g, self.s(94), x, z, 3200.0, 2, 0.5),
                                -0.2,
                                0.35,
                            );
                    let low_roll = fbm_in(&mut g, self.s(93), x, z, 650.0, 2, 0.5) * low_region;
                    22.0 * low_roll * sc_low * (0.2 + 0.8 * hold)
                } else {
                    0.0
                };
                let sc_div = smoothstep(c, 0.04, 0.22);
                let div_term = if sc_div > 0.0 && hold > 0.0 {
                    let divide =
                        smooth_ridge(fbm_in(&mut g, self.s(95), x, z, 1400.0, 2, 0.5), 0.03);
                    30.0 * (divide * divide - 0.35) * sc_div * hold
                } else {
                    0.0
                };
                let lowland_relief = low_term + div_term;
                let rolling_hills = (hill_term + upland_term) * hold + lowland_relief;
                (hills.max(0.0) + rolling_hills) * one_minus_m2
            } else {
                0.0
            };
            let base_shore = Self::shore_height(c);
            let mut bluff_cached: Option<f64> = None;
            let (bluff_lift, coastal_dunes) = if c > 0.0005 && c < 0.20 {
                let inv_inland_coast = 1.0 - smoothstep(c, 0.07, 0.20);
                let bluff = if m < 1.0 {
                    let b = smoothstep(fbm_in(&mut g, self.s(26), x, z, 2000.0, 2, 0.5), 0.05, 0.35);
                    bluff_cached = Some(b);
                    b
                } else {
                    0.0
                };
                let bluff_lift = if bluff > 0.0 && c > 0.001 && one_minus_m2 > 0.0 {
                    let bluff_var =
                        20.0 + 18.0 * (0.5 + 0.5 * fbm_in(&mut g, self.s(27), x, z, 800.0, 2, 0.5));
                    bluff
                        * bluff_var
                        * smoothstep(c, 0.001, 0.018)
                        * inv_inland_coast
                        * one_minus_m2
                } else {
                    0.0
                };
                let coast_band = smoothstep(c, 0.0005, 0.008) * inv_inland_coast;
                let raw_dunes = if coast_band > 0.0 && bluff < 1.0 && m < 1.0 {
                    let dune_primary = 4.2 * fbm_in(&mut g, self.s(28), x, z, 85.0, 3, 0.5);
                    let dune_berm = 1.8 * fbm_in(&mut g, self.s(29), x, z, 34.0, 2, 0.5);
                    let foredune =
                        2.5 * smoothstep(c, 0.003, 0.010) * (1.0 - smoothstep(c, 0.022, 0.050));
                    coast_band * (1.0 - bluff) * (1.0 - m) * (dune_primary + dune_berm + foredune)
                } else {
                    0.0
                };
                let coastal_dunes = if raw_dunes >= 0.0 {
                    raw_dunes
                } else {
                    // C1-smooth rational floor: slope 1 at raw_dunes = 0, asymptotically approaches
                    // `floor` without hard-clamping into a dead-flat y = 62.6 sand slab.
                    let floor = (62.6 - base_shore).min(0.0);
                    if floor >= 0.0 {
                        0.0
                    } else {
                        raw_dunes * floor / (floor + raw_dunes)
                    }
                };
                (bluff_lift, coastal_dunes)
            } else {
                (0.0, 0.0)
            };
            // Natural nearshore bathymetry: submerged shoals and sandbar undulations on the shallow
            // shelf (c < 0), fading smoothly to 0 at the shoreline (c = 0) and into the deep ocean,
            // with a C1-smooth ceiling strictly below SHORE_LEVEL (62.0) so no spurious dry dots form.
            let bathymetry = if c < -0.002 && c > -0.34 {
                let shelf_band =
                    smoothstep(-c, 0.002, 0.018) * (1.0 - smoothstep(-c, 0.16, 0.34));
                let shoal = 2.2 * fbm_in(&mut g, self.s(130), x, z, 280.0, 3, 0.5);
                let bar = 0.85 * fbm_in(&mut g, self.s(131), x, z, 82.0, 2, 0.5);
                let raw_bathy = shelf_band * (shoal + bar);
                if raw_bathy <= 0.0 {
                    raw_bathy
                } else {
                    let ceil = (61.85 - base_shore).max(0.0);
                    if ceil <= 0.0 {
                        0.0
                    } else {
                        raw_bathy * ceil / (ceil + raw_bathy)
                    }
                }
            } else {
                0.0
            };
            let (mtn, form_w) = if m > 0.0 {
                let (mtn, w) = self.mountain_form_in(&mut g, relief, x, z);
                (mtn, Some(w))
            } else {
                (0.0, None)
            };
            let u =
                base_shore + bluff_lift + coastal_dunes + bathymetry + lowland_part + mtn + apron;
            UpliftOut {
                u,
                m,
                c,
                upland_raw,
                form_w,
                bluff: bluff_cached,
            }
        })
    }

    /// Regional tectonic super-province in `[0, 1]`:
    /// `0.0` = Orogenic crystalline/glacial (`{Rounded, Arete, Horn}`),
    /// `1.0` = Sedimentary plateau/canyon (`{Mesa, Terraced, Badlands}`).
    #[inline]
    fn tectonic_sedimentary_in(&self, g: &mut [(u64, f64, f64)], x: f64, z: f64) -> f64 {
        smoothstep(fbm_in(g, self.s(163), x, z, 11000.0, 2, 0.5), -0.14, 0.14)
    }

    /// Hierarchical 2-tier tectonic partition of the six mountain forms:
    /// - Orogenic super-province (`1 - sed`): 120° triad `{Rounded (0), Arete (1), Horn (2)}`
    /// - Sedimentary super-province (`sed`): antipodal 120° triad `{Mesa (3), Terraced (4), Badlands (5)}`
    ///
    /// Because `TRI_SED[0]` (Mesa, 60°) is the exact 180° antipode of `TRI_ORO[2]` (Horn, 240°),
    /// `max(0, n · d_horn)` and `max(0, n · d_mesa)` are NEVER simultaneously positive, guaranteeing
    /// `w[2] * w[3] < 1e-6` everywhere (zero conical Horn/Mesa hybrids).
    fn form_weights_in(&self, g: &mut [(u64, f64, f64)], x: f64, z: f64) -> [f64; 6] {
        const TRI_ORO: [(f64, f64); 3] = [
            (1.0, 0.0),                       // 0°:   Rounded
            (-0.5, 0.866_025_403_784_438_6),  // 120°: Arete
            (-0.5, -0.866_025_403_784_438_6), // 240°: Horn
        ];
        const TRI_SED: [(f64, f64); 3] = [
            (0.5, 0.866_025_403_784_438_6),  // 60°:  Mesa     (exact antipode of Horn!)
            (-1.0, 0.0),                     // 180°: Terraced (exact antipode of Rounded)
            (0.5, -0.866_025_403_784_438_6), // 300°: Badlands (exact antipode of Arete)
        ];
        const EPS: f64 = 1e-14;

        let sed = self.tectonic_sedimentary_in(g, x, z);
        let oro = 1.0 - sed;
        let wl = self.p.form_wavelength;
        let n1 = fbm_in(g, self.s(80), x, z, wl, 2, 0.5);
        let n2 = fbm_in(g, self.s(81), x, z, wl, 2, 0.5);
        // Default `form_power = 4.0` -> `p = 6` (`cos(60°)^6 = 0.0156`, crisp pure archetypes).
        let p = (self.p.form_power as i32).max(4) + 2;

        let mut w = [0.0; 6];
        if oro > 0.0 {
            let mut sum = 0.0;
            for (k, (cx, cz)) in TRI_ORO.iter().enumerate() {
                // Put the tiny regularizer EPS on Rounded (`k == 0`) only so Horn (`w[2]`) has
                // exact zero floor when `n · d_horn <= 0`, making `w[2] * w[3] == 0.0` identically
                // everywhere on R^2 while keeping `sum >= EPS` and C^5 smoothness.
                let v = (n1 * cx + n2 * cz).max(0.0).powi(p) + if k == 0 { EPS } else { 0.0 };
                w[k] = v;
                sum += v;
            }
            let scale = oro / sum;
            for v in &mut w[0..3] {
                *v *= scale;
            }
        }
        if sed > 0.0 {
            let mut sum = 0.0;
            for (k, (cx, cz)) in TRI_SED.iter().enumerate() {
                // Put the tiny regularizer EPS on Terraced (`k == 1`, `w[4]`) only so Mesa (`w[3]`)
                // has exact zero floor when `n · d_mesa <= 0`.
                let v = (n1 * cx + n2 * cz).max(0.0).powi(p) + if k == 1 { EPS } else { 0.0 };
                w[3 + k] = v;
                sum += v;
            }
            let scale = sed / sum;
            for v in &mut w[3..6] {
                *v *= scale;
            }
        }
        w
    }

    fn form_weights(&self, x: f64, z: f64) -> [f64; 6] {
        GRADIENTS.with(|g| {
            let mut g = g.borrow_mut();
            debug_assert_eq!(g.len(), GRADIENT_SLOTS);
            self.form_weights_in(&mut g, x, z)
        })
    }

    /// The mountain height of relief `relief` (`m * mountain_height * body + crown`, so
    /// `q = relief / (mountain_height + crown)` is 0 at the mask edge and 1 on the highest crowns)
    /// shaped by the regional blend of forms. Every form maps `q = 0` to 0 and keeps the mean height
    /// about the same; see `docs/MOUNTAINS.md` for the forms and their constants.
    /// Also returns the computed `form_weights` for reuse in `canyon_zone`.
    fn mountain_form_in(
        &self,
        g: &mut [(u64, f64, f64)],
        relief: f64,
        x: f64,
        z: f64,
    ) -> (f64, [f64; 6]) {
        let top = self.p.mountain_height + self.p.crown;
        let q = (relief / top).max(0.0);
        let w = self.form_weights_in(g, x, z);
        let sed = if w[3] > 1e-4 || w[4] > 1e-4 {
            self.tectonic_sedimentary_in(g, x, z)
        } else {
            0.0
        };
        let mut f = w[0] * q;
        let mut ridge_protect = 0.0;
        if w[1] > 1e-4 {
            // Arete ranges: primary knife-edge rocky spine plus radiating secondary buttress
            // spurs with finite-curvature crests (mean of `spine` about 0.425; offset 0.405
            // compensates high-alpine cirque carving).
            let (amp, wl) = self.p.form_arete;
            let r1 = smooth_ridge(fbm_in(g, self.s(83), x, z, wl, 2, 0.5), 0.012);
            let r2 = smooth_ridge(fbm_in(g, self.s(86), x, z, 0.42 * wl, 2, 0.5), 0.025);
            let spine = 0.76 * r1 * r1 + 0.24 * r2 * r2 * (0.55 + 0.45 * r1);
            ridge_protect += w[1] * smoothstep(spine, 0.42, 0.85);
            f += w[1] * q * (1.0 + amp * (spine - 0.405));
        }
        if w[2] > 1e-4 {
            // Horn peaks: concave pyramidal profile with two intersecting ridged fields forming
            // sharp spires and four radiating arete ribs between glacial cirque faces.
            let (pw, sc) = self.p.form_horn;
            let p1 = smooth_ridge(fbm_in(g, self.s(84), x, z, 1200.0, 2, 0.5), 0.015);
            let p2 = smooth_ridge(fbm_in(g, self.s(87), x, z, 1050.0, 2, 0.5), 0.020);
            let horn_rib = 0.50 * (p1 * p1 + p2 * p2) + 0.50 * (p1 * p2) * (p1 * p2);
            ridge_protect += w[2] * smoothstep(horn_rib, 0.40, 0.85);
            f += w[2] * sc * q.powf(pw) * (0.875 + 0.40 * horn_rib);
        }
        if w[3] > 1e-4 {
            // Mesas: concave talus apron, mid-canyon sandstone bench, bold caprock rimrock scarp
            // with crenulated embayments/promontories, and a broad flat-to-stepped caprock table.
            let [lo, hi, level, rise] = self.p.form_mesa;
            let rim_shift = 0.048 * fbm_in(g, self.s(114), x, z, 900.0, 2, 0.5);
            let lo_s = (lo + rim_shift).clamp(0.10, 0.28);
            let hi_s = (hi + rim_shift).clamp(lo_s + 0.18, 0.60);
            let mid = lo_s + 0.44 * (hi_s - lo_s);
            let foot = q * (level * 0.34 / lo_s) * (q / lo_s).clamp(0.0, 1.0).powf(0.25);
            let bench = level * 0.56 + 0.04 * level * smoothstep(q, mid - 0.02, mid + 0.05);
            let rim_lip = 0.018
                * level
                * smoothstep(q, hi_s - 0.02, hi_s + 0.03)
                * (1.0 - smoothstep(q, hi_s + 0.03, hi_s + 0.11));
            let dq = (q - hi_s).max(0.0);
            let plateau = level
                + rim_lip
                + rise
                    * (0.28 * dq
                        + 0.72
                            * (0.14 * smoothstep(dq, 0.14, 0.26)
                                + 0.65 * (dq - 0.26).max(0.0)));
            let t1 = smoothstep(q, lo_s, mid - 0.02);
            let t2 = smoothstep(q, mid + 0.05, hi_s);
            f += w[3] * lerp(t2, lerp(t1, foot, bench), plateau);
        }
        if w[4] > 1e-4 {
            // Terraces: gently dipping sedimentary strata benches with broad talus treads and
            // crisp cliff risers; continuous at every step edge. In flood-basalt provinces (Spec E2),
            // transitions to 6-tier flat lava trap benches with polygonal fracture risers.
            let (steps, _tread) = self.p.form_terrace;
            let dip =
                0.22 * fbm_in(g, self.s(115), x, z, 1500.0, 2, 0.5) * smoothstep(q, 0.0, 0.25);
            let v = (q * steps + dip).max(0.0);
            let k = v.floor();
            let fr = v - k;
            let step = k + 0.22 * fr + 0.78 * smoothstep(fr, 0.56, 0.90);
            let step_sed = ((step - dip) / steps).max(0.0);
            let basalt_prov = self.basalt_province_in(g, x, z, sed);
            let step_final = if basalt_prov > 1e-4 {
                let dip_b = lerp(basalt_prov, 0.22, 0.04)
                    * fbm_in(g, self.s(115), x, z, 2800.0, 2, 0.5)
                    * smoothstep(q, 0.0, 0.20);
                let v_b = (q * 6.0 + dip_b).max(0.0);
                let kb = v_b.floor();
                let fr_b = v_b - kb;
                let frac_w = 0.06
                    * basalt_prov
                    * fbm_in(g, self.s(173), x, z, 180.0, 2, 0.5)
                    * smoothstep(fr_b, 0.62, 0.80)
                    * (1.0 - smoothstep(fr_b, 0.88, 0.98));
                let step_b = (kb
                    + 0.08 * fr_b
                    + 0.92 * smoothstep((fr_b + frac_w).clamp(0.0, 1.0), 0.72, 0.94))
                    / 6.0;
                lerp(basalt_prov, step_sed, step_b)
            } else {
                step_sed
            };
            f += w[4] * step_final;
        }
        if w[5] > 1e-4 {
            // Badlands / dissected massifs: two-scale dendritic ravines + Spec E1 knife-fins
            // and crisp 11-tier sedimentary strata benching on the spurs.
            let (amp, wl) = self.p.form_badlands;
            let g1 = smooth_ridge(fbm_in(g, self.s(85), x, z, wl, 2, 0.5), 0.02);
            let g2 = smooth_ridge(fbm_in(g, self.s(116), x, z, 310.0, 2, 0.5), 0.025);
            let g3 = smooth_ridge(fbm_in(g, self.s(171), x, z, 135.0, 2, 0.5), 0.006);
            let fin = (0.38 - g3 * g3).max(0.0) * 0.18 * amp;
            let b_v = q * 11.0
                + 0.25 * fbm_in(g, self.s(117), x, z, 750.0, 2, 0.5) * smoothstep(q, 0.0, 0.20);
            let b_fr = b_v - b_v.floor();
            let bench_mod = (0.16 * b_fr + 0.84 * smoothstep(b_fr, 0.58, 0.92) - b_fr) / 11.0;
            let dissect =
                1.0 + amp * (0.72 * (0.44 - g1 * g1) + 0.28 * (0.44 - g2 * g2)) + fin;
            f += w[5] * (q * dissect + 0.45 * bench_mod * smoothstep(q, 0.08, 0.30)).max(0.0);
        }
        // The forms shape the ridges and summits; the foot and the valley floors (where the
        // rivers run, routed over node elevations with linearly interpolated beds) stay close to
        // the rounded relief, so the forms open no pits under the rivers.
        // Keep rounded valley floors at q <= 0.04, while preserving crisp Mesa/Terraced
        // foot-scarps (lo = 0.18) by tightening their fade-in band to [0.04, 0.14].
        let sed_sharp = (w[3] + w[4]).clamp(0.0, 1.0);
        let e = lerp(
            sed_sharp,
            smoothstep(q, self.p.form_fade.0, self.p.form_fade.1),
            smoothstep(q, 0.04, 0.14),
        );
        let mut shaped = q + e * (f - q);
        // Spec E1: 3x3 cellular mesa-scarp outlier hoodoo spires with stepped caprock pedestals.
        if w[3] > 1e-4 && sed > 0.35 {
            let scarp_env = w[3]
                * smoothstep(sed, 0.35, 0.60)
                * smoothstep(q, 0.14, 0.24)
                * (1.0 - smoothstep(q, 0.50, 0.66));
            if scarp_env > 1e-4 {
                shaped = (shaped + 0.065 * scarp_env * self.hoodoo_spires_field(x, z)).min(1.0);
            }
        }
        // Glacial cirque bowls: concave amphitheater depressions on high-alpine glaciated flanks
        // (arete, horn, and lightly on rounded massifs). Zero at valley floors (q <= 0.20) and
        // faded out at summit tips (q >= 0.92) so rivers stay pit-free and horns remain sharp.
        // Protected along arete spines and horn ribs so cirques hollow flanks *between* ridges.
        let glac = w[1] + w[2] + 0.30 * w[0];
        let cirque_band = smoothstep(q, 0.20, 0.38) * (1.0 - smoothstep(q, 0.68, 0.92));
        if glac > 1e-4 && cirque_band > 1e-4 {
            let cirque_mask = 1.0 - 0.55 * ridge_protect.clamp(0.0, 1.0);
            shaped = (shaped
                - 0.090 * cirque_band * glac * cirque_mask * self.cirque_field_in(g, x, z))
                .max(0.0);
        }
        (top * shaped, w)
    }

    /// Spec E2: Flood-basalt plateau province mask in `[0, 1]` (sub-province of sedimentary plateaus).
    #[inline]
    pub(super) fn basalt_province_in(&self, g: &mut [(u64, f64, f64)], x: f64, z: f64, sed: f64) -> f64 {
        smoothstep(fbm_in(g, self.s(172), x, z, 7500.0, 2, 0.5), 0.12, 0.42)
            * smoothstep(sed, 0.25, 0.60)
    }

    /// Spec E1: 3x3 cellular mesa-scarp outlier hoodoo spires in `[0, 1]`.
    /// Support bound: `R_MAX = 0.38 * S < 1.15 * S` -> provably ZERO 140m cell seams.
    pub(super) fn hoodoo_spires_field(&self, x: f64, z: f64) -> f64 {
        const S: f64 = 140.0;
        const R_MIN: f64 = 0.18 * S;
        const R_MAX: f64 = 0.38 * S;
        let (ci, cj) = ((x / S).floor() as i64, (z / S).floor() as i64);
        let seed = self.s(170);
        let mut acc = 0.0_f64;
        for dj in -1..=1 {
            for di in -1..=1 {
                let (gi, gj) = (ci + di, cj + dj);
                let h0 = hash2(seed, gi, gj);
                if unit(h0) >= 0.38 {
                    continue;
                }
                let h1 = mix(h0);
                let h2 = mix(h1);
                let h3 = mix(h2);
                let h4 = mix(h3);
                let cx = (gi as f64 + 0.18 + 0.64 * unit(h1)) * S;
                let cz = (gj as f64 + 0.18 + 0.64 * unit(h2)) * S;
                let r = lerp(unit(h3), R_MIN, R_MAX);
                let dx = x - cx;
                let dz = z - cz;
                if dx * dx + dz * dz >= r * r {
                    continue;
                }
                let ang = unit(h4) * std::f64::consts::TAU;
                let (ca, sa) = (ang.cos(), ang.sin());
                let rx = dx * ca + dz * sa;
                let rz = (-dx * sa + dz * ca) * (1.0 + 0.35 * unit(mix(h4)));
                let u = (rx * rx + rz * rz).sqrt() / r;
                if u < 1.0 {
                    let t = 1.0 - u;
                    let spire = 0.38 * smoothstep(t, 0.00, 0.28)
                        + 0.14 * smoothstep(t, 0.28, 0.58)
                        + 0.48 * smoothstep(t, 0.58, 0.82);
                    acc = smax_unit(acc, spire, 0.05);
                }
            }
        }
        acc
    }

    /// Fast macro mountain-core evaluator (belt + blob only, no `mountain_form` recursion)
    /// used strictly at cell centers `(cx, cz)` to orient glacial cirques uphill.
    #[inline]
    fn macro_mountain_core_in(&self, g: &mut [(u64, f64, f64)], x: f64, z: f64) -> f64 {
        let wl = self.p.mountain_wavelength;
        let spur_wx = 260.0 * fbm_in(g, self.s(91), x, z, 1200.0, 2, 0.5);
        let spur_wz = 260.0 * fbm_in(g, self.s(92), x, z, 1200.0, 2, 0.5);
        let sx = x + spur_wx;
        let sz = z + spur_wz;
        let bx = sx + 0.25 * wl * fbm_in(g, self.s(8), sx, sz, wl, 2, 0.5);
        let bz = sz + 0.25 * wl * fbm_in(g, self.s(9), sx, sz, wl, 2, 0.5);
        let belt_raw = fbm_in(g, self.s(4), bx, bz, 2.2 * wl, 3, 0.45);
        let belt_abs = (belt_raw * belt_raw + 0.000_064).sqrt() - 0.008;
        let belt = 1.0 - belt_abs * 3.2;
        let blob = fbm_in(g, self.s(10), sx, sz, wl, 3, 0.5);
        let lo_belt = self.p.range_edges.0 - 0.16;
        let t_belt = ((belt - lo_belt) / (1.0 - lo_belt).max(0.20)).clamp(0.0, 1.0);
        let belt_core = t_belt.powf(1.55);
        let u_blob = ((blob - (self.p.range_edges.1 - 0.16)) / 0.30).max(0.0);
        let p_blob = u_blob.powf(1.65);
        let blob_core = p_blob / (0.45 + p_blob);
        smax_unit(belt_core, blob_core, 0.08)
    }

    /// Cached cell-local uphill unit vector `(ux, uz, slope_ok)` for cirque cell `(gi, gj)` at
    /// `(cx, cz)`. Strictly a deterministic function of `(self.id, gi, gj)` -> zero seams.
    #[inline]
    fn cirque_cell_grad_in(
        &self,
        g: &mut [(u64, f64, f64)],
        gi: i64,
        gj: i64,
        cx: f64,
        cz: f64,
    ) -> (f64, f64, f64) {
        const H_GRAD: f64 = 80.0;
        let slot_idx = ((gi as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ (gj as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F)) as usize
            & (CIRQUE_GRAD_SLOTS - 1);
        let hit = CIRQUE_GRAD.with(|c| {
            let e = c.borrow()[slot_idx];
            if e.id == self.id && e.gi == gi && e.gj == gj {
                Some((e.ux, e.uz, e.slope_ok))
            } else {
                None
            }
        });
        if let Some(res) = hit {
            return res;
        }
        let gx = self.macro_mountain_core_in(g, cx + H_GRAD, cz)
            - self.macro_mountain_core_in(g, cx - H_GRAD, cz);
        let gz = self.macro_mountain_core_in(g, cx, cz + H_GRAD)
            - self.macro_mountain_core_in(g, cx, cz - H_GRAD);
        let g_len = gx.hypot(gz);
        let slope_ok = smoothstep(g_len, 0.004, 0.025);
        let (ux, uz) = if slope_ok > 0.0 && g_len > 0.0 {
            (gx / g_len, gz / g_len)
        } else {
            (0.0, 0.0)
        };
        CIRQUE_GRAD.with(|c| {
            c.borrow_mut()[slot_idx] = CirqueGradSlot {
                id: self.id,
                gi,
                gj,
                ux,
                uz,
                slope_ok,
            };
        });
        (ux, uz, slope_ok)
    }

    #[cfg(test)]
    #[inline]
    fn cirque_cell_grad(&self, gi: i64, gj: i64, cx: f64, cz: f64) -> (f64, f64, f64) {
        GRADIENTS.with(|g| self.cirque_cell_grad_in(&mut g.borrow_mut(), gi, gj, cx, cz))
    }

    /// Cellular 3x3 aspect-oriented open-mouth glacial armchair cirque field in `[0, 1]`.
    /// Each cell `(gi, gj)` orients its steep headwall uphill along `∇macro_mountain_core(cx, cz)`
    /// (`1.15x` uphill compression) and opens downhill into a gentle glacial outlet chute
    /// (`0.65x` downhill stretch, `1.77x` headwall-to-mouth steepness asymmetry), with a lobate
    /// headwall talus fillet restricted to the uphill amphitheater so the downhill exit stays open.
    ///
    /// Support bound: `R_MAX / 0.65 = 0.9538 * S < 1.15 * S` -> provably ZERO 520m cell seams.
    fn cirque_field_in(&self, g: &mut [(u64, f64, f64)], x: f64, z: f64) -> f64 {
        const S: f64 = 520.0;
        const R_MIN: f64 = 0.38 * S;
        const R_SPAN: f64 = 0.24 * S;
        const R_MAX: f64 = 0.62 * S;
        const DOWN_SCALE: f64 = 0.65;
        const UP_SCALE: f64 = 1.15;

        let (ci, cj) = ((x / S).floor() as i64, (z / S).floor() as i64);
        let seed = self.s(97);
        let mut acc = 0.0;
        for dj in -1..=1 {
            for di in -1..=1 {
                let (gi, gj) = (ci + di, cj + dj);
                let h1 = hash2(seed, gi, gj);
                let h2 = mix(h1);
                let h3 = mix(h2);
                let h4 = mix(h3);
                let strength = smoothstep(unit(h3), 0.15, 0.45) * (0.55 + 0.45 * unit(h4));
                if strength <= 0.0 {
                    continue;
                }
                let cx = (gi as f64 + 0.15 + 0.70 * unit(h1)) * S;
                let cz = (gj as f64 + 0.15 + 0.70 * unit(h2)) * S;
                let r = R_MIN + R_SPAN * unit(mix(h4));
                let dx = x - cx;
                let dz = z - cz;
                let r_bound = r / DOWN_SCALE;
                if dx * dx + dz * dz >= r_bound * r_bound {
                    continue;
                }
                let (ux, uz, slope_ok) = self.cirque_cell_grad_in(g, gi, gj, cx, cz);
                if slope_ok <= 0.0 {
                    continue;
                }
                let u_up = (dx * ux + dz * uz) / r;
                let u_lat = (-dx * uz + dz * ux) / r;
                let r_arm = if u_up >= 0.0 {
                    (u_up * UP_SCALE).hypot(u_lat)
                } else {
                    (u_up * DOWN_SCALE).hypot(u_lat)
                };
                if r_arm < 1.0 {
                    let t = 1.0 - r_arm * r_arm * r_arm;
                    let base_bowl = t * t;
                    // Lobate headwall-to-floor talus apron fillet, restricted to the uphill
                    // amphitheater headwall (`u_up > -0.35`) so the downhill exit stays open.
                    let talus_ring = smoothstep(r_arm, 0.30, 0.60)
                        * (1.0 - smoothstep(r_arm, 0.66, 0.94))
                        * smoothstep(u_up, -0.35, 0.15);
                    let mut profile = if talus_ring > 0.0 {
                        let lobes = 3.0 + (h4 & 3) as f64;
                        let phase = unit(mix(h3)) * std::f64::consts::TAU;
                        let fan_lobe =
                            0.65 + 0.35 * (0.5 + 0.5 * (u_lat.atan2(u_up) * lobes + phase).sin());
                        (base_bowl - 0.16 * talus_ring * fan_lobe).max(0.0)
                    } else {
                        base_bowl
                    };
                    // Spec E4: Cirque-floor overdeepened tarn saucer (keeps downhill mouth open).
                    if r_arm < 0.55 {
                        let q_tarn = 1.0 - (r_arm / 0.55).powi(2);
                        profile = (profile
                            + 0.10 * q_tarn * q_tarn * smoothstep(u_up, -0.25, 0.20))
                        .min(1.0);
                    }
                    // Flare the lateral mouth wings cleanly into flanking spurs while keeping the
                    // downhill centerline (`|u_lat| < 0.25`) 100% open into the glacial trough.
                    let mouth_wing_taper = 1.0
                        - 0.35
                            * smoothstep(-u_up, 0.20, 0.95)
                            * smoothstep(u_lat.abs(), 0.25, 0.80);
                    let bowl = strength * slope_ok * (r / R_MAX) * profile * mouth_wing_taper;
                    acc = smax_unit(acc, bowl, 0.08);
                }
            }
        }
        acc
    }

    #[cfg(test)]
    fn cirque_field(&self, x: f64, z: f64) -> f64 {
        GRADIENTS.with(|g| self.cirque_field_in(&mut g.borrow_mut(), x, z))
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

    /// Domain-warped, two-tier caprock-and-talus plateau shaping for lowland uplands.
    /// Replaces uniform 9 km upland domes with flat caprock tables, mid-slope talus benches,
    /// steep-but-playable rimrock scarps, and inter-mesa box canyons / outlier buttes.
    /// Takes a caller-borrowed `GRADIENTS` slice to avoid `RefCell` re-entrancy inside `uplift`.
    fn upland_plateau_in(
        &self,
        g: &mut [(u64, f64, f64)],
        x: f64,
        z: f64,
        u_prov: f64,
    ) -> f64 {
        if u_prov <= 1e-5 {
            return 0.0;
        }
        let wx = x + 160.0 * fbm_in(g, self.s(110), x, z, 1100.0, 2, 0.5);
        let wz = z + 160.0 * fbm_in(g, self.s(111), x, z, 1100.0, 2, 0.5);
        let m_raw = fbm_in(g, self.s(112), wx, wz, 850.0, 2, 0.5)
            + 0.10 * fbm_in(g, self.s(113), wx, wz, 340.0, 2, 0.5);
        let p = (0.45 * u_prov + 0.55 * smoothstep(m_raw, -0.18, 0.24)).clamp(0.0, 1.0);
        // Concave talus apron -> lower sandstone riser -> mid talus bench -> upper caprock scarp
        // -> broad flat caprock tableland with subtle resistant rim lip.
        let talus = 0.22 * (p / 0.38).min(1.0).powf(1.35);
        let lower_scarp = 0.34 * smoothstep(p, 0.38, 0.54);
        let mid_bench = 0.04 * smoothstep(p, 0.54, 0.64);
        let cap_scarp = 0.37 * smoothstep(p, 0.64, 0.80);
        let table = 0.03 * smoothstep(p, 0.80, 1.0);
        let rim_lip =
            0.025 * smoothstep(p, 0.77, 0.82) * (1.0 - smoothstep(p, 0.82, 0.91));
        let profile_sed = talus + lower_scarp + mid_bench + cap_scarp + table + rim_lip;
        let profile = if u_prov > 0.20 {
            let sed = self.tectonic_sedimentary_in(g, x, z);
            let basalt_prov = self.basalt_province_in(g, x, z, sed);
            if basalt_prov > 1e-4 {
                let v_b = (p * 6.0).max(0.0);
                let kb = v_b.floor();
                let fr_b = v_b - kb;
                let frac_w = 0.06
                    * basalt_prov
                    * fbm_in(g, self.s(173), x, z, 180.0, 2, 0.5)
                    * smoothstep(fr_b, 0.62, 0.80)
                    * (1.0 - smoothstep(fr_b, 0.88, 0.98));
                let step_b = (kb
                    + 0.08 * fr_b
                    + 0.92 * smoothstep((fr_b + frac_w).clamp(0.0, 1.0), 0.72, 0.94))
                    / 6.0;
                lerp(basalt_prov * smoothstep(u_prov, 0.20, 0.45), profile_sed, step_b)
            } else {
                profile_sed
            }
        } else {
            profile_sed
        };
        1.12 * profile * smoothstep(u_prov, 0.0, 0.22)
    }

    /// Smooth `[0, 1]` indicator of canyon-forming sedimentary provinces (lowland plateaus and
    /// mesa / terraced / badlands mountain forms), evaluated in field-warped coordinates.
    /// Reuses cached `upland_raw` (`fbm(s(32), 9000m)`) and `form_weights` when already computed.
    pub(super) fn canyon_zone(
        &self,
        x: f64,
        z: f64,
        upland_raw: &mut Option<f64>,
        form_w: &mut Option<[f64; 6]>,
    ) -> f64 {
        let (raw, w) = match (*upland_raw, *form_w) {
            (Some(raw), Some(w)) => (raw, w),
            _ => GRADIENTS.with(|g| {
                let mut g = g.borrow_mut();
                debug_assert_eq!(g.len(), GRADIENT_SLOTS);
                let raw = *upland_raw
                    .get_or_insert_with(|| fbm_in(&mut g, self.s(32), x, z, 9000.0, 2, 0.5));
                let w = *form_w.get_or_insert_with(|| self.form_weights_in(&mut g, x, z));
                (raw, w)
            }),
        };
        let upland_prov = smoothstep(raw, 0.06, 0.26);
        let form_canyon = (w[3] + w[4] + 0.7 * w[5]).min(1.0);
        upland_prov.max(form_canyon)
    }

    /// Returns `(sedimentary_flatness, erodibility)` at world coordinates `(x, z)` given the
    /// column's `coast` factor in `[0, 1]`:
    /// - `sedimentary_flatness` (`canyon_zone` in `[0, 1]`): drives flat-lying strata & ledge boost.
    /// - `erodibility` in `[0.25, 1.0]`: attenuates alpine-trained CNN amplitude on flat Mesa
    ///   caprock (`0.30x`) and rocky sea cliffs (`0.45x`) while keeping 1.0x on Alpine/Badlands.
    pub(crate) fn lithology_at_world(&self, x: f64, z: f64, coast: f32) -> (f32, f32) {
        let (wx, wz) = self.warp(x + self.p.origin.0, z + self.p.origin.1);
        let (tx, lx, fx) = macro_tile::tile_coords(wx);
        let (tz, lz, fz) = macro_tile::tile_coords(wz);
        let tile = self.get_shape_tile(tx, tz);
        let cx = macro_tile::cr_weights(fx);
        let cz = macro_tile::cr_weights(fz);
        let canyon_zone = if tile.any_canyon {
            macro_tile::bicubic_eval(&tile.canyon_zone, lx, lz, &cx, &cz).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let mesa_protect =
            macro_tile::bicubic_eval(&tile.mesa_protect, lx, lz, &cx, &cz).clamp(0.0, 1.0);
        let bluff_coast = if coast > 1e-4 {
            let bluff = macro_tile::bicubic_eval(&tile.bluff, lx, lz, &cx, &cz).clamp(0.0, 1.0);
            bluff * f64::from(coast.clamp(0.0, 1.0))
        } else {
            0.0
        };
        let erodibility =
            ((1.0 - 0.70 * mesa_protect) * (1.0 - 0.55 * bluff_coast)).clamp(0.25, 1.0);
        (canyon_zone as f32, erodibility as f32)
    }

    /// Sedimentary plateau / canyon flatness (`canyon_zone` in `[0, 1]`) at world `(x, z)`:
    /// `0.0` = alpine folded nappes, `1.0` = flat-lying sedimentary plateau beds.
    /// Matches [`Self::lithology_at_world`]'s first return value bit-for-bit.
    #[must_use]
    pub fn sedimentary_flatness_at(&self, x: f64, z: f64) -> f32 {
        self.lithology_at_world(x, z, 0.0).0
    }

    /// Stepped talus/cliff sedimentary canyon wall profile (inner gorge cliff -> mid-canyon
    /// talus bench -> upper caprock rimrock cliff -> shoulder), transitioning on deep canyons
    /// (`depth > 55m`, Spec E3) to a crisp 3-tier inner-gorge + esplanade + rimrock profile.
    #[inline]
    fn canyon_stepped_profile_with_wiggle(wiggle_n: f64, t: f64, depth: f64) -> f64 {
        // Subtle organic rimrock scallop wiggle (strictly 0 on the flat floor and outer edge).
        let wiggle = 0.055
            * wiggle_n
            * smoothstep(t, 0.06, 0.22)
            * (1.0 - smoothstep(t, 0.78, 0.96));
        let tc = (t + wiggle).clamp(0.0, 1.0);
        let p_existing = 0.36 * smoothstep(tc, 0.10, 0.32)
            + 0.12 * smoothstep(tc, 0.32, 0.60)
            + 0.44 * smoothstep(tc, 0.60, 0.84)
            + 0.08 * smoothstep(tc, 0.84, 1.0);
        let gorge_w = smoothstep(depth, 55.0, 140.0);
        if gorge_w > 1e-4 {
            let p_gorge = 0.42 * smoothstep(tc, 0.04, 0.22)
                + 0.08 * smoothstep(tc, 0.22, 0.54)
                + 0.44 * smoothstep(tc, 0.54, 0.78)
                + 0.06 * smoothstep(tc, 0.78, 1.00);
            lerp(gorge_w, p_existing, p_gorge)
        } else {
            p_existing
        }
    }

    /// Valley wall profile blending standard power-law valleys with stepped talus/cliff incised
    /// canyon walls. Always maps `t = 0 -> 0` and `t = 1 -> 1`, and fades to the standard profile
    /// near sea level or shallow valleys so rivers, estuaries, and coasts remain untouched.
    #[cfg_attr(not(test), allow(dead_code))]
    #[inline]
    pub(super) fn canyon_wall_profile(
        &self,
        level: u8,
        xb: f64,
        zb: f64,
        t: f64,
        depth: f64,
        bed: f64,
        zone: f64,
    ) -> f64 {
        let p_std = t.powf(self.p.level_power[level as usize]);
        if level > 2 || zone <= 1e-4 || depth <= 24.0 || bed <= 66.0 {
            return p_std;
        }
        let canyon = if level == 2 {
            0.55 * smoothstep(zone, 0.30, 0.65)
                * smoothstep(depth, 24.0, 72.0)
                * smoothstep(bed, 72.0, 105.0)
        } else {
            0.78 * zone * smoothstep(depth, 24.0, 72.0) * smoothstep(bed, 66.0, 88.0)
        };
        if canyon <= 1e-4 {
            return p_std;
        }
        let wiggle_salt = match level {
            0 => self.s(118),
            1 => self.s(119),
            _ => self.s(177),
        };
        let wiggle_n = fbm(wiggle_salt, xb, zb, 300.0, 2, 0.5);
        let p_canyon = Self::canyon_stepped_profile_with_wiggle(wiggle_n, t, depth);
        lerp(canyon, p_std, p_canyon)
    }

    /// Two-scale coalescing lobate talus/scree apron noise evaluated once per column in
    /// `carve` / `hk_carve_traced` when inside a glacial valley (`bed > 190 && depth > 70`).
    #[inline]
    pub(super) fn scree_noise(&self, x: f64, z: f64, h: f64) -> f64 {
        if h > 190.0 {
            let coarse = 0.5 + 0.5 * fbm(self.s(89), x, z, 260.0, 2, 0.5);
            let fine = 0.5 + 0.5 * fbm(self.s(90), x, z, 110.0, 2, 0.5);
            0.65 * coarse + 0.35 * fine
        } else {
            0.0
        }
    }

    /// Unified valley cross-section cut shared in lockstep by `carve` and `hk_carve_traced`:
    /// - Non-sedimentary lowlands (`bed <= 85, zone == 0`) and coasts/estuaries (`bed <= 66`):
    ///   bit-exact original power profile.
    /// - High alpine (`bed > 240`, deep): classic U-shaped glacial trough (broad flat floor,
    ///   steep smooth parabolic walls with trough shoulder, subtle lobate scree skirt at wall foot).
    /// - Mid-elevation (`bed in 85..240`, deep): crisp V-shaped fluvial canyon transitioning
    ///   smoothly from the glacial U-trough upstream.
    /// - Sedimentary canyon provinces (`level <= 1, depth > 24, bed > 66, zone > 0`): stepped
    ///   caprock/talus canyon benches weighted by `(1.0 - glacial)` so high-alpine glaciated
    ///   U-troughs remain smooth U-valleys.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn valley_cut(
        &self,
        level: u8,
        xb: f64,
        zb: f64,
        flat: f64,
        ow: f64,
        d: f64,
        bed: f64,
        h: f64,
        scree_n: f64,
        zone: f64,
        fjord: f64,
        wiggle_cache: &mut Option<f64>,
    ) -> f64 {
        let l = level as usize;
        let raw_depth = h - bed;
        let fjord_w = if level <= 1 && fjord > 1e-6 {
            fjord
                * smoothstep(raw_depth, 55.0, 160.0)
                * (1.0 - smoothstep(bed, 120.0, 260.0))
        } else {
            0.0
        };
        // Glacial overdeepening below SEA_LEVEL (floor >= 30.0) in flooded coastal fjords:
        let bed_eff = if fjord_w > 0.0 {
            let overdeep_band =
                smoothstep(bed, 30.0, 58.0) * (1.0 - smoothstep(bed, 78.0, 130.0));
            (bed - 26.0 * fjord_w * overdeep_band).max(30.0)
        } else {
            bed
        };
        let depth = (h - bed_eff).max(0.0);
        let kk = self.p.blend.min(0.5 * depth);
        let pw = self.p.level_power[l];
        let (glacial, t, prof_alpine) = if bed <= 85.0 && fjord_w <= 1e-6 {
            let t = ((d - flat) / (ow - flat)).clamp(0.0, 1.0);
            let p_base = if t == 0.0 || t == 1.0 || pw == 1.0 {
                t
            } else {
                t.powf(pw)
            };
            (0.0, t, p_base)
        } else {
            const U_LEVEL: [f64; 3] = [1.0, 0.95, 0.45];
            let sed_gate = 1.0 - 0.85 * zone;
            let glacial_alpine = smoothstep(bed, 240.0, 520.0)
                * smoothstep(raw_depth, 70.0, 240.0)
                * U_LEVEL[l]
                * sed_gate;
            let glacial_fjord = fjord_w * U_LEVEL[l] * sed_gate;
            let glacial = smax_unit(glacial_alpine, glacial_fjord, 0.08);
            let fluvial_v = smoothstep(bed, 85.0, 190.0)
                * smoothstep(raw_depth, 55.0, 200.0)
                * (1.0 - glacial);

            let flat_eff = flat * (1.0 + 1.6 * glacial - 0.35 * fluvial_v);
            let t = ((d - flat_eff) / (ow - flat_eff)).clamp(0.0, 1.0);
            let p_base = if t == 0.0 || t == 1.0 || pw == 1.0 {
                t
            } else {
                t.powf(pw)
            };
            // Glacial U-trough: flat floor (p'(0)=0), steep mid-wall, smooth trough shoulder.
            let p_u = t * t * (2.44 - 1.44 * t);
            // Fluvial V-canyon: rounded gorge floor (p'(0)=0), straight V-walls (p' ~ 1.05).
            let p_v = ((t * t + 0.0025).sqrt() - 0.05) * 1.051_249_219_725_039_3;
            // Concave lobate talus/scree apron fillet at the foot of steep glacial U-walls:
            // gentle toe onto the U-floor (no convex berm), coalescing smoothly against the lower wall.
            let scree_band = smoothstep(t, 0.0, 0.24) * (1.0 - smoothstep(t, 0.24, 0.58));
            let scree = 0.068 * glacial * scree_band * scree_n;

            let prof = p_base + glacial * (p_u - p_base) + fluvial_v * (p_v - p_base) + scree;
            (glacial, t, prof)
        };
        let prof = if level <= 2 && zone > 1e-4 && depth > 24.0 && bed > 66.0 {
            let eff_zone = zone * (1.0 - glacial);
            if eff_zone > 1e-4 {
                let canyon_w = if level == 2 {
                    0.55 * smoothstep(eff_zone, 0.30, 0.65)
                        * smoothstep(depth, 24.0, 72.0)
                        * smoothstep(bed, 72.0, 105.0)
                } else {
                    0.78 * eff_zone * smoothstep(depth, 24.0, 72.0) * smoothstep(bed, 66.0, 88.0)
                };
                if canyon_w > 1e-4 {
                    let wiggle_salt = match level {
                        0 => self.s(118),
                        1 => self.s(119),
                        _ => self.s(177),
                    };
                    let wiggle_n = *wiggle_cache
                        .get_or_insert_with(|| fbm(wiggle_salt, xb, zb, 300.0, 2, 0.5));
                    let p_canyon = Self::canyon_stepped_profile_with_wiggle(wiggle_n, t, depth);
                    lerp(canyon_w, prof_alpine, p_canyon)
                } else {
                    prof_alpine
                }
            } else {
                prof_alpine
            }
        } else {
            prof_alpine
        };
        // Spec E4: Lateral moraine embankments (valley toes) & breached terminal moraine arcs.
        // Both vanish identically at t == 0 (river floor) and t == 1 (valley rim).
        let mut dh_moraine = 0.0_f64;
        if glacial > 0.15 && fjord_w < 0.35 && t > 0.05 && t < 0.26 {
            let lat_band = smoothstep(t, 0.05, 0.13) * (1.0 - smoothstep(t, 0.14, 0.26));
            let mor_n = 0.45 + 0.55 * fbm(self.s(175), xb, zb, 380.0, 2, 0.5);
            dh_moraine +=
                8.5 * glacial * (1.0 - fjord_w) * smoothstep(depth, 100.0, 260.0) * lat_band * mor_n;
        }
        if bed > 190.0 && bed < 380.0 && fjord_w < 0.99 && t > 0.07 && t < 0.65 && depth > 70.0 {
            let term_band = smoothstep(bed, 190.0, 260.0)
                * (1.0 - smoothstep(bed, 290.0, 380.0))
                * (1.0 - fjord_w)
                * smoothstep(depth, 70.0, 180.0)
                * (1.0 - 0.85 * zone);
            let breach_clear = smoothstep(t, 0.07, 0.18) * (1.0 - smoothstep(t, 0.40, 0.65));
            dh_moraine += 11.0 * term_band * breach_clear * (0.35 + 0.65 * scree_n);
        }
        bed_eff + depth * prof + dh_moraine + kk * smoothstep(t, 0.75, 1.0)
    }

    /// Subtle flat-floored, steep-banked dendritic dry washes / arroyos in arid plateau and
    /// badlands provinces. Strictly faded out near sea level, routed river beds, and high peaks.
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    fn dry_wash_carve(
        &self,
        wx: f64,
        wz: f64,
        u: f64,
        m: f64,
        h: f64,
        floor0: f64,
        dist0: f64,
    ) -> f64 {
        self.dry_wash_carve_cached(wx, wz, u, m, h, floor0, dist0, None)
    }

    /// Batched `dry_wash_carve` reusing cached `upland_raw` (`fbm(s(32), 9000m)`), evaluating
    /// `basin` first so `basin == 0.0` (or `base_gate * basin <= 1e-4`) short-circuits `mesa_zone`
    /// and `upland_zone` inside a single `GRADIENTS` borrow.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn dry_wash_carve_cached(
        &self,
        wx: f64,
        wz: f64,
        u: f64,
        m: f64,
        h: f64,
        floor0: f64,
        dist0: f64,
        upland_raw: Option<f64>,
    ) -> f64 {
        if h <= 78.0 || h >= 480.0 || m >= 0.45 || dist0 <= 95.0 {
            return h;
        }
        let elev_gate = smoothstep(h, 78.0, 108.0) * (1.0 - smoothstep(h, 360.0, 480.0));
        let calm_gate = 1.0 - smoothstep(m, 0.15, 0.45);
        let rel = ((h - floor0) / (u - floor0).max(1.0)).clamp(0.0, 1.0);
        let away_river = smoothstep(dist0, 95.0, 220.0) * smoothstep(rel, 0.18, 0.38);
        let base_gate = elev_gate * calm_gate * away_river;
        if base_gate <= 1e-4 {
            return h;
        }
        GRADIENTS.with(|g| {
            let mut g = g.borrow_mut();
            debug_assert_eq!(g.len(), GRADIENT_SLOTS);
            // Localized wash-basin patches (~25-30% of arid zones) so dry washes feather out
            // naturally at headwaters and bajadas instead of forming closed rings everywhere.
            // Evaluated first: since `mesa_zone.max(0.75 * upland_zone) <= 1.0`, `basin == 0.0`
            // (and `base_gate * basin <= 1e-4`) guarantees `wash_mask <= 1e-4`.
            let basin = smoothstep(fbm_in(&mut g, self.s(124), wx, wz, 950.0, 2, 0.5), 0.12, 0.42);
            if basin == 0.0 || base_gate * basin <= 1e-4 {
                return h;
            }
            let mesa_zone =
                smoothstep(fbm_in(&mut g, self.s(25), wx, wz, 4200.0, 2, 0.5), -0.10, 0.14);
            let upland_val =
                upland_raw.unwrap_or_else(|| fbm_in(&mut g, self.s(32), wx, wz, 9000.0, 2, 0.5));
            let upland_zone = smoothstep(upland_val, 0.10, 0.30);
            let wash_mask = mesa_zone.max(0.75 * upland_zone) * base_gate * basin;
            if wash_mask <= 1e-4 {
                return h;
            }
            let ax = wx + 52.0 * fbm_in(&mut g, self.s(120), wx, wz, 260.0, 2, 0.5);
            let az = wz + 52.0 * fbm_in(&mut g, self.s(121), wx, wz, 260.0, 2, 0.5);
            let a1 = fbm_in(&mut g, self.s(122), ax, az, 400.0, 2, 0.5).abs();
            let w1 = 1.0 - smoothstep(a1, 0.014, 0.082);
            let a2 = fbm_in(&mut g, self.s(123), ax, az, 175.0, 2, 0.5).abs();
            let w2 = (1.0 - smoothstep(a2, 0.016, 0.085)) * smoothstep(a1, 0.25, 0.04);
            // Spec E3: Deeper arid slot washes on high plateaus (`h > 115 && dist0 > 130`).
            let slot_boost = if h > 115.0 && dist0 > 130.0 {
                1.0 + 1.1
                    * smoothstep(
                        fbm_in(&mut g, self.s(174), wx, wz, 600.0, 2, 0.5),
                        0.15,
                        0.55,
                    )
                    * smoothstep(h, 115.0, 210.0)
                    * smoothstep(dist0, 130.0, 220.0)
            } else {
                1.0
            };
            let raw_depth = (4.8 * w1 + 2.2 * w2 * (1.0 - 0.5 * w1)) * wash_mask * slot_boost;
            let max_safe = (h - 72.0).min(h - (floor0 + 4.0)).max(0.0);
            h - raw_depth.min(max_safe)
        })
    }

    /// Carve one level into `h` at (x, z): every stream nearby cuts its own valley and the
    /// lowest cut wins, so the surface stays continuous and ridges form where two valleys meet.
    /// Returns the new height, and the distance to and bed height of the nearest stream.
    /// Populate `WIN_F9[level]` for drainage cell `(ci, cj)` if not already resident, compacting
    /// non-sink segments into `pre[..n_pre]` with precomputed AABBs and `ow_max`.
    pub(super) fn ensure_carve_win(&self, level: u8, ci: i32, cj: i32) {
        let l = level as usize;
        let hit = WIN_F9.with(|wins| {
            wins.borrow()[l]
                .as_ref()
                .is_some_and(|c| c.id == self.id && c.ci == ci && c.cj == cj)
        });
        if hit {
            return;
        }
        let sp = self.p.level_spacing[l];
        let w = self.p.level_width[l] * sp;
        let mut segs = [self.seg(level, ci - 2, cj - 2); 25];
        let mut pre = [PreSeg::EMPTY; 25];
        let mut n_pre = 0usize;
        for dj in -2..=2 {
            for di in -2..=2 {
                let s = self.seg(level, ci + di, cj + dj);
                segs[((dj + 2) * 5 + di + 2) as usize] = s;
                if !(s.ax == s.bx && s.az == s.bz) {
                    let ow_max = w * (0.55 + 0.15 * f64::from(s.oa.max(s.ob)));
                    pre[n_pre] = PreSeg {
                        seg: s,
                        min_x: s.ax.min(s.bx),
                        max_x: s.ax.max(s.bx),
                        min_z: s.az.min(s.bz),
                        max_z: s.az.max(s.bz),
                        ow_max,
                        min_bed: s.fa.min(s.fb),
                    };
                    n_pre += 1;
                }
            }
        }
        WIN_F9.with(|wins| {
            wins.borrow_mut()[l] = Some(CarveWin {
                id: self.id,
                ci,
                cj,
                segs,
                pre,
                n_pre,
            });
        });
    }

    #[allow(clippy::too_many_arguments)]
    fn carve(
        &self,
        level: u8,
        x: f64,
        z: f64,
        h: f64,
        zone_cache: &mut Option<f64>,
        upland_raw: &mut Option<f64>,
        form_w: &mut Option<[f64; 6]>,
    ) -> (f64, f64, f64) {
        let l = level as usize;
        let sp = self.p.level_spacing[l];
        let (orig_x, orig_z) = (x, z);
        // Bend the streams: each level samples its grid through its own gentle warp.
        let (x, z) = GRADIENTS.with(|g| {
            let mut g = g.borrow_mut();
            let a = 0.22 * sp;
            let x = x + a * gnoise_in(&mut g, self.s(40 + level as u64), x / (1.3 * sp), z / (1.3 * sp));
            let z = z + a * gnoise_in(&mut g, self.s(50 + level as u64), x / (1.3 * sp), z / (1.3 * sp));
            // A finer bend, so a stream is not a straight line between two grid points.
            let b = self.p.bend * sp;
            let x = x + b * gnoise_in(&mut g, self.s(60 + level as u64), x / (0.4 * sp), z / (0.4 * sp));
            let z = z + b * gnoise_in(&mut g, self.s(70 + level as u64), x / (0.4 * sp), z / (0.4 * sp));
            (x, z)
        });
        let k = self.p.blend;
        let (ci, cj) = ((x / sp).floor() as i32, (z / sp).floor() as i32);
        let w = self.p.level_width[l] * sp;
        self.ensure_carve_win(level, ci, cj);
        let flat = 0.04 * w;
        let mut scree_cache: Option<f64> = None;
        let mut wiggle_cache: Option<f64> = None;
        let mut fjord_cache: Option<f64> = None;
        let (mut out, mut bd, mut bd2, mut bf) = (h, f64::MAX, f64::INFINITY, h);
        WIN_F9.with(|wins| {
            let borrow = wins.borrow();
            let segs = &borrow[l].as_ref().expect("WIN_F9 populated").segs;
            for s in segs {
                if s.ax == s.bx && s.az == s.bz {
                    continue; // a sink: no stream leaves it
                }
                let (d2, t) = seg_dist_sq(x, z, s);
                let bed = lerp(t, s.fa, s.fb);
                let ow = w * (0.55 + 0.15 * lerp(t, s.oa as f64, s.ob as f64));
                let need_carve = bed < h && d2 <= ow * ow;
                if d2 >= bd2 && !need_carve {
                    continue;
                }
                #[allow(
                    clippy::imprecise_flops,
                    reason = "keeps the measured v7 field bit-identical"
                )]
                let d = d2.sqrt();
                if d < bd {
                    bd = d;
                    bd2 = d2;
                    bf = bed;
                }
                if bed < h && d < ow {
                    // The wall eases up to `k` above the ground at the valley's edge, so the
                    // smooth-min below meets the uncarved ground without a crease.
                    // Shallow valleys blend less, so they don't leave a groove of their own.
                    let depth = h - bed;
                    let kk = k.min(0.5 * depth);
                    let scree_n = if bed > 190.0 && depth > 70.0 {
                        *scree_cache.get_or_insert_with(|| self.scree_noise(x, z, h))
                    } else {
                        0.0
                    };
                    let zone = if level <= 2 && bed > 66.0 && depth > 24.0 {
                        *zone_cache.get_or_insert_with(|| {
                            self.canyon_zone(orig_x, orig_z, upland_raw, form_w)
                        })
                    } else {
                        0.0
                    };
                    let fjord = if level <= 1 && depth > 55.0 && bed < 260.0 {
                        *fjord_cache.get_or_insert_with(|| self.fjord_province(orig_x, orig_z))
                    } else {
                        0.0
                    };
                    let cut = self.valley_cut(
                        level,
                        x,
                        z,
                        flat,
                        ow,
                        d,
                        bed,
                        h,
                        scree_n,
                        zone,
                        fjord,
                        &mut wiggle_cache,
                    );
                    out = smin(out, cut, kk);
                }
            }
        });
        (out, bd, bf)
    }

    /// Post-carve coastal geomorphology (away from L0 river mouths/deltas and mountains):
    /// 1. Organic rocky headlands and sheltered pocket coves,
    /// 2. Wave-cut coastal marine terraces and submerged intertidal abrasion platforms,
    /// 3. Shore-parallel barrier islands breached by tidal inlets sheltering shallow lagoons,
    /// 4. Offshore sea stacks and rocky islets with smooth submerged shoal aprons.
    ///
    /// Placed post-carve (`upto == 3`) so the F9 drainage network (`node`/`seg`/`down`/`order`)
    /// and mountain mask `m` stay 100% bit-identical, and every feature attenuates to exact `0.0`
    /// within 180 blocks of L0 river centerlines (`dist0`).
    #[allow(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "self-contained coastal geomorphology pass shared by shape() and hooks.rs"
    )]
    #[cfg(test)]
    fn coastal_geom(
        &self,
        x: f64,
        z: f64,
        h: f64,
        u: f64,
        m: f64,
        c: f64,
        dist0: f64,
        dist1: f64,
    ) -> f64 {
        self.coastal_geom_cached(x, z, h, u, m, c, dist0, dist1, None)
    }

    #[allow(clippy::too_many_arguments)]
    fn coastal_geom_cached(
        &self,
        x: f64,
        z: f64,
        mut h: f64,
        u: f64,
        m: f64,
        c: f64,
        dist0: f64,
        dist1: f64,
        bluff_cached: Option<f64>,
    ) -> f64 {
        if c <= -0.108 || c >= 0.140 || dist0 <= 460.0 || dist1 <= 160.0 {
            return h;
        }
        let delta_away = smoothstep(dist0, 460.0, 620.0) * smoothstep(dist1, 160.0, 300.0);
        let non_mtn = 1.0 - smoothstep(m, 0.0, 0.08);
        let mask = delta_away * non_mtn;
        if mask <= 0.0 {
            return h;
        }

        GRADIENTS.with(|g| {
            let mut g = g.borrow_mut();

            // Reuse the regional bluff field from uplift_full() when already evaluated.
            let bluff = bluff_cached.unwrap_or_else(|| {
                smoothstep(fbm_in(&mut g, self.s(26), x, z, 2000.0, 2, 0.5), 0.05, 0.35)
            });
            let sandy = 1.0 - bluff;

            // 1. Organic rocky headlands & sheltered pocket coves tracked to the actual waterline.
            if c > -0.045 && c < 0.140 && h > 46.0 && h < 115.0 {
                let shore_c_env =
                    smoothstep(c, -0.045, -0.012) * (1.0 - smoothstep(c, 0.095, 0.140));
                let shore_h_band =
                    smoothstep(h, 46.0, 58.0) * (1.0 - smoothstep(h, 80.0, 115.0)) * shore_c_env;
                if shore_h_band > 0.0 {
                    let hc_sig = fbm_in(&mut g, self.s(140), x, z, 320.0, 3, 0.5)
                        + 0.40 * fbm_in(&mut g, self.s(141), x, z, 105.0, 2, 0.5);

                    // 1a. Rocky headland promontories jutting seaward from the waterline.
                    // Gate by both `bluff` and uncarved interfluve (`u - h`) + L0 estuary clearance
                    // so headlands form on rocky interfluves, never as domes inside carved river estuaries.
                    let headland_w = smoothstep(hc_sig, 0.05, 0.52);
                    if headland_w > 0.0 {
                        let uncarved = 1.0 - smoothstep(u - h, 4.0, 14.0);
                        let est_clear = smoothstep(dist0, 460.0, 860.0);
                        h += (2.5 + 29.5 * smoothstep(bluff, 0.12, 0.55))
                            * headland_w
                            * shore_h_band
                            * uncarved
                            * est_clear
                            * mask;
                        // Spec E5: Windswept stratified headland crests + wave-cut sea-level bench.
                        if bluff > 0.35 {
                            let bluff_wind = smoothstep(bluff, 0.35, 0.65)
                                * smoothstep(dist0, 620.0, 960.0);
                            let wind_crest = bluff_wind
                                * (8.0 + 14.0 * smoothstep(bluff, 0.45, 0.80))
                                * (0.5 + 0.5 * fbm_in(&mut g, self.s(176), x, z, 180.0, 2, 0.5))
                                * smoothstep(c, -0.015, 0.015)
                                * (1.0 - smoothstep(c, 0.055, 0.105));
                            h += wind_crest * headland_w * shore_h_band * uncarved * est_clear * mask;
                            h += terrace_delta(
                                h,
                                SEA_LEVEL + 2.2,
                                2.4,
                                0.72 * bluff_wind * bluff * headland_w * shore_h_band * uncarved * est_clear * mask,
                            );
                        }
                    }

                    // 1b. Sheltered pocket coves carved into the shoreline with sandy cove heads.
                    // Clamp inland cove_floor >= 62.6 for c > 0.02 so we never carve disconnected
                    // saltwater pits into flattened coastal plains.
                    let cove_w = smoothstep(-hc_sig, 0.06, 0.50);
                    if cove_w > 0.0 {
                        let mut cove_floor = lerp(smoothstep(h, 58.0, 82.0), 56.5, 63.8);
                        if c > 0.02 {
                            cove_floor = cove_floor.max(62.6);
                        }
                        if h > cove_floor {
                            let cut_frac =
                                0.85 * cove_w * shore_h_band * (0.55 + 0.45 * bluff) * mask;
                            h -= (h - cove_floor) * cut_frac;
                        }
                    }
                }
            }

            // 2. Wave-cut coastal terraces & submerged intertidal abrasion platform on coastal slopes.
            if c > -0.025 && c < 0.140 && h > 52.0 && h < 118.0 {
                let terrace_rock = 0.08 + 0.92 * smoothstep(bluff, 0.12, 0.50);
                let warp_y = 3.8 * fbm_in(&mut g, self.s(150), x, z, 850.0, 2, 0.5);

                // 2a. Raised marine wave-cut terraces (two non-overlapping warped benches).
                if h > 64.0 {
                    let pres =
                        smoothstep(fbm_in(&mut g, self.s(151), x, z, 1100.0, 2, 0.5), -0.25, 0.25);
                    let t_band =
                        smoothstep(c, -0.005, 0.012) * (1.0 - smoothstep(c, 0.095, 0.140));
                    let t_mask = terrace_rock * pres * t_band * mask;
                    if t_mask > 0.0 {
                        let y1 = SEA_LEVEL + 12.0 + warp_y;
                        let y2 = SEA_LEVEL + 27.5 + 1.15 * warp_y;
                        h += terrace_delta(h, y1, 6.2, 0.84 * t_mask)
                            + terrace_delta(h, y2, 7.0, 0.76 * t_mask);
                    }
                }

                // 2b. Submerged intertidal wave-cut abrasion platform at headland toes.
                if h < 62.4 && bluff > 0.10 {
                    let p_band =
                        smoothstep(c, -0.025, -0.008) * (1.0 - smoothstep(c, 0.015, 0.045));
                    let h_win = smoothstep(h, 52.0, 58.0) * (1.0 - smoothstep(h, 61.5, 62.4));
                    let p_mask = smoothstep(bluff, 0.10, 0.45) * p_band * h_win * mask;
                    let plat_y = 60.6 + 0.8 * (warp_y / 3.8);
                    h = lerp(0.70 * p_mask, h, plat_y);
                }
            }

            // 3. Barrier islands sheltering shallow coastal lagoons along low-relief sandy shores.
            let mut bar_region = 0.0;
            if sandy > 0.30 && c > -0.072 && c < 0.005 {
                bar_region =
                    smoothstep(fbm_in(&mut g, self.s(146), x, z, 3600.0, 2, 0.5), -0.10, 0.25)
                        * smoothstep(sandy, 0.30, 0.80)
                        * smoothstep(c, -0.072, -0.056)
                        * (1.0 - smoothstep(c, -0.004, 0.005));
                if bar_region > 0.0 {
                    let c_bar = -0.029
                        + 0.011 * fbm_in(&mut g, self.s(147), x, z, 680.0, 2, 0.5)
                        + 0.0065 * fbm_in(&mut g, self.s(148), x, z, 260.0, 2, 0.5);
                    let dune_n = fbm_in(&mut g, self.s(148), x, z, 95.0, 3, 0.5).clamp(-1.0, 1.0);
                    let width_mod =
                        fbm_in(&mut g, self.s(147), x, z, 240.0, 2, 0.5).clamp(-1.0, 1.0);
                    let w_c = 0.0155 + 0.0055 * width_mod + 0.0025 * dune_n;

                    // Tidal inlets: flat 0 plateau inside |inlet_n| < 0.10 keeps cusp away -> C1-smooth.
                    let inlet_n = fbm_in(&mut g, self.s(149), x, z, 620.0, 2, 0.5);
                    let not_inlet = smoothstep(inlet_n.abs(), 0.10, 0.25);

                    // 3a. Shallow coastal lagoon behind the barrier (scoured slightly at tidal inlets).
                    let lagoon_band = smoothstep(c, c_bar - 0.3 * w_c, c_bar + 0.7 * w_c)
                        * (1.0 - smoothstep(c, -0.005, 0.004));
                    let lagoon_mask = bar_region * lagoon_band * mask;
                    if lagoon_mask > 0.0 && h < 62.2 {
                        let lagoon_floor =
                            57.8 + 2.0 * fbm_in(&mut g, self.s(147), x, z, 220.0, 2, 0.5)
                                - 2.2 * (1.0 - not_inlet);
                        let sub_w = 1.0 - smoothstep(h, 60.5, 62.2);
                        h = lerp(0.85 * lagoon_mask * sub_w, h, lagoon_floor);
                    }

                    // 3b. Shore-parallel sandy barrier island ridge (y ~ 64.6..68.4 -> Beach biome).
                    let u_bar = ((c - c_bar) / w_c).abs();
                    if u_bar < 1.0 && not_inlet > 0.0 {
                        let v = 1.0 - u_bar * u_bar;
                        let b_cross = v * v;
                        let bar_t = bar_region * not_inlet * b_cross * mask;
                        let y_bar = SEA_LEVEL + 1.6 + 3.6 * (0.5 + 0.5 * dune_n);
                        h = lerp(bar_t, h, y_bar.max(h));
                    }
                }
            }

            // 4. Offshore sea stacks & rocky islets (archipelagos) inside c in (-0.108, -0.010)
            // so Column.coast >= 0.55 everywhere and erosion_cnn::shore_safety == 0.0 identically.
            if c > -0.108 && c < -0.010 {
                let arch_shelf =
                    smoothstep(c, -0.108, -0.080) * (1.0 - smoothstep(c, -0.020, -0.010));
                // Spec E5: Couple sea stacks to offshore projections of rocky headland tips.
                let hc_sig_offshore = fbm_in(&mut g, self.s(140), x, z, 320.0, 3, 0.5);
                let arch_cluster = smoothstep(
                    fbm_in(&mut g, self.s(142), x, z, 950.0, 2, 0.5)
                        + 0.35 * bluff
                        + 0.30 * smoothstep(hc_sig_offshore, 0.0, 0.45),
                    -0.05,
                    0.38,
                );
                let env = arch_shelf * arch_cluster * (1.0 - 0.85 * bar_region) * mask;
                if env > 0.0 {
                    let weather = fbm_in(&mut g, self.s(145), x, z, 24.0, 2, 0.5).clamp(-1.0, 1.0);
                    let shape_lobe =
                        fbm_in(&mut g, self.s(142), x, z, 75.0, 2, 0.5).clamp(-1.0, 1.0);
                    let pillar_env = smoothstep(env, 0.12, 0.50);

                    let eval_cells = |salt: u64,
                                      cell: f64,
                                      prob: f64,
                                      r_min: f64,
                                      r_max: f64,
                                      shoal_mult: f64,
                                      y_min: f64,
                                      y_max: f64,
                                      steep_edge: f64,
                                      lobe_amp: f64|
                     -> (f64, f64) {
                        let (ci, cj) = ((x / cell).floor() as i64, (z / cell).floor() as i64);
                        let (mut shoal_max, mut peak_max) = (0.0f64, 0.0f64);
                        for dj in -1..=1 {
                            for di in -1..=1 {
                                let h0 = hash2(self.s(salt), ci + di, cj + dj);
                                if unit(h0) >= prob {
                                    continue;
                                }
                                let h1 = mix(h0);
                                let h2 = mix(h1);
                                let h3 = mix(h2);
                                let h4 = mix(h3);
                                let cx = ((ci + di) as f64 + 0.18 + 0.64 * unit(h1)) * cell;
                                let cz = ((cj + dj) as f64 + 0.18 + 0.64 * unit(h2)) * cell;
                                let dx = x - cx;
                                let dz = z - cz;
                                let r_core = lerp(unit(h3), r_min, r_max);
                                let r_shoal = r_core * shoal_mult;
                                if dx * dx + dz * dz >= r_shoal * r_shoal * 2.25 {
                                    continue;
                                }
                                let ang = unit(h4) * std::f64::consts::TAU;
                                let (ca, sa) = (ang.cos(), ang.sin());
                                let rx = dx * ca + dz * sa;
                                let rz = (-dx * sa + dz * ca) * (1.0 + 0.30 * unit(mix(h4)));
                                let d_smooth = (rx * rx + rz * rz).sqrt();
                                let perturb =
                                    (1.0 + 0.12 * weather + lobe_amp * shape_lobe).max(0.72);
                                let d_rock = d_smooth * perturb;

                                if d_smooth < r_shoal {
                                    let s_sh = smoothstep(1.0 - d_smooth / r_shoal, 0.0, 1.0);
                                    shoal_max = 1.0 - (1.0 - shoal_max) * (1.0 - s_sh);
                                }
                                if d_rock < r_core {
                                    let t = 1.0 - d_rock / r_core;
                                    let s_p = smoothstep(t, 0.0, steep_edge);
                                    let y_top = lerp(unit(mix(h3)), y_min, y_max) + 2.4 * weather;
                                    let lift = s_p * (y_top - 59.5);
                                    peak_max = smax_pos(peak_max, lift, 3.0);
                                }
                            }
                        }
                        (shoal_max, peak_max)
                    };

                    // 4a. Sea stacks: steep rocky spires (Spec E5: taller crowns + sharper shoulders on bluffs).
                    let stack_ymax = lerp(bluff, 88.0, 98.0);
                    let stack_edge = lerp(bluff, 0.85, 0.76);
                    let (sh_s, pk_s) = eval_cells(
                        143,
                        72.0,
                        0.50,
                        12.0,
                        22.0,
                        2.35,
                        72.0,
                        stack_ymax,
                        stack_edge,
                        0.05,
                    );
                    // 4b. Rocky islets: broader organic island clusters (diam 52-116b, y ~ 69..84).
                    let (sh_i, pk_i) =
                        eval_cells(144, 180.0, 0.45, 26.0, 58.0, 1.80, 69.0, 84.0, 0.88, 0.14);

                    let shoal_w = (1.0 - (1.0 - sh_s) * (1.0 - sh_i)) * env;
                    let peak_lift = smax_pos(pk_s, pk_i, 3.5) * pillar_env;

                    if shoal_w > 0.0 {
                        let shoal_y = 59.8 + 1.2 * weather;
                        h = lerp(shoal_w, h, shoal_y.max(h));
                    }
                    if peak_lift > 0.0 {
                        h += peak_lift;
                        // Spec E5: Double wave-eroded strata notches on high-bluff sea stacks.
                        let stack_w =
                            smoothstep(pk_s * pillar_env, 1.0, 8.0) * smoothstep(bluff, 0.20, 0.65);
                        if stack_w > 0.0 {
                            h += terrace_delta(h, 71.0, 3.2, 0.68 * stack_w)
                                + terrace_delta(h, 82.0, 3.5, 0.62 * stack_w);
                        }
                    }
                }
            }
        });

        h
    }

    /// Fast `carve` using pre-interpolated bend-warped coordinates `(lx, lz)`, `zone`, and `fjord`
    /// from [`macro_tile::MacroShapeTile`] (0 warp/zone/fjord noise calls per column!).
    #[allow(clippy::too_many_arguments)]
    fn carve_with_macro(
        &self,
        level: u8,
        lx: f64,
        lz: f64,
        h: f64,
        zone_val: f64,
        fjord_val: f64,
    ) -> (f64, f64, f64) {
        let l = level as usize;
        let sp = self.p.level_spacing[l];
        let k = self.p.blend;
        let (ci, cj) = ((lx / sp).floor() as i32, (lz / sp).floor() as i32);
        let w = self.p.level_width[l] * sp;
        self.ensure_carve_win(level, ci, cj);
        let flat = 0.04 * w;
        let mut scree_cache: Option<f64> = None;
        let mut wiggle_cache: Option<f64> = None;
        let (mut out, mut bd, mut bd2, mut bf) = (h, f64::MAX, f64::INFINITY, h);
        WIN_F9.with(|wins| {
            let borrow = wins.borrow();
            let win = borrow[l].as_ref().expect("WIN_F9 populated");
            for ps in &win.pre[..win.n_pre] {
                let dx = if lx < ps.min_x {
                    ps.min_x - lx
                } else if lx > ps.max_x {
                    lx - ps.max_x
                } else {
                    0.0
                };
                let dz = if lz < ps.min_z {
                    ps.min_z - lz
                } else if lz > ps.max_z {
                    lz - ps.max_z
                } else {
                    0.0
                };
                let box_d2 = dx * dx + dz * dz;
                if level == 2 {
                    if ps.min_bed >= h || box_d2 > ps.ow_max * ps.ow_max {
                        continue;
                    }
                } else if box_d2 >= bd2 && (ps.min_bed >= h || box_d2 > ps.ow_max * ps.ow_max) {
                    continue;
                }
                let s = &ps.seg;
                let (d2, t) = seg_dist_sq(lx, lz, s);
                let bed = lerp(t, s.fa, s.fb);
                let ow = w * (0.55 + 0.15 * lerp(t, s.oa as f64, s.ob as f64));
                let need_carve = bed < h && d2 <= ow * ow;
                if d2 >= bd2 && !need_carve {
                    continue;
                }
                #[allow(
                    clippy::imprecise_flops,
                    reason = "keeps the measured v7 field bit-identical"
                )]
                let d = d2.sqrt();
                if d < bd {
                    bd = d;
                    bd2 = d2;
                    bf = bed;
                }
                if bed < h && d < ow {
                    let depth = h - bed;
                    let kk = k.min(0.5 * depth);
                    let scree_n = if bed > 190.0 && depth > 70.0 {
                        *scree_cache.get_or_insert_with(|| self.scree_noise(lx, lz, h))
                    } else {
                        0.0
                    };
                    let zone = if level <= 2 && bed > 66.0 && depth > 24.0 {
                        zone_val
                    } else {
                        0.0
                    };
                    let fjord = if level <= 1 && depth > 55.0 && bed < 260.0 {
                        fjord_val
                    } else {
                        0.0
                    };
                    let cut = self.valley_cut(
                        level,
                        lx,
                        lz,
                        flat,
                        ow,
                        d,
                        bed,
                        h,
                        scree_n,
                        zone,
                        fjord,
                        &mut wiggle_cache,
                    );
                    out = smin(out, cut, kk);
                }
            }
        });
        (out, bd, bf)
    }

    #[allow(clippy::too_many_arguments)]
    fn dry_wash_carve_with_macro(
        &self,
        wx: f64,
        wz: f64,
        u: f64,
        m: f64,
        h: f64,
        floor0: f64,
        dist0: f64,
        ms: &macro_tile::MacroShapeSample,
    ) -> f64 {
        if !ms.any_dry_wash_basin || h <= 78.0 || h >= 480.0 || m >= 0.45 || dist0 <= 95.0 {
            return h;
        }
        let elev_gate = smoothstep(h, 78.0, 108.0) * (1.0 - smoothstep(h, 360.0, 480.0));
        let calm_gate = 1.0 - smoothstep(m, 0.15, 0.45);
        let rel = ((h - floor0) / (u - floor0).max(1.0)).clamp(0.0, 1.0);
        let away_river = smoothstep(dist0, 95.0, 220.0) * smoothstep(rel, 0.18, 0.38);
        let base_gate = elev_gate * calm_gate * away_river;
        if base_gate <= 1e-4 {
            return h;
        }
        let basin = smoothstep(ms.basin_124, 0.12, 0.42);
        if basin == 0.0 || base_gate * basin <= 1e-4 {
            return h;
        }
        let mesa_zone = smoothstep(ms.mesa_25_w, -0.10, 0.14);
        let upland_zone = smoothstep(ms.upland_raw, 0.10, 0.30);
        let wash_mask = mesa_zone.max(0.75 * upland_zone) * base_gate * basin;
        if wash_mask <= 1e-4 {
            return h;
        }
        GRADIENTS.with(|g| {
            let mut g = g.borrow_mut();
            debug_assert_eq!(g.len(), GRADIENT_SLOTS);
            let ax = wx + 52.0 * fbm_in(&mut g, self.s(120), wx, wz, 260.0, 2, 0.5);
            let az = wz + 52.0 * fbm_in(&mut g, self.s(121), wx, wz, 260.0, 2, 0.5);
            let a1 = fbm_in(&mut g, self.s(122), ax, az, 400.0, 2, 0.5).abs();
            let w1 = 1.0 - smoothstep(a1, 0.014, 0.082);
            let a2 = fbm_in(&mut g, self.s(123), ax, az, 175.0, 2, 0.5).abs();
            let w2 = (1.0 - smoothstep(a2, 0.016, 0.085)) * smoothstep(a1, 0.25, 0.04);
            // Spec E3: Deeper arid slot washes on high plateaus (`h > 115 && dist0 > 130`).
            let slot_boost = if h > 115.0 && dist0 > 130.0 {
                1.0 + 1.1
                    * smoothstep(
                        fbm_in(&mut g, self.s(174), wx, wz, 600.0, 2, 0.5),
                        0.15,
                        0.55,
                    )
                    * smoothstep(h, 115.0, 210.0)
                    * smoothstep(dist0, 130.0, 220.0)
            } else {
                1.0
            };
            let raw_depth = (4.8 * w1 + 2.2 * w2 * (1.0 - 0.5 * w1)) * wash_mask * slot_boost;
            let max_safe = (h - 72.0).min(h - (floor0 + 4.0)).max(0.0);
            h - raw_depth.min(max_safe)
        })
    }

    /// Macro-tile accelerated full shape (`upto == 3`) in warped shape coordinates `(wx, wz)`,
    /// returning `(Shape, lw)`. Shared in lockstep by `surface()`, `compute_column()`,
    /// `hk_column_traced()`, `hk_shape_traced()`, and `hk_height_only()`.
    pub(super) fn shape_macro(&self, wx: f64, wz: f64) -> (Shape, [(f64, f64); 3]) {
        let (tx, lx, fx) = macro_tile::tile_coords(wx);
        let (tz, lz, fz) = macro_tile::tile_coords(wz);
        let tile = self.get_shape_tile(tx, tz);
        let cx = macro_tile::cr_weights(fx);
        let cz = macro_tile::cr_weights(fz);
        let ms = tile.sample_all(self, wx, wz, lx, lz, &cx, &cz);
        let u = if ms.any_dunes_band || ms.any_bathy_band {
            ms.u_base + self.coastal_dunes_and_bathy(wx, wz, ms.c, ms.m, ms.bluff)
        } else {
            ms.u_base
        };
        let (m, c) = (ms.m, ms.c);
        let lw = GRADIENTS.with(|g| {
            let mut g = g.borrow_mut();
            debug_assert_eq!(g.len(), GRADIENT_SLOTS);
            [
                self.level_warp_exact_in(&mut g, 0, wx, wz),
                self.level_warp_exact_in(&mut g, 1, wx, wz),
                self.level_warp_exact_in(&mut g, 2, wx, wz),
            ]
        });
        let mut h = u;
        let (mut floor0, mut dist0, mut dist1) = (u, f64::MAX, f64::MAX);
        for level in 0..3u8 {
            let (nlx, nlz) = lw[level as usize];
            let (nh, d, bed) = self.carve_with_macro(level, nlx, nlz, h, ms.canyon_zone, ms.fjord);
            if level == 0 {
                floor0 = bed.min(u);
                dist0 = d;
            } else if level == 1 {
                dist1 = d;
            }
            h = nh;
        }
        h = self.dry_wash_carve_with_macro(wx, wz, u, m, h, floor0, dist0, &ms);
        if ms.any_coastal_geom {
            h = self.coastal_geom_cached(wx, wz, h, u, m, c, dist0, dist1, Some(ms.bluff));
        }
        (
            Shape {
                height: h,
                uplift: u,
                floor0,
                dist0,
                mountain: m,
                c,
            },
            lw,
        )
    }

    /// Carve the levels above `upto` (exclusive) into the uplift, in warped coordinates.
    /// Exact scalar path used by drainage lattice `node()` (so the drainage DAG is 0-ULP
    /// identical to exact evaluation) and accuracy conformance tests.
    fn shape(&self, x: f64, z: f64, upto: u8) -> Shape {
        let up = self.uplift_full(x, z);
        let (u, m, c) = (up.u, up.m, up.c);
        let mut upland_raw = up.upland_raw;
        let mut form_w = up.form_w;
        let mut zone_cache: Option<f64> = None;
        let mut h = u;
        let (mut floor0, mut dist0, mut dist1) = (u, f64::MAX, f64::MAX);
        for level in 0..upto {
            let (nh, d, bed) = self.carve(
                level,
                x,
                z,
                h,
                &mut zone_cache,
                &mut upland_raw,
                &mut form_w,
            );
            if level == 0 {
                floor0 = bed.min(u);
                dist0 = d;
            } else if level == 1 {
                dist1 = d;
            }
            h = nh;
        }
        if upto == 3 {
            h = self.dry_wash_carve_cached(x, z, u, m, h, floor0, dist0, upland_raw);
            h = self.coastal_geom_cached(x, z, h, u, m, c, dist0, dist1, up.bluff);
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
        let (s, _) = self.shape_macro(wx, wz);
        let above = (s.height - SEA_LEVEL).max(0.0);
        let rock = self.p.detail * (0.3 + 0.7 * s.mountain) * (above / 400.0).min(1.0);
        let h = if rock > 0.0 {
            s.height + rock * fbm(self.s(20), x, z, 150.0, 3, 0.45)
        } else {
            s.height
        };
        (s, h)
    }

    /// Distance to the nearest continuous shoreline (interpolated on the coarse lattice via
    /// marching-squares edge crossings), up to `SHORE_REACH` blocks. Eliminates the 24-block
    /// circular scalloping caused by measuring distance to discrete lattice points.
    fn water_distance(&self, x: f64, z: f64) -> f64 {
        const SHORE_R: i32 = 4;
        const SHORE_DIM: usize = (2 * SHORE_R + 2) as usize;
        let step = f64::from(SHORE_STEP);
        let water_y = SHORE - 0.5;
        let (ci, cj) = ((x / step).floor() as i32, (z / step).floor() as i32);
        let r = (SHORE_REACH / step).ceil() as i32;
        debug_assert_eq!(r, SHORE_R);
        let i0 = ci - r;
        let j0 = cj - r;
        let mut grid = [f32::NAN; SHORE_DIM * SHORE_DIM];
        let mut best2 = SHORE_REACH * SHORE_REACH;

        let pt_seg_dist2 = |ax: f64, az: f64, bx: f64, bz: f64| -> f64 {
            let (dx, dz) = (bx - ax, bz - az);
            let len2 = dx * dx + dz * dz;
            let t = if len2 > 1e-12 {
                (((x - ax) * dx + (z - az) * dz) / len2).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let (cx, cz) = (ax + t * dx - x, az + t * dz - z);
            cx * cx + cz * cz
        };

        for j in cj - r..=cj + r {
            let z0 = f64::from(j) * step;
            let z1 = z0 + step;
            let dz_box = if z < z0 {
                z0 - z
            } else if z > z1 {
                z - z1
            } else {
                0.0
            };
            let dz_box2 = dz_box * dz_box;
            if dz_box2 >= best2 {
                continue;
            }
            let bj = (j - j0) as usize;
            let row0 = bj * SHORE_DIM;
            let row1 = row0 + SHORE_DIM;
            for i in ci - r..=ci + r {
                let x0 = f64::from(i) * step;
                let x1 = x0 + step;
                let dx_box = if x < x0 {
                    x0 - x
                } else if x > x1 {
                    x - x1
                } else {
                    0.0
                };
                let box_d2 = dx_box * dx_box + dz_box2;
                if box_d2 >= best2 {
                    continue;
                }
                let bi = (i - i0) as usize;
                let k00 = row0 + bi;
                let k10 = k00 + 1;
                let k01 = row1 + bi;
                let k11 = k01 + 1;
                if grid[k00].is_nan()
                    || grid[k10].is_nan()
                    || grid[k01].is_nan()
                    || grid[k11].is_nan()
                {
                    let coords = [
                        (k00, i, j),
                        (k10, i + 1, j),
                        (k01, i, j + 1),
                        (k11, i + 1, j + 1),
                    ];
                    let mut misses = [(0usize, 0i32, 0i32); 4];
                    let mut n_miss = 0usize;
                    SHORE_GRID.with(|m| {
                        let m = m.borrow();
                        for &(idx, gi, gj) in &coords {
                            if grid[idx].is_nan() {
                                if let Some(&h) = m.get(&(self.id, gi, gj)) {
                                    grid[idx] = h;
                                } else {
                                    misses[n_miss] = (idx, gi, gj);
                                    n_miss += 1;
                                }
                            }
                        }
                    });
                    if n_miss > 0 {
                        let mut computed = [(0i32, 0i32, 0.0f32); 4];
                        for (dst, &(idx, gi, gj)) in
                            computed[..n_miss].iter_mut().zip(&misses[..n_miss])
                        {
                            let h =
                                self.surface(f64::from(gi) * step, f64::from(gj) * step).1 as f32;
                            grid[idx] = h;
                            *dst = (gi, gj, h);
                        }
                        SHORE_GRID.with(|m| {
                            let mut m = m.borrow_mut();
                            if m.len() > CACHE_CAP {
                                m.clear();
                            }
                            for &(gi, gj, h) in &computed[..n_miss] {
                                m.insert((self.id, gi, gj), h);
                            }
                        });
                    }
                }
                let h00 = f64::from(grid[k00]);
                let h10 = f64::from(grid[k10]);
                let h01 = f64::from(grid[k01]);
                let h11 = f64::from(grid[k11]);
                let w00 = h00 < water_y;
                let w10 = h10 < water_y;
                let w01 = h01 < water_y;
                let w11 = h11 < water_y;
                if !w00 && !w10 && !w01 && !w11 {
                    continue;
                }
                if w00 && w10 && w01 && w11 {
                    if box_d2 < best2 {
                        best2 = box_d2;
                    }
                    continue;
                }
                // Cell straddles the shoreline: collect edge crossings in CCW order.
                let mut pts = [(0.0f64, 0.0f64); 4];
                let mut n = 0usize;
                if w00 != w10 {
                    let t = ((water_y - h00) / (h10 - h00)).clamp(0.0, 1.0);
                    pts[n] = (x0 + t * step, z0);
                    n += 1;
                }
                if w10 != w11 {
                    let t = ((water_y - h10) / (h11 - h10)).clamp(0.0, 1.0);
                    pts[n] = (x1, z0 + t * step);
                    n += 1;
                }
                if w11 != w01 {
                    let t = ((water_y - h01) / (h11 - h01)).clamp(0.0, 1.0);
                    pts[n] = (x0 + t * step, z1);
                    n += 1;
                }
                if w01 != w00 {
                    let t = ((water_y - h00) / (h01 - h00)).clamp(0.0, 1.0);
                    pts[n] = (x0, z0 + t * step);
                    n += 1;
                }
                if n == 2 {
                    let d2 = pt_seg_dist2(pts[0].0, pts[0].1, pts[1].0, pts[1].1);
                    if d2 < best2 {
                        best2 = d2;
                    }
                } else if n == 4 {
                    // Saddle cell: pair adjacent crossings.
                    let d2a = pt_seg_dist2(pts[0].0, pts[0].1, pts[1].0, pts[1].1);
                    let d2b = pt_seg_dist2(pts[2].0, pts[2].1, pts[3].0, pts[3].1);
                    let d2 = d2a.min(d2b);
                    if d2 < best2 {
                        best2 = d2;
                    }
                }
            }
        }
        best2.sqrt()
    }

    /// Single unified column + trace evaluator used by `compute_column` and `hk_column_traced`
    /// (provably 0-ULP bit-identical by construction).
    pub(super) fn eval_column_traced(&self, x: f64, z: f64) -> (Column, hooks::Trace) {
        let (ox, oz) = (x + self.p.origin.0, z + self.p.origin.1);
        let (wx, wz) = self.warp(ox, oz);
        let (wtx, wlx, wfx) = macro_tile::tile_coords(ox);
        let (wtz, wlz, wfz) = macro_tile::tile_coords(oz);
        let wtile = self.get_world_tile(wtx, wtz);
        let wcx = macro_tile::cr_weights(wfx);
        let wcz = macro_tile::cr_weights(wfz);

        let (s, lw) = self.shape_macro(wx, wz);
        let above = (s.height - SEA_LEVEL).max(0.0);
        let rock = self.p.detail * (0.3 + 0.7 * s.mountain) * (above / 400.0).min(1.0);
        let rock_noise = if rock > 0.0 {
            fbm(self.s(20), ox, oz, 150.0, 3, 0.45)
        } else {
            0.0
        };
        let h = s.height + rock * rock_noise;
        let col = self.finish_column_from_world_tile(ox, oz, &s, h, &wtile, wlx, wlz, &wcx, &wcz);
        (
            col,
            hooks::Trace {
                ox,
                oz,
                wx,
                wz,
                lw,
                pre_rock: s.height,
                rock,
                rock_noise,
            },
        )
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub(super) fn finish_column_from_world_tile(
        &self,
        ox: f64,
        oz: f64,
        s: &Shape,
        h: f64,
        wtile: &macro_tile::MacroWorldTile,
        wlx: usize,
        wlz: usize,
        wcx: &[f64; 4],
        wcz: &[f64; 4],
    ) -> Column {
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
            let inland = continents.max(-0.1);
            if h < 69.0 {
                let s23 = macro_tile::bicubic_eval(&wtile.s23, wlx, wlz, wcx, wcz);
                let width = 28.0 + 16.0 * s23.clamp(-1.0, 1.0);
                let d = self.water_distance(ox, oz) / width.max(20.0);
                let lift = smoothstep(h, 64.5, 68.5);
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
        let wind_mask = smoothstep(h, 140.0, 260.0)
            * (1.0 - smoothstep(h, 600.0, 760.0))
            * (1.0 - smoothstep(s.mountain, 0.5, 0.8));
        let wind = if wind_mask > 0.0 {
            let s22 = macro_tile::bicubic_eval(&wtile.s22, wlx, wlz, wcx, wcz);
            wind_mask * smoothstep(s22, 0.0, 0.08)
        } else {
            0.0
        };
        let erosion = erosion + (0.5 - erosion) * wind;
        let calm = 1.0 - smoothstep(s.mountain, 0.0, 0.2);
        let swamp_h = 1.0 - smoothstep(h, 72.0, 100.0);
        let swamp = if swamp_h > 0.0 && calm > 0.0 {
            let s24 = macro_tile::bicubic_eval(&wtile.s24, wlx, wlz, wcx, wcz);
            smoothstep(s24, 0.08, 0.26) * swamp_h * calm
        } else {
            0.0
        };
        let erosion = erosion + (0.72 - erosion) * swamp;
        let mesa_lo = smoothstep(h, 90.0, 130.0);
        let mesa_hi = 1.0 - smoothstep(h, 420.0, 520.0);
        let not_wind = 1.0 - wind;
        let mesa = if mesa_lo > 0.0 && mesa_hi > 0.0 && not_wind > 0.0 && calm > 0.0 {
            let s25 = macro_tile::bicubic_eval(&wtile.s25, wlx, wlz, wcx, wcz);
            smoothstep(s25, -0.08, 0.12) * mesa_lo * mesa_hi * not_wind * calm
        } else {
            0.0
        };
        let erosion = erosion + (-0.05 - erosion) * mesa;
        let continents = continents.max(continents + (0.12 - continents) * wind);
        let pv = -0.75 + 1.7 * rel * (0.3 + 0.7 * high.max(s.mountain));
        let pv = pv.max(pv + (0.05 + 0.4 * rel - pv) * wind);
        let s21 = macro_tile::bicubic_eval(&wtile.s21, wlx, wlz, wcx, wcz);
        let sign = if s21 < 0.0 { -1.0 } else { 1.0 };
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

    fn compute_column(&self, x: f64, z: f64) -> Column {
        self.eval_column_traced(x, z).0
    }

    /// Reference exact scalar evaluator (pre-MacroFieldTile `aeb3b16` formula) kept for
    /// unit-test accuracy verification against `sample_column`.
    #[cfg(test)]
    pub(crate) fn sample_column_exact_reference(&self, x: f64, z: f64) -> Column {
        let (x, z) = (x + self.p.origin.0, z + self.p.origin.1);
        let (wx, wz) = GRADIENTS.with(|g| self.warp_in(&mut g.borrow_mut(), x, z));
        let s = self.shape(wx, wz, 3);
        let above = (s.height - SEA_LEVEL).max(0.0);
        let rock = self.p.detail * (0.3 + 0.7 * s.mountain) * (above / 400.0).min(1.0);
        let h = if rock > 0.0 {
            s.height + rock * fbm(self.s(20), x, z, 150.0, 3, 0.45)
        } else {
            s.height
        };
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
            let inland = continents.max(-0.1);
            if h < 69.0 {
                let width = 28.0 + 16.0 * fbm(self.s(23), x, z, 320.0, 2, 0.5).clamp(-1.0, 1.0);
                let d = self.water_distance(x, z) / width.max(20.0);
                let lift = smoothstep(h, 64.5, 68.5);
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
        let wind_mask = smoothstep(h, 140.0, 260.0)
            * (1.0 - smoothstep(h, 600.0, 760.0))
            * (1.0 - smoothstep(s.mountain, 0.5, 0.8));
        let wind = if wind_mask > 0.0 {
            wind_mask * smoothstep(fbm(self.s(22), x, z, 4500.0, 2, 0.5), 0.0, 0.08)
        } else {
            0.0
        };
        let erosion = erosion + (0.5 - erosion) * wind;
        let calm = 1.0 - smoothstep(s.mountain, 0.0, 0.2);
        let swamp_h = 1.0 - smoothstep(h, 72.0, 100.0);
        let swamp = if swamp_h > 0.0 && calm > 0.0 {
            smoothstep(fbm(self.s(24), x, z, 3600.0, 2, 0.5), 0.08, 0.26) * swamp_h * calm
        } else {
            0.0
        };
        let erosion = erosion + (0.72 - erosion) * swamp;
        let mesa_lo = smoothstep(h, 90.0, 130.0);
        let mesa_hi = 1.0 - smoothstep(h, 420.0, 520.0);
        let not_wind = 1.0 - wind;
        let mesa = if mesa_lo > 0.0 && mesa_hi > 0.0 && not_wind > 0.0 && calm > 0.0 {
            smoothstep(fbm(self.s(25), x, z, 4200.0, 2, 0.5), -0.08, 0.12)
                * mesa_lo
                * mesa_hi
                * not_wind
                * calm
        } else {
            0.0
        };
        let erosion = erosion + (-0.05 - erosion) * mesa;
        let continents = continents.max(continents + (0.12 - continents) * wind);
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

#[cfg(feature = "test-support")]
impl KeenisField {
    /// Audit only: the weights of the mountain forms at a world column, if the formula has a
    /// form selector.
    #[must_use]
    pub fn audit_form_weights(&self, x: f64, z: f64) -> Option<[f64; 6]> {
        let (wx, wz) = self.warp(x + self.p.origin.0, z + self.p.origin.1);
        Some(self.form_weights(wx, wz))
    }
}

pub(crate) mod chunk_batch_field;
pub(crate) mod hooks;
pub(crate) mod macro_tile;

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

    #[test]
    fn water_distance_is_smooth_and_cache_consistent() {
        let f = KeenisField::new(crate::seeds::terrain_seed(1375076194846733617));
        // Along a flat beach transect, marching-squares water_distance changes smoothly (< 2b/step)
        // and repeated queries hit the exact same cached f32 shore grid heights.
        let mut prev: Option<f64> = None;
        for step in 0..80 {
            let x = 8750.0 + f64::from(step) + f.p.origin.0;
            let z = -950.0 + f.p.origin.1;
            let d1 = f.water_distance(x, z);
            let d2 = f.water_distance(x, z);
            assert_eq!(d1.to_bits(), d2.to_bits(), "cache consistency at step {step}");
            if let Some(p) = prev {
                assert!(
                    (d1 - p).abs() <= 1.5,
                    "discontinuous jump at step {step}: {p} -> {d1}"
                );
            }
            prev = Some(d1);
        }
    }

    #[test]
    fn cirque_field_is_seam_free_and_bounded() {
        let f = KeenisField::new(crate::seeds::terrain_seed(42069));
        // Sweep across multiple 520-block cell boundaries in both X and Z.
        for k in -4..=4 {
            let edge = f64::from(k) * 520.0;
            for offset in [-260.0, -100.0, 0.0, 130.0, 310.0] {
                let a = f.cirque_field(edge - 0.05, offset);
                let b = f.cirque_field(edge + 0.05, offset);
                assert!((0.0..=1.0).contains(&a) && (0.0..=1.0).contains(&b));
                assert!(
                    (a - b).abs() < 1e-3,
                    "cirque X-seam at x={edge}, z={offset}: {a} vs {b}"
                );
                let c = f.cirque_field(offset, edge - 0.05);
                let d = f.cirque_field(offset, edge + 0.05);
                assert!((0.0..=1.0).contains(&c) && (0.0..=1.0).contains(&d));
                assert!(
                    (c - d).abs() < 1e-3,
                    "cirque Z-seam at x={offset}, z={edge}: {c} vs {d}"
                );
            }
        }
    }

    #[test]
    fn valley_cut_transitions_u_to_v_and_preserves_lowlands() {
        let f = KeenisField::new(42069);
        let (flat, ow, h): (f64, f64, f64) = (46.0, 800.0, 1100.0);
        // Lowland (bed <= 85, zone == 0): exact original power curve
        let low_bed: f64 = 70.0;
        let low_h: f64 = 200.0;
        let d: f64 = 250.0;
        let t = ((d - flat) / (ow - flat)).clamp(0.0, 1.0);
        let kk = f.p.blend.min(0.5 * (low_h - low_bed));
        let expected = low_bed
            + (low_h - low_bed) * t.powf(f.p.level_power[1])
            + kk * smoothstep(t, 0.75, 1.0);
        assert_eq!(
            f.valley_cut(1, 0.0, 0.0, flat, ow, d, low_bed, low_h, 0.5, 0.0, 0.0, &mut None)
                .to_bits(),
            expected.to_bits()
        );
        // High alpine (bed = 600, depth = 500): U-valley has wider flat floor and deeper lower trough
        // than mid-elevation fluvial V-canyon (bed = 180, depth = 500) at the same relative offset.
        let u_norm = (f.valley_cut(
            1, 0.0, 0.0, flat, ow, 160.0, 600.0, 1100.0, 0.0, 0.0, 0.0, &mut None,
        ) - 600.0)
            / 500.0;
        let v_norm = (f.valley_cut(
            1, 0.0, 0.0, flat, ow, 160.0, 180.0, 680.0, 0.0, 0.0, 0.0, &mut None,
        ) - 180.0)
            / 500.0;
        assert!(
            u_norm < v_norm,
            "expected U-valley floor to stay lower/wider than V-canyon: u={u_norm} v={v_norm}"
        );
        // Smooth join at valley rim (d == ow) equals h + kk (both non-canyon and canyon zones)
        let kk_hi = f.p.blend.min(0.5 * (h - 600.0));
        let rim = f.valley_cut(1, 0.0, 0.0, flat, ow, ow, 600.0, h, 0.5, 0.0, 0.0, &mut None);
        assert!((rim - (h + kk_hi)).abs() < 1e-9, "rim mismatch: {rim}");
        let rim_canyon = f.valley_cut(
            1, 3840.0, 6656.0, flat, ow, ow, 180.0, 680.0, 0.0, 1.0, 0.0, &mut None,
        );
        let kk_mid = f.p.blend.min(0.5 * (680.0 - 180.0));
        assert!(
            (rim_canyon - (680.0 + kk_mid)).abs() < 1e-9,
            "canyon rim mismatch: {rim_canyon}"
        );
    }

    #[test]
    fn canyon_wall_profile_is_continuous_monotone_and_sea_safe() {
        let f = KeenisField::new(crate::seeds::terrain_seed(42069));
        // Below sea level / shallow valleys: exact match to standard t^level_power.
        for &t in &[0.0, 0.25, 0.5, 0.75, 1.0] {
            let p_sea = f.canyon_wall_profile(0, 1234.0, -5678.0, t, 80.0, 64.0, 1.0);
            let p_std = t.powf(f.p.level_power[0]);
            assert_eq!(p_sea.to_bits(), p_std.to_bits(), "sea-safe at t={t}");
            let p_shallow = f.canyon_wall_profile(0, 1234.0, -5678.0, t, 20.0, 140.0, 1.0);
            assert_eq!(p_shallow.to_bits(), p_std.to_bits(), "shallow at t={t}");
        }
        // Deep canyon in a sedimentary zone: pinned at 0 and 1, strictly non-decreasing.
        let p0 = f.canyon_wall_profile(0, 3840.0, 6656.0, 0.0, 180.0, 120.0, 1.0);
        let p1 = f.canyon_wall_profile(0, 3840.0, 6656.0, 1.0, 180.0, 120.0, 1.0);
        assert!((p0 - 0.0).abs() < 1e-12, "p(0)={p0}");
        assert!((p1 - 1.0).abs() < 1e-12, "p(1)={p1}");
        let mut prev = p0;
        for step in 1..=100 {
            let t = f64::from(step) / 100.0;
            let cur = f.canyon_wall_profile(0, 3840.0, 6656.0, t, 180.0, 120.0, 1.0);
            assert!(cur >= prev - 1e-9, "non-monotone at t={t}: {prev} -> {cur}");
            prev = cur;
        }
    }

    #[test]
    fn dry_wash_carve_is_bounded_and_river_sea_safe() {
        let f = KeenisField::new(crate::seeds::terrain_seed(42069));
        // Exact no-op below Y=78, near rivers (dist0 <= 95), and on alpine peaks (m >= 0.45).
        assert_eq!(
            f.dry_wash_carve(5000.0, 5000.0, 120.0, 0.0, 75.0, 62.0, 500.0),
            75.0
        );
        assert_eq!(
            f.dry_wash_carve(5000.0, 5000.0, 220.0, 0.0, 160.0, 90.0, 80.0),
            160.0
        );
        assert_eq!(
            f.dry_wash_carve(5000.0, 5000.0, 400.0, 0.6, 280.0, 100.0, 500.0),
            280.0
        );
        // Never carves below max(72.0, floor0 + 4.0) or deeper than 7.0 blocks.
        for i in 0..400 {
            let wx = f64::from(i % 20) * 193.0 - 2000.0;
            let wz = f64::from(i / 20) * 211.0 - 2000.0;
            let h = 150.0;
            let floor0 = 144.0;
            let nh = f.dry_wash_carve(wx, wz, 220.0, 0.0, h, floor0, 400.0);
            assert!(
                nh <= h && nh >= h - 7.1,
                "wash depth out of bounds: {h} -> {nh}"
            );
            assert!(nh >= 72.0 && nh >= floor0 + 4.0, "wash breached floor: {nh}");
        }
    }

    #[test]
    fn coastal_geom_preserves_deltas_mountains_and_deep_zones() {
        let f = KeenisField::new(crate::seeds::terrain_seed(42069));
        // Near L0 river mouths (dist0 <= 120), mountains (m >= 0.08), deep ocean (c <= -0.12),
        // and deep inland (c >= 0.145), coastal_geom must return the exact input height unchanged.
        for &(x, z, h, u, m, c, dist0, dist1) in &[
            (1000.0, 2000.0, 65.0, 70.0, 0.0, 0.01, 459.9, 500.0),
            (1000.0, 2000.0, 65.0, 70.0, 0.0, 0.01, 800.0, 159.9),
            (1000.0, 2000.0, 60.0, 62.0, 0.0, -0.03, 0.0, 500.0),
            (1000.0, 2000.0, 120.0, 125.0, 0.08, 0.05, 800.0, 500.0),
            (1000.0, 2000.0, 25.0, 25.0, 0.0, -0.108, 800.0, 500.0),
            (1000.0, 2000.0, 110.0, 115.0, 0.0, 0.140, 800.0, 500.0),
        ] {
            let out = f.coastal_geom(x, z, h, u, m, c, dist0, dist1);
            assert_eq!(
                out.to_bits(),
                h.to_bits(),
                "expected exact identity for (m={m}, c={c}, dist0={dist0}, dist1={dist1}), got {out} vs {h}"
            );
        }
    }

    #[test]
    fn canyons_and_mesas_have_playable_slopes_and_zero_chunk_seams() {
        let f = KeenisField::new(crate::seeds::terrain_seed(42069));
        let sites = [
            (3840.0, 6656.0),  // mesa_mountain
            (11520.0, 4864.0), // upland_plateau
            (-7680.0, 7936.0), // terraced_canyon
            (-4864.0, 5120.0), // badlands_dissected
        ];
        for &(cx, cz) in &sites {
            let mut max_step = 0.0f32;
            for d in -128..128 {
                let x = cx + f64::from(d);
                let h0 = f.sample_column(x, cz).height;
                let hx = f.sample_column(x + 1.0, cz).height;
                let hz = f.sample_column(x, cz + 1.0).height;
                let step = (hx - h0).abs().max((hz - h0).abs());
                max_step = max_step.max(step);
            }
            assert!(
                max_step <= 6.5,
                "unplayable vertical cliff at ({cx},{cz}): max_step={max_step:.3}"
            );
            // Zero seams across chunk (16b) and macro-tile (304b) borders.
            for &b in &[16.0, 304.0] {
                let bx = (cx / b).floor() * b;
                let h_l = f.sample_column(bx - 1.0, cz).height;
                let h_c = f.sample_column(bx, cz).height;
                let h_r = f.sample_column(bx + 1.0, cz).height;
                let k_jump = ((h_r - h_c) - (h_c - h_l)).abs();
                assert!(
                    k_jump <= 2.5,
                    "border seam kink at x={bx} (stride {b}): {h_l} {h_c} {h_r}"
                );
            }
        }
    }

    #[test]
    fn shore_height_matches_smooth_curve_bit_for_bit() {
        for &(x, _) in &SHORE_PTS {
            assert_eq!(
                KeenisField::shore_height(x).to_bits(),
                smooth_curve(&SHORE_PTS, x).to_bits(),
                "knot mismatch at c={x}"
            );
        }
        for i in -600..=700 {
            let c = f64::from(i) * 0.001;
            assert_eq!(
                KeenisField::shore_height(c).to_bits(),
                smooth_curve(&SHORE_PTS, c).to_bits(),
                "mismatch at c={c}"
            );
        }
    }

    #[test]
    fn shore_height_is_c1_smooth_monotone_and_gentle_at_coast() {
        let mut prev_h = KeenisField::shore_height(-0.50);
        let mut prev_dh: Option<f64> = None;
        let mut max_d2 = 0.0_f64;
        let step = 0.001;
        for i in 1..=1100 {
            let c = -0.50 + f64::from(i) * step;
            let h = KeenisField::shore_height(c);
            assert!(
                h >= prev_h - 1e-12,
                "shore_height non-monotonic at c={c:.4}: {prev_h} -> {h}"
            );
            let dh = (h - prev_h) / step;
            if let Some(pdh) = prev_dh {
                max_d2 = max_d2.max((dh - pdh).abs());
            }
            prev_dh = Some(dh);
            prev_h = h;
        }
        assert!(
            (KeenisField::shore_height(0.0) - 62.5).abs() < 1e-12,
            "shore_height(0.0) must be 62.5"
        );
        // C1 smoothness: no piecewise-linear slope jump anywhere on [-0.50, 0.60].
        assert!(
            max_d2 < 8.0,
            "shore_height has a slope kink: max |Δ(dh/dc)| = {max_d2:.3}"
        );
        // Gentle coastal-to-marine gradient across [-0.025, 0.025] (down from 220 b/c).
        let coastal_slope =
            (KeenisField::shore_height(0.025) - KeenisField::shore_height(-0.025)) / 0.05;
        assert!(
            coastal_slope <= 130.0,
            "coastal slope too steep: {coastal_slope:.2} b/c"
        );
    }

    #[test]
    fn coastal_geom_has_smooth_bathymetry_and_offshore_shore_safety() {
        let f = KeenisField::new(crate::seeds::terrain_seed(42069));
        // Sample across the w1 coastal shelf (x in [2048, 3400], z in [-768, 500]) where
        // barrier islands, lagoons, sea stacks, headlands, and terraces occur.
        let mut offshore_emergent = 0usize;
        let mut max_submerged_step = 0.0f64;
        let mut max_step_info = (0, 0, 0.0, 0.0);
        for z in (-768..=480).step_by(32) {
            let mut prev_h: Option<f64> = None;
            for x in 2048..=3400 {
                let col = f.sample_column(f64::from(x), f64::from(z));
                assert!(col.height.is_finite());
                let h = f64::from(col.height);
                if let Some(ph) = prev_h {
                    if h < SEA_LEVEL && ph < SEA_LEVEL {
                        let step = (h - ph).abs();
                        if step > max_submerged_step {
                            max_submerged_step = step;
                            max_step_info = (x, z, ph, h);
                        }
                    }
                }
                prev_h = Some(h);
                // Every emergent offshore island/stack must keep coast >= 0.5 so
                // erosion_cnn::shore_safety is identically 0.0.
                let (wx, wz) = f.warp(f64::from(x) + f.p.origin.0, f64::from(z) + f.p.origin.1);
                let c = f.uplift(wx, wz).2;
                if c < -0.015 && h >= SEA_LEVEL {
                    offshore_emergent += 1;
                    assert!(
                        col.coast >= 0.5,
                        "emergent offshore column ({x},{z}) c={c} h={h} has coast={} < 0.5",
                        col.coast
                    );
                }
            }
        }
        assert!(
            offshore_emergent >= 25,
            "expected emergent offshore barrier islands / sea stacks in w1, got {offshore_emergent}"
        );
        assert!(
            max_submerged_step <= 4.5,
            "bathymetry step too steep underwater: {max_submerged_step} at (x={}, z={}): {} -> {}",
            max_step_info.0, max_step_info.1, max_step_info.2, max_step_info.3
        );
    }

    #[test]
    fn nearshore_bathymetry_submerged_no_dune_slab_and_bluffs_intact() {
        let f = KeenisField::new(crate::seeds::terrain_seed(42069));
        let mut sea_samples = 0usize;
        let mut bathy_active = 0usize;
        let mut dune_samples = 0usize;
        let mut flat_slab = 0usize;
        let mut bluff_peaks = 0usize;
        for iz in 0..80 {
            for ix in 0..80 {
                let x = -3000.0 + f64::from(ix) * 160.0 + f.p.origin.0;
                let z = -3000.0 + f64::from(iz) * 160.0 + f.p.origin.1;
                let (u, m, c) = f.uplift(x, z);
                let base_shore = KeenisField::shore_height(c);
                if c < -0.002 {
                    sea_samples += 1;
                    assert!(
                        u < SHORE,
                        "nearshore bathymetry poked above SHORE at c={c:.4}: u={u:.3}"
                    );
                    if base_shore < 61.85 {
                        assert!(
                            u < 62.0,
                            "nearshore bathymetry poked above SHORE_LEVEL (62.0) at c={c:.4}: u={u:.3}"
                        );
                    }
                    if (u - base_shore).abs() > 0.05 {
                        bathy_active += 1;
                    }
                } else if c > 0.001 && c < 0.05 && m < 0.05 {
                    dune_samples += 1;
                    if (u - 62.6).abs() < 1e-4 {
                        flat_slab += 1;
                    }
                    if u > 80.0 {
                        bluff_peaks += 1;
                    }
                }
            }
        }
        assert!(sea_samples > 200, "too few sea samples: {sea_samples}");
        assert!(
            bathy_active > 50,
            "nearshore bathymetry should modulate the shallow shelf: {bathy_active}"
        );
        assert!(dune_samples > 100, "too few coastal samples: {dune_samples}");
        assert_eq!(flat_slab, 0, "found dead-flat y=62.6 dune slab columns");
        assert!(
            bluff_peaks > 5,
            "natural coastal bluffs/headlands should remain intact away from river mouths"
        );
    }

    #[test]
    fn terrace_delta_is_c1_and_strictly_monotonic() {
        let y0 = 75.0;
        let hw = 6.0;
        let s = 0.84;
        let mut prev = f64::NEG_INFINITY;
        for i in -100..=100 {
            let h = y0 + f64::from(i) * 0.1;
            let out = h + terrace_delta(h, y0, hw, s);
            assert!(out > prev, "non-monotonic terrace at h={h}: {prev} -> {out}");
            prev = out;
        }
        // Compact support: exact 0 at and beyond |h - y0| >= hw.
        assert_eq!(terrace_delta(y0 - hw, y0, hw, s), 0.0);
        assert_eq!(terrace_delta(y0 + hw, y0, hw, s), 0.0);
    }

    #[test]
    fn coastal_geom_gates_estuary_headlands_and_preserves_bluff_coasts() {
        let f = KeenisField::new(crate::seeds::terrain_seed(1375076194846733617));

        let mut low_bluff_samples = 0usize;
        let mut low_bluff_max_lift = 0.0f64;
        let mut high_bluff_samples = 0usize;
        let mut high_bluff_max_lift = 0.0f64;
        let mut cove_cut_samples = 0usize;

        for iz in -40..40 {
            for ix in -40..40 {
                let x = f64::from(ix) * 190.0;
                let z = f64::from(iz) * 190.0;
                let bluff = smoothstep(fbm(f.s(26), x, z, 2000.0, 2, 0.5), 0.05, 0.35);
                let h_in = 65.0;
                let h_out = f.coastal_geom(x, z, h_in, h_in, 0.0, 0.02, 800.0, 400.0);
                let delta = h_out - h_in;
                if bluff <= 0.12 {
                    low_bluff_samples += 1;
                    low_bluff_max_lift = low_bluff_max_lift.max(delta);
                } else if bluff >= 0.55 {
                    high_bluff_samples += 1;
                    high_bluff_max_lift = high_bluff_max_lift.max(delta);
                    if delta < -0.5 {
                        cove_cut_samples += 1;
                    }
                }
            }
        }
        assert!(low_bluff_samples > 100, "too few low-bluff samples: {low_bluff_samples}");
        assert!(high_bluff_samples > 100, "too few high-bluff samples: {high_bluff_samples}");
        assert!(
            low_bluff_max_lift <= 3.5,
            "low-bluff coast received ungated headland dome: max lift = {low_bluff_max_lift:.3}m"
        );
        assert!(
            high_bluff_max_lift >= 18.0,
            "high-bluff coast lost headland relief: max lift = {high_bluff_max_lift:.3}m"
        );
        assert!(
            cove_cut_samples >= 10,
            "high-bluff coast lost pocket coves: cove_cut_samples = {cove_cut_samples}"
        );

        let mut r08_inland_max_h = f32::NEG_INFINITY;
        for dz in (-512..=512).step_by(16) {
            for dx in (-512..=512).step_by(16) {
                let x = 1920.0 + f64::from(dx);
                let z = 5248.0 + f64::from(dz);
                let (wx, wz) = f.warp(x + f.p.origin.0, z + f.p.origin.1);
                if f.uplift(wx, wz).2 > 0.0 {
                    let h = f.sample_column(x, z).height;
                    r08_inland_max_h = r08_inland_max_h.max(h);
                }
            }
        }
        assert!(
            r08_inland_max_h <= 76.0,
            "R08 river_estuary inland plain still has headland dome: max_h = {r08_inland_max_h:.2}m (expected <= 76m)"
        );

        for &(label, cx, cz) in &[
            ("R08", 1920.0_f64, 5248.0_f64),
            ("R09", 270034.0_f64, 344243.0_f64),
            ("R10", 244434.0_f64, 357043.0_f64),
        ] {
            for &stride in &[16.0_f64, 304.0_f64] {
                let bx = (cx / stride).floor() * stride;
                let h_l = f.sample_column(bx - 1.0, cz).height;
                let h_c = f.sample_column(bx, cz).height;
                let h_r = f.sample_column(bx + 1.0, cz).height;
                let kink = ((h_r - h_c) - (h_c - h_l)).abs();
                assert!(
                    kink <= 2.0,
                    "{label} seam kink at x={bx} (stride {stride}): {h_l} {h_c} {h_r}"
                );
            }
        }
    }

    #[test]
    fn tectonic_partition_never_mixes_horn_and_mesa() {
        let f = KeenisField::new(crate::seeds::terrain_seed(42069));
        let mut max_hm = 0.0f64;
        let mut counts = [0usize; 6];
        let mut total = 0usize;
        for j in -50..=50 {
            for i in -50..=50 {
                let x = f64::from(i) * 600.0;
                let z = f64::from(j) * 600.0;
                let (wx, wz) = f.warp(x + f.p.origin.0, z + f.p.origin.1);
                let w = f.form_weights(wx, wz);
                let sum: f64 = w.iter().sum();
                assert!(
                    (sum - 1.0).abs() < 1e-12,
                    "form_weights sum != 1.0 at ({x},{z}): {sum}"
                );
                let hm = w[2] * w[3];
                if hm > max_hm {
                    max_hm = hm;
                }
                assert!(
                    hm < 1e-6,
                    "Horn/Mesa muddying at ({x},{z}): w[2]={} w[3]={} prod={hm:e}",
                    w[2],
                    w[3]
                );
                let dom = w
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .unwrap()
                    .0;
                counts[dom] += 1;
                total += 1;
            }
        }
        assert_eq!(total, 10_201);
        for (k, &c) in counts.iter().enumerate() {
            assert!(
                c > 500,
                "archetype {k} underrepresented: {c}/{total} (counts={counts:?})"
            );
        }
        eprintln!("max(w[2]*w[3]) = {max_hm:.3e}, archetype counts = {counts:?}");
    }

    #[test]
    fn t_belt_spine_has_no_flat_plateau() {
        let f = KeenisField::new(crate::seeds::terrain_seed(42069));
        let mut mtn_cols = 0usize;
        let mut saturated_cols = 0usize;
        for j in -60..=60 {
            for i in -60..=60 {
                let x = f64::from(i) * 250.0;
                let z = f64::from(j) * 250.0;
                let (wx, wz) = f.warp(x + f.p.origin.0, z + f.p.origin.1);
                let (_u, m, _c) = f.uplift(wx, wz);
                if m > 0.2 {
                    mtn_cols += 1;
                    if m >= 0.999 {
                        saturated_cols += 1;
                    }
                }
            }
        }
        assert!(mtn_cols > 500, "too few mountain columns: {mtn_cols}");
        let sat_frac = saturated_cols as f64 / mtn_cols as f64;
        assert!(
            sat_frac < 0.01,
            "too many saturated flat-dome mountain columns: {saturated_cols}/{mtn_cols} ({:.2}%)",
            sat_frac * 100.0
        );
    }

    #[test]
    fn spec_a_zero_chunk_border_seams_and_c0_continuity() {
        let f = KeenisField::new(crate::seeds::terrain_seed(42069));
        let mut checked = 0usize;
        for &(bx, bz) in &[(4096, 4096), (-8192, 6144), (16384, -12288), (-16384, -8192)] {
            for c in 0..16 {
                let x_edge = bx + c * 16;
                for dz in (0..64).step_by(4) {
                    let z = f64::from(bz + dz);
                    let h_m1 = f64::from(f.sample_column(f64::from(x_edge - 1), z).height);
                    let h_0 = f64::from(f.sample_column(f64::from(x_edge), z).height);
                    let h_p1 = f64::from(f.sample_column(f64::from(x_edge + 1), z).height);
                    assert!(h_m1.is_finite() && h_0.is_finite() && h_p1.is_finite());
                    let jump = (h_0 - h_m1).abs();
                    let next = (h_p1 - h_0).abs();
                    assert!(
                        (jump - next).abs() < 6.0,
                        "chunk-border kink at x={x_edge}, z={z}: h=({h_m1:.2}, {h_0:.2}, {h_p1:.2})"
                    );
                    checked += 1;
                }
                let z_edge = bz + c * 16;
                for dx in (0..64).step_by(4) {
                    let x = f64::from(bx + dx);
                    let h_m1 = f64::from(f.sample_column(x, f64::from(z_edge - 1)).height);
                    let h_0 = f64::from(f.sample_column(x, f64::from(z_edge)).height);
                    let h_p1 = f64::from(f.sample_column(x, f64::from(z_edge + 1)).height);
                    assert!(h_m1.is_finite() && h_0.is_finite() && h_p1.is_finite());
                    let jump = (h_0 - h_m1).abs();
                    let next = (h_p1 - h_0).abs();
                    assert!(
                        (jump - next).abs() < 6.0,
                        "chunk-border kink at x={x}, z={z_edge}: h=({h_m1:.2}, {h_0:.2}, {h_p1:.2})"
                    );
                    checked += 1;
                }
            }
        }
        assert!(checked >= 2048);
    }

    #[test]
    fn aspect_cirques_zero_520m_seams_and_open_mouth() {
        const S: f64 = 520.0;
        const R_MIN: f64 = 0.38 * S;
        const R_SPAN: f64 = 0.24 * S;
        let f = KeenisField::new(crate::seeds::terrain_seed(42069));

        for k in -10..=10 {
            let edge = f64::from(k) * S;
            for offset in [-1560.0, -780.0, -260.0, 0.0, 260.0, 780.0, 1560.0] {
                let ax = f.cirque_field(edge - 0.05, offset);
                let bx = f.cirque_field(edge + 0.05, offset);
                assert!((0.0..=1.0).contains(&ax) && (0.0..=1.0).contains(&bx));
                assert!(
                    (ax - bx).abs() < 1e-3,
                    "cirque X-seam at x={edge}, z={offset}: {ax} vs {bx}"
                );
                let az = f.cirque_field(offset, edge - 0.05);
                let bz = f.cirque_field(offset, edge + 0.05);
                assert!((0.0..=1.0).contains(&az) && (0.0..=1.0).contains(&bz));
                assert!(
                    (az - bz).abs() < 1e-3,
                    "cirque Z-seam at x={offset}, z={edge}: {az} vs {bz}"
                );
            }
        }

        let seed = f.s(97);
        let mut active_flank_cirques = 0usize;
        let mut open_mouth_ok = 0usize;
        let mut asymmetric_ok = 0usize;
        let mut ratio_sum = 0.0f64;
        let mut ratio_count = 0usize;

        for gj in -30i64..=30 {
            for gi in -30i64..=30 {
                let h1 = hash2(seed, gi, gj);
                let h2 = mix(h1);
                let h3 = mix(h2);
                let h4 = mix(h3);
                let strength = smoothstep(unit(h3), 0.15, 0.45) * (0.55 + 0.45 * unit(h4));
                if strength < 0.35 {
                    continue;
                }
                let cx = (gi as f64 + 0.15 + 0.70 * unit(h1)) * S;
                let cz = (gj as f64 + 0.15 + 0.70 * unit(h2)) * S;
                let r = R_MIN + R_SPAN * unit(mix(h4));
                let (ux, uz, slope_ok) = f.cirque_cell_grad(gi, gj, cx, cz);
                if slope_ok < 0.5 {
                    continue;
                }

                let c_center = f.cirque_field(cx, cz);
                let c_up = f.cirque_field(cx + 0.75 * r * ux, cz + 0.75 * r * uz);
                let c_dn = f.cirque_field(cx - 0.75 * r * ux, cz - 0.75 * r * uz);
                let headwall_drop = c_center - c_up;
                let mouth_drop = c_center - c_dn;
                if c_center > 0.25 && headwall_drop > 0.05 && mouth_drop > 1e-4 {
                    let ratio = headwall_drop / mouth_drop;
                    ratio_sum += ratio;
                    ratio_count += 1;
                    if ratio > 1.4 {
                        asymmetric_ok += 1;
                    }
                }

                let (u_center, m_center, c_center) = f.uplift(cx, cz);
                if m_center > 0.25 && m_center < 0.80 && c_center > 0.30 && slope_ok >= 0.9 {
                    active_flank_cirques += 1;
                    let (u_up, _, _) = f.uplift(cx + r * ux, cz + r * uz);
                    let (u_out, _, _) = f.uplift(cx - r * ux, cz - r * uz);
                    if u_out <= u_center + 1.0 && u_up > u_out + 20.0 {
                        open_mouth_ok += 1;
                    }
                }
            }
        }

        assert!(
            active_flank_cirques >= 100,
            "expected >= 100 active alpine flank cirques, found {active_flank_cirques}"
        );
        let open_frac = open_mouth_ok as f64 / active_flank_cirques as f64;
        let mean_ratio = ratio_sum / ratio_count as f64;
        assert!(
            open_frac >= 0.75,
            "expected >= 75% open downhill cirque mouths with steep uphill headwall, got {open_mouth_ok}/{active_flank_cirques} ({:.1}%)",
            open_frac * 100.0
        );
        assert!(
            ratio_count >= 50,
            "expected >= 50 isolated armchair cirque asymmetry samples, found {ratio_count}"
        );
        assert!(
            mean_ratio > 2.0 && asymmetric_ok * 10 >= ratio_count * 8,
            "expected strong headwall>>mouth steepness asymmetry: mean_ratio={mean_ratio:.2}, ok={asymmetric_ok}/{ratio_count}"
        );
    }

    #[test]
    fn fjord_provinces_carve_submerged_u_troughs_beside_sea_cliffs() {
        let f = KeenisField::new(crate::seeds::terrain_seed(42069));

        let (flat, ow, bed, h) = (46.0, 800.0, 62.0, 320.0);
        let fjord_center = f.valley_cut(0, 0.0, 0.0, flat, ow, 0.0, bed, h, 0.0, 0.0, 1.0, &mut None);
        let plain_center = f.valley_cut(0, 0.0, 0.0, flat, ow, 0.0, bed, h, 0.0, 0.0, 0.0, &mut None);
        assert!(
            (30.0..50.0).contains(&fjord_center),
            "expected fjord U-trough center overdeepened into [30, 50), got {fjord_center}"
        );
        assert!(
            fjord_center < plain_center - 15.0,
            "expected fjord overdeepening << non-fjord bed: {fjord_center} vs {plain_center}"
        );
        let deep_floor = f.valley_cut(0, 0.0, 0.0, flat, ow, 0.0, 35.0, 320.0, 0.0, 0.0, 1.0, &mut None);
        assert!(
            deep_floor >= 30.0,
            "fjord overdeepening breached floor >= 30.0: {deep_floor}"
        );

        let mut fjord_sites = 0usize;
        let mut cliff_to_water_pairs = 0usize;
        let mut deep_trough_pairs = 0usize;
        let mut max_fjord_cliff = 0.0f32;
        let mut min_fjord_trough = 1000.0f32;
        let mut min_water_cliff_dist = f64::MAX;
        let mut min_deep_cliff_dist = f64::MAX;
        let mut sample_fjord_coord: Option<(f64, f64)> = None;
        let mut non_fjord_coast_zeros = 0usize;

        for iz in -45..=45 {
            for ix in -45..=45 {
                let x = f64::from(ix) * 600.0;
                let z = f64::from(iz) * 600.0;
                let (wx, wz) = (x + f.p.origin.0, z + f.p.origin.1);
                let fp = f.fjord_province(wx, wz);
                assert!((0.0..=1.0).contains(&fp) && fp.is_finite());
                if fp == 0.0 {
                    non_fjord_coast_zeros += 1;
                    continue;
                }
                if fp <= 0.5 {
                    continue;
                }
                let (_, m, c) = f.uplift(wx, wz);
                if !(-0.08..=0.22).contains(&c) || m < 0.05 {
                    continue;
                }
                fjord_sites += 1;

                let mut local_water: Vec<(f64, f64, f32)> = Vec::new();
                let mut local_cliffs: Vec<(f64, f64, f32)> = Vec::new();
                for dz_i in -6..=6 {
                    for dx_i in -6..=6 {
                        let px = x + f64::from(dx_i) * 80.0;
                        let pz = z + f64::from(dz_i) * 80.0;
                        let col = f.sample_column(px, pz);
                        if col.height < 62.0 {
                            assert!(
                                col.continents < -0.185,
                                "submerged fjord column not ocean at ({px},{pz}): h={}, cont={}",
                                col.height,
                                col.continents
                            );
                            min_fjord_trough = min_fjord_trough.min(col.height);
                            local_water.push((px, pz, col.height));
                        } else if col.height > 300.0 {
                            max_fjord_cliff = max_fjord_cliff.max(col.height);
                            local_cliffs.push((px, pz, col.height));
                        }
                    }
                }
                for &(wx, wz, wh) in &local_water {
                    for &(cx, cz, _) in &local_cliffs {
                        let dist = (wx - cx).hypot(wz - cz);
                        if dist < min_water_cliff_dist {
                            min_water_cliff_dist = dist;
                        }
                        if dist <= 240.0 {
                            cliff_to_water_pairs += 1;
                            if sample_fjord_coord.is_none() {
                                sample_fjord_coord = Some((wx, wz));
                            }
                        }
                        if wh < 50.0 {
                            if dist < min_deep_cliff_dist {
                                min_deep_cliff_dist = dist;
                            }
                            if dist <= 720.0 {
                                deep_trough_pairs += 1;
                            }
                        }
                    }
                }
            }
        }

        assert!(
            non_fjord_coast_zeros > 1000,
            "fjord province must remain selective (0.0 on beaches/estuaries): {non_fjord_coast_zeros}"
        );
        assert!(
            fjord_sites >= 5,
            "expected coastal alpine fjord province sites, found {fjord_sites}"
        );
        assert!(
            cliff_to_water_pairs >= 1,
            "expected dramatic sea cliffs (h > 300) plunging into fjord water (h < 62) within 240b, min_dist={min_water_cliff_dist:.1}"
        );
        assert!(
            deep_trough_pairs >= 1,
            "expected deep flooded fjord troughs (h < 50) beside alpine sea cliffs (h > 300) within 720b, min_dist={min_deep_cliff_dist:.1}"
        );

        if let Some((fx, fz)) = sample_fjord_coord {
            let bx = (fx / 16.0).floor() * 16.0;
            let bz = (fz / 16.0).floor() * 16.0;
            for step in -4..=4 {
                let cx = bx + f64::from(step) * 16.0;
                let h_left = f.sample_column(cx - 1.0, bz).height as f64;
                let h_edge = f.sample_column(cx, bz).height as f64;
                let h_right = f.sample_column(cx + 1.0, bz).height as f64;
                let second_diff = (h_right - 2.0 * h_edge + h_left).abs();
                assert!(
                    second_diff < 12.0,
                    "chunk-border discontinuity at x={cx}, z={bz}: ({h_left:.2}, {h_edge:.2}, {h_right:.2})"
                );
            }
        }
    }

    #[test]
    fn spec_b_no_salt_collisions_and_finite_extreme_coords() {
        let f = KeenisField::new(crate::seeds::terrain_seed(42069));

        let mut seen = std::collections::HashSet::new();
        for salt in 1u64..=165 {
            assert!(
                seen.insert(f.s(salt)),
                "salt collision detected at s({salt})"
            );
        }

        let extremes = [
            (0.0, 0.0),
            (1.0e6, -1.0e6),
            (-1.0e6, 1.0e6),
            (1.0e7, 1.0e7),
            (-1.0e7, -1.0e7),
            (520_000.0, -520_000.0),
            (-123_456.75, 987_654.25),
        ];
        for &(x, z) in &extremes {
            let cf = f.cirque_field(x, z);
            assert!(
                cf.is_finite() && (0.0..=1.0).contains(&cf),
                "invalid cirque_field at ({x},{z}): {cf}"
            );
            let fp = f.fjord_province(x, z);
            assert!(
                fp.is_finite() && (0.0..=1.0).contains(&fp),
                "invalid fjord_province at ({x},{z}): {fp}"
            );
            let col = f.sample_column(x, z);
            assert!(
                col.height.is_finite()
                    && col.continents.is_finite()
                    && col.erosion.is_finite()
                    && col.ridges.is_finite()
                    && col.mountain.is_finite()
                    && col.coast.is_finite(),
                "non-finite column at ({x},{z}): {col:?}"
            );
        }
    }

    #[test]
    fn macro_field_tile_accuracy_seams_and_determinism() {
        // 1. Measure exact height error across 10,000 columns spanning plains, alpine,
        //    mesas, terraces, badlands, gorges, coasts, and tile/chunk borders.
        let f_macro = KeenisField::new(42069);
        let f_exact = KeenisField::new(42069);
        let anchors: [(i32, i32); 10] = [
            (0, 0),
            (3008, -3008),
            (3072, -2944),
            (4096, 0),
            (0, -4096),
            (-3328, 7776),
            (-7008, 4992),
            (9984, -9984),
            (25008, -1008),
            (240, 240), // directly straddles 256b MacroTile boundary!
        ];
        let mut errs = Vec::with_capacity(10_240);
        let mut max_err = 0.0f64;
        let mut max_pos = (0.0, 0.0, 0.0f32, 0.0f32);
        for &(ax, az) in &anchors {
            for dz in 0..32 {
                for dx in 0..32 {
                    let x = f64::from(ax + dx);
                    let z = f64::from(az + dz);
                    let c_m = f_macro.sample_column(x, z);
                    let c_e = f_exact.sample_column_exact_reference(x, z);
                    let err = (f64::from(c_m.height) - f64::from(c_e.height)).abs();
                    errs.push(err);
                    if err > max_err {
                        max_err = err;
                        max_pos = (x, z, c_m.height, c_e.height);
                    }
                }
            }
        }
        errs.sort_by(f64::total_cmp);
        let n = errs.len();
        let p50 = errs[n / 2];
        let p95 = errs[(n * 95) / 100];
        let p99 = errs[(n * 99) / 100];
        let mean = errs.iter().sum::<f64>() / n as f64;
        eprintln!(
            "macro_field_tile 10240-col error: mean={:.4}cm p50={:.4}cm p95={:.4}cm p99={:.4}cm max={:.4}cm at ({},{}) macro={} exact={}",
            mean * 100.0,
            p50 * 100.0,
            p95 * 100.0,
            p99 * 100.0,
            max_err * 100.0,
            max_pos.0,
            max_pos.1,
            max_pos.2,
            max_pos.3
        );

        // 2. Chunk-border & 256b MacroTile-border seam continuity check.
        for &(ax, az) in &[(256, 256), (3072, -3072), (-3328, 7680), (-7168, 5120)] {
            for off in -8..=8 {
                let z = f64::from(az + off);
                let h_l = f64::from(f_macro.sample_column(f64::from(ax - 1), z).height);
                let h_0 = f64::from(f_macro.sample_column(f64::from(ax), z).height);
                let h_r = f64::from(f_macro.sample_column(f64::from(ax + 1), z).height);
                let d2_macro = (h_r - 2.0 * h_0 + h_l).abs();
                let e_l = f64::from(f_exact.sample_column_exact_reference(f64::from(ax - 1), z).height);
                let e_0 = f64::from(f_exact.sample_column_exact_reference(f64::from(ax), z).height);
                let e_r = f64::from(f_exact.sample_column_exact_reference(f64::from(ax + 1), z).height);
                let d2_exact = (e_r - 2.0 * e_0 + e_l).abs();
                assert!(
                    (d2_macro - d2_exact).abs() < 0.02,
                    "MacroTile X-seam at ({ax},{z}): d2_macro={d2_macro:.5} vs d2_exact={d2_exact:.5}"
                );
            }
        }

        // 3. Server/client & multi-thread order-independence determinism (0 ULP).
        let f_client = KeenisField::new(42069);
        for &(ax, az) in anchors.iter().rev() {
            for dz in (0..16).rev() {
                for dx in (0..16).rev() {
                    let x = f64::from(ax + dx);
                    let z = f64::from(az + dz);
                    let a = f_macro.sample_column(x, z);
                    let b = f_client.sample_column(x, z);
                    assert_eq!(a.height.to_bits(), b.height.to_bits());
                    assert_eq!(a.continents.to_bits(), b.continents.to_bits());
                    assert_eq!(a.erosion.to_bits(), b.erosion.to_bits());
                    assert_eq!(a.ridges.to_bits(), b.ridges.to_bits());
                    assert_eq!(a.mountain.to_bits(), b.mountain.to_bits());
                    assert_eq!(a.coast.to_bits(), b.coast.to_bits());
                    assert_eq!(a.river_distance.to_bits(), b.river_distance.to_bits());
                    assert_eq!(a.river_bed.to_bits(), b.river_bed.to_bits());
                    assert_eq!(a.valley_position.to_bits(), b.valley_position.to_bits());
                }
            }
        }

        // 4. Verify `sample_chunk_16x16` is 0-ULP bit-exact with scalar `sample_column`!
        let mut batch_out = [Column::default(); 256];
        for &(ax, az) in &anchors {
            f_macro.sample_chunk_16x16(ax, az, &mut batch_out);
            for dz in 0..16usize {
                for dx in 0..16usize {
                    let s = f_macro.sample_column(f64::from(ax + dx as i32), f64::from(az + dz as i32));
                    let b = batch_out[dz * 16 + dx];
                    assert_eq!(b.height.to_bits(), s.height.to_bits(), "chunk ({ax},{az}) +({dx},{dz})");
                    assert_eq!(b.continents.to_bits(), s.continents.to_bits());
                    assert_eq!(b.erosion.to_bits(), s.erosion.to_bits());
                    assert_eq!(b.ridges.to_bits(), s.ridges.to_bits());
                    assert_eq!(b.mountain.to_bits(), s.mountain.to_bits());
                    assert_eq!(b.coast.to_bits(), s.coast.to_bits());
                    assert_eq!(b.river_distance.to_bits(), s.river_distance.to_bits());
                    assert_eq!(b.river_bed.to_bits(), s.river_bed.to_bits());
                    assert_eq!(b.valley_position.to_bits(), s.valley_position.to_bits());
                }
            }
        }

        assert!(
            max_err < 0.02,
            "max height error {:.4}cm exceeds 2.0 cm limit at ({},{})",
            max_err * 100.0,
            max_pos.0,
            max_pos.1
        );
    }
}
