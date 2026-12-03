// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ethan Poag.
//! Read-only hooks into the private parts of [`KeenisField`] for [`crate::hydro`].
//!
//! This is a child module of `field`, so it can see the private lattice (`node`, `down`,
//! `order`, `bed`), the salts and the noise helpers. Everything here is a thin `#[inline]`
//! wrapper: no maths of its own except [`KeenisField::hk_level_warp`], which repeats the four warp
//! lines at the top of `carve()` verbatim so hydro locates channels in exactly the coordinates
//! Formula 9 carves its valleys in. A test proves the chain by reproducing F9's level-0
//! `river_distance` bit for bit.

#![allow(
    dead_code,
    reason = "the hook set is fixed by the hydro spec; some hooks are used only by tests and the audit API"
)]

use super::{Column, KeenisField, Params, SEA_LEVEL, SHORE, Seg, Shape, curve, seg_dist, smin};
use std::cell::RefCell;

/// F9's lattice node (position, routing elevation, valley floor under it).
#[derive(Clone, Copy, Debug)]
pub(crate) struct HkNode {
    pub x: f64,
    pub z: f64,
    /// Height used to route water (the field one level up, at this point).
    pub elev: f64,
    /// Main-valley floor under this point (for depth scaling).
    pub base_floor: f64,
}

/// The 5x5 window of F9 streams around one grid cell of one level: what `carve` reads for every
/// column in that cell. Consecutive columns of a walk (a profile, a scan row) mostly stay in one
/// cell, so the window is kept instead of 25 `seg()` hash lookups per level and column. The
/// segments are a pure function of (field id, level, cell), so a hit is bit-exact.
struct SegWin {
    id: u64,
    ci: i32,
    cj: i32,
    segs: [Seg; 25],
}

/// One window per level.
type Wins = [Option<SegWin>; 3];

thread_local! {
    /// Windows of the column path ([`KeenisField::hk_column_traced`]).
    static WIN_COL: RefCell<Wins> = const { RefCell::new([None, None, None]) };
    /// Windows of the profile path ([`KeenisField::hk_shape_height`], [`KeenisField::hk_shape_traced`]),
    /// separate so a profile built in the middle of a column search does not evict the column's.
    static WIN_PROF: RefCell<Wins> = const { RefCell::new([None, None, None]) };
}

#[inline]
pub(crate) fn gnoise(seed: u64, x: f64, z: f64) -> f64 {
    super::gnoise(seed, x, z)
}

#[inline]
pub(crate) fn fbm(seed: u64, x: f64, z: f64, wavelength: f64, octaves: u32, gain: f64) -> f64 {
    super::fbm(seed, x, z, wavelength, octaves, gain)
}

#[inline]
pub(crate) fn hash2(seed: u64, i: i64, j: i64) -> u64 {
    super::hash2(seed, i, j)
}

#[inline]
pub(crate) fn unit(h: u64) -> f64 {
    super::unit(h)
}

#[inline]
pub(crate) fn mix(h: u64) -> u64 {
    super::mix(h)
}

#[inline]
pub(crate) fn smoothstep(x: f64, a: f64, b: f64) -> f64 {
    super::smoothstep(x, a, b)
}

#[inline]
pub(crate) fn lerp(t: f64, a: f64, b: f64) -> f64 {
    super::lerp(t, a, b)
}

/// What [`KeenisField::hk_column_traced`] saw on the way to a column: everything hydro would
/// otherwise recompute (the origin-offset and warped coordinates, each level's bend-warped
/// coordinates exactly as `carve` computes them) plus the pieces of F9's rock roughness term.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Trace {
    /// Origin-offset coordinates.
    pub ox: f64,
    pub oz: f64,
    /// Top-level warped coordinates (`warp(ox, oz)`).
    pub wx: f64,
    pub wz: f64,
    /// Per-level bend-warped coordinates, as computed at the top of `carve`.
    pub lw: [(f64, f64); 3],
    /// Carved height before the rock roughness term (`Shape::height`).
    pub pre_rock: f64,
    /// Rock amplitude: `detail * (0.3 + 0.7 * mountain) * min(above / 400, 1)`.
    pub rock: f64,
    /// `fbm(s(20), ox, oz, 150, 3, 0.45)`.
    pub rock_noise: f64,
}

/// Slots of the per-thread trace cache (direct mapped).
const TRACE_SLOTS: usize = 16_384;

struct TraceSlot {
    id: u64,
    xi: i32,
    zi: i32,
    col: Column,
    tr: Trace,
}

thread_local! {
    static TRACES: RefCell<Vec<Option<TraceSlot>>> = const { RefCell::new(Vec::new()) };
}

/// Integer column coordinates usable as a cache key, or `None` (fractional or out of range).
#[inline]
fn trace_key(x: f64, z: f64) -> Option<(i32, i32)> {
    if x.fract() == 0.0 && z.fract() == 0.0 && x.abs() < 2.0e9 && z.abs() < 2.0e9 {
        Some((x as i32, z as i32))
    } else {
        None
    }
}

#[inline]
fn trace_slot(id: u64, xi: i32, zi: i32) -> usize {
    (super::hash2(id, i64::from(xi), i64::from(zi)) as usize) & (TRACE_SLOTS - 1)
}

/// Store a column and its trace (integer coordinates only).
pub(super) fn trace_cache_put(id: u64, x: f64, z: f64, col: Column, tr: Trace) {
    let Some((xi, zi)) = trace_key(x, z) else {
        return;
    };
    TRACES.with(|t| {
        let mut t = t.borrow_mut();
        if t.is_empty() {
            t.resize_with(TRACE_SLOTS, || None);
        }
        t[trace_slot(id, xi, zi)] = Some(TraceSlot {
            id,
            xi,
            zi,
            col,
            tr,
        });
    });
}

/// A cached `(Column, Trace)` for this field and integer point, if present.
#[inline]
pub(crate) fn trace_cache_get(id: u64, x: f64, z: f64) -> Option<(Column, Trace)> {
    let (xi, zi) = trace_key(x, z)?;
    TRACES.with(|t| {
        let t = t.borrow();
        match t.get(trace_slot(id, xi, zi)) {
            Some(Some(s)) if s.id == id && s.xi == xi && s.zi == zi => Some((s.col, s.tr)),
            _ => None,
        }
    })
}

impl KeenisField {
    /// `hk_column_traced`, but reusing a trace kept by `sample_column` when the field has
    /// [`KeenisField::keep_traces`] on. Bit-identical to `hk_column_traced` either way.
    #[inline]
    pub(crate) fn hk_column_traced_cached(&self, x: f64, z: f64) -> (Column, Trace) {
        if let Some(hit) = trace_cache_get(self.id, x, z) {
            return hit;
        }
        self.hk_column_traced(x, z)
    }

    /// The field's sub-seed for `salt` (`self.s(salt)`).
    #[inline]
    pub(crate) fn hk_salt(&self, salt: u64) -> u64 {
        self.s(salt)
    }

    #[inline]
    pub(crate) fn hk_params(&self) -> &Params {
        &self.p
    }

    /// The field's cache namespace id.
    #[inline]
    pub(crate) fn hk_id(&self) -> u64 {
        self.id
    }

    /// The top-level warp, as applied to origin-offset coordinates in `surface()`.
    #[inline]
    pub(crate) fn hk_warp(&self, x: f64, z: f64) -> (f64, f64) {
        self.warp(x, z)
    }

    /// The per-level bend warp at the top of `carve()`: the coordinates level `level`'s streams
    /// are located in, for a point already passed through [`Self::hk_warp`].
    #[inline]
    pub(crate) fn hk_level_warp(&self, level: u8, x: f64, z: f64) -> (f64, f64) {
        let sp = self.p.level_spacing[level as usize];
        let a = 0.22 * sp;
        let x = x + a * super::gnoise(self.s(40 + level as u64), x / (1.3 * sp), z / (1.3 * sp));
        let z = z + a * super::gnoise(self.s(50 + level as u64), x / (1.3 * sp), z / (1.3 * sp));
        let b = self.p.bend * sp;
        let x = x + b * super::gnoise(self.s(60 + level as u64), x / (0.4 * sp), z / (0.4 * sp));
        let z = z + b * super::gnoise(self.s(70 + level as u64), x / (0.4 * sp), z / (0.4 * sp));
        (x, z)
    }

    /// F9's shape height after all three carves at warped coordinates (`shape(wx, wz, 3).height`):
    /// the `pre_rock` of [`Self::hk_column_traced`] at the world point that warps to (wx, wz).
    #[inline]
    pub(crate) fn hk_shape_height(&self, wx: f64, wz: f64) -> f64 {
        self.hk_shape_traced(wx, wz).0
    }

    /// [`Self::hk_shape_height`] plus every level's bend-warped coordinates at that point (what
    /// `hk_carve_traced` records), so a caller that needs the shape height and the per-level
    /// coordinates pays for one evaluation. The height is bit-identical to `hk_shape_height`.
    #[inline]
    pub(crate) fn hk_shape_traced(&self, wx: f64, wz: f64) -> (f64, [(f64, f64); 3]) {
        let (u, _, _) = self.uplift(wx, wz);
        let mut sh = u;
        let mut lw = [(0.0, 0.0); 3];
        WIN_PROF.with(|w| {
            let mut w = w.borrow_mut();
            for level in 0..3u8 {
                let ((nh, _, _), l) =
                    self.hk_carve_traced(level, wx, wz, sh, &mut w[level as usize]);
                lw[level as usize] = l;
                sh = nh;
            }
        });
        (sh, lw)
    }

    /// Shape coordinates `q` (the input of [`Self::hk_level_warp`]) with
    /// `hk_level_warp(level, q) == (lx, lz)`, by Newton's method with a central finite-difference
    /// Jacobian (h = 0.25). Starts at `guess`, or at `(lx, lz)` minus the forward offset there.
    /// At most 12 iterations; `None` unless the residual ends below 1e-4 blocks. Pure f64 with a
    /// fixed iteration order, so deterministic. The warp is a small perturbation of the identity
    /// (|offset| well below the level spacing), but nothing proves it is one-to-one; callers that
    /// walk a curve should pass the previous solution as `guess` to stay on one branch.
    pub(crate) fn hk_level_unwarp(
        &self,
        level: u8,
        lx: f64,
        lz: f64,
        guess: Option<(f64, f64)>,
    ) -> Option<(f64, f64)> {
        let sp = self.p.level_spacing[level as usize];
        newton_unwarp(|x, z| self.hk_level_warp(level, x, z), (lx, lz), guess, sp)
    }

    /// World coordinates (x, z) (NOT origin-offset) such that the top warp of `(x + origin)`
    /// equals the shape coordinates `(wx, wz)`; see [`Self::hk_level_unwarp`] for the method.
    pub(crate) fn hk_unwarp_top(
        &self,
        wx: f64,
        wz: f64,
        guess: Option<(f64, f64)>,
    ) -> Option<(f64, f64)> {
        let (ox, oz) = self.p.origin;
        let sp = self.p.level_spacing[0];
        newton_unwarp(|x, z| self.warp(x + ox, z + oz), (wx, wz), guess, sp)
    }

    /// Forward chain from world (x, z) to shape coordinates: `warp(x + origin)`.
    #[inline]
    pub(crate) fn hk_world_to_shape(&self, x: f64, z: f64) -> (f64, f64) {
        self.warp(x + self.p.origin.0, z + self.p.origin.1)
    }

    /// F9's column at world (x, z), plus a [`Trace`] of its intermediate coordinates.
    ///
    /// # Lockstep copy of `field.rs`
    ///
    /// This is a **verbatim copy of F9's column path** (`compute_column`, `surface`,
    /// `shape(wx, wz, 3)` and one `carve` per level), with the same expressions in the same order
    /// and the same private helpers, plus recording of the per-level warped coordinates and the
    /// rock term. It exists so hydro does not recompute the warps (about 18 gnoise per column).
    /// It deliberately does not touch F9's `COLS` cache (hydro has its own). Node elevations still
    /// come from F9's own `node()`/`shape()` through `seg()`.
    ///
    /// **It must be kept in lockstep with `field.rs`.** If you change F9's column path, change this
    /// too (and bump the formula). The tests `traced_column_matches_f9_bit_for_bit`,
    /// `trace_level_warp_matches_hook` and `trace_rock_term_reproduces_height` fail on any drift.
    #[allow(
        clippy::too_many_lines,
        reason = "verbatim copy of F9's column path, kept in lockstep"
    )]
    pub(crate) fn hk_column_traced(&self, x: f64, z: f64) -> (Column, Trace) {
        let (x, z) = (x + self.p.origin.0, z + self.p.origin.1);
        // surface(x, z)
        let (wx, wz) = self.warp(x, z);
        // shape(wx, wz, 3)
        let (u, m, c) = self.uplift(wx, wz);
        let mut sh = u;
        let (mut floor0, mut dist0) = (u, f64::MAX);
        let mut lw = [(0.0, 0.0); 3];
        WIN_COL.with(|wins| {
            let mut wins = wins.borrow_mut();
            for level in 0..3u8 {
                let ((nh, d, bed), w) =
                    self.hk_carve_traced(level, wx, wz, sh, &mut wins[level as usize]);
                lw[level as usize] = w;
                if level == 0 {
                    floor0 = bed.min(u);
                    dist0 = d;
                }
                sh = nh;
            }
        });
        let s = Shape {
            height: sh,
            uplift: u,
            floor0,
            dist0,
            mountain: m,
            c,
        };
        let above = (s.height - SEA_LEVEL).max(0.0);
        let rock = self.p.detail * (0.3 + 0.7 * s.mountain) * (above / 400.0).min(1.0);
        let rock_noise = fbm(self.s(20), x, z, 150.0, 3, 0.45);
        let h = s.height + rock * rock_noise;
        // compute_column, from `rel` on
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
        let col = Column {
            height: h as f32,
            continents: continents as f32,
            erosion: erosion as f32,
            ridges: ridges as f32,
            mountain: s.mountain as f32,
            coast: coast as f32,
            river_distance: s.dist0 as f32,
            river_bed: s.floor0.min(h) as f32,
            valley_position: rel as f32,
        };
        (
            col,
            Trace {
                ox: x,
                oz: z,
                wx,
                wz,
                lw,
                pre_rock: s.height,
                rock,
                rock_noise,
            },
        )
    }

    /// Copy of `carve` that also returns the level's bend-warped coordinates, and reads the
    /// 5x5 streams from `win` (refilled when the cell changes) instead of `seg()` per stream.
    #[inline]
    fn hk_carve_traced(
        &self,
        level: u8,
        x: f64,
        z: f64,
        h: f64,
        win: &mut Option<SegWin>,
    ) -> ((f64, f64, f64), (f64, f64)) {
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
        let lw = (x, z);
        let k = self.p.blend;
        let (ci, cj) = ((x / sp).floor() as i32, (z / sp).floor() as i32);
        let w = self.p.level_width[l] * sp;
        if !win
            .as_ref()
            .is_some_and(|c| c.id == self.id && c.ci == ci && c.cj == cj)
        {
            let mut segs = [self.seg(level, ci - 2, cj - 2); 25];
            for dj in -2..=2 {
                for di in -2..=2 {
                    segs[((dj + 2) * 5 + di + 2) as usize] = self.seg(level, ci + di, cj + dj);
                }
            }
            *win = Some(SegWin {
                id: self.id,
                ci,
                cj,
                segs,
            });
        }
        let segs = &win.as_ref().expect("window filled above").segs;
        let flat = 0.04 * w;
        let (mut out, mut bd, mut bf) = (h, f64::MAX, h);
        for dj in -2..=2 {
            for di in -2..=2 {
                let s = segs[((dj + 2) * 5 + di + 2) as usize];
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
        ((out, bd, bf), lw)
    }

    #[inline]
    pub(crate) fn hk_node(&self, level: u8, i: i32, j: i32) -> HkNode {
        let n = self.node(level, i, j);
        HkNode {
            x: n.x,
            z: n.z,
            elev: n.elev,
            base_floor: n.base_floor,
        }
    }

    /// F9's steepest-descent target of a lattice node.
    #[inline]
    pub(crate) fn hk_down(&self, level: u8, i: i32, j: i32) -> Option<(i32, i32)> {
        self.down(level, i, j)
    }

    /// F9's stream order of a lattice node (full look-back of 3).
    #[inline]
    pub(crate) fn hk_order(&self, level: u8, i: i32, j: i32) -> u8 {
        self.order(level, i, j, 3)
    }

    /// F9's valley floor ("bed") at a lattice node.
    #[inline]
    pub(crate) fn hk_bed(&self, level: u8, i: i32, j: i32) -> f64 {
        let n = self.node(level, i, j);
        let order = self.order(level, i, j, 3);
        self.bed(level, &n, order)
    }

    /// Test helper: F9's level-0 nearest stream distance at world (x, z), recomputed through
    /// the hooks (origin offset, `hk_warp`, `hk_level_warp(0)`, the same 5x5 loop and sink skip).
    #[cfg(test)]
    pub(crate) fn hk_f9_level0_distance(&self, x: f64, z: f64) -> f64 {
        let (ox, oz) = (x + self.p.origin.0, z + self.p.origin.1);
        let (wx, wz) = self.hk_warp(ox, oz);
        let (lx, lz) = self.hk_level_warp(0, wx, wz);
        let sp = self.p.level_spacing[0];
        let (ci, cj) = ((lx / sp).floor() as i32, (lz / sp).floor() as i32);
        let mut bd = f64::MAX;
        for dj in -2..=2 {
            for di in -2..=2 {
                let s = self.seg(0, ci + di, cj + dj);
                if s.ax == s.bx && s.az == s.bz {
                    continue;
                }
                let (d, _) = super::seg_dist(lx, lz, &s);
                if d < bd {
                    bd = d;
                }
            }
        }
        bd
    }
}

/// Newton iteration for `f(q) = target` with a central finite-difference Jacobian (h = 0.25).
/// The start is `guess`, else `target - (f(target) - target)`. 12 iterations at most, converged
/// when the residual (Euclidean) is below 1e-4, `None` otherwise. Steps are capped at `max_step`.
fn newton_unwarp(
    f: impl Fn(f64, f64) -> (f64, f64),
    target: (f64, f64),
    guess: Option<(f64, f64)>,
    max_step: f64,
) -> Option<(f64, f64)> {
    const H: f64 = 0.25;
    let (mut x, mut z) = guess.unwrap_or_else(|| {
        let (fx, fz) = f(target.0, target.1);
        (target.0 - (fx - target.0), target.1 - (fz - target.1))
    });
    for _ in 0..12 {
        let (fx, fz) = f(x, z);
        let (rx, rz) = (fx - target.0, fz - target.1);
        if rx.hypot(rz) < 1e-4 {
            return Some((x, z));
        }
        let (xp, zp) = (f(x + H, z), f(x, z + H));
        let (xm, zm) = (f(x - H, z), f(x, z - H));
        let (a, b) = ((xp.0 - xm.0) / (2.0 * H), (zp.0 - zm.0) / (2.0 * H));
        let (c, d) = ((xp.1 - xm.1) / (2.0 * H), (zp.1 - zm.1) / (2.0 * H));
        let det = a * d - b * c;
        if det.abs() < 1e-9 || !det.is_finite() {
            return None;
        }
        let (mut sx, mut sz) = ((d * rx - b * rz) / det, (-c * rx + a * rz) / det);
        let n = sx.hypot(sz);
        if n > max_step {
            sx *= max_step / n;
            sz *= max_step / n;
        }
        x -= sx;
        z -= sz;
    }
    let (fx, fz) = f(x, z);
    ((fx - target.0).hypot(fz - target.1) < 1e-4).then_some((x, z))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn col_bits(c: &Column) -> [u32; 9] {
        [
            c.height,
            c.continents,
            c.erosion,
            c.ridges,
            c.mountain,
            c.coast,
            c.river_distance,
            c.river_bed,
            c.valley_position,
        ]
        .map(f32::to_bits)
    }

    /// Grid around the origin plus scattered points over +-40 km (integer and fractional).
    fn probe_points() -> Vec<(f64, f64)> {
        let mut v = Vec::new();
        for j in -128..128 {
            for i in -128..128 {
                v.push((f64::from(i), f64::from(j)));
            }
        }
        let mut st = 0x1234_5678_9abc_def0_u64;
        let mut next = || {
            st = super::mix(st.wrapping_add(0x9E37_79B9_7F4A_7C15));
            (st >> 11) as f64 / (1u64 << 53) as f64
        };
        for k in 0..6000 {
            let (a, b) = (next() * 80_000.0 - 40_000.0, next() * 80_000.0 - 40_000.0);
            v.push(if k % 2 == 0 {
                (a.floor(), b.floor())
            } else {
                (a, b)
            });
        }
        v
    }

    fn seeds_under_test() -> [u64; 2] {
        [42069, crate::seeds::terrain_seed(42069)]
    }

    #[test]
    fn traced_column_matches_f9_bit_for_bit() {
        let pts = probe_points();
        assert!(pts.len() >= 20_000);
        for seed in seeds_under_test() {
            let f = KeenisField::new(seed);
            for &(x, z) in &pts {
                let want = f.sample_column(x, z);
                let (got, _) = f.hk_column_traced(x, z);
                assert_eq!(col_bits(&got), col_bits(&want), "seed {seed} ({x},{z})");
            }
        }
    }

    #[test]
    fn trace_level_warp_matches_hook() {
        for seed in seeds_under_test() {
            let f = KeenisField::new(seed);
            for &(x, z) in probe_points().iter().step_by(7) {
                let (_, t) = f.hk_column_traced(x, z);
                let (wx, wz) = f.hk_warp(t.ox, t.oz);
                assert_eq!(
                    (t.wx.to_bits(), t.wz.to_bits()),
                    (wx.to_bits(), wz.to_bits())
                );
                for level in 0..3u8 {
                    let (lx, lz) = f.hk_level_warp(level, wx, wz);
                    let (tx, tz) = t.lw[level as usize];
                    assert_eq!(
                        (tx.to_bits(), tz.to_bits()),
                        (lx.to_bits(), lz.to_bits()),
                        "seed {seed} level {level} ({x},{z})"
                    );
                }
            }
        }
    }

    #[test]
    fn trace_rock_term_reproduces_height() {
        for seed in seeds_under_test() {
            let f = KeenisField::new(seed);
            for &(x, z) in probe_points().iter().step_by(5) {
                let (c, t) = f.hk_column_traced(x, z);
                let h = (t.pre_rock + t.rock * t.rock_noise) as f32;
                assert_eq!(h.to_bits(), c.height.to_bits(), "seed {seed} ({x},{z})");
            }
        }
    }

    #[test]
    fn warp_chain_reproduces_f9_level0_distance_bit_exactly() {
        let f = KeenisField::new(42069);
        let mut n = 0;
        for k in 0..2000 {
            let (x, z) = (
                f64::from(k % 50) * 613.7 - 15000.0,
                f64::from(k / 50) * 701.3 - 14000.0,
            );
            let want = f.sample_column(x, z).river_distance;
            let got = f.hk_f9_level0_distance(x, z) as f32;
            assert_eq!(got.to_bits(), want.to_bits(), "({x},{z}) {got} vs {want}");
            n += 1;
        }
        assert_eq!(n, 2000);
    }

    #[test]
    fn hooks_agree_with_the_private_lattice() {
        let f = KeenisField::new(7);
        for (i, j) in [(0, 0), (3, -4), (-9, 12)] {
            let n = f.hk_node(1, i, j);
            let m = f.node(1, i, j);
            assert_eq!(n.elev.to_bits(), m.elev.to_bits());
            assert_eq!(f.hk_down(1, i, j), f.down(1, i, j));
            assert_eq!(
                f.hk_bed(1, i, j).to_bits(),
                f.bed(1, &m, f.order(1, i, j, 3)).to_bits()
            );
        }
    }

    fn rng(seed: u64) -> impl FnMut() -> f64 {
        let mut st = seed;
        move || {
            st = super::mix(st.wrapping_add(0x9E37_79B9_7F4A_7C15));
            (st >> 11) as f64 / (1u64 << 53) as f64
        }
    }

    #[test]
    fn shape_height_equals_pre_rock_bit_for_bit() {
        let mut n = 0;
        for seed in seeds_under_test() {
            let f = KeenisField::new(seed);
            let mut next = rng(0xabcd ^ seed);
            for _ in 0..3000 {
                let (x, z) = (next() * 60_000.0 - 30_000.0, next() * 60_000.0 - 30_000.0);
                let (_, t) = f.hk_column_traced(x, z);
                let h = f.hk_shape_height(t.wx, t.wz);
                assert_eq!(h.to_bits(), t.pre_rock.to_bits(), "seed {seed} ({x},{z})");
                n += 1;
            }
        }
        assert!(n >= 5000);
    }

    #[test]
    fn shape_traced_equals_shape_height_and_level_warps() {
        for seed in seeds_under_test() {
            let f = KeenisField::new(seed);
            let mut next = rng(0x7ace ^ seed);
            for _ in 0..3000 {
                let (wx, wz) = (next() * 60_000.0 - 30_000.0, next() * 60_000.0 - 30_000.0);
                let (h, lw) = f.hk_shape_traced(wx, wz);
                assert_eq!(h.to_bits(), f.hk_shape_height(wx, wz).to_bits());
                for level in 0..3u8 {
                    let w = f.hk_level_warp(level, wx, wz);
                    assert_eq!(lw[level as usize].0.to_bits(), w.0.to_bits());
                    assert_eq!(lw[level as usize].1.to_bits(), w.1.to_bits());
                }
            }
        }
    }

    /// Round trips of the level and top inverse warps, 10k random points each, two seeds.
    /// Prints failure count, max residual and how often a far-off guess lands on another root.
    #[test]
    fn inverse_warps_round_trip() {
        for seed in seeds_under_test() {
            let f = KeenisField::new(seed);
            let mut next = rng(0x5eed ^ seed);
            for level in 0..4u8 {
                let top = level == 3;
                let (mut fails, mut max_res, mut other_root, mut far_fail) = (0, 0.0_f64, 0, 0);
                for _ in 0..10_000 {
                    let q = (next() * 60_000.0 - 30_000.0, next() * 60_000.0 - 30_000.0);
                    let fwd = |p: (f64, f64)| {
                        if top {
                            f.hk_world_to_shape(p.0, p.1)
                        } else {
                            f.hk_level_warp(level, p.0, p.1)
                        }
                    };
                    let un = |t: (f64, f64), g: Option<(f64, f64)>| {
                        if top {
                            f.hk_unwarp_top(t.0, t.1, g)
                        } else {
                            f.hk_level_unwarp(level, t.0, t.1, g)
                        }
                    };
                    let target = fwd(q);
                    match un(target, None) {
                        Some(r) => {
                            let b = fwd(r);
                            max_res = max_res.max((b.0 - target.0).hypot(b.1 - target.1));
                        }
                        None => fails += 1,
                    }
                    // A guess 600 blocks away: does it reach a different root?
                    let g = (q.0 + 424.0, q.1 - 424.0);
                    match un(target, Some(g)) {
                        Some(r) => {
                            if (r.0 - q.0).hypot(r.1 - q.1) > 0.01 {
                                other_root += 1;
                            }
                        }
                        None => far_fail += 1,
                    }
                }
                eprintln!(
                    "unwarp seed-class {} {}: failures {fails}/10000, max residual {max_res:.2e}, far-guess other root {other_root}, far-guess failures {far_fail}",
                    if seed == 42069 { "raw" } else { "terrain" },
                    if top {
                        "top".to_string()
                    } else {
                        format!("L{level}")
                    }
                );
                assert_eq!(fails, 0);
                assert!(max_res < 1e-4);
            }
        }
    }
}
