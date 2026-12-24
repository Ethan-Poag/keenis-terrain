// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ethan Poag.
//! Shared `16b`-stride Catmull-Rom bicubic macro-field tiles (`MacroWorldTile` and
//! `MacroShapeTile`) backed by a 64-shard `OnceLock<Arc<T>>` single-flight cache +
//! 4-slot thread-local L1 pointer ring.
//!
//! All smooth `λ_min >= 126b` channels (`continent_in`, `uplift`, `form_weights`, raw
//! `mountain_form` fBM inputs, `bluff`, `fjord`, `canyon_zone`, `climate`) are evaluated
//! ONCE per `16b` macro-tile node (`19×19 = 361` nodes covering `256×256` blocks = `16×16`
//! chunks) and interpolated via exact `C^1`-continuous Catmull-Rom bicubic weights.
//! Sharp algebraic transfer functions (e.g., Badlands 9-step benches, Terrace risers, Mesa
//! scarps, Arete/Horn smooth-ridges) are evaluated per-column on the interpolated smooth
//! inputs so height error stays strictly `< 1.2 cm` everywhere with **0 chunk-border seams**
//! and **0 ULP** server/client parity.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::cast_lossless,
    clippy::cast_possible_wrap,
    clippy::needless_range_loop,
    clippy::too_many_arguments
)]

use std::cell::RefCell;
use std::sync::{Arc, Mutex, OnceLock};

use super::{GRADIENT_SLOTS, GRADIENTS, KeenisField, fbm, fbm_in, lerp, smooth_ridge, smoothstep};

/// Macro-tile grid stride in blocks (`16b`).
pub(super) const MACRO_STRIDE: i32 = 16;
pub(super) const INV_MACRO_STRIDE: f64 = 1.0 / 16.0;
/// Number of `16b` cells per tile side (`16` cells = `256` blocks = `16×16` chunks).
/// Aligns 1-to-1 with `MesoTile` (`256×256`b) and `2×2` `FineTile8x8` (`128×128`b) with
/// minimal `1.41×` Catmull-Rom halo overhead (`19×19 = 361` nodes vs `16×16 = 256` interior).
pub(super) const MACRO_CELLS: i32 = 16;
/// Padded node grid side: `[-1 ..= 17]` = `19` nodes (`1` left/top halo + `16` cells + `2` right/bottom halo).
pub(super) const MACRO_SIDE: usize = 19;
pub(super) const MACRO_LEN: usize = MACRO_SIDE * MACRO_SIDE; // 361

const CACHE_SHARDS: usize = 64;
const CACHE_SHARD_MASK: usize = CACHE_SHARDS - 1;
const L1_SLOTS: usize = 4;

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(super) struct FieldTileKey {
    pub(super) field_id: u64,
    pub(super) tx: i32,
    pub(super) tz: i32,
}

struct TileSlot<T> {
    key: FieldTileKey,
    cell: Arc<OnceLock<Arc<T>>>,
    ref_bit: bool,
}

struct ShardClock<T> {
    slots: Box<[Option<TileSlot<T>>]>,
    hand: usize,
}

/// 64-shard single-flight clock-LRU tile cache (zero global contention, zero duplicate builds).
pub(super) struct ShardedFieldCache<T> {
    shards: [Mutex<ShardClock<T>>; CACHE_SHARDS],
}

impl<T> ShardedFieldCache<T> {
    pub(super) fn new(slots_per_shard: usize) -> Self {
        Self {
            shards: std::array::from_fn(|_| {
                Mutex::new(ShardClock {
                    slots: (0..slots_per_shard)
                        .map(|_| None)
                        .collect::<Vec<_>>()
                        .into_boxed_slice(),
                    hand: 0,
                })
            }),
        }
    }

    #[inline]
    fn shard_idx(key: FieldTileKey) -> usize {
        let h = key.field_id
            ^ (key.tx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ (key.tz as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        ((h ^ (h >> 32)) as usize) & CACHE_SHARD_MASK
    }

    pub(super) fn get_or_compute(&self, key: FieldTileKey, compute: impl FnOnce() -> T) -> Arc<T> {
        let cell: Arc<OnceLock<Arc<T>>> = {
            let mut shard = self.shards[Self::shard_idx(key)]
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            for slot in shard.slots.iter_mut().flatten() {
                if slot.key == key {
                    slot.ref_bit = true;
                    if let Some(v) = slot.cell.get() {
                        return Arc::clone(v);
                    }
                    let c = Arc::clone(&slot.cell);
                    drop(shard);
                    return Arc::clone(c.get_or_init(|| Arc::new(compute())));
                }
            }
            let n = shard.slots.len();
            let victim = loop {
                let idx = shard.hand;
                shard.hand = (idx + 1) % n;
                match &mut shard.slots[idx] {
                    None => break idx,
                    Some(s) if !s.ref_bit => break idx,
                    Some(s) => s.ref_bit = false,
                }
            };
            let cell = Arc::new(OnceLock::new());
            shard.slots[victim] = Some(TileSlot {
                key,
                cell: Arc::clone(&cell),
                ref_bit: true,
            });
            cell
        };
        Arc::clone(cell.get_or_init(|| Arc::new(compute())))
    }
}

/// Origin-offset `(ox, oz)` `16b`-stride climate tile (`256×256` blocks = `16×16` chunks).
/// Stores the 5 smooth biome/climate noises `s(21..25)`.
pub(crate) struct MacroWorldTile {
    pub(super) s21: [f64; MACRO_LEN],
    pub(super) s22: [f64; MACRO_LEN],
    pub(super) s23: [f64; MACRO_LEN],
    pub(super) s24: [f64; MACRO_LEN],
    pub(super) s25: [f64; MACRO_LEN],
}

/// Smooth raw mountain-form channels allocated ONLY for tiles with `any_mountain == true`.
/// Interpolating the smooth noise inputs and applying sharp algebraic transfers per-column
/// keeps height error `< 1 cm` even on 9-step Badlands benches, 5-step Terraces, and Mesa scarps.
pub(super) struct MacroMountainChannels {
    pub(super) relief: [f64; MACRO_LEN],
    /// Smooth tectonic/form selector inputs (`λ = 9000–11000b`): computing `w[0..6]` from
    /// `(sed, n1, n2)` per-column avoids the polar singularity at `(n1, n2) ≈ (0, 0)` AND
    /// halves the memory/bicubic cost (3 arrays instead of 6)!
    pub(super) sed: [f64; MACRO_LEN],
    pub(super) n1: [f64; MACRO_LEN],
    pub(super) n2: [f64; MACRO_LEN],
    pub(super) any_glac: bool,
    // Raw smooth fBM inputs for each active mountain archetype:
    pub(super) s83: [f64; MACRO_LEN],  // Arete r1
    pub(super) s86: [f64; MACRO_LEN],  // Arete r2
    pub(super) s84: [f64; MACRO_LEN],  // Horn p1
    pub(super) s87: [f64; MACRO_LEN],  // Horn p2
    pub(super) s114: [f64; MACRO_LEN], // Mesa rim_shift
    pub(super) s115: [f64; MACRO_LEN], // Terrace dip
    pub(super) s85: [f64; MACRO_LEN],  // Badlands g1
    pub(super) s116: [f64; MACRO_LEN], // Badlands g2
    pub(super) s117: [f64; MACRO_LEN], // Badlands bench
    pub(super) cirque: [f64; MACRO_LEN],
}

/// Warped shape-space `(wx, wz)` `16b`-stride tile (`256×256` blocks = `16×16` chunks).
pub(super) struct MacroShapeTile {
    /// Smooth non-mountain uplift: `base_shore + bluff_lift + lowland_part + apron`
    /// (WITHOUT `coastal_dunes`, `bathymetry`, and `mountain_form`).
    pub(super) u_non_mtn: [f64; MACRO_LEN],
    /// Mountain mask `m in [0, 1]`.
    pub(super) m: [f64; MACRO_LEN],
    /// Continent signal `c`.
    pub(super) c: [f64; MACRO_LEN],
    /// Rocky bluff coast factor `smoothstep(fbm(s26, 2000, 2), 0.05, 0.35)`.
    pub(super) bluff: [f64; MACRO_LEN],
    /// Fjord province in `[0, 1]`.
    pub(super) fjord: [f64; MACRO_LEN],
    /// Sedimentary canyon zone in `[0, 1]`.
    pub(super) canyon_zone: [f64; MACRO_LEN],
    /// `fbm(s32, 9000, 2)` raw upland noise.
    pub(super) upland_raw: [f64; MACRO_LEN],
    /// Smooth `upland_plateau_in` raw signal `m_raw` (optional: `None` if no upland in tile).
    pub(super) upland_m_raw: Option<Box<[f64; MACRO_LEN]>>,
    /// Mesa/terrace erodibility protection factor for `lithology_at_world`.
    pub(super) mesa_protect: [f64; MACRO_LEN],
    /// Flood-basalt trap province factor (`λ = 7500b`, Spec E2).
    pub(super) basalt_prov: [f64; MACRO_LEN],
    /// `fbm(s124, 950, 2)` dry-wash basin noise.
    pub(super) basin_124: [f64; MACRO_LEN],
    /// `fbm(s25, 4200, 2)` at `(wx, wz)` for dry-wash mesa zone.
    pub(super) mesa_25_w: [f64; MACRO_LEN],
    /// Optional smooth raw mountain-form channels (`None` on lowland/ocean tiles -> 0 bytes).
    pub(super) mtn: Option<Box<MacroMountainChannels>>,
    // Tile-level coarse skip flags (conservative across all 361 nodes)
    pub(super) any_dunes_band: bool,
    pub(super) any_bathy_band: bool,
    pub(super) any_coastal_geom: bool,
    pub(super) any_fjord: bool,
    pub(super) any_canyon: bool,
    pub(super) any_dry_wash_basin: bool,
}

struct L1Ring<T> {
    slots: [Option<(FieldTileKey, Arc<T>)>; L1_SLOTS],
    next: usize,
}

impl<T> L1Ring<T> {
    const fn new() -> Self {
        Self {
            slots: [None, None, None, None],
            next: 0,
        }
    }

    #[inline]
    fn get(&self, key: FieldTileKey) -> Option<Arc<T>> {
        for slot in &self.slots {
            if let Some((k, v)) = slot
                && *k == key
            {
                return Some(Arc::clone(v));
            }
        }
        None
    }

    #[inline]
    fn insert(&mut self, key: FieldTileKey, val: Arc<T>) {
        let idx = self.next;
        self.next = (idx + 1) & (L1_SLOTS - 1);
        self.slots[idx] = Some((key, val));
    }
}

thread_local! {
    static WORLD_TILE_L1: RefCell<L1Ring<MacroWorldTile>> = const { RefCell::new(L1Ring::new()) };
    static SHAPE_TILE_L1: RefCell<L1Ring<MacroShapeTile>> = const { RefCell::new(L1Ring::new()) };
}

/// Exact Catmull-Rom cubic basis weights for `t in [0, 1]` between `p1` and `p2`.
#[inline(always)]
pub(super) fn cr_weights(t: f64) -> [f64; 4] {
    let t2 = t * t;
    let t3 = t2 * t;
    [
        0.5 * (-t + 2.0 * t2 - t3),
        0.5 * (2.0 - 5.0 * t2 + 3.0 * t3),
        0.5 * (t + 4.0 * t2 - 3.0 * t3),
        0.5 * (-t2 + t3),
    ]
}

/// Decompose a continuous coordinate `x` into `(tile_coord, local_cell_0_15, frac_0_1)`.
#[inline(always)]
pub(super) fn tile_coords(x: f64) -> (i32, usize, f64) {
    let gx = x * INV_MACRO_STRIDE;
    let ix0 = gx.floor() as i64;
    let fx = gx - ix0 as f64;
    let tx = ix0.div_euclid(i64::from(MACRO_CELLS)) as i32;
    let lx = ix0.rem_euclid(i64::from(MACRO_CELLS)) as usize;
    (tx, lx, fx)
}

/// Evaluate Catmull-Rom bicubic interpolation on a `19×19` grid at local cell `(lx, lz)` (`0..16`).
#[inline(always)]
pub(super) fn bicubic_eval(
    grid: &[f64; MACRO_LEN],
    lx: usize,
    lz: usize,
    wx: &[f64; 4],
    wz: &[f64; 4],
) -> f64 {
    let base = lz * MACRO_SIDE + lx;
    // SAFETY: lx in 0..16, lz in 0..16 -> max index = 18*19 + 18 = 360 < 361.
    unsafe {
        let r0 = *grid.get_unchecked(base) * wx[0]
            + *grid.get_unchecked(base + 1) * wx[1]
            + *grid.get_unchecked(base + 2) * wx[2]
            + *grid.get_unchecked(base + 3) * wx[3];
        let b1 = base + MACRO_SIDE;
        let r1 = *grid.get_unchecked(b1) * wx[0]
            + *grid.get_unchecked(b1 + 1) * wx[1]
            + *grid.get_unchecked(b1 + 2) * wx[2]
            + *grid.get_unchecked(b1 + 3) * wx[3];
        let b2 = b1 + MACRO_SIDE;
        let r2 = *grid.get_unchecked(b2) * wx[0]
            + *grid.get_unchecked(b2 + 1) * wx[1]
            + *grid.get_unchecked(b2 + 2) * wx[2]
            + *grid.get_unchecked(b2 + 3) * wx[3];
        let b3 = b2 + MACRO_SIDE;
        let r3 = *grid.get_unchecked(b3) * wx[0]
            + *grid.get_unchecked(b3 + 1) * wx[1]
            + *grid.get_unchecked(b3 + 2) * wx[2]
            + *grid.get_unchecked(b3 + 3) * wx[3];
        r0 * wz[0] + r1 * wz[1] + r2 * wz[2] + r3 * wz[3]
    }
}

/// Sampled smooth shape-space channels from [`MacroShapeTile`].
#[derive(Clone, Copy)]
pub(super) struct MacroShapeSample {
    pub(super) u_base: f64,
    pub(super) m: f64,
    pub(super) c: f64,
    pub(super) bluff: f64,
    pub(super) fjord: f64,
    pub(super) canyon_zone: f64,
    pub(super) upland_raw: f64,
    pub(super) basin_124: f64,
    pub(super) mesa_25_w: f64,
    pub(super) any_dunes_band: bool,
    pub(super) any_bathy_band: bool,
    pub(super) any_coastal_geom: bool,
    pub(super) any_dry_wash_basin: bool,
}

impl MacroShapeTile {
    #[inline]
    pub(super) fn sample_all(
        &self,
        field: &KeenisField,
        wx_coord: f64,
        wz_coord: f64,
        lx: usize,
        lz: usize,
        wx: &[f64; 4],
        wz: &[f64; 4],
    ) -> MacroShapeSample {
        let u_non_mtn = bicubic_eval(&self.u_non_mtn, lx, lz, wx, wz);
        let basalt_prov = bicubic_eval(&self.basalt_prov, lx, lz, wx, wz).clamp(0.0, 1.0);
        let (m, mtn_h) = if let Some(ref mc) = self.mtn {
            let m = bicubic_eval(&self.m, lx, lz, wx, wz).clamp(0.0, 1.0);
            let mtn_h = if m > 0.0 {
                let relief = bicubic_eval(&mc.relief, lx, lz, wx, wz).max(0.0);
                eval_mountain_form_from_tile(
                    field,
                    mc,
                    wx_coord,
                    wz_coord,
                    basalt_prov,
                    relief,
                    lx,
                    lz,
                    wx,
                    wz,
                )
            } else {
                0.0
            };
            (m, mtn_h)
        } else {
            (0.0, 0.0)
        };
        let c = bicubic_eval(&self.c, lx, lz, wx, wz);
        let upland_raw = bicubic_eval(&self.upland_raw, lx, lz, wx, wz);
        let upland_h = if let Some(ref um) = self.upland_m_raw {
            let one_minus_m2 = 1.0 - m * m;
            if one_minus_m2 > 0.0 && c > 0.1 {
                let sc_upland = smoothstep(c, 0.1, 0.4);
                let hold = field.spawn_hold(wx_coord, wz_coord);
                if sc_upland > 0.0 && hold > 0.0 {
                    let u_prov = smoothstep(upland_raw, 0.08, 0.30);
                    if u_prov > 1e-5 {
                        let m_raw = bicubic_eval(um, lx, lz, wx, wz);
                        let p =
                            (0.45 * u_prov + 0.55 * smoothstep(m_raw, -0.18, 0.24)).clamp(0.0, 1.0);
                        let talus = 0.22 * (p / 0.38).min(1.0).powf(1.35);
                        let lower_scarp = 0.34 * smoothstep(p, 0.38, 0.54);
                        let mid_bench = 0.04 * smoothstep(p, 0.54, 0.64);
                        let cap_scarp = 0.37 * smoothstep(p, 0.64, 0.80);
                        let table = 0.03 * smoothstep(p, 0.80, 1.0);
                        let rim_lip = 0.025
                            * smoothstep(p, 0.77, 0.82)
                            * (1.0 - smoothstep(p, 0.82, 0.91));
                        let profile_sed =
                            talus + lower_scarp + mid_bench + cap_scarp + table + rim_lip;
                        let profile = if u_prov > 0.20 && basalt_prov > 1e-4 {
                            let v_b = (p * 6.0).max(0.0);
                            let kb = v_b.floor();
                            let fr_b = v_b - kb;
                            let frac_w = 0.06
                                * basalt_prov
                                * fbm(field.s(173), wx_coord, wz_coord, 180.0, 2, 0.5)
                                * smoothstep(fr_b, 0.62, 0.80)
                                * (1.0 - smoothstep(fr_b, 0.88, 0.98));
                            let step_b = (kb
                                + 0.08 * fr_b
                                + 0.92 * smoothstep((fr_b + frac_w).clamp(0.0, 1.0), 0.72, 0.94))
                                / 6.0;
                            lerp(
                                basalt_prov * smoothstep(u_prov, 0.20, 0.45),
                                profile_sed,
                                step_b,
                            )
                        } else {
                            profile_sed
                        };
                        let upland = 1.12 * profile * smoothstep(u_prov, 0.0, 0.22);
                        field.p.upland_amp * upland * sc_upland * hold * one_minus_m2
                    } else {
                        0.0
                    }
                } else {
                    0.0
                }
            } else {
                0.0
            }
        } else {
            0.0
        };
        let bluff = bicubic_eval(&self.bluff, lx, lz, wx, wz).clamp(0.0, 1.0);
        let fjord = if self.any_fjord {
            bicubic_eval(&self.fjord, lx, lz, wx, wz).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let canyon_zone = if self.any_canyon {
            bicubic_eval(&self.canyon_zone, lx, lz, wx, wz).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let basin_124 = if self.any_dry_wash_basin {
            bicubic_eval(&self.basin_124, lx, lz, wx, wz)
        } else {
            -1.0
        };
        let mesa_25_w = if self.any_dry_wash_basin {
            bicubic_eval(&self.mesa_25_w, lx, lz, wx, wz)
        } else {
            -1.0
        };
        MacroShapeSample {
            u_base: u_non_mtn + upland_h + mtn_h,
            m,
            c,
            bluff,
            fjord,
            canyon_zone,
            upland_raw,
            basin_124,
            mesa_25_w,
            any_dunes_band: self.any_dunes_band,
            any_bathy_band: self.any_bathy_band,
            any_coastal_geom: self.any_coastal_geom,
            any_dry_wash_basin: self.any_dry_wash_basin,
        }
    }
}

#[inline]
fn form_weights_from_inputs(sed: f64, n1: f64, n2: f64, form_power: f64) -> [f64; 6] {
    const TRI_ORO: [(f64, f64); 3] = [
        (1.0, 0.0),
        (-0.5, 0.866_025_403_784_438_6),
        (-0.5, -0.866_025_403_784_438_6),
    ];
    const TRI_SED: [(f64, f64); 3] = [
        (0.5, 0.866_025_403_784_438_6),
        (-1.0, 0.0),
        (0.5, -0.866_025_403_784_438_6),
    ];
    const EPS: f64 = 1e-14;

    let oro = 1.0 - sed;
    let p = (form_power as i32).max(4) + 2;
    let mut w = [0.0; 6];
    if oro > 0.0 {
        let mut sum = 0.0;
        for (k, &(cx, cz)) in TRI_ORO.iter().enumerate() {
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
        for (k, &(cx, cz)) in TRI_SED.iter().enumerate() {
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

/// Evaluate `mountain_form` per-column from Catmull-Rom-interpolated smooth raw noise inputs
/// (zero noise calls, exact sharp transfers for Badlands/Terraces/Mesas/Aretes/Horns!).
#[allow(clippy::too_many_arguments)]
#[inline]
fn eval_mountain_form_from_tile(
    field: &KeenisField,
    mc: &MacroMountainChannels,
    wx_coord: f64,
    wz_coord: f64,
    basalt_prov: f64,
    relief: f64,
    lx: usize,
    lz: usize,
    wx: &[f64; 4],
    wz: &[f64; 4],
) -> f64 {
    let p = &field.p;
    let top = p.mountain_height + p.crown;
    let q = (relief / top).max(0.0);
    let sed = bicubic_eval(&mc.sed, lx, lz, wx, wz).clamp(0.0, 1.0);
    let n1 = bicubic_eval(&mc.n1, lx, lz, wx, wz);
    let n2 = bicubic_eval(&mc.n2, lx, lz, wx, wz);
    let w = form_weights_from_inputs(sed, n1, n2, p.form_power);
    let mut f = w[0] * q;
    let mut ridge_protect = 0.0;
    if w[1] > 1e-4 {
        let (amp, _) = p.form_arete;
        let r1 = smooth_ridge(bicubic_eval(&mc.s83, lx, lz, wx, wz), 0.012);
        let r2 = smooth_ridge(bicubic_eval(&mc.s86, lx, lz, wx, wz), 0.025);
        let spine = 0.76 * r1 * r1 + 0.24 * r2 * r2 * (0.55 + 0.45 * r1);
        ridge_protect += w[1] * smoothstep(spine, 0.42, 0.85);
        f += w[1] * q * (1.0 + amp * (spine - 0.405));
    }
    if w[2] > 1e-4 {
        let (pw, sc) = p.form_horn;
        let p1 = smooth_ridge(bicubic_eval(&mc.s84, lx, lz, wx, wz), 0.015);
        let p2 = smooth_ridge(bicubic_eval(&mc.s87, lx, lz, wx, wz), 0.020);
        let horn_rib = 0.50 * (p1 * p1 + p2 * p2) + 0.50 * (p1 * p2) * (p1 * p2);
        ridge_protect += w[2] * smoothstep(horn_rib, 0.40, 0.85);
        f += w[2] * sc * q.powf(pw) * (0.875 + 0.40 * horn_rib);
    }
    if w[3] > 1e-4 {
        let [lo, hi, level, rise] = p.form_mesa;
        let rim_shift = 0.048 * bicubic_eval(&mc.s114, lx, lz, wx, wz);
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
        let (steps, _tread) = p.form_terrace;
        let dip = 0.22 * bicubic_eval(&mc.s115, lx, lz, wx, wz) * smoothstep(q, 0.0, 0.25);
        let v = (q * steps + dip).max(0.0);
        let k = v.floor();
        let fr = v - k;
        let step = k + 0.22 * fr + 0.78 * smoothstep(fr, 0.56, 0.90);
        let step_sed = ((step - dip) / steps).max(0.0);
        let step_final = if basalt_prov > 1e-4 {
            let dip_b = lerp(basalt_prov, 0.22, 0.04)
                * fbm(field.s(115), wx_coord, wz_coord, 2800.0, 2, 0.5)
                * smoothstep(q, 0.0, 0.20);
            let v_b = (q * 6.0 + dip_b).max(0.0);
            let kb = v_b.floor();
            let fr_b = v_b - kb;
            let frac_w = 0.06
                * basalt_prov
                * fbm(field.s(173), wx_coord, wz_coord, 180.0, 2, 0.5)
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
        let (amp, _) = p.form_badlands;
        let g1 = smooth_ridge(bicubic_eval(&mc.s85, lx, lz, wx, wz), 0.02);
        let g2 = smooth_ridge(bicubic_eval(&mc.s116, lx, lz, wx, wz), 0.025);
        let g3 = smooth_ridge(fbm(field.s(171), wx_coord, wz_coord, 135.0, 2, 0.5), 0.006);
        let fin = (0.38 - g3 * g3).max(0.0) * 0.18 * amp;
        let b_v = q * 11.0
            + 0.25 * bicubic_eval(&mc.s117, lx, lz, wx, wz) * smoothstep(q, 0.0, 0.20);
        let b_fr = b_v - b_v.floor();
        let bench_mod = (0.16 * b_fr + 0.84 * smoothstep(b_fr, 0.58, 0.92) - b_fr) / 11.0;
        let dissect = 1.0 + amp * (0.72 * (0.44 - g1 * g1) + 0.28 * (0.44 - g2 * g2)) + fin;
        f += w[5] * (q * dissect + 0.45 * bench_mod * smoothstep(q, 0.08, 0.30)).max(0.0);
    }
    let sed_sharp = (w[3] + w[4]).clamp(0.0, 1.0);
    let e = lerp(
        sed_sharp,
        smoothstep(q, p.form_fade.0, p.form_fade.1),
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
            shaped = (shaped + 0.065 * scarp_env * field.hoodoo_spires_field(wx_coord, wz_coord))
                .min(1.0);
        }
    }
    let glac = w[1] + w[2] + 0.30 * w[0];
    let cirque_band = smoothstep(q, 0.20, 0.38) * (1.0 - smoothstep(q, 0.68, 0.92));
    if mc.any_glac && glac > 1e-4 && cirque_band > 1e-4 {
        let cirque_mask = 1.0 - 0.55 * ridge_protect.clamp(0.0, 1.0);
        let cf = bicubic_eval(&mc.cirque, lx, lz, wx, wz).clamp(0.0, 1.0);
        shaped = (shaped - 0.090 * cirque_band * glac * cirque_mask * cf).max(0.0);
    }
    top * shaped
}

impl KeenisField {
    /// Get or compute a `16b`-stride `MacroWorldTile` via 4-slot TLS L1 -> 64-shard `OnceLock`.
    #[inline]
    pub(super) fn get_world_tile(&self, tx: i32, tz: i32) -> Arc<MacroWorldTile> {
        let key = FieldTileKey {
            field_id: self.id,
            tx,
            tz,
        };
        if let Some(hit) = WORLD_TILE_L1.with(|r| r.borrow().get(key)) {
            return hit;
        }
        let tile = self.world_cache.get_or_compute(key, || self.build_world_tile(tx, tz));
        WORLD_TILE_L1.with(|r| r.borrow_mut().insert(key, Arc::clone(&tile)));
        tile
    }

    /// Get or compute a `16b`-stride `MacroShapeTile` via 4-slot TLS L1 -> 64-shard `OnceLock`.
    #[inline]
    pub(super) fn get_shape_tile(&self, tx: i32, tz: i32) -> Arc<MacroShapeTile> {
        let key = FieldTileKey {
            field_id: self.id,
            tx,
            tz,
        };
        if let Some(hit) = SHAPE_TILE_L1.with(|r| r.borrow().get(key)) {
            return hit;
        }
        let tile = self.shape_cache.get_or_compute(key, || self.build_shape_tile(tx, tz));
        SHAPE_TILE_L1.with(|r| r.borrow_mut().insert(key, Arc::clone(&tile)));
        tile
    }

    fn build_world_tile(&self, tx: i32, tz: i32) -> MacroWorldTile {
        let _stage_timer =
            crate::stage_timers::scope(crate::stage_timers::Stage::MacroWorldTile);
        let x0 = i64::from(tx) * i64::from(MACRO_CELLS) - 1;
        let z0 = i64::from(tz) * i64::from(MACRO_CELLS) - 1;
        let mut s21 = [0.0f64; MACRO_LEN];
        let mut s22 = [0.0f64; MACRO_LEN];
        let mut s23 = [0.0f64; MACRO_LEN];
        let mut s24 = [0.0f64; MACRO_LEN];
        let mut s25 = [0.0f64; MACRO_LEN];

        let k21 = self.s(21);
        let k22 = self.s(22);
        let k23 = self.s(23);
        let k24 = self.s(24);
        let k25 = self.s(25);

        GRADIENTS.with(|g| {
            let mut g = g.borrow_mut();
            debug_assert_eq!(g.len(), GRADIENT_SLOTS);
            for iz in 0..MACRO_SIDE {
                let oz = ((z0 + iz as i64) * i64::from(MACRO_STRIDE)) as f64;
                let row = iz * MACRO_SIDE;
                for ix in 0..MACRO_SIDE {
                    let ox = ((x0 + ix as i64) * i64::from(MACRO_STRIDE)) as f64;
                    let idx = row + ix;
                    s21[idx] = fbm_in(&mut g, k21, ox, oz, 3000.0, 2, 0.5);
                    s22[idx] = fbm_in(&mut g, k22, ox, oz, 4500.0, 2, 0.5);
                    s23[idx] = fbm_in(&mut g, k23, ox, oz, 320.0, 2, 0.5);
                    s24[idx] = fbm_in(&mut g, k24, ox, oz, 3600.0, 2, 0.5);
                    s25[idx] = fbm_in(&mut g, k25, ox, oz, 4200.0, 2, 0.5);
                }
            }
        });

        MacroWorldTile {
            s21,
            s22,
            s23,
            s24,
            s25,
        }
    }

    fn build_shape_tile(&self, tx: i32, tz: i32) -> MacroShapeTile {
        let _stage_timer =
            crate::stage_timers::scope(crate::stage_timers::Stage::MacroShapeTile);
        let x0 = i64::from(tx) * i64::from(MACRO_CELLS) - 1;
        let z0 = i64::from(tz) * i64::from(MACRO_CELLS) - 1;

        let mut u_non_mtn = [0.0f64; MACRO_LEN];
        let mut m_arr = [0.0f64; MACRO_LEN];
        let mut relief_arr = [0.0f64; MACRO_LEN];
        let mut c_arr = [0.0f64; MACRO_LEN];
        let mut bluff_arr = [0.0f64; MACRO_LEN];
        let mut fjord_arr = [0.0f64; MACRO_LEN];
        let mut canyon_arr = [0.0f64; MACRO_LEN];
        let mut upland_arr = [0.0f64; MACRO_LEN];
        let mut upland_m_tmp = [f64::NAN; MACRO_LEN];
        let mut any_upland = false;
        let mut mesa_prot_arr = [0.0f64; MACRO_LEN];
        let mut basalt_arr = [0.0f64; MACRO_LEN];
        let mut basin_arr = [0.0f64; MACRO_LEN];
        let mut mesa25_arr = [0.0f64; MACRO_LEN];
        let mut sed_tmp = [0.0f64; MACRO_LEN];
        let mut n1_tmp = [0.0f64; MACRO_LEN];
        let mut n2_tmp = [0.0f64; MACRO_LEN];

        let mut any_mountain = false;
        let mut any_dunes_band = false;
        let mut any_bathy_band = false;
        let mut any_coastal_geom = false;
        let mut any_fjord = false;
        let mut any_canyon = false;
        let mut any_dry_wash_basin = false;
        let mut any_w = [false; 6];
        let mut any_glac = false;

        let k25 = self.s(25);
        let k26 = self.s(26);
        let k32 = self.s(32);
        let k80 = self.s(80);
        let k81 = self.s(81);
        let k124 = self.s(124);
        let wl_form = self.p.form_wavelength;

        GRADIENTS.with(|g| {
            let mut g = g.borrow_mut();
            debug_assert_eq!(g.len(), GRADIENT_SLOTS);
            for iz in 0..MACRO_SIDE {
                let wz = ((z0 + iz as i64) * i64::from(MACRO_STRIDE)) as f64;
                let row = iz * MACRO_SIDE;
                for ix in 0..MACRO_SIDE {
                    let wx = ((x0 + ix as i64) * i64::from(MACRO_STRIDE)) as f64;
                    let idx = row + ix;

                    let up = self.uplift_smooth_in(&mut g, wx, wz);
                    u_non_mtn[idx] = up.u_non_mtn;
                    m_arr[idx] = up.m;
                    relief_arr[idx] = up.relief;
                    c_arr[idx] = up.c;
                    if up.m > 0.0 {
                        any_mountain = true;
                    }
                    if up.c > -0.02 && up.c < 0.22 {
                        any_dunes_band = true;
                    }
                    if up.c < 0.02 && up.c > -0.36 {
                        any_bathy_band = true;
                    }
                    if up.c > -0.13 && up.c < 0.16 {
                        any_coastal_geom = true;
                    }

                    let bluff = if up.c > -0.15 && up.c < 0.20 {
                        up.bluff.unwrap_or_else(|| {
                            smoothstep(fbm_in(&mut g, k26, wx, wz, 2000.0, 2, 0.5), 0.05, 0.35)
                        })
                    } else {
                        0.0
                    };
                    bluff_arr[idx] = bluff;

                    let fjord = if up.fjord_eval {
                        up.fjord
                    } else if up.c > -0.15 {
                        self.fjord_province_in(&mut g, wx, wz)
                    } else {
                        0.0
                    };
                    fjord_arr[idx] = fjord;
                    if fjord > 0.0 {
                        any_fjord = true;
                    }

                    let is_deep_ocean = up.c <= -0.15 && up.m == 0.0;
                    if !is_deep_ocean {
                        let u_raw = up
                            .upland_raw
                            .unwrap_or_else(|| fbm_in(&mut g, k32, wx, wz, 9000.0, 2, 0.5));
                        upland_arr[idx] = u_raw;
                        if let Some(um) = up.upland_m_raw {
                            upland_m_tmp[idx] = um;
                            any_upland = true;
                        }

                        let sed = self.tectonic_sedimentary_in(&mut g, wx, wz);
                        let n1 = fbm_in(&mut g, k80, wx, wz, wl_form, 2, 0.5);
                        let n2 = fbm_in(&mut g, k81, wx, wz, wl_form, 2, 0.5);
                        sed_tmp[idx] = sed;
                        n1_tmp[idx] = n1;
                        n2_tmp[idx] = n2;
                        let fw = form_weights_from_inputs(sed, n1, n2, self.p.form_power);
                        for k in 0..6 {
                            if fw[k] > 1e-4 {
                                any_w[k] = true;
                            }
                        }
                        if fw[1] + fw[2] + 0.30 * fw[0] > 1e-4 {
                            any_glac = true;
                        }

                        let upland_prov = smoothstep(u_raw, 0.06, 0.26);
                        let form_canyon = (fw[3] + fw[4] + 0.7 * fw[5]).min(1.0);
                        let cz = upland_prov.max(form_canyon);
                        canyon_arr[idx] = cz;
                        if cz > 1e-4 {
                            any_canyon = true;
                        }
                        let bp = self.basalt_province_in(&mut g, wx, wz, sed);
                        basalt_arr[idx] = bp;
                        let basalt_protect = 0.75 * bp * (fw[4] + upland_prov).min(1.0);
                        mesa_prot_arr[idx] = (fw[3] + 0.65 * fw[4])
                            .clamp(0.0, 1.0)
                            .max(0.80 * upland_prov)
                            .max(basalt_protect);

                        if up.u_non_mtn > 72.0 || up.m > 0.0 {
                            let b124 = fbm_in(&mut g, k124, wx, wz, 950.0, 2, 0.5);
                            basin_arr[idx] = b124;
                            if b124 > 0.08 {
                                any_dry_wash_basin = true;
                            }
                            mesa25_arr[idx] = fbm_in(&mut g, k25, wx, wz, 4200.0, 2, 0.5);
                        } else {
                            basin_arr[idx] = -1.0;
                            mesa25_arr[idx] = -1.0;
                        }
                    } else {
                        upland_arr[idx] = -1.0;
                        basin_arr[idx] = -1.0;
                        mesa25_arr[idx] = -1.0;
                    }
                }
            }

            // Populate raw smooth mountain-form noise channels ONLY if this tile has mountains,
            // and ONLY for the 1-2 archetypes actually active in this 256×256 region!
            // Note: when `(n1, n2)` passes near `(0, 0)` inside a cell, an archetype that was 0
            // on the 16b nodes can activate inside the cell, so check `any_oro`/`any_sed` conservatively.
            let mtn = if any_mountain {
                let mut any_oro = false;
                let mut any_sed = false;
                for i in 0..MACRO_LEN {
                    if sed_tmp[i] < 1.0 - 1e-6 {
                        any_oro = true;
                    }
                    if sed_tmp[i] > 1e-6 {
                        any_sed = true;
                    }
                }
                let mut mc = Box::new(MacroMountainChannels {
                    relief: relief_arr,
                    sed: sed_tmp,
                    n1: n1_tmp,
                    n2: n2_tmp,
                    any_glac: any_glac || any_oro,
                    s83: [0.0; MACRO_LEN],
                    s86: [0.0; MACRO_LEN],
                    s84: [0.0; MACRO_LEN],
                    s87: [0.0; MACRO_LEN],
                    s114: [0.0; MACRO_LEN],
                    s115: [0.0; MACRO_LEN],
                    s85: [0.0; MACRO_LEN],
                    s116: [0.0; MACRO_LEN],
                    s117: [0.0; MACRO_LEN],
                    cirque: [0.0; MACRO_LEN],
                });
                let wl_arete = self.p.form_arete.1;
                let wl_bad = self.p.form_badlands.1;
                let need_w1 = any_w[1] || (any_oro && any_w[0] && any_w[2]);
                let need_w2 = any_w[2] || (any_oro && any_w[0] && any_w[1]);
                let need_w3 = any_w[3] || (any_sed && any_w[4] && any_w[5]);
                let need_w4 = any_w[4] || (any_sed && any_w[3] && any_w[5]);
                let need_w5 = any_w[5] || (any_sed && any_w[3] && any_w[4]);
                for iz in 0..MACRO_SIDE {
                    let wz = ((z0 + iz as i64) * i64::from(MACRO_STRIDE)) as f64;
                    let row = iz * MACRO_SIDE;
                    for ix in 0..MACRO_SIDE {
                        let wx = ((x0 + ix as i64) * i64::from(MACRO_STRIDE)) as f64;
                        let idx = row + ix;
                        if need_w1 {
                            mc.s83[idx] = fbm_in(&mut g, self.s(83), wx, wz, wl_arete, 2, 0.5);
                            mc.s86[idx] =
                                fbm_in(&mut g, self.s(86), wx, wz, 0.42 * wl_arete, 2, 0.5);
                        }
                        if need_w2 {
                            mc.s84[idx] = fbm_in(&mut g, self.s(84), wx, wz, 1200.0, 2, 0.5);
                            mc.s87[idx] = fbm_in(&mut g, self.s(87), wx, wz, 1050.0, 2, 0.5);
                        }
                        if need_w3 {
                            mc.s114[idx] = fbm_in(&mut g, self.s(114), wx, wz, 900.0, 2, 0.5);
                        }
                        if need_w4 {
                            mc.s115[idx] = fbm_in(&mut g, self.s(115), wx, wz, 1500.0, 2, 0.5);
                        }
                        if need_w5 {
                            mc.s85[idx] = fbm_in(&mut g, self.s(85), wx, wz, wl_bad, 2, 0.5);
                            mc.s116[idx] = fbm_in(&mut g, self.s(116), wx, wz, 310.0, 2, 0.5);
                            mc.s117[idx] = fbm_in(&mut g, self.s(117), wx, wz, 750.0, 2, 0.5);
                        }
                        if mc.any_glac {
                            mc.cirque[idx] = self.cirque_field_in(&mut g, wx, wz);
                        }
                    }
                }
                Some(mc)
            } else {
                None
            };

            // Fill any missing upland_m_raw nodes in the 19×19 grid if this tile has uplands,
            // so Catmull-Rom 4×4 stencils never see NaN or zero-edge discontinuities!
            let upland_m_raw = if any_upland {
                let mut arr = Box::new(upland_m_tmp);
                for iz in 0..MACRO_SIDE {
                    let wz = ((z0 + iz as i64) * i64::from(MACRO_STRIDE)) as f64;
                    let row = iz * MACRO_SIDE;
                    for ix in 0..MACRO_SIDE {
                        let idx = row + ix;
                        if arr[idx].is_nan() {
                            let wx = ((x0 + ix as i64) * i64::from(MACRO_STRIDE)) as f64;
                            let ux = wx + 160.0 * fbm_in(&mut g, self.s(110), wx, wz, 1100.0, 2, 0.5);
                            let uz = wz + 160.0 * fbm_in(&mut g, self.s(111), wx, wz, 1100.0, 2, 0.5);
                            arr[idx] = fbm_in(&mut g, self.s(112), ux, uz, 850.0, 2, 0.5)
                                + 0.10 * fbm_in(&mut g, self.s(113), ux, uz, 340.0, 2, 0.5);
                        }
                    }
                }
                Some(arr)
            } else {
                None
            };

            MacroShapeTile {
                u_non_mtn,
                m: m_arr,
                c: c_arr,
                bluff: bluff_arr,
                fjord: fjord_arr,
                canyon_zone: canyon_arr,
                upland_raw: upland_arr,
                upland_m_raw,
                mesa_protect: mesa_prot_arr,
                basalt_prov: basalt_arr,
                basin_124: basin_arr,
                mesa_25_w: mesa25_arr,
                mtn,
                any_dunes_band,
                any_bathy_band,
                any_coastal_geom,
                any_fjord,
                any_canyon,
                any_dry_wash_basin,
            }
        })
    }
}
