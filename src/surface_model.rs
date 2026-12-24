// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ethan Poag.
//! Roughness surface model: the top solid block of a column as the Keenis terrain pack
//! generates it, from the macro field plus the `keenis:roughness` noise.
//!
//! Mirrors `keenis/terrain-pack/.../density_function/final_density.json` (caves and the
//! beardifier left out: the far view cannot know them). With `b = H - y` and
//! `H = clamp(field.height, -56, 1960)`:
//!
//! ```text
//! f = b/48 + R(x,y,z) * (0.08 + 0.12*mountain) * (1 - 0.85*coast)   when -96 <= b < 96
//! f = b/48                                                           otherwise
//! density = clamp(f, -2, 2)
//! ```
//!
//! The server evaluates `density` only at cell corners (4 x 8 x 4 blocks, aligned to
//! absolute multiples of 4 in x/z and 8 in y; `min_y` -64 is such a multiple) and
//! interpolates between them, z first, then x, then along y in steps of 1/8 (Pumpkin's
//! `Interpolated::fill_cell`, `f32` arithmetic). `H`, `mountain` and `coast` are
//! `flat_cache`s, i.e. read at the corner column itself, which is always quart aligned.
//! A block is solid where the interpolated density is > 0.
//!
//! Convention with `R = 0`: density is `H_i - y` over 48, with `H_i` the bilinear mix of the
//! four corner columns' heights, so the top solid block is `ceil(H_i) - 1`: `floor(H_i)`, and
//! at a whole `H_i` the block at `y == H_i` has density 0 (air) up to `f32` rounding of the
//! y steps, so do not rely on which side a whole `H_i` lands.
//!
//! Which function the client uses: [`surface_y`] for an LOD cell up to [`FINE_MAX_WIDTH`]
//! blocks wide (one corner-cell interpolation per sample point); [`surface_y_coarse`] for
//! wider cells, where the interpolation across a 4 block cell is below the cell's own size.
//!
//! Std only; takes closures so the same file builds on the server and in the client.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::cast_lossless,
    clippy::cast_possible_wrap,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::items_after_statements,
    clippy::needless_range_loop
)]

/// Lowest block y of the overworld the pack defines (`min_y`); also a cell-grid multiple of 8.
pub const MIN_Y: i32 = -64;
/// Cell size in x and z.
pub const CELL_XZ: i32 = 4;
/// Cell size in y.
pub const CELL_Y: i32 = 8;
/// Widest LOD cell the client evaluates with [`surface_y`]; wider ones use [`surface_y_coarse`].
pub const FINE_MAX_WIDTH: i32 = 4;

const HEIGHT_MIN: f32 = -56.0;
const HEIGHT_MAX: f32 = 1960.0;
/// `y_clamped_gradient` of `keenis:depth`: `from_y` -64 (value 64) to `to_y` 2032 (value -2032).
const GRADIENT_FROM_Y: i32 = -64;
const GRADIENT_TO_Y: i32 = 2032;
/// 1/48, `keenis:below_surface` scale.
const BELOW_SURFACE_SCALE: f32 = 1.0 / 48.0;
const ROUGH_MIN_B: f32 = -96.0;
const ROUGH_MAX_B: f32 = 96.0;
const ROUGH_BASE: f32 = 0.08;
const ROUGH_RANGE_GAIN: f32 = 0.12;
const ROUGH_COAST_GAIN: f32 = -0.85;
const DENSITY_LIMIT: f32 = 2.0;
/// Cells whose lowest corner is this far above the highest corner column's `H` are taken as
/// all air: roughness (|R| well under 2) times its largest weight 0.2 stays below 20/48.
const ABOVE_SURFACE_MARGIN: i32 = 20;

/// What the field gives for a column: `(height, mountain, coast)`.
pub type FieldColumn = (f64, f64, f64);

/// A corner column with its roughness weight worked out once.
#[derive(Clone, Copy)]
struct Corner {
    x: i32,
    z: i32,
    h: f32,
    weight: f32,
}

impl Corner {
    fn new(x: i32, z: i32, (height, mountain, coast): FieldColumn) -> Self {
        let h = (height as f32).clamp(HEIGHT_MIN, HEIGHT_MAX);
        let range = ROUGH_BASE + mountain as f32 * ROUGH_RANGE_GAIN;
        let shore = 1.0 + coast as f32 * ROUGH_COAST_GAIN;
        Self {
            x,
            z,
            h,
            weight: range * shore,
        }
    }

    /// `final_density`'s clamped argument at the corner (x, y, z) of this column.
    #[inline]
    fn density<F: FnMut(i32, i32, i32) -> f64 + ?Sized>(&self, y: i32, rough: &mut F) -> f32 {
        let b = self.h - y.clamp(GRADIENT_FROM_Y, GRADIENT_TO_Y) as f32;
        let mut f = b * BELOW_SURFACE_SCALE;
        if (ROUGH_MIN_B..ROUGH_MAX_B).contains(&b) {
            f += rough(self.x, y, self.z) as f32 * self.weight;
        }
        f.clamp(-DENSITY_LIMIT, DENSITY_LIMIT)
    }

    /// `final_density` plus an additive 3D density modulation hook (e.g. cliffside cave
    /// alcoves and differential-erosion overhangs). Bit-identical to [`Self::density`] when
    /// `density_mod` returns `0.0`.
    fn density_with_mod(
        &self,
        y: i32,
        rough: &mut dyn FnMut(i32, i32, i32) -> f64,
        density_mod: &mut dyn FnMut(i32, i32, i32) -> f32,
    ) -> f32 {
        let b = self.h - y.clamp(GRADIENT_FROM_Y, GRADIENT_TO_Y) as f32;
        let mut f = b * BELOW_SURFACE_SCALE;
        if (ROUGH_MIN_B..ROUGH_MAX_B).contains(&b) {
            f += rough(self.x, y, self.z) as f32 * self.weight;
        }
        let delta = density_mod(self.x, y, self.z);
        if delta != 0.0 {
            f += delta;
        }
        f.clamp(-DENSITY_LIMIT, DENSITY_LIMIT)
    }
}

#[inline]
fn lerp(delta: f32, start: f32, end: f32) -> f32 {
    start + delta * (end - start)
}

/// Top y of the cell grid at or above the highest block that can be solid.
#[inline]
fn scan_top(h_max: f32) -> i32 {
    let limit = h_max as i32 + ABOVE_SURFACE_MARGIN;
    (limit.div_euclid(CELL_Y) + 1) * CELL_Y
}

/// Top solid block y of block column (`x`, `z`), or `None` if nothing in it is solid.
///
/// `column(x, z)` is the field at an integer block position (only multiples of 4 are asked
/// for); `rough(x, y, z)` is the `keenis:roughness` noise there.
#[inline]
pub fn surface_y(
    x: i32,
    z: i32,
    mut column: impl FnMut(i32, i32) -> FieldColumn,
    mut rough: impl FnMut(i32, i32, i32) -> f64,
) -> Option<i32> {
    let (x0, z0) = (
        x.div_euclid(CELL_XZ) * CELL_XZ,
        z.div_euclid(CELL_XZ) * CELL_XZ,
    );
    let (x1, z1) = (x0 + CELL_XZ, z0 + CELL_XZ);
    // Order matches the corner names below: (x0,z0) (x1,z0) (x0,z1) (x1,z1).
    let corners = [(x0, z0), (x1, z0), (x0, z1), (x1, z1)]
        .map(|(cx, cz)| Corner::new(cx, cz, column(cx, cz)));
    let delta_x = (x - x0) as f32 * (1.0 / CELL_XZ as f32);
    let delta_z = (z - z0) as f32 * (1.0 / CELL_XZ as f32);
    let h_max = corners.iter().map(|c| c.h).fold(f32::MIN, f32::max);

    let mut upper_y = scan_top(h_max);
    let mut upper = corners.map(|c| c.density(upper_y, &mut rough));
    while upper_y > MIN_Y {
        let lower_y = upper_y - CELL_Y;
        let lower = corners.map(|c| c.density(lower_y, &mut rough));
        let [v000, v100, v001, v101] = lower;
        let [v010, v110, v011, v111] = upper;
        let v00 = lerp(delta_z, v000, v001);
        let v01 = lerp(delta_z, v010, v011);
        let v10 = lerp(delta_z, v100, v101);
        let v11 = lerp(delta_z, v110, v111);
        let v_0 = lerp(delta_x, v00, v10);
        let v_1 = lerp(delta_x, v01, v11);
        if v_0 > 0.0 || v_1 > 0.0 {
            let step = (v_1 - v_0) * (1.0 / CELL_Y as f32);
            let mut value = v_0;
            let mut top = None;
            for t in 0..CELL_Y {
                if value > 0.0 {
                    top = Some(lower_y + t);
                }
                value += step;
            }
            if top.is_some() {
                return top;
            }
        }
        upper_y = lower_y;
        upper = lower;
    }
    None
}

/// [`surface_y`] for all 16 block columns of the 4 x 4 cell whose corner is (`x0`, `z0`)
/// (both multiples of [`CELL_XZ`]): `result[dz][dx]` is the top solid block of column
/// (`x0 + dx`, `z0 + dz`), bit for bit what `surface_y` returns for it. The four corner
/// columns and each corner density level are evaluated once for the cell instead of once per
/// column; the levels are walked from the top, and stop when every column has found its surface.
#[inline]
pub fn surface_cell(
    x0: i32,
    z0: i32,
    mut column: impl FnMut(i32, i32) -> FieldColumn,
    mut rough: impl FnMut(i32, i32, i32) -> f64,
) -> [[Option<i32>; CELL_XZ as usize]; CELL_XZ as usize] {
    debug_assert!(x0.rem_euclid(CELL_XZ) == 0 && z0.rem_euclid(CELL_XZ) == 0);
    const N: usize = CELL_XZ as usize;
    let (x1, z1) = (x0 + CELL_XZ, z0 + CELL_XZ);
    let corners = [(x0, z0), (x1, z0), (x0, z1), (x1, z1)]
        .map(|(cx, cz)| Corner::new(cx, cz, column(cx, cz)));
    let h_max = corners.iter().map(|c| c.h).fold(f32::MIN, f32::max);
    let mut out = [[None; N]; N];
    let mut open = N * N;
    let mut upper_y = scan_top(h_max);
    let mut upper = corners.map(|c| c.density(upper_y, &mut rough));
    while upper_y > MIN_Y && open > 0 {
        let lower_y = upper_y - CELL_Y;
        let lower = corners.map(|c| c.density(lower_y, &mut rough));
        if lower.iter().all(|&v| v <= 0.0) && upper.iter().all(|&v| v <= 0.0) {
            upper_y = lower_y;
            upper = lower;
            continue;
        }
        let [v000, v100, v001, v101] = lower;
        let [v010, v110, v011, v111] = upper;
        for dz in 0..N {
            // Same f32 expressions as `surface_y`, in the same order.
            let delta_z = dz as f32 * (1.0 / CELL_XZ as f32);
            let v00 = lerp(delta_z, v000, v001);
            let v01 = lerp(delta_z, v010, v011);
            let v10 = lerp(delta_z, v100, v101);
            let v11 = lerp(delta_z, v110, v111);
            for dx in 0..N {
                if out[dz][dx].is_some() {
                    continue;
                }
                let delta_x = dx as f32 * (1.0 / CELL_XZ as f32);
                let v_0 = lerp(delta_x, v00, v10);
                let v_1 = lerp(delta_x, v01, v11);
                if v_0 > 0.0 || v_1 > 0.0 {
                    let step = (v_1 - v_0) * (1.0 / CELL_Y as f32);
                    let mut value = v_0;
                    let mut top = None;
                    for t in 0..CELL_Y {
                        if value > 0.0 {
                            top = Some(lower_y + t);
                        }
                        value += step;
                    }
                    if top.is_some() {
                        out[dz][dx] = top;
                        open -= 1;
                    }
                }
            }
        }
        upper_y = lower_y;
        upper = lower;
    }
    out
}

/// Like [`surface_y`] for a cell wider than [`FINE_MAX_WIDTH`]: the density at the column
/// itself (no x/z interpolation; its own `H`, `mountain` and `coast`), interpolated along y
/// between corner levels 8 blocks apart. Cheaper by the four corner columns.
#[inline]
pub fn surface_y_coarse(
    x: i32,
    z: i32,
    mut column: impl FnMut(i32, i32) -> FieldColumn,
    mut rough: impl FnMut(i32, i32, i32) -> f64,
) -> Option<i32> {
    let corner = Corner::new(x, z, column(x, z));
    let mut upper_y = scan_top(corner.h);
    let mut upper = corner.density(upper_y, &mut rough);
    while upper_y > MIN_Y {
        let lower_y = upper_y - CELL_Y;
        let lower = corner.density(lower_y, &mut rough);
        if lower > 0.0 || upper > 0.0 {
            let step = (upper - lower) * (1.0 / CELL_Y as f32);
            let mut value = lower;
            let mut top = None;
            for t in 0..CELL_Y {
                if value > 0.0 {
                    top = Some(lower_y + t);
                }
                value += step;
            }
            if top.is_some() {
                return top;
            }
        }
        upper_y = lower_y;
        upper = lower;
    }
    None
}

/// The model for an LOD cell `width` blocks wide: [`surface_y`] up to [`FINE_MAX_WIDTH`],
/// [`surface_y_coarse`] above.
#[inline]
pub fn surface_y_for_width(
    x: i32,
    z: i32,
    width: i32,
    column: impl FnMut(i32, i32) -> FieldColumn,
    rough: impl FnMut(i32, i32, i32) -> f64,
) -> Option<i32> {
    if width <= FINE_MAX_WIDTH {
        surface_y(x, z, column, rough)
    } else {
        surface_y_coarse(x, z, column, rough)
    }
}

/// [`surface_y`] evaluated with CNN-eroded quart heights from [`crate::erosion_cnn::KeenisErosion`].
#[inline]
pub fn surface_y_eroded(
    x: i32,
    z: i32,
    erosion: &crate::erosion_cnn::KeenisErosion,
    rough: impl FnMut(i32, i32, i32) -> f64,
) -> Option<i32> {
    surface_y(x, z, |cx, cz| erosion.field_column(cx, cz), rough)
}

/// [`surface_cell`] evaluated with CNN-eroded quart heights from [`crate::erosion_cnn::KeenisErosion`].
///
/// Every 4x4 cell corner `(cx, cz)` is quart-aligned (`CELL_XZ = 4`) and hits the
/// `4x4`-chunk macro-tile cache in [`crate::erosion_cnn::KeenisErosion`] with zero chunk-boundary
/// seams and exact `0.0` residual on water/rivers/lakes/beaches.
#[inline]
pub fn surface_cell_eroded(
    x0: i32,
    z0: i32,
    erosion: &crate::erosion_cnn::KeenisErosion,
    rough: impl FnMut(i32, i32, i32) -> f64,
) -> [[Option<i32>; CELL_XZ as usize]; CELL_XZ as usize] {
    surface_cell(x0, z0, |cx, cz| erosion.field_column(cx, cz), rough)
}

/// [`surface_y_coarse`] evaluated with CNN-eroded heights from [`crate::erosion_cnn::KeenisErosion`].
#[inline]
pub fn surface_y_coarse_eroded(
    x: i32,
    z: i32,
    erosion: &crate::erosion_cnn::KeenisErosion,
    rough: impl FnMut(i32, i32, i32) -> f64,
) -> Option<i32> {
    surface_y_coarse(x, z, |cx, cz| erosion.field_column(cx, cz), rough)
}

/// [`surface_y_for_width`] evaluated with CNN-eroded heights from
/// [`crate::erosion_cnn::KeenisErosion`].
#[inline]
pub fn surface_y_for_width_eroded(
    x: i32,
    z: i32,
    width: i32,
    erosion: &crate::erosion_cnn::KeenisErosion,
    rough: impl FnMut(i32, i32, i32) -> f64,
) -> Option<i32> {
    surface_y_for_width(x, z, width, |cx, cz| erosion.field_column(cx, cz), rough)
}

/// True final post-hydro, post-CNN surface height at integer block `(x, z)`.
///
/// Combines [`crate::hydro::KeenisHydro`] river/lake/gully carving with the
/// [`crate::erosion_cnn::KeenisErosion`] CNN residual `delta_h_at(x, z)`. Outside hydro
/// corridors this equals `erosion.eroded_height_at(x, z)`.
#[inline]
#[must_use]
pub fn final_height_at(erosion: &crate::erosion_cnn::KeenisErosion, x: i32, z: i32) -> f32 {
    erosion.final_height_at_cached(x, z)
}

/// [`FieldColumn`] `(height, mountain, coast)` with the true final post-hydro, post-CNN height
/// at integer block `(x, z)`.
#[inline]
#[must_use]
pub fn final_field_column(
    erosion: &crate::erosion_cnn::KeenisErosion,
    x: i32,
    z: i32,
) -> FieldColumn {
    erosion.final_field_column_cached(x, z)
}

/// [`surface_y`] evaluated with true final post-hydro, post-CNN heights from
/// [`crate::erosion_cnn::KeenisErosion`].
#[inline]
pub fn surface_y_final(
    x: i32,
    z: i32,
    erosion: &crate::erosion_cnn::KeenisErosion,
    rough: impl FnMut(i32, i32, i32) -> f64,
) -> Option<i32> {
    surface_y(x, z, |cx, cz| final_field_column(erosion, cx, cz), rough)
}

/// [`surface_cell`] evaluated with true final post-hydro, post-CNN heights from
/// [`crate::erosion_cnn::KeenisErosion`].
#[inline]
pub fn surface_cell_final(
    x0: i32,
    z0: i32,
    erosion: &crate::erosion_cnn::KeenisErosion,
    rough: impl FnMut(i32, i32, i32) -> f64,
) -> [[Option<i32>; CELL_XZ as usize]; CELL_XZ as usize] {
    surface_cell(x0, z0, |cx, cz| final_field_column(erosion, cx, cz), rough)
}

/// [`surface_y_coarse`] evaluated with true final post-hydro, post-CNN heights from
/// [`crate::erosion_cnn::KeenisErosion`].
#[inline]
pub fn surface_y_coarse_final(
    x: i32,
    z: i32,
    erosion: &crate::erosion_cnn::KeenisErosion,
    rough: impl FnMut(i32, i32, i32) -> f64,
) -> Option<i32> {
    surface_y_coarse(x, z, |cx, cz| final_field_column(erosion, cx, cz), rough)
}

/// [`surface_y_for_width`] evaluated with true final post-hydro, post-CNN heights from
/// [`crate::erosion_cnn::KeenisErosion`].
#[inline]
pub fn surface_y_for_width_final(
    x: i32,
    z: i32,
    width: i32,
    erosion: &crate::erosion_cnn::KeenisErosion,
    rough: impl FnMut(i32, i32, i32) -> f64,
) -> Option<i32> {
    surface_y_for_width(
        x,
        z,
        width,
        |cx, cz| final_field_column(erosion, cx, cz),
        rough,
    )
}

/// Spec F2: Uniform Cubic B-spline basis weights for `4b -> 1b` macro-height upsampling
/// (eliminates 4m bilinear knot creases where `|d2(4k)| / mean |d2|` was `4.0x`).
const MACRO_BSPLINE_W: [[f32; 4]; 4] = [
    [1.0 / 6.0, 4.0 / 6.0, 1.0 / 6.0, 0.0],
    [27.0 / 384.0, 235.0 / 384.0, 121.0 / 384.0, 1.0 / 384.0],
    [1.0 / 48.0, 23.0 / 48.0, 23.0 / 48.0, 1.0 / 48.0],
    [1.0 / 384.0, 121.0 / 384.0, 235.0 / 384.0, 27.0 / 384.0],
];

/// Spec F2: Separable `C^2` Uniform Cubic B-spline upsampling of a `7×7` 4m macro-height grid
/// (`qx0 - 1 ..= qx0 + 5`, `qz0 - 1 ..= qz0 + 5`, row-major `[7 * 7]`) to an aligned `16×16`
/// 1m chunk (`out[dz * 16 + dx]`). Preserves the `1/16` field sampling speedup while eliminating
/// 4m bilinear knot creases (`|d2(4k)| / mean |d2| ≈ 1.00x`).
#[must_use]
pub fn upsample_macro_bspline_chunk16x16(grid_7x7: &[f32; 49]) -> [f32; 256] {
    let mut h_strip = [0.0f32; 7 * 16];
    for r in 0..7usize {
        let base = r * 7;
        let dst = r * 16;
        for qx in 0..4usize {
            let c0 = grid_7x7[base + qx];
            let c1 = grid_7x7[base + qx + 1];
            let c2 = grid_7x7[base + qx + 2];
            let c3 = grid_7x7[base + qx + 3];
            for fx in 0..4usize {
                let wx = MACRO_BSPLINE_W[fx];
                h_strip[dst + qx * 4 + fx] =
                    wx[0] * c0 + wx[1] * c1 + wx[2] * c2 + wx[3] * c3;
            }
        }
    }
    let mut out = [0.0f32; 256];
    for qz in 0..4usize {
        for fz in 0..4usize {
            let wz = MACRO_BSPLINE_W[fz];
            let r0 = qz * 16;
            let r1 = (qz + 1) * 16;
            let r2 = (qz + 2) * 16;
            let r3 = (qz + 3) * 16;
            let dst = (qz * 4 + fz) * 16;
            for dx in 0..16usize {
                out[dst + dx] = wz[0] * h_strip[r0 + dx]
                    + wz[1] * h_strip[r1 + dx]
                    + wz[2] * h_strip[r2 + dx]
                    + wz[3] * h_strip[r3 + dx];
            }
        }
    }
    out
}

/// Spec F2: Evaluate a `16×16` chunk of `C^2` B-spline upsampled macro heights (`H_macro` sampled
/// on the `7×7` 4m grid) plus true 1m `v_cnn + dh_micro` (`erosion.delta_h_at(x, z)`), avoiding
/// 4m bilinear knot creases and 4m Nyquist aliasing of walking-scale micro-relief.
#[must_use]
pub fn chunk_heights_bspline_final(
    cx: i32,
    cz: i32,
    erosion: &crate::erosion_cnn::KeenisErosion,
) -> [f32; 256] {
    let hydro = erosion.hydro();
    let qx0 = cx * 4;
    let qz0 = cz * 4;
    let mut grid = [0.0f32; 49];
    for r in 0..7usize {
        let wz = f64::from((qz0 + r as i32 - 1) * CELL_XZ);
        for c in 0..7usize {
            let wx = f64::from((qx0 + c as i32 - 1) * CELL_XZ);
            grid[r * 7 + c] = hydro.sample_column(wx, wz).base.height;
        }
    }
    let mut out = upsample_macro_bspline_chunk16x16(&grid);
    let x0 = cx * 16;
    let z0 = cz * 16;
    for dz in 0..16usize {
        for dx in 0..16usize {
            let x = x0 + dx as i32;
            let z = z0 + dz as i32;
            out[dz * 16 + dx] += erosion.delta_h_at(x, z);
        }
    }
    out
}

/// An air cavity (overhang or cave alcove) in a single block column, bounded below by solid
/// block `floor_y` (or `None` if open to `y_min`) and above by solid roof block `ceiling_y`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CavitySpan {
    /// Highest solid block immediately below the air cavity (`None` if air reaches `y_min`).
    pub floor_y: Option<i32>,
    /// Lowest solid roof block immediately above the air cavity.
    pub ceiling_y: i32,
    /// Number of contiguous air blocks in this cavity (`>= 1`).
    pub air_height: i32,
}

/// [`surface_y`] with an additive 3D density modulation hook `density_mod(cx, cy, cz) -> f32`
/// evaluated at `4x8x4` cell corners.
///
/// Bit-identical to [`surface_y`] whenever `density_mod` returns `0.0`.
#[inline]
pub fn surface_y_with_mod(
    x: i32,
    z: i32,
    mut column: impl FnMut(i32, i32) -> FieldColumn,
    mut rough: impl FnMut(i32, i32, i32) -> f64,
    mut density_mod: impl FnMut(i32, i32, i32) -> f32,
) -> Option<i32> {
    let (x0, z0) = (
        x.div_euclid(CELL_XZ) * CELL_XZ,
        z.div_euclid(CELL_XZ) * CELL_XZ,
    );
    let (x1, z1) = (x0 + CELL_XZ, z0 + CELL_XZ);
    let corners = [(x0, z0), (x1, z0), (x0, z1), (x1, z1)]
        .map(|(cx, cz)| Corner::new(cx, cz, column(cx, cz)));
    let delta_x = (x - x0) as f32 * (1.0 / CELL_XZ as f32);
    let delta_z = (z - z0) as f32 * (1.0 / CELL_XZ as f32);
    let h_max = corners.iter().map(|c| c.h).fold(f32::MIN, f32::max);

    let level = |y: i32,
                 rough: &mut dyn FnMut(i32, i32, i32) -> f64,
                 dmod: &mut dyn FnMut(i32, i32, i32) -> f32| {
        corners.map(|c| c.density_with_mod(y, rough, dmod))
    };
    let mut upper_y = scan_top(h_max);
    let mut upper = level(upper_y, &mut rough, &mut density_mod);
    while upper_y > MIN_Y {
        let lower_y = upper_y - CELL_Y;
        let lower = level(lower_y, &mut rough, &mut density_mod);
        let [v000, v100, v001, v101] = lower;
        let [v010, v110, v011, v111] = upper;
        let v00 = lerp(delta_z, v000, v001);
        let v01 = lerp(delta_z, v010, v011);
        let v10 = lerp(delta_z, v100, v101);
        let v11 = lerp(delta_z, v110, v111);
        let v_0 = lerp(delta_x, v00, v10);
        let v_1 = lerp(delta_x, v01, v11);
        if v_0 > 0.0 || v_1 > 0.0 {
            let step = (v_1 - v_0) * (1.0 / CELL_Y as f32);
            let mut value = v_0;
            let mut top = None;
            for t in 0..CELL_Y {
                if value > 0.0 {
                    top = Some(lower_y + t);
                }
                value += step;
            }
            if top.is_some() {
                return top;
            }
        }
        upper_y = lower_y;
        upper = lower;
    }
    None
}

/// [`surface_cell`] with an additive 3D density modulation hook `density_mod(cx, cy, cz) -> f32`
/// evaluated at `4x8x4` cell corners. Bit-identical to [`surface_y_with_mod`] per column.
#[inline]
pub fn surface_cell_with_mod(
    x0: i32,
    z0: i32,
    mut column: impl FnMut(i32, i32) -> FieldColumn,
    mut rough: impl FnMut(i32, i32, i32) -> f64,
    mut density_mod: impl FnMut(i32, i32, i32) -> f32,
) -> [[Option<i32>; CELL_XZ as usize]; CELL_XZ as usize] {
    debug_assert!(x0.rem_euclid(CELL_XZ) == 0 && z0.rem_euclid(CELL_XZ) == 0);
    const N: usize = CELL_XZ as usize;
    let (x1, z1) = (x0 + CELL_XZ, z0 + CELL_XZ);
    let corners = [(x0, z0), (x1, z0), (x0, z1), (x1, z1)]
        .map(|(cx, cz)| Corner::new(cx, cz, column(cx, cz)));
    let h_max = corners.iter().map(|c| c.h).fold(f32::MIN, f32::max);
    let level = |y: i32,
                 rough: &mut dyn FnMut(i32, i32, i32) -> f64,
                 dmod: &mut dyn FnMut(i32, i32, i32) -> f32| {
        corners.map(|c| c.density_with_mod(y, rough, dmod))
    };
    let mut out = [[None; N]; N];
    let mut open = N * N;
    let mut upper_y = scan_top(h_max);
    let mut upper = level(upper_y, &mut rough, &mut density_mod);
    while upper_y > MIN_Y && open > 0 {
        let lower_y = upper_y - CELL_Y;
        let lower = level(lower_y, &mut rough, &mut density_mod);
        let [v000, v100, v001, v101] = lower;
        let [v010, v110, v011, v111] = upper;
        for dz in 0..N {
            let delta_z = dz as f32 * (1.0 / CELL_XZ as f32);
            let v00 = lerp(delta_z, v000, v001);
            let v01 = lerp(delta_z, v010, v011);
            let v10 = lerp(delta_z, v100, v101);
            let v11 = lerp(delta_z, v110, v111);
            for dx in 0..N {
                if out[dz][dx].is_some() {
                    continue;
                }
                let delta_x = dx as f32 * (1.0 / CELL_XZ as f32);
                let v_0 = lerp(delta_x, v00, v10);
                let v_1 = lerp(delta_x, v01, v11);
                if v_0 > 0.0 || v_1 > 0.0 {
                    let step = (v_1 - v_0) * (1.0 / CELL_Y as f32);
                    let mut value = v_0;
                    let mut top = None;
                    for t in 0..CELL_Y {
                        if value > 0.0 {
                            top = Some(lower_y + t);
                        }
                        value += step;
                    }
                    if top.is_some() {
                        out[dz][dx] = top;
                        open -= 1;
                    }
                }
            }
        }
        upper_y = lower_y;
        upper = lower;
    }
    out
}

/// Evaluate exact `4x8x4` trilinearly interpolated density for every integer `y` in
/// `y_min..=y_max` of block column `(x, z)`, using the exact arithmetic order of [`surface_y`].
#[must_use]
pub fn column_density_slice(
    x: i32,
    z: i32,
    y_min: i32,
    y_max: i32,
    mut column: impl FnMut(i32, i32) -> FieldColumn,
    mut rough: impl FnMut(i32, i32, i32) -> f64,
    mut density_mod: impl FnMut(i32, i32, i32) -> f32,
) -> Vec<f32> {
    if y_max < y_min {
        return Vec::new();
    }
    let len = (y_max - y_min + 1) as usize;
    let mut out = vec![0.0f32; len];

    let (x0, z0) = (
        x.div_euclid(CELL_XZ) * CELL_XZ,
        z.div_euclid(CELL_XZ) * CELL_XZ,
    );
    let (x1, z1) = (x0 + CELL_XZ, z0 + CELL_XZ);
    let corners = [(x0, z0), (x1, z0), (x0, z1), (x1, z1)]
        .map(|(cx, cz)| Corner::new(cx, cz, column(cx, cz)));
    let delta_x = (x - x0) as f32 * (1.0 / CELL_XZ as f32);
    let delta_z = (z - z0) as f32 * (1.0 / CELL_XZ as f32);

    let level = |y: i32,
                 rough: &mut dyn FnMut(i32, i32, i32) -> f64,
                 dmod: &mut dyn FnMut(i32, i32, i32) -> f32| {
        corners.map(|c| c.density_with_mod(y, rough, dmod))
    };

    let cell_lo = y_min.div_euclid(CELL_Y) * CELL_Y;
    let cell_hi = y_max.div_euclid(CELL_Y) * CELL_Y + CELL_Y;

    let mut lower_y = cell_lo;
    let mut lower = level(lower_y, &mut rough, &mut density_mod);
    while lower_y < cell_hi {
        let upper_y = lower_y + CELL_Y;
        let upper = level(upper_y, &mut rough, &mut density_mod);
        let [v000, v100, v001, v101] = lower;
        let [v010, v110, v011, v111] = upper;
        let v00 = lerp(delta_z, v000, v001);
        let v01 = lerp(delta_z, v010, v011);
        let v10 = lerp(delta_z, v100, v101);
        let v11 = lerp(delta_z, v110, v111);
        let v_0 = lerp(delta_x, v00, v10);
        let v_1 = lerp(delta_x, v01, v11);
        let step = (v_1 - v_0) * (1.0 / CELL_Y as f32);
        let mut value = v_0;
        for t in 0..CELL_Y {
            let y = lower_y + t;
            if y >= y_min && y <= y_max {
                out[(y - y_min) as usize] = value;
            }
            value += step;
        }
        lower_y = upper_y;
        lower = upper;
    }
    out
}

/// Detect the top solid block and all sub-roof 3D air cavities (overhangs and cliffside cave
/// alcoves) in column `(x, z)` over `y_min..=y_max`.
#[must_use]
pub fn column_cavities(
    x: i32,
    z: i32,
    y_min: i32,
    y_max: i32,
    column: impl FnMut(i32, i32) -> FieldColumn,
    rough: impl FnMut(i32, i32, i32) -> f64,
    density_mod: impl FnMut(i32, i32, i32) -> f32,
) -> (Option<i32>, Vec<CavitySpan>) {
    let slice = column_density_slice(x, z, y_min, y_max, column, rough, density_mod);
    let mut top_solid = None;
    for (idx, &d) in slice.iter().enumerate().rev() {
        if d > 0.0 {
            top_solid = Some(y_min + idx as i32);
            break;
        }
    }
    let Some(top_y) = top_solid else {
        return (None, Vec::new());
    };

    let mut cavities = Vec::new();
    let mut y = top_y;
    while y >= y_min {
        let d = slice[(y - y_min) as usize];
        if d <= 0.0 {
            // Air directly below a solid ceiling at `y + 1`.
            let ceiling_y = y + 1;
            let mut air_height = 0;
            while y >= y_min && slice[(y - y_min) as usize] <= 0.0 {
                air_height += 1;
                y -= 1;
            }
            let floor_y = if y >= y_min { Some(y) } else { None };
            cavities.push(CavitySpan {
                floor_y,
                ceiling_y,
                air_height,
            });
        } else {
            y -= 1;
        }
    }
    (Some(top_y), cavities)
}

#[cfg(test)]
mod tests {
    use super::*;

    const NO_ROUGH: fn(i32, i32, i32) -> f64 = |_, _, _| 0.0;

    #[test]
    fn flat_field_without_roughness_tops_out_at_ceil_h_minus_one() {
        for (h, top) in [
            (70.5, 70),
            (70.01, 70),
            (-10.25, -11),
            (63.99, 63),
            (64.5, 64),
        ] {
            let flat = move |_, _| (h, 0.0, 0.0);
            assert_eq!(surface_y(5, -9, flat, NO_ROUGH), Some(top), "fine H {h}");
            assert_eq!(
                surface_y_coarse(5, -9, flat, NO_ROUGH),
                Some(top),
                "coarse H {h}"
            );
        }
    }

    #[test]
    fn corner_columns_mix_bilinearly() {
        // Heights 64 at x = 0 and 81 at x = 4: x = 2 gives 72.5 (top block 72), x = 3 gives 76.75.
        let slope = |x: i32, _| (if x <= 0 { 64.0 } else { 81.0 }, 0.0, 0.0);
        assert_eq!(surface_y(2, 1, slope, NO_ROUGH), Some(72));
        assert_eq!(surface_y(3, 1, slope, NO_ROUGH), Some(76));
        assert_eq!(surface_y(0, 1, slope, NO_ROUGH), Some(63));
        // Cells are aligned to multiples of 4, also for negative coordinates.
        let slope = |x: i32, _| (if x <= -4 { 64.0 } else { 81.0 }, 0.0, 0.0);
        assert_eq!(surface_y(-2, 0, slope, NO_ROUGH), Some(72));
    }

    #[test]
    fn height_is_clamped_like_the_pack() {
        assert_eq!(
            surface_y(0, 0, |_, _| (-500.0, 0.0, 0.0), NO_ROUGH),
            Some(-57)
        );
        assert_eq!(
            surface_y(0, 0, |_, _| (5000.0, 0.0, 0.0), NO_ROUGH),
            Some(1959)
        );
    }

    #[test]
    fn roughness_moves_the_surface_by_its_weight() {
        // R = +1 everywhere at weight 0.08 lifts the zero crossing by 0.08 * 48 = 3.84 blocks.
        let up = surface_y(1, 1, |_, _| (70.0, 0.0, 0.0), |_, _, _| 1.0);
        assert_eq!(up, Some(73));
        let down = surface_y(1, 1, |_, _| (70.0, 0.0, 0.0), |_, _, _| -1.0);
        assert_eq!(down, Some(66));
        // Mountains weigh 0.2 (9.6 blocks); coasts cut it to 15%: 0.08 * 0.15 * 48 = 0.576.
        let coast = surface_y(1, 1, |_, _| (70.0, 0.0, 1.0), |_, _, _| 1.0);
        assert_eq!(coast, Some(70));
        let peak = surface_y(1, 1, |_, _| (70.0, 1.0, 0.0), |_, _, _| 1.0);
        assert_eq!(peak, Some(79));
    }

    #[test]
    fn coarse_agrees_with_fine_on_a_flat_field() {
        let field = |_, _| (123.4, 0.5, 0.0);
        let r = |x: i32, y: i32, z: i32| ((x + y * 3 + z) as f64 * 0.1).sin();
        assert!(surface_y(8, 12, field, r).is_some());
        assert_eq!(
            surface_y(8, 12, field, r),
            surface_y_coarse(8, 12, field, r)
        );
    }

    #[test]
    fn width_picks_the_function() {
        let field = |_, _| (70.5, 0.0, 0.0);
        assert_eq!(surface_y_for_width(0, 0, 1, field, NO_ROUGH), Some(70));
        assert_eq!(surface_y_for_width(0, 0, 16, field, NO_ROUGH), Some(70));
    }

    /// Per-column `surface_y` against `surface_cell`, bit for bit, on pseudo-random cells.
    pub(crate) fn cell_equals_columns(
        mut field: impl FnMut(i32, i32) -> FieldColumn,
        mut rough: impl FnMut(i32, i32, i32) -> f64,
        cells: &[(i32, i32)],
    ) {
        for &(x0, z0) in cells {
            let batch = surface_cell(x0, z0, &mut field, &mut rough);
            for dz in 0..4 {
                for dx in 0..4 {
                    let single = surface_y(x0 + dx, z0 + dz, &mut field, &mut rough);
                    assert_eq!(
                        batch[dz as usize][dx as usize], single,
                        "cell ({x0},{z0}) column +({dx},{dz})"
                    );
                }
            }
        }
    }

    #[test]
    fn a_cell_is_its_sixteen_columns() {
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for seed in 0..40_u64 {
            let (a, b, c, d) = (
                seed as f64 * 0.37 + 1.0,
                seed as f64 * 1.9 + 3.0,
                seed as f64 * 0.11,
                seed as f64 + 5.0,
            );
            // A varied field (heights from the sea floor to the clamp, mountain and coast weights)
            // and a rough noise that depends on all three coordinates.
            let field = move |x: i32, z: i32| {
                let (x, z) = (f64::from(x), f64::from(z));
                let h = 60.0
                    + 900.0
                        * ((x * 0.013 * a).sin() * (z * 0.007 * b).cos())
                        * if seed % 5 == 0 { 2.5 } else { 0.4 };
                (
                    h,
                    ((x * 0.002 + c).sin() * 0.5 + 0.5),
                    ((z * 0.003 + c).cos() * 0.5 + 0.5),
                )
            };
            let rough = move |x: i32, y: i32, z: i32| {
                ((f64::from(x) * 0.31 + f64::from(y) * 0.17 * d).sin()
                    + (f64::from(z) * 0.23 + f64::from(y) * 0.05).cos())
                    * 0.45
            };
            let cells: Vec<(i32, i32)> = (0..60)
                .map(|_| {
                    let x = (next() % 200_000) as i32 - 100_000;
                    let z = (next() % 200_000) as i32 - 100_000;
                    (x.div_euclid(4) * 4, z.div_euclid(4) * 4)
                })
                .collect();
            cell_equals_columns(field, rough, &cells);
        }
    }

    #[test]
    fn a_cell_with_nothing_solid_or_a_flat_field_matches_too() {
        cell_equals_columns(|_, _| (-500.0, 0.0, 0.0), NO_ROUGH, &[(0, 0), (-4, 8)]);
        cell_equals_columns(
            |_, _| (5000.0, 1.0, 0.0),
            |_, y, _| (y as f64 * 0.7).sin(),
            &[(0, 0), (4, -12)],
        );
        cell_equals_columns(
            |x, _| (if x <= 0 { 64.0 } else { 81.0 }, 0.0, 0.0),
            NO_ROUGH,
            &[(0, 0), (-4, 0)],
        );
    }

    #[test]
    fn surface_y_with_mod_zero_is_bit_identical_to_surface_y() {
        let zero_mod = |_, _, _| 0.0_f32;
        let fields: [fn(i32, i32) -> FieldColumn; 3] = [
            |x, z| {
                (
                    95.0 + 40.0 * (f64::from(x) * 0.03).sin() * (f64::from(z) * 0.025).cos(),
                    0.5,
                    0.1,
                )
            },
            |x, _| (if x < 0 { 62.5 } else { 148.25 }, 0.9, 0.0),
            |_, _| (-500.0, 0.0, 1.0),
        ];
        let roughs: [fn(i32, i32, i32) -> f64; 2] = [NO_ROUGH, |x, y, z| {
            ((f64::from(x) * 0.27 + f64::from(y) * 0.19).sin()
                + (f64::from(z) * 0.21 - f64::from(y) * 0.11).cos())
                * 0.45
        }];

        let cells = [(-16, -12), (-4, 0), (0, 0), (12, -8), (64, 48)];
        for field in fields {
            for rough in roughs {
                for &(x0, z0) in &cells {
                    let base_cell = surface_cell(x0, z0, field, rough);
                    let mod_cell = surface_cell_with_mod(x0, z0, field, rough, zero_mod);
                    assert_eq!(mod_cell, base_cell, "cell ({x0},{z0})");
                    for dz in 0..CELL_XZ {
                        for dx in 0..CELL_XZ {
                            let x = x0 + dx;
                            let z = z0 + dz;
                            assert_eq!(
                                surface_y_with_mod(x, z, field, rough, zero_mod),
                                surface_y(x, z, field, rough),
                                "column ({x},{z})"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn surface_cell_with_mod_equals_surface_y_with_mod() {
        let field = |x: i32, z: i32| {
            let h = 110.0 + 35.0 * (f64::from(x) * 0.04).sin() + 25.0 * (f64::from(z) * 0.03).cos();
            (h, 0.65, 0.05)
        };
        let rough = |x: i32, y: i32, z: i32| {
            ((f64::from(x) * 0.19 + f64::from(y) * 0.13 + f64::from(z) * 0.23).sin()) * 0.5
        };
        let dmod = |x: i32, y: i32, z: i32| -> f32 {
            let wave = ((x as f32 * 0.17 + z as f32 * 0.13).cos()) * ((y as f32 * 0.21).sin());
            wave * 0.35
        };

        let cells = [(-32, -16), (-4, -4), (0, 0), (8, 12), (44, -28), (-60, 24)];
        for &(x0, z0) in &cells {
            let batch = surface_cell_with_mod(x0, z0, field, rough, dmod);
            for dz in 0..CELL_XZ {
                for dx in 0..CELL_XZ {
                    let single = surface_y_with_mod(x0 + dx, z0 + dz, field, rough, dmod);
                    assert_eq!(
                        batch[dz as usize][dx as usize], single,
                        "cell ({x0},{z0}) column +({dx},{dz})"
                    );
                }
            }
        }
    }

    #[test]
    fn column_cavities_detects_overhang_and_alcove_under_solid_roof() {
        let flat = |_, _| (100.5, 0.0, 0.0);

        // Monotonic column with zero modulation has no cavities.
        let (top_plain, cav_plain) =
            column_cavities(0, 0, 60, 120, flat, NO_ROUGH, |_, _, _| 0.0);
        assert_eq!(top_plain, Some(100));
        assert!(cav_plain.is_empty());

        // Negative density pocket at corner y = 88 carves an air cavity beneath a solid roof.
        // At y = 80: +20.5/48; y = 88: +12.5/48 - 0.6 = -0.33958; y = 96: +4.5/48; y = 104: -3.5/48.
        // Solid floor ends at y = 84, air spans y = 85..=94 (height 10), solid roof begins at y = 95.
        let pocket = |_, y: i32, _| if y == 88 { -0.6_f32 } else { 0.0_f32 };
        let (top_cav, cavs) = column_cavities(0, 0, 60, 120, flat, NO_ROUGH, pocket);
        assert_eq!(top_cav, Some(100));
        assert_eq!(
            cavs,
            vec![CavitySpan {
                floor_y: Some(84),
                ceiling_y: 95,
                air_height: 10,
            }]
        );

        // If the scan window starts inside the air pocket (y_min = 88), floor_y is None.
        let (top_open, open_cavs) = column_cavities(0, 0, 88, 120, flat, NO_ROUGH, pocket);
        assert_eq!(top_open, Some(100));
        assert_eq!(
            open_cavs,
            vec![CavitySpan {
                floor_y: None,
                ceiling_y: 95,
                air_height: 7,
            }]
        );
    }

    #[test]
    fn bspline_macro_upsample_eliminates_4m_knot_creases() {
        // Quadratic surface H(x, z) = 80 + 0.01 * x^2 + 0.008 * z^2 sampled on 7x7 4m grid.
        let mut grid = [0.0f32; 49];
        for r in 0..7usize {
            let z = ((r as i32) - 1) as f32 * 4.0;
            for c in 0..7usize {
                let x = ((c as i32) - 1) as f32 * 4.0;
                grid[r * 7 + c] = 80.0 + 0.01 * x * x + 0.008 * z * z;
            }
        }
        let chunk = upsample_macro_bspline_chunk16x16(&grid);
        let mut knot_d2 = 0.0f64;
        let mut knot_cnt = 0usize;
        let mut all_d2 = 0.0f64;
        let mut all_cnt = 0usize;
        for dz in 0..16usize {
            for dx in 1..15usize {
                let d2 = (f64::from(chunk[dz * 16 + dx - 1])
                    - 2.0 * f64::from(chunk[dz * 16 + dx])
                    + f64::from(chunk[dz * 16 + dx + 1]))
                .abs();
                all_d2 += d2;
                all_cnt += 1;
                if (dx & 3) == 0 {
                    knot_d2 += d2;
                    knot_cnt += 1;
                }
            }
        }
        let ratio = (knot_d2 / knot_cnt as f64) / (all_d2 / all_cnt as f64);
        assert!(
            (0.95..=1.05).contains(&ratio),
            "4m knot curvature ratio {ratio:.4} outside [0.95, 1.05]"
        );
    }
}
