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
    fn density(&self, y: i32, rough: &mut dyn FnMut(i32, i32, i32) -> f64) -> f32 {
        let b = self.h - y.clamp(GRADIENT_FROM_Y, GRADIENT_TO_Y) as f32;
        let mut f = b * BELOW_SURFACE_SCALE;
        if (ROUGH_MIN_B..ROUGH_MAX_B).contains(&b) {
            f += rough(self.x, y, self.z) as f32 * self.weight;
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

    let level =
        |y: i32, rough: &mut dyn FnMut(i32, i32, i32) -> f64| corners.map(|c| c.density(y, rough));
    let mut upper_y = scan_top(h_max);
    let mut upper = level(upper_y, &mut rough);
    while upper_y > MIN_Y {
        let lower_y = upper_y - CELL_Y;
        let lower = level(lower_y, &mut rough);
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
    let level =
        |y: i32, rough: &mut dyn FnMut(i32, i32, i32) -> f64| corners.map(|c| c.density(y, rough));
    let mut out = [[None; N]; N];
    let mut open = N * N;
    let mut upper_y = scan_top(h_max);
    let mut upper = level(upper_y, &mut rough);
    while upper_y > MIN_Y && open > 0 {
        let lower_y = upper_y - CELL_Y;
        let lower = level(lower_y, &mut rough);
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
}
