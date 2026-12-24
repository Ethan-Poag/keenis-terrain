//! Connected-component lowland pond & lake diagnostics.
//!
//! Quantifies isolated small ponds (`<= 400 blocks²`) vs real lakes (`> 400 blocks²`)
//! on a sampled terrain grid, excluding rivers and major boundary-touching oceans.

use crate::render::SampleGrid;
use std::collections::VecDeque;
use std::f64::consts::PI;

/// Area threshold separating small scattered ponds from real lakes (in blocks²).
pub const SMALL_POND_MAX_AREA_BLOCKS2: f64 = 400.0;

/// Area threshold above which a boundary-touching `is_ocean` component with no
/// hydro lake cells is treated as open ocean rather than an inland lake.
pub const MAJOR_OCEAN_MIN_AREA_BLOCKS2: f64 = 20_000.0;

/// Per-cell classification emitted by [`analyze_ponds`] for diagnostic rendering.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum PondCellClass {
    Dry = 0,
    SmallPond = 1,
    LargeLake = 2,
    River = 3,
    MajorOcean = 4,
}

#[derive(Clone, Debug, Default)]
pub struct PondMetrics {
    /// Count of isolated non-river water bodies with area <= 400 blocks².
    pub small_pond_count: usize,
    /// Percentage (0..100) of the region area covered by small ponds.
    pub pond_area_pct: f32,
    /// Mean isoperimetric circularity `4*pi*A / P^2` across small ponds (0 if none).
    pub mean_circularity: f32,
    /// Count of real non-ocean lakes with area > 400 blocks².
    pub large_lake_count: usize,
    /// Percentage (0..100) of the region area covered by large lakes.
    pub large_lake_area_pct: f32,
    /// Total area of small ponds in blocks².
    #[allow(dead_code)]
    pub small_pond_area_blocks2: f32,
    /// Per-cell classification mask (length `n * n`) for diagnostic visualization.
    pub cell_class: Vec<PondCellClass>,
}

/// Core connected-component analyzer operating on raw boolean masks.
/// Exposed for deterministic unit testing without needing a full world `SampleGrid`.
pub fn analyze_ponds_from_masks(
    n: usize,
    step: i32,
    is_river: &[bool],
    is_lake: &[bool],
    is_ocean: &[bool],
) -> PondMetrics {
    let total = n * n;
    debug_assert_eq!(is_river.len(), total);
    debug_assert_eq!(is_lake.len(), total);
    debug_assert_eq!(is_ocean.len(), total);

    let step_f = step.max(1) as f64;
    let cell_area = step_f * step_f;
    let total_area = (total as f64) * cell_area;

    let mut cell_class = vec![PondCellClass::Dry; total];
    for i in 0..total {
        if is_river[i] {
            cell_class[i] = PondCellClass::River;
        }
    }

    let mut visited = vec![false; total];
    let mut queue = VecDeque::new();
    let mut comp_indices = Vec::new();

    let mut small_pond_count = 0usize;
    let mut large_lake_count = 0usize;
    let mut small_pond_area_sum = 0.0f64;
    let mut large_lake_area_sum = 0.0f64;
    let mut circ_sum = 0.0f64;

    for iz in 0..n {
        for ix in 0..n {
            let start = iz * n + ix;
            let is_non_river_water = (is_lake[start] || is_ocean[start]) && !is_river[start];
            if !is_non_river_water || visited[start] {
                continue;
            }

            visited[start] = true;
            queue.clear();
            comp_indices.clear();
            queue.push_back((ix, iz));

            let mut touches_border = false;
            let mut border_cells = 0usize;
            let mut has_lake = false;
            let mut touches_river = false;
            let mut exposed_edges = 0usize;

            while let Some((cx, cz)) = queue.pop_front() {
                let ci = cz * n + cx;
                comp_indices.push(ci);
                if cx == 0 || cz == 0 || cx + 1 == n || cz + 1 == n {
                    touches_border = true;
                    border_cells += 1;
                }
                if is_lake[ci] {
                    has_lake = true;
                }

                for (dx, dz) in [(1isize, 0isize), (-1, 0), (0, 1), (0, -1)] {
                    let nx = cx as isize + dx;
                    let nz = cz as isize + dz;
                    if nx < 0 || nz < 0 || nx >= n as isize || nz >= n as isize {
                        exposed_edges += 1;
                        continue;
                    }
                    let ni = nz as usize * n + nx as usize;
                    if is_river[ni] {
                        touches_river = true;
                        exposed_edges += 1;
                    } else if is_lake[ni] || is_ocean[ni] {
                        if !visited[ni] {
                            visited[ni] = true;
                            queue.push_back((nx as usize, nz as usize));
                        }
                    } else {
                        exposed_edges += 1;
                    }
                }
            }

            let area = comp_indices.len() as f64 * cell_area;
            let is_major_ocean = !has_lake
                && touches_border
                && (area > MAJOR_OCEAN_MIN_AREA_BLOCKS2 || border_cells >= 24);

            if is_major_ocean {
                for &ci in &comp_indices {
                    cell_class[ci] = PondCellClass::MajorOcean;
                }
                continue;
            }

            // Tiny sea-level ocean slivers directly touching a river mouth are estuarine
            // channel fringe, not isolated lowland ponds.
            if !has_lake && touches_river && area <= SMALL_POND_MAX_AREA_BLOCKS2 {
                for &ci in &comp_indices {
                    cell_class[ci] = PondCellClass::MajorOcean;
                }
                continue;
            }

            if area <= SMALL_POND_MAX_AREA_BLOCKS2 {
                small_pond_count += 1;
                small_pond_area_sum += area;
                let perim = (exposed_edges as f64) * step_f;
                let circ = if perim > 0.0 {
                    (4.0 * PI * area / (perim * perim)).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                circ_sum += circ;
                for &ci in &comp_indices {
                    cell_class[ci] = PondCellClass::SmallPond;
                }
            } else {
                large_lake_count += 1;
                large_lake_area_sum += area;
                for &ci in &comp_indices {
                    cell_class[ci] = PondCellClass::LargeLake;
                }
            }
        }
    }

    let pond_area_pct = if total_area > 0.0 {
        (small_pond_area_sum / total_area * 100.0) as f32
    } else {
        0.0
    };
    let large_lake_area_pct = if total_area > 0.0 {
        (large_lake_area_sum / total_area * 100.0) as f32
    } else {
        0.0
    };
    let mean_circularity = if small_pond_count > 0 {
        (circ_sum / small_pond_count as f64) as f32
    } else {
        0.0
    };

    PondMetrics {
        small_pond_count,
        pond_area_pct,
        mean_circularity,
        large_lake_count,
        large_lake_area_pct,
        small_pond_area_blocks2: small_pond_area_sum as f32,
        cell_class,
    }
}

/// Analyze connected-component pond & lake metrics on a sampled `SampleGrid`.
pub fn analyze_ponds(grid: &SampleGrid) -> PondMetrics {
    let total = grid.n * grid.n;
    let mut is_river = vec![false; total];
    let mut is_lake = vec![false; total];
    let mut is_ocean = vec![false; total];
    for (i, c) in grid.cells.iter().enumerate() {
        is_river[i] = c.is_river;
        is_lake[i] = c.is_lake;
        is_ocean[i] = c.is_ocean;
    }
    analyze_ponds_from_masks(grid.n, grid.step, &is_river, &is_lake, &is_ocean)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn distinguishes_small_ponds_large_lakes_rivers_and_ocean() {
        // 64x64 grid at step=2 -> 128x128 blocks, each cell = 4 blocks²
        // Small pond threshold = 400 blocks² = 100 cells.
        let n = 64usize;
        let step = 2i32;
        let mut is_river = vec![false; n * n];
        let mut is_lake = vec![false; n * n];
        let mut is_ocean = vec![false; n * n];

        // 1) Compact circular-ish small pond (5x5 = 25 cells = 100 blocks²)
        for z in 10..15 {
            for x in 10..15 {
                is_lake[z * n + x] = true;
            }
        }
        // 2) Elongated small pond (10x2 = 20 cells = 80 blocks²)
        for z in 25..27 {
            for x in 10..20 {
                is_ocean[z * n + x] = true;
            }
        }
        // 3) Real large lake (12x12 = 144 cells = 576 blocks² > 400 blocks²), fed by a river
        for z in 35..47 {
            for x in 35..47 {
                is_lake[z * n + x] = true;
            }
        }
        // River flowing into the large lake (should NOT merge into or hide the lake)
        for x in 0..35 {
            is_river[40 * n + x] = true;
        }

        let m = analyze_ponds_from_masks(n, step, &is_river, &is_lake, &is_ocean);
        assert_eq!(m.small_pond_count, 2, "expected 2 small ponds");
        assert_eq!(m.large_lake_count, 1, "expected 1 large lake");
        assert!((m.small_pond_area_blocks2 - 180.0).abs() < 1e-3);
        let expected_pct = 180.0 / (128.0 * 128.0) * 100.0;
        assert!((m.pond_area_pct - expected_pct).abs() < 1e-4);
        // 5x5 square has circ = pi/4 (~0.785), 10x2 strip has circ = 4*pi*20 / 24^2 (~0.436)
        assert!(
            m.mean_circularity > 0.55 && m.mean_circularity < 0.68,
            "unexpected circularity {}",
            m.mean_circularity
        );
    }

    #[test]
    fn excludes_major_boundary_ocean_from_lakes() {
        let n = 64usize;
        let step = 4i32; // cell_area = 16 blocks²
        let is_river = vec![false; n * n];
        let is_lake = vec![false; n * n];
        let mut is_ocean = vec![false; n * n];

        // Fill right half with open ocean touching 3 borders (> 20,000 blocks²)
        for z in 0..n {
            for x in 32..n {
                is_ocean[z * n + x] = true;
            }
        }
        // Plus one tiny inland puddle (3x3 = 9 cells = 144 blocks²)
        for z in 10..13 {
            for x in 10..13 {
                is_ocean[z * n + x] = true;
            }
        }

        let m = analyze_ponds_from_masks(n, step, &is_river, &is_lake, &is_ocean);
        assert_eq!(m.small_pond_count, 1);
        assert_eq!(m.large_lake_count, 0);
        assert_eq!(m.cell_class[32 * n + 50], PondCellClass::MajorOcean);
        assert_eq!(m.cell_class[11 * n + 11], PondCellClass::SmallPond);
    }
}
