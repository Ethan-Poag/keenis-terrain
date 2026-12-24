//! Feature diagnostics for visual-critic-30 (R27–R30):
//! - R27 alpine_cirque_tarn: perched lake/river check & alpine headwall rim fraction
//! - R28 paternoster_chain: distinct stepped lake elevation count (`pater_steps`)
//! - R29 lowland_wetland_bog: zero-flux wetland water coverage (`wetland_water_pct`)
//! - R30 arid_badlands_mesa: stepped sedimentary cliff fraction (`arid_cliff_frac`) & flat caprock tops

use crate::render::SampleGrid;

/// Slope threshold (blocks/block) for rimrock cliffs & alpine cirque headwalls.
pub const ARID_CLIFF_SLOPE: f32 = 0.85;

/// Elevation step gap (blocks) separating distinct paternoster lake beads.
pub const PATER_STEP_GAP_M: f32 = 2.5;

#[derive(Clone, Debug, Default)]
pub struct FeatureMetrics {
    /// Count of lake cells whose water surface sits > 1.5m above an adjacent dry land cell.
    pub lake_perched_cells: usize,
    /// Number of distinct lake elevation steps (water levels separated by >= 2.5m).
    pub distinct_lake_steps: usize,
    /// Percentage (0..100) of the region covered by zero-flux wetland/bog water (`is_lake && flux <= 1e-4`).
    pub wetland_water_pct: f32,
    /// Fraction (0..1) of cells with stepped cliff/rimrock slope (`slope >= 0.85`).
    pub arid_cliff_frac: f32,
    /// Fraction (0..1) of dry upland cells (`h >= 140m`) forming flat mesa/bench tops (`slope <= 0.22`).
    pub flat_mesa_frac: f32,
    /// Min and max lake water elevation observed in the window (0 if no lake cells).
    pub lake_y_min: f32,
    pub lake_y_max: f32,
}

/// Core analyzer operating on raw arrays for deterministic unit testing.
pub fn analyze_features_from_arrays(
    n: usize,
    step: i32,
    heights: &[f32],
    water_y: &[f32],
    is_lake: &[bool],
    is_river: &[bool],
    is_ocean: &[bool],
    river_flux: &[f32],
) -> FeatureMetrics {
    let total = n * n;
    debug_assert_eq!(heights.len(), total);
    debug_assert_eq!(water_y.len(), total);
    debug_assert_eq!(is_lake.len(), total);
    debug_assert_eq!(is_river.len(), total);
    debug_assert_eq!(is_ocean.len(), total);
    debug_assert_eq!(river_flux.len(), total);

    let sf = step.max(1) as f32;
    let mut lake_perched_cells = 0usize;
    let mut zero_flux_lake_cells = 0usize;
    let mut cliff_cells = 0usize;
    let mut flat_mesa_cells = 0usize;
    let mut lake_levels: Vec<f32> = Vec::new();

    for iz in 0..n {
        for ix in 0..n {
            let idx = iz * n + ix;
            let h0 = heights[idx];
            let xm = ix.saturating_sub(1);
            let xp = (ix + 1).min(n - 1);
            let zm = iz.saturating_sub(1);
            let zp = (iz + 1).min(n - 1);
            let sl = ((heights[iz * n + xp] - h0).abs() / sf)
                .max((heights[iz * n + xm] - h0).abs() / sf)
                .max((heights[zp * n + ix] - h0).abs() / sf)
                .max((heights[zm * n + ix] - h0).abs() / sf);

            if sl >= ARID_CLIFF_SLOPE {
                cliff_cells += 1;
            }
            let dry = !is_lake[idx] && !is_river[idx] && !is_ocean[idx];
            if dry && h0 >= 140.0 && sl <= 0.22 {
                flat_mesa_cells += 1;
            }

            if is_lake[idx] {
                let wy = water_y[idx];
                if wy.is_finite() {
                    lake_levels.push(wy);
                    let mut perched = false;
                    for (nx, nz) in [(xp, iz), (xm, iz), (ix, zp), (ix, zm)] {
                        let ni = nz * n + nx;
                        let nb_dry = !is_lake[ni] && !is_river[ni] && !is_ocean[ni];
                        if nb_dry && wy > heights[ni] + 1.5 {
                            perched = true;
                        }
                    }
                    if perched {
                        lake_perched_cells += 1;
                    }
                }
                if river_flux[idx] <= 1e-4 {
                    zero_flux_lake_cells += 1;
                }
            }
        }
    }

    // Cluster sorted lake water elevations by PATER_STEP_GAP_M to count distinct stepped beads.
    lake_levels.sort_by(|a, b| a.total_cmp(b));
    let mut distinct_lake_steps = 0usize;
    let mut last_step_y = f32::NEG_INFINITY;
    for &ly in &lake_levels {
        if ly - last_step_y >= PATER_STEP_GAP_M {
            distinct_lake_steps += 1;
            last_step_y = ly;
        }
    }

    let lake_y_min = lake_levels.first().copied().unwrap_or(0.0);
    let lake_y_max = lake_levels.last().copied().unwrap_or(0.0);

    FeatureMetrics {
        lake_perched_cells,
        distinct_lake_steps,
        wetland_water_pct: if total > 0 {
            zero_flux_lake_cells as f32 / total as f32 * 100.0
        } else {
            0.0
        },
        arid_cliff_frac: if total > 0 {
            cliff_cells as f32 / total as f32
        } else {
            0.0
        },
        flat_mesa_frac: if total > 0 {
            flat_mesa_cells as f32 / total as f32
        } else {
            0.0
        },
        lake_y_min,
        lake_y_max,
    }
}

/// Analyze feature-specific diagnostics on a sampled `SampleGrid`.
pub fn analyze_features(grid: &SampleGrid) -> FeatureMetrics {
    let total = grid.n * grid.n;
    let mut heights = Vec::with_capacity(total);
    let mut water_y = Vec::with_capacity(total);
    let mut is_lake = Vec::with_capacity(total);
    let mut is_river = Vec::with_capacity(total);
    let mut is_ocean = Vec::with_capacity(total);
    let mut river_flux = Vec::with_capacity(total);
    for c in &grid.cells {
        heights.push(c.h);
        water_y.push(c.water_y);
        is_lake.push(c.is_lake);
        is_river.push(c.is_river);
        is_ocean.push(c.is_ocean);
        river_flux.push(c.river_flux);
    }
    analyze_features_from_arrays(
        grid.n,
        grid.step,
        &heights,
        &water_y,
        &is_lake,
        &is_river,
        &is_ocean,
        &river_flux,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counts_paternoster_steps_and_detects_perched_tarn() {
        let n = 32usize;
        let step = 2i32;
        let total = n * n;
        let mut heights = vec![200.0f32; total];
        let mut water_y = vec![f32::NAN; total];
        let mut is_lake = vec![false; total];
        let is_river = vec![false; total];
        let is_ocean = vec![false; total];
        let river_flux = vec![5.0f32; total];

        // 4 stepped lake beads at Y = 100, 115, 130, 145 (properly recessed into terrain)
        for (k, &wy) in [100.0f32, 115.0, 130.0, 145.0].iter().enumerate() {
            let z0 = 2 + k * 7;
            for z in z0..(z0 + 3) {
                for x in 10..14 {
                    let i = z * n + x;
                    is_lake[i] = true;
                    water_y[i] = wy;
                    heights[i] = wy - 3.0;
                }
            }
        }

        let m = analyze_features_from_arrays(
            n,
            step,
            &heights,
            &water_y,
            &is_lake,
            &is_river,
            &is_ocean,
            &river_flux,
        );
        assert_eq!(m.distinct_lake_steps, 4);
        assert_eq!(m.lake_perched_cells, 0);
        assert_eq!(m.wetland_water_pct, 0.0);

        // Now drop one dry neighbor below bead #4 (wy=145) -> should flag perched
        heights[24 * n + 14] = 140.0;
        let m2 = analyze_features_from_arrays(
            n,
            step,
            &heights,
            &water_y,
            &is_lake,
            &is_river,
            &is_ocean,
            &river_flux,
        );
        assert!(m2.lake_perched_cells >= 1, "expected perched lake cell");
    }

    #[test]
    fn measures_wetland_water_pct_and_arid_mesa_cliffs() {
        let n = 20usize;
        let step = 2i32;
        let total = n * n;
        let mut heights = vec![160.0f32; total];
        let mut water_y = vec![f32::NAN; total];
        let mut is_lake = vec![false; total];
        let is_river = vec![false; total];
        let is_ocean = vec![false; total];
        let river_flux = vec![0.0f32; total];

        // 10% zero-flux wetland water (40 cells out of 400)
        for z in 0..4 {
            for x in 0..10 {
                let i = z * n + x;
                is_lake[i] = true;
                water_y[i] = 70.0;
                heights[i] = 68.0;
            }
        }
        // Step cliff across x >= 15 (height jumps from 160 to 200 -> slope = 20.0 >= 0.85)
        for z in 0..n {
            for x in 15..n {
                heights[z * n + x] = 200.0;
            }
        }

        let m = analyze_features_from_arrays(
            n,
            step,
            &heights,
            &water_y,
            &is_lake,
            &is_river,
            &is_ocean,
            &river_flux,
        );
        assert!((m.wetland_water_pct - 10.0).abs() < 1e-4);
        assert!(m.arid_cliff_frac > 0.05, "expected cliff cells along mesa scarp");
        assert!(m.flat_mesa_frac > 0.50, "expected flat mesa top cells");
    }
}
