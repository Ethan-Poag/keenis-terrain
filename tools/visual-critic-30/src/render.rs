use crate::features::{FeatureMetrics, analyze_features};
use crate::font::{draw_text, fill_rect_alpha};
use crate::ponds::{PondMetrics, analyze_ponds};
use crate::regions::{CameraSpec, RegionGroup, RegionSpec};
use crate::spectrum::{MicroSpectrumMetrics, analyze_micro_spectrum};
use keenis_terrain::surface::{BiomeKind, TopBlock, classify, snow_coverage};
use keenis_terrain::{Column, KeenisErosion, KeenisField, KeenisHydro, SEA_LEVEL};
use std::collections::VecDeque;

pub const HILL_N: usize = 512;
pub const HILL_STEP: i32 = 2; // 1024 x 1024 blocks
pub const MICRO_N: usize = 128;
pub const MICRO_STEP: i32 = 1; // 128 x 128 blocks (1:1 walking scale)

pub const OBLIQUE_W: usize = 640;
pub const OBLIQUE_H: usize = 400;

#[derive(Clone, Copy)]
pub struct Cell {
    pub h: f32,
    pub dh: f32,
    pub water_y: f32, // NaN if dry
    pub is_ocean: bool,
    pub is_lake: bool,
    pub is_river: bool,
    pub river_is_split: bool,
    pub river_flux: f32,
    pub river_half_width: f32,
    pub col: Column,
}

impl Cell {
    #[inline]
    pub fn has_water(&self) -> bool {
        !self.water_y.is_nan()
    }
    #[inline]
    pub fn vis_h(&self) -> f32 {
        if self.has_water() {
            self.h.max(self.water_y)
        } else {
            self.h
        }
    }
}

#[derive(Clone, Debug)]
pub struct RegionMetrics {
    pub id: usize,
    pub group: String,
    pub slug: String,
    pub title: String,
    pub cx: i32,
    pub cz: i32,
    pub grid_n: usize,
    pub grid_step: i32,
    pub h_min: f32,
    pub h_max: f32,
    pub h_mean: f32,
    pub relief: f32,
    pub slope_mean: f32,
    pub slope_p95: f32,
    pub slope_max: f32,
    pub cliff_frac: f32,
    pub dh_min: f32,
    pub dh_max: f32,
    pub dh_rms: f32,
    pub dh_p95_abs: f32,
    pub wet_frac: f32,
    pub river_cells: usize,
    pub lake_cells: usize,
    pub ocean_cells: usize,
    pub max_water_drop: f32,
    pub waterfalls_gt4m: usize,
    pub max_bank_wall: f32,
    pub perched_cells: usize,
    pub river_straightness: f32,
    pub snow_frac: f32,
    pub stone_frac: f32,
    pub grass_frac: f32,
    pub sand_frac: f32,
    // Delta & estuary metrics
    pub delta_split_cells: usize,
    pub delta_distributary_frac: f32,
    pub delta_max_flux: f32,
    pub delta_max_half_width: f32,
    pub delta_flat_frac: f32,
    pub delta_intertidal_frac: f32,
    pub delta_channel_branches: usize,
    pub delta_shoreline_sinuosity: f32,
    pub delta_mouth_drop_m: f32,
    // High-frequency micro-relief & 2D FFT spectral metrics
    pub micro_laplacian_rms: f32,
    pub micro_hp4_rms: f32,
    pub micro_hp16_rms: f32,
    pub micro_grad_rms: f32,
    pub micro_roughness_index: f32,
    pub psd_band_2_4m: f32,
    pub psd_band_4_8m: f32,
    pub psd_band_8_16m: f32,
    pub psd_band_16_32m: f32,
    pub psd_band_32_64m: f32,
    pub psd_hf_ratio: f32,
    pub psd_spectral_slope: f32,
    pub chunk_seam_ratio: f32,
    // Connected-component lowland pond & lake metrics
    pub small_pond_count: usize,
    pub pond_area_pct: f32,
    pub mean_circularity: f32,
    pub large_lake_count: usize,
    pub large_lake_area_pct: f32,
    // Feature4 diagnostics (R27-R30: alpine tarn, paternoster, wetland, arid mesa)
    pub feat_lake_perched: usize,
    pub feat_lake_steps: usize,
    pub feat_wetland_water_pct: f32,
    pub feat_arid_cliff_frac: f32,
    pub feat_flat_mesa_frac: f32,
    // Camera
    pub cam_x: f64,
    pub cam_y: f64,
    pub cam_z: f64,
    pub cam_az: f64,
    pub cam_pitch: f64,
}

pub struct SampleGrid {
    pub x0: i32,
    pub z0: i32,
    pub n: usize,
    pub step: i32,
    pub cells: Vec<Cell>,
}

impl SampleGrid {
    pub fn sample(
        x0: i32,
        z0: i32,
        n: usize,
        step: i32,
        hydro: &KeenisHydro,
        erosion: &KeenisErosion,
    ) -> Self {
        let mut cells = Vec::with_capacity(n * n);
        let sea = SEA_LEVEL as f32;
        for iz in 0..n {
            let wz = z0 + (iz as i32) * step;
            for ix in 0..n {
                let wx = x0 + (ix as i32) * step;
                let hc = hydro.sample_column(wx as f64, wz as f64);
                let dh = erosion.delta_h_at(wx, wz);
                let mut col = hc.base;
                col.height += dh;
                let h = col.height;
                let is_river = hc.has_water() && !hc.river_is_lake;
                let is_lake = hc.has_water() && hc.river_is_lake;
                let is_ocean = !hc.has_water() && h < sea;
                let water_y = if hc.has_water() {
                    hc.river_water_y
                } else if is_ocean {
                    sea
                } else {
                    f32::NAN
                };
                cells.push(Cell {
                    h,
                    dh,
                    water_y,
                    is_ocean,
                    is_lake,
                    is_river,
                    river_is_split: hc.river_is_split,
                    river_flux: hc.river_flux,
                    river_half_width: hc.river_half_width,
                    col,
                });
            }
        }
        Self {
            x0,
            z0,
            n,
            step,
            cells,
        }
    }

    #[inline]
    pub fn idx(&self, ix: usize, iz: usize) -> usize {
        iz * self.n + ix
    }

    #[inline]
    pub fn slope_at(&self, ix: usize, iz: usize) -> f32 {
        let h0 = self.cells[self.idx(ix, iz)].h;
        let xm = ix.saturating_sub(1);
        let xp = (ix + 1).min(self.n - 1);
        let zm = iz.saturating_sub(1);
        let zp = (iz + 1).min(self.n - 1);
        let s = self.step as f32;
        let d1 = (self.cells[self.idx(xp, iz)].h - h0).abs() / s;
        let d2 = (self.cells[self.idx(xm, iz)].h - h0).abs() / s;
        let d3 = (self.cells[self.idx(ix, zp)].h - h0).abs() / s;
        let d4 = (self.cells[self.idx(ix, zm)].h - h0).abs() / s;
        d1.max(d2).max(d3).max(d4)
    }

    #[inline]
    pub fn sample_vis_h_bilinear(&self, wx: f64, wz: f64) -> Option<(f32, f32, usize, usize)> {
        let fx = (wx - self.x0 as f64) / self.step as f64;
        let fz = (wz - self.z0 as f64) / self.step as f64;
        if fx < 0.0 || fz < 0.0 || fx >= (self.n - 1) as f64 || fz >= (self.n - 1) as f64 {
            return None;
        }
        let ix = fx as usize;
        let iz = fz as usize;
        let tx = (fx - ix as f64) as f32;
        let tz = (fz - iz as f64) as f32;
        let c00 = &self.cells[self.idx(ix, iz)];
        let c10 = &self.cells[self.idx(ix + 1, iz)];
        let c01 = &self.cells[self.idx(ix, iz + 1)];
        let c11 = &self.cells[self.idx(ix + 1, iz + 1)];
        let h00 = c00.vis_h();
        let h10 = c10.vis_h();
        let h01 = c01.vis_h();
        let h11 = c11.vis_h();
        let vh = (h00 + tx * (h10 - h00)) * (1.0 - tz) + (h01 + tx * (h11 - h01)) * tz;
        let gh = (c00.h + tx * (c10.h - c00.h)) * (1.0 - tz)
            + (c01.h + tx * (c11.h - c01.h)) * tz;
        Some((vh, gh, ix, iz))
    }

    pub fn heights_vec(&self) -> Vec<f32> {
        self.cells.iter().map(|c| c.h).collect()
    }
}

/// Compute local river straightness [0..1] via windowed PCA eigenvalue ratio on wet river cells.
fn compute_river_straightness(grid: &SampleGrid) -> f32 {
    let n = grid.n;
    let r = (24 / grid.step.max(1)).max(6) as isize;
    let stride = if n >= 256 { 4 } else { 2 };
    let mut sum_ratio = 0.0f64;
    let mut count = 0usize;

    for iz in (0..n).step_by(stride) {
        for ix in (0..n).step_by(stride) {
            let c = &grid.cells[grid.idx(ix, iz)];
            if !c.is_river {
                continue;
            }
            let mut pts_x = Vec::new();
            let mut pts_z = Vec::new();
            let z_lo = (iz as isize - r).max(0) as usize;
            let z_hi = (iz as isize + r).min((n - 1) as isize) as usize;
            let x_lo = (ix as isize - r).max(0) as usize;
            let x_hi = (ix as isize + r).min((n - 1) as isize) as usize;
            for jz in z_lo..=z_hi {
                for jx in x_lo..=x_hi {
                    if grid.cells[grid.idx(jx, jz)].is_river {
                        pts_x.push(jx as f64);
                        pts_z.push(jz as f64);
                    }
                }
            }
            if pts_x.len() < 20 {
                continue;
            }
            let m = pts_x.len() as f64;
            let mx = pts_x.iter().sum::<f64>() / m;
            let mz = pts_z.iter().sum::<f64>() / m;
            let mut sxx = 0.0;
            let mut szz = 0.0;
            let mut sxz = 0.0;
            for k in 0..pts_x.len() {
                let dx = pts_x[k] - mx;
                let dz = pts_z[k] - mz;
                sxx += dx * dx;
                szz += dz * dz;
                sxz += dx * dz;
            }
            let tr = sxx + szz;
            if tr < 1e-6 {
                continue;
            }
            let disc = ((sxx - szz) * (sxx - szz) + 4.0 * sxz * sxz).sqrt();
            let lam1 = 0.5 * (tr + disc);
            let ratio = lam1 / tr;
            sum_ratio += ratio;
            count += 1;
        }
    }
    if count == 0 {
        0.0
    } else {
        (sum_ratio / count as f64) as f32
    }
}

/// Count distinct connected river channel branches in the coastal/deltaic transition band
/// (`water_y <= SEA_LEVEL + 6.0` and within `h <= SEA_LEVEL + 10.0`).
fn count_delta_branches(grid: &SampleGrid) -> usize {
    let n = grid.n;
    let sea = SEA_LEVEL as f32;
    let mut mask = vec![false; n * n];
    for i in 0..(n * n) {
        let c = &grid.cells[i];
        if c.is_river && c.water_y <= sea + 6.0 {
            mask[i] = true;
        }
    }
    let mut visited = vec![false; n * n];
    let mut branches = 0usize;
    let mut queue = VecDeque::new();
    for iz in 0..n {
        for ix in 0..n {
            let start = iz * n + ix;
            if !mask[start] || visited[start] {
                continue;
            }
            visited[start] = true;
            queue.push_back((ix, iz));
            let mut comp_size = 0usize;
            while let Some((cx, cz)) = queue.pop_front() {
                comp_size += 1;
                for (dx, dz) in [(1isize, 0isize), (-1, 0), (0, 1), (0, -1)] {
                    let nx = cx as isize + dx;
                    let nz = cz as isize + dz;
                    if nx < 0 || nz < 0 || nx >= n as isize || nz >= n as isize {
                        continue;
                    }
                    let ni = nz as usize * n + nx as usize;
                    if mask[ni] && !visited[ni] {
                        visited[ni] = true;
                        queue.push_back((nx as usize, nz as usize));
                    }
                }
            }
            if comp_size >= 12 {
                branches += 1;
            }
        }
    }
    branches
}

/// Compute delta mouth water drop in the last 100m before sea level along `mouth_dir` if known.
fn compute_mouth_drop(spec: &RegionSpec, grid: &SampleGrid) -> f32 {
    let (Some((mx, mz)), Some((dx, dz))) = (spec.mouth_pos, spec.mouth_dir) else {
        return 0.0;
    };
    let sea = SEA_LEVEL as f32;
    // Sample river water_y from 100m upstream to mouth (0m) searching ±32m perpendicular
    let px = -dz;
    let pz = dx;
    let mut max_wy_100m = sea;
    for d_up in (0..=100).step_by(4) {
        let bx = mx - dx * (d_up as f64);
        let bz = mz - dz * (d_up as f64);
        for off in (-32..=32).step_by(4) {
            let wx = bx + px * (off as f64);
            let wz = bz + pz * (off as f64);
            let fx = (wx - grid.x0 as f64) / grid.step as f64;
            let fz = (wz - grid.z0 as f64) / grid.step as f64;
            if fx >= 0.0 && fz >= 0.0 && fx < grid.n as f64 && fz < grid.n as f64 {
                let c = &grid.cells[grid.idx(fx as usize, fz as usize)];
                if c.is_river && c.water_y.is_finite() {
                    max_wy_100m = max_wy_100m.max(c.water_y);
                }
            }
        }
    }
    (max_wy_100m - sea).max(0.0)
}

pub fn compute_metrics(
    spec: &RegionSpec,
    grid: &SampleGrid,
    cam_pos: (f64, f64, f64, f64, f64),
) -> (RegionMetrics, MicroSpectrumMetrics, PondMetrics, FeatureMetrics) {
    let n = grid.n;
    let total = n * n;
    let sea = SEA_LEVEL as f32;
    let mut h_min = f32::INFINITY;
    let mut h_max = f32::NEG_INFINITY;
    let mut h_sum = 0.0f64;

    let mut slopes = Vec::with_capacity(total);
    let mut slope_sum = 0.0f64;
    let mut cliff_count = 0usize;

    let mut dh_min = f32::INFINITY;
    let mut dh_max = f32::NEG_INFINITY;
    let mut dh_sq_sum = 0.0f64;
    let mut dh_abs = Vec::with_capacity(total);

    let mut river_cells = 0usize;
    let mut lake_cells = 0usize;
    let mut ocean_cells = 0usize;
    let mut split_cells = 0usize;
    let mut max_flux = 0.0f32;
    let mut max_half_width = 0.0f32;
    let mut flat_cells = 0usize;
    let mut intertidal_cells = 0usize;
    let mut shoreline_edges = 0usize;

    let mut max_water_drop = 0.0f32;
    let mut waterfalls_gt4m = 0usize;
    let mut max_bank_wall = 0.0f32;
    let mut perched_cells = 0usize;

    let mut snow_c = 0usize;
    let mut stone_c = 0usize;
    let mut grass_c = 0usize;
    let mut sand_c = 0usize;

    for iz in 0..n {
        let wz = grid.z0 + (iz as i32) * grid.step;
        for ix in 0..n {
            let wx = grid.x0 + (ix as i32) * grid.step;
            let c = &grid.cells[grid.idx(ix, iz)];
            h_min = h_min.min(c.h);
            h_max = h_max.max(c.h);
            h_sum += c.h as f64;

            let sl = grid.slope_at(ix, iz);
            slopes.push(sl);
            slope_sum += sl as f64;
            if sl > 1.2 {
                cliff_count += 1;
            }

            dh_min = dh_min.min(c.dh);
            dh_max = dh_max.max(c.dh);
            dh_sq_sum += (c.dh as f64) * (c.dh as f64);
            dh_abs.push(c.dh.abs());

            if c.is_river {
                river_cells += 1;
                if c.river_is_split {
                    split_cells += 1;
                }
                max_flux = max_flux.max(c.river_flux);
                max_half_width = max_half_width.max(c.river_half_width);
            } else if c.is_lake {
                lake_cells += 1;
            } else if c.is_ocean {
                ocean_cells += 1;
            } else if c.h >= sea && c.h <= sea + 6.0 {
                flat_cells += 1;
            }

            if c.h >= sea - 2.0 && c.h <= sea + 2.0 {
                intertidal_cells += 1;
            }

            // Shoreline edge counter (dry <-> wet boundary)
            if ix + 1 < n {
                let nb = &grid.cells[grid.idx(ix + 1, iz)];
                if c.has_water() != nb.has_water() {
                    shoreline_edges += 1;
                }
            }
            if iz + 1 < n {
                let nb = &grid.cells[grid.idx(ix, iz + 1)];
                if c.has_water() != nb.has_water() {
                    shoreline_edges += 1;
                }
            }

            let top = classify(&c.col, sl, wx, wz);
            match top.block {
                TopBlock::Snow => snow_c += 1,
                TopBlock::Stone => stone_c += 1,
                TopBlock::Grass => grass_c += 1,
                TopBlock::Sand => sand_c += 1,
                TopBlock::SeaFloor => {}
            }

            if c.is_river {
                let wy = c.water_y;
                let mut is_perched = false;
                for (dx, dz) in [(1isize, 0isize), (-1, 0), (0, 1), (0, -1)] {
                    let nx = ix as isize + dx;
                    let nz = iz as isize + dz;
                    if nx < 0 || nz < 0 || nx >= n as isize || nz >= n as isize {
                        continue;
                    }
                    let nb = &grid.cells[grid.idx(nx as usize, nz as usize)];
                    if nb.is_river {
                        let drop = (wy - nb.water_y).abs();
                        if drop > max_water_drop {
                            max_water_drop = drop;
                        }
                        if drop > 4.0 && (dx > 0 || dz > 0) {
                            waterfalls_gt4m += 1;
                        }
                    } else if !nb.has_water() {
                        let wall = nb.h - wy;
                        if wall > max_bank_wall {
                            max_bank_wall = wall;
                        }
                        if wy > nb.h + 1.5 {
                            is_perched = true;
                        }
                    }
                }
                if is_perched {
                    perched_cells += 1;
                }
            }
        }
    }

    slopes.sort_by(|a, b| a.total_cmp(b));
    dh_abs.sort_by(|a, b| a.total_cmp(b));
    let p95_idx = ((total as f64) * 0.95) as usize;
    let slope_p95 = slopes[p95_idx.min(total - 1)];
    let slope_max = slopes[total - 1];
    let dh_p95_abs = dh_abs[p95_idx.min(total - 1)];
    let river_straightness = compute_river_straightness(grid);
    let delta_channel_branches = count_delta_branches(grid);
    let delta_mouth_drop_m = compute_mouth_drop(spec, grid);

    // Compute micro-relief & 2D FFT spectral metrics on the native grid (exact 1:1 for Micro6)
    let heights = grid.heights_vec();
    let spec_metrics = analyze_micro_spectrum(&heights, grid.n, grid.x0, grid.z0, grid.step);
    let pond_metrics = analyze_ponds(grid);
    let feat_metrics = analyze_features(grid);

    let group_str = match spec.group {
        RegionGroup::Macro12 => "macro",
        RegionGroup::Delta6 => "delta",
        RegionGroup::Micro6 => "micro",
        RegionGroup::Lowland2 => "lowland",
        RegionGroup::Feature4 => "features",
    };

    let metrics = RegionMetrics {
        id: spec.id,
        group: group_str.to_string(),
        slug: spec.slug.to_string(),
        title: spec.title.to_string(),
        cx: spec.cx,
        cz: spec.cz,
        grid_n: grid.n,
        grid_step: grid.step,
        h_min,
        h_max,
        h_mean: (h_sum / total as f64) as f32,
        relief: h_max - h_min,
        slope_mean: (slope_sum / total as f64) as f32,
        slope_p95,
        slope_max,
        cliff_frac: cliff_count as f32 / total as f32,
        dh_min,
        dh_max,
        dh_rms: (dh_sq_sum / total as f64).sqrt() as f32,
        dh_p95_abs,
        wet_frac: (river_cells + lake_cells + ocean_cells) as f32 / total as f32,
        river_cells,
        lake_cells,
        ocean_cells,
        max_water_drop,
        waterfalls_gt4m,
        max_bank_wall,
        perched_cells,
        river_straightness,
        snow_frac: snow_c as f32 / total as f32,
        stone_frac: stone_c as f32 / total as f32,
        grass_frac: grass_c as f32 / total as f32,
        sand_frac: sand_c as f32 / total as f32,
        delta_split_cells: split_cells,
        delta_distributary_frac: split_cells as f32 / river_cells.max(1) as f32,
        delta_max_flux: max_flux,
        delta_max_half_width: max_half_width,
        delta_flat_frac: flat_cells as f32 / total as f32,
        delta_intertidal_frac: intertidal_cells as f32 / total as f32,
        delta_channel_branches,
        delta_shoreline_sinuosity: shoreline_edges as f32 / n as f32,
        delta_mouth_drop_m,
        micro_laplacian_rms: spec_metrics.laplacian_rms,
        micro_hp4_rms: spec_metrics.hp4_rms,
        micro_hp16_rms: spec_metrics.hp16_rms,
        micro_grad_rms: spec_metrics.grad_rms,
        micro_roughness_index: spec_metrics.roughness_index,
        psd_band_2_4m: spec_metrics.psd_band_2_4m,
        psd_band_4_8m: spec_metrics.psd_band_4_8m,
        psd_band_8_16m: spec_metrics.psd_band_8_16m,
        psd_band_16_32m: spec_metrics.psd_band_16_32m,
        psd_band_32_64m: spec_metrics.psd_band_32_64m,
        psd_hf_ratio: spec_metrics.psd_hf_ratio,
        psd_spectral_slope: spec_metrics.psd_spectral_slope,
        chunk_seam_ratio: spec_metrics.chunk_seam_ratio,
        small_pond_count: pond_metrics.small_pond_count,
        pond_area_pct: pond_metrics.pond_area_pct,
        mean_circularity: pond_metrics.mean_circularity,
        large_lake_count: pond_metrics.large_lake_count,
        large_lake_area_pct: pond_metrics.large_lake_area_pct,
        feat_lake_perched: feat_metrics.lake_perched_cells,
        feat_lake_steps: feat_metrics.distinct_lake_steps,
        feat_wetland_water_pct: feat_metrics.wetland_water_pct,
        feat_arid_cliff_frac: feat_metrics.arid_cliff_frac,
        feat_flat_mesa_frac: feat_metrics.flat_mesa_frac,
        cam_x: cam_pos.0,
        cam_y: cam_pos.1,
        cam_z: cam_pos.2,
        cam_az: cam_pos.3,
        cam_pitch: cam_pos.4,
    };

    (metrics, spec_metrics, pond_metrics, feat_metrics)
}

pub fn hypsometric_color(h: f32, slope: f32) -> [f32; 3] {
    let stops: &[(f32, [f32; 3])] = &[
        (63.0, [215.0, 206.0, 152.0]),
        (95.0, [112.0, 158.0, 84.0]),
        (220.0, [96.0, 138.0, 74.0]),
        (450.0, [152.0, 146.0, 102.0]),
        (750.0, [145.0, 128.0, 108.0]),
        (1100.0, [134.0, 134.0, 138.0]),
        (1450.0, [238.0, 244.0, 252.0]),
    ];
    let mut rgb = stops[stops.len() - 1].1;
    if h <= stops[0].0 {
        rgb = stops[0].1;
    } else {
        for w in stops.windows(2) {
            if h >= w[0].0 && h <= w[1].0 {
                let t = (h - w[0].0) / (w[1].0 - w[0].0);
                rgb = [
                    w[0].1[0] + t * (w[1].1[0] - w[0].1[0]),
                    w[0].1[1] + t * (w[1].1[1] - w[0].1[1]),
                    w[0].1[2] + t * (w[1].1[2] - w[0].1[2]),
                ];
                break;
            }
        }
    }
    let rock_t = ((slope - 0.75) / 0.8).clamp(0.0, 0.75);
    let rock = [115.0, 114.0, 118.0];
    rgb = [
        rgb[0] * (1.0 - rock_t) + rock[0] * rock_t,
        rgb[1] * (1.0 - rock_t) + rock[1] * rock_t,
        rgb[2] * (1.0 - rock_t) + rock[2] * rock_t,
    ];
    let sn = snow_coverage(h, slope);
    if sn > 0.35 {
        let st = ((sn - 0.35) / 0.35).clamp(0.0, 1.0);
        rgb = [
            rgb[0] * (1.0 - st) + 242.0 * st,
            rgb[1] * (1.0 - st) + 247.0 * st,
            rgb[2] * (1.0 - st) + 255.0 * st,
        ];
    }
    rgb
}

/// Render a 512x512 hillshade tile (upscaling 4x cleanly if `grid.n == 128`).
pub fn render_hillshade(spec: &RegionSpec, grid: &SampleGrid, m: &RegionMetrics) -> Vec<u8> {
    let n = grid.n;
    let out_n = HILL_N;
    let scale = (out_n / n).max(1);
    let mut img = vec![0u8; out_n * out_n * 3];
    let step = grid.step as f32;
    let contour_interval = if grid.step == 1 { 2.0f32 } else { 50.0f32 };

    let lx = -0.58f32;
    let lz = -0.58f32;
    let ly = 0.57f32;

    for iz in 0..n {
        let zm = iz.saturating_sub(1);
        let zp = (iz + 1).min(n - 1);
        for ix in 0..n {
            let xm = ix.saturating_sub(1);
            let xp = (ix + 1).min(n - 1);
            let c = &grid.cells[grid.idx(ix, iz)];

            let dz_dx = (grid.cells[grid.idx(xp, iz)].h - grid.cells[grid.idx(xm, iz)].h)
                / ((xp - xm).max(1) as f32 * step);
            let dz_dz = (grid.cells[grid.idx(ix, zp)].h - grid.cells[grid.idx(ix, zm)].h)
                / ((zp - zm).max(1) as f32 * step);
            let len = (dz_dx * dz_dx + dz_dz * dz_dz + 1.0).sqrt();
            let nx = -dz_dx / len;
            let ny = 1.0 / len;
            let nz = -dz_dz / len;
            let ndotl = (nx * lx + ny * ly + nz * lz).clamp(0.0, 1.0);
            let shade = 0.32 + 0.78 * ndotl;

            let sl = grid.slope_at(ix, iz);
            let rgb = if c.is_ocean {
                let depth = (SEA_LEVEL as f32 - c.h).clamp(0.0, 45.0) / 45.0;
                [
                    (46.0 - 30.0 * depth) * (0.85 + 0.15 * ndotl),
                    (118.0 - 65.0 * depth) * (0.85 + 0.15 * ndotl),
                    (188.0 - 60.0 * depth) * (0.85 + 0.15 * ndotl),
                ]
            } else if c.is_lake {
                let depth = (c.water_y - c.h).clamp(0.0, 12.0) / 12.0;
                [
                    35.0 - 15.0 * depth,
                    155.0 - 35.0 * depth,
                    225.0 - 20.0 * depth,
                ]
            } else if c.is_river {
                let mut max_drop = 0.0f32;
                let mut perched = false;
                for (dx, dz) in [(1isize, 0isize), (-1, 0), (0, 1), (0, -1)] {
                    let jx = (ix as isize + dx).clamp(0, (n - 1) as isize) as usize;
                    let jz = (iz as isize + dz).clamp(0, (n - 1) as isize) as usize;
                    let nb = &grid.cells[grid.idx(jx, jz)];
                    if nb.is_river {
                        max_drop = max_drop.max((c.water_y - nb.water_y).abs());
                    } else if !nb.has_water() && c.water_y > nb.h + 1.5 {
                        perched = true;
                    }
                }
                if max_drop > 3.5 {
                    [255.0, 50.0, 180.0]
                } else if perched {
                    [255.0, 155.0, 30.0]
                } else if c.river_is_split {
                    [70.0, 235.0, 195.0] // Teal-cyan for distributary/split branch
                } else {
                    [45.0, 175.0, 255.0]
                }
            } else {
                let base = hypsometric_color(c.h, sl);
                let contour = ((c.h / contour_interval).fract()).abs();
                let c_mul = if contour < 0.035 || contour > 0.965 {
                    0.86
                } else {
                    1.0
                };
                [
                    base[0] * shade * c_mul,
                    base[1] * shade * c_mul,
                    base[2] * shade * c_mul,
                ]
            };

            let r8 = rgb[0].clamp(0.0, 255.0) as u8;
            let g8 = rgb[1].clamp(0.0, 255.0) as u8;
            let b8 = rgb[2].clamp(0.0, 255.0) as u8;
            for sy in 0..scale {
                let py = iz * scale + sy;
                for sx in 0..scale {
                    let px = ix * scale + sx;
                    let idx = (py * out_n + px) * 3;
                    img[idx] = r8;
                    img[idx + 1] = g8;
                    img[idx + 2] = b8;
                }
            }
        }
    }

    // Subtle 16-block chunk boundary tick lines for 1:1 micro crops
    if grid.step == 1 {
        for iz in 0..n {
            let wz = grid.z0 + iz as i32;
            if wz.rem_euclid(16) == 0 {
                let py = iz * scale;
                for px in (0..out_n).step_by(8) {
                    let idx = (py * out_n + px) * 3;
                    img[idx] = (img[idx] as u16 / 2 + 120) as u8;
                    img[idx + 1] = (img[idx + 1] as u16 / 2 + 120) as u8;
                    img[idx + 2] = (img[idx + 2] as u16 / 2 + 120) as u8;
                }
            }
        }
        for ix in 0..n {
            let wx = grid.x0 + ix as i32;
            if wx.rem_euclid(16) == 0 {
                let px = ix * scale;
                for py in (0..out_n).step_by(8) {
                    let idx = (py * out_n + px) * 3;
                    img[idx] = (img[idx] as u16 / 2 + 120) as u8;
                    img[idx + 1] = (img[idx + 1] as u16 / 2 + 120) as u8;
                    img[idx + 2] = (img[idx + 2] as u16 / 2 + 120) as u8;
                }
            }
        }
    }

    // Draw camera marker & look direction
    let cx_px = (((m.cam_x - grid.x0 as f64) / grid.step as f64) * scale as f64) as isize;
    let cz_px = (((m.cam_z - grid.z0 as f64) / grid.step as f64) * scale as f64) as isize;
    let az_rad = m.cam_az.to_radians();
    let fdx = az_rad.sin();
    let fdz = -az_rad.cos();
    for t in 0..64 {
        let px = cx_px + (fdx * t as f64) as isize;
        let pz = cz_px + (fdz * t as f64) as isize;
        for oy in -1..=1 {
            for ox in -1..=1 {
                let x = px + ox;
                let y = pz + oy;
                if x >= 0 && y >= 0 && (x as usize) < out_n && (y as usize) < out_n {
                    let idx = (y as usize * out_n + x as usize) * 3;
                    img[idx] = 255;
                    img[idx + 1] = 40;
                    img[idx + 2] = 40;
                }
            }
        }
    }
    for oy in -4..=4 {
        for ox in -4..=4 {
            if ox * ox + oy * oy <= 16 {
                let x = cx_px + ox;
                let y = cz_px + oy;
                if x >= 0 && y >= 0 && (x as usize) < out_n && (y as usize) < out_n {
                    let idx = (y as usize * out_n + x as usize) * 3;
                    img[idx] = 255;
                    img[idx + 1] = 240;
                    img[idx + 2] = 40;
                }
            }
        }
    }

    // Header & footer HUD bars
    fill_rect_alpha(&mut img, out_n, out_n, 0, 0, out_n, 24, [12, 16, 22], 0.80);
    draw_text(
        &mut img,
        out_n,
        out_n,
        8,
        6,
        &format!("{} ({},{})", spec.title, spec.cx, spec.cz),
        [245, 248, 255],
        2,
    );

    fill_rect_alpha(
        &mut img,
        out_n,
        out_n,
        0,
        out_n - 32,
        out_n,
        32,
        [12, 16, 22],
        0.84,
    );
    let (line1, line2) = match spec.group {
        RegionGroup::Micro6 => (
            format!(
                "1:1 128M  LAP:{:.3}  HP4:{:.3}  HP16:{:.3}  SEAM:{:.2}",
                m.micro_laplacian_rms, m.micro_hp4_rms, m.micro_hp16_rms, m.chunk_seam_ratio
            ),
            format!(
                "PSD 2-4:{:.3} 4-8:{:.3} 8-16:{:.3}  HF/MF:{:.2}  B:{:.2}",
                m.psd_band_2_4m,
                m.psd_band_4_8m,
                m.psd_band_8_16m,
                m.psd_hf_ratio,
                m.psd_spectral_slope
            ),
        ),
        RegionGroup::Delta6 => (
            format!(
                "FLUX:{:.0}  W:{:.1}  SPLIT:{:.0}%  BR:{}  FLAT:{:.0}%",
                m.delta_max_flux,
                m.delta_max_half_width,
                m.delta_distributary_frac * 100.0,
                m.delta_channel_branches,
                m.delta_flat_frac * 100.0
            ),
            format!(
                "MDROP:{:.1}M  WDROP:{:.1}M  WALL:{:.0}M  PERCH:{}  SIN:{:.1}",
                m.delta_mouth_drop_m,
                m.max_water_drop,
                m.max_bank_wall,
                m.perched_cells,
                m.delta_shoreline_sinuosity
            ),
        ),
        RegionGroup::Macro12 => (
            format!(
                "H:{:.0}..{:.0}M  S95:{:.2}  RSTR:{:.2}  WDROP:{:.1}M",
                m.h_min, m.h_max, m.slope_p95, m.river_straightness, m.max_water_drop
            ),
            format!(
                "DH:{:+.1}..{:+.1}  WALL:{:.0}M  PERCH:{}  WF4M:{}",
                m.dh_min, m.dh_max, m.max_bank_wall, m.perched_cells, m.waterfalls_gt4m
            ),
        ),
        RegionGroup::Lowland2 => (
            format!(
                "H:{:.0}..{:.0}M  S95:{:.2}  GRASS:{:.0}%  RIV:{}",
                m.h_min,
                m.h_max,
                m.slope_p95,
                m.grass_frac * 100.0,
                m.river_cells
            ),
            format!(
                "PONDS:{} ({:.2}%)  CIRC:{:.2}  LAKES:{}  PERCH:{}",
                m.small_pond_count,
                m.pond_area_pct,
                m.mean_circularity,
                m.large_lake_count,
                m.perched_cells
            ),
        ),
        RegionGroup::Feature4 => (
            format!(
                "H:{:.0}..{:.0}M  LAKE:{}  STEPS:{}  WET:{:.2}%",
                m.h_min, m.h_max, m.lake_cells, m.feat_lake_steps, m.feat_wetland_water_pct
            ),
            format!(
                "CLIFF:{:.1}%  FLAT:{:.1}%  PERCH:{}+{}  WALL:{:.0}M",
                m.feat_arid_cliff_frac * 100.0,
                m.feat_flat_mesa_frac * 100.0,
                m.perched_cells,
                m.feat_lake_perched,
                m.max_bank_wall
            ),
        ),
    };
    draw_text(&mut img, out_n, out_n, 8, out_n - 28, &line1, [220, 240, 255], 1);
    draw_text(&mut img, out_n, out_n, 8, out_n - 14, &line2, [255, 220, 150], 1);

    img
}

/// Resolve concrete camera (x, y, z, az_deg, pitch_deg) for a region.
pub fn resolve_camera(
    spec: &RegionSpec,
    field: &KeenisField,
    hydro: &KeenisHydro,
    erosion: &KeenisErosion,
) -> (f64, f64, f64, f64, f64) {
    match spec.camera {
        CameraSpec::Exact {
            x,
            y,
            z,
            az_deg,
            pitch_deg,
        } => (x, y, z, az_deg, pitch_deg),
        CameraSpec::Scenic {
            target_x,
            target_z,
            dist,
            elev_offset,
            az_deg,
            pitch_deg,
        } => {
            let target_h = {
                let hc = hydro.sample_column(target_x, target_z);
                (hc.base.height + erosion.delta_h_at(target_x as i32, target_z as i32))
                    .max(SEA_LEVEL as f32) as f64
            };
            let chosen_az = if let Some(az) = az_deg {
                az
            } else {
                let mut best_az = 135.0;
                let mut best_h = f64::INFINITY;
                for k in 0..8 {
                    let az = (k as f64) * 45.0;
                    let rad = az.to_radians();
                    let cx = target_x - rad.sin() * dist;
                    let cz = target_z + rad.cos() * dist;
                    let ch = field.sample_column(cx, cz).height as f64;
                    let mx = target_x - rad.sin() * dist * 0.5;
                    let mz = target_z + rad.cos() * dist * 0.5;
                    let mh = field.sample_column(mx, mz).height as f64;
                    let score = ch.max(mh);
                    if score < best_h {
                        best_h = score;
                        best_az = az;
                    }
                }
                best_az
            };
            let rad = chosen_az.to_radians();
            let cam_x = target_x - rad.sin() * dist;
            let cam_z = target_z + rad.cos() * dist;
            let ground_cam = {
                let hc = hydro.sample_column(cam_x, cam_z);
                (hc.base.height + erosion.delta_h_at(cam_x as i32, cam_z as i32))
                    .max(SEA_LEVEL as f32) as f64
            };
            let cam_y = ground_cam.max(target_h) + elev_offset;
            let dy = target_h - cam_y;
            let auto_pitch = (dy / dist).atan().to_degrees().clamp(-35.0, -14.0);
            let pitch = if pitch_deg.abs() > 1.0 {
                0.5 * (pitch_deg + auto_pitch)
            } else {
                auto_pitch
            };
            (cam_x, cam_y, cam_z, chosen_az, pitch)
        }
    }
}

fn surface_albedo(cell: &Cell, slope: f32, wx: i32, wz: i32, max_wdrop: f32) -> [f32; 3] {
    if cell.is_ocean {
        let depth = (SEA_LEVEL as f32 - cell.h).clamp(0.0, 40.0) / 40.0;
        return [
            32.0 - 18.0 * depth,
            102.0 - 52.0 * depth,
            175.0 - 50.0 * depth,
        ];
    }
    if cell.is_lake {
        let depth = (cell.water_y - cell.h).clamp(0.0, 12.0) / 12.0;
        return [
            40.0 - 15.0 * depth,
            142.0 - 30.0 * depth,
            205.0 - 20.0 * depth,
        ];
    }
    if cell.is_river {
        if max_wdrop > 3.0 {
            return [195.0, 238.0, 255.0];
        }
        return [48.0, 152.0, 224.0];
    }

    let top = classify(&cell.col, slope, wx, wz);
    let h_noise = (((wx.wrapping_mul(374761393) ^ wz.wrapping_mul(668265263)) >> 16) & 255) as f32
        / 255.0
        - 0.5;
    let v = h_noise * 12.0;

    let base = match top.block {
        TopBlock::Snow => [236.0 + v * 0.4, 242.0 + v * 0.4, 250.0 + v * 0.3],
        TopBlock::Stone => {
            let band = ((cell.h * 0.14).sin() * 14.0) + ((cell.h * 0.41).cos() * 7.0);
            [118.0 + band + v, 115.0 + band + v, 112.0 + band + v]
        }
        TopBlock::Sand => [216.0 + v, 202.0 + v, 148.0 + v],
        TopBlock::Grass => match top.biome {
            BiomeKind::Forest => [78.0 + v, 124.0 + v, 58.0 + v],
            BiomeKind::Plains => [116.0 + v, 156.0 + v, 76.0 + v],
            _ => [98.0 + v, 138.0 + v, 68.0 + v],
        },
        TopBlock::SeaFloor => [138.0 + v, 132.0 + v, 108.0 + v],
    };
    [
        base[0].clamp(0.0, 255.0),
        base[1].clamp(0.0, 255.0),
        base[2].clamp(0.0, 255.0),
    ]
}

/// Render a 640x400 oblique 3D perspective view with raymarched terrain, shadows, water & haze.
/// For `RegionGroup::Micro6`, renders a 1:1 block-resolution walking-scale close-up frustum!
pub fn render_oblique3d(
    spec: &RegionSpec,
    cam: (f64, f64, f64, f64, f64),
    hydro: &KeenisHydro,
    erosion: &KeenisErosion,
    m: &RegionMetrics,
) -> Vec<u8> {
    let (cam_x, cam_y, cam_z, az_deg, pitch_deg) = cam;
    let az = az_deg.to_radians();
    let pitch = pitch_deg.to_radians();

    let fx = az.sin() * pitch.cos();
    let fy = pitch.sin();
    let fz = -az.cos() * pitch.cos();

    let rx = az.cos();
    let ry = 0.0;
    let rz = az.sin();

    let ux = ry * fz - rz * fy;
    let uy = rz * fx - rx * fz;
    let uz = rx * fy - ry * fx;

    let is_micro = matches!(spec.group, RegionGroup::Micro6);
    let (grid_n, grid_step, frustum_fwd, max_dist, step_base, step_scale) = if is_micro {
        (256usize, 1i32, 95.0f64, 240.0f64, 0.75f64, 0.008f64)
    } else {
        (640usize, 2i32, 440.0f64, 1120.0f64, 2.0f64, 0.012f64)
    };
    let center_x = (cam_x + az.sin() * frustum_fwd) as i32;
    let center_z = (cam_z - az.cos() * frustum_fwd) as i32;
    let x0 = center_x - (grid_n as i32 * grid_step) / 2;
    let z0 = center_z - (grid_n as i32 * grid_step) / 2;
    let grid = SampleGrid::sample(x0, z0, grid_n, grid_step, hydro, erosion);

    let w = OBLIQUE_W;
    let h = OBLIQUE_H;
    let mut img = vec![0u8; w * h * 3];

    let fov_y = 58.0_f64.to_radians();
    let tan_half_y = (fov_y * 0.5).tan();
    let aspect = w as f64 / h as f64;
    let tan_half_x = tan_half_y * aspect;

    let sun_x = -0.55f32;
    let sun_y = 0.65f32;
    let sun_z = -0.52f32;

    for py in 0..h {
        let ny = 1.0 - 2.0 * ((py as f64 + 0.5) / h as f64);
        for px in 0..w {
            let nx = 2.0 * ((px as f64 + 0.5) / w as f64) - 1.0;

            let mut dx = fx + nx * tan_half_x * rx + ny * tan_half_y * ux;
            let mut dy = fy + nx * tan_half_x * ry + ny * tan_half_y * uy;
            let mut dz = fz + nx * tan_half_x * rz + ny * tan_half_y * uz;
            let len = (dx * dx + dy * dy + dz * dz).sqrt();
            dx /= len;
            dy /= len;
            dz /= len;

            let sky_t = dy.clamp(0.0, 1.0) as f32;
            let sky_rgb = [
                172.0 * (1.0 - sky_t) + 74.0 * sky_t,
                204.0 * (1.0 - sky_t) + 128.0 * sky_t,
                238.0 * (1.0 - sky_t) + 216.0 * sky_t,
            ];

            let mut t = if is_micro { 1.5f64 } else { 4.0f64 };
            let mut hit_t = None;
            let mut prev_t = t;
            while t < max_dist {
                let wx = cam_x + dx * t;
                let wy = cam_y + dy * t;
                let wz = cam_z + dz * t;
                if let Some((vh, _, _, _)) = grid.sample_vis_h_bilinear(wx, wz) {
                    if wy <= vh as f64 {
                        let mut lo = prev_t;
                        let mut hi = t;
                        for _ in 0..7 {
                            let mid = 0.5 * (lo + hi);
                            let mx = cam_x + dx * mid;
                            let my = cam_y + dy * mid;
                            let mz = cam_z + dz * mid;
                            if let Some((mvh, _, _, _)) = grid.sample_vis_h_bilinear(mx, mz) {
                                if my <= mvh as f64 {
                                    hi = mid;
                                } else {
                                    lo = mid;
                                }
                            } else {
                                break;
                            }
                        }
                        hit_t = Some(hi);
                        break;
                    }
                } else if t > (if is_micro { 60.0 } else { 180.0 }) {
                    break;
                }
                prev_t = t;
                t += step_base + t * step_scale;
            }

            let rgb = if let Some(ht) = hit_t {
                let wx = cam_x + dx * ht;
                let wz = cam_z + dz * ht;
                if let Some((vh, _, ix, iz)) = grid.sample_vis_h_bilinear(wx, wz) {
                    let cell = &grid.cells[grid.idx(ix, iz)];
                    let sl = grid.slope_at(ix, iz);

                    let mut max_wdrop = 0.0f32;
                    if cell.is_river {
                        for (ox, oz) in [(1isize, 0isize), (-1, 0), (0, 1), (0, -1)] {
                            let jx = (ix as isize + ox).clamp(0, (grid_n - 1) as isize) as usize;
                            let jz = (iz as isize + oz).clamp(0, (grid_n - 1) as isize) as usize;
                            let nb = &grid.cells[grid.idx(jx, jz)];
                            if nb.is_river {
                                max_wdrop = max_wdrop.max((cell.water_y - nb.water_y).abs());
                            }
                        }
                    }

                    let (nx_s, ny_s, nz_s) = if cell.has_water() && max_wdrop <= 3.0 {
                        (0.0f32, 1.0f32, 0.0f32)
                    } else {
                        let xm = ix.saturating_sub(1);
                        let xp = (ix + 1).min(grid_n - 1);
                        let zm = iz.saturating_sub(1);
                        let zp = (iz + 1).min(grid_n - 1);
                        let s = grid_step as f32;
                        let dhdx = (grid.cells[grid.idx(xp, iz)].vis_h()
                            - grid.cells[grid.idx(xm, iz)].vis_h())
                            / ((xp - xm).max(1) as f32 * s);
                        let dhdz = (grid.cells[grid.idx(ix, zp)].vis_h()
                            - grid.cells[grid.idx(ix, zm)].vis_h())
                            / ((zp - zm).max(1) as f32 * s);
                        let nl = (dhdx * dhdx + dhdz * dhdz + 1.0).sqrt();
                        (-dhdx / nl, 1.0 / nl, -dhdz / nl)
                    };

                    let mut shadow = 1.0f32;
                    let mut st = if is_micro { 2.0f64 } else { 8.0f64 };
                    let max_st = if is_micro { 90.0f64 } else { 220.0f64 };
                    while st < max_st {
                        let sx = wx + sun_x as f64 * st;
                        let sy = vh as f64 + 1.2 + sun_y as f64 * st;
                        let sz = wz + sun_z as f64 * st;
                        if let Some((svh, _, _, _)) = grid.sample_vis_h_bilinear(sx, sz) {
                            if svh as f64 > sy {
                                shadow = 0.42;
                                break;
                            }
                        } else {
                            break;
                        }
                        st += if is_micro { 2.0 + st * 0.06 } else { 8.0 + st * 0.08 };
                    }

                    let ndotl = (nx_s * sun_x + ny_s * sun_y + nz_s * sun_z).clamp(0.0, 1.0);
                    let albedo = surface_albedo(cell, sl, wx as i32, wz as i32, max_wdrop);

                    let mut lit = [
                        albedo[0] * (0.30 + 0.78 * ndotl * shadow),
                        albedo[1] * (0.33 + 0.76 * ndotl * shadow),
                        albedo[2] * (0.39 + 0.70 * ndotl * shadow),
                    ];
                    if cell.has_water() && max_wdrop <= 3.0 {
                        let fresnel = (1.0 - (-dy as f32).clamp(0.0, 1.0)).powi(3) * 0.42;
                        lit[0] = lit[0] * (1.0 - fresnel) + 190.0 * fresnel;
                        lit[1] = lit[1] * (1.0 - fresnel) + 218.0 * fresnel;
                        lit[2] = lit[2] * (1.0 - fresnel) + 245.0 * fresnel;
                    }

                    let fog_start = if is_micro { 90.0f32 } else { 260.0f32 };
                    let fog_span = if is_micro { 180.0f32 } else { (max_dist as f32) - 220.0 };
                    let fog = ((ht as f32 - fog_start) / fog_span)
                        .clamp(0.0, 1.0)
                        .powf(1.45)
                        * if is_micro { 0.40 } else { 0.68 };
                    let fog_rgb = [182.0, 206.0, 232.0];
                    [
                        lit[0] * (1.0 - fog) + fog_rgb[0] * fog,
                        lit[1] * (1.0 - fog) + fog_rgb[1] * fog,
                        lit[2] * (1.0 - fog) + fog_rgb[2] * fog,
                    ]
                } else {
                    sky_rgb
                }
            } else {
                sky_rgb
            };

            let idx = (py * w + px) * 3;
            img[idx] = rgb[0].clamp(0.0, 255.0) as u8;
            img[idx + 1] = rgb[1].clamp(0.0, 255.0) as u8;
            img[idx + 2] = rgb[2].clamp(0.0, 255.0) as u8;
        }
    }

    fill_rect_alpha(&mut img, w, h, 0, 0, w, 24, [12, 16, 22], 0.78);
    let hdr = format!(
        "{} | CAM ({:.0},{:.0},{:.0}) AZ {:.0}D",
        spec.title, cam_x, cam_y, cam_z, az_deg
    );
    draw_text(&mut img, w, h, 8, 6, &hdr, [245, 248, 255], 2);

    fill_rect_alpha(&mut img, w, h, 0, h - 18, w, 18, [12, 16, 22], 0.76);
    let ftr = if is_micro {
        format!(
            "1:1 WALKING  LAP:{:.3}  HP4:{:.3}  HP16:{:.3}  HF/MF:{:.2}  B:{:.2}",
            m.micro_laplacian_rms,
            m.micro_hp4_rms,
            m.micro_hp16_rms,
            m.psd_hf_ratio,
            m.psd_spectral_slope
        )
    } else if matches!(spec.group, RegionGroup::Feature4) {
        format!(
            "H:{:.0}..{:.0}M  STEPS:{}  WET:{:.2}%  CLIFF:{:.1}%  PERCH:{}+{}",
            m.h_min,
            m.h_max,
            m.feat_lake_steps,
            m.feat_wetland_water_pct,
            m.feat_arid_cliff_frac * 100.0,
            m.perched_cells,
            m.feat_lake_perched
        )
    } else if matches!(spec.group, RegionGroup::Lowland2) {
        format!(
            "H:{:.0}..{:.0}M  PONDS:{} ({:.2}%)  CIRC:{:.2}  LAKES:{}  GRASS:{:.0}%",
            m.h_min,
            m.h_max,
            m.small_pond_count,
            m.pond_area_pct,
            m.mean_circularity,
            m.large_lake_count,
            m.grass_frac * 100.0
        )
    } else {
        format!(
            "H:{:.0}..{:.0}M  S95:{:.2}  RSTR:{:.2}  WDROP:{:.1}M  DH:{:+.1}..{:+.1}",
            m.h_min, m.h_max, m.slope_p95, m.river_straightness, m.max_water_drop, m.dh_min, m.dh_max
        )
    };
    draw_text(&mut img, w, h, 8, h - 13, &ftr, [235, 240, 250], 1);

    img
}
