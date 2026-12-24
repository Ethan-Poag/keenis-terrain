// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ethan Poag.
//! Top-block class and a coarse biome for a [`Column`], for far-terrain drawing.
//!
//! APPROXIMATION. The height comes from the exact field, but what covers it does not: on the
//! server, biomes also use vanilla temperature/vegetation noise, `keenis:snow_line`,
//! `keenis:snow_patch` and `keenis:roughness`, all keyed from the world seed. Shipping those
//! would leak the seed, so the client guesses from the field's own outputs (continents,
//! erosion, mountain, coast, height) with fixed thresholds. Far terrain therefore matches the
//! server in shape but not exactly in colour or snow line. Real chunks always win where the
//! server sent them.
//!
//! This module also re-exports the shared snow, freeze and jitter items under the `surface::`
//! path the client has always used.

#![allow(clippy::cast_possible_truncation)]

use crate::field::{Column, SEA_LEVEL};

pub use crate::dither::{
    JITTER_FINE_SCALE, JITTER_MAX, JITTER_WANDER_OFFSET, JITTER_WANDER_SCALE,
    JITTER_WANDER_WAVELENGTH, height_threshold_jitter, jittered_threshold, value_dither,
};
pub use crate::freeze::{FREEZE_FULL, FREEZE_START, freeze_coverage, freeze_ramp};
pub use crate::snow_band::{
    ASPECT_SNOWLINE_SHIFT, ASPECT_STEEP_BONUS, GULLY_CURV_CAP, GULLY_SNOW_SHIFT, GULLY_STEEP_BONUS,
    RIDGE_CURV_BARE, RIDGE_CURV_START, RIDGE_SCOUR_SHIFT, SNOW_FULL, SNOW_GENTLE_SLOPE, SNOW_LINE,
    SNOWLINE_NOISE_AMP, STEEP_HIGH_Y, STEEP_SLOPE, STEEP_SLOPE_HIGH, STEEP_SLOPE_MAX, TerrainGeom,
    eroded_geom, eroded_slope, field_geom, final_geom, final_slope, height_geom, slope,
    snow_coverage, snow_coverage_at, snow_coverage_geom, steep_limit_at,
};
pub use crate::snow_tiers::cell_snows;

/// Height below which moderately steep slopes (`<= STEEP_SLOPE`) keep green cover (`ROCK_LOW`).
pub const ROCK_LOW: f32 = 700.0;
/// Height above which rock strata replace grass by slope (`gen_terrain_pack.py` `rock_from`).
pub const ROCK_FROM: f32 = 260.0;

/// Seed-independent world-space dither at block (`x`, `z`), uniform on 0..=1.
///
/// The normal CDF of the six-tier sum ([`crate::snow_tiers`]), sampled at the block centre.
/// `coverage > snow_dither` is the width-1 case of [`cell_snows`].
#[must_use]
#[inline]
pub fn snow_dither(x: i32, z: i32) -> f32 {
    crate::snow_tiers::snow_threshold(x, z)
}

/// Whether alpine snow covers (`x`, `z`) after dithering [`snow_coverage`].
#[must_use]
#[inline]
pub fn snows(height: f32, slope: f32, x: i32, z: i32) -> bool {
    snow_coverage(height, slope) > snow_dither(x, z)
}

/// What covers the top of a column.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TopBlock {
    /// Sea floor under water (sand/gravel-like); the water surface is separate.
    SeaFloor,
    Sand,
    Grass,
    Stone,
    Snow,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum BiomeKind {
    Ocean,
    Beach,
    Plains,
    Forest,
    Mountain,
    SnowyPeaks,
}

impl BiomeKind {
    /// The vanilla biome this stands in for.
    #[must_use]
    pub const fn vanilla_name(self) -> &'static str {
        match self {
            Self::Ocean => "minecraft:ocean",
            Self::Beach => "minecraft:beach",
            Self::Plains => "minecraft:plains",
            Self::Forest => "minecraft:forest",
            Self::Mountain => "minecraft:windswept_hills",
            Self::SnowyPeaks => "minecraft:snowy_slopes",
        }
    }

    /// Rough map colour (RGB) for a debug view.
    #[must_use]
    pub const fn color(self) -> [u8; 3] {
        match self {
            Self::Ocean => [32, 64, 160],
            Self::Beach => [222, 208, 150],
            Self::Plains => [141, 179, 96],
            Self::Forest => [89, 140, 60],
            Self::Mountain => [120, 120, 120],
            Self::SnowyPeaks => [240, 245, 250],
        }
    }
}

/// The far-terrain view of one column.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Top {
    /// Highest solid block.
    pub height: i32,
    pub block: TopBlock,
    /// Water surface block y (sea level) when the solid top is below it.
    pub water: Option<i32>,
    pub biome: BiomeKind,
}

/// Classify a column. `slope` is the largest height difference to a neighbour per block
/// (use [`slope`]); pass 0.0 when unknown.
#[must_use]
pub fn classify(c: &Column, slope: f32, x: i32, z: i32) -> Top {
    let height = c.height.floor() as i32;
    let sea = SEA_LEVEL as i32;
    if c.height < SEA_LEVEL as f32 {
        return Top {
            height,
            block: TopBlock::SeaFloor,
            water: Some(sea),
            biome: BiomeKind::Ocean,
        };
    }
    // Coverage 0.5 is the old midpoint step (gentle 1340, and 1500 as the slope steepens).
    if snow_coverage(c.height, slope) >= 0.5 {
        return Top {
            height,
            block: TopBlock::Snow,
            water: None,
            biome: BiomeKind::SnowyPeaks,
        };
    }
    let (block, biome) = ground_class(c, slope, x, z);
    Top {
        height,
        block,
        water: None,
        biome,
    }
}

/// The non-snow cover and 6-kind biome: rock strata or grass/forest. Snow is applied by
/// [`classify`] (threshold 0.5) or by the client's dithered coverage. The rock heights move by
/// [`height_threshold_jitter`] at block (`x`, `z`), like the server's `y_above` rules.
#[must_use]
pub fn ground_class(c: &Column, slope: f32, x: i32, z: i32) -> (TopBlock, BiomeKind) {
    if slope >= STEEP_SLOPE {
        let jitter = height_threshold_jitter(x, z);
        let rock_low = ROCK_LOW + jitter;
        let rock_from = ROCK_FROM + jitter;
        if c.height >= rock_low
            || (c.height >= rock_from && slope > STEEP_SLOPE)
            || (c.height < rock_from && slope > 1.5)
        {
            return (TopBlock::Stone, BiomeKind::Mountain);
        }
    }
    // Forest on gentle, non-mountain, inland ground; plains elsewhere. Erosion is the field's
    // own "flatness" input, so low erosion (rugged) reads as forest cover on hills.
    let biome = if c.mountain > 0.35 || c.erosion < -0.1 {
        BiomeKind::Forest
    } else {
        BiomeKind::Plains
    };
    (TopBlock::Grass, biome)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn col(height: f32) -> Column {
        Column {
            height,
            ..Column::default()
        }
    }

    #[test]
    fn below_sea_is_water_at_63() {
        let t = classify(&col(40.2), 0.0, 0, 0);
        assert_eq!(
            (t.height, t.water, t.biome),
            (40, Some(63), BiomeKind::Ocean)
        );
    }

    #[test]
    fn snow_rock_grass_beach() {
        // Below alpine snowline (e.g. y=300..1200): grass on gentle slopes, stone on steep faces.
        assert_eq!(classify(&col(300.0), 0.1, 0, 0).block, TopBlock::Grass);
        assert_eq!(classify(&col(900.0), 0.8, 0, 0).block, TopBlock::Stone);
        // Above snowline: snow on gentle slopes, bare rock on steep cliffs even above 1500.
        // classify thresholds the ramp at 0.5 (the old midpoint step).
        assert_eq!(classify(&col(1350.0), 0.25, 0, 0).block, TopBlock::Snow);
        assert_eq!(classify(&col(1350.0), 0.6, 0, 0).block, TopBlock::Grass);
        assert_eq!(classify(&col(1600.0), 0.6, 0, 0).block, TopBlock::Snow);
        assert_eq!(classify(&col(1600.0), 1.05, 0, 0).block, TopBlock::Stone);
        // The ramp itself: gentle slopes go 0 at 1180, 0.5 at 1340, 1 at 1500.
        assert_eq!(snow_coverage(1180.0, 0.25), 0.0);
        assert!((snow_coverage(1340.0, 0.25) - 0.5).abs() < 1e-5);
        assert_eq!(snow_coverage(1500.0, 0.25), 1.0);
        assert_eq!(snow_coverage(1179.0, 0.25), 0.0);
        assert_eq!(snow_coverage(1600.0, 1.05), 0.0);
        // Freeze temperature ramp: 0 at 0.25, 1 at 0.05, 0.5 at the old 0.15 threshold.
        assert_eq!(freeze_coverage(0.25, 0.25), 0.0);
        assert!((freeze_coverage(0.15, 0.25) - 0.5).abs() < 1e-5);
        assert_eq!(freeze_coverage(0.05, 0.25), 1.0);
        assert_eq!(freeze_coverage(0.7, 0.25), 0.0);
        // Dither is deterministic, in 0..=1, and a function of world (x, z), not a cell hash.
        let d = snow_dither(1000, -2000);
        assert!((0.0..=1.0).contains(&d));
        assert_eq!(snow_dither(1000, -2000), d);
        assert_ne!(snow_dither(1000, -2000), snow_dither(1016, -2000));
        // Lowlands: sheer cliffs rock, gentle grass, and grassy coasts stay grass unless
        // climate says beach.
        assert_eq!(classify(&col(120.0), 2.0, 0, 0).block, TopBlock::Stone);
        assert_eq!(classify(&col(120.0), 1.0, 0, 0).block, TopBlock::Grass);
        assert_eq!(classify(&col(120.0), 0.1, 0, 0).block, TopBlock::Grass);
        let coast = Column {
            coast: 1.0,
            height: 64.0,
            ..Column::default()
        };
        assert_eq!(classify(&coast, 0.0, 0, 0).block, TopBlock::Grass);
    }

    #[test]
    fn snows_is_the_width_one_case_of_cell_snows() {
        for &(x, z) in &[(1000, -2000), (0, 0), (953, 339), (-1, -1)] {
            for h in [1100.0f32, 1250.0, 1340.0, 1450.0, 1600.0] {
                assert_eq!(
                    snows(h, 0.2, x, z),
                    cell_snows(snow_coverage(h, 0.2), x, z, 1)
                );
            }
        }
    }

    #[test]
    fn rock_line_wanders_with_the_jitter() {
        // A steep face just around ROCK_FROM is rock on one side of the jittered line and
        // green on the other.
        let steep = STEEP_SLOPE + 0.1;
        let (x, z) = (953, 339);
        let line = jittered_threshold(ROCK_FROM, x, z);
        assert_eq!(
            ground_class(&col(line + 0.5), steep, x, z).0,
            TopBlock::Stone
        );
        assert_eq!(ground_class(&col(line - 0.5), 1.0, x, z).0, TopBlock::Grass);
        assert_eq!(
            ground_class(&col(line - 0.5), steep, x, z).0,
            TopBlock::Grass
        );
    }
}
