#![cfg_attr(test, allow(clippy::unwrap_used, clippy::expect_used, clippy::panic))]
//! Keenis world generation.
//!
//! This crate must not depend on any Pumpkin crate (`pumpkin-*`). Its dependencies
//! are limited to `keenis-terrain` and `rustc-hash`, so it can be built and tested
//! on its own and later reused outside the Pumpkin workspace.

pub mod host;
pub mod islands;
pub mod mouth;
pub mod plan;
pub mod river_carve;
pub mod river_water;
pub mod rivers;
pub mod surface;

pub use keenis_terrain::stage_timers;

/// Sea level of the field: hydro water is at or above it, columns below it are sea.
pub const SEA_TOP: i32 = 62;

/// Seed of the coastal/delta mark noise.
pub const RC2_SEED: u64 = 0x5243_325f_5249_5645;

/// Smooth Hermite ramp from 0 at `e0` to 1 at `e1`, clamped outside.
#[must_use]
pub fn smoothstep(e0: f64, e1: f64, x: f64) -> f64 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}
