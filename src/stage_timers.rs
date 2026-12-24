// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ethan Poag.
//! Feature-gated (`stage-timers`) lock-free per-function terrain timers for calibration.
//!
//! When the `stage-timers` Cargo feature is disabled (the default), every timing hook
//! compiles to a zero-sized no-op with zero runtime overhead and no static counter storage.
//!
//! When enabled, each [`Stage`] accumulates elapsed nanoseconds and call counts into a
//! cache-line-aligned pair of `AtomicU64` counters using `Ordering::Relaxed`, and
//! [`snapshot`] returns a point-in-time view that callers (such as Pumpkin's `bake_bench`)
//! can inspect or print via `Display`.

use std::fmt;

#[cfg(feature = "stage-timers")]
use std::sync::atomic::{AtomicU64, Ordering};
#[cfg(feature = "stage-timers")]
use std::time::Instant;

/// Terrain and worldgen stages tracked by [`snapshot`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(usize)]
pub enum Stage {
    /// `KeenisChunkPlan::populate` (batched hydro + final heights + karst prep).
    PlanPopulate = 0,
    /// `KeenisChunkPlan::ensure_geom` (two-scale slope/aspect/curvature + pre-hydro heights).
    EnsureGeom = 1,
    /// `KeenisSurface::model_tops_fast` (24×24 natural cells + 3×3 river plans).
    ModelTopsFast = 2,
    /// `RiverShaper::plan` cache hit (warm).
    RiverPlanWarm = 3,
    /// `RiverShaper::plan` cache miss (cold).
    RiverPlanCold = 4,
    /// `Islands::chunk` and `Islands::chunk_columns` chunk-level queries.
    IslandsChunk = 5,
    /// `Islands::column` single-column queries.
    IslandsColumn = 6,
    /// `Islands::write_chunk` chunk block emission.
    IslandsWriteChunk = 7,
    /// `KeenisSurface::fill_strata_states` / `fill_strata_states_in` strata fills.
    StrataFill = 8,
    /// `KeenisField::build_world_tile` macro world-space tile builds.
    MacroWorldTile = 9,
    /// `KeenisField::build_shape_tile` macro shape-space tile builds.
    MacroShapeTile = 10,
    /// `KeenisErosion::compute_meso_tile` Stage 1 CNN meso tile builds.
    CnnMesoTile = 11,
    /// `KeenisErosion::compute_fine_tile` Stage 1+2 CNN fine tile builds.
    CnnFineTile = 12,
    /// `KeenisErosion::compute_qhydro_tile` 32×32 quart hydro tile builds.
    QhydroTile = 13,
    /// `KeenisErosion::compute_final_height_tile` 64×64 final-height tile builds.
    FinalHeightTile = 14,
}

impl Stage {
    /// Total number of tracked stages.
    pub const COUNT: usize = 15;

    /// All stages in enum order.
    pub const ALL: [Self; Self::COUNT] = [
        Self::PlanPopulate,
        Self::EnsureGeom,
        Self::ModelTopsFast,
        Self::RiverPlanWarm,
        Self::RiverPlanCold,
        Self::IslandsChunk,
        Self::IslandsColumn,
        Self::IslandsWriteChunk,
        Self::StrataFill,
        Self::MacroWorldTile,
        Self::MacroShapeTile,
        Self::CnnMesoTile,
        Self::CnnFineTile,
        Self::QhydroTile,
        Self::FinalHeightTile,
    ];

    /// Stable human-readable label for this stage.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::PlanPopulate => "plan_populate",
            Self::EnsureGeom => "ensure_geom",
            Self::ModelTopsFast => "model_tops_fast",
            Self::RiverPlanWarm => "river_plan_warm",
            Self::RiverPlanCold => "river_plan_cold",
            Self::IslandsChunk => "islands_chunk",
            Self::IslandsColumn => "islands_column",
            Self::IslandsWriteChunk => "islands_write_chunk",
            Self::StrataFill => "strata_fill",
            Self::MacroWorldTile => "macro_world_tile",
            Self::MacroShapeTile => "macro_shape_tile",
            Self::CnnMesoTile => "cnn_meso_tile",
            Self::CnnFineTile => "cnn_fine_tile",
            Self::QhydroTile => "qhydro_tile",
            Self::FinalHeightTile => "final_height_tile",
        }
    }
}

/// Accumulated timing sample for a single [`Stage`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StageSample {
    /// Stage identifier.
    pub stage: Stage,
    /// Stable human-readable stage name.
    pub name: &'static str,
    /// Total accumulated elapsed nanoseconds across all threads.
    pub total_ns: u64,
    /// Total number of recorded calls across all threads.
    pub count: u64,
}

impl StageSample {
    /// Total accumulated elapsed milliseconds.
    #[must_use]
    pub fn total_ms(&self) -> f64 {
        self.total_ns as f64 / 1_000_000.0
    }

    /// Mean elapsed microseconds per call (`0.0` when `count == 0`).
    #[must_use]
    pub fn mean_us(&self) -> f64 {
        if self.count == 0 {
            0.0
        } else {
            (self.total_ns as f64 / self.count as f64) / 1_000.0
        }
    }
}

/// Point-in-time snapshot of all stage timer accumulators.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Snapshot {
    /// Samples in [`Stage::ALL`] order.
    pub stages: [StageSample; Stage::COUNT],
}

impl Snapshot {
    /// Returns the sample for `stage`.
    #[must_use]
    pub const fn get(&self, stage: Stage) -> StageSample {
        self.stages[stage as usize]
    }
}

impl fmt::Display for Snapshot {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(
            f,
            "{:<20} {:>10} {:>12} {:>12}",
            "stage", "calls", "total_ms", "mean_us"
        )?;
        for s in &self.stages {
            writeln!(
                f,
                "{:<20} {:>10} {:>12.3} {:>12.3}",
                s.name,
                s.count,
                s.total_ms(),
                s.mean_us()
            )?;
        }
        Ok(())
    }
}

/// Returns `true` when the `stage-timers` Cargo feature is enabled.
#[must_use]
pub const fn is_enabled() -> bool {
    cfg!(feature = "stage-timers")
}

#[cfg(feature = "stage-timers")]
#[repr(align(64))]
struct StageCounter {
    total_ns: AtomicU64,
    count: AtomicU64,
}

#[cfg(feature = "stage-timers")]
impl StageCounter {
    const fn new() -> Self {
        Self {
            total_ns: AtomicU64::new(0),
            count: AtomicU64::new(0),
        }
    }
}

#[cfg(feature = "stage-timers")]
static COUNTERS: [StageCounter; Stage::COUNT] = [const { StageCounter::new() }; Stage::COUNT];

/// Records a single elapsed duration (in nanoseconds) for `stage`.
#[inline]
pub fn record(stage: Stage, elapsed_ns: u64) {
    #[cfg(feature = "stage-timers")]
    {
        let c = &COUNTERS[stage as usize];
        c.total_ns.fetch_add(elapsed_ns, Ordering::Relaxed);
        c.count.fetch_add(1, Ordering::Relaxed);
    }
    #[cfg(not(feature = "stage-timers"))]
    {
        let _ = (stage, elapsed_ns);
    }
}

/// Captures a lock-free point-in-time [`Snapshot`] of all stage accumulators.
///
/// When `stage-timers` is disabled, all `total_ns` and `count` fields are `0`.
#[must_use]
pub fn snapshot() -> Snapshot {
    let stages = std::array::from_fn(|i| {
        let stage = Stage::ALL[i];
        #[cfg(feature = "stage-timers")]
        let (total_ns, count) = {
            let c = &COUNTERS[i];
            (
                c.total_ns.load(Ordering::Relaxed),
                c.count.load(Ordering::Relaxed),
            )
        };
        #[cfg(not(feature = "stage-timers"))]
        let (total_ns, count) = (0, 0);
        StageSample {
            stage,
            name: stage.name(),
            total_ns,
            count,
        }
    });
    Snapshot { stages }
}

/// Resets all stage accumulators to zero.
pub fn reset() {
    #[cfg(feature = "stage-timers")]
    for c in &COUNTERS {
        c.total_ns.store(0, Ordering::Relaxed);
        c.count.store(0, Ordering::Relaxed);
    }
}

/// RAII scope guard that records elapsed time to a [`Stage`] on drop.
///
/// Zero-sized with no `Drop` implementation when `stage-timers` is disabled.
#[cfg(feature = "stage-timers")]
pub struct ScopeGuard {
    stage: Stage,
    start: Instant,
}

#[cfg(feature = "stage-timers")]
impl Drop for ScopeGuard {
    #[inline]
    fn drop(&mut self) {
        let ns = self.start.elapsed().as_nanos().min(u128::from(u64::MAX)) as u64;
        record(self.stage, ns);
    }
}

/// Starts a [`ScopeGuard`] for `stage`.
#[cfg(feature = "stage-timers")]
#[inline]
#[must_use]
pub fn scope(stage: Stage) -> ScopeGuard {
    ScopeGuard {
        stage,
        start: Instant::now(),
    }
}

/// Zero-sized no-op scope guard when `stage-timers` is disabled.
#[cfg(not(feature = "stage-timers"))]
pub struct ScopeGuard;

/// No-op scope guard constructor when `stage-timers` is disabled.
#[cfg(not(feature = "stage-timers"))]
#[inline]
#[must_use]
pub const fn scope(_stage: Stage) -> ScopeGuard {
    ScopeGuard
}

/// Manual timer for paths where the target [`Stage`] is decided after entry
/// (e.g. cache warm vs cold).
#[cfg(feature = "stage-timers")]
pub struct Timer {
    start: Instant,
}

#[cfg(feature = "stage-timers")]
impl Timer {
    /// Captures the start timestamp.
    #[inline]
    #[must_use]
    pub fn start() -> Self {
        Self {
            start: Instant::now(),
        }
    }

    /// Stops the timer and records elapsed nanoseconds to `stage`.
    #[inline]
    pub fn finish(self, stage: Stage) {
        let ns = self.start.elapsed().as_nanos().min(u128::from(u64::MAX)) as u64;
        record(stage, ns);
    }
}

/// Zero-sized no-op manual timer when `stage-timers` is disabled.
#[cfg(not(feature = "stage-timers"))]
pub struct Timer;

#[cfg(not(feature = "stage-timers"))]
impl Timer {
    /// No-op start when `stage-timers` is disabled.
    #[inline]
    #[must_use]
    pub const fn start() -> Self {
        Self
    }

    /// No-op finish when `stage-timers` is disabled.
    #[inline]
    pub const fn finish(self, _stage: Stage) {}
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn snapshot_and_display_work() {
        let _guard = scope(Stage::PlanPopulate);
        let timer = Timer::start();
        timer.finish(Stage::RiverPlanWarm);
        let snap = snapshot();
        let text = format!("{snap}");
        assert!(text.contains("plan_populate"));
        assert!(text.contains("river_plan_warm"));
        if is_enabled() {
            assert!(snap.get(Stage::RiverPlanWarm).count >= 1);
        } else {
            assert_eq!(snap.get(Stage::RiverPlanWarm).count, 0);
            assert_eq!(snap.get(Stage::RiverPlanWarm).total_ns, 0);
        }
    }
}
