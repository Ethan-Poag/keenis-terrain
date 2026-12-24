//! Golden stage-digest oracle for `keenis-worldgen` + `keenis-terrain` (captured at `768e4ba`).
//!
//! Exercises 200 fixed chunks for seed `42069` (spawn area plus searched floating-island, river,
//! delta, and alpine chunks) and asserts FNV-1a 64-bit digests for every terrain/worldgen stage
//! so exact-output performance refactors remain 0-ULP bit-identical.

#![allow(
    clippy::print_stdout,
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_lossless
)]

mod common;

use std::sync::Arc;
use std::time::Instant;

use keenis_worldgen::islands::Islands;
use keenis_worldgen::plan::{KeenisChunkPlan, TOPS_MARGIN};
use keenis_worldgen::rivers::Mark;
use keenis_worldgen::surface::KeenisSurface;

use common::{Fnv64, MIN_Y, MockChunk, MockPalette, StubNoise3};

const SEED: u64 = 42069;

// Golden FNV-1a 64-bit stage digests captured at commit 768e4ba.
const EXPECTED_POP_FINAL_H: u64 = 0x4e09_fffe_928e_137d;
const EXPECTED_POP_HYDRO: u64 = 0xf718_a286_d7ec_f6ff;
const EXPECTED_POP_KARST: u64 = 0xd02c_0412_46d5_3e5c;
const EXPECTED_ENSURE_GEOM: u64 = 0xc5df_aea7_4469_6a48;
const EXPECTED_MODEL_TOPS: u64 = 0xe5ea_d589_822a_ce58;
const EXPECTED_RIVER_PLAN: u64 = 0x403c_9ed1_be31_021d;
const EXPECTED_ISLANDS_COL: u64 = 0x9a74_1200_54c5_f40a;
const EXPECTED_ISLANDS_WRITE: u64 = 0xef10_a0b2_de56_1d60;
const EXPECTED_STRATA_VEIN: u64 = 0xe574_2119_d1ed_a878;
const EXPECTED_FIELD_SAMPLE: u64 = 0x0aba_c85f_0728_0ead;

/// Fixed 200-chunk oracle corpus for seed `42069`:
/// - 49 spawn chunks (`-3..=3` x `-3..=3`)
/// - 40 floating-island chunks (across 6 clusters, all writing blocks)
/// - 40 river/gorge chunks (all with active river plans)
/// - 35 delta/estuary chunks (across 5 delta mouths, with raised lobes / coastal marks)
/// - 36 alpine snow/cliff chunks (across 4 alpine ranges)
const ORACLE_CHUNKS: [(i32, i32); 200] = [
    // Spawn area (7x7 = 49)
    (-3, -3), (-2, -3), (-1, -3), (0, -3), (1, -3), (2, -3), (3, -3),
    (-3, -2), (-2, -2), (-1, -2), (0, -2), (1, -2), (2, -2), (3, -2),
    (-3, -1), (-2, -1), (-1, -1), (0, -1), (1, -1), (2, -1), (3, -1),
    (-3,  0), (-2,  0), (-1,  0), (0,  0), (1,  0), (2,  0), (3,  0),
    (-3,  1), (-2,  1), (-1,  1), (0,  1), (1,  1), (2,  1), (3,  1),
    (-3,  2), (-2,  2), (-1,  2), (0,  2), (1,  2), (2,  2), (3,  2),
    (-3,  3), (-2,  3), (-1,  3), (0,  3), (1,  3), (2,  3), (3,  3),
    // Searched floating-island chunks (40)
    (33, -50), (34, -50), (35, -50), (36, -50), (37, -50),
    (40, -50), (41, -50), (42, -50), (39, -49), (40, -49),
    (36, -52), (37, -52), (34, -51), (35, -51), (36, -51),
    (48, -58), (49, -58), (50, -58), (46, -57), (48, -57),
    (57, -58), (58, -58), (57, -57), (58, -57), (60, -57),
    (48, -61), (49, -61), (50, -61), (51, -61), (48, -60),
    (-81, -82), (-82, -79), (-81, -79), (-82, -78), (-81, -78),
    (-13, -76), (-12, -76), (-10, -76), (-14, -75), (-13, -75),
    // Searched river/gorge chunks (40)
    (-211, 483), (-210, 483), (-209, 483), (-208, 483), (-207, 483), (-206, 483), (-205, 483),
    (-210, 484), (-209, 484), (-208, 484), (-207, 484), (-206, 484), (-205, 484),
    (-211, 485), (-210, 485), (-209, 485), (-208, 485), (-207, 485), (-206, 485), (-205, 485),
    (-211, 486), (-210, 486), (-209, 486), (-208, 486), (-207, 486), (-206, 486), (-205, 486),
    (-211, 487), (-210, 487), (-209, 487), (-208, 487), (-207, 487), (-206, 487), (-205, 487),
    (-211, 488), (-210, 488), (-209, 488), (-208, 488), (-207, 488), (-206, 488),
    // Searched delta/estuary chunks (35)
    (38, -10), (39, -10), (40, -10), (41, -10), (42, -10), (38, -9), (39, -9), (40, -9),
    (-41, 6), (-40, 6), (-42, 7), (-41, 7), (-40, 7), (-39, 7), (-38, 7), (-42, 8),
    (48, -25), (49, -25), (50, -25), (46, -24), (47, -24), (48, -24), (49, -24), (50, -24),
    (-138, -18), (-137, -18), (-136, -18), (-135, -18), (-134, -18), (-138, -17), (-137, -17), (-136, -17),
    (-154, -18), (-153, -18), (-152, -18),
    // Searched alpine chunks (36)
    (150, 150), (151, 150), (152, 150), (153, 150), (154, 150), (150, 151), (151, 151), (152, 151), (153, 151),
    (22, 150), (23, 150), (24, 150), (25, 150), (26, 150), (22, 151), (23, 151), (24, 151), (25, 151),
    (14, 150), (15, 150), (16, 150), (17, 150), (18, 150), (14, 151), (15, 151), (16, 151), (17, 151),
    (6, 150), (7, 150), (8, 150), (9, 150), (10, 150), (6, 151), (7, 151), (8, 151), (9, 151),
];

fn hash_opt_i32(h: &mut Fnv64, v: Option<i32>) {
    match v {
        None => h.u8(0),
        Some(x) => {
            h.u8(1);
            h.i32(x);
        }
    }
}

#[test]
fn golden_stage_digests() {
    keenis_terrain::stage_timers::reset();
    let t0 = Instant::now();
    let roughness = Arc::new(StubNoise3::new(SEED));
    let surface = KeenisSurface::new(SEED, roughness);
    let islands = Islands::new(SEED);
    let shaper = surface.shaper();
    let field = surface.field();

    let mut h_pop_final_h = Fnv64::new();
    let mut h_pop_hydro = Fnv64::new();
    let mut h_pop_karst = Fnv64::new();
    let mut h_ensure_geom = Fnv64::new();
    let mut h_model_tops = Fnv64::new();
    let mut h_river_plan = Fnv64::new();
    let mut h_islands_col = Fnv64::new();
    let mut h_islands_write = Fnv64::new();
    let mut h_strata_vein = Fnv64::new();
    let mut h_strata_fill = Fnv64::new();
    let mut strata_per_block = Vec::new();
    let mut strata_fill = Vec::new();
    let mut h_field_sample = Fnv64::new();

    let mut mock_chunk = MockChunk::new(0, 0);

    let mut n_karst_cols = 0usize;
    let mut n_alpine_chunks = 0usize;
    let mut n_river_chunks = 0usize;
    let mut n_delta_raised = 0usize;
    let mut n_island_cols = 0usize;
    let mut n_island_written = 0usize;
    let mut n_strata_evals = 0u64;

    for &(cx, cz) in &ORACLE_CHUNKS {
        let start_x = cx * 16;
        let start_z = cz * 16;

        // 1. KeenisChunkPlan::populate (final_h, hydro bits, karst cols)
        let mut plan = KeenisChunkPlan::acquire_and_populate(cx, cz, &surface);
        h_pop_final_h.f32(plan.min_final_h);
        h_pop_final_h.f32(plan.max_final_h);
        h_pop_final_h.bool(plan.any_alpine_snow);
        if plan.any_alpine_snow {
            n_alpine_chunks += 1;
        }
        for &fh in &plan.final_h {
            h_pop_final_h.f32(fh);
        }

        for hc in &plan.hydro {
            for w in hc.to_bits() {
                h_pop_hydro.u32(w);
            }
            h_pop_hydro.f32(hc.river_bend_lat);
            h_pop_hydro.f32(hc.braid_activity);
            h_pop_hydro.bool(hc.is_waterfall_lip);
        }

        h_pop_karst.i32(plan.karst_y_min);
        h_pop_karst.i32(plan.karst_y_max);
        for lz in 0..16usize {
            for lx in 0..16usize {
                let idx = lz * 16 + lx;
                match plan.karst_cols[idx] {
                    None => h_pop_karst.u8(0),
                    Some((ctx, y_lo, y_hi)) => {
                        n_karst_cols += 1;
                        h_pop_karst.u8(1);
                        h_pop_karst.f32(ctx.height);
                        h_pop_karst.f32(ctx.mountain);
                        h_pop_karst.f32(ctx.coast);
                        h_pop_karst.f32(ctx.slope);
                        h_pop_karst.f32(ctx.water_safety);
                        h_pop_karst.i32(y_lo);
                        h_pop_karst.i32(y_hi);
                        match plan.karst_prep(lx, lz) {
                            None => h_pop_karst.u8(0),
                            Some(prep) => {
                                h_pop_karst.u8(1);
                                h_pop_karst.f32(prep.density_delta_3d(y_lo));
                                h_pop_karst.f32(prep.density_delta_3d(y_lo + (y_hi - y_lo) / 2));
                                h_pop_karst.f32(prep.density_delta_3d(y_hi));
                            }
                        }
                    }
                }
            }
        }

        // 2. ensure_geom geoms
        plan.ensure_geom(&surface);
        for lz in 0..16usize {
            for lx in 0..16usize {
                let g = plan.geom[lz * 16 + lx];
                h_ensure_geom.f32(g.slope);
                h_ensure_geom.f32(g.aspect);
                h_ensure_geom.f32(g.curvature);
                h_ensure_geom.f32(plan.field_height(&surface, lx, lz));
            }
        }

        // 3. RiverShaper plan columns
        let rplan = shaper.plan(cx, cz);
        if rplan.has_any() {
            n_river_chunks += 1;
        }
        h_river_plan.bool(rplan.any_column);
        h_river_plan.u128(rplan.waterfall_lip_mask[0]);
        h_river_plan.u128(rplan.waterfall_lip_mask[1]);
        h_river_plan.u32(rplan.plunge_notches.len() as u32);
        for &(idx, y_lo, y_hi) in &rplan.plunge_notches {
            h_river_plan.u8(idx);
            h_river_plan.i32(y_lo);
            h_river_plan.i32(y_hi);
        }
        for col_opt in &rplan.cols {
            match col_opt {
                None => h_river_plan.u8(0),
                Some(col) => {
                    h_river_plan.u8(1);
                    h_river_plan.i32(col.bed);
                    hash_opt_i32(&mut h_river_plan, col.water_top);
                    hash_opt_i32(&mut h_river_plan, col.top);
                    h_river_plan.u32(col.film.len() as u32);
                    for cell in &col.film {
                        h_river_plan.i32(cell.y);
                        h_river_plan.u8(cell.amount);
                        h_river_plan.bool(cell.falling);
                    }
                    h_river_plan.bool(col.touched);
                    h_river_plan.i32(col.cut);
                    hash_opt_i32(&mut h_river_plan, col.natural);
                    hash_opt_i32(&mut h_river_plan, col.lo);
                    h_river_plan.u8(match col.mark {
                        None => 0,
                        Some(Mark::Sand) => 1,
                        Some(Mark::Gravel) => 2,
                    });
                    h_river_plan.bool(col.raised);
                    if col.raised {
                        n_delta_raised += 1;
                    }
                }
            }
        }

        // 4. model_tops_fast
        let tops = surface.model_tops_fast(cx, cz, Some(&rplan));
        for row in &tops {
            for &top in row {
                h_model_tops.i32(top);
            }
        }

        // 5. Islands::column
        for lz in 0..16i32 {
            for lx in 0..16i32 {
                match islands.column(start_x + lx, start_z + lz) {
                    None => h_islands_col.u8(0),
                    Some(c) => {
                        n_island_cols += 1;
                        h_islands_col.u8(1);
                        h_islands_col.i32(c.top);
                        h_islands_col.i32(c.bottom);
                        h_islands_col.u8(c.style as u8);
                        hash_opt_i32(&mut h_islands_col, c.water_top);
                        h_islands_col.bool(c.fall);
                    }
                }
            }
        }

        // 6. Islands::write_chunk
        mock_chunk.reset(cx, cz);
        let wrote = islands.write_chunk(&mut mock_chunk, &MockPalette);
        h_islands_write.bool(wrote);
        if wrote {
            n_island_written += 1;
            for &id in mock_chunk.data() {
                h_islands_write.u16(id);
            }
        }

        // 7. strata + vein states for every y in [min_y, top]; the column fill paths
        //    (per-column and chunk-lattice) must reproduce the per-block states exactly.
        let max_top = (0..16usize)
            .flat_map(|lz| (0..16usize).map(move |lx| (lz, lx)))
            .map(|(lz, lx)| tops[lz + TOPS_MARGIN][lx + TOPS_MARGIN])
            .max()
            .unwrap_or(MIN_Y);
        let mut lattice = surface.strata_lattice(start_x, start_z, MIN_Y, max_top);
        for lz in 0..16usize {
            let wz = start_z + lz as i32;
            for lx in 0..16usize {
                let wx = start_x + lx as i32;
                let top = tops[lz + TOPS_MARGIN][lx + TOPS_MARGIN];
                let fh = plan.field_height(&surface, lx, lz);
                strata_per_block.clear();
                for y in MIN_Y..=top {
                    let blk = surface.strata_state_with_field_h(wx, y, wz, fh);
                    h_strata_vein.u8(blk as u8);
                    strata_per_block.push(blk);
                    n_strata_evals += 1;
                }
                strata_fill.clone_from(&strata_per_block);
                surface.fill_strata_states(wx, wz, top, MIN_Y, fh, &mut strata_fill);
                strata_fill.reverse();
                assert_eq!(
                    strata_fill, strata_per_block,
                    "fill_strata_states column ({wx}, {wz})"
                );
                surface.fill_strata_states_in(
                    &mut lattice,
                    wx,
                    wz,
                    top,
                    MIN_Y,
                    fh,
                    &mut strata_fill,
                );
                for &blk in strata_fill.iter().rev() {
                    h_strata_fill.u8(blk as u8);
                }
            }
        }

        // 8. KeenisField::sample_column
        for lz in 0..16i32 {
            let fz = f64::from(start_z + lz);
            for lx in 0..16i32 {
                let fx = f64::from(start_x + lx);
                let c = field.sample_column(fx, fz);
                h_field_sample.f32(c.height);
                h_field_sample.f32(c.continents);
                h_field_sample.f32(c.erosion);
                h_field_sample.f32(c.ridges);
                h_field_sample.f32(c.mountain);
                h_field_sample.f32(c.coast);
                h_field_sample.f32(c.river_distance);
                h_field_sample.f32(c.river_bed);
                h_field_sample.f32(c.valley_position);
            }
        }

        KeenisChunkPlan::recycle(plan);
    }

    let got_pop_final_h = h_pop_final_h.finish();
    let got_pop_hydro = h_pop_hydro.finish();
    let got_pop_karst = h_pop_karst.finish();
    let got_ensure_geom = h_ensure_geom.finish();
    let got_model_tops = h_model_tops.finish();
    let got_river_plan = h_river_plan.finish();
    let got_islands_col = h_islands_col.finish();
    let got_islands_write = h_islands_write.finish();
    let got_strata_vein = h_strata_vein.finish();
    let got_strata_fill = h_strata_fill.finish();
    let got_field_sample = h_field_sample.finish();

    println!("elapsed = {:.2}s", t0.elapsed().as_secs_f64());
    println!(
        "coverage: chunks={} alpine={} river={} delta_raised={} karst_cols={} island_cols={} island_written={} strata_evals={}",
        ORACLE_CHUNKS.len(),
        n_alpine_chunks,
        n_river_chunks,
        n_delta_raised,
        n_karst_cols,
        n_island_cols,
        n_island_written,
        n_strata_evals
    );
    println!("pop_final_h   = {got_pop_final_h:#018x}");
    println!("pop_hydro     = {got_pop_hydro:#018x}");
    println!("pop_karst     = {got_pop_karst:#018x}");
    println!("ensure_geom   = {got_ensure_geom:#018x}");
    println!("model_tops    = {got_model_tops:#018x}");
    println!("river_plan    = {got_river_plan:#018x}");
    println!("islands_col   = {got_islands_col:#018x}");
    println!("islands_write = {got_islands_write:#018x}");
    println!("strata_vein   = {got_strata_vein:#018x}");
    println!("field_sample  = {got_field_sample:#018x}");

    // Ensure the corpus is unique and exercises every terrain/worldgen archetype.
    let mut unique = std::collections::HashSet::with_capacity(ORACLE_CHUNKS.len());
    for &c in &ORACLE_CHUNKS {
        assert!(unique.insert(c), "duplicate chunk {c:?} in ORACLE_CHUNKS");
    }
    assert!(n_alpine_chunks > 0, "expected alpine chunks");
    assert!(n_river_chunks > 0, "expected river/delta chunks");
    assert!(n_karst_cols > 0, "expected active karst columns");
    assert!(n_island_cols > 0, "expected floating island columns");
    assert!(n_island_written > 0, "expected written floating island chunks");
    assert!(n_strata_evals > 0, "expected strata+vein evaluations");

    assert_eq!(got_pop_final_h, EXPECTED_POP_FINAL_H, "populate.final_h digest mismatch");
    assert_eq!(got_pop_hydro, EXPECTED_POP_HYDRO, "populate.hydro digest mismatch");
    assert_eq!(got_pop_karst, EXPECTED_POP_KARST, "populate.karst digest mismatch");
    assert_eq!(got_ensure_geom, EXPECTED_ENSURE_GEOM, "ensure_geom digest mismatch");
    assert_eq!(got_model_tops, EXPECTED_MODEL_TOPS, "model_tops_fast digest mismatch");
    assert_eq!(got_river_plan, EXPECTED_RIVER_PLAN, "river_plan digest mismatch");
    assert_eq!(got_islands_col, EXPECTED_ISLANDS_COL, "islands.column digest mismatch");
    assert_eq!(got_islands_write, EXPECTED_ISLANDS_WRITE, "islands.write_chunk digest mismatch");
    assert_eq!(got_strata_vein, EXPECTED_STRATA_VEIN, "strata+vein digest mismatch");
    assert_eq!(
        got_strata_fill, EXPECTED_STRATA_VEIN,
        "lattice strata fill digest mismatch"
    );
    assert_eq!(got_field_sample, EXPECTED_FIELD_SAMPLE, "field.sample_column digest mismatch");

    let snap = keenis_terrain::stage_timers::snapshot();
    if keenis_terrain::stage_timers::is_enabled() {
        use keenis_terrain::stage_timers::Stage;
        println!("\nstage_timers snapshot:\n{snap}");
        for stage in [
            Stage::PlanPopulate,
            Stage::EnsureGeom,
            Stage::ModelTopsFast,
            Stage::RiverPlanWarm,
            Stage::RiverPlanCold,
            Stage::IslandsColumn,
            Stage::IslandsWriteChunk,
            Stage::StrataFill,
            Stage::MacroWorldTile,
            Stage::MacroShapeTile,
            Stage::CnnMesoTile,
            Stage::CnnFineTile,
            Stage::QhydroTile,
            Stage::FinalHeightTile,
        ] {
            let s = snap.get(stage);
            assert!(
                s.count > 0,
                "expected non-zero call count for stage {}",
                s.name
            );
        }
    } else {
        for s in &snap.stages {
            assert_eq!(s.count, 0, "expected zero count when stage-timers is off");
            assert_eq!(s.total_ns, 0, "expected zero ns when stage-timers is off");
        }
    }
}
