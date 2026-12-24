// SPDX-License-Identifier: MIT
//! Single-thread terrain sampler & 32-chunk end-to-end bench.
//! Usage: `bench f9` | `bench hydro` | `bench chunk` | `bench stream` | `bench stages`

use keenis_terrain::blocks::{Biome, Block};
use keenis_terrain::hash::{hash3, unit};
use keenis_terrain::surface_rules::{Relief, SurfaceRules, TopInput, surface_seed};
use keenis_terrain::{
    ChunkTerrainGrid, KarstField, KeenisErosion, KeenisField, KeenisHydro,
    column_context_from_erosion, snow_band, strata, surface_model,
};
use keenis_worldgen::SEA_TOP;
use keenis_worldgen::host::{BlockPalette, ChunkWriter, Noise3, OreKind, StateId, VineSide};
use keenis_worldgen::islands::Islands;
use keenis_worldgen::plan::{KeenisChunkPlan, TOPS_MARGIN};
use keenis_worldgen::surface::KeenisSurface;
use std::hint::black_box;
use std::sync::Arc;
use std::thread;
use std::time::Instant;

/// One column as the raw bit patterns of its fields, `[0]` being the height.
type Bits = [u32; 9];

trait Sampler: Sized {
    fn new() -> Self;
    fn sample(&self, x: f64, z: f64) -> Bits;

    /// The sampler's complete output as bits, if it has more than the nine F9 fields.
    fn sample_full(&self, _x: f64, _z: f64) -> Option<[u32; 15]> {
        None
    }

    /// Print the sampler's per-thread cache sizes (called inside the survey thread).
    fn report_caches() {}
}

struct F9(KeenisField);

impl Sampler for F9 {
    fn new() -> Self {
        Self(KeenisField::new(42069))
    }

    fn sample(&self, x: f64, z: f64) -> Bits {
        let c = self.0.sample_column(x, z);
        [
            c.height,
            c.continents,
            c.erosion,
            c.ridges,
            c.mountain,
            c.coast,
            c.river_distance,
            c.river_bed,
            c.valley_position,
        ]
        .map(f32::to_bits)
    }
}

struct Hydro(KeenisHydro);

impl Sampler for Hydro {
    fn new() -> Self {
        Self(KeenisHydro::new(42069))
    }

    /// The base (F9) bits, so the f9 grid hash comparison stays meaningful.
    fn sample(&self, x: f64, z: f64) -> Bits {
        let c = self.0.sample_column(x, z).base;
        [
            c.height,
            c.continents,
            c.erosion,
            c.ridges,
            c.mountain,
            c.coast,
            c.river_distance,
            c.river_bed,
            c.valley_position,
        ]
        .map(f32::to_bits)
    }

    fn sample_full(&self, x: f64, z: f64) -> Option<[u32; 15]> {
        Some(self.0.sample_column(x, z).to_bits())
    }

    fn report_caches() {
        for (name, len, bytes) in KeenisHydro::cache_stats() {
            println!("hydro_cache table={name} entries={len} bytes={bytes}");
        }
        println!("hydro_cache_bytes_total={}", KeenisHydro::cache_bytes());
        println!(
            "hydro_samples profile L0..2, capture L0..2, found = {:?}",
            KeenisHydro::sample_stats()
        );
        println!(
            "hydro_cols_allocated_bytes={}",
            KeenisHydro::cols_allocated_bytes()
        );
    }
}

struct Fnv(u64);

impl Fnv {
    fn new() -> Self {
        Self(0xcbf2_9ce4_8422_2325)
    }

    #[inline]
    fn word(&mut self, w: u32) {
        for b in w.to_le_bytes() {
            self.0 = (self.0 ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
}

fn grid_pass<S: Sampler>(s: &S, off: f64, hash: Option<&mut Fnv>) -> usize {
    let mut hash = hash;
    let mut n = 0;
    for z in 0..256 {
        for x in 0..256 {
            let bits = black_box(s.sample(f64::from(x) + off, f64::from(z) + off));
            if let Some(h) = hash.as_deref_mut() {
                for &w in &bits {
                    h.word(w);
                }
            }
            n += 1;
        }
    }
    n
}

fn survey_points() -> Vec<(f64, f64)> {
    let mut v = Vec::new();
    for j in -512_i32..=512 {
        for i in -512_i32..=512 {
            if i * i + j * j <= 512 * 512 {
                v.push((f64::from(32 * i), f64::from(32 * j)));
            }
        }
    }
    v
}

struct Mark(Instant, u64);

impl Mark {
    fn now() -> Self {
        Self(Instant::now(), cpu_ns())
    }
}

fn cpu_ns() -> u64 {
    std::fs::read_to_string("/proc/thread-self/schedstat")
        .ok()
        .and_then(|s| s.split_whitespace().next().and_then(|v| v.parse().ok()))
        .unwrap_or(0)
}

#[allow(
    clippy::cast_precision_loss,
    reason = "nanosecond counts far below 2^52"
)]
fn elapsed_ns(start: &Mark) -> f64 {
    if std::env::var_os("BENCH_CPU").is_some() {
        (cpu_ns() - start.1) as f64
    } else {
        start.0.elapsed().as_secs_f64() * 1e9
    }
}

#[allow(
    clippy::cast_precision_loss,
    reason = "nanosecond counts far below 2^52"
)]
fn ns_per_col(start: &Mark, cols: usize) -> f64 {
    let n = f64::from(u32::try_from(cols).unwrap_or(u32::MAX));
    elapsed_ns(start) / n
}

fn report(mode: &str, bench: &str, ns: &mut [f64], cols: usize) {
    for (i, v) in ns.iter().enumerate() {
        println!(
            "RESULT mode={mode} bench={bench} run={} cols={cols} ns_per_col={v:.1}",
            i + 1
        );
    }
    ns.sort_by(f64::total_cmp);
    println!(
        "RESULT mode={mode} bench={bench} median cols={cols} ns_per_col={:.1}",
        ns[1]
    );
}

fn run<S: Sampler>(mode: &str) {
    let mut ids = [("warm_grid", 0.0), ("warm_grid_uncached", 0.5)];
    for (name, off) in &mut ids {
        let mut ns = [0.0; 3];
        for v in &mut ns {
            let s = S::new();
            grid_pass(&s, *off, None);
            let t = Mark::now();
            let n = grid_pass(&s, *off, None);
            *v = ns_per_col(&t, n);
        }
        report(mode, name, &mut ns, 256 * 256);
    }

    let s = S::new();
    let mut h = Fnv::new();
    grid_pass(&s, 0.0, Some(&mut h));
    let full = s.sample_full(0.0, 0.0).is_some();
    let label = if full { "base_grid_hash" } else { "grid_hash" };
    println!("{mode}_{label}={:#018x}", h.0);
    if full {
        let s = S::new();
        let mut h = Fnv::new();
        for z in 0..256 {
            for x in 0..256 {
                for w in s.sample_full(f64::from(x), f64::from(z)).unwrap_or([0; 15]) {
                    h.word(w);
                }
            }
        }
        println!("hydro_grid_hash={:#018x}", h.0);
    }

    let pts = survey_points();
    let cols = pts.len();
    println!("survey_cols={cols}");
    let mut ns = [0.0; 3];
    let mut survey_hash = 0;
    for v in &mut ns {
        let pts = pts.clone();
        let (t, hh) = thread::spawn(move || {
            let s = S::new();
            let mut h = Fnv::new();
            let t = Mark::now();
            for &(x, z) in &pts {
                let b = black_box(s.sample(x, z));
                h.word(b[0]);
            }
            let r = (ns_per_col(&t, pts.len()), h.0);
            S::report_caches();
            r
        })
        .join()
        .expect("survey thread");
        *v = t;
        survey_hash = hh;
    }
    report(mode, "survey_16km", &mut ns, cols);
    println!("{mode}_survey_hash={survey_hash:#018x}");

    let mut ns = [0.0; 3];
    for v in &mut ns {
        *v = thread::spawn(|| {
            let s = S::new();
            let t = Mark::now();
            for z in 8192..8704 {
                for x in 8192..8704 {
                    black_box(s.sample(f64::from(x), f64::from(z)));
                }
            }
            ns_per_col(&t, 512 * 512)
        })
        .join()
        .expect("cold thread");
    }
    report(mode, "cold_512", &mut ns, 512 * 512);
}

/// 32 diverse chunks spanning plains, alpine, gorge, delta, coastline, karst, and wetland.
fn diverse_32_chunks() -> [(i32, i32, &'static str, Biome); 32] {
    [
        // Plains / lowlands (4)
        (0, 0, "plains", Biome::Plains),
        (16, 0, "plains", Biome::Plains),
        (-512, 1024, "plains", Biome::Plains),
        (12224, -28224, "plains", Biome::Plains),
        // Alpine / high peaks / snow (7)
        (3008, -3008, "alpine", Biome::StonyPeaks),
        (3024, -3008, "alpine", Biome::StonyPeaks),
        (3072, -2944, "alpine", Biome::SnowySlopes),
        (3088, -2944, "alpine", Biome::SnowySlopes),
        (4096, 0, "alpine", Biome::JaggedPeaks),
        (0, -4096, "alpine", Biome::StonyPeaks),
        (25008, -1008, "alpine", Biome::SnowySlopes),
        // Gorges / canyons / rivers (6)
        (-3328, 7776, "gorge", Biome::Badlands),
        (-3312, 7776, "gorge", Biome::Badlands),
        (8192, 8192, "gorge", Biome::River),
        (8208, 8192, "gorge", Biome::River),
        (512, 512, "gorge", Biome::River),
        (1024, -1024, "gorge", Biome::River),
        // Coastline / beaches / cliffs (5)
        (-7008, 4992, "coastline", Biome::Beach),
        (-6992, 4992, "coastline", Biome::Beach),
        (15008, 15008, "coastline", Biome::StonyShore),
        (15024, 15008, "coastline", Biome::StonyShore),
        (-15008, -15008, "coastline", Biome::Ocean),
        // Delta / estuary (4)
        (-40000, 9984, "delta", Biome::Swamp),
        (9984, -9984, "delta", Biome::MangroveSwamp),
        (20000, 30000, "delta", Biome::River),
        (15360, 15360, "delta", Biome::Beach),
        // Karst / plateau / cliff (4)
        (-2048, 4096, "karst", Biome::Plains),
        (2048, 2048, "karst", Biome::StonyPeaks),
        (4096, 16, "karst", Biome::StonyPeaks),
        (-3328, 7792, "karst", Biome::Badlands),
        // Wetland / valley (2)
        (96, 192, "wetland", Biome::Swamp),
        (112, 192, "wetland", Biome::Swamp),
    ]
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() - 1) as f64 * p).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

struct ChunkBenchRun {
    ns_field: f64,
    ns_hydro: f64,
    ns_erosion_cold: f64,
    ns_erosion_warm: f64,
    ns_snow: f64,
    ns_surface: f64,
    ns_strata: f64,
    ns_karst: f64,
    ns_cell: f64,
    ns_e2e_scalar: f64,
    ns_e2e_batch: f64,
    e2e_chunk_ms: Vec<f64>,
    e2e_batch_chunk_ms: Vec<f64>,
    field_hash: u64,
    hydro_hash: u64,
    erosion_hash: u64,
    snow_hash: u64,
    surface_hash: u64,
    strata_hash: u64,
    karst_hash: u64,
    cell_hash: u64,
    e2e_hash: u64,
    e2e_batch_hash: u64,
}

fn run_chunk_once(seed: u64) -> ChunkBenchRun {
    let chunks = diverse_32_chunks();
    let n_chunks = chunks.len();
    let total_cols = n_chunks * 256;
    let sseed = surface_seed(seed);

    let field = KeenisField::new(seed);
    let erosion = KeenisErosion::new(seed);
    let hydro = erosion.hydro();
    let rules = SurfaceRules::new(seed);
    let karst = KarstField::new(seed);

    // 1. Pure F9 field pass
    let mut h_field = Fnv::new();
    let m = Mark::now();
    for &(cx, cz, _, _) in &chunks {
        for dz in 0..16 {
            for dx in 0..16 {
                let c = field.sample_column(f64::from(cx + dx), f64::from(cz + dz));
                h_field.word(c.height.to_bits());
                h_field.word(c.mountain.to_bits());
                h_field.word(c.coast.to_bits());
            }
        }
    }
    let ns_field = ns_per_col(&m, total_cols);

    // 2. Hydro column pass (cold)
    let mut h_hydro = Fnv::new();
    let mut cols = Vec::with_capacity(total_cols);
    let m = Mark::now();
    for &(cx, cz, _, _) in &chunks {
        for dz in 0..16 {
            for dx in 0..16 {
                let hc = hydro.sample_column(f64::from(cx + dx), f64::from(cz + dz));
                for w in hc.to_bits() {
                    h_hydro.word(w);
                }
                cols.push(hc);
            }
        }
    }
    let ns_hydro = ns_per_col(&m, total_cols);

    // 3. Erosion 1b pass (cold tiles)
    let mut h_erosion = Fnv::new();
    let mut deltas = Vec::with_capacity(total_cols);
    let m = Mark::now();
    let mut idx = 0;
    for &(cx, cz, _, _) in &chunks {
        for dz in 0..16 {
            for dx in 0..16 {
                let dh = erosion.delta_h_at_with_hydro(cx + dx, cz + dz, &cols[idx]);
                h_erosion.word(dh.to_bits());
                deltas.push(dh);
                idx += 1;
            }
        }
    }
    let ns_erosion_cold = ns_per_col(&m, total_cols);

    // 4. Erosion 1b pass (warm tiles)
    let m = Mark::now();
    let mut idx = 0;
    for &(cx, cz, _, _) in &chunks {
        for dz in 0..16 {
            for dx in 0..16 {
                let dh = black_box(erosion.delta_h_at_with_hydro(cx + dx, cz + dz, &cols[idx]));
                black_box(dh);
                idx += 1;
            }
        }
    }
    let ns_erosion_warm = ns_per_col(&m, total_cols);

    // 5. Snow coverage + final_geom pass
    let mut h_snow = Fnv::new();
    let mut geoms = Vec::with_capacity(total_cols);
    let m = Mark::now();
    let mut idx = 0;
    for &(cx, cz, _, _) in &chunks {
        for dz in 0..16 {
            for dx in 0..16 {
                let x = cx + dx;
                let z = cz + dz;
                let y = (cols[idx].base.height + deltas[idx]).floor() as i32;
                let cov = snow_band::column_coverage_eroded(&erosion, x, z, y);
                let geom = snow_band::final_geom(&erosion, x, z, 4);
                h_snow.word(cov.to_bits());
                h_snow.word(geom.slope.to_bits());
                h_snow.word(geom.curvature.to_bits());
                geoms.push(geom);
                idx += 1;
            }
        }
    }
    let ns_snow = ns_per_col(&m, total_cols);

    // 6. SurfaceRules top_block pass
    let mut h_surface = Fnv::new();
    let m = Mark::now();
    let mut idx = 0;
    for &(cx, cz, _, biome) in &chunks {
        for dz in 0..16 {
            for dx in 0..16 {
                let x = cx + dx;
                let z = cz + dz;
                let hc = &cols[idx];
                let y = (hc.base.height + deltas[idx]).floor() as i32;
                let geom = geoms[idx];
                let relief = Relief::from_eroded_slope(geom.slope);
                let water_depth = if hc.has_water() && hc.river_water_y.floor() as i32 > y {
                    Some(hc.river_water_y.floor() as i32 - y)
                } else if y < 62 {
                    Some(62 - y)
                } else {
                    None
                };
                let input = TopInput {
                    x,
                    z,
                    y,
                    biome,
                    relief,
                    water_depth,
                    field_height: hc.base.height,
                    ceiling: false,
                };
                let blk = rules.top_block_lazy_with_geom_and_hydro(&input, hc, geom, || biome);
                h_surface.word(blk as u32);
                idx += 1;
            }
        }
    }
    let ns_surface = ns_per_col(&m, total_cols);

    // 7. Strata block + ledge signal + AA ledge signal pass
    let mut h_strata = Fnv::new();
    let m = Mark::now();
    let mut idx = 0;
    for &(cx, cz, _, _) in &chunks {
        for dz in 0..16 {
            for dx in 0..16 {
                let x = cx + dx;
                let z = cz + dz;
                let fh = cols[idx].base.height;
                let y = (fh + deltas[idx]).floor() as i32;
                let blk = strata::strata_block(sseed, x, y, z, fh);
                let ledge = strata::strata_ledge_signal(sseed, x, fh, z, fh);
                let aa = strata::strata_ledge_signal_antialiased(
                    sseed,
                    x,
                    fh,
                    z,
                    fh,
                    geoms[idx].slope,
                );
                h_strata.word(blk as u32);
                h_strata.word(ledge.to_bits());
                h_strata.word(aa.to_bits());
                idx += 1;
            }
        }
    }
    let ns_strata = ns_per_col(&m, total_cols);

    // 8. Karst column context + 3D density pass (24 y-levels around surface on cliff/karst columns)
    let mut h_karst = Fnv::new();
    let rbuf = karst.params().sinkhole_river_buffer;
    let m = Mark::now();
    let mut idx = 0;
    for &(cx, cz, _, _) in &chunks {
        for dz in 0..16 {
            for dx in 0..16 {
                let x = cx + dx;
                let z = cz + dz;
                let ctx = column_context_from_erosion(&erosion, x, z, rbuf);
                let sink = karst.sinkhole_delta_h(f64::from(x), f64::from(z), &ctx);
                h_karst.word(sink.to_bits());
                let y_surf = (ctx.height + sink).floor() as i32;
                for dy in -16..8 {
                    let dd = karst.density_delta_3d(x, y_surf + dy, z, &ctx);
                    h_karst.word(dd.to_bits());
                }
                idx += 1;
            }
        }
    }
    let _ = idx;
    let ns_karst = ns_per_col(&m, total_cols);

    // 9. SurfaceModel 4x4 cells pass
    let mut h_cell = Fnv::new();
    let m = Mark::now();
    for &(cx, cz, _, _) in &chunks {
        for cz4 in (0..16).step_by(4) {
            for cx4 in (0..16).step_by(4) {
                let cell = surface_model::surface_cell_final(
                    cx + cx4,
                    cz + cz4,
                    &erosion,
                    |x, y, z| ((x ^ y ^ z) & 15) as f64 * 0.01,
                );
                for row in cell {
                    for v in row {
                        h_cell.word(v.unwrap_or(-999) as u32);
                    }
                }
            }
        }
    }
    let ns_cell = ns_per_col(&m, total_cols);

    // 10. Combined end-to-end scalar chunk pass (fresh instances, cold->warm realistic)
    let erosion2 = KeenisErosion::new(seed ^ 1);
    let hydro2 = erosion2.hydro();
    let rules2 = SurfaceRules::new(seed ^ 1);
    let karst2 = KarstField::new(seed ^ 1);
    let rbuf2 = karst2.params().sinkhole_river_buffer;
    let mut h_e2e = Fnv::new();
    let mut e2e_chunk_ms = Vec::with_capacity(n_chunks);
    let m_total = Mark::now();
    for &(cx, cz, _, biome) in &chunks {
        let mc = Mark::now();
        for dz in 0..16 {
            for dx in 0..16 {
                let x = cx + dx;
                let z = cz + dz;
                let hc = hydro2.sample_column(f64::from(x), f64::from(z));
                let dh = erosion2.delta_h_at_with_hydro(x, z, &hc);
                let y = (hc.base.height + dh).floor() as i32;
                let cov = snow_band::column_coverage_eroded(&erosion2, x, z, y);
                let geom = snow_band::final_geom(&erosion2, x, z, 4);
                let relief = Relief::from_eroded_slope(geom.slope);
                let water_depth = if hc.has_water() && hc.river_water_y.floor() as i32 > y {
                    Some(hc.river_water_y.floor() as i32 - y)
                } else if y < 62 {
                    Some(62 - y)
                } else {
                    None
                };
                let input = TopInput {
                    x,
                    z,
                    y,
                    biome,
                    relief,
                    water_depth,
                    field_height: hc.base.height,
                    ceiling: false,
                };
                let blk = rules2.top_block_lazy_with_geom_and_hydro(&input, &hc, geom, || biome);
                let ctx = column_context_from_erosion(&erosion2, x, z, rbuf2);
                let sink = karst2.sinkhole_delta_h(f64::from(x), f64::from(z), &ctx);
                let mut karst_acc = sink.to_bits();
                for dy in -12..4 {
                    let dd = karst2.density_delta_3d(x, y + dy, z, &ctx);
                    karst_acc ^= dd.to_bits().rotate_left((dy & 31) as u32);
                }
                h_e2e.word(y as u32);
                h_e2e.word(cov.to_bits() ^ (blk as u32));
                h_e2e.word(karst_acc);
            }
        }
        e2e_chunk_ms.push(elapsed_ns(&mc) / 1e6);
    }
    let ns_e2e_scalar = ns_per_col(&m_total, total_cols);

    // 11. Combined end-to-end BATCHED chunk pass on a fresh thread (100% cold TLS caches, exact same seed ^ 1)
    let (ns_e2e_batch, e2e_batch_chunk_ms, e2e_batch_hash) = thread::spawn(move || {
        let chunks = diverse_32_chunks();
        let erosion3 = KeenisErosion::new(seed ^ 1);
        let rules3 = SurfaceRules::new(seed ^ 1);
        let karst3 = KarstField::new(seed ^ 1);
        let rbuf3 = karst3.params().sinkhole_river_buffer;
        let mut grid = ChunkTerrainGrid::new();
        let mut h_e2e_batch = Fnv::new();
        let mut e2e_batch_chunk_ms = Vec::with_capacity(n_chunks);
        let m_batch = Mark::now();
        for &(cx, cz, _, biome) in &chunks {
            let mc = Mark::now();
            grid.populate(cx, cz, &erosion3);
            for dz in 0..16 {
                for dx in 0..16 {
                    let x = cx + dx as i32;
                    let z = cz + dz as i32;
                    let hc = grid.hydro(dx, dz);
                    let y = grid.final_height(dx, dz).floor() as i32;
                    let cov = grid.snow_coverage(dx, dz, y);
                    let geom = grid.geom(dx, dz);
                    let relief = Relief::from_eroded_slope(geom.slope);
                    let water_depth = if hc.has_water() && hc.river_water_y.floor() as i32 > y {
                        Some(hc.river_water_y.floor() as i32 - y)
                    } else if y < 62 {
                        Some(62 - y)
                    } else {
                        None
                    };
                    let input = TopInput {
                        x,
                        z,
                        y,
                        biome,
                        relief,
                        water_depth,
                        field_height: hc.base.height,
                        ceiling: false,
                    };
                    let blk =
                        rules3.top_block_lazy_with_geom_and_hydro(&input, hc, geom, || biome);
                    let ctx = grid.karst_context(dx, dz, rbuf3);
                    let sink = karst3.sinkhole_delta_h(f64::from(x), f64::from(z), &ctx);
                    let mut karst_acc = sink.to_bits();
                    if let Some(prep) = karst3.prepare_column(x, z, &ctx) {
                        for dy in -12..4 {
                            let dd = prep.density_delta_3d(y + dy);
                            karst_acc ^= dd.to_bits().rotate_left((dy & 31) as u32);
                        }
                    }
                    h_e2e_batch.word(y as u32);
                    h_e2e_batch.word(cov.to_bits() ^ (blk as u32));
                    h_e2e_batch.word(karst_acc);
                }
            }
            e2e_batch_chunk_ms.push(elapsed_ns(&mc) / 1e6);
        }
        (ns_per_col(&m_batch, total_cols), e2e_batch_chunk_ms, h_e2e_batch.0)
    })
    .join()
    .expect("batch thread");
    assert_eq!(
        e2e_batch_hash, h_e2e.0,
        "e2e_batch hash mismatch vs e2e_scalar!"
    );

    ChunkBenchRun {
        ns_field,
        ns_hydro,
        ns_erosion_cold,
        ns_erosion_warm,
        ns_snow,
        ns_surface,
        ns_strata,
        ns_karst,
        ns_cell,
        ns_e2e_scalar,
        ns_e2e_batch,
        e2e_chunk_ms,
        e2e_batch_chunk_ms,
        field_hash: h_field.0,
        hydro_hash: h_hydro.0,
        erosion_hash: h_erosion.0,
        snow_hash: h_snow.0,
        surface_hash: h_surface.0,
        strata_hash: h_strata.0,
        karst_hash: h_karst.0,
        cell_hash: h_cell.0,
        e2e_hash: h_e2e.0,
        e2e_batch_hash,
    }
}

fn run_chunk() {
    let seed = 42069u64;
    let total_cols = 32 * 256;
    let mut runs = Vec::with_capacity(3);
    for _ in 0..3 {
        let r = thread::spawn(move || run_chunk_once(seed))
            .join()
            .expect("chunk thread");
        runs.push(r);
    }

    let report_stage = |name: &str, mut vals: [f64; 3]| {
        vals.sort_by(f64::total_cmp);
        let ns = vals[1];
        let ms_chunk = ns * 256.0 / 1e6;
        println!(
            "RESULT mode=chunk bench={name} median cols={total_cols} ns_per_col={ns:.1} ms_per_chunk={ms_chunk:.3}"
        );
    };

    report_stage("field_f9", [runs[0].ns_field, runs[1].ns_field, runs[2].ns_field]);
    report_stage("hydro_col", [runs[0].ns_hydro, runs[1].ns_hydro, runs[2].ns_hydro]);
    report_stage(
        "erosion_cold",
        [runs[0].ns_erosion_cold, runs[1].ns_erosion_cold, runs[2].ns_erosion_cold],
    );
    report_stage(
        "erosion_warm",
        [runs[0].ns_erosion_warm, runs[1].ns_erosion_warm, runs[2].ns_erosion_warm],
    );
    report_stage("snow_geom", [runs[0].ns_snow, runs[1].ns_snow, runs[2].ns_snow]);
    report_stage(
        "surface_rules",
        [runs[0].ns_surface, runs[1].ns_surface, runs[2].ns_surface],
    );
    report_stage("strata", [runs[0].ns_strata, runs[1].ns_strata, runs[2].ns_strata]);
    report_stage("karst", [runs[0].ns_karst, runs[1].ns_karst, runs[2].ns_karst]);
    report_stage("surface_cell", [runs[0].ns_cell, runs[1].ns_cell, runs[2].ns_cell]);
    report_stage(
        "e2e_scalar",
        [runs[0].ns_e2e_scalar, runs[1].ns_e2e_scalar, runs[2].ns_e2e_scalar],
    );
    report_stage(
        "e2e_batch",
        [runs[0].ns_e2e_batch, runs[1].ns_e2e_batch, runs[2].ns_e2e_batch],
    );

    // Pick the median run for per-chunk p50/p95/p99
    let mut order = [0usize, 1, 2];
    order.sort_by(|&a, &b| runs[a].ns_e2e_scalar.total_cmp(&runs[b].ns_e2e_scalar));
    let med = &runs[order[1]];
    let mut ms_sorted = med.e2e_chunk_ms.clone();
    ms_sorted.sort_by(f64::total_cmp);
    let mean_ms = ms_sorted.iter().sum::<f64>() / ms_sorted.len() as f64;
    let p50 = percentile(&ms_sorted, 0.50);
    let p95 = percentile(&ms_sorted, 0.95);
    let p99 = percentile(&ms_sorted, 0.99);
    println!(
        "RESULT mode=chunk bench=e2e_scalar_dist mean_ms={mean_ms:.3} p50_ms={p50:.3} p95_ms={p95:.3} p99_ms={p99:.3}"
    );

    let mut b_order = [0usize, 1, 2];
    b_order.sort_by(|&a, &b| runs[a].ns_e2e_batch.total_cmp(&runs[b].ns_e2e_batch));
    let bmed = &runs[b_order[1]];
    let mut bms_sorted = bmed.e2e_batch_chunk_ms.clone();
    bms_sorted.sort_by(f64::total_cmp);
    let bmean_ms = bms_sorted.iter().sum::<f64>() / bms_sorted.len() as f64;
    let bp50 = percentile(&bms_sorted, 0.50);
    let bp95 = percentile(&bms_sorted, 0.95);
    let bp99 = percentile(&bms_sorted, 0.99);
    println!(
        "RESULT mode=chunk bench=e2e_batch_dist mean_ms={bmean_ms:.3} p50_ms={bp50:.3} p95_ms={bp95:.3} p99_ms={bp99:.3}"
    );
    if std::env::var_os("BENCH_DETAIL").is_some() {
        let chunks = diverse_32_chunks();
        for (i, ((cx, cz, tag, _), ms)) in chunks.iter().zip(&bmed.e2e_batch_chunk_ms).enumerate() {
            println!("  chunk[{i:2}] ({cx:6},{cz:6}) {tag:10} {ms:7.2} ms");
        }
    }

    println!("field_hash={:#018x}", med.field_hash);
    println!("hydro_hash={:#018x}", med.hydro_hash);
    println!("erosion_hash={:#018x}", med.erosion_hash);
    println!("snow_hash={:#018x}", med.snow_hash);
    println!("surface_hash={:#018x}", med.surface_hash);
    println!("strata_hash={:#018x}", med.strata_hash);
    println!("karst_hash={:#018x}", med.karst_hash);
    println!("cell_hash={:#018x}", med.cell_hash);
    println!("e2e_hash={:#018x}", med.e2e_hash);
    println!("e2e_batch_hash={:#018x}", bmed.e2e_batch_hash);
}

/// 32 contiguous streaming chunks (8 regions × 2×2 chunks) spanning all 7 terrain archetypes,
/// modeling realistic server chunk streaming around players after the macro watershed is warm.
fn streaming_32_chunks() -> Vec<(i32, i32, &'static str, Biome)> {
    let anchors = [
        (0, 0, "plains", Biome::Plains),
        (3008, -3008, "alpine", Biome::StonyPeaks),
        (3072, -2944, "alpine_snow", Biome::SnowySlopes),
        (-3328, 7776, "gorge", Biome::Badlands),
        (-7008, 4992, "coastline", Biome::Beach),
        (9984, -9984, "delta", Biome::MangroveSwamp),
        (4096, 0, "karst", Biome::StonyPeaks),
        (96, 192, "wetland", Biome::Swamp),
    ];
    let mut out = Vec::with_capacity(32);
    for &(ax, az, tag, biome) in &anchors {
        for dz in 0..2 {
            for dx in 0..2 {
                out.push((ax + dx * 16, az + dz * 16, tag, biome));
            }
        }
    }
    out
}

fn run_stream() {
    let seed = 42069u64;
    let total_cols = 32 * 256;
    let mut t_scalar = [0.0; 3];
    let mut t_batch = [0.0; 3];
    let mut s_dists = Vec::new();
    let mut b_dists = Vec::new();
    let mut s_hash = 0u64;
    let mut b_hash = 0u64;

    for run in 0..3 {
        // Scalar streaming pass: warm macro watershed on anchor corners, then stream 32 chunks
        let (ns_s, ms_s, hs) = thread::spawn(move || {
            let chunks = streaming_32_chunks();
            let erosion = KeenisErosion::new(seed);
            let hydro = erosion.hydro();
            let rules = SurfaceRules::new(seed);
            let karst = KarstField::new(seed);
            let rbuf = karst.params().sinkhole_river_buffer;
            // Warm macro watershed DAG & meso/fine tiles at one point per region (simulating nearby loaded chunks)
            for c in chunks.iter().step_by(4) {
                let hc = hydro.sample_column(f64::from(c.0 - 16), f64::from(c.1 - 16));
                let _ = erosion.delta_h_at_with_hydro(c.0 - 16, c.1 - 16, &hc);
            }
            let mut h = Fnv::new();
            let mut chunk_ms = Vec::with_capacity(chunks.len());
            let m_all = Mark::now();
            for &(cx, cz, _, biome) in &chunks {
                let mc = Mark::now();
                for dz in 0..16 {
                    for dx in 0..16 {
                        let x = cx + dx;
                        let z = cz + dz;
                        let hc = hydro.sample_column(f64::from(x), f64::from(z));
                        let dh = erosion.delta_h_at_with_hydro(x, z, &hc);
                        let y = (hc.base.height + dh).floor() as i32;
                        let cov = snow_band::column_coverage_eroded(&erosion, x, z, y);
                        let geom = snow_band::final_geom(&erosion, x, z, 4);
                        let relief = Relief::from_eroded_slope(geom.slope);
                        let water_depth = if hc.has_water() && hc.river_water_y.floor() as i32 > y {
                            Some(hc.river_water_y.floor() as i32 - y)
                        } else if y < 62 {
                            Some(62 - y)
                        } else {
                            None
                        };
                        let input = TopInput {
                            x,
                            z,
                            y,
                            biome,
                            relief,
                            water_depth,
                            field_height: hc.base.height,
                            ceiling: false,
                        };
                        let blk =
                            rules.top_block_lazy_with_geom_and_hydro(&input, &hc, geom, || biome);
                        let ctx = column_context_from_erosion(&erosion, x, z, rbuf);
                        let sink = karst.sinkhole_delta_h(f64::from(x), f64::from(z), &ctx);
                        let mut karst_acc = sink.to_bits();
                        for dy in -12..4 {
                            let dd = karst.density_delta_3d(x, y + dy, z, &ctx);
                            karst_acc ^= dd.to_bits().rotate_left((dy & 31) as u32);
                        }
                        h.word(y as u32);
                        h.word(cov.to_bits() ^ (blk as u32));
                        h.word(karst_acc);
                    }
                }
                for cz4 in (0..16).step_by(4) {
                    for cx4 in (0..16).step_by(4) {
                        let cell = surface_model::surface_cell_final(
                            cx + cx4,
                            cz + cz4,
                            &erosion,
                            |x, y, z| ((x ^ y ^ z) & 15) as f64 * 0.01,
                        );
                        for row in cell {
                            for v in row {
                                h.word(v.unwrap_or(-999) as u32);
                            }
                        }
                    }
                }
                chunk_ms.push(elapsed_ns(&mc) / 1e6);
            }
            (ns_per_col(&m_all, total_cols), chunk_ms, h.0)
        })
        .join()
        .expect("stream scalar thread");

        // Batched streaming pass: identical warm-up, then stream 32 chunks with ChunkTerrainGrid
        let (ns_b, ms_b, hb) = thread::spawn(move || {
            let chunks = streaming_32_chunks();
            let erosion = KeenisErosion::new(seed);
            let hydro = erosion.hydro();
            let rules = SurfaceRules::new(seed);
            let karst = KarstField::new(seed);
            let rbuf = karst.params().sinkhole_river_buffer;
            for c in chunks.iter().step_by(4) {
                let hc = hydro.sample_column(f64::from(c.0 - 16), f64::from(c.1 - 16));
                let _ = erosion.delta_h_at_with_hydro(c.0 - 16, c.1 - 16, &hc);
            }
            let mut grid = ChunkTerrainGrid::new();
            let mut h = Fnv::new();
            let mut chunk_ms = Vec::with_capacity(chunks.len());
            let m_all = Mark::now();
            for &(cx, cz, _, biome) in &chunks {
                let mc = Mark::now();
                grid.populate(cx, cz, &erosion);
                for dz in 0..16 {
                    for dx in 0..16 {
                        let x = cx + dx as i32;
                        let z = cz + dz as i32;
                        let hc = grid.hydro(dx, dz);
                        let y = grid.final_height(dx, dz).floor() as i32;
                        let cov = grid.snow_coverage(dx, dz, y);
                        let geom = grid.geom(dx, dz);
                        let relief = Relief::from_eroded_slope(geom.slope);
                        let water_depth = if hc.has_water() && hc.river_water_y.floor() as i32 > y {
                            Some(hc.river_water_y.floor() as i32 - y)
                        } else if y < 62 {
                            Some(62 - y)
                        } else {
                            None
                        };
                        let input = TopInput {
                            x,
                            z,
                            y,
                            biome,
                            relief,
                            water_depth,
                            field_height: hc.base.height,
                            ceiling: false,
                        };
                        let blk =
                            rules.top_block_lazy_with_geom_and_hydro(&input, hc, geom, || biome);
                        let ctx = grid.karst_context(dx, dz, rbuf);
                        let sink = karst.sinkhole_delta_h(f64::from(x), f64::from(z), &ctx);
                        let mut karst_acc = sink.to_bits();
                        if let Some(prep) = karst.prepare_column(x, z, &ctx) {
                            for dy in -12..4 {
                                let dd = prep.density_delta_3d(y + dy);
                                karst_acc ^= dd.to_bits().rotate_left((dy & 31) as u32);
                            }
                        }
                        h.word(y as u32);
                        h.word(cov.to_bits() ^ (blk as u32));
                        h.word(karst_acc);
                    }
                }
                for cz4 in (0..16).step_by(4) {
                    for cx4 in (0..16).step_by(4) {
                        let cell = grid.surface_cell(cx4, cz4, |x, y, z| {
                            ((x ^ y ^ z) & 15) as f64 * 0.01
                        });
                        for row in cell {
                            for v in row {
                                h.word(v.unwrap_or(-999) as u32);
                            }
                        }
                    }
                }
                chunk_ms.push(elapsed_ns(&mc) / 1e6);
            }
            (ns_per_col(&m_all, total_cols), chunk_ms, h.0)
        })
        .join()
        .expect("stream batch thread");

        assert_eq!(hb, hs, "stream_batch hash mismatch vs stream_scalar!");
        t_scalar[run] = ns_s;
        t_batch[run] = ns_b;
        s_dists.push(ms_s);
        b_dists.push(ms_b);
        s_hash = hs;
        b_hash = hb;
    }

    let mut s_ord = [0usize, 1, 2];
    s_ord.sort_by(|&a, &b| t_scalar[a].total_cmp(&t_scalar[b]));
    let s_ns = t_scalar[s_ord[1]];
    let mut s_ms = s_dists[s_ord[1]].clone();
    s_ms.sort_by(f64::total_cmp);

    let mut b_ord = [0usize, 1, 2];
    b_ord.sort_by(|&a, &b| t_batch[a].total_cmp(&t_batch[b]));
    let b_ns = t_batch[b_ord[1]];
    let mut b_ms = b_dists[b_ord[1]].clone();
    b_ms.sort_by(f64::total_cmp);

    println!(
        "RESULT mode=stream bench=stream_scalar median cols={total_cols} ns_per_col={s_ns:.1} ms_per_chunk={:.3} p50_ms={:.3} p95_ms={:.3} p99_ms={:.3}",
        s_ns * 256.0 / 1e6,
        percentile(&s_ms, 0.50),
        percentile(&s_ms, 0.95),
        percentile(&s_ms, 0.99),
    );
    println!(
        "RESULT mode=stream bench=stream_batch median cols={total_cols} ns_per_col={b_ns:.1} ms_per_chunk={:.3} p50_ms={:.3} p95_ms={:.3} p99_ms={:.3}",
        b_ns * 256.0 / 1e6,
        percentile(&b_ms, 0.50),
        percentile(&b_ms, 0.95),
        percentile(&b_ms, 0.99),
    );
    println!("stream_scalar_hash={s_hash:#018x}");
    println!("stream_batch_hash={b_hash:#018x}");
}

const STAGES_MIN_Y: i32 = -64;
const STAGES_HEIGHT: i32 = 2096;
const STAGES_FLOOR: i32 = 30;
const STAGES_WATER0: StateId = 200;
const STAGES_COBBLE: StateId = 150;
const STAGES_MOSSY_COBBLE: StateId = 151;
const STAGES_ROOTED: StateId = 152;
const STAGES_ROOTS: StateId = 153;
const STAGES_CAVE: StateId = 160;
const STAGES_VINE: StateId = 170;
const STAGES_CANE: StateId = 180;
const STAGES_ORE: StateId = 300;

/// Fixed 200-chunk corpus matching `crates/keenis-worldgen/tests/stage_digest.rs` (seed 42069).
const STAGES_CHUNKS: [(i32, i32); 200] = [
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

struct StagePalette;

impl BlockPalette for StagePalette {
    fn state(&self, block: Block) -> StateId {
        if block == Block::Air {
            0
        } else {
            1 + StateId::from(block as u8)
        }
    }
    fn water(&self, level: u8) -> StateId {
        STAGES_WATER0 + StateId::from(level)
    }
    fn is_solid(&self, id: StateId) -> bool {
        let plant = id == STAGES_ROOTS
            || id == STAGES_CANE
            || (STAGES_CAVE..STAGES_CAVE + 4).contains(&id)
            || (STAGES_VINE..STAGES_VINE + 4).contains(&id);
        id != 0 && !self.is_water(id) && !plant
    }
    fn is_water(&self, id: StateId) -> bool {
        id == self.state(Block::Water) || (STAGES_WATER0..=STAGES_WATER0 + 8).contains(&id)
    }
    fn default_state_of(&self, id: StateId) -> StateId {
        id
    }
    fn is_stone(&self, id: StateId) -> bool {
        id == self.state(Block::Stone)
    }
    fn cobblestone(&self) -> StateId {
        STAGES_COBBLE
    }
    fn mossy_cobblestone(&self) -> StateId {
        STAGES_MOSSY_COBBLE
    }
    fn rooted_dirt(&self) -> StateId {
        STAGES_ROOTED
    }
    fn hanging_roots(&self) -> Option<StateId> {
        Some(STAGES_ROOTS)
    }
    fn cave_vines(&self, berries: bool, tip: bool) -> Option<StateId> {
        Some(STAGES_CAVE + 2 * StateId::from(berries) + StateId::from(tip))
    }
    fn vine(&self, support: VineSide) -> Option<StateId> {
        Some(
            STAGES_VINE
                + match support {
                    VineSide::North => 0,
                    VineSide::South => 1,
                    VineSide::East => 2,
                    VineSide::West => 3,
                },
        )
    }
    fn is_terracotta_or_red_sandstone(&self, _: StateId) -> bool {
        false
    }
    fn is_cliff_rock(&self, _: StateId) -> bool {
        false
    }
    fn is_soil(&self, _: StateId) -> bool {
        false
    }
    fn is_red_sandstone(&self, _: StateId) -> bool {
        false
    }
    fn ore(&self, kind: OreKind, deepslate: bool) -> Option<StateId> {
        Some(STAGES_ORE + 2 * (kind as StateId) + StateId::from(deepslate))
    }
    fn sugar_cane(&self) -> Option<StateId> {
        Some(STAGES_CANE)
    }
}

struct StageChunk {
    cx: i32,
    cz: i32,
    data: Vec<StateId>,
}

impl StageChunk {
    fn initial(y: i32) -> StateId {
        if y <= STAGES_FLOOR {
            StagePalette.state(Block::Stone)
        } else if y <= SEA_TOP {
            StagePalette.water(0)
        } else {
            0
        }
    }

    fn new(cx: i32, cz: i32) -> Self {
        let col: Vec<StateId> = (STAGES_MIN_Y..STAGES_MIN_Y + STAGES_HEIGHT)
            .map(Self::initial)
            .collect();
        Self {
            cx,
            cz,
            data: col.repeat(256),
        }
    }

    fn reset(&mut self, cx: i32, cz: i32) {
        self.cx = cx;
        self.cz = cz;
        let col_len = STAGES_HEIGHT as usize;
        for ly in 0..col_len {
            self.data[ly] = Self::initial(STAGES_MIN_Y + ly as i32);
        }
        for c in 1..256 {
            self.data.copy_within(0..col_len, c * col_len);
        }
    }
}

impl ChunkWriter for StageChunk {
    fn chunk_x(&self) -> i32 {
        self.cx
    }
    fn chunk_z(&self) -> i32 {
        self.cz
    }
    fn biome(&self, _: i32, _: i32, _: i32) -> Biome {
        Biome::Plains
    }
    fn min_y(&self) -> i32 {
        STAGES_MIN_Y
    }
    fn height(&self) -> i32 {
        STAGES_HEIGHT
    }
    fn get(&self, x: i32, y: i32, z: i32) -> StateId {
        self.data[((z * 16 + x) * STAGES_HEIGHT + y) as usize]
    }
    fn set(&mut self, x: i32, y: i32, z: i32, id: StateId) {
        let ly = y - STAGES_MIN_Y;
        if (0..STAGES_HEIGHT).contains(&ly) {
            self.data[(((z & 15) * 16 + (x & 15)) * STAGES_HEIGHT + ly) as usize] = id;
        }
    }
}

struct StageNoise3(u64);

impl Noise3 for StageNoise3 {
    fn sample(&self, x: f64, y: f64, z: f64) -> f32 {
        let h = hash3(
            self.0,
            0x524f_5547_4833_5354,
            x.floor() as i32,
            y.floor() as i32,
            z.floor() as i32,
        );
        unit(h) * 2.0 - 1.0
    }
}

struct StagesRun {
    ns_populate: f64,
    ns_ensure_geom: f64,
    ns_river_plan: f64,
    ns_model_tops: f64,
    ns_islands_col: f64,
    ns_islands_write: f64,
    ns_strata_vein: f64,
    ns_field_sample: f64,
    strata_evals: u64,
    digest: u64,
}

fn run_stages_once(seed: u64) -> StagesRun {
    let roughness = Arc::new(StageNoise3(seed));
    let surface = KeenisSurface::new(seed, roughness);
    let islands = Islands::new(seed);
    let shaper = surface.shaper();
    let field = surface.field();
    let mut mock_chunk = StageChunk::new(0, 0);

    let mut ns_populate = 0.0;
    let mut ns_ensure_geom = 0.0;
    let mut ns_river_plan = 0.0;
    let mut ns_model_tops = 0.0;
    let mut ns_islands_col = 0.0;
    let mut ns_islands_write = 0.0;
    let mut ns_strata_vein = 0.0;
    let mut ns_field_sample = 0.0;
    let mut strata_evals = 0u64;
    let mut h = Fnv::new();

    for &(cx, cz) in &STAGES_CHUNKS {
        let start_x = cx * 16;
        let start_z = cz * 16;

        let m = Mark::now();
        let mut plan = KeenisChunkPlan::acquire_and_populate(cx, cz, &surface);
        ns_populate += elapsed_ns(&m);
        h.word(plan.final_h[0].to_bits());

        let m = Mark::now();
        plan.ensure_geom(&surface);
        ns_ensure_geom += elapsed_ns(&m);
        h.word(plan.geom[0].slope.to_bits());

        let m = Mark::now();
        let rplan = shaper.plan(cx, cz);
        ns_river_plan += elapsed_ns(&m);
        h.word(u32::from(rplan.any_column));

        let m = Mark::now();
        let tops = surface.model_tops_fast(cx, cz, Some(&rplan));
        ns_model_tops += elapsed_ns(&m);
        h.word(tops[TOPS_MARGIN][TOPS_MARGIN] as u32);

        let m = Mark::now();
        for lz in 0..16i32 {
            for lx in 0..16i32 {
                if let Some(c) = black_box(islands.column(start_x + lx, start_z + lz)) {
                    h.word(c.top as u32);
                }
            }
        }
        ns_islands_col += elapsed_ns(&m);

        mock_chunk.reset(cx, cz);
        let m = Mark::now();
        let wrote = black_box(islands.write_chunk(&mut mock_chunk, &StagePalette));
        ns_islands_write += elapsed_ns(&m);
        h.word(u32::from(wrote));

        let m = Mark::now();
        for lz in 0..16usize {
            let wz = start_z + lz as i32;
            for lx in 0..16usize {
                let wx = start_x + lx as i32;
                let top = tops[lz + TOPS_MARGIN][lx + TOPS_MARGIN];
                let fh = plan.field_height(&surface, lx, lz);
                for y in STAGES_MIN_Y..=top {
                    let blk = black_box(surface.strata_state_with_field_h(wx, y, wz, fh));
                    h.word(blk as u32);
                    strata_evals += 1;
                }
            }
        }
        ns_strata_vein += elapsed_ns(&m);

        let m = Mark::now();
        for lz in 0..16i32 {
            let fz = f64::from(start_z + lz);
            for lx in 0..16i32 {
                let c = black_box(field.sample_column(f64::from(start_x + lx), fz));
                h.word(c.height.to_bits());
            }
        }
        ns_field_sample += elapsed_ns(&m);

        KeenisChunkPlan::recycle(plan);
    }

    StagesRun {
        ns_populate,
        ns_ensure_geom,
        ns_river_plan,
        ns_model_tops,
        ns_islands_col,
        ns_islands_write,
        ns_strata_vein,
        ns_field_sample,
        strata_evals,
        digest: h.0,
    }
}

fn run_stages() {
    let seed = 42069u64;
    let n_runs: usize = std::env::var("BENCH_RUNS")
        .ok()
        .and_then(|v| v.parse().ok())
        .filter(|&n| n >= 1)
        .unwrap_or(1);
    let n_chunks = STAGES_CHUNKS.len();
    let total_cols = n_chunks * 256;

    let mut runs = Vec::with_capacity(n_runs);
    for _ in 0..n_runs {
        let r = thread::spawn(move || run_stages_once(seed))
            .join()
            .expect("stages thread");
        runs.push(r);
    }

    let report_stage = |name: &str, mut ns_vals: Vec<f64>| {
        ns_vals.sort_by(f64::total_cmp);
        let total_ns = ns_vals[ns_vals.len() / 2];
        let ns_col = total_ns / total_cols as f64;
        let ms_chunk = total_ns / (n_chunks as f64 * 1e6);
        let total_ms = total_ns / 1e6;
        println!(
            "RESULT mode=stages bench={name} median runs={n_runs} chunks={n_chunks} cols={total_cols} ns_per_col={ns_col:.1} ms_per_chunk={ms_chunk:.3} total_ms={total_ms:.1}"
        );
    };

    report_stage("populate", runs.iter().map(|r| r.ns_populate).collect());
    report_stage("ensure_geom", runs.iter().map(|r| r.ns_ensure_geom).collect());
    report_stage("river_plan", runs.iter().map(|r| r.ns_river_plan).collect());
    report_stage("model_tops_fast", runs.iter().map(|r| r.ns_model_tops).collect());
    report_stage("islands_column", runs.iter().map(|r| r.ns_islands_col).collect());
    report_stage("islands_write_chunk", runs.iter().map(|r| r.ns_islands_write).collect());
    report_stage("strata_vein", runs.iter().map(|r| r.ns_strata_vein).collect());
    report_stage("field_sample", runs.iter().map(|r| r.ns_field_sample).collect());
    report_stage(
        "all_stages_sum",
        runs.iter()
            .map(|r| {
                r.ns_populate
                    + r.ns_ensure_geom
                    + r.ns_river_plan
                    + r.ns_model_tops
                    + r.ns_islands_col
                    + r.ns_islands_write
                    + r.ns_strata_vein
                    + r.ns_field_sample
            })
            .collect(),
    );
    println!("stages_strata_evals={}", runs[0].strata_evals);
    println!("stages_digest={:#018x}", runs[0].digest);
}

fn main() {
    let mode = std::env::args().nth(1).unwrap_or_default();
    match mode.as_str() {
        "f9" => run::<F9>("f9"),
        "hydro" => run::<Hydro>("hydro"),
        "chunk" => run_chunk(),
        "stream" => run_stream(),
        "stages" => run_stages(),
        _ => eprintln!("usage: bench f9|hydro|chunk|stream|stages"),
    }
}
