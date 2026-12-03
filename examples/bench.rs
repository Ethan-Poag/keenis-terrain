// SPDX-License-Identifier: MIT
//! Single-thread terrain sampler bench. Usage: `bench f9` or `bench hydro`.
//!
//! A sampler is anything implementing [`Sampler`]; `run` is generic over it so a second
//! formula can be plugged in by adding a type and a match arm in `main`.

use keenis_terrain::{KeenisField, KeenisHydro};
use std::hint::black_box;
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

/// A start mark: wall clock, and the thread's on-CPU time (`/proc/thread-self/schedstat`).
/// With `BENCH_CPU=1` the on-CPU time is reported instead of wall time, so preemption by other
/// jobs on a loaded machine does not count (cache and SMT contention still do).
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
fn ns_per_col(start: &Mark, cols: usize) -> f64 {
    let n = f64::from(u32::try_from(cols).unwrap_or(u32::MAX));
    if std::env::var_os("BENCH_CPU").is_some() {
        (cpu_ns() - start.1) as f64 / n
    } else {
        start.0.elapsed().as_secs_f64() * 1e9 / n
    }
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

    // Hash of the integer grid, fresh field.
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

fn main() {
    let mode = std::env::args().nth(1).unwrap_or_default();
    match mode.as_str() {
        "f9" => run::<F9>("f9"),
        "hydro" => run::<Hydro>("hydro"),
        _ => eprintln!("usage: bench f9|hydro"),
    }
}
