//! River-mouth representation and smooth lobe delta bars.
//!
//! River heads and mouths are decided on the hydro graph in `keenis_terrain::KeenisHydro`
//! (`mouths_in_rect` / `heads_in_rect`). Everything here is a pure, deterministic function of
//! world position and mouth geometry, cached on world-aligned cells in [`super::RiverShaper`] so
//! chunk generation order never matters.

use keenis_terrain::hash::value2;

use crate::{RC2_SEED, SEA_TOP, smoothstep};

/// World-aligned cell size (blocks) for caching real river mouths.
pub const MOUTH_CELL: i32 = 64;
/// Minimum continuous land river length (blocks) upstream of a mouth to qualify as a real mouth.
pub const MIN_UPSTREAM_LEN: f64 = 64.0;
/// Hard cap on delta bar reach seaward from the river mouth (blocks).
pub const DELTA_MAX_REACH: f64 = 40.0;
/// Deepest sea floor a delta bar may build on (within 3 blocks of `SEA_TOP = 62`).
pub const DELTA_MIN_N: i32 = 59;

const SALT_LOBE: u64 = 0x4d4f_5554_4800;

/// A verified river mouth where a real river centre-line crosses from land into the sea.
#[derive(Clone, Copy, Debug)]
pub struct Mouth {
    /// Coastline crossing position (world coordinates).
    pub x: f64,
    pub z: f64,
    /// Unit seaward direction vector (pointing from upstream land out into the ocean).
    pub dx: f64,
    pub dz: f64,
    /// Effective half-width of the river at the mouth.
    pub w_eff: f64,
    /// Seaward reach of delta bars from `(x, z)` (blocks, capped at [`DELTA_MAX_REACH`]).
    pub reach: f64,
    /// Mouth strength `ec` at `(x, z)`.
    pub ec: f64,
    /// Delta share `delta_k` at `(x, z)`.
    pub delta_k: f64,
    /// Graph upstream land arc length (blocks) from the farthest head to this mouth.
    pub upstream_len: f64,
}

impl Mouth {
    /// Delta strength `ec * delta_k` at this mouth.
    #[must_use]
    pub fn del(&self) -> f64 {
        self.ec * self.delta_k
    }
}

/// Evaluate one smooth elliptical lobe at local coordinates `(along, across)`.
fn eval_lobe(along: f64, across: f64, ca: f64, cc: f64, sa: f64, sc: f64, rot_rad: f64) -> f64 {
    let (da, dc) = (along - ca, across - cc);
    let (cos_r, sin_r) = (rot_rad.cos(), rot_rad.sin());
    let u = (da * cos_r + dc * sin_r) / sa;
    let v = (-da * sin_r + dc * cos_r) / sc;
    let r2 = u * u + v * v;
    if r2 >= 1.0 {
        return 0.0;
    }
    let s = 1.0 - r2;
    s * s * (3.0 - 2.0 * s)
}

/// Smooth lobe-shaped delta bar bed height at sea column `(x, z)` for a verified delta [`Mouth`].
///
/// Returns `Some(bed)` in `(natural + 1)..=63` when `(x, z)` lies on a smooth delta lobe over
/// shallow water (`natural >= DELTA_MIN_N`), or `None` outside the lobes / deeper water.
/// Edges slope gradually from `63` (core) -> `62` (flush) -> `60..=61` (submerged apron) -> sea floor.
#[must_use]
pub fn delta_lobe_bed(m: &Mouth, x: i32, z: i32, natural: i32) -> Option<i32> {
    if !(DELTA_MIN_N..SEA_TOP).contains(&natural) || m.del() <= 0.5 {
        return None;
    }
    let rx = f64::from(x) - m.x;
    let rz = f64::from(z) - m.z;
    let dist = rx.hypot(rz);
    if dist > m.reach {
        return None;
    }
    let along = rx * m.dx + rz * m.dz;
    let across = -rx * m.dz + rz * m.dx;
    if along < -3.0 {
        return None;
    }

    // Mild low-frequency organic warp (wavelength 24 blocks, amplitude <= 2.2 blocks) so lobes
    // have natural curves without ever creating thin 1-2 block noise ridges.
    let (fx, fz) = (f64::from(x), f64::from(z));
    let wa = 2.0 * f64::from(value2(RC2_SEED, SALT_LOBE, fx / 24.0, fz / 24.0));
    let wc = 2.0 * f64::from(value2(RC2_SEED, SALT_LOBE + 1, fx / 24.0, fz / 24.0));
    let a = along + wa;
    let c = across + wc;

    // Deterministic slight asymmetry per mouth so left/right bars don't look mirrored.
    let asym = f64::from(value2(RC2_SEED, SALT_LOBE + 2, m.x / 64.0, m.z / 64.0));
    let reach = m.reach;
    let w_chan = (0.42 * m.w_eff).clamp(2.5, 5.5);

    // Left flanking bar (min semi-minor axis 3.5 -> width >= 7 blocks, no slivers).
    let s1 = eval_lobe(
        a,
        c,
        (0.36 + 0.05 * asym) * reach,
        w_chan + (0.28 * reach).clamp(4.0, 8.5),
        (0.34 * reach).clamp(5.0, 13.0),
        (0.22 * reach).clamp(3.5, 7.0),
        0.38,
    );
    // Right flanking bar.
    let s2 = eval_lobe(
        a,
        c,
        (0.40 - 0.05 * asym) * reach,
        -(w_chan + (0.27 * reach).clamp(4.0, 8.5)),
        (0.32 * reach).clamp(5.0, 12.5),
        (0.21 * reach).clamp(3.5, 7.0),
        -0.35,
    );
    // Central mouth bar / shoal further seaward (when the mouth is wide enough).
    let s3 = if reach >= 16.0 {
        eval_lobe(
            a,
            c,
            0.66 * reach,
            1.8 * asym,
            (0.24 * reach).clamp(4.0, 9.0),
            (0.26 * reach).clamp(4.0, 9.0),
            0.12 * asym,
        )
    } else {
        0.0
    };

    let mut val = s1.max(s2).max(s3);
    if val <= 0.0 {
        return None;
    }

    // Keep the main channel entrance clear near the mouth.
    if along < 0.48 * reach {
        let chan_clear = smoothstep(w_chan - 0.5, w_chan + 2.0, across.abs());
        let entrance = 1.0 - smoothstep(0.32 * reach, 0.48 * reach, along);
        val *= 1.0 - entrance * (1.0 - chan_clear);
    }

    // Smooth outer distance taper so bars vanish cleanly by `reach`.
    val *= 1.0 - smoothstep(0.75 * reach, reach, dist);
    if val <= 0.08 {
        return None;
    }

    // Smoothly slope from `natural` up to `63` (core), `62` (shoulder), `60..=61` (submerged apron).
    let target = f64::from(natural) + val * (f64::from(63 - natural) + 0.5);
    let bed = (target.floor() as i32).min(63);
    (bed > natural).then_some(bed)
}
