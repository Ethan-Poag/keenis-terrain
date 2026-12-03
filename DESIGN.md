# `keenis-terrain` — Shared Terrain Formula Crate Design

**Date:** 2026-11-25  
**Status:** Design implemented  
**Author:** Ethan  
**License:** MIT (`SPDX-License-Identifier: MIT`), compatible with Pumpkin (`MIT` / `GPL-3.0`) and Keenis Client / Horizon (`LGPL-3.0-or-later`). Clean-room code; contains zero Mojang or Horizon source (with `src/strata.rs` ported from Pumpkin's MIT-licensed `strata.rs`).

---

## 1. Motivation & Survey of Both Copies

Currently, the Keenis terrain formula (Formula 9 / Climate 3) is maintained as **two hand-synced copies** across `keenis-pumpkin` (`terrain-v7-mix-f9`) and Horizon / Keenis Client (`keenis-farview-mix-f9`), connected only by a handshake `params_hash` (`0x9b5b_9d48_98cf_3bc7`) and manual golden tests. Every formula tweak requires porting code twice, copying files verbatim, and re-running far-vs-real proofs twice.

### 1.1 Client Copy (`farview/mix/horizon` on `keenis-farview-mix-f9`)
- `crates/keenis-field/` (workspace crate, `std` + `sha2 = "0.10"`, MIT):
  - `src/lib.rs`: `FORMULA_VERSION = 10`, `CLIMATE_VERSION = 3`, `params_hash`, `default_params_hash`, `GOLDEN_PARAMS_HASH = 0x9b5b_9d48_98cf_3bc7`, `GOLDEN`, `GOLDEN_TERRAIN_SEED`.
  - `src/field.rs`: `SEA_LEVEL`, `Column`, `Channel`, `Params`, `KeenisField` (`new`, `with_params`, `shared`, `sample_height`, `sample_column`), thread-local grid/column caches (`NODES`, `SEGS`, `DOWN`, `ORDER`, `COLS`, `SHORE_GRID`).
  - `src/seeds.rs`: `TERRAIN_LABEL`, `CLIMATE_LABEL`, `derive`, `terrain_seed`, `climate_seed`.
  - `src/snow_tiers.rs`: `HASH_MASK`, `LAM`, `AMP`, `X_OFF`, `Z_OFF`, `COVERAGE_CLIP`, `INV_NORM_LEN`, `mix32`, `fade`, `norm_inv`, `norm_cdf`, `inv_norm_table`, `gauss`, `layer`, `tier_sum`, `snow_fraction`, `snow_threshold`, `cell_hash`, `cell_centre`, `cell_snows`.
  - `src/surface_model.rs`: `MIN_Y`, `CELL_XZ`, `CELL_Y`, `FINE_MAX_WIDTH`, `FieldColumn`, `surface_y`, `surface_cell`, `surface_y_coarse` (pure closures, zero engine deps).
  - `src/surface.rs`:
    - Shared constants & math: `SNOW_LINE`, `SNOW_FULL`, `SNOW_GENTLE_SLOPE`, `STEEP_SLOPE`, `FREEZE_START`, `FREEZE_FULL`, `snow_coverage`, `freeze_ramp`, `freeze_coverage`, `value_dither`, `JITTER_*`, `height_threshold_jitter`, `jittered_threshold`, `snow_dither`, `cell_snows`, `snows`, `slope`.
    - Client-only fallback heuristic (zero Horizon deps): `ROCK_LOW`, `ROCK_FROM`, `TopBlock`, `BiomeKind`, `Top`, `classify`, `ground_class`.
- `crates/horizon-client-render/src/keenis_climate.rs`:
  - Hand-duplicates the datapack density functions from `keenis/gen_terrain_pack.py` / `terrain-pack` JSONs: `clamped_map`, `coord`, `desert_fix_weight`, `VEGETATION_XZ_SCALE`, `temperature` base/tail/lapse (`KeenisYGradientFunction` 300..2200 -> 0..-1.4 on `y - jitter`), `vegetation` clamp/scale, `depth` (`0.0078125 * surface_height + clamped_map(y, -64..2032, 0.5..-15.875)`), `surface_height` clamp `[-56, 1960]`.
  - Engine-specific part: `horizon_core::noise::NoiseStack` (`parity_noise`), `ClimateIndex`, `overworld.json` loading.
- `crates/horizon-client-render/src/keenis_far.rs`:
  - Duplicates `FREEZE_BLEND = 32`, `lerp`, `blend`, `NO_PRECIPITATION_TEMPERATURE` (inside `BiomeFreeze`).
  - Engine-specific part: `KeenisFieldSource` (`LodSource`), `KeenisComposite`, `Palette`, `CellCache`, `FarviewDeltaStore` integration, `BiomeFreeze` reading Horizon's `BiomeTemperatureSettings`.
- `crates/horizon-client-render/src/keenis_farview.rs` & `crates/horizon-client/src/game/network/remote/farview.rs`:
  - `keenis_farview.rs` hardcodes `FORMULA_VERSION = 10` and `EXPECTED_PARAMS_HASH = 0x9b5b_9d48_98cf_3bc7` separately from `keenis_field`.

### 1.2 Pumpkin Copy (`farview/mix/keenis-pumpkin` on `terrain-v7-mix-f9`)
- `crates/pumpkin-world/src/generation/`:
  - **Verbatim copies (0-byte diff vs `keenis-field`):**
    - `keenis_field.rs` == `keenis-field/src/field.rs`
    - `keenis_seeds.rs` == `keenis-field/src/seeds.rs` (note: `terrain-v7-secret` branch adds `derive_from_secret`, `terrain_seed_from_secret`, `climate_seed_from_secret`)
    - `keenis_snow_tiers.rs` == `keenis-field/src/snow_tiers.rs` (enforced by a SHA-256 test in `keenis_dither.rs`)
    - `keenis_surface_model.rs` == `keenis-field/src/surface_model.rs`
  - **Hand-duplicated math/constants:**
    - `keenis_dither.rs`: duplicates `value_dither`, `JITTER_*`, `height_threshold_jitter`, `jittered_threshold` (`// ---- end shared ----`), plus a `#[cfg(test)] JITTER_DISABLED` atomic switch and `surface_jitter` wrapper.
    - `keenis_snow_band.rs`: duplicates `SNOW_LINE`, `SNOW_FULL`, `SNOW_GENTLE_SLOPE`, `STEEP_SLOPE`, `snow_coverage`, `slope`, plus `SLOPE_STEP = 4.0`, `column_coverage`, `column_snows`.
    - `keenis_freeze.rs`: duplicates `FREEZE_START`, `FREEZE_FULL`, `FREEZE_BLEND`, `NO_PRECIPITATION_TEMPERATURE`, `freeze_ramp`, `freeze_coverage`, `lerp`, `blend`, plus Pumpkin-specific `temperature_at(&Biome, ...)`, `KeenisFreezeSource`, `KeenisFreezeSampler`.
  - **Pumpkin-only integration:**
    - `datapack/density_function.rs`: parses `"keenis:field"` and `"keenis:y_clamped_gradient"`.
    - `noise/router/density_function/misc.rs`: `KeenisFieldFunction` (wraps `Arc<KeenisField>` + `Channel`), `KeenisYGradientFunction` (evaluates `clamped_map` on `y - surface_jitter(x, z)`).
    - `noise/router/proto_noise_router.rs`: constructs `KeenisFieldFunction` with `terrain_seed` when `random_config.keenis_rekey` is on; detects `router_has_keenis_field`.
    - `generation/mod.rs`: `GlobalRandomConfig::keenis_rekey`, `KEENIS_CLIMATE_NOISES`, `KEENIS_TERRAIN_NOISES`, `deriver_for`.
    - `datapack/material_rule.rs` & `surface/mod.rs`: parses `"keenis:snow_tiers"`, evaluates `test_keenis_snow_tiers` (`column_snows`) and `test_above_y_material` (adds `surface_jitter` when `anchor > sea_level && keenis_rekey`).
    - `feature/features/freeze_top_layer.rs`: uses `KeenisFreezeSource::sampler` + `cell_snows(freeze.coverage_at(x, y, z), x, z, 1)`.
- `keenis/gen_terrain_pack.py` & `keenis/terrain-pack/.../*.json`: defines the datapack climate/depth/surface JSON graph (`temperature.json`, `vegetation.json`, `vegetation_raw.json`, `desert_fix_weight.json`, `depth.json`, `surface_height.json`).

### 1.3 Differences, Dependencies, and Constraints
- **`std` vs `no_std`:** Neither side is `no_std`. `KeenisField` uses `std::cell::RefCell` + `std::collections::HashMap` thread-local caches and `std::sync::Mutex`; `snow_tiers` uses `std::sync::OnceLock` and `f64::{ln, exp, sqrt}`; `pumpkin-world` uses `tokio`/`rayon`; `horizon-client-render` uses `std`/`wgpu`. Requiring `std` + `sha2 = "0.10"` only is ideal.
- **`f64` vs `f32` precision & operation order:**
  - Macro field & six-tier snow run in `f64` and round to `f32` at outputs (`Column`, `snow_threshold`).
  - Climate density math runs in `f32` in Pumpkin's exact operation order (`mul` short-circuits `a == 0.0`, Hermite spline uses `mul_add`, `clamped_map` computes `(value - from) / (to - from)` and `new_from + delta * (new_to - new_from)` in `f64` then casts `as f32` once). These contracts must be preserved bit-for-bit.
- **Rust MSRV & Lints:**
  - Horizon workspace: `edition = "2024"`, `rust-version = "1.95"`.
  - Pumpkin workspace: `edition = "2024"`, `rust-version = "1.97"`, strict `[workspace.lints.clippy]` (`all/nursery/pedantic/cargo = deny`, `unwrap_used/expect_used/panic = deny`).
  - `keenis-terrain` must target `edition = "2024"`, `rust-version = "1.95"` and pass `clippy::all` + `clippy::pedantic` cleanly with zero `unwrap`/`expect`/`panic` in library code.
- **Pumpkin's density graph vs Client's direct sampling:**
  - Pumpkin wraps `Arc<KeenisField>` inside `KeenisFieldFunction` nodes in `ProtoNoiseRouter`/`ChunkNoiseRouter` and evaluates 3D volumes (`sample_volume`) with `y` innermost, filling `size_y` per `(x, z)` column.
  - The client samples `KeenisField` + `surface_model` + `climate` + `snow_tiers` directly per `(x, z)` column or LOD cell (`width` 1..64).

---

## 2. Crate Design: `keenis-terrain`

### 2.1 Package Metadata (`Cargo.toml`)
```toml
[package]
name = "keenis-terrain"
version = "0.1.0"
edition = "2024"
rust-version = "1.95"
license = "MIT"
description = "Shared Keenis terrain formula, climate math, surface model, and snow-tier contract for Pumpkin and Keenis Client"

[dependencies]
sha2 = "0.10"
serde = { version = "1", features = ["derive"], optional = true }

[features]
default = []
# Client-only 6-kind heuristic fallback classifier (TopBlock, BiomeKind, classify, ground_class).
client-surface = []
serde = ["dep:serde"]
```

### 2.2 Module Layout & Public API
```text
keenis-terrain/
├── Cargo.toml
├── LICENSE              # MIT (c) 2026 Ethan Poag
├── DESIGN.md
└── src/
    ├── lib.rs           # Re-exports core types + version constants
    ├── version.rs       # FORMULA_VERSION, CLIMATE_VERSION, EXPECTED_PARAMS_HASH, params_hash
    ├── field.rs         # KeenisField, Params, Column, Channel, SEA_LEVEL
    ├── seeds.rs         # derive, terrain_seed, climate_seed (+ derive_from_secret)
    ├── dither.rs        # value_dither, height_threshold_jitter, jittered_threshold, JITTER_*
    ├── snow_tiers.rs    # Six-tier snow noise, norm_inv, norm_cdf, inv_norm_table, cell_snows
    ├── snow_band.rs     # SNOW_LINE..SLOPE_STEP, snow_coverage, slope, column_coverage, column_snows
    ├── freeze.rs        # FREEZE_START, FREEZE_FULL, FREEZE_BLEND, freeze_ramp, freeze_coverage, lerp, blend
    ├── surface_model.rs # Roughness surface model (MIN_Y, CELL_XZ/Y, surface_y, surface_cell, surface_y_coarse)
    ├── climate.rs       # Shared datapack climate constants & f32/f64-exact ops (clamped_map, desert_fix_weight, temp/veg/depth)
    └── surface.rs       # #[cfg(feature = "client-surface")]: TopBlock, BiomeKind, Top, classify, ground_class
```

Key root re-exports in `src/lib.rs`:
- `pub use field::{Channel, Column, KeenisField, Params, SEA_LEVEL};`
- `pub use version::{CLIMATE_VERSION, EXPECTED_PARAMS_HASH, FORMULA_VERSION, default_params_hash, params_hash};`

### 2.3 Single Source of Truth for Constants & `params_hash`
- `version.rs` is the sole owner of:
  - `pub const FORMULA_VERSION: u32 = 10;`
  - `pub const CLIMATE_VERSION: u32 = 3;`
  - `pub const EXPECTED_PARAMS_HASH: u64 = 0x9b5b_9d48_98cf_3bc7;`
  - `pub fn params_hash(p: &Params) -> u64` and `pub fn default_params_hash() -> u64`.
- **Golden Tests in `keenis-terrain`:**
  - `params_hash_is_stable_and_sensitive` (asserts `default_params_hash() == EXPECTED_PARAMS_HASH`).
  - `golden_heights` and `golden_heights_terrain_seed` (bit-exact `f32::to_bits`).
  - `derive_is_pinned` and `derive_from_secret_is_pinned`.
  - `dither_and_jitter_golden` (`DITHER_GOLDEN` bit-exact) + `jitter_is_bounded`.
  - `snow_tiers_golden` (`SNOW_GOLDEN`, `FRACTION_GOLDEN`, `SNOWS_GOLDEN` bit-exact) + mean/extreme checks.
  - `freeze_ramp_and_coverage` + `bilinear_blend_is_continuous`.
  - `surface_model` cell-equals-columns fuzz test.
  - `climate` pure-math golden checks (`desert_fix_weight`, `clamped_map`, `temperature_base_and_tail`, `depth_at_y`).
- **Consumer checks:**
  - Pumpkin's `tests_keenis_terrain` asserts `keenis_terrain::default_params_hash() == keenis_terrain::EXPECTED_PARAMS_HASH` and validates that `keenis/terrain-pack` JSON constants (`temperature.json`, `vegetation.json`, `desert_fix_weight.json`, `depth.json`, `surface_height.json`) match `keenis_terrain::climate` constants.
  - Client's `keenis_farview.rs` deletes its hardcoded `FORMULA_VERSION` and `EXPECTED_PARAMS_HASH` constants and re-exports `keenis_terrain::{FORMULA_VERSION, EXPECTED_PARAMS_HASH}`.

### 2.4 Pumpkin Integration (Zero Speed Regression)
1. **Cross-crate inlining:** Every per-column / per-block hot function in `keenis-terrain` (`KeenisField::sample_column`, `sample_height`, `Column::get`, `dither::{value_dither, height_threshold_jitter, jittered_threshold}`, `snow_tiers::{mix32, fade, gauss, layer, tier_sum, snow_threshold, cell_hash, cell_snows}`, `snow_band::{snow_coverage, slope, column_coverage, column_snows}`, `freeze::{freeze_ramp, freeze_coverage, lerp, blend}`, `climate::clamped_map`) MUST carry `#[inline]` so LLVM inlines across crate boundaries even in non-LTO profiles (`--profile fast`, `dev`/test).
2. **Density functions (`misc.rs`):**
   - `KeenisFieldFunction` holds `Arc<keenis_terrain::KeenisField>` (via `KeenisField::shared(seed)`) and `keenis_terrain::Channel`. In `sample_volume`, it samples `self.field.sample_column` once per `(x, z)` and fills the `size_y` slice.
   - `KeenisYGradientFunction` samples `surface_jitter(x, z)` once per `(x, z)` column in `sample_volume`, then calls `keenis_terrain::climate::clamped_map(f64::from(y) - f64::from(jitter), d.from_y, d.to_y, d.from_value, d.to_value)` across `y`.
3. **Test-only jitter toggle:** Keep `#[cfg(test)] pub static JITTER_DISABLED: AtomicBool` and a tiny `#[inline]` `surface_jitter(x, z)` helper in `pumpkin-world` (calling `keenis_terrain::dither::height_threshold_jitter(x, z)` unconditionally in non-test builds so release code has zero atomic load/branch).
4. **Deletes (subtract, don't add):** Remove `keenis_field.rs`, `keenis_seeds.rs`, `keenis_snow_tiers.rs`, `keenis_surface_model.rs`, `keenis_snow_band.rs`, and remove the shared blocks from `keenis_dither.rs` and `keenis_freeze.rs` (plus the old SHA-256 file-copy test).

### 2.5 Client Integration & Ship Gate: Recapture Far-View Efficiency
- Replace `crates/keenis-field` in `horizon` with `keenis-terrain` (`features = ["client-surface"]`). Delete `crates/keenis-field` completely.
- `keenis_climate.rs` delegates `clamped_map`, `coord`, `desert_fix_weight`, temperature/vegetation/depth equations, and `height_threshold_jitter` to `keenis_terrain::{climate, dither}`.
- `keenis_far.rs` delegates `FREEZE_BLEND`, `freeze_coverage`, `lerp`, `blend`, `snow_coverage`, `slope`, `cell_snows`, `surface_model`, and `surface` to `keenis_terrain`.

#### Ship Gate: Snow-Edge Cost <= 1.2x Pre-Snow-Edge Baseline
Baseline measurement (`far_surface_cost`):
- `width 1`: baseline `28,107 ns/col` vs snow-edge `26,999 ns/col` (0.96x)
- `width 4`: baseline `47,231 ns/col` vs snow-edge `143,818 ns/col` (**3.04x**)
- `width 16`: baseline `54,558 ns/col` vs snow-edge `146,418 ns/col` (**2.68x**)
- `width 32`: baseline `61,034 ns/col` vs snow-edge `148,884 ns/col` (**2.44x**)
- `width 64`: baseline `76,059 ns/col` vs snow-edge `182,842 ns/col` (**2.40x**)

**Root cause:** On `width > 1`, `KeenisFieldSource::surface_cell` calls `snow_cover_at` at all 4 corners `(x, z), (x+w, z), (x, z+w), (x+w, z+w)`, and each `snow_cover_at` does 3 `field.sample_column` calls + `freeze_coverage_at` (4 uncached `climate.biome_at_quart` KD-tree lookups = 16 extra climate lookups per cell), even when the cell is completely outside the alpine snow band and freeze band, and without reusing adjacent cells' `FREEZE_BLEND = 32` corner biomes or corner coverages across a tile.

**Target (Ship Gate):** `surface_cell` cost **<= 1.2x** the pre-snow-edge `surface_center` baseline on **every** cell width (`1, 4, 16, 32, 64`), with **bit-exact** output against all `snow_tiers` golden tests (`SNOW_GOLDEN`, `FRACTION_GOLDEN`, `SNOWS_GOLDEN`).

**Optimization plan (ordered by safety & impact):**
1. **Per-tile `CellCache` caching (exact):**
   - Cache freeze-grid corner biomes `(gx, gz, qy) -> u16` inside `CellCache` (on a tile of width-`w` cells, `FREEZE_BLEND = 32` means consecutive cells share the same freeze-grid corners repeatedly) and cache corner `(x, z) -> (band, freeze)` coverages across adjacent cells in the tile.
2. **Early return when clearly 0/1 or outside bands (exact):**
   - In `snow_tiers`: fast-path `coverage <= 0.0` -> `false`/`0.0`, `coverage >= 1.0` -> `true`/`1.0`, and `coverage == 0.5` -> `thresh = 0.0` (avoids `norm_inv` `ln`/`sqrt`). When `width == 1` (`hi2 == 0.0`), avoid `norm_cdf` when `lo` vs `norm_inv(cov)` is equivalent and bit-exact against `SNOWS_GOLDEN` / `SNOW_GOLDEN`.
   - In `surface_cell`: if the cell's bounding region is provably outside both the alpine snow band (max reachable height < `SNOW_LINE`) and the freeze band (all bounding `FREEZE_BLEND` corners have non-freezing temperature / `freeze_coverage == 0.0` at the highest reachable `y`), skip the 4 corner `snow_cover_at` calls completely (`band = 0.0`, `freeze = 0.0`). Similarly skip corner `band` / `freeze` independently when clearly 0 or 1.
3. **Avoid repeated `norm_inv` / `norm_cdf` calls:**
   - Only invoke `norm_inv` / `norm_cdf` when `0.0 < coverage < 1.0` and `hi2 > 0.0` (or fast-path exact common values like `0.5`).
4. **Skip fine tiers far below cell width (only if needed after 1–3):**
   - `tier_sum` already skips `lam < 2 * width` (only accumulating constant variance `hi2`). Any further tier skipping is allowed only if proven to keep error below one `cell_hash` step (`1/4096`) and keep all golden tests bit-exact.

---

## 3. Repository & Integration Workflow

- **Dependency Pinning:** Both `keenis-pumpkin` and `keenis-client` depend on `keenis-terrain` via explicit `git` + `rev = "<sha>"` pins in `Cargo.toml` + `Cargo.lock`.
- **Client Integration:** Land the client migration as a focused change on `keenis-client` (deleting `crates/keenis-field`, pinning `keenis-terrain`, updating `keenis_far.rs` / `keenis_climate.rs` / `keenis_farview.rs`, and applying the `CellCache` snow-edge optimization) so downstream client forks can pull the exact same pinned commit.

---

## 4. Key Risks & Mitigations

1. **Private Git Cargo auth:** When `keenis-terrain` is hosted in a private repository, configure `[net] git-fetch-with-cli = true` in `~/.cargo/config.toml` (or SSH keys) to fetch the dependency. During local-commit-only verification before commits are pushed, use Cargo's `--config patch...` override rather than editing `Cargo.toml` away from the `git` + `rev` pin.
2. **Cross-crate inlining under non-LTO profiles:** `horizon` uses `--profile fast` (`lto = false`) for local builds and `cargo test`. Missing `#[inline]` on `keenis-terrain` hot paths would regress both `fast` client builds and tests. Mitigated by `#[inline]` on all hot functions and before/after benchmarks on both sides.
3. **Pumpkin's strict workspace Clippy lints:** `pumpkin-world` denies `clippy::pedantic`, `nursery`, `unwrap_used`, `expect_used`, `panic`. Keeping `keenis-terrain` clean under `clippy::pedantic` prevents friction and keeps code quality uniform.

---

## 5. Update 2026-11-25 — Formula 9 extraction notes

What changed for the crate:
- **`slope_hold` is gone** on both sides. Freeze coverage is no longer scaled by slope; do not add it to `freeze.rs`.
- **Side-ramp and snow tagging are client drawing** (`keenis_far.rs`, `gfx/lod.rs`, `lod/mesh.rs`, `terrain.wgsl`). They stay in the client and are not part of `keenis-terrain`.
- **`keenis-field/src/trees.rs`** (far trees: 5-block grid, per-biome mix, pure hash of position, MIT) moves into the crate as `trees`.
- **Local wiring first:** both consumers can test against a local path dependency before switching to a `git` + `rev` pin once the crate commit is pushed.

### Gates (all must pass)
1. `default_params_hash() == EXPECTED_PARAMS_HASH` on the crate, Pumpkin and the client.
2. Formula 9 proof numbers unchanged: snow 99.15% grid / 94.08% snow edges, biome 100%, height model mean |dh| 0.20.
3. No Pumpkin regression: all keenis unit tests, the hopper GameTests, and chunk-gen bench within noise of before.
4. Snow-edge cost: `surface_cell` at most 1.2x the pre-snow-edge `surface_center` baseline on every width (1, 4, 16, 32, 64), with identical output (hash of `surface_cell` over a fixed grid before == after).
5. `snow_tiers` golden-value tests in the crate (`SNOW_GOLDEN`, `FRACTION_GOLDEN`, `SNOWS_GOLDEN`).

Next after this: biome feathering.
