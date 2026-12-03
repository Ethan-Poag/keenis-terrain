# keenis-terrain

I built `keenis-terrain` as the single shared Rust crate for the Keenis terrain generator, drainage/river network, climate math, biome feathering, snow coverage, and surface/feature parity rules. Both the Pumpkin server and the Keenis client (far view) depend on this crate so they evaluate the exact same deterministic pure functions instead of maintaining hand-synced copies.

## How Pumpkin and the Keenis Client Use It

- **Pumpkin server (`keenis-pumpkin`):** Wraps `KeenisField` and `KeenisHydro` inside worldgen density functions and surface/feature builders, deriving `terrain_seed` and `climate_seed` via `seeds` so the server never has to expose the raw world seed. It calls `surface_rules`, `strata`, `feather`, `snow_tiers`, `snow_band`, `freeze`, `trees`, and `seaweed` to place real chunk terrain and features deterministically.
- **Keenis client (far view):** Receives the derived `terrain_seed` and `climate_seed` during the far-view handshake and samples `KeenisField`, `KeenisHydro`, `surface_model`, `climate`, `feather`, `surface_rules`, `strata`, `snow_tiers`, `freeze`, `trees`, and `seaweed` directly per column or LOD cell. Because both sides run the same crate with pinned version constants and hashes, far-view terrain matches generated chunks bit-for-bit.

## Modules

- `field`: Macro height field and climate channels (`KeenisField`, `Params`, `Column`, `Channel`, `SEA_LEVEL`).
- `hydro`: Drainage DAG, ground-following river profiles, tributary capture, lake rim capping, and estuaries (`KeenisHydro`, `HydroParams`, `HydroColumn`).
- `seeds`: One-way `terrain_seed` and `climate_seed` derivation from a world seed or per-world secret (`sha2`).
- `climate`: Datapack climate math (`temperature`, `vegetation`, `depth`, `desert_fix_weight`, `clamped_map`) in the server's exact `f32`/`f64` operation order.
- `surface_model`: Roughness surface model (`surface_y`, `surface_cell`, `surface_y_coarse`).
- `surface_rules`, `strata`, `blocks`, `hash`, `seaweed`, `trees`, `parity`: Deterministic surface block selection, geological strata, underwater floors, seaweed, and tree placement sites shared by real chunks and far view.
- `feather`: Quart-grid biome top-block feathering (`FEATHER_VERSION`, `feather`, `feather_take`).
- `dither`, `snow_tiers`, `snow_band`, `freeze`: Height-threshold jitter, six-tier snow noise, alpine snow band, and freeze coverage.
- `version`: Handshake version constants and `params_hash`.
- `surface` *(feature `client-surface`)*: Client-only fallback surface classifier (`TopBlock`, `BiomeKind`, `classify`, `ground_class`).

## Versioning & Handshake Contract (`PLAN_VERSION` / `HYDRO_VERSION`)

Output from this crate is bit-for-bit part of the server/client contract. Any change to the terrain math, drainage graph, feathering, or surface parity rules must bump the corresponding version constant so mismatched server and client builds never draw incompatible far terrain or river plans:

- `FORMULA_VERSION` (`10`) and `CLIMATE_VERSION` (`3`) in `src/version.rs`.
- `HYDRO_VERSION` (`4`, with graph-based river heads and shoreline-clipped mouths) in `src/hydro.rs`, hashed via `hydro_params_hash` / `EXPECTED_HYDRO_PARAMS_HASH`.
- `FEATHER_VERSION` (`1`) in `src/feather.rs` and `PARITY_VERSION` (`1`) in `src/parity.rs`.
- `params_hash(&Params)` / `EXPECTED_PARAMS_HASH` in `src/version.rs` folds `FORMULA_VERSION`, `CLIMATE_VERSION`, `default_hydro_params_hash()`, `feather_params_hash()`, `parity_hash()`, and every `Params` field (never the seed) in fixed order using FNV-1a.
- Downstream river-plan and far-view handshakes (`PLAN_VERSION` on the server/client plan protocol, paired with `HYDRO_VERSION`, `FORMULA_VERSION`, and `EXPECTED_PARAMS_HASH` from this crate) require both sides to agree on these constants before enabling far-view rendering or river-plan streaming.

## Features

- `default`: Core terrain, hydro, climate, snow, feathering, and surface/feature parity modules.
- `client-surface`: Enables `surface` (the client's 6-kind heuristic fallback classifier).
- `serde`: Derives `Serialize` / `Deserialize` on `Column`, `Channel`, and `Params`.
- `test-support`: Exposes the hydro network audit API (`NetworkAudit`, `network_edges`, `lake_nodes`, `trace_channels`) and enables the `bench` and `river_map` examples.

## Running Tests & Checks

```bash
# Default test suite
cargo test --release

# Full test suite including hydro continuity, gates, and metrics (test-support + client-surface + serde)
cargo test --release --all-features

# Lints and formatting
cargo clippy --all-targets --all-features -- -D warnings
cargo fmt --check
```

Note: `tests/hydro_continuity.rs` includes one `#[ignore]`d test (`g6_water_columns_10x`) documenting an intentionally unreached 10x water-column ratio; all other tests run by default under `--all-features`.

## License & Third-Party Attributions

This crate is licensed under the [MIT License](LICENSE) (Copyright © 2026 Ethan Poag). Every source file in this repository is original or derived only from MIT-compatible / public-domain sources, with no Mojang, GPL, LGPL, or MPL code:

- `src/strata.rs`: Ported from Pumpkin's `strata.rs` (MIT License) and adapted to use this crate's deterministic `det_sin` / `det_cos` and `terrain_seed`.
- `src/snow_tiers.rs`: Uses Peter John Acklam's rational approximation for the inverse standard normal CDF (`norm_inv`, public domain).
- `src/hash.rs`, `src/version.rs`, `src/hydro.rs`: Use standard public-domain hashing primitives (SplitMix64 finalizer and FNV-1a).
- Cargo dependencies: `sha2` (MIT OR Apache-2.0), optional `serde` (MIT OR Apache-2.0), dev-dependency `png` (MIT OR Apache-2.0).
