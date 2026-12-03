# Architecture & Engineering Notes

Key implementation notes, invariants, and known trade-offs for `keenis-terrain`.

## Hydro (`src/hydro.rs`, `docs/HYDRO.md`)

- **Layered over Formula 9:** `KeenisHydro` layers on top of `KeenisField::sample_column` rather than re-implementing the height field. It runs the spill/down-pair/flux drainage DAG on the same lattice nodes via `src/field/hooks.rs`, modifying only `height` inside river/lake corridors and mountain gullies so terrain outside corridors stays bit-identical to `KeenisField`.
- **Lockstep hooks:** `field::hooks::hk_column_traced` mirrors `field.rs`'s column path to avoid recomputing warps and to expose pre-rock height for rock damping. If `field.rs` math ever changes, `hk_column_traced` must be updated in lockstep (enforced by unit tests comparing both bit-for-bit).
- **Ground-following water & tributary capture:** Edge profiles follow the carved ground (`HYDRO_VERSION >= 2`) with a world-metric slope cap (`water_slope = 0.97`), cross-channel water blending, tributary capture/junction snapping, estuary widening on level-0 sea mouths, and lake levels capped at the actual rim elevation (`HYDRO_VERSION = 3`).
- **Known limits:**
  - On steep mountain escarpments where terrain falls faster than `water_slope` (1.2–1.5 blocks/block over hundreds of blocks), the non-increasing slope cap produces deep gorges (trench depth up to ~77 blocks on extreme L1 stretches).
  - The `g6_water_columns_10x` test in `tests/hydro_continuity.rs` is `#[ignore]`d because the L0+L1 channel footprint in the 4096 spawn window is ~5.73x the phase-1 baseline (reaching 10x would require widening channels).
- **Relief map legend (`examples/river_map.rs`):**
  - Cyan `(0, 230, 235)`: lake column (`river_is_lake`)
  - Magenta `(235, 0, 235)`: split/anabranch channel (`river_is_split`, intentional bifurcation branch)
  - Light blue `(120, 175, 245)`: level-2 river
  - Dark blue `(40, 90, 230)`: level-0/1 river
  - Blue ramp: sea (`height < SEA_LEVEL`)

## Biome Feathering (`src/feather.rs`, `docs/FEATHER.md`)

- Operates on the 4-block quart grid (`FEATHER_RADIUS = 3`, `FEATHER_MAX_WIDTH = 1`) because the server's surface biome is fuzzy-zoomed with the world seed while the client only has the plain quart biome.
- Only feathers between `Grass`, `Sand`, `Terracotta`, and `Stone` top-block classes; snow-topped biomes, water floors, and special biomes return `Feather::Interior` and are untouched.
- `feather_take` provides a fast speckle-first path for callers that only need the biome when a column actually takes a neighbor.

## Surface & Feature Parity (`src/surface_rules.rs`, `src/strata.rs`, `src/trees.rs`, `src/seaweed.rs`, `src/parity.rs`)

- Column top-block selection, geological strata, underwater floors, seaweed, and tree placement sites are deterministic pure functions of inputs both the server and far view can compute identically (keyed from `terrain_seed` rather than the raw world seed).
- `SurfaceRules::top_block_lazy` skips evaluating the biome closure when elevation/slope rules (ledge, vegetation, strata) already determine the top block.

## Formula 10 Handshake Fold (`src/version.rs`, `docs/F10-BUMP.md`)

- `FORMULA_VERSION = 10` folds the three subsystem hashes into `params_hash(&Params)` in fixed order after `FORMULA_VERSION` and `CLIMATE_VERSION`:
  1. `hydro::default_hydro_params_hash()`
  2. `feather::feather_params_hash()`
  3. `parity::parity_hash()`
- Changing any subsystem version or parameter changes `default_params_hash()`, preventing mismatched server/client far-view handshakes.
