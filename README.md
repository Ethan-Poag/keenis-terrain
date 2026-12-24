# keenis-terrain

Custom Minecraft world generation for tall worlds, written in Rust. It is the terrain engine behind **Keenis**, a friends' server that runs on [Pumpkin](https://github.com/Pumpkin-MC/Pumpkin), a Rust Minecraft server.

- **Tall worlds:** terrain built for a world height of 2,096 blocks (`y = -64` to `y = +2032`), about 5.5 times vanilla's 384-block height.
- **Deterministic watershed hydrology:** a continental Voronoi watershed graph with priority-flood drainage, then rivers, lakes, deltas, braids, meanders, waterfalls and karst springs (`hydro`, `hydro_v21`). The same seed always gives the same rivers.
- **Climate and snow:** datapack-order climate math, snow tiers, snow bands and freeze coverage (`climate`, `snow_tiers`, `snow_band`, `freeze`).
- **Learned erosion:** a two-stage INT8 CNN cascade (`erosion_cnn`) adds an erosion residual on top of the base height field. The weights are embedded in the crate, so there are no ML runtime dependencies.
- **Floating islands** over open ocean, with placement, shapes and block writing (`keenis_worldgen::islands`).
- **Shared surface contract:** surface rules, strata, feathering and far-column queries, so distant terrain (LOD) and full chunks agree block for block (`surface_rules`, `parity`, `KeenisSurface::far_column`).

Requires Rust 1.95 or newer (edition 2024).

## Performance

Cold generation benchmark on an Intel Core i5-12400T, seed 42069. CPU time is process CPU time divided by chunks.

| Workload | keenis-terrain | Stock Pumpkin, vanilla terrain (384-tall) |
|---|---|---|
| Playable chunks, radius 256, 1 thread | **31.8 CPU ms/chunk** | 13.7 CPU ms/chunk |
| Playable chunks, radius 512, 8 threads | **32.8 CPU ms/chunk** (182.5 chunks/s) | 18.7 CPU ms/chunk |

Distant-terrain surface sampling, radius 2048 with `--far-sampler --near-radius 512`:

| Threads | Cost |
|---|---|
| 1 thread | **4.28 CPU ms per equivalent chunk** |
| 6 threads | **5.30 CPU ms per equivalent chunk** |

How to read these numbers:

- Stock Pumpkin was measured with an empty pack, on the same Pumpkin binary and the same Intel Core i5-12400T, cold, seed 42069.
- Keenis generates a world more than five times taller than vanilla (2,096 blocks vs 384) and adds rivers, erosion, karst and floating islands.
- "Equivalent chunk" counts distant-terrain tiles as the full-resolution chunks they stand in for.

## Point your coding agent at this repo

**This is a Rust library, not a mod.** There is no `.jar` to drop into a `mods/` folder. It is a Cargo workspace with two crates:

- `keenis-terrain` (root): height field, climate, hydrology, erosion CNN, snow, surface rules.
- `keenis-worldgen` (`crates/keenis-worldgen`): chunk planning, river carving and water, floating islands, and surface writing. It talks to its host through the traits in `keenis_worldgen::host` (`BlockPalette`, `ChunkWriter`, `Noise3`) and never depends on Pumpkin crates.

To use it, a Pumpkin server implements those host traits and calls the worldgen passes from its chunk generation pipeline. A coding agent can do that wiring. Copy this prompt:

```text
Integrate the keenis-terrain workspace (https://github.com/Ethan-Poag/keenis-terrain)
into my Pumpkin server checkout.

1. Read README.md, DESIGN.md and docs/ in keenis-terrain, plus the public API of
   crates/keenis-worldgen/src/host.rs (BlockPalette, ChunkWriter, Noise3).
2. Add keenis-terrain and keenis-worldgen as git dependencies of the Pumpkin
   world-generation crate, pinned to one commit.
3. Implement BlockPalette, ChunkWriter and Noise3 for Pumpkin's block states,
   chunk storage and noise.
4. Call the Keenis chunk plan and surface passes from Pumpkin's overworld
   generation stages, and use KeenisSurface::far_column for distant-terrain
   sampling so far terrain matches full chunks.
5. Set the overworld dimension height to 2096 blocks starting at y = -64.
6. Build, run the keenis-terrain workspace tests, generate a world with seed
   42069, and show me chunk output and timings before changing anything else.
```

Add the dependencies like this (replace `<commit>` with a commit hash):

```toml
[dependencies]
keenis-terrain = { git = "https://github.com/Ethan-Poag/keenis-terrain", rev = "<commit>" }
keenis-worldgen = { git = "https://github.com/Ethan-Poag/keenis-terrain", rev = "<commit>" }
```

## Workspace layout

```text
Cargo.toml                  workspace root and the keenis-terrain crate
src/                        keenis-terrain: field, climate, hydro, hydro_v21, erosion_cnn, snow, surface rules
src/*.bin                   embedded INT8 erosion-CNN weights
src/hydro_v21/earth_water_atlas.bin   embedded river-delta atlas
crates/keenis-worldgen/     chunk plan, rivers, islands, surface writing, host traits
examples/                   river_map, bench, and audit tools (need --features test-support)
tests/                      continuity, hydro gates, water rules, regression tests
testdata/                   test vectors for the erosion-CNN conformance test
tools/                      atlas bake script, river continuity checker, visual critic
docs/                       hydro, mountains, feathering and formula-bump notes
evidence/                   river map renders and proof logs from the hydro work
DESIGN.md                   original design notes (November 2026)
LICENSE                     MIT
```

## Build, test, examples

```sh
cargo build --workspace --release
cargo test --workspace --features test-support

# Render a river map for seed 42069 into ./evidence-out
cargo run --release --features test-support --example river_map -- --world-seed 42069 --out evidence-out

# Single-thread terrain benches: f9 | hydro | chunk | stream | stages
cargo run --release --features test-support --example bench -- stages
```

Features of `keenis-terrain`: `client-surface` (client fallback surface classifier), `serde`, `test-support` (hydro audit API used by examples and tests) and `stage-timers`.

## Data sources

The river-delta atlas (`src/hydro_v21/earth_water_atlas.bin`) is baked by `tools/bake_earth_atlas.py` from AWS Terrain Tiles (Mapzen Terrarium: USGS 3DEP, SRTM, GMTED2010, ArcticDEM, EU-DEM, CDEM) and the EC JRC Global Surface Water dataset, plus procedural archetypes. See that script for the per-delta sources.

## License

MIT. See [LICENSE](LICENSE). The `keenis-worldgen` crate manifest declares `MIT OR Apache-2.0`.
