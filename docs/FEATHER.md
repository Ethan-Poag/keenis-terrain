# Biome surface-block feathering (`feather`, FEATHER_VERSION 1)

Additive to Formula 9. Height, field, climate, snow coverage are untouched; only the biome that
picks the **top surface block** of a column changes, and only within `FEATHER_RADIUS` blocks of a
quart-cell border between two biomes whose top-block classes differ.

## Why the quart grid

- Real chunks (Pumpkin): the Keenis material rule runs Keenis snow / slope / strata first, then
  falls through to the vanilla `minecraft:overworld` rule (pack `sequence[5]`), whose
  `biome(...)` conditions give sand (beach, desert), terracotta (badlands) and so on. That biome is
  the vanilla **fuzzy-zoomed** biome, keyed by the world seed (`biome_mixer_seed`).
- Far view (client): has no world seed. It uses the plain quart biome
  (`Climate::biome` = `biome_at_quart(x>>2, y>>2, z>>2)`), which agrees 100% with the server's
  biome source, and paints sand / terracotta / stone from its override table.
- So the only border both sides can evaluate identically is the quart grid. Feathering is a pure
  function of the quart biomes around (x, z) and of (x, z).

## Rule

- Classes (`TopClass`, table `top_class(name)`): `Grass` (biomes whose vanilla top falls to the
  default grass_block), `Sand` (beach, snowy_beach, desert), `Terracotta` (badlands,
  eroded_badlands, wooded_badlands), `Stone` (stony_shore, stony_peaks). Every other biome
  (oceans, rivers, swamps, mushroom, snowy peaks / slopes / grove, ice_spikes, windswept, old
  growth taigas, mangrove, ...) is `None` = never feathered and never a feather source. That keeps
  snow-topped biomes, water floors and exotic rules out.
- `FEATHER_RADIUS = 3` blocks. For block (x, z) in quart (qx, qz) with `lx = x & 3`, the distance
  to the neighbouring quart at offset dqx is `lx + 1` (dqx = -1), `4 - lx` (dqx = +1), 0 (dqx = 0);
  same for z; d = max of the two (Chebyshev). Neighbours with d > R are not looked at (3, 5 or 8
  lookups per column).
- Early-out (`Feather::Interior`): own class is `None`, or no in-range neighbour quart has a
  `Some` class different from the own class. Callers then do exactly what Formula 9 did.
- Border: among the differing neighbours take the nearest (smallest d, ties by the fixed offset
  order W, E, N, S, NW, NE, SW, SE). One 32-bit hash `speckle(x, z)` (crate `mix32`, the
  seed-independent `snow_tiers` hash family, own salt) against an integer threshold
  `p(d) = (R + 1 - d) / (2R)` (d=1: 1/2, d=2: 1/3, d=3: 1/6): below -> `Feather::Take(dqx, dqz)`
  (use that neighbour quart's biome for the top block), else `Feather::Keep` (use the own quart
  biome). One decision per (x, z); no blend, no second roll, not animated, integer only.

## Both sides call `feather::feather`

- Pumpkin `build_surface`, Keenis worlds only (`keenis_rekey`): at the column's top solid block
  y, qy = y >> 2, own and neighbour quart biome ids from the chunk / 3x3 surface neighbourhood,
  class via a per-biome-id table from `top_class`. Interior: untouched (fuzzy biome, bit
  identical). Keep / Take: the material rule sees the own / neighbour quart biome for that one top
  block only. Sub-surface layers, features, freeze and biome storage are unchanged.
- Client `keenis_far::ground`, widths <= `FEATHER_MAX_WIDTH` (1): qy = top height >> 2, biome ids
  from the climate port (quart cache), class from the same table. Take -> the neighbour biome
  feeds only the top-block override (`biome_override_state`); the column's reported biome, tree mix
  and tint stay the unfeathered biome. Wider LOD cells skip it (the speckle is a per-block pattern; a wider cell's single sample could only alias it).
- Drawing (side ramp, snow tagging, LOD, shaders) stays in the client.

## Versioning

`FEATHER_VERSION = 1`, `feather_params_hash()` (FNV-1a over version, radius, salt, thresholds,
max width, class table) with its own golden. `FORMULA_VERSION` is 10 and `EXPECTED_PARAMS_HASH`
is 0x9b5b9d4898cf3bc7 (feather hash folded in). The Formula 10 bundling is in `docs/F10-BUMP.md`.
