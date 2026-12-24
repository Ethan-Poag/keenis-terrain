# Mountain forms (formula 11)

Status: `FORMULA_VERSION = 11`, `EXPECTED_PARAMS_HASH = 0x20cf_7ec5_6d5f_6e55` (with `HYDRO_VERSION = 5`,
`docs/HYDRO.md` section 14). Code: `field.rs` `uplift`, `form_weights`, `mountain_form`.

## What changed and what did not

Formula 10 shaped every mountain the same way: inside the mask `m` the uplift rose by
`m * mountain_height * body + crown` (`body` a 3.4 km noise, `crown` the extra rise of the biggest
cores), so all ranges were rounded massifs that differed only in size.

Formula 11 keeps the mask and count of mountains: `core`, `foot`, `m`, `inland` and `hold` are
computed exactly as before, so `m` is bit-identical everywhere (pinned:
`tests/shapes_gates.rs::mountain_mask_is_bit_identical_to_formula_10`, FNV of `m` over a 32 km
square, the same value formula 10 gives; the audit compared 12.6 M samples, 0 differ). Where `m == 0`
the uplift is bit-identical too. Only the height profile inside the mask changes:

```
relief = m * mountain_height * body + crown          (formula 10's mountain term)
q      = relief / (mountain_height + crown)          (0 at the mask edge, ~0.85 on the highest cores)
mtn    = (mountain_height + crown) * (q + e(q) * (sum_k w_k F_k(q, x, z) - q))
e(q)   = smoothstep(q, form_fade.0, form_fade.1)     (the foot and valley floors stay rounded)
```

`e` keeps the forms off the foot and the valley floors, where rivers run: node elevations come from
`uplift` and the stream beds are interpolated linearly between nodes, so short-wavelength dips under
a river would be pits that hold the hydro water low (see `docs/HYDRO.md` section 14, limits).

## Selector

Two broad noises `n1 = fbm(s(80), 9 km)`, `n2 = fbm(s(81), 9 km)` (new salts; F9 uses 1-15, 20-25,
30-32, 40-42, 50-52, 60-62, 70-72, 100-102; hydro uses its own salt base). Form `k` owns the unit
direction at `60 k` degrees; `w_k = max(0, n . dir_k)^form_power + 1e-6`, normalised. The six
directions are symmetric, so each form takes about a sixth of the mountain area over a large region;
neighbouring forms blend smoothly (50/50 on the bisector, about 80/20 at 15 degrees from it), and
where `n` is near 0 all forms mix evenly, so the selector has no seams. A region of one form is a few
kilometres across, so one range usually shows one to three forms.

## Forms (`F_k(q)`, all `F_k(0) = 0`)

| k | form | `F_k` | constants |
|---|---|---|---|
| 0 | rounded | `q` (formula 10) | |
| 1 | arete ranges | `q (1 + amp (r^2 - 0.55))`, `r = 1 - abs(fbm(s(83), 1.3 km, 3))`: knife-edge crests where the noise crosses 0, cirque-like hollows between | `form_arete = (0.6, 1300)` |
| 2 | horn peaks | `scale q^p (0.85 + 0.3 t^3)`, `t = 1 - abs(fbm(s(84), 900, 2))`: broad foot, steep upper flanks, sharp pyramidal summits a little above the rounded crowns | `form_horn = (1.6, 1.12)` |
| 3 | mesas | `lerp(smoothstep(q, lo, hi), q level 0.45 / hi, level + rise max(0, q - hi))`: gentle foot, smooth cliffed rim, broad plateau rising slowly to the core | `form_mesa = [0.26, 0.34, 0.54, 0.3]` |
| 4 | terraced | `(k + tread fr + (1 - tread) smoothstep(fr, 0.3, 0.8)) / steps`, `k = floor(q steps)`, `fr` the fraction: sloping treads and smooth risers, continuous at every step edge | `form_terrace = (7, 0.2)` |
| 5 | badlands / dissected | `q (1 + amp (0.35 - g^4))`, `g = 1 - abs(fbm(s(85), 450, 3))`: dense narrow ravines and sharp spurs (`g^4` averages about 0.35, so the mean height is kept) | `form_badlands = (0.4, 450)` |

Other constants: `form_wavelength = 9000`, `form_power = 4`, `form_fade = (0.05, 0.3)`. All are
`Params` fields, folded into `params_hash` after `upland_amp` in this order.

Everything is smooth and continuous (the terrace `floor` meets the next step exactly), deterministic
(`fbm`, `smoothstep`, `powi`, `powf` of the field's own inputs), and the mean height per region stays
about the same: each form was renormalised against the rounded relief on the measured `q`
distribution.

## Measured (seed 42069, `examples/shapes_audit.rs mask` / `cmp`, before = formula 10)

32 km square at (-16384, -16384), stride 16:

| metric | formula 10 | formula 11 |
|---|---|---|
| `m` differing samples | | 0 of 4,194,304 |
| area `m > 0.5` | 107.70 km2 | 107.70 km2 |
| mountain components (`m > 0.5`, 8-connected) | 15 | 15 |
| area > y150 / y200 / y1180 (snowline) | 345.1 / 238.6 / 5.74 km2 | 344.6 / 237.8 / 5.89 km2 |
| high-peak components (h > y1180, >= 0.1 km2) | 6 | 7 |
| mask height p50 / p99 / max | 613.2 / 1407.7 / 1627.2 | see `numbers/mask-C.md` |
| mask mean height | 633.6 | 626.7 |
| form shares (weight, mask) | | rounded 15.0 %, arete 14.8 %, horn 12.3 %, mesa 14.3 %, terraced 22.9 %, badlands 20.7 % |

Full tables (both 8 km windows and the 32 km square, height percentiles, slope and curvature
classes, high-peak components) are in the stage report (`numbers/mask-*.md`). The river plan stays
coherent on the new shapes: the hydro continuity gates G6-G9 pass on their windows and the carve
depth model holds (section 14 of `docs/HYDRO.md`).

## Pins changed with formula 11 / hydro 5 (all knowingly)

| pin | where | was | now |
|---|---|---|---|
| `FORMULA_VERSION` | `src/version.rs` | 10 | 11 |
| `EXPECTED_PARAMS_HASH` | `src/version.rs` (+ `tests/f9_untouched.rs`, `tests/feather_gates.rs`, `tests/hydro_gates.rs`) | `0xb46e_fc2e_c01a_783c` | `0x20cf_7ec5_6d5f_6e55` |
| `HYDRO_VERSION` | `src/hydro.rs` | 4 | 5 |
| `EXPECTED_HYDRO_PARAMS_HASH` | `src/hydro.rs` | `0x7919_8fb1_e893_4af2` | `0xf756_2a2e_62e4_952c` |
| `GOLDEN` heights (raw seed 42069) | `src/lib.rs` | | 9 of 16 points moved (mountains, and lowland points by routing: (0,0) 93.5002 -> 93.5005) |
| field grid hash | `tests/f9_untouched.rs`, `tests/feather_gates.rs`, `tests/hydro_gates.rs` | `0xba6d_54fa_1dd9_712a` | `0x2222_e25d_7313_c513` |
| `HYDRO_GOLDEN_HASH` | `tests/hydro_gates.rs` | `0x21ad_6758_2e68_2df7` | `0x7144_800a_d753_6ef2` |
| `EXPECTED_FEATHER_PARAMS_HASH`, `EXPECTED_PARITY_HASH`, `GOLDEN_TERRAIN_SEED`, snow / climate / surface goldens | | | unchanged |

The test pins in `tests/` (`0x9b5b_9d48_98cf_3bc7`, `FORMULA_VERSION` 10, `HYDRO_VERSION` 3) were already stale
before this change (the river-plan job ran only `--lib`); they now pin the current values.

## Far view

The far view evaluates the same crate, so it follows formula 11 by itself; its handshake refuses a
server with another `FORMULA_VERSION` / `EXPECTED_PARAMS_HASH`. Chunks generated with formula 10
keep their old terrain: at the edge of explored areas the new mountains meet the old ones with a
seam.
