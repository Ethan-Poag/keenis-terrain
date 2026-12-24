# Formula 10 bump (rivers + feather + parity): the one combined instruction

Not applied in the F10 integration pass. In this tree `FORMULA_VERSION` is still 9, `EXPECTED_PARAMS_HASH` is still
`0x458e_1801_1b1a_4b36`, and every pin below is at its F9 value. The later Formula 10 job applies
everything here in ONE commit across the three repos (crate, Pumpkin, client). The hashes below were
computed with a scratch project that replicates `params_hash` (see "Computed hashes"), not by
changing this tree.

## 1. What changes in the crate

### 1.1 Version (`src/version.rs:12`)

```rust
pub const FORMULA_VERSION: u32 = 10;   // was 9
```

### 1.2 Fold the three module hashes into `default_params_hash` (`src/version.rs`)

The fold order is fixed: **hydro, then feather, then parity**, each as 8 little-endian bytes, right
after the two version `fnv` calls (`FORMULA_VERSION`, `CLIMATE_VERSION`) and before the `Params`
bit patterns. The order is part of the hash, so it must not change. Put it in the commit message.

The module hashes are crate-wide constants (no `Params` input), so they belong in `params_hash`
unconditionally; `params_hash(&Params)` keeps its signature. Exact lines, inserted after
`fnv(&mut h, &CLIMATE_VERSION.to_le_bytes());` (currently `src/version.rs:42`):

```rust
    fnv(&mut h, &crate::hydro::default_hydro_params_hash().to_le_bytes()); // F10: rivers (fold 1)
    fnv(&mut h, &crate::feather::feather_params_hash().to_le_bytes());     // F10: feathering (fold 2)
    fnv(&mut h, &crate::parity::parity_hash().to_le_bytes());              // F10: surface/tree parity (fold 3)
```

(If non-default `HydroParams` ever has to be negotiable, that is a separate public signature change,
`params_hash(p, hp)`; not part of this bump.)

Also update the doc comments that say "FORMULA_VERSION 9" / "not folded into `params_hash`":
`src/version.rs:21`, `src/feather.rs:22`, `src/parity.rs:6-8`.

The existing per-module hashes stay as their own pins, unchanged:

| Constant | File:line | Value | Version |
|---|---|---|---|
| `EXPECTED_HYDRO_PARAMS_HASH` | `src/hydro.rs:70` | `0xbde6_8a0e_1ac0_5aa7` | `HYDRO_VERSION` 3 |
| `EXPECTED_FEATHER_PARAMS_HASH` | `src/feather.rs:215` | `0xceee_e1a2_cb7b_a8fd` | `FEATHER_VERSION` 1 |
| `EXPECTED_PARITY_HASH` | `src/parity.rs:25` | `0x09db_fca9_88fb_4f3d` | `PARITY_VERSION` 1 (fn `parity_hash()`, `src/parity.rs:61`) |
| `HYDRO_GOLDEN_HASH` | `tests/hydro_gates.rs` | `0x21ad_6758_2e68_2df7` | unchanged (hydro maths not touched) |
| feather goldens (`GOLDEN`, `SPECKLE_GOLDEN`, determinism grid `0xba62_04ce_48e5_7210`) | `src/feather.rs` | unchanged | |
| `GOLDEN`, `GOLDEN_TERRAIN_SEED`, `DITHER_GOLDEN`, `SNOW`/`FRACTION`/`SNOWS_GOLDEN`, climate goldens | `src/lib.rs`, `src/dither.rs`, `src/snow_tiers.rs`, `src/climate.rs` | unchanged | |

Bumping the version and folding the hashes does not change `KeenisField::sample_column`, the climate,
the snow, hydro or feather output. Only the handshake hash changes.

## 2. Computed hashes (default `Params`, `CLIMATE_VERSION` 3)

Replicated outside the tree. Cross-checks: F9 reproduces the live `default_params_hash()`
(`0x458e18011b1a4b36`), "10 only" equals feather's doc value `0x55f46f0eb44b6a0d`, and "10 + feather
only" equals feather's doc value `0x51564776abf7b54b`. All three matched.

| Variant (fold order after the two versions) | `default_params_hash()` |
|---|---|
| F9 today (`FORMULA_VERSION` 9, no fold) | `0x458e_1801_1b1a_4b36` |
| 10 only | `0x55f4_6f0e_b44b_6a0d` |
| 10 + feather only (feather's doc, no hydro) | `0x5156_4776_abf7_b54b` |
| 10 + hydro | `0x77bb_d651_7a09_5647` |
| 10 + hydro + feather | `0x9ff5_e3be_ab12_ecf1` |
| **10 + hydro + feather + parity (the target)** | **`0x9b5b_9d48_98cf_3bc7`** |

The new `EXPECTED_PARAMS_HASH` is `0x9b5b_9d48_98cf_3bc7`. After the edit, `cargo test` must agree
with it; if it does not, the fold order or a module hash is wrong. Do not take the value from a
failing test without checking it against this table.

## 3. Every pin site that needs the re-pin (as of this tree)

`EXPECTED_PARAMS_HASH` / `0x458e_1801_1b1a_4b36` -> `0x9b5b_9d48_98cf_3bc7`, and `FORMULA_VERSION` 9 -> 10.

### 3.1 Crate (`<keenis-terrain>`)

| Site | What to do |
|---|---|
| `src/version.rs:12` | `FORMULA_VERSION = 10` |
| `src/version.rs:21` | doc comment: "at FORMULA_VERSION 10 / CLIMATE_VERSION 3, with the hydro, feather and parity folds" |
| `src/version.rs:23` | `EXPECTED_PARAMS_HASH = 0x9b5b_9d48_98cf_3bc7` |
| `src/version.rs:42` | insert the three fold lines (section 1.2) |
| `src/version.rs:92` | test literal -> new hash |
| `src/feather.rs:432-433` (`feather_params_hash_is_pinned`) | `default_params_hash()` literal -> new hash; `FORMULA_VERSION` assert 9 -> 10 |
| `src/feather.rs:22` | doc comment "It is not folded into `params_hash`" -> is folded |
| `src/parity.rs:6-8, 218-220` | doc comment; `parity_hash_is_independent_of_the_params_hash` still holds (`assert_ne!(parity_hash(), EXPECTED_PARAMS_HASH)`), but rename or reword it: the parity hash is now an input to the params hash. |
| `tests/f9_untouched.rs:40-41` | literal -> new hash, `FORMULA_VERSION == 10`; see 5 for the grid hash at line 35 |
| `tests/feather_gates.rs:44-46` (`f9_versions_unchanged_by_feather`) | literals -> new hash, `FORMULA_VERSION == 10`; rename (e.g. `f10_versions_pinned`) |
| `tests/hydro_gates.rs:288-289` (`gate3_f9_untouched`) | literal -> new hash, `FORMULA_VERSION == 10` |
| `tests/hydro_gates.rs:303`, `tests/f9_untouched.rs:35`, `tests/feather_gates.rs:39` | field grid hash `0xba6d_54fa_1dd9_712a`: unchanged (see 5) |
| `DESIGN.md:16, 31, 117-119, 206` | docs only: the F9 hash and `FORMULA_VERSION = 9` in the design text; update to F10 or mark as historical |
| `docs/FEATHER.md:56-57`, `docs/HYDRO.md:4-5` | docs only: "stays 9 / 0x458e..." wording; update |
| `evidence/rivers-p1-proof.txt:46`, `evidence/rivers-p2-proof.txt:29`, `evidence/rivers-p2-fix-proof.txt:5,47` | historical proofs; leave unchanged |
| `README.md:11` | names the constants only; no change |

Source of truth for the lines above is `grep -n` at this commit; line numbers shift once the three
fold lines are inserted in `src/version.rs`, so edit by content.

### 3.2 Pumpkin (`<pumpkin>`)

| Site | What to do |
|---|---|
| `crates/pumpkin-world/src/generation/datapack/tests_keenis_terrain.rs:1102` (`keenis_params_hash_is_the_handshake_hash`) | literal -> `0x9b5b_9d48_98cf_3bc7`. Line 1101 compares to `EXPECTED_PARAMS_HASH` and needs no edit |
| `Cargo.toml:229` | path dep on `<keenis-terrain>`; no edit, but the tests rebuild against the bumped crate |
| `crates/pumpkin-world/src/generation/proto_chunk_test/stage_parity.rs:755-769` | matches `parity_hash` only by test name (vanilla stage parity); no change |

No other Pumpkin file pins the params hash, `FORMULA_VERSION`, or the module hashes. The Pumpkin tree
has no farview server code (no handshake `Ack` is built there), so there is nothing else to re-pin
server-side. Its feather goldens (the 4 re-pinned blocks) and the parity golden are crate-derived and
do not move with the handshake bump.

### 3.3 Client (`<client>`)

| Site | What to do |
|---|---|
| `crates/horizon-client-render/src/keenis_farview.rs:30` | `FORMULA_VERSION: u32 = 10` (hardcoded copy; test at 916-918 asserts it equals the crate's) |
| `crates/horizon-client-render/src/keenis_farview.rs:32` | `EXPECTED_PARAMS_HASH = 0x9b5b_9d48_98cf_3bc7` |
| `crates/horizon-client-render/src/keenis_farview.rs:999-1000` (`ack_golden` wire bytes) | version byte `0x09` -> `0x0a`; params-hash bytes `0x36, 0x4b, 0x1a, 0x1b, 0x01, 0x18, 0x8e, 0x45` -> little-endian of the new hash: `0xc7, 0x3b, 0xcf, 0x98, 0x48, 0x9d, 0x5b, 0x9b`. Check the `with`-parity golden in the same test for the same bytes |
| `crates/horizon-client-render/src/keenis_farview.rs:830, 857` | the delta cache header carries `EXPECTED_PARAMS_HASH`: old caches are discarded automatically by the new hash; no `CACHE_VERSION` bump needed |
| `crates/horizon-client-render/src/keenis_farview.rs:115, 184, 466-470, 983-987` | use the constants; no edit |
| `crates/horizon-client/src/game/network/remote/farview.rs:197-218, 466-470` | uses the constants; no literal; no edit |
| `crates/horizon-client-render/src/keenis_far.rs:1852-1853` | log line only |
| `crates/horizon-client-render/src/keenis_farview.rs:1058-1059` | `parity_hash() == EXPECTED_PARITY_HASH`; unchanged (parity hash does not move) |

Better: delete the two hardcoded copies and re-export `keenis_terrain::{FORMULA_VERSION,
EXPECTED_PARAMS_HASH}` (as `DESIGN.md:132` planned), so the next bump is one place. The golden wire
bytes would still need the edit above.

## 4. Handshake notes

- Client `keenis_farview.rs` checks `ack.formula_version == FORMULA_VERSION && ack.params_hash ==
  EXPECTED_PARAMS_HASH` (`:184`, used in `farview.rs:197`). A mismatch sets `State::Rejected`: far
  terrain stays on the formula alone. After the bump an F9 server is rejected by an F10 client and
  vice versa; that is the intent.
- The parity-hash ack (client commit 0812a3bc5b) is an optional trailing field of the `Ack`
  (flag bit 1). A parity mismatch does not reject (`farview.rs:211-221` only logs and the far view
  falls back to the heuristics). The server side does not send `parity_hash` yet (Pumpkin has no
  farview server code), so today the client sees `None`.
- Once parity is folded into `params_hash`, a parity mismatch is also a params mismatch and rejects
  at the first check. The separate parity ack then only distinguishes "old server, no parity field"
  from "server with other parity rules" for the log. Decide in the F10 job whether to keep the
  field (cheap, wire-compatible: keep it) and to start sending it when the server side exists.
- The wire layout of the `Ack` does not change: `formula_version` and `params_hash` are existing
  fields, only their values change.

## 5. F9 goldens and the field grid hash

`KeenisField::sample_column` is bit-identical under F10, so the F9 goldens (`GOLDEN`,
`GOLDEN_TERRAIN_SEED`, dither, snow, climate) and the field grid hash `0xba6d_54fa_1dd9_712a`
(`tests/f9_untouched.rs:35`, `tests/feather_gates.rs:39`, `tests/hydro_gates.rs:303`) must keep
passing unchanged. Do not re-pin them. They are not "F9-mode" tests that need `FORMULA_VERSION = 9`:
only the lines that assert the version or the handshake hash change. Rename the tests to say what
they now are (`f9_untouched.rs` -> e.g. `f10_base_field_unchanged.rs`, `f9_grid_hash_pinned` ->
`base_field_grid_hash_pinned`, `f9_versions_pinned` -> `f10_versions_pinned`). If the F10 job also
changes field maths, that is a separate decision and every golden moves; see section 7.

## 6. Order of operations

1. Crate: edit `src/version.rs` (1.1, 1.2), the doc comments, and the literals in section 3.1.
   Run `cargo test --release` (default) and `cargo test --release --all-features`. The
   params-hash assertions must produce `0x9b5b_9d48_98cf_3bc7`; the module pins and all goldens must
   not move. Then `cargo clippy --all-targets --all-features -- -D warnings` and `cargo fmt --check`.
   Commit the crate (message names the fold order: hydro, feather, parity).
2. Pumpkin: re-pin `tests_keenis_terrain.rs:1102` against the new crate commit.
   Run `cargo test -p pumpkin-world --release keenis` (and the full pumpkin-world lib once), plus
   the feather and parity gates (harness far model, 99.0 percent raw top-block gate unchanged).
3. Client: update `keenis_farview.rs:30, 32` and the `ack_golden` bytes. Run the
   `horizon-client-render` lib tests (`keenis_farview`, `keenis_far`) and `horizon-client`
   (`farview.rs` accept tests at `:516` area), and the parity-ack tests (`:1022-1061`).
4. Record the new hash in NOTES.md and rerun the cross-repo check: the three `default_params_hash()`
   values must be equal, and a client built against the new crate must accept an `Ack` built with
   the server's constants.
5. Server farview side (separate job): when it exists, send `parity_hash` in the `Ack`.

## 7. Candidate F10 maths change (not part of this bump)

`src/field/hooks.rs::hk_column_traced` is a verbatim copy of F9's column path (`compute_column` ->
`surface` -> `shape` -> `carve`) and must stay in lockstep with `field.rs`; its tests
(`traced_column_matches_f9_bit_for_bit` and neighbours) fail on any drift. Found in rivers phase 1:
F9 samples a level-L node's elevation at the node position in shape coordinates, but draws the node
in level-warped coordinates (offset up to about 0.3 x spacing), so L1/L2 valleys cut the L0 floor by
a median of 5-14 blocks and 36-87 percent of channel columns are "perched" (hydro leaves them dry).
Fixing it changes every golden, so it is a parent-level decision and would be a further F10 (or F11)
change, not this bump.
