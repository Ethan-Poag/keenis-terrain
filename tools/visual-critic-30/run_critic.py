#!/usr/bin/env python3
"""
Reusable 1-command 30-region Keenis terrain visual critic & before/after benchmark harness.

Regions:
  R01-R12: All 12 swarm-v14/v15 macro & hydro regions (including Ethan's (252626, 609, 344243) SE 150)
  R13-R18: 6 dedicated high-flux river-delta & estuary regions (with distributary masks + sea-level profiles)
  R19-R24: 6 close-up 1:1 walking-scale (128x128 block) micro-relief crops (with 2D FFT PSD & roughness metrics)
  R25-R26: 2 dedicated green lowland-plains pond-density regions (paired with R05 & R11 for connected-component pond diagnostics)
  R27-R30: 4 dedicated feature regions (R27 alpine cirque tarn, R28 paternoster chain, R29 lowland wetland bog, R30 arid badlands mesa)
"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

HARNESS_DIR = Path(__file__).resolve().parent
DEFAULT_TERRAIN = str(HARNESS_DIR.parent.parent)


def build_env() -> dict:
    env = os.environ.copy()
    home = os.path.expanduser("~")
    env["PATH"] = f"{home}/.cargo/bin:" + env.get("PATH", "")
    env["CARGO_INCREMENTAL"] = "0"
    env["CARGO_TARGET_DIR"] = str(HARNESS_DIR / "target")
    env["RUST_TEST_THREADS"] = "2"
    sccache_env = Path.home() / ".config" / "sccache" / "env"
    if sccache_env.exists():
        for line in sccache_env.read_text().splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("export "):
                line = line[len("export "):]
            if "=" in line:
                k, v = line.split("=", 1)
                env[k.strip()] = v.strip().strip('"').strip("'")
    return env


def write_runner_manifest(terrain_path: Path) -> Path:
    manifest_dir = HARNESS_DIR / "target" / "runner_manifest"
    manifest_dir.mkdir(parents=True, exist_ok=True)
    manifest = manifest_dir / "Cargo.toml"
    manifest.write_text(
        f"""[package]
name = "visual-critic-30"
version = "0.1.0"
edition = "2024"

[[bin]]
name = "visual-critic-30"
path = "{HARNESS_DIR / 'src' / 'main.rs'}"

[dependencies]
keenis-terrain = {{ path = "{terrain_path}", features = ["client-surface", "test-support"] }}
png = "0.18"
"""
    )
    return manifest


def compare_metrics(before_path: Path, after_path: Path) -> None:
    before = json.loads(before_path.read_text())
    after = json.loads(after_path.read_text())
    b_map = {r["id"]: r for r in before["regions"]}
    a_map = {r["id"]: r for r in after["regions"]}

    print("\n================ BEFORE vs AFTER METRICS COMPARISON ================")
    print(f"Before: {before.get('tag')} ({before_path})")
    print(f"After:  {after.get('tag')} ({after_path})")

    macro_ids = [rid for rid in sorted(a_map) if a_map[rid].get("group", "macro") == "macro" and rid in b_map]
    delta_ids = [rid for rid in sorted(a_map) if a_map[rid].get("group") == "delta" and rid in b_map]
    micro_ids = [rid for rid in sorted(a_map) if a_map[rid].get("group") == "micro" and rid in b_map]
    pond_ids = [
        rid
        for rid in sorted(a_map)
        if (a_map[rid].get("group") == "lowland" or rid in (5, 7, 11)) and rid in b_map
    ]
    feature_ids = [
        rid for rid in sorted(a_map) if a_map[rid].get("group") == "features" and rid in b_map
    ]

    if macro_ids:
        print("\n--- MACRO & HYDRO REGIONS (R01-R12) ---")
        hdr = f"{'Region':<25} {'Rstr (B->A)':>14} {'Wdrop m':>14} {'WF>4m':>11} {'Perch':>11} {'Wall m':>11} {'S95':>12} {'dH_rms':>12}"
        print(hdr)
        print("-" * len(hdr))
        for rid in macro_ids:
            b, a = b_map[rid], a_map[rid]
            print(
                f"R{rid:02d} {a['slug']:<21} "
                f"{b['river_straightness']:.2f}->{a['river_straightness']:.2f}   "
                f"{b['max_water_drop']:5.1f}->{a['max_water_drop']:5.1f}  "
                f"{b['waterfalls_gt4m']:4d}->{a['waterfalls_gt4m']:4d} "
                f"{b['perched_cells']:4d}->{a['perched_cells']:4d} "
                f"{b['max_bank_wall']:4.0f}->{a['max_bank_wall']:4.0f} "
                f"{b['slope_p95']:4.2f}->{a['slope_p95']:4.2f} "
                f"{b['dh_rms']:4.2f}->{a['dh_rms']:4.2f}"
            )

    if delta_ids:
        print("\n--- RIVER DELTA & ESTUARY REGIONS (R13-R18) ---")
        hdr = f"{'Region':<25} {'Split% (B->A)':>15} {'Flat%':>13} {'IntT%':>13} {'Br':>9} {'Sin':>12} {'Mdrop m':>13} {'Perch':>10}"
        print(hdr)
        print("-" * len(hdr))
        for rid in delta_ids:
            b, a = b_map[rid], a_map[rid]
            print(
                f"R{rid:02d} {a['slug']:<21} "
                f"{b['delta_distributary_frac']*100:5.1f}->{a['delta_distributary_frac']*100:5.1f}%  "
                f"{b['delta_flat_frac']*100:4.1f}->{a['delta_flat_frac']*100:4.1f}% "
                f"{b['delta_intertidal_frac']*100:4.1f}->{a['delta_intertidal_frac']*100:4.1f}% "
                f"{b['delta_channel_branches']:3d}->{a['delta_channel_branches']:3d} "
                f"{b['delta_shoreline_sinuosity']:4.1f}->{a['delta_shoreline_sinuosity']:4.1f} "
                f"{b['delta_mouth_drop_m']:4.1f}->{a['delta_mouth_drop_m']:4.1f} "
                f"{b['perched_cells']:3d}->{a['perched_cells']:3d}"
            )

    if micro_ids:
        print("\n--- 1:1 MICRO-RELIEF & 2D FFT SPECTRUM (R19-R24, 128x128 BLOCKS) ---")
        hdr = (
            f"{'Region':<25} {'LapRMS (B->A)':>17} {'HP4 m':>15} {'HP16 m':>15} "
            f"{'PSD 2-4m':>15} {'PSD 4-8m':>15} {'HF/MF':>13} {'Slope B':>13} {'Seam':>11}"
        )
        print(hdr)
        print("-" * len(hdr))
        for rid in micro_ids:
            b, a = b_map[rid], a_map[rid]
            print(
                f"R{rid:02d} {a['slug']:<21} "
                f"{b['micro_laplacian_rms']:6.4f}->{a['micro_laplacian_rms']:6.4f}   "
                f"{b['micro_hp4_rms']:6.4f}->{a['micro_hp4_rms']:6.4f} "
                f"{b['micro_hp16_rms']:6.4f}->{a['micro_hp16_rms']:6.4f} "
                f"{b['psd_band_2_4m']:6.4f}->{a['psd_band_2_4m']:6.4f} "
                f"{b['psd_band_4_8m']:6.4f}->{a['psd_band_4_8m']:6.4f} "
                f"{b['psd_hf_ratio']:5.3f}->{a['psd_hf_ratio']:5.3f} "
                f"{b['psd_spectral_slope']:5.2f}->{a['psd_spectral_slope']:5.2f} "
                f"{b['chunk_seam_ratio']:4.2f}->{a['chunk_seam_ratio']:4.2f}"
            )

    if pond_ids:
        print("\n--- LOWLAND POND & LAKE DIAGNOSTICS (R05, R07, R11, R25, R26) ---")
        hdr = (
            f"{'Region':<25} {'SmallPonds':>13} {'PondArea%':>15} {'MeanCirc':>13} "
            f"{'LargeLakes':>13} {'RivCells':>15}"
        )
        print(hdr)
        print("-" * len(hdr))
        for rid in pond_ids:
            b, a = b_map[rid], a_map[rid]
            print(
                f"R{rid:02d} {a['slug']:<21} "
                f"{b.get('small_pond_count', 0):4d}->{a.get('small_pond_count', 0):4d}   "
                f"{b.get('pond_area_pct', 0.0):5.3f}->{a.get('pond_area_pct', 0.0):5.3f}%  "
                f"{b.get('mean_circularity', 0.0):4.2f}->{a.get('mean_circularity', 0.0):4.2f}   "
                f"{b.get('large_lake_count', 0):4d}->{a.get('large_lake_count', 0):4d}   "
                f"{b.get('river_cells', 0):6d}->{a.get('river_cells', 0):6d}"
            )

    if feature_ids:
        print("\n--- FEATURES DIAGNOSTICS (R27-R30) ---")
        hdr = (
            f"{'Region':<25} {'Perch (B->A)':>14} {'Steps':>11} {'Wet%':>14} "
            f"{'Cliff%':>14} {'Flat%':>14} {'Lakes':>13} {'Wall m':>11}"
        )
        print(hdr)
        print("-" * len(hdr))
        for rid in feature_ids:
            b, a = b_map[rid], a_map[rid]
            b_perch = b.get("perched_cells", 0) + b.get("feat_lake_perched", 0)
            a_perch = a.get("perched_cells", 0) + a.get("feat_lake_perched", 0)
            print(
                f"R{rid:02d} {a['slug']:<21} "
                f"{b_perch:4d}->{a_perch:4d}    "
                f"{b.get('feat_lake_steps', 0):3d}->{a.get('feat_lake_steps', 0):3d}   "
                f"{b.get('feat_wetland_water_pct', 0.0):5.2f}->{a.get('feat_wetland_water_pct', 0.0):5.2f}% "
                f"{b.get('feat_arid_cliff_frac', 0.0)*100:5.1f}->{a.get('feat_arid_cliff_frac', 0.0)*100:5.1f}% "
                f"{b.get('feat_flat_mesa_frac', 0.0)*100:5.1f}->{a.get('feat_flat_mesa_frac', 0.0)*100:5.1f}% "
                f"{b.get('lake_cells', 0):5d}->{a.get('lake_cells', 0):5d} "
                f"{b.get('max_bank_wall', 0.0):4.0f}->{a.get('max_bank_wall', 0.0):4.0f}"
            )
        bf = before.get("features_summary")
        af = after.get("features_summary")
        if bf and af:
            print(
                f"Summary: tarn_perched {bf.get('tarn_perched', 0)}->{af.get('tarn_perched', 0)} | "
                f"pater_steps {bf.get('pater_steps', 0)}->{af.get('pater_steps', 0)} | "
                f"wetland_water_pct {bf.get('wetland_water_pct', 0.0):.2f}->{af.get('wetland_water_pct', 0.0):.2f}% | "
                f"arid_cliff_frac {bf.get('arid_cliff_frac', 0.0):.3f}->{af.get('arid_cliff_frac', 0.0):.3f}"
            )


def main() -> int:
    ap = argparse.ArgumentParser(description="30-region Keenis terrain visual critic harness")
    ap.add_argument(
        "--terrain-path",
        default=os.environ.get("KEENIS_TERRAIN_PATH", DEFAULT_TERRAIN),
        help="Path to keenis-terrain checkout",
    )
    ap.add_argument("--tag", default="swarm-v17", help="Label burned into contact sheet banners")
    ap.add_argument("--prefix", default="critic_30", help="Output filename prefix")
    ap.add_argument("--out-dir", default=str(HARNESS_DIR / "out"), help="Output directory")
    ap.add_argument("--threads", type=int, default=2, help="Render worker threads (default 2)")
    ap.add_argument(
        "--group",
        choices=["all", "macro", "delta", "micro", "lowland", "plains", "features"],
        default="all",
        help="Subset of regions to render (default: all 30)",
    )
    ap.add_argument("--save-tiles", action="store_true", help="Also write individual tile PNGs")
    ap.add_argument("--compare", default=None, help="Baseline metrics JSON to diff against")
    ap.add_argument(
        "--compare-only",
        nargs=2,
        metavar=("BEFORE_JSON", "AFTER_JSON"),
        default=None,
        help="Only compare two existing metrics JSON files without building/rendering",
    )
    args = ap.parse_args()

    if args.compare_only:
        compare_metrics(Path(args.compare_only[0]), Path(args.compare_only[1]))
        return 0

    terrain_path = Path(args.terrain_path).resolve()
    if not (terrain_path / "Cargo.toml").exists():
        print(f"ERROR: keenis-terrain Cargo.toml not found in {terrain_path}", file=sys.stderr)
        return 1

    manifest = write_runner_manifest(terrain_path)
    env = build_env()

    # Step 1: Build under flock /tmp/keenis-cargo.lock (releases lock immediately after compile)
    build_cmd = [
        "flock", "/tmp/keenis-cargo.lock",
        "nice", "-n", "19",
        "ionice", "-c3",
        "taskset", "-c", "0-7",
        "cargo", "build", "--release",
        "--manifest-path", str(manifest),
        "-j", "4",
    ]
    print("Building:", " ".join(build_cmd))
    res = subprocess.run(build_cmd, env=env)
    if res.returncode != 0:
        return res.returncode

    # Step 2: Run the compiled binary under gentle CPU/IO priority (without holding cargo lock)
    bin_path = HARNESS_DIR / "target" / "release" / "visual-critic-30"
    run_cmd = [
        "nice", "-n", "19",
        "ionice", "-c3",
        "taskset", "-c", "0-7",
        str(bin_path),
        "--out-dir", args.out_dir,
        "--prefix", args.prefix,
        "--tag", args.tag,
        "--threads", str(args.threads),
        "--group", args.group,
    ]
    if args.save_tiles:
        run_cmd.append("--save-tiles")

    print("Running:", " ".join(run_cmd))
    res = subprocess.run(run_cmd, env=env)
    if res.returncode != 0:
        return res.returncode

    if args.compare:
        after_json = Path(args.out_dir) / f"{args.prefix}_metrics.json"
        compare_metrics(Path(args.compare), after_json)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
