#!/usr/bin/env python3
"""Reproducible rebake script for Keenis Hydro v2.1 Earth Water Atlas (`earth_water_atlas.bin`).

Builds a license-audited 28-archetype coastal delta atlas (24 Real-Earth deltas from
AWS Mapzen Terrarium DEM [USGS 3DEP/SRTM/GMTED2010/ArcticDEM/EU-DEM/CDEM] + EC JRC
Global Surface Water 1984-2021, plus 4 in-house procedural Galloway-triad archetypes).

Every archetype is canonicalized into a standard local frame:
  - Feeder river enters from North (u = 0, v = -1)
  - Delta fan progrades South toward open ocean (v > 0)
  - 192x192x3 uint8 channels:
      ch 0: water_prob in [0.0, 1.0]
      ch 1: rel_elev_m in [-4.0, +4.0]
      ch 2: envelope   in [0.0, 1.0] (smooth radial fan envelope, zero rectangular edges)
  - 4-level mipmap pyramid: 192, 96, 48, 24
  - Losslessly PackBits-RLE encoded into `src/hydro_v21/earth_water_atlas.bin`

Usage:
  nice -n 19 python3 tools/bake_earth_atlas.py \
      --cache-dir data/raw_deltas \
      --out src/hydro_v21/earth_water_atlas.bin \
      --manifest data/atlas_manifest.json
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import struct
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image
import requests
from scipy import ndimage

MAGIC = b"KEENATL1"
ATLAS_VERSION = 1
TILE_SIZE = 192
MIP_LEVELS = 4
ENCODING_PACKBITS = 1

TERRARIUM_URL = "https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png"
JRC_OCC_URL = "https://storage.googleapis.com/global-surface-water/tiles2021/occurrence/{z}/{x}/{y}.png"
WATER_R4_DATA = Path("data/water-r4")

# Galloway class bits (bits 1..3 of flags)
CLASS_FLUVIAL = 0
CLASS_TIDAL = 1
CLASS_WAVE = 2
CLASS_ARCTIC = 3


@dataclass
class DeltaSpec:
    id: int
    name: str
    display_name: str
    region: str
    galloway_class: int
    source_type: str  # "Real" or "Procedural"
    lat: float = 0.0
    lon: float = 0.0
    zoom: int = 10
    span_tiles: float = 2.0
    rot_deg: float = 0.0
    crop_box: Tuple[float, float, float, float] = (0.06, 0.94, 0.06, 0.94)
    levee_scale: float = 1.0
    existing_npz: Optional[str] = None
    dem_provider: str = ""
    use_dem_sea_fallback: bool = True


# 24 Real-Earth deltas (all verified license-clean: Terrarium [USGS 3DEP/SRTM/ArcticDEM/EU-DEM/CDEM] + EC JRC GSW)
# + 4 In-House Procedural Galloway-Triad archetypes = 28 archetypes total.
DELTA_SPECS: List[DeltaSpec] = [
    # --- 4 existing water-r4 reference deltas ---
    DeltaSpec(0, "delta_lena", "Lena River Delta", "Sakha Republic, Russia", CLASS_ARCTIC, "Real",
              72.92, 126.85, 8, 3.6, rot_deg=168.0, crop_box=(0.04, 0.94, 0.05, 0.95), levee_scale=1.15,
              existing_npz="ref_lena_delta.npz", dem_provider="ArcticDEM / USGS GMTED2010"),
    DeltaSpec(1, "delta_sundarbans", "Ganges-Brahmaputra (Sundarbans) Delta", "Bangladesh / India", CLASS_TIDAL, "Real",
              22.10, 89.55, 9, 2.2, rot_deg=0.0, crop_box=(0.06, 0.96, 0.05, 0.95), levee_scale=1.05,
              existing_npz="ref_sundarbans_delta.npz", dem_provider="USGS/NASA SRTM"),
    DeltaSpec(2, "delta_mississippi", "Mississippi Bird's-Foot Delta", "Louisiana, USA", CLASS_FLUVIAL, "Real",
              29.13, -89.24, 10, 2.0, rot_deg=-42.0, crop_box=(0.08, 0.95, 0.08, 0.95), levee_scale=0.95,
              existing_npz="ref_mississippi_delta.npz", dem_provider="USGS 3DEP / SRTM"),
    DeltaSpec(3, "delta_nile", "Nile Delta", "Lower Egypt", CLASS_WAVE, "Real",
              30.88, 30.98, 8, 2.0, rot_deg=180.0, crop_box=(0.06, 0.94, 0.06, 0.94), levee_scale=1.10,
              existing_npz="ref_nile_delta.npz", dem_provider="USGS/NASA SRTM"),

    # --- 20 freshly fetched Real-Earth deltas ---
    DeltaSpec(4, "delta_yukon", "Yukon-Kuskokwim Delta", "Alaska, USA", CLASS_ARCTIC, "Real",
              62.65, -164.35, 9, 2.4, rot_deg=90.0, crop_box=(0.06, 0.94, 0.06, 0.94), levee_scale=1.10,
              dem_provider="USGS 3DEP / ArcticDEM"),
    DeltaSpec(5, "delta_mackenzie", "Mackenzie River Delta", "Northwest Territories, Canada", CLASS_ARCTIC, "Real",
              68.90, -135.10, 9, 2.4, rot_deg=165.0, crop_box=(0.06, 0.94, 0.06, 0.94), levee_scale=1.15,
              dem_provider="CDEM (OGL-Canada) / ArcticDEM"),
    DeltaSpec(6, "delta_atchafalaya", "Atchafalaya & Wax Lake Delta", "Louisiana, USA", CLASS_FLUVIAL, "Real",
              29.46, -91.38, 11, 2.0, rot_deg=15.0, crop_box=(0.08, 0.94, 0.08, 0.94), levee_scale=1.00,
              dem_provider="USGS 3DEP"),
    DeltaSpec(7, "delta_copper", "Copper River Delta", "Alaska, USA", CLASS_WAVE, "Real",
              60.35, -145.15, 10, 2.0, rot_deg=-15.0, crop_box=(0.06, 0.94, 0.06, 0.94), levee_scale=1.05,
              dem_provider="USGS 3DEP / ArcticDEM"),
    DeltaSpec(8, "delta_colville", "Colville River Delta", "Alaska, USA", CLASS_ARCTIC, "Real",
              70.35, -150.75, 10, 2.0, rot_deg=175.0, crop_box=(0.06, 0.94, 0.06, 0.94), levee_scale=1.10,
              dem_provider="USGS 3DEP / ArcticDEM"),
    DeltaSpec(9, "delta_danube", "Danube Delta", "Romania / Ukraine", CLASS_WAVE, "Real",
              45.15, 29.40, 10, 2.2, rot_deg=-90.0, crop_box=(0.06, 0.94, 0.06, 0.94), levee_scale=1.05,
              dem_provider="EU-DEM (Copernicus) / SRTM"),
    DeltaSpec(10, "delta_niger", "Niger River Delta", "Nigeria", CLASS_TIDAL, "Real",
              4.80, 6.10, 9, 2.4, rot_deg=20.0, crop_box=(0.06, 0.94, 0.06, 0.94), levee_scale=1.05,
              dem_provider="USGS/NASA SRTM"),
    DeltaSpec(11, "delta_irrawaddy", "Irrawaddy (Ayeyarwady) Delta", "Myanmar", CLASS_TIDAL, "Real",
              16.20, 95.30, 9, 2.4, rot_deg=10.0, crop_box=(0.06, 0.94, 0.06, 0.94), levee_scale=1.05,
              dem_provider="USGS/NASA SRTM"),
    DeltaSpec(12, "delta_mekong", "Mekong River Delta", "Vietnam", CLASS_TIDAL, "Real",
              9.80, 106.20, 9, 2.4, rot_deg=-45.0, crop_box=(0.06, 0.94, 0.06, 0.94), levee_scale=1.00,
              dem_provider="USGS/NASA SRTM"),
    DeltaSpec(13, "delta_orinoco", "Orinoco River Delta", "Venezuela", CLASS_TIDAL, "Real",
              9.25, -61.35, 9, 2.4, rot_deg=-130.0, crop_box=(0.06, 0.94, 0.06, 0.94), levee_scale=1.05,
              dem_provider="USGS/NASA SRTM"),
    DeltaSpec(14, "delta_fly", "Fly River Delta", "Papua New Guinea", CLASS_TIDAL, "Real",
              -8.45, 143.45, 10, 2.2, rot_deg=-65.0, crop_box=(0.06, 0.94, 0.06, 0.94), levee_scale=1.00,
              dem_provider="USGS/NASA SRTM"),
    DeltaSpec(15, "delta_volga", "Volga River Delta", "Astrakhan, Russia", CLASS_FLUVIAL, "Real",
              46.00, 48.45, 9, 2.4, rot_deg=-25.0, crop_box=(0.06, 0.94, 0.06, 0.94), levee_scale=1.10,
              dem_provider="USGS/NASA SRTM", use_dem_sea_fallback=False),
    DeltaSpec(16, "delta_selenga", "Selenga River Delta", "Lake Baikal, Russia", CLASS_FLUVIAL, "Real",
              52.25, 106.45, 10, 2.0, rot_deg=135.0, crop_box=(0.06, 0.94, 0.06, 0.94), levee_scale=1.10,
              dem_provider="USGS/NASA SRTM"),
    DeltaSpec(17, "delta_indus", "Indus River Delta", "Sindh, Pakistan", CLASS_TIDAL, "Real",
              24.05, 67.55, 9, 2.2, rot_deg=35.0, crop_box=(0.06, 0.94, 0.06, 0.94), levee_scale=1.00,
              dem_provider="USGS/NASA SRTM"),
    DeltaSpec(18, "delta_mahakam", "Mahakam River Delta", "Kalimantan, Indonesia", CLASS_TIDAL, "Real",
              -0.65, 117.45, 10, 2.0, rot_deg=-75.0, crop_box=(0.06, 0.94, 0.06, 0.94), levee_scale=1.05,
              dem_provider="USGS/NASA SRTM"),
    DeltaSpec(19, "delta_ebro", "Ebro River Delta", "Catalonia, Spain", CLASS_WAVE, "Real",
              40.70, 0.72, 11, 1.8, rot_deg=-90.0, crop_box=(0.06, 0.94, 0.06, 0.94), levee_scale=1.00,
              dem_provider="EU-DEM (Copernicus) / SRTM"),
    DeltaSpec(20, "delta_po", "Po River Delta", "Veneto, Italy", CLASS_FLUVIAL, "Real",
              44.95, 12.40, 11, 2.0, rot_deg=-90.0, crop_box=(0.06, 0.94, 0.06, 0.94), levee_scale=1.00,
              dem_provider="EU-DEM (Copernicus) / SRTM", use_dem_sea_fallback=False),
    DeltaSpec(21, "delta_rhone", "Rhone (Camargue) Delta", "Provence, France", CLASS_WAVE, "Real",
              43.52, 4.62, 10, 2.0, rot_deg=-15.0, crop_box=(0.06, 0.94, 0.06, 0.94), levee_scale=1.00,
              dem_provider="EU-DEM (Copernicus) / SRTM"),
    DeltaSpec(22, "delta_zambezi", "Zambezi River Delta", "Sofala, Mozambique", CLASS_WAVE, "Real",
              -18.75, 36.20, 10, 2.2, rot_deg=-40.0, crop_box=(0.06, 0.94, 0.06, 0.94), levee_scale=1.05,
              dem_provider="USGS/NASA SRTM"),
    DeltaSpec(23, "delta_kolyma", "Kolyma River Delta", "Sakha Republic, Russia", CLASS_ARCTIC, "Real",
              69.45, 161.15, 9, 2.2, rot_deg=150.0, crop_box=(0.06, 0.94, 0.06, 0.94), levee_scale=1.10,
              dem_provider="ArcticDEM / USGS GMTED2010"),

    # --- 4 In-House Procedural Galloway-Triad Archetypes ---
    DeltaSpec(24, "proc_birdsfoot", "Procedural Fluvial Bird's-Foot", "In-house synthetic", CLASS_FLUVIAL, "Procedural",
              levee_scale=1.20, dem_provider="None (in-house Galloway-triad generator)"),
    DeltaSpec(25, "proc_tidal_funnel", "Procedural Tide-Dominated Funnel", "In-house synthetic", CLASS_TIDAL, "Procedural",
              levee_scale=1.00, dem_provider="None (in-house Galloway-triad generator)"),
    DeltaSpec(26, "proc_wave_arcuate", "Procedural Wave-Dominated Arcuate", "In-house synthetic", CLASS_WAVE, "Procedural",
              levee_scale=1.10, dem_provider="None (in-house Galloway-triad generator)"),
    DeltaSpec(27, "proc_braided_fan", "Procedural Arctic Anastomosing Fan", "In-house synthetic", CLASS_ARCTIC, "Procedural",
              levee_scale=1.15, dem_provider="None (in-house Galloway-triad generator)"),
]


def latlon_to_tile_float(lat: float, lon: float, z: int) -> Tuple[float, float]:
    lat_r = math.radians(lat)
    n = 2.0 ** z
    x = (lon + 180.0) / 360.0 * n
    y = (1.0 - math.asinh(math.tan(lat_r)) / math.pi) / 2.0 * n
    return x, y


def fetch_bytes(url: str, session: requests.Session, retries: int = 3) -> Optional[bytes]:
    for attempt in range(retries):
        try:
            r = session.get(url, timeout=20)
            if r.status_code == 200:
                return r.content
            if r.status_code == 404:
                return None
        except requests.RequestException:
            if attempt == retries - 1:
                return None
            time.sleep(0.5 * (attempt + 1))
    return None


def fetch_mosaic(
    lat: float,
    lon: float,
    zoom: int,
    span_tiles: float,
    url_template: str,
    mode: str,
    fill_val: Tuple[int, ...],
    session: requests.Session,
) -> Tuple[np.ndarray, int, int, str]:
    tile_px = 256
    cx, cy = latlon_to_tile_float(lat, lon, zoom)
    half = span_tiles / 2.0
    x0_f, x1_f = cx - half, cx + half
    y0_f, y1_f = cy - half, cy + half

    tx0, tx1 = int(math.floor(x0_f)), int(math.floor(x1_f - 1e-9))
    ty0, ty1 = int(math.floor(y0_f)), int(math.floor(y1_f - 1e-9))
    nx = tx1 - tx0 + 1
    ny = ty1 - ty0 + 1
    channels = len(fill_val)

    canvas = np.zeros((ny * tile_px, nx * tile_px, channels), dtype=np.uint8)
    for c, v in enumerate(fill_val):
        canvas[:, :, c] = v

    coords = [(tx, ty) for ty in range(ty0, ty1 + 1) for tx in range(tx0, tx1 + 1)]
    sample_url = url_template.format(z=zoom, x=tx0, y=ty0)

    def _download(coord: Tuple[int, int]):
        tx, ty = coord
        url = url_template.format(z=zoom, x=tx, y=ty)
        data = fetch_bytes(url, session)
        return tx, ty, data

    with ThreadPoolExecutor(max_workers=6) as ex:
        results = list(ex.map(_download, coords))

    n_ok = 0
    for tx, ty, data in results:
        if data is None:
            continue
        try:
            img = Image.open(io.BytesIO(data)).convert(mode)
            arr = np.asarray(img, dtype=np.uint8)
            if arr.ndim == 2:
                arr = arr[:, :, None]
            if arr.shape[:2] != (tile_px, tile_px):
                img = img.resize((tile_px, tile_px), Image.BILINEAR)
                arr = np.asarray(img, dtype=np.uint8)
                if arr.ndim == 2:
                    arr = arr[:, :, None]
            ix = (tx - tx0) * tile_px
            iy = (ty - ty0) * tile_px
            canvas[iy : iy + tile_px, ix : ix + tile_px] = arr[:, :, :channels]
            n_ok += 1
        except Exception:
            continue

    px0 = int(round((x0_f - tx0) * tile_px))
    py0 = int(round((y0_f - ty0) * tile_px))
    crop_w = int(round(span_tiles * tile_px))
    crop_h = int(round(span_tiles * tile_px))
    px0 = max(0, min(px0, canvas.shape[1] - crop_w))
    py0 = max(0, min(py0, canvas.shape[0] - crop_h))
    cropped = canvas[py0 : py0 + crop_h, px0 : px0 + crop_w]
    return cropped, n_ok, len(coords), sample_url


def decode_terrarium(rgb: np.ndarray) -> np.ndarray:
    r = rgb[:, :, 0].astype(np.float64)
    g = rgb[:, :, 1].astype(np.float64)
    b = rgb[:, :, 2].astype(np.float64)
    return ((r * 256.0 + g + b / 256.0) - 32768.0).astype(np.float32)


def decode_jrc_occ(rgba: np.ndarray) -> np.ndarray:
    """Decode JRC Global Surface Water occurrence PNG tile into [0, 1] probability."""
    # JRC occurrence tiles use RGBA where alpha > 0 indicates water occurrence;
    # color ramp goes from magenta/blue (low occ) to deep blue/cyan (high occ),
    # or grayscale intensity depending on tile set. Use luminance+alpha robustly.
    rgb = rgba[:, :, :3].astype(np.float32)
    alpha = rgba[:, :, 3].astype(np.float32) / 255.0
    # In JRC tiles2021/occurrence, non-water is transparent (alpha == 0),
    # water pixels have alpha == 255 and blue channel high; pink/violet = low occ, dark blue = high occ.
    # Specifically, in the JRC palette: R decreases from 255->0 as occ goes 1%->100%, B stays high.
    r = rgb[:, :, 0] / 255.0
    b = rgb[:, :, 2] / 255.0
    is_colored = alpha > 0.1
    occ = np.where(is_colored, np.clip(0.35 + 0.65 * (1.0 - r) * np.maximum(b, 0.4), 0.0, 1.0), 0.0)
    return occ.astype(np.float32)


def fetch_or_load_raw_delta(
    spec: DeltaSpec, cache_dir: Path, session: requests.Session
) -> Tuple[np.ndarray, np.ndarray, str, str]:
    """Returns (elev_m, water_prob, terrarium_sample_url, jrc_sample_url)."""
    if spec.existing_npz:
        p = WATER_R4_DATA / spec.existing_npz
        if p.exists():
            d = np.load(p)
            elev = d["elev_m"].astype(np.float64)
            wo = d["water_occ"].astype(np.float64)
            wm = d["water_mask"].astype(np.float64)
            wprob = np.clip(np.maximum(wo, 0.85 * wm), 0.0, 1.0)
            cx, cy = latlon_to_tile_float(spec.lat, spec.lon, spec.zoom)
            t_url = TERRARIUM_URL.format(z=spec.zoom, x=int(cx), y=int(cy))
            j_url = JRC_OCC_URL.format(z=spec.zoom, x=int(cx), y=int(cy))
            return elev, wprob, t_url, j_url

    cache_file = cache_dir / f"{spec.name}.npz"
    if cache_file.exists():
        d = np.load(cache_file)
        return (
            d["elev_m"].astype(np.float64),
            d["water_prob"].astype(np.float64),
            str(d["terrarium_url"]),
            str(d["jrc_url"]),
        )

    cache_dir.mkdir(parents=True, exist_ok=True)
    dem_rgb, ok_d, tot_d, t_url = fetch_mosaic(
        spec.lat, spec.lon, spec.zoom, spec.span_tiles,
        TERRARIUM_URL, "RGB", (128, 0, 0), session,
    )
    jrc_rgba, ok_j, tot_j, j_url = fetch_mosaic(
        spec.lat, spec.lon, spec.zoom, spec.span_tiles,
        JRC_OCC_URL, "RGBA", (0, 0, 0, 0), session,
    )
    elev = decode_terrarium(dem_rgb)
    wocc = decode_jrc_occ(jrc_rgba)
    # Combine JRC occurrence with sea-level bathymetry (elev <= 0.05m) so open ocean is always wet,
    # except for below-sea-level basins (Caspian/Volga, Po polders) where JRC water occurrence is authoritative.
    if spec.use_dem_sea_fallback:
        sea_from_dem = (elev <= 0.15).astype(np.float32)
        wprob = np.clip(np.maximum(wocc, 0.90 * sea_from_dem), 0.0, 1.0)
    else:
        wprob = np.clip(wocc, 0.0, 1.0)

    # Resize to 512x512 for compact caching
    out_px = 512
    elev_512 = np.asarray(Image.fromarray(elev, mode="F").resize((out_px, out_px), Image.BILINEAR), dtype=np.float32)
    wprob_512 = np.asarray(Image.fromarray(wprob, mode="F").resize((out_px, out_px), Image.BILINEAR), dtype=np.float32)

    np.savez_compressed(
        cache_file,
        elev_m=elev_512,
        water_prob=wprob_512,
        terrarium_url=np.array(t_url),
        jrc_url=np.array(j_url),
    )
    print(f"  [fetch] {spec.name}: DEM {ok_d}/{tot_d}, JRC {ok_j}/{tot_j}, wet={float((wprob_512>0.4).mean()):.2f}")
    return elev_512.astype(np.float64), wprob_512.astype(np.float64), t_url, j_url


def _quantize_u8(arr: np.ndarray, vmin: float, vmax: float) -> np.ndarray:
    t = np.clip((arr - vmin) / max(1e-9, vmax - vmin), 0.0, 1.0)
    return np.round(t * 255.0).astype(np.uint8)


def _radial_fan_envelope(out_size: int) -> np.ndarray:
    """Smooth radial/elliptical fan envelope with ZERO rectangular box edges."""
    yy, xx = np.mgrid[0:out_size, 0:out_size]
    u = (xx / (out_size - 1)) * 2.0 - 1.0
    v = (yy / (out_size - 1)) * 2.0 - 1.0
    # Center the radial fan slightly seaward of apex so apex (0, -0.95) is inside
    r = np.hypot(u / 0.92, (v + 0.05) / 0.94)
    # Smooth cubic falloff from r=0.68 to r=0.98 (strictly 0 on all 4 tile edges!)
    t = np.clip((0.98 - r) / 0.30, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def canonicalize_real_delta(
    elev: np.ndarray,
    wprob: np.ndarray,
    rot_deg: float,
    crop_box: Tuple[float, float, float, float],
    levee_scale: float,
    out_size: int = TILE_SIZE,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Canonicalize a real Earth delta tile into (water_prob, rel_elev, envelope) uint8 [192x192]."""
    if abs(rot_deg) > 1e-3:
        elev_r = ndimage.rotate(elev, rot_deg, reshape=False, order=1, mode="nearest")
        wprob_r = ndimage.rotate(wprob, rot_deg, reshape=False, order=1, mode="nearest")
    else:
        elev_r = elev
        wprob_r = wprob

    H, W = elev_r.shape
    r0 = int(round(crop_box[0] * H))
    r1 = int(round(crop_box[1] * H))
    c0 = int(round(crop_box[2] * W))
    c1 = int(round(crop_box[3] * W))
    elev_c = elev_r[r0:r1, c0:c1]
    wprob_c = wprob_r[r0:r1, c0:c1]

    zr = out_size / elev_c.shape[0]
    zc = out_size / elev_c.shape[1]
    elev_s = ndimage.zoom(elev_c, (zr, zc), order=1)
    wprob_s = np.clip(ndimage.zoom(wprob_c, (zr, zc), order=1), 0.0, 1.0)

    # Remove tiny isolated pond specks (<8 px)
    wet_raw = wprob_s > 0.42
    lbl_w, nw = ndimage.label(wet_raw, structure=np.ones((3, 3), dtype=int))
    if nw > 0:
        wsizes = np.bincount(lbl_w.ravel())
        wsizes[0] = 0
        specks = np.isin(lbl_w, np.where(wsizes < 8)[0])
        wprob_s = np.where(specks, np.minimum(wprob_s, 0.15), wprob_s)

    wet = wprob_s > 0.42
    # Open sea: broad water connected to the bottom edge
    yy_k, xx_k = np.ogrid[-5:6, -5:6]
    disk5 = (xx_k * xx_k + yy_k * yy_k) <= 25
    open_sea_core = ndimage.binary_opening(wet, structure=disk5)
    slbl, _ = ndimage.label(open_sea_core)
    bot_lbls = set(np.unique(slbl[-1, :])) - {0}
    open_sea = np.isin(slbl, list(bot_lbls)) if bot_lbls else np.zeros_like(wet)
    open_sea = ndimage.binary_dilation(open_sea, iterations=3) & wet

    delta_land = ~wet
    delta_chan = wet & (~open_sea)

    dry_vals = elev_s[delta_land]
    med_land = float(np.median(dry_vals)) if dry_vals.size > 20 else 2.0
    p90_land = float(np.percentile(dry_vals, 90)) if dry_vals.size > 20 else 5.0
    spread = max(1.0, min(8.0, p90_land - med_land))

    dist_chan = ndimage.distance_transform_edt(~delta_chan)
    dem_rel = np.clip((elev_s - med_land) / spread, -0.8, 1.5)
    levee_ridge = np.exp(-((dist_chan - 1.5) / 2.6) ** 2) * (1.8 * levee_scale)
    marsh_base = 0.45 + 0.55 * np.clip(dem_rel, 0.0, 1.2) + levee_ridge

    dist_dry = ndimage.distance_transform_edt(wet)
    chan_depth = -np.clip(1.6 + 0.65 * dist_dry, 1.6, 3.8)
    sea_depth = -np.clip(2.2 + 0.35 * dist_dry, 2.2, 4.0)

    rel_elev = np.where(open_sea, sea_depth, np.where(delta_chan, chan_depth, marsh_base))
    rel_elev = np.clip(rel_elev, -4.0, 4.0)

    # Smooth radial fan envelope (ZERO rectangular box edges!)
    dist_to_land = ndimage.distance_transform_edt(~delta_land)
    env_sea = np.exp(-(dist_to_land / 14.0) ** 2)
    radial = _radial_fan_envelope(out_size)
    envelope = np.clip(env_sea * radial, 0.0, 1.0)
    envelope = ndimage.gaussian_filter(envelope, sigma=2.0) * radial

    return (
        _quantize_u8(wprob_s, 0.0, 1.0),
        _quantize_u8(rel_elev, -4.0, 4.0),
        _quantize_u8(envelope, 0.0, 1.0),
    )


def generate_procedural_delta(
    spec: DeltaSpec, out_size: int = TILE_SIZE
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """In-house procedural Galloway-triad delta archetype generator (100% original code)."""
    rng = np.random.default_rng(10007 + spec.id * 7919)
    yy, xx = np.mgrid[0:out_size, 0:out_size]
    u = (xx / (out_size - 1)) * 2.0 - 1.0
    v = (yy / (out_size - 1)) * 2.0 - 1.0

    # Smooth multi-frequency noise helper
    def smooth_noise(seed_off: int, sigma: float) -> np.ndarray:
        r = np.random.default_rng(seed_off)
        n = r.standard_normal((out_size, out_size))
        n = ndimage.gaussian_filter(n, sigma=sigma)
        return n / max(1e-6, float(np.std(n)))

    n_macro = smooth_noise(spec.id * 97 + 1, 14.0)
    n_mid = smooth_noise(spec.id * 97 + 2, 5.5)
    n_fine = smooth_noise(spec.id * 97 + 3, 2.0)

    # Polar coordinates from apex (0, -0.92)
    dv = v + 0.92
    rad = np.hypot(u, dv)
    ang = np.arctan2(u, np.maximum(dv, 1e-4))  # 0 = South, +/- pi/2 = East/West

    chan_mask = np.zeros((out_size, out_size), dtype=np.float64)
    land_mask = np.zeros((out_size, out_size), dtype=np.float64)

    def draw_branch(u0: float, v0: float, angle: float, length: float, width: float, depth: int, max_d: int):
        steps = max(16, int(length * out_size * 0.65))
        cu, cv = u0, v0
        ang_cur = angle
        step_len = length / steps
        for s in range(steps):
            frac = s / max(1, steps - 1)
            # Gentle organic meander
            ang_cur += rng.normal(0.0, 0.045)
            cu += math.sin(ang_cur) * step_len
            cv += math.cos(ang_cur) * step_len
            if abs(cu) > 0.98 or cv > 0.96 or cv < -0.98:
                break
            w_cur = width * (1.0 - 0.35 * frac) if spec.galloway_class != CLASS_TIDAL else width * (0.75 + 0.55 * frac)
            d2 = (u - cu) ** 2 + (v - cv) ** 2
            chan_mask[:] = np.maximum(chan_mask, np.exp(-d2 / max(1e-5, w_cur * w_cur)))
            # Natural levee land ribbon flanking channel
            lev_r = w_cur * (3.2 if spec.galloway_class == CLASS_FLUVIAL else 4.2)
            land_mask[:] = np.maximum(land_mask, np.exp(-d2 / max(1e-5, lev_r * lev_r)))
            if depth < max_d and s in (int(steps * 0.42), int(steps * 0.72)):
                split = rng.uniform(0.32, 0.58)
                draw_branch(cu, cv, ang_cur - split, length * 0.68, w_cur * 0.72, depth + 1, max_d)
                draw_branch(cu, cv, ang_cur + split, length * 0.68, w_cur * 0.72, depth + 1, max_d)

    if spec.galloway_class == CLASS_FLUVIAL:
        # Bird's-foot: 3 primary passes with pronounced flanking levees + open interdistributary bays
        for a0 in (-0.42, 0.04, 0.46):
            draw_branch(0.0, -0.92, a0, 1.48, 0.036, 0, 2)
        land_body = np.clip(land_mask + 0.25 * n_mid - 0.35 * np.clip(rad - 1.15, 0.0, 1.0), 0.0, 1.0)
        wet = (chan_mask > 0.36) | (land_body < 0.34)
    elif spec.galloway_class == CLASS_TIDAL:
        # Tidal funnel: wide flaring creeks carving a dense marsh plain
        for a0 in (-0.65, -0.32, -0.05, 0.28, 0.60):
            draw_branch(0.0, -0.92, a0, 1.55, 0.032, 0, 2)
        fan_r = 1.38 + 0.14 * n_macro + 0.06 * n_mid
        in_fan = (rad < fan_r) & (np.abs(ang) < 1.18 + 0.12 * n_macro)
        wet = (~in_fan) | (chan_mask > 0.34)
    elif spec.galloway_class == CLASS_WAVE:
        # Wave-dominated arcuate: smooth cuspate coastline + 3 main passes + barrier lagoons
        for a0 in (-0.48, 0.02, 0.50):
            draw_branch(0.0, -0.92, a0, 1.40, 0.030, 0, 1)
        arc_r = 1.28 * (1.0 - 0.22 * (ang ** 2)) + 0.07 * n_macro
        in_fan = (rad < arc_r) & (dv > -0.05)
        lagoon = (rad > arc_r - 0.18) & (rad < arc_r - 0.06) & (n_mid > 0.25)
        wet = (~in_fan) | (chan_mask > 0.38) | lagoon
    else:
        # Arctic anastomosing braided fan: dense multi-thread network
        for a0 in np.linspace(-0.75, 0.75, 7):
            draw_branch(0.0, -0.92, float(a0), 1.48, 0.026, 0, 2)
        fan_r = 1.42 + 0.12 * n_macro + 0.05 * n_fine
        in_fan = (rad < fan_r) & (np.abs(ang) < 1.22)
        wet = (~in_fan) | (chan_mask > 0.32)

    wprob = ndimage.gaussian_filter(wet.astype(np.float64), sigma=0.75)
    wprob = np.clip(wprob, 0.0, 1.0)
    wet_b = wprob > 0.45
    land_b = ~wet_b

    dist_chan = ndimage.distance_transform_edt(~wet_b)
    dist_dry = ndimage.distance_transform_edt(wet_b)
    levee = np.exp(-((dist_chan - 1.5) / 2.6) ** 2) * (1.8 * spec.levee_scale)
    land_h = 0.50 + 0.35 * np.clip(n_mid, -0.5, 1.2) + levee
    wat_h = -np.clip(1.6 + 0.55 * dist_dry, 1.6, 3.8)
    rel_elev = np.clip(np.where(wet_b, wat_h, land_h), -4.0, 4.0)

    dist_to_land = ndimage.distance_transform_edt(~land_b)
    env_sea = np.exp(-(dist_to_land / 14.0) ** 2)
    radial = _radial_fan_envelope(out_size)
    envelope = ndimage.gaussian_filter(np.clip(env_sea * radial, 0.0, 1.0), sigma=2.0) * radial

    return (
        _quantize_u8(wprob, 0.0, 1.0),
        _quantize_u8(rel_elev, -4.0, 4.0),
        _quantize_u8(envelope, 0.0, 1.0),
    )


def downsample_u8_2x(arr: np.ndarray) -> np.ndarray:
    """Exact 2x2 box-filter downsample matching Rust integer rounding."""
    h, w = arr.shape
    a = arr.reshape(h // 2, 2, w // 2, 2).astype(np.uint16)
    return ((a.sum(axis=(1, 3)) + 2) // 4).astype(np.uint8)


def packbits_encode(data: bytes) -> bytes:
    """Simple lossless PackBits-style RLE codec:
      - ctrl < 128: literal run of (ctrl + 1) bytes
      - ctrl >= 128: repeat run of (ctrl - 128 + 3) copies of next byte (max 130)
    """
    out = bytearray()
    n = len(data)
    i = 0
    while i < n:
        # Check for repeat run of length >= 3
        run_len = 1
        while i + run_len < n and run_len < 130 and data[i + run_len] == data[i]:
            run_len += 1
        if run_len >= 3:
            out.append(128 + (run_len - 3))
            out.append(data[i])
            i += run_len
        else:
            # Accumulate literal run until a repeat of >= 3 or max 128
            lit_start = i
            i += 1
            while i < n and (i - lit_start) < 128:
                if i + 2 < n and data[i] == data[i + 1] == data[i + 2]:
                    break
                i += 1
            lit_len = i - lit_start
            out.append(lit_len - 1)
            out.extend(data[lit_start:i])
    return bytes(out)


def packbits_decode(encoded: bytes, expected_len: int) -> bytes:
    out = bytearray()
    i = 0
    n = len(encoded)
    while i < n and len(out) < expected_len:
        ctrl = encoded[i]
        i += 1
        if ctrl < 128:
            lit_len = ctrl + 1
            out.extend(encoded[i : i + lit_len])
            i += lit_len
        else:
            rep_len = (ctrl - 128) + 3
            val = encoded[i]
            i += 1
            out.extend(bytes([val]) * rep_len)
    assert len(out) == expected_len, f"decoded {len(out)} != {expected_len}"
    return bytes(out)


def bake_atlas(cache_dir: Path, out_bin: Path, manifest_path: Path) -> None:
    session = requests.Session()
    session.headers.update({"User-Agent": "Keenis-Hydro-v21-Atlas-Baker/1.0"})

    payloads: List[bytes] = []
    manifest_entries: List[Dict] = []

    for spec in DELTA_SPECS:
        t_url = ""
        j_url = ""
        if spec.source_type == "Real":
            elev, wprob, t_url, j_url = fetch_or_load_raw_delta(spec, cache_dir, session)
            wp_u8, re_u8, ev_u8 = canonicalize_real_delta(
                elev, wprob, spec.rot_deg, spec.crop_box, spec.levee_scale, TILE_SIZE
            )
        else:
            wp_u8, re_u8, ev_u8 = generate_procedural_delta(spec, TILE_SIZE)

        # Build 4-level mipmaps (192, 96, 48, 24) and PackBits-encode each channel
        arch_buf = bytearray()
        cur = [wp_u8, re_u8, ev_u8]
        for m in range(MIP_LEVELS):
            sz = TILE_SIZE >> m
            for ch in range(3):
                raw = cur[ch].tobytes()
                enc = packbits_encode(raw)
                # Verify round-trip bit-exactness
                assert packbits_decode(enc, sz * sz) == raw
                arch_buf.extend(struct.pack("<I", len(enc)))
                arch_buf.extend(enc)
            if m + 1 < MIP_LEVELS:
                cur = [downsample_u8_2x(c) for c in cur]

        payloads.append(bytes(arch_buf))
        wet_frac = float((wp_u8 > 107).mean())
        env_frac = float((ev_u8 > 40).mean())
        manifest_entries.append({
            **asdict(spec),
            "terrarium_sample_url": t_url,
            "jrc_sample_url": j_url,
            "wet_fraction": round(wet_frac, 4),
            "envelope_fraction": round(env_frac, 4),
            "compressed_bytes": len(arch_buf),
        })
        print(f"  [{spec.id:02d}] {spec.name:20s} ({spec.source_type:10s}) wet={wet_frac:.2f} env={env_frac:.2f} size={len(arch_buf)/1024:.1f} KB")

    # Assemble binary file
    n_arch = len(DELTA_SPECS)
    header_size = 32
    table_size = n_arch * 40
    offset = header_size + table_size

    table_buf = bytearray()
    for spec, pl in zip(DELTA_SPECS, payloads):
        name_b = spec.name.encode("ascii")[:24].ljust(24, b"\x00")
        is_real = 1 if spec.source_type == "Real" else 0
        flags = is_real | ((spec.galloway_class & 0x7) << 1)
        table_buf.extend(struct.pack("<24sIIII", name_b, flags, offset, len(pl), 0))
        offset += len(pl)

    header = struct.pack(
        "<8sIIIIII",
        MAGIC,
        ATLAS_VERSION,
        n_arch,
        TILE_SIZE,
        MIP_LEVELS,
        ENCODING_PACKBITS,
        0,
    )

    out_bin.parent.mkdir(parents=True, exist_ok=True)
    full_bytes = header + bytes(table_buf) + b"".join(payloads)
    out_bin.write_bytes(full_bytes)

    sha256_hex = hashlib.sha256(full_bytes).hexdigest()
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest = {
        "version": ATLAS_VERSION,
        "archetype_count": n_arch,
        "real_count": sum(1 for s in DELTA_SPECS if s.source_type == "Real"),
        "procedural_count": sum(1 for s in DELTA_SPECS if s.source_type == "Procedural"),
        "tile_size": TILE_SIZE,
        "mip_levels": MIP_LEVELS,
        "binary_size_bytes": len(full_bytes),
        "sha256": sha256_hex,
        "archetypes": manifest_entries,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"\n[DONE] Baked {out_bin} ({len(full_bytes):,} bytes = {len(full_bytes)/1048576:.3f} MiB)")
    print(f"       Archetypes: {n_arch} ({manifest['real_count']} Real-Earth, {manifest['procedural_count']} Procedural)")
    print(f"       SHA-256: {sha256_hex}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", type=Path, default=Path("data/raw_deltas"))
    ap.add_argument("--out", type=Path, default=Path("src/hydro_v21/earth_water_atlas.bin"))
    ap.add_argument("--manifest", type=Path, default=Path("data/atlas_manifest.json"))
    args = ap.parse_args()
    bake_atlas(args.cache_dir, args.out, args.manifest)


if __name__ == "__main__":
    main()
