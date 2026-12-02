import os
import math
import requests
import numpy as np
import rioxarray as rxr
import xarray as xr
from rioxarray.merge import merge_arrays
from rasterio.enums import Resampling
import pystac_client
import planetary_computer
from tqdm import tqdm

# ==============================================================================
# 1. TUNABLE PROJECT SETTINGS (Edit this block for any city/region!)
# ==============================================================================
CONFIG = {
    "region_name": "jaipur",
    # Bounding box: [min_lon (West), min_lat (South), max_lon (East), max_lat (North)]
    "bbox": [75.55, 26.70, 76.05, 27.10],
    "date_range": "2025-10-01/2026-03-31",
    "max_cloud_cover": 10.0,
    "min_valid_coverage": 0.90,  # Require >=90% non-empty pixels inside the bbox
    "bands": ["B02", "B03", "B04", "B08", "B11", "B12"],
    "output_dir": "data/processed",
}


def fetch_sentinel2_aoi(cfg: dict):
    """Queries Planetary Computer STAC, mosaicking same-day tiles so the full BBOX is covered."""
    os.makedirs(cfg["output_dir"], exist_ok=True)
    out_path = os.path.join(cfg["output_dir"], f"{cfg['region_name']}_s2_6band_10m.tif")

    print(f"[1/3] Searching Sentinel-2 L2A scenes for {cfg['region_name']}...")
    catalog = pystac_client.Client.open(
        "https://planetarycomputer.microsoft.com/api/stac/v1",
        modifier=planetary_computer.sign_inplace,
    )

    search = catalog.search(
        collections=["sentinel-2-l2a"],
        bbox=cfg["bbox"],
        datetime=cfg["date_range"],
        query={"eo:cloud_cover": {"lt": cfg["max_cloud_cover"]}},
    )

    items = list(search.items())
    if not items:
        raise RuntimeError("No scenes found! Widen 'date_range' or increase 'max_cloud_cover'.")

    # Group tiles by acquisition date (same orbital pass covers adjacent MGRS tiles)
    by_date = {}
    for it in items:
        d = str(it.datetime.date())
        by_date.setdefault(d, []).append(it)

    # Sort dates by lowest average cloud cover
    sorted_dates = sorted(
        by_date.keys(),
        key=lambda d: np.mean([x.properties["eo:cloud_cover"] for x in by_date[d]]),
    )

    chosen_items = None
    ref_da = None

    for d in sorted_dates:
        day_items = by_date[d]
        try:
            b02_das = [
                rxr.open_rasterio(it.assets["B02"].href).rio.clip_box(*cfg["bbox"], crs="EPSG:4326")
                for it in day_items
            ]
            # Reproject all tiles to the first tile's UTM zone before merging
            base_crs = b02_das[0].rio.crs
            b02_das = [
                da if da.rio.crs == base_crs else da.rio.reproject(base_crs)
                for da in b02_das
            ]
            candidate_ref = merge_arrays(b02_das) if len(b02_das) > 1 else b02_das[0]
            # Clip strictly to exact bbox after merge
            candidate_ref = candidate_ref.rio.clip_box(*cfg["bbox"], crs="EPSG:4326")

            valid_ratio = float((candidate_ref.values > 0).mean())
            print(f"      Checking {d} ({len(day_items)} tile(s)) -> Valid pixel coverage: {valid_ratio*100:.1f}%")

            if valid_ratio >= cfg["min_valid_coverage"]:
                chosen_items = day_items
                ref_da = candidate_ref
                print(f"      Selected acquisition date: {d}!")
                break
        except Exception as e:
            continue

    if chosen_items is None:
        raise RuntimeError(
            f"No acquisition date reached {cfg['min_valid_coverage']*100:.0f}% valid coverage. "
            "Try lowering 'min_valid_coverage' or widening 'date_range'."
        )

    base_crs = ref_da.rio.crs
    band_arrays = []
    for band in tqdm(cfg["bands"], desc="      Downloading & mosaicking bands"):
        das = []
        for it in chosen_items:
            da = rxr.open_rasterio(it.assets[band].href).rio.clip_box(*cfg["bbox"], crs="EPSG:4326")
            if da.rio.crs != base_crs:
                da = da.rio.reproject(base_crs)
            das.append(da)

        merged = merge_arrays(das) if len(das) > 1 else das[0]
        # Match exact 10m grid & dimensions of ref_da (resamples 20m SWIR bands automatically)
        aligned = merged.rio.reproject_match(ref_da, resampling=Resampling.bilinear)
        band_arrays.append(aligned.squeeze("band", drop=True))

    stacked = xr.concat(band_arrays, dim="band")
    stacked = stacked.assign_coords(band=cfg["bands"])
    stacked.rio.write_crs(base_crs, inplace=True)

    stacked.rio.to_raster(out_path, compress="LZW", dtype="uint16")
    print(f"      Saved full Sentinel-2 stack -> {out_path} | Shape: {stacked.shape}")
    return out_path, ref_da


def fetch_and_align_worldcover(cfg: dict, ref_da: xr.DataArray) -> str:
    """Downloads matching 3x3 degree ESA WorldCover tile(s) and aligns to the Sentinel-2 grid."""
    out_path = os.path.join(cfg["output_dir"], f"{cfg['region_name']}_worldcover_10m.tif")
    raw_dir = "data/raw/worldcover"
    os.makedirs(raw_dir, exist_ok=True)

    min_lon, min_lat, max_lon, max_lat = cfg["bbox"]
    lat_starts = range(math.floor(min_lat / 3) * 3, math.floor(max_lat / 3) * 3 + 1, 3)
    lon_starts = range(math.floor(min_lon / 3) * 3, math.floor(max_lon / 3) * 3 + 1, 3)

    tile_das = []
    print("[2/3] Aligning ESA WorldCover 10m historical labels...")
    for lat in lat_starts:
        for lon in lon_starts:
            ns = f"N{abs(lat):02d}" if lat >= 0 else f"S{abs(lat):02d}"
            ew = f"E{abs(lon):03d}" if lon >= 0 else f"W{abs(lon):03d}"
            tile_name = f"ESA_WorldCover_10m_2021_v200_{ns}{ew}_Map.tif"
            local_tif = os.path.join(raw_dir, tile_name)

            if not os.path.exists(local_tif):
                url = f"https://s3.eu-central-1.amazonaws.com/esa-worldcover/v200/2021/map/{tile_name}"
                print(f"      Downloading {tile_name}...")
                with requests.get(url, stream=True) as r:
                    r.raise_for_status()
                    with open(local_tif, "wb") as f:
                        for chunk in r.iter_content(chunk_size=8192):
                            f.write(chunk)

            da = rxr.open_rasterio(local_tif).rio.clip_box(*cfg["bbox"], crs="EPSG:4326")
            tile_das.append(da)

    merged_wc = merge_arrays(tile_das) if len(tile_das) > 1 else tile_das[0]
    aligned_wc = merged_wc.rio.reproject_match(ref_da, resampling=Resampling.nearest)
    aligned_wc.rio.to_raster(out_path, compress="LZW", dtype="uint8")
    print(f"      Saved aligned WorldCover mask -> {out_path} | Shape: {aligned_wc.shape}")
    return out_path


if __name__ == "__main__":
    s2_path, ref_grid = fetch_sentinel2_aoi(CONFIG)
    wc_path = fetch_and_align_worldcover(CONFIG, ref_grid)
    print("\n[3/3] Full Jaipur Dataset Ready!")