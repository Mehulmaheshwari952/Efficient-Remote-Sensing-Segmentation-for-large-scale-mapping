import os
import numpy as np
import rasterio

S2_PATH = "data/processed/jaipur_s2_6band_10m.tif"
WC_PATH = "data/processed/jaipur_worldcover_10m.tif"


def test_processed_files_exist():
    assert os.path.exists(S2_PATH), f"Missing {S2_PATH}"
    assert os.path.exists(WC_PATH), f"Missing {WC_PATH}"


def test_spatial_co_registration():
    with rasterio.open(S2_PATH) as s2, rasterio.open(WC_PATH) as wc:
        assert s2.count == 6, f"Expected 6 spectral bands, got {s2.count}"
        assert wc.count == 1, f"Expected 1 label band, got {wc.count}"
        assert s2.shape == wc.shape, f"Shape mismatch: S2 {s2.shape} vs WC {wc.shape}"
        assert s2.crs == wc.crs, f"CRS mismatch: S2 {s2.crs} vs WC {wc.crs}"
        assert s2.transform == wc.transform, "Affine geotransform mismatch between S2 and WorldCover"


def test_raster_value_sanity():
    with rasterio.open(S2_PATH) as s2:
        arr = s2.read()
        valid_ratio = (arr > 0).any(axis=0).mean()
        assert valid_ratio >= 0.85, f"Too many empty pixels ({valid_ratio:.2%})"
        assert not np.isnan(arr).any(), "NaN values detected in Sentinel-2 raster"

    with rasterio.open(WC_PATH) as wc:
        labels = np.unique(wc.read(1))
        expected_codes = {0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 100}
        assert set(labels).issubset(expected_codes), f"Unexpected WorldCover codes: {labels}"