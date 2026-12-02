import os
import sys
import numpy as np
import rasterio

sys.path.insert(0, os.path.abspath("src"))
from predict_full_map import make_gaussian_weight


def test_gaussian_blending_kernel():
    w = make_gaussian_weight(size=256, sigma=0.35)
    assert w.shape == (256, 256)
    assert w.min() > 0.0, "Gaussian weight kernel must stay strictly positive at corners"
    assert np.isclose(w[128, 128], 1.0, atol=1e-2)


def test_exported_prediction_geotiff():
    s2_path = "data/processed/jaipur_s2_6band_10m.tif"
    pred_path = "data/predictions/jaipur_hybrid_lulc_map.tif"
    assert os.path.exists(pred_path), f"Run predict_full_map.py first to generate {pred_path}"

    with rasterio.open(s2_path) as s2, rasterio.open(pred_path) as pred:
        assert pred.count == 1
        assert pred.shape == s2.shape, f"Shape mismatch: {pred.shape} vs {s2.shape}"
        assert pred.crs == s2.crs, f"CRS mismatch: {pred.crs} vs {s2.crs}"
        assert pred.transform == s2.transform, "Geotransform mismatch"

        arr = pred.read(1)
        uniq = set(np.unique(arr))
        assert uniq.issubset({0, 1, 2, 3, 4, 255}), f"Unexpected class IDs in exported map: {uniq}"