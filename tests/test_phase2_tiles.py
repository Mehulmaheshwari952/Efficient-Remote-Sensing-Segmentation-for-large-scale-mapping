import os
import glob
import json
import numpy as np

TILES_DIR = "data/tiles"


def test_stats_json_valid():
    stats_file = os.path.join(TILES_DIR, "stats.json")
    assert os.path.exists(stats_file), "Missing data/tiles/stats.json"
    with open(stats_file) as f:
        stats = json.load(f)

    assert len(stats["band_means"]) == 6
    assert len(stats["band_stds"]) == 6
    assert all(s > 0 for s in stats["band_stds"]), "Zero std detected in a spectral band"
    assert len(stats["class_names"]) == 5


def test_tile_shapes_and_labels():
    for split in ["train", "val", "test"]:
        files = sorted(glob.glob(os.path.join(TILES_DIR, split, "*.npz")))
        assert len(files) > 0, f"No tiles found in {split}"

        # Check first, middle, and last tile per split
        for fpath in [files[0], files[len(files) // 2], files[-1]]:
            d = np.load(fpath)
            assert d["local_img"].shape == (6, 256, 256), f"Bad local_img shape in {fpath}"
            assert d["global_ctx"].shape == (6, 128, 128), f"Bad global_ctx shape in {fpath}"
            assert d["mask"].shape == (256, 256), f"Bad mask shape in {fpath}"
            assert not np.isnan(d["local_img"]).any(), f"NaNs in local_img: {fpath}"
            assert not np.isnan(d["global_ctx"]).any(), f"NaNs in global_ctx: {fpath}"

            uniq = set(np.unique(d["mask"]))
            assert uniq.issubset({0, 1, 2, 3, 4, 255}), f"Invalid mask IDs {uniq} in {fpath}"


def test_no_spatial_leakage_across_splits():
    split_y_ranges = {}
    for split in ["train", "val", "test"]:
        files = glob.glob(os.path.join(TILES_DIR, split, "*.npz"))
        ys = [int(np.load(f)["coords"][0]) for f in files]
        split_y_ranges[split] = (min(ys), max(ys) + 256)

    assert split_y_ranges["train"][1] <= split_y_ranges["val"][0], (
        f"Train/Val spatial overlap: {split_y_ranges}"
    )
    assert split_y_ranges["val"][1] <= split_y_ranges["test"][0], (
        f"Val/Test spatial overlap: {split_y_ranges}"
    )