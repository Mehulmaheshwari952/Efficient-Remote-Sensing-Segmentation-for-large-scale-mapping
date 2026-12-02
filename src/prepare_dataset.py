import os
import json
import numpy as np
import rasterio
from scipy.ndimage import zoom
from tqdm import tqdm

# ==============================================================================
# DATASET ENGINEERING CONFIGURATION
# ==============================================================================
CFG = {
    "s2_path": "data/processed/jaipur_s2_6band_10m.tif",
    "wc_path": "data/processed/jaipur_worldcover_10m.tif",
    "out_dir": "data/tiles",
    "patch_size": 256,          # Local high-res patch (256x256 @ 10m = 2.56 km)
    "context_window": 768,      # Wide regional context (768x768 @ 10m = 7.68 km)
    "context_size": 128,        # Downsampled global thumbnail fed to context branch
    "train_stride": 192,        # 25% overlap in train split for richer sample count
    "eval_stride": 256,         # Non-overlapping grid for val/test
    "train_ratio": 0.70,
    "val_ratio": 0.15,
}

# ESA WorldCover 2021 -> 5-Class Taxonomy
WC_REMAP = {
    50: 0,   # Built-up
    10: 1,   # Tree cover -> Vegetation/Forest
    20: 1,   # Shrubland  -> Vegetation/Forest
    30: 1,   # Grassland  -> Vegetation/Forest
    40: 2,   # Cropland
    80: 3,   # Permanent water -> Water
    90: 3,   # Herbaceous wetland -> Water
    60: 4,   # Bare / sparse vegetation -> Barren/Rock
    70: 4,   # Snow/ice -> Barren/Rock
    100: 4,  # Moss/lichen -> Barren/Rock
}

CLASS_NAMES = ["Built-up", "Vegetation/Forest", "Cropland", "Water", "Barren/Rock"]


def remap_worldcover(raw_mask: np.ndarray) -> np.ndarray:
    mapped = np.full(raw_mask.shape, 255, dtype=np.uint8)  # 255 = ignore_index
    for raw_id, target_id in WC_REMAP.items():
        mapped[raw_mask == raw_id] = target_id
    return mapped


def main():
    os.makedirs(CFG["out_dir"], exist_ok=True)

    with rasterio.open(CFG["s2_path"]) as src_s2:
        s2_img = src_s2.read().astype(np.float32)  # (6, H, W)
    with rasterio.open(CFG["wc_path"]) as src_wc:
        wc_raw = src_wc.read(1)                    # (H, W)

    _, H, W = s2_img.shape
    mask = remap_worldcover(wc_raw)

    # Mark zero-padding border pixels in Sentinel-2 as ignore (255)
    valid_s2 = np.any(s2_img > 0, axis=0)
    mask[~valid_s2] = 255

    # Spatial row boundaries (disjoint north-to-south blocks to prevent leakage)
    train_end = int(H * CFG["train_ratio"])
    val_end = int(H * (CFG["train_ratio"] + CFG["val_ratio"]))

    # Compute per-band mean/std strictly on valid training pixels (clipped at 10000 reflectance)
    s2_clipped = np.clip(s2_img, 0, 10000) / 10000.0
    train_region = s2_clipped[:, :train_end, :]
    train_valid = valid_s2[:train_end, :]

    means = [float(train_region[b][train_valid].mean()) for b in range(6)]
    stds = [float(train_region[b][train_valid].std()) for b in range(6)]

    # Class distribution check
    valid_labels = mask[mask != 255]
    class_counts = {
        CLASS_NAMES[c]: int((valid_labels == c).sum()) for c in range(len(CLASS_NAMES))
    }

    stats = {
        "band_means": means,
        "band_stds": stds,
        "class_names": CLASS_NAMES,
        "class_pixel_counts": class_counts,
        "image_shape": [H, W],
    }
    with open(os.path.join(CFG["out_dir"], "stats.json"), "w") as f:
        json.dump(stats, f, indent=2)

    print("Band Means:", [round(m, 4) for m in means])
    print("Band Stds: ", [round(s, 4) for s in stds])
    print("Class Pixel Distribution:", class_counts)

    # Pad image with reflection so edge patches can still extract 768x768 global context
    pad = (CFG["context_window"] - CFG["patch_size"]) // 2
    s2_padded = np.pad(s2_clipped, ((0, 0), (pad, pad), (pad, pad)), mode="reflect")
    zoom_factor = CFG["context_size"] / CFG["context_window"]

    splits = {
        "train": (0, train_end, CFG["train_stride"]),
        "val":   (train_end, val_end, CFG["eval_stride"]),
        "test":  (val_end, H, CFG["eval_stride"]),
    }

    for split_name, (y_start, y_end, stride) in splits.items():
        split_dir = os.path.join(CFG["out_dir"], split_name)
        os.makedirs(split_dir, exist_ok=True)
        ps = CFG["patch_size"]
        cw = CFG["context_window"]
        count = 0

        ys = list(range(y_start, y_end - ps + 1, stride))
        xs = list(range(0, W - ps + 1, stride))

        for y in tqdm(ys, desc=f"Tiling {split_name}"):
            for x in xs:
                patch_mask = mask[y : y + ps, x : x + ps]
                # Skip patches with >20% NoData pixels
                if (patch_mask == 255).mean() > 0.20:
                    continue

                local_patch = s2_clipped[:, y : y + ps, x : x + ps].astype(np.float32)

                # Extract 768x768 context centered on (y, x) in padded array and downsample to 128x128
                cy, cx = y, x  # top-left in padded coordinates equals (y, x) because pad = (cw - ps)//2
                ctx_raw = s2_padded[:, cy : cy + cw, cx : cx + cw]
                global_ctx = zoom(ctx_raw, (1, zoom_factor, zoom_factor), order=1).astype(np.float32)

                np.savez_compressed(
                    os.path.join(split_dir, f"tile_{count:05d}.npz"),
                    local_img=local_patch,
                    global_ctx=global_ctx,
                    mask=patch_mask,
                    coords=np.array([y, x], dtype=np.int32),
                )
                count += 1

        print(f"Saved {count} dual-scale tiles -> {split_dir}/")


if __name__ == "__main__":
    main()