import os
import glob
import json
import numpy as np
import torch
from torch.utils.data import Dataset


class JaipurLULCDataset(Dataset):
    """Loads dual-scale (256x256 local + 128x128 global context) 6-band Sentinel-2 tiles."""

    def __init__(self, split_dir: str, stats_path: str = "data/tiles/stats.json", augment: bool = False):
        self.files = sorted(glob.glob(os.path.join(split_dir, "*.npz")))
        if not self.files:
            raise FileNotFoundError(f"No .npz tiles found in {split_dir}")

        with open(stats_path, "r") as f:
            stats = json.load(f)

        self.means = np.array(stats["band_means"], dtype=np.float32)[:, None, None]
        self.stds = np.array(stats["band_stds"], dtype=np.float32)[:, None, None]
        self.augment = augment

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int):
        data = np.load(self.files[idx])
        local_img = data["local_img"]    # (6, 256, 256)
        global_ctx = data["global_ctx"]  # (6, 128, 128)
        mask = data["mask"]              # (256, 256)
        coords = data["coords"]          # (2,) -> [y, x]

        # Channel-wise z-score normalization
        local_img = (local_img - self.means) / (self.stds + 1e-6)
        global_ctx = (global_ctx - self.means) / (self.stds + 1e-6)

        # Synchronized dihedral (D4) geospatial augmentations
        if self.augment:
            if np.random.rand() < 0.5:
                local_img = np.flip(local_img, axis=2)
                global_ctx = np.flip(global_ctx, axis=2)
                mask = np.flip(mask, axis=1)
            if np.random.rand() < 0.5:
                local_img = np.flip(local_img, axis=1)
                global_ctx = np.flip(global_ctx, axis=1)
                mask = np.flip(mask, axis=0)
            k = np.random.randint(0, 4)
            if k > 0:
                local_img = np.rot90(local_img, k, axes=(1, 2))
                global_ctx = np.rot90(global_ctx, k, axes=(1, 2))
                mask = np.rot90(mask, k, axes=(0, 1))

        return {
            "local_img": torch.from_numpy(np.ascontiguousarray(local_img)).float(),
            "global_ctx": torch.from_numpy(np.ascontiguousarray(global_ctx)).float(),
            "mask": torch.from_numpy(np.ascontiguousarray(mask)).long(),
            "coords": torch.from_numpy(coords).int(),
        }