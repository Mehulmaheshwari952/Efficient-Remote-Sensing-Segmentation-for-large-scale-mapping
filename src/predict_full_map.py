import os
import json
import argparse
import numpy as np
import rasterio
from scipy.ndimage import zoom
import torch
from tqdm import tqdm

from model_hybrid import HybridGeoF2ParaNet
from open_vocab import OpenVocabGeoSegmenter, BASE_CLASS_PROMPTS


def make_gaussian_weight(size: int = 256, sigma: float = 0.35) -> np.ndarray:
    ax = np.linspace(-1, 1, size)
    xx, yy = np.meshgrid(ax, ax)
    kernel = np.exp(-(xx ** 2 + yy ** 2) / (2 * sigma ** 2))
    return kernel.astype(np.float32)


def run_sliding_inference(
    mode: str = "closed",
    custom_prompts: list[str] | None = None,
    stride: int = 128,
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    s2_path = "data/processed/jaipur_s2_6band_10m.tif"
    stats_path = "data/tiles/stats.json"
    out_dir = "data/predictions"
    os.makedirs(out_dir, exist_ok=True)

    with open(stats_path) as f:
        stats = json.load(f)
    means = np.array(stats["band_means"], dtype=np.float32)[:, None, None]
    stds = np.array(stats["band_stds"], dtype=np.float32)[:, None, None]

    with rasterio.open(s2_path) as src:
        s2_raw = src.read().astype(np.float32)
        profile = src.profile.copy()

    _, H, W = s2_raw.shape
    valid_mask = np.any(s2_raw > 0, axis=0)
    s2_norm = ((np.clip(s2_raw, 0, 10000) / 10000.0) - means) / (stds + 1e-6)

    # Load model
    backbone = HybridGeoF2ParaNet(in_channels=6, num_classes=5).to(device)
    backbone.load_state_dict(torch.load("checkpoints/hybrid/hybrid_geof2paranet_best.pt", map_location=device))
    backbone.eval()

    if mode == "openvocab":
        model = OpenVocabGeoSegmenter(backbone).to(device)
        model.pixel_projector.load_state_dict(
            torch.load("checkpoints/openvocab/openvocab_adapter_best.pt", map_location=device)
        )
        model.eval()
        queries = custom_prompts if custom_prompts else [BASE_CLASS_PROMPTS[i] for i in range(5)]
        text_embeds = model.encode_text_queries(queries, device)
        num_classes = len(queries)
        out_tif = os.path.join(out_dir, "jaipur_openvocab_map.tif")
    else:
        model = backbone
        num_classes = 5
        out_tif = os.path.join(out_dir, "jaipur_hybrid_lulc_map.tif")

    ps, cw, cs = 256, 768, 128
    pad = (cw - ps) // 2
    s2_padded = np.pad(s2_norm, ((0, 0), (pad, pad), (pad, pad)), mode="reflect")
    zoom_factor = cs / cw
    gauss_w = make_gaussian_weight(ps)

    prob_accum = np.zeros((num_classes, H, W), dtype=np.float32)
    weight_accum = np.zeros((H, W), dtype=np.float32)

    ys = sorted(set(list(range(0, H - ps + 1, stride)) + [H - ps]))
    xs = sorted(set(list(range(0, W - ps + 1, stride)) + [W - ps]))

    with torch.no_grad():
        for y in tqdm(ys, desc=f"Seamless Inference ({mode})"):
            for x in xs:
                local_np = s2_norm[:, y : y + ps, x : x + ps]
                ctx_raw = s2_padded[:, y : y + cw, x : x + cw]
                ctx_np = zoom(ctx_raw, (1, zoom_factor, zoom_factor), order=1)

                local_t = torch.from_numpy(local_np[None]).float().to(device)
                ctx_t = torch.from_numpy(ctx_np[None]).float().to(device)

                with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                    if mode == "openvocab":
                        logits = model(local_t, ctx_t, text_embeds, refine=True)
                    else:
                        logits = model(local_t, ctx_t)["logits"]
                    probs = torch.softmax(logits, dim=1)[0].cpu().numpy()

                prob_accum[:, y : y + ps, x : x + ps] += probs * gauss_w[None, :, :]
                weight_accum[y : y + ps, x : x + ps] += gauss_w

    final_probs = prob_accum / np.maximum(weight_accum[None, :, :], 1e-6)
    pred_map = final_probs.argmax(axis=0).astype(np.uint8)
    pred_map[~valid_mask] = 255

    profile.update(count=1, dtype="uint8", nodata=255, compress="LZW")
    with rasterio.open(out_tif, "w", **profile) as dst:
        dst.write(pred_map, 1)

    # Print area statistics in sq. km (each pixel = 10m x 10m = 100 m^2 = 0.0001 km^2)
    names = custom_prompts if (mode == "openvocab" and custom_prompts) else stats["class_names"]
    print(f"\nSaved full georeferenced map -> {out_tif}")
    print("=== JAIPUR LAND COVER AREA BREAKDOWN (sq. km) ===")
    for cid, cname in enumerate(names):
        area_km2 = float((pred_map == cid).sum()) * 0.0001
        print(f"  [{cid}] {cname:<22}: {area_km2:8.2f} sq. km")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["closed", "openvocab"], default="closed")
    parser.add_argument("--prompts", nargs="+", default=None, help="Custom text prompts for openvocab mode")
    args = parser.parse_args()
    run_sliding_inference(mode=args.mode, custom_prompts=args.prompts)