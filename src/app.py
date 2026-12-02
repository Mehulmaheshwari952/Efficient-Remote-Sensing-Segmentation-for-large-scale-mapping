import os
import json
import numpy as np
import rasterio
from scipy.ndimage import zoom
import torch
import streamlit as st
from PIL import Image

from model_hybrid import HybridGeoF2ParaNet
from open_vocab import OpenVocabGeoSegmenter, BASE_CLASS_PROMPTS

# ==============================================================================
# PAGE CONFIG & STYLING
# ==============================================================================
st.set_page_config(
    page_title="Jaipur Geo-AI | Open-Vocabulary LULC Segmentation",
    page_icon="🛰️",
    layout="wide",
)

PALETTE = np.array(
    [
        [231, 76, 60],    # 0: Built-up (Crimson Red)
        [39, 174, 96],    # 1: Vegetation/Forest (Forest Green)
        [241, 196, 15],   # 2: Cropland (Golden Yellow)
        [41, 128, 185],   # 3: Water (Deep Blue)
        [149, 165, 166],  # 4: Barren/Rock (Warm Gray)
    ],
    dtype=np.uint8,
)

# Extended palette when user enters >5 custom text prompts in Open-Vocab mode
EXTRA_COLORS = np.array(
    [
        [155, 89, 182],   # Purple
        [230, 126, 34],   # Orange
        [26, 188, 156],   # Teal
        [232, 67, 147],   # Pink
    ],
    dtype=np.uint8,
)
FULL_PALETTE = np.vstack([PALETTE, EXTRA_COLORS])

# Replace LANDMARK_PRESETS in src/app.py with these verified multi-class coordinates:
LANDMARK_PRESETS = {
    "Jal Mahal (Man Sagar Lake + Nahargarh Hills + City)": (1664, 2400),
    "Ramgarh Lakebed (2021 Water vs. 2026 Dry Soil)": (1600, 3680),
    "Jhalana Leopard Reserve & Jagatpura Urban Edge": (2400, 2650),
    "Sanganer Cropland & Southern Highway Corridor": (3200, 2100),
    "Dense Walled City & Central Jaipur": (1950, 2250),
    "Custom Coordinates (Use Sliders Below)": None,
}


# ==============================================================================
# CACHED DATA & MODEL LOADERS
# ==============================================================================
@st.cache_resource
def load_geospatial_data():
    with open("data/tiles/stats.json") as f:
        stats = json.load(f)

    with rasterio.open("data/processed/jaipur_s2_6band_10m.tif") as src:
        s2_raw = src.read().astype(np.float32)  # (6, H, W)

    with rasterio.open("data/processed/jaipur_worldcover_10m.tif") as wc_src:
        wc_raw = wc_src.read(1)

    # Remap WorldCover to 0..4
    wc_mapped = np.full(wc_raw.shape, 255, dtype=np.uint8)
    remap = {50: 0, 10: 1, 20: 1, 30: 1, 40: 2, 80: 3, 90: 3, 60: 4, 70: 4, 100: 4}
    for k, v in remap.items():
        wc_mapped[wc_raw == k] = v

    means = np.array(stats["band_means"], dtype=np.float32)[:, None, None]
    stds = np.array(stats["band_stds"], dtype=np.float32)[:, None, None]
    s2_norm = ((np.clip(s2_raw, 0, 10000) / 10000.0) - means) / (stds + 1e-6)

    # Build RGB visualization array (Bands B04, B03, B02 -> indices 2, 1, 0)
    rgb = s2_raw[[2, 1, 0]]
    p2, p98 = np.percentile(rgb[rgb > 0], (2, 98))
    rgb_vis = np.clip((rgb - p2) / (p98 - p2 + 1e-6) * 255.0, 0, 255).astype(np.uint8)
    rgb_vis = np.transpose(rgb_vis, (1, 2, 0))  # (H, W, 3)

    return stats, s2_norm, rgb_vis, wc_mapped


@st.cache_resource
def load_models():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    backbone = HybridGeoF2ParaNet(in_channels=6, num_classes=5).to(device)
    backbone.load_state_dict(
        torch.load("checkpoints/hybrid/hybrid_geof2paranet_best.pt", map_location=device)
    )
    backbone.eval()

    ov_model = None
    ov_ckpt = "checkpoints/openvocab/openvocab_adapter_best.pt"
    if os.path.exists(ov_ckpt):
        ov_model = OpenVocabGeoSegmenter(backbone).to(device)
        ov_model.pixel_projector.load_state_dict(torch.load(ov_ckpt, map_location=device))
        ov_model.eval()

    return device, backbone, ov_model


def colorize_mask(mask: np.ndarray) -> np.ndarray:
    h, w = mask.shape
    out = np.zeros((h, w, 3), dtype=np.uint8)
    for cid in range(len(FULL_PALETTE)):
        out[mask == cid] = FULL_PALETTE[cid]
    return out


# ==============================================================================
# MAIN UI
# ==============================================================================
def main():
    st.title("🛰️ Efficient Multi-Resolution & Open-Vocabulary LULC Segmentation")
    st.caption(
        "Region: Jaipur, Rajasthan (Sentinel-2 10m 6-Band) | "
        "Architecture: HybridGeoF2ParaNet (F2Net + Paraformer PLAT + GeoAgent Context Gate) + ReAttnCLIP Adapter"
    )

    stats, s2_norm, rgb_vis, wc_mapped = load_geospatial_data()
    device, backbone, ov_model = load_models()
    _, H, W = s2_norm.shape

    # Sidebar Controls
    with st.sidebar:
        st.header("⚙️ Demo Controls")
        st.success(f"Compute Device: **{torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'}**")

        model_choice = st.radio(
            "Segmentation Mode",
            ["Closed-Set Hybrid (5 Classes)", "Open-Vocabulary (Custom Text Prompts)"],
            index=1 if ov_model is not None else 0,
        )

        preset = st.selectbox("Jaipur Landmark Preset", list(LANDMARK_PRESETS.keys()))
        if LANDMARK_PRESETS[preset] is not None:
            default_y, default_x = LANDMARK_PRESETS[preset]
        else:
            default_y, default_x = 1950, 2250

        y_coord = st.slider("Top-Left Y (North -> South px)", 0, H - 256, default_y, step=32)
        x_coord = st.slider("Top-Left X (West -> East px)", 0, W - 256, default_x, step=32)
        overlay_alpha = st.slider("Prediction Overlay Opacity", 0.0, 1.0, 0.65, step=0.05)

    tab1, tab2, tab3 = st.tabs(
        ["🔍 Live Patch & Text-Prompt Demo", "🗺️ Full-City Jaipur Map (2,229 sq. km)", "📊 Benchmarks & Architecture"]
    )

    # --------------------------------------------------------------------------
    # TAB 1: LIVE INTERACTIVE PATCH & OPEN-VOCABULARY INFERENCE
    # --------------------------------------------------------------------------
    with tab1:
        custom_prompts = None
        if model_choice.startswith("Open-Vocabulary"):
            st.subheader("Open-Vocabulary Text Queries (Editable Live)")
            prompt_text = st.text_area(
                "Enter comma-separated land-cover descriptions (up to 9 classes):",
                value=(
                    "dense urban buildings and roads, "
                    "green forest trees and Aravalli vegetation, "
                    "agricultural cropland and farm fields, "
                    "open water lake and reservoir, "
                    "dry sandy riverbed and barren rocky hills"
                ),
                height=70,
            )
            custom_prompts = [p.strip() for p in prompt_text.split(",") if p.strip()][:9]

        # Extract 256x256 local patch & 768x768 -> 128x128 global context
        ps, cw, cs = 256, 768, 128
        pad = (cw - ps) // 2
        s2_padded = np.pad(s2_norm, ((0, 0), (pad, pad), (pad, pad)), mode="reflect")

        local_np = s2_norm[:, y_coord : y_coord + ps, x_coord : x_coord + ps]
        ctx_raw = s2_padded[:, y_coord : y_coord + cw, x_coord : x_coord + cw]
        ctx_np = zoom(ctx_raw, (1, cs / cw, cs / cw), order=1)

        local_t = torch.from_numpy(local_np[None]).float().to(device)
        ctx_t = torch.from_numpy(ctx_np[None]).float().to(device)

        with torch.no_grad(), torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            if model_choice.startswith("Open-Vocabulary") and ov_model is not None:
                text_embeds = ov_model.encode_text_queries(custom_prompts, device)
                logits = ov_model(local_t, ctx_t, text_embeds, refine=True)
                active_names = custom_prompts
            else:
                logits = backbone(local_t, ctx_t)["logits"]
                active_names = stats["class_names"]

            probs = torch.softmax(logits, dim=1)[0].cpu().numpy()
            pred_patch = probs.argmax(axis=0).astype(np.uint8)
            conf_patch = probs.max(axis=0)

        rgb_patch = rgb_vis[y_coord : y_coord + ps, x_coord : x_coord + ps]
        wc_patch = colorize_mask(wc_mapped[y_coord : y_coord + ps, x_coord : x_coord + ps])
        pred_color = colorize_mask(pred_patch)
        blended = ((1 - overlay_alpha) * rgb_patch + overlay_alpha * pred_color).astype(np.uint8)

        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.image(rgb_patch, caption="1. Sentinel-2 True Color (2.56 × 2.56 km)", use_container_width=True)
        with c2:
            st.image(wc_patch, caption="2. Historical 2021 WorldCover (Noisy GT)", use_container_width=True)
        with c3:
            st.image(pred_color, caption="3. Our 2026 Model Prediction (10m)", use_container_width=True)
        with c4:
            st.image(blended, caption="4. Satellite + Prediction Overlay", use_container_width=True)

        # Legend + Local Patch Area Breakdown
        st.markdown("#### Legend & Patch Area Breakdown (Total = 6.55 sq. km)")
        cols = st.columns(len(active_names))
        for idx, name in enumerate(active_names):
            hex_col = "#{:02x}{:02x}{:02x}".format(*FULL_PALETTE[idx])
            area_km2 = float((pred_patch == idx).sum()) * 0.0001
            pct = float((pred_patch == idx).mean()) * 100.0
            with cols[idx]:
                st.markdown(
                    f"<div style='border-left: 6px solid {hex_col}; padding-left: 8px;'>"
                    f"<b>{name}</b><br>{area_km2:.2f} km² ({pct:.1f}%)</div>",
                    unsafe_allow_html=True,
                )

        st.metric("Mean Pixel Confidence in Selected Region", f"{conf_patch.mean()*100:.1f}%")

    # --------------------------------------------------------------------------
    # TAB 2: FULL-CITY JAIPUR SEAMLESS MAP EXPLORER
    # --------------------------------------------------------------------------
    with tab2:
        st.subheader("Full-Scene Jaipur Land Cover Mapping (4,463 × 4,994 px @ 10m)")
        closed_map_path = "data/predictions/jaipur_hybrid_lulc_map.tif"
        ov_map_path = "data/predictions/jaipur_openvocab_map.tif"

        col_left, col_right = st.columns(2)
        with col_left:
            # Downsample 4x for fast browser rendering
            st.image(rgb_vis[::4, ::4], caption="Sentinel-2 L2A Mosaic (2025/2026)", use_container_width=True)

        with col_right:
            map_to_show = ov_map_path if os.path.exists(ov_map_path) else closed_map_path
            if os.path.exists(map_to_show):
                with rasterio.open(map_to_show) as msrc:
                    full_pred = msrc.read(1)
                full_rgb = colorize_mask(full_pred[::4, ::4])
                st.image(
                    full_rgb,
                    caption=f"Seamless Gaussian-Blended Prediction ({os.path.basename(map_to_show)})",
                    use_container_width=True,
                )
            else:
                st.warning("Run `python src/predict_full_map.py` to generate the full-city GeoTIFF.")

        if os.path.exists(map_to_show):
            st.markdown("#### Full-Region Land Cover Area Distribution (sq. km)")
            area_data = {
                stats["class_names"][c]: round(float((full_pred == c).sum()) * 0.0001, 2)
                for c in range(5)
            }
            st.bar_chart(area_data)

    # --------------------------------------------------------------------------
    # TAB 3: QUANTITATIVE BENCHMARKS & METHODOLOGY
    # --------------------------------------------------------------------------
    with tab3:
        st.subheader("Quantitative Ablation & Model Comparison (Jaipur Test Split)")
        st.table(
            [
                {
                    "Model": "U-Net (ResNet-34 Baseline)",
                    "Paradigm": "Closed-Set Supervised",
                    "Test mIoU": "0.3732",
                    "Boundary F1": "0.4934",
                    "Overall Acc": "77.75%",
                    "Water IoU": "0.1037",
                },
                {
                    "Model": "OpenVocabGeoSegmenter (Ours)",
                    "Paradigm": "Open-Vocabulary Text-Prompted",
                    "Test mIoU": "0.3871",
                    "Boundary F1": "0.4867",
                    "Overall Acc": "79.21%",
                    "Water IoU": "0.1122",
                },
                {
                    "Model": "HybridGeoF2ParaNet (Ours)",
                    "Paradigm": "Closed-Set Dual-Branch + PLAT",
                    "Test mIoU": "0.4342 (+6.1%)",
                    "Boundary F1": "0.5282 (+3.5%)",
                    "Overall Acc": "79.12%",
                    "Water IoU": "0.3602 (3.5x)",
                },
            ]
        )

        st.markdown(
            """
            ### Key Architectural Contributions
            1. **F2Net High-Frequency Detail Branch:** Extracts full-resolution $256 \\times 256$ high-pass spatial residuals ($X - \\text{Up}(\\text{Down}(X))$) supervised with Cross-Frequency Alignment ($\\mathcal{L}_{\\text{CFA}}$) and Balance ($\\mathcal{L}_{\\text{CFB}}$) losses—boosting Boundary F1 from **0.4934 $\\rightarrow$ 0.5282**.
            2. **GeoAgent Adaptive Scale Gate:** Fuses local $2.56\\text{ km}$ features with a $7.68\\text{ km}$ regional context thumbnail via a learned spatial gate $\\alpha(x,y)$, eliminating shadow/water confusion and boosting Water IoU **$3.5\\times$** (**0.1037 $\\rightarrow$ 0.3602**).
            3. **Paraformer Pseudo-Label-Assisted Training (PLAT):** Refines noisy/outdated 2021 ESA WorldCover labels (such as dried reservoirs and urban expansion) using high-confidence self-predictions ($p \\ge 0.90$) after warm-up.
            4. **ReAttnCLIP Open-Vocabulary Adapter:** Projects 10m multi-spectral features into frozen OpenCLIP `ViT-B/32` text space with training-free patch-to-patch affinity refinement, surpassing the supervised U-Net baseline (**0.3871 vs. 0.3732 mIoU**) while supporting arbitrary text queries at inference time.
            """
        )


if __name__ == "__main__":
    main()