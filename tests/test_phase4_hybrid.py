import sys
import os
import torch

sys.path.insert(0, os.path.abspath("src"))

from model_hybrid import HybridGeoF2ParaNet, CrossFrequencyPLATLoss
from train_baseline import compute_class_weights


def test_hybrid_architecture_and_gradients():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = HybridGeoF2ParaNet(in_channels=6, num_classes=5).to(device)
    weights = compute_class_weights("data/tiles/stats.json", device)
    criterion = CrossFrequencyPLATLoss(weights)

    local_img = torch.randn(6, 6, 256, 256, device=device)
    global_ctx = torch.randn(6, 6, 128, 128, device=device)
    targets = torch.randint(0, 5, (6, 256, 256), device=device)
    targets[0, :16, :16] = 255

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
        outputs = model(local_img, global_ctx)
        loss, loss_parts = criterion(outputs, targets, use_plat=True, plat_thresh=0.80)

    assert outputs["logits"].shape == (6, 5, 256, 256)
    assert outputs["hf_logits"].shape == (6, 5, 256, 256)
    assert outputs["lf_logits"].shape == (6, 5, 256, 256)
    assert outputs["features"].shape == (6, 112, 256, 256)
    assert torch.isfinite(loss), f"Non-finite loss: {loss.item()}"

    loss.backward()

    # Verify gradients reach every sub-architecture (F2Net HF, SegFormer LF, GeoAgent Gate)
    assert model.hf_branch.stem[0].weight.grad is not None, "No gradient in F2Net HF branch"
    assert model.geo_gate.scale_controller[0].weight.grad is not None, "No gradient in GeoAgent Scale Gate"
    assert model.lf_aux_head.weight.grad is not None, "No gradient in LF Transformer branch"

    if device.type == "cuda":
        peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
        print(f"\n[VRAM Check] HybridGeoF2ParaNet (batch=6, FP16) peak VRAM: {peak_mb:.1f} MB")
        assert peak_mb < 5200, f"Peak VRAM {peak_mb:.1f} MB exceeds safe 6GB RTX 3060 budget!"