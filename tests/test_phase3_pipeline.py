import sys
import os
import torch

sys.path.insert(0, os.path.abspath("src"))

from dataset import JaipurLULCDataset
from metrics import SegmentationEvaluator
from train_baseline import build_model, WeightedCEDiceLoss, compute_class_weights


def test_dataset_and_augmentations():
    ds = JaipurLULCDataset("data/tiles/train", augment=True)
    sample = ds[0]
    assert sample["local_img"].shape == (6, 256, 256)
    assert sample["global_ctx"].shape == (6, 128, 128)
    assert sample["mask"].shape == (256, 256)
    assert sample["local_img"].dtype == torch.float32
    assert sample["mask"].dtype == torch.int64


def test_evaluator_perfect_and_ignore():
    ev = SegmentationEvaluator(num_classes=5, ignore_index=255)
    target = torch.zeros((2, 64, 64), dtype=torch.long)
    target[:, :20, :20] = 1
    target[:, 20:40, 20:40] = 2
    target[:, 40:50, 40:50] = 3
    target[:, 50:60, 50:60] = 4
    target[:, 60:, :] = 255  # Ignored region

    # Model predicts exact ground truth (even wrong inside ignored pixels)
    pred = target.clone()
    pred[:, 60:, :] = 0

    ev.update(pred, target)
    res = ev.compute()
    assert res["mIoU"] > 0.999, f"Expected ~1.0 mIoU on perfect match, got {res['mIoU']}"
    assert res["Boundary_F1"] > 0.999, f"Expected ~1.0 BF1 on perfect match, got {res['Boundary_F1']}"


def test_baseline_forward_backward_vram():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model("unet_resnet34", in_channels=6, num_classes=5).to(device)
    weights = compute_class_weights("data/tiles/stats.json", device)
    criterion = WeightedCEDiceLoss(weights)

    x = torch.randn(8, 6, 256, 256, device=device)
    y = torch.randint(0, 5, (8, 256, 256), device=device)
    y[0, :10, :10] = 255

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
        out = model(x)
        loss = criterion(out, y)

    assert out.shape == (8, 5, 256, 256)
    assert torch.isfinite(loss), f"Non-finite loss: {loss.item()}"
    loss.backward()

    if device.type == "cuda":
        peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
        print(f"\n[VRAM Check] Baseline U-Net (batch=8, FP16) peak VRAM: {peak_mb:.1f} MB")
        assert peak_mb < 5200, f"Peak VRAM {peak_mb:.1f} MB too close to 6GB RTX 3060 limit!"