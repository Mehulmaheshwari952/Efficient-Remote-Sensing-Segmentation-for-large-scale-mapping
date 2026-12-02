import os
import json
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import segmentation_models_pytorch as smp
from tqdm import tqdm

from dataset import JaipurLULCDataset
from metrics import SegmentationEvaluator

CFG = {
    "arch": "unet_resnet34",   # Change to "segformer_b1" for second baseline
    "in_channels": 6,
    "num_classes": 5,
    "batch_size": 8,
    "grad_accum": 2,           # Effective batch size = 16
    "epochs": 25,
    "lr": 3e-4,
    "weight_decay": 1e-4,
    "save_dir": "checkpoints/baselines",
}


def compute_class_weights(stats_path: str, device: torch.device) -> torch.Tensor:
    """Inverse square-root frequency weighting so Water (0.36%) isn't drowned out by Cropland (46%)."""
    with open(stats_path, "r") as f:
        stats = json.load(f)
    counts = torch.tensor(list(stats["class_pixel_counts"].values()), dtype=torch.float32)
    weights = 1.0 / torch.sqrt(counts)
    weights = weights / weights.mean()
    return weights.to(device)


class WeightedCEDiceLoss(nn.Module):
    def __init__(self, class_weights: torch.Tensor, ignore_index: int = 255):
        super().__init__()
        self.ce = nn.CrossEntropyLoss(weight=class_weights, ignore_index=ignore_index)
        self.dice = smp.losses.DiceLoss(mode="multiclass", ignore_index=ignore_index, from_logits=True)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return 0.5 * self.ce(logits, targets) + 0.5 * self.dice(logits, targets)


def build_model(arch: str, in_channels: int, num_classes: int) -> nn.Module:
    if arch == "unet_resnet34":
        return smp.Unet(
            encoder_name="resnet34",
            encoder_weights="imagenet",
            in_channels=in_channels,
            classes=num_classes,
        )
    elif arch == "segformer_b1":
        return smp.Segformer(
            encoder_name="mit_b1",
            encoder_weights="imagenet",
            in_channels=in_channels,
            classes=num_classes,
        )
    raise ValueError(f"Unknown architecture: {arch}")


def main():
    os.makedirs(CFG["save_dir"], exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training {CFG['arch']} on {device} ({torch.cuda.get_device_name(0) if device.type=='cuda' else 'CPU'})")

    train_ds = JaipurLULCDataset("data/tiles/train", augment=True)
    val_ds = JaipurLULCDataset("data/tiles/val", augment=False)
    test_ds = JaipurLULCDataset("data/tiles/test", augment=False)

    train_loader = DataLoader(train_ds, batch_size=CFG["batch_size"], shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=CFG["batch_size"], shuffle=False, num_workers=4, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=CFG["batch_size"], shuffle=False, num_workers=4, pin_memory=True)

    model = build_model(CFG["arch"], CFG["in_channels"], CFG["num_classes"]).to(device)
    weights = compute_class_weights("data/tiles/stats.json", device)
    criterion = WeightedCEDiceLoss(weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=CFG["lr"], weight_decay=CFG["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=CFG["epochs"])
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    best_miou = 0.0
    best_ckpt = os.path.join(CFG["save_dir"], f"{CFG['arch']}_best.pt")

    for epoch in range(1, CFG["epochs"] + 1):
        model.train()
        running_loss = 0.0
        optimizer.zero_grad()

        for step, batch in enumerate(tqdm(train_loader, desc=f"Epoch {epoch:02d}/{CFG['epochs']}", leave=False)):
            imgs = batch["local_img"].to(device, non_blocking=True)
            masks = batch["mask"].to(device, non_blocking=True)

            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                logits = model(imgs)
                loss = criterion(logits, masks) / CFG["grad_accum"]

            scaler.scale(loss).backward()
            if (step + 1) % CFG["grad_accum"] == 0 or (step + 1) == len(train_loader):
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()

            running_loss += loss.item() * CFG["grad_accum"]

        scheduler.step()

        # Validation
        model.eval()
        evaluator = SegmentationEvaluator(num_classes=CFG["num_classes"])
        with torch.no_grad():
            for batch in val_loader:
                imgs = batch["local_img"].to(device, non_blocking=True)
                masks = batch["mask"].to(device, non_blocking=True)
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                    preds = model(imgs).argmax(dim=1)
                evaluator.update(preds, masks)

        res = evaluator.compute()
        print(
            f"Epoch {epoch:02d} | Loss: {running_loss/len(train_loader):.4f} | "
            f"Val mIoU: {res['mIoU']:.4f} | Val BF1: {res['Boundary_F1']:.4f} | "
            f"Class IoUs: {res['per_class_iou']}"
        )

        if res["mIoU"] > best_miou:
            best_miou = res["mIoU"]
            torch.save(model.state_dict(), best_ckpt)

    # Final Test Evaluation
    model.load_state_dict(torch.load(best_ckpt))
    model.eval()
    test_eval = SegmentationEvaluator(num_classes=CFG["num_classes"])
    with torch.no_grad():
        for batch in test_loader:
            imgs = batch["local_img"].to(device)
            masks = batch["mask"].to(device)
            preds = model(imgs).argmax(dim=1)
            test_eval.update(preds, masks)

    final_res = test_eval.compute()
    print("\n=== FINAL BASELINE TEST RESULTS ===")
    print(json.dumps(final_res, indent=2))


if __name__ == "__main__":
    main()