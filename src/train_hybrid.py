import os
import json
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import JaipurLULCDataset
from metrics import SegmentationEvaluator
from model_hybrid import HybridGeoF2ParaNet, CrossFrequencyPLATLoss
from train_baseline import compute_class_weights

CFG = {
    "in_channels": 6,
    "num_classes": 5,
    "batch_size": 6,
    "grad_accum": 3,           # Effective batch size = 18
    "epochs": 25,
    "plat_start_epoch": 15,     # Activate Paraformer PLAT label refinement after warmup
    "plat_thresh": 0.90,
    "lr": 3e-4,
    "weight_decay": 1e-4,
    "save_dir": "checkpoints/hybrid",
}


def main():
    os.makedirs(CFG["save_dir"], exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training HybridGeoF2ParaNet on {device} ({torch.cuda.get_device_name(0) if device.type=='cuda' else 'CPU'})")

    train_ds = JaipurLULCDataset("data/tiles/train", augment=True)
    val_ds = JaipurLULCDataset("data/tiles/val", augment=False)
    test_ds = JaipurLULCDataset("data/tiles/test", augment=False)

    train_loader = DataLoader(train_ds, batch_size=CFG["batch_size"], shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=CFG["batch_size"], shuffle=False, num_workers=4, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=CFG["batch_size"], shuffle=False, num_workers=4, pin_memory=True)

    model = HybridGeoF2ParaNet(in_channels=CFG["in_channels"], num_classes=CFG["num_classes"]).to(device)
    weights = compute_class_weights("data/tiles/stats.json", device)
    criterion = CrossFrequencyPLATLoss(weights, cfa_weight=0.2, cfb_weight=0.3)

    optimizer = torch.optim.AdamW(model.parameters(), lr=CFG["lr"], weight_decay=CFG["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=CFG["epochs"])
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    best_miou = 0.0
    best_ckpt = os.path.join(CFG["save_dir"], "hybrid_geof2paranet_best.pt")

    for epoch in range(1, CFG["epochs"] + 1):
        model.train()
        use_plat = epoch >= CFG["plat_start_epoch"]
        running_loss = 0.0
        optimizer.zero_grad()

        for step, batch in enumerate(tqdm(train_loader, desc=f"Epoch {epoch:02d}/{CFG['epochs']} (PLAT={use_plat})", leave=False)):
            local_img = batch["local_img"].to(device, non_blocking=True)
            global_ctx = batch["global_ctx"].to(device, non_blocking=True)
            masks = batch["mask"].to(device, non_blocking=True)

            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                outputs = model(local_img, global_ctx)
                loss, _ = criterion(outputs, masks, use_plat=use_plat, plat_thresh=CFG["plat_thresh"])
                loss = loss / CFG["grad_accum"]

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
                local_img = batch["local_img"].to(device, non_blocking=True)
                global_ctx = batch["global_ctx"].to(device, non_blocking=True)
                masks = batch["mask"].to(device, non_blocking=True)
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                    preds = model(local_img, global_ctx)["logits"].argmax(dim=1)
                evaluator.update(preds, masks)

        res = evaluator.compute()
        print(
            f"Epoch {epoch:02d} [PLAT={'ON ' if use_plat else 'OFF'}] | Loss: {running_loss/len(train_loader):.4f} | "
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
            local_img = batch["local_img"].to(device)
            global_ctx = batch["global_ctx"].to(device)
            masks = batch["mask"].to(device)
            preds = model(local_img, global_ctx)["logits"].argmax(dim=1)
            test_eval.update(preds, masks)

    final_res = test_eval.compute()
    print("\n=== FINAL HYBRID MODEL TEST RESULTS ===")
    print(json.dumps(final_res, indent=2))


if __name__ == "__main__":
    main()