import os
import json
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import JaipurLULCDataset
from metrics import SegmentationEvaluator
from model_hybrid import HybridGeoF2ParaNet
from open_vocab import OpenVocabGeoSegmenter, BASE_CLASS_PROMPTS
from train_baseline import compute_class_weights

CFG = {
    "backbone_ckpt": "checkpoints/hybrid/hybrid_geof2paranet_best.pt",
    "save_dir": "checkpoints/openvocab",
    "batch_size": 4,
    "grad_accum": 2,
    "epochs": 15,
    "lr": 1e-3,
    "weight_decay": 1e-4,
    "distill_weight": 0.25,
}


def main():
    os.makedirs(CFG["save_dir"], exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Load trained closed-set Hybrid backbone
    backbone = HybridGeoF2ParaNet(in_channels=6, num_classes=5).to(device)
    backbone.load_state_dict(torch.load(CFG["backbone_ckpt"], map_location=device))
    backbone.eval()

    # 2. Wrap with OpenCLIP ViT-B/32 adapter
    ov_model = OpenVocabGeoSegmenter(backbone).to(device)
    base_queries = [BASE_CLASS_PROMPTS[i] for i in range(5)]
    base_text_embeds = ov_model.encode_text_queries(base_queries, device)  # (5, 512)

    train_ds = JaipurLULCDataset("data/tiles/train", augment=True)
    val_ds = JaipurLULCDataset("data/tiles/val", augment=False)
    test_ds = JaipurLULCDataset("data/tiles/test", augment=False)

    train_loader = DataLoader(train_ds, batch_size=CFG["batch_size"], shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=CFG["batch_size"], shuffle=False, num_workers=4, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=CFG["batch_size"], shuffle=False, num_workers=4, pin_memory=True)

    weights = compute_class_weights("data/tiles/stats.json", device)
    ce_loss = nn.CrossEntropyLoss(weight=weights, ignore_index=255)

    trainable_params = [p for p in ov_model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=CFG["lr"], weight_decay=CFG["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=CFG["epochs"])
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    best_miou = 0.0
    best_ckpt = os.path.join(CFG["save_dir"], "openvocab_adapter_best.pt")

    for epoch in range(1, CFG["epochs"] + 1):
        ov_model.train()
        ov_model.backbone.eval()
        ov_model.clip_model.eval()
        running_loss = 0.0
        optimizer.zero_grad()

        for step, batch in enumerate(tqdm(train_loader, desc=f"OV Epoch {epoch:02d}/{CFG['epochs']}", leave=False)):
            local_img = batch["local_img"].to(device, non_blocking=True)
            global_ctx = batch["global_ctx"].to(device, non_blocking=True)
            masks = batch["mask"].to(device, non_blocking=True)

            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                logits, pix_embed = ov_model(
                    local_img, global_ctx, base_text_embeds, refine=False, return_features=True
                )
                loss_seg = ce_loss(logits, masks)

                rgb_224 = F.interpolate(local_img[:, [2, 1, 0]], size=(224, 224), mode="bilinear", align_corners=False)
                rgb_224 = torch.clamp((rgb_224 * 0.25) + 0.45, 0.0, 1.0)
                if device.type == "cuda":
                    rgb_224 = rgb_224.half()
                with torch.no_grad():
                    clip_img_emb = F.normalize(ov_model.clip_model.encode_image(rgb_224).float(), dim=-1)

                pix_pool = F.normalize(pix_embed.float().mean(dim=(2, 3)), dim=-1)
                loss_distill = 1.0 - F.cosine_similarity(pix_pool, clip_img_emb, dim=-1).mean()

                loss = (loss_seg + CFG["distill_weight"] * loss_distill) / CFG["grad_accum"]

            scaler.scale(loss).backward()
            if (step + 1) % CFG["grad_accum"] == 0 or (step + 1) == len(train_loader):
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()

            running_loss += loss.item() * CFG["grad_accum"]

        scheduler.step()

        # Validation with ReAttnRefiner enabled
        ov_model.eval()
        evaluator = SegmentationEvaluator(num_classes=5)
        with torch.no_grad():
            for batch in val_loader:
                local_img = batch["local_img"].to(device)
                global_ctx = batch["global_ctx"].to(device)
                masks = batch["mask"].to(device)
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                    preds = ov_model(local_img, global_ctx, base_text_embeds, refine=True).argmax(dim=1)
                evaluator.update(preds, masks)

        res = evaluator.compute()
        print(
            f"OV Epoch {epoch:02d} | Loss: {running_loss/len(train_loader):.4f} | "
            f"Val mIoU: {res['mIoU']:.4f} | Val BF1: {res['Boundary_F1']:.4f}"
        )

        if res["mIoU"] > best_miou:
            best_miou = res["mIoU"]
            torch.save(ov_model.pixel_projector.state_dict(), best_ckpt)

    # Final Test Evaluation (Text-Prompted Zero-Classifier Segmentation)
    ov_model.pixel_projector.load_state_dict(torch.load(best_ckpt))
    ov_model.eval()
    test_eval = SegmentationEvaluator(num_classes=5)
    with torch.no_grad():
        for batch in test_loader:
            local_img = batch["local_img"].to(device)
            global_ctx = batch["global_ctx"].to(device)
            masks = batch["mask"].to(device)
            preds = ov_model(local_img, global_ctx, base_text_embeds, refine=True).argmax(dim=1)
            test_eval.update(preds, masks)

    final_res = test_eval.compute()
    print("\n=== FINAL OPEN-VOCABULARY (TEXT-PROMPTED) TEST RESULTS ===")
    print(json.dumps(final_res, indent=2))


if __name__ == "__main__":
    main()