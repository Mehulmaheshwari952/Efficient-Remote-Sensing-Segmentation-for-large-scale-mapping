import torch
import torch.nn as nn
import torch.nn.functional as F
import segmentation_models_pytorch as smp


class HighFrequencyExtractor(nn.Module):
    """F2Net-inspired full-resolution high-frequency residual & edge branch."""

    def __init__(self, in_channels: int = 6, base_dim: int = 48):
        super().__init__()
        # Combines raw spectral channels (6) + high-pass residual (6) = 12 channels
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels * 2, base_dim, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(base_dim),
            nn.GELU(),
        )
        # Depthwise-separable multi-scale edge blocks at full 256x256 resolution
        self.block1 = nn.Sequential(
            nn.Conv2d(base_dim, base_dim, kernel_size=3, padding=1, groups=base_dim, bias=False),
            nn.Conv2d(base_dim, base_dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(base_dim),
            nn.GELU(),
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(base_dim, base_dim, kernel_size=5, padding=2, groups=base_dim, bias=False),
            nn.Conv2d(base_dim, base_dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(base_dim),
            nn.GELU(),
        )
        self.aux_head = nn.Conv2d(base_dim, 5, kernel_size=1)

    def forward(self, x: torch.Tensor):
        # Extract high-frequency spatial residual: X - Up(Down(X, 4x))
        low_freq = F.avg_pool2d(x, kernel_size=4, stride=4)
        low_freq_up = F.interpolate(low_freq, size=x.shape[-2:], mode="bilinear", align_corners=False)
        high_freq = x - low_freq_up

        feat = self.stem(torch.cat([x, high_freq], dim=1))
        feat = feat + self.block1(feat)
        feat = feat + self.block2(feat)
        hf_logits = self.aux_head(feat)
        return feat, hf_logits


class GeoAgentScaleGate(nn.Module):
    """Adaptive Scale Control module fusing local transformer features with 7.68km global context."""

    def __init__(self, feat_dim: int = 64):
        super().__init__()
        self.ctx_encoder = nn.Sequential(
            nn.Conv2d(6, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.GELU(),
            nn.Conv2d(32, feat_dim, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(feat_dim),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((16, 16)),
        )
        # Learns per-pixel scale weight alpha in [0, 1] balancing local vs wide-area context
        self.scale_controller = nn.Sequential(
            nn.Conv2d(feat_dim * 2, feat_dim // 2, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(feat_dim // 2),
            nn.GELU(),
            nn.Conv2d(feat_dim // 2, 1, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, local_feat: torch.Tensor, global_ctx: torch.Tensor) -> torch.Tensor:
        # local_feat: (B, C, H, W), global_ctx: (B, 6, 128, 128)
        ctx_encoded = self.ctx_encoder(global_ctx)  # (B, C, 16, 16)
        ctx_aligned = F.interpolate(ctx_encoded, size=local_feat.shape[-2:], mode="bilinear", align_corners=False)
        alpha = self.scale_controller(torch.cat([local_feat, ctx_aligned], dim=1))
        return local_feat * (1.0 - alpha) + ctx_aligned * alpha


class HybridGeoF2ParaNet(nn.Module):
    """
    Unified Dual-Branch Architecture combining:
      1. F2Net High-Frequency Full-Res Branch (sharp boundaries)
      2. Paraformer SegFormer-MiT Transformer Branch (semantic low-freq context)
      3. GeoAgent Adaptive Global Context Gate (7.68km regional awareness)
    """

    def __init__(self, in_channels: int = 6, num_classes: int = 5):
        super().__init__()
        self.num_classes = num_classes

        # Branch 1: Full-Resolution High-Frequency Detail Stream
        self.hf_branch = HighFrequencyExtractor(in_channels=in_channels, base_dim=48)
        self.hf_branch.aux_head = nn.Conv2d(48, num_classes, kernel_size=1)

        # Branch 2: Low-Frequency Transformer Stream (MiT-B1 backbone)
        self.lf_backbone = smp.Segformer(
            encoder_name="mit_b1",
            encoder_weights="imagenet",
            in_channels=in_channels,
            classes=64,  # Output 64-dim dense semantic features before final head
        )
        self.lf_aux_head = nn.Conv2d(64, num_classes, kernel_size=1)

        # GeoAgent Global Context Fusion on LF features
        self.geo_gate = GeoAgentScaleGate(feat_dim=64)

        # Hybrid-Frequency Fusion (HFF) Decoder
        fused_dim = 48 + 64
        self.hff_attention = nn.Sequential(
            nn.Conv2d(fused_dim, fused_dim // 2, kernel_size=1, bias=False),
            nn.BatchNorm2d(fused_dim // 2),
            nn.GELU(),
            nn.Conv2d(fused_dim // 2, fused_dim, kernel_size=1),
            nn.Sigmoid(),
        )
        self.classifier = nn.Sequential(
            nn.Conv2d(fused_dim, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.Conv2d(64, num_classes, kernel_size=1),
        )

    def forward(self, local_img: torch.Tensor, global_ctx: torch.Tensor):
        # 1. High-Frequency Detail Features (B, 48, 256, 256)
        hf_feat, hf_logits = self.hf_branch(local_img)

        # 2. Low-Frequency Semantic Features (B, 64, 256, 256) + Global Context Gating
        lf_feat = self.lf_backbone(local_img)
        lf_feat = self.geo_gate(lf_feat, global_ctx)
        lf_logits = self.lf_aux_head(lf_feat)

        # 3. Hybrid-Frequency Feature Fusion
        concat_feat = torch.cat([hf_feat, lf_feat], dim=1)
        gated_feat = concat_feat * self.hff_attention(concat_feat)
        main_logits = self.classifier(gated_feat)

        return {
            "logits": main_logits,
            "hf_logits": hf_logits,
            "lf_logits": lf_logits,
            "features": gated_feat,  # Exposed for Phase 5 Open-Vocabulary CLIP/DINO adapter!
        }


class CrossFrequencyPLATLoss(nn.Module):
    """
    Combines:
      - Class-weighted CE + Dice on primary fused logits (with PLAT pseudo-label refinement)
      - F2Net Cross-Frequency Alignment Loss (KL divergence between HF and LF distributions)
      - F2Net Cross-Frequency Balance Loss (supervises both HF and LF auxiliary heads equally)
    """

    def __init__(self, class_weights: torch.Tensor, ignore_index: int = 255, cfa_weight: float = 0.2, cfb_weight: float = 0.3):
        super().__init__()
        self.ignore_index = ignore_index
        self.cfa_weight = cfa_weight
        self.cfb_weight = cfb_weight
        self.ce = nn.CrossEntropyLoss(weight=class_weights, ignore_index=ignore_index)
        self.dice = smp.losses.DiceLoss(mode="multiclass", ignore_index=ignore_index, from_logits=True)

    def _seg_loss(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return 0.5 * self.ce(logits, targets) + 0.5 * self.dice(logits, targets)

    def forward(self, outputs: dict, targets: torch.Tensor, use_plat: bool = False, plat_thresh: float = 0.85):
        logits = outputs["logits"]
        hf_logits = outputs["hf_logits"]
        lf_logits = outputs["lf_logits"]

        # Paraformer PLAT: Refine noisy historical WorldCover labels with high-confidence predictions
        effective_targets = targets
        if use_plat:
            with torch.no_grad():
                probs = torch.softmax(logits.detach(), dim=1)
                max_probs, pseudo_labels = probs.max(dim=1)
                valid_mask = (targets != self.ignore_index)
                confident = (max_probs >= plat_thresh) & valid_mask
                effective_targets = targets.clone()
                effective_targets[confident] = pseudo_labels[confident]

        # 1. Primary Segmentation Loss
        loss_main = self._seg_loss(logits, effective_targets)

        # 2. Cross-Frequency Balance Loss (supervises HF & LF branches so neither collapses)
        loss_cfb = 0.5 * (self._seg_loss(hf_logits, effective_targets) + self._seg_loss(lf_logits, effective_targets))

        # 3. Cross-Frequency Alignment Loss (symmetric KL between HF & LF probability maps)
        valid_mask = (targets != self.ignore_index)
        p_hf = torch.softmax(hf_logits, dim=1).clamp(min=1e-6)
        p_lf = torch.softmax(lf_logits, dim=1).clamp(min=1e-6)
        kl_hf_lf = F.kl_div(p_hf.log(), p_lf.detach(), reduction="none").sum(dim=1)[valid_mask].mean()
        kl_lf_hf = F.kl_div(p_lf.log(), p_hf.detach(), reduction="none").sum(dim=1)[valid_mask].mean()
        loss_cfa = 0.5 * (kl_hf_lf + kl_lf_hf)

        total_loss = loss_main + self.cfb_weight * loss_cfb + self.cfa_weight * loss_cfa
        return total_loss, {
            "main": loss_main.item(),
            "cfb": loss_cfb.item(),
            "cfa": loss_cfa.item(),
        }