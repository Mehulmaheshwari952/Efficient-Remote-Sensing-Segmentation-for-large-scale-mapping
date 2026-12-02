import torch
import torch.nn as nn
import torch.nn.functional as F
import open_clip


# Rich remote-sensing prompt templates (inspired by ReAttnCLIP & CAFe-DINO)
RS_PROMPT_TEMPLATES = [
    "a satellite image of {}",
    "an overhead aerial view of {}",
    "remote sensing imagery showing {}",
    "a top-down earth observation photo of {}",
]

BASE_CLASS_PROMPTS = {
    0: "dense urban buildings, concrete structures, and paved roads",
    1: "green forest canopy, trees, woodland, and dense shrubs",
    2: "agricultural cropland, irrigated farm fields, and plantations",
    3: "open water body, lake, reservoir, or flowing river",
    4: "barren rocky hills, exposed soil, sand, and dry land",
}


class ReAttnRefiner(nn.Module):
    """
    Training-free patch-to-patch spatial affinity refinement inspired by ReAttnCLIP (CVPR 2025).
    Sharpens coarse vision-language similarity maps using high-resolution spatial features.
    """

    def __init__(self, temperature: float = 0.07):
        super().__init__()
        self.temperature = temperature

    def forward(self, sim_logits: torch.Tensor, spatial_feat: torch.Tensor) -> torch.Tensor:
        """
        sim_logits: (B, K_prompts, H, W)
        spatial_feat: (B, C, H, W) high-res features from HybridGeoF2ParaNet
        """
        B, K, H, W = sim_logits.shape
        # Downsample to 64x64 for O(N^2) affinity matrix that fits easily in 6GB VRAM (~64 MB)
        feat_64 = F.interpolate(spatial_feat, size=(64, 64), mode="bilinear", align_corners=False)
        feat_norm = F.normalize(feat_64.flatten(2), dim=1)  # (B, C, 4096)

        # Pairwise cosine affinity across spatial locations
        attn = torch.bmm(feat_norm.transpose(1, 2), feat_norm) / self.temperature  # (B, 4096, 4096)
        attn = torch.softmax(attn, dim=-1)

        logits_64 = F.interpolate(sim_logits, size=(64, 64), mode="bilinear", align_corners=False)
        refined_64 = torch.bmm(logits_64.flatten(2), attn.transpose(1, 2)).view(B, K, 64, 64)
        return F.interpolate(refined_64, size=(H, W), mode="bilinear", align_corners=False)


class OpenVocabGeoSegmenter(nn.Module):
    """
    Wraps the trained HybridGeoF2ParaNet backbone with an OpenCLIP Text Encoder
    and a lightweight 112 -> 512 Pixel-Text Projection Head for Open-Vocabulary RS Segmentation.
    """

    def __init__(self, hybrid_backbone: nn.Module, clip_model_name: str = "ViT-B-32", pretrained: str = "laion2b_s34b_b79k"):
        super().__init__()
        self.backbone = hybrid_backbone
        # Freeze closed-set backbone to preserve 10m spectral & boundary representations
        for p in self.backbone.parameters():
            p.requires_grad = False

        self.clip_model, _, _ = open_clip.create_model_and_transforms(clip_model_name, pretrained=pretrained)
        self.tokenizer = open_clip.get_tokenizer(clip_model_name)
        for p in self.clip_model.parameters():
            p.requires_grad = False

        embed_dim = self.clip_model.text_projection.shape[1]  # 512 for ViT-B-32

        # Lightweight Pixel-to-Language Projection Adapter (trained on base classes + RGB CLIP distillation)
        self.pixel_projector = nn.Sequential(
            nn.Conv2d(112, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.GELU(),
            nn.Conv2d(256, embed_dim, kernel_size=1),
        )
        self.logit_scale = nn.Parameter(torch.ones([]) * 2.6592)  # ln(1/0.07)
        self.reattn_refiner = ReAttnRefiner(temperature=0.1)

    @torch.no_grad()
    def encode_text_queries(self, queries: list[str], device: torch.device) -> torch.Tensor:
        """Encodes arbitrary text descriptions using ensemble RS prompt templates."""
        self.clip_model.eval()
        all_embeds = []
        for q in queries:
            prompts = [tmpl.format(q) for tmpl in RS_PROMPT_TEMPLATES]
            tokens = self.tokenizer(prompts).to(device)
            text_feats = self.clip_model.encode_text(tokens)
            text_feats = F.normalize(text_feats, dim=-1).mean(dim=0)
            text_feats = F.normalize(text_feats, dim=-1)
            all_embeds.append(text_feats)
        return torch.stack(all_embeds, dim=0)  # (K, 512)

    def forward(
        self,
        local_img: torch.Tensor,
        global_ctx: torch.Tensor,
        text_embeds: torch.Tensor,
        refine: bool = True,
        return_features: bool = False,
    ):
        with torch.no_grad():
            backbone_out = self.backbone(local_img, global_ctx)
            spatial_feat = backbone_out["features"]  # (B, 112, 256, 256)

        # Project at 128x128 to reduce 512-channel VRAM footprint by 4x
        feat_128 = F.interpolate(spatial_feat, size=(128, 128), mode="bilinear", align_corners=False)
        pix_embed = F.normalize(self.pixel_projector(feat_128), dim=1)  # (B, 512, 128, 128)

        scale = self.logit_scale.exp().clamp(max=100.0)
        logits_128 = scale * torch.einsum("bchw,kc->bkhw", pix_embed, text_embeds)
        logits = F.interpolate(logits_128, size=local_img.shape[-2:], mode="bilinear", align_corners=False)

        if refine:
            logits = 0.7 * logits + 0.3 * self.reattn_refiner(logits, spatial_feat)

        if return_features:
            return logits, pix_embed
        return logits