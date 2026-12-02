import numpy as np
import torch
from scipy.ndimage import binary_dilation


class SegmentationEvaluator:
    """Computes Per-Class IoU, mIoU, Overall Accuracy, and Boundary F1-Score."""

    def __init__(self, num_classes: int = 5, ignore_index: int = 255, boundary_tol: int = 2):
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.boundary_tol = boundary_tol
        self.reset()

    def reset(self):
        self.conf_matrix = np.zeros((self.num_classes, self.num_classes), dtype=np.int64)
        self.bf1_scores = []

    @staticmethod
    def _extract_boundary(mask: np.ndarray, num_classes: int) -> np.ndarray:
        boundary = np.zeros_like(mask, dtype=bool)
        for c in range(num_classes):
            cls_mask = (mask == c)
            if cls_mask.any():
                dil = binary_dilation(cls_mask, iterations=1)
                boundary |= (dil ^ cls_mask)
        return boundary

    def update(self, preds: torch.Tensor, targets: torch.Tensor):
        preds_np = preds.detach().cpu().numpy()
        targets_np = targets.detach().cpu().numpy()

        for p, t in zip(preds_np, targets_np):
            valid = (t != self.ignore_index)
            p_v, t_v = p[valid], t[valid]
            hist = np.bincount(
                self.num_classes * t_v + p_v, minlength=self.num_classes ** 2
            ).reshape(self.num_classes, self.num_classes)
            self.conf_matrix += hist

            # Boundary F1 within tolerance band (2 pixels = 20m)
            p_clean = np.where(valid, p, t)
            gt_b = self._extract_boundary(t, self.num_classes) & valid
            pr_b = self._extract_boundary(p_clean, self.num_classes) & valid
            if gt_b.any() and pr_b.any():
                gt_dil = binary_dilation(gt_b, iterations=self.boundary_tol)
                pr_dil = binary_dilation(pr_b, iterations=self.boundary_tol)
                precision = (pr_b & gt_dil).sum() / (pr_b.sum() + 1e-6)
                recall = (gt_b & pr_dil).sum() / (gt_b.sum() + 1e-6)
                bf1 = 2 * precision * recall / (precision + recall + 1e-6)
                self.bf1_scores.append(bf1)

    def compute(self) -> dict:
        tp = np.diag(self.conf_matrix)
        fp = self.conf_matrix.sum(axis=0) - tp
        fn = self.conf_matrix.sum(axis=1) - tp
        iou = tp / (tp + fp + fn + 1e-6)
        oa = tp.sum() / (self.conf_matrix.sum() + 1e-6)
        return {
            "mIoU": float(np.nanmean(iou)),
            "per_class_iou": [round(float(x), 4) for x in iou],
            "OA": float(oa),
            "Boundary_F1": float(np.mean(self.bf1_scores)) if self.bf1_scores else 0.0,
        }