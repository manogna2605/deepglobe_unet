"""
metrics.py
----------
Proper segmentation evaluation. Overall pixel accuracy is misleading on
DeepGlobe (predicting "agriculture" everywhere already scores ~40-50%
pixel accuracy) so the metrics that actually matter are:

    - Mean IoU (mIoU)          -> the standard segmentation benchmark number
    - Per-class IoU            -> tells you WHICH classes are weak
                                   (usually 'unknown' and 'rangeland')
    - Dice / F1 per class      -> more forgiving of boundary pixels than IoU
    - Confusion matrix         -> shows what's being confused with what
                                   (e.g. rangeland vs barren land, a classic
                                   DeepGlobe failure mode)

All of these are computed from one running confusion matrix so it's
O(1) memory regardless of dataset size.
"""

import numpy as np
import torch


class SegmentationMetrics:
    def __init__(self, num_classes: int, class_names=None):
        self.num_classes = num_classes
        self.class_names = class_names or [str(i) for i in range(num_classes)]
        self.confusion = np.zeros((num_classes, num_classes), dtype=np.int64)

    def reset(self):
        self.confusion.fill(0)

    @torch.no_grad()
    def update(self, logits: torch.Tensor, targets: torch.Tensor):
        """
        logits: (B, C, H, W) raw model output
        targets: (B, H, W) ground-truth class indices
        """
        preds = torch.argmax(logits, dim=1)
        preds = preds.view(-1).cpu().numpy()
        targets = targets.view(-1).cpu().numpy()

        mask = (targets >= 0) & (targets < self.num_classes)
        preds, targets = preds[mask], targets[mask]

        idx = targets * self.num_classes + preds
        cm = np.bincount(idx, minlength=self.num_classes ** 2)
        cm = cm.reshape(self.num_classes, self.num_classes)
        self.confusion += cm

    def compute(self):
        cm = self.confusion.astype(np.float64)
        tp = np.diag(cm)
        fp = cm.sum(axis=0) - tp
        fn = cm.sum(axis=1) - tp

        # per-class IoU, guarding against classes absent from this split
        denom_iou = tp + fp + fn
        iou = np.divide(tp, denom_iou, out=np.full_like(tp, np.nan), where=denom_iou > 0)

        denom_dice = 2 * tp + fp + fn
        dice = np.divide(2 * tp, denom_dice, out=np.full_like(tp, np.nan), where=denom_dice > 0)

        precision = np.divide(tp, tp + fp, out=np.full_like(tp, np.nan), where=(tp + fp) > 0)
        recall = np.divide(tp, tp + fn, out=np.full_like(tp, np.nan), where=(tp + fn) > 0)

        pixel_acc = tp.sum() / cm.sum() if cm.sum() > 0 else 0.0
        mean_iou = np.nanmean(iou)
        mean_dice = np.nanmean(dice)

        return {
            "pixel_accuracy": pixel_acc,
            "mean_iou": mean_iou,
            "mean_dice": mean_dice,
            "per_class_iou": dict(zip(self.class_names, iou)),
            "per_class_dice": dict(zip(self.class_names, dice)),
            "per_class_precision": dict(zip(self.class_names, precision)),
            "per_class_recall": dict(zip(self.class_names, recall)),
            "confusion_matrix": cm.astype(np.int64),
        }

    def report(self):
        m = self.compute()
        lines = []
        lines.append(f"Pixel Accuracy : {m['pixel_accuracy']:.4f}")
        lines.append(f"Mean IoU       : {m['mean_iou']:.4f}")
        lines.append(f"Mean Dice      : {m['mean_dice']:.4f}")
        lines.append("")
        lines.append(f"{'Class':<20}{'IoU':>8}{'Dice':>8}{'Prec':>8}{'Recall':>8}")
        for name in self.class_names:
            lines.append(
                f"{name:<20}"
                f"{m['per_class_iou'][name]:>8.3f}"
                f"{m['per_class_dice'][name]:>8.3f}"
                f"{m['per_class_precision'][name]:>8.3f}"
                f"{m['per_class_recall'][name]:>8.3f}"
            )
        return "\n".join(lines)
