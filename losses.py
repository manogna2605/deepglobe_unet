"""
losses.py
---------
DeepGlobe land cover is heavily class-imbalanced (agriculture/forest
dominate; urban/water/unknown are rare but often the classes that
matter most in practice, e.g. urban sprawl monitoring or water body
tracking). A combined Dice + weighted CrossEntropy loss handles this
much better than CE alone:
    - CE (weighted): stable gradients, good pixel-level supervision
    - Dice: directly optimizes region overlap, robust to imbalance
"""

import torch
import torch.nn as nn
import segmentation_models_pytorch as smp


class DiceCELoss(nn.Module):
    def __init__(self, class_weights=None, dice_weight: float = 0.5):
        super().__init__()
        self.ce = nn.CrossEntropyLoss(weight=class_weights)
        self.dice = smp.losses.DiceLoss(mode="multiclass", from_logits=True)
        self.dice_weight = dice_weight

    def forward(self, logits, targets):
        ce_loss = self.ce(logits, targets)
        dice_loss = self.dice(logits, targets)
        return (1 - self.dice_weight) * ce_loss + self.dice_weight * dice_loss


def compute_class_weights(dataset, num_classes: int, sample_size: int = 200):
    """
    Estimates class frequency from a sample of the training set and
    returns inverse-frequency weights (capped to avoid exploding rare-class
    weights, e.g. 'unknown' pixels can be extremely sparse).
    """
    import numpy as np
    import random

    counts = np.zeros(num_classes, dtype=np.int64)
    n = min(sample_size, len(dataset))
    indices = random.sample(range(len(dataset)), n)

    for i in indices:
        _, mask = dataset[i]
        mask_np = mask.numpy() if torch.is_tensor(mask) else mask
        vals, cnts = np.unique(mask_np, return_counts=True)
        for v, c in zip(vals, cnts):
            counts[v] += c

    counts = counts + 1  # avoid div-by-zero
    freq = counts / counts.sum()
    weights = 1.0 / freq
    weights = weights / weights.sum() * num_classes  # normalize scale
    weights = np.clip(weights, 0.2, 5.0)  # cap extreme weights
    return torch.tensor(weights, dtype=torch.float32)
