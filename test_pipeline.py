"""
test_pipeline.py
-----------------
Lightweight unit tests (no real dataset needed) that catch the bugs that
actually break segmentation pipelines: wrong tensor shapes, mask-decoding
errors, metric formulas, loss NaNs. Run these BEFORE launching a long
training job — a bug caught here takes 5 seconds, the same bug caught
after 6 hours of training costs 6 hours.

Usage:
    python -m pytest test_pipeline.py -v
    (or simply: python test_pipeline.py)
"""

import numpy as np
import torch

from dataset import rgb_mask_to_class_index, class_index_to_rgb_mask, CLASS_COLORS, NUM_CLASSES
from model import build_model
from losses import DiceCELoss
from metrics import SegmentationMetrics


def test_mask_roundtrip_exact_colors():
    """Every exact palette color should decode to its own class index."""
    for class_idx, color in enumerate(CLASS_COLORS):
        mask_rgb = np.tile(color, (4, 4, 1)).astype(np.uint8)
        decoded = rgb_mask_to_class_index(mask_rgb)
        assert np.all(decoded == class_idx), f"Color {color} did not decode to class {class_idx}"
    print("PASS: test_mask_roundtrip_exact_colors")


def test_mask_roundtrip_noisy_colors():
    """Slightly noisy (compression-artifact-like) colors should still snap to nearest class."""
    color = CLASS_COLORS[2].astype(np.int16)  # rangeland
    noisy = np.clip(color + np.array([3, -2, 1]), 0, 255).astype(np.uint8)
    mask_rgb = np.tile(noisy, (4, 4, 1))
    decoded = rgb_mask_to_class_index(mask_rgb)
    assert np.all(decoded == 2), "Noisy color did not snap to nearest palette class"
    print("PASS: test_mask_roundtrip_noisy_colors")


def test_class_index_to_rgb_inverse():
    idx = np.array([[0, 1], [2, 3]], dtype=np.uint8)
    rgb = class_index_to_rgb_mask(idx)
    assert rgb.shape == (2, 2, 3)
    assert np.array_equal(rgb[0, 0], CLASS_COLORS[0])
    print("PASS: test_class_index_to_rgb_inverse")


def test_model_output_shape():
    model = build_model(encoder_name="resnet18", num_classes=NUM_CLASSES, encoder_weights=None)
    model.eval()
    x = torch.randn(2, 3, 256, 256)
    with torch.no_grad():
        y = model(x)
    assert y.shape == (2, NUM_CLASSES, 256, 256), f"Unexpected output shape {y.shape}"
    print("PASS: test_model_output_shape")


def test_loss_is_finite_and_positive():
    criterion = DiceCELoss()
    logits = torch.randn(2, NUM_CLASSES, 32, 32, requires_grad=True)
    targets = torch.randint(0, NUM_CLASSES, (2, 32, 32))
    loss = criterion(logits, targets)
    assert torch.isfinite(loss), "Loss is not finite (NaN/Inf) — check class_weights / inputs"
    assert loss.item() > 0
    loss.backward()  # ensure gradients flow
    assert logits.grad is not None
    print("PASS: test_loss_is_finite_and_positive")


def test_metrics_perfect_prediction():
    """If prediction == ground truth exactly, mIoU and pixel accuracy must be 1.0."""
    tracker = SegmentationMetrics(NUM_CLASSES)
    targets = torch.randint(0, NUM_CLASSES, (2, 16, 16))
    logits = torch.nn.functional.one_hot(targets, NUM_CLASSES).permute(0, 3, 1, 2).float() * 10
    tracker.update(logits, targets)
    m = tracker.compute()
    assert abs(m["pixel_accuracy"] - 1.0) < 1e-6
    assert abs(m["mean_iou"] - 1.0) < 1e-6
    print("PASS: test_metrics_perfect_prediction")


def test_metrics_confusion_matrix_shape():
    tracker = SegmentationMetrics(NUM_CLASSES)
    targets = torch.randint(0, NUM_CLASSES, (2, 16, 16))
    logits = torch.randn(2, NUM_CLASSES, 16, 16)
    tracker.update(logits, targets)
    m = tracker.compute()
    assert m["confusion_matrix"].shape == (NUM_CLASSES, NUM_CLASSES)
    assert m["confusion_matrix"].sum() == targets.numel()
    print("PASS: test_metrics_confusion_matrix_shape")


if __name__ == "__main__":
    test_mask_roundtrip_exact_colors()
    test_mask_roundtrip_noisy_colors()
    test_class_index_to_rgb_inverse()
    test_model_output_shape()
    test_loss_is_finite_and_positive()
    test_metrics_perfect_prediction()
    test_metrics_confusion_matrix_shape()
    print("\nAll tests passed.")
