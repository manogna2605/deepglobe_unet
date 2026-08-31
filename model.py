"""
model.py
--------
U-Net with a ResNet encoder for satellite land-cover segmentation.

We use `segmentation_models_pytorch` (smp) rather than hand-rolling the
skip connections ourselves — it is the standard, well-tested, efficient
implementation used in production/Kaggle-winning segmentation pipelines,
and it gives us ImageNet-pretrained ResNet weights for free (crucial
since labeled satellite data is scarce relative to what ResNet needs
to learn good low-level features from scratch).
"""

import segmentation_models_pytorch as smp


def build_model(
    encoder_name: str = "resnet34",
    num_classes: int = 7,
    encoder_weights: str = "imagenet",
    activation=None,
):
    """
    encoder_name options: resnet18 / resnet34 / resnet50 / resnet101 ...
        - resnet34: best speed/accuracy trade-off for a single consumer GPU,
          recommended default for this dataset size.
        - resnet50: more capacity, ~2x slower, use if you have a bigger GPU
          and want a few extra mIoU points.

    activation=None because we apply CrossEntropy/Dice loss on raw logits
    (softmax done internally by the loss / at inference time).
    """
    model = smp.Unet(
        encoder_name=encoder_name,
        encoder_weights=encoder_weights,
        in_channels=3,
        classes=num_classes,
        activation=activation,
    )
    return model


if __name__ == "__main__":
    # quick sanity check of output shape
    import torch

    m = build_model()
    x = torch.randn(2, 3, 512, 512)
    y = m(x)
    print("output shape:", y.shape)  # expect (2, 7, 512, 512)
