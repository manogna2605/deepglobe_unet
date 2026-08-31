"""
transforms.py
-------------
Albumentations pipelines. Kept separate so train/val/test always use
consistent, easy-to-audit preprocessing (this matters a lot for
"does it generalize to real life" — augment realistically: satellite
tiles get rotated/flipped, lighting varies, but geometry shouldn't be
distorted in ways that don't occur in real overhead imagery).
"""

import albumentations as A
from albumentations.pytorch import ToTensorV2

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def get_train_transform(crop_size: int = 512):
    return A.Compose(
        [
            A.RandomCrop(height=crop_size, width=crop_size),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomRotate90(p=0.5),
            A.OneOf(
                [
                    A.RandomBrightnessContrast(p=1.0),
                    A.HueSaturationValue(p=1.0),
                    A.CLAHE(p=1.0),
                ],
                p=0.5,
            ),
            A.GaussNoise(p=0.2),
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ToTensorV2(),
        ]
    )


def get_val_transform(crop_size: int = 512):
    return A.Compose(
        [
            A.CenterCrop(height=crop_size, width=crop_size),
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ToTensorV2(),
        ]
    )


def get_test_transform_full():
    """
    For real inference we don't want to crop away parts of the image.
    Pads to the nearest multiple of 32 (required by ResNet encoders)
    instead of cropping, so the full scene is evaluated.

    position="top_left" is important: it keeps the original image pinned
    to the top-left corner, so inference.py's simple pred[:orig_h, :orig_w]
    crop removes exactly the padding and nothing else. With the default
    "center" position, padding is split across all sides and that same
    crop would leave real padding pixels in the result (visible as a
    stray black band) while also silently shifting/misaligning content.
    """
    return A.Compose(
        [
            A.PadIfNeeded(min_height=None, min_width=None, pad_height_divisor=32,
                          pad_width_divisor=32, position="top_left", border_mode=0),
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ToTensorV2(),
        ]
    )
