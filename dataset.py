"""
dataset.py
----------
Dataset loader for the DeepGlobe Land Cover Classification dataset.

Expected raw data layout (as downloaded from Kaggle:
"deepglobe-land-cover-classification-dataset"):

    data_root/
        train/
            <id>_sat.jpg
            <id>_mask.png
        metadata.csv   (optional - if absent we auto-scan the folder)

Masks are RGB images where each land-cover class is encoded as a fixed
color. We convert them to single-channel class-index masks on the fly.

7 DeepGlobe classes:
    0 Urban land      (0,   255, 255)  cyan
    1 Agriculture land(255, 255, 0)    yellow
    2 Rangeland       (255, 0,   255)  magenta
    3 Forest land     (0,   255, 0)    green
    4 Water           (0,   0,   255)  blue
    5 Barren land     (255, 255, 255)  white
    6 Unknown         (0,   0,   0)    black
"""

import os
import glob
import numpy as np
import cv2
import torch
from torch.utils.data import Dataset
from sklearn.model_selection import train_test_split

# ---------------------------------------------------------------------------
# Class definitions
# ---------------------------------------------------------------------------
CLASS_NAMES = [
    "urban_land",
    "agriculture_land",
    "rangeland",
    "forest_land",
    "water",
    "barren_land",
    "unknown",
]

CLASS_COLORS = np.array(
    [
        [0, 255, 255],   # urban
        [255, 255, 0],   # agriculture
        [255, 0, 255],   # rangeland
        [0, 255, 0],     # forest
        [0, 0, 255],     # water
        [255, 255, 255], # barren
        [0, 0, 0],       # unknown
    ],
    dtype=np.uint8,
)

NUM_CLASSES = len(CLASS_NAMES)


def rgb_mask_to_class_index(mask_rgb: np.ndarray) -> np.ndarray:
    """
    Convert an (H, W, 3) RGB mask into an (H, W) class-index mask.
    Uses nearest-color matching so that JPEG/PNG compression artifacts
    in the mask (common in DeepGlobe) don't produce stray classes.
    """
    h, w, _ = mask_rgb.shape
    flat = mask_rgb.reshape(-1, 3).astype(np.int32)

    # distance to each of the 7 palette colors -> (N, 7)
    dists = np.sum(
        (flat[:, None, :] - CLASS_COLORS[None, :, :].astype(np.int32)) ** 2,
        axis=2,
    )
    class_idx = np.argmin(dists, axis=1).astype(np.uint8)
    return class_idx.reshape(h, w)


def class_index_to_rgb_mask(class_idx: np.ndarray) -> np.ndarray:
    """Inverse of rgb_mask_to_class_index, used for visualizing predictions."""
    return CLASS_COLORS[class_idx]


def build_file_list(data_root: str, images_subdir: str = "train"):
    """
    Scans `data_root/images_subdir` for `<id>_sat.jpg` / `<id>_mask.png` pairs.
    Works whether or not metadata.csv exists.
    """
    img_dir = os.path.join(data_root, images_subdir)
    sat_paths = sorted(glob.glob(os.path.join(img_dir, "*_sat.jpg")))
    pairs = []
    for sat_path in sat_paths:
        mask_path = sat_path.replace("_sat.jpg", "_mask.png")
        if os.path.exists(mask_path):
            pairs.append((sat_path, mask_path))
    if not pairs:
        raise FileNotFoundError(
            f"No '_sat.jpg' / '_mask.png' pairs found under {img_dir}. "
            "Check --data_root points at the DeepGlobe folder."
        )
    return pairs


class DeepGlobeDataset(Dataset):
    def __init__(self, pairs, transform=None):
        """
        pairs: list of (sat_image_path, mask_path)
        transform: an albumentations.Compose applied to (image, mask) jointly
        """
        self.pairs = pairs
        self.transform = transform

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        sat_path, mask_path = self.pairs[idx]

        image = cv2.imread(sat_path, cv2.IMREAD_COLOR)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        mask_rgb = cv2.imread(mask_path, cv2.IMREAD_COLOR)
        mask_rgb = cv2.cvtColor(mask_rgb, cv2.COLOR_BGR2RGB)
        mask = rgb_mask_to_class_index(mask_rgb)

        if self.transform is not None:
            augmented = self.transform(image=image, mask=mask)
            image, mask = augmented["image"], augmented["mask"]

        # image: (C,H,W) float tensor in [0,1] normalized by transform
        # mask:  (H,W) long tensor of class indices
        mask = mask.long() if torch.is_tensor(mask) else torch.from_numpy(mask).long()
        return image, mask


def get_train_val_split(data_root: str, val_size: float = 0.15, seed: int = 42,
                         images_subdir: str = "train"):
    pairs = build_file_list(data_root, images_subdir)
    train_pairs, val_pairs = train_test_split(
        pairs, test_size=val_size, random_state=seed
    )
    return train_pairs, val_pairs
