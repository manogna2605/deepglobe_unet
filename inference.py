"""
inference.py
------------
Run the trained model on a single satellite image (or a folder of images)
and save the predicted land-cover mask + a side-by-side visualization.
This is the "real life" entry point — no ground truth mask needed.

Usage:
    python inference.py --checkpoint checkpoints/best.pt --image path/to/scene.jpg \
                         --out_dir outputs_pred

    python inference.py --checkpoint checkpoints/best.pt --image_dir path/to/folder \
                         --out_dir outputs_pred
"""

import argparse
import os
import glob

import cv2
import numpy as np
import torch
import matplotlib.pyplot as plt

from dataset import CLASS_NAMES, CLASS_COLORS, NUM_CLASSES, class_index_to_rgb_mask
from transforms import get_test_transform_full
from model import build_model


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--image", type=str, default=None, help="Path to a single image")
    p.add_argument("--image_dir", type=str, default=None, help="Path to a folder of images")
    p.add_argument("--out_dir", type=str, default="outputs_pred")
    return p.parse_args()


def load_model(checkpoint_path, device):
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    encoder = ckpt.get("encoder", "resnet34")
    # encoder_weights=None: we're about to overwrite every weight with the
    # trained checkpoint anyway, so skip the ImageNet download entirely.
    # This also means inference works with zero internet access.
    model = build_model(encoder_name=encoder, num_classes=NUM_CLASSES, encoder_weights=None).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model


@torch.no_grad()
def predict_image(model, image_path, device, transform):
    image_bgr = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    orig_h, orig_w = image_rgb.shape[:2]

    augmented = transform(image=image_rgb)
    tensor = augmented["image"].unsqueeze(0).to(device)

    logits = model(tensor)
    pred = torch.argmax(logits, dim=1).squeeze(0).cpu().numpy()

    # undo padding introduced by PadIfNeeded to get back to original size
    pred = pred[:orig_h, :orig_w]
    return image_rgb, pred


def save_visualization(image_rgb, pred_mask, save_path):
    pred_rgb = class_index_to_rgb_mask(pred_mask)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes[0].imshow(image_rgb)
    axes[0].set_title("Input satellite image")
    axes[1].imshow(pred_rgb)
    axes[1].set_title("Predicted land cover")
    overlay = (0.6 * image_rgb + 0.4 * pred_rgb).astype(np.uint8)
    axes[2].imshow(overlay)
    axes[2].set_title("Overlay")
    for ax in axes:
        ax.axis("off")

    # legend
    patches = [plt.matplotlib.patches.Patch(
        color=np.array(c) / 255.0, label=n) for c, n in zip(CLASS_COLORS, CLASS_NAMES)]
    fig.legend(handles=patches, loc="lower center", ncol=4, fontsize=8)
    plt.tight_layout(rect=[0, 0.08, 1, 1])
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = load_model(args.checkpoint, device)
    transform = get_test_transform_full()

    if args.image:
        image_paths = [args.image]
    elif args.image_dir:
        image_paths = sorted(
            glob.glob(os.path.join(args.image_dir, "*.jpg"))
            + glob.glob(os.path.join(args.image_dir, "*.png"))
        )
    else:
        raise ValueError("Provide either --image or --image_dir")

    for img_path in image_paths:
        image_rgb, pred = predict_image(model, img_path, device, transform)
        base = os.path.splitext(os.path.basename(img_path))[0]

        mask_path = os.path.join(args.out_dir, f"{base}_pred_mask.png")
        cv2.imwrite(mask_path, cv2.cvtColor(class_index_to_rgb_mask(pred), cv2.COLOR_RGB2BGR))

        viz_path = os.path.join(args.out_dir, f"{base}_viz.png")
        save_visualization(image_rgb, pred, viz_path)

        # quick per-image class coverage summary — useful sanity check
        unique, counts = np.unique(pred, return_counts=True)
        total = pred.size
        coverage = {CLASS_NAMES[u]: round(100 * c / total, 1) for u, c in zip(unique, counts)}
        print(f"{base}: {coverage}")
        print(f"  saved mask -> {mask_path}")
        print(f"  saved viz  -> {viz_path}")


if __name__ == "__main__":
    main()
