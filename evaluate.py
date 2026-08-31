"""
evaluate.py
-----------
Runs full evaluation of a trained checkpoint on a held-out set and prints
a complete report: pixel accuracy, mean IoU, mean Dice, and a per-class
breakdown + confusion matrix. This is the script to run to answer
"how accurate is my model" honestly.

Usage:
    python evaluate.py --data_root /path/to/deepglobe --checkpoint checkpoints/best.pt \
                        --images_subdir valid --crop_size 512

Notes on interpreting results (important for "is this real-life ready"):
    - DeepGlobe's own benchmark leaderboard sits around 0.4-0.5 mIoU for
      strong models; this is a genuinely hard 7-class satellite dataset
      with ambiguous boundaries (e.g. rangeland vs barren land is
      subjective even for human annotators). Don't expect ImageNet-level
      (90%+) numbers here — that's not a bug in your setup.
    - Look at PER-CLASS IoU, not just mean IoU. A model with high mIoU
      but near-zero IoU on 'water' or 'urban' is not deployment-ready if
      those are the classes your application cares about.
    - Check the confusion matrix for systematic confusions (e.g. a
      water-quality monitoring app can tolerate confusing forest/rangeland
      but not confusing water/non-water).
"""

import argparse
import os

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import DeepGlobeDataset, build_file_list, CLASS_NAMES, NUM_CLASSES
from transforms import get_val_transform
from model import build_model
from metrics import SegmentationMetrics


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data_root", type=str, required=True)
    p.add_argument("--images_subdir", type=str, default="valid",
                    help="Subfolder to evaluate on, e.g. 'valid' or 'test' "
                         "(use a split the model never trained on)")
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--crop_size", type=int, default=512)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--save_report", type=str, default=None,
                    help="Optional path to save the text report")
    return p.parse_args()


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    pairs = build_file_list(args.data_root, args.images_subdir)
    print(f"Evaluating on {len(pairs)} tiles from '{args.images_subdir}'")

    ds = DeepGlobeDataset(pairs, transform=get_val_transform(args.crop_size))
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                         num_workers=args.num_workers, pin_memory=True)

    # weights_only=False: safe since this checkpoint was produced by our own
    # train.py, not downloaded from an untrusted source.
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    encoder = ckpt.get("encoder", "resnet34")
    # No need for ImageNet weights here — trained weights overwrite them next.
    model = build_model(encoder_name=encoder, num_classes=NUM_CLASSES, encoder_weights=None).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    print(f"Loaded checkpoint '{args.checkpoint}' (encoder={encoder}, "
          f"trained to epoch {ckpt.get('epoch', '?')})")

    tracker = SegmentationMetrics(NUM_CLASSES, CLASS_NAMES)
    with torch.no_grad():
        for images, masks in tqdm(loader, desc="evaluate"):
            images, masks = images.to(device), masks.to(device)
            logits = model(images)
            tracker.update(logits, masks)

    report = tracker.report()
    print("\n" + "=" * 55)
    print(f"EVALUATION REPORT — split: {args.images_subdir}")
    print("=" * 55)
    print(report)

    metrics = tracker.compute()
    cm = metrics["confusion_matrix"]
    print("\nConfusion matrix (rows=ground truth, cols=predicted):")
    header = "        " + "".join(f"{n[:8]:>9}" for n in CLASS_NAMES)
    print(header)
    for i, name in enumerate(CLASS_NAMES):
        row = "".join(f"{cm[i, j]:>9d}" for j in range(NUM_CLASSES))
        print(f"{name[:8]:<8}{row}")

    if args.save_report:
        with open(args.save_report, "w") as f:
            f.write(report + "\n\nConfusion matrix:\n" + header + "\n")
            for i, name in enumerate(CLASS_NAMES):
                row = "".join(f"{cm[i, j]:>9d}" for j in range(NUM_CLASSES))
                f.write(f"{name[:8]:<8}{row}\n")
        print(f"\nReport saved to {args.save_report}")


if __name__ == "__main__":
    main()
