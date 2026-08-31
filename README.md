# Satellite Land-Cover Segmentation — U-Net + ResNet (DeepGlobe)

A complete, tested pipeline for semantic segmentation of satellite imagery
into 7 DeepGlobe land-cover classes, using a U-Net decoder on top of a
pretrained ResNet encoder.

All code in this project has been smoke-tested end-to-end (training loop,
evaluation, inference) and unit-tested (`test_pipeline.py`, 7/7 passing).

## 1. Files

| File | Purpose |
|---|---|
| `dataset.py` | Loads DeepGlobe tiles, decodes RGB masks → class-index masks |
| `transforms.py` | Train/val/test augmentation pipelines (albumentations) |
| `model.py` | U-Net + ResNet encoder (via `segmentation_models_pytorch`) |
| `losses.py` | Combined Dice + weighted CrossEntropy loss (handles class imbalance) |
| `metrics.py` | IoU, Dice, pixel accuracy, confusion matrix |
| `train.py` | Full training loop: AMP, LR scheduling, early stopping, checkpointing |
| `evaluate.py` | Run a trained checkpoint against a held-out split, full report |
| `inference.py` | Predict on new images, save mask + visualization |
| `test_pipeline.py` | Unit tests — run before any real training |

## 2. Setup

```bash
pip install -r requirements.txt
```

Requires Python 3.9+. A GPU is strongly recommended for training (CPU works
for testing/inference on small images but training will be very slow).

## 3. Get the dataset

Download **"DeepGlobe Land Cover Classification Dataset"** from Kaggle:
https://www.kaggle.com/datasets/balraj98/deepglobe-land-cover-classification-dataset

Unzip it so you have:
```
deepglobe/
    train/
        1_sat.jpg
        1_mask.png
        ...
```
(If the download gives you separate `train/valid/test` folders, that's fine —
`--images_subdir` lets you point at any of them.)

## 4. Sanity-check the pipeline (do this first)

```bash
python test_pipeline.py
```
This checks mask-color decoding, model output shapes, loss stability (no
NaNs), and metric correctness — all without needing the real dataset. If
this fails, don't start training; fix it here first (costs seconds instead
of hours).

## 5. Train

```bash
python train.py --data_root /path/to/deepglobe --encoder resnet34 \
                 --epochs 40 --batch_size 8 --crop_size 512
```

Key flags:
- `--encoder`: `resnet18` (fastest) / `resnet34` (recommended default) / `resnet50` (more accurate, slower)
- `--crop_size`: 512 is a good default; drop to 256 if you run out of GPU memory
- `--patience`: early stopping patience on validation mIoU (default 8 epochs)

Outputs go to `checkpoints/`:
- `best.pt` — best validation mIoU checkpoint (use this one)
- `last.pt` — most recent epoch (for resuming interrupted training with `--resume`)
- `train_log.csv` — per-epoch loss/mIoU/dice/pixel-accuracy history for plotting

## 6. Check test accuracy

```bash
python evaluate.py --data_root /path/to/deepglobe --images_subdir valid \
                    --checkpoint checkpoints/best.pt
```

This prints:
- **Pixel accuracy** — easy to game (predicting "agriculture" everywhere
  already scores ~40-50%), so don't rely on this alone.
- **Mean IoU (mIoU)** — the real benchmark number for segmentation. On
  DeepGlobe, published strong models land around **0.40–0.50 mIoU** — this
  is a genuinely hard, ambiguous 7-class labeling task, so don't expect
  ImageNet-classification-level numbers here.
- **Per-class IoU / Dice / Precision / Recall** — the most important table
  for deciding real-life readiness. Check the classes your application
  actually cares about (e.g. `water` for flood monitoring, `urban_land` for
  sprawl tracking), not just the mean.
- **Confusion matrix** — shows systematic errors, e.g. `rangeland` vs
  `barren_land` confusion is a well-known DeepGlobe failure mode since the
  visual distinction is genuinely subtle even for human labelers.

Save a report to file with `--save_report results.txt`.

## 7. Run inference on new images

```bash
python inference.py --checkpoint checkpoints/best.pt \
                     --image_dir /path/to/new_scenes --out_dir outputs_pred
```

For each image this saves:
- `<name>_pred_mask.png` — the raw predicted color-coded mask
- `<name>_viz.png` — side-by-side input / prediction / overlay with legend
- A printed per-image class coverage summary (% of image per land-cover type)

No ground truth needed — this is the entry point for deploying on real,
unlabeled satellite tiles.

## 8. Making it "real-life ready" (beyond just training)

1. **Don't trust a single train/val split.** Re-run `evaluate.py` on the
   dataset's separate `test` split (DeepGlobe ships one) — a model that
   only looks good on validation data it was tuned against isn't validated.
2. **Check failure cases visually.** Run `inference.py` on scenes visibly
   different from training data (different region, season, cloud cover) and
   eyeball the overlays — quantitative metrics can hide systematic bias.
3. **Tile large real-world images.** Real satellite scenes are often much
   larger than 512×512. Split into overlapping tiles, run inference per
   tile, and stitch results back (blend overlaps to avoid seams at tile
   boundaries).
4. **Export for deployment.** For production inference (not just research),
   convert the trained model:
   ```python
   torch.onnx.export(model, dummy_input, "model.onnx", opset_version=17)
   ```
   or `torch.jit.script(model)` for TorchScript — both avoid needing the
   full Python training stack in production and are noticeably faster.
5. **Consider a lighter encoder for edge deployment.** `resnet18` gives up
   some mIoU vs `resnet34`/`resnet50` but is 2-3x faster — worth it if you're
   deploying on a drone, edge device, or need near-real-time inference.
6. **Monitor class drift over time.** Land cover genuinely changes
   (deforestation, urban growth) — a model validated once isn't necessarily
   valid a year later on the same region; periodic re-evaluation on fresh
   labeled samples is worth budgeting for.

## 9. Expected results (rough guide)

| Encoder | ~mIoU after 40 epochs* | Relative speed |
|---|---|---|
| resnet18 | ~0.35–0.42 | fastest |
| resnet34 | ~0.40–0.48 | baseline |
| resnet50 | ~0.42–0.50 | ~1.8x slower |

*Highly dependent on crop size, augmentation, and training length — treat
these as ballpark sanity checks, not guarantees. As noted above, DeepGlobe
is a hard dataset; a working, honestly-evaluated 0.40 mIoU model with clear
per-class weaknesses documented is more "real-life suitable" than a 0.90
mIoU number that turns out to come from evaluating on training data.
