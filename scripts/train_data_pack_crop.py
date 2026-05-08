"""Train crop U-Net using the zhaoyuan-named pair under backend/data/customer_assets."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BACKEND_ROOT = PROJECT_ROOT / "backend"
sys.path.insert(0, str(BACKEND_ROOT))

import numpy as np
import tifffile
import torch

from app.services.remote_sensing_tasks import train_crop_unet

OUTPUT_ROOT = BACKEND_ROOT / "results" / "cropclassification" / "train_from_data_pack"


def resolve_zhaoyuan_pair() -> tuple[Path, Path]:
    """Locate training pair under customer_assets/zhaoyuan (largest TIF = image, smallest = label)."""
    root = BACKEND_ROOT / "data" / "customer_assets" / "zhaoyuan"
    tifs = sorted(root.rglob("*.tif"), key=lambda p: p.stat().st_size, reverse=True)
    if len(tifs) < 2:
        raise SystemExit(f"need at least two GeoTIFFs under {root}")
    return tifs[0], tifs[-1]


def prepare_four_class_label(raw_label_path: Path, dest_path: Path) -> Path:
    """Map arbitrary raster codes to {0..3}: keep 1–3 (大豆/水稻/玉米), collapse nodata and extras to 0."""
    arr = tifffile.imread(raw_label_path).astype(np.int64, copy=False)
    out = np.zeros(arr.shape, dtype=np.uint8)
    mask_valid_class = (arr >= 1) & (arr <= 3)
    out[mask_valid_class] = arr[mask_valid_class].astype(np.uint8)
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(dest_path, out, compression="lzw")
    return dest_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Train crop U-Net from customer_assets/zhaoyuan GeoTIFF pair.")
    parser.add_argument("--epochs", type=int, default=40, help="Training epochs (default 40).")
    parser.add_argument("--epoch-samples", type=int, default=384, dest="epoch_samples")
    args = parser.parse_args()

    IMAGE_PATH, LABEL_PATH = resolve_zhaoyuan_pair()
    print(f"image={IMAGE_PATH}", flush=True)
    print(f"label_raw={LABEL_PATH}", flush=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    training_root = OUTPUT_ROOT / "training"
    training_root.mkdir(parents=True, exist_ok=True)
    label_for_train = prepare_four_class_label(LABEL_PATH, OUTPUT_ROOT / "label_classes_0_3.tif")
    artifacts = train_crop_unet(
        IMAGE_PATH,
        label_for_train,
        training_root,
        device=device,
        epochs=args.epochs,
        batch_size=4,
        learning_rate=5e-4,
        weight_decay=1e-4,
        patch_size=128,
        patch_stride=64,
        epoch_samples=args.epoch_samples,
        sampler_strategy="weighted",
        loss_name="dice_ce",
        use_class_weights=True,
        class_weight_clip_min=0.25,
        class_weight_clip_max=4.0,
        validation_ratio=0.2,
        min_foreground_fraction=0.02,
        min_valid_fraction=0.02,
        scheduler_factor=0.5,
        scheduler_patience=3,
        scheduler_min_lr=1e-5,
        early_stopping_patience=8,
        early_stopping_min_delta=5e-4,
        augmentation={
            "enabled": True,
            "horizontal_flip": True,
            "vertical_flip": True,
            "random_rotate_90": True,
            "shift_scale_rotate": True,
            "foreground_focus_crop": True,
            "brightness_jitter": True,
            "gaussian_noise": True,
        },
        experiment_name="data_pack_train",
        random_seed=42,
    )
    meta = {
        "device": device,
        "image_path": str(IMAGE_PATH),
        "label_raw_path": str(LABEL_PATH),
        "label_clean_path": str(label_for_train),
        "checkpoint_path": str(artifacts.checkpoint_path),
        "config_path": str(artifacts.config_path),
        "loss_curve_path": str(artifacts.loss_curve_path),
        "training_summary_path": str(artifacts.summary_path),
    }
    (OUTPUT_ROOT / "run_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(meta, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
