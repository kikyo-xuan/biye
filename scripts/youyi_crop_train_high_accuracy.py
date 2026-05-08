"""
Retrain crop U-Net on friendship (肇源目录下)影像/标签 pair，偏向拉高验证集与整幅影像 OA。

说明：
- 标签中的 127 / 4–6 会在脚本内映射为背景类 0（与 train_data_pack_crop 一致）。
- 「准确率 90%」以 **整幅影像像素 OA**（overall_accuracy）为主指标打印；patch 验证集仍参考 best_validation。
- 若长期达不到 0.90，通常是 **水稻样本过少或影像–标签几何不对齐**，需要检查友谊标签质量或增加水稻标注。
- 整幅推理默认 **重叠滑窗 + 可选 TTA**（水平/垂直翻转平均 logits），耗时更高但更稳。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import tifffile
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BACKEND_ROOT = PROJECT_ROOT / "backend"
sys.path.insert(0, str(BACKEND_ROOT))

from app.services.remote_sensing_tasks import (  # noqa: E402
    classification_metrics,
    infer_crop_unet,
    train_crop_unet,
)


def resolve_zhaoyuan_pair() -> tuple[Path, Path]:
    root = BACKEND_ROOT / "data" / "customer_assets" / "zhaoyuan"
    tifs = sorted(root.rglob("*.tif"), key=lambda p: p.stat().st_size, reverse=True)
    if len(tifs) < 2:
        raise SystemExit(f"need two GeoTIFFs under {root}")
    return tifs[0], tifs[-1]


def prepare_four_class_label(raw_label_path: Path, dest_path: Path) -> Path:
    arr = tifffile.imread(raw_label_path).astype(np.int64, copy=False)
    out = np.zeros(arr.shape, dtype=np.uint8)
    mask_valid_class = (arr >= 1) & (arr <= 3)
    out[mask_valid_class] = arr[mask_valid_class].astype(np.uint8)
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    # zlib：不依赖 imagecodecs；LZW 在无完整 imagecodecs 时会在 Py3.13 上报错
    tifffile.imwrite(dest_path, out, compression="zlib")
    return dest_path


def full_scene_accuracy(
    checkpoint: Path,
    image: Path,
    label_clean: Path,
    device: str,
    *,
    infer_patch_size: int = 256,
    infer_stride: int | None = None,
    tta_flips: bool = False,
) -> dict[str, Any]:
    out_dir = checkpoint.parent / "full_scene_eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    outputs = infer_crop_unet(
        checkpoint,
        image,
        out_dir,
        device=device,
        patch_size=infer_patch_size,
        patch_stride=infer_stride,
        tta_flips=tta_flips,
    )
    pred = tifffile.imread(outputs["classification_map"]).astype(np.uint8)
    truth = tifffile.imread(label_clean).astype(np.uint8)
    if pred.shape != truth.shape:
        raise RuntimeError(f"shape mismatch pred {pred.shape} vs truth {truth.shape}")
    metrics = classification_metrics(pred, truth)
    report = {
        "full_scene_overall_accuracy": float(metrics["overall_accuracy"]),
        "full_scene_mIoU": float(metrics["mIoU"]),
        "full_scene_class_iou": metrics["class_iou"],
        "full_scene_per_class": metrics["per_class"],
        "inference_patch_size": infer_patch_size,
        "inference_patch_stride": infer_stride if infer_stride is not None else infer_patch_size,
        "inference_tta_flips": tta_flips,
    }
    (out_dir / "full_scene_metrics.json").write_text(
        json.dumps(
            {
                **report,
                "confusion_matrix": metrics["confusion_matrix"],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return report


def _parse_four_floats(text: str) -> tuple[float, float, float, float]:
    parts = [p.strip() for p in text.replace(";", ",").split(",") if p.strip()]
    if len(parts) != 4:
        raise argparse.ArgumentTypeError("need exactly four comma-separated floats for class 0..3")
    return float(parts[0]), float(parts[1]), float(parts[2]), float(parts[3])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--epoch-samples", type=int, default=768, dest="epoch_samples")
    parser.add_argument("--validation-ratio", type=float, default=0.12, dest="validation_ratio")
    parser.add_argument("--min-foreground", type=float, default=0.008, dest="min_foreground_fraction")
    parser.add_argument(
        "--checkpoint-monitor",
        type=str,
        default="overall_accuracy",
        help="best ckpt metric: overall_accuracy (OA) or mIoU",
    )
    parser.add_argument(
        "--class-weight-multipliers",
        type=_parse_four_floats,
        default=(1.0, 1.0, 3.25, 1.15),
        metavar="C0,C1,C2,C3",
        help="extra factors on auto class weights (only if use_class_weights), order class 0..3",
    )
    parser.add_argument(
        "--infer-patch-size",
        type=int,
        default=256,
        help="整幅推理切块边长",
    )
    parser.add_argument(
        "--infer-stride",
        type=int,
        default=128,
        help="整幅推理滑窗步长；默认 128（与 patch 256 重叠）。设为 256 等同无重叠、更快",
    )
    parser.add_argument(
        "--infer-tta",
        action="store_true",
        help="整幅推理 TTA：每块做原图+水平翻转+垂直翻转三次前向并平均 logits（约 3× 推理耗时）",
    )
    parser.add_argument("--skip-train", action="store_true", help="only full-scene eval using existing checkpoint")
    args = parser.parse_args()

    image_path, raw_label = resolve_zhaoyuan_pair()
    out_root = BACKEND_ROOT / "results" / "cropclassification" / "youyi_high_accuracy"
    out_root.mkdir(parents=True, exist_ok=True)
    label_clean = prepare_four_class_label(raw_label, out_root / "label_classes_0_3.tif")
    device = "cuda" if torch.cuda.is_available() else "cpu"

    training_root = out_root / "training"
    ckpt = training_root / "best_crop_unet.pt"

    if not args.skip_train:
        print(
            f"[youyi_high_accuracy] training epochs={args.epochs} epoch_samples={args.epoch_samples} "
            f"monitor={args.checkpoint_monitor} device={device}",
            flush=True,
        )
        train_crop_unet(
            image_path,
            label_clean,
            training_root,
            device=device,
            epochs=args.epochs,
            batch_size=4,
            learning_rate=4e-4,
            weight_decay=1e-4,
            patch_size=128,
            patch_stride=32,
            epoch_samples=args.epoch_samples,
            sampler_strategy="weighted",
            loss_name="dice_focal",
            use_class_weights=True,
            class_weight_clip_min=0.2,
            class_weight_clip_max=6.0,
            validation_ratio=args.validation_ratio,
            min_foreground_fraction=args.min_foreground_fraction,
            min_valid_fraction=0.015,
            scheduler_factor=0.5,
            scheduler_patience=4,
            scheduler_min_lr=1e-6,
            early_stopping_patience=16,
            early_stopping_min_delta=3e-4,
            checkpoint_monitor=args.checkpoint_monitor,
            class_weight_multipliers=args.class_weight_multipliers,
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
            experiment_name="youyi_high_accuracy",
            random_seed=42,
        )

    if not ckpt.exists():
        raise SystemExit(f"missing checkpoint {ckpt}")

    fs = full_scene_accuracy(
        ckpt,
        image_path,
        label_clean,
        device,
        infer_patch_size=args.infer_patch_size,
        infer_stride=args.infer_stride,
        tta_flips=args.infer_tta,
    )
    summary_path = training_root / "training_summary.json"
    best_val_oa = None
    if summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        best_val_oa = float(summary.get("best_validation", {}).get("overall_accuracy", 0.0))

    payload = {
        "device": device,
        "image": str(image_path),
        "label_clean": str(label_clean),
        "checkpoint": str(ckpt),
        "best_val_overall_accuracy": best_val_oa,
        **fs,
    }
    (out_root / "high_accuracy_report.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
