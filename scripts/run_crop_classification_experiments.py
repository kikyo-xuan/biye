from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path
from typing import Any

import tifffile

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BACKEND_ROOT = PROJECT_ROOT / "backend"
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.core.store import JsonStore
from app.services.remote_sensing_tasks import (  # noqa: E402
    classification_area_rows,
    classification_metrics,
    infer_crop_unet,
    save_classification_png,
    train_crop_unet,
    write_rows_csv,
)
from app.services.task_engine import TaskEngine  # noqa: E402


EXPERIMENT_ROOT = BACKEND_ROOT / "results" / "cropclassification" / "experiment_suite_20260421_miou_upgrade"
IMAGE_PATH = BACKEND_ROOT / "data" / "customer_assets" / "zhaoyuan" / "肇源矢量数据-2019-标签-影像-矢量" / "a" / "与标签对应的影像-2019.tif"
LABEL_PATH = BACKEND_ROOT / "data" / "customer_assets" / "zhaoyuan" / "肇源矢量数据-2019-标签-影像-矢量" / "a" / "大豆玉米水稻_标签.tif"

COMMON_CONFIG: dict[str, Any] = {
    "device": "cpu",
    "epochs": 40,
    "batch_size": 4,
    "learning_rate": 5e-4,
    "weight_decay": 1e-4,
    "patch_size": 128,
    "patch_stride": 64,
    "epoch_samples": 384,
    "validation_ratio": 0.2,
    "min_foreground_fraction": 0.02,
    "min_valid_fraction": 0.02,
    "scheduler_factor": 0.5,
    "scheduler_patience": 3,
    "scheduler_min_lr": 1e-5,
    "early_stopping_patience": 8,
    "early_stopping_min_delta": 5e-4,
    "class_weight_clip_min": 0.25,
    "class_weight_clip_max": 4.0,
    "inference_patch_size": 256,
    "random_seed": 42,
}

EXPERIMENTS: list[dict[str, Any]] = [
    {
        "name": "baseline_plus_epochs",
        "description": "只增加完整训练流程、AdamW、scheduler 和 early stopping，保持普通交叉熵与均匀采样。",
        "params": {
            **COMMON_CONFIG,
            "loss_name": "cross_entropy",
            "use_class_weights": False,
            "sampler_strategy": "uniform",
            "augmentation": {"enabled": False},
        },
    },
    {
        "name": "plus_weighted_loss",
        "description": "在 baseline 基础上接入 DiceCELoss 和 class weights，采样仍保持均匀。",
        "params": {
            **COMMON_CONFIG,
            "loss_name": "dice_ce",
            "use_class_weights": True,
            "sampler_strategy": "uniform",
            "augmentation": {"enabled": False},
        },
    },
    {
        "name": "plus_balanced_sampler",
        "description": "在 weighted loss 基础上启用候选 patch 全图扫描 + 加权采样。",
        "params": {
            **COMMON_CONFIG,
            "loss_name": "dice_ce",
            "use_class_weights": True,
            "sampler_strategy": "weighted",
            "augmentation": {"enabled": False},
        },
    },
    {
        "name": "plus_augmentations",
        "description": "在 balanced sampler 基础上启用适合作物分割的几何增强与轻微亮度/噪声扰动。",
        "params": {
            **COMMON_CONFIG,
            "loss_name": "dice_ce",
            "use_class_weights": True,
            "sampler_strategy": "weighted",
            "augmentation": {
                "enabled": True,
                "horizontal_flip": True,
                "vertical_flip": True,
                "random_rotate_90": True,
                "shift_scale_rotate": True,
                "foreground_focus_crop": True,
                "brightness_jitter": True,
                "gaussian_noise": True,
            },
        },
    },
    {
        "name": "plus_focal_or_best_loss",
        "description": "在 augmentations 基础上改用 DiceFocalLoss，对比是否优于 DiceCE。",
        "params": {
            **COMMON_CONFIG,
            "loss_name": "dice_focal",
            "use_class_weights": True,
            "sampler_strategy": "weighted",
            "augmentation": {
                "enabled": True,
                "horizontal_flip": True,
                "vertical_flip": True,
                "random_rotate_90": True,
                "shift_scale_rotate": True,
                "foreground_focus_crop": True,
                "brightness_jitter": True,
                "gaussian_noise": True,
            },
        },
    },
]


def render_comparison_markdown(rows: list[dict[str, Any]]) -> str:
    headers = [
        "experiment",
        "OA",
        "mIoU",
        "IoU_background",
        "IoU_soybean",
        "IoU_rice",
        "IoU_corn",
        "val_mIoU",
        "best_epoch",
    ]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in rows:
        lines.append(
            "| "
            + " | ".join(
                [
                    str(row["experiment"]),
                    str(row["OA"]),
                    str(row["mIoU"]),
                    str(row["IoU_background"]),
                    str(row["IoU_soybean"]),
                    str(row["IoU_rice"]),
                    str(row["IoU_corn"]),
                    str(row["val_mIoU"]),
                    str(row["best_epoch"]),
                ]
            )
            + " |"
        )
    return "\n".join(lines) + "\n"


def run_single_experiment(name: str, description: str, params: dict[str, Any]) -> dict[str, Any]:
    experiment_root = EXPERIMENT_ROOT / name
    shutil.rmtree(experiment_root, ignore_errors=True)
    training_root = experiment_root / "training"
    inference_root = experiment_root / "inference"
    training_root.mkdir(parents=True, exist_ok=True)
    inference_root.mkdir(parents=True, exist_ok=True)

    run_params = {**params, "experiment_name": name}
    artifacts = train_crop_unet(
        IMAGE_PATH,
        LABEL_PATH,
        training_root,
        **{key: value for key, value in run_params.items() if key != "inference_patch_size"},
    )
    outputs = infer_crop_unet(
        artifacts.checkpoint_path,
        IMAGE_PATH,
        inference_root,
        device=str(params.get("device", "cpu")),
        patch_size=int(params.get("inference_patch_size", 256)),
    )

    prediction = tifffile.imread(outputs["classification_map"]).astype("uint8")
    truth = tifffile.imread(LABEL_PATH).astype("uint8")
    metrics = classification_metrics(prediction, truth)
    area_rows = classification_area_rows(prediction)
    area_csv = write_rows_csv(area_rows, inference_root / "area_table.csv")
    label_preview = inference_root / "label_truth_visualization.png"
    save_classification_png(truth, label_preview)

    summary = json.loads(artifacts.summary_path.read_text(encoding="utf-8"))
    experiment_summary = {
        "name": name,
        "description": description,
        "params": run_params,
        "training_summary": summary,
        "inference_metrics": metrics,
        "area_rows": area_rows,
        "artifacts": {
            "checkpoint_path": str(artifacts.checkpoint_path),
            "training_curve_path": str(artifacts.loss_curve_path),
            "training_summary_path": str(artifacts.summary_path),
            "config_path": str(artifacts.config_path),
            "classification_map": str(outputs["classification_map"]),
            "source_preview": str(outputs["source_preview"]),
            "prediction_preview": str(outputs["visualization"]),
            "overlay_preview": str(outputs["overlay"]),
            "label_preview": str(label_preview),
            "area_csv": str(area_csv),
        },
    }
    summary_path = experiment_root / "experiment_summary.json"
    summary_path.write_text(json.dumps(experiment_summary, ensure_ascii=False, indent=2), encoding="utf-8")

    return {
        "experiment": name,
        "description": description,
        "task_params": run_params,
        "OA": metrics["overall_accuracy"],
        "mIoU": metrics["mIoU"],
        "IoU_background": metrics["class_iou"]["background"],
        "IoU_soybean": metrics["class_iou"]["soybean"],
        "IoU_rice": metrics["class_iou"]["rice"],
        "IoU_corn": metrics["class_iou"]["corn"],
        "val_OA": summary["best_validation"]["overall_accuracy"],
        "val_mIoU": summary["best_validation"]["mIoU"],
        "val_IoU_background": summary["best_validation"]["class_iou"]["background"],
        "val_IoU_soybean": summary["best_validation"]["class_iou"]["soybean"],
        "val_IoU_rice": summary["best_validation"]["class_iou"]["rice"],
        "val_IoU_corn": summary["best_validation"]["class_iou"]["corn"],
        "best_epoch": summary["best_epoch"],
        "completed_epochs": summary["completed_epochs"],
        "stop_reason": summary["stop_reason"],
        "confusion_matrix": metrics["confusion_matrix"],
        "checkpoint_path": str(artifacts.checkpoint_path),
        "training_curve_path": str(artifacts.loss_curve_path),
        "training_summary_path": str(artifacts.summary_path),
        "prediction_preview": str(outputs["visualization"]),
        "source_preview": str(outputs["source_preview"]),
        "overlay_preview": str(outputs["overlay"]),
        "label_preview": str(label_preview),
        "summary_path": str(summary_path),
        "core_hyperparams": {
            "optimizer": summary["optimizer"],
            "loss": summary["loss"],
            "loss_name": run_params["loss_name"],
            "use_class_weights": run_params["use_class_weights"],
            "sampler_strategy": summary["sampler_strategy"],
            "batch_size": summary["batch_size"],
            "epochs": summary["epochs"],
            "epoch_samples": summary["epoch_samples"],
            "class_weights": summary["class_weights"],
            "augmentation": summary["augmentation"],
        },
    }


def create_best_task(best_row: dict[str, Any]) -> dict[str, Any]:
    store = JsonStore(BACKEND_ROOT / "data" / "state.db", BACKEND_ROOT / "data" / "users.json", BACKEND_ROOT / "uploads")
    engine = TaskEngine(store)
    engine.bootstrap_demo_uploads()
    params = {
        **best_row["task_params"],
        "experiment_name": f"production_best_{best_row['experiment']}",
        "device_preference": "cpu",
    }
    task = store.create_task(
        {
            "model_family": "CropClassification",
            "task_type": "作物分类",
            "dataset_id": "upload-zhaoyuan-crop-eval",
            "model_version_id": "unet-crop-v1",
            "params": params,
        },
        owner_username="analyst",
    )
    engine._run(task["id"])
    return store.get_task(task["id"]) or task


def main() -> None:
    if not IMAGE_PATH.exists() or not LABEL_PATH.exists():
        raise FileNotFoundError("未找到肇源影像或标签，无法执行对照实验。")

    EXPERIMENT_ROOT.mkdir(parents=True, exist_ok=True)
    comparison_rows: list[dict[str, Any]] = []
    for experiment in EXPERIMENTS:
        result = run_single_experiment(experiment["name"], experiment["description"], experiment["params"])
        comparison_rows.append(result)
        print(json.dumps({"experiment": result["experiment"], "mIoU": result["mIoU"], "val_mIoU": result["val_mIoU"]}, ensure_ascii=False))

    best_row = max(
        comparison_rows,
        key=lambda item: (
            float(item["val_mIoU"]),
            float(item["mIoU"]),
            float(item["IoU_rice"]),
            float(item["IoU_corn"]),
        ),
    )
    best_task = create_best_task(best_row)

    comparison_csv_path = EXPERIMENT_ROOT / "comparison.csv"
    comparison_json_path = EXPERIMENT_ROOT / "comparison.json"
    comparison_md_path = EXPERIMENT_ROOT / "comparison.md"
    best_summary_path = EXPERIMENT_ROOT / "best_experiment.json"
    write_rows_csv(comparison_rows, comparison_csv_path)
    comparison_json_path.write_text(json.dumps(comparison_rows, ensure_ascii=False, indent=2), encoding="utf-8")
    comparison_md_path.write_text(render_comparison_markdown(comparison_rows), encoding="utf-8")
    best_summary_path.write_text(
        json.dumps(
            {
                "best_experiment": best_row,
                "best_task_id": best_task["id"],
                "best_task_status": best_task.get("status"),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(
        json.dumps(
            {
                "experiment_root": str(EXPERIMENT_ROOT),
                "best_experiment": best_row["experiment"],
                "best_task_id": best_task["id"],
                "best_task_status": best_task.get("status"),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
