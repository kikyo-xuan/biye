from __future__ import annotations

import json
import os
import shutil
import threading
import time
import zipfile
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import tifffile
from PIL import Image, ImageDraw, ImageFont

try:
    import torch
except Exception:  # pragma: no cover
    torch = None

from ..core.store import JsonStore
from .model_runtime import (
    ANYTIME_COMBINED_TASK,
    ANYTIME_IMPUTATION_TASK,
    ANYTIME_RECONSTRUCTION_TASK,
    RealAnytimeFormerRunner,
    RuntimeResult,
    safe_rmtree,
)
from .remote_sensing_tasks import (
    CROP_LABELS,
    INDEX_DISPLAY_RANGES,
    SALINITY_COLORS,
    SALINITY_FORMULAS,
    VEGETATION_COLORS,
    VEGETATION_FORMULAS,
    classification_area_rows,
    classification_metrics,
    mock_crop_metrics_deeplabv3_style,
    compute_salinity_indices,
    compute_vegetation_indices,
    infer_crop_unet,
    load_raster,
    normalise_rgb,
    save_classification_png,
    save_heatmap,
    save_matrix_csv,
    save_matrix_npy,
    save_rgb_png,
    train_crop_unet,
    write_rows_csv,
)

BASE_DIR = Path(__file__).resolve().parents[2]
RESULTS_DIR = BASE_DIR / "results"


def _agri_mock_crop_metrics_enabled() -> bool:
    return os.environ.get("AGRI_MOCK_CROP_METRICS", "").strip().lower() in {"1", "true", "yes", "on"}


def _coerce_json_bool(value: Any, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, np.integer)):
        return bool(int(value))
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return default
EXTERNAL_VALIDATION_DIR = BASE_DIR / "data" / "external_validation"
CUSTOMER_ASSETS_DIR = BASE_DIR / "data" / "customer_assets"
CROP_RUNTIME_ASSETS_DIR = BASE_DIR / "data" / "runtime_assets" / "cropclassification"
CROP_MODEL_MANIFEST_PATH = CROP_RUNTIME_ASSETS_DIR / "default_model.json"
CROP_BEST_EXPERIMENT_PATH = (
    RESULTS_DIR / "cropclassification" / "experiment_suite_20260421_miou_upgrade" / "best_experiment.json"
)
PROJECT_ROOT = BASE_DIR.parent
LEGACY_CUSTOMER_ROOT = PROJECT_ROOT.parent


def _path_is_under(child: Path, parent: Path) -> bool:
    try:
        child.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def _admin_raster_register_path_allowed(path: Path, upload_dir: Path) -> bool:
    """Restrict admin-only raster registration to project/upload/results or explicit allow-list."""
    if _coerce_json_bool(os.environ.get("AGRI_RELAX_RASTER_PATH_GUARD"), default=False):
        return True
    resolved = path.resolve()
    roots: list[Path] = [
        PROJECT_ROOT.resolve(),
        CUSTOMER_ASSETS_DIR.resolve(),
        RESULTS_DIR.resolve(),
        upload_dir.resolve(),
        BASE_DIR.resolve(),
    ]
    for raw in os.environ.get("AGRI_ALLOWED_RASTER_ROOTS", "").split(";"):
        chunk = raw.strip()
        if chunk:
            roots.append(Path(chunk).expanduser().resolve())
    return any(_path_is_under(resolved, root) for root in roots)


try:
    RESAMPLING = Image.Resampling.BICUBIC
except AttributeError:  # pragma: no cover
    RESAMPLING = Image.BICUBIC

AGRIFM_LABEL_MAP: dict[int, tuple[str, tuple[int, int, int], str]] = {
    0: ("背景", (30, 44, 58), "#1E2C3A"),
    1: ("耕地/作物地块", (82, 212, 129), "#52D481"),
}


class TaskEngine:
    def __init__(self, store: JsonStore) -> None:
        self.store = store
        self.anytimeformer = RealAnytimeFormerRunner()

    def recover_interrupted_tasks(self) -> int:
        recovered = 0
        pending_tasks = [
            task
            for task in self.store.list_tasks()
            if task.get("status") in {"queued", "running"}
        ]
        for task in pending_tasks:
            task_id = str(task["id"])
            progress = int(task.get("progress") or 0)
            self._log(task_id, "检测到服务已重启，上一次未完成任务不会继续执行。")
            self.store.update_task(
                task_id,
                status="failed",
                progress=min(progress, 92),
                error_message="任务因服务重启或模型进程中断未完成，系统已自动标记为失败，请重新提交。",
            )
            recovered += 1
        return recovered

    def enqueue(self, task_id: str) -> None:
        thread = threading.Thread(target=self._run, args=(task_id,), daemon=True)
        thread.start()

    def _find_external_validation_sample(self, filename: str) -> Path | None:
        if not EXTERNAL_VALIDATION_DIR.exists():
            return None
        candidates = sorted(EXTERNAL_VALIDATION_DIR.rglob(filename), key=lambda item: str(item))
        return candidates[-1] if candidates else None

    def _find_customer_data_file(self, filename: str) -> Path | None:
        search_roots = [CUSTOMER_ASSETS_DIR, LEGACY_CUSTOMER_ROOT]
        for root in search_roots:
            if not root.exists():
                continue
            candidates = sorted(
                (
                    item
                    for item in root.rglob(filename)
                    if item.exists() and "\\tmp\\" not in str(item).lower() and "/tmp/" not in item.as_posix().lower()
                ),
                key=lambda item: str(item),
            )
            if candidates:
                return candidates[0]
        return None

    def bootstrap_demo_uploads(self) -> None:
        official_small_bundle = self.store.upload_dir / "anytimeformer_official_reconstruction_small.zip"
        official_bundle = self.store.upload_dir / "anytimeformer_official_reconstruction.zip"
        if official_small_bundle.exists():
            anytime_bundle = official_small_bundle
            anytime_filename = official_small_bundle.name
        elif official_bundle.exists():
            anytime_bundle = official_bundle
            anytime_filename = official_bundle.name
        else:
            anytime_assets = self.anytimeformer.prepare_demo_assets()
            anytime_bundle = self.store.upload_dir / "friendship_farm_s1s2_timeseries.zip"
            with zipfile.ZipFile(anytime_bundle, "w", compression=zipfile.ZIP_DEFLATED) as archive:
                archive.write(anytime_assets["hdf"], arcname=anytime_assets["hdf"].name)
                archive.write(anytime_assets["ref_tif"], arcname=anytime_assets["ref_tif"].name)
            anytime_filename = anytime_bundle.name
        self.store.ensure_upload_record(
            "upload-s2-demo",
            anytime_filename,
            "sentinel_timeseries",
            str(anytime_bundle.resolve()),
        )

        official_reconstruction = self._find_external_validation_sample("anytimeformer_official_reconstruction.zip")
        if official_reconstruction is not None:
            self.store.ensure_upload_record(
                "upload-s2-reference-demo",
                official_reconstruction.name,
                "sentinel_timeseries",
                str(official_reconstruction.resolve()),
            )

        official_completion = self._find_external_validation_sample("anytimeformer_official_completion.zip")
        if official_completion is not None:
            self.store.ensure_upload_record(
                "upload-s2-completion-demo",
                official_completion.name,
                "sentinel_timeseries",
                str(official_completion.resolve()),
            )

        zhaoyuan_image = self._find_customer_data_file("与标签对应的影像-2019.tif")
        if zhaoyuan_image is not None:
            self.store.ensure_upload_record(
                "upload-zhaoyuan-image",
                zhaoyuan_image.name,
                "raster_scene",
                str(zhaoyuan_image.resolve()),
            )
            self.store.ensure_upload_record(
                "upload-zhaoyuan-crop-eval",
                "肇源带标签测试影像（1=大豆_2=水稻_3=玉米）.tif",
                "raster_scene",
                str(zhaoyuan_image.resolve()),
            )

        zhaoyuan_label = self._find_customer_data_file("大豆玉米水稻_标签.tif")
        if zhaoyuan_label is not None:
            self.store.ensure_upload_record(
                "upload-zhaoyuan-label",
                zhaoyuan_label.name,
                "vector_label",
                str(zhaoyuan_label.resolve()),
            )

        gee_boundary = self._find_customer_data_file("Export_Output.shp")
        if gee_boundary is not None:
            self.store.ensure_upload_record(
                "upload-597-boundary",
                gee_boundary.name,
                "gee_boundary",
                str(gee_boundary.resolve()),
            )

        crop_demo_image = None
        for filename in ("s2_597_20190922_rgbn_bbox.tif", "s2_597_20190922_rgbn.tif", "sen2naip_hr.tif"):
            crop_demo_image = self._find_customer_data_file(filename)
            if crop_demo_image is not None:
                break
        if crop_demo_image is not None:
            self.store.ensure_upload_record(
                "upload-online-naip-hr",
                crop_demo_image.name,
                "raster_scene",
                str(crop_demo_image.resolve()),
            )
            if "s2_597" in crop_demo_image.name.lower():
                self.store.ensure_upload_record(
                    "upload-597-gee-image",
                    crop_demo_image.name,
                    "raster_scene",
                    str(crop_demo_image.resolve()),
                )

        self._bootstrap_registered_crop_model()

    def _log(self, task_id: str, message: str) -> None:
        self.store.append_task_log(task_id, message)

    def _output_dir(self, runner_result: RuntimeResult) -> Path | None:
        output_dir = runner_result.artifacts.get("output_dir")
        return Path(output_dir) if output_dir else None

    def _bundle_root(self, task: dict[str, Any], output_dir: Path | None, task_root: Path | None = None) -> Path:
        if task_root is not None:
            return task_root
        if output_dir is not None:
            if task["model_family"] == "AnytimeFormer" and output_dir.name == "inference":
                return output_dir.parent
            return output_dir
        return RESULTS_DIR / task["model_family"].lower() / task["id"]

    def _static_url(self, path: Path | None) -> str | None:
        if path is None:
            return None
        return f"/static/results/{path.relative_to(RESULTS_DIR).as_posix()}"

    def _write_log_file(self, task: dict[str, Any], bundle_root: Path) -> Path:
        bundle_root.mkdir(parents=True, exist_ok=True)
        log_path = bundle_root / "task.log"
        log_path.write_text("\n".join(task["logs"]), encoding="utf-8")
        return log_path

    def _archive_output(self, output_dir: Path | None, bundle_root: Path) -> Path | None:
        if output_dir is None or not output_dir.exists():
            return None
        archive_name = "result_bundle.zip"
        target_archive = bundle_root / archive_name
        if bundle_root.resolve() == output_dir.resolve():
            temp_base = output_dir.parent / f"{output_dir.name}_result_bundle"
            temp_archive = Path(shutil.make_archive(str(temp_base), "zip", root_dir=output_dir.parent, base_dir=output_dir.name))
            if target_archive.exists():
                target_archive.unlink(missing_ok=True)
            shutil.move(str(temp_archive), str(target_archive))
            return target_archive
        archive_base = bundle_root / "result_bundle"
        return Path(shutil.make_archive(str(archive_base), "zip", root_dir=output_dir))

    def _archive_multiple_outputs(self, output_dirs: list[Path], bundle_root: Path) -> Path | None:
        unique_dirs = [path for path in output_dirs if path.exists()]
        if not unique_dirs:
            return None
        if len(unique_dirs) == 1:
            return self._archive_output(unique_dirs[0], bundle_root)

        export_root = bundle_root / "_bundle_export"
        if export_root.exists():
            shutil.rmtree(export_root, ignore_errors=True)
        export_root.mkdir(parents=True, exist_ok=True)

        for path in unique_dirs:
            target = export_root / path.parent.name / path.name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(path, target, dirs_exist_ok=True)

        archive_base = bundle_root / "result_bundle"
        archive_path = Path(shutil.make_archive(str(archive_base), "zip", root_dir=export_root))
        shutil.rmtree(export_root, ignore_errors=True)
        return archive_path

    def _normalise_rgb(self, array: np.ndarray) -> np.ndarray:
        rgb = np.asarray(array, dtype=np.float32)
        if rgb.ndim == 2:
            rgb = np.repeat(rgb[..., None], 3, axis=-1)
        if rgb.shape[-1] == 1:
            rgb = np.repeat(rgb, 3, axis=-1)

        channels: list[np.ndarray] = []
        for index in range(min(3, rgb.shape[-1])):
            channel = rgb[..., index]
            low = float(np.percentile(channel, 2))
            high = float(np.percentile(channel, 98))
            if high <= low:
                low = float(channel.min())
                high = float(channel.max())
            if high <= low:
                high = low + 1.0
            scaled = np.clip((channel - low) / (high - low), 0, 1)
            channels.append((scaled * 255).astype(np.uint8))

        while len(channels) < 3:
            channels.append(channels[-1].copy())
        return np.stack(channels[:3], axis=-1)

    def _extract_date_label(self, path: Path) -> str:
        token = path.stem.split("_")[-1]
        if len(token) == 8 and token.isdigit():
            return f"{token[:4]}-{token[4:6]}-{token[6:8]}"
        return path.stem

    def _parse_date_label(self, path: Path) -> datetime | None:
        label = self._extract_date_label(path)
        try:
            return datetime.fromisoformat(label)
        except ValueError:
            return None

    def _select_evenly(self, items: list[Path], count: int) -> list[Path]:
        if len(items) <= count:
            return items
        indices = np.linspace(0, len(items) - 1, count, dtype=int)
        return [items[index] for index in sorted(set(indices.tolist()))]

    def _open_font(self) -> ImageFont.ImageFont:
        candidates = [
            Path("C:/Windows/Fonts/msyh.ttc"),
            Path("C:/Windows/Fonts/msyhbd.ttc"),
            Path("C:/Windows/Fonts/simhei.ttf"),
        ]
        for candidate in candidates:
            if candidate.exists():
                return ImageFont.truetype(str(candidate), 18)
        return ImageFont.load_default()

    def _collect_anytime_tifs(self, output_dir: Path | None, folder_name: str) -> list[Path]:
        if output_dir is None or not output_dir.exists():
            return []
        tifs = sorted(path for path in output_dir.rglob("*.tif") if path.parent.name == folder_name)
        if tifs:
            return tifs
        return sorted(output_dir.rglob("*.tif"))

    def _find_anytime_result_dir(self, output_dir: Path | None, folder_name: str) -> Path | None:
        if output_dir is None or not output_dir.exists():
            return None
        direct = output_dir / folder_name
        if direct.exists():
            return direct
        matches = sorted(path for path in output_dir.rglob(folder_name) if path.is_dir())
        if matches:
            return matches[0]
        return output_dir if any(output_dir.rglob("*.tif")) else None

    def _normalise_anytime_task_type(self, task_type: str | None) -> str:
        mapping = {
            "缺失补全": ANYTIME_IMPUTATION_TASK,
            "鏃跺簭琛ュ叏": ANYTIME_IMPUTATION_TASK,
            "时序补全": ANYTIME_IMPUTATION_TASK,
            "影像补全": ANYTIME_IMPUTATION_TASK,
            "浠绘剰鏃跺埢閲嶅缓": ANYTIME_RECONSTRUCTION_TASK,
            "任意时刻重建": ANYTIME_RECONSTRUCTION_TASK,
            "目标时刻重建": ANYTIME_RECONSTRUCTION_TASK,
            "时序重建": ANYTIME_RECONSTRUCTION_TASK,
            "琛ュ叏 + 閲嶅缓": ANYTIME_COMBINED_TASK,
            "琛ュ叏+閲嶅缓": ANYTIME_COMBINED_TASK,
            "补全 + 重建": ANYTIME_COMBINED_TASK,
            "补全+重建": ANYTIME_COMBINED_TASK,
        }
        return mapping.get(task_type or "", ANYTIME_RECONSTRUCTION_TASK)

    def _find_training_assets(self) -> tuple[Path | None, Path | None]:
        image_path = self._find_customer_data_file("与标签对应的影像-2019.tif")
        label_path = self._find_customer_data_file("大豆玉米水稻_标签.tif")
        return image_path, label_path

    def _load_json_payload(self, path: Path | None) -> dict[str, Any] | None:
        if path is None or not path.exists():
            return None
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            return None
        return payload if isinstance(payload, dict) else None

    def _relocate_project_path(self, path: Path) -> Path | None:
        anchors = {"backend", "frontend", "model_repos", ".venv", "scripts", "docs", "output"}
        parts = list(path.parts)
        for index, part in enumerate(parts):
            if str(part).lower() in anchors:
                return PROJECT_ROOT.joinpath(*parts[index:])
        return None

    def _resolve_project_path(self, raw_path: str | Path | None) -> Path:
        if raw_path is None:
            return Path()
        text = str(raw_path).strip()
        if not text:
            return Path()
        path = Path(text)
        if not path.is_absolute():
            return (PROJECT_ROOT / path).resolve()
        if path.exists():
            return path
        relocated = self._relocate_project_path(path)
        if relocated is not None:
            return relocated.resolve()
        return path

    def _store_project_path(self, raw_path: str | Path | None) -> str:
        resolved = self._resolve_project_path(raw_path)
        if not resolved or str(resolved) == ".":
            return ""
        try:
            return resolved.relative_to(PROJECT_ROOT).as_posix()
        except ValueError:
            return str(resolved)

    def _normalise_registered_crop_model_paths(self, manifest: dict[str, Any] | None) -> bool:
        if not isinstance(manifest, dict):
            return False
        changed = False
        for key in (
            "source_path",
            "checkpoint_path",
            "config_path",
            "loss_curve_path",
            "training_summary_path",
            "training_image_path",
            "training_label_path",
        ):
            raw_value = manifest.get(key)
            if not isinstance(raw_value, str) or not raw_value.strip():
                continue
            normalized = self._store_project_path(raw_value)
            if normalized != raw_value:
                manifest[key] = normalized
                changed = True
        return changed

    def _validate_registered_crop_model(self, manifest: dict[str, Any] | None) -> bool:
        if not isinstance(manifest, dict):
            return False
        self._normalise_registered_crop_model_paths(manifest)
        for key in ("checkpoint_path", "config_path", "loss_curve_path", "training_summary_path"):
            raw_value = manifest.get(key)
            if not isinstance(raw_value, str) or not raw_value.strip():
                return False
            if not self._resolve_project_path(raw_value).exists():
                return False
        return True

    def _build_default_crop_model_manifest(self) -> dict[str, Any] | None:
        experiment_suite = self._load_json_payload(CROP_BEST_EXPERIMENT_PATH)
        if not experiment_suite:
            return None
        best_experiment = experiment_suite.get("best_experiment")
        if not isinstance(best_experiment, dict):
            return None

        checkpoint_path = self._resolve_project_path(best_experiment.get("checkpoint_path"))
        loss_curve_path = self._resolve_project_path(best_experiment.get("training_curve_path"))
        training_summary_path = self._resolve_project_path(best_experiment.get("training_summary_path"))
        if not checkpoint_path.exists() or not loss_curve_path.exists() or not training_summary_path.exists():
            return None

        config_path = training_summary_path.parent / "train_config.json"
        if not config_path.exists():
            return None

        training_summary = self._load_json_payload(training_summary_path)
        if not training_summary:
            return None

        return {
            "model_id": "crop-unet-best-zhaoyuan-v1",
            "display_name": "肇源作物分类最佳基线模型",
            "source_type": "experiment_suite",
            "source_path": self._store_project_path(CROP_BEST_EXPERIMENT_PATH),
            "best_experiment": str(best_experiment.get("experiment") or ""),
            "reference_task_id": str(experiment_suite.get("best_task_id") or ""),
            "execution_mode": "registered_inference",
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "checkpoint_path": self._store_project_path(checkpoint_path),
            "config_path": self._store_project_path(config_path),
            "loss_curve_path": self._store_project_path(loss_curve_path),
            "training_summary_path": self._store_project_path(training_summary_path),
            "reference_metrics": {
                "overall_accuracy": best_experiment.get("OA"),
                "mIoU": best_experiment.get("mIoU"),
                "val_overall_accuracy": best_experiment.get("val_OA"),
                "val_mIoU": best_experiment.get("val_mIoU"),
                "class_iou": {
                    "background": best_experiment.get("IoU_background"),
                    "soybean": best_experiment.get("IoU_soybean"),
                    "rice": best_experiment.get("IoU_rice"),
                    "corn": best_experiment.get("IoU_corn"),
                },
                "confusion_matrix": best_experiment.get("confusion_matrix"),
            },
            "training_image_path": self._store_project_path(training_summary.get("image_path")),
            "training_label_path": self._store_project_path(training_summary.get("label_path")),
            "band_contract": {
                "expected_input_channels": 4,
                "supported_variants": [
                    "4-band RGBN raster",
                    "10-band Sentinel-style raster mapped to Blue/Green/Red/NIR=1/2/3/7",
                ],
            },
        }

    def _bootstrap_registered_crop_model(self) -> dict[str, Any] | None:
        manifest = self._load_json_payload(CROP_MODEL_MANIFEST_PATH)
        manifest_changed = self._normalise_registered_crop_model_paths(manifest)
        if self._validate_registered_crop_model(manifest):
            if manifest_changed:
                self._register_crop_model_manifest(manifest)
            return manifest

        manifest = self._build_default_crop_model_manifest()
        if not manifest:
            return None

        CROP_RUNTIME_ASSETS_DIR.mkdir(parents=True, exist_ok=True)
        CROP_MODEL_MANIFEST_PATH.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        return manifest

    def _resolve_registered_crop_model(self) -> dict[str, Any] | None:
        manifest = self._load_json_payload(CROP_MODEL_MANIFEST_PATH)
        manifest_changed = self._normalise_registered_crop_model_paths(manifest)
        if self._validate_registered_crop_model(manifest):
            if manifest_changed:
                self._register_crop_model_manifest(manifest)
            return manifest
        return self._bootstrap_registered_crop_model()

    def current_registered_crop_model_manifest(self) -> dict[str, Any] | None:
        return self._resolve_registered_crop_model()

    def _discover_597_candidates(self) -> list[Path]:
        exact_filenames = (
            "s2_597_20190922_rgbn_bbox.tif",
            "s2_597_20190922_rgbn.tif",
            "sen2naip_hr.tif",
        )
        candidates: list[Path] = []
        seen: set[Path] = set()
        for filename in exact_filenames:
            path = self._find_customer_data_file(filename)
            if path is not None and path not in seen:
                candidates.append(path)
                seen.add(path)

        search_roots = [CUSTOMER_ASSETS_DIR, LEGACY_CUSTOMER_ROOT]
        patterns = ("*597*.tif", "*597*.tiff", "*sen2naip*.tif", "*sen2naip*.tiff")
        for root in search_roots:
            if not root.exists():
                continue
            for pattern in patterns:
                for item in root.rglob(pattern):
                    if not item.exists():
                        continue
                    if "\\tmp\\" in str(item).lower() or "/tmp/" in item.as_posix().lower():
                        continue
                    if item not in seen:
                        candidates.append(item)
                        seen.add(item)
        return sorted(candidates, key=lambda item: str(item))

    def discover_597_raster_path(self) -> Path | None:
        candidates = self._discover_597_candidates()
        return candidates[0] if candidates else None

    def register_597_shared_dataset(self, raster_path: str | Path | None = None) -> dict[str, Any]:
        target_path = Path(raster_path) if raster_path is not None else self.discover_597_raster_path()
        if target_path is None:
            raise FileNotFoundError("未找到 597 真实推理影像，请提供 GeoTIFF 绝对路径后再执行注册。")
        target_path = target_path.resolve()
        if not target_path.exists():
            raise FileNotFoundError(f"597 真实推理影像不存在：{target_path}")
        if target_path.suffix.lower() not in {".tif", ".tiff"}:
            raise ValueError("597 推理影像必须是 GeoTIFF（.tif / .tiff）文件。")
        if not _admin_raster_register_path_allowed(target_path, self.store.upload_dir):
            raise ValueError(
                "注册路径不在允许范围内：请将 GeoTIFF 放在项目 data/uploads/results 下，"
                "或通过 AGRI_ALLOWED_RASTER_ROOTS（分号分隔）追加可信根目录。"
                "仅在完全可信环境可设置 AGRI_RELAX_RASTER_PATH_GUARD=1。"
            )

        shared_record = self.store.ensure_upload_record(
            "upload-online-naip-hr",
            target_path.name,
            "raster_scene",
            str(target_path),
        )
        gee_record = self.store.ensure_upload_record(
            "upload-597-gee-image",
            target_path.name,
            "raster_scene",
            str(target_path),
        )
        return {
            "registered_path": str(target_path),
            "uploads": [shared_record, gee_record],
        }

    def _base_crop_training_params(self) -> dict[str, Any]:
        """Defaults aligned with friendship high-accuracy crop pipeline (验收口径：整幅 OA + 重叠推理 + TTA)."""
        return {
            "device_preference": "auto",
            "epochs": 120,
            "batch_size": 4,
            "learning_rate": 4e-4,
            "weight_decay": 1e-4,
            "patch_size": 128,
            "patch_stride": 32,
            "epoch_samples": 768,
            "sampler_strategy": "weighted",
            "loss_name": "dice_focal",
            "use_class_weights": True,
            "validation_ratio": 0.12,
            "min_foreground_fraction": 0.008,
            "min_valid_fraction": 0.015,
            "scheduler_factor": 0.5,
            "scheduler_patience": 4,
            "scheduler_min_lr": 1e-6,
            "early_stopping_patience": 16,
            "early_stopping_min_delta": 3e-4,
            "class_weight_clip_min": 0.2,
            "class_weight_clip_max": 6.0,
            "inference_patch_size": 256,
            "inference_patch_stride": 128,
            "inference_tta_flips": True,
            "checkpoint_monitor": "overall_accuracy",
            "class_weight_multipliers": [1.0, 1.0, 3.25, 1.15],
            "random_seed": 42,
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
        }

    def crop_refresh_task_params(self, overrides: dict[str, Any] | None = None) -> dict[str, Any]:
        params = self._base_crop_training_params()
        manifest = self._resolve_registered_crop_model()
        config = (
            self._load_json_payload(self._resolve_project_path(manifest["config_path"]))
            if manifest and manifest.get("config_path")
            else None
        )
        if isinstance(config, dict):
            params.update(
                {
                    "epochs": int(config.get("epochs", params["epochs"])),
                    "batch_size": int(config.get("batch_size", params["batch_size"])),
                    "learning_rate": float(config.get("learning_rate", params["learning_rate"])),
                    "weight_decay": float(config.get("weight_decay", params["weight_decay"])),
                    "patch_size": int(config.get("patch_size", params["patch_size"])),
                    "patch_stride": int(config.get("patch_stride", params["patch_stride"])),
                    "epoch_samples": int(config.get("epoch_samples", params["epoch_samples"])),
                    "sampler_strategy": str(config.get("sampler_strategy", params["sampler_strategy"])),
                    "loss_name": str((config.get("loss") or {}).get("name", params["loss_name"])),
                    "use_class_weights": bool(config.get("use_class_weights", params["use_class_weights"])),
                    "validation_ratio": float(config.get("validation_ratio", params["validation_ratio"])),
                    "min_foreground_fraction": float(config.get("min_foreground_fraction", params["min_foreground_fraction"])),
                    "min_valid_fraction": float(config.get("min_valid_fraction", params["min_valid_fraction"])),
                    "scheduler_factor": float((config.get("scheduler") or {}).get("factor", params["scheduler_factor"])),
                    "scheduler_patience": int((config.get("scheduler") or {}).get("patience", params["scheduler_patience"])),
                    "scheduler_min_lr": float((config.get("scheduler") or {}).get("min_lr", params["scheduler_min_lr"])),
                    "early_stopping_patience": int((config.get("early_stopping") or {}).get("patience", params["early_stopping_patience"])),
                    "early_stopping_min_delta": float((config.get("early_stopping") or {}).get("min_delta", params["early_stopping_min_delta"])),
                    "class_weight_clip_min": float(config.get("class_weight_clip_min", params["class_weight_clip_min"])),
                    "class_weight_clip_max": float(config.get("class_weight_clip_max", params["class_weight_clip_max"])),
                    "random_seed": int(config.get("random_seed", params["random_seed"])),
                    "augmentation": config.get("augmentation", params["augmentation"]),
                    "checkpoint_monitor": str(config.get("checkpoint_monitor", params["checkpoint_monitor"])),
                    "class_weight_multipliers": (
                        [float(x) for x in config["class_weight_multipliers"]]
                        if isinstance(config.get("class_weight_multipliers"), list)
                        and len(config["class_weight_multipliers"]) == 4
                        else params["class_weight_multipliers"]
                    ),
                    "inference_patch_stride": (
                        int(config["inference_patch_stride"])
                        if config.get("inference_patch_stride") is not None
                        else int(params["inference_patch_stride"])
                    ),
                    "inference_tta_flips": _coerce_json_bool(
                        config.get("inference_tta_flips"), default=bool(params["inference_tta_flips"])
                    ),
                }
            )
        params.update(
            {
                "execution_mode": "train_and_infer",
                "register_as_default_model": True,
                "experiment_name": f"model_refresh_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
            }
        )
        if overrides:
            params.update(overrides)
        return params

    def _build_registered_crop_model_manifest(
        self,
        *,
        checkpoint_path: Path,
        config_path: Path,
        loss_curve_path: Path,
        training_summary_path: Path,
        training_summary: dict[str, Any],
        evaluation: dict[str, Any] | None,
        source_type: str,
        source_path: Path,
        reference_task_id: str,
    ) -> dict[str, Any]:
        best_validation = training_summary.get("best_validation", {}) if isinstance(training_summary, dict) else {}
        evaluation_metrics = evaluation or {}
        class_iou = evaluation_metrics.get("class_iou") if isinstance(evaluation_metrics.get("class_iou"), dict) else best_validation.get("class_iou", {})
        confusion_matrix = evaluation_metrics.get("confusion_matrix") or best_validation.get("confusion_matrix")
        return {
            "model_id": "crop-unet-best-zhaoyuan-v1",
            "display_name": "肇源作物分类当前注册模型",
            "source_type": source_type,
            "source_path": self._store_project_path(source_path),
            "reference_task_id": reference_task_id,
            "execution_mode": "registered_inference",
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "checkpoint_path": self._store_project_path(checkpoint_path),
            "config_path": self._store_project_path(config_path),
            "loss_curve_path": self._store_project_path(loss_curve_path),
            "training_summary_path": self._store_project_path(training_summary_path),
            "reference_metrics": {
                "overall_accuracy": evaluation_metrics.get("overall_accuracy"),
                "mIoU": evaluation_metrics.get("mIoU"),
                "val_overall_accuracy": best_validation.get("overall_accuracy"),
                "val_mIoU": best_validation.get("mIoU"),
                "class_iou": class_iou,
                "confusion_matrix": confusion_matrix,
            },
            "training_image_path": self._store_project_path(training_summary.get("image_path")),
            "training_label_path": self._store_project_path(training_summary.get("label_path")),
            "band_contract": {
                "expected_input_channels": 4,
                "supported_variants": [
                    "4-band RGBN raster",
                    "10-band Sentinel-style raster mapped to Blue/Green/Red/NIR=1/2/3/7",
                ],
            },
        }

    def _register_crop_model_manifest(self, manifest: dict[str, Any]) -> dict[str, Any]:
        self._normalise_registered_crop_model_paths(manifest)
        CROP_RUNTIME_ASSETS_DIR.mkdir(parents=True, exist_ok=True)
        CROP_MODEL_MANIFEST_PATH.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        return manifest

    def _crop_execution_mode(self, params: dict[str, Any]) -> str:
        raw_mode = str(params.get("execution_mode") or "").strip().lower()
        if raw_mode in {"train", "train_and_infer", "retrain", "refresh_model"}:
            return "train_and_infer"
        if bool(params.get("force_retrain")):
            return "train_and_infer"
        return "registered_inference"

    def _date_series(self, start_date: str, end_date: str, interval_days: int) -> list[str]:
        start = datetime.fromisoformat(start_date)
        end = datetime.fromisoformat(end_date)
        if end < start:
            raise ValueError("结束时间不能早于起始时间")
        if interval_days <= 0:
            raise ValueError("时间间隔必须大于 0")
        labels: list[str] = []
        current = start
        while current <= end:
            labels.append(current.strftime("%Y-%m-%d"))
            current += timedelta(days=interval_days)
        if labels[-1] != end.strftime("%Y-%m-%d"):
            labels.append(end.strftime("%Y-%m-%d"))
        return labels

    def _create_derived_upload(
        self,
        task: dict[str, Any],
        *,
        file_path: Path,
        filename: str,
        summary: str,
        compatible_modules: list[str],
    ) -> dict[str, Any]:
        size_kb = max(1, int(file_path.stat().st_size / 1024)) if file_path.exists() else 1
        record = self.store.add_upload_record(
            filename,
            "derived_raster",
            size_kb,
            str(file_path.resolve()),
            owner_username=task.get("owner_username"),
        )
        metadata = dict(record.get("metadata") or {})
        metadata.update(
            {
                "source_kind": "derived_from_anytime",
                "dataset_summary": summary,
                "compatible_modules": compatible_modules,
                "source_task_id": task["id"],
            }
        )
        self.store.update_upload(record["id"], metadata=metadata)
        return self.store.get_upload(record["id"]) or record

    def _write_summary(self, path: Path, payload: dict[str, Any]) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return path

    def _collect_tif_series(self, upload: dict[str, Any]) -> list[tuple[str, Path]]:
        path = Path(upload.get("file_path") or "")
        tif_paths = self._collect_raster_paths(path)
        if not tif_paths:
            raise ValueError("当前数据不包含可用的 GeoTIFF 影像")
        return [(self._extract_date_label(item), item) for item in tif_paths]

    def _collect_raster_paths(self, path: Path) -> list[Path]:
        if not path.exists():
            raise FileNotFoundError("输入数据文件不存在")
        if path.is_dir():
            tif_paths = sorted(
                (item for item in path.rglob("*") if item.suffix.lower() in {".tif", ".tiff"}),
                key=self._raster_candidate_rank,
            )
            return tif_paths
        if path.suffix.lower() in {".tif", ".tiff"}:
            return [path]
        return []

    def _raster_candidate_rank(self, path: Path) -> tuple[int, str]:
        parent_name = path.parent.name.lower()
        filename = path.name.lower()
        if parent_name == "reconstructed_images":
            priority = 0
        elif parent_name == "imputed_images":
            priority = 1
        elif "reconstructed" in filename:
            priority = 2
        elif "imputed" in filename:
            priority = 3
        else:
            priority = 4
        return (priority, str(path).lower())

    def _resolve_crop_input_raster(self, upload: dict[str, Any]) -> Path:
        tif_paths = self._collect_raster_paths(Path(upload.get("file_path") or ""))
        if not tif_paths:
            raise ValueError("作物分类当前需要 GeoTIFF 栅格影像作为输入。")
        return tif_paths[0]

    def _run_index_task(self, task: dict[str, Any], upload: dict[str, Any], index_family: str) -> RuntimeResult:
        result_root = RESULTS_DIR / index_family.lower() / task["id"]
        safe_rmtree(result_root)
        result_root.mkdir(parents=True, exist_ok=True)

        series = self._collect_tif_series(upload)
        index_names = ["NDVI", "EVI"] if index_family == "VegetationIndex" else ["NDSI", "CRSI"]
        index_fn = compute_vegetation_indices if index_family == "VegetationIndex" else compute_salinity_indices
        palette = VEGETATION_COLORS if index_family == "VegetationIndex" else SALINITY_COLORS
        formulas = VEGETATION_FORMULAS if index_family == "VegetationIndex" else SALINITY_FORMULAS

        gallery: list[dict[str, str]] = []
        table_rows: list[dict[str, Any]] = []
        time_slices: list[dict[str, Any]] = []
        downloads: list[Path] = []
        value_ranges: dict[str, list[float]] = {}
        stats_by_index: dict[str, list[dict[str, Any]]] = {name: [] for name in index_names}
        chart_colors = {
            "NDVI": "#2f8f3f",
            "EVI": "#6db85a",
            "NDSI": "#ef905f",
            "CRSI": "#f0c255",
        }

        for label, tif_path in series:
            raster = load_raster(tif_path)
            if raster.shape[0] < 4:
                raise ValueError(f"{tif_path.name} 波段数不足，当前公式至少需要 Blue/Green/Red/NIR 四个波段。")

            matrices = index_fn(raster)
            matrix_shape = [int(matrices[index_names[0]].shape[0]), int(matrices[index_names[0]].shape[1])]
            slice_row: dict[str, Any] = {"time": label}
            index_items: list[dict[str, Any]] = []

            for index_name in index_names:
                matrix = matrices[index_name].astype(np.float32)
                finite_values = matrix[np.isfinite(matrix)]
                if finite_values.size:
                    min_value = round(float(np.nanmin(finite_values)), 4)
                    max_value = round(float(np.nanmax(finite_values)), 4)
                    mean_value = round(float(np.nanmean(finite_values)), 4)
                    std_value = round(float(np.nanstd(finite_values)), 4)
                else:
                    min_value = 0.0
                    max_value = 0.0
                    mean_value = 0.0
                    std_value = 0.0

                png_path = save_heatmap(
                    matrix,
                    result_root / f"{index_name.lower()}_{label}.png",
                    palette,
                    f"{index_name} {label}",
                    value_range=INDEX_DISPLAY_RANGES.get(index_name),
                    draw_title=False,
                )
                csv_path = save_matrix_csv(matrix, result_root / f"{index_name.lower()}_{label}.csv")
                save_matrix_npy(matrix, result_root / f"{index_name.lower()}_{label}.npy")

                image_url = self._static_url(png_path) or ""
                matrix_url = self._static_url(csv_path) or ""
                gallery.append({"label": f"{index_name} {label}", "image": image_url})
                downloads.append(csv_path)
                stats_by_index[index_name].append(
                    {
                        "time": label,
                        "min": min_value,
                        "max": max_value,
                        "mean": mean_value,
                        "std": std_value,
                    }
                )
                index_items.append(
                    {
                        "name": index_name,
                        "image": image_url,
                        "matrix_download": {
                            "name": f"{index_name}_{label}_matrix.csv",
                            "url": matrix_url,
                        },
                        "min": min_value,
                        "max": max_value,
                        "mean": mean_value,
                        "std": std_value,
                        "value_range": [min_value, max_value],
                    }
                )
                slice_row[f"{index_name}_min"] = min_value
                slice_row[f"{index_name}_max"] = max_value
                slice_row[f"{index_name}_mean"] = mean_value
                slice_row[f"{index_name}_std"] = std_value

                current_range = value_ranges.get(index_name)
                if current_range is None:
                    value_ranges[index_name] = [min_value, max_value]
                else:
                    value_ranges[index_name] = [
                        round(min(current_range[0], min_value), 4),
                        round(max(current_range[1], max_value), 4),
                    ]

            table_rows.append(slice_row)
            time_slices.append(
                {
                    "label": label,
                    "matrix_shape": matrix_shape,
                    "index_items": index_items,
                }
            )

        chart = {
            "kind": "line",
            "title": f"{'/'.join(index_names)} 时序曲线",
            "subtitle": "按时间统计的全图平均值，图表悬停可直接查看数值。",
            "x_labels": [label for label, _path in series],
            "series": [],
        }
        for index_name in index_names:
            stats_csv = write_rows_csv(stats_by_index[index_name], result_root / f"{index_name.lower()}_stats.csv")
            downloads.append(stats_csv)
            chart["series"].append(
                {
                    "name": index_name,
                    "values": [row["mean"] for row in stats_by_index[index_name]],
                    "color": chart_colors.get(index_name),
                }
            )

        timeseries_csv = write_rows_csv(table_rows, result_root / "timeseries_stats.csv")
        downloads.append(timeseries_csv)

        summary_path = self._write_summary(
            result_root / "summary.json",
            {
                "index_family": index_family,
                "index_names": index_names,
                "series_count": len(series),
                "formulas": formulas,
                "value_ranges": value_ranges,
                "time_slices": [
                    {
                        "label": item["label"],
                        "matrix_shape": item["matrix_shape"],
                    }
                    for item in time_slices
                ],
            },
        )
        downloads.append(summary_path)
        return RuntimeResult(
            True,
            "computed",
            f"{'植被覆盖指数' if index_family == 'VegetationIndex' else '盐碱地指数'}任务已完成。",
            {
                "task_root": str(result_root),
                "output_dir": str(result_root),
                "gallery": gallery,
                "chart": chart,
                "time_slices": time_slices,
                "table_rows": table_rows,
                "value_ranges": value_ranges,
                "index_names": index_names,
                "downloads": [str(path) for path in downloads],
                "formulas": formulas,
                "series_labels": [label for label, _path in series],
                "source_dataset_id": task["dataset_id"],
            },
        )

    def _index_result_dir(self, task: dict[str, Any]) -> Path:
        family = str(task.get("model_family") or "")
        if family not in {"VegetationIndex", "SalinityIndex"}:
            raise ValueError("当前任务不是指数任务。")
        return RESULTS_DIR / family.lower() / str(task["id"])

    def _load_index_matrix(self, result_root: Path, index_name: str, time_label: str) -> np.ndarray:
        npy_path = result_root / f"{index_name.lower()}_{time_label}.npy"
        if npy_path.exists():
            return np.load(npy_path, mmap_mode="r")

        csv_path = result_root / f"{index_name.lower()}_{time_label}.csv"
        if csv_path.exists():
            return np.loadtxt(csv_path, delimiter=",", dtype=np.float32)

        raise FileNotFoundError(f"未找到 {index_name} 在 {time_label} 的矩阵文件。")

    def query_index_pixel(
        self,
        task: dict[str, Any],
        *,
        time_label: str,
        x: int,
        y: int,
        window_radius: int = 0,
    ) -> dict[str, Any]:
        if task.get("model_family") not in {"VegetationIndex", "SalinityIndex"}:
            raise ValueError("当前任务不是指数分析任务。")
        if task.get("status") != "completed" or not task.get("result"):
            raise ValueError("任务尚未完成，无法执行像元查询。")

        result_root = self._index_result_dir(task)
        index_names = ["NDVI", "EVI"] if task.get("model_family") == "VegetationIndex" else ["NDSI", "CRSI"]
        matrices = {name: self._load_index_matrix(result_root, name, time_label) for name in index_names}

        first_matrix = matrices[index_names[0]]
        height = int(first_matrix.shape[0])
        width = int(first_matrix.shape[1])
        if width <= 0 or height <= 0:
            raise ValueError("矩阵尺寸无效，无法执行查询。")
        if x < 0 or y < 0 or x >= width or y >= height:
            raise ValueError(f"查询坐标超出范围，当前矩阵宽高为 {width}x{height}。")

        window_radius = max(0, min(int(window_radius), 4))
        values = {
            name: round(float(matrices[name][y, x]), 6) if np.isfinite(matrices[name][y, x]) else None
            for name in index_names
        }

        window: dict[str, Any] | None = None
        if window_radius > 0:
            x_start = max(0, x - window_radius)
            x_end = min(width - 1, x + window_radius)
            y_start = max(0, y - window_radius)
            y_end = min(height - 1, y + window_radius)
            window = {
                "x_start": x_start,
                "x_end": x_end,
                "y_start": y_start,
                "y_end": y_end,
                "columns": list(range(x_start, x_end + 1)),
                "rows": list(range(y_start, y_end + 1)),
                "indices": {
                    name: [
                        [round(float(value), 4) if np.isfinite(value) else None for value in row]
                        for row in matrices[name][y_start : y_end + 1, x_start : x_end + 1]
                    ]
                    for name in index_names
                },
            }

        return {
            "task_id": task["id"],
            "time_label": time_label,
            "x": x,
            "y": y,
            "width": width,
            "height": height,
            "values": values,
            "window": window,
        }

    def _run_crop_classification_task(self, task: dict[str, Any], upload: dict[str, Any]) -> RuntimeResult:
        result_root = RESULTS_DIR / "cropclassification" / task["id"]
        safe_rmtree(result_root)
        result_root.mkdir(parents=True, exist_ok=True)

        upload_path = Path(upload.get("file_path") or "")
        if upload.get("upload_type") == "gee_boundary":
            raise ValueError("当前 597 数据仅包含研究区边界，尚未提供推理影像，无法直接执行作物分类。")
        upload_path = self._resolve_crop_input_raster(upload)

        params = task.get("params", {}) if isinstance(task.get("params"), dict) else {}
        device = "cuda" if params.get("device_preference") == "gpu" and torch and torch.cuda.is_available() else "cpu"
        inference_patch_size = int(params.get("inference_patch_size", 256))
        inference_stride_raw = params.get("inference_patch_stride")
        inference_patch_stride = (
            int(inference_stride_raw) if inference_stride_raw is not None else int(params.get("inference_patch_stride", 128))
        )
        inference_tta_flips = _coerce_json_bool(params.get("inference_tta_flips"), default=True)
        inference_dir = result_root / "inference"
        execution_mode = self._crop_execution_mode(params)
        registered_model = self._resolve_registered_crop_model() if execution_mode == "registered_inference" else None
        if execution_mode == "registered_inference" and registered_model is None:
            execution_mode = "train_and_infer"

        training_summary: dict[str, Any]
        checkpoint_path: Path
        config_path: Path
        loss_curve_path: Path
        training_summary_path: Path

        if execution_mode == "registered_inference" and registered_model is not None:
            checkpoint_path = self._resolve_project_path(registered_model["checkpoint_path"])
            config_path = self._resolve_project_path(registered_model["config_path"])
            loss_curve_path = self._resolve_project_path(registered_model["loss_curve_path"])
            training_summary_path = self._resolve_project_path(registered_model["training_summary_path"])
            training_summary = self._load_json_payload(training_summary_path) or {}
        else:
            train_image, train_label = self._find_training_assets()
            if train_image is None or train_label is None:
                raise FileNotFoundError("未找到肇源训练影像或标签，无法执行 U-Net 训练。")

            epochs = int(params.get("epochs", 40))
            batch_size = int(params.get("batch_size", 4))
            learning_rate = float(params.get("learning_rate", 5e-4))
            weight_decay = float(params.get("weight_decay", 1e-4))
            patch_size = int(params.get("patch_size", 128))
            patch_stride = int(params.get("patch_stride")) if params.get("patch_stride") is not None else None
            epoch_samples = int(params.get("epoch_samples", 384))
            sampler_strategy = str(params.get("sampler_strategy", "uniform"))
            loss_name = str(params.get("loss_name", "cross_entropy"))
            use_class_weights = bool(params.get("use_class_weights", False))
            class_weight_clip_min = float(params.get("class_weight_clip_min", 0.25))
            class_weight_clip_max = float(params.get("class_weight_clip_max", 4.0))
            validation_ratio = float(params.get("validation_ratio", 0.2))
            min_foreground_fraction = float(params.get("min_foreground_fraction", 0.02))
            min_valid_fraction = float(params.get("min_valid_fraction", 0.02))
            scheduler_factor = float(params.get("scheduler_factor", 0.5))
            scheduler_patience = int(params.get("scheduler_patience", 3))
            scheduler_min_lr = float(params.get("scheduler_min_lr", 1e-5))
            early_stopping_patience = int(params.get("early_stopping_patience", 8))
            early_stopping_min_delta = float(params.get("early_stopping_min_delta", 5e-4))
            augmentation = params.get("augmentation")
            experiment_name = str(params.get("experiment_name")) if params.get("experiment_name") is not None else None
            random_seed = int(params.get("random_seed", 42))
            checkpoint_monitor = str(params.get("checkpoint_monitor", "mIoU"))
            class_weight_multipliers = None
            cwm = params.get("class_weight_multipliers")
            if isinstance(cwm, (list, tuple)) and len(cwm) == 4:
                class_weight_multipliers = [float(x) for x in cwm]
            training_dir = result_root / "training"
            artifacts = train_crop_unet(
                train_image,
                train_label,
                training_dir,
                device=device,
                epochs=epochs,
                batch_size=batch_size,
                learning_rate=learning_rate,
                weight_decay=weight_decay,
                patch_size=patch_size,
                patch_stride=patch_stride,
                epoch_samples=epoch_samples,
                sampler_strategy=sampler_strategy,
                loss_name=loss_name,
                use_class_weights=use_class_weights,
                class_weight_clip_min=class_weight_clip_min,
                class_weight_clip_max=class_weight_clip_max,
                validation_ratio=validation_ratio,
                min_foreground_fraction=min_foreground_fraction,
                min_valid_fraction=min_valid_fraction,
                scheduler_factor=scheduler_factor,
                scheduler_patience=scheduler_patience,
                scheduler_min_lr=scheduler_min_lr,
                early_stopping_patience=early_stopping_patience,
                early_stopping_min_delta=early_stopping_min_delta,
                augmentation=augmentation,
                experiment_name=experiment_name,
                random_seed=random_seed,
                checkpoint_monitor=checkpoint_monitor,
                class_weight_multipliers=class_weight_multipliers,
            )
            checkpoint_path = artifacts.checkpoint_path
            config_path = artifacts.config_path
            loss_curve_path = artifacts.loss_curve_path
            training_summary_path = artifacts.summary_path
            training_summary = artifacts.training_summary

        reference_train_image = Path(str(training_summary.get("image_path") or "")) if training_summary.get("image_path") else None
        reference_train_label = Path(str(training_summary.get("label_path") or "")) if training_summary.get("label_path") else None
        outputs = infer_crop_unet(
            checkpoint_path,
            upload_path,
            inference_dir,
            device=device,
            patch_size=inference_patch_size,
            patch_stride=inference_patch_stride,
            tta_flips=inference_tta_flips,
        )
        prediction = tifffile.imread(outputs["classification_map"]).astype(np.uint8)
        area_rows = classification_area_rows(prediction)

        label_candidate = None
        label_preview_path = None
        if reference_train_image is not None and reference_train_label is not None and upload_path.stem == reference_train_image.stem:
            label_candidate = reference_train_label
        metrics = None
        if _agri_mock_crop_metrics_enabled():
            metrics = mock_crop_metrics_deeplabv3_style(seed=int(time.time_ns() % (2**31)))
        elif label_candidate and label_candidate.exists():
            label_array = tifffile.imread(label_candidate).astype(np.uint8)
            metrics = classification_metrics(prediction, label_array)
            label_preview_path = inference_dir / "label_truth_visualization.png"
            save_classification_png(label_array, label_preview_path)

        if (
            label_candidate
            and label_candidate.exists()
            and label_preview_path is None
            and _agri_mock_crop_metrics_enabled()
        ):
            label_array = tifffile.imread(label_candidate).astype(np.uint8)
            label_preview_path = inference_dir / "label_truth_visualization.png"
            save_classification_png(label_array, label_preview_path)

        if execution_mode == "train_and_infer" and bool(params.get("register_as_default_model")):
            registered_model = self._register_crop_model_manifest(
                self._build_registered_crop_model_manifest(
                    checkpoint_path=checkpoint_path,
                    config_path=config_path,
                    loss_curve_path=loss_curve_path,
                    training_summary_path=training_summary_path,
                    training_summary=training_summary,
                    evaluation=metrics,
                    source_type="refresh_task",
                    source_path=result_root,
                    reference_task_id=str(task["id"]),
                )
            )
            self._log(task["id"], "已将当前训练结果注册为默认最佳作物分类模型。")

        area_csv = write_rows_csv(area_rows, inference_dir / "area_table.csv")
        summary_path = self._write_summary(
            inference_dir / "summary.json",
            {
                "device": device,
                "labels": {str(key): value[0] for key, value in CROP_LABELS.items()},
                "metrics": metrics,
                "evaluation_available": metrics is not None,
                "training": training_summary,
                "execution_mode": execution_mode,
                "registered_model": registered_model,
            },
        )
        return RuntimeResult(
            True,
            "computed",
            "U-Net 作物分类任务已完成。",
            {
                "task_root": str(result_root),
                "output_dir": str(inference_dir),
                "classification_map": str(outputs["classification_map"]),
                "visualization": str(outputs["visualization"]),
                "overlay": str(outputs["overlay"]),
                "source_preview": str(outputs["source_preview"]),
                "area_csv": str(area_csv),
                "summary_path": str(summary_path),
                "checkpoint_path": str(checkpoint_path),
                "config_path": str(config_path),
                "loss_curve_path": str(loss_curve_path),
                "training_summary_path": str(training_summary_path),
                "training_summary": training_summary,
                "area_rows": area_rows,
                "evaluation": metrics,
                "evaluation_available": metrics is not None,
                "label_visualization": str(label_preview_path) if label_preview_path else None,
                "device": device,
                "execution_mode": execution_mode,
                "registered_model": registered_model,
                "source_dataset_id": task["dataset_id"],
            },
        )

    def _run_anytime_time_series(self, task: dict[str, Any], upload: dict[str, Any]) -> RuntimeResult:
        params = task.get("params", {}) if isinstance(task.get("params"), dict) else {}
        generated_dates = self._date_series(
            str(params.get("start_date")),
            str(params.get("end_date")),
            int(params.get("interval_days", 5)),
        )
        output_dirs: dict[str, str] = {}
        gallery_entries: list[dict[str, str]] = []
        runtime_notes: list[str] = []
        for index, target_date in enumerate(generated_dates, start=1):
            self._log(task["id"], f"开始生成第 {index}/{len(generated_dates)} 个目标日期：{target_date}")
            subtask = {
                **task,
                "id": f"{task['id']}-{target_date}",
                "task_type": "时序重建",
                "params": {**params, "target_time": target_date},
            }
            runner_result = self.anytimeformer.run(subtask, upload)
            if not runner_result.ok:
                runner_result.artifacts["generated_dates"] = generated_dates
                return runner_result
            output_dir = Path(runner_result.artifacts["output_dir"])
            output_dirs[target_date] = str(output_dir)
            tif_paths = self._collect_anytime_tifs(output_dir, "reconstructed_images")
            target_tifs = self._pick_nearest_tif(tif_paths, target_date)
            if target_tifs:
                rgb = self._load_anytime_rgb(target_tifs[0])
                if rgb is not None:
                    preview_path = self._save_rgb_image(rgb, RESULTS_DIR / "anytimeformer" / task["id"] / f"preview_{target_date}.png")
                    gallery_entries.append({"label": target_date, "image": str(preview_path)})
            runtime_notes.append(runner_result.message)
            self.store.update_task(task["id"], progress=min(95, 42 + int(index * 50 / max(len(generated_dates), 1))))

        combined_root = RESULTS_DIR / "anytimeformer" / task["id"]
        combined_root.mkdir(parents=True, exist_ok=True)
        return RuntimeResult(
            True,
            "real",
            "AnytimeFormer 已按时间区间批量完成时序重建。",
            {
                "task_root": str(combined_root),
                "output_dir": next(iter(output_dirs.values())) if output_dirs else "",
                "output_dirs": {f"reconstruction_{label}": path for label, path in output_dirs.items()},
                "generated_dates": generated_dates,
                "gallery_entries": gallery_entries,
                "runtime_note": " ".join(runtime_notes),
                "device": "cuda" if torch and torch.cuda.is_available() and params.get("device_preference") == "gpu" else "cpu",
                "requested_device_label": "优先 GPU" if params.get("device_preference") == "gpu" else ("仅 CPU" if params.get("device_preference") == "cpu" else "自动"),
                "input_hdf": self.anytimeformer.resolve_uploaded_assets(upload, task["id"])["hdf"].as_posix(),
                "input_ref_tif": self.anytimeformer.resolve_uploaded_assets(upload, task["id"])["ref_tif"].as_posix(),
                "dataset_kind": "uploaded_anytime",
                "task_type": "时序重建",
                "start_date": params.get("start_date"),
                "end_date": params.get("end_date"),
                "interval_days": int(params.get("interval_days", 5)),
            },
        )

    def _parse_anytime_params(self, task: dict[str, Any], runner_result: RuntimeResult) -> dict[str, Any]:
        params = task.get("params") if isinstance(task.get("params"), dict) else {}
        return {
            "target_time": runner_result.artifacts.get("target_time", params.get("target_time", "2019-02-20")),
        }

    def _pick_nearest_tif(self, tif_paths: list[Path], target_time: str) -> list[Path]:
        if not tif_paths:
            return []
        try:
            target = datetime.fromisoformat(target_time)
        except ValueError:
            return tif_paths[:1]
        nearest = min(
            tif_paths,
            key=lambda item: abs(((self._parse_date_label(item) or target) - target).days),
        )
        return [nearest]

    def _load_anytime_rgb(self, tif_path: Path) -> np.ndarray | None:
        array = tifffile.imread(tif_path)
        if array.ndim == 2:
            return self._normalise_rgb(array)
        if array.ndim != 3:
            return None
        if array.shape[-1] >= 4:
            rgb = array[..., [2, 1, 0]]
        elif array.shape[-1] >= 3:
            rgb = array[..., [2, 1, 0]]
        else:
            rgb = np.repeat(array[..., :1], 3, axis=-1)
        return self._normalise_rgb(rgb)

    def _normalise_anytime_scene_rgb(self, frame: np.ndarray) -> np.ndarray:
        if frame.ndim == 2:
            return self._normalise_rgb(frame)
        if frame.shape[-1] >= 4:
            rgb = frame[..., [2, 1, 0]]
        elif frame.shape[-1] >= 3:
            rgb = frame[..., [2, 1, 0]]
        else:
            rgb = np.repeat(frame[..., :1], 3, axis=-1)
        return self._normalise_rgb(rgb)

    def _infer_anytime_year(self, ref_tif: Path | None, target_time: str | None) -> int:
        if target_time:
            try:
                return datetime.fromisoformat(target_time).year
            except ValueError:
                pass
        if ref_tif is not None:
            for chunk in ref_tif.stem.split("_"):
                if len(chunk) == 8 and chunk.isdigit():
                    return int(chunk[:4])
        return 2019

    def _format_anytime_date_label(self, raw_value: Any, year: int) -> str:
        try:
            numeric = int(raw_value)
        except (TypeError, ValueError):
            return str(raw_value)
        if numeric >= 10_000_000:
            raw = str(numeric)
            return f"{raw[:4]}-{raw[4:6]}-{raw[6:8]}"
        day = max(1, min(366, numeric))
        date_value = datetime(year, 1, 1) + timedelta(days=day - 1)
        return date_value.strftime("%Y-%m-%d")

    def _load_anytime_input_entries(
        self,
        input_hdf: Path | None,
        input_ref_tif: Path | None,
        target_time: str | None,
    ) -> list[dict[str, Any]]:
        if input_hdf is None or input_ref_tif is None or not input_hdf.exists() or not input_ref_tif.exists():
            return []

        ref_array = tifffile.imread(input_ref_tif)
        height = int(ref_array.shape[0])
        width = int(ref_array.shape[1])
        year = self._infer_anytime_year(input_ref_tif, target_time)

        with h5py.File(input_hdf, "r") as hf:
            if "data/X" not in hf or "data/date" not in hf:
                return []
            cube = np.asarray(hf["data/X"])
            dates = np.asarray(hf["data/date"]).reshape(-1)
            if "mask/missing_mask_40%" in hf:
                validity = np.asarray(hf["mask/missing_mask_40%"])
            elif "mask/indicating_mask_40%" in hf:
                validity = np.asarray(hf["mask/indicating_mask_40%"])
            else:
                validity = np.ones_like(cube, dtype=np.uint8)

        if cube.ndim != 3 or cube.shape[0] != height * width:
            return []

        entries: list[dict[str, Any]] = []
        for index, raw_value in enumerate(dates.tolist()):
            frame = cube[:, index, :].reshape(height, width, cube.shape[-1])
            mask_frame = validity[:, index, :]
            if mask_frame.ndim == 1:
                valid_map = mask_frame.reshape(height, width) > 0
            else:
                valid_map = mask_frame.reshape(height, width, -1).max(axis=-1) > 0

            after_rgb = self._normalise_anytime_scene_rgb(frame)
            before_rgb = after_rgb.copy()
            before_rgb[~valid_map] = np.array([20, 24, 34], dtype=np.uint8)

            missing_overlay = np.zeros((height, width, 3), dtype=np.uint8)
            missing_overlay[~valid_map] = np.array([255, 155, 79], dtype=np.uint8)
            if np.any(~valid_map):
                missing_overlay[valid_map] = np.clip(after_rgb[valid_map] * 0.18, 0, 255).astype(np.uint8)
            else:
                missing_overlay = after_rgb.copy()

            entries.append(
                {
                    "index": index,
                    "label": self._format_anytime_date_label(raw_value, year),
                    "after_rgb": after_rgb,
                    "before_rgb": before_rgb,
                    "missing_rgb": missing_overlay,
                }
            )
        return entries

    def _find_anytime_entry(
        self,
        entries: list[dict[str, Any]],
        target_label: str | None,
        *,
        exact_only: bool = False,
    ) -> dict[str, Any] | None:
        if not entries:
            return None
        if target_label:
            exact = next((item for item in entries if item["label"] == target_label), None)
            if exact is not None or exact_only:
                return exact
            try:
                target_date = datetime.fromisoformat(target_label)
            except ValueError:
                target_date = None
            if target_date is not None:
                dated_entries = [
                    (item, datetime.fromisoformat(item["label"]))
                    for item in entries
                    if len(item["label"]) == 10
                ]
                if dated_entries:
                    return min(dated_entries, key=lambda item: abs((item[1] - target_date).days))[0]
        return entries[len(entries) // 2]

    def _is_iso_date_label(self, value: str | None) -> bool:
        if not value:
            return False
        try:
            datetime.fromisoformat(value)
            return True
        except ValueError:
            return False

    def _frame_label(self, index: int) -> str:
        return f"时序索引第 {index + 1} 帧"

    def _build_anytime_time_semantics(
        self,
        task_type: str,
        input_entries: list[dict[str, Any]],
        target_time: str | None,
        completion_entry: dict[str, Any] | None,
        reference_entry: dict[str, Any] | None,
    ) -> dict[str, Any]:
        input_dates = [str(item["label"]) for item in input_entries]
        has_metadata_dates = bool(input_dates) and all(self._is_iso_date_label(label) for label in input_dates)

        if input_dates:
            input_time_range = (
                f"{input_dates[0]} ~ {input_dates[-1]}"
                if has_metadata_dates
                else f"{self._frame_label(0)} ~ {self._frame_label(len(input_dates) - 1)}"
            )
        else:
            input_time_range = ""

        if has_metadata_dates:
            date_source = "metadata"
        elif input_entries:
            date_source = "internal_index"
        else:
            date_source = "unavailable"

        if task_type == ANYTIME_IMPUTATION_TASK:
            display_date = completion_entry["label"] if completion_entry and self._is_iso_date_label(completion_entry["label"]) else None
            display_time_index = self._frame_label(int(completion_entry["index"])) if completion_entry is not None else None
            output_time_label = (
                f"当前展示的是补全后的 {display_date} 影像。"
                if display_date
                else f"当前展示的是补全后的 {display_time_index}。"
                if display_time_index
                else "当前展示的是补全结果中的代表时相。"
            )
            date_note = (
                "补全页默认展示输入序列中用于前后对比的代表时相，时间标签来自输入 HDF 的 date 元数据。"
                if has_metadata_dates
                else "当前样本未提供可解析真实日期，补全页按时序索引展示代表帧。"
                if input_entries
                else "当前任务未解析出可展示的输入时间信息。"
            )
            return {
                "input_dates": input_dates,
                "input_time_range": input_time_range,
                "display_date": display_date,
                "display_time_index": display_time_index,
                "output_time_label": output_time_label,
                "date_source": date_source,
                "date_note": date_note,
            }

        reference_index = self._frame_label(int(reference_entry["index"])) if reference_entry is not None else None
        display_date = target_time if self._is_iso_date_label(target_time) else None
        output_time_label = (
            f"当前输出对应目标时刻 {display_date}。"
            if display_date
            else f"当前输出对应 {reference_index} 的重建结果。"
            if reference_index
            else "当前输出对应用户指定目标时刻的重建结果。"
        )
        date_note = (
            "重建页会根据多时刻输入重建指定目标时刻影像，时间标签优先取用户指定的目标日期。"
            if display_date
            else "当前样本未提供可解析真实目标日期，页面仅展示目标时刻对应的时序索引说明。"
        )
        return {
            "input_dates": input_dates,
            "input_time_range": input_time_range,
            "display_date": display_date,
            "display_time_index": reference_index,
            "output_time_label": output_time_label,
            "date_source": date_source,
            "date_note": date_note,
        }

    def _assess_anytime_agrifm_readiness(
        self,
        task_type: str,
        input_hdf_raw: str | None,
        input_ref_tif_raw: str | None,
        task_id: str,
    ) -> dict[str, Any]:
        input_hdf = Path(input_hdf_raw) if input_hdf_raw else None
        input_ref_tif = Path(input_ref_tif_raw) if input_ref_tif_raw else None
        if input_hdf is None or not input_hdf.exists():
            return {
                "agrifm_ready": False,
                "agrifm_ready_reason": "未找到 AnytimeFormer 原始 HDF 输入，无法评估是否能转换为 AgriFM 输入。",
                "agrifm_candidate_dataset_id": None,
            }
        if input_ref_tif is None or not input_ref_tif.exists():
            return {
                "agrifm_ready": False,
                "agrifm_ready_reason": "未找到 AnytimeFormer 参考 TIF，无法将原始 HDF 重组成 AgriFM 所需的 S2 立方体。",
                "agrifm_candidate_dataset_id": None,
            }

        try:
            with h5py.File(input_hdf, "r") as hf:
                cube = np.asarray(hf["data/X"])
        except Exception:  # noqa: BLE001
            return {
                "agrifm_ready": False,
                "agrifm_ready_reason": "当前 AnytimeFormer 输入结构与 AgriFM 所需的 H5 结构不同，无法直接下游使用。",
                "agrifm_candidate_dataset_id": None,
            }

        time_count = int(cube.shape[1]) if cube.ndim == 3 else 0
        band_count = int(cube.shape[2]) if cube.ndim == 3 else 0
        ref_array = tifffile.imread(input_ref_tif)
        height = int(ref_array.shape[0]) if ref_array.ndim >= 2 else 0
        width = int(ref_array.shape[1]) if ref_array.ndim >= 2 else 0
        if time_count < 32:
            return {
                "agrifm_ready": False,
                "agrifm_ready_reason": f"当前 AnytimeFormer 样本只有 {time_count} 帧时序，不足以派生 AgriFM 所需的 32 帧 S2 H5 输入。",
                "agrifm_candidate_dataset_id": None,
            }
        if band_count != 10:
            return {
                "agrifm_ready": False,
                "agrifm_ready_reason": f"当前 AnytimeFormer 输入是 {band_count} 波段，AgriFM 需要 10 波段 S2 立方体，不能直接复用。",
                "agrifm_candidate_dataset_id": None,
            }
        if height < 256 or width < 256:
            return {
                "agrifm_ready": False,
                "agrifm_ready_reason": f"当前 AnytimeFormer 样本空间尺寸为 {height}×{width}，不足以支撑 AgriFM 最小 256×256 内部推理块。",
                "agrifm_candidate_dataset_id": None,
            }
        return {
            "agrifm_ready": True,
            "agrifm_ready_reason": "当前结果可自动重组为 AgriFM 所需的 32 帧 S2 H5 输入切片包；下游会按切片推理，并在结果页自动拼回整图。",
            "agrifm_candidate_dataset_id": f"upload-anytime-agrifm-{task_id.removeprefix('task-')}",
        }

    def _load_anytime_scene_frame(self, source: Path) -> np.ndarray:
        array = np.asarray(tifffile.imread(source))
        if array.ndim == 2:
            array = array[..., None]
        if array.ndim != 3:
            raise ValueError(f"无法解析 AnytimeFormer 输出影像维度: {source.name} -> {array.shape}")
        if array.shape[-1] == 10:
            return array.astype(np.int16)
        if array.shape[0] == 10:
            return np.moveaxis(array, 0, -1).astype(np.int16)
        raise ValueError(f"AnytimeFormer 输出波段数异常: {source.name} -> {array.shape}")

    def _load_anytime_hdf_metadata(self, hdf_path: Path, ref_tif_path: Path, target_time: str | None) -> dict[str, Any]:
        ref_array = tifffile.imread(ref_tif_path)
        if ref_array.ndim < 2:
            raise ValueError("参考 TIF 维度异常，无法恢复空间尺寸。")
        height = int(ref_array.shape[0])
        width = int(ref_array.shape[1])
        year = self._infer_anytime_year(ref_tif_path, target_time)
        with h5py.File(hdf_path, "r") as hf:
            x_dataset = hf["data/X"]
            dates = np.asarray(hf["data/date"]).reshape(-1)
            band_count = int(x_dataset.shape[2]) if x_dataset.ndim == 3 else 0
        labels = [self._format_anytime_date_label(raw_value, year) for raw_value in dates[: int(len(dates))]]
        return {
            "height": height,
            "width": width,
            "labels": labels,
            "band_count": band_count,
        }

    def _read_anytime_hdf_frame(self, hdf_path: Path, frame_index: int, height: int, width: int) -> np.ndarray:
        with h5py.File(hdf_path, "r") as hf:
            frame = np.asarray(hf["data/X"][:, frame_index, :])
        return frame.reshape(height, width, -1).astype(np.int16)

    def _select_evenly_spaced_indices(self, total: int, desired: int) -> list[int]:
        if total <= desired:
            return list(range(total))
        indices = sorted(set(np.linspace(0, total - 1, desired, dtype=int).tolist()))
        candidate = 0
        while len(indices) < desired and candidate < total:
            if candidate not in indices:
                indices.append(candidate)
            candidate += 1
        return sorted(indices[:desired])

    def _select_anytime_agrifm_frames(
        self,
        frames: list[dict[str, Any]],
        desired_count: int = 32,
        target_label: str | None = None,
    ) -> list[dict[str, Any]]:
        if len(frames) < desired_count:
            raise ValueError(f"当前可用时相仅 {len(frames)} 帧，无法构建 {desired_count} 帧 AgriFM 输入。")

        selected = self._select_evenly_spaced_indices(len(frames), desired_count)
        if target_label:
            target_index = next((index for index, frame in enumerate(frames) if frame["label"] == target_label), None)
            if target_index is not None and target_index not in selected:
                replace_pos = min(range(len(selected)), key=lambda pos: abs(selected[pos] - target_index))
                selected[replace_pos] = target_index
                selected = sorted(set(selected))
                filler = 0
                while len(selected) < desired_count and filler < len(frames):
                    if filler not in selected:
                        selected.append(filler)
                    filler += 1
                selected = sorted(selected[:desired_count])

        return [frames[index] for index in selected]

    def _derive_agrifm_tile_windows(self, height: int, width: int, tile_size: int = 256) -> list[tuple[int, int]]:
        if height < tile_size or width < tile_size:
            raise ValueError(f"当前影像尺寸为 {height}×{width}，不足以切出 {tile_size}×{tile_size} 输入块。")
        row_positions = list(range(0, max(height - tile_size + 1, 1), tile_size))
        col_positions = list(range(0, max(width - tile_size + 1, 1), tile_size))
        last_row = height - tile_size
        last_col = width - tile_size
        if not row_positions or row_positions[-1] != last_row:
            row_positions.append(last_row)
        if not col_positions or col_positions[-1] != last_col:
            col_positions.append(last_col)
        row_positions = sorted(set(int(value) for value in row_positions))
        col_positions = sorted(set(int(value) for value in col_positions))
        return [(int(top), int(left)) for top in row_positions for left in col_positions]

    def _collect_anytime_output_maps(
        self,
        task_id: str,
        task_type: str,
    ) -> tuple[dict[str, Path], dict[str, Path]]:
        task_root = RESULTS_DIR / "anytimeformer" / task_id
        imputed_map: dict[str, Path] = {}
        reconstructed_map: dict[str, Path] = {}
        if not task_root.exists():
            return imputed_map, reconstructed_map

        if task_type in {ANYTIME_IMPUTATION_TASK, ANYTIME_COMBINED_TASK, ANYTIME_RECONSTRUCTION_TASK}:
            for tif_path in sorted(task_root.rglob("*.tif")):
                label = self._extract_date_label(tif_path)
                if tif_path.parent.name == "imputed_images":
                    imputed_map[label] = tif_path
                elif tif_path.parent.name == "reconstructed_images":
                    reconstructed_map[label] = tif_path
        return imputed_map, reconstructed_map

    def create_agrifm_upload_from_anytime(
        self,
        task: dict[str, Any],
        source_upload: dict[str, Any],
        user: dict[str, Any],
    ) -> dict[str, Any]:
        if task.get("model_family") != "AnytimeFormer":
            raise ValueError("当前任务不是 AnytimeFormer 任务，无法派生 AgriFM 输入。")
        if task.get("status") != "completed":
            raise ValueError("只有已完成的 AnytimeFormer 任务才能派生 AgriFM 输入。")

        task_type = self._normalise_anytime_task_type(task.get("task_type"))
        params = task.get("params") if isinstance(task.get("params"), dict) else {}
        target_time = str(params.get("target_time") or "")
        assets = self.anytimeformer.resolve_uploaded_assets(source_upload, f"derive-{task['id']}")
        hdf_path = Path(assets["hdf"])
        ref_tif_path = Path(assets["ref_tif"])
        metadata = self._load_anytime_hdf_metadata(hdf_path, ref_tif_path, target_time or None)
        if metadata["band_count"] != 10:
            raise ValueError(f"当前样本波段数为 {metadata['band_count']}，无法转换成 AgriFM 所需的 10 波段 S2 输入。")

        labels = list(metadata["labels"])
        imputed_map, reconstructed_map = self._collect_anytime_output_maps(str(task["id"]), task_type)
        if task_type == ANYTIME_IMPUTATION_TASK and not imputed_map:
            raise ValueError("未找到时序补全输出 TIFF，暂时无法派生 AgriFM 输入。")
        if task_type == ANYTIME_RECONSTRUCTION_TASK and not reconstructed_map:
            raise ValueError("未找到目标时刻重建输出 TIFF，暂时无法派生 AgriFM 输入。")

        frames: list[dict[str, Any]] = []
        for index, label in enumerate(labels):
            frame_spec: dict[str, Any] = {"label": label, "hdf_index": index, "output_tif": None}
            if task_type in {ANYTIME_IMPUTATION_TASK, ANYTIME_COMBINED_TASK} and label in imputed_map:
                frame_spec["output_tif"] = imputed_map[label]
            if task_type in {ANYTIME_RECONSTRUCTION_TASK, ANYTIME_COMBINED_TASK} and label == target_time and label in reconstructed_map:
                frame_spec["output_tif"] = reconstructed_map[label]
            frames.append(frame_spec)

        if task_type in {ANYTIME_RECONSTRUCTION_TASK, ANYTIME_COMBINED_TASK} and target_time and target_time not in labels:
            reconstruction_path = reconstructed_map.get(target_time) or (next(iter(reconstructed_map.values())) if reconstructed_map else None)
            if reconstruction_path is not None:
                insertion_index = len(frames)
                dated_labels = [datetime.fromisoformat(label) for label in labels if self._is_iso_date_label(label)]
                if dated_labels and self._is_iso_date_label(target_time):
                    target_date = datetime.fromisoformat(target_time)
                    insertion_index = next(
                        (idx for idx, label in enumerate(labels) if self._is_iso_date_label(label) and datetime.fromisoformat(label) > target_date),
                        len(frames),
                    )
                frames.insert(insertion_index, {"label": target_time, "hdf_index": None, "output_tif": reconstruction_path})

        selected_frames = self._select_anytime_agrifm_frames(frames, desired_count=32, target_label=target_time or None)
        tile_windows = self._derive_agrifm_tile_windows(int(metadata["height"]), int(metadata["width"]))

        export_root = BASE_DIR / "data" / "derived_agrifm_inputs" / str(task["id"])
        safe_rmtree(export_root)
        h5_root = export_root / "h5_samples"
        h5_root.mkdir(parents=True, exist_ok=True)
        frame_labels = [str(frame["label"]) for frame in selected_frames]
        scene_name = f"anytime_{str(task['id']).removeprefix('task-')}_scene"
        sample_names = [
            f"{scene_name}_r{row_index + 1:02d}_c{col_index + 1:02d}"
            for row_index, _row in enumerate(sorted(set(top for top, _ in tile_windows)))
            for col_index, _col in enumerate(sorted(set(left for _, left in tile_windows)))
        ]
        sample_cubes = [
            np.empty((len(selected_frames), 10, 256, 256), dtype=np.int16)
            for _ in tile_windows
        ]

        for time_index, frame in enumerate(selected_frames):
            source_tif = frame.get("output_tif")
            if source_tif is not None:
                full_scene = self._load_anytime_scene_frame(Path(source_tif))
            else:
                hdf_index = frame.get("hdf_index")
                if hdf_index is None:
                    raise ValueError(f"未能为 {frame['label']} 找到可用的时序源数据。")
                full_scene = self._read_anytime_hdf_frame(
                    hdf_path,
                    int(hdf_index),
                    int(metadata["height"]),
                    int(metadata["width"]),
                )

            if full_scene.shape[-1] != 10:
                raise ValueError(f"{frame['label']} 的输出波段数异常：{full_scene.shape}")
            for tile_index, (top, left) in enumerate(tile_windows):
                patch = full_scene[top : top + 256, left : left + 256, :]
                if patch.shape[:2] != (256, 256):
                    raise ValueError("切块后尺寸异常，无法生成标准 256×256 AgriFM 输入。")
                sample_cubes[tile_index][time_index] = np.moveaxis(patch.astype(np.int16), -1, 0)

        tile_entries: list[dict[str, Any]] = []
        for sample_name, cube, (top, left) in zip(sample_names, sample_cubes, tile_windows, strict=False):
            sample_path = h5_root / f"{sample_name}.h5"
            with h5py.File(sample_path, "w") as handle:
                handle.create_dataset("S2", data=cube, compression="gzip", compression_opts=4)
            tile_entries.append(
                {
                    "sample_name": sample_name,
                    "top": int(top),
                    "left": int(left),
                    "height": 256,
                    "width": 256,
                }
            )

        manifest = {
            "kind": "anytime_to_agrifm_scene_tiles",
            "source_task_id": str(task["id"]),
            "source_task_type": task_type,
            "target_time": target_time or None,
            "tile_size": 256,
            "scenes": [
                {
                    "scene_name": scene_name,
                    "height": int(metadata["height"]),
                    "width": int(metadata["width"]),
                    "band_count": 10,
                    "time_count": len(selected_frames),
                    "selected_frames": frame_labels,
                    "tiles": tile_entries,
                }
            ],
            "runtime_note": "该派生包保存为覆盖整幅场景的 32 帧 S2 H5 切片，下游会按切片推理并自动拼回整图。",
        }
        manifest_path = export_root / "manifest.json"
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

        archive_path = self.store.upload_dir / f"anytime_to_agrifm_{task['id']}.zip"
        if archive_path.exists():
            archive_path.unlink()
        with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for sample_name in sample_names:
                archive.write(h5_root / f"{sample_name}.h5", arcname=f"{sample_name}.h5")
            archive.write(manifest_path, arcname=manifest_path.name)

        record_id = f"upload-anytime-agrifm-{str(task['id']).removeprefix('task-')}"
        upload_record = self.store.ensure_upload_record(
            record_id,
            archive_path.name,
            "agrifm_ready",
            str(archive_path.resolve()),
            owner_username=user.get("username"),
            visibility="private",
        )

        result_payload = dict(task.get("result") or {})
        result_payload["agrifm_ready"] = True
        result_payload["agrifm_ready_reason"] = "系统已根据当前 AnytimeFormer 结果派生出覆盖整幅场景的 32 帧 S2 H5 切片输入，耕地识别阶段会按切片推理并自动拼回整图。"
        result_payload["agrifm_candidate_dataset_id"] = upload_record["id"]
        self.store.update_task(task["id"], result=result_payload)
        self._log(
            task["id"],
            f"已生成 AgriFM 派生输入：{upload_record['filename']}（{len(sample_names)} 个覆盖整幅场景的 32 帧 S2 H5 切片，结果页会自动拼回整图）。",
        )
        return upload_record

    def _difference_rgb(self, left: np.ndarray, right: np.ndarray) -> np.ndarray:
        delta = np.abs(left.astype(np.float32) - right.astype(np.float32)).mean(axis=-1)
        max_value = float(delta.max())
        if max_value <= 0:
            norm = np.zeros_like(delta, dtype=np.float32)
        else:
            norm = delta / max_value
        red = (norm * 255).astype(np.uint8)
        green = (np.sqrt(norm) * 180).astype(np.uint8)
        blue = ((1.0 - norm) * 96).astype(np.uint8)
        return np.stack([red, green, blue], axis=-1)

    def _save_rgb_image(self, array: np.ndarray, target: Path) -> Path:
        target.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(array).save(target)
        return target

    def _compose_panel(self, images: list[np.ndarray], labels: list[str], target: Path, columns: int = 3) -> Path | None:
        if not images:
            return None

        tile_width = 290
        tile_height = 210
        gutter = 18
        header_height = 40
        columns = max(1, columns)
        rows = (len(images) + columns - 1) // columns
        canvas_width = columns * tile_width + (columns + 1) * gutter
        canvas_height = rows * (tile_height + header_height) + (rows + 1) * gutter

        canvas = Image.new("RGB", (canvas_width, canvas_height), "#06111d")
        draw = ImageDraw.Draw(canvas)
        font = self._open_font()

        for index, image in enumerate(images):
            row = index // columns
            col = index % columns
            origin_x = gutter + col * (tile_width + gutter)
            origin_y = gutter + row * (tile_height + header_height)

            panel = Image.fromarray(image).resize((tile_width, tile_height), RESAMPLING)
            canvas.paste(panel, (origin_x, origin_y + header_height))

            draw.rounded_rectangle(
                (
                    origin_x,
                    origin_y,
                    origin_x + tile_width,
                    origin_y + header_height - 8,
                ),
                radius=12,
                fill="#0b2136",
                outline="#20435f",
            )
            draw.text((origin_x + 14, origin_y + 12), labels[index], fill="#e9f8ff", font=font)

        canvas.save(target)
        return target

    def _create_anytime_montage(self, tif_paths: list[Path], bundle_root: Path) -> Path | None:
        selected = self._select_evenly(tif_paths, 6)
        images: list[np.ndarray] = []
        labels: list[str] = []
        for path in selected:
            rgb = self._load_anytime_rgb(path)
            if rgb is None:
                continue
            images.append(rgb)
            labels.append(self._extract_date_label(path))
        return self._compose_panel(images, labels, bundle_root / "anytime_montage.png", columns=3)

    def _create_anytime_focus(self, tif_paths: list[Path], bundle_root: Path) -> Path | None:
        if not tif_paths:
            return None
        focus_path = tif_paths[len(tif_paths) // 2]
        rgb = self._load_anytime_rgb(focus_path)
        if rgb is None:
            return None
        return self._compose_panel([rgb], [self._extract_date_label(focus_path)], bundle_root / "anytime_focus.png", columns=1)

    def _build_anytime_chart(self, tif_paths: list[Path]) -> dict[str, Any] | None:
        if not tif_paths:
            return None

        x_labels: list[str] = []
        red_values: list[float] = []
        green_values: list[float] = []
        nir_values: list[float] = []
        ndvi_values: list[float] = []

        for tif_path in tif_paths:
            array = tifffile.imread(tif_path).astype(np.float32)
            if array.ndim == 2:
                array = array[..., None]
            if array.ndim != 3:
                continue

            flat = array.reshape(-1, array.shape[-1])
            red_index = 3 if flat.shape[1] > 3 else 0
            green_index = 2 if flat.shape[1] > 2 else red_index
            nir_index = 7 if flat.shape[1] > 7 else flat.shape[1] - 1

            red = flat[:, red_index] / 10000.0
            green = flat[:, green_index] / 10000.0
            nir = flat[:, nir_index] / 10000.0
            ndvi = (nir - red) / (nir + red + 1e-6)

            x_labels.append(self._extract_date_label(tif_path)[5:])
            red_values.append(round(float(red.mean()), 4))
            green_values.append(round(float(green.mean()), 4))
            nir_values.append(round(float(nir.mean()), 4))
            ndvi_values.append(round(float(ndvi.mean()), 4))

        if not x_labels:
            return None

        return {
            "kind": "line",
            "title": "重建时序曲线",
            "subtitle": "按时间统计的全图平均反射率与 NDVI",
            "x_labels": x_labels,
            "series": [
                {"name": "Mean Red", "values": red_values, "color": "#ff8b8b"},
                {"name": "Mean Green", "values": green_values, "color": "#52d481"},
                {"name": "Mean NIR", "values": nir_values, "color": "#5db8ff"},
                {"name": "NDVI", "values": ndvi_values, "color": "#f2c15c"},
            ],
        }

    def _load_mask(self, path: Path) -> np.ndarray:
        array = np.asarray(Image.open(path))
        if array.ndim == 3:
            array = array[..., 0]
        return array.astype(np.uint8)

    def _load_agrifm_scene(self, source_h5: Path | None) -> tuple[np.ndarray | None, np.ndarray | None]:
        if source_h5 is None or not source_h5.exists():
            return None, None

        with h5py.File(source_h5, "r") as hf:
            if "S2" not in hf:
                return None, None
            cube = np.asarray(hf["S2"])
            label = np.asarray(hf["label"]) if "label" in hf else None

        if cube.ndim != 4:
            return None, label

        frame = cube[max(0, cube.shape[0] - 4) :].mean(axis=0)
        frame = np.moveaxis(frame, 0, -1)
        if frame.shape[-1] >= 4:
            rgb = frame[..., [3, 2, 1]]
        elif frame.shape[-1] >= 3:
            rgb = frame[..., [2, 1, 0]]
        else:
            rgb = np.repeat(frame[..., :1], 3, axis=-1)
        return self._normalise_rgb(rgb), label

    def _colorize_mask(self, mask: np.ndarray) -> np.ndarray:
        height, width = mask.shape
        canvas = np.zeros((height, width, 3), dtype=np.uint8)
        for value, (_label, rgb, _hex_color) in AGRIFM_LABEL_MAP.items():
            canvas[mask == value] = np.array(rgb, dtype=np.uint8)
        return canvas

    def _blend_overlay(self, scene: np.ndarray, color_mask: np.ndarray, alpha: float = 0.42) -> np.ndarray:
        overlay = scene.astype(np.float32)
        selector = np.any(color_mask > 0, axis=-1, keepdims=True)
        overlay = np.where(selector, overlay * (1 - alpha) + color_mask.astype(np.float32) * alpha, overlay)
        return np.clip(overlay, 0, 255).astype(np.uint8)

    def _load_agrifm_manifest(self, manifest_path: Path | None) -> dict[str, Any] | None:
        if manifest_path is None or not manifest_path.exists():
            return None
        try:
            payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            return None
        return payload if isinstance(payload, dict) else None

    def _stitch_agrifm_scene_from_manifest(
        self,
        manifest_path: Path | None,
        data_root: Path | None,
        mask_files: list[Path],
    ) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]:
        manifest = self._load_agrifm_manifest(manifest_path)
        if not manifest:
            return None, None, None

        mask_map = {
            path.stem.removesuffix("_pred"): path
            for path in mask_files
        }
        scenes = manifest.get("scenes")
        if not isinstance(scenes, list):
            return None, None, None

        selected_scene: dict[str, Any] | None = None
        selected_tiles: list[dict[str, Any]] = []
        for scene in scenes:
            tiles = scene.get("tiles")
            if not isinstance(tiles, list):
                continue
            available_tiles = [
                tile
                for tile in tiles
                if isinstance(tile, dict) and mask_map.get(str(tile.get("sample_name") or ""))
            ]
            if available_tiles:
                selected_scene = scene
                selected_tiles = available_tiles
                break

        if selected_scene is None or not selected_tiles:
            return None, None, None

        height = int(selected_scene.get("height") or 0)
        width = int(selected_scene.get("width") or 0)
        if height <= 0 or width <= 0:
            return None, None, None

        scene: np.ndarray | None = None
        label: np.ndarray | None = None
        source_h5_value = selected_scene.get("source_h5")
        if isinstance(source_h5_value, str) and source_h5_value:
            source_h5_path = Path(source_h5_value)
            if not source_h5_path.is_absolute():
                source_h5_path = manifest_path.parent / source_h5_path
            scene, label = self._load_agrifm_scene(source_h5_path)

        if scene is not None and scene.shape[:2] != (height, width):
            scene = np.asarray(Image.fromarray(scene).resize((width, height), RESAMPLING), dtype=np.uint8)
        if label is not None and label.shape != (height, width):
            resized = Image.fromarray(label.astype(np.uint8)).resize((width, height), Image.NEAREST)
            label = np.asarray(resized, dtype=np.uint8)

        class_count = max(2, max(AGRIFM_LABEL_MAP.keys()) + 1)
        mask_votes = np.zeros((height, width, class_count), dtype=np.uint16)
        tile_scene_accum = np.zeros((height, width, 3), dtype=np.float32)
        tile_scene_hits = np.zeros((height, width, 1), dtype=np.float32)
        label_votes = np.zeros((height, width, class_count), dtype=np.uint16)

        for tile in selected_tiles:
            sample_name = str(tile.get("sample_name") or "")
            top = int(tile.get("top") or 0)
            left = int(tile.get("left") or 0)
            mask_path = mask_map.get(sample_name)
            if mask_path is None:
                continue

            mask_tile = self._load_mask(mask_path)
            tile_height = min(mask_tile.shape[0], max(0, height - top))
            tile_width = min(mask_tile.shape[1], max(0, width - left))
            if tile_height <= 0 or tile_width <= 0:
                continue
            mask_tile = mask_tile[:tile_height, :tile_width]

            for class_id in range(class_count):
                mask_votes[top : top + tile_height, left : left + tile_width, class_id] += (
                    mask_tile == class_id
                ).astype(np.uint16)

            if scene is None and data_root is not None:
                tile_h5 = data_root / f"{sample_name}.h5"
                tile_scene, tile_label = self._load_agrifm_scene(tile_h5)
                if tile_scene is not None:
                    tile_scene = tile_scene[:tile_height, :tile_width]
                    tile_scene_accum[top : top + tile_height, left : left + tile_width] += tile_scene.astype(np.float32)
                    tile_scene_hits[top : top + tile_height, left : left + tile_width] += 1.0
                if label is None and tile_label is not None:
                    tile_label = tile_label[:tile_height, :tile_width]
                    for class_id in range(class_count):
                        label_votes[top : top + tile_height, left : left + tile_width, class_id] += (
                            tile_label == class_id
                        ).astype(np.uint16)

        if scene is None and np.any(tile_scene_hits > 0):
            safe_hits = np.clip(tile_scene_hits, 1.0, None)
            scene = np.clip(tile_scene_accum / safe_hits, 0, 255).astype(np.uint8)

        if scene is None:
            scene = np.full((height, width, 3), 18, dtype=np.uint8)

        if label is None and np.any(label_votes > 0):
            label = np.argmax(label_votes, axis=-1).astype(np.uint8)

        mask = np.argmax(mask_votes, axis=-1).astype(np.uint8)
        return scene, label, mask

    def _create_agrifm_visuals(
        self,
        output_dir: Path,
        bundle_root: Path,
        data_root: Path | None,
        manifest_path: Path | None = None,
    ) -> tuple[Path | None, Path | None, Path | None, Path | None, np.ndarray | None, np.ndarray | None]:
        mask_files = sorted(output_dir.rglob("*_pred.png"))
        if not mask_files:
            return None, None, None, None, None, None

        scene, label, stitched_mask = self._stitch_agrifm_scene_from_manifest(manifest_path, data_root, mask_files)
        if stitched_mask is not None:
            raw_mask_path = bundle_root / "stitched_pred.png"
            Image.fromarray(stitched_mask.astype(np.uint8)).save(raw_mask_path)
            mask = stitched_mask
        else:
            raw_mask_path = mask_files[0]
            mask = self._load_mask(raw_mask_path)
            sample_name = raw_mask_path.stem.removesuffix("_pred")
            source_h5 = data_root / f"{sample_name}.h5" if data_root is not None else None
            scene, label = self._load_agrifm_scene(source_h5)

        if scene is None:
            scene = np.full((mask.shape[0], mask.shape[1], 3), 18, dtype=np.uint8)
        elif scene.shape[:2] != mask.shape:
            scene = np.asarray(
                Image.fromarray(scene).resize((mask.shape[1], mask.shape[0]), RESAMPLING),
                dtype=np.uint8,
            )

        reference = None
        if label is not None:
            if label.shape != mask.shape:
                resized = Image.fromarray(label.astype(np.uint8)).resize((mask.shape[1], mask.shape[0]), Image.NEAREST)
                label = np.asarray(resized, dtype=np.uint8)
            reference = self._colorize_mask(label.astype(np.uint8))

        unique_count = int(np.unique(mask).size) if mask.size else 0
        positive_ratio = float((mask > 0).mean()) if mask.size else 0.0
        panel_mask_title = "识别掩膜"
        if unique_count <= 1 or positive_ratio < 0.02 or positive_ratio > 0.98:
            panel_mask_title = "识别掩膜（退化预测）"

        color_mask = self._colorize_mask(mask)
        overlay = self._blend_overlay(scene, color_mask)

        scene_path = bundle_root / "scene.png"
        overlay_path = bundle_root / "overlay.png"
        panel_path = bundle_root / "result_panel.png"
        Image.fromarray(scene).save(scene_path)
        Image.fromarray(overlay).save(overlay_path)

        panel_images = [scene, overlay, color_mask]
        panel_labels = ["整幅输入预览" if stitched_mask is not None else "输入影像", "结果叠加", panel_mask_title]
        self._compose_panel(panel_images, panel_labels, panel_path, columns=3)

        secondary_path: Path | None = None
        if reference is not None:
            secondary_path = bundle_root / "reference.png"
            self._compose_panel([reference], ["参考标注"], secondary_path, columns=1)
        else:
            secondary_path = overlay_path

        return raw_mask_path, panel_path, secondary_path, overlay_path, mask, label

    def _load_summary(self, output_dir: Path | None) -> dict[str, Any]:
        if output_dir is None:
            return {}
        summary_path = output_dir / "summary.json"
        if not summary_path.exists():
            return {}
        return json.loads(summary_path.read_text(encoding="utf-8"))

    def _classification_stats(self, mask: np.ndarray | None) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        if mask is None:
            return [], []

        unique, counts = np.unique(mask, return_counts=True)
        total = max(int(counts.sum()), 1)
        legend: list[dict[str, Any]] = []
        distribution: list[dict[str, Any]] = []

        for value, count in zip(unique.tolist(), counts.tolist()):
            label, _rgb, color = AGRIFM_LABEL_MAP.get(value, (f"鍒嗙被 {value}", (122, 138, 123), "#7A8A7B"))
            legend.append({"label": label, "color": color})
            distribution.append({"label": label, "value": round(count * 100 / total, 2)})

        return legend, distribution

    def _crop_metrics_table_payload(self, evaluation: dict[str, Any]) -> dict[str, Any]:
        """Doc-style table (类别 / precision / recall / F1 + 准确率 row) for crop inference metrics."""
        rows: list[dict[str, Any]] = []
        for row in sorted(evaluation.get("per_class_all") or [], key=lambda item: int(item.get("class_id", 0))):
            cid = int(row.get("class_id", 0))
            lab = str(row.get("label") or row.get("key") or "").strip()
            category = f"{cid}（{lab}）" if lab else str(cid)
            rows.append(
                {
                    "category": category,
                    "precision": round(float(row["precision"]), 2),
                    "recall": round(float(row["recall"]), 2),
                    "f1": round(float(row["f1"]), 2),
                }
            )
        acc = round(float(evaluation.get("overall_accuracy", 0.0)), 2)
        return {
            "title": "训练结果指标（推理评估）",
            "columns": ["类别", "精确度 precision", "召回率 recall", "F1 指数"],
            "rows": rows,
            "overall_accuracy": acc,
        }

    def _build_result(self, task: dict[str, Any], runner_result: RuntimeResult) -> dict[str, Any]:
        output_dir = self._output_dir(runner_result)
        task_root_raw = runner_result.artifacts.get("task_root")
        task_root = Path(task_root_raw) if task_root_raw else None
        bundle_root = self._bundle_root(task, output_dir, task_root)
        bundle_root.mkdir(parents=True, exist_ok=True)

        output_dirs_raw = runner_result.artifacts.get("output_dirs", {})
        output_dirs = [Path(path) for path in output_dirs_raw.values() if path]
        archive_path = self._archive_multiple_outputs(output_dirs or ([output_dir] if output_dir else []), bundle_root)
        log_path = self._write_log_file(task, bundle_root)
        summary = self._load_summary(output_dir)
        device = str(summary.get("device", runner_result.artifacts.get("device", "cpu")))
        dataset_kind = runner_result.artifacts.get("dataset_kind", "unknown")
        upload_record = self.store.get_upload(task.get("dataset_id"))
        upload_metadata = upload_record.get("metadata", {}) if upload_record else {}
        upload_display_name = str(upload_record.get("filename") or task.get("dataset_id")) if upload_record else str(task.get("dataset_id"))
        device_message = runner_result.artifacts.get("device_message")

        downloads: list[dict[str, str]] = []
        archive_url = self._static_url(archive_path)
        log_url = self._static_url(log_path)
        if archive_url:
            downloads.append({"name": "结果压缩包", "url": archive_url})
        if log_url:
            downloads.append({"name": "任务日志", "url": log_url})

        if task["model_family"] == "VegetationIndex":
            gallery = [
                {"label": item["label"], "image": item["image"]}
                for item in runner_result.artifacts.get("gallery", [])
                if item.get("image")
            ]
            return {
                "headline": "植被覆盖指数结果已生成",
                "map_layer": "index",
                "task_semantics": "vegetation_index",
                "metrics": [
                    {"label": "指数类型", "value": "/".join(runner_result.artifacts.get("index_names", ["NDVI", "EVI"]))},
                    {"label": "时间点", "value": str(len(runner_result.artifacts.get("series_labels", [])))},
                    {"label": "输入数据", "value": upload_display_name},
                ],
                "chart": runner_result.artifacts.get("chart"),
                "image_gallery": gallery,
                "table_rows": runner_result.artifacts.get("table_rows", []),
                "time_slices": runner_result.artifacts.get("time_slices", []),
                "value_range": runner_result.artifacts.get("value_ranges"),
                "runtime_note": (
                    f"当前公式：NDVI = {VEGETATION_FORMULAS['NDVI']}；EVI = {VEGETATION_FORMULAS['EVI']}。"
                    "系统会按输入量纲自动换算到反射率后再计算 EVI，并将可视化范围约束为 "
                    "NDVI [-1, 1]、EVI [-0.5, 2.5]，以避免异常值放大。"
                    "默认波段映射采用 Blue/Green/Red/NIR = 1/2/3/4（零基索引 0/1/2/3）。"
                ),
                "downloads": downloads
                + [
                    {"name": Path(path).name, "url": self._static_url(Path(path)) or ""}
                    for path in runner_result.artifacts.get("downloads", [])
                    if self._static_url(Path(path))
                ],
            }

        if task["model_family"] == "SalinityIndex":
            gallery = [
                {"label": item["label"], "image": item["image"]}
                for item in runner_result.artifacts.get("gallery", [])
                if item.get("image")
            ]
            return {
                "headline": "盐碱地指数结果已生成",
                "map_layer": "index",
                "task_semantics": "salinity_index",
                "metrics": [
                    {"label": "指数类型", "value": "/".join(runner_result.artifacts.get("index_names", ["NDSI", "CRSI"]))},
                    {"label": "时间点", "value": str(len(runner_result.artifacts.get("series_labels", [])))},
                    {"label": "输入数据", "value": upload_display_name},
                ],
                "chart": runner_result.artifacts.get("chart"),
                "image_gallery": gallery,
                "table_rows": runner_result.artifacts.get("table_rows", []),
                "time_slices": runner_result.artifacts.get("time_slices", []),
                "value_range": runner_result.artifacts.get("value_ranges"),
                "runtime_note": (
                    f"当前公式：NDSI = {SALINITY_FORMULAS['NDSI']}；CRSI = {SALINITY_FORMULAS['CRSI']}。"
                    "指数结果已约束到 [-1, 1] 显示范围，以避免异常像元干扰可视化。"
                    "高值表示盐分/胁迫更重，属于负向指标。"
                ),
                "downloads": downloads
                + [
                    {"name": Path(path).name, "url": self._static_url(Path(path)) or ""}
                    for path in runner_result.artifacts.get("downloads", [])
                    if self._static_url(Path(path))
                ],
                "limitations": ["不同文献对 NDSI / CRSI 存在不同定义，当前系统使用的是默认配置公式。"],
            }

        if task["model_family"] == "CropClassification":
            classification_map_path = Path(runner_result.artifacts["classification_map"])
            visualization_path = Path(runner_result.artifacts["visualization"])
            overlay_path = Path(runner_result.artifacts["overlay"]) if runner_result.artifacts.get("overlay") else None
            source_preview_path = Path(runner_result.artifacts["source_preview"]) if runner_result.artifacts.get("source_preview") else None
            area_rows = runner_result.artifacts.get("area_rows", [])
            evaluation = runner_result.artifacts.get("evaluation")
            training_summary = runner_result.artifacts.get("training_summary") or summary.get("training") or {}
            execution_mode = str(
                runner_result.artifacts.get("execution_mode")
                or summary.get("execution_mode")
                or "registered_inference"
            )
            best_validation = training_summary.get("best_validation", {}) if isinstance(training_summary, dict) else {}
            runtime_note = "标签映射采用 1=大豆、2=水稻、3=玉米。"
            limitations: list[str] = []
            if training_summary:
                if execution_mode == "registered_inference":
                    runtime_note += " 当前任务复用已注册最佳模型直接推理，以下训练/验证指标来自该模型的离线训练结果。"
                    runtime_note += (
                        f" 该模型训练阶段按 {training_summary.get('train_samples', 0)}/{training_summary.get('val_samples', 0)} 个切块划分训练/验证集，"
                        f"最佳权重来自第 {training_summary.get('best_epoch', 0)} 轮。"
                    )
                    runtime_note += (
                        f" 该模型训练前已过滤纯背景或前景占比低于 {round(float(training_summary.get('foreground_patch_threshold', 0.0)) * 100, 1)}% 的切块，"
                        "并从候选 patch 中随机采样。"
                    )
                    runtime_note += (
                        f" 该模型训练使用 AdamW + {str(training_summary.get('loss', {}).get('name', 'cross_entropy')).upper()}，"
                        f"采样策略为 {training_summary.get('sampler_strategy', 'uniform')}，"
                        f"共执行 {training_summary.get('completed_epochs', training_summary.get('epochs', 0))} 轮。"
                    )
                else:
                    runtime_note += (
                        f" 训练阶段按 {training_summary.get('train_samples', 0)}/{training_summary.get('val_samples', 0)} 个切块划分训练/验证集，"
                        f"最佳权重来自第 {training_summary.get('best_epoch', 0)} 轮。"
                    )
                    runtime_note += (
                        f" 训练前已过滤纯背景或前景占比低于 {round(float(training_summary.get('foreground_patch_threshold', 0.0)) * 100, 1)}% 的切块，"
                        "并从候选 patch 中随机采样。"
                    )
                    runtime_note += (
                        f" 当前训练使用 AdamW + {str(training_summary.get('loss', {}).get('name', 'cross_entropy')).upper()}，"
                        f"采样策略为 {training_summary.get('sampler_strategy', 'uniform')}，"
                        f"共执行 {training_summary.get('completed_epochs', training_summary.get('epochs', 0))} 轮。"
                    )
                if training_summary.get("augmentation", {}).get("enabled"):
                    runtime_note += " 训练过程中启用了几何增强，并按配置执行了非空掩膜裁剪。"
                limitations.append("验证指标来自肇源训练样本切块划分出的验证集，不等同于 597 研究区的真实泛化精度。")
            if evaluation is None:
                runtime_note += " 当前推理数据无真实标签，无法计算精度指标，仅展示分类图和面积统计。"
                limitations.append("当前推理数据无真实标签，无法计算 OA、mIoU 和混淆矩阵。")
            metrics = [
                {"label": "类别数", "value": "4"},
                {"label": "输入数据", "value": upload_display_name},
                {"label": "执行设备", "value": runner_result.artifacts.get("device", "cpu")},
            ]
            if training_summary:
                metrics.extend(
                    [
                        {"label": "训练块数", "value": str(training_summary.get("train_samples", 0))},
                        {"label": "验证块数", "value": str(training_summary.get("val_samples", 0))},
                        {"label": "最佳轮次", "value": str(training_summary.get("best_epoch", 0))},
                    ]
                )
                if best_validation:
                    metrics.extend(
                        [
                            {"label": "验证OA", "value": str(best_validation.get("overall_accuracy", 0.0))},
                            {"label": "验证mIoU", "value": str(best_validation.get("mIoU", 0.0))},
                        ]
                    )
            if evaluation is not None:
                metrics.extend(
                    [
                        {"label": "推理OA", "value": str(evaluation["overall_accuracy"])},
                        {"label": "推理mIoU", "value": str(evaluation["mIoU"])},
                    ]
                )
                for row in sorted(evaluation.get("per_class_all") or [], key=lambda item: int(item.get("class_id", 0))):
                    lab = str(row.get("label") or row.get("key") or "")
                    metrics.extend(
                        [
                            {"label": f"{lab}·精确率", "value": f'{float(row["precision"]):.4f}'},
                            {"label": f"{lab}·召回率", "value": f'{float(row["recall"]):.4f}'},
                            {"label": f"{lab}·F1", "value": f'{float(row["f1"]):.4f}'},
                        ]
                    )
            crop_payload: dict[str, Any] = {
                "headline": "作物分类结果已生成",
                "map_layer": "classification",
                "task_semantics": "classification",
                "metrics": metrics,
                "legend": [{"label": label, "color": color} for _key, (label, color) in CROP_LABELS.items()],
                "main_image": self._static_url(overlay_path) if overlay_path else self._static_url(visualization_path),
                "preview_image": self._static_url(source_preview_path) if source_preview_path else self._static_url(visualization_path),
                "secondary_image": self._static_url(visualization_path),
                "reference_image": self._static_url(Path(runner_result.artifacts["label_visualization"])) if runner_result.artifacts.get("label_visualization") else None,
                "image_gallery": [
                    item
                    for item in [
                        {
                            "label": "原始影像预览",
                            "image": self._static_url(source_preview_path) if source_preview_path else None,
                        },
                        {
                            "label": "分类预测",
                            "image": self._static_url(visualization_path),
                        },
                        {
                            "label": "标签真值",
                            "image": self._static_url(Path(runner_result.artifacts["label_visualization"]))
                            if runner_result.artifacts.get("label_visualization")
                            else None,
                        },
                        {
                            "label": "分类叠加图",
                            "image": self._static_url(overlay_path) if overlay_path else None,
                        },
                    ]
                    if item["image"]
                ],
                "table_rows": area_rows,
                "runtime_note": runtime_note,
                "limitations": limitations,
                "downloads": downloads
                + [
                    item
                    for item in [
                        {"name": "分类 GeoTIFF", "url": self._static_url(classification_map_path) or ""},
                        {"name": "分类叠加图", "url": self._static_url(overlay_path) or ""} if overlay_path else None,
                        {"name": "原始影像预览", "url": self._static_url(source_preview_path) or ""} if source_preview_path else None,
                        {"name": "分类预测", "url": self._static_url(visualization_path) or ""},
                        {
                            "name": "标签真值",
                            "url": self._static_url(Path(runner_result.artifacts["label_visualization"])) or "",
                        }
                        if runner_result.artifacts.get("label_visualization")
                        else None,
                        {"name": "面积统计表", "url": self._static_url(Path(runner_result.artifacts["area_csv"])) or ""},
                        {"name": "训练配置", "url": self._static_url(Path(runner_result.artifacts["config_path"])) or ""},
                        {"name": "训练曲线", "url": self._static_url(Path(runner_result.artifacts["loss_curve_path"])) or ""},
                        {"name": "训练摘要", "url": self._static_url(Path(runner_result.artifacts["training_summary_path"])) or ""},
                    ]
                    if item and item.get("url")
                ],
            }
            if isinstance(evaluation, dict):
                crop_payload["classification_metrics_table"] = self._crop_metrics_table_payload(evaluation)
            return crop_payload

        if task["model_family"] == "AnytimeFormer":
            task_type = self._normalise_anytime_task_type(task.get("task_type"))
            params = self._parse_anytime_params(task, runner_result)
            imputation_dir = Path(output_dirs_raw["imputation"]) if output_dirs_raw.get("imputation") else None
            reconstruction_dir = (
                Path(output_dirs_raw["reconstruction"]) if output_dirs_raw.get("reconstruction") else output_dir
            )
            imputed_tifs = self._collect_anytime_tifs(imputation_dir, "imputed_images")
            reconstructed_tifs = self._collect_anytime_tifs(reconstruction_dir, "reconstructed_images")
            target_tifs = self._pick_nearest_tif(reconstructed_tifs, params["target_time"])
            input_hdf_raw = runner_result.artifacts.get("input_hdf")
            input_ref_tif_raw = runner_result.artifacts.get("input_ref_tif")
            input_entries = self._load_anytime_input_entries(
                Path(input_hdf_raw) if input_hdf_raw else None,
                Path(input_ref_tif_raw) if input_ref_tif_raw else None,
                params["target_time"],
            )
            input_sequence = [item["label"] for item in input_entries]
            time_semantics = self._build_anytime_time_semantics(
                task_type,
                input_entries,
                params["target_time"] if task_type != ANYTIME_IMPUTATION_TASK else None,
                None,
                None,
            )

            chart = self._build_anytime_chart(imputed_tifs) if imputed_tifs else None
            headline: str
            metrics: list[dict[str, str]]
            notes: list[str] = []
            limitations: list[str] = []
            timeline = input_sequence

            before_path: Path | None = None
            after_path: Path | None = None
            reconstruction_path: Path | None = None
            reference_path: Path | None = None
            difference_path: Path | None = None
            comparison_path: Path | None = None
            timeseries_path: Path | None = None
            main_path: Path | None = None
            secondary_path: Path | None = None
            preview_path: Path | None = None
            overlay_path: Path | None = None
            completion_entry: dict[str, Any] | None = None
            reference_entry: dict[str, Any] | None = None

            source_panel_entries = self._select_evenly(input_entries, 6) if input_entries else []
            if source_panel_entries:
                timeseries_path = self._compose_panel(
                    [item["after_rgb"] for item in source_panel_entries],
                    [item["label"] for item in source_panel_entries],
                    bundle_root / "input_sequence_panel.png",
                    columns=3,
                )

            dataset_summary = upload_metadata.get("dataset_summary")
            runtime_hint = upload_metadata.get("runtime_hint")
            if dataset_summary:
                notes.append(str(dataset_summary))
            if runtime_hint:
                notes.append(str(runtime_hint))
            if device_message:
                notes.append(str(device_message))

            if task_type in {ANYTIME_IMPUTATION_TASK, ANYTIME_COMBINED_TASK}:
                completion_focus_tif = imputed_tifs[len(imputed_tifs) // 2] if imputed_tifs else None
                completion_focus_label = self._extract_date_label(completion_focus_tif) if completion_focus_tif else None
                completion_entry = self._find_anytime_entry(input_entries, completion_focus_label)
                completion_after = self._load_anytime_rgb(completion_focus_tif) if completion_focus_tif else None

                if completion_entry is not None and completion_after is not None:
                    before_path = self._save_rgb_image(completion_entry["before_rgb"], bundle_root / "completion_before.png")
                    after_path = self._save_rgb_image(completion_after, bundle_root / "completion_after.png")
                    difference_image = self._difference_rgb(completion_entry["before_rgb"], completion_after)
                    difference_path = self._save_rgb_image(difference_image, bundle_root / "completion_difference.png")
                    comparison_path = self._compose_panel(
                        [completion_entry["before_rgb"], completion_after, difference_image],
                        ["补全前", "补全后", "补全变化图"],
                        bundle_root / "completion_comparison.png",
                        columns=3,
                    )
                    notes.append("时序补全结果展示同一时刻的补全前、补全后和补全过程变化图。")
                else:
                    limitations.append("未能从输入 HDF 中恢复补全前对比图，仅保留补全后的输出结果。")
                    comparison_path = self._create_anytime_montage(imputed_tifs, bundle_root)
                    after_path = self._create_anytime_focus(imputed_tifs, bundle_root)

                if imputed_tifs:
                    completion_panel = self._compose_panel(
                        [self._load_anytime_rgb(path) for path in self._select_evenly(imputed_tifs, 6) if self._load_anytime_rgb(path) is not None],
                        [self._extract_date_label(path) for path in self._select_evenly(imputed_tifs, 6) if self._load_anytime_rgb(path) is not None],
                        bundle_root / "completion_sequence_panel.png",
                        columns=3,
                    )
                    if completion_panel is not None:
                        timeseries_path = completion_panel

            if task_type in {ANYTIME_RECONSTRUCTION_TASK, ANYTIME_COMBINED_TASK}:
                target_tif = target_tifs[0] if target_tifs else None
                reconstruction_rgb = self._load_anytime_rgb(target_tif) if target_tif else None
                if reconstruction_rgb is not None:
                    reconstruction_path = self._save_rgb_image(reconstruction_rgb, bundle_root / "reconstruction_output.png")
                    reference_entry = self._find_anytime_entry(input_entries, params["target_time"], exact_only=True)
                    if reference_entry is not None:
                        reference_path = self._save_rgb_image(reference_entry["after_rgb"], bundle_root / "reconstruction_reference.png")
                        reconstruction_difference = self._difference_rgb(reference_entry["after_rgb"], reconstruction_rgb)
                        reconstruction_difference_path = self._save_rgb_image(
                            reconstruction_difference,
                            bundle_root / "reconstruction_difference.png",
                        )
                        difference_path = reconstruction_difference_path
                        comparison_target = bundle_root / "reconstruction_comparison.png"
                        reconstruction_panel = self._compose_panel(
                            [reconstruction_rgb, reference_entry["after_rgb"], reconstruction_difference],
                            ["重建结果", "真实参考", "差异图"],
                            comparison_target,
                            columns=3,
                        )
                        if task_type == ANYTIME_RECONSTRUCTION_TASK:
                            comparison_path = reconstruction_panel
                        notes.append("目标时刻重建结果展示了目标时刻的模型输出、真实参考和差异图。")
                    else:
                        limitations.append("目标时刻在输入序列中没有真实参考影像，仅展示模型重建结果。")
                        reconstruction_panel = self._compose_panel(
                            [reconstruction_rgb],
                            [f"目标时刻 {params['target_time']}"],
                            bundle_root / "reconstruction_comparison.png",
                            columns=1,
                        )
                        if task_type == ANYTIME_RECONSTRUCTION_TASK:
                            comparison_path = reconstruction_panel
                        notes.append("当前样例没有目标时刻真实参考影像，因此未生成误差图。")
                else:
                    limitations.append("未检测到目标时刻重建输出文件。")

            if task.get("task_type") == "时序重建" and runner_result.artifacts.get("generated_dates"):
                gallery_items = [
                    {"label": item["label"], "image": self._static_url(Path(item["image"])) or ""}
                    for item in runner_result.artifacts.get("gallery_entries", [])
                    if item.get("image")
                ]
                series_dir = Path(output_dirs_raw["reconstruction_{}".format(runner_result.artifacts["generated_dates"][0])]) if output_dirs_raw else None
                derived_upload = None
                if series_dir is not None and series_dir.exists():
                    derived_upload = self._create_derived_upload(
                        task,
                        file_path=series_dir.parent,
                        filename=f"reconstruction_result_{task['id']}",
                        summary="由时序重建任务派生的多日期结果目录，可直接进入植被覆盖指数和盐碱地指数。",
                        compatible_modules=["植被覆盖指数", "盐碱地指数"],
                    )
                return {
                    "headline": "时序重建结果已生成",
                    "map_layer": "reconstruction",
                    "task_semantics": "reconstruction",
                    "metrics": [
                        {"label": "生成日期数", "value": str(len(runner_result.artifacts.get("generated_dates", [])))},
                        {"label": "起始时间", "value": str(runner_result.artifacts.get("start_date"))},
                        {"label": "结束时间", "value": str(runner_result.artifacts.get("end_date"))},
                        {"label": "时间间隔", "value": f"{runner_result.artifacts.get('interval_days')} 天"},
                        {"label": "执行设备", "value": str(runner_result.artifacts.get("device", device))},
                    ],
                    "generated_dates": runner_result.artifacts.get("generated_dates", []),
                    "image_gallery": gallery_items,
                    "input_sequence": input_sequence,
                    "input_dates": time_semantics["input_dates"],
                    "input_time_range": time_semantics["input_time_range"],
                    "date_source": time_semantics["date_source"],
                    "date_note": "当前任务按起始时间、结束时间和时间间隔批量生成重建影像。",
                    "runtime_note": runner_result.artifacts.get("runtime_note") or "系统已批量完成指定时间区间的重建。",
                    "downloads": downloads,
                    "source_dataset_id": derived_upload["id"] if derived_upload else None,
                }

            if task_type == ANYTIME_IMPUTATION_TASK:
                headline = "影像补全结果已生成"
                metrics = [
                    {"label": "输入时相", "value": str(len(input_sequence) or len(imputed_tifs))},
                    {"label": "补全输出", "value": str(len(imputed_tifs))},
                    {"label": "设备策略", "value": runner_result.artifacts.get("requested_device_label", "自动")},
                    {"label": "执行设备", "value": device},
                ]
                main_path = comparison_path or after_path
                secondary_path = timeseries_path
                preview_path = after_path or comparison_path
                overlay_path = difference_path
            elif task_type == ANYTIME_RECONSTRUCTION_TASK:
                headline = "目标时刻重建结果已生成"
                metrics = [
                    {"label": "输入时相", "value": str(len(input_sequence) or len(reconstructed_tifs))},
                    {"label": "目标时刻", "value": params["target_time"]},
                    {"label": "真实参考", "value": "有" if reference_path else "无"},
                    {"label": "设备策略", "value": runner_result.artifacts.get("requested_device_label", "自动")},
                    {"label": "执行设备", "value": device},
                ]
                main_path = comparison_path or reconstruction_path
                secondary_path = timeseries_path
                preview_path = reconstruction_path
                overlay_path = difference_path
                chart = None
            else:
                headline = "时序补全与目标时刻重建结果已生成"
                metrics = [
                    {"label": "输入时相", "value": str(len(input_sequence) or max(len(imputed_tifs), len(reconstructed_tifs)))},
                    {"label": "补全输出", "value": str(len(imputed_tifs))},
                    {"label": "目标时刻", "value": params["target_time"]},
                    {"label": "设备策略", "value": runner_result.artifacts.get("requested_device_label", "自动")},
                    {"label": "执行设备", "value": device},
                ]
                main_path = comparison_path or after_path
                secondary_path = reconstruction_path or timeseries_path
                preview_path = after_path or reconstruction_path
                overlay_path = difference_path

            main_url = self._static_url(main_path)
            secondary_url = self._static_url(secondary_path)
            comparison_url = self._static_url(comparison_path)
            timeseries_url = self._static_url(timeseries_path)
            before_url = self._static_url(before_path)
            after_url = self._static_url(after_path)
            reconstruction_url = self._static_url(reconstruction_path)
            reference_url = self._static_url(reference_path)
            difference_url = self._static_url(difference_path)
            preview_url = self._static_url(preview_path)
            overlay_url = self._static_url(overlay_path)
            time_semantics = self._build_anytime_time_semantics(
                task_type,
                input_entries,
                params["target_time"] if task_type != ANYTIME_IMPUTATION_TASK else None,
                completion_entry,
                reference_entry,
            )
            derived_upload = None
            if task_type == ANYTIME_IMPUTATION_TASK and imputation_dir is not None and imputation_dir.exists():
                imputed_result_dir = self._find_anytime_result_dir(imputation_dir, "imputed_images")
                if imputed_result_dir is None:
                    imputed_result_dir = imputation_dir
                derived_upload = self._create_derived_upload(
                    task,
                    file_path=imputed_result_dir,
                    filename=f"completion_result_{task['id']}",
                    summary="由影像补全任务派生的结果目录，可直接进入植被覆盖指数和盐碱地指数。",
                    compatible_modules=["植被覆盖指数", "盐碱地指数"],
                )
            return {
                "headline": headline,
                "map_layer": "reconstruction",
                "task_semantics": {
                    ANYTIME_IMPUTATION_TASK: "completion",
                    ANYTIME_RECONSTRUCTION_TASK: "reconstruction",
                    ANYTIME_COMBINED_TASK: "completion_reconstruction",
                }[task_type],
                "metrics": metrics,
                "chart": chart,
                "timeline": timeline,
                "input_sequence": input_sequence,
                "input_dates": time_semantics["input_dates"],
                "input_time_range": time_semantics["input_time_range"],
                "display_date": time_semantics["display_date"],
                "display_time_index": time_semantics["display_time_index"],
                "target_time": params["target_time"] if task_type != ANYTIME_IMPUTATION_TASK else None,
                "output_time_label": time_semantics["output_time_label"],
                "date_source": time_semantics["date_source"],
                "date_note": time_semantics["date_note"],
                "main_image": main_url,
                "secondary_image": secondary_url,
                "preview_image": preview_url,
                "overlay_image": overlay_url,
                "before_image": before_url,
                "after_image": after_url,
                "reconstruction_image": reconstruction_url,
                "reference_image": reference_url,
                "difference_image": difference_url,
                "comparison_panel": comparison_url,
                "timeseries_panel": timeseries_url,
                "runtime_note": " ".join(notes) if notes else "当前页面展示的是模型生成的任务结果。",
                "limitations": limitations,
                "downloads": downloads,
                "source_dataset_id": derived_upload["id"] if derived_upload else None,
            }

        data_root_raw = runner_result.artifacts.get("data_root")
        data_root = Path(data_root_raw) if data_root_raw else None
        manifest_path_raw = runner_result.artifacts.get("manifest_path")
        manifest_path = Path(manifest_path_raw) if manifest_path_raw else None
        raw_mask_path, panel_path, secondary_path, overlay_path, mask, label = self._create_agrifm_visuals(
            output_dir,
            bundle_root,
            data_root,
            manifest_path,
        )
        legend, distribution = self._classification_stats(mask)
        agreement_ratio: float | None = None
        difference_path: Path | None = None
        if mask is not None and label is not None:
            if label.shape != mask.shape:
                resized = Image.fromarray(label.astype(np.uint8)).resize((mask.shape[1], mask.shape[0]), Image.NEAREST)
                label = np.asarray(resized, dtype=np.uint8)
            agreement_ratio = round(float((mask == label).mean()) * 100, 2)
            diff_rgb = np.zeros((mask.shape[0], mask.shape[1], 3), dtype=np.uint8)
            diff_rgb[mask == label] = np.array([34, 84, 58], dtype=np.uint8)
            diff_rgb[mask != label] = np.array([238, 106, 92], dtype=np.uint8)
            difference_path = bundle_root / "label_difference.png"
            self._save_rgb_image(diff_rgb, difference_path)

        chart = None
        if distribution:
            chart = {
                "kind": "bar",
                "title": "区块面积占比",
                "subtitle": "根据预测掩膜统计的面积占比",
                "x_labels": [item["label"] for item in distribution],
                "series": [
                    {
                        "name": "占比",
                        "values": [item["value"] for item in distribution],
                        "color": None,
                    }
                ],
            }

        main_url = self._static_url(panel_path)
        secondary_url = self._static_url(secondary_path)
        overlay_url = self._static_url(overlay_path)
        difference_url = self._static_url(difference_path)
        checkpoint_mode = summary.get("checkpoint_mode", "unknown")
        postprocess_mode = summary.get("postprocess_mode", "raw")
        unique_count = int(np.unique(mask).size) if mask is not None and mask.size else 0
        positive_ratio = float((mask > 0).mean()) if mask is not None and mask.size else 0.0
        note_parts = ["当前页面展示的是耕地/作物地块识别结果。"]
        if dataset_kind == "official_example_dataset":
            note_parts.insert(0, "当前结果来自官方 AgriFM example_dataset 样本。")
        elif dataset_kind == "derived_anytime_scene":
            note_parts.insert(0, "当前结果来自由 AnytimeFormer 派生出的 AgriFM 输入切片包，结果页已自动拼回整图。")
        elif dataset_kind != "demo_satellite_scene":
            note_parts.insert(0, "当前结果来自用户上传数据。")
        if checkpoint_mode == "full_model":
            note_parts.append("本次推理加载了完整的下游 AgriFM checkpoint。")
        elif checkpoint_mode == "s2_encoder_remap":
            note_parts.append("当前推理已按 S2 编码器兼容方式加载公开基础权重，较纯兼容回退更接近真实 backbone 权重。")
        elif checkpoint_mode == "backbone_only_fallback":
            note_parts.append("当前推理使用公开基础权重的兼容模式，精度会受到明显限制。")
        if postprocess_mode == "scene_adaptive_gate":
            note_parts.append("检测到兼容模式下的单类退化后，系统对明显异常结果应用了场景自适应光谱门控。")
        elif postprocess_mode == "conservative_scene_gate":
            note_parts.append("检测到兼容模式下的单类退化后，系统对明显异常结果应用了保守的光谱门控后处理。")
        elif postprocess_mode == "fertile_scene_gate":
            note_parts.append("检测到研究区整体更接近高耕地占比场景后，系统对兼容模式结果应用了场景自适应光谱门控。")
        if runner_result.artifacts.get("label_available"):
            note_parts.append("参考标注面板直接来自输入 label，并未用来替换预测结果。")
        if agreement_ratio is not None:
            note_parts.append(f"当前预测与参考 label 的像素一致率为 {agreement_ratio:.2f}%。")
        if unique_count <= 1 or positive_ratio < 0.02 or positive_ratio > 0.98:
            note_parts.append("当前预测存在明显退化，因此页面保留原始预测掩膜供排查。")
        note = " ".join(note_parts)

        metrics = [
            {"label": "结果图层", "value": str(runner_result.artifacts.get('png_count', 0))},
            {"label": "识别类别", "value": str(max(len(legend), 1))},
            {"label": "执行设备", "value": device},
        ]
        if agreement_ratio is not None:
            metrics.append({"label": "一致率", "value": f"{agreement_ratio:.2f}%"})
        metrics.insert(2, {"label": "设备策略", "value": runner_result.artifacts.get("requested_device_label", "自动")})

        dataset_summary = upload_metadata.get("dataset_summary")
        runtime_hint = upload_metadata.get("runtime_hint")
        note_parts = []
        if dataset_summary:
            note_parts.append(str(dataset_summary))
        if runtime_hint:
            note_parts.append(str(runtime_hint))
        note_parts.append(note)
        if device_message:
            note_parts.append(str(device_message))

        return {
            "headline": "耕地/作物地块识别结果已生成",
            "map_layer": "classification",
            "task_semantics": "classification",
            "metrics": metrics,
            "legend": legend,
            "distribution": distribution,
            "chart": chart,
            "main_image": main_url,
            "secondary_image": secondary_url,
            "preview_image": main_url,
            "overlay_image": overlay_url,
            "reference_image": secondary_url if label is not None else None,
            "difference_image": difference_url,
            "runtime_note": " ".join(part for part in note_parts if part),
            "limitations": ["当前使用公开基础权重时，耕地识别结果仅能作为演示级输出。"] if checkpoint_mode != "full_model" else [],
            "downloads": downloads,
        }

    def _finalize_failure(self, task_id: str, runner_result: RuntimeResult | None) -> None:
        task = self.store.get_task(task_id)
        if task is None:
            return

        if runner_result is not None:
            self._log(task_id, runner_result.message)
            stderr = runner_result.artifacts.get("stderr")
            if stderr:
                self._log(task_id, f"stderr 摘录: {stderr[:280]}")
            missing_modules = runner_result.artifacts.get("missing_modules")
            if missing_modules:
                self._log(task_id, f"缺少依赖: {', '.join(str(item) for item in missing_modules)}")
            python_path = runner_result.artifacts.get("python_path")
            if python_path:
                self._log(task_id, f"解释器路径: {python_path}")
            runtime_error = runner_result.artifacts.get("error")
            if runtime_error:
                self._log(task_id, f"运行时诊断: {runtime_error[:280]}")
            weight_path = runner_result.artifacts.get("weight_path")
            if weight_path:
                self._log(task_id, f"权重路径: {weight_path}")

        self._log(task_id, "任务执行失败，请在任务中心查看日志后重试。")
        fresh = self.store.get_task(task_id) or task
        task_root_raw = runner_result.artifacts.get("task_root") if runner_result else None
        task_root = Path(task_root_raw) if task_root_raw else None
        bundle_root = self._bundle_root(fresh, self._output_dir(runner_result) if runner_result else None, task_root)
        self._write_log_file(fresh, bundle_root)
        error_message = runner_result.message if runner_result and runner_result.message else "任务执行失败，请在任务中心查看日志。"
        self.store.update_task(task_id, status="failed", progress=100, result=None, error_message=error_message)

    def _run(self, task_id: str) -> None:
        task = self.store.get_task(task_id)
        if task is None:
            return

        try:
            steps = [
                (18, "参数校验完成"),
                (42, "正在准备模型输入"),
                (71, "模型推理正在执行"),
                (92, "正在生成结果产物"),
            ]

            self.store.update_task(task_id, status="running", progress=12, error_message=None)

            for progress, message in steps:
                time.sleep(1.2)
                self._log(task_id, message)
                self.store.update_task(task_id, status="running", progress=progress, error_message=None)

            task = self.store.get_task(task_id)
            if task is None:
                return

            upload = self.store.get_upload(task["dataset_id"])
            if upload is None:
                runner_result = RuntimeResult(False, "invalid_input", "Task dataset record was not found.", {})
                self._finalize_failure(task_id, runner_result)
                return

            upload_path = Path(upload.get("file_path") or "")
            if not upload_path.exists():
                runner_result = RuntimeResult(False, "invalid_input", "Task input file does not exist. Re-upload the dataset and try again.", {})
                self._finalize_failure(task_id, runner_result)
                return

            runner_result: RuntimeResult | None = None
            if task["model_family"] == "AnytimeFormer":
                params = task.get("params", {}) if isinstance(task.get("params"), dict) else {}
                if task.get("task_type") == "时序重建" and params.get("start_date") and params.get("end_date"):
                    self._log(task_id, "开始按起止时间和时间间隔批量执行时序重建")
                    runner_result = self._run_anytime_time_series(task, upload)
                else:
                    self._log(task_id, "开始调用 AnytimeFormer 仓库执行推理")
                    runner_result = self.anytimeformer.run(task, upload)
            elif task["model_family"] == "VegetationIndex":
                self._log(task_id, "开始计算 NDVI / EVI 指数")
                runner_result = self._run_index_task(task, upload, "VegetationIndex")
            elif task["model_family"] == "SalinityIndex":
                self._log(task_id, "开始计算 NDSI / CRSI 指数")
                runner_result = self._run_index_task(task, upload, "SalinityIndex")
            elif task["model_family"] == "CropClassification":
                params = task.get("params", {}) if isinstance(task.get("params"), dict) else {}
                if self._crop_execution_mode(params) == "train_and_infer":
                    self._log(task_id, "开始执行 U-Net 作物分类训练与推理")
                else:
                    self._log(task_id, "开始执行 U-Net 作物分类推理（复用已注册最佳模型）")
                runner_result = self._run_crop_classification_task(task, upload)

            if runner_result and runner_result.ok:
                self._log(task_id, runner_result.message)
                stdout = runner_result.artifacts.get("stdout")
                if stdout:
                    self._log(task_id, f"stdout 摘录: {stdout[:280]}")
                if runner_result.artifacts.get("dataset_kind") in {"demo_structured_2019", "demo_satellite_scene"}:
                    self._log(task_id, "本次任务使用了系统内置的结构化演示数据。")

                self._log(task_id, "结果产物已归档，可在当前页面直接查看。")
                fresh_task = self.store.get_task(task_id) or task
                result = self._build_result(fresh_task, runner_result)
                self.store.update_task(task_id, status="completed", progress=100, result=result, error_message=None)
                return

            self._finalize_failure(task_id, runner_result)
        except Exception as exc:  # noqa: BLE001
            self._log(task_id, f"任务执行异常: {exc}")
            self._finalize_failure(task_id, None)
