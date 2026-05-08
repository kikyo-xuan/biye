from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
import zipfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import requests
import tifffile
from PIL import Image, ImageDraw

try:
    import py7zr
except ImportError:  # pragma: no cover
    py7zr = None


BASE_DIR = Path(__file__).resolve().parents[2]
PROJECT_ROOT = BASE_DIR.parent
MODEL_REPOS = PROJECT_ROOT / "model_repos"
RUNTIME_DATA = BASE_DIR / "data" / "runtime_assets"
RUNTIME_SHIMS = BASE_DIR / "runtime_shims"
FRONTEND_ASSETS = PROJECT_ROOT / "frontend" / "src" / "assets"

ANYTIME_IMPUTATION_TASK = "时序补全"
ANYTIME_RECONSTRUCTION_TASK = "任意时刻重建"
ANYTIME_COMBINED_TASK = "补全 + 重建"
AGRIFM_CROPLAND_TASK = "耕地/作物地块识别"
AGRIFM_OFFICIAL_WEIGHT_URL = "https://glass.hku.hk/casual/AgriFM/AgriFM.pth"
AGRIFM_OFFICIAL_DATASET_URL = "https://glass.hku.hk/casual/AgriFM/example_dataset.7z"


def _write_tifffile_raster(
    path: Path,
    array: np.ndarray,
    *,
    dtype: np.dtype | type | None = None,
    band_axis: int | None = None,
) -> None:
    raster = np.asarray(array, dtype=dtype) if dtype is not None else np.asarray(array)
    kwargs: dict[str, Any] = {"metadata": None}

    if raster.ndim == 3:
        if band_axis is None:
            raise ValueError("band_axis is required for 3D raster output")
        raster = np.moveaxis(raster, band_axis, 0)
        raster = np.ascontiguousarray(raster)
        kwargs.update({"planarconfig": "SEPARATE", "photometric": "MINISBLACK"})

    try:
        tifffile.imwrite(path, raster, compression="lzw", **kwargs)
    except ValueError as exc:
        if "imagecodecs" not in str(exc).lower():
            raise
        tifffile.imwrite(path, raster, **kwargs)


def _is_valid_multiband_tiff(path: Path, expected_bands: int) -> bool:
    if not path.exists():
        return False
    try:
        with tifffile.TiffFile(path) as tif:
            series = tif.series[0]
            return series.axes == "SYX" and len(series.shape) == 3 and series.shape[0] == expected_bands
    except Exception:  # noqa: BLE001
        return False


ANYTIMEFORMER_REQUIRED_MODULES = (
    "torch",
    "yaml",
    "h5py",
    "einops",
    "numpy",
    "tqdm",
    "tifffile",
    "imagecodecs",
)

AGRIFM_REQUIRED_MODULES = (
    "torch",
    "mmengine",
    "mmcv",
    "mmseg",
    "cv2",
    "skimage",
    "h5py",
    "numpy",
    "tqdm",
    "timm",
    "einops",
    "ftfy",
    "regex",
    "prettytable",
    "scipy",
)

try:
    LANCZOS = Image.Resampling.LANCZOS
except AttributeError:  # pragma: no cover
    LANCZOS = Image.LANCZOS


@dataclass
class RuntimeResult:
    ok: bool
    mode: str
    message: str
    artifacts: dict[str, Any]


def ensure_runtime_dirs() -> None:
    RUNTIME_DATA.mkdir(parents=True, exist_ok=True)
    RUNTIME_SHIMS.mkdir(parents=True, exist_ok=True)


def safe_rmtree(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path, ignore_errors=True)


def _tail(text: str, limit: int = 1200) -> str:
    if not text:
        return ""
    return text[-limit:]


def _prepend_pythonpath(env: dict[str, str], *paths: Path) -> dict[str, str]:
    prefixes = [str(path) for path in paths if path]
    current = env.get("PYTHONPATH", "")
    if current:
        prefixes.append(current)
    env["PYTHONPATH"] = os.pathsep.join(prefixes)
    return env


def _recommended_worker_count(max_workers: int = 4) -> int:
    cpu_total = os.cpu_count() or 2
    return max(1, min(max_workers, cpu_total // 2))


def _anytime_loader_settings(device: str) -> tuple[str, str]:
    if os.name == "nt":
        # Windows + 官方大样本在补全模式下使用多 worker 会触发 multiprocessing spawn 崩溃。
        # 这里统一回退到单进程数据加载，优先保证真实任务稳定完成。
        return ("1024" if device == "cuda" else "256"), "0"
    if device == "cuda":
        return "1024", str(_recommended_worker_count(4))
    return "256", "0"


def _agrifm_loader_settings(device: str, sample_count: int) -> tuple[int, int]:
    if device != "cuda":
        return 1, 0

    batch_size = min(4, max(1, sample_count))
    if sample_count <= 1:
        return batch_size, 0
    return batch_size, _recommended_worker_count(4)


def _local_torch_probe() -> dict[str, Any]:
    payload: dict[str, Any] = {
        "python_path": sys.executable,
        "missing_modules": [],
        "cuda_available": False,
        "device": "cpu",
    }

    if importlib.util.find_spec("torch") is None:
        payload["missing_modules"] = ["torch"]
        return payload

    try:
        import torch

        payload["torch"] = torch.__version__
        payload["cuda_available"] = bool(torch.cuda.is_available())
        payload["device"] = "cuda" if payload["cuda_available"] else "cpu"
    except Exception as exc:  # noqa: BLE001
        payload["error"] = str(exc)
        payload["cuda_available"] = False
        payload["device"] = "cpu"

    return payload


def _parse_input_date(raw_value: str | None, default_value: str) -> datetime:
    if raw_value:
        try:
            return datetime.fromisoformat(str(raw_value)[:10])
        except ValueError:
            pass
    return datetime.fromisoformat(default_value)


def _normalise_anytime_task_type(raw_value: str | None) -> str:
    mapping = {
        "缺失补全": ANYTIME_IMPUTATION_TASK,
        "时序补全": ANYTIME_IMPUTATION_TASK,
        "影像补全": ANYTIME_IMPUTATION_TASK,
        "任意时刻重建": ANYTIME_RECONSTRUCTION_TASK,
        "目标时刻重建": ANYTIME_RECONSTRUCTION_TASK,
        "时序重建": ANYTIME_RECONSTRUCTION_TASK,
        "补全 + 重建": ANYTIME_COMBINED_TASK,
        "补全+重建": ANYTIME_COMBINED_TASK,
    }
    return mapping.get(raw_value or "", ANYTIME_RECONSTRUCTION_TASK)


def _normalise_device_preference(raw_value: Any) -> str:
    mapping = {
        "auto": "auto",
        "自动": "auto",
        "cpu": "cpu",
        "仅cpu": "cpu",
        "force_cpu": "cpu",
        "gpu": "gpu",
        "cuda": "gpu",
        "仅gpu": "gpu",
        "force_gpu": "gpu",
    }
    normalized = mapping.get(str(raw_value or "").strip().lower())
    return normalized or "auto"


def _resolve_device_request(raw_value: Any, cuda_available: bool) -> dict[str, str]:
    requested = _normalise_device_preference(raw_value)
    if requested == "cpu":
        return {
            "requested_device": "cpu",
            "requested_device_label": "仅 CPU",
            "device": "cpu",
            "device_message": "本次任务按用户选择强制使用 CPU 推理。",
        }
    if requested == "gpu":
        if cuda_available:
            return {
                "requested_device": "gpu",
                "requested_device_label": "优先 GPU",
                "device": "cuda",
                "device_message": "本次任务按用户选择使用 GPU 推理。",
            }
        return {
            "requested_device": "gpu",
            "requested_device_label": "优先 GPU",
            "device": "cpu",
            "device_message": "已请求 GPU，但当前运行环境未检测到可用 CUDA，系统已自动回退到 CPU。",
        }
    return {
        "requested_device": "auto",
        "requested_device_label": "自动",
        "device": "cuda" if cuda_available else "cpu",
        "device_message": "",
    }


class RealAnytimeFormerRunner:
    def __init__(self) -> None:
        self.repo_root = MODEL_REPOS / "AnytimeFormer"
        self.runtime_root = RUNTIME_DATA / "anytimeformer"
        self.runtime_root.mkdir(parents=True, exist_ok=True)
        self.env_root = BASE_DIR / "model_envs" / "anytimeformer"
        self.saved_model = self.repo_root / "work_dir" / "Germany" / "best_model_anytime.ckpt"
        self.config_path = (
            self.repo_root / "configs" / "Germany" / "anytime" / "AnytimeFormer-Germany-40%-r8-128-wTV.yaml"
        )
        self._runtime_probe_cache: dict[str, Any] | None = None
        self._demo_assets_cache: dict[str, Path] | None = None

    @property
    def available(self) -> bool:
        return self.repo_root.exists()

    def _build_demo_bundle(self, height: int = 64, width: int = 64) -> dict[str, np.ndarray]:
        timesteps = 54
        aux_timesteps = 120
        bands = 10

        yy, xx = np.mgrid[0:height, 0:width]
        field_map = ((xx // 12) + (yy // 14) + ((xx + yy) // 18)) % 4
        phase = np.linspace(0.02, 0.98, timesteps, dtype=np.float32)
        peaks = np.array([0.24, 0.38, 0.56, 0.72], dtype=np.float32)
        widths = np.array([0.16, 0.18, 0.16, 0.18], dtype=np.float32)

        profiles: list[np.ndarray] = []
        for index in range(4):
            growth = np.exp(-((phase - peaks[index]) / widths[index]) ** 2)
            senescence = np.clip((phase - peaks[index]) / max(1e-6, 1.0 - peaks[index]), 0, 1)

            coastal = 0.07 + 0.02 * (1 - growth)
            blue = 0.08 + 0.03 * (1 - growth)
            green = 0.11 + 0.13 * growth
            red = 0.08 + 0.06 * (1 - growth) + 0.02 * senescence
            rededge1 = 0.13 + 0.20 * growth
            rededge2 = 0.16 + 0.24 * growth
            rededge3 = 0.18 + 0.28 * growth
            nir = 0.26 + 0.42 * growth
            swir1 = 0.18 + 0.09 * (1 - growth) + 0.05 * senescence
            swir2 = 0.14 + 0.08 * (1 - growth) + 0.06 * senescence

            profile = np.stack(
                [coastal, blue, green, red, rededge1, rededge2, rededge3, nir, swir1, swir2],
                axis=-1,
            )
            profiles.append(profile)

        profile_stack = np.stack(profiles, axis=0)
        sample_count = height * width
        flat_labels = field_map.reshape(-1)
        x_norm = (xx.reshape(-1) / max(width - 1, 1)).astype(np.float32)
        y_norm = (yy.reshape(-1) / max(height - 1, 1)).astype(np.float32)
        spatial_factor = (
            0.92
            + 0.10 * np.sin((x_norm * 3.2) + (y_norm * 2.7))
            + 0.06 * np.cos((x_norm - y_norm) * 4.1)
        ).astype(np.float32)
        spatial_factor = np.clip(spatial_factor, 0.8, 1.16)

        curves = profile_stack[flat_labels] * spatial_factor[:, None, None]
        texture = (
            0.012 * np.sin((x_norm[:, None, None] * 9.0) + (phase[None, :, None] * 5.4))
            + 0.010 * np.cos((y_norm[:, None, None] * 7.0) - (phase[None, :, None] * 4.1))
        ).astype(np.float32)
        values_float = np.clip(curves + texture, 0.02, 0.92)
        values = np.clip(values_float * 10000.0, 0, 10000).astype(np.uint16)

        cloud_prob = (0.06 + 0.18 * (0.5 + 0.5 * np.sin(phase * np.pi * 3.0))).astype(np.float32)
        spatial_cloud = (0.32 + 0.20 * (0.5 + 0.5 * np.cos((x_norm + y_norm) * np.pi * 2.0))).astype(np.float32)
        rng = np.random.default_rng(27)
        random_missing = rng.random((sample_count, timesteps, 1)).astype(np.float32)
        missing_mask = np.ones((sample_count, timesteps, bands), dtype=np.uint8)
        selector = random_missing < (cloud_prob[None, :, None] * spatial_cloud[:, None, None])
        missing_mask[selector.repeat(bands, axis=2)] = 0
        indicating_mask = np.ones_like(missing_mask, dtype=np.uint8)

        aux_days = np.linspace(1, 365, aux_timesteps, dtype=np.float32)
        aux_features = np.stack(
            [
                np.sin(2 * np.pi * aux_days / 365.0),
                np.cos(2 * np.pi * aux_days / 365.0),
            ],
            axis=-1,
        ).astype(np.float32)
        x_aux = np.repeat(aux_features[None, :, :], sample_count, axis=0)

        valid_float = values.astype(np.float32) / 10000.0
        valid_float = np.where(missing_mask == 1, valid_float, np.nan)
        x_mean = np.nanmean(valid_float.reshape(-1, bands), axis=0, keepdims=True).astype(np.float32)
        x_std = np.nanstd(valid_float.reshape(-1, bands), axis=0, keepdims=True).astype(np.float32)
        x_std[x_std == 0] = 1.0
        x_aux_mean = x_aux.reshape(-1, 2).mean(axis=0, keepdims=True).astype(np.float32)
        x_aux_std = x_aux.reshape(-1, 2).std(axis=0, keepdims=True).astype(np.float32)
        x_aux_std[x_aux_std == 0] = 1.0

        ref_index = timesteps // 2
        ref_tif = values[:, ref_index, :].reshape(height, width, bands)

        return {
            "ref_tif": ref_tif,
            "X": values,
            "X_aux": x_aux,
            "date": np.linspace(1, 365, timesteps, dtype=np.uint16),
            "date_aux": aux_days.astype(np.uint16),
            "X_mean": x_mean,
            "X_std": x_std,
            "X_aux_mean": x_aux_mean,
            "X_aux_std": x_aux_std,
            "missing_mask": missing_mask,
            "indicating_mask": indicating_mask,
        }

    def prepare_demo_assets(self) -> dict[str, Path]:
        ensure_runtime_dirs()
        ref_tif = self.runtime_root / "S2_L2A_20190208.tif"
        hdf_path = self.runtime_root / "demo_anytime.hdf"
        if self._demo_assets_cache and all(path.exists() for path in self._demo_assets_cache.values()):
            return self._demo_assets_cache
        if hdf_path.exists() and _is_valid_multiband_tiff(ref_tif, expected_bands=10):
            self._demo_assets_cache = {"ref_tif": ref_tif, "hdf": hdf_path}
            return self._demo_assets_cache

        bundle = self._build_demo_bundle()

        _write_tifffile_raster(ref_tif, bundle["ref_tif"], dtype=np.uint16, band_axis=-1)

        with h5py.File(hdf_path, "w") as hf:
            data_group = hf.create_group("data")
            mask_group = hf.create_group("mask")
            data_group.create_dataset("X", data=bundle["X"], compression="gzip", compression_opts=6)
            data_group.create_dataset("date", data=bundle["date"])
            data_group.create_dataset("X_aux", data=bundle["X_aux"], compression="gzip", compression_opts=6)
            data_group.create_dataset("date_aux", data=bundle["date_aux"])
            data_group.create_dataset("X_aux_mean", data=bundle["X_aux_mean"])
            data_group.create_dataset("X_aux_std", data=bundle["X_aux_std"])
            data_group.create_dataset("X_mean_40%", data=bundle["X_mean"])
            data_group.create_dataset("X_std_40%", data=bundle["X_std"])
            mask_group.create_dataset(
                "missing_mask_40%",
                data=bundle["missing_mask"],
                compression="gzip",
                compression_opts=6,
            )
            mask_group.create_dataset(
                "indicating_mask_40%",
                data=bundle["indicating_mask"],
                compression="gzip",
                compression_opts=6,
            )

        self._demo_assets_cache = {"ref_tif": ref_tif, "hdf": hdf_path}
        return self._demo_assets_cache

    def _candidate_pythons(self) -> list[Path]:
        candidates = [
            self.env_root / "Scripts" / "python.exe",
            self.env_root / "python.exe",
            Path(sys.executable),
        ]

        ordered: list[Path] = []
        for candidate in candidates:
            if candidate.exists() and candidate not in ordered:
                ordered.append(candidate)
        return ordered

    def _probe_python(self, python_path: Path) -> dict[str, Any]:
        script = f"""
import importlib.util
import json
import sys

modules = {list(ANYTIMEFORMER_REQUIRED_MODULES)!r}
payload = {{
    "python": sys.version.split()[0],
    "missing_modules": [name for name in modules if importlib.util.find_spec(name) is None],
}}

try:
    import torch
    payload["torch"] = torch.__version__
    payload["cuda_available"] = bool(torch.cuda.is_available())
except Exception as exc:
    payload["torch_error"] = str(exc)
    payload["cuda_available"] = False

print(json.dumps(payload, ensure_ascii=False))
"""

        env = os.environ.copy()
        _prepend_pythonpath(env, self.repo_root, self.env_root / "Lib" / "site-packages")

        result = subprocess.run(
            [str(python_path), "-c", script],
            cwd=self.repo_root,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
            timeout=60,
        )
        if result.returncode != 0:
            return {
                "python_path": str(python_path),
                "error": _tail(result.stderr or result.stdout, 400),
                "missing_modules": list(ANYTIMEFORMER_REQUIRED_MODULES),
                "cuda_available": False,
                "device": "cpu",
            }

        try:
            payload = json.loads(result.stdout.strip())
        except json.JSONDecodeError:
            payload = {
                "python_path": str(python_path),
                "error": _tail(result.stdout, 400),
                "missing_modules": list(ANYTIMEFORMER_REQUIRED_MODULES),
                "cuda_available": False,
                "device": "cpu",
            }
        payload["python_path"] = str(python_path)
        payload["device"] = "cuda" if payload.get("cuda_available") else "cpu"
        return payload

    def _find_ready_python(self) -> tuple[Path | None, dict[str, Any]]:
        last_probe: dict[str, Any] = {
            "error": "未找到可用的 AnytimeFormer 推理环境。",
            "missing_modules": list(ANYTIMEFORMER_REQUIRED_MODULES),
            "cuda_available": False,
            "device": "cpu",
        }
        best_probe = last_probe
        best_score = (1, len(ANYTIMEFORMER_REQUIRED_MODULES), float("inf"))

        for index, candidate in enumerate(self._candidate_pythons()):
            probe = self._probe_python(candidate)
            if not probe.get("error") and not probe.get("missing_modules"):
                return candidate, probe
            score = (
                1 if probe.get("error") else 0,
                len(probe.get("missing_modules") or []),
                index,
            )
            if score < best_score:
                best_probe = probe
                best_score = score
            last_probe = probe
        if best_probe is not last_probe or self._candidate_pythons():
            return None, best_probe
        return None, last_probe

    def runtime_probe(self) -> dict[str, Any]:
        if self._runtime_probe_cache is not None:
            return dict(self._runtime_probe_cache)
        python_path, probe = self._find_ready_python()
        payload = {
            "repo_root": str(self.repo_root),
            "config_path": str(self.config_path),
            "weight_path": str(self.saved_model),
            "python_path": str(python_path) if python_path else probe.get("python_path"),
            "ready": bool(python_path) and self.available and self.config_path.exists() and self.saved_model.exists(),
            **probe,
        }
        self._runtime_probe_cache = payload
        return dict(payload)

    def _extract_bundle(self, source_path: Path, task_id: str) -> Path:
        extract_root = self.runtime_root / "resolved_inputs" / task_id
        safe_rmtree(extract_root)
        extract_root.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(source_path) as archive:
            archive.extractall(extract_root)
        return extract_root

    def _find_files(self, root: Path, suffixes: set[str]) -> list[Path]:
        return sorted(
            path
            for path in root.rglob("*")
            if path.is_file() and path.suffix.lower() in suffixes
        )

    def _pick_candidate(self, candidates: list[Path], stem_hint: str | None = None, tokens: tuple[str, ...] = ()) -> Path | None:
        if not candidates:
            return None
        if stem_hint:
            same_stem = [path for path in candidates if path.stem == stem_hint]
            if same_stem:
                return same_stem[0]
        lowered_tokens = tuple(token.lower() for token in tokens)
        for path in candidates:
            lower_name = path.name.lower()
            if any(token in lower_name for token in lowered_tokens):
                return path
        return candidates[0]

    def _validate_uploaded_hdf(self, hdf_path: Path) -> None:
        with h5py.File(hdf_path, "r") as hf:
            required = ("data/X", "data/date", "mask/indicating_mask_40%")
            missing = [item for item in required if item not in hf]
            if missing:
                raise ValueError(f"HDF 缺少关键数据集: {', '.join(missing)}")
            if len(hf["data/X"].shape) != 3:
                raise ValueError(f"data/X 维度异常: {hf['data/X'].shape}")

    def resolve_uploaded_assets(self, upload: dict[str, Any], task_id: str) -> dict[str, Path]:
        source_path = Path(upload.get("file_path") or "")
        if not source_path.exists():
            raise FileNotFoundError(f"未找到输入文件: {source_path}")

        suffix = source_path.suffix.lower()
        if suffix == ".zip":
            source_root = self._extract_bundle(source_path, task_id)
            hdf_candidates = self._find_files(source_root, {".hdf", ".h5"})
            tif_candidates = self._find_files(source_root, {".tif", ".tiff"})
            hdf_path = self._pick_candidate(hdf_candidates)
            ref_tif_path = self._pick_candidate(tif_candidates, tokens=("ref", "s2_", "l2a"))
        elif suffix in {".hdf", ".h5"}:
            source_root = source_path.parent
            hdf_path = source_path
            ref_tif_path = self._pick_candidate(
                self._find_files(source_root, {".tif", ".tiff"}),
                stem_hint=source_path.stem,
                tokens=("ref", "s2_", "l2a"),
            )
        elif suffix in {".tif", ".tiff"}:
            source_root = source_path.parent
            ref_tif_path = source_path
            hdf_path = self._pick_candidate(
                self._find_files(source_root, {".hdf", ".h5"}),
                stem_hint=source_path.stem,
            )
        else:
            raise ValueError(f"不支持的 AnytimeFormer 输入格式: {suffix or '未知'}")

        if hdf_path is None or ref_tif_path is None:
            raise ValueError("AnytimeFormer 输入需同时提供 HDF/H5 与参考 TIF")

        self._validate_uploaded_hdf(hdf_path)
        return {"hdf": hdf_path, "ref_tif": ref_tif_path}

    def _normalise_task_params(self, task: dict[str, Any]) -> dict[str, Any]:
        raw_params = task.get("params") if isinstance(task.get("params"), dict) else {}
        target_date = _parse_input_date(raw_params.get("target_time"), "2019-02-20")

        return {
            "target_time": target_date.strftime("%Y-%m-%d"),
            "target_doy": int(target_date.strftime("%j")),
            "device_preference": _normalise_device_preference(raw_params.get("device_preference")),
        }

    def _build_run_specs(self, task_type: str, params: dict[str, Any]) -> list[dict[str, Any]]:
        if task_type == ANYTIME_IMPUTATION_TASK:
            return [{"name": "imputation", "mode": "test", "label": ANYTIME_IMPUTATION_TASK}]
        if task_type == ANYTIME_RECONSTRUCTION_TASK:
            return [
                {
                    "name": "reconstruction",
                    "mode": "test_anytime",
                    "label": ANYTIME_RECONSTRUCTION_TASK,
                    "anytime_output": [params["target_doy"], params["target_doy"], 1],
                }
            ]
        return [
            {"name": "imputation", "mode": "test", "label": ANYTIME_IMPUTATION_TASK},
            {
                "name": "reconstruction",
                "mode": "test_anytime",
                "label": ANYTIME_RECONSTRUCTION_TASK,
                "anytime_output": [params["target_doy"], params["target_doy"], 1],
            },
        ]

    def _run_once(
        self,
        task_root: Path,
        spec: dict[str, Any],
        assets: dict[str, Path],
        python_path: Path,
        device: str,
        inference_batch_size: str,
        num_workers: str,
        env: dict[str, str],
        probe: dict[str, Any],
    ) -> tuple[Path, subprocess.CompletedProcess[str], int] | RuntimeResult:
        work_root = task_root / spec["name"]
        safe_rmtree(work_root)
        work_root.mkdir(parents=True, exist_ok=True)

        command = [
            str(python_path),
            "main.py",
            "--config_path",
            str(self.config_path),
            "--work_dir",
            str(work_root),
            "--original_dataset_path",
            str(assets["hdf"]),
            "--ref_tif_path",
            str(assets["ref_tif"]),
            "--mode",
            spec["mode"],
            "--saved_model_path",
            str(self.saved_model),
            "--device",
            device,
            "--inference_batch_size",
            inference_batch_size,
            "--num_workers",
            num_workers,
        ]
        anytime_output = spec.get("anytime_output")
        if anytime_output:
            command.extend(["--anytime_ouput", *[str(value) for value in anytime_output]])

        timeout_seconds = 5400 if device == "cpu" else 1800
        try:
            result = subprocess.run(
                command,
                cwd=self.repo_root,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=env,
                timeout=timeout_seconds,
            )
        except subprocess.TimeoutExpired as exc:
            return RuntimeResult(
                False,
                "execution_timeout",
                f"AnytimeFormer {spec['label']}推理超时（>{timeout_seconds // 60} 分钟）。",
                {
                    "stdout": _tail(exc.stdout or ""),
                    "stderr": _tail(exc.stderr or ""),
                    "weight_path": str(self.saved_model),
                    "config_path": str(self.config_path),
                    "device": device,
                    "stage": spec["name"],
                    "timeout_seconds": timeout_seconds,
                    **probe,
                },
            )

        if result.returncode != 0:
            return RuntimeResult(
                False,
                "execution_failed",
                f"AnytimeFormer {spec['label']}推理失败，请查看日志摘录。",
                {
                    "stdout": _tail(result.stdout),
                    "stderr": _tail(result.stderr),
                    "weight_path": str(self.saved_model),
                    "config_path": str(self.config_path),
                    "device": device,
                    "stage": spec["name"],
                    **probe,
                },
            )

        inference_dirs = sorted(work_root.rglob("inference"), key=lambda item: item.stat().st_mtime, reverse=True)
        if not inference_dirs:
            return RuntimeResult(
                False,
                "missing_output",
                f"AnytimeFormer {spec['label']}未生成 inference 输出目录。",
                {
                    "stdout": _tail(result.stdout),
                    "stderr": _tail(result.stderr),
                    "weight_path": str(self.saved_model),
                    "config_path": str(self.config_path),
                    "device": device,
                    "stage": spec["name"],
                    **probe,
                },
            )

        inference_dir = inference_dirs[0]
        tif_count = len(list(inference_dir.rglob("*.tif")))
        return inference_dir, result, tif_count

    def run(self, task: dict[str, Any] | str, upload: dict[str, Any] | None = None) -> RuntimeResult:
        task_id = task["id"] if isinstance(task, dict) else str(task)
        task_payload = task if isinstance(task, dict) else {"id": task_id}
        task_type = _normalise_anytime_task_type(task_payload.get("task_type"))

        if not self.available:
            return RuntimeResult(False, "missing_repo", "未找到 AnytimeFormer 仓库。", {})
        if not self.config_path.exists():
            return RuntimeResult(False, "missing_config", "未找到 AnytimeFormer 配置文件。", {})
        if not self.saved_model.exists():
            return RuntimeResult(False, "missing_weight", "未找到 AnytimeFormer 权重文件。", {})

        probe = self.runtime_probe()
        python_path_raw = probe.get("python_path")
        python_path = Path(python_path_raw) if python_path_raw else None
        missing_modules = list(probe.get("missing_modules") or [])
        if python_path is None or missing_modules or probe.get("error"):
            return RuntimeResult(
                False,
                "missing_dependency",
                "AnytimeFormer 运行环境缺少依赖。",
                {
                    "missing_modules": missing_modules,
                    "python_path": python_path_raw,
                    "error": probe.get("error"),
                    **probe,
                },
            )

        try:
            assets = self.resolve_uploaded_assets(upload, task_id) if upload else self.prepare_demo_assets()
        except Exception as exc:  # noqa: BLE001
            return RuntimeResult(False, "invalid_input", f"AnytimeFormer 输入解析失败: {exc}", {})
        normalised_params = self._normalise_task_params(task_payload)
        task_root = BASE_DIR / "results" / "anytimeformer" / task_id
        safe_rmtree(task_root)
        task_root.mkdir(parents=True, exist_ok=True)

        device_selection = _resolve_device_request(normalised_params.get("device_preference"), bool(probe.get("cuda_available")))
        device = device_selection["device"]
        inference_batch_size, num_workers = _anytime_loader_settings(device)

        env = os.environ.copy()
        env["PYTHONIOENCODING"] = "utf-8"
        _prepend_pythonpath(env, RUNTIME_SHIMS, self.repo_root, self.env_root / "Lib" / "site-packages")

        output_dirs: dict[str, str] = {}
        tif_counts: dict[str, int] = {}
        stdout_chunks: list[str] = []
        for spec in self._build_run_specs(task_type, normalised_params):
            outcome = self._run_once(task_root, spec, assets, python_path, device, inference_batch_size, num_workers, env, probe)
            if isinstance(outcome, RuntimeResult):
                return outcome

            inference_dir, result, tif_count = outcome
            output_dirs[spec["name"]] = str(inference_dir)
            tif_counts[spec["name"]] = tif_count
            stdout_chunks.append(f"[{spec['label']}] {_tail(result.stdout, 500)}".strip())

        message_map = {
            ANYTIME_IMPUTATION_TASK: "AnytimeFormer 已按时序补全模式完成推理。",
            ANYTIME_RECONSTRUCTION_TASK: "AnytimeFormer 已按任意时刻重建模式完成推理。",
            ANYTIME_COMBINED_TASK: "AnytimeFormer 已按补全 + 重建模式完成推理。",
        }
        return RuntimeResult(
            True,
            "real",
            message_map[task_type],
            {
                "task_root": str(task_root),
                "output_dir": output_dirs.get("reconstruction") or output_dirs.get("imputation"),
                "output_dirs": output_dirs,
                "tif_count": sum(tif_counts.values()),
                "tif_counts": tif_counts,
                "stdout": "\n".join(chunk for chunk in stdout_chunks if chunk),
                "weight_path": str(self.saved_model),
                "config_path": str(self.config_path),
                "device": device,
                **device_selection,
                "input_hdf": str(assets["hdf"]),
                "input_ref_tif": str(assets["ref_tif"]),
                "dataset_kind": "demo_structured_2019" if upload is None else "uploaded_anytime",
                "task_type": task_type,
                "num_workers": int(num_workers),
                "inference_batch_size": int(inference_batch_size),
                **normalised_params,
                **probe,
            },
        )


class RealAgriFMRunner:
    def __init__(self) -> None:
        self.repo_root = MODEL_REPOS / "AgriFM"
        self.runtime_root = RUNTIME_DATA / "agrifm"
        self.runtime_root.mkdir(parents=True, exist_ok=True)
        self.download_root = self.runtime_root / "downloads"
        self.download_root.mkdir(parents=True, exist_ok=True)
        self.env_root = BASE_DIR / "model_envs" / "agrifm"
        self.weight_path = self.runtime_root / "AgriFM.pth"
        self.legacy_weight_path = self.repo_root / "AgriFM.pth"
        self.wrapper_path = RUNTIME_SHIMS / "agrifm_inference.py"
        self.minimum_weight_size = 300 * 1024 * 1024
        self.demo_scene_path = FRONTEND_ASSETS / "map-fallback.png"
        self.official_example_archive = self.download_root / "example_dataset.7z"
        self.legacy_official_example_archive = self.repo_root / "example_dataset.7z"
        self.demo_sample_names = ("2018_T31TDK_2560_2304",)

    @property
    def available(self) -> bool:
        return self.repo_root.exists()

    def _has_valid_weight(self, path: Path) -> bool:
        return path.exists() and path.stat().st_size >= self.minimum_weight_size

    def _resolved_weight_path(self) -> Path | None:
        if self._has_valid_weight(self.weight_path):
            return self.weight_path
        if self._has_valid_weight(self.legacy_weight_path):
            return self.legacy_weight_path
        return None

    def _resolved_official_archive_path(self) -> Path | None:
        for candidate in (self.official_example_archive, self.legacy_official_example_archive):
            if candidate.exists():
                return candidate
        return None

    def ensure_weight(self) -> Path:
        if self._has_valid_weight(self.weight_path):
            return self.weight_path

        if self.weight_path.exists():
            self.weight_path.unlink()

        if self._has_valid_weight(self.legacy_weight_path):
            shutil.copy2(self.legacy_weight_path, self.weight_path)
            return self.weight_path

        with requests.get(
            AGRIFM_OFFICIAL_WEIGHT_URL,
            stream=True,
            timeout=120,
            proxies={"http": None, "https": None},
        ) as response:
            response.raise_for_status()
            with self.weight_path.open("wb") as file_obj:
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        file_obj.write(chunk)
        return self.weight_path

    def _candidate_pythons(self) -> list[Path]:
        candidates = [
            self.env_root / "Scripts" / "python.exe",
            self.env_root / "python.exe",
        ]

        uv_bin = shutil.which("uv")
        if uv_bin:
            result = subprocess.run(
                [uv_bin, "python", "find", "3.9"],
                cwd=PROJECT_ROOT,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=30,
            )
            if result.returncode == 0:
                resolved = Path(result.stdout.strip())
                if resolved.exists():
                    candidates.append(resolved)

        if sys.version_info[:2] == (3, 9):
            candidates.append(Path(sys.executable))

        ordered: list[Path] = []
        for candidate in candidates:
            if candidate.exists() and candidate not in ordered:
                ordered.append(candidate)
        return ordered

    def _probe_python(self, python_path: Path) -> dict[str, Any]:
        script = f"""
import importlib.util
import json
import sys

modules = {list(AGRIFM_REQUIRED_MODULES)!r}
payload = {{
    "python": sys.version.split()[0],
    "missing_modules": [name for name in modules if importlib.util.find_spec(name) is None],
}}

try:
    import torch
    payload["torch"] = torch.__version__
    payload["cuda_available"] = bool(torch.cuda.is_available())
except Exception as exc:
    payload["torch_error"] = str(exc)
    payload["cuda_available"] = False

print(json.dumps(payload, ensure_ascii=False))
"""

        env = os.environ.copy()
        _prepend_pythonpath(env, self.repo_root, self.env_root / "Lib" / "site-packages")

        result = subprocess.run(
            [str(python_path), "-c", script],
            cwd=self.repo_root,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
            timeout=60,
        )
        if result.returncode != 0:
            return {
                "python_path": str(python_path),
                "error": _tail(result.stderr or result.stdout, 400),
                "missing_modules": list(AGRIFM_REQUIRED_MODULES),
                "cuda_available": False,
                "device": "cpu",
            }

        try:
            payload = json.loads(result.stdout.strip())
        except json.JSONDecodeError:
            payload = {
                "python_path": str(python_path),
                "error": _tail(result.stdout, 400),
                "missing_modules": list(AGRIFM_REQUIRED_MODULES),
                "cuda_available": False,
                "device": "cpu",
            }
        payload["python_path"] = str(python_path)
        payload["device"] = "cuda" if payload.get("cuda_available") else "cpu"
        return payload

    def _find_ready_python(self) -> tuple[Path | None, dict[str, Any]]:
        last_probe: dict[str, Any] = {
            "error": "未找到可用的 Python 3.9 推理环境。",
            "missing_modules": list(AGRIFM_REQUIRED_MODULES),
            "cuda_available": False,
            "device": "cpu",
        }

        for candidate in self._candidate_pythons():
            probe = self._probe_python(candidate)
            if not probe.get("error") and not probe.get("missing_modules"):
                return candidate, probe
            last_probe = probe
        return None, last_probe

    def runtime_probe(self) -> dict[str, Any]:
        python_path, probe = self._find_ready_python()
        resolved_weight = self._resolved_weight_path()
        archive_path = self._resolved_official_archive_path()
        return {
            "repo_root": str(self.repo_root),
            "weight_path": str(self.weight_path),
            "effective_weight_path": str(resolved_weight) if resolved_weight else None,
            "weight_present": resolved_weight is not None,
            "wrapper_path": str(self.wrapper_path),
            "official_example_archive_path": str(self.official_example_archive),
            "effective_official_example_archive_path": str(archive_path) if archive_path else None,
            "official_example_available": archive_path is not None,
            "official_weight_url": AGRIFM_OFFICIAL_WEIGHT_URL,
            "official_dataset_url": AGRIFM_OFFICIAL_DATASET_URL,
            "python_path": str(python_path) if python_path else probe.get("python_path"),
            "ready": bool(python_path) and self.available and self.wrapper_path.exists() and resolved_weight is not None,
            **probe,
        }

    def _validate_uploaded_h5(self, file_path: Path) -> bool:
        with h5py.File(file_path, "r") as hf:
            if "S2" not in hf:
                raise ValueError(f"{file_path.name} 缺少 S2 数据集")
            if len(hf["S2"].shape) != 4:
                raise ValueError(f"{file_path.name} 的 S2 维度异常: {hf['S2'].shape}")
            return "label" in hf

    def _extract_bundle(self, source_path: Path, task_id: str) -> Path:
        extract_root = self.runtime_root / "resolved_inputs" / task_id / "_archive"
        safe_rmtree(extract_root)
        extract_root.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(source_path) as archive:
            archive.extractall(extract_root)
        return extract_root

    def _copy_manifest_tiles(
        self,
        source_root: Path,
        h5_root: Path,
        work_root: Path,
    ) -> dict[str, Any] | None:
        manifest_path = source_root / "manifest.json"
        if not manifest_path.exists():
            return None
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            return None
        if not isinstance(manifest, dict) or manifest.get("kind") != "anytime_to_agrifm_scene_tiles":
            return None

        scenes = manifest.get("scenes")
        if not isinstance(scenes, list):
            raise ValueError("派生 AgriFM 输入包缺少有效的 scenes 清单。")

        sample_names: list[str] = []
        label_available = False
        for scene in scenes:
            tiles = scene.get("tiles")
            if not isinstance(tiles, list):
                continue
            for tile in tiles:
                if not isinstance(tile, dict):
                    continue
                sample_name = str(tile.get("sample_name") or "").strip()
                if not sample_name:
                    continue
                source_h5 = source_root / f"{sample_name}.h5"
                if not source_h5.exists():
                    raise FileNotFoundError(f"派生 AgriFM 输入包缺少切片文件: {sample_name}.h5")
                target_h5 = h5_root / f"{sample_name}.h5"
                shutil.copy2(source_h5, target_h5)
                label_available = self._validate_uploaded_h5(target_h5) or label_available
                sample_names.append(sample_name)

        if not sample_names:
            raise ValueError("派生 AgriFM 输入包未找到可用的 H5 切片。")

        copied_manifest_path = work_root / "scene_manifest.json"
        copied_manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        return {
            "sample_names": sample_names,
            "label_available": label_available,
            "manifest_path": copied_manifest_path,
        }

    def _scene_tile_positions(self, size: int, tile_size: int = 256) -> list[int]:
        if size < tile_size:
            raise ValueError(f"当前场景尺寸 {size} 小于 AgriFM 最小 {tile_size} 内部推理块。")
        positions = list(range(0, max(size - tile_size + 1, 1), tile_size))
        last = size - tile_size
        if not positions or positions[-1] != last:
            positions.append(last)
        return sorted(set(int(value) for value in positions))

    def _prepare_scene_tiles(
        self,
        source_file: Path,
        scene_copy_path: Path,
        h5_root: Path,
        tile_size: int = 256,
    ) -> tuple[list[str], bool, dict[str, Any]]:
        shutil.copy2(source_file, scene_copy_path)
        with h5py.File(scene_copy_path, "r") as handle:
            if "S2" not in handle:
                raise ValueError(f"{scene_copy_path.name} 缺少 S2 数据集")
            s2_dataset = handle["S2"]
            if len(s2_dataset.shape) != 4:
                raise ValueError(f"{scene_copy_path.name} 的 S2 维度异常: {s2_dataset.shape}")

            _, _, height, width = [int(item) for item in s2_dataset.shape]
            label_dataset = handle["label"] if "label" in handle else None
            row_positions = [0] if height == tile_size else self._scene_tile_positions(height, tile_size)
            col_positions = [0] if width == tile_size else self._scene_tile_positions(width, tile_size)

            sample_names: list[str] = []
            tiles: list[dict[str, Any]] = []
            for row_index, top in enumerate(row_positions):
                for col_index, left in enumerate(col_positions):
                    sample_name = (
                        scene_copy_path.stem
                        if len(row_positions) == 1 and len(col_positions) == 1
                        else f"{scene_copy_path.stem}_r{row_index + 1:02d}_c{col_index + 1:02d}"
                    )
                    target_path = h5_root / f"{sample_name}.h5"
                    with h5py.File(target_path, "w") as target_handle:
                        target_handle.create_dataset(
                            "S2",
                            data=s2_dataset[:, :, top : top + tile_size, left : left + tile_size],
                            compression="gzip",
                            compression_opts=4,
                        )
                        if label_dataset is not None:
                            target_handle.create_dataset(
                                "label",
                                data=label_dataset[top : top + tile_size, left : left + tile_size],
                                compression="gzip",
                                compression_opts=4,
                            )
                    sample_names.append(sample_name)
                    tiles.append(
                        {
                            "sample_name": sample_name,
                            "top": int(top),
                            "left": int(left),
                            "height": tile_size,
                            "width": tile_size,
                        }
                    )

        scene_manifest = {
            "scene_name": scene_copy_path.stem,
            "source_h5": str(Path("scene_inputs") / scene_copy_path.name),
            "height": height,
            "width": width,
            "tiles": tiles,
        }
        return sample_names, bool(label_dataset is not None), scene_manifest

    def prepare_uploaded_assets(self, upload: dict[str, Any], task_id: str) -> dict[str, Any]:
        source_path = Path(upload.get("file_path") or "")
        if not source_path.exists():
            raise FileNotFoundError(f"未找到输入文件: {source_path}")

        work_root = self.runtime_root / "resolved_inputs" / task_id
        h5_root = work_root / "h5_samples"
        list_root = work_root / "data_lists"
        scene_root = work_root / "scene_inputs"
        safe_rmtree(work_root)
        h5_root.mkdir(parents=True, exist_ok=True)
        list_root.mkdir(parents=True, exist_ok=True)
        scene_root.mkdir(parents=True, exist_ok=True)

        suffix = source_path.suffix.lower()
        if suffix == ".zip":
            source_root = self._extract_bundle(source_path, task_id)
            manifest_assets = self._copy_manifest_tiles(source_root, h5_root, work_root)
            if manifest_assets is not None:
                sample_names = list(manifest_assets["sample_names"])
                label_available = bool(manifest_assets["label_available"])
                payload = "\n".join(sample_names) + "\n"
                for split in ("train", "val", "test"):
                    (list_root / f"{split}.txt").write_text(payload, encoding="utf-8")
                return {
                    "data_root": h5_root,
                    "list_root": list_root,
                    "sample_count": len(sample_names),
                    "label_available": label_available,
                    "manifest_path": manifest_assets["manifest_path"],
                    "source": "derived_anytime_tiles",
                }

            source_files = sorted(
                path
                for path in source_root.rglob("*")
                if path.is_file() and path.suffix.lower() in {".h5", ".hdf5", ".hdf"}
            )
        elif suffix in {".h5", ".hdf5", ".hdf"}:
            source_files = [source_path]
        else:
            raise ValueError(f"不支持的 AgriFM 输入格式: {suffix or '未知'}")

        if not source_files:
            raise ValueError("AgriFM 输入中未发现 H5/HDF5 文件")

        sample_names: list[str] = []
        label_available = False
        scene_manifest: dict[str, Any] = {
            "kind": "agrifm_runtime_scene_manifest",
            "tile_size": 256,
            "scenes": [],
        }
        for index, source_file in enumerate(source_files, start=1):
            scene_name = source_file.stem or f"sample_{index:03d}"
            while scene_name in {scene["scene_name"] for scene in scene_manifest["scenes"] if isinstance(scene, dict)}:
                scene_name = f"{scene_name}_{index:03d}"
            scene_copy_path = scene_root / f"{scene_name}.h5"
            scene_sample_names, scene_has_label, manifest_entry = self._prepare_scene_tiles(
                source_file,
                scene_copy_path,
                h5_root,
            )
            label_available = scene_has_label or label_available
            sample_names.extend(scene_sample_names)
            scene_manifest["scenes"].append(manifest_entry)

        payload = "\n".join(sample_names) + "\n"
        for split in ("train", "val", "test"):
            (list_root / f"{split}.txt").write_text(payload, encoding="utf-8")

        manifest_path = work_root / "scene_manifest.json"
        manifest_path.write_text(json.dumps(scene_manifest, ensure_ascii=False, indent=2), encoding="utf-8")

        return {
            "data_root": h5_root,
            "list_root": list_root,
            "sample_count": len(sample_names),
            "label_available": label_available,
            "manifest_path": manifest_path,
            "scene_root": scene_root,
        }

    def _prepare_official_demo_assets(self) -> dict[str, Any] | None:
        archive_path = self._resolved_official_archive_path()
        if py7zr is None or archive_path is None:
            return None

        extract_root = self.runtime_root / "official_example_dataset"
        archive_root = extract_root / "example_dataset" / "h5_samples"
        list_root = extract_root / "data_list"
        list_root.mkdir(parents=True, exist_ok=True)

        missing_targets = [
            f"example_dataset/h5_samples/{sample_name}.h5"
            for sample_name in self.demo_sample_names
            if not (archive_root / f"{sample_name}.h5").exists()
        ]
        if missing_targets:
            extract_root.mkdir(parents=True, exist_ok=True)
            with py7zr.SevenZipFile(archive_path, "r") as archive:
                archive.extract(targets=missing_targets, path=extract_root)

        sample_names: list[str] = []
        label_available = True
        for sample_name in self.demo_sample_names:
            sample_path = archive_root / f"{sample_name}.h5"
            if not sample_path.exists():
                return None
            label_available = self._validate_uploaded_h5(sample_path) and label_available
            sample_names.append(sample_name)

        payload = "\n".join(sample_names) + "\n"
        for split in ("train", "val", "test"):
            (list_root / f"{split}.txt").write_text(payload, encoding="ascii")

        return {
            "data_root": archive_root,
            "list_root": list_root,
            "sample_names": sample_names,
            "sample_count": len(sample_names),
            "label_available": label_available,
            "source": "official_example_dataset",
        }

    def _load_demo_scene(self, offset: int, height: int, width: int) -> np.ndarray:
        if self.demo_scene_path.exists():
            scene = Image.open(self.demo_scene_path).convert("RGB").resize((width, height), LANCZOS)
            scene_array = np.asarray(scene, dtype=np.float32) / 255.0
        else:
            yy, xx = np.mgrid[0:height, 0:width]
            scene_array = np.stack(
                [
                    0.24 + 0.12 * np.sin(xx / 24.0),
                    0.32 + 0.18 * np.cos(yy / 19.0),
                    0.20 + 0.10 * np.sin((xx + yy) / 32.0),
                ],
                axis=-1,
            ).astype(np.float32)

        if offset:
            scene_array = np.roll(scene_array, shift=offset * 18, axis=1)
            scene_array = np.roll(scene_array, shift=offset * 10, axis=0)

        return np.clip(scene_array, 0.0, 1.0)

    def _build_demo_label(self, offset: int, height: int, width: int, scene: np.ndarray) -> np.ndarray:
        mask_canvas = Image.new("L", (width, height), 0)
        draw = ImageDraw.Draw(mask_canvas)
        polygons = [
            [(20, 26), (122, 18), (134, 104), (18, 112)],
            [(144, 34), (236, 26), (242, 116), (152, 122)],
            [(24, 140), (126, 128), (138, 236), (16, 230)],
            [(146, 146), (238, 136), (244, 236), (142, 230)],
        ]
        shift_x = offset * 6
        shift_y = offset * 4
        for polygon in polygons:
            shifted = [(x + shift_x, y + shift_y) for x, y in polygon]
            draw.polygon(shifted, fill=1)

        mask = np.asarray(mask_canvas, dtype=np.uint8)
        green = scene[..., 1]
        red = scene[..., 0]
        blue = scene[..., 2]
        brightness = scene.mean(axis=-1)
        vegetation_like = (green - red) / (green + red + 1e-6)
        road_mask = (brightness > 0.72) & (blue > green) & (blue > red)
        water_mask = (blue > 0.42) & (green < 0.36)
        label = np.where(mask > 0, 1, 0).astype(np.uint8)
        label[(vegetation_like < -0.08) | road_mask | water_mask] = 0
        return label

    def _build_demo_sample(self, offset: int, height: int = 256, width: int = 256) -> tuple[np.ndarray, np.ndarray]:
        yy, xx = np.mgrid[0:height, 0:width]
        x_norm = (xx / max(width - 1, 1)).astype(np.float32)
        y_norm = (yy / max(height - 1, 1)).astype(np.float32)
        scene = self._load_demo_scene(offset, height, width)
        label = self._build_demo_label(offset, height, width, scene)

        red_base = 0.06 + scene[..., 0] * 0.28
        green_base = 0.07 + scene[..., 1] * 0.32
        blue_base = 0.05 + scene[..., 2] * 0.24
        brightness = np.clip(scene.mean(axis=-1), 0.0, 1.0)
        label_factor = label.astype(np.float32)

        timesteps = 32
        phase = np.linspace(0.06, 0.94, timesteps, dtype=np.float32)
        peak = 0.48 + offset * 0.05
        crop_growth = np.exp(-((phase - peak) / 0.19) ** 2)
        senescence = np.clip((phase - peak) / max(1e-6, 1.0 - peak), 0, 1)
        seasonal_moisture = 0.55 + 0.25 * np.sin(phase * np.pi * 2.0 + offset * 0.45)
        texture = (
            0.015 * np.sin((x_norm * 8.0) + (y_norm * 5.5) + offset)
            + 0.012 * np.cos((x_norm * 5.0) - (y_norm * 7.0) + offset * 0.6)
        ).astype(np.float32)

        cube = np.zeros((timesteps, 10, height, width), dtype=np.float32)
        for step in range(timesteps):
            veg = crop_growth[step]
            moisture = seasonal_moisture[step]
            veg_factor = label_factor * veg
            soil_factor = (1.0 - label_factor) * (0.85 - 0.15 * moisture)

            coastal = blue_base * 0.72 + 0.04 + 0.015 * (1.0 - label_factor)
            blue = blue_base * 0.84 + 0.05 + 0.018 * soil_factor
            green = green_base * (0.92 + 0.18 * veg_factor) + 0.03
            red = red_base * (0.98 - 0.20 * veg_factor) + 0.028 + 0.018 * senescence[step]
            rededge1 = 0.09 + green * 0.32 + 0.16 * veg_factor
            rededge2 = 0.10 + green * 0.35 + 0.22 * veg_factor
            rededge3 = 0.12 + green * 0.36 + 0.24 * veg_factor
            nir = 0.16 + 0.14 * brightness + 0.34 * veg_factor
            swir1 = 0.15 + 0.12 * (1.0 - moisture) + 0.05 * soil_factor + 0.04 * red_base
            swir2 = 0.14 + 0.14 * (1.0 - moisture) + 0.06 * soil_factor + 0.05 * blue_base

            frame = np.stack(
                [coastal, blue, green, red, rededge1, rededge2, rededge3, nir, swir1, swir2],
                axis=0,
            )
            cube[step] = np.clip(frame + texture[None, :, :], 0.02, 0.92) * 10000.0

        return cube.astype(np.float32), label

    def prepare_demo_assets(self) -> dict[str, Any]:
        official_assets = self._prepare_official_demo_assets()
        if official_assets is not None:
            return official_assets

        data_root = self.runtime_root / "example_dataset"
        h5_root = data_root / "h5_samples"
        list_root = data_root / "data_lists"
        h5_root.mkdir(parents=True, exist_ok=True)
        list_root.mkdir(parents=True, exist_ok=True)

        sample_names = ["demo_field_001", "demo_field_002"]
        for offset, sample_name in enumerate(sample_names):
            sample_path = h5_root / f"{sample_name}.h5"
            cube, label = self._build_demo_sample(offset)
            with h5py.File(sample_path, "w") as hf:
                hf.create_dataset("S2", data=cube, compression="gzip", compression_opts=4)
                hf.create_dataset("label", data=label, compression="gzip", compression_opts=4)

        payload = "\n".join(sample_names) + "\n"
        for split in ("train", "val", "test"):
            (list_root / f"{split}.txt").write_text(payload, encoding="utf-8")

        return {
            "data_root": h5_root,
            "list_root": list_root,
            "sample_names": sample_names,
            "sample_count": len(sample_names),
            "label_available": True,
            "source": "synthetic_demo_dataset",
        }

    def _resolve_dataset_kind(self, upload: dict[str, Any] | None, assets: dict[str, Any]) -> str:
        if assets.get("source") == "official_example_dataset":
            return "official_example_dataset"
        if assets.get("source") == "synthetic_demo_dataset":
            return "demo_satellite_scene"
        if assets.get("source") == "derived_anytime_tiles":
            return "derived_anytime_scene"
        if upload is None:
            return "demo_satellite_scene"
        metadata = upload.get("metadata") if isinstance(upload.get("metadata"), dict) else {}
        if metadata.get("source_kind") == "derived_from_anytime":
            return "derived_anytime_scene"

        return "uploaded_agrifm"

    def build_runtime_config(
        self,
        assets: dict[str, Path],
        result_dir: Path,
        task_id: str,
        batch_size: int = 1,
        num_workers: int = 0,
    ) -> Path:
        template = (self.repo_root / "configs" / "cropland_mapping.py").read_text(encoding="utf-8")
        content = template.replace("Path to weights/AgriFM.pth", str(self.weight_path).replace("\\", "/"))
        content = content.replace("Path to dataset/example_dataset/h5_samples", str(assets["data_root"]).replace("\\", "/"))
        content = content.replace("Path to dataset/example_dataset/data_list", str(assets["list_root"]).replace("\\", "/"))
        content = content.replace(
            "                    init_cfg=dict(type='pretrained', checkpoint=pretrained_weights_path,\n"
            "                                 )",
            "                    init_cfg=dict(\n"
            "                        type='pretrained',\n"
            "                        checkpoint=pretrained_weights_path,\n"
            "                        strict=False,\n"
            "                        revise_keys=[(r'^module\\\\.', ''), (r'^encoder\\\\.', '')],\n"
            "                    )",
        )
        content += f"""

result_path = r"{result_dir.as_posix()}"
work_dir = r"{(self.runtime_root / "work_dirs").as_posix()}"

env_cfg = dict(
    cudnn_benchmark=False,
    mp_cfg=dict(mp_start_method='spawn', opencv_num_threads=0),
    dist_cfg=dict(backend='gloo'),
)

test_dataloader = dict(
    batch_size={batch_size},
    num_workers={num_workers},
    persistent_workers={str(num_workers > 0)},
    sampler=dict(type='DefaultSampler', shuffle=False),
    collate_fn=dict(type='default_collate'),
    dataset=dict(
        type='MappingDataset',
        data_toot_path=data_path,
        data_list_file=data_list_path + '/test.txt',
        data_pipelines=valid_pipelines,
        data_keys=('S2',),
        label_key='label',
        allow_missing_label=True,
    ),
)
"""
        target = self.runtime_root / f"cropland_mapping.{task_id}.py"
        target.write_text(content, encoding="utf-8")
        return target

    def run(self, task: dict[str, Any] | str, upload: dict[str, Any] | None = None) -> RuntimeResult:
        task_id = task["id"] if isinstance(task, dict) else str(task)
        task_payload = task if isinstance(task, dict) else {"id": task_id}

        if not self.available:
            return RuntimeResult(False, "missing_repo", "未找到 AgriFM 仓库。", {})
        if not self.wrapper_path.exists():
            return RuntimeResult(False, "missing_wrapper", "未找到 AgriFM 推理包装脚本。", {})

        try:
            weight_path = self.ensure_weight()
        except Exception as exc:  # noqa: BLE001
            return RuntimeResult(False, "weight_download_failed", f"AgriFM 权重下载失败: {exc}", {})

        result_dir = BASE_DIR / "results" / "agrifm" / task_id
        safe_rmtree(result_dir)
        result_dir.mkdir(parents=True, exist_ok=True)

        try:
            assets = self.prepare_uploaded_assets(upload, task_id) if upload else self.prepare_demo_assets()
        except Exception as exc:  # noqa: BLE001
            return RuntimeResult(False, "invalid_input", f"AgriFM 输入解析失败: {exc}", {})
        python_path, probe = self._find_ready_python()
        if python_path is None:
            return RuntimeResult(
                False,
                "missing_dependency",
                "AgriFM 运行环境未就绪，仓库和权重已接入但依赖未满足。",
                {
                    "weight_path": str(weight_path),
                    "config_path": str(config_path),
                    "data_root": str(assets["data_root"]),
                    "list_root": str(assets["list_root"]),
                    "manifest_path": str(assets["manifest_path"]) if assets.get("manifest_path") else None,
                    **probe,
                },
            )

        raw_params = task_payload.get("params") if isinstance(task_payload.get("params"), dict) else {}
        device_selection = _resolve_device_request(raw_params.get("device_preference"), bool(probe.get("cuda_available")))
        device = device_selection["device"]
        batch_size, num_workers = _agrifm_loader_settings(device, int(assets.get("sample_count", 1)))
        config_path = self.build_runtime_config(assets, result_dir, task_id, batch_size=batch_size, num_workers=num_workers)
        env = os.environ.copy()
        env["PYTHONIOENCODING"] = "utf-8"
        _prepend_pythonpath(env, self.repo_root, self.env_root / "Lib" / "site-packages")

        command = [
            str(python_path),
            str(self.wrapper_path),
            "--repo-root",
            str(self.repo_root),
            "--config",
            str(config_path),
            "--checkpoint",
            str(weight_path),
            "--result-dir",
            str(result_dir),
            "--device",
            device,
            "--batch-size",
            str(batch_size),
            "--num-workers",
            str(num_workers),
        ]
        result = subprocess.run(
            command,
            cwd=self.repo_root,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
            timeout=3600,
        )
        if result.returncode != 0:
            return RuntimeResult(
                False,
                "execution_failed",
                "AgriFM 推理失败，请查看日志摘录。",
                {
                    "stdout": _tail(result.stdout),
                    "stderr": _tail(result.stderr),
                    "weight_path": str(weight_path),
                    "config_path": str(config_path),
                    "python_path": str(python_path),
                    "device": device,
                    **device_selection,
                    "batch_size": batch_size,
                    "num_workers": num_workers,
                    "data_root": str(assets["data_root"]),
                    "list_root": str(assets["list_root"]),
                    "manifest_path": str(assets["manifest_path"]) if assets.get("manifest_path") else None,
                    **probe,
                },
            )

        png_count = len(list(result_dir.rglob("*_pred.png")))
        if png_count == 0:
            return RuntimeResult(
                False,
                "missing_output",
                "AgriFM 未生成分类结果文件。",
                {
                    "stdout": _tail(result.stdout),
                    "stderr": _tail(result.stderr),
                    "weight_path": str(weight_path),
                    "config_path": str(config_path),
                    "python_path": str(python_path),
                    "device": device,
                    **device_selection,
                    "data_root": str(assets["data_root"]),
                    "list_root": str(assets["list_root"]),
                    **probe,
                },
            )

        return RuntimeResult(
            True,
            "real",
            "AgriFM 已通过官方仓库完成推理。",
            {
                "output_dir": str(result_dir),
                "png_count": png_count,
                "stdout": _tail(result.stdout),
                "weight_path": str(weight_path),
                "config_path": str(config_path),
                "python_path": str(python_path),
                "device": device,
                **device_selection,
                "batch_size": batch_size,
                "num_workers": num_workers,
                "data_root": str(assets["data_root"]),
                "list_root": str(assets["list_root"]),
                "manifest_path": str(assets["manifest_path"]) if assets.get("manifest_path") else None,
                "dataset_kind": self._resolve_dataset_kind(upload, assets),
                "label_available": bool(assets.get("label_available")),
                "sample_count": int(assets.get("sample_count", 0)),
                "task_type": AGRIFM_CROPLAND_TASK,
                **probe,
            },
        )
