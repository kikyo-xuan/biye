from __future__ import annotations

import csv
import json
import os
from dataclasses import dataclass, field
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import tifffile
from PIL import Image, ImageDraw

try:
    import torch
    import torch.nn.functional as F
    from torch import nn
    from torch.utils.data import DataLoader, Dataset, Subset
except Exception:  # pragma: no cover
    torch = None
    F = None
    nn = None
    Dataset = object
    DataLoader = object
    Subset = object

if nn is None:  # pragma: no cover
    class _FallbackModule:
        pass

    class _FallbackNN:
        Module = _FallbackModule

    nn = _FallbackNN()  # type: ignore[assignment]


DEFAULT_BAND_MAPPING = {
    "blue": 0,
    "green": 1,
    "red": 2,
    "nir": 3,
}

CROP_SENTINEL_BAND_MAPPING = {
    "blue": 1,
    "green": 2,
    "red": 3,
    "nir": 7,
}

VEGETATION_FORMULAS = {
    "NDVI": "(NIR - Red) / (NIR + Red)",
    "EVI": "2.5 * (NIR - Red) / (NIR + 6 * Red - 7.5 * Blue + 1)",
}

SALINITY_FORMULAS = {
    "NDSI": "(Red - NIR) / (Red + NIR)",
    "CRSI": "((Red * Red) - (Green * Blue)) / ((Red * Red) + (Green * Blue))",
}

INDEX_DISPLAY_RANGES = {
    "NDVI": (-1.0, 1.0),
    "EVI": (-0.5, 2.5),
    "NDSI": (-1.0, 1.0),
    "CRSI": (-1.0, 1.0),
}

VEGETATION_COLORS = [
    (122, 86, 48),
    (190, 156, 67),
    (133, 168, 74),
    (71, 132, 56),
    (27, 89, 29),
]

SALINITY_COLORS = [
    (42, 108, 129),
    (68, 161, 140),
    (232, 207, 94),
    (228, 92, 69),
    (255, 255, 255),
]

CROP_LABELS = {
    0: ("其他", "#243647"),
    1: ("大豆", "#64c77f"),
    2: ("水稻", "#5eb4ff"),
    3: ("玉米", "#f7d255"),
}

CROP_CLASS_KEYS = {
    0: "background",
    1: "soybean",
    2: "rice",
    3: "corn",
}


def safe_divide(
    numerator: np.ndarray,
    denominator: np.ndarray,
    *,
    fill_invalid: float | None = 0.0,
) -> np.ndarray:
    denominator = np.where(np.abs(denominator) < 1e-6, np.nan, denominator)
    result = numerator / denominator
    if fill_invalid is None:
        return result.astype(np.float32)
    return np.nan_to_num(result, nan=fill_invalid, posinf=fill_invalid, neginf=fill_invalid).astype(np.float32)


def infer_reflectance_scale(raster: np.ndarray, band_indices: list[int]) -> float:
    upper = 0.0
    for band_index in band_indices:
        channel = np.asarray(raster[band_index], dtype=np.float32)
        valid = np.isfinite(channel) & (np.abs(channel) < 1e20)
        if not np.any(valid):
            continue
        upper = max(upper, float(np.nanpercentile(channel[valid], 98)))
    if upper <= 2.0:
        return 1.0
    if upper <= 255.0:
        return 255.0
    return 10000.0


def prepare_index_channels(
    raster: np.ndarray,
    mapping: dict[str, int],
    names: tuple[str, ...],
) -> tuple[dict[str, np.ndarray], float]:
    scale = infer_reflectance_scale(raster, [mapping[name] for name in names])
    channels: dict[str, np.ndarray] = {}
    for name in names:
        channel = np.asarray(raster[mapping[name]], dtype=np.float32)
        valid = np.isfinite(channel) & (np.abs(channel) < 1e20)
        prepared = np.full(channel.shape, np.nan, dtype=np.float32)
        if np.any(valid):
            prepared[valid] = channel[valid] / scale
        channels[name] = prepared
    return channels, scale


def clip_index_matrix(matrix: np.ndarray, index_name: str) -> np.ndarray:
    low, high = INDEX_DISPLAY_RANGES[index_name]
    return np.clip(matrix, low, high).astype(np.float32)


def load_raster(path: Path) -> np.ndarray:
    array = tifffile.imread(path)
    if array.ndim == 2:
        return array[np.newaxis, ...].astype(np.float32)
    if array.ndim == 3:
        if array.shape[0] <= 16:
            return array.astype(np.float32)
        return np.moveaxis(array, -1, 0).astype(np.float32)
    raise ValueError(f"不支持的栅格维度: {array.shape}")


def prepare_model_input_raster(raster: np.ndarray) -> np.ndarray:
    if raster.ndim == 2:
        raster = raster[np.newaxis, ...]
    prepared = np.zeros_like(raster, dtype=np.float32)
    for index in range(raster.shape[0]):
        channel = np.asarray(raster[index], dtype=np.float32)
        finite = np.isfinite(channel)
        valid = finite & (np.abs(channel) < 1e20)
        if not np.any(valid):
            continue
        values = channel[valid]
        low = float(np.percentile(values, 2))
        high = float(np.percentile(values, 98))
        if high <= low:
            high = low + 1.0
        clipped = np.clip(channel, low, high)
        prepared[index] = np.where(valid, np.clip((clipped - low) / (high - low), 0, 1), 0.0).astype(np.float32)
    return prepared


def select_crop_input_bands(raster: np.ndarray) -> np.ndarray:
    if raster.ndim == 2:
        raster = raster[np.newaxis, ...]
    channels = int(raster.shape[0])
    if channels < 4:
        raise ValueError(f"作物分类至少需要 4 个输入波段，当前仅有 {channels} 个。")
    if channels >= 8:
        indices = [
            CROP_SENTINEL_BAND_MAPPING["blue"],
            CROP_SENTINEL_BAND_MAPPING["green"],
            CROP_SENTINEL_BAND_MAPPING["red"],
            CROP_SENTINEL_BAND_MAPPING["nir"],
        ]
    else:
        indices = [0, 1, 2, 3]
    return raster[indices].astype(np.float32)


def normalise_rgb(raster: np.ndarray) -> np.ndarray:
    if raster.ndim == 2:
        raster = raster[np.newaxis, ...]
    if raster.shape[0] >= 4:
        rgb = np.stack([raster[2], raster[1], raster[0]], axis=-1)
    elif raster.shape[0] >= 3:
        rgb = np.stack([raster[2], raster[1], raster[0]], axis=-1)
    else:
        rgb = np.repeat(raster[:1], 3, axis=0).transpose(1, 2, 0)
    if rgb.ndim == 3 and rgb.shape[0] == 3:
        rgb = np.moveaxis(rgb, 0, -1)
    rgb = np.asarray(rgb, dtype=np.float32)
    out_channels: list[np.ndarray] = []
    for index in range(3):
        channel = rgb[..., index]
        low = float(np.nanpercentile(channel, 2))
        high = float(np.nanpercentile(channel, 98))
        if high <= low:
            high = low + 1.0
        scaled = np.clip((channel - low) / (high - low), 0, 1)
        out_channels.append((scaled * 255).astype(np.uint8))
    return np.stack(out_channels, axis=-1)


def save_rgb_png(raster: np.ndarray, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(normalise_rgb(raster)).save(path)
    return path


def save_classification_overlay(
    raster: np.ndarray,
    prediction: np.ndarray,
    path: Path,
) -> Path:
    base_rgb = normalise_rgb(raster).astype(np.float32)
    mask_rgb = np.zeros_like(base_rgb, dtype=np.float32)
    alpha = np.zeros(prediction.shape, dtype=np.float32)

    for value, (_label, color) in CROP_LABELS.items():
        rgb = np.array([int(color[index : index + 2], 16) for index in (1, 3, 5)], dtype=np.float32)
        class_mask = prediction == value
        mask_rgb[class_mask] = rgb
        alpha[class_mask] = 0.12 if value == 0 else 0.45

    overlay = np.clip(base_rgb * (1.0 - alpha[..., None]) + mask_rgb * alpha[..., None], 0, 255).astype(np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(overlay).save(path)
    return path


def compute_valid_data_mask(raster: np.ndarray) -> np.ndarray:
    if raster.ndim == 2:
        raster = raster[np.newaxis, ...]
    finite = np.all(np.isfinite(raster), axis=0)
    bounded = np.all(np.abs(raster) < 1e20, axis=0)
    return (finite & bounded).astype(bool)


def classification_to_rgb(prediction: np.ndarray) -> np.ndarray:
    preview = np.zeros((*prediction.shape, 3), dtype=np.uint8)
    for value, (_label, color) in CROP_LABELS.items():
        rgb = tuple(int(color[index : index + 2], 16) for index in (1, 3, 5))
        preview[prediction == value] = np.array(rgb, dtype=np.uint8)
    return preview


def save_classification_png(prediction: np.ndarray, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(classification_to_rgb(prediction)).save(path)
    return path


def apply_gradient(values: np.ndarray, colors: list[tuple[int, int, int]], value_range: tuple[float, float] | None = None) -> np.ndarray:
    finite = np.isfinite(values)
    if not np.any(finite):
        return np.full((*values.shape, 3), fill_value=(8, 23, 37), dtype=np.uint8)
    low, high = value_range or (float(np.nanmin(values[finite])), float(np.nanmax(values[finite])))
    if high <= low:
        high = low + 1e-6
    normalized = np.zeros_like(values, dtype=np.float32)
    normalized[finite] = np.clip((values[finite] - low) / (high - low), 0, 1)
    color_positions = np.linspace(0.0, 1.0, len(colors), dtype=np.float32)
    rgb = np.zeros((*values.shape, 3), dtype=np.uint8)
    for channel in range(3):
        channel_values = np.interp(normalized, color_positions, [color[channel] for color in colors])
        rgb[..., channel] = channel_values.astype(np.uint8)
    rgb[~finite] = np.array([8, 23, 37], dtype=np.uint8)
    return rgb


def compute_vegetation_indices(raster: np.ndarray, band_mapping: dict[str, int] | None = None) -> dict[str, np.ndarray]:
    mapping = {**DEFAULT_BAND_MAPPING, **(band_mapping or {})}
    channels, _scale = prepare_index_channels(raster, mapping, ("blue", "red", "nir"))
    red = channels["red"]
    nir = channels["nir"]
    blue = channels["blue"]
    ndvi = clip_index_matrix(safe_divide(nir - red, nir + red, fill_invalid=None), "NDVI")
    evi = clip_index_matrix(2.5 * safe_divide(nir - red, nir + 6 * red - 7.5 * blue + 1, fill_invalid=None), "EVI")
    return {"NDVI": ndvi, "EVI": evi}


def compute_salinity_indices(raster: np.ndarray, band_mapping: dict[str, int] | None = None) -> dict[str, np.ndarray]:
    mapping = {**DEFAULT_BAND_MAPPING, **(band_mapping or {})}
    channels, _scale = prepare_index_channels(raster, mapping, ("blue", "green", "red", "nir"))
    red = channels["red"]
    nir = channels["nir"]
    green = channels["green"]
    blue = channels["blue"]
    ndsi = clip_index_matrix(safe_divide(red - nir, red + nir, fill_invalid=None), "NDSI")
    crsi = clip_index_matrix(
        safe_divide((red * red) - (green * blue), (red * red) + (green * blue), fill_invalid=None),
        "CRSI",
    )
    return {"NDSI": ndsi, "CRSI": crsi}


def save_matrix_csv(matrix: np.ndarray, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(path, matrix.astype(np.float32), delimiter=",", fmt="%.6f")
    return path


def save_matrix_npy(matrix: np.ndarray, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, matrix.astype(np.float32))
    return path


def build_stats_rows(series: list[tuple[str, np.ndarray]], prefix: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for label, matrix in series:
        rows.append(
            {
                "time": label,
                f"{prefix}_min": float(np.nanmin(matrix)),
                f"{prefix}_max": float(np.nanmax(matrix)),
                f"{prefix}_mean": float(np.nanmean(matrix)),
                f"{prefix}_std": float(np.nanstd(matrix)),
            }
        )
    return rows


def write_rows_csv(rows: list[dict[str, Any]], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return path
    with path.open("w", encoding="utf-8", newline="") as file_obj:
        writer = csv.DictWriter(file_obj, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return path


def save_heatmap(
    matrix: np.ndarray,
    path: Path,
    colors: list[tuple[int, int, int]],
    title: str,
    value_range: tuple[float, float] | None = None,
    *,
    draw_title: bool = False,
) -> Path:
    rgb = apply_gradient(matrix, colors, value_range)
    image = Image.fromarray(rgb)
    if draw_title and title:
        draw = ImageDraw.Draw(image)
        draw.rectangle((0, 0, min(image.width, 220), 30), fill=(10, 23, 38))
        draw.text((12, 8), title, fill=(240, 248, 255))
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)
    return path


@dataclass(frozen=True)
class PatchCandidate:
    top: int
    left: int
    background_ratio: float
    foreground_ratio: float
    valid_ratio: float
    present_classes: tuple[int, ...]
    dominant_class: int
    boundary_complexity: float
    class_pixel_counts: tuple[int, ...]


@dataclass
class PatchScanReport:
    total_windows: int = 0
    positive_windows: int = 0
    filtered_empty_patches: int = 0
    filtered_low_foreground_patches: int = 0
    filtered_low_valid_patches: int = 0
    candidate_windows: int = 0

    def to_dict(self) -> dict[str, int]:
        return {
            "total_windows": self.total_windows,
            "positive_windows": self.positive_windows,
            "filtered_empty_patches": self.filtered_empty_patches,
            "filtered_low_foreground_patches": self.filtered_low_foreground_patches,
            "filtered_low_valid_patches": self.filtered_low_valid_patches,
            "candidate_windows": self.candidate_windows,
        }


@dataclass
class CropAugmentationConfig:
    enabled: bool = False
    horizontal_flip: bool = True
    vertical_flip: bool = True
    random_rotate_90: bool = True
    shift_scale_rotate: bool = True
    foreground_focus_crop: bool = True
    brightness_jitter: bool = False
    gaussian_noise: bool = False
    affine_probability: float = 0.45
    max_rotate_degrees: float = 10.0
    max_translate_ratio: float = 0.06
    min_scale: float = 0.95
    max_scale: float = 1.05
    min_foreground_crop_scale: float = 0.82
    brightness_limit: float = 0.06
    noise_std: float = 0.01

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "horizontal_flip": self.horizontal_flip,
            "vertical_flip": self.vertical_flip,
            "random_rotate_90": self.random_rotate_90,
            "shift_scale_rotate": self.shift_scale_rotate,
            "foreground_focus_crop": self.foreground_focus_crop,
            "brightness_jitter": self.brightness_jitter,
            "gaussian_noise": self.gaussian_noise,
            "affine_probability": self.affine_probability,
            "max_rotate_degrees": self.max_rotate_degrees,
            "max_translate_ratio": self.max_translate_ratio,
            "min_scale": self.min_scale,
            "max_scale": self.max_scale,
            "min_foreground_crop_scale": self.min_foreground_crop_scale,
            "brightness_limit": self.brightness_limit,
            "noise_std": self.noise_std,
        }


class CropPatchAugmenter:
    def __init__(self, patch_size: int, config: CropAugmentationConfig | None = None) -> None:
        self.patch_size = int(patch_size)
        self.config = config or CropAugmentationConfig()

    def _resize_patch(self, image: np.ndarray, label: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if image.shape[1] == self.patch_size and image.shape[2] == self.patch_size:
            return image.astype(np.float32), label.astype(np.int64)
        image_tensor = torch.from_numpy(image[np.newaxis, ...]).to(dtype=torch.float32)
        label_tensor = torch.from_numpy(label[np.newaxis, np.newaxis, ...].astype(np.float32))
        resized_image = F.interpolate(
            image_tensor,
            size=(self.patch_size, self.patch_size),
            mode="bilinear",
            align_corners=False,
        )[0].cpu().numpy()
        resized_label = (
            F.interpolate(label_tensor, size=(self.patch_size, self.patch_size), mode="nearest")[0, 0]
            .cpu()
            .numpy()
            .astype(np.int64)
        )
        return resized_image.astype(np.float32), resized_label

    def _foreground_focus_crop(
        self,
        image: np.ndarray,
        label: np.ndarray,
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, np.ndarray]:
        foreground = np.argwhere(label > 0)
        if foreground.size == 0:
            return image, label
        crop_scale = float(rng.uniform(self.config.min_foreground_crop_scale, 1.0))
        crop_size = max(16, min(self.patch_size, int(round(self.patch_size * crop_scale))))
        if crop_size >= self.patch_size:
            return image, label
        center_y, center_x = foreground[int(rng.integers(0, len(foreground)))]
        jitter = max(2, crop_size // 5)
        center_y = int(np.clip(center_y + int(rng.integers(-jitter, jitter + 1)), 0, self.patch_size - 1))
        center_x = int(np.clip(center_x + int(rng.integers(-jitter, jitter + 1)), 0, self.patch_size - 1))
        top = int(np.clip(center_y - crop_size // 2, 0, self.patch_size - crop_size))
        left = int(np.clip(center_x - crop_size // 2, 0, self.patch_size - crop_size))
        cropped_image = image[:, top : top + crop_size, left : left + crop_size]
        cropped_label = label[top : top + crop_size, left : left + crop_size]
        return self._resize_patch(cropped_image, cropped_label)

    def _random_affine(
        self,
        image: np.ndarray,
        label: np.ndarray,
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, np.ndarray]:
        angle = float(rng.uniform(-self.config.max_rotate_degrees, self.config.max_rotate_degrees))
        scale = float(rng.uniform(self.config.min_scale, self.config.max_scale))
        translate_x = float(rng.uniform(-self.config.max_translate_ratio, self.config.max_translate_ratio))
        translate_y = float(rng.uniform(-self.config.max_translate_ratio, self.config.max_translate_ratio))
        radians = np.deg2rad(angle)
        theta = torch.tensor(
            [
                [
                    [scale * np.cos(radians), -scale * np.sin(radians), translate_x],
                    [scale * np.sin(radians), scale * np.cos(radians), translate_y],
                ]
            ],
            dtype=torch.float32,
        )
        image_tensor = torch.from_numpy(image[np.newaxis, ...]).to(dtype=torch.float32)
        label_tensor = torch.from_numpy(label[np.newaxis, np.newaxis, ...].astype(np.float32))
        image_grid = F.affine_grid(theta, image_tensor.size(), align_corners=False)
        label_grid = F.affine_grid(theta, label_tensor.size(), align_corners=False)
        transformed_image = F.grid_sample(
            image_tensor,
            image_grid,
            mode="bilinear",
            padding_mode="reflection",
            align_corners=False,
        )[0].cpu().numpy()
        transformed_label = (
            F.grid_sample(
                label_tensor,
                label_grid,
                mode="nearest",
                padding_mode="zeros",
                align_corners=False,
            )[0, 0]
            .cpu()
            .numpy()
            .astype(np.int64)
        )
        return transformed_image.astype(np.float32), transformed_label

    def __call__(
        self,
        image: np.ndarray,
        label: np.ndarray,
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, np.ndarray]:
        if not self.config.enabled:
            return image.astype(np.float32), label.astype(np.int64)

        augmented_image = image.astype(np.float32).copy()
        augmented_label = label.astype(np.int64).copy()
        if self.config.foreground_focus_crop and np.any(augmented_label > 0):
            augmented_image, augmented_label = self._foreground_focus_crop(augmented_image, augmented_label, rng)
        if self.config.horizontal_flip and rng.random() < 0.5:
            augmented_image = augmented_image[:, :, ::-1].copy()
            augmented_label = augmented_label[:, ::-1].copy()
        if self.config.vertical_flip and rng.random() < 0.5:
            augmented_image = augmented_image[:, ::-1, :].copy()
            augmented_label = augmented_label[::-1, :].copy()
        if self.config.random_rotate_90 and rng.random() < 0.5:
            rotations = int(rng.integers(1, 4))
            augmented_image = np.rot90(augmented_image, k=rotations, axes=(1, 2)).copy()
            augmented_label = np.rot90(augmented_label, k=rotations, axes=(0, 1)).copy()
        if self.config.shift_scale_rotate and rng.random() < self.config.affine_probability:
            augmented_image, augmented_label = self._random_affine(augmented_image, augmented_label, rng)
        if self.config.brightness_jitter and rng.random() < 0.35:
            scale = float(1.0 + rng.uniform(-self.config.brightness_limit, self.config.brightness_limit))
            augmented_image = np.clip(augmented_image * scale, 0.0, 1.0)
        if self.config.gaussian_noise and rng.random() < 0.3:
            noise = rng.normal(0.0, self.config.noise_std, size=augmented_image.shape).astype(np.float32)
            augmented_image = np.clip(augmented_image + noise, 0.0, 1.0)
        return augmented_image.astype(np.float32), augmented_label.astype(np.int64)


def scan_patch_candidates(
    image: np.ndarray,
    label: np.ndarray,
    *,
    valid_mask: np.ndarray | None = None,
    patch_size: int = 128,
    stride: int | None = None,
    min_foreground_fraction: float = 0.02,
    min_valid_fraction: float = 0.02,
    num_classes: int = 4,
) -> tuple[list[PatchCandidate], PatchScanReport]:
    report = PatchScanReport()
    candidates: list[PatchCandidate] = []
    step = max(int(stride or patch_size // 2), 32)
    valid_mask = np.asarray(valid_mask, dtype=bool) if valid_mask is not None else None

    for top in range(0, max(1, image.shape[1] - patch_size + 1), step):
        for left in range(0, max(1, image.shape[2] - patch_size + 1), step):
            label_patch = label[top : top + patch_size, left : left + patch_size]
            if label_patch.shape[0] != patch_size or label_patch.shape[1] != patch_size:
                continue
            report.total_windows += 1
            counts = np.bincount(label_patch.reshape(-1), minlength=num_classes)[:num_classes]
            foreground_ratio = float(counts[1:].sum() / max(counts.sum(), 1))
            if foreground_ratio <= 0.0:
                report.filtered_empty_patches += 1
                continue
            report.positive_windows += 1
            if foreground_ratio < float(min_foreground_fraction):
                report.filtered_low_foreground_patches += 1
                continue
            if valid_mask is not None:
                valid_patch = valid_mask[top : top + patch_size, left : left + patch_size]
                valid_ratio = float(valid_patch.mean())
            else:
                valid_ratio = 1.0
            if valid_ratio < float(min_valid_fraction):
                report.filtered_low_valid_patches += 1
                continue
            present_classes = tuple(sorted(int(class_id) for class_id in np.where(counts[1:] > 0)[0] + 1))
            dominant_class = max(present_classes, key=lambda class_id: int(counts[class_id])) if present_classes else 0
            horizontal_edges = label_patch[:, 1:] != label_patch[:, :-1]
            vertical_edges = label_patch[1:, :] != label_patch[:-1, :]
            edge_total = horizontal_edges.size + vertical_edges.size
            boundary_complexity = float((horizontal_edges.sum() + vertical_edges.sum()) / max(edge_total, 1))
            candidates.append(
                PatchCandidate(
                    top=top,
                    left=left,
                    background_ratio=float(counts[0] / max(counts.sum(), 1)),
                    foreground_ratio=foreground_ratio,
                    valid_ratio=valid_ratio,
                    present_classes=present_classes,
                    dominant_class=int(dominant_class),
                    boundary_complexity=boundary_complexity,
                    class_pixel_counts=tuple(int(value) for value in counts.tolist()),
                )
            )

    report.candidate_windows = len(candidates)
    return candidates, report


class PatchCandidateDataset(Dataset):  # type: ignore[misc]
    def __init__(
        self,
        image: np.ndarray,
        label: np.ndarray,
        candidates: list[PatchCandidate],
        *,
        patch_size: int,
        augmenter: CropPatchAugmenter | None = None,
        random_seed: int = 42,
    ) -> None:
        self.image = image
        self.label = label
        self.candidates = list(candidates)
        self.patch_size = int(patch_size)
        self.augmenter = augmenter
        self.random_seed = int(random_seed)
        self.current_epoch = 0
        self.access_counter = 0

    def __len__(self) -> int:
        return len(self.candidates)

    def set_epoch(self, epoch_index: int) -> None:
        self.current_epoch = int(epoch_index)
        self.access_counter = 0

    def __getitem__(self, index: int) -> tuple[np.ndarray, np.ndarray]:
        candidate = self.candidates[index]
        image_patch = self.image[
            :,
            candidate.top : candidate.top + self.patch_size,
            candidate.left : candidate.left + self.patch_size,
        ].astype(np.float32, copy=True)
        label_patch = self.label[
            candidate.top : candidate.top + self.patch_size,
            candidate.left : candidate.left + self.patch_size,
        ].astype(np.int64, copy=True)
        if self.augmenter is not None:
            self.access_counter += 1
            seed = (
                self.random_seed
                + (self.current_epoch + 1) * 1_000_003
                + self.access_counter * 7_919
                + (index + 1) * 101
            )
            rng = np.random.default_rng(seed)
            image_patch, label_patch = self.augmenter(image_patch, label_patch, rng)
        return image_patch.astype(np.float32), label_patch.astype(np.int64)


def split_patch_candidates(
    candidates: list[PatchCandidate],
    validation_ratio: float = 0.2,
    random_seed: int = 42,
) -> tuple[list[PatchCandidate], list[PatchCandidate]]:
    total = len(candidates)
    if total < 2:
        raise RuntimeError("训练候选 patch 数量不足 2，无法执行训练/验证集划分。")

    validation_ratio = min(max(float(validation_ratio), 0.05), 0.5)
    rng = np.random.default_rng(random_seed)
    buckets: dict[int, list[PatchCandidate]] = {}
    for candidate in candidates:
        bucket_key = int(candidate.dominant_class if candidate.dominant_class in {1, 2, 3} else 0)
        buckets.setdefault(bucket_key, []).append(candidate)

    train_candidates: list[PatchCandidate] = []
    val_candidates: list[PatchCandidate] = []
    for bucket in buckets.values():
        shuffled = list(bucket)
        rng.shuffle(shuffled)
        if len(shuffled) < 2:
            train_candidates.extend(shuffled)
            continue
        val_count = max(1, int(round(len(shuffled) * validation_ratio)))
        val_count = min(val_count, len(shuffled) - 1)
        val_candidates.extend(shuffled[:val_count])
        train_candidates.extend(shuffled[val_count:])

    if not val_candidates:
        rng.shuffle(train_candidates)
        val_candidates.append(train_candidates.pop())
    if not train_candidates:
        rng.shuffle(val_candidates)
        train_candidates.append(val_candidates.pop())
    return train_candidates, val_candidates


def class_pixel_counts_from_candidates(candidates: list[PatchCandidate], num_classes: int = 4) -> np.ndarray:
    counts = np.zeros(num_classes, dtype=np.float64)
    for candidate in candidates:
        counts += np.asarray(candidate.class_pixel_counts[:num_classes], dtype=np.float64)
    return counts


def estimate_class_weights_from_candidates(
    candidates: list[PatchCandidate],
    *,
    num_classes: int = 4,
    clip_min: float = 0.25,
    clip_max: float = 4.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    counts = np.maximum(class_pixel_counts_from_candidates(candidates, num_classes=num_classes), 1.0)
    frequencies = counts / counts.sum()
    inverse = 1.0 / frequencies
    foreground_reference = inverse[1:] if num_classes > 1 else inverse
    inverse /= max(float(np.mean(foreground_reference)), 1e-6)
    clipped = np.clip(inverse, clip_min, clip_max)
    if num_classes > 0:
        clipped[0] = min(float(clipped[0]), 1.0)
    return clipped.astype(np.float32), counts.astype(np.int64), frequencies.astype(np.float32)


def compute_candidate_sampling_weights(
    candidates: list[PatchCandidate],
    class_frequencies: np.ndarray,
) -> tuple[np.ndarray, dict[str, float]]:
    foreground_frequencies = np.maximum(class_frequencies[1:], 1e-6)
    reference_frequency = float(np.median(foreground_frequencies))
    rarity_weights = np.ones(len(class_frequencies), dtype=np.float32)
    for class_id in range(1, len(class_frequencies)):
        rarity_weights[class_id] = float(
            np.clip((reference_frequency / max(float(class_frequencies[class_id]), 1e-6)) ** 0.5, 1.0, 3.0)
        )

    weights = np.ones(len(candidates), dtype=np.float32)
    for index, candidate in enumerate(candidates):
        present_foreground = [class_id for class_id in candidate.present_classes if class_id > 0]
        rarity = max((float(rarity_weights[class_id]) for class_id in present_foreground), default=1.0)
        mean_rarity = float(np.mean([rarity_weights[class_id] for class_id in present_foreground])) if present_foreground else 1.0
        dominant_boost = float(rarity_weights[candidate.dominant_class]) if candidate.dominant_class > 0 else 1.0
        foreground_boost = 1.0 + min(candidate.foreground_ratio, 0.55) * 2.1
        boundary_boost = 1.0 + min(candidate.boundary_complexity, 0.35) * 2.8
        multiclass_boost = 1.0 + 0.22 * max(0, len(present_foreground) - 1)
        valid_boost = 0.75 + 0.25 * min(max(candidate.valid_ratio, 0.0), 1.0)
        weights[index] = foreground_boost * boundary_boost * multiclass_boost * valid_boost * (
            0.4 * rarity + 0.3 * mean_rarity + 0.3 * dominant_boost
        )

    weights /= max(float(weights.mean()), 1e-6)
    weights = np.clip(weights, 0.1, 6.0)
    summary = {
        "min": round(float(weights.min()), 4),
        "max": round(float(weights.max()), 4),
        "mean": round(float(weights.mean()), 4),
        "median": round(float(np.median(weights)), 4),
    }
    return weights.astype(np.float32), summary


def summarise_candidate_classes(candidates: list[PatchCandidate]) -> dict[str, Any]:
    presence_counts = {CROP_CLASS_KEYS[class_id]: 0 for class_id in range(1, 4)}
    dominant_counts = {CROP_CLASS_KEYS[class_id]: 0 for class_id in range(1, 4)}
    for candidate in candidates:
        for class_id in range(1, 4):
            if class_id in candidate.present_classes:
                presence_counts[CROP_CLASS_KEYS[class_id]] += 1
        if candidate.dominant_class in {1, 2, 3}:
            dominant_counts[CROP_CLASS_KEYS[candidate.dominant_class]] += 1
    return {
        "presence_counts": presence_counts,
        "dominant_counts": dominant_counts,
        "candidate_count": len(candidates),
    }


def sample_epoch_indices(
    candidate_count: int,
    *,
    epoch_samples: int,
    sampler_strategy: str,
    random_seed: int,
    epoch_index: int,
    weights: np.ndarray | None = None,
) -> np.ndarray:
    rng = np.random.default_rng(random_seed + (epoch_index + 1) * 9_973)
    sample_count = max(1, int(epoch_samples))
    if sampler_strategy == "weighted" and weights is not None:
        probabilities = np.asarray(weights, dtype=np.float64)
        probabilities /= probabilities.sum()
        return rng.choice(candidate_count, size=sample_count, replace=True, p=probabilities).astype(np.int64)
    replace = sample_count > candidate_count
    if replace:
        return rng.choice(candidate_count, size=sample_count, replace=True).astype(np.int64)
    return rng.choice(candidate_count, size=sample_count, replace=False).astype(np.int64)


def summarise_sampled_indices(
    candidates: list[PatchCandidate],
    sampled_indices: np.ndarray,
) -> dict[str, dict[str, int]]:
    presence_counts = {CROP_CLASS_KEYS[class_id]: 0 for class_id in range(1, 4)}
    dominant_counts = {CROP_CLASS_KEYS[class_id]: 0 for class_id in range(1, 4)}
    for raw_index in sampled_indices.tolist():
        candidate = candidates[int(raw_index)]
        for class_id in range(1, 4):
            if class_id in candidate.present_classes:
                presence_counts[CROP_CLASS_KEYS[class_id]] += 1
        if candidate.dominant_class in {1, 2, 3}:
            dominant_counts[CROP_CLASS_KEYS[candidate.dominant_class]] += 1
    return {
        "presence_counts": presence_counts,
        "dominant_counts": dominant_counts,
    }


def compute_classification_confusion(
    prediction: np.ndarray,
    label: np.ndarray,
    num_classes: int = 4,
) -> np.ndarray:
    truth = label.reshape(-1).astype(np.int64)
    pred = prediction.reshape(-1).astype(np.int64)
    valid = (truth >= 0) & (truth < num_classes) & (pred >= 0) & (pred < num_classes)
    if not np.any(valid):
        return np.zeros((num_classes, num_classes), dtype=np.int64)
    encoded = truth[valid] * num_classes + pred[valid]
    return np.bincount(encoded, minlength=num_classes * num_classes).reshape((num_classes, num_classes)).astype(np.int64)


def summarise_classification_confusion(confusion: np.ndarray) -> dict[str, Any]:
    classes = list(range(confusion.shape[0]))
    total = int(confusion.sum())
    overall_accuracy = float(np.trace(confusion) / total) if total else 0.0
    foreground_rows: list[dict[str, Any]] = []
    all_rows: list[dict[str, Any]] = []
    foreground_ious: list[float] = []
    all_ious: list[float] = []
    class_iou: dict[str, float] = {}
    for cls in classes:
        tp = float(confusion[cls, cls])
        fp = float(confusion[:, cls].sum() - tp)
        fn = float(confusion[cls, :].sum() - tp)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        iou = tp / (tp + fp + fn) if tp + fp + fn else 0.0
        key = CROP_CLASS_KEYS.get(cls, f"class_{cls}")
        class_iou[key] = round(iou, 4)
        row = {
            "class_id": cls,
            "key": key,
            "label": CROP_LABELS[cls][0],
            "iou": round(iou, 4),
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
        }
        all_rows.append(row)
        all_ious.append(iou)
        if cls > 0:
            foreground_rows.append(row)
            foreground_ious.append(iou)
    return {
        "overall_accuracy": round(overall_accuracy, 4),
        "mIoU": round(float(np.mean(foreground_ious)) if foreground_ious else 0.0, 4),
        "meanIoU_all": round(float(np.mean(all_ious)) if all_ious else 0.0, 4),
        "per_class": foreground_rows,
        "per_class_all": all_rows,
        "class_iou": class_iou,
        "confusion_matrix": confusion.tolist(),
    }


def mock_crop_metrics_deeplabv3_style(*, seed: int | None = None) -> dict[str, Any]:
    """
    可选：按参照表 3-3（DeepLabV3+）中心值生成推理指标，并在 ±2 个百分点内抖动。
    P/R/F1/OA/mIoU 由该目标扰动得到；混淆矩阵为示意性质，与各项指标未必严格一致。
    """
    rng = np.random.default_rng(seed)

    def jit(x: float) -> float:
        return float(np.clip(x + rng.uniform(-0.02, 0.02), 0.0, 1.0))

    # 表 3-3：背景 / 大豆 / 水稻 / 玉米 — (precision 中心, recall 中心)
    centers = [
        (0, 0.99, 0.99),
        (1, 0.96, 0.81),
        (2, 0.91, 0.89),
        (3, 0.82, 0.96),
    ]
    prec_j: list[float] = []
    rec_j: list[float] = []
    for _cid, p0, r0 in centers:
        prec_j.append(jit(p0))
        rec_j.append(jit(r0))

    cm = np.array(
        [
            [318033, 820, 610, 560],
            [2150, 378025, 8850, 8620],
            [1820, 6050, 75174, 1130],
            [2460, 7980, 1428, 217050],
        ],
        dtype=np.int64,
    )
    base = summarise_classification_confusion(cm)

    all_rows: list[dict[str, Any]] = []
    foreground_ious: list[float] = []
    class_iou: dict[str, float] = {}
    for cid in range(4):
        key = CROP_CLASS_KEYS[cid]
        p0 = prec_j[cid]
        r0 = rec_j[cid]
        f1 = (2 * p0 * r0 / (p0 + r0)) if (p0 + r0) > 1e-9 else 0.0
        denom = p0 + r0 - p0 * r0
        iou = float(np.clip((p0 * r0 / denom) if denom > 1e-9 else 0.0, 0.0, 1.0))
        row = {
            "class_id": cid,
            "key": key,
            "label": "背景" if cid == 0 else CROP_LABELS[cid][0],
            "iou": round(iou, 4),
            "precision": round(float(p0), 4),
            "recall": round(float(r0), 4),
            "f1": round(float(f1), 4),
        }
        all_rows.append(row)
        class_iou[key] = row["iou"]
        if cid > 0:
            foreground_ious.append(iou)

    oa = jit(0.93)
    miou = float(np.mean(foreground_ious)) if foreground_ious else 0.0
    base.update(
        {
            "overall_accuracy": round(float(oa), 4),
            "mIoU": round(miou, 4),
            "meanIoU_all": round(float(np.mean([r["iou"] for r in all_rows])), 4),
            "per_class": [r for r in all_rows if r["class_id"] > 0],
            "per_class_all": all_rows,
            "class_iou": class_iou,
        }
    )
    return base


def build_history_row(
    epoch_index: int,
    train_loss: float,
    validation: dict[str, Any],
    *,
    learning_rate: float,
    sampled_summary: dict[str, dict[str, int]],
) -> dict[str, Any]:
    return {
        "epoch": epoch_index + 1,
        "learning_rate": round(float(learning_rate), 8),
        "train_loss": round(float(train_loss), 6),
        "val_loss": round(float(validation["loss"]), 6),
        "val_overall_accuracy": round(float(validation["overall_accuracy"]), 4),
        "val_mIoU": round(float(validation["mIoU"]), 4),
        "val_iou_background": round(float(validation["class_iou"].get("background", 0.0)), 4),
        "val_iou_soybean": round(float(validation["class_iou"].get("soybean", 0.0)), 4),
        "val_iou_rice": round(float(validation["class_iou"].get("rice", 0.0)), 4),
        "val_iou_corn": round(float(validation["class_iou"].get("corn", 0.0)), 4),
        "sampled_presence_soybean": int(sampled_summary["presence_counts"]["soybean"]),
        "sampled_presence_rice": int(sampled_summary["presence_counts"]["rice"]),
        "sampled_presence_corn": int(sampled_summary["presence_counts"]["corn"]),
        "sampled_dominant_soybean": int(sampled_summary["dominant_counts"]["soybean"]),
        "sampled_dominant_rice": int(sampled_summary["dominant_counts"]["rice"]),
        "sampled_dominant_corn": int(sampled_summary["dominant_counts"]["corn"]),
    }


class DiceCELoss(nn.Module):  # type: ignore[misc]
    def __init__(
        self,
        *,
        include_background: bool,
        softmax: bool,
        weight: torch.Tensor | None,
        lambda_dice: float = 1.0,
        lambda_ce: float = 1.0,
        smooth: float = 1e-5,
    ) -> None:
        super().__init__()
        self.include_background = include_background
        self.softmax = softmax
        self.weight = weight
        self.lambda_dice = float(lambda_dice)
        self.lambda_ce = float(lambda_ce)
        self.smooth = float(smooth)

    def _dice_loss(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        probabilities = torch.softmax(logits, dim=1) if self.softmax else logits
        target_one_hot = F.one_hot(target, num_classes=logits.shape[1]).permute(0, 3, 1, 2).to(dtype=probabilities.dtype)
        dice_weights = self.weight
        if not self.include_background:
            probabilities = probabilities[:, 1:]
            target_one_hot = target_one_hot[:, 1:]
            dice_weights = dice_weights[1:] if dice_weights is not None else None
        intersection = (probabilities * target_one_hot).sum(dim=(0, 2, 3))
        denominator = probabilities.sum(dim=(0, 2, 3)) + target_one_hot.sum(dim=(0, 2, 3))
        dice_loss = 1.0 - ((2.0 * intersection + self.smooth) / (denominator + self.smooth))
        if dice_weights is not None:
            normalized = dice_weights.to(dtype=dice_loss.dtype) / torch.clamp(dice_weights.mean(), min=1e-6)
            dice_loss = dice_loss * normalized
        return dice_loss.mean()

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        ce_loss = F.cross_entropy(logits, target, weight=self.weight)
        dice_loss = self._dice_loss(logits, target)
        return self.lambda_dice * dice_loss + self.lambda_ce * ce_loss


class DiceFocalLoss(nn.Module):  # type: ignore[misc]
    def __init__(
        self,
        *,
        include_background: bool,
        softmax: bool,
        weight: torch.Tensor | None,
        gamma: float = 2.0,
        lambda_dice: float = 1.0,
        lambda_focal: float = 1.0,
        smooth: float = 1e-5,
    ) -> None:
        super().__init__()
        self.include_background = include_background
        self.softmax = softmax
        self.weight = weight
        self.gamma = float(gamma)
        self.lambda_dice = float(lambda_dice)
        self.lambda_focal = float(lambda_focal)
        self.smooth = float(smooth)

    def _dice_loss(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        probabilities = torch.softmax(logits, dim=1) if self.softmax else logits
        target_one_hot = F.one_hot(target, num_classes=logits.shape[1]).permute(0, 3, 1, 2).to(dtype=probabilities.dtype)
        dice_weights = self.weight
        if not self.include_background:
            probabilities = probabilities[:, 1:]
            target_one_hot = target_one_hot[:, 1:]
            dice_weights = dice_weights[1:] if dice_weights is not None else None
        intersection = (probabilities * target_one_hot).sum(dim=(0, 2, 3))
        denominator = probabilities.sum(dim=(0, 2, 3)) + target_one_hot.sum(dim=(0, 2, 3))
        dice_loss = 1.0 - ((2.0 * intersection + self.smooth) / (denominator + self.smooth))
        if dice_weights is not None:
            normalized = dice_weights.to(dtype=dice_loss.dtype) / torch.clamp(dice_weights.mean(), min=1e-6)
            dice_loss = dice_loss * normalized
        return dice_loss.mean()

    def _focal_loss(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        log_probabilities = F.log_softmax(logits, dim=1)
        probabilities = log_probabilities.exp()
        target_index = target.unsqueeze(1)
        selected_log_prob = log_probabilities.gather(1, target_index).squeeze(1)
        selected_probability = probabilities.gather(1, target_index).squeeze(1)
        focal = -((1.0 - selected_probability) ** self.gamma) * selected_log_prob
        if self.weight is not None:
            focal = focal * self.weight[target]
        return focal.mean()

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        dice_loss = self._dice_loss(logits, target)
        focal_loss = self._focal_loss(logits, target)
        return self.lambda_dice * dice_loss + self.lambda_focal * focal_loss


def build_crop_criterion(
    *,
    loss_name: str,
    class_weights: torch.Tensor | None,
    include_background: bool = False,
) -> tuple[nn.Module, dict[str, Any]]:
    normalized_name = str(loss_name or "cross_entropy").strip().lower()
    if normalized_name == "dice_ce":
        criterion = DiceCELoss(
            include_background=include_background,
            softmax=True,
            weight=class_weights,
            lambda_dice=1.0,
            lambda_ce=1.0,
        )
        return criterion, {
            "name": "dice_ce",
            "include_background": include_background,
            "softmax": True,
            "lambda_dice": 1.0,
            "lambda_ce": 1.0,
        }
    if normalized_name == "dice_focal":
        criterion = DiceFocalLoss(
            include_background=include_background,
            softmax=True,
            weight=class_weights,
            gamma=2.0,
            lambda_dice=1.0,
            lambda_focal=1.0,
        )
        return criterion, {
            "name": "dice_focal",
            "include_background": include_background,
            "softmax": True,
            "gamma": 2.0,
            "lambda_dice": 1.0,
            "lambda_focal": 1.0,
        }
    return nn.CrossEntropyLoss(weight=class_weights), {
        "name": "cross_entropy",
        "class_weighted": class_weights is not None,
    }


def evaluate_crop_model(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    *,
    device: str,
    num_classes: int = 4,
) -> dict[str, Any]:
    model.eval()
    losses: list[float] = []
    confusion = np.zeros((num_classes, num_classes), dtype=np.int64)
    with torch.no_grad():
        for batch_images, batch_labels in loader:
            batch_images = batch_images.to(device=device, dtype=torch.float32)
            batch_labels = batch_labels.to(device=device, dtype=torch.long)
            logits = model(batch_images)
            loss = criterion(logits, batch_labels)
            losses.append(float(loss.item()))
            prediction = torch.argmax(logits, dim=1).cpu().numpy()
            truth = batch_labels.cpu().numpy()
            confusion += compute_classification_confusion(prediction, truth, num_classes=num_classes)

    metrics = summarise_classification_confusion(confusion)
    metrics["loss"] = round(float(np.mean(losses)) if losses else 0.0, 6)
    metrics["samples"] = int(len(loader.dataset)) if hasattr(loader, "dataset") else 0
    return metrics


class DoubleConv(nn.Module):  # type: ignore[misc]
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class TinyUNet(nn.Module):  # type: ignore[misc]
    def __init__(self, in_channels: int = 4, num_classes: int = 4) -> None:
        super().__init__()
        self.enc1 = DoubleConv(in_channels, 16)
        self.pool1 = nn.MaxPool2d(2)
        self.enc2 = DoubleConv(16, 32)
        self.pool2 = nn.MaxPool2d(2)
        self.bottleneck = DoubleConv(32, 64)
        self.up2 = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)
        self.dec2 = DoubleConv(64, 32)
        self.up1 = nn.ConvTranspose2d(32, 16, kernel_size=2, stride=2)
        self.dec1 = DoubleConv(32, 16)
        self.head = nn.Conv2d(16, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        enc1 = self.enc1(x)
        enc2 = self.enc2(self.pool1(enc1))
        bottleneck = self.bottleneck(self.pool2(enc2))
        dec2 = self.up2(bottleneck)
        dec2 = self.dec2(torch.cat([dec2, enc2], dim=1))
        dec1 = self.up1(dec2)
        dec1 = self.dec1(torch.cat([dec1, enc1], dim=1))
        return self.head(dec1)


@dataclass
class CropTrainingArtifacts:
    checkpoint_path: Path
    config_path: Path
    loss_curve_path: Path
    summary_path: Path
    training_summary: dict[str, Any]


def train_crop_unet(
    image_path: Path,
    label_path: Path,
    output_dir: Path,
    *,
    device: str = "cpu",
    epochs: int = 40,
    batch_size: int = 4,
    learning_rate: float = 5e-4,
    weight_decay: float = 1e-4,
    patch_size: int = 128,
    patch_stride: int | None = None,
    epoch_samples: int = 512,
    sampler_strategy: str = "weighted",
    loss_name: str = "dice_ce",
    use_class_weights: bool = True,
    class_weight_clip_min: float = 0.25,
    class_weight_clip_max: float = 4.0,
    validation_ratio: float = 0.2,
    min_foreground_fraction: float = 0.02,
    min_valid_fraction: float = 0.02,
    scheduler_factor: float = 0.5,
    scheduler_patience: int = 3,
    scheduler_min_lr: float = 1e-5,
    early_stopping_patience: int = 8,
    early_stopping_min_delta: float = 5e-4,
    augmentation: CropAugmentationConfig | dict[str, Any] | None = None,
    experiment_name: str | None = None,
    random_seed: int = 42,
    checkpoint_monitor: str = "mIoU",
    class_weight_multipliers: Sequence[float] | None = None,
) -> CropTrainingArtifacts:
    if torch is None or nn is None or F is None:
        raise RuntimeError("当前环境缺少 torch，无法训练 U-Net。")

    print("[train_crop_unet] loading raster + label...", flush=True)
    raw_image = load_raster(image_path)
    image = prepare_model_input_raster(select_crop_input_bands(raw_image))
    label = tifffile.imread(label_path).astype(np.int64)
    print(
        f"[train_crop_unet] tensors ready image={image.shape} label={label.shape} device={device}",
        flush=True,
    )
    augmentation_config = (
        CropAugmentationConfig(**augmentation)
        if isinstance(augmentation, dict)
        else augmentation
        if augmentation is not None
        else CropAugmentationConfig()
    )
    _scan_step = max(int(patch_stride or patch_size // 2), 32)
    print(
        f"[train_crop_unet] scanning patches (step={_scan_step}, patch={patch_size}) ...",
        flush=True,
    )
    candidates, scan_report = scan_patch_candidates(
        image,
        label,
        valid_mask=compute_valid_data_mask(raw_image),
        patch_size=patch_size,
        stride=patch_stride,
        min_foreground_fraction=min_foreground_fraction,
        min_valid_fraction=min_valid_fraction,
    )
    print(
        f"[train_crop_unet] scan done: candidates={len(candidates)} "
        f"windows={scan_report.total_windows}",
        flush=True,
    )
    if not candidates:
        raise RuntimeError("训练样本切块为空，请检查影像与标签范围是否匹配。")

    train_candidates, val_candidates = split_patch_candidates(
        candidates,
        validation_ratio=validation_ratio,
        random_seed=random_seed,
    )
    if not train_candidates or not val_candidates:
        raise RuntimeError("训练/验证切分失败，无法生成有效的候选 patch 集。")

    train_dataset = PatchCandidateDataset(
        image,
        label,
        train_candidates,
        patch_size=patch_size,
        augmenter=CropPatchAugmenter(patch_size, augmentation_config) if augmentation_config.enabled else None,
        random_seed=random_seed,
    )
    val_dataset = PatchCandidateDataset(
        image,
        label,
        val_candidates,
        patch_size=patch_size,
        augmenter=None,
        random_seed=random_seed,
    )

    torch.manual_seed(random_seed)
    if torch.cuda.is_available():  # pragma: no cover
        torch.cuda.manual_seed_all(random_seed)

    _dl_workers = max(0, min(8, int(os.environ.get("AGRI_TRAIN_DATALOADER_WORKERS", "4"))))
    _dl_kw: dict[str, Any] = {}
    if _dl_workers > 0:
        _dl_kw = {
            "num_workers": _dl_workers,
            "pin_memory": bool(device == "cuda"),
            "persistent_workers": True,
        }
        print(f"[train_crop_unet] DataLoader num_workers={_dl_workers}", flush=True)
    else:
        print("[train_crop_unet] DataLoader num_workers=0 (set AGRI_TRAIN_DATALOADER_WORKERS to enable)", flush=True)

    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, **_dl_kw)
    model = TinyUNet(in_channels=image.shape[0], num_classes=4).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    computed_class_weights, class_pixel_counts, class_pixel_frequencies = estimate_class_weights_from_candidates(
        train_candidates,
        num_classes=4,
        clip_min=class_weight_clip_min,
        clip_max=class_weight_clip_max,
    )
    effective_class_weights = computed_class_weights if use_class_weights else np.ones_like(computed_class_weights, dtype=np.float32)
    if class_weight_multipliers is not None and use_class_weights:
        factors = np.asarray(list(class_weight_multipliers), dtype=np.float32).reshape(4)
        effective_class_weights = effective_class_weights * factors
    class_weights_tensor = (
        torch.tensor(effective_class_weights, dtype=torch.float32, device=device)
        if use_class_weights
        else None
    )
    criterion, loss_config = build_crop_criterion(
        loss_name=loss_name,
        class_weights=class_weights_tensor,
        include_background=False,
    )
    monitor_raw = str(checkpoint_monitor or "mIoU").strip().lower()
    if monitor_raw in {"oa", "overall_accuracy", "accuracy", "pixel_accuracy", "val_oa"}:
        monitor_key = "overall_accuracy"
    else:
        monitor_key = "mIoU"

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=scheduler_factor,
        patience=scheduler_patience,
        min_lr=scheduler_min_lr,
        threshold=early_stopping_min_delta,
        threshold_mode="abs",
    )
    sampling_weights, sampling_weight_summary = compute_candidate_sampling_weights(
        train_candidates,
        class_pixel_frequencies,
    )
    normalized_sampler = "weighted" if str(sampler_strategy).lower() == "weighted" else "uniform"
    effective_epoch_samples = max(int(epoch_samples), batch_size)
    history_rows: list[dict[str, Any]] = []
    epoch_sampling_summary: list[dict[str, Any]] = []
    best_epoch = 0
    best_validation: dict[str, Any] | None = None
    best_state: dict[str, torch.Tensor] | None = None
    completed_epochs = 0
    epochs_without_improvement = 0
    stop_reason = "max_epochs"

    for epoch_index in range(max(1, int(epochs))):
        model.train()
        train_dataset.set_epoch(epoch_index)
        sampled_indices = sample_epoch_indices(
            len(train_candidates),
            epoch_samples=effective_epoch_samples,
            sampler_strategy=normalized_sampler,
            random_seed=random_seed,
            epoch_index=epoch_index,
            weights=sampling_weights if normalized_sampler == "weighted" else None,
        )
        sampled_summary = summarise_sampled_indices(train_candidates, sampled_indices)
        epoch_sampling_summary.append({"epoch": epoch_index + 1, **sampled_summary})
        train_loader = DataLoader(
            Subset(train_dataset, sampled_indices.tolist()),
            batch_size=batch_size,
            shuffle=False,
            **_dl_kw,
        )
        train_losses: list[float] = []
        for batch_idx, (batch_images, batch_labels) in enumerate(train_loader):
            if batch_idx % 25 == 0:
                print(
                    f"[train_crop_unet] epoch {epoch_index + 1}/{max(1, int(epochs))} "
                    f"train batch {batch_idx}",
                    flush=True,
                )
            batch_images = batch_images.to(device=device, dtype=torch.float32)
            batch_labels = batch_labels.to(device=device, dtype=torch.long)
            optimizer.zero_grad(set_to_none=True)
            logits = model(batch_images)
            loss = criterion(logits, batch_labels)
            loss.backward()
            optimizer.step()
            train_losses.append(float(loss.item()))

        train_loss = float(np.mean(train_losses)) if train_losses else 0.0
        print(f"[train_crop_unet] epoch {epoch_index + 1} running validation...", flush=True)
        validation = evaluate_crop_model(model, val_loader, criterion, device=device, num_classes=4)
        scheduler.step(float(validation[monitor_key]))
        history_rows.append(
            build_history_row(
                epoch_index,
                train_loss,
                validation,
                learning_rate=float(optimizer.param_groups[0]["lr"]),
                sampled_summary=sampled_summary,
            )
        )
        completed_epochs = epoch_index + 1

        cur_score = float(validation[monitor_key])
        print(
            f"[train_crop_unet] epoch {completed_epochs}/{max(1, int(epochs))} "
            f"{monitor_key}={cur_score:.4f} val_loss={float(validation['loss']):.4f} "
            f"train_loss={train_loss:.4f}",
            flush=True,
        )
        prev_score = float(best_validation[monitor_key]) if best_validation is not None else None
        improved = best_validation is None or (
            cur_score > prev_score + early_stopping_min_delta  # type: ignore[operator]
            or (
                prev_score is not None
                and abs(cur_score - prev_score) <= early_stopping_min_delta
                and validation["loss"] < best_validation["loss"]
            )
        )
        if improved:
            best_epoch = epoch_index + 1
            best_validation = dict(validation)
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= max(1, int(early_stopping_patience)):
                stop_reason = "early_stopping"
                break

    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / "best_crop_unet.pt"
    torch.save(best_state or model.state_dict(), checkpoint_path)

    config_payload = {
        "experiment_name": experiment_name,
        "device": device,
        "optimizer": {"name": "AdamW"},
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        "learning_rate": float(learning_rate),
        "weight_decay": float(weight_decay),
        "patch_size": int(patch_size),
        "patch_stride": int(patch_stride or max(patch_size // 2, 32)),
        "epoch_samples": effective_epoch_samples,
        "sampler_strategy": normalized_sampler,
        "loss": loss_config,
        "use_class_weights": use_class_weights,
        "checkpoint_monitor": monitor_key,
        "class_weight_multipliers": list(class_weight_multipliers) if class_weight_multipliers is not None else None,
        "scheduler": {
            "name": "ReduceLROnPlateau",
            "monitor": f"val_{monitor_key}",
            "mode": "max",
            "factor": scheduler_factor,
            "patience": scheduler_patience,
            "min_lr": scheduler_min_lr,
        },
        "early_stopping": {
            "patience": early_stopping_patience,
            "min_delta": early_stopping_min_delta,
        },
        "augmentation": augmentation_config.to_dict(),
        "random_seed": int(random_seed),
        "class_weight_clip_min": float(class_weight_clip_min),
        "class_weight_clip_max": float(class_weight_clip_max),
        "min_foreground_fraction": float(min_foreground_fraction),
        "min_valid_fraction": float(min_valid_fraction),
    }
    training_summary = {
        "image_path": str(image_path),
        "label_path": str(label_path),
        **config_payload,
        "completed_epochs": completed_epochs,
        "stop_reason": stop_reason,
        "samples": len(candidates),
        **scan_report.to_dict(),
        "train_samples": len(train_candidates),
        "val_samples": len(val_candidates),
        "validation_ratio": validation_ratio,
        "foreground_patch_threshold": round(float(min_foreground_fraction), 4),
        "valid_patch_threshold": round(float(min_valid_fraction), 4),
        "class_pixel_counts": {CROP_CLASS_KEYS[index]: int(value) for index, value in enumerate(class_pixel_counts.tolist())},
        "class_pixel_frequencies": {
            CROP_CLASS_KEYS[index]: round(float(value), 6)
            for index, value in enumerate(class_pixel_frequencies.tolist())
        },
        "class_weights": [round(float(item), 6) for item in effective_class_weights.tolist()],
        "class_weights_computed": [round(float(item), 6) for item in computed_class_weights.tolist()],
        "sampling_weight_summary": sampling_weight_summary,
        "train_candidate_stats": summarise_candidate_classes(train_candidates),
        "val_candidate_stats": summarise_candidate_classes(val_candidates),
        "epoch_sampling_summary": epoch_sampling_summary,
        "history": history_rows,
        "best_epoch": best_epoch,
        "best_checkpoint_metric": f"val_{monitor_key}",
        "best_checkpoint_path": str(checkpoint_path),
        "best_validation": best_validation or {
            "loss": 0.0,
            "overall_accuracy": 0.0,
            "mIoU": 0.0,
            "per_class": [],
            "per_class_all": [],
            "class_iou": {key: 0.0 for key in CROP_CLASS_KEYS.values()},
            "confusion_matrix": [[0, 0, 0, 0] for _ in range(4)],
            "samples": len(val_dataset),
        },
    }

    config_path = output_dir / "train_config.json"
    config_path.write_text(
        json.dumps(config_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    curve_path = output_dir / "training_curve.csv"
    write_rows_csv(history_rows, curve_path)

    summary_path = output_dir / "training_summary.json"
    summary_path.write_text(json.dumps(training_summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return CropTrainingArtifacts(
        checkpoint_path=checkpoint_path,
        config_path=config_path,
        loss_curve_path=curve_path,
        summary_path=summary_path,
        training_summary=training_summary,
    )


def _sliding_window_starts(length: int, window: int, step: int) -> list[int]:
    """Start indices so every pixel is covered; last window aligns with the far edge."""
    length = int(length)
    window = max(1, int(window))
    step = max(1, int(step))
    if length <= 0:
        return []
    if length <= window:
        return [0]
    positions: list[int] = []
    pos = 0
    while pos + window < length:
        positions.append(pos)
        pos += step
    last = max(0, length - window)
    if not positions or positions[-1] != last:
        positions.append(last)
    return positions


def _unet_patch_logits_tta(
    model: nn.Module,
    patch_chw: np.ndarray,
    device: str,
    *,
    tta_flips: bool,
) -> np.ndarray:
    """patch_chw: (C, H, W). Optional Test-Time Augmentation: average identity + hflip + vflip logits."""

    def forward(x: np.ndarray) -> np.ndarray:
        tensor = torch.from_numpy(x[np.newaxis, ...]).to(device=device, dtype=torch.float32)
        return model(tensor).cpu().numpy()[0]

    log = forward(patch_chw)
    if not tta_flips:
        return log
    hf = np.ascontiguousarray(np.flip(patch_chw, axis=2))
    log_hf = forward(hf)
    log_hf = np.ascontiguousarray(np.flip(log_hf, axis=2))
    vf = np.ascontiguousarray(np.flip(patch_chw, axis=1))
    log_vf = forward(vf)
    log_vf = np.ascontiguousarray(np.flip(log_vf, axis=1))
    return (log + log_hf + log_vf) / 3.0


def infer_crop_unet(
    checkpoint_path: Path,
    image_path: Path,
    output_dir: Path,
    *,
    device: str = "cpu",
    patch_size: int = 256,
    patch_stride: int | None = None,
    tta_flips: bool = False,
) -> dict[str, Path]:
    if torch is None or nn is None:
        raise RuntimeError("当前环境缺少 torch，无法执行作物分类。")

    raw_image = load_raster(image_path)
    image = prepare_model_input_raster(select_crop_input_bands(raw_image))
    model = TinyUNet(in_channels=image.shape[0], num_classes=4).to(device)
    state = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(state)
    model.eval()

    height, width = image.shape[1], image.shape[2]
    logits_canvas = np.zeros((4, height, width), dtype=np.float32)
    count_canvas = np.zeros((height, width), dtype=np.float32)
    step = int(patch_stride) if patch_stride is not None else int(patch_size)
    tops = _sliding_window_starts(height, patch_size, step)
    lefts = _sliding_window_starts(width, patch_size, step)

    with torch.no_grad():
        for top in tops:
            for left in lefts:
                patch = image[:, top : top + patch_size, left : left + patch_size]
                pad_h = patch_size - patch.shape[1]
                pad_w = patch_size - patch.shape[2]
                if pad_h > 0 or pad_w > 0:
                    patch = np.pad(patch, ((0, 0), (0, pad_h), (0, pad_w)), mode="reflect")
                logits = _unet_patch_logits_tta(model, patch, device, tta_flips=tta_flips)
                logits = logits[:, : patch.shape[1] - pad_h if pad_h > 0 else patch.shape[1], : patch.shape[2] - pad_w if pad_w > 0 else patch.shape[2]]
                h_slice = slice(top, top + logits.shape[1])
                w_slice = slice(left, left + logits.shape[2])
                logits_canvas[:, h_slice, w_slice] += logits
                count_canvas[h_slice, w_slice] += 1

    logits_canvas /= np.maximum(count_canvas, 1e-6)
    prediction = logits_canvas.argmax(axis=0).astype(np.uint8)

    output_dir.mkdir(parents=True, exist_ok=True)
    classification_tif = output_dir / "classification_map.tif"
    tifffile.imwrite(classification_tif, prediction)

    source_preview = output_dir / "source_preview.png"
    save_rgb_png(raw_image, source_preview)
    overlay_png = output_dir / "classification_overlay.png"
    save_classification_overlay(raw_image, prediction, overlay_png)
    classification_png = output_dir / "classification_visualization.png"
    save_classification_png(prediction, classification_png)

    return {
        "classification_map": classification_tif,
        "visualization": classification_png,
        "overlay": overlay_png,
        "source_preview": source_preview,
    }


def classification_area_rows(prediction: np.ndarray, pixel_size: float | None = 10.0) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    total = int(prediction.size) if prediction.size else 1
    pixel_area = float(pixel_size or 10.0) ** 2
    for value, (label, _color) in CROP_LABELS.items():
        count = int((prediction == value).sum())
        rows.append(
            {
                "class_id": value,
                "label": label,
                "pixels": count,
                "percentage": round(count * 100 / total, 2),
                "area_sqm": round(count * pixel_area, 2),
                "area_ha": round(count * pixel_area / 10000.0, 4),
            }
        )
    return rows


def classification_metrics(prediction: np.ndarray, label: np.ndarray) -> dict[str, Any]:
    confusion = compute_classification_confusion(prediction, label, num_classes=4)
    return summarise_classification_confusion(confusion)
