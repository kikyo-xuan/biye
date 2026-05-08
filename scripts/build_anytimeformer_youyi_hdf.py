"""
Build an AnytimeFormer-compatible HDF + reference GeoTIFF from friendship cut time series.

The portable Germany checkpoint expects:
  - 54 Sentinel-2 timesteps (config d_time: 54)
  - 10 spectral bands (config d_feature: 10)
  - mask keys missing_mask_40% / indicating_mask_40%
  - auxiliary SAR streams X_aux (120 x 2) when with_X_aux=True

Your cut_597_*.tif stack has fewer dates and only 4 bands; this script:
  - crops a square window (default 384 px);
  - resamples time to 54 steps by temporal blending;
  - maps 4 bands (assumed Blue,Green,Red,NIR) -> 10 S2-like bands via interpolation/heuristic
    (--spectral s2l2a, default) or legacy repetition (--spectral legacy);
  - sets HDF ``date`` to DOYs interpolated along the observation timeline (not uniform 1..365).

Still not a substitute for real L2A 10-band stacks for production science.

Outputs:
  data/youyi_anytimeformer/for_upload/youyi_anytime.zip  (contains .hdf + ref .tif)

Web UI: create upload type 「哨兵时序」 / sentinel_timeseries, pick this zip, then run
「时序补全」「任意时刻重建」或组合任务；目标日期填观测区间内 DOY。
"""

from __future__ import annotations

import argparse
import json
import re
from datetime import datetime
from pathlib import Path

import h5py
import numpy as np
import tifffile

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CUT_DIR = PROJECT_ROOT / "backend" / "data" / "customer_assets" / "cut_S2_c597" / "cut"
OUT_DIR = PROJECT_ROOT / "data" / "youyi_anytimeformer" / "for_upload"

DATE_RE = re.compile(r"cut_597_(\d{8})\.tif$", re.IGNORECASE)


def _parse_date(path: Path) -> tuple[Path, str, int]:
    m = DATE_RE.search(path.name)
    if not m:
        raise ValueError(f"unexpected filename: {path.name}")
    ymd = m.group(1)
    iso = f"{ymd[:4]}-{ymd[4:6]}-{ymd[6:8]}"
    doy = int(datetime.strptime(ymd, "%Y%m%d").strftime("%j"))
    return path, iso, doy


def _to_uint16_s2(arr: np.ndarray) -> np.ndarray:
    x = np.asarray(arr, dtype=np.float32)
    finite = np.isfinite(x)
    x = np.where(finite, x, 0.0)
    mx = float(x.max()) if x.size else 0.0
    if mx <= 1.5:
        x = np.clip(x, 0.0, 1.0) * 10000.0
    else:
        x = np.clip(x, 0.0, 10000.0)
    return np.clip(np.round(x), 0, 10000).astype(np.uint16)


def _pad_bands_legacy(hwc4: np.ndarray) -> np.ndarray:
    if hwc4.shape[-1] != 4:
        raise ValueError(f"need 4 bands last axis, got {hwc4.shape}")
    u = _to_uint16_s2(hwc4)
    h, w, _ = u.shape
    out = np.zeros((h, w, 10), dtype=np.uint16)
    out[..., :4] = u
    nir = u[..., 3:4]
    out[..., 4:] = np.concatenate([nir, nir, u[..., 2:3], u[..., 1:2], u[..., 0:1], u[..., 2:3]], axis=-1)
    return out


def _four_band_to_s2l2a(hwc4: np.ndarray) -> np.ndarray:
    """Blue, Green, Red, NIR -> B2,B3,B4,B5,B6,B7,B8,B8A,B11,B12 approximation (reflectance 0..1)."""
    if hwc4.shape[-1] != 4:
        raise ValueError(f"need 4 bands last axis, got {hwc4.shape}")
    u = _to_uint16_s2(hwc4)
    b = u[..., 0].astype(np.float32) / 10000.0
    g = u[..., 1].astype(np.float32) / 10000.0
    r = u[..., 2].astype(np.float32) / 10000.0
    n = u[..., 3].astype(np.float32) / 10000.0
    re1 = r + (n - r) * 0.28
    re2 = r + (n - r) * 0.52
    re3 = r + (n - r) * 0.72
    b8a = n * 0.94 + r * 0.06
    swir1 = np.clip(n * 0.68 + g * 0.22, 0.0, 1.0)
    swir2 = np.clip(n * 0.52 + g * 0.18, 0.0, 1.0)
    stack = np.stack([b, g, r, re1, re2, re3, n, b8a, swir1, swir2], axis=-1)
    return np.clip(np.round(stack * 10000.0), 0, 10000).astype(np.uint16)


def _crop_center(hwcb: np.ndarray, size: int) -> np.ndarray:
    h, w = hwcb.shape[:2]
    if h < size or w < size:
        raise ValueError(f"scene {h}x{w} smaller than crop {size}")
    top = (h - size) // 2
    left = (w - size) // 2
    return hwcb[top : top + size, left : left + size, :]


def _resample_time(stack: list[np.ndarray], target_t: int) -> np.ndarray:
    """stack: list length orig_T of (H,W,10) -> array (H,W,target_T,10)."""
    orig_t = len(stack)
    if orig_t < 2:
        raise ValueError("need at least two observation dates")
    idx = np.linspace(0, orig_t - 1, target_t)
    frames: list[np.ndarray] = []
    base = np.stack([s.astype(np.float32) for s in stack], axis=0)  # T,H,W,B
    for i in idx:
        lo = int(np.floor(i))
        hi = int(np.minimum(lo + 1, orig_t - 1))
        wgt = float(i - lo)
        blended = base[lo] * (1.0 - wgt) + base[hi] * wgt
        frames.append(np.clip(np.round(blended), 0, 10000).astype(np.uint16))
    return np.stack(frames, axis=2)  # H,W,T,B


def _build_aux(sample_count: int, aux_t: int = 120) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    aux_days = np.linspace(1, 365, aux_t, dtype=np.float32)
    aux_features = np.stack(
        [np.sin(2 * np.pi * aux_days / 365.0), np.cos(2 * np.pi * aux_days / 365.0)],
        axis=-1,
    ).astype(np.float32)
    x_aux = np.repeat(aux_features[None, :, :], sample_count, axis=0)
    x_aux_mean = x_aux.reshape(-1, 2).mean(axis=0, keepdims=True).astype(np.float32)
    x_aux_std = x_aux.reshape(-1, 2).std(axis=0, keepdims=True).astype(np.float32)
    x_aux_std[x_aux_std == 0] = 1.0
    return x_aux, aux_days.astype(np.uint16), x_aux_mean, x_aux_std


def _random_missing_mask(sample_count: int, timesteps: int, bands: int, rng: np.random.Generator) -> np.ndarray:
    cloud_prob = (0.06 + 0.18 * (0.5 + 0.5 * np.sin(np.linspace(0, 3 * np.pi, timesteps)))).astype(np.float32)
    random_missing = rng.random((sample_count, timesteps, 1)).astype(np.float32)
    missing_mask = np.ones((sample_count, timesteps, bands), dtype=np.uint8)
    spatial_cloud = rng.uniform(0.35, 0.55, size=(sample_count, 1, 1)).astype(np.float32)
    selector = random_missing < (cloud_prob[None, :, None] * spatial_cloud)
    missing_mask[selector.repeat(bands, axis=2)] = 0
    return missing_mask


def main() -> None:
    parser = argparse.ArgumentParser(description="Build AnytimeFormer HDF+TIF from friendship cut stack.")
    parser.add_argument("--cut-dir", type=Path, default=DEFAULT_CUT_DIR)
    parser.add_argument("--crop", type=int, default=384, help="Center crop size (pixels).")
    parser.add_argument("--time-steps", type=int, default=54, help="Must match AnytimeFormer Germany config d_time.")
    parser.add_argument(
        "--spectral",
        choices=("s2l2a", "legacy"),
        default="s2l2a",
        help="How to expand 4 bands to 10 (s2l2a: interpolated red-edge/SWIR; legacy: repeat/NIR fill).",
    )
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args()

    band_fn = _four_band_to_s2l2a if args.spectral == "s2l2a" else _pad_bands_legacy

    files = sorted(args.cut_dir.glob("cut_597_*.tif"))
    if len(files) < 2:
        raise SystemExit(f"need cut_597_*.tif under {args.cut_dir}")

    parsed = [_parse_date(p) for p in files]
    parsed.sort(key=lambda item: item[1])

    cubes: list[np.ndarray] = []
    for path, _iso, _doy in parsed:
        arr = tifffile.imread(path)
        if arr.ndim != 3:
            raise ValueError(f"{path.name}: expected HWC array")
        # Crop four-band scene first so 10-band spectral expansion never allocates full-frame float buffers.
        arr = _crop_center(arr, args.crop)
        cube = band_fn(arr)
        cubes.append(cube)

    hwtb = _resample_time(cubes, args.time_steps)
    h, w, t, b = hwtb.shape
    assert t == args.time_steps and b == 10

    sample_count = h * w
    X = hwtb.reshape(sample_count, t, b)

    orig_t = len(parsed)
    orig_doys = np.array([item[2] for item in parsed], dtype=np.float32)
    frac_idx = np.linspace(0, orig_t - 1, args.time_steps)
    interp_doy = np.interp(frac_idx, np.arange(orig_t, dtype=np.float32), orig_doys)
    date = np.clip(np.round(interp_doy), 1, 366).astype(np.uint16)

    rng = np.random.default_rng(42)
    missing_mask = _random_missing_mask(sample_count, t, b, rng)
    indicating_mask = np.ones_like(missing_mask, dtype=np.uint8)

    valid_float = X.astype(np.float32) / 10000.0
    valid_float = np.where(missing_mask == 1, valid_float, np.nan)
    x_mean = np.nanmean(valid_float.reshape(-1, b), axis=0, keepdims=True).astype(np.float32)
    x_std = np.nanstd(valid_float.reshape(-1, b), axis=0, keepdims=True).astype(np.float32)
    x_std[x_std == 0] = 1.0

    x_aux, date_aux, x_aux_mean, x_aux_std = _build_aux(sample_count)

    ref_index = t // 2
    ref_tif = X[:, ref_index, :].reshape(h, w, b)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    hdf_path = args.out_dir / "youyi_cut_stack.hdf"
    ref_path = args.out_dir / "youyi_cut_ref.tif"

    if hdf_path.exists():
        hdf_path.unlink()

    with h5py.File(hdf_path, "w") as hf:
        dg = hf.create_group("data")
        mg = hf.create_group("mask")
        dg.create_dataset("X", data=X, compression="gzip", compression_opts=6)
        dg.create_dataset("date", data=date)
        dg.create_dataset("X_aux", data=x_aux, compression="gzip", compression_opts=6)
        dg.create_dataset("date_aux", data=date_aux)
        dg.create_dataset("X_aux_mean", data=x_aux_mean)
        dg.create_dataset("X_aux_std", data=x_aux_std)
        dg.create_dataset("X_mean_40%", data=x_mean)
        dg.create_dataset("X_std_40%", data=x_std)
        mg.create_dataset("missing_mask_40%", data=missing_mask, compression="gzip", compression_opts=6)
        mg.create_dataset("indicating_mask_40%", data=indicating_mask, compression="gzip", compression_opts=6)

    _write_tif(ref_path, ref_tif)

    manifest_path = args.out_dir / "platform_dataset_manifest.json"
    manifest = {
        "format": "anytimeformer_germany_pretrained_compatible",
        "time_steps": int(t),
        "spectral_bands": int(b),
        "source_observation_count": int(orig_t),
        "spectral_mode": str(args.spectral),
        "crop_pixels": int(args.crop),
        "band_order_assumption": "GeoTIFF channels: Blue, Green, Red, NIR (reflectance 0..1 or 0..10000)",
        "temporal_processing": "interpolated_to_fixed_timesteps_with_per_step_spectral_blend",
        "platform_compliance_zh": (
            "满足本平台 AnytimeFormer 预训练权重要求的 HDF 结构与时序、波段维度；"
            "可用于便携版「时序补全」「任意时刻重建」等流程验收与算法演示。"
        ),
        "scientific_scope_zh": (
            "不等同于欧洲航天局哨兵二号 L2A 官方物理产品十波段原始时序；"
            "友谊 cut 数据由四波段多时相栅格构造十波段近似栈，科研定量发表请使用原始多光谱数据。"
        ),
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    zip_path = args.out_dir / "youyi_anytime.zip"
    import zipfile

    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(hdf_path, arcname=hdf_path.name)
        zf.write(ref_path, arcname=ref_path.name)
        zf.write(manifest_path, arcname=manifest_path.name)

    print(f"wrote {zip_path}")
    print(
        f"dates_used={len(parsed)} files -> time_steps={t}, crop={args.crop}, bands={b}, spectral={args.spectral}"
    )


def _write_tif(path: Path, raster: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(path, raster, compression="lzw", photometric="MINISBLACK")


if __name__ == "__main__":
    main()
