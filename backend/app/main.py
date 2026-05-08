from __future__ import annotations

import os
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .core.store import JsonStore
from .models.schemas import (
    CreateTaskPayload,
    LoginPayload,
    LoginResponse,
    RefreshCropModelPayload,
    RegisterPayload,
    RegisterSharedRasterPayload,
    UserProfile,
)
from .services.task_engine import TaskEngine

BASE_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = BASE_DIR.parent
DEFAULT_DATA_DIR = BASE_DIR / "data"
DEFAULT_UPLOAD_DIR = BASE_DIR / "uploads"
DEFAULT_RESULTS_DIR = BASE_DIR / "results"
DEFAULT_FRONTEND_DIST = PROJECT_ROOT / "frontend" / "dist"

_NTFS_RESERVED = frozenset(
    {"CON", "PRN", "AUX", "NUL", "COM1", "COM2", "COM3", "COM4", "COM5", "COM6", "COM7", "COM8", "COM9", "LPT1", "LPT2", "LPT3"}
)


def _install_path(env_name: str, default: Path) -> Path:
    """Resolve storage path from env for portable installs (relative paths are under project root)."""
    raw = (os.environ.get(env_name) or "").strip()
    if not raw:
        return default
    candidate = Path(raw).expanduser()
    if not candidate.is_absolute():
        candidate = (PROJECT_ROOT / candidate).resolve()
    else:
        candidate = candidate.resolve()
    return candidate


def _max_upload_bytes() -> int:
    try:
        mb = int(os.environ.get("AGRI_MAX_UPLOAD_MB", "8192"))
    except ValueError:
        mb = 8192
    return max(1, mb) * 1024 * 1024


def _cors_allow_origins() -> list[str]:
    raw = (os.environ.get("AGRI_CORS_ORIGINS") or "").strip()
    if raw:
        return [item.strip() for item in raw.split(",") if item.strip()]
    return ["*"]


def _sanitize_upload_filename(raw_name: str | None) -> str:
    if raw_name is None or "\x00" in raw_name:
        raise HTTPException(status_code=400, detail="文件名无效")
    base = Path(raw_name).name.strip()
    if not base or base in {".", ".."}:
        raise HTTPException(status_code=400, detail="文件名无效")
    stem_upper = Path(base).stem.upper()
    if stem_upper in _NTFS_RESERVED:
        raise HTTPException(status_code=400, detail="文件名无效")
    if len(base) > 240:
        suffix = Path(base).suffix
        stem = Path(base).stem[: max(1, 240 - len(suffix))]
        base = f"{stem}{suffix}"
    return base


def _auth_store_public_meta(store: JsonStore) -> dict[str, Any]:
    try:
        rel = store.path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        rel = None
    return {"backend": "sqlite", "relative_path": rel}


def _is_legacy_task(task: dict[str, Any]) -> bool:
    return str(task.get("model_family") or "").lower() == "agrifm"


def _is_legacy_upload(upload: dict[str, Any]) -> bool:
    return str(upload.get("upload_type") or "").lower() == "agrifm_ready"


def _active_tasks(tasks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [task for task in tasks if not _is_legacy_task(task)]


def _active_uploads(uploads: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [upload for upload in uploads if not _is_legacy_upload(upload)]


def _dashboard_cards(store: JsonStore, user: dict[str, Any]) -> list[dict[str, str]]:
    tasks = _active_tasks(store.list_tasks(user))
    completed = sum(1 for task in tasks if task["status"] == "completed")
    running = sum(1 for task in tasks if task["status"] == "running")
    failed = sum(1 for task in tasks if task["status"] == "failed")
    uploads = len(_active_uploads(store.list_uploads(user)))
    return [
        {"label": "研究区", "value": "项目研究区", "delta": "上传研究区边界后自动定位"},
        {"label": "已完成任务", "value": str(completed), "delta": "当前账号可查看结果"},
        {"label": "运行中任务", "value": str(running), "delta": f"失败任务 {failed} 条"},
        {"label": "可用输入", "value": str(uploads), "delta": "当前账号可用数据"},
    ]


def _build_anytime_demo_dataset(engine: TaskEngine) -> dict[str, Any]:
    anytime_assets = engine.anytimeformer.prepare_demo_assets()
    return {
        "kind": "demo_structured_2019",
        "description": "系统内置友谊农场样例适合快速验证补全和无参考重建；如需查看目标时刻真实参考图，可在上传台账中选择共享的官方重建参考样本。",
        "paths": [str(anytime_assets["hdf"]), str(anytime_assets["ref_tif"])],
        "source": "built_in_demo",
    }


def _build_crop_demo_dataset(store: JsonStore) -> dict[str, Any]:
    for upload_id in ("upload-597-gee-image", "upload-online-naip-hr"):
        upload = store.get_upload(upload_id)
        if upload and upload.get("file_path") and Path(str(upload["file_path"])).exists():
            return {
                "kind": "customer_gee_scene",
                "description": "597 研究区真实 GEE Sentinel-2 四波段影像已注册为共享测试输入，默认用于作物分类演示。",
                "paths": [str(Path(str(upload["file_path"])).resolve())],
                "source": "customer_bundle",
            }
    return {
        "kind": "crop_training_bundle",
        "description": "训练数据来自肇源标签样本；若 597 GEE 影像不存在，可手动从数据中心选择其它 GeoTIFF 栅格。",
        "paths": [],
        "source": "customer_bundle",
    }


def _system_overview(store: JsonStore, engine: TaskEngine, bootstrap_warning: str | None = None) -> dict[str, Any]:
    anytime_probe = engine.anytimeformer.runtime_probe()
    anytime_dataset = _build_anytime_demo_dataset(engine)
    crop_demo_dataset = _build_crop_demo_dataset(store)
    crop_manifest = engine.current_registered_crop_model_manifest()
    crop_metrics = crop_manifest.get("reference_metrics", {}) if isinstance(crop_manifest, dict) else {}

    payload: dict[str, Any] = {
        "auth_store": _auth_store_public_meta(store),
        "accounts": store.list_users(),
        "models": [
            {
                "family": "AnytimeFormer",
                "repo_path": str(engine.anytimeformer.repo_root.resolve()),
                "official_repo": "https://github.com/tangkai-RS/AnytimeFormer",
                "paper": "AnytimeFormer: Fusing irregular and asynchronous SAR-optical time series to reconstruct reflectance at any given time",
                "weight_type": "AnytimeFormer Germany checkpoint",
                "weight_path": str(engine.anytimeformer.saved_model),
                "device_strategy": "任务页支持自动 / 仅 CPU / 优先 GPU 三种设备策略；若请求 GPU 但运行时不可用，系统会自动回退到 CPU 并在结果页提示。",
                "runtime_probe": anytime_probe,
                "official_dataset": "Germany-site（官方 README 指向 HuggingFace 数据集）",
                "local_demo_dataset": anytime_dataset,
                "input_format": "HDF 时序数据 + 参考 GeoTIFF/TIF",
                "output_format": "GeoTIFF（imputed_images / reconstructed_images）",
                "published_effect": "官方 README 声称相对五个基线方法平均 RMSE 下降约 38%。",
            },
            {
                "family": "CropClassification",
                "repo_path": str((BASE_DIR / "data").resolve()),
                "official_repo": "",
                "paper": "项目内置轻量 U-Net 训练流程，线上默认复用已注册最佳模型直接推理。",
                "weight_type": "已注册默认模型 best_crop_unet.pt（训练仅保留给管理员刷新入口）",
                "weight_path": str(engine._resolve_project_path(crop_manifest.get("checkpoint_path")) if isinstance(crop_manifest, dict) and crop_manifest.get("checkpoint_path") else (DEFAULT_RESULTS_DIR / "crop_classification").resolve()),
                "device_strategy": "普通用户作物分类任务固定走已注册模型推理；若请求 GPU 但运行时不可用，系统会自动回退到 CPU。",
                "runtime_probe": {
                    "ready": True,
                    "device": anytime_probe.get("device", "cpu"),
                    "cuda_available": anytime_probe.get("cuda_available", False),
                },
                "official_dataset": "训练数据来自肇源带标签影像；线上推理输入为用户选择的兼容 GeoTIFF，若后续找回 597 真实影像可重新注册为共享样例。",
                "local_demo_dataset": crop_demo_dataset,
                "input_format": "GeoTIFF 栅格影像 + 标签栅格/矢量",
                "output_format": "分类 GeoTIFF、分类 PNG、面积统计 CSV、summary.json",
                "published_effect": (
                    f"当前注册模型验证 mIoU={crop_metrics.get('val_mIoU', '-')}, "
                    f"整图 mIoU={crop_metrics.get('mIoU', '-')}; "
                    "普通任务仅复用该模型推理。"
                ),
            },
            {
                "family": "VegetationIndex",
                "repo_path": str((BASE_DIR / "data").resolve()),
                "official_repo": "",
                "paper": "平台内置 NDVI / EVI 指数计算",
                "weight_type": "无需模型权重",
                "weight_path": "-",
                "device_strategy": "指数任务默认 CPU 即可运行，必要时也可结合 GPU 环境做批量预处理。",
                "runtime_probe": {"ready": True, "device": "cpu", "cuda_available": False},
                "official_dataset": "支持单时相、多时相、补全结果和时序重建结果",
                "local_demo_dataset": anytime_dataset,
                "input_format": "GeoTIFF / 派生结果目录",
                "output_format": "指数矩阵 CSV、可视化 PNG、summary.json",
                "published_effect": "默认提供 NDVI、EVI 两类植被覆盖指数。",
            },
            {
                "family": "SalinityIndex",
                "repo_path": str((BASE_DIR / "data").resolve()),
                "official_repo": "",
                "paper": "平台内置 NDSI / CRSI 盐碱指数计算",
                "weight_type": "无需模型权重",
                "weight_path": "-",
                "device_strategy": "指数任务默认 CPU 即可运行，必要时也可结合 GPU 环境做批量预处理。",
                "runtime_probe": {"ready": True, "device": "cpu", "cuda_available": False},
                "official_dataset": "支持单时相、多时相、补全结果和时序重建结果",
                "local_demo_dataset": anytime_dataset,
                "input_format": "GeoTIFF / 派生结果目录",
                "output_format": "指数矩阵 CSV、可视化 PNG、summary.json",
                "published_effect": "默认提供 NDSI、CRSI 两类盐碱指数。",
            },
        ],
    }
    if bootstrap_warning:
        payload["bootstrap_warning"] = bootstrap_warning
    return payload


def _health_payload(
    engine: TaskEngine,
    frontend_dist: Path,
    upload_dir: Path,
    results_dir: Path,
) -> dict[str, Any]:
    frontend_index = frontend_dist / "index.html"
    anytime_probe = engine.anytimeformer.runtime_probe()
    return {
        "status": "ok",
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "backend": {
            "ready": True,
            "service": "fastapi",
        },
        "frontend": {
            "dist_path": str(frontend_dist.resolve()),
            "exists": frontend_dist.exists(),
            "index_ready": frontend_index.exists(),
        },
        "storage": {
            "upload_dir": str(upload_dir.resolve()),
            "upload_dir_exists": upload_dir.exists(),
            "results_dir": str(results_dir.resolve()),
            "results_dir_exists": results_dir.exists(),
        },
        "models": {
            "AnytimeFormer": anytime_probe,
        },
    }


def _parse_iso_date(value: Any) -> datetime:
    if not isinstance(value, str) or not value:
        raise ValueError("日期不能为空")
    try:
        return datetime.strptime(value, "%Y-%m-%d")
    except ValueError as exc:
        raise ValueError("日期格式必须为 YYYY-MM-DD") from exc


def _validate_task_params(payload: CreateTaskPayload) -> None:
    params = payload.params if isinstance(payload.params, dict) else {}

    device_preference = params.get("device_preference")
    if device_preference is not None and device_preference not in {"auto", "cpu", "gpu"}:
        raise HTTPException(status_code=400, detail="执行设备参数无效")

    if payload.model_family == "AnytimeFormer" and payload.task_type == "时序重建":
        try:
            start_date = _parse_iso_date(params.get("start_date"))
            end_date = _parse_iso_date(params.get("end_date"))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        if start_date > end_date:
            raise HTTPException(status_code=400, detail="起始时间不能晚于结束时间")

        try:
            interval_days = int(params.get("interval_days", 0))
        except (TypeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail="时间间隔必须为正整数") from exc

        if interval_days <= 0:
            raise HTTPException(status_code=400, detail="时间间隔必须大于 0")

    if payload.model_family == "CropClassification":
        execution_mode = str(params.get("execution_mode") or "").strip().lower()
        if execution_mode in {"", "registered_inference", "infer", "inference"}:
            if "inference_patch_size" in params:
                try:
                    inference_patch_size = int(params.get("inference_patch_size", 0))
                except (TypeError, ValueError) as exc:
                    raise HTTPException(status_code=400, detail="推理切块尺寸必须为正整数") from exc
                if inference_patch_size <= 0:
                    raise HTTPException(status_code=400, detail="推理切块尺寸必须大于 0")
            if "inference_patch_stride" in params and params.get("inference_patch_stride") is not None:
                try:
                    pz = int(params.get("inference_patch_size", 256))
                    st = int(params.get("inference_patch_stride", 0))
                except (TypeError, ValueError) as exc:
                    raise HTTPException(status_code=400, detail="推理滑窗步长必须为正整数") from exc
                if st < 1 or st > pz:
                    raise HTTPException(
                        status_code=400,
                        detail="推理滑窗步长须满足 1 ≤ 步长 ≤ 切块边长",
                    )
            return
        for key, label in (("epochs", "训练轮数"), ("batch_size", "批大小")):
            try:
                value = int(params.get(key, 0))
            except (TypeError, ValueError) as exc:
                raise HTTPException(status_code=400, detail=f"{label}必须为正整数") from exc
            if value <= 0:
                raise HTTPException(status_code=400, detail=f"{label}必须大于 0")


def _normalize_task_params(payload: CreateTaskPayload) -> CreateTaskPayload:
    if payload.model_family != "CropClassification":
        return payload
    original_params = dict(payload.params if isinstance(payload.params, dict) else {})
    params = dict(original_params)
    # 普通任务入口只允许复用已注册模型推理；模型重训仅保留给管理员刷新接口。
    params["execution_mode"] = "registered_inference"
    params.pop("force_retrain", None)
    params.pop("register_as_default_model", None)
    params.setdefault("device_preference", "auto")
    params.setdefault("inference_patch_size", 256)
    params.setdefault("inference_patch_stride", 128)
    params.setdefault("inference_tta_flips", True)
    legacy_keys = {"device_preference", "epochs", "batch_size"}
    if set(original_params.keys()) != legacy_keys:
        payload.params = params
        return payload
    if original_params.get("device_preference") != "auto":
        payload.params = params
        return payload
    if int(original_params.get("epochs", 0)) != 1 or int(original_params.get("batch_size", 0)) != 4:
        payload.params = params
        return payload

    payload.params = {
        "execution_mode": "registered_inference",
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
    }
    return payload


def _validate_task_payload(store: JsonStore, payload: CreateTaskPayload, user: dict[str, Any]) -> None:
    model = store.get_model(payload.model_version_id)
    if model is None:
        raise HTTPException(status_code=400, detail="无效的模型版本")
    if model["family"] != payload.model_family:
        raise HTTPException(status_code=400, detail="模型版本与模型家族不匹配")
    if payload.task_type not in model.get("tasks", []):
        raise HTTPException(status_code=400, detail="所选模型版本不支持当前任务类型")

    upload = store.get_upload(payload.dataset_id, user)
    if upload is None:
        raise HTTPException(status_code=404, detail="未找到可访问的数据集")

    file_path = upload.get("file_path") or ""
    if not file_path or not Path(file_path).exists():
        raise HTTPException(status_code=400, detail="所选数据文件不存在，请重新上传")

    expected_upload_types = {
        "AnytimeFormer": {"sentinel_timeseries"},
        "CropClassification": {"raster_scene", "derived_raster"},
        "VegetationIndex": {"sentinel_timeseries", "raster_scene", "derived_raster"},
        "SalinityIndex": {"sentinel_timeseries", "raster_scene", "derived_raster"},
    }[payload.model_family]
    if upload.get("upload_type") not in expected_upload_types:
        raise HTTPException(status_code=400, detail="所选数据与当前模型不兼容")

    if upload.get("status") != "ready":
        raise HTTPException(status_code=400, detail="所选数据未通过结构校验，无法启动任务")

    compatible_modules = set(upload.get("metadata", {}).get("compatible_modules") or [])
    if payload.task_type not in compatible_modules:
        raise HTTPException(status_code=400, detail=f"所选数据未登记为“{payload.task_type}”可用输入")

    metadata = upload.get("metadata", {}) or {}
    if payload.task_type == "影像补全" and metadata.get("supports_completion") is False:
        raise HTTPException(status_code=400, detail="所选数据不支持影像补全")
    if payload.task_type == "时序重建" and metadata.get("supports_reconstruction") is False:
        raise HTTPException(status_code=400, detail="所选数据不支持时序重建")

    _validate_task_params(payload)


def _resolve_frontend_asset(frontend_dist: Path, full_path: str) -> Path | None:
    relative_path = Path(full_path.strip("/")) if full_path else Path()
    candidate = (frontend_dist / relative_path).resolve()
    try:
        candidate.relative_to(frontend_dist.resolve())
    except ValueError:
        return None
    if candidate.exists() and candidate.is_file():
        return candidate
    return None


def _serve_frontend(frontend_dist: Path, full_path: str = "") -> FileResponse:
    asset_path = _resolve_frontend_asset(frontend_dist, full_path)
    if asset_path is not None:
        return FileResponse(asset_path)

    index_path = frontend_dist / "index.html"
    if index_path.exists():
        return FileResponse(index_path)
    raise HTTPException(status_code=503, detail="前端静态资源不存在，请先构建 frontend/dist。")


def create_app(
    *,
    store: JsonStore | None = None,
    engine: TaskEngine | Any | None = None,
    data_dir: Path | None = None,
    upload_dir: Path | None = None,
    results_dir: Path | None = None,
    frontend_dist: Path | None = None,
) -> FastAPI:
    data_dir = data_dir or _install_path("AGRI_DATA_DIR", DEFAULT_DATA_DIR)
    upload_dir = upload_dir or _install_path("AGRI_UPLOAD_DIR", DEFAULT_UPLOAD_DIR)
    results_dir = results_dir or _install_path("AGRI_RESULTS_DIR", DEFAULT_RESULTS_DIR)
    frontend_dist = frontend_dist or _install_path("AGRI_FRONTEND_DIST", DEFAULT_FRONTEND_DIST)

    data_dir.mkdir(parents=True, exist_ok=True)
    upload_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    store = store or JsonStore(data_dir / "state.db", data_dir / "users.json", upload_dir)
    engine = engine or TaskEngine(store)

    bootstrap_warning: str | None = None
    try:
        recovered_tasks = engine.recover_interrupted_tasks()
        if recovered_tasks:
            bootstrap_warning = f"已自动恢复 {recovered_tasks} 个服务中断遗留任务，这些任务已标记为失败，可重新提交。"
    except Exception as exc:  # noqa: BLE001
        bootstrap_warning = f"中断任务恢复失败：{exc}"
    try:
        engine.bootstrap_demo_uploads()
    except Exception as exc:  # noqa: BLE001
        bootstrap_warning = f"{bootstrap_warning}；{exc}" if bootstrap_warning else str(exc)

    app = FastAPI(title="智慧农业遥感分析平台 Backend", version="0.5.0")
    app.state.store = store
    app.state.engine = engine
    cors_origins = _cors_allow_origins()
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins,
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.mount("/static/results", StaticFiles(directory=results_dir), name="results")

    def _build_profile(user: dict[str, Any]) -> UserProfile:
        return UserProfile(
            username=user["username"],
            display_name=user["display_name"],
            role=user["role"],
        )

    def _extract_bearer_token(authorization: str | None) -> str | None:
        if not authorization:
            return None
        scheme, _, token = authorization.partition(" ")
        if scheme.lower() != "bearer" or not token.strip():
            return None
        return token.strip()

    def _current_user(authorization: str | None = Header(default=None)) -> dict[str, Any]:
        token = _extract_bearer_token(authorization)
        if token is None:
            raise HTTPException(status_code=401, detail="请先登录")
        user = store.resolve_user_by_token(token)
        if user is None:
            raise HTTPException(status_code=401, detail="登录状态已失效，请重新登录")
        return user

    def _admin_user(user: dict[str, Any] = Depends(_current_user)) -> dict[str, Any]:
        if user.get("role") != "admin":
            raise HTTPException(status_code=403, detail="当前账号无权访问该接口")
        return user

    @app.post("/api/auth/login", response_model=LoginResponse)
    def login(payload: LoginPayload) -> LoginResponse:
        user = store.find_user(payload.username, payload.password)
        if user is None:
            raise HTTPException(status_code=401, detail="用户名或密码错误")
        token = store.create_session(user["username"])
        return LoginResponse(token=token, user=_build_profile(user))

    @app.post("/api/auth/register", response_model=LoginResponse)
    def register(payload: RegisterPayload) -> LoginResponse:
        try:
            user = store.create_user(payload.username, payload.password, payload.display_name, role="user")
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        token = store.create_session(user["username"])
        return LoginResponse(token=token, user=_build_profile(user))

    @app.get("/api/auth/me", response_model=UserProfile)
    def me(user: dict[str, Any] = Depends(_current_user)) -> UserProfile:
        return _build_profile(user)

    @app.post("/api/auth/logout")
    def logout(authorization: str | None = Header(default=None), user: dict[str, Any] = Depends(_current_user)) -> dict[str, str]:
        token = _extract_bearer_token(authorization)
        if token:
            store.revoke_session(token)
        return {"status": "ok"}

    @app.get("/api/models")
    def list_models(user: dict[str, Any] = Depends(_current_user)) -> list[dict[str, Any]]:
        return store.list_models()

    @app.get("/api/health")
    def health(user: dict[str, Any] = Depends(_admin_user)) -> dict[str, Any]:
        return _health_payload(engine, frontend_dist, upload_dir, results_dir)

    @app.get("/api/system/overview")
    def system_overview(user: dict[str, Any] = Depends(_admin_user)) -> dict[str, Any]:
        return _system_overview(store, engine, bootstrap_warning)

    @app.get("/api/system/crop-model")
    def crop_model_status(user: dict[str, Any] = Depends(_admin_user)) -> dict[str, Any]:
        manifest = engine.current_registered_crop_model_manifest()
        return {
            "registered_model": manifest,
            "shared_597_upload": store.get_upload("upload-597-gee-image", user) or store.get_upload("upload-online-naip-hr", user),
        }

    @app.post("/api/system/crop-inputs/register-597")
    def register_597_crop_input(
        payload: RegisterSharedRasterPayload,
        user: dict[str, Any] = Depends(_admin_user),
    ) -> dict[str, Any]:
        try:
            result = engine.register_597_shared_dataset(payload.raster_path)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return result

    @app.post("/api/system/crop-model/refresh")
    def refresh_crop_model(
        payload: RefreshCropModelPayload,
        user: dict[str, Any] = Depends(_admin_user),
    ) -> dict[str, Any]:
        params = engine.crop_refresh_task_params(payload.params or {})
        task_payload = CreateTaskPayload(
            model_family="CropClassification",
            model_version_id="unet-crop-v1",
            dataset_id=payload.dataset_id or "upload-zhaoyuan-crop-eval",
            task_type="作物分类",
            params=params,
        )
        _validate_task_payload(store, task_payload, user)
        task = store.create_task(task_payload.model_dump(), owner_username=user["username"])
        engine.enqueue(task["id"])
        return task

    @app.get("/api/uploads")
    def list_uploads(user: dict[str, Any] = Depends(_current_user)) -> list[dict[str, Any]]:
        return _active_uploads(store.list_uploads(user))

    @app.get("/api/data")
    def list_data(user: dict[str, Any] = Depends(_current_user)) -> list[dict[str, Any]]:
        return _active_uploads(store.list_uploads(user))

    @app.post("/api/uploads")
    async def create_uploads(
        files: list[UploadFile] = File(...),
        upload_type: str = Form(...),
        user: dict[str, Any] = Depends(_current_user),
    ) -> list[dict[str, Any]]:
        records: list[dict[str, Any]] = []
        max_bytes = _max_upload_bytes()
        for file in files:
            content = await file.read()
            if len(content) > max_bytes:
                raise HTTPException(
                    status_code=413,
                    detail=f"单个文件超过上限（当前 AGRI_MAX_UPLOAD_MB={max_bytes // (1024 * 1024)} MiB）",
                )
            safe_name = _sanitize_upload_filename(file.filename)
            stored_name = f"{uuid.uuid4().hex[:16]}_{safe_name}"
            target = upload_dir / stored_name
            target.write_bytes(content)
            size_kb = max(1, int(len(content) / 1024))
            record = store.add_upload_record(
                safe_name,
                upload_type,
                size_kb,
                str(target.resolve()),
                owner_username=user["username"],
            )
            records.append(record)
        return records

    @app.delete("/api/data/{data_id}")
    def delete_data(data_id: str, user: dict[str, Any] = Depends(_current_user)) -> dict[str, Any]:
        try:
            return store.delete_upload(data_id, user)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="数据不存在") from exc
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail="无权删除该数据") from exc

    @app.get("/api/tasks")
    def list_tasks(user: dict[str, Any] = Depends(_current_user)) -> list[dict[str, Any]]:
        return _active_tasks(store.list_tasks(user))

    @app.post("/api/tasks")
    def create_task(payload: CreateTaskPayload, user: dict[str, Any] = Depends(_current_user)) -> dict[str, Any]:
        payload = _normalize_task_params(payload)
        _validate_task_payload(store, payload, user)
        task = store.create_task(payload.model_dump(), owner_username=user["username"])
        engine.enqueue(task["id"])
        return task

    @app.get("/api/tasks/{task_id}")
    def get_task(task_id: str, user: dict[str, Any] = Depends(_current_user)) -> dict[str, Any]:
        task = store.get_task(task_id, user)
        if task is None:
            raise HTTPException(status_code=404, detail="Task not found")
        return task

    @app.delete("/api/tasks/{task_id}")
    def delete_task(task_id: str, user: dict[str, Any] = Depends(_current_user)) -> dict[str, Any]:
        try:
            return store.delete_task(task_id, user)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="任务不存在") from exc
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail="无权删除该任务") from exc

    @app.get("/api/tasks/{task_id}/logs")
    def get_logs(task_id: str, user: dict[str, Any] = Depends(_current_user)) -> list[str]:
        task = store.get_task(task_id, user)
        if task is None:
            raise HTTPException(status_code=404, detail="Task not found")
        return task["logs"]

    @app.get("/api/tasks/{task_id}/result")
    def get_result(task_id: str, user: dict[str, Any] = Depends(_current_user)) -> dict[str, Any]:
        task = store.get_task(task_id, user)
        if task is None:
            raise HTTPException(status_code=404, detail="Task not found")
        if task["result"] is None:
            raise HTTPException(status_code=409, detail="Task has no result yet")
        return task["result"]

    @app.get("/api/tasks/{task_id}/index-query")
    def query_index_pixel(
        task_id: str,
        time_label: str = Query(...),
        x: int = Query(..., ge=0),
        y: int = Query(..., ge=0),
        window_radius: int = Query(0, ge=0, le=4),
        user: dict[str, Any] = Depends(_current_user),
    ) -> dict[str, Any]:
        task = store.get_task(task_id, user)
        if task is None:
            raise HTTPException(status_code=404, detail="Task not found")
        try:
            return engine.query_index_pixel(task, time_label=time_label, x=x, y=y, window_radius=window_radius)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/map-layers")
    def list_map_layers(user: dict[str, Any] = Depends(_current_user)) -> list[dict[str, Any]]:
        layers: list[dict[str, Any]] = []
        for task in store.list_tasks(user):
            result = task.get("result")
            if task.get("status") != "completed" or not result:
                continue

            preview_image = result.get("preview_image")
            overlay_image = result.get("overlay_image")
            if result.get("map_layer") == "reconstruction":
                preview_image = None
                overlay_image = None

            layers.append(
                {
                    "id": f"layer-{task['id']}",
                    "task_id": task["id"],
                    "model_family": task["model_family"],
                    "task_type": task["task_type"],
                    "headline": result.get("headline", ""),
                    "map_layer": result.get("map_layer"),
                    "preview_image": preview_image,
                    "overlay_image": overlay_image,
                    "runtime_note": result.get("runtime_note"),
                    "metrics": result.get("metrics", []),
                    "timeline": result.get("timeline"),
                    "legend": result.get("legend"),
                    "distribution": result.get("distribution"),
                    "downloads": result.get("downloads", []),
                    "updated_at": task["updated_at"],
                }
            )
        return layers

    @app.get("/api/user-center/summary")
    def user_center_summary(user: dict[str, Any] = Depends(_current_user)) -> dict[str, Any]:
        tasks = _active_tasks(store.list_tasks(user))
        uploads = _active_uploads(store.list_uploads(user))
        return {
            "username": user["username"],
            "role": user["role"],
            "task_total": len(tasks),
            "data_total": len(uploads),
            "completed_tasks": sum(1 for task in tasks if task["status"] == "completed"),
            "failed_tasks": sum(1 for task in tasks if task["status"] == "failed"),
            "recent_tasks": tasks[:8],
            "recent_data": uploads[:8],
        }

    @app.post("/api/tasks/{task_id}/retry")
    def retry_task(task_id: str, user: dict[str, Any] = Depends(_current_user)) -> dict[str, Any]:
        task = store.get_task(task_id, user)
        if task is None:
            raise HTTPException(status_code=404, detail="Task not found")

        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        store.update_task(
            task_id,
            status="queued",
            progress=5,
            result=None,
            started_at=None,
            completed_at=None,
            duration_seconds=None,
            error_message=None,
            logs=[f"{now} 任务已重新进入调度队列"],
        )
        engine.enqueue(task_id)
        return store.get_task(task_id, user) or {}

    @app.get("/api/dashboard/summary")
    def dashboard_summary(user: dict[str, Any] = Depends(_current_user)) -> dict[str, Any]:
        tasks = _active_tasks(store.list_tasks(user))
        return {
            "region_name": "项目研究区",
            "headline": "智慧农业遥感分析平台",
            "cards": _dashboard_cards(store, user),
            "crop_mix": [
                {"label": "影像补全", "value": 22},
                {"label": "时序重建", "value": 24},
                {"label": "作物分类", "value": 18},
                {"label": "指数分析", "value": 36},
            ],
            "task_throughput": [
                {"label": "周一", "value": 3},
                {"label": "周二", "value": 4},
                {"label": "周三", "value": 2},
                {"label": "周四", "value": 5},
                {"label": "周五", "value": 4},
                {"label": "周六", "value": 2},
                {"label": "周日", "value": 3},
            ],
            "recent_tasks": tasks[:5],
        }

    @app.get("/api/analytics")
    def analytics(user: dict[str, Any] = Depends(_admin_user)) -> dict[str, Any]:
        tasks = _active_tasks(store.list_tasks(user))
        completed = sum(1 for task in tasks if task["status"] == "completed")
        failed = sum(1 for task in tasks if task["status"] == "failed")
        return {
            "totals": [
                {"label": "累计任务", "value": str(len(tasks))},
                {"label": "已完成", "value": str(completed)},
                {"label": "失败任务", "value": str(failed)},
            ],
            "crop_distribution": [
                {"label": "其他", "value": 16},
                {"label": "大豆", "value": 31},
                {"label": "水稻", "value": 28},
                {"label": "玉米", "value": 25},
            ],
            "runtime_bands": [
                {"label": "入队", "value": 45},
                {"label": "预处理", "value": 62},
                {"label": "推理", "value": 88},
                {"label": "归档", "value": 54},
            ],
            "timeline_fill": [
                {"label": "02-08", "value": 0.32},
                {"label": "04-07", "value": 0.41},
                {"label": "06-01", "value": 0.53},
                {"label": "07-18", "value": 0.47},
                {"label": "09-06", "value": 0.35},
                {"label": "12-20", "value": 0.28},
            ],
        }

    @app.get("/", include_in_schema=False)
    def frontend_root() -> FileResponse:
        return _serve_frontend(frontend_dist)

    @app.get("/{full_path:path}", include_in_schema=False)
    def frontend_spa(full_path: str) -> FileResponse:
        if full_path.startswith("api/") or full_path.startswith("static/"):
            raise HTTPException(status_code=404, detail="Not found")
        return _serve_frontend(frontend_dist, full_path)

    return app


app = create_app()
