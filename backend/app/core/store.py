from __future__ import annotations

from contextlib import closing
import hashlib
import json
import secrets
import sqlite3
import threading
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any
import zipfile

import h5py
import tifffile

MAX_TASK_LOGS = 120
PASSWORD_ITERATIONS = 120_000
BACKEND_ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = BACKEND_ROOT.parent


DEFAULT_USERS = [
    {
        "username": "admin",
        "password": "demo123",
        "display_name": "系统管理员",
        "role": "admin",
    },
    {
        "username": "analyst",
        "password": "demo123",
        "display_name": "业务分析员",
        "role": "user",
    },
]

DEFAULT_MODELS = [
    {
        "id": "anytimeformer-v1-stable",
        "family": "AnytimeFormer",
        "version": "影像补全与时序重建标准版",
        "summary": "面向影像补全和按时间区间批量重建的业务推理版本。",
        "default": True,
        "tasks": ["影像补全", "时序重建"],
        "input_hint": "上传 AnytimeFormer 预处理包（zip 内含 HDF/H5 与参考 TIF）或成对的 HDF/H5 + TIF。",
        "environment": "Python 3.8 / Torch 1.12+",
    },
    {
        "id": "unet-crop-v1",
        "family": "CropClassification",
        "version": "U-Net 作物分类版",
        "summary": "面向大豆、水稻、玉米像素级分类的轻量 U-Net 版本。",
        "default": True,
        "tasks": ["作物分类"],
        "input_hint": "选择研究区栅格影像作为推理输入，训练标签来自肇源样本栅格/矢量。",
        "environment": "Python 3.10 / Torch",
    },
    {
        "id": "vegetation-index-v1",
        "family": "VegetationIndex",
        "version": "NDVI / EVI 指数分析",
        "summary": "用于计算单时相或多时相影像的 NDVI / EVI 结果、统计和曲线。",
        "default": True,
        "tasks": ["植被覆盖指数"],
        "input_hint": "支持单个栅格、多时相影像、影像补全输出和时序重建输出。",
        "environment": "Python 3.10 / NumPy",
    },
    {
        "id": "salinity-index-v1",
        "family": "SalinityIndex",
        "version": "NDSI / CRSI 盐碱指数分析",
        "summary": "用于计算单时相或多时相影像的 NDSI / CRSI 结果、统计和曲线。",
        "default": True,
        "tasks": ["盐碱地指数"],
        "input_hint": "支持单个栅格、多时相影像、影像补全输出和时序重建输出。",
        "environment": "Python 3.10 / NumPy",
    },
]


class JsonStore:
    def __init__(self, path: Path, users_path: Path, upload_dir: Path) -> None:
        self.legacy_state_path = path if path.suffix.lower() == ".json" else path.with_suffix(".json")
        self.legacy_users_path = users_path if users_path.suffix.lower() == ".json" else users_path.with_suffix(".json")
        self.db_path = path if path.suffix.lower() in {".db", ".sqlite", ".sqlite3"} else path.with_suffix(".db")
        self.path = self.db_path
        self.users_path = self.db_path
        self.upload_dir = upload_dir
        self.lock = threading.RLock()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.upload_dir.mkdir(parents=True, exist_ok=True)
        self.legacy_users_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialise_database()
        self.state = self._load()
        self._ensure_users_file()

    def _seed(self) -> dict[str, Any]:
        return {
            "uploads": [],
            "tasks": [],
            "sessions": [],
        }

    def _timestamp(self) -> str:
        return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    def _parse_timestamp(self, value: Any) -> datetime | None:
        if not value or not isinstance(value, str):
            return None
        try:
            return datetime.strptime(value, "%Y-%m-%d %H:%M:%S")
        except ValueError:
            return None

    def _compute_duration_seconds(self, task: dict[str, Any]) -> int | None:
        start = self._parse_timestamp(task.get("started_at")) or self._parse_timestamp(task.get("created_at"))
        end = self._parse_timestamp(task.get("completed_at"))
        if start is None or end is None:
            return None
        return max(0, int((end - start).total_seconds()))

    def _file_signature(self, file_path: Path) -> str | None:
        if not file_path.exists():
            return None
        stat = file_path.stat()
        return f"{stat.st_size}:{stat.st_mtime_ns}"

    def _relocate_project_path(self, path: Path) -> Path | None:
        anchors = {"backend", "frontend", "model_repos", ".venv", "scripts", "docs", "output"}
        parts = list(path.parts)
        for index, part in enumerate(parts):
            if str(part).lower() in anchors:
                return PROJECT_ROOT.joinpath(*parts[index:])
        return None

    def _resolve_stored_path(self, raw_path: str | Path | None) -> Path:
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

    def _store_path_string(self, raw_path: str | Path | None) -> str:
        resolved = self._resolve_stored_path(raw_path)
        if not resolved or str(resolved) == ".":
            return ""
        try:
            return resolved.relative_to(PROJECT_ROOT).as_posix()
        except ValueError:
            return str(resolved)

    def _initialise_database(self) -> None:
        with closing(self._connect()) as connection:
            connection.execute("PRAGMA journal_mode = WAL")
            connection.execute("PRAGMA synchronous = NORMAL")
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS app_store (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            connection.commit()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.db_path, check_same_thread=False)
        connection.row_factory = sqlite3.Row
        return connection

    def _read_document(self, key: str) -> Any | None:
        with closing(self._connect()) as connection:
            row = connection.execute("SELECT value FROM app_store WHERE key = ?", (key,)).fetchone()
        if row is None:
            return None
        return json.loads(str(row["value"]))

    def _write_document(self, key: str, payload: Any) -> None:
        serialized = json.dumps(payload, ensure_ascii=False)
        with closing(self._connect()) as connection:
            connection.execute(
                """
                INSERT INTO app_store (key, value, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET
                    value = excluded.value,
                    updated_at = excluded.updated_at
                """,
                (key, serialized, self._timestamp()),
            )
            connection.commit()

    def _load_legacy_state(self) -> dict[str, Any] | None:
        if not self.legacy_state_path.exists():
            return None
        return json.loads(self.legacy_state_path.read_text(encoding="utf-8"))

    def _load_legacy_users(self) -> list[dict[str, Any]] | None:
        if not self.legacy_users_path.exists():
            return None
        return json.loads(self.legacy_users_path.read_text(encoding="utf-8"))

    def _load(self) -> dict[str, Any]:
        state = self._read_document("state")
        if state is None:
            state = self._load_legacy_state() or self._seed()
            self._write_document("state", state)
        if self._migrate_state(state):
            self._write_document("state", state)
        return state

    def _migrate_state(self, state: dict[str, Any]) -> bool:
        changed = False
        state.setdefault("uploads", [])
        state.setdefault("tasks", [])
        state.setdefault("sessions", [])

        for upload in state.get("uploads", []):
            if self._normalize_upload_record(upload):
                changed = True

        for task in state.get("tasks", []):
            if self._normalize_task_payload(task):
                changed = True

        for session in state.get("sessions", []):
            if self._normalize_session_payload(session):
                changed = True

        return changed

    def _normalize_upload_record(self, upload: dict[str, Any]) -> bool:
        changed = False
        upload.setdefault("status", "warning")
        upload.setdefault("validation", {})
        upload.setdefault("file_path", "")
        upload.setdefault("metadata", {})
        if "owner_username" not in upload:
            upload["owner_username"] = (
                "system"
                if upload.get("id")
                in {
                    "upload-s2-demo",
                    "upload-s2-reference-demo",
                    "upload-s2-completion-demo",
                    "upload-zhaoyuan-image",
                    "upload-zhaoyuan-crop-eval",
                    "upload-zhaoyuan-label",
                    "upload-597-boundary",
                    "upload-online-naip-hr",
                    "upload-597-gee-image",
                }
                else None
            )
            changed = True
        if "visibility" not in upload:
            upload["visibility"] = "shared" if upload.get("owner_username") == "system" else "private"
            changed = True

        if upload.get("id") == "upload-s2-demo" and not upload.get("file_path"):
            preferred_demo = self.upload_dir / "anytimeformer_official_reconstruction.zip"
            fallback_demo = self.upload_dir / "friendship_farm_s1s2_timeseries.zip"
            upload["file_path"] = self._store_path_string(preferred_demo if preferred_demo.exists() else fallback_demo)
            changed = True

        raw_file_path = upload.get("file_path") or ""
        if raw_file_path:
            normalized_file_path = self._store_path_string(raw_file_path)
            if normalized_file_path != raw_file_path:
                upload["file_path"] = normalized_file_path
                changed = True

        file_path = self._resolve_stored_path(upload.get("file_path") or "")
        if file_path.exists():
            existing_metadata = dict(upload.get("metadata") or {})
            actual_size_kb = max(1, int(file_path.stat().st_size / 1024))
            current_signature = self._file_signature(file_path)
            cached_signature = existing_metadata.get("_file_signature")
            needs_validation = (
                cached_signature != current_signature
                or not upload.get("validation")
                or upload.get("status") not in {"ready", "warning"}
            )

            if needs_validation:
                status, validation = self._build_upload_validation(
                    upload.get("filename", file_path.name),
                    upload.get("upload_type", ""),
                    str(file_path),
                )
                metadata = self._build_upload_metadata(
                    upload.get("id", ""),
                    upload.get("filename", file_path.name),
                    upload.get("upload_type", ""),
                    str(file_path),
                    validation,
                )
                metadata.update({k: v for k, v in existing_metadata.items() if k not in metadata and not str(k).startswith("_")})
                metadata["_file_signature"] = current_signature

                if upload.get("status") != status:
                    upload["status"] = status
                    changed = True
                if upload.get("validation") != validation:
                    upload["validation"] = validation
                    changed = True
                if upload.get("metadata") != metadata:
                    upload["metadata"] = metadata
                    changed = True
            elif cached_signature and existing_metadata.get("_file_signature") != cached_signature:
                existing_metadata["_file_signature"] = cached_signature

            if upload.get("size_kb") != actual_size_kb:
                upload["size_kb"] = actual_size_kb
                changed = True
        elif upload.get("status") != "warning" or upload.get("validation", {}).get("bands") != "文件不存在，请重新上传":
            upload["status"] = "warning"
            upload["validation"] = {
                "projection": "未检测",
                "time_window": "未检测",
                "roi": "未检测",
                "bands": "文件不存在，请重新上传",
            }
            existing_metadata = dict(upload.get("metadata") or {})
            upload["metadata"] = {
                **self._build_upload_metadata(
                upload.get("id", ""),
                upload.get("filename", file_path.name),
                upload.get("upload_type", ""),
                str(file_path),
                upload["validation"],
                ),
                **existing_metadata,
            }
            upload["metadata"]["_file_signature"] = None
            changed = True

        return changed

    def _fallback_task_type(self, model_family: str | None) -> str | None:
        mapping = {
            "AnytimeFormer": "时序重建",
            "CropClassification": "作物分类",
            "VegetationIndex": "植被覆盖指数",
            "SalinityIndex": "盐碱地指数",
        }
        return mapping.get(model_family)

    def _is_placeholder_text(self, value: Any) -> bool:
        return isinstance(value, str) and bool(value) and set(value) == {"?"}

    def _normalize_task_payload(self, task: dict[str, Any]) -> bool:
        changed = False

        for key in ("started_at", "completed_at", "duration_seconds", "error_message"):
            if key not in task:
                task[key] = None
                changed = True
        if "owner_username" not in task:
            task["owner_username"] = "system"
            changed = True

        task_type = task.get("task_type")
        replacement = self._fallback_task_type(task.get("model_family"))
        if task_type in {"??????", "", None} or self._is_placeholder_text(task_type):
            if task.get("model_family") == "AnytimeFormer":
                params = task.get("params") if isinstance(task.get("params"), dict) else {}
                if params.get("target_time") or params.get("start_date"):
                    replacement = "时序重建"
                else:
                    replacement = "影像补全"
            if replacement:
                task["task_type"] = replacement
                changed = True
        elif task_type in {"目标时刻重建", "任意时刻重建"}:
            task["task_type"] = "时序重建"
            changed = True
        elif task.get("model_family") == "CropClassification" and task_type != "作物分类":
            task["task_type"] = "作物分类"
            changed = True
        elif task.get("model_family") == "VegetationIndex" and task_type != "植被覆盖指数":
            task["task_type"] = "植被覆盖指数"
            changed = True
        elif task.get("model_family") == "SalinityIndex" and task_type != "盐碱地指数":
            task["task_type"] = "盐碱地指数"
            changed = True
        elif task_type in {"缺失补全", "时序补全"}:
            task["task_type"] = "影像补全"
            changed = True

        params = task.get("params")
        if isinstance(params, dict):
            notes = params.get("notes")
            if isinstance(notes, str) and notes and set(notes) == {"?"}:
                params["notes"] = "系统联调用示例任务"
                changed = True
            if task.get("model_family") == "AgriFM" and not params.get("notes"):
                params["notes"] = "研究区耕地识别任务"
                changed = True

        status = task.get("status")
        if status in {"running", "completed", "failed"} and not task.get("started_at"):
            task["started_at"] = task.get("created_at") or self._timestamp()
            changed = True

        if status in {"completed", "failed"} and not task.get("completed_at"):
            task["completed_at"] = task.get("updated_at") or task.get("started_at") or task.get("created_at")
            changed = True

        computed_duration = self._compute_duration_seconds(task)
        if computed_duration is not None and task.get("duration_seconds") != computed_duration:
            task["duration_seconds"] = computed_duration
            changed = True

        if status != "failed" and task.get("error_message"):
            task["error_message"] = None
            changed = True

        return changed

    def _normalize_session_payload(self, session: dict[str, Any]) -> bool:
        changed = False
        for key in ("token", "username", "created_at", "last_used_at"):
            if key not in session:
                session[key] = None
                changed = True
        return changed

    def _ensure_users_file(self) -> None:
        users = self._read_document("users")
        if users is None:
            users = self._load_legacy_users() or DEFAULT_USERS
        self._save_users(users)

    def _load_users(self) -> list[dict[str, Any]]:
        users = self._read_document("users")
        if users is None:
            self._ensure_users_file()
            users = self._read_document("users") or []
        changed = False
        for user in users:
            if self._normalize_user_record(user):
                changed = True
        if changed:
            self._save_users(users)
        return users

    def _save_users(self, users: list[dict[str, Any]]) -> None:
        self._write_document("users", users)

    def _hash_password(self, username: str, password: str, salt: str) -> str:
        digest = hashlib.pbkdf2_hmac(
            "sha256",
            password.encode("utf-8"),
            f"{username}:{salt}".encode("utf-8"),
            PASSWORD_ITERATIONS,
        )
        return digest.hex()

    def _normalize_user_record(self, user: dict[str, Any]) -> bool:
        changed = False
        user.setdefault("display_name", user.get("username") or "未命名用户")
        user.setdefault("role", "user")
        if "password_hash" not in user or "password_salt" not in user:
            password = user.get("password", "")
            salt = secrets.token_hex(16)
            user["password_salt"] = salt
            user["password_hash"] = self._hash_password(str(user.get("username", "")), str(password), salt)
            user.pop("password", None)
            changed = True
        elif "password" in user:
            user.pop("password", None)
            changed = True
        return changed

    def _save(self) -> None:
        self._write_document("state", self.state)

    def list_users(self) -> list[dict[str, Any]]:
        return [
            {
                "username": item["username"],
                "display_name": item["display_name"],
                "role": item["role"],
            }
            for item in self._load_users()
        ]

    def find_user(self, username: str, password: str) -> dict[str, Any] | None:
        for user in self._load_users():
            if user["username"] != username:
                continue
            expected = self._hash_password(username, password, user["password_salt"])
            if secrets.compare_digest(expected, user["password_hash"]):
                return user
        return None

    def get_user(self, username: str) -> dict[str, Any] | None:
        return next((user for user in self._load_users() if user["username"] == username), None)

    def create_user(self, username: str, password: str, display_name: str, role: str = "user") -> dict[str, Any]:
        clean_username = username.strip()
        clean_display_name = display_name.strip() or clean_username
        if len(clean_username) < 3:
            raise ValueError("用户名至少需要 3 个字符")
        if len(password) < 6:
            raise ValueError("密码至少需要 6 个字符")
        users = self._load_users()
        if any(user["username"] == clean_username for user in users):
            raise ValueError("用户名已存在")
        salt = secrets.token_hex(16)
        record = {
            "username": clean_username,
            "display_name": clean_display_name,
            "role": role,
            "password_salt": salt,
            "password_hash": self._hash_password(clean_username, password, salt),
        }
        users.append(record)
        self._save_users(users)
        return record

    def create_session(self, username: str) -> str:
        token = secrets.token_urlsafe(32)
        now = self._timestamp()
        with self.lock:
            self.state.setdefault("sessions", [])
            self.state["sessions"] = [
                session for session in self.state["sessions"] if session.get("username") != username
            ]
            self.state["sessions"].append(
                {
                    "token": token,
                    "username": username,
                    "created_at": now,
                    "last_used_at": now,
                }
            )
            self._save()
        return token

    def revoke_session(self, token: str) -> None:
        with self.lock:
            sessions = self.state.setdefault("sessions", [])
            self.state["sessions"] = [session for session in sessions if session.get("token") != token]
            self._save()

    def resolve_user_by_token(self, token: str) -> dict[str, Any] | None:
        if not token:
            return None
        session = next((item for item in self.state.get("sessions", []) if item.get("token") == token), None)
        if session is None:
            return None
        user = self.get_user(str(session.get("username") or ""))
        if user is None:
            return None
        with self.lock:
            session["last_used_at"] = self._timestamp()
            self._save()
        return user

    def _is_admin(self, user: dict[str, Any] | None) -> bool:
        return bool(user and user.get("role") == "admin")

    def _can_access_owner_scoped_record(self, record: dict[str, Any], user: dict[str, Any] | None) -> bool:
        if user is None:
            return True
        if self._is_admin(user):
            return True
        owner = record.get("owner_username")
        visibility = record.get("visibility", "private")
        username = user.get("username") if user else None
        if visibility == "shared":
            return True
        return bool(username and owner == username)

    def list_models(self) -> list[dict[str, Any]]:
        return DEFAULT_MODELS

    def get_model(self, model_id: str) -> dict[str, Any] | None:
        return next((item for item in DEFAULT_MODELS if item["id"] == model_id), None)

    def list_uploads(self, user: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        changed = any(self._normalize_upload_record(upload) for upload in self.state["uploads"])
        if changed:
            self._save()
        visible = [item for item in self.state["uploads"] if self._can_access_owner_scoped_record(item, user)]
        return sorted(visible, key=lambda item: item["created_at"], reverse=True)

    def get_upload(self, upload_id: str, user: dict[str, Any] | None = None) -> dict[str, Any] | None:
        upload = next((item for item in self.state["uploads"] if item["id"] == upload_id), None)
        if upload and self._normalize_upload_record(upload):
            self._save()
        if upload and not self._can_access_owner_scoped_record(upload, user):
            return None
        return upload

    def _inspect_anytime_hdf(self, file_path: Path) -> tuple[bool, str]:
        required_paths = {
            "data/X",
            "data/date",
            "mask/indicating_mask_40%",
        }
        with h5py.File(file_path, "r") as hf:
            missing = [item for item in required_paths if item not in hf]
            if missing:
                return False, f"缺少关键数据集: {', '.join(missing)}"
            x_shape = hf["data/X"].shape
            if len(x_shape) != 3:
                return False, f"data/X 维度异常: {x_shape}"
            return True, f"HDF 结构有效，X shape={x_shape}"

    def _inspect_raster_file(self, file_path: Path) -> tuple[bool, str]:
        try:
            with tifffile.TiffFile(file_path) as raster:
                series = raster.series[0] if raster.series else None
                if series is None:
                    return False, "栅格文件为空"
                shape = tuple(int(item) for item in series.shape)
        except Exception as exc:  # noqa: BLE001
            return False, f"栅格读取失败: {exc}"
        if len(shape) == 2:
            return True, f"单波段栅格，shape={shape}"
        if len(shape) == 3:
            return True, f"多波段栅格，shape={shape}"
        return False, f"栅格维度异常: {shape}"

    def _inspect_anytime_archive(self, file_path: Path) -> tuple[bool, str]:
        with zipfile.ZipFile(file_path) as archive:
            names = [name for name in archive.namelist() if not name.endswith("/")]
        hdf_names = [name for name in names if Path(name).suffix.lower() in {".hdf", ".h5"}]
        tif_names = [name for name in names if Path(name).suffix.lower() in {".tif", ".tiff"}]
        if not hdf_names or not tif_names:
            return False, "zip 内需同时包含 HDF/H5 和参考 TIF"
        return True, f"zip 内发现 {len(hdf_names)} 个 HDF/H5，{len(tif_names)} 个 TIF"

    def _inspect_raster_archive(self, file_path: Path) -> tuple[bool, str]:
        with zipfile.ZipFile(file_path) as archive:
            names = [name for name in archive.namelist() if not name.endswith("/")]
        tif_names = [name for name in names if Path(name).suffix.lower() in {".tif", ".tiff"}]
        if not tif_names:
            return False, "zip 内未发现栅格影像"
        return True, f"zip 内发现 {len(tif_names)} 个栅格影像"

    def _inspect_raster_directory(self, directory: Path) -> tuple[bool, str]:
        tif_names = sorted(path for path in directory.rglob("*.tif"))
        if not tif_names:
            return False, "目录内未发现栅格影像"
        return True, f"目录内发现 {len(tif_names)} 个栅格影像"

    def _build_upload_validation(self, filename: str, upload_type: str, file_path: str) -> tuple[str, dict[str, str]]:
        suffix = Path(filename).suffix.lower()
        path = Path(file_path)
        allowed_suffixes = {
            "sentinel_timeseries": {".zip", ".tif", ".tiff", ".hdf", ".h5"},
            "raster_scene": {".zip", ".tif", ".tiff"},
            "derived_raster": {".zip", ".tif", ".tiff"},
            "vector_label": {".zip", ".geojson", ".json", ".shp", ".tif", ".tiff"},
            "gee_boundary": {".zip", ".geojson", ".json", ".shp"},
            "cloud_auxiliary": {".zip", ".geojson", ".json", ".shp"},
        }
        matched = suffix in allowed_suffixes.get(upload_type, set())

        if upload_type == "sentinel_timeseries":
            detail = f"当前后缀 {suffix or '未知'} 不受支持"
            status = "warning"
            if matched and path.exists():
                try:
                    if suffix == ".zip":
                        ok, detail = self._inspect_anytime_archive(path)
                    elif suffix in {".hdf", ".h5"}:
                        ok, detail = self._inspect_anytime_hdf(path)
                        tif_candidates = [item for item in path.parent.iterdir() if item.suffix.lower() in {".tif", ".tiff"}]
                        if not tif_candidates:
                            ok = False
                            detail = f"{detail}；但同目录未发现参考 TIF"
                    else:
                        hdf_candidates = [item for item in path.parent.iterdir() if item.suffix.lower() in {".hdf", ".h5"}]
                        ok = bool(hdf_candidates)
                        detail = "检测到参考 TIF，且同目录存在配套 HDF/H5" if ok else "检测到参考 TIF，但同目录未发现配套 HDF/H5"
                    status = "ready" if ok else "warning"
                except Exception as exc:  # noqa: BLE001
                    detail = f"解析失败: {exc}"
            validation = {
                "projection": "当前版本不自动重投影",
                "time_window": "由输入文件自身时间维度决定",
                "roi": "需由预处理包提前统一 ROI",
                "bands": detail,
            }
            return status, validation

        if upload_type in {"raster_scene", "derived_raster"}:
            detail = f"当前后缀 {suffix or '未知'} 不符合栅格影像输入要求"
            status = "warning"
            if path.is_dir():
                ok, detail = self._inspect_raster_directory(path)
                status = "ready" if ok else "warning"
            elif matched and path.exists():
                try:
                    if suffix == ".zip":
                        ok, detail = self._inspect_raster_archive(path)
                    else:
                        ok, detail = self._inspect_raster_file(path)
                    status = "ready" if ok else "warning"
                except Exception as exc:  # noqa: BLE001
                    detail = f"解析失败: {exc}"
            validation = {
                "projection": "由栅格自身坐标系继承",
                "time_window": "由栅格或派生结果决定",
                "roi": "由输入栅格范围决定",
                "bands": detail,
            }
            return status, validation

        if upload_type in {"vector_label", "gee_boundary"}:
            label_kind = "标签栅格/矢量" if upload_type == "vector_label" else "矢量边界"
            validation = {
                "projection": "由标签栅格/矢量自身坐标系继承" if upload_type == "vector_label" else "由矢量文件自身坐标系继承",
                "time_window": "无时间维",
                "roi": "由标签范围决定" if upload_type == "vector_label" else "由矢量范围决定",
                "bands": f"{label_kind}结构通过基础校验" if matched else f"当前后缀 {suffix or '未知'} 需要人工复核",
            }
            return ("ready" if matched else "warning"), validation

        validation = {
            "projection": "投影待确认",
            "time_window": "时间属性待确认",
            "roi": "研究区已关联",
            "bands": "辅助数据结构通过基础校验"
            if matched
            else f"当前后缀 {suffix or '未知'} 需要人工复核",
        }

        return ("ready" if matched else "warning"), validation

    def _build_upload_metadata(
        self,
        record_id: str,
        filename: str,
        upload_type: str,
        file_path: str,
        validation: dict[str, str],
    ) -> dict[str, Any]:
        lower_name = filename.lower()
        metadata: dict[str, Any] = {
            "source_kind": "uploaded",
            "dataset_summary": "",
            "runtime_hint": "",
            "target_reference_available": False,
            "preferred_target_time": None,
            "label_available": False,
            "compatible_modules": [],
        }

        if upload_type == "sentinel_timeseries":
            metadata.update(
                {
                    "supports_completion": True,
                    "supports_reconstruction": True,
                }
            )
            if record_id == "upload-s2-demo":
                if "official_reconstruction_small" in lower_name:
                    metadata.update(
                        {
                            "source_kind": "official_reference_demo_small",
                            "dataset_summary": "默认共享的真实官方时序小样本，裁自官方重建参考数据，适合稳定演示影像补全和时序重建。",
                            "runtime_hint": "相较完整官方包体量更小，适合网页端快速演示，同时保留真实参考影像语义。",
                            "target_reference_available": True,
                            "preferred_target_time": "2019-02-08",
                            "compatible_modules": ["影像补全", "时序重建"],
                        }
                    )
                elif "official_reconstruction" in lower_name:
                    metadata.update(
                        {
                            "source_kind": "official_reference_demo",
                            "dataset_summary": "默认共享的真实时序样本，包含目标时刻真实参考影像，适合正式演示影像补全和时序重建。",
                            "runtime_hint": "体量较大，建议优先使用 GPU；适合做真实效果展示，不建议频繁重复提交。",
                            "target_reference_available": True,
                            "preferred_target_time": "2019-02-08",
                            "compatible_modules": ["影像补全", "时序重建"],
                        }
                    )
                else:
                    metadata.update(
                        {
                            "source_kind": "built_in_demo",
                            "dataset_summary": "内置快速演示样本，适合验证网页流程和无参考重建展示。",
                            "runtime_hint": "CPU 下通常 10-20 秒可完成重建；该样本不包含目标时刻真实参考影像。",
                            "target_reference_available": False,
                            "preferred_target_time": "2019-02-20",
                            "compatible_modules": ["影像补全", "时序重建"],
                        }
                    )
            elif "friendship_farm_s1s2_timeseries" in lower_name:
                metadata.update(
                    {
                        "source_kind": "built_in_demo",
                        "dataset_summary": "内置快速演示样本，适合验证网页流程和无参考重建展示。",
                        "runtime_hint": "CPU 下通常 10-20 秒可完成重建；该样本不包含目标时刻真实参考影像。",
                        "target_reference_available": False,
                        "preferred_target_time": "2019-02-20",
                        "compatible_modules": ["影像补全", "时序重建"],
                    }
                )
            elif record_id == "upload-s2-reference-demo" or "official_reconstruction" in lower_name:
                metadata.update(
                    {
                        "source_kind": "official_reference_demo",
                        "dataset_summary": "官方重建参考样本，包含目标时刻真实参考影像，适合验证重建结果是否接近真实影像。",
                        "runtime_hint": "样本体积较大，CPU 下执行会明显更慢；推荐优先使用 GPU。",
                        "target_reference_available": True,
                        "preferred_target_time": "2019-02-08",
                        "compatible_modules": ["影像补全", "时序重建"],
                    }
                )
            elif record_id == "upload-s2-completion-demo" or "official_completion" in lower_name:
                metadata.update(
                    {
                        "source_kind": "official_completion_demo",
                        "dataset_summary": "官方时序补全样本，适合验证补全前后对比和补全导出结果。",
                        "runtime_hint": "CPU 下耗时较长，建议专门用于补全任务验证。",
                        "target_reference_available": False,
                        "compatible_modules": ["影像补全", "时序重建"],
                    }
                )
            else:
                metadata.update(
                    {
                        "dataset_summary": "用户上传的 AnytimeFormer 时序样本。是否包含目标时刻真实参考，取决于样本自身时序与目标日期是否匹配。",
                        "runtime_hint": "如需验证参考图，请选择包含真实目标时刻标签的重建样本。",
                        "compatible_modules": ["影像补全", "时序重建"],
                    }
                )
            return metadata

        if upload_type in {"raster_scene", "derived_raster"}:
            metadata.update(
                {
                    "dataset_summary": "栅格影像数据，可用于作物分类、植被覆盖指数和盐碱地指数。",
                    "runtime_hint": "若包含时间序列或派生结果，页面会按时间维展示统计曲线。",
                    "compatible_modules": ["作物分类", "植被覆盖指数", "盐碱地指数"],
                }
            )
            if record_id in {"upload-zhaoyuan-crop-eval", "upload-zhaoyuan-image"} or "与标签对应的影像-2019" in filename:
                metadata.update(
                    {
                        "source_kind": "crop_eval_with_label",
                        "dataset_summary": "肇源带标签测试影像，对应标签类别为 1=大豆、2=水稻、3=玉米，可直接用于作物分类精度验证。",
                        "runtime_hint": "选择该样本执行作物分类时，系统会自动关联真实标签并输出 OA、mIoU、混淆矩阵等验证指标。",
                        "label_available": True,
                    }
                )
            if record_id in {"upload-online-naip-hr", "upload-597-gee-image"} or "s2_597" in lower_name:
                metadata.update(
                    {
                        "source_kind": "customer_gee_scene",
                        "dataset_summary": "597 研究区真实 GEE Sentinel-2 四波段影像，已注册为当前作物分类默认测试输入。",
                        "runtime_hint": "优先用于作物分类测试，也可直接用于植被覆盖指数和盐碱地指数分析。",
                    }
                )
            if "completion_result" in lower_name or "reconstruction_result" in lower_name or upload_type == "derived_raster":
                metadata.update(
                    {
                        "source_kind": "derived_from_anytime",
                        "dataset_summary": "由 AnytimeFormer 结果派生的轻量栅格结果，可直接进入植被/盐碱指数分析。",
                    }
                )
            return metadata

        if upload_type == "vector_label":
            metadata.update(
                {
                    "dataset_summary": "训练/校验用标签数据，支持标签栅格和矢量边界。",
                    "runtime_hint": "用于作物分类训练前的数据准备、标签对齐、栅格化和说明。",
                    "compatible_modules": ["作物分类"],
                }
            )
            return metadata

        if upload_type == "gee_boundary":
            metadata.update(
                {
                    "dataset_summary": "研究区边界或 GEE 导出范围文件。",
                    "runtime_hint": "当前主要用于数据准备和研究区定位，不能直接作为模型输入。",
                    "compatible_modules": ["数据中心"],
                }
            )
            return metadata

        metadata.update(
            {
                "dataset_summary": "辅助数据或其它类型文件，需结合具体任务手动确认用途。",
                "runtime_hint": "当前不会直接用于模型推理。",
            }
        )
        return metadata

    def add_upload_record(
        self,
        filename: str,
        upload_type: str,
        size_kb: int,
        file_path: str,
        owner_username: str | None,
        visibility: str = "private",
    ) -> dict[str, Any]:
        stored_path = self._store_path_string(file_path)
        resolved_path = self._resolve_stored_path(stored_path)
        status, validation = self._build_upload_validation(filename, upload_type, str(resolved_path))
        metadata = self._build_upload_metadata("", filename, upload_type, str(resolved_path), validation)
        record = {
            "id": f"upload-{uuid.uuid4().hex[:8]}",
            "filename": filename,
            "upload_type": upload_type,
            "file_path": stored_path,
            "size_kb": size_kb,
            "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "status": status,
            "validation": validation,
            "owner_username": owner_username,
            "visibility": visibility,
            "metadata": metadata,
        }
        with self.lock:
            self.state["uploads"].insert(0, record)
            self._save()
        return record

    def ensure_upload_record(
        self,
        record_id: str,
        filename: str,
        upload_type: str,
        file_path: str,
        owner_username: str | None = "system",
        visibility: str = "shared",
    ) -> dict[str, Any]:
        stored_path = self._store_path_string(file_path)
        path = self._resolve_stored_path(stored_path)
        size_kb = max(1, int(path.stat().st_size / 1024)) if path.exists() else 0
        status, validation = self._build_upload_validation(filename, upload_type, str(path))
        metadata = self._build_upload_metadata(record_id, filename, upload_type, str(path), validation)
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        record = {
            "id": record_id,
            "filename": filename,
            "upload_type": upload_type,
            "file_path": stored_path,
            "size_kb": size_kb,
            "created_at": now,
            "status": status,
            "validation": validation,
            "owner_username": owner_username,
            "visibility": visibility,
            "metadata": metadata,
        }
        with self.lock:
            existing = next((item for item in self.state["uploads"] if item["id"] == record_id), None)
            if existing is None:
                self.state["uploads"].insert(0, record)
            else:
                existing.update(record)
            self._save()
        return self.get_upload(record_id) or record

    def list_tasks(self, user: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        changed = any(self._normalize_task_payload(task) for task in self.state["tasks"])
        if changed:
            self._save()
        if user is None:
            return sorted(self.state["tasks"], key=lambda item: item["updated_at"], reverse=True)
        visible = [
            item
            for item in self.state["tasks"]
            if self._is_admin(user) or (user and item.get("owner_username") == user.get("username"))
        ]
        return sorted(visible, key=lambda item: item["updated_at"], reverse=True)

    def get_task(self, task_id: str, user: dict[str, Any] | None = None) -> dict[str, Any] | None:
        task = next((item for item in self.state["tasks"] if item["id"] == task_id), None)
        if task and self._normalize_task_payload(task):
            self._save()
        if user is None:
            return task
        if task and not (self._is_admin(user) or (user and task.get("owner_username") == user.get("username"))):
            return None
        return task

    def create_task(self, payload: dict[str, Any], owner_username: str) -> dict[str, Any]:
        now = self._timestamp()
        task = {
            "id": f"task-{uuid.uuid4().hex[:10]}",
            "model_family": payload["model_family"],
            "task_type": payload["task_type"],
            "dataset_id": payload["dataset_id"],
            "model_version_id": payload["model_version_id"],
            "status": "queued",
            "progress": 5,
            "created_at": now,
            "updated_at": now,
            "started_at": None,
            "completed_at": None,
            "duration_seconds": None,
            "error_message": None,
            "params": payload["params"],
            "logs": [f"{now} 任务已进入调度队列"],
            "result": None,
            "owner_username": owner_username,
        }
        self._normalize_task_payload(task)
        with self.lock:
            self.state["tasks"].insert(0, task)
            self._save()
        return task

    def update_task(self, task_id: str, **changes: Any) -> dict[str, Any]:
        with self.lock:
            task = self.get_task(task_id)
            if task is None:
                raise KeyError(task_id)
            now = self._timestamp()
            status_change = changes.get("status")
            if status_change == "queued":
                changes.setdefault("started_at", None)
                changes.setdefault("completed_at", None)
                changes.setdefault("duration_seconds", None)
                changes.setdefault("error_message", None)
            elif status_change == "running" and not task.get("started_at") and "started_at" not in changes:
                changes["started_at"] = now
                changes.setdefault("completed_at", None)
                changes.setdefault("duration_seconds", None)
                changes.setdefault("error_message", None)
            elif status_change in {"completed", "failed"}:
                finished_at = changes.get("completed_at") or now
                changes["completed_at"] = finished_at
                started_at = changes.get("started_at") or task.get("started_at") or task.get("created_at")
                start_dt = self._parse_timestamp(started_at)
                end_dt = self._parse_timestamp(finished_at)
                if start_dt and end_dt:
                    changes["duration_seconds"] = max(0, int((end_dt - start_dt).total_seconds()))
                elif "duration_seconds" not in changes:
                    changes["duration_seconds"] = None
            task.update(changes)
            self._normalize_task_payload(task)
            task["updated_at"] = now
            self._save()
            return task

    def delete_task(self, task_id: str, user: dict[str, Any]) -> dict[str, Any]:
        with self.lock:
            task = next((item for item in self.state["tasks"] if item["id"] == task_id), None)
            if task is None:
                raise KeyError(task_id)
            if not (self._is_admin(user) or task.get("owner_username") == user.get("username")):
                raise PermissionError(task_id)
            self.state["tasks"] = [item for item in self.state["tasks"] if item["id"] != task_id]
            self._save()
        return {"task_id": task_id}

    def delete_upload(self, upload_id: str, user: dict[str, Any]) -> dict[str, Any]:
        with self.lock:
            upload = next((item for item in self.state["uploads"] if item["id"] == upload_id), None)
            if upload is None:
                raise KeyError(upload_id)
            if not (self._is_admin(user) or upload.get("owner_username") == user.get("username")):
                raise PermissionError(upload_id)
            self.state["uploads"] = [item for item in self.state["uploads"] if item["id"] != upload_id]
            self._save()
        return {"upload_id": upload_id}

    def update_upload(self, upload_id: str, **changes: Any) -> dict[str, Any]:
        with self.lock:
            upload = next((item for item in self.state["uploads"] if item["id"] == upload_id), None)
            if upload is None:
                raise KeyError(upload_id)
            upload.update(changes)
            self._save()
            return upload

    def append_task_log(self, task_id: str, message: str) -> dict[str, Any]:
        with self.lock:
            task = self.get_task(task_id)
            if task is None:
                raise KeyError(task_id)
            task["logs"].append(f"{self._timestamp()} {message}")
            if len(task["logs"]) > MAX_TASK_LOGS:
                task["logs"] = task["logs"][-MAX_TASK_LOGS:]
            task["updated_at"] = self._timestamp()
            self._save()
            return task
