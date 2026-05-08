from __future__ import annotations

import os
import sys
from pathlib import Path


def _project_root() -> Path:
    raw = (os.environ.get("AGRI_PROJECT_ROOT") or "").strip().strip('"')
    if raw:
        return Path(raw).expanduser().resolve()
    return Path(__file__).resolve().parents[1]


def _install_path(env_name: str, default: Path, root: Path) -> Path:
    raw = (os.environ.get(env_name) or "").strip()
    if not raw:
        return default
    candidate = Path(raw).expanduser()
    if not candidate.is_absolute():
        candidate = (root / candidate).resolve()
    else:
        candidate = candidate.resolve()
    return candidate


def main() -> int:
    root = _project_root()
    os.chdir(root)
    backend_root = root / "backend"
    if str(backend_root) not in sys.path:
        sys.path.insert(0, str(backend_root))

    from app.core.store import JsonStore  # noqa: E402
    from app.services.task_engine import TaskEngine  # noqa: E402

    data_dir = _install_path("AGRI_DATA_DIR", backend_root / "data", root)
    upload_dir = _install_path("AGRI_UPLOAD_DIR", backend_root / "uploads", root)
    store = JsonStore(data_dir / "state.db", data_dir / "users.json", upload_dir)
    engine = TaskEngine(store)

    uploads_before = len(store.state.get("uploads", []))
    store.list_uploads()
    engine.bootstrap_demo_uploads()
    manifest = engine.current_registered_crop_model_manifest()
    uploads_after = len(store.state.get("uploads", []))

    print(f"[portable] project_root={root}")
    print(f"[portable] uploads={uploads_after} (before={uploads_before})")
    print(f"[portable] crop_model_manifest={'ready' if manifest else 'missing'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
