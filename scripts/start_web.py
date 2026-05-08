from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import uvicorn


def _project_root() -> Path:
    raw = (os.environ.get("AGRI_PROJECT_ROOT") or "").strip().strip('"')
    if raw:
        return Path(raw).expanduser().resolve()
    return Path(__file__).resolve().parents[1]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Start the AgriTwin delivery web service.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host for the FastAPI service.")
    parser.add_argument("--port", type=int, default=8000, help="Bind port for the FastAPI service.")
    parser.add_argument("--reload", action="store_true", help="Enable development reload mode.")
    parser.add_argument("--log-level", default="info", help="Uvicorn log level.")
    return parser


def main() -> None:
    root = _project_root()
    os.chdir(root)
    backend_root = root / "backend"
    if str(backend_root) not in sys.path:
        sys.path.insert(0, str(backend_root))

    args = build_parser().parse_args()
    uvicorn.run(
        "app.main:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
        log_level=args.log_level,
    )


if __name__ == "__main__":
    main()
