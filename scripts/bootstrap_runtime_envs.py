from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BACKEND_ROOT = PROJECT_ROOT / "backend"
IS_WINDOWS = sys.platform.startswith("win")


def env_python(env_root: Path) -> Path:
    if IS_WINDOWS:
        return env_root / "Scripts" / "python.exe"
    return env_root / "bin" / "python"


def resolve_uv_executable() -> str:
    local_candidate = Path(sys.executable).with_name("uv.exe" if IS_WINDOWS else "uv")
    if local_candidate.exists():
        return str(local_candidate)
    resolved = shutil.which("uv")
    if resolved:
        return resolved
    raise RuntimeError("未找到 uv 可执行文件，请先安装 uv 或在当前虚拟环境中安装 uv。")


UV_EXECUTABLE = resolve_uv_executable()
CUDA_WHL_INDEX = "https://download.pytorch.org/whl/cu121"


def run_command(command: list[str]) -> None:
    subprocess.run(command, cwd=PROJECT_ROOT, check=True)


def has_nvidia_cuda() -> bool:
    try:
        result = subprocess.run(
            ["nvidia-smi"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=15,
        )
    except Exception:  # noqa: BLE001
        return False
    return result.returncode == 0


def install_cuda_torch(name: str, env_root: Path) -> None:
    python_target = str(env_python(env_root))
    if name == "anytimeformer":
        run_command(
            [
                UV_EXECUTABLE,
                "pip",
                "install",
                "--python",
                python_target,
                "--reinstall",
                "--index-url",
                CUDA_WHL_INDEX,
                "torch==2.4.1+cu121",
            ]
        )
        return

    if name == "agrifm":
        run_command(
            [
                UV_EXECUTABLE,
                "pip",
                "install",
                "--python",
                python_target,
                "--reinstall",
                "--index-url",
                CUDA_WHL_INDEX,
                "torch==2.1.1+cu121",
                "torchvision==0.16.1+cu121",
            ]
        )
        run_command(
            [
                UV_EXECUTABLE,
                "pip",
                "install",
                "--python",
                python_target,
                "numpy==1.26.2",
            ]
        )


def install_env(name: str, python_version: str, requirement_file: Path) -> None:
    env_root = BACKEND_ROOT / "model_envs" / name
    print(f"[bootstrap] preparing {name} runtime with Python {python_version}")
    run_command([UV_EXECUTABLE, "python", "install", python_version])
    run_command([UV_EXECUTABLE, "venv", "--python", python_version, str(env_root)])
    run_command([UV_EXECUTABLE, "pip", "install", "--python", str(env_python(env_root)), "-r", str(requirement_file)])
    if has_nvidia_cuda():
        print(f"[bootstrap] detected NVIDIA CUDA runtime, installing GPU torch wheels for {name}")
        install_cuda_torch(name, env_root)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Create dedicated model runtime environments with uv.")
    parser.add_argument("--skip-anytimeformer", action="store_true", help="Do not create the AnytimeFormer runtime env.")
    parser.add_argument("--skip-agrifm", action="store_true", help="Do not create the AgriFM runtime env.")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if not args.skip_anytimeformer:
        install_env("anytimeformer", "3.8", BACKEND_ROOT / "requirements-anytimeformer-runtime.txt")
    if not args.skip_agrifm:
        install_env("agrifm", "3.9", BACKEND_ROOT / "requirements-agrifm-runtime.txt")


if __name__ == "__main__":
    main()
