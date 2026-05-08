from __future__ import annotations

import shutil
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = PROJECT_ROOT / "output" / "release"
RELEASE_NAME = "智慧农业遥感分析平台_便携版"
RELEASE_DIR = OUTPUT_ROOT / RELEASE_NAME
ZIP_BASE = OUTPUT_ROOT / RELEASE_NAME

EXCLUDED_DIRS = {
    ".git",
    ".playwright-cli",
    ".pytest_cache",
    "tmp",
    "output",
    "external_validation",
    "__pycache__",
    ".venv",
    "node_modules",
}
EXCLUDED_FILE_SUFFIXES = {".pyc", ".pyo"}


def ignore_filter(_directory: str, names: list[str]) -> set[str]:
    ignored: set[str] = set()
    for name in names:
        if name in EXCLUDED_DIRS:
            ignored.add(name)
            continue
        suffix = Path(name).suffix.lower()
        if suffix in EXCLUDED_FILE_SUFFIXES:
            ignored.add(name)
            continue
        if name.endswith(".log"):
            ignored.add(name)
    return ignored


def write_release_notes(target_root: Path) -> None:
    notes = """智慧农业遥感分析平台便携版

首次部署（解压后必做一次）：
1. 解压到任意路径（勿依赖盘符；路径尽量不含怪异符号）。
2. 双击根目录「一键部署.bat」：创建 .venv、安装 Python 依赖、构建 frontend/dist。
3. 之后日常使用双击「一键启动平台.bat」。

启动：
- 默认 http://127.0.0.1:8000/
- 端口占用：先 set AGRIWEB_PORT=8010 再运行「一键启动平台.bat」
- 不自动打开浏览器：set AGRIWEB_SKIP_BROWSER=1

可移植数据目录（可选，均为绝对路径或相对项目根）：
- AGRI_DATA_DIR、AGRI_UPLOAD_DIR、AGRI_RESULTS_DIR、AGRI_FRONTEND_DIST
  可在启动前 set，与「一键启动平台.bat」中注释一致。

说明：
- 发布包默认不含 .venv 与 node_modules，体积更小；依赖由「一键部署.bat」生成。
- 若已自带构建好的 frontend\\dist，可无 Node 环境，但首次仍需「一键部署.bat」安装 Python 依赖。
"""
    (target_root / "便携版使用说明.txt").write_text(notes, encoding="utf-8")


def main() -> int:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    if RELEASE_DIR.exists():
        shutil.rmtree(RELEASE_DIR, ignore_errors=True)
    if ZIP_BASE.with_suffix(".zip").exists():
        ZIP_BASE.with_suffix(".zip").unlink()

    shutil.copytree(PROJECT_ROOT, RELEASE_DIR, ignore=ignore_filter)
    write_release_notes(RELEASE_DIR)
    archive_path = shutil.make_archive(str(ZIP_BASE), "zip", root_dir=OUTPUT_ROOT, base_dir=RELEASE_NAME)
    print(archive_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
