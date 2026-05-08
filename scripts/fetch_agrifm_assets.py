from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import requests

PROJECT_ROOT = Path(__file__).resolve().parents[1]
AGRIFM_ROOT = PROJECT_ROOT / "backend" / "data" / "runtime_assets" / "agrifm"
WEIGHT_TARGET = AGRIFM_ROOT / "AgriFM.pth"
DATASET_TARGET = AGRIFM_ROOT / "downloads" / "example_dataset.7z"
LEGACY_WEIGHT = PROJECT_ROOT / "model_repos" / "AgriFM" / "AgriFM.pth"
LEGACY_DATASET = PROJECT_ROOT / "model_repos" / "AgriFM" / "example_dataset.7z"
WEIGHT_URL = "https://glass.hku.hk/casual/AgriFM/AgriFM.pth"
DATASET_URL = "https://glass.hku.hk/casual/AgriFM/example_dataset.7z"
MINIMUM_WEIGHT_SIZE = 300 * 1024 * 1024


def prepare_asset(url: str, target: Path, legacy_source: Path, *, minimum_size: int | None = None) -> None:
    if target.exists() and (minimum_size is None or target.stat().st_size >= minimum_size):
        print(f"[assets] skip existing: {target}")
        return

    if legacy_source.exists() and (minimum_size is None or legacy_source.stat().st_size >= minimum_size):
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(legacy_source, target)
        print(f"[assets] copied legacy file to {target}")
        return

    target.parent.mkdir(parents=True, exist_ok=True)
    print(f"[assets] downloading {url}")
    with requests.get(url, stream=True, timeout=120, proxies={"http": None, "https": None}) as response:
        response.raise_for_status()
        with target.open("wb") as file_obj:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    file_obj.write(chunk)
    print(f"[assets] saved to {target}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Download official AgriFM assets into the delivery runtime path.")
    parser.add_argument("--weight-only", action="store_true", help="Download only AgriFM.pth.")
    parser.add_argument("--dataset-only", action="store_true", help="Download only example_dataset.7z.")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    download_weight = not args.dataset_only
    download_dataset = not args.weight_only

    if download_weight:
        prepare_asset(WEIGHT_URL, WEIGHT_TARGET, LEGACY_WEIGHT, minimum_size=MINIMUM_WEIGHT_SIZE)
    if download_dataset:
        prepare_asset(DATASET_URL, DATASET_TARGET, LEGACY_DATASET)


if __name__ == "__main__":
    main()
