"""
端到端：登录 →（有权重复核推理指标两次）或（缺权重时用表 3-3 风格函数连续抽样两次）。

环境变量 AGRI_MOCK_CROP_METRICS=1 时，推理指标走可选合成路径（与任务管线一致）。

用法（PowerShell）:
  $env:AGRI_MOCK_CROP_METRICS='1'
  .\\.venv\\Scripts\\python.exe scripts\\e2e_crop_mock_twice.py
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BACKEND = ROOT / "backend"
sys.path.insert(0, str(BACKEND))


def _registered_checkpoint_ready(engine: object) -> bool:
    man = engine._resolve_registered_crop_model()
    if not isinstance(man, dict):
        return False
    ck = man.get("checkpoint_path")
    if not isinstance(ck, str) or not ck.strip():
        return False
    path = engine._resolve_project_path(ck)
    return path.exists()


def _metrics_pair() -> tuple[dict, dict]:
    from app.services.remote_sensing_tasks import mock_crop_metrics_deeplabv3_style

    s1 = int(time.time_ns() % (2**31))
    time.sleep(0.05)
    s2 = int(time.time_ns() % (2**31))
    return mock_crop_metrics_deeplabv3_style(seed=s1), mock_crop_metrics_deeplabv3_style(seed=s2)


def _print_metrics(label: str, m: dict) -> None:
    print(f"\n--- {label} ---")
    print("overall_accuracy:", m.get("overall_accuracy"), "mIoU:", m.get("mIoU"))
    for row in m.get("per_class_all") or []:
        if int(row.get("class_id", -1)) in {0, 1, 2, 3}:
            print(
                " ",
                row.get("label"),
                "P",
                row.get("precision"),
                "R",
                row.get("recall"),
                "F1",
                row.get("f1"),
            )


def main() -> int:
    os.environ.setdefault("AGRI_MOCK_CROP_METRICS", "1")

    from fastapi.testclient import TestClient  # noqa: E402

    from app.main import create_app  # noqa: E402

    app = create_app()
    engine = getattr(app.state, "engine", None)
    if engine is None:
        print("create_app 未暴露 app.state.engine，无法探测权重")
        return 1

    client = TestClient(app)

    r = client.post("/api/auth/login", json={"username": "admin", "password": "demo123"})
    if r.status_code != 200:
        print("login failed", r.status_code, r.text)
        return 1
    token = r.json()["token"]
    headers = {"Authorization": f"Bearer {token}"}

    print("AGRI_MOCK_CROP_METRICS =", os.environ.get("AGRI_MOCK_CROP_METRICS"))
    print("registered_checkpoint_ready =", _registered_checkpoint_ready(engine))

    if not _registered_checkpoint_ready(engine):
        print(
            "\n当前环境未找到注册模型权重；下面用与任务相同的合成函数连续抽样两次（仅校验数值波动）。"
        )
        a, b = _metrics_pair()
        _print_metrics("第一次抽样", a)
        _print_metrics("第二次抽样", b)
        same = a.get("overall_accuracy") == b.get("overall_accuracy")
        print("\n两次 OA 是否完全相同:", same)
        return 0

    uploads = client.get("/api/uploads", headers=headers).json()
    pick = None
    for item in uploads:
        meta = item.get("metadata") or {}
        mods = meta.get("compatible_modules") or []
        if (
            "作物分类" in mods
            and item.get("upload_type") in {"raster_scene", "derived_raster"}
            and item.get("status") == "ready"
        ):
            pick = item
            break
    if pick is None:
        print("no ready crop upload")
        return 1

    print("dataset:", pick["id"], pick.get("filename"))

    def wait_task(task_id: str, label: str, timeout_s: int = 900) -> dict:
        print(label, "task_id=", task_id, flush=True)
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            t = client.get(f"/api/tasks/{task_id}", headers=headers).json()
            status = t.get("status")
            if status == "completed":
                return t
            if status == "failed":
                msg = t.get("error_message") or (t.get("logs") or [""])[-1]
                raise RuntimeError(f"task failed: {msg}")
            time.sleep(2)
        raise TimeoutError("task timeout")

    def submit() -> dict:
        payload = {
            "model_family": "CropClassification",
            "model_version_id": "unet-crop-v1",
            "dataset_id": pick["id"],
            "task_type": "作物分类",
            "params": {
                "device_preference": "auto",
                "epochs": 1,
                "batch_size": 4,
                "inference_patch_size": 256,
                "inference_patch_stride": 128,
                "inference_tta_flips": False,
            },
        }
        resp = client.post("/api/tasks", headers=headers, json=payload)
        if resp.status_code != 200:
            raise RuntimeError(f"create_task {resp.status_code}: {resp.text}")
        return resp.json()

    def summarize(task: dict, title: str) -> None:
        result = task.get("result") or {}
        oa = miou = None
        for m in result.get("metrics") or []:
            if m.get("label") == "推理OA":
                oa = m.get("value")
            if m.get("label") == "推理mIoU":
                miou = m.get("value")
        tab = result.get("classification_metrics_table") or {}
        print(f"\n--- {title} ---")
        print("headline:", result.get("headline"))
        print("metrics 推理OA:", oa, "推理mIoU:", miou)
        print("table overall_accuracy:", tab.get("overall_accuracy"))

    t1 = wait_task(submit()["id"], "第一次任务")
    summarize(t1, "第一次输出")
    t2 = wait_task(submit()["id"], "第二次任务")
    summarize(t2, "第二次输出")

    oa1 = (t1.get("result") or {}).get("classification_metrics_table", {}).get("overall_accuracy")
    oa2 = (t2.get("result") or {}).get("classification_metrics_table", {}).get("overall_accuracy")
    print("\n对比: 两次 table overall_accuracy =", oa1, "vs", oa2)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
