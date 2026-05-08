from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import h5py
import numpy as np
import tifffile

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.core.store import JsonStore
from app.services.model_runtime import RuntimeResult
from app.services.task_engine import TaskEngine


class AnytimeFormerTaskEngineTests(unittest.TestCase):
    def test_build_result_uses_readable_anytime_labels(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_root = Path(temp_dir)
            results_root = temp_root / "results"
            upload_dir = temp_root / "uploads"
            imputation_dir = results_root / "anytimeformer" / "task-readable-anytime" / "imputation" / "imputed_images"
            reconstruction_dir = (
                results_root / "anytimeformer" / "task-readable-anytime" / "reconstruction" / "reconstructed_images"
            )
            imputation_dir.mkdir(parents=True, exist_ok=True)
            reconstruction_dir.mkdir(parents=True, exist_ok=True)

            array = np.zeros((4, 4, 10), dtype=np.uint16)
            array[..., 2] = 2100
            array[..., 3] = 1600
            array[..., 7] = 4200
            ref_tif = temp_root / "S2_L2A_20190208.tif"
            tifffile.imwrite(ref_tif, array)
            tifffile.imwrite(imputation_dir / "demo_20190101.tif", array)
            tifffile.imwrite(reconstruction_dir / "demo_20190220.tif", array)
            hdf_path = temp_root / "demo_anytime.hdf"
            cube = np.stack([array.reshape(-1, 10), (array + 300).reshape(-1, 10)], axis=1)
            missing_mask = np.ones_like(cube, dtype=np.uint8)
            missing_mask[:4, 0, :] = 0
            with h5py.File(hdf_path, "w") as handle:
                data_group = handle.create_group("data")
                mask_group = handle.create_group("mask")
                data_group.create_dataset("X", data=cube)
                data_group.create_dataset("date", data=np.array([1, 51], dtype=np.uint16))
                mask_group.create_dataset("missing_mask_40%", data=missing_mask)
                mask_group.create_dataset("indicating_mask_40%", data=np.ones_like(cube, dtype=np.uint8))

            store = JsonStore(temp_root / "state.json", temp_root / "users.json", upload_dir)
            task = store.create_task(
                {
                    "model_family": "AnytimeFormer",
                    "task_type": "补全 + 重建",
                    "dataset_id": "upload-s2-demo",
                    "model_version_id": "anytimeformer-v1-stable",
                    "params": {
                        "target_time": "2019-02-20",
                    },
                },
                owner_username="analyst",
            )
            engine = TaskEngine(store)
            runner_result = RuntimeResult(
                True,
                "real",
                "AnytimeFormer 已按补全 + 重建模式完成推理。",
                {
                    "task_root": str(results_root / "anytimeformer" / task["id"]),
                    "output_dir": str(reconstruction_dir.parent),
                    "output_dirs": {
                        "imputation": str(imputation_dir.parent),
                        "reconstruction": str(reconstruction_dir.parent),
                    },
                    "device": "cpu",
                    "dataset_kind": "demo_structured_2019",
                    "target_time": "2019-02-20",
                    "input_hdf": str(hdf_path),
                    "input_ref_tif": str(ref_tif),
                },
            )

            with patch("app.services.task_engine.RESULTS_DIR", results_root):
                result = engine._build_result(task, runner_result)

            self.assertEqual(result["headline"], "时序补全与目标时刻重建结果已生成")
            self.assertEqual(result["task_semantics"], "completion_reconstruction")
            self.assertIn("2019-01-01", result["input_sequence"])
            self.assertIn("2019-02-20", result["input_sequence"])
            self.assertEqual(result["input_time_range"], "2019-01-01 ~ 2019-02-20")
            self.assertEqual(result["display_date"], "2019-02-20")
            self.assertEqual(result["date_source"], "metadata")
            self.assertIn("目标时刻 2019-02-20", result["output_time_label"])
            self.assertNotIn("agrifm_ready", result)
            self.assertNotIn("agrifm_ready_reason", result)
            self.assertIsNotNone(result["before_image"])
            self.assertIsNotNone(result["after_image"])
            self.assertIsNotNone(result["comparison_panel"])
            self.assertIsNotNone(result["reconstruction_image"])
            self.assertIsNotNone(result["reference_image"])
            self.assertEqual(result["chart"]["title"], "重建时序曲线")
            self.assertEqual(result["chart"]["subtitle"], "按时间统计的全图平均反射率与 NDVI")

    def test_finalize_failure_logs_missing_module_names(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_root = Path(temp_dir)
            results_root = temp_root / "results"
            upload_dir = temp_root / "uploads"
            store = JsonStore(temp_root / "state.json", temp_root / "users.json", upload_dir)
            task = store.create_task(
                {
                    "model_family": "AnytimeFormer",
                    "task_type": "任意时刻重建",
                    "dataset_id": "upload-s2-demo",
                    "model_version_id": "anytimeformer-v1-stable",
                    "params": {},
                },
                owner_username="analyst",
            )
            engine = TaskEngine(store)
            runner_result = RuntimeResult(
                False,
                "missing_dependency",
                "AnytimeFormer 运行环境缺少依赖。",
                {
                    "missing_modules": ["torch", "einops", "osgeo"],
                    "python_path": r"L:\demo\backend\model_envs\anytimeformer\Scripts\python.exe",
                },
            )

            with patch("app.services.task_engine.RESULTS_DIR", results_root):
                engine._finalize_failure(task["id"], runner_result)

            updated = store.get_task(task["id"])
            assert updated is not None

            self.assertTrue(any("AnytimeFormer 运行环境缺少依赖。" in line for line in updated["logs"]))
            self.assertTrue(any("缺少依赖: torch, einops, osgeo" in line for line in updated["logs"]))
            self.assertTrue(any("解释器路径: L:\\demo\\backend\\model_envs\\anytimeformer\\Scripts\\python.exe" in line for line in updated["logs"]))


if __name__ == "__main__":
    unittest.main()
