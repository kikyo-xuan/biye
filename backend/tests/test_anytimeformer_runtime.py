from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.services.model_runtime import ANYTIMEFORMER_REQUIRED_MODULES, RealAnytimeFormerRunner, _resolve_device_request


class RealAnytimeFormerRunnerTests(unittest.TestCase):
    def test_runtime_probe_prefers_ready_dedicated_python_env(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_root = Path(temp_dir)
            runner = RealAnytimeFormerRunner()
            runner.repo_root = temp_root / "model_repos" / "AnytimeFormer"
            runner.runtime_root = temp_root / "runtime"
            runner.env_root = temp_root / "model_envs" / "anytimeformer"
            runner.saved_model = runner.repo_root / "work_dir" / "Germany" / "best_model_anytime.ckpt"
            runner.config_path = runner.repo_root / "configs" / "Germany" / "anytime" / "AnytimeFormer-Germany-40%-r8-128-wTV.yaml"

            env_python = runner.env_root / "Scripts" / "python.exe"
            env_python.parent.mkdir(parents=True, exist_ok=True)
            env_python.touch()
            runner.repo_root.mkdir(parents=True, exist_ok=True)
            runner.saved_model.parent.mkdir(parents=True, exist_ok=True)
            runner.saved_model.touch()
            runner.config_path.parent.mkdir(parents=True, exist_ok=True)
            runner.config_path.touch()

            def fake_probe(python_path: Path) -> dict[str, object]:
                if python_path == env_python:
                    return {
                        "python_path": str(env_python),
                        "python": "3.8.10",
                        "missing_modules": [],
                        "cuda_available": False,
                        "device": "cpu",
                    }
                return {
                    "python_path": str(python_path),
                    "python": "3.14.3",
                    "missing_modules": ["torch", "einops", "osgeo"],
                    "cuda_available": False,
                    "device": "cpu",
                }

            with patch.object(runner, "_probe_python", side_effect=fake_probe):
                payload = runner.runtime_probe()

            self.assertTrue(payload["ready"])
            self.assertEqual(payload["python_path"], str(env_python))
            self.assertEqual(payload["missing_modules"], [])

    def test_runtime_probe_reports_dedicated_env_when_no_candidate_is_ready(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_root = Path(temp_dir)
            runner = RealAnytimeFormerRunner()
            runner.repo_root = temp_root / "model_repos" / "AnytimeFormer"
            runner.runtime_root = temp_root / "runtime"
            runner.env_root = temp_root / "model_envs" / "anytimeformer"
            runner.saved_model = runner.repo_root / "work_dir" / "Germany" / "best_model_anytime.ckpt"
            runner.config_path = runner.repo_root / "configs" / "Germany" / "anytime" / "AnytimeFormer-Germany-40%-r8-128-wTV.yaml"

            env_python = runner.env_root / "Scripts" / "python.exe"
            env_python.parent.mkdir(parents=True, exist_ok=True)
            env_python.touch()
            runner.repo_root.mkdir(parents=True, exist_ok=True)
            runner.saved_model.parent.mkdir(parents=True, exist_ok=True)
            runner.saved_model.touch()
            runner.config_path.parent.mkdir(parents=True, exist_ok=True)
            runner.config_path.touch()

            fallback_python = Path(sys.executable)

            def fake_probe(python_path: Path) -> dict[str, object]:
                if python_path == env_python:
                    return {
                        "python_path": str(env_python),
                        "python": "3.8.10",
                        "missing_modules": ["osgeo"],
                        "cuda_available": False,
                        "device": "cpu",
                    }
                return {
                    "python_path": str(fallback_python),
                    "python": "3.14.3",
                    "missing_modules": ["torch", "osgeo"],
                    "cuda_available": False,
                    "device": "cpu",
                }

            with patch.object(runner, "_probe_python", side_effect=fake_probe):
                payload = runner.runtime_probe()

            self.assertFalse(payload["ready"])
            self.assertEqual(payload["python_path"], str(env_python))
            self.assertEqual(payload["missing_modules"], ["osgeo"])

    def test_anytimeformer_required_modules_include_tifffile(self) -> None:
        self.assertIn("tifffile", ANYTIMEFORMER_REQUIRED_MODULES)

    def test_anytimeformer_required_modules_cover_entrypoint_imports(self) -> None:
        required = {"torch", "yaml", "h5py", "einops", "numpy", "tqdm", "tifffile", "imagecodecs"}
        self.assertTrue(required.issubset(set(ANYTIMEFORMER_REQUIRED_MODULES)))

    def test_anytimeformer_runtime_modules_do_not_include_gdal(self) -> None:
        self.assertNotIn("osgeo", ANYTIMEFORMER_REQUIRED_MODULES)

    def test_resolve_device_request_falls_back_to_cpu_when_gpu_is_unavailable(self) -> None:
        payload = _resolve_device_request("gpu", cuda_available=False)

        self.assertEqual(payload["requested_device"], "gpu")
        self.assertEqual(payload["device"], "cpu")
        self.assertIn("自动回退到 CPU", payload["device_message"])

    def test_resolve_device_request_respects_manual_cpu_choice(self) -> None:
        payload = _resolve_device_request("cpu", cuda_available=True)

        self.assertEqual(payload["requested_device"], "cpu")
        self.assertEqual(payload["device"], "cpu")
        self.assertIn("强制使用 CPU", payload["device_message"])


if __name__ == "__main__":
    unittest.main()
