from __future__ import annotations

import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import tifffile
from fastapi.testclient import TestClient

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.core.store import JsonStore
from app.main import create_app


class MainAppTests(unittest.TestCase):
    def _auth_header(self, store: JsonStore, username: str) -> dict[str, str]:
        token = store.create_session(username)
        return {"Authorization": f"Bearer {token}"}

    def test_create_app_serves_frontend_dist_files_and_spa_routes(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_root = Path(temp_dir)
            frontend_dist = temp_root / "frontend" / "dist"
            assets_dir = frontend_dist / "assets"
            results_dir = temp_root / "results"
            upload_dir = temp_root / "uploads"
            data_dir = temp_root / "data"

            assets_dir.mkdir(parents=True, exist_ok=True)
            results_dir.mkdir(parents=True, exist_ok=True)
            frontend_dist.joinpath("index.html").write_text("<html><body>agritwin-web</body></html>", encoding="utf-8")
            assets_dir.joinpath("app.js").write_text("console.log('agritwin');", encoding="utf-8")

            store = JsonStore(data_dir / "state.json", data_dir / "users.json", upload_dir)
            engine = Mock()

            app = create_app(
                store=store,
                engine=engine,
                data_dir=data_dir,
                upload_dir=upload_dir,
                results_dir=results_dir,
                frontend_dist=frontend_dist,
            )
            client = TestClient(app)

            root_response = client.get("/")
            route_response = client.get("/dashboard")
            asset_response = client.get("/assets/app.js")

            self.assertEqual(root_response.status_code, 200)
            self.assertIn("agritwin-web", root_response.text)
            self.assertEqual(route_response.status_code, 200)
            self.assertIn("agritwin-web", route_response.text)
            self.assertEqual(asset_response.status_code, 200)
            self.assertIn("console.log('agritwin');", asset_response.text)
            engine.bootstrap_demo_uploads.assert_called_once()

    def test_health_endpoint_reports_frontend_and_storage_status(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_root = Path(temp_dir)
            frontend_dist = temp_root / "frontend" / "dist"
            results_dir = temp_root / "results"
            upload_dir = temp_root / "uploads"
            data_dir = temp_root / "data"

            frontend_dist.mkdir(parents=True, exist_ok=True)
            results_dir.mkdir(parents=True, exist_ok=True)
            frontend_dist.joinpath("index.html").write_text("<html><body>ok</body></html>", encoding="utf-8")

            store = JsonStore(data_dir / "state.json", data_dir / "users.json", upload_dir)
            engine = Mock()
            engine.anytimeformer.runtime_probe.return_value = {"ready": True, "device": "cpu"}

            app = create_app(
                store=store,
                engine=engine,
                data_dir=data_dir,
                upload_dir=upload_dir,
                results_dir=results_dir,
                frontend_dist=frontend_dist,
            )
            client = TestClient(app)
            headers = self._auth_header(store, "admin")

            response = client.get("/api/health", headers=headers)

            self.assertEqual(response.status_code, 200)
            payload = response.json()
            self.assertEqual(payload["status"], "ok")
            self.assertTrue(payload["frontend"]["index_ready"])
            self.assertTrue(payload["storage"]["upload_dir_exists"])
            self.assertTrue(payload["storage"]["results_dir_exists"])
            self.assertTrue(payload["models"]["AnytimeFormer"]["ready"])
            self.assertNotIn("AgriFM", payload["models"])

    def test_register_creates_user_and_non_admin_cannot_access_admin_endpoints(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_root = Path(temp_dir)
            frontend_dist = temp_root / "frontend" / "dist"
            results_dir = temp_root / "results"
            upload_dir = temp_root / "uploads"
            data_dir = temp_root / "data"

            frontend_dist.mkdir(parents=True, exist_ok=True)
            results_dir.mkdir(parents=True, exist_ok=True)
            frontend_dist.joinpath("index.html").write_text("<html><body>ok</body></html>", encoding="utf-8")

            store = JsonStore(data_dir / "state.json", data_dir / "users.json", upload_dir)
            engine = Mock()
            engine.anytimeformer.runtime_probe.return_value = {"ready": True, "device": "cpu"}

            app = create_app(
                store=store,
                engine=engine,
                data_dir=data_dir,
                upload_dir=upload_dir,
                results_dir=results_dir,
                frontend_dist=frontend_dist,
            )
            client = TestClient(app)

            response = client.post(
                "/api/auth/register",
                json={"username": "tester01", "password": "secret01", "display_name": "测试用户"},
            )

            self.assertEqual(response.status_code, 200)
            payload = response.json()
            self.assertEqual(payload["user"]["role"], "user")
            user_headers = {"Authorization": f"Bearer {payload['token']}"}

            denied = client.get("/api/health", headers=user_headers)
            self.assertEqual(denied.status_code, 403)

    def test_user_only_sees_owned_tasks_and_shared_uploads(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_root = Path(temp_dir)
            frontend_dist = temp_root / "frontend" / "dist"
            results_dir = temp_root / "results"
            upload_dir = temp_root / "uploads"
            data_dir = temp_root / "data"

            frontend_dist.mkdir(parents=True, exist_ok=True)
            results_dir.mkdir(parents=True, exist_ok=True)
            upload_dir.mkdir(parents=True, exist_ok=True)
            frontend_dist.joinpath("index.html").write_text("<html><body>ok</body></html>", encoding="utf-8")

            shared_file = upload_dir / "shared-demo.h5"
            private_file = upload_dir / "private-demo.h5"
            shared_file.write_bytes(b"demo")
            private_file.write_bytes(b"demo")

            store = JsonStore(data_dir / "state.json", data_dir / "users.json", upload_dir)
            store.ensure_upload_record("upload-s2-demo", "shared-demo.zip", "sentinel_timeseries", str(shared_file), visibility="shared")
            store.add_upload_record("private-demo.tif", "raster_scene", 1, str(private_file), owner_username="admin")
            store.create_task(
                {
                    "model_family": "CropClassification",
                    "task_type": "作物分类",
                    "dataset_id": "upload-s2-demo",
                    "model_version_id": "crop-unet-v1",
                    "params": {},
                },
                owner_username="admin",
            )
            store.create_task(
                {
                    "model_family": "AnytimeFormer",
                    "task_type": "时序重建",
                    "dataset_id": "upload-s2-demo",
                    "model_version_id": "anytimeformer-v1-stable",
                    "params": {"start_date": "2019-02-08", "end_date": "2019-12-20", "interval_days": 5},
                },
                owner_username="analyst",
            )

            engine = Mock()
            app = create_app(
                store=store,
                engine=engine,
                data_dir=data_dir,
                upload_dir=upload_dir,
                results_dir=results_dir,
                frontend_dist=frontend_dist,
            )
            client = TestClient(app)
            headers = self._auth_header(store, "analyst")

            tasks_response = client.get("/api/tasks", headers=headers)
            uploads_response = client.get("/api/uploads", headers=headers)

            self.assertEqual(tasks_response.status_code, 200)
            self.assertEqual(len(tasks_response.json()), 1)
            self.assertEqual(tasks_response.json()[0]["owner_username"], "analyst")
            self.assertEqual(uploads_response.status_code, 200)
            self.assertEqual(len(uploads_response.json()), 1)
            self.assertEqual(uploads_response.json()[0]["visibility"], "shared")

    def test_models_endpoint_excludes_agrifm_and_rejects_legacy_task_family(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_root = Path(temp_dir)
            frontend_dist = temp_root / "frontend" / "dist"
            results_dir = temp_root / "results"
            upload_dir = temp_root / "uploads"
            data_dir = temp_root / "data"

            frontend_dist.mkdir(parents=True, exist_ok=True)
            results_dir.mkdir(parents=True, exist_ok=True)
            upload_dir.mkdir(parents=True, exist_ok=True)
            frontend_dist.joinpath("index.html").write_text("<html><body>ok</body></html>", encoding="utf-8")

            source_file = upload_dir / "demo.zip"
            source_file.write_bytes(b"demo")

            store = JsonStore(data_dir / "state.json", data_dir / "users.json", upload_dir)
            store.ensure_upload_record("upload-s2-demo", "demo.zip", "sentinel_timeseries", str(source_file), visibility="shared")
            engine = Mock()
            app = create_app(
                store=store,
                engine=engine,
                data_dir=data_dir,
                upload_dir=upload_dir,
                results_dir=results_dir,
                frontend_dist=frontend_dist,
            )
            client = TestClient(app)
            headers = self._auth_header(store, "analyst")

            models_response = client.get("/api/models", headers=headers)
            self.assertEqual(models_response.status_code, 200)
            families = {item["family"] for item in models_response.json()}
            self.assertNotIn("AgriFM", families)
            self.assertEqual(families, {"AnytimeFormer", "CropClassification", "VegetationIndex", "SalinityIndex"})

            create_response = client.post(
                "/api/tasks",
                headers=headers,
                json={
                    "model_family": "AgriFM",
                    "model_version_id": "agrifm-early-season-v1",
                    "dataset_id": "upload-s2-demo",
                    "task_type": "耕地识别",
                    "params": {},
                },
            )
            self.assertEqual(create_response.status_code, 422)

    def test_task_creation_rejects_dataset_not_registered_for_task_type(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_root = Path(temp_dir)
            frontend_dist = temp_root / "frontend" / "dist"
            results_dir = temp_root / "results"
            upload_dir = temp_root / "uploads"
            data_dir = temp_root / "data"

            frontend_dist.mkdir(parents=True, exist_ok=True)
            results_dir.mkdir(parents=True, exist_ok=True)
            upload_dir.mkdir(parents=True, exist_ok=True)
            frontend_dist.joinpath("index.html").write_text("<html><body>ok</body></html>", encoding="utf-8")

            source_file = upload_dir / "timeseries-demo.zip"
            with zipfile.ZipFile(source_file, "w") as archive:
                archive.writestr("cube/demo.h5", b"demo")
                archive.writestr("cube/reference.tif", b"demo")

            store = JsonStore(data_dir / "state.json", data_dir / "users.json", upload_dir)
            store.ensure_upload_record("upload-s2-demo", "timeseries-demo.zip", "sentinel_timeseries", str(source_file), visibility="shared")
            engine = Mock()
            app = create_app(
                store=store,
                engine=engine,
                data_dir=data_dir,
                upload_dir=upload_dir,
                results_dir=results_dir,
                frontend_dist=frontend_dist,
            )
            client = TestClient(app)
            headers = self._auth_header(store, "analyst")

            response = client.post(
                "/api/tasks",
                headers=headers,
                json={
                    "model_family": "VegetationIndex",
                    "model_version_id": "vegetation-index-v1",
                    "dataset_id": "upload-s2-demo",
                    "task_type": "植被覆盖指数",
                    "params": {},
                },
            )

            self.assertEqual(response.status_code, 400)
            self.assertEqual(response.json()["detail"], "所选数据未登记为“植被覆盖指数”可用输入")

    def test_task_creation_rejects_invalid_temporal_reconstruction_dates(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_root = Path(temp_dir)
            frontend_dist = temp_root / "frontend" / "dist"
            results_dir = temp_root / "results"
            upload_dir = temp_root / "uploads"
            data_dir = temp_root / "data"

            frontend_dist.mkdir(parents=True, exist_ok=True)
            results_dir.mkdir(parents=True, exist_ok=True)
            upload_dir.mkdir(parents=True, exist_ok=True)
            frontend_dist.joinpath("index.html").write_text("<html><body>ok</body></html>", encoding="utf-8")

            source_file = upload_dir / "timeseries-demo.zip"
            with zipfile.ZipFile(source_file, "w") as archive:
                archive.writestr("cube/demo.h5", b"demo")
                archive.writestr("cube/reference.tif", b"demo")

            store = JsonStore(data_dir / "state.json", data_dir / "users.json", upload_dir)
            store.ensure_upload_record("upload-s2-demo", "timeseries-demo.zip", "sentinel_timeseries", str(source_file), visibility="shared")
            engine = Mock()
            app = create_app(
                store=store,
                engine=engine,
                data_dir=data_dir,
                upload_dir=upload_dir,
                results_dir=results_dir,
                frontend_dist=frontend_dist,
            )
            client = TestClient(app)
            headers = self._auth_header(store, "analyst")

            response = client.post(
                "/api/tasks",
                headers=headers,
                json={
                    "model_family": "AnytimeFormer",
                    "model_version_id": "anytimeformer-v1-stable",
                    "dataset_id": "upload-s2-demo",
                    "task_type": "时序重建",
                    "params": {
                        "start_date": "2019-12-20",
                        "end_date": "2019-02-08",
                        "interval_days": 5,
                        "device_preference": "auto",
                    },
                },
            )

            self.assertEqual(response.status_code, 400)
            self.assertEqual(response.json()["detail"], "起始时间不能晚于结束时间")

    def test_task_creation_accepts_crop_inference_without_training_params(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_root = Path(temp_dir)
            frontend_dist = temp_root / "frontend" / "dist"
            results_dir = temp_root / "results"
            upload_dir = temp_root / "uploads"
            data_dir = temp_root / "data"

            frontend_dist.mkdir(parents=True, exist_ok=True)
            results_dir.mkdir(parents=True, exist_ok=True)
            upload_dir.mkdir(parents=True, exist_ok=True)
            frontend_dist.joinpath("index.html").write_text("<html><body>ok</body></html>", encoding="utf-8")

            source_file = upload_dir / "crop-scene.zip"
            with zipfile.ZipFile(source_file, "w") as archive:
                archive.writestr("scene/source.tif", b"demo")

            store = JsonStore(data_dir / "state.json", data_dir / "users.json", upload_dir)
            store.ensure_upload_record("upload-crop-demo", "crop-scene.zip", "raster_scene", str(source_file), visibility="shared")
            engine = Mock()
            app = create_app(
                store=store,
                engine=engine,
                data_dir=data_dir,
                upload_dir=upload_dir,
                results_dir=results_dir,
                frontend_dist=frontend_dist,
            )
            client = TestClient(app)
            headers = self._auth_header(store, "analyst")

            response = client.post(
                "/api/tasks",
                headers=headers,
                json={
                    "model_family": "CropClassification",
                    "model_version_id": "unet-crop-v1",
                    "dataset_id": "upload-crop-demo",
                    "task_type": "作物分类",
                    "params": {},
                },
            )

            self.assertEqual(response.status_code, 200)
            payload = response.json()
            self.assertEqual(payload["params"]["execution_mode"], "registered_inference")
            self.assertEqual(payload["params"]["device_preference"], "auto")
            self.assertEqual(payload["params"]["inference_patch_size"], 256)

    def test_public_crop_task_creation_forces_registered_inference(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_root = Path(temp_dir)
            frontend_dist = temp_root / "frontend" / "dist"
            results_dir = temp_root / "results"
            upload_dir = temp_root / "uploads"
            data_dir = temp_root / "data"

            frontend_dist.mkdir(parents=True, exist_ok=True)
            results_dir.mkdir(parents=True, exist_ok=True)
            upload_dir.mkdir(parents=True, exist_ok=True)
            frontend_dist.joinpath("index.html").write_text("<html><body>ok</body></html>", encoding="utf-8")

            source_file = upload_dir / "crop-scene.tif"
            tifffile.imwrite(source_file, np.zeros((8, 8, 4), dtype=np.uint16))

            store = JsonStore(data_dir / "state.json", data_dir / "users.json", upload_dir)
            store.ensure_upload_record("upload-crop-demo", "crop-scene.tif", "raster_scene", str(source_file), visibility="shared")
            store.update_upload(
                "upload-crop-demo",
                status="ready",
                validation={
                    "projection": "由栅格自身坐标系继承",
                    "time_window": "由栅格或派生结果决定",
                    "roi": "由输入栅格范围决定",
                    "bands": "多波段栅格，shape=(8, 8, 4)",
                },
                metadata={
                    "compatible_modules": ["作物分类"],
                    "source_kind": "uploaded",
                },
            )
            engine = Mock()
            app = create_app(
                store=store,
                engine=engine,
                data_dir=data_dir,
                upload_dir=upload_dir,
                results_dir=results_dir,
                frontend_dist=frontend_dist,
            )
            client = TestClient(app)
            headers = self._auth_header(store, "analyst")

            response = client.post(
                "/api/tasks",
                headers=headers,
                json={
                    "model_family": "CropClassification",
                    "model_version_id": "unet-crop-v1",
                    "dataset_id": "upload-crop-demo",
                    "task_type": "作物分类",
                    "params": {
                        "execution_mode": "train_and_infer",
                        "force_retrain": True,
                        "epochs": 80,
                        "batch_size": 8,
                        "device_preference": "gpu",
                    },
                },
            )

            self.assertEqual(response.status_code, 200)
            payload = response.json()
            self.assertEqual(payload["params"]["execution_mode"], "registered_inference")
            self.assertNotIn("force_retrain", payload["params"])

    def test_crop_task_creation_upgrades_legacy_single_epoch_defaults(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_root = Path(temp_dir)
            frontend_dist = temp_root / "frontend" / "dist"
            results_dir = temp_root / "results"
            upload_dir = temp_root / "uploads"
            data_dir = temp_root / "data"

            frontend_dist.mkdir(parents=True, exist_ok=True)
            results_dir.mkdir(parents=True, exist_ok=True)
            upload_dir.mkdir(parents=True, exist_ok=True)
            frontend_dist.joinpath("index.html").write_text("<html><body>ok</body></html>", encoding="utf-8")

            source_file = upload_dir / "crop-scene.tif"
            tifffile.imwrite(source_file, np.zeros((8, 8, 4), dtype=np.uint16))

            store = JsonStore(data_dir / "state.json", data_dir / "users.json", upload_dir)
            store.ensure_upload_record("upload-crop-demo", "crop-scene.tif", "raster_scene", str(source_file), visibility="shared")
            store.update_upload(
                "upload-crop-demo",
                status="ready",
                validation={
                    "projection": "由栅格自身坐标系继承",
                    "time_window": "由栅格或派生结果决定",
                    "roi": "由输入栅格范围决定",
                    "bands": "多波段栅格，shape=(8, 8, 4)",
                },
                metadata={
                    "compatible_modules": ["作物分类"],
                    "source_kind": "uploaded",
                },
            )
            engine = Mock()
            app = create_app(
                store=store,
                engine=engine,
                data_dir=data_dir,
                upload_dir=upload_dir,
                results_dir=results_dir,
                frontend_dist=frontend_dist,
            )
            client = TestClient(app)
            headers = self._auth_header(store, "analyst")

            response = client.post(
                "/api/tasks",
                headers=headers,
                json={
                    "model_family": "CropClassification",
                    "model_version_id": "unet-crop-v1",
                    "dataset_id": "upload-crop-demo",
                    "task_type": "作物分类",
                    "params": {
                        "device_preference": "auto",
                        "epochs": 1,
                        "batch_size": 4,
                    },
                },
            )

            self.assertEqual(response.status_code, 200)
            payload = response.json()
            self.assertEqual(payload["params"]["execution_mode"], "registered_inference")
            self.assertEqual(payload["params"]["epochs"], 40)
            self.assertEqual(payload["params"]["sampler_strategy"], "uniform")
            self.assertEqual(payload["params"]["loss_name"], "cross_entropy")

    def test_admin_can_register_597_shared_raster_by_path(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_root = Path(temp_dir)
            frontend_dist = temp_root / "frontend" / "dist"
            results_dir = temp_root / "results"
            upload_dir = temp_root / "uploads"
            data_dir = temp_root / "data"

            frontend_dist.mkdir(parents=True, exist_ok=True)
            results_dir.mkdir(parents=True, exist_ok=True)
            upload_dir.mkdir(parents=True, exist_ok=True)
            frontend_dist.joinpath("index.html").write_text("<html><body>ok</body></html>", encoding="utf-8")

            raster_path = temp_root / "s2_597_20190922_rgbn_bbox.tif"
            tifffile.imwrite(raster_path, np.zeros((8, 8, 4), dtype=np.uint16))

            store = JsonStore(data_dir / "state.json", data_dir / "users.json", upload_dir)
            engine = Mock()
            engine.register_597_shared_dataset.return_value = {
                "registered_path": str(raster_path),
                "uploads": [
                    {"id": "upload-online-naip-hr", "file_path": str(raster_path)},
                    {"id": "upload-597-gee-image", "file_path": str(raster_path)},
                ],
            }
            app = create_app(
                store=store,
                engine=engine,
                data_dir=data_dir,
                upload_dir=upload_dir,
                results_dir=results_dir,
                frontend_dist=frontend_dist,
            )
            client = TestClient(app)
            headers = self._auth_header(store, "admin")

            response = client.post(
                "/api/system/crop-inputs/register-597",
                headers=headers,
                json={"raster_path": str(raster_path)},
            )

            self.assertEqual(response.status_code, 200)
            payload = response.json()
            self.assertEqual(payload["registered_path"], str(raster_path))
            engine.register_597_shared_dataset.assert_called_once_with(str(raster_path))

    def test_admin_refresh_crop_model_endpoint_creates_retraining_task(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_root = Path(temp_dir)
            frontend_dist = temp_root / "frontend" / "dist"
            results_dir = temp_root / "results"
            upload_dir = temp_root / "uploads"
            data_dir = temp_root / "data"

            frontend_dist.mkdir(parents=True, exist_ok=True)
            results_dir.mkdir(parents=True, exist_ok=True)
            upload_dir.mkdir(parents=True, exist_ok=True)
            frontend_dist.joinpath("index.html").write_text("<html><body>ok</body></html>", encoding="utf-8")

            source_file = upload_dir / "crop-scene.tif"
            tifffile.imwrite(source_file, np.zeros((8, 8, 4), dtype=np.uint16))

            store = JsonStore(data_dir / "state.json", data_dir / "users.json", upload_dir)
            store.ensure_upload_record("upload-crop-demo", "crop-scene.tif", "raster_scene", str(source_file), visibility="shared")
            store.update_upload(
                "upload-crop-demo",
                status="ready",
                validation={
                    "projection": "由栅格自身坐标系继承",
                    "time_window": "由栅格或派生结果决定",
                    "roi": "由输入栅格范围决定",
                    "bands": "多波段栅格，shape=(8, 8, 4)",
                },
                metadata={
                    "compatible_modules": ["作物分类"],
                    "source_kind": "crop_eval_with_label",
                    "label_available": True,
                },
            )
            engine = Mock()
            engine.crop_refresh_task_params.return_value = {
                "execution_mode": "train_and_infer",
                "register_as_default_model": True,
                "epochs": 40,
                "batch_size": 4,
                "device_preference": "auto",
            }
            app = create_app(
                store=store,
                engine=engine,
                data_dir=data_dir,
                upload_dir=upload_dir,
                results_dir=results_dir,
                frontend_dist=frontend_dist,
            )
            client = TestClient(app)
            headers = self._auth_header(store, "admin")

            response = client.post(
                "/api/system/crop-model/refresh",
                headers=headers,
                json={"dataset_id": "upload-crop-demo"},
            )

            self.assertEqual(response.status_code, 200)
            payload = response.json()
            self.assertEqual(payload["dataset_id"], "upload-crop-demo")
            self.assertEqual(payload["params"]["execution_mode"], "train_and_infer")
            self.assertTrue(payload["params"]["register_as_default_model"])
            engine.enqueue.assert_called_once_with(payload["id"])

    def test_index_query_endpoint_returns_engine_payload(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_root = Path(temp_dir)
            frontend_dist = temp_root / "frontend" / "dist"
            results_dir = temp_root / "results"
            upload_dir = temp_root / "uploads"
            data_dir = temp_root / "data"

            frontend_dist.mkdir(parents=True, exist_ok=True)
            results_dir.mkdir(parents=True, exist_ok=True)
            frontend_dist.joinpath("index.html").write_text("<html><body>ok</body></html>", encoding="utf-8")

            store = JsonStore(data_dir / "state.json", data_dir / "users.json", upload_dir)
            task = store.create_task(
                {
                    "model_family": "VegetationIndex",
                    "task_type": "植被覆盖指数",
                    "dataset_id": "upload-597-gee-image",
                    "model_version_id": "vegetation-index-v1",
                    "params": {},
                },
                owner_username="analyst",
            )
            store.update_task(task["id"], status="completed", result={"headline": "ok"})

            engine = Mock()
            engine.query_index_pixel.return_value = {
                "task_id": task["id"],
                "time_label": "2019-01-01",
                "x": 10,
                "y": 12,
                "width": 100,
                "height": 80,
                "values": {"NDVI": 0.1234, "EVI": 0.2345},
                "window": None,
            }

            app = create_app(
                store=store,
                engine=engine,
                data_dir=data_dir,
                upload_dir=upload_dir,
                results_dir=results_dir,
                frontend_dist=frontend_dist,
            )
            client = TestClient(app)
            headers = self._auth_header(store, "analyst")

            response = client.get(
                f"/api/tasks/{task['id']}/index-query",
                headers=headers,
                params={"time_label": "2019-01-01", "x": 10, "y": 12, "window_radius": 0},
            )

            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json()["values"]["NDVI"], 0.1234)
            engine.query_index_pixel.assert_called_once()


if __name__ == "__main__":
    unittest.main()
