from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import h5py
import numpy as np
import tifffile

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.core.store import JsonStore
from app.services.remote_sensing_tasks import compute_vegetation_indices, select_crop_input_bands, train_crop_unet
from app.services.task_engine import TaskEngine


class RemoteSensingWorkflowTests(unittest.TestCase):
    def test_train_crop_unet_outputs_validation_split_and_metrics(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_root = Path(temp_dir)
            image_path = temp_root / "train_image.tif"
            label_path = temp_root / "train_label.tif"
            output_dir = temp_root / "training"

            yy, xx = np.indices((64, 64))
            image = np.stack(
                [
                    (xx * 7) % 255,
                    (yy * 5) % 255,
                    ((xx + yy) * 3) % 255,
                    ((xx * 2) + yy) % 255,
                ],
                axis=-1,
            ).astype(np.uint16)
            label = np.zeros((64, 64), dtype=np.uint8)
            label[:32, :32] = 1
            label[:32, 32:] = 2
            label[32:, :] = 3

            tifffile.imwrite(image_path, image)
            tifffile.imwrite(label_path, label)

            artifacts = train_crop_unet(
                image_path,
                label_path,
                output_dir,
                device="cpu",
                epochs=2,
                batch_size=2,
                patch_size=32,
            )

            self.assertTrue(artifacts.checkpoint_path.exists())
            self.assertTrue(artifacts.config_path.exists())
            self.assertTrue(artifacts.loss_curve_path.exists())
            self.assertTrue(artifacts.summary_path.exists())

            summary = json.loads(artifacts.summary_path.read_text(encoding="utf-8"))
            self.assertGreater(summary["samples"], 0)
            self.assertGreater(summary["train_samples"], 0)
            self.assertGreater(summary["val_samples"], 0)
            self.assertGreater(summary["best_epoch"], 0)
            self.assertFalse(np.isnan(summary["best_validation"]["loss"]))
            self.assertIn("overall_accuracy", summary["best_validation"])
            self.assertIn("mIoU", summary["best_validation"])

            curve_text = artifacts.loss_curve_path.read_text(encoding="utf-8")
            self.assertIn("train_loss", curve_text)
            self.assertIn("val_loss", curve_text)
            self.assertIn("val_mIoU", curve_text)

    def test_train_crop_unet_filters_background_only_patches(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_root = Path(temp_dir)
            image_path = temp_root / "sparse_train_image.tif"
            label_path = temp_root / "sparse_train_label.tif"
            output_dir = temp_root / "sparse_training"

            yy, xx = np.indices((96, 96))
            image = np.stack(
                [
                    (xx * 9) % 255,
                    (yy * 11) % 255,
                    ((xx + yy) * 5) % 255,
                    ((xx * 3) + yy) % 255,
                ],
                axis=-1,
            ).astype(np.uint16)
            label = np.zeros((96, 96), dtype=np.uint8)
            label[16:48, 16:48] = 1
            label[48:80, 16:48] = 2
            label[16:48, 48:80] = 3

            tifffile.imwrite(image_path, image)
            tifffile.imwrite(label_path, label)

            artifacts = train_crop_unet(
                image_path,
                label_path,
                output_dir,
                device="cpu",
                epochs=1,
                batch_size=2,
                patch_size=32,
                epoch_samples=16,
            )

            summary = json.loads(artifacts.summary_path.read_text(encoding="utf-8"))
            self.assertGreater(summary["total_windows"], summary["samples"])
            self.assertGreater(summary["positive_windows"], 0)
            self.assertGreater(summary["filtered_empty_patches"], 0)
            self.assertGreater(summary["candidate_windows"], 0)
            self.assertGreater(summary["foreground_patch_threshold"], 0)

    def test_select_crop_input_bands_supports_sentinel_ten_band_input(self) -> None:
        raster = np.stack([np.full((4, 4), fill_value=index, dtype=np.float32) for index in range(10)], axis=0)

        selected = select_crop_input_bands(raster)

        self.assertEqual(selected.shape, (4, 4, 4))
        self.assertTrue(np.all(selected[0] == 1))
        self.assertTrue(np.all(selected[1] == 2))
        self.assertTrue(np.all(selected[2] == 3))
        self.assertTrue(np.all(selected[3] == 7))

    def test_compute_vegetation_indices_normalizes_scaled_reflectance_for_evi(self) -> None:
        reflectance = np.array(
            [
                [[0.10, 0.12], [0.08, 0.09]],  # blue
                [[0.15, 0.16], [0.12, 0.11]],  # green
                [[0.20, 0.22], [0.18, 0.17]],  # red
                [[0.45, 0.48], [0.42, 0.40]],  # nir
            ],
            dtype=np.float32,
        )
        scaled = (reflectance * 10000).astype(np.int16)

        result = compute_vegetation_indices(scaled)

        expected_ndvi = (reflectance[3] - reflectance[2]) / (reflectance[3] + reflectance[2])
        expected_evi = 2.5 * (reflectance[3] - reflectance[2]) / (
            reflectance[3] + 6 * reflectance[2] - 7.5 * reflectance[0] + 1
        )
        np.testing.assert_allclose(result["NDVI"], expected_ndvi.astype(np.float32), atol=1e-4)
        np.testing.assert_allclose(result["EVI"], expected_evi.astype(np.float32), atol=1e-4)

    def test_compute_vegetation_indices_clips_extreme_outliers_to_display_range(self) -> None:
        raster = np.array(
            [
                [[0.70, 0.10], [0.12, 0.09]],  # blue
                [[0.20, 0.20], [0.20, 0.20]],  # green
                [[0.10, 0.60], [0.18, 0.17]],  # red
                [[0.80, 0.05], [0.42, 0.40]],  # nir
            ],
            dtype=np.float32,
        )

        result = compute_vegetation_indices(raster)

        self.assertGreaterEqual(float(np.nanmin(result["NDVI"])), -1.0)
        self.assertLessEqual(float(np.nanmax(result["NDVI"])), 1.0)
        self.assertGreaterEqual(float(np.nanmin(result["EVI"])), -0.5)
        self.assertLessEqual(float(np.nanmax(result["EVI"])), 2.5)

    def test_date_series_builds_interval_sequence(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_root = Path(temp_dir)
            store = JsonStore(temp_root / "state.json", temp_root / "users.json", temp_root / "uploads")
            engine = TaskEngine(store)

            labels = engine._date_series("2019-02-08", "2019-02-20", 5)

            self.assertEqual(labels, ["2019-02-08", "2019-02-13", "2019-02-18", "2019-02-20"])

    def test_create_derived_upload_records_dataset_for_index_modules(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_root = Path(temp_dir)
            upload_dir = temp_root / "uploads"
            upload_dir.mkdir(parents=True, exist_ok=True)
            store = JsonStore(temp_root / "state.json", temp_root / "users.json", upload_dir)
            task = store.create_task(
                {
                    "model_family": "AnytimeFormer",
                    "task_type": "影像补全",
                    "dataset_id": "upload-s2-demo",
                    "model_version_id": "anytimeformer-v1-stable",
                    "params": {},
                },
                owner_username="analyst",
            )
            engine = TaskEngine(store)
            tif_path = upload_dir / "derived.tif"
            tifffile.imwrite(tif_path, np.ones((8, 8, 4), dtype=np.uint16))

            record = engine._create_derived_upload(
                task,
                file_path=tif_path,
                filename="derived_completion_result.tif",
                summary="来源于影像补全结果",
                compatible_modules=["植被覆盖指数", "盐碱地指数"],
            )

            self.assertEqual(record["upload_type"], "derived_raster")
            self.assertIn("植被覆盖指数", record["metadata"]["compatible_modules"])
            self.assertEqual(record["metadata"]["source_task_id"], task["id"])

    def test_crop_classification_resolves_directory_raster_input(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_root = Path(temp_dir)
            store = JsonStore(temp_root / "state.json", temp_root / "users.json", temp_root / "uploads")
            engine = TaskEngine(store)

            result_dir = temp_root / "derived_result"
            reconstructed_tif = result_dir / "inference" / "40%" / "reconstructed_images" / "S2_L2A_20190208.tif"
            imputed_tif = result_dir / "inference" / "40%" / "imputed_images" / "S2_L2A_20190208.tif"
            reconstructed_tif.parent.mkdir(parents=True, exist_ok=True)
            imputed_tif.parent.mkdir(parents=True, exist_ok=True)
            tifffile.imwrite(reconstructed_tif, np.ones((8, 8, 4), dtype=np.uint16))
            tifffile.imwrite(imputed_tif, np.zeros((8, 8, 4), dtype=np.uint16))

            resolved = engine._resolve_crop_input_raster(
                {"file_path": str(result_dir), "upload_type": "derived_raster"}
            )

            self.assertEqual(resolved, reconstructed_tif)

    def test_crop_classification_reuses_registered_model_without_retraining(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_root = Path(temp_dir)
            store = JsonStore(temp_root / "state.json", temp_root / "users.json", temp_root / "uploads")
            engine = TaskEngine(store)

            input_image = temp_root / "scene.tif"
            label_path = temp_root / "label.tif"
            tifffile.imwrite(input_image, np.zeros((8, 8, 4), dtype=np.uint16))
            tifffile.imwrite(label_path, np.zeros((8, 8), dtype=np.uint8))

            registered_root = temp_root / "registered_model"
            registered_root.mkdir(parents=True, exist_ok=True)
            checkpoint_path = registered_root / "best_crop_unet.pt"
            config_path = registered_root / "train_config.json"
            curve_path = registered_root / "training_curve.csv"
            summary_path = registered_root / "training_summary.json"
            checkpoint_path.write_bytes(b"checkpoint")
            config_path.write_text("{}", encoding="utf-8")
            curve_path.write_text("epoch,train_loss,val_loss,val_mIoU\n1,0.1,0.1,0.5\n", encoding="utf-8")
            summary_path.write_text(
                json.dumps(
                    {
                        "image_path": str(input_image),
                        "label_path": str(label_path),
                        "train_samples": 5460,
                        "val_samples": 1365,
                        "best_epoch": 25,
                        "completed_epochs": 33,
                        "foreground_patch_threshold": 0.02,
                        "sampler_strategy": "uniform",
                        "loss": {"name": "cross_entropy"},
                        "augmentation": {"enabled": False},
                        "best_validation": {"overall_accuracy": 0.8654, "mIoU": 0.5044},
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

            registered_model = {
                "checkpoint_path": str(checkpoint_path),
                "config_path": str(config_path),
                "loss_curve_path": str(curve_path),
                "training_summary_path": str(summary_path),
            }

            def _fake_infer(
                checkpoint_path_arg: Path,
                image_path_arg: Path,
                output_dir_arg: Path,
                *,
                device: str = "cpu",
                patch_size: int = 256,
            ) -> dict[str, Path]:
                self.assertEqual(checkpoint_path_arg, checkpoint_path)
                self.assertEqual(image_path_arg, input_image)
                output_dir_arg.mkdir(parents=True, exist_ok=True)
                prediction_path = output_dir_arg / "classification_map.tif"
                visualization_path = output_dir_arg / "classification_visualization.png"
                overlay_path = output_dir_arg / "classification_overlay.png"
                source_preview_path = output_dir_arg / "source_preview.png"
                tifffile.imwrite(prediction_path, np.zeros((8, 8), dtype=np.uint8))
                visualization_path.write_bytes(b"png")
                overlay_path.write_bytes(b"png")
                source_preview_path.write_bytes(b"png")
                return {
                    "classification_map": prediction_path,
                    "visualization": visualization_path,
                    "overlay": overlay_path,
                    "source_preview": source_preview_path,
                }

            task = {
                "id": "task-crop-infer",
                "dataset_id": "upload-demo",
                "params": {"device_preference": "auto", "execution_mode": "registered_inference"},
            }
            upload = {"file_path": str(input_image), "upload_type": "raster_scene"}

            with patch.object(engine, "_resolve_registered_crop_model", return_value=registered_model):
                with patch("app.services.task_engine.train_crop_unet") as train_mock:
                    with patch("app.services.task_engine.infer_crop_unet", side_effect=_fake_infer):
                        result = engine._run_crop_classification_task(task, upload)

            self.assertTrue(result.ok)
            self.assertEqual(result.artifacts["execution_mode"], "registered_inference")
            self.assertEqual(result.artifacts["training_summary"]["best_epoch"], 25)
            train_mock.assert_not_called()

    def test_crop_classification_refresh_updates_registered_model_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_root = Path(temp_dir)
            store = JsonStore(temp_root / "state.json", temp_root / "users.json", temp_root / "uploads")
            engine = TaskEngine(store)

            input_image = temp_root / "eval_scene.tif"
            train_image = temp_root / "train_image.tif"
            train_label = temp_root / "train_label.tif"
            tifffile.imwrite(input_image, np.zeros((8, 8, 4), dtype=np.uint16))
            tifffile.imwrite(train_image, np.zeros((8, 8, 4), dtype=np.uint16))
            tifffile.imwrite(train_label, np.zeros((8, 8), dtype=np.uint8))

            task = {
                "id": "task-refresh-crop-model",
                "dataset_id": "upload-crop-demo",
                "params": {
                    "device_preference": "auto",
                    "execution_mode": "train_and_infer",
                    "register_as_default_model": True,
                    "epochs": 2,
                    "batch_size": 2,
                },
            }
            upload = {"file_path": str(input_image), "upload_type": "raster_scene"}

            training_root = temp_root / "training"
            training_root.mkdir(parents=True, exist_ok=True)
            checkpoint_path = training_root / "best_crop_unet.pt"
            config_path = training_root / "train_config.json"
            curve_path = training_root / "training_curve.csv"
            summary_path = training_root / "training_summary.json"
            checkpoint_path.write_bytes(b"checkpoint")
            config_path.write_text("{}", encoding="utf-8")
            curve_path.write_text("epoch,train_loss,val_loss,val_mIoU\n1,0.1,0.1,0.5\n", encoding="utf-8")
            summary_payload = {
                "image_path": str(train_image),
                "label_path": str(train_label),
                "train_samples": 5460,
                "val_samples": 1365,
                "best_epoch": 25,
                "completed_epochs": 33,
                "foreground_patch_threshold": 0.02,
                "sampler_strategy": "uniform",
                "loss": {"name": "cross_entropy"},
                "augmentation": {"enabled": False},
                "best_validation": {
                    "overall_accuracy": 0.8654,
                    "mIoU": 0.5044,
                    "class_iou": {"background": 0.9964, "soybean": 0.2253, "rice": 0.8658, "corn": 0.4222},
                    "confusion_matrix": [[1, 0, 0, 0]] * 4,
                },
            }
            summary_path.write_text(json.dumps(summary_payload, ensure_ascii=False), encoding="utf-8")

            artifacts = Mock()
            artifacts.checkpoint_path = checkpoint_path
            artifacts.config_path = config_path
            artifacts.loss_curve_path = curve_path
            artifacts.summary_path = summary_path
            artifacts.training_summary = summary_payload

            def _fake_infer(
                checkpoint_path_arg: Path,
                image_path_arg: Path,
                output_dir_arg: Path,
                *,
                device: str = "cpu",
                patch_size: int = 256,
            ) -> dict[str, Path]:
                output_dir_arg.mkdir(parents=True, exist_ok=True)
                prediction_path = output_dir_arg / "classification_map.tif"
                visualization_path = output_dir_arg / "classification_visualization.png"
                overlay_path = output_dir_arg / "classification_overlay.png"
                source_preview_path = output_dir_arg / "source_preview.png"
                tifffile.imwrite(prediction_path, np.zeros((8, 8), dtype=np.uint8))
                visualization_path.write_bytes(b"png")
                overlay_path.write_bytes(b"png")
                source_preview_path.write_bytes(b"png")
                return {
                    "classification_map": prediction_path,
                    "visualization": visualization_path,
                    "overlay": overlay_path,
                    "source_preview": source_preview_path,
                }

            manifest_path = temp_root / "default_model.json"
            runtime_dir = temp_root / "runtime_assets"
            with patch("app.services.task_engine.CROP_MODEL_MANIFEST_PATH", manifest_path):
                with patch("app.services.task_engine.CROP_RUNTIME_ASSETS_DIR", runtime_dir):
                    with patch.object(engine, "_find_training_assets", return_value=(train_image, train_label)):
                        with patch.object(engine, "_log"):
                            with patch("app.services.task_engine.train_crop_unet", return_value=artifacts):
                                with patch("app.services.task_engine.infer_crop_unet", side_effect=_fake_infer):
                                    result = engine._run_crop_classification_task(task, upload)

            self.assertTrue(result.ok)
            self.assertTrue(manifest_path.exists())
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(manifest["reference_task_id"], task["id"])
            self.assertEqual(manifest["source_type"], "refresh_task")
            self.assertEqual(manifest["checkpoint_path"], str(checkpoint_path))
            self.assertEqual(manifest["reference_metrics"]["val_mIoU"], 0.5044)

    def test_raster_scene_validation_reads_tif_without_name_error(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_root = Path(temp_dir)
            store = JsonStore(temp_root / "state.json", temp_root / "users.json", temp_root / "uploads")
            tif_path = temp_root / "scene.tif"
            tifffile.imwrite(tif_path, np.zeros((8, 8, 4), dtype=np.uint16))

            status, validation = store._build_upload_validation(tif_path.name, "raster_scene", str(tif_path))

            self.assertEqual(status, "ready")
            self.assertNotIn("name 'tifffile' is not defined", validation["bands"])
            self.assertIn("shape", validation["bands"])

    def test_archive_output_avoids_writing_zip_into_source_directory(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_root = Path(temp_dir)
            store = JsonStore(temp_root / "state.json", temp_root / "users.json", temp_root / "uploads")
            engine = TaskEngine(store)
            result_root = temp_root / "result"
            result_root.mkdir(parents=True, exist_ok=True)
            (result_root / "sample.txt").write_text("ok", encoding="utf-8")

            archive = engine._archive_output(result_root, result_root)

            self.assertIsNotNone(archive)
            assert archive is not None
            self.assertTrue(archive.exists())
            self.assertEqual(archive.parent, result_root)
            self.assertEqual(archive.name, "result_bundle.zip")

    def test_bootstrap_demo_uploads_registers_597_crop_demo_raster(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_root = Path(temp_dir)
            upload_dir = temp_root / "uploads"
            upload_dir.mkdir(parents=True, exist_ok=True)
            store = JsonStore(temp_root / "state.json", temp_root / "users.json", upload_dir)
            engine = TaskEngine(store)

            hdf_path = temp_root / "demo.h5"
            with h5py.File(hdf_path, "w") as hf:
                hf.create_dataset("data/X", data=np.zeros((2, 8, 8), dtype=np.float32))
                hf.create_dataset("data/date", data=np.array([b"2019-02-08", b"2019-02-13"]))
                hf.create_dataset("mask/indicating_mask_40%", data=np.zeros((8, 8), dtype=np.uint8))

            ref_tif = temp_root / "ref.tif"
            tifffile.imwrite(ref_tif, np.zeros((8, 8, 4), dtype=np.uint16))
            engine.anytimeformer = Mock()
            engine.anytimeformer.prepare_demo_assets.return_value = {"hdf": hdf_path, "ref_tif": ref_tif}
            engine._find_external_validation_sample = Mock(return_value=None)

            zhaoyuan_image = temp_root / "与标签对应的影像-2019.tif"
            zhaoyuan_label = temp_root / "大豆玉米水稻_标签.tif"
            gee_boundary = temp_root / "Export_Output.shp"
            gee_raster = temp_root / "s2_597_20190922_rgbn_bbox.tif"
            tifffile.imwrite(zhaoyuan_image, np.zeros((8, 8, 4), dtype=np.uint16))
            tifffile.imwrite(zhaoyuan_label, np.zeros((8, 8), dtype=np.uint8))
            tifffile.imwrite(gee_raster, np.zeros((8, 8, 4), dtype=np.uint16))
            gee_boundary.write_text("shape", encoding="utf-8")

            lookup = {
                "与标签对应的影像-2019.tif": zhaoyuan_image,
                "大豆玉米水稻_标签.tif": zhaoyuan_label,
                "Export_Output.shp": gee_boundary,
                "s2_597_20190922_rgbn_bbox.tif": gee_raster,
                "s2_597_20190922_rgbn.tif": None,
                "sen2naip_hr.tif": None,
            }
            engine._find_customer_data_file = Mock(side_effect=lambda filename: lookup.get(filename))

            engine.bootstrap_demo_uploads()

            shared_crop = store.get_upload("upload-online-naip-hr")
            gee_upload = store.get_upload("upload-597-gee-image")
            labeled_eval = store.get_upload("upload-zhaoyuan-crop-eval")
            assert shared_crop is not None
            assert gee_upload is not None
            assert labeled_eval is not None
            self.assertEqual(shared_crop["filename"], gee_raster.name)
            self.assertEqual(shared_crop["file_path"], str(gee_raster.resolve()))
            self.assertEqual(gee_upload["file_path"], str(gee_raster.resolve()))
            self.assertEqual(gee_upload["metadata"]["source_kind"], "customer_gee_scene")
            self.assertEqual(labeled_eval["file_path"], str(zhaoyuan_image.resolve()))
            self.assertEqual(labeled_eval["metadata"]["source_kind"], "crop_eval_with_label")
            self.assertTrue(labeled_eval["metadata"]["label_available"])

    def test_index_task_outputs_time_slices_and_queryable_matrices(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_root = Path(temp_dir)
            upload_dir = temp_root / "uploads"
            upload_dir.mkdir(parents=True, exist_ok=True)
            results_dir = temp_root / "results"
            tif_dir = temp_root / "series"
            tif_dir.mkdir(parents=True, exist_ok=True)

            for date_text, offset in (("20190101", 10), ("20190105", 20)):
                yy, xx = np.indices((20, 20))
                raster = np.stack(
                    [
                        (xx + offset) % 255,
                        (yy + offset * 2) % 255,
                        ((xx + yy) + offset * 3) % 255,
                        ((xx * 2 + yy) + offset * 4) % 255,
                    ],
                    axis=-1,
                ).astype(np.uint16)
                tifffile.imwrite(tif_dir / f"scene_{date_text}.tif", raster)

            store = JsonStore(temp_root / "state.json", temp_root / "users.json", upload_dir)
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

            with patch("app.services.task_engine.RESULTS_DIR", results_dir):
                engine = TaskEngine(store)
                runner_result = engine._run_index_task(
                    task,
                    {"file_path": str(tif_dir), "upload_type": "derived_raster"},
                    "VegetationIndex",
                )

                self.assertTrue(runner_result.ok)
                self.assertEqual(len(runner_result.artifacts["time_slices"]), 2)
                self.assertIn("chart", runner_result.artifacts)
                self.assertTrue((results_dir / "vegetationindex" / task["id"] / "ndvi_2019-01-01.npy").exists())
                self.assertTrue((results_dir / "vegetationindex" / task["id"] / "evi_2019-01-01.npy").exists())
                self.assertLessEqual(runner_result.artifacts["value_ranges"]["NDVI"][0], runner_result.artifacts["value_ranges"]["NDVI"][1])
                self.assertGreaterEqual(runner_result.artifacts["value_ranges"]["NDVI"][0], -1.0)
                self.assertLessEqual(runner_result.artifacts["value_ranges"]["NDVI"][1], 1.0)
                self.assertGreaterEqual(runner_result.artifacts["value_ranges"]["EVI"][0], -0.5)
                self.assertLessEqual(runner_result.artifacts["value_ranges"]["EVI"][1], 2.5)

                completed_task = {
                    **task,
                    "status": "completed",
                    "result": {"time_slices": runner_result.artifacts["time_slices"]},
                }
                query = engine.query_index_pixel(
                    completed_task,
                    time_label="2019-01-01",
                    x=3,
                    y=4,
                    window_radius=1,
                )

                self.assertEqual(query["time_label"], "2019-01-01")
                self.assertEqual(query["x"], 3)
                self.assertEqual(query["y"], 4)
                self.assertIn("NDVI", query["values"])
                self.assertIn("EVI", query["values"])
                self.assertEqual(query["window"]["columns"], [2, 3, 4])
                self.assertEqual(query["window"]["rows"], [3, 4, 5])
                self.assertEqual(len(query["window"]["indices"]["NDVI"]), 3)


if __name__ == "__main__":
    unittest.main()
