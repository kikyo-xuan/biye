from __future__ import annotations

import importlib
import importlib.util
import sys
import tempfile
import types
import unittest
from pathlib import Path

import numpy as np
import tifffile

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ANYTIMEFORMER_ROOT = PROJECT_ROOT / "model_repos" / "AnytimeFormer"


class AnytimeFormerRepoUtilsTests(unittest.TestCase):
    def test_model_utils_supports_tif_roundtrip_without_osgeo(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_root = Path(temp_dir)
            ref_path = temp_root / "reference.tif"
            out_path = temp_root / "output.tif"
            expected = np.arange(3 * 4 * 5, dtype=np.uint16).reshape(3, 4, 5)
            tifffile.imwrite(ref_path, expected)

            sys.path.insert(0, str(ANYTIMEFORMER_ROOT))
            try:
                fake_torch = types.ModuleType("torch")
                sys.modules.setdefault("torch", fake_torch)
                module_name = "anytimeformer_model_utils_test"
                sys.modules.pop(module_name, None)
                spec = importlib.util.spec_from_file_location(module_name, ANYTIMEFORMER_ROOT / "model" / "utils.py")
                assert spec is not None
                assert spec.loader is not None
                utils = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(utils)
                loaded = utils.imread(str(ref_path))
                utils.imsave(expected.astype(np.int16), str(out_path), dtype="int16", ref_img_path=str(ref_path))
            finally:
                sys.path = [entry for entry in sys.path if entry != str(ANYTIMEFORMER_ROOT)]
                sys.modules.pop(module_name, None)
                if sys.modules.get("torch") is fake_torch:
                    sys.modules.pop("torch", None)

            reloaded = tifffile.imread(out_path)
            np.testing.assert_array_equal(loaded, expected)
            np.testing.assert_array_equal(reloaded, expected.astype(np.int16))


if __name__ == "__main__":
    unittest.main()
