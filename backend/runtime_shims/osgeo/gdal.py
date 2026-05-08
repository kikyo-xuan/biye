from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import tifffile

GDT_Byte = 1
GDT_UInt16 = 2
GDT_Int16 = 3
GDT_Float32 = 4


def _dtype_to_gdal(dtype: np.dtype) -> int:
    if np.issubdtype(dtype, np.uint8):
        return GDT_Byte
    if np.issubdtype(dtype, np.uint16):
        return GDT_UInt16
    if np.issubdtype(dtype, np.int16):
        return GDT_Int16
    return GDT_Float32


def _gdal_to_dtype(datatype: int) -> np.dtype:
    if datatype == GDT_Byte:
        return np.uint8
    if datatype == GDT_UInt16:
        return np.uint16
    if datatype == GDT_Int16:
        return np.int16
    return np.float32


@dataclass
class _BandReader:
    dataset: "_DatasetReader"
    index: int

    @property
    def DataType(self) -> int:
        return _dtype_to_gdal(self.dataset.array.dtype)

    def WriteArray(self, _: np.ndarray) -> None:
        raise RuntimeError("Read-only dataset does not support WriteArray")

    def SetNoDataValue(self, _: float) -> None:
        return None


class _BandWriter:
    def __init__(self, dataset: "_DatasetWriter", index: int) -> None:
        self.dataset = dataset
        self.index = index

    def WriteArray(self, array: np.ndarray) -> None:
        self.dataset.array[self.index - 1] = array.astype(self.dataset.dtype)

    def SetNoDataValue(self, _: float) -> None:
        return None


class _DatasetReader:
    def __init__(self, path: str | Path) -> None:
        self.path = str(path)
        raw = tifffile.imread(self.path)
        if raw.ndim == 2:
            raw = raw[np.newaxis, :, :]
        elif raw.ndim == 3 and raw.shape[-1] < raw.shape[0]:
            raw = np.transpose(raw, (2, 0, 1))
        self.array = raw

    def ReadAsArray(self) -> np.ndarray:
        return self.array

    def GetRasterBand(self, index: int) -> _BandReader:
        return _BandReader(self, index)

    def GetProjection(self) -> str:
        return ""

    def GetGeoTransform(self) -> tuple[float, float, float, float, float, float]:
        return (0, 1, 0, 0, 0, -1)


class _DatasetWriter:
    def __init__(self, path: str | Path, width: int, height: int, count: int, datatype: int) -> None:
        self.path = str(path)
        self.dtype = _gdal_to_dtype(datatype)
        self.array = np.zeros((count, height, width), dtype=self.dtype)
        self.proj = ""
        self.geo = (0, 1, 0, 0, 0, -1)

    def GetRasterBand(self, index: int) -> _BandWriter:
        return _BandWriter(self, index)

    def SetProjection(self, proj: str) -> None:
        self.proj = proj

    def SetGeoTransform(self, geo: tuple[float, float, float, float, float, float]) -> None:
        self.geo = geo

    def _flush(self) -> None:
        target = self.array[0] if self.array.shape[0] == 1 else np.transpose(self.array, (1, 2, 0))
        tifffile.imwrite(self.path, target, compression="lzw")

    def __del__(self) -> None:
        try:
            self._flush()
        except Exception:  # noqa: BLE001
            return None


class _Driver:
    def Create(
        self,
        path: str | Path,
        width: int,
        height: int,
        count: int,
        datatype: int,
        _options: list[str] | None = None,
    ) -> _DatasetWriter:
        return _DatasetWriter(path, width, height, count, datatype)


def Open(path: str | Path) -> _DatasetReader:
    return _DatasetReader(path)


def GetDriverByName(_: str) -> _Driver:
    return _Driver()
