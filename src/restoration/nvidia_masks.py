from pathlib import Path

import cv2
import numpy as np
from PIL import Image

MASKS_PER_COVERAGE_BUCKET = 2000
HOLE_PIXEL_THRESHOLD = 127


def list_nvidia_mask_paths(directory: Path, coverage_bucket: int | None = None) -> list[Path]:
    paths = sorted(directory.glob("*.png"))
    if coverage_bucket is None:
        return paths
    start = coverage_bucket * MASKS_PER_COVERAGE_BUCKET
    return paths[start : start + MASKS_PER_COVERAGE_BUCKET]


def split_nvidia_mask_paths(paths: list[Path]) -> tuple[list[Path], list[Path], list[Path]]:
    # Taking every tenth file keeps all coverage buckets in every split
    test = paths[0::10]
    validation = paths[1::10]
    training = [path for index, path in enumerate(paths) if index % 10 not in (0, 1)]
    return training, validation, test


def load_nvidia_mask(path: Path, height: int, width: int) -> np.ndarray:
    # White pixels are holes in this dataset
    holes = np.array(Image.open(path).convert("L")) > HOLE_PIXEL_THRESHOLD
    # Area interpolation then thresholding keeps the hole coverage close to the
    # original when the 512x512 mask is shrunk to the crop size
    resized = cv2.resize(holes.astype(np.float32), (width, height), interpolation=cv2.INTER_AREA)
    return resized > 0.5


class NvidiaMaskProvider:
    def __init__(self, mask_paths: list[Path]):
        if not mask_paths:
            raise ValueError("mask_paths must not be empty")
        self._mask_paths = mask_paths

    def __call__(
        self, height: int, width: int, random_generator: np.random.Generator
    ) -> np.ndarray:
        path = self._mask_paths[random_generator.integers(len(self._mask_paths))]
        return load_nvidia_mask(path, height, width)
