from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from restoration.nvidia_masks import (
    MASKS_PER_COVERAGE_BUCKET,
    NvidiaMaskProvider,
    list_nvidia_mask_paths,
    load_nvidia_mask,
    split_nvidia_mask_paths,
)


def write_mask(path, hole_rows):
    pixels = np.zeros((64, 64), dtype=np.uint8)
    pixels[:hole_rows] = 255
    Image.fromarray(pixels).save(path)


def test_white_pixels_are_loaded_as_holes(tmp_path):
    write_mask(tmp_path / "mask.png", hole_rows=16)

    mask = load_nvidia_mask(tmp_path / "mask.png", 64, 64)

    assert mask.dtype == bool
    assert mask[:16].all()
    assert not mask[16:].any()


def test_resizing_keeps_the_hole_coverage(tmp_path):
    write_mask(tmp_path / "mask.png", hole_rows=16)

    mask = load_nvidia_mask(tmp_path / "mask.png", 32, 32)

    assert mask.shape == (32, 32)
    assert mask.mean() == pytest.approx(0.25, abs=0.02)


def test_coverage_bucket_selects_a_block_of_files(tmp_path):
    for index in range(2 * MASKS_PER_COVERAGE_BUCKET):
        (tmp_path / f"{index:05d}.png").touch()

    second_bucket = list_nvidia_mask_paths(tmp_path, coverage_bucket=1)

    assert len(second_bucket) == MASKS_PER_COVERAGE_BUCKET
    assert second_bucket[0].name == f"{MASKS_PER_COVERAGE_BUCKET:05d}.png"


def test_provider_returns_mask_of_requested_size(tmp_path):
    write_mask(tmp_path / "mask.png", hole_rows=16)
    provider = NvidiaMaskProvider([tmp_path / "mask.png"])

    mask = provider(32, 48, np.random.default_rng(0))

    assert mask.shape == (32, 48)


def test_mask_split_is_disjoint_and_covers_every_mask():
    paths = [Path(f"{index:05d}.png") for index in range(100)]

    training, validation, test = split_nvidia_mask_paths(paths)

    assert (len(training), len(validation), len(test)) == (80, 10, 10)
    assert set(training) | set(validation) | set(test) == set(paths)
    assert set(training).isdisjoint(validation) and set(training).isdisjoint(test)
    assert set(validation).isdisjoint(test)


def test_provider_rejects_empty_path_list():
    with pytest.raises(ValueError):
        NvidiaMaskProvider([])
