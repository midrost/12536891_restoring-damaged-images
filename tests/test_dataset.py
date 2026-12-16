import numpy as np
import pytest
import torch
from PIL import Image

from restoration.damage import Severity, SyntheticMaskProvider
from restoration.dataset import InpaintingDataset, MixedMaskProvider, make_sample

CROP_SIZE = 32


@pytest.fixture
def image_paths(tmp_path):
    random_generator = np.random.default_rng(0)
    paths = []
    for index in range(3):
        pixels = random_generator.integers(0, 256, (80, 96, 3), dtype=np.uint8)
        path = tmp_path / f"{index}.png"
        Image.fromarray(pixels).save(path)
        paths.append(path)
    return paths


def build_dataset(image_paths, **keyword_arguments):
    return InpaintingDataset(
        image_paths,
        CROP_SIZE,
        SyntheticMaskProvider((Severity.MEDIUM,)),
        **keyword_arguments,
    )


def test_make_sample_zeroes_damaged_pixels_and_keeps_the_target():
    clean_crop = np.full((4, 4, 3), 200, dtype=np.uint8)
    mask = np.zeros((4, 4), dtype=bool)
    mask[1, 2] = True

    sample = make_sample(clean_crop, mask)

    assert sample["damaged_image"][:, 1, 2].tolist() == [0.0, 0.0, 0.0]
    assert sample["damaged_image"][:, 0, 0].tolist() == pytest.approx([200 / 255] * 3)
    assert torch.allclose(sample["target_image"], torch.full((3, 4, 4), 200 / 255))
    assert sample["mask"].shape == (1, 4, 4)
    assert sample["mask"].sum() == 1


def test_sample_shapes_and_value_range(image_paths):
    sample = build_dataset(image_paths)[0]

    assert sample["damaged_image"].shape == (3, CROP_SIZE, CROP_SIZE)
    assert sample["target_image"].shape == (3, CROP_SIZE, CROP_SIZE)
    assert sample["mask"].shape == (1, CROP_SIZE, CROP_SIZE)
    assert 0.0 <= sample["target_image"].min() <= sample["target_image"].max() <= 1.0


def test_length_counts_samples_per_image(image_paths):
    assert len(build_dataset(image_paths, samples_per_image=4)) == 12


def test_fixed_seed_makes_samples_reproducible(image_paths):
    first = build_dataset(image_paths, fixed_seed=5)[2]
    second = build_dataset(image_paths, fixed_seed=5)[2]

    assert torch.equal(first["target_image"], second["target_image"])
    assert torch.equal(first["mask"], second["mask"])


def test_without_fixed_seed_samples_differ(image_paths):
    dataset = build_dataset(image_paths)

    assert not torch.equal(dataset[0]["mask"], dataset[0]["mask"])


def test_damaged_image_is_the_target_outside_the_mask(image_paths):
    sample = build_dataset(image_paths, fixed_seed=1)[0]
    undamaged = sample["mask"] == 0

    assert torch.equal(
        sample["damaged_image"].masked_select(undamaged),
        sample["target_image"].masked_select(undamaged),
    )


def test_mixed_provider_uses_every_provider():
    mixed = MixedMaskProvider(
        [
            lambda height, width, generator: np.zeros((height, width), bool),
            lambda height, width, generator: np.ones((height, width), bool),
        ]
    )
    random_generator = np.random.default_rng(0)

    coverages = {mixed(4, 4, random_generator).mean() for _ in range(30)}

    assert coverages == {0.0, 1.0}


def test_image_smaller_than_crop_is_rejected(tmp_path):
    path = tmp_path / "small.png"
    Image.fromarray(np.zeros((8, 8, 3), dtype=np.uint8)).save(path)

    with pytest.raises(ValueError):
        build_dataset([path])[0]
