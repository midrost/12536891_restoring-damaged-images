from pathlib import Path

import pytest

from restoration.splits import list_image_paths, split_training_images

IMAGE_PATHS = [Path(f"{index:04d}.png") for index in range(50)]


def test_split_has_requested_sizes_and_no_overlap():
    training, validation = split_training_images(IMAGE_PATHS, validation_count=8, seed=0)

    assert len(validation) == 8
    assert len(training) == 42
    assert set(training).isdisjoint(validation)
    assert set(training) | set(validation) == set(IMAGE_PATHS)


def test_split_is_reproducible_for_the_same_seed():
    first = split_training_images(IMAGE_PATHS, validation_count=8, seed=3)
    second = split_training_images(IMAGE_PATHS, validation_count=8, seed=3)

    assert first == second


def test_split_changes_with_the_seed():
    _, first_validation = split_training_images(IMAGE_PATHS, validation_count=8, seed=1)
    _, second_validation = split_training_images(IMAGE_PATHS, validation_count=8, seed=2)

    assert first_validation != second_validation


@pytest.mark.parametrize("invalid_count", [0, 50, 60])
def test_split_rejects_invalid_validation_count(invalid_count):
    with pytest.raises(ValueError):
        split_training_images(IMAGE_PATHS, validation_count=invalid_count, seed=0)


def test_list_image_paths_returns_sorted_images_only(tmp_path):
    for name in ["b.png", "a.jpg", "notes.txt"]:
        (tmp_path / name).touch()

    assert [path.name for path in list_image_paths(tmp_path)] == ["a.jpg", "b.png"]
