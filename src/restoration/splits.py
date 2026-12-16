from pathlib import Path

import numpy as np

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg"}


def list_image_paths(directory: Path) -> list[Path]:
    return sorted(path for path in directory.iterdir() if path.suffix.lower() in IMAGE_SUFFIXES)


def split_training_images(
    image_paths: list[Path], validation_count: int, seed: int
) -> tuple[list[Path], list[Path]]:
    if not 0 < validation_count < len(image_paths):
        raise ValueError("validation_count must be between 0 and the number of images")
    shuffled_indices = np.random.default_rng(seed).permutation(len(image_paths))
    validation_indices = set(shuffled_indices[:validation_count].tolist())
    training = [path for index, path in enumerate(image_paths) if index not in validation_indices]
    validation = [path for index, path in enumerate(image_paths) if index in validation_indices]
    return training, validation
