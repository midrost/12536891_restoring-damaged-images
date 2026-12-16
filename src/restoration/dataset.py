from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

MaskProvider = Callable[[int, int, np.random.Generator], np.ndarray]


class MixedMaskProvider:
    def __init__(self, mask_providers: list[MaskProvider]):
        self._mask_providers = mask_providers

    def __call__(
        self, height: int, width: int, random_generator: np.random.Generator
    ) -> np.ndarray:
        provider = self._mask_providers[random_generator.integers(len(self._mask_providers))]
        return provider(height, width, random_generator)


class InpaintingDataset(Dataset):
    def __init__(
        self,
        image_paths: list[Path],
        crop_size: int,
        mask_provider: MaskProvider,
        samples_per_image: int = 1,
        fixed_seed: int | None = None,
    ):
        self._image_paths = image_paths
        self._crop_size = crop_size
        self._mask_provider = mask_provider
        self._samples_per_image = samples_per_image
        self._fixed_seed = fixed_seed

    def __len__(self) -> int:
        return len(self._image_paths) * self._samples_per_image

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        if self._fixed_seed is None:
            random_generator = np.random.default_rng()
        else:
            random_generator = np.random.default_rng([self._fixed_seed, index])

        image_path = self._image_paths[index // self._samples_per_image]
        crop = self._random_crop(image_path, random_generator)
        mask = self._mask_provider(self._crop_size, self._crop_size, random_generator)
        return make_sample(crop, mask)

    def _random_crop(self, image_path: Path, random_generator: np.random.Generator) -> np.ndarray:
        image = np.array(Image.open(image_path).convert("RGB"))
        height, width, _ = image.shape
        if min(height, width) < self._crop_size:
            raise ValueError(f"{image_path} is smaller than the crop size {self._crop_size}")
        top = random_generator.integers(height - self._crop_size + 1)
        left = random_generator.integers(width - self._crop_size + 1)
        return image[top : top + self._crop_size, left : left + self._crop_size]


def make_sample(clean_crop: np.ndarray, mask: np.ndarray) -> dict[str, torch.Tensor]:
    target_image = torch.from_numpy(clean_crop).permute(2, 0, 1).float() / 255.0
    mask_tensor = torch.from_numpy(mask).unsqueeze(0).float()
    return {
        "damaged_image": target_image * (1.0 - mask_tensor),
        "mask": mask_tensor,
        "target_image": target_image,
    }
