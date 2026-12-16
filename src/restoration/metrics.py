from collections.abc import Callable

import lpips
import numpy as np
import torch
from skimage.metrics import structural_similarity

COLOR_CHANNELS = 3
MINIMUM_MEAN_SQUARED_ERROR = 1e-10


def masked_psnr(prediction: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """PSNR per sample over the masked pixels only, for images with values in [0, 1]"""
    squared_error = (prediction - target).square() * mask
    pixel_count = (mask.sum(dim=(1, 2, 3)) * COLOR_CHANNELS).clamp(min=1.0)
    mean_squared_error = squared_error.sum(dim=(1, 2, 3)) / pixel_count
    return 10.0 * torch.log10(1.0 / mean_squared_error.clamp(min=MINIMUM_MEAN_SQUARED_ERROR))


def full_image_psnr(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return masked_psnr(prediction, target, torch.ones_like(target[:, :1]))


def _mean_inside_mask(value_maps: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    weights = mask[:, 0]
    return (value_maps * weights).sum(dim=(1, 2)) / weights.sum(dim=(1, 2)).clamp(min=1.0)


def _ssim_maps(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    maps = []
    for predicted_image, target_image in zip(
        prediction.cpu().numpy(), target.cpu().numpy(), strict=True
    ):
        _, ssim_map = structural_similarity(
            predicted_image, target_image, data_range=1.0, channel_axis=0, full=True
        )
        maps.append(ssim_map.mean(axis=0))
    return torch.from_numpy(np.stack(maps))


def masked_ssim(prediction: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    # The SSIM window is 7x7, so pixels at the hole border also see a little context.
    return _mean_inside_mask(_ssim_maps(prediction, target), mask.cpu())


def full_image_ssim(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return _ssim_maps(prediction, target).mean(dim=(1, 2))


LpipsNetwork = Callable[..., torch.Tensor]


def build_evaluation_lpips(device: torch.device) -> lpips.LPIPS:
    network = lpips.LPIPS(net="alex", spatial=True, verbose=False).to(device).eval()
    network.requires_grad_(False)
    return network


def masked_lpips(
    network: LpipsNetwork, prediction: torch.Tensor, target: torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
    return _mean_inside_mask(network(prediction, target, normalize=True)[:, 0], mask)


def full_image_lpips(
    network: LpipsNetwork, prediction: torch.Tensor, target: torch.Tensor
) -> torch.Tensor:
    return network(prediction, target, normalize=True)[:, 0].mean(dim=(1, 2))
