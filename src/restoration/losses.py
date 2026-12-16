import lpips
import torch

HOLE_LOSS_WEIGHT = 6.0
COLOR_CHANNELS = 3


def build_perceptual_network(device: torch.device) -> lpips.LPIPS:
    # The VGG backbone is used for training so that the AlexNet-based LPIPS
    # reported at evaluation time is not the quantity being optimised directly
    network = lpips.LPIPS(net="vgg", verbose=False).to(device).eval()
    network.requires_grad_(False)
    return network


def inpainting_loss(
    prediction: torch.Tensor, target: torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
    # The hole is weighted more heavily because it is a small share of the pixels
    # but the only part the network has to invent
    absolute_error = (prediction - target).abs()
    hole_pixel_count = (mask.sum() * COLOR_CHANNELS).clamp(min=1.0)
    valid_pixel_count = ((1.0 - mask).sum() * COLOR_CHANNELS).clamp(min=1.0)
    hole_error = (absolute_error * mask).sum() / hole_pixel_count
    valid_error = (absolute_error * (1.0 - mask)).sum() / valid_pixel_count
    return HOLE_LOSS_WEIGHT * hole_error + valid_error
