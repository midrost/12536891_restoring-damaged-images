import pytest
import torch

from restoration.losses import HOLE_LOSS_WEIGHT, inpainting_loss
from restoration.metrics import full_image_psnr, masked_psnr


def test_psnr_of_identical_images_is_capped_not_infinite():
    image = torch.rand(2, 3, 8, 8)
    mask = torch.ones(2, 1, 8, 8)

    assert masked_psnr(image, image, mask).tolist() == pytest.approx([100.0, 100.0])


def test_psnr_matches_hand_computed_value():
    target = torch.zeros(1, 3, 4, 4)
    prediction = torch.full((1, 3, 4, 4), 0.1)

    # mean squared error 0.01 -> 10 * log10(1 / 0.01) = 20 dB
    assert full_image_psnr(prediction, target).item() == pytest.approx(20.0, abs=1e-4)


def test_masked_psnr_ignores_pixels_outside_the_mask():
    target = torch.zeros(1, 3, 4, 4)
    prediction = torch.zeros(1, 3, 4, 4)
    prediction[..., 0, 0] = 1.0
    mask = torch.zeros(1, 1, 4, 4)
    mask[..., 2:, 2:] = 1.0

    assert masked_psnr(prediction, target, mask).item() == pytest.approx(100.0)


def test_masked_psnr_with_empty_mask_does_not_divide_by_zero():
    image = torch.rand(1, 3, 4, 4)

    result = masked_psnr(image, image + 0.5, torch.zeros(1, 1, 4, 4))

    assert torch.isfinite(result).all()


def test_loss_is_zero_for_a_perfect_prediction():
    target = torch.rand(2, 3, 8, 8)
    mask = torch.zeros(2, 1, 8, 8)
    mask[..., :4] = 1.0

    assert inpainting_loss(target, target, mask).item() == 0.0


def test_error_inside_the_hole_costs_more_than_outside():
    target = torch.zeros(1, 3, 8, 8)
    mask = torch.zeros(1, 1, 8, 8)
    mask[..., :4] = 1.0
    error = torch.zeros(1, 3, 8, 8)

    error_in_hole = error.clone()
    error_in_hole[..., :4] = 0.1
    error_outside = error.clone()
    error_outside[..., 4:] = 0.1

    assert inpainting_loss(error_in_hole, target, mask).item() == pytest.approx(
        HOLE_LOSS_WEIGHT * 0.1
    )
    assert inpainting_loss(error_outside, target, mask).item() == pytest.approx(0.1)
