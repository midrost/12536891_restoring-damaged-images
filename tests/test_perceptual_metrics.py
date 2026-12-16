import pytest
import torch

from restoration.metrics import full_image_lpips, full_image_ssim, masked_lpips, masked_ssim


@pytest.fixture
def photo():
    return torch.rand(2, 3, 64, 64, generator=torch.Generator().manual_seed(0))


@pytest.fixture
def left_strip_mask():
    mask = torch.zeros(2, 1, 64, 64)
    mask[..., :16] = 1.0
    return mask


def test_ssim_of_identical_images_is_one(photo, left_strip_mask):
    assert full_image_ssim(photo, photo).tolist() == pytest.approx([1.0, 1.0])
    assert masked_ssim(photo, photo, left_strip_mask).tolist() == pytest.approx([1.0, 1.0])


def test_masked_ssim_ignores_differences_far_from_the_mask(photo, left_strip_mask):
    prediction = photo.clone()
    prediction[..., 48:] = 0.0

    assert masked_ssim(prediction, photo, left_strip_mask).tolist() == pytest.approx([1.0, 1.0])
    assert full_image_ssim(prediction, photo).max() < 1.0


def test_masked_ssim_drops_when_the_masked_region_is_wrong(photo, left_strip_mask):
    prediction = photo.clone()
    prediction[..., :16] = 0.0

    assert masked_ssim(prediction, photo, left_strip_mask).max() < 0.5


def absolute_difference_network(prediction, target, normalize):
    return (prediction - target).abs().mean(dim=1, keepdim=True)


def test_masked_lpips_averages_the_distance_map_inside_the_mask(photo, left_strip_mask):
    prediction = photo.clone()
    prediction[..., :16] += 0.2
    prediction[..., 32:] += 0.5

    result = masked_lpips(absolute_difference_network, prediction, photo, left_strip_mask)

    assert result.tolist() == pytest.approx([0.2, 0.2], abs=1e-6)


def test_full_image_lpips_averages_the_distance_map_everywhere(photo):
    prediction = photo.clone()
    prediction[..., :32] += 0.4

    result = full_image_lpips(absolute_difference_network, prediction, photo)

    assert result.tolist() == pytest.approx([0.2, 0.2], abs=1e-6)
