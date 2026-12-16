import pytest
import torch

from restoration.model import InpaintingUNet, composite_prediction, count_parameters


def test_output_has_image_shape_and_stays_in_unit_range():
    model = InpaintingUNet(base_channels=4).eval()
    damaged_image = torch.rand(2, 3, 32, 48)
    mask = torch.zeros(2, 1, 32, 48)

    prediction = model(damaged_image, mask)

    assert prediction.shape == (2, 3, 32, 48)
    assert prediction.min() >= 0.0
    assert prediction.max() <= 1.0


def test_gradients_reach_every_parameter():
    model = InpaintingUNet(base_channels=4)

    model(torch.rand(2, 3, 32, 32), torch.zeros(2, 1, 32, 32)).mean().backward()

    assert all(parameter.grad is not None for parameter in model.parameters())


def test_gated_output_has_image_shape_and_stays_in_unit_range():
    model = InpaintingUNet(base_channels=4, architecture="gated").eval()
    mask = torch.zeros(2, 1, 32, 48)
    mask[..., 8:20, 8:30] = 1.0

    prediction = model(torch.rand(2, 3, 32, 48), mask)

    assert prediction.shape == (2, 3, 32, 48)
    assert prediction.min() >= 0.0
    assert prediction.max() <= 1.0


def test_gated_gradients_reach_every_parameter():
    model = InpaintingUNet(base_channels=4, architecture="gated")

    model(torch.rand(2, 3, 32, 32), torch.zeros(2, 1, 32, 32)).mean().backward()

    assert all(parameter.grad is not None for parameter in model.parameters())


def test_gated_prediction_depends_on_the_mask():
    torch.manual_seed(0)
    model = InpaintingUNet(base_channels=4, architecture="gated").eval()
    damaged_image = torch.rand(1, 3, 32, 32)
    mask = torch.zeros(1, 1, 32, 32)
    mask[..., 8:24, 8:24] = 1.0

    with_mask = model(damaged_image, mask)
    without_mask = model(damaged_image, torch.zeros_like(mask))

    assert not torch.allclose(with_mask, without_mask)


def test_unknown_architecture_is_rejected():
    with pytest.raises(ValueError):
        InpaintingUNet(base_channels=4, architecture="transformer")


def test_parameter_count_includes_weights_and_biases():
    assert count_parameters(torch.nn.Linear(3, 2)) == 3 * 2 + 2


def test_gated_network_has_more_parameters_than_the_plain_one():
    plain = InpaintingUNet(base_channels=4, architecture="plain")
    gated = InpaintingUNet(base_channels=4, architecture="gated")

    assert count_parameters(gated) > count_parameters(plain)


def test_composite_keeps_undamaged_pixels_exactly():
    damaged_image = torch.rand(1, 3, 8, 8)
    prediction = torch.rand(1, 3, 8, 8)
    mask = torch.zeros(1, 1, 8, 8)
    mask[..., 2:5, 3:6] = 1.0

    restored = composite_prediction(prediction, damaged_image, mask)

    assert torch.equal(restored[..., 0, 0], damaged_image[..., 0, 0])
    assert torch.equal(restored[..., 2:5, 3:6], prediction[..., 2:5, 3:6])
