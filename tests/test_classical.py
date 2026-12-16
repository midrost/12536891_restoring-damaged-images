import numpy as np
import pytest

from restoration.classical import inpaint_navier_stokes, inpaint_shift_map, inpaint_telea

METHODS = [inpaint_telea, inpaint_navier_stokes, inpaint_shift_map]


@pytest.fixture
def photo():
    return np.random.default_rng(0).integers(0, 256, (48, 48, 3), dtype=np.uint8)


@pytest.fixture
def square_hole():
    mask = np.zeros((48, 48), dtype=bool)
    mask[16:32, 16:32] = True
    return mask


@pytest.mark.parametrize("method", METHODS)
def test_output_keeps_shape_and_dtype(method, photo, square_hole):
    result = method(photo, square_hole)

    assert result.shape == photo.shape
    assert result.dtype == np.uint8


@pytest.mark.parametrize("method", METHODS)
def test_pixels_outside_the_mask_are_unchanged(method, photo, square_hole):
    result = method(photo, square_hole)

    assert np.array_equal(result[~square_hole], photo[~square_hole])


@pytest.mark.parametrize("method", METHODS)
def test_empty_mask_changes_nothing(method, photo):
    result = method(photo, np.zeros((48, 48), dtype=bool))

    assert np.array_equal(result, photo)


@pytest.mark.parametrize("method", METHODS)
def test_hole_in_a_constant_image_is_filled_with_that_constant(method, square_hole):
    constant_image = np.full((48, 48, 3), 120, dtype=np.uint8)
    damaged = constant_image.copy()
    damaged[square_hole] = 0

    result = method(damaged, square_hole)

    assert np.abs(result.astype(int) - 120).max() <= 3


def test_hole_in_a_repeating_texture_is_filled_with_the_texture(square_hole):
    stripes = np.tile(np.array([40, 40, 200, 200], dtype=np.uint8), (48, 12))
    texture_image = np.stack([stripes] * 3, axis=2)
    damaged = texture_image.copy()
    damaged[square_hole] = 0

    result = inpaint_shift_map(damaged, square_hole)

    hole_error = np.abs(result.astype(int) - texture_image.astype(int))[square_hole]
    assert hole_error.mean() < 30


@pytest.mark.parametrize("method", [inpaint_telea, inpaint_navier_stokes])
def test_hole_in_a_smooth_gradient_is_filled_close_to_the_original(method, square_hole):
    ramp = np.tile(np.linspace(0, 255, 48, dtype=np.uint8), (48, 1))
    gradient_image = np.stack([ramp] * 3, axis=2)
    damaged = gradient_image.copy()
    damaged[square_hole] = 0

    result = method(damaged, square_hole)

    hole_error = np.abs(result.astype(int) - gradient_image.astype(int))[square_hole]
    assert hole_error.mean() < 10
