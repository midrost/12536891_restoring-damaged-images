import cv2
import numpy as np

DEFAULT_INPAINT_RADIUS = 3


def _inpaint_with_opencv(
    image: np.ndarray, mask: np.ndarray, algorithm: int, radius: int
) -> np.ndarray:
    inpainted = cv2.inpaint(image, mask.astype(np.uint8), radius, algorithm)
    return np.where(mask[..., np.newaxis], inpainted, image)


def inpaint_telea(
    image: np.ndarray, mask: np.ndarray, radius: int = DEFAULT_INPAINT_RADIUS
) -> np.ndarray:
    return _inpaint_with_opencv(image, mask, cv2.INPAINT_TELEA, radius)


def inpaint_shift_map(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    if not mask.any():
        return image.copy()
    valid_pixels = (~mask).astype(np.uint8)
    inpainted = np.zeros_like(image)
    cv2.xphoto.inpaint(image, valid_pixels, inpainted, cv2.xphoto.INPAINT_SHIFTMAP)
    return np.where(mask[..., np.newaxis], inpainted, image)


def inpaint_navier_stokes(
    image: np.ndarray, mask: np.ndarray, radius: int = DEFAULT_INPAINT_RADIUS
) -> np.ndarray:
    return _inpaint_with_opencv(image, mask, cv2.INPAINT_NS, radius)
