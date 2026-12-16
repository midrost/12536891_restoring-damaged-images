from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum

import cv2
import numpy as np


class Severity(Enum):
    """How much of the image is damaged, as a (minimum, maximum) coverage fraction."""

    LIGHT = (0.01, 0.05)
    MEDIUM = (0.05, 0.15)
    HEAVY = (0.15, 0.30)
    # With half of the image gone no model can restore it faithfully. This level
    # exists to find the point where every method only guesses
    EXTREME = (0.30, 0.50)

    @property
    def minimum_coverage(self) -> float:
        return self.value[0]

    @property
    def maximum_coverage(self) -> float:
        return self.value[1]


@dataclass(frozen=True)
class DamageSettings:
    """Shape parameters of the damage, as fractions of the shorter image side"""

    scratch_thickness_range: tuple[float, float]
    fold_thickness_range: tuple[float, float]
    dust_radius_range: tuple[float, float]
    stain_radius_range: tuple[float, float]
    missing_corner_extent_range: tuple[float, float]


TRAINING_SETTINGS = DamageSettings(
    scratch_thickness_range=(0.004, 0.012),
    fold_thickness_range=(0.012, 0.040),
    dust_radius_range=(0.004, 0.015),
    stain_radius_range=(0.04, 0.15),
    missing_corner_extent_range=(0.10, 0.40),
)

# Deliberately different from the training settings (thicker scratches, larger
# dust and stains), so the test score does not reward memorising training shapes
TEST_SETTINGS = DamageSettings(
    scratch_thickness_range=(0.006, 0.016),
    fold_thickness_range=(0.020, 0.050),
    dust_radius_range=(0.006, 0.020),
    stain_radius_range=(0.06, 0.18),
    missing_corner_extent_range=(0.12, 0.45),
)

_MAXIMUM_ATTEMPTS = 300
_MINIMUM_SIZE_FACTOR = 0.1
_SHRINK_FACTOR_AFTER_OVERSHOOT = 0.7


def _scaled_thickness(
    thickness_range: tuple[float, float],
    shorter_side: int,
    size_factor: float,
    random_generator: np.random.Generator,
) -> int:
    thickness = random_generator.uniform(*thickness_range) * shorter_side * size_factor
    return max(1, round(thickness))


def _random_point(height: int, width: int, random_generator: np.random.Generator) -> np.ndarray:
    return random_generator.uniform((0, 0), (width, height))


def _draw_scratch(
    canvas: np.ndarray,
    settings: DamageSettings,
    size_factor: float,
    random_generator: np.random.Generator,
) -> None:
    height, width = canvas.shape
    shorter_side = min(height, width)
    thickness = _scaled_thickness(
        settings.scratch_thickness_range, shorter_side, size_factor, random_generator
    )
    length = random_generator.uniform(0.3, 1.0) * shorter_side * size_factor
    step_length = shorter_side / 32
    heading = random_generator.uniform(0, 2 * np.pi)
    position = _random_point(height, width, random_generator)

    points = [position.copy()]
    for _ in range(max(1, int(length / step_length))):
        # A small random turn per step makes the scratch wobble like a real one
        heading += random_generator.normal(0, 0.15)
        position = position + step_length * np.array([np.cos(heading), np.sin(heading)])
        points.append(position.copy())
    cv2.polylines(canvas, [np.round(points).astype(np.int32)], False, 1, thickness)


def _draw_dust(
    canvas: np.ndarray,
    settings: DamageSettings,
    size_factor: float,
    random_generator: np.random.Generator,
) -> None:
    height, width = canvas.shape
    shorter_side = min(height, width)
    for _ in range(random_generator.integers(5, 40)):
        radius = _scaled_thickness(
            settings.dust_radius_range, shorter_side, size_factor, random_generator
        )
        center = np.round(_random_point(height, width, random_generator)).astype(int)
        cv2.circle(canvas, (int(center[0]), int(center[1])), radius, 1, cv2.FILLED)


def _draw_stain(
    canvas: np.ndarray,
    settings: DamageSettings,
    size_factor: float,
    random_generator: np.random.Generator,
) -> None:
    height, width = canvas.shape
    shorter_side = min(height, width)
    radius = random_generator.uniform(*settings.stain_radius_range) * shorter_side
    radius *= size_factor
    center = _random_point(height, width, random_generator)

    vertex_count = 16
    angles = np.linspace(0, 2 * np.pi, vertex_count, endpoint=False)
    radii = radius * random_generator.uniform(0.6, 1.2, vertex_count)
    outline = center + np.stack([radii * np.cos(angles), radii * np.sin(angles)], axis=1)
    cv2.fillPoly(canvas, [np.round(outline).astype(np.int32)], 1)


def _draw_fold(
    canvas: np.ndarray,
    settings: DamageSettings,
    size_factor: float,
    random_generator: np.random.Generator,
) -> None:
    height, width = canvas.shape
    shorter_side = min(height, width)
    thickness = _scaled_thickness(
        settings.fold_thickness_range, shorter_side, size_factor, random_generator
    )
    # A crease runs across the whole photo, so it starts and ends on opposite
    # sides. The middle point is shifted a little so the line is not perfectly straight
    if random_generator.random() < 0.5:
        start = np.array([random_generator.uniform(0, width), 0.0])
        end = np.array([random_generator.uniform(0, width), height - 1.0])
    else:
        start = np.array([0.0, random_generator.uniform(0, height)])
        end = np.array([width - 1.0, random_generator.uniform(0, height)])
    middle = (start + end) / 2 + random_generator.normal(0, 0.02 * shorter_side, 2)
    points = np.round([start, middle, end]).astype(np.int32)
    cv2.polylines(canvas, [points], False, 1, thickness)


def _draw_missing_corner(
    canvas: np.ndarray,
    settings: DamageSettings,
    size_factor: float,
    random_generator: np.random.Generator,
) -> None:
    height, width = canvas.shape
    shorter_side = min(height, width)
    extent_horizontal, extent_vertical = (
        random_generator.uniform(*settings.missing_corner_extent_range, 2)
        * shorter_side
        * size_factor
    )
    # Signs mirror the shape into the chosen corner
    sign_horizontal = random_generator.choice([-1, 1])
    sign_vertical = random_generator.choice([-1, 1])
    corner = np.array(
        [0.0 if sign_horizontal > 0 else width - 1.0, 0.0 if sign_vertical > 0 else height - 1.0]
    )

    # The torn edge is a jagged line between the two points where the tear
    # meets the photo border
    edge_start = np.array([extent_horizontal * sign_horizontal, 0.0])
    edge_end = np.array([0.0, extent_vertical * sign_vertical])
    jaggedness = 0.1 * min(extent_horizontal, extent_vertical)
    edge_points = [
        edge_start + t * (edge_end - edge_start) + random_generator.normal(0, jaggedness, 2)
        for t in np.linspace(0, 1, 7)
    ]
    outline = corner + np.array([[0.0, 0.0], *edge_points])
    cv2.fillPoly(canvas, [np.round(outline).astype(np.int32)], 1)


_DAMAGE_DRAWERS: dict[str, tuple[Callable[..., None], float]] = {
    # name: (drawing function, relative probability of being chosen)
    "scratch": (_draw_scratch, 0.30),
    "dust": (_draw_dust, 0.20),
    "stain": (_draw_stain, 0.20),
    "fold": (_draw_fold, 0.15),
    "corner": (_draw_missing_corner, 0.15),
}
DAMAGE_TYPES = tuple(_DAMAGE_DRAWERS)


def generate_damage_mask(
    height: int,
    width: int,
    severity: Severity,
    random_generator: np.random.Generator,
    settings: DamageSettings = TRAINING_SETTINGS,
    damage_types: tuple[str, ...] = DAMAGE_TYPES,
) -> np.ndarray:
    target_coverage = random_generator.uniform(severity.minimum_coverage, severity.maximum_coverage)
    drawers = [_DAMAGE_DRAWERS[name][0] for name in damage_types]
    probabilities = np.array([_DAMAGE_DRAWERS[name][1] for name in damage_types])
    probabilities = probabilities / probabilities.sum()

    mask = np.zeros((height, width), dtype=bool)
    size_factor = 1.0
    for _ in range(_MAXIMUM_ATTEMPTS):
        if mask.mean() >= target_coverage:
            break
        draw = drawers[random_generator.choice(len(drawers), p=probabilities)]
        candidate = np.zeros((height, width), dtype=np.uint8)
        draw(candidate, settings, size_factor, random_generator)
        combined = mask | candidate.astype(bool)
        if combined.mean() > severity.maximum_coverage:
            size_factor = max(_MINIMUM_SIZE_FACTOR, size_factor * _SHRINK_FACTOR_AFTER_OVERSHOOT)
            continue
        mask = combined
        size_factor = 1.0

    if mask.mean() < severity.minimum_coverage:
        raise RuntimeError(
            f"Could not reach {severity.minimum_coverage:.0%} coverage for "
            f"{severity.name} damage on a {height}x{width} image."
        )
    return mask


class SyntheticMaskProvider:
    def __init__(
        self,
        severities: tuple[Severity, ...] = tuple(Severity),
        settings: DamageSettings = TRAINING_SETTINGS,
        damage_types: tuple[str, ...] = DAMAGE_TYPES,
    ):
        self._severities = severities
        self._settings = settings
        self._damage_types = damage_types

    def __call__(
        self, height: int, width: int, random_generator: np.random.Generator
    ) -> np.ndarray:
        severity = self._severities[random_generator.integers(len(self._severities))]
        return generate_damage_mask(
            height, width, severity, random_generator, self._settings, self._damage_types
        )
