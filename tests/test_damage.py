import numpy as np
import pytest

from restoration.damage import (
    DAMAGE_TYPES,
    TEST_SETTINGS,
    TRAINING_SETTINGS,
    Severity,
    generate_damage_mask,
)

SEEDS = range(10)


@pytest.mark.parametrize("severity", list(Severity))
@pytest.mark.parametrize("seed", SEEDS)
def test_coverage_stays_inside_the_severity_range(severity, seed):
    mask = generate_damage_mask(256, 256, severity, np.random.default_rng(seed))

    assert severity.minimum_coverage <= mask.mean() <= severity.maximum_coverage


def test_mask_is_boolean_and_matches_requested_shape():
    mask = generate_damage_mask(192, 320, Severity.MEDIUM, np.random.default_rng(0))

    assert mask.dtype == bool
    assert mask.shape == (192, 320)


def test_same_seed_gives_the_same_mask():
    first = generate_damage_mask(256, 256, Severity.HEAVY, np.random.default_rng(7))
    second = generate_damage_mask(256, 256, Severity.HEAVY, np.random.default_rng(7))

    assert np.array_equal(first, second)


def test_different_seeds_give_different_masks():
    first = generate_damage_mask(256, 256, Severity.HEAVY, np.random.default_rng(1))
    second = generate_damage_mask(256, 256, Severity.HEAVY, np.random.default_rng(2))

    assert not np.array_equal(first, second)


def test_higher_severity_damages_more_on_average():
    def mean_coverage(severity):
        return np.mean(
            [
                generate_damage_mask(256, 256, severity, np.random.default_rng(seed)).mean()
                for seed in SEEDS
            ]
        )

    coverages = [mean_coverage(severity) for severity in Severity]

    assert coverages == sorted(coverages)


@pytest.mark.parametrize("damage_type", DAMAGE_TYPES)
@pytest.mark.parametrize("seed", SEEDS)
def test_every_single_damage_type_reaches_the_requested_coverage(damage_type, seed):
    mask = generate_damage_mask(
        256,
        256,
        Severity.MEDIUM,
        np.random.default_rng(seed),
        settings=TEST_SETTINGS,
        damage_types=(damage_type,),
    )

    assert Severity.MEDIUM.minimum_coverage <= mask.mean() <= Severity.MEDIUM.maximum_coverage


def test_damage_types_give_different_masks():
    masks = [
        generate_damage_mask(
            256, 256, Severity.MEDIUM, np.random.default_rng(4), damage_types=(damage_type,)
        )
        for damage_type in DAMAGE_TYPES
    ]

    assert all(not np.array_equal(masks[0], other) for other in masks[1:])


def test_missing_corners_never_reach_the_image_center():
    for seed in SEEDS:
        mask = generate_damage_mask(
            256,
            256,
            Severity.MEDIUM,
            np.random.default_rng(seed),
            settings=TEST_SETTINGS,
            damage_types=("corner",),
        )

        assert not mask[100:156, 100:156].any()


def test_test_settings_differ_from_training_settings():
    assert TEST_SETTINGS != TRAINING_SETTINGS


@pytest.mark.parametrize("settings", [TRAINING_SETTINGS, TEST_SETTINGS])
def test_both_settings_work_for_every_severity(settings):
    for severity in Severity:
        mask = generate_damage_mask(128, 128, severity, np.random.default_rng(3), settings=settings)
        assert severity.minimum_coverage <= mask.mean() <= severity.maximum_coverage
