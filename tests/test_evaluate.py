import numpy as np
import pytest
import torch
from PIL import Image

from restoration.classical import inpaint_telea
from restoration.evaluate import (
    METRIC_NAMES,
    TEST_MASK_SPLIT,
    build_level_datasets,
    build_unet_restorer,
    evaluate_restorer,
    format_markdown_table,
    format_overall_table,
    read_architecture,
    score_radii,
    summarize,
    to_float_batch,
    to_uint8_image,
)
from restoration.model import InpaintingUNet

CPU = torch.device("cpu")


def absolute_difference_network(prediction, target, normalize):
    return (prediction - target).abs().mean(dim=1, keepdim=True)


def leave_damage_untouched(damaged_image, mask):
    return damaged_image


@pytest.fixture
def image_paths(tmp_path):
    random_generator = np.random.default_rng(0)
    paths = []
    for index in range(2):
        pixels = random_generator.integers(0, 256, (256, 256, 3), dtype=np.uint8)
        path = tmp_path / f"{index}.png"
        Image.fromarray(pixels).save(path)
        paths.append(path)
    return paths


@pytest.fixture
def levels(image_paths):
    return build_level_datasets(image_paths, None, TEST_MASK_SPLIT, seed=0)


def test_image_conversion_round_trips_exactly():
    image = np.random.default_rng(1).integers(0, 256, (8, 8, 3), dtype=np.uint8)

    assert np.array_equal(to_uint8_image(to_float_batch(image)[0]), image)


def test_levels_without_nvidia_masks_cover_every_severity_and_damage_type(levels, image_paths):
    assert list(levels) == [
        "synthetic_light",
        "synthetic_medium",
        "synthetic_heavy",
        "synthetic_extreme",
        "type_scratch",
        "type_dust",
        "type_stain",
        "type_fold",
        "type_corner",
    ]
    assert all(len(dataset) == len(image_paths) for dataset in levels.values())


def test_every_sample_gets_a_row_with_all_metrics(levels):
    rows = evaluate_restorer(
        "untouched", leave_damage_untouched, levels, absolute_difference_network, CPU
    )

    assert len(rows) == len(levels) * 2
    assert all(set(METRIC_NAMES) <= set(row) for row in rows)
    assert all(0.01 <= row["hole_fraction"] <= 0.5 for row in rows)


def test_telea_scores_better_than_leaving_the_hole_empty(levels):
    def mean_hole_psnr(restorer):
        rows = evaluate_restorer("method", restorer, levels, absolute_difference_network, CPU)
        return np.mean([row["psnr_hole"] for row in rows])

    assert mean_hole_psnr(inpaint_telea) > mean_hole_psnr(leave_damage_untouched)


def test_radius_scores_cover_every_candidate(levels):
    scores = score_radii("telea", inpaint_telea, [2, 5], levels)

    assert list(scores) == [2, 5]
    assert all(np.isfinite(score) for score in scores.values())


def test_summary_averages_per_method_and_level():
    def row(method, level, value):
        return {"method": method, "level": level, **{name: value for name in METRIC_NAMES}}

    rows = [row("a", "x", 1.0), row("a", "x", 3.0), row("b", "x", 5.0)]

    summary = {(entry["method"], entry["level"]): entry for entry in summarize(rows)}

    assert summary[("a", "x")]["psnr_hole"] == 2.0
    assert summary[("a", "x")]["sample_count"] == 2
    assert summary[("b", "x")]["psnr_hole"] == 5.0


def test_markdown_table_has_one_row_per_method_and_bolds_the_best_value():
    summary = [
        {"method": "a", "level": "x", "psnr_hole": 1.0},
        {"method": "b", "level": "x", "psnr_hole": 2.0},
    ]

    table = format_markdown_table(summary, "psnr_hole").splitlines()

    assert table[0] == "### psnr_hole"
    assert table[-2:] == ["| a | 1.000 |", "| b | **2.000** |"]


def test_lower_lpips_is_marked_as_the_best_value():
    summary = [
        {"method": "a", "level": "x", "lpips_hole": 0.3},
        {"method": "b", "level": "x", "lpips_hole": 0.1},
    ]

    table = format_markdown_table(summary, "lpips_hole").splitlines()

    assert table[-2:] == ["| a | 0.300 |", "| b | **0.100** |"]


def test_overall_table_averages_each_method_over_all_samples():
    def row(method, level, value):
        return {"method": method, "level": level, **{name: value for name in METRIC_NAMES}}

    rows = [row("a", "x", 1.0), row("a", "y", 3.0), row("b", "x", 5.0), row("b", "y", 5.0)]

    table = format_overall_table(rows).splitlines()

    assert table[0] == "### mean over all samples"
    assert table[-2].startswith("| a | 2.000 |")
    assert table[-1].startswith("| b | **5.000** |")


def test_architecture_is_read_from_the_run_config_next_to_the_checkpoint(tmp_path):
    (tmp_path / "config.json").write_text('{"architecture": "gated"}')

    assert read_architecture(tmp_path / "best.pt") == "gated"


def test_architecture_defaults_to_plain_without_a_run_config(tmp_path):
    assert read_architecture(tmp_path / "best.pt") == "plain"


def test_gated_checkpoint_is_restored_with_the_gated_architecture(tmp_path):
    model = InpaintingUNet(base_channels=4, architecture="gated")
    torch.save(model.state_dict(), tmp_path / "best.pt")
    restorer = build_unet_restorer(tmp_path / "best.pt", CPU, 4, architecture="gated")
    image = np.zeros((32, 32, 3), dtype=np.uint8)
    mask = np.zeros((32, 32), dtype=bool)
    mask[8:16, 8:16] = True

    assert restorer(image, mask).shape == image.shape


@pytest.mark.parametrize("wrapped_in_training_checkpoint", [False, True])
def test_unet_restorer_loads_both_checkpoint_formats(tmp_path, wrapped_in_training_checkpoint):
    model = InpaintingUNet(base_channels=4)
    checkpoint = (
        {"model": model.state_dict()} if wrapped_in_training_checkpoint else model.state_dict()
    )
    torch.save(checkpoint, tmp_path / "checkpoint.pt")
    restorer = build_unet_restorer(tmp_path / "checkpoint.pt", CPU, base_channels=4)
    image = np.random.default_rng(2).integers(0, 256, (32, 32, 3), dtype=np.uint8)
    mask = np.zeros((32, 32), dtype=bool)
    mask[8:16, 8:16] = True

    restored = restorer(image, mask)

    assert restored.shape == image.shape
    assert restored.dtype == np.uint8
    assert np.array_equal(restored[~mask], image[~mask])
