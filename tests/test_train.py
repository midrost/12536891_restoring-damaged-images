import csv
import json
import re

import numpy as np
import pytest
import torch
from PIL import Image

from restoration.model import InpaintingUNet
from restoration.train import (
    COSINE_MINIMUM_LEARNING_RATE,
    TrainingConfig,
    build_data_loaders,
    new_run_directory,
    run_training,
    train_one_epoch,
)


def logged_epochs(config):
    with (config.output_directory / "log.csv").open() as log_file:
        return [int(row["epoch"]) for row in csv.DictReader(log_file)]


@pytest.fixture
def tiny_config(tmp_path):
    image_directory = tmp_path / "DIV2K_train_HR"
    image_directory.mkdir()
    random_generator = np.random.default_rng(0)
    for index in range(6):
        pixels = random_generator.integers(0, 256, (64, 64, 3), dtype=np.uint8)
        Image.fromarray(pixels).save(image_directory / f"{index}.png")
    return TrainingConfig(
        data_directory=tmp_path,
        nvidia_mask_directory=None,
        output_directory=tmp_path / "run",
        validation_image_count=2,
        crop_size=32,
        batch_size=2,
        samples_per_image=2,
        max_epochs=2,
        base_channels=4,
        worker_count=0,
        device="cpu",
    )


def test_training_on_a_tiny_subset_writes_log_and_checkpoints(tiny_config):
    best_psnr = run_training(tiny_config)

    assert np.isfinite(best_psnr)
    assert (tiny_config.output_directory / "best.pt").exists()
    assert (tiny_config.output_directory / "last.pt").exists()
    assert logged_epochs(tiny_config) == [1, 2]


def test_gated_architecture_trains_and_is_recorded_in_the_run_config(tiny_config):
    tiny_config.architecture = "gated"

    best_psnr = run_training(tiny_config)

    assert np.isfinite(best_psnr)
    run_config = json.loads((tiny_config.output_directory / "config.json").read_text())
    assert run_config["architecture"] == "gated"


def test_cosine_schedule_decays_the_learning_rate_to_the_minimum(tiny_config):
    tiny_config.learning_rate = 1e-3
    tiny_config.learning_rate_schedule = "cosine"

    run_training(tiny_config)

    with (tiny_config.output_directory / "log.csv").open() as log_file:
        learning_rates = [float(row["learning_rate"]) for row in csv.DictReader(log_file)]
    assert learning_rates[0] == pytest.approx(5e-4, rel=0.01)
    assert learning_rates[1] == pytest.approx(COSINE_MINIMUM_LEARNING_RATE)


def test_unknown_schedule_is_rejected(tiny_config):
    tiny_config.learning_rate_schedule = "constant"

    with pytest.raises(ValueError):
        run_training(tiny_config)


def test_perceptual_term_changes_the_weight_update(tiny_config):
    class MeanAbsoluteDifference(torch.nn.Module):
        def forward(self, restored, target, normalize):
            return (restored - target).abs().mean(dim=(1, 2, 3))

    def weights_after_one_epoch(perceptual_loss_weight):
        torch.manual_seed(0)
        model = InpaintingUNet(base_channels=4)
        training_loader, _ = build_data_loaders(tiny_config)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        train_one_epoch(
            model,
            training_loader,
            optimizer,
            torch.device("cpu"),
            MeanAbsoluteDifference(),
            perceptual_loss_weight,
        )
        return torch.cat([parameter.flatten() for parameter in model.parameters()])

    assert not torch.allclose(weights_after_one_epoch(0.0), weights_after_one_epoch(10.0))


def test_run_directory_is_timestamped_and_carries_the_run_name(tmp_path):
    named = new_run_directory("cosine_perceptual", runs_directory=tmp_path)
    unnamed = new_run_directory(None, runs_directory=tmp_path)

    assert named.parent == tmp_path
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}_cosine_perceptual", named.name)
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}", unnamed.name)


def test_existing_run_is_not_overwritten_without_resume(tiny_config):
    run_training(tiny_config)
    log_before = (tiny_config.output_directory / "log.csv").read_text()

    with pytest.raises(FileExistsError):
        run_training(tiny_config)

    assert (tiny_config.output_directory / "log.csv").read_text() == log_before


def test_resuming_continues_after_the_last_finished_epoch(tiny_config):
    run_training(tiny_config)
    tiny_config.max_epochs = 3
    tiny_config.resume = True

    run_training(tiny_config)

    assert logged_epochs(tiny_config) == [1, 2, 3]
