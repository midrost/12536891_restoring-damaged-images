import argparse
import csv
import json
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from restoration.damage import SyntheticMaskProvider
from restoration.dataset import InpaintingDataset, MixedMaskProvider
from restoration.losses import build_perceptual_network, inpainting_loss
from restoration.metrics import masked_psnr
from restoration.model import (
    ARCHITECTURES,
    InpaintingUNet,
    composite_prediction,
    count_parameters,
)
from restoration.nvidia_masks import (
    NvidiaMaskProvider,
    list_nvidia_mask_paths,
    split_nvidia_mask_paths,
)
from restoration.splits import list_image_paths, split_training_images

VALIDATION_SAMPLES_PER_IMAGE = 2
VALIDATION_SEED = 1234
GRADIENT_CLIP_NORM = 1.0
COSINE_MINIMUM_LEARNING_RATE = 1e-6
LEARNING_RATE_SCHEDULES = ("plateau", "cosine")


@dataclass
class TrainingConfig:
    output_directory: Path
    data_directory: Path = Path("data")
    nvidia_mask_directory: Path | None = Path("data/mask/testing_mask_dataset")
    image_limit: int | None = None
    validation_image_count: int = 80
    crop_size: int = 256
    batch_size: int = 16
    samples_per_image: int = 10
    max_epochs: int = 1000
    max_hours: float | None = None
    learning_rate: float = 2e-4
    learning_rate_schedule: str = "plateau"
    perceptual_loss_weight: float = 0.0
    base_channels: int = 64
    architecture: str = "plain"
    worker_count: int = 8
    seed: int = 0
    device: str = "cuda"
    resume: bool = False


def new_run_directory(run_name: str | None, runs_directory: Path = Path("runs")) -> Path:
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    return runs_directory / (f"{timestamp}_{run_name}" if run_name else timestamp)


def build_mask_provider(nvidia_mask_paths: list[Path]) -> MixedMaskProvider:
    providers = [SyntheticMaskProvider()]
    if nvidia_mask_paths:
        providers.append(NvidiaMaskProvider(nvidia_mask_paths))
    return MixedMaskProvider(providers)


def build_data_loaders(config: TrainingConfig) -> tuple[DataLoader, DataLoader]:
    image_paths = list_image_paths(config.data_directory / "DIV2K_train_HR")[: config.image_limit]
    training_images, validation_images = split_training_images(
        image_paths, config.validation_image_count, config.seed
    )

    training_masks, validation_masks = [], []
    if config.nvidia_mask_directory is not None:
        mask_paths = list_nvidia_mask_paths(config.nvidia_mask_directory)
        training_masks, validation_masks, _ = split_nvidia_mask_paths(mask_paths)

    training_dataset = InpaintingDataset(
        training_images,
        config.crop_size,
        build_mask_provider(training_masks),
        samples_per_image=config.samples_per_image,
    )
    validation_dataset = InpaintingDataset(
        validation_images,
        config.crop_size,
        build_mask_provider(validation_masks),
        samples_per_image=VALIDATION_SAMPLES_PER_IMAGE,
        fixed_seed=VALIDATION_SEED,
    )

    def make_loader(dataset: InpaintingDataset, is_training: bool) -> DataLoader:
        return DataLoader(
            dataset,
            batch_size=config.batch_size,
            shuffle=is_training,
            drop_last=is_training,
            num_workers=config.worker_count,
            persistent_workers=config.worker_count > 0,
            pin_memory=config.device == "cuda",
        )

    return make_loader(training_dataset, True), make_loader(validation_dataset, False)


def mixed_precision(device: torch.device) -> torch.autocast:
    return torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda")


def build_scheduler(
    optimizer: torch.optim.Optimizer, config: TrainingConfig
) -> torch.optim.lr_scheduler.LRScheduler | torch.optim.lr_scheduler.ReduceLROnPlateau:
    if config.learning_rate_schedule == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=config.max_epochs, eta_min=COSINE_MINIMUM_LEARNING_RATE
        )
    if config.learning_rate_schedule == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="max", factor=0.5, patience=3
        )
    raise ValueError(f"learning_rate_schedule must be one of {LEARNING_RATE_SCHEDULES}")


def train_one_epoch(
    model: InpaintingUNet,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    perceptual_network: torch.nn.Module | None = None,
    perceptual_loss_weight: float = 0.0,
) -> float:
    model.train()
    total_loss = 0.0
    progress_bar = tqdm(loader, desc="train", disable=None)
    for step, batch in enumerate(progress_bar, start=1):
        damaged_image = batch["damaged_image"].to(device, non_blocking=True)
        mask = batch["mask"].to(device, non_blocking=True)
        target_image = batch["target_image"].to(device, non_blocking=True)

        with mixed_precision(device):
            prediction = model(damaged_image, mask)
        prediction = prediction.float()
        reconstruction_loss = inpainting_loss(prediction, target_image, mask)
        loss = reconstruction_loss
        if perceptual_network is not None:
            restored = composite_prediction(prediction, damaged_image, mask)
            with mixed_precision(device):
                perceptual_loss = perceptual_network(restored, target_image, normalize=True).mean()
            loss = loss + perceptual_loss_weight * perceptual_loss.float()

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), GRADIENT_CLIP_NORM)
        optimizer.step()

        # The logged loss is always the reconstruction term, so runs with and
        # without the perceptual term stay comparable
        total_loss += reconstruction_loss.item()
        progress_bar.set_postfix(loss=f"{total_loss / step:.4f}")
    return total_loss / len(loader)


@torch.no_grad()
def evaluate(
    model: InpaintingUNet, loader: DataLoader, device: torch.device
) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    hole_psnr_values = []
    sample_count = 0
    for batch in tqdm(loader, desc="validate", disable=None):
        damaged_image = batch["damaged_image"].to(device)
        mask = batch["mask"].to(device)
        target_image = batch["target_image"].to(device)

        prediction = model(damaged_image, mask)
        batch_size = damaged_image.shape[0]
        total_loss += inpainting_loss(prediction, target_image, mask).item() * batch_size
        sample_count += batch_size
        restored = composite_prediction(prediction, damaged_image, mask)
        hole_psnr_values.append(masked_psnr(restored, target_image, mask))
    return total_loss / sample_count, torch.cat(hole_psnr_values).mean().item()


def save_checkpoint(state: dict, path: Path) -> None:
    temporary_path = path.with_suffix(".tmp")
    torch.save(state, temporary_path)
    temporary_path.replace(path)


def run_training(config: TrainingConfig) -> float:
    last_checkpoint_path = config.output_directory / "last.pt"
    if last_checkpoint_path.exists() and not config.resume:
        raise FileExistsError(
            f"{config.output_directory} already contains a run. "
            "Use --resume to continue it or choose another output directory."
        )

    torch.manual_seed(config.seed)
    device = torch.device(config.device)
    print(f"training on {torch.cuda.get_device_name(device) if device.type == 'cuda' else device}")
    config.output_directory.mkdir(parents=True, exist_ok=True)
    (config.output_directory / "config.json").write_text(
        json.dumps(asdict(config), indent=2, default=str)
    )

    training_loader, validation_loader = build_data_loaders(config)
    model = InpaintingUNet(config.base_channels, config.architecture).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    scheduler = build_scheduler(optimizer, config)
    perceptual_network = None
    if config.perceptual_loss_weight > 0:
        perceptual_network = build_perceptual_network(device)

    best_checkpoint_path = config.output_directory / "best.pt"
    log_path = config.output_directory / "log.csv"
    start_epoch = 0
    best_psnr = float("-inf")
    if config.resume and last_checkpoint_path.exists():
        checkpoint = torch.load(last_checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        start_epoch = checkpoint["epoch"]
        best_psnr = checkpoint["best_psnr"]
    if not log_path.exists():
        log_path.write_text(
            "epoch,train_loss,validation_loss,validation_hole_psnr,learning_rate,seconds\n"
        )

    training_start = time.monotonic()
    for epoch in range(start_epoch, config.max_epochs):
        epoch_start = time.monotonic()
        train_loss = train_one_epoch(
            model,
            training_loader,
            optimizer,
            device,
            perceptual_network,
            config.perceptual_loss_weight,
        )
        train_seconds = time.monotonic() - epoch_start
        validation_loss, validation_psnr = evaluate(model, validation_loader, device)
        if config.learning_rate_schedule == "plateau":
            scheduler.step(validation_psnr)
        else:
            scheduler.step()

        seconds = time.monotonic() - epoch_start
        learning_rate = optimizer.param_groups[0]["lr"]
        with log_path.open("a", newline="") as log_file:
            csv.writer(log_file).writerow(
                [epoch + 1, train_loss, validation_loss, validation_psnr, learning_rate, seconds]
            )
        print(
            f"epoch {epoch + 1} train {train_loss:.4f} val {validation_loss:.4f} "
            f"hole PSNR {validation_psnr:.2f} dB lr {learning_rate:.1e} "
            f"({train_seconds:.0f}s training, {seconds - train_seconds:.0f}s validation)",
            flush=True,
        )

        if validation_psnr > best_psnr:
            best_psnr = validation_psnr
            save_checkpoint(model.state_dict(), best_checkpoint_path)
        save_checkpoint(
            {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "epoch": epoch + 1,
                "best_psnr": best_psnr,
            },
            last_checkpoint_path,
        )

        elapsed_hours = (time.monotonic() - training_start) / 3600
        if config.max_hours is not None and elapsed_hours > config.max_hours:
            break
    return best_psnr


def main() -> None:
    defaults = TrainingConfig(output_directory=Path())
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-directory", type=Path)
    parser.add_argument("--run-name")
    parser.add_argument("--image-limit", type=int, default=defaults.image_limit)
    parser.add_argument("--batch-size", type=int, default=defaults.batch_size)
    parser.add_argument("--samples-per-image", type=int, default=defaults.samples_per_image)
    parser.add_argument("--max-epochs", type=int, default=defaults.max_epochs)
    parser.add_argument("--max-hours", type=float, default=defaults.max_hours)
    parser.add_argument("--learning-rate", type=float, default=defaults.learning_rate)
    parser.add_argument(
        "--learning-rate-schedule",
        choices=LEARNING_RATE_SCHEDULES,
        default=defaults.learning_rate_schedule,
    )
    parser.add_argument(
        "--perceptual-loss-weight", type=float, default=defaults.perceptual_loss_weight
    )
    parser.add_argument("--base-channels", type=int, default=defaults.base_channels)
    parser.add_argument("--architecture", choices=ARCHITECTURES, default=defaults.architecture)
    parser.add_argument("--worker-count", type=int, default=defaults.worker_count)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--count-parameters", action="store_true")
    arguments = parser.parse_args()
    if arguments.count_parameters:
        model = InpaintingUNet(arguments.base_channels, arguments.architecture)
        print(f"{arguments.architecture}: {count_parameters(model):,} parameters")
        return
    settings = vars(arguments)
    settings.pop("count_parameters")
    run_name = settings.pop("run_name")
    if settings["output_directory"] is None:
        if arguments.resume:
            parser.error("--resume needs the --output-directory of the run to continue")
        settings["output_directory"] = new_run_directory(run_name)
    run_training(TrainingConfig(**settings))


if __name__ == "__main__":
    main()
