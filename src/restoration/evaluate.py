import argparse
import csv
import json
import time
from collections import defaultdict
from collections.abc import Callable
from functools import partial
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from restoration.classical import inpaint_navier_stokes, inpaint_shift_map, inpaint_telea
from restoration.damage import DAMAGE_TYPES, TEST_SETTINGS, Severity, SyntheticMaskProvider
from restoration.dataset import InpaintingDataset
from restoration.metrics import (
    build_evaluation_lpips,
    full_image_lpips,
    full_image_psnr,
    full_image_ssim,
    masked_lpips,
    masked_psnr,
    masked_ssim,
)
from restoration.model import InpaintingUNet, composite_prediction
from restoration.nvidia_masks import (
    NvidiaMaskProvider,
    list_nvidia_mask_paths,
    split_nvidia_mask_paths,
)
from restoration.splits import list_image_paths, split_training_images
from restoration.train import TrainingConfig, new_run_directory

Restorer = Callable[[np.ndarray, np.ndarray], np.ndarray]

CROP_SIZE = 256
NVIDIA_COVERAGE_BUCKET_COUNT = 6
VALIDATION_MASK_SPLIT = 1
TEST_MASK_SPLIT = 2
VALIDATION_SEED = 5000
TEST_SEED = 9000
METRIC_NAMES = (
    "psnr_hole",
    "ssim_hole",
    "lpips_hole",
    "psnr_full",
    "ssim_full",
    "lpips_full",
)


def to_uint8_image(image: torch.Tensor) -> np.ndarray:
    return (image.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)


def to_float_batch(image: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(image).permute(2, 0, 1).float().div(255).unsqueeze(0)


def build_level_datasets(
    image_paths: list[Path], nvidia_mask_directory: Path | None, mask_split: int, seed: int
) -> dict[str, InpaintingDataset]:
    datasets = {}
    for index, severity in enumerate(Severity):
        provider = SyntheticMaskProvider((severity,), TEST_SETTINGS)
        datasets[f"synthetic_{severity.name.lower()}"] = InpaintingDataset(
            image_paths, CROP_SIZE, provider, fixed_seed=seed + index
        )
    for index, damage_type in enumerate(DAMAGE_TYPES):
        provider = SyntheticMaskProvider((Severity.MEDIUM,), TEST_SETTINGS, (damage_type,))
        datasets[f"type_{damage_type}"] = InpaintingDataset(
            image_paths, CROP_SIZE, provider, fixed_seed=seed + 20 + index
        )
    if nvidia_mask_directory is not None:
        for bucket in range(NVIDIA_COVERAGE_BUCKET_COUNT):
            bucket_paths = list_nvidia_mask_paths(nvidia_mask_directory, bucket)
            mask_paths = split_nvidia_mask_paths(bucket_paths)[mask_split]
            datasets[f"nvidia_bucket{bucket}"] = InpaintingDataset(
                image_paths,
                CROP_SIZE,
                NvidiaMaskProvider(mask_paths),
                fixed_seed=seed + 10 + bucket,
            )
    return datasets


def read_architecture(checkpoint_path: Path) -> str:
    config_path = checkpoint_path.parent / "config.json"
    if not config_path.exists():
        return "plain"
    return json.loads(config_path.read_text()).get("architecture", "plain")


def build_unet_restorer(
    checkpoint_path: Path, device: torch.device, base_channels: int, architecture: str = "plain"
) -> Restorer:
    model = InpaintingUNet(base_channels, architecture).to(device).eval()
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model"] if "model" in checkpoint else checkpoint)

    @torch.no_grad()
    def restore(damaged_image: np.ndarray, mask: np.ndarray) -> np.ndarray:
        damaged = to_float_batch(damaged_image).to(device)
        mask_batch = torch.from_numpy(mask)[None, None].float().to(device)
        restored = composite_prediction(model(damaged, mask_batch), damaged, mask_batch)
        return to_uint8_image(restored[0].cpu())

    return restore


def restore_sample(
    restorer: Restorer, dataset: InpaintingDataset, index: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    sample = dataset[index]
    target = to_uint8_image(sample["target_image"])
    mask = sample["mask"][0].bool().numpy()
    restored = restorer(to_uint8_image(sample["damaged_image"]), mask)
    return restored, target, mask


def score_sample(
    restored: np.ndarray,
    target: np.ndarray,
    mask: np.ndarray,
    lpips_network: Callable[..., torch.Tensor],
    device: torch.device,
) -> dict[str, float]:
    prediction = to_float_batch(restored).to(device)
    reference = to_float_batch(target).to(device)
    hole = torch.from_numpy(mask)[None, None].float().to(device)
    return {
        "psnr_hole": masked_psnr(prediction, reference, hole).item(),
        "ssim_hole": masked_ssim(prediction, reference, hole).item(),
        "lpips_hole": masked_lpips(lpips_network, prediction, reference, hole).item(),
        "psnr_full": full_image_psnr(prediction, reference).item(),
        "ssim_full": full_image_ssim(prediction, reference).item(),
        "lpips_full": full_image_lpips(lpips_network, prediction, reference).item(),
    }


def evaluate_restorer(
    method_name: str,
    restorer: Restorer,
    level_datasets: dict[str, InpaintingDataset],
    lpips_network: Callable[..., torch.Tensor],
    device: torch.device,
) -> list[dict]:
    rows = []
    sample_count = sum(len(dataset) for dataset in level_datasets.values())
    with tqdm(total=sample_count, desc=method_name, disable=None) as progress_bar:
        for level, dataset in level_datasets.items():
            progress_bar.set_postfix(level=level)
            for index in range(len(dataset)):
                restored, target, mask = restore_sample(restorer, dataset, index)
                scores = score_sample(restored, target, mask, lpips_network, device)
                rows.append(
                    {
                        "method": method_name,
                        "level": level,
                        "sample_index": index,
                        "hole_fraction": float(mask.mean()),
                        **scores,
                    }
                )
                progress_bar.update()
    return rows


def mean_hole_psnr(
    restorer: Restorer, level_datasets: dict[str, InpaintingDataset], description: str
) -> float:
    values = []
    sample_count = sum(len(dataset) for dataset in level_datasets.values())
    with tqdm(total=sample_count, desc=description, disable=None) as progress_bar:
        for dataset in level_datasets.values():
            for index in range(len(dataset)):
                restored, target, mask = restore_sample(restorer, dataset, index)
                hole = torch.from_numpy(mask)[None, None].float()
                values.append(
                    masked_psnr(to_float_batch(restored), to_float_batch(target), hole).item()
                )
                progress_bar.update()
    return float(np.mean(values))


def score_radii(
    method_name: str,
    inpaint: Callable[..., np.ndarray],
    radii: list[int],
    level_datasets: dict[str, InpaintingDataset],
) -> dict[int, float]:
    return {
        radius: mean_hole_psnr(
            partial(inpaint, radius=radius), level_datasets, f"{method_name} radius {radius}"
        )
        for radius in radii
    }


def summarize(rows: list[dict]) -> list[dict]:
    groups = defaultdict(list)
    for row in rows:
        groups[(row["method"], row["level"])].append(row)
    return [
        {
            "method": method,
            "level": level,
            "sample_count": len(group),
            **{name: float(np.mean([row[name] for row in group])) for name in METRIC_NAMES},
        }
        for (method, level), group in groups.items()
    ]


def _format_column(metric: str, values: list[float]) -> list[str]:
    best = min(values) if metric.startswith("lpips") else max(values)
    return [f"**{value:.3f}**" if value == best else f"{value:.3f}" for value in values]


def _format_table(
    methods: list[str],
    columns: dict[str, list[float]],
    title: str,
    metric_of_column: Callable[[str], str],
) -> str:
    formatted = {
        name: _format_column(metric_of_column(name), values) for name, values in columns.items()
    }
    lines = [
        title,
        "",
        "| method | " + " | ".join(columns) + " |",
        "|---|" + "---|" * len(columns),
    ]
    for position, method in enumerate(methods):
        cells = " | ".join(formatted[name][position] for name in columns)
        lines.append(f"| {method} | {cells} |")
    return "\n".join(lines)


def format_markdown_table(summary: list[dict], metric: str) -> str:
    methods = list(dict.fromkeys(row["method"] for row in summary))
    levels = list(dict.fromkeys(row["level"] for row in summary))
    values = {(row["method"], row["level"]): row[metric] for row in summary}
    columns = {level: [values[(method, level)] for method in methods] for level in levels}
    return _format_table(methods, columns, f"### {metric}", lambda level: metric)


def format_overall_table(rows: list[dict]) -> str:
    methods = list(dict.fromkeys(row["method"] for row in rows))
    columns = {
        metric: [
            float(np.mean([row[metric] for row in rows if row["method"] == method]))
            for method in methods
        ]
        for metric in METRIC_NAMES
    }
    return _format_table(methods, columns, "### mean over all samples", lambda metric: metric)


def write_rows(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-directory", type=Path, default=Path("data"))
    parser.add_argument(
        "--nvidia-mask-directory", type=Path, default=Path("data/mask/testing_mask_dataset")
    )
    parser.add_argument("--checkpoint", action="append", default=[], metavar="NAME=PATH")
    parser.add_argument("--base-channels", type=int, default=64)
    parser.add_argument("--radii", type=int, nargs="+", default=[2, 3, 5, 10])
    parser.add_argument("--image-limit", type=int)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output-directory", type=Path)
    arguments = parser.parse_args()

    device = torch.device(arguments.device)
    output_directory = arguments.output_directory or new_run_directory(
        None, runs_directory=Path("docs/results")
    )
    output_directory.mkdir(parents=True, exist_ok=True)

    split_defaults = TrainingConfig(output_directory=output_directory)
    training_images = list_image_paths(arguments.data_directory / "DIV2K_train_HR")
    _, validation_images = split_training_images(
        training_images, split_defaults.validation_image_count, split_defaults.seed
    )
    test_images = list_image_paths(arguments.data_directory / "DIV2K_valid_HR")[
        : arguments.image_limit
    ]
    validation_levels = build_level_datasets(
        validation_images[: arguments.image_limit],
        arguments.nvidia_mask_directory,
        VALIDATION_MASK_SPLIT,
        VALIDATION_SEED,
    )
    test_levels = build_level_datasets(
        test_images, arguments.nvidia_mask_directory, TEST_MASK_SPLIT, TEST_SEED
    )

    restorers = {}
    for name, inpaint in (("telea", inpaint_telea), ("navier_stokes", inpaint_navier_stokes)):
        scores = score_radii(name, inpaint, arguments.radii, validation_levels)
        radius = max(scores, key=scores.get)
        listing = ", ".join(f"{radius_}: {score:.2f} dB" for radius_, score in scores.items())
        print(f"{name} validation hole PSNR by radius -> {listing}; chose {radius}", flush=True)
        restorers[f"{name}_radius{radius}"] = partial(inpaint, radius=radius)
    restorers["shift_map"] = inpaint_shift_map
    for entry in arguments.checkpoint:
        name, path = entry.split("=", maxsplit=1)
        restorers[name] = build_unet_restorer(
            Path(path), device, arguments.base_channels, read_architecture(Path(path))
        )

    lpips_network = build_evaluation_lpips(device)
    rows = []
    for name, restorer in restorers.items():
        start = time.monotonic()
        rows.extend(evaluate_restorer(name, restorer, test_levels, lpips_network, device))
        print(f"{name}: {time.monotonic() - start:.0f} s", flush=True)

    write_rows(output_directory / "per_sample.csv", rows)
    summary = summarize(rows)
    write_rows(output_directory / "summary.csv", summary)
    tables = "\n\n".join(
        [format_overall_table(rows)]
        + [format_markdown_table(summary, metric) for metric in METRIC_NAMES]
    )
    (output_directory / "summary.md").write_text(tables + "\n")
    print(tables)


if __name__ == "__main__":
    main()
