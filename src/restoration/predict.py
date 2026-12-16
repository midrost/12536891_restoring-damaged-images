import argparse
from functools import partial
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from restoration.classical import inpaint_navier_stokes, inpaint_shift_map, inpaint_telea
from restoration.damage import TEST_SETTINGS, Severity, SyntheticMaskProvider
from restoration.dataset import InpaintingDataset
from restoration.evaluate import (
    CROP_SIZE,
    Restorer,
    build_unet_restorer,
    read_architecture,
    restore_sample,
    to_uint8_image,
)

LABEL_HEIGHT = 30
ROW_LABEL_WIDTH = 150
GAP = 12
FONT_SIZE = 16


def build_comparison_grid(rows: list[tuple[str, dict[str, np.ndarray]]]) -> Image.Image:
    panel_height, panel_width = next(iter(rows[0][1].values())).shape[:2]
    column_count = len(rows[0][1])
    grid = Image.new(
        "RGB",
        (
            ROW_LABEL_WIDTH + column_count * (panel_width + GAP),
            LABEL_HEIGHT + len(rows) * (panel_height + GAP),
        ),
        "white",
    )
    drawing = ImageDraw.Draw(grid)
    font = ImageFont.load_default(FONT_SIZE)
    for row_index, (row_label, panels) in enumerate(rows):
        top = LABEL_HEIGHT + row_index * (panel_height + GAP)
        drawing.text((4, top + panel_height // 2), row_label, fill="black", font=font)
        for column_index, (label, image) in enumerate(panels.items()):
            left = ROW_LABEL_WIDTH + column_index * (panel_width + GAP)
            grid.paste(Image.fromarray(image), (left, top))
            drawing.rectangle(
                (left - 1, top - 1, left + panel_width, top + panel_height), outline="gray"
            )
            if row_index == 0:
                drawing.text((left, 6), label, fill="black", font=font)
    return grid


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", type=Path, nargs="+", required=True)
    parser.add_argument("--checkpoint", action="append", default=[], metavar="NAME=PATH")
    parser.add_argument(
        "--severity",
        nargs="+",
        choices=[level.name.lower() for level in Severity],
        default=["heavy"],
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--telea-radius", type=int, default=5)
    parser.add_argument("--navier-stokes-radius", type=int, default=10)
    parser.add_argument("--base-channels", type=int, default=64)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", type=Path, default=Path("docs/figures/restoration.png"))
    arguments = parser.parse_args()

    restorers: dict[str, Restorer] = {
        "telea": partial(inpaint_telea, radius=arguments.telea_radius),
        "navier_stokes": partial(inpaint_navier_stokes, radius=arguments.navier_stokes_radius),
        "shift_map": inpaint_shift_map,
    }
    device = torch.device(arguments.device)
    for entry in arguments.checkpoint:
        name, path = entry.split("=", maxsplit=1)
        restorers[name] = build_unet_restorer(
            Path(path), device, arguments.base_channels, read_architecture(Path(path))
        )

    rows = []
    for image_path in arguments.image:
        for severity_name in arguments.severity:
            dataset = InpaintingDataset(
                [image_path],
                CROP_SIZE,
                SyntheticMaskProvider((Severity[severity_name.upper()],), TEST_SETTINGS),
                fixed_seed=arguments.seed + len(rows),
            )
            row = {"damaged": to_uint8_image(dataset[0]["damaged_image"])}
            for name, restorer in restorers.items():
                row[name], target, _ = restore_sample(restorer, dataset, 0)
            row["original"] = target
            rows.append((f"{image_path.stem}\n{severity_name}", row))

    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    build_comparison_grid(rows).save(arguments.output)
    print(f"wrote {arguments.output}")


if __name__ == "__main__":
    main()
