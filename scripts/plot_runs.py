import csv
from pathlib import Path

import matplotlib.pyplot as plt

RUNS_DIRECTORY = Path("runs")
PLOTS_DIRECTORY = Path("docs/plots")

plt.switch_backend("Agg")


def read_log(path: Path) -> dict[str, list[float]]:
    with path.open() as log_file:
        rows = list(csv.DictReader(log_file))
    if not rows:
        return {}
    return {column: [float(row[column]) for row in rows] for column in rows[0]}


def plot_run(name: str, log: dict[str, list[float]]) -> None:
    figure, (loss_axes, psnr_axes, rate_axes) = plt.subplots(1, 3, figsize=(15, 4))
    loss_axes.plot(log["epoch"], log["train_loss"], label="train")
    loss_axes.plot(log["epoch"], log["validation_loss"], label="validation")
    loss_axes.set(title="Reconstruction loss", xlabel="epoch")
    loss_axes.legend()

    psnr_axes.plot(log["epoch"], log["validation_hole_psnr"])
    psnr_axes.set(title="Validation PSNR in the damaged region", xlabel="epoch", ylabel="dB")

    rate_axes.plot(log["epoch"], log["learning_rate"])
    rate_axes.set(title="Learning rate", xlabel="epoch", yscale="log")

    figure.suptitle(name)
    figure.tight_layout()
    figure.savefig(PLOTS_DIRECTORY / f"{name}.png", dpi=150)
    plt.close(figure)


def plot_comparison(logs: dict[str, dict[str, list[float]]]) -> None:
    figure, (psnr_axes, loss_axes) = plt.subplots(1, 2, figsize=(11, 4))
    for name, log in logs.items():
        psnr_axes.plot(log["epoch"], log["validation_hole_psnr"], label=name)
        loss_axes.plot(log["epoch"], log["validation_loss"], label=name)
    psnr_axes.set(title="Validation PSNR in the damaged region", xlabel="epoch", ylabel="dB")
    loss_axes.set(title="Validation reconstruction loss", xlabel="epoch")
    psnr_axes.legend()
    figure.tight_layout()
    figure.savefig(PLOTS_DIRECTORY / "comparison.png", dpi=150)
    plt.close(figure)


def main() -> None:
    PLOTS_DIRECTORY.mkdir(parents=True, exist_ok=True)
    logs = {path.parent.name: read_log(path) for path in sorted(RUNS_DIRECTORY.glob("*/log.csv"))}
    logs = {name: log for name, log in logs.items() if log}
    for name, log in logs.items():
        plot_run(name, log)
    if len(logs) > 1:
        plot_comparison(logs)
    print(f"wrote plots for {len(logs)} runs to {PLOTS_DIRECTORY}")


if __name__ == "__main__":
    main()
