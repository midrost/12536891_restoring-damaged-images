# Time log

Estimates are from the work breakdown in the README (A1). Actual hours are the ones from the Assignment 2 section of the README.

| Task | Estimate (h) | Actual (h) | Notes |
|---|---|---|---|
| Dataset collection (DIV2K and NVIDIA masks, damage generator, test masks, splits) | 7 | 5 | |
| Designing and building the network (U-Net, data loading, training loop, tests) | 14 | 26 | |
| Training and fine-tuning (three networks, baselines, evaluation) | 16 | ~40 initial + ~18 reruns = ~58 | mostly unattended GPU time, overnight; the initial logs were lost, see `lost-runs.md` |
| Searching for a PatchMatch implementation | not planned | ~2 | no implementation I could trust, see the README |

## Totals

| | Estimate (h) | Actual (h) |
|---|---|---|
| Actual work (without the unattended training time) | 37 | ~33 |
| Actual work plus training | 37 | ~91 |

The actual work is the first, second and fourth row (5 + 26 + 2). The training row is counted only in the second line, because most of it ran unattended.

The run times of the three reruns that are in `runs/` (from their `log.csv`): baseline 6.0 h (176 epochs), cosine_perceptual 2.4 h (50 epochs), gated 5.4 h (79 epochs), together ~14 h (not counting the rare crashes and restarts).
