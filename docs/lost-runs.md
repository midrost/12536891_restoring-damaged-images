# Lost training logs

I deleted the logs of my first training runs by mistake. Because I assumed a rerun would give the same result, I trained the smoke test, the baseline, the cosine/perceptual runs and the gated runs again on 14-15 December 2026. Every log in `runs/` comes from those reruns, not from the original runs.

## What is and is not recorded

- The reruns are complete: `config.json`, `log.csv`, and the checkpoints (`best.pt`, `last.pt`) exist for each run. The epoch and best validation PSNR stored in each `last.pt` can be checked against the matching `log.csv`.
- The original logs are gone and have not been reconstructed. No file in this repository contains numbers for them.
- The reruns use the same settings as far as I remember. Training on ROCm with bf16 and parallel data loading is not bit-for-bit reproducible, so the rerun numbers can differ slightly from the originals.

The following comes from memory only. There is no log behind it.

- Start: around 28-29 November 2026.
- Baseline: I started with the baseline. Its early validation loss was worse; at best it was around 1.2. I then made improvements one at a time, and each time the final validation loss was a little better, until I reached the current baseline. The rerun baseline uses the same code and architecture as that final version.
- Cosine/perceptual and gated: each followed the same pattern, with several attempts that improved step by step until the versions now in `runs/`.
- Training time: roughly 40 hours for the original runs (estimated, because they ran overnight), plus about 18 hours for the reruns.
- Crashes: some of the reruns (cosine/perceptual and gated) crashed. I deleted the crashed runs and started them again, so only the completed runs are in `runs/`.
- Details I do not remember: the exact settings of the intermediate attempts and their individual results.
