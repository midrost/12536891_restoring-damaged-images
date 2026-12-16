# Photo Restoration: Deep Learning vs. Classical Inpainting

## Motivation

Genealogy is my hobby, and I keep running into old photos that are damaged: scratches, stains, folds, missing corners. Some show family members, others show places. I'd like to build a tool that helps me repair them, and this project is a first step in that direction.

I won't use or publish any of my own family photos. For training and testing I use public datasets, and the demo only shows freely licensed images.

## 1. Idea and approach

The task is image inpainting. The model gets a damaged photo and a mask that marks the broken pixels, and it has to fill them in so the result looks like the original. To get training data I damage clean photos myself, so the original is always there to compare with and I don't have to label anything by hand.

My plan:

1. Write a damage generator that creates masks for different kinds of damage and different severities.
2. Run classical inpainting methods as baselines: Telea [1] and Navier-Stokes [2] from OpenCV, plus one patch-based method [3, 4] from an existing PatchMatch-based implementation.
3. Train a U-Net as the deep learning model. According to my research, it's a standard image-to-image network that takes the damaged image and the mask and outputs the repaired image. I'll start there and decide what to improve (loss function, mask-aware layers, a pretrained model) based on the results and the hardware I have.
4. Compare everything on the same damaged test images with the same metrics, split by damage type and severity, not just one average number.

My guess is that the classical methods do fine on thin scratches and fall apart on big missing areas, because there the content has to be invented.

**Topic:** restoring damaged photos by image inpainting

**Project type:** "Beat the classics"

**Metrics:** PSNR (Peak Signal-to-Noise Ratio), SSIM (Structural Similarity Index) and LPIPS (Learned Perceptual Image Patch Similarity). I compute each of them on the whole image and also only inside the damaged region, because most pixels of a damaged image are untouched and would hide a bad fill. The numbers for the damaged region are the main ones. I chose the above metrics because they seem to be present in most (if not all) of the papers so it is a good way to compare different approaches.

**If there's time left:** grayscale/sepia photos, tests on real scratched photos, and finding the damage automatically instead of getting the mask.

## 2. Dataset

The data is clean photos with masks applied on top.

**Photos.** The main source is DIV2K (800 training, 100 test and 100 validation images, about 2K resolution, https://data.vision.ee.ethz.ch/cvl/DIV2K/), cut into 256×256 crops. Optionally I'll add a small subset of ImageNet (https://www.image-net.org/index.php) as unseen test photos, to see how well the models generalise. I assign each source image to train, validation or test before cropping, so crops of the same photo never end up in two splits.

**Masks.** There are two sources:

- The NVIDIA Irregular Mask Dataset (https://research.nvidia.com/labs/adlr/publication/partialconv-inpainting/ and https://github.com/NVIDIA/partialconv), introduced in [5]. It has about 12,000 masks, grouped by how much of the image they cover. It's widely used, so my results can be compared with other papers.
- My own generator, because those masks look like blobs and not like real damage. It creates thin scratches, dust spots, stains, folds/tears and large missing regions at four severity levels, defined by how much of the image is damaged:
  - light (about 1-5%)
  - medium (about 5-15%)
  - heavy (about 15-30%)
  - extreme (about 30-50%).
    The levels are based on the kind of damage I've seen on old photos in genealogy, and I'll fix the exact bounds once the generator works. The extreme level is there to find the limit. With half of the image gone nobody can restore it faithfully, a model can only guess something plausible, so I treat it as a limit test and don't expect good results there.

The test masks are generated once with a fixed seed and saved, so all methods see exactly the same damage. The test generator uses slightly different settings than the training one (for example other scratch widths), so the evaluation isn't too optimistic.

**Size.** I'm not fixing numbers yet. I'll start with a small proof of concept (a few hundred crops) to check the generator, the baselines, the metrics and the training loop end to end, and then scale up as far as time and hardware allow.

## 3. Work breakdown

This follows the ECTS breakdown of the course (3 ECTS = 75 h).

| Task                                                                                                            | Hours  |
| --------------------------------------------------------------------------------------------------------------- | ------ |
| Dataset collection (DIV2K and NVIDIA masks, damage generator, test masks, splits)                               | 7      |
| Designing and building the network (reading papers, planning, U-Net, data loading, training loop, tests and CI) | 14     |
| Training and fine-tuning (U-Net and one improvement, running the baselines, evaluation)                         | 16     |
| Building the demo application                                                                                   | 8      |
| Writing the final report                                                                                        | 6      |
| Preparing the presentation                                                                                      | 4      |
| **Total**                                                                                                       | **55** |

The stretch goals are not in this estimate. If I start one, the time comes out of training and fine-tuning. I'll keep track of my actual hours and compare them with this table in the final report.

## 4. References

1. A. Telea, _An Image Inpainting Technique Based on the Fast Marching Method_, Journal of Graphics Tools 9(1), 23-34, 2004. DOI 10.1080/10867651.2004.10487596. https://www.researchgate.net/publication/238183352_An_Image_Inpainting_Technique_Based_on_the_Fast_Marching_Method
2. M. Bertalmío, A. L. Bertozzi, G. Sapiro, _Navier-Stokes, Fluid Dynamics, and Image and Video Inpainting_, CVPR 2001. https://ieeexplore.ieee.org/document/990497
3. A. Criminisi, P. Pérez, K. Toyama, _Region Filling and Object Removal by Exemplar-Based Image Inpainting_, IEEE Transactions on Image Processing, vol. 13, no. 9, pp. 1200-1212, Sept. 2004. https://ieeexplore.ieee.org/document/1323101
4. C. Barnes, E. Shechtman, A. Finkelstein, D. B. Goldman, _PatchMatch: A Randomized Correspondence Algorithm for Structural Image Editing_, ACM Transactions on Graphics (SIGGRAPH) 28(3), 2009. https://dl.acm.org/doi/10.1145/1531326.1531330
5. G. Liu, F. A. Reda, K. J. Shih, T.-C. Wang, A. Tao, B. Catanzaro, _Image Inpainting for Irregular Holes Using Partial Convolutions_, Proceedings of the European Conference on Computer Vision (ECCV) 2018 (introduces the NVIDIA mask dataset). https://arxiv.org/abs/1804.07723

## Licences

DIV2K is for academic research only and ImageNet for non-commercial research and education, which fits a course project. The repository contains no dataset images, only code and download instructions. The example photos in the demo will be CC-licensed or public domain.

## AI usage disclosure

While working on this README I used an AI assistant (Claude) for:

- **Research:** finding datasets and existing implementations, and looking up their licences and availability.
- **Idea sparring:** talking through project ideas and discussing what is and isn't feasible.
- **Wording:** helping me phrase the README so that it stays clear and easy to follow.

The ideas and decisions about the project are mine.

## Assignment 2

This section describes the implementation and the results. Everything was developed and run locally, there is no CI, the tests and the formatter are run by hand (commands below).

**What exists.** The damage generator makes scratches, dust, stains, folds and torn corners at the four severity levels from the plan, and it is mixed 50/50 with the NVIDIA masks during training. Images are split by image before cropping: 720 of the 800 DIV2K training images are used for training, 80 for validation, and the 100 official DIV2K validation images are my test set. The NVIDIA masks are split the same way (every tenth mask is a test mask, the next one a validation mask, the rest is for training). Three U-Nets are trained and compared with three classical methods on the same crops and masks, and everything is scored with PSNR, SSIM and LPIPS on the whole image and inside the hole only.

**Setup and how to run.** The Python version is fixed to 3.14 and all dependencies are pinned in `uv.lock`. PyTorch comes from the ROCm 7.1 index because I train on an AMD RX 9070 XT, on a different GPU the `[tool.uv.sources]` part of `pyproject.toml` has to be changed. The photos go to `data/DIV2K_train_HR` and `data/DIV2K_valid_HR`, the masks to `data/mask/testing_mask_dataset`, none of them are in the repository.

```
uv sync
uv run pytest
uv run ruff format src tests scripts
uv run ruff check src tests scripts

uv run python -m restoration.evaluate --checkpoint baseline_l1=runs/2026-12-14_00-16-00_baseline/best.pt --checkpoint cosine_perceptual=runs/2026-12-14_18-30-53_cosine_perceptual/best.pt --checkpoint gated=runs/2026-12-14_22-24-09_gated/best.pt
uv run python -m restoration.predict --image data/DIV2K_valid_HR/0802.png data/DIV2K_valid_HR/0826.png --severity heavy --checkpoint gated=runs/2026-12-14_22-24-09_gated/best.pt
uv run python scripts/plot_runs.py
```

The checkpoints are not in the repository, `evaluate` and `predict` need the weights from a GitHub release.

**The three networks.** All three get the damaged image and the mask as four input channels and return the restored image, and at test time the pixels outside the mask are copied back from the input, so only the hole is scored as the model's work. `baseline_l1` is a plain U-Net with 31.0M parameters, trained with an L1 loss that counts the hole six times as much as the rest, Adam with a learning rate of 2e-4 and a plateau schedule, for 176 epochs (6.0 hours). `cosine_perceptual` is the same network trained with a cosine schedule and an additional LPIPS loss (weight 0.5), for 50 epochs (2.4 hours). `gated` is the mask-aware network from the plan: every convolution is multiplied by a learned gate that also sees the mask at that resolution, so the network knows at every layer which pixels are real and which are missing. It has 59.3M parameters, uses the same L1 loss and a cosine schedule, and ran for 79 epochs (5.4 hours). One epoch is 7,200 random crops. Because the networks are different in size and in training recipe the comparison is not a clean ablation, and I compared them by training time and not by epoch count. The `gated` run crashed once with a GPU hang at epoch 60, I resumed it from its last checkpoint, and I stopped it at epoch 79 of the planned 90 to have time for the evaluation, so its cosine schedule did not reach the end.

These three runs are reruns: I deleted the logs of my first runs by mistake and trained everything again on 14 and 15 December, which is explained in [docs/lost-runs.md](docs/lost-runs.md), and all numbers in this README come from the reruns. Nobody has to train them again, but these are the settings of the reruns in case someone wants to (the run folders in `runs/` get a timestamp in their name, and the epochs and hours are the ones that were reached):

```
uv run python -m restoration.train --run-name baseline --learning-rate 2e-4 --max-hours 6
uv run python -m restoration.train --run-name cosine_perceptual --learning-rate 5e-4 --learning-rate-schedule cosine --perceptual-loss-weight 0.5 --max-epochs 50
uv run python -m restoration.train --run-name gated --architecture gated --learning-rate 3e-4 --learning-rate-schedule cosine --max-epochs 90 --max-hours 8
```

**Error metric, target and achieved value.** The main metric is PSNR inside the hole, the same metric is also reported as SSIM and LPIPS (inside the hole and over the whole image, see `docs/results/`). I set the target after the baseline had finished training, so it is not a prediction made in advance: the network has to be at least 1 dB better than the best classical method in hole PSNR, averaged over all test samples. The best classical method is Navier-Stokes with 23.18 dB. The baseline reaches 24.07 dB (+0.89 dB), which is just below the target, and the gated network reaches 24.77 dB (+1.59 dB), which is above it. The numbers are means over 1,500 test samples (100 images at 15 levels: the four synthetic severities, the five damage types at medium severity and the six NVIDIA mask groups), best value per column in bold.

| method | hole PSNR | hole SSIM | hole LPIPS | full PSNR | full SSIM | full LPIPS |
|---|---|---|---|---|---|---|
| Telea (radius 5) | 22.653 | 0.612 | 0.273 | 30.658 | 0.903 | 0.117 |
| Navier-Stokes (radius 10) | 23.182 | 0.623 | 0.270 | 31.167 | 0.906 | 0.115 |
| shift-map | 19.638 | 0.487 | 0.237 | 27.621 | 0.864 | 0.114 |
| baseline_l1 | 24.074 | 0.662 | 0.249 | 32.087 | 0.916 | 0.105 |
| cosine_perceptual | 23.511 | 0.640 | **0.228** | 31.524 | 0.910 | 0.097 |
| gated | **24.768** | **0.687** | 0.229 | **32.781** | **0.922** | **0.096** |

The table comes from the last folder in `docs/results/` (`2026-12-16_20-58-35`), which holds the final results of all methods, the other folders there are partial results from earlier evaluations of the reruns that I left in just in case, and they are not relevant for the numbers in this README.

The gated network has the best hole PSNR and SSIM at every one of the 15 levels, by about 1.4 to 1.6 dB over Navier-Stokes at every severity. Split by damage type (medium severity) the gain over Navier-Stokes is 1.1 dB for scratches, 2.0 dB for dust, 2.0 dB for stains, 1.3 dB for folds and 0.9 dB for torn corners. My guess in the plan was that the classical methods do fine on thin scratches and fall apart on large missing areas, and that is only half true: on scratches the plain baseline is not better than Navier-Stokes (28.18 against 28.14 dB), but the largest gains are on dust and stains and not on the corners, where the hole is the biggest and everybody is guessing. The LPIPS column tells a different story than PSNR: the network trained with the perceptual loss has the best hole LPIPS but a lower PSNR than the baseline, and the shift-map method is the worst by PSNR and SSIM but better in hole LPIPS than both the other classical methods and the baseline, because it copies real texture instead of blurring. The training curves are in `docs/plots/comparison.png` and a visual comparison of all methods on the same damaged crops is in `docs/figures/restoration.png`.

**What I did differently than planned.** I wanted a subset of ImageNet as extra unseen test photos, but I had trouble accessing the ImageNet website to get the images, so I did not use it. All results are therefore on DIV2K only, and the check on photos from a different source is missing.

I also planned to compare against a PatchMatch-based method. I spent about two hours trying to find an implementation I could use and did not find one I could verify. There is no reliable, auditable PatchMatch package for Python that I could find, only a few small packages from unknown authors, and I did not want to install them: with the attacks on PyPI in this past year and the amount of generated code that ends up in small packages, I did not trust them enough to run them on my machine. The patch-based method in the comparison is instead the shift-map inpainting from the `xphoto` module of OpenCV (`cv2.xphoto.inpaint` with `INPAINT_SHIFTMAP`). It is also a method that fills the hole with patches copied from the rest of the image, but it is not PatchMatch, so the claim in the plan that I test against PatchMatch does not hold. To get it I replaced `opencv-python-headless` with `opencv-contrib-python-headless` in the dependencies, which is maintained by the OpenCV project and which I already used for Telea and Navier-Stokes.

The mask-aware network uses gated convolutions and not partial convolutions from the paper I cited [5]. With 256 pixel crops and four downsampling steps a partial convolution network leaves a core of invalid pixels in holes wider than about 120 pixels, and gated convolutions do not have that problem. The test masks are not saved as files, they are generated from fixed random seeds, which gives the same masks in every run. The plan listed CI in the work breakdown, I decided to work only locally, so there is none. The test set is the official DIV2K validation set (100 images), the validation set for tuning comes from the training images.

**Time per task.** The estimates are the ones from the work breakdown above. The training hours are the time of the runs that are in `runs/`, the logs of my earlier runs got lost, which is described in [docs/lost-runs.md](docs/lost-runs.md), and the actual hours below include that work.

| Task | Estimate (h) | Actual (h) |
|---|---|---|
| Dataset collection (DIV2K and NVIDIA masks, damage generator, test masks, splits) | 7 | 5 |
| Designing and building the network (U-Net, data loading, training loop, tests) | 14 | 26 |
| Training and fine-tuning (three networks, baselines, evaluation) | 16 | ~40 initial + ~18 reruns |
| Searching for a PatchMatch implementation | not planned | about 2 |

![...](docs/figures/restoration.png)

**Tests and code quality.** The tests (`uv run pytest`, 177 tests) cover the damage masks, the splits and the NVIDIA mask loading, the dataset (pre-processing), the metrics and losses, the classical methods, the model including the gated layers, the evaluation, and the prediction output (post-processing). There is also a test that trains a tiny network for a few steps on the CPU on a handful of images. The code is formatted and checked with ruff, and the weights are not in the repository, they are too large for git and will be published as a GitHub release for the demo.

**AI usage in this assignment.** I used Claude (Claude Code) for the final form of the implementation. It helped me polish the final code and to make the scripts that run, train and evaluate the network (automation). With that being said, I implemented everything myself at the start and only started using Claude more heavily when the deadline started to approach. All results and decisions and inherently mine. All training and evaluation were also ran by myself and always under my supervision. In those cases Claude was only used to sift through the log data and to help me find anomalies faster.

**Licences.** The NVIDIA masks are released for non-commercial use (CC BY-NC-SA), which fits a course project, and as with the photos they are not part of the repository.
