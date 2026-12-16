### mean over all samples

| method | psnr_hole | ssim_hole | lpips_hole | psnr_full | ssim_full | lpips_full |
|---|---|---|---|---|---|---|
| telea_radius5 | 22.072 | 0.590 | 0.307 | 29.266 | 0.878 | 0.150 |
| navier_stokes_radius10 | 22.448 | 0.599 | 0.304 | 29.642 | 0.881 | 0.148 |
| shift_map | 18.989 | 0.462 | 0.270 | 26.169 | 0.830 | 0.144 |
| cosine_perceptual | **22.908** | **0.619** | **0.258** | **30.115** | **0.887** | **0.126** |

### psnr_hole

| method | synthetic_light | synthetic_medium | synthetic_heavy | synthetic_extreme | nvidia_bucket0 | nvidia_bucket1 | nvidia_bucket2 | nvidia_bucket3 | nvidia_bucket4 | nvidia_bucket5 |
|---|---|---|---|---|---|---|---|---|---|---|
| telea_radius5 | 24.003 | 22.526 | 21.866 | 20.406 | 24.151 | 24.466 | 21.484 | 21.272 | 20.778 | 19.772 |
| navier_stokes_radius10 | 24.794 | 23.167 | 22.226 | 20.838 | **24.468** | 24.896 | 21.803 | 21.370 | 20.876 | 20.038 |
| shift_map | 21.633 | 20.117 | 18.934 | 17.432 | 20.959 | 21.413 | 18.244 | 17.426 | 16.936 | 16.797 |
| cosine_perceptual | **24.937** | **23.398** | **22.772** | **21.450** | 24.464 | **24.996** | **22.572** | **22.278** | **21.588** | **20.622** |

### ssim_hole

| method | synthetic_light | synthetic_medium | synthetic_heavy | synthetic_extreme | nvidia_bucket0 | nvidia_bucket1 | nvidia_bucket2 | nvidia_bucket3 | nvidia_bucket4 | nvidia_bucket5 |
|---|---|---|---|---|---|---|---|---|---|---|
| telea_radius5 | 0.655 | 0.598 | 0.605 | 0.563 | 0.672 | 0.652 | 0.571 | 0.558 | 0.525 | 0.502 |
| navier_stokes_radius10 | 0.668 | 0.607 | 0.615 | 0.574 | 0.683 | 0.660 | 0.579 | 0.565 | 0.530 | 0.508 |
| shift_map | 0.543 | 0.494 | 0.481 | 0.418 | 0.550 | 0.524 | 0.431 | 0.418 | 0.381 | 0.377 |
| cosine_perceptual | **0.687** | **0.627** | **0.627** | **0.588** | **0.705** | **0.676** | **0.607** | **0.592** | **0.553** | **0.528** |

### lpips_hole

| method | synthetic_light | synthetic_medium | synthetic_heavy | synthetic_extreme | nvidia_bucket0 | nvidia_bucket1 | nvidia_bucket2 | nvidia_bucket3 | nvidia_bucket4 | nvidia_bucket5 |
|---|---|---|---|---|---|---|---|---|---|---|
| telea_radius5 | 0.170 | 0.266 | 0.295 | 0.349 | 0.139 | 0.227 | 0.305 | 0.377 | 0.430 | 0.516 |
| navier_stokes_radius10 | 0.165 | 0.265 | 0.292 | 0.344 | 0.137 | 0.223 | 0.301 | 0.372 | 0.426 | 0.514 |
| shift_map | 0.136 | **0.203** | **0.241** | 0.313 | 0.143 | 0.212 | 0.279 | 0.341 | 0.383 | **0.450** |
| cosine_perceptual | **0.130** | 0.217 | 0.248 | **0.293** | **0.111** | **0.186** | **0.248** | **0.316** | **0.367** | 0.464 |

### psnr_full

| method | synthetic_light | synthetic_medium | synthetic_heavy | synthetic_extreme | nvidia_bucket0 | nvidia_bucket1 | nvidia_bucket2 | nvidia_bucket3 | nvidia_bucket4 | nvidia_bucket5 |
|---|---|---|---|---|---|---|---|---|---|---|
| telea_radius5 | 38.170 | 31.969 | 27.998 | 24.255 | 36.729 | 32.910 | 27.748 | 26.009 | 24.424 | 22.452 |
| navier_stokes_radius10 | 38.962 | 32.610 | 28.358 | 24.687 | 37.047 | 33.339 | 28.067 | 26.107 | 24.522 | 22.719 |
| shift_map | 35.661 | 29.560 | 25.066 | 21.281 | 33.537 | 29.857 | 24.508 | 22.163 | 20.582 | 19.477 |
| cosine_perceptual | **39.104** | **32.840** | **28.904** | **25.299** | **37.180** | **33.439** | **28.836** | **27.015** | **25.234** | **23.303** |

### ssim_full

| method | synthetic_light | synthetic_medium | synthetic_heavy | synthetic_extreme | nvidia_bucket0 | nvidia_bucket1 | nvidia_bucket2 | nvidia_bucket3 | nvidia_bucket4 | nvidia_bucket5 |
|---|---|---|---|---|---|---|---|---|---|---|
| telea_radius5 | 0.983 | 0.948 | 0.891 | 0.803 | 0.976 | 0.942 | 0.887 | 0.841 | 0.784 | 0.723 |
| navier_stokes_radius10 | 0.984 | 0.950 | 0.895 | 0.810 | 0.977 | 0.945 | 0.891 | 0.844 | 0.788 | 0.727 |
| shift_map | 0.976 | 0.929 | 0.845 | 0.718 | 0.964 | 0.913 | 0.839 | 0.775 | 0.703 | 0.641 |
| cosine_perceptual | **0.985** | **0.953** | **0.898** | **0.816** | **0.979** | **0.947** | **0.898** | **0.854** | **0.798** | **0.739** |

### lpips_full

| method | synthetic_light | synthetic_medium | synthetic_heavy | synthetic_extreme | nvidia_bucket0 | nvidia_bucket1 | nvidia_bucket2 | nvidia_bucket3 | nvidia_bucket4 | nvidia_bucket5 |
|---|---|---|---|---|---|---|---|---|---|---|
| telea_radius5 | 0.017 | 0.058 | 0.126 | 0.221 | 0.027 | 0.072 | 0.138 | 0.211 | 0.277 | 0.358 |
| navier_stokes_radius10 | 0.016 | 0.057 | 0.123 | 0.216 | 0.026 | 0.070 | 0.136 | 0.209 | 0.274 | 0.357 |
| shift_map | 0.018 | 0.053 | 0.121 | 0.222 | 0.031 | 0.076 | 0.137 | 0.201 | 0.255 | 0.323 |
| cosine_perceptual | **0.013** | **0.046** | **0.103** | **0.182** | **0.021** | **0.058** | **0.110** | **0.174** | **0.234** | **0.317** |
