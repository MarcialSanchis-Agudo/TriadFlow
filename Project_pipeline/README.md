# Triad-Flow + DAPS (Fast Priors)

This repo contains small, reproducible scripts to:
1. Train CIFAR-10 baselines: a DDPM and **Triad-Flow** (flow-matching with a three-expert velocity decomposition).
2. Compare **FID vs NFE** and runtime per image.
3. Reproduce **DAPS-style inpainting** on CIFAR-10 and swap priors (DDPM vs Triad-Flow).

## Folder layout
```
Triead/
  runs/                   # checkpoints & logs
  figs/                   # saved figures
  data/                   # CIFAR-10 cache
  results/                # CSVs, tables
  scripts/                # one-liner shell helpers
  *.py                    # training, sampling, DAPS adapters (your uploaded files)
```

## Quickstart

### 1) Train full CIFAR-10 models
```
make train_ddpm SAVE=runs/ddpm_full
make train_triad SAVE=runs/triad_full NFE=20
```

### 2) FID & runtime curves
```
make fid DDPM_CKPT=runs/ddpm_full/last.pt TRIAD_CKPT=runs/triad_full/last.pt N=10000 NFES="10 20 35" OUT=results/results_full.csv
```

### 3) Visual comparison grids
```
make viz DDPM_CKPT=runs/ddpm_full/last.pt TRIAD_CKPT=runs/triad_full/last.pt NFE=20 OUT=figs/compare_panel.png
```

### 4) DAPS-style inpainting (toy, CIFAR-10)
```
make inpaint DEVICE=mps TRIAD_CKPT=runs/triad_full/last.pt DDPM_CKPT=runs/ddpm_full/last.pt NFE=20 K=30 LAM=1.0 OUTDIR=figs/inpaint
```

### Metrics to report
- Generative: **FID(10k)**, optional IS, **sec/img**, curves **FID vs NFE** (Triad) and vs steps (DDPM).
- Inverse problems: **PSNR/SSIM/LPIPS**, runtime, success-rate on hard masks.

### Repro notes
- All commands are seed-stable by default (see scripts). Change `SEED` if needed.
- MPS/CPU works for toy runs; CUDA is recommended for full sweeps.

---

Created on: 2025-11-11

## Optional: Two-Field Mechanism Probe (MNIST)
This small experiment trains a UNet to invert a coupled (u, s) PDE forward process on MNIST.
It serves as a *mechanistic probe* for edge/dissipation behaviors related to Triad-Flow's align/exploit ideas.

Run:
```
make twofield
```

Outputs:
- `figs/model_C_wave_FIXED_u_field.png`
- `figs/model_C_wave_FIXED_s_field.png`

(Headless plotting is enabled; no GUI required.)


## Why CIFAR-10 and Inception-V3 (not DINOv3)
For **generative modeling and FID**, the community standard is CIFAR-10 (32×32) for fast iteration and **Inception-V3 pool3** features for FID.  
DAPS itself reports results on **FFHQ256/ImageNet256** using diffusion **priors**, not DINOv3. Using DINOv3 features would break comparability for FID and is not part of DAPS.

- Reproduce DAPS: use FFHQ256/ImageNet256 with the official repo and diffusion priors.
- Train/evaluate Triad-Flow: use CIFAR-10 for curves & ablations; optionally scale to 256×256 later.
