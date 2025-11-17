#!/usr/bin/env python3
# run_cifar_inpaint_daps.py
#
# DAPS inpainting on CIFAR-10 using two priors:
#   - DDPMPrior  (short DDPM denoising starting from t = t_denoise)
#   - FastTriadPrior (Triad-Flow ODE prior with NFE steps)
#
# The script:
#   1) Takes one CIFAR-10 test batch.
#   2) Applies a centered square mask of side `--hole`.
#   3) Runs DAPS with each prior from the same initialization.
#   4) Saves grids and logs PSNR/MSE on the HOLE only.
#   5) Optionally appends metrics to a CSV for sweeps.

import argparse
import csv
import math
import os

import torch
import torchvision as tv
from torchvision.utils import make_grid, save_image

from daps_ddpm_prior import DDPMPrior
from daps_fast_prior import FastTriadPrior


# ---------- utils ----------

def to01(x_pm1: torch.Tensor) -> torch.Tensor:
    """Map [-1,1] tensor to [0,1] for visualization."""
    return (x_pm1.clamp(-1, 1) + 1.0) * 0.5


def save_grid(path: str, x_pm1: torch.Tensor, nrow: int = 8) -> None:
    """Save a grid of [-1,1] images to disk."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    save_image(make_grid(to01(x_pm1), nrow=nrow, padding=2), path)


def make_center_mask(b: int, h: int, w: int, hole: int = 12) -> torch.Tensor:
    """
    Create a binary mask with a central square hole.
    M = 1 on observed pixels, 0 inside the hole.
    """
    M = torch.ones(b, 1, h, w)
    y0 = (h - hole) // 2
    y1 = y0 + hole
    x0 = (w - hole) // 2
    x1 = x0 + hole
    M[:, :, y0:y1, x0:x1] = 0.0
    return M


def psnr_from_mse(mse: float, max_val: float = 2.0) -> float:
    """
    PSNR for signals whose dynamic range is [-1,1].
    max_val should be 2.0 in that case.
    """
    return 10.0 * math.log10((max_val ** 2) / mse)


# ---------- main ----------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--device', default='auto')

    ap.add_argument('--ddpm_ckpt', required=True)
    ap.add_argument('--triad_ckpt', required=True)
    ap.add_argument('--out', default='figs/inpaint')

    ap.add_argument('--K', type=int, default=30,
                    help='number of outer DAPS iterations')
    ap.add_argument('--lam', type=float, default=0.2,
                    help='data-consistency step size λ')

    # These are mostly for logging / sweeps; logic is inside the priors.
    ap.add_argument('--ddpm_steps', type=int, default=50,
                    help='(informational) nominal DDPM refresh steps')
    ap.add_argument('--nfe', type=int, default=20,
                    help='Triad NFEs per refresh')

    ap.add_argument('--smallT', type=int, default=200,
                    help='DDPM *denoising start timestep* t_denoise '
                         '(0=very clean, large≈noisy)')
    ap.add_argument('--batch', type=int, default=64)
    ap.add_argument('--hole', type=int, default=12,
                    help='center hole side (pixels)')
    ap.add_argument('--seed', type=int, default=42)

    ap.add_argument('--metrics_csv', default='',
                    help='optional CSV to write metrics into')
    ap.add_argument('--append_metrics', action='store_true',
                    help='append to CSV instead of overwriting')

    args = ap.parse_args()

    # ----- device -----
    if args.device == 'auto':
        if torch.cuda.is_available():
            device = torch.device('cuda')
        elif torch.backends.mps.is_available():
            device = torch.device('mps')
        else:
            device = torch.device('cpu')
    else:
        device = torch.device(args.device)

    print(f"[device] {device}")
    torch.manual_seed(args.seed)

    # ----- data: one CIFAR-10 test batch -----
    tfm = tv.transforms.Compose([
        tv.transforms.ToTensor(),  # [0,1]
        tv.transforms.Normalize((0.5, 0.5, 0.5),
                                (0.5, 0.5, 0.5)),  # -> [-1,1]
    ])
    ds = tv.datasets.CIFAR10(root='./data',
                             train=False,
                             download=True,
                             transform=tfm)
    dl = torch.utils.data.DataLoader(ds,
                                     batch_size=args.batch,
                                     shuffle=False)
    x_gt, _ = next(iter(dl))   # [-1,1]
    x_gt = x_gt.to(device)     # [B,3,32,32]

    B, C, H, W = x_gt.shape
    M = make_center_mask(B, H, W, hole=args.hole).to(device)   # [B,1,H,W]
    M3 = M.repeat(1, C, 1, 1)  # [B,3,H,W]

    # Observations: keep only the known pixels, zero in the hole.
    y = M3 * x_gt   # still in [-1,1]

    # Save ground truth and observed images (for qualitative inspection)
    os.makedirs(args.out, exist_ok=True)
    save_grid(os.path.join(args.out, 'gt.png'), x_gt)
    # holes will appear as mid-gray after mapping [-1,1] -> [0,1]
    y_vis = y + (1 - M3) * 0.0
    save_grid(os.path.join(args.out, 'obs_y.png'), y_vis)

    # ----- priors -----
    print("[DAPS] building priors…")

    # DDPM prior: forward-diffuse to t=t_denoise, then denoise back.
    # NOTE: your DDPMPrior __init__ should look like:
    #   DDPMPrior(ckpt_path, device, t_denoise=200, ...)
    ddpm_prior = DDPMPrior(
        args.ddpm_ckpt,
        device=device,
        t_denoise=args.smallT,   # reinterpret "smallT" as t_denoise
    )

    # Triad prior: deterministic ODE flow with NFE evaluations
    triad_prior = FastTriadPrior(
        args.triad_ckpt,
        device=device,
        nfe=args.nfe,
        noise=0.0,
    )

    # ----- DAPS loop (data fidelity -> prior refresh) -----

    def daps_loop(prior, x0: torch.Tensor) -> torch.Tensor:
        """
        Core DAPS iteration:
          x_{k+1/2} = x_k - λ M ⊙ (x_k - y)           (data consistency)
          x_{k+1}   = prior.project(x_{k+1/2})        (prior refresh)
        """
        x = x0.clone()
        for k in range(args.K):
            # gradient of 0.5 || M ⊙ (x - y) ||^2
            grad = M3 * (x - y)
            x = x - args.lam * grad
            x = prior.project(x)
        return x

    # Start from the observed image (standard for inpainting)
    x0 = y.clone()

    print("[DAPS] DDPM-prior run…")
    x_ddpm = daps_loop(ddpm_prior, x0)
    save_grid(os.path.join(args.out, 'recon_ddpm.png'), x_ddpm)

    print("[DAPS] Triad-prior run…")
    x_triad = daps_loop(triad_prior, x0)
    save_grid(os.path.join(args.out, 'recon_triad.png'), x_triad)

    # ----- metrics on the HOLE only -----
    with torch.no_grad():
        hole_mask = (M3 == 0.0)  # True only inside the missing region

        def hole_metrics(x_rec: torch.Tensor):
            err = (x_rec - x_gt) ** 2
            mse = err[hole_mask].mean().item()
            psnr = psnr_from_mse(mse, max_val=2.0)  # range [-1,1] -> max_val=2
            return mse, psnr

        mse_ddpm, psnr_ddpm = hole_metrics(x_ddpm)
        mse_triad, psnr_triad = hole_metrics(x_triad)

    print("[DAPS] computing metrics on masked region…")
    print(f"[DAPS] hole-MSE  DDPM : {mse_ddpm:.6e}")
    print(f"[DAPS] hole-MSE  Triad: {mse_triad:.6e}")
    print(f"[DAPS] hole-PSNR DDPM : {psnr_ddpm:.2f} dB")
    print(f"[DAPS] hole-PSNR Triad: {psnr_triad:.2f} dB")

    # ----- CSV logging -----
    if args.metrics_csv:
        csv_path = args.metrics_csv
        os.makedirs(os.path.dirname(csv_path) or ".", exist_ok=True)

        write_header = True
        if os.path.exists(csv_path) and args.append_metrics:
            write_header = False

        mode = 'a' if args.append_metrics and os.path.exists(csv_path) else 'w'
        with open(csv_path, mode, newline='') as f:
            writer = csv.writer(f)
            if write_header:
                writer.writerow([
                    "prior", "K", "lam", "nfe",
                    "ddpm_steps", "t_denoise",
                    "hole_mse", "hole_psnr_db",
                    "batch", "hole_size", "seed",
                ])

            writer.writerow([
                "DDPM", args.K, args.lam, "NA",
                args.ddpm_steps, args.smallT,
                mse_ddpm, psnr_ddpm,
                args.batch, args.hole, args.seed,
            ])

            writer.writerow([
                "Triad", args.K, args.lam, args.nfe,
                args.ddpm_steps, args.smallT,
                mse_triad, psnr_triad,
                args.batch, args.hole, args.seed,
            ])

        print(f"[DAPS] Metrics CSV: {csv_path}")

    print(f"[DAPS] Saved grids + metrics to {args.out}")


if __name__ == '__main__':
    main()
