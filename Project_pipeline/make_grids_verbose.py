#!/usr/bin/env python3
# make_grids_verbose.py
import argparse, os, torch, torchvision as tv
from torchvision.utils import make_grid, save_image
import torch.nn.functional as F
from tqdm import tqdm

from model_utils import build_ddpm_from_ckpt, build_triad_from_ckpt
from utils import beta_schedule_linear

# ---------- helpers ----------
def ensure_dir(p):
    os.makedirs(os.path.dirname(p) or ".", exist_ok=True)

def to01(x):
    if x.min() < -0.01 or x.max() > 1.01:
        x = (x.clamp(-1,1)+1)*0.5
    return x.clamp(0,1)

@torch.no_grad()
def sobel_edge_strength(x01):
    # x01: [B,3,H,W] in [0,1]; returns mean Sobel magnitude (scalar)
    kx = torch.tensor([[-1,0,1],[-2,0,2],[-1,0,1]], dtype=torch.float32, device=x01.device).view(1,1,3,3)
    ky = torch.tensor([[-1,-2,-1],[0,0,0],[1,2,1]], dtype=torch.float32, device=x01.device).view(1,1,3,3)
    gray = 0.2989*x01[:,0:1] + 0.5870*x01[:,1:2] + 0.1140*x01[:,2:3]
    gx = F.conv2d(gray, kx, padding=1)
    gy = F.conv2d(gray, ky, padding=1)
    mag = torch.sqrt(gx*gx + gy*gy)
    return float(mag.mean().item())

# ---------- samplers ----------
# REPLACE your ddpm_sample_from_z() with this:
@torch.no_grad()
def ddpm_sample_from_z(net, T, z, steps=50, perstep_noise_seed=None):
    device = z.device
    n = z.size(0)
    betas, alphas, ac = beta_schedule_linear(T, device=device)
    tgrid = torch.linspace(T-1, 0, steps, dtype=torch.long, device=device)  # subsampled
    x = z.clone()
    net.eval()
    g = None
    if perstep_noise_seed is not None:
        g = torch.Generator(device=device).manual_seed(perstep_noise_seed)
    for t in tgrid.tolist():
        t = int(t)
        tt = torch.full((n,), t, device=device, dtype=torch.long)
        eps = net(x, tt)
        a_t = alphas[t]; ac_t = ac[t]; b_t = betas[t]
        if t > 0:
            mean = (1/torch.sqrt(a_t)) * (x - ((1 - a_t)/torch.sqrt(1 - ac_t)) * eps)
            noise = torch.randn(x.shape, dtype=x.dtype, device=device, generator=g) if g is not None else torch.randn_like(x)
            x = mean + torch.sqrt(b_t) * noise
        else:
            x = (1/torch.sqrt(a_t)) * (x - ((1 - a_t)/torch.sqrt(1 - ac_t)) * eps)
    return (x.clamp(-1,1)+1)*0.5


@torch.no_grad()
def triad_sample_from_z(net, z, nfe):  # Heun (RK2)
    device = z.device
    x = z.clone()
    ts = torch.linspace(0, 1, nfe+1, device=device)
    net.eval()
    for i in range(nfe):
        t0 = ts[i]; t1 = ts[i+1]; dt = (t1 - t0).item()
        tm = ((t0 + t1) * 0.5).expand(z.size(0))
        v_m, _ = net(x, (tm*999).long())
        x_euler = x + dt * v_m
        v_corr, _ = net(x_euler, (tm*999).long())
        x = x + 0.5 * dt * (v_m + v_corr)
    return (x.clamp(-1,1)+1)*0.5



def grid_and_save(t, path, nrow=8):
    ensure_dir(path)
    save_image(make_grid(t, nrow=nrow, padding=2), path)

# ---------- main ----------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ddpm_ckpt', required=True)
    ap.add_argument('--triad_ckpt', required=True)
    ap.add_argument('--n', type=int, default=64)       # grid = 8x8
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--ddpm_steps', type=int, default=50)

    # ADD to your ArgumentParser block:
    ap.add_argument('--ddpm_steps', type=int, default=50)
    ap.add_argument('--perstep_noise_seed', type=int, default=1234)  # DDPM per-step noise
    ap.add_argument('--nfe_list', type=int, nargs='+', default=[10,20,35])
    ap.add_argument('--outdir', default='figs')
    args = ap.parse_args()

    device = torch.device('mps' if torch.backends.mps.is_available()
                          else ('cuda' if torch.cuda.is_available() else 'cpu'))
    print(f"[device] {device}; seed={args.seed}")
    torch.manual_seed(args.seed)

    # shared initial noise for visual comparability
    z = torch.randn(args.n, 3, 32, 32, device=device)

    # load models (robust to config)
    ddpm, T = build_ddpm_from_ckpt(args.ddpm_ckpt, device)
    triad = build_triad_from_ckpt(args.triad_ckpt, device)

    # sample DDPM
    print("[DDPM] sampling…")
# REPLACE your call with:
    ddpm_imgs = ddpm_sample_from_z(ddpm, T, z, perstep_noise_seed=args.perstep_noise_seed, steps=args.ddpm_steps)
    ddpm_path = os.path.join(args.outdir, 'ddpm_grid.png')
    grid_and_save(ddpm_imgs, ddpm_path)
    print(f"[DDPM] saved {ddpm_path} | edge={sobel_edge_strength(ddpm_imgs):.4f}")

    # sample Triad at multiple NFEs
    triad_panels = []
    edge_scores = []
    for nfe in args.nfe_list:
        print(f"[Triad] sampling NFE={nfe}…")
        triad_imgs = triad_sample_from_z(triad, z, nfe)
        p = os.path.join(args.outdir, f'triad_grid_nfe{nfe}.png')
        grid_and_save(triad_imgs, p)
        e = sobel_edge_strength(triad_imgs)
        print(f"[Triad NFE={nfe}] saved {p} | edge={e:.4f}")
        triad_panels.append((nfe, triad_imgs, p))
        edge_scores.append((nfe, e))

    # side-by-side panel (first 16 images)
    with torch.no_grad():
        from torchvision.utils import make_grid
        k = min(16, args.n)
        rows = [make_grid(imgs[:k], nrow=8, padding=2) for nfe, imgs, _ in triad_panels]
        rows.append(make_grid(ddpm_imgs[:k], nrow=8, padding=2))
        panel = torch.cat(rows, dim=1)  # stack along height
        panel_path = os.path.join(args.outdir, 'compare_panel.png')
        ensure_dir(panel_path)
        save_image(panel, panel_path)
        print(f"[panel] saved {panel_path}")

    print("\nEdge-strength (↑ ~ sharper edges):")
    for nfe, e in edge_scores:
        print(f"  Triad NFE={nfe}: {e:.4f}")
    print(f"  DDPM T={T}: {sobel_edge_strength(ddpm_imgs):{'.4f'}}")

if __name__ == '__main__':
    main()
