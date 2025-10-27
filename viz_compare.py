import argparse, os, torch, torchvision as tv
from torchvision.utils import make_grid, save_image
import torch.nn.functional as F
from tqdm import tqdm

from unet import UNetSmall
from triad_flow import TriadFlow
from utils import beta_schedule_linear

# ---------- helpers ----------
def ensure_dir(p):
    os.makedirs(os.path.dirname(p) or ".", exist_ok=True)

def to01(x):
    # expects x in [-1,1] or [0,1]; clamp and map if needed
    if x.min() < -0.01 or x.max() > 1.01:
        x = (x.clamp(-1,1)+1)*0.5
    return x.clamp(0,1)

@torch.no_grad()
def sobel_edge_strength(x01):
    # x01: [B,3,H,W] in [0,1]; returns mean Sobel magnitude (scalar)
    kx = torch.tensor([[-1,0,1],[-2,0,2],[-1,0,1]], dtype=torch.float32, device=x01.device).view(1,1,3,3)
    ky = torch.tensor([[-1,-2,-1],[0,0,0],[1,2,1]], dtype=torch.float32, device=x01.device).view(1,1,3,3)
    # grayscale for simplicity
    gray = 0.2989*x01[:,0:1] + 0.5870*x01[:,1:2] + 0.1140*x01[:,2:3]
    gx = F.conv2d(gray, kx, padding=1)
    gy = F.conv2d(gray, ky, padding=1)
    mag = torch.sqrt(gx*gx + gy*gy)
    return float(mag.mean().item())

# ---------- samplers ----------
@torch.no_grad()
@torch.no_grad()
def ddpm_sample_from_z(net, T, z, perstep_noise_seed=None):
    device = z.device
    n = z.size(0)
    betas, alphas, ac = beta_schedule_linear(T, device=device)
    x = z.clone()
    net.eval()
    g = None
    if perstep_noise_seed is not None:
        g = torch.Generator(device=device).manual_seed(perstep_noise_seed)
    for t in range(T-1, -1, -1):
        tt = torch.full((n,), t, device=device, dtype=torch.long)
        eps = net(x, tt)
        a_t = alphas[t]; ac_t = ac[t]; b_t = betas[t]
        if t > 0:
            mean = (1/torch.sqrt(a_t)) * (x - ((1 - a_t)/torch.sqrt(1 - ac_t)) * eps)
            # ↓↓↓ compatibility fix ↓↓↓
            if g is not None:
                noise = torch.randn(x.shape, dtype=x.dtype, device=device, generator=g)
            else:
                noise = torch.randn_like(x)
            # ↑↑↑
            x = mean + torch.sqrt(b_t) * noise
        else:
            x = (1/torch.sqrt(a_t)) * (x - ((1 - a_t)/torch.sqrt(1 - ac_t)) * eps)
    return to01(x)


@torch.no_grad()
def triad_sample_from_z(net, z, nfe):
    device = z.device
    n = z.size(0)
    x = z.clone()
    ts = torch.linspace(0, 1, nfe+1, device=device)
    net.eval()
    for i in range(nfe):
        t_mid = ((ts[i] + ts[i+1]) / 2.0).expand(n)
        v,_ = net(x, (t_mid*999).long())
        dt = (ts[i+1] - ts[i]).item()
        x = x + dt * v
    return to01(x)

def build_ddpm(in_tiny):
    if in_tiny:
        return dict(base=48, ch_mult=(1,2), tdim=96, attn_levels=set())
    return dict()  # defaults

def build_triad(in_tiny):
    if in_tiny:
        return dict(base=48, tdim=96)
    return dict()

def grid_and_save(t, path, nrow=8):
    ensure_dir(path)
    save_image(make_grid(t, nrow=nrow, padding=2), path)

# ---------- main ----------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ddpm_ckpt', required=True)
    ap.add_argument('--triad_ckpt', required=True)
    ap.add_argument('--ddpm_tiny', action='store_true')
    ap.add_argument('--triad_tiny', action='store_true')
    ap.add_argument('--n', type=int, default=64)       # grid = 8x8
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--perstep_noise_seed', type=int, default=1234)  # DDPM per-step noise stream
    ap.add_argument('--nfe_list', type=int, nargs='+', default=[10,20,35])
    ap.add_argument('--outdir', default='figs')
    args = ap.parse_args()

    device = 'mps' if torch.backends.mps.is_available() else ('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[device] {device}; seed={args.seed}")
    torch.manual_seed(args.seed)

    # shared initial noise
    z = torch.randn(args.n, 3, 32, 32, device=device)

    # load models
    # DDPM
    ddpm_ckpt = torch.load(args.ddpm_ckpt, map_location=device)
    T = ddpm_ckpt.get('T', 1000)
    ddpm_kwargs = build_ddpm(args.ddpm_tiny)
    net_d = UNetSmall(in_ch=3, out_ch=3, **ddpm_kwargs).to(device)
    net_d.load_state_dict(ddpm_ckpt['model'])
    # Triad
    triad_kwargs = build_triad(args.triad_tiny)
    triad = TriadFlow(in_ch=3, **triad_kwargs).to(device)
    triad.load_state_dict(torch.load(args.triad_ckpt, map_location=device)['model'])

    # sample DDPM (this takes time; small n so OK)
    print("[DDPM] sampling…")
    ddpm_imgs = ddpm_sample_from_z(net_d, T, z, perstep_noise_seed=args.perstep_noise_seed)
    ddpm_path = os.path.join(args.outdir, 'ddpm_grid.png')
    grid_and_save(ddpm_imgs, ddpm_path)
    print(f"[DDPM] saved {ddpm_path} | edge={sobel_edge_strength(ddpm_imgs):.4f}")

    # sample Triad at multiple NFEs (fast)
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

    # make a side-by-side panel using the first 16 images for clarity
    with torch.no_grad():
        k = min(16, args.n)
        ddpm_top = ddpm_imgs[:k]
        rows = []
        for nfe, imgs, _ in triad_panels:
            rows.append(make_grid(imgs[:k], nrow=8, padding=2))
        # stack vertically: Triad rows then DDPM at bottom
        panel = torch.cat(rows + [make_grid(ddpm_top, nrow=8, padding=2)], dim=1)  # (C,H, W_cat) concat along height
        panel_path = os.path.join(args.outdir, 'compare_panel.png')
        ensure_dir(panel_path)
        save_image(panel, panel_path)
        print(f"[panel] saved {panel_path}")

    # print a tiny summary
    print("\nEdge-strength (↑ ~ sharper edges):")
    for nfe, e in edge_scores:
        print(f"  Triad NFE={nfe}: {e:.4f}")
    print(f"  DDPM T={T}: {sobel_edge_strength(ddpm_imgs):.4f}")

if __name__ == '__main__':
    main()
