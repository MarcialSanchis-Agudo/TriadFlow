# compare_fid_verbose.py
import argparse, os, time, numpy as np, torch, torchvision as tv
from tqdm import tqdm

from unet import UNetSmall
from triad_flow import TriadFlow
from utils import beta_schedule_linear
from fid import fid_from_stats  # we'll compute stats here with progress

def ensure_cifar10_stats(mu_path, sigma_path, device, verbose=True):
    if os.path.exists(mu_path) and os.path.exists(sigma_path):
        if verbose: print(f"[stats] Using cached: {mu_path}, {sigma_path}")
        return np.load(mu_path), np.load(sigma_path)
    if verbose: print("[stats] Building CIFAR-10 test stats (first run only)…")
    ds = tv.datasets.CIFAR10(root='./data', train=False, download=True, transform=tv.transforms.ToTensor())
    dl = torch.utils.data.DataLoader(ds, batch_size=256, shuffle=False, num_workers=2)
    Xs = []
    for x,_ in tqdm(dl, desc="Loading test set"):
        Xs.append(x)
    X = torch.cat(Xs, dim=0)  # [10000,3,32,32] in [0,1]
    mu, sigma = compute_stats_verbose(X, device, desc="Inception stats (test)")
    np.save(mu_path, mu); np.save(sigma_path, sigma)
    if verbose: print(f"[stats] Saved: {mu_path}, {sigma_path}")
    return mu, sigma

@torch.no_grad()
def ddpm_sampler_verbose(net, T, n, device, show_every=50):
    betas, alphas, alphas_cum = beta_schedule_linear(T, device=device)
    x = torch.randn(n, 3, 32, 32, device=device)
    net.eval()
    rng = range(T-1, -1, -1)
    pbar = tqdm(rng, desc=f"DDPM sampling (T={T})", miniters=max(1, T//100))
    for t in pbar:
        tt = torch.full((n,), t, device=device, dtype=torch.long)
        eps = net(x, tt)
        a_t = alphas[t]; ac = alphas_cum[t]; b_t = betas[t]
        if t > 0:
            mean = (1/torch.sqrt(a_t)) * (x - ((1 - a_t)/torch.sqrt(1 - ac)) * eps)
            x = mean + torch.sqrt(b_t) * torch.randn_like(x)
        else:
            x = (1/torch.sqrt(a_t)) * (x - ((1 - a_t)/torch.sqrt(1 - ac)) * eps)
    return (x.clamp(-1,1)+1)*0.5

@torch.no_grad()
def triad_sampler_verbose(net, n, nfe, device):
    x = torch.randn(n, 3, 32, 32, device=device)
    ts = torch.linspace(0, 1, nfe+1, device=device)
    net.eval()
    pbar = tqdm(range(nfe), desc=f"Triad sampling (NFE={nfe})")
    for i in pbar:
        t_mid = ((ts[i] + ts[i+1]) / 2.0).expand(n)
        v,_ = net(x, (t_mid*999).long())
        dt = (ts[i+1] - ts[i]).item()
        x = x + dt * v
    return (x.clamp(-1,1)+1)*0.5

@torch.no_grad()
def inception_model(device):
    m = tv.models.inception_v3(weights=tv.models.Inception_V3_Weights.DEFAULT)
    m.eval().to(device)
    hook_out = {}
    def hook(_, __, out): hook_out['feats'] = out
    handle = m.avgpool.register_forward_hook(hook)
    return m, handle, hook_out

@torch.no_grad()
def inception_feats_batch(x_bchw, model, hook_out, device):
    # x in [0,1], shape [B,3,H,W]; return pool3 features [B,2048]
    import torch.nn.functional as F
    x = F.interpolate(x_bchw, size=(299,299), mode='bilinear', align_corners=False)
    mean = torch.tensor([0.485,0.456,0.406], device=device)[None,:,None,None]
    std  = torch.tensor([0.229,0.224,0.225], device=device)[None,:,None,None]
    x = (x - mean) / std
    _ = model(x)  # hook captures avgpool output
    feats = hook_out['feats'].reshape(x.shape[0], -1).detach()
    return feats

@torch.no_grad()
def compute_stats_verbose(x_bchw, device, batch=256, desc="Inception stats"):
    m, handle, hook_out = inception_model(device)
    xs = []
    pbar = tqdm(range(0, x_bchw.size(0), batch), desc=desc)
    for i in pbar:
        feats = inception_feats_batch(x_bchw[i:i+batch].to(device), m, hook_out, device)
        xs.append(feats.cpu().numpy())
    handle.remove()
    X = np.concatenate(xs, axis=0)
    mu = X.mean(axis=0)
    sigma = np.cov(X, rowvar=False)
    return mu, sigma

def secs_per_img(elapsed, n): return elapsed / float(n)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ddpm_ckpt', required=True)
    ap.add_argument('--triad_ckpt', required=True)
    ap.add_argument('--n', type=int, default=2000)
    ap.add_argument('--nfe_list', type=int, nargs='+', default=[10,20,35])
    ap.add_argument('--stats_mu', default='cifar10_test_mu.npy')
    ap.add_argument('--stats_sigma', default='cifar10_test_sigma.npy')
    ap.add_argument('--csv', default='results_fid.csv')
    ap.add_argument('--ddpm_tiny', action='store_true')
    ap.add_argument('--triad_tiny', action='store_true')
    args = ap.parse_args()

    device = 'mps' if torch.backends.mps.is_available() else ('cuda' if torch.cuda.is_available() else 'cpu')
    os.makedirs(os.path.dirname(args.csv) or '.', exist_ok=True)

    print("[setup] Device:", device)
    mu_r, sigma_r = ensure_cifar10_stats(args.stats_mu, args.stats_sigma, device, verbose=True)

    rows = []

    # ----- DDPM -----
    print("\n[DDPM] Loading checkpoint and sampling…")
    ddpm_ckpt = torch.load(args.ddpm_ckpt, map_location=device)
    T = ddpm_ckpt.get('T', 1000)
    if args.ddpm_tiny:
        net_d = UNetSmall(in_ch=3, out_ch=3, base=48, ch_mult=(1,2), tdim=96, attn_levels=set()).to(device)
    else:
        net_d = UNetSmall(in_ch=3, out_ch=3).to(device)
    net_d.load_state_dict(ddpm_ckpt['model'])

    t0 = time.perf_counter()
    imgs_d = ddpm_sampler_verbose(net_d, T, args.n, device)
    t1 = time.perf_counter()
    print(f"[DDPM] Sampling done in {t1-t0:.1f}s; computing FID features…")
    mu_g, sigma_g = compute_stats_verbose(imgs_d, device, desc="Inception (DDPM)")
    fid = fid_from_stats(mu_g, sigma_g, mu_r, sigma_r)
    spi = secs_per_img(t1 - t0, args.n)
    rows.append(['DDPM', f'T={T}', T, args.n, fid, spi])
    print(f"[DDPM] FID={fid:.3f}  time/img={spi*1000:.2f} ms")

    # ----- Triad-Flow -----
    if args.triad_tiny:
        triad = TriadFlow(in_ch=3, base=48, tdim=96).to(device)
    else:
        triad = TriadFlow(in_ch=3).to(device)
    triad.load_state_dict(torch.load(args.triad_ckpt, map_location=device)['model'])

    for nfe in args.nfe_list:
        print(f"\n[Triad] Sampling with NFE={nfe}…")
        t0 = time.perf_counter()
        imgs_t = triad_sampler_verbose(triad, args.n, nfe, device)
        t1 = time.perf_counter()
        print(f"[Triad NFE={nfe}] Sampling done in {t1-t0:.1f}s; computing FID features…")
        mu_g, sigma_g = compute_stats_verbose(imgs_t, device, desc=f"Inception (Triad NFE={nfe})")
        fid = fid_from_stats(mu_g, sigma_g, mu_r, sigma_r)
        spi = secs_per_img(t1 - t0, args.n)
        rows.append(['Triad-Flow', f'NFE={nfe}', nfe, args.n, fid, spi])
        print(f"[Triad NFE={nfe}] FID={fid:.3f}  time/img={spi*1000:.2f} ms")

    # save CSV
    import csv
    with open(args.csv, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['model','setting','steps_or_nfe','n_samples','fid','sec_per_image'])
        for r in rows: w.writerow(r)
    print(f"\nSaved {args.csv}")
    for r in rows: print(r)

if __name__ == '__main__':
    main()
