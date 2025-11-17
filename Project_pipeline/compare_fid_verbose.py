# compare_fid_verbose.py
import argparse, os, time, numpy as np, torch, torchvision as tv
from tqdm import tqdm

from unet import UNetSmall
from triad_flow import TriadFlow
from utils import beta_schedule_linear
from fid import fid_from_stats

# Prefer repo helpers if present
try:
    from model_utils import build_ddpm_from_ckpt, build_triad_from_ckpt
except Exception:
    build_ddpm_from_ckpt = None
    build_triad_from_ckpt = None

# --------------- Inception helpers ---------------
@torch.no_grad()
def inception_model(device):
    try:
        m = tv.models.inception_v3(weights=tv.models.Inception_V3_Weights.DEFAULT)
    except Exception as e:
        print(f"[warn] Inception weights not available ({e}); using uninitialized weights")
        m = tv.models.inception_v3(weights=None)
    m.eval().to(device)
    hook_out = {}
    def hook(_, __, out): hook_out['feats'] = out
    handle = m.avgpool.register_forward_hook(hook)
    return m, handle, hook_out


@torch.no_grad()
def inception_feats_batch(x_bchw, model, hook_out, device):
    import torch.nn.functional as F
    x = F.interpolate(x_bchw, size=(299, 299), mode='bilinear', align_corners=False)
    mean = torch.tensor([0.485,0.456,0.406], device=device)[None,:,None,None]
    std  = torch.tensor([0.229,0.224,0.225], device=device)[None,:,None,None]
    x = (x - mean) / std
    _ = model(x)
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

def ensure_cifar10_stats(mu_path, sigma_path, device, verbose=True):
    if os.path.exists(mu_path) and os.path.exists(sigma_path):
        if verbose: print(f"[stats] Using cached: {mu_path}, {sigma_path}")
        return np.load(mu_path), np.load(sigma_path)
    if verbose: print("[stats] Building CIFAR-10 test stats (first run only)…")
    ds = tv.datasets.CIFAR10(root='./data', train=False, download=True,
                             transform=tv.transforms.ToTensor())
    dl = torch.utils.data.DataLoader(ds, batch_size=256, shuffle=False, num_workers=2)
    Xs = []
    for x,_ in tqdm(dl, desc="Loading test set"):
        Xs.append(x)
    X = torch.cat(Xs, dim=0)
    mu, sigma = compute_stats_verbose(X, device, desc="Inception stats (test)")
    np.save(mu_path, mu); np.save(sigma_path, sigma)
    if verbose: print(f"[stats] Saved: {mu_path}, {sigma_path}")
    return mu, sigma

# --------------- Fallback builders (if helpers missing) ---------------
def _infer_unet_cfg_from_state(sd):
    """
    Minimal inference to match your larger DDPM UNet.
    """
    base = sd['in_conv.weight'].shape[0]  # 128 in your ckpt
    # time mlp dims
    t0_w = sd.get('time_mlp.0.weight', None)
    tdim = 256
    if t0_w is not None:
        # Linear(out,in) so in == tdim
        tdim = t0_w.shape[1]
    # attention: presence of q/k/v keys means those levels have attn
    attn_levels = set()
    for lvl in (0,1,2,3):
        if any(k.startswith(f'down_blocks.{lvl}.2.q') for k in sd.keys()):
            attn_levels.add(lvl)
    mid_attn = any(k.startswith('mid_attn.q') for k in sd.keys())
    # ch_mult: rough guess from channel growth; safe default (1,2,2,2)
    ch_mult = (1,2,2,2)
    return dict(base=base, tdim=tdim, ch_mult=ch_mult, attn_levels=attn_levels, mid_attn=mid_attn)

def _build_ddpm_from_ckpt_fallback(ckpt, device):
    sd = ckpt['model']
    cfg = ckpt.get('config', None)
    if isinstance(cfg, dict) and cfg.get('model_name','') == 'UNetSmall':
        # If your training saved exact args
        kwargs = cfg.get('model_kwargs', {})
    else:
        kwargs = _infer_unet_cfg_from_state(sd)
    net = UNetSmall(in_ch=3, out_ch=3, **kwargs).to(device)
    missing, unexpected = net.load_state_dict(sd, strict=False)
    if unexpected:
        print(f"[warn] unexpected keys ignored: {len(unexpected)}")
    if missing:
        print(f"[warn] missing keys not in ckpt: {len(missing)}")
    return net

def _build_triad_from_ckpt_fallback(path, device):
    ckpt = torch.load(path, map_location=device)
    sd = ckpt['model']
    # Try config first
    cfg = ckpt.get('config', {})
    kwargs = cfg.get('model_kwargs', {}) if isinstance(cfg, dict) else {}
    # Minimal inference if empty
    if not kwargs:
        # base width from first conv if present in your TriadFlow
        kwargs = dict(in_ch=3)
    net = TriadFlow(**kwargs).to(device)
    missing, unexpected = net.load_state_dict(sd, strict=False)
    if unexpected:
        print(f"[warn] unexpected keys (Triad) ignored: {len(unexpected)}")
    if missing:
        print(f"[warn] missing keys (Triad) not in ckpt: {len(missing)}")
    return net

# --------------- Samplers ---------------
@torch.no_grad()
def ddpm_sampler_verbose(net, T, n, device, steps=None):
    """
    Fast sampler: if `steps` < T, uniformly subsample reverse steps.
    """
    betas, alphas, alphas_cum = beta_schedule_linear(T, device=device)
    x = torch.randn(n, 3, 32, 32, device=device)
    net.eval()
    if steps is None or steps >= T:
        visit = list(range(T-1, -1, -1))
    else:
        import numpy as np
        visit = sorted(set(np.linspace(T-1, 0, steps, dtype=int).tolist()), reverse=True)
    pbar = tqdm(visit, desc=f"DDPM sampling (T={T}, steps={len(visit)})",
                miniters=max(1, max(len(visit)//100, 1)))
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

def secs_per_img(elapsed, n): return elapsed / float(n)

# --------------- Main ---------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ddpm_ckpt', required=True)
    ap.add_argument('--triad_ckpt', required=True)
    ap.add_argument('--n', type=int, default=2000)
    ap.add_argument('--ddpm_steps', type=int, default=50)
    ap.add_argument('--nfe_list', type=int, nargs='+', default=[10,20,35])
    ap.add_argument('--stats_mu', default='cifar10_test_mu.npy')
    ap.add_argument('--stats_sigma', default='cifar10_test_sigma.npy')
    ap.add_argument('--csv', default='results/cifar10_full.csv')
    ap.add_argument('--force_tiny', action='store_true', help="Force tiny UNet for debug")
    args = ap.parse_args()

    device = 'cuda' if torch.cuda.is_available() else ('mps' if torch.backends.mps.is_available() else 'cpu')
    os.makedirs(os.path.dirname(args.csv) or '.', exist_ok=True)

    print("[setup] Device:", device)
    mu_r, sigma_r = ensure_cifar10_stats(args.stats_mu, args.stats_sigma, device, verbose=True)

    rows = []

    # ----- DDPM -----
    print("\n[DDPM] Loading checkpoint and sampling…")
    ddpm_ckpt = torch.load(args.ddpm_ckpt, map_location=device)
    T = ddpm_ckpt.get('T', 1000)

# ----- DDPM -----
    print("\n[DDPM] Loading checkpoint and sampling…")
    # Only use helper with PATH; fall back to our loader if it fails
    if build_ddpm_from_ckpt is not None:
        try:
            net_d, T = build_ddpm_from_ckpt(args.ddpm_ckpt, device)  # your helper may return (net, T)
        except Exception as e:
            print(f"[warn] build_ddpm_from_ckpt failed: {e}  -> falling back")
            ddpm_ckpt = torch.load(args.ddpm_ckpt, map_location=device)
            T = ddpm_ckpt.get('T', 1000)
            net_d = _build_ddpm_from_ckpt_fallback(ddpm_ckpt, device)
    else:
        ddpm_ckpt = torch.load(args.ddpm_ckpt, map_location=device)
        T = ddpm_ckpt.get('T', 1000)
        net_d = _build_ddpm_from_ckpt_fallback(ddpm_ckpt, device)


    t0 = time.perf_counter()
    imgs_d = ddpm_sampler_verbose(net_d, T, args.n, device, steps=args.ddpm_steps)
    t1 = time.perf_counter()
    print(f"[DDPM] Sampling done in {t1-t0:.1f}s; computing FID features…")
    mu_g, sigma_g = compute_stats_verbose(imgs_d, device, desc="Inception (DDPM)")
    fid = fid_from_stats(mu_g, sigma_g, mu_r, sigma_r)
    spi = secs_per_img(t1 - t0, args.n)
    rows.append(['DDPM', f'T={T},steps={args.ddpm_steps}', args.ddpm_steps, args.n, fid, spi])
    print(f"[DDPM] FID={fid:.3f}  time/img={spi*1000:.2f} ms")

    # ----- Triad-Flow -----
    # ----- Triad-Flow -----
    print("\n[Triad] Loading checkpoint…")
    if build_triad_from_ckpt is not None:
        try:
            triad = build_triad_from_ckpt(args.triad_ckpt, device)
        except Exception as e:
            print(f"[warn] build_triad_from_ckpt failed: {e}  -> falling back")
            triad = _build_triad_from_ckpt_fallback(args.triad_ckpt, device)
    else:
        triad = _build_triad_from_ckpt_fallback(args.triad_ckpt, device)

    for nfe in args.nfe_list:
        print(f"[Triad] Sampling with NFE={nfe}…")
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
    os.makedirs(os.path.dirname(args.csv) or '.', exist_ok=True)
    with open(args.csv, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['model','setting','steps_or_nfe','n_samples','fid','sec_per_image'])
        for r in rows: w.writerow(r)
    print(f"\nSaved {args.csv}")
    for r in rows: print(r)

if __name__ == '__main__':
    main()
