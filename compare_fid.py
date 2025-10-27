# compare_fid.py (self-contained)
import argparse, os, time, numpy as np, torch, torchvision as tv
from unet import UNetSmall
from triad_flow import TriadFlow
from utils import beta_schedule_linear
from fid import compute_stats, fid_from_stats

def ensure_cifar10_stats(mu_path, sigma_path, device):
    if os.path.exists(mu_path) and os.path.exists(sigma_path):
        return np.load(mu_path), np.load(sigma_path)
    ds = tv.datasets.CIFAR10(root='./data', train=False, download=True, transform=tv.transforms.ToTensor())
    dl = torch.utils.data.DataLoader(ds, batch_size=256, shuffle=False, num_workers=2)
    xs = []
    for x,_ in dl: xs.append(x)
    X = torch.cat(xs, dim=0)  # [10000,3,32,32] in [0,1]
    mu, sigma = compute_stats(X, device)
    np.save(mu_path, mu); np.save(sigma_path, sigma)
    return mu, sigma

@torch.no_grad()
def ddpm_sampler_inline(net, T, n, device):
    betas, alphas, alphas_cum = beta_schedule_linear(T, device=device)
    x = torch.randn(n, 3, 32, 32, device=device)
    net.eval()
    for t in reversed(range(T)):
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
def triad_sampler_inline(net, n, nfe, device):
    x = torch.randn(n, 3, 32, 32, device=device)
    ts = torch.linspace(0, 1, nfe+1, device=device)
    net.eval()
    for i in range(nfe):
        t_mid = ((ts[i] + ts[i+1]) / 2.0).expand(n)
        v,_ = net(x, (t_mid*999).long())
        dt = (ts[i+1] - ts[i]).item()
        x = x + dt * v   # Euler; swap for Heun if you added it elsewhere
    return (x.clamp(-1,1)+1)*0.5

def secs_per_img(elapsed, n): return elapsed / float(n)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ddpm_ckpt', required=True)
    ap.add_argument('--triad_ckpt', required=True)
    ap.add_argument('--n', type=int, default=10000, help='#samples per method')
    ap.add_argument('--nfe_list', type=int, nargs='+', default=[10,20,35], help='Triad NFEs to test')
    ap.add_argument('--stats_mu', default='cifar10_test_mu.npy')
    ap.add_argument('--stats_sigma', default='cifar10_test_sigma.npy')
    ap.add_argument('--csv', default='results_fid.csv')
    args = ap.parse_args()

    device = 'mps' if torch.backends.mps.is_available() else ('cuda' if torch.cuda.is_available() else 'cpu')
    os.makedirs(os.path.dirname(args.csv) or '.', exist_ok=True)

    # reference CIFAR-10 test stats
    mu_r, sigma_r = ensure_cifar10_stats(args.stats_mu, args.stats_sigma, device)

    rows = []

    # ----- DDPM (1000 steps by default) -----
    ddpm_ckpt = torch.load(args.ddpm_ckpt, map_location=device)
    T = ddpm_ckpt.get('T', 1000)
    net_d = UNetSmall(in_ch=3, out_ch=3).to(device)
    net_d.load_state_dict(ddpm_ckpt['model'])
    torch.cuda.empty_cache() if torch.cuda.is_available() else None

    t0 = time.perf_counter()
    imgs_d = ddpm_sampler_inline(net_d, T, args.n, device)
    t1 = time.perf_counter()
    mu_g, sigma_g = compute_stats(imgs_d, device)
    fid = fid_from_stats(mu_g, sigma_g, mu_r, sigma_r)
    spi = secs_per_img(t1 - t0, args.n)
    rows.append(['DDPM', f'T={T}', T, args.n, fid, spi])
    print(f"[DDPM] FID={fid:.3f}  time/img={spi*1000:.2f} ms  (N={args.n}, steps={T})")

    # ----- Triad-Flow (various NFEs) -----
    triad = TriadFlow(in_ch=3).to(device)
    triad.load_state_dict(torch.load(args.triad_ckpt, map_location=device)['model'])

    for nfe in args.nfe_list:
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
        t0 = time.perf_counter()
        imgs_t = triad_sampler_inline(triad, args.n, nfe, device)
        t1 = time.perf_counter()
        mu_g, sigma_g = compute_stats(imgs_t, device)
        fid = fid_from_stats(mu_g, sigma_g, mu_r, sigma_r)
        spi = secs_per_img(t1 - t0, args.n)
        rows.append(['Triad-Flow', f'NFE={nfe}', nfe, args.n, fid, spi])
        print(f"[Triad NFE={nfe}] FID={fid:.3f}  time/img={spi*1000:.2f} ms  (N={args.n})")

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
