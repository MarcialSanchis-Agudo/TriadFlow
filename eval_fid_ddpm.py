import argparse, torch, numpy as np
from sample_ddpm import ddpm_sampler
from unet import UNetSmall
from utils import beta_schedule_linear
from fid import compute_stats, fid_from_stats

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--n', type=int, default=10000)
    ap.add_argument('--mu', default='cifar10_test_mu.npy')
    ap.add_argument('--sigma', default='cifar10_test_sigma.npy')
    args = ap.parse_args()

    device = 'mps' if torch.backends.mps.is_available() else ('cuda' if torch.cuda.is_available() else 'cpu')
    ckpt = torch.load(args.ckpt, map_location=device)
    T = ckpt.get('T', 1000)
    net = UNetSmall(in_ch=3, out_ch=3).to(device)
    net.load_state_dict(ckpt['model'])

    with torch.no_grad():
        samples = ddpm_sampler(net, T, args.n, device)  # [N,3,32,32] in [0,1]
    mu_g, sigma_g = compute_stats(samples, device)
    mu_r, sigma_r = np.load(args.mu), np.load(args.sigma)
    fid = fid_from_stats(mu_g, sigma_g, mu_r, sigma_r)
    print(f'FID (DDPM, {args.n} samples): {fid:.3f}')

if __name__=='__main__':
    main()
