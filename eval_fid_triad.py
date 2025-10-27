import argparse, torch, numpy as np
from sample_triad_flow import triad_sampler
from triad_flow import TriadFlow
from fid import compute_stats, fid_from_stats

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--n', type=int, default=10000)
    ap.add_argument('--nfe', type=int, default=20)
    ap.add_argument('--mu', default='cifar10_test_mu.npy')
    ap.add_argument('--sigma', default='cifar10_test_sigma.npy')
    args = ap.parse_args()

    device = 'mps' if torch.backends.mps.is_available() else ('cuda' if torch.cuda.is_available() else 'cpu')
    net = TriadFlow(in_ch=3).to(device)
    net.load_state_dict(torch.load(args.ckpt, map_location=device)['model'])

    with torch.no_grad():
        samples = triad_sampler(net, args.n, args.nfe, device)  # [N,3,32,32] in [0,1]
    mu_g, sigma_g = compute_stats(samples, device)
    mu_r, sigma_r = np.load(args.mu), np.load(args.sigma)
    fid = fid_from_stats(mu_g, sigma_g, mu_r, sigma_r)
    print(f'FID (Triad-Flow, {args.nfe} NFEs, {args.n} samples): {fid:.3f}')

if __name__=='__main__':
    main()
