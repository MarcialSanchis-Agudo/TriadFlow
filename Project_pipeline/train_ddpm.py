import argparse, os, torch, random
from tqdm import tqdm
from data import get_cifar10
from unet import UNetSmall
from utils import beta_schedule_linear
import numpy as np

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--data_root', default='./data')
    ap.add_argument('--epochs', type=int, default=20)            # fewer by default
    ap.add_argument('--batch_size', type=int, default=128)
    ap.add_argument('--lr', type=float, default=2e-4)
    ap.add_argument('--T', type=int, default=1000)
    ap.add_argument('--save_dir', default='runs/ddpm')
    ap.add_argument('--subset', type=int, default=5000)          # train on first 5k for speed
    ap.add_argument('--img_size', type=int, default=32)
    ap.add_argument('--tiny', action='store_true')               # tiny net
    ap.add_argument('--no_attn', action='store_true')
    ap.add_argument('--max_steps', type=int, default=5000)       # cap total steps
    ap.add_argument('--seed', type=int, default=0)      # <--- ADD THIS
    args = ap.parse_args()

    set_seed(args.seed)                                 # <--- ADD THIS
    os.makedirs(args.save_dir, exist_ok=True)

    device = 'mps' if torch.backends.mps.is_available() else ('cuda' if torch.cuda.is_available() else 'cpu')
    dl = get_cifar10(args.data_root, args.batch_size, train=True, subset=args.subset, img_size=args.img_size, aug=True)

    # tiny config
    if args.tiny:
        base, ch_mult, tdim = 48, (1,2), 96
        attn_levels = set()
    else:
        base, ch_mult, tdim = 128, (1,2,2,2), 256
        attn_levels = set() if args.no_attn else {2,3}

    net = UNetSmall(in_ch=3, out_ch=3, base=base, ch_mult=ch_mult, tdim=tdim, attn_levels=attn_levels).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr)

    betas, alphas, alphas_cum = beta_schedule_linear(args.T, device=device)
    sqrt_ac = torch.sqrt(alphas_cum)
    sqrt_om = torch.sqrt(1 - alphas_cum)

    step = 0
    for epoch in range(args.epochs):
        pbar = tqdm(dl, desc=f"DDPM {epoch+1}/{args.epochs}")
        for x,_ in pbar:
            x = x.to(device)
            b = x.size(0)
            t = torch.randint(0, args.T, (b,), device=device)
            noise = torch.randn_like(x)
            xt = sqrt_ac[t,None,None,None]*x + sqrt_om[t,None,None,None]*noise
            pred = net(xt, t)
            loss = (pred - noise).pow(2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
            pbar.set_postfix(loss=f"{loss.item():.4f}")
            step += 1
            if args.max_steps and step >= args.max_steps:
                torch.save({'model': net.state_dict(), 'T': args.T}, os.path.join(args.save_dir, 'last.pt'))
                print(f"Reached max_steps={args.max_steps}; saved and exiting.")
                return
    torch.save({'model': net.state_dict(), 'T': args.T}, os.path.join(args.save_dir, 'last.pt'))

if __name__=='__main__': main()
