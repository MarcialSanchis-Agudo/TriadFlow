import argparse, os, torch
from PIL import Image
from unet import UNetSmall
from utils import beta_schedule_linear

def make_grid(x, nrow=8):
    b,c,h,w = x.shape; ncol = (b + nrow - 1)//nrow
    canvas = torch.zeros(c, ncol*h, nrow*w, device=x.device)
    for i in range(b):
        r=i//nrow; c2=i%nrow
        canvas[:, r*h:(r+1)*h, c2*w:(c2+1)*w] = x[i]
    return canvas

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--n', type=int, default=64)
    ap.add_argument('--out', default='imgs_ddpm')
    args=ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    device = 'mps' if torch.backends.mps.is_available() else ('cuda' if torch.cuda.is_available() else 'cpu')
    ckpt = torch.load(args.ckpt, map_location=device)
    T = ckpt.get('T', 1000)
    betas, alphas, alphas_cum = beta_schedule_linear(T, device=device)

    net = UNetSmall(in_ch=3, out_ch=3).to(device)
    net.load_state_dict(ckpt['model'])
    net.eval()

    x = torch.randn(args.n, 3, 32, 32, device=device)
    with torch.no_grad():
        for t in reversed(range(T)):
            tt = torch.full((args.n,), t, device=device, dtype=torch.long)
            eps = net(x, tt)
            a_t = alphas[t]; ac = alphas_cum[t]; b_t = betas[t]
            if t > 0:
                mean = (1/torch.sqrt(a_t)) * (x - ((1 - a_t)/torch.sqrt(1 - ac)) * eps)
                x = mean + torch.sqrt(b_t) * torch.randn_like(x)
            else:
                x = (1/torch.sqrt(a_t)) * (x - ((1 - a_t)/torch.sqrt(1 - ac)) * eps)

    x = (x.clamp(-1,1)+1)*0.5
    grid = make_grid(x, nrow=8).mul(255).byte().permute(1,2,0).cpu().numpy()
    Image.fromarray(grid).save(os.path.join(args.out, 'samples.png'))
    print("Saved", os.path.join(args.out, 'samples.png'))

if __name__ == '__main__':
    main()
