import argparse, os, torch
from PIL import Image
from triad_flow import TriadFlow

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
    ap.add_argument('--nfe', type=int, default=20)
    ap.add_argument('--schedule', choices=['linear','t2'], default='t2')
    ap.add_argument('--out', default='imgs_triad')
    args=ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    device = 'mps' if torch.backends.mps.is_available() else ('cuda' if torch.cuda.is_available() else 'cpu')
    net = TriadFlow(in_ch=3).to(device)
    net.load_state_dict(torch.load(args.ckpt, map_location=device)['model'])
    net.eval()

    x = torch.randn(args.n, 3, 32, 32, device=device)
    ts = torch.linspace(0, 1, args.nfe+1, device=device)
    with torch.no_grad():
        for i in range(args.nfe):
            t_mid = ((ts[i] + ts[i+1]) / 2.0).expand(args.n)
            v,_ = net(x, (t_mid*999).long())
            dt = (ts[i+1] - ts[i]).item()
            x = x + dt * v   # Euler; Heun/RK4 can improve

    x = (x.clamp(-1,1)+1)*0.5
    grid = make_grid(x, nrow=8).mul(255).byte().permute(1,2,0).cpu().numpy()
    Image.fromarray(grid).save(os.path.join(args.out, 'samples.png'))
    print("Saved", os.path.join(args.out, 'samples.png'))

if __name__ == '__main__':
    main()
