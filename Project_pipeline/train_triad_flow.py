import argparse, os, torch, random
from tqdm import tqdm
from data import get_cifar10
from triad_flow import TriadFlow  # <- only TriadFlow now
import numpy as np

def grad_norm(u):
    # cheap smoothness regularizer: central differences
    dx = (u[..., :, 2:] - u[..., :, :-2]) * 0.5
    dy = (u[..., 2:, :] - u[..., :-2, :]) * 0.5
    return (dx.pow(2).mean() + dy.pow(2).mean())
    
def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data_root', default='./data')
    ap.add_argument('--epochs', type=int, default=20)
    ap.add_argument('--batch_size', type=int, default=128)
    ap.add_argument('--lr', type=float, default=2e-4)
    ap.add_argument('--schedule', choices=['linear','t2'], default='t2')
    ap.add_argument('--save_dir', default='runs/triad')
    ap.add_argument('--subset', type=int, default=5000)
    ap.add_argument('--img_size', type=int, default=32)
    ap.add_argument('--tiny', action='store_true')
    ap.add_argument('--max_steps', type=int, default=5000)
    ap.add_argument('--log_gates', action='store_true')
    ap.add_argument('--seed', type=int, default=0)      # <--- ADD THIS
    ap.add_argument('--nfe', type=int, default=20)      # <--- ACCEPT (no-op for training)
    args = ap.parse_args()

    set_seed(args.seed)                                 # <--- ADD THIS
    os.makedirs(args.save_dir, exist_ok=True)

    device = 'mps' if torch.backends.mps.is_available() else ('cuda' if torch.cuda.is_available() else 'cpu')

    dl = get_cifar10(
        args.data_root, args.batch_size, train=True,
        subset=args.subset, img_size=args.img_size, aug=True
    )

    # tiny vs full backbone
    base, tdim = (48, 96) if args.tiny else (128, 256)
    triad = TriadFlow(in_ch=3, base=base, tdim=tdim).to(device)
    opt = torch.optim.AdamW(triad.parameters(), lr=args.lr)

    step = 0
    for epoch in range(args.epochs):
        pbar = tqdm(dl, desc=f"Triad-Flow {epoch+1}/{args.epochs}")
        for x,_ in pbar:
            x = x.to(device)
            b = x.size(0)
            t = torch.rand(b, device=device)  # t ∈ [0,1)
            x0 = torch.randn_like(x)

            if args.schedule == 'linear':
                sig = t.view(b,1,1,1); dsig = torch.ones_like(sig)
            else:
                sig = (t**2).view(b,1,1,1); dsig = (2*t).view(b,1,1,1)

            x_t    = (1 - sig) * x0 + sig * x           # [B,3,H,W]
            u_star = dsig * (x - x0)                    # [B,3,H,W]

            v, (v_exp, v_ali, v_expl, w) = triad(x_t, (t*999).long())

            L_fm  = (v - u_star).pow(2).mean()
            L_reg = 1e-4 * (grad_norm(v_exp) + grad_norm(v_ali)) + 1e-5 * (v_expl.pow(2).mean())
            loss  = L_fm + L_reg

            opt.zero_grad(); loss.backward(); opt.step()
            if args.log_gates:
                # average gates over the batch, just for display
                gw = w.mean(dim=(0,2,3)).detach().cpu().tolist()  # [3]
                pbar.set_postfix(loss=f"{loss.item():.4f}", fm=f"{L_fm.item():.4f}",
                                 gates=f"exp:{gw[0]:.2f}, ali:{gw[1]:.2f}, res:{gw[2]:.2f}")
            else:
                pbar.set_postfix(loss=f"{loss.item():.4f}", fm=f"{L_fm.item():.4f}")

            step += 1
            if args.max_steps and step >= args.max_steps:
                torch.save({'model': triad.state_dict()}, os.path.join(args.save_dir, 'last.pt'))
                print(f"Reached max_steps={args.max_steps}; saved and exiting.")
                return

    torch.save({'model': triad.state_dict()}, os.path.join(args.save_dir, 'last.pt'))

if __name__=='__main__':
    main()
