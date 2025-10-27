# triad_flow.py
import torch, torch.nn as nn, torch.nn.functional as F
from unet import UNetSmall

def sobel_kernels(device, ch=1):
    kx = torch.tensor([[-1,0,1],[-2,0,2],[-1,0,1]], dtype=torch.float32, device=device).view(1,1,3,3)
    ky = torch.tensor([[-1,-2,-1],[0,0,0],[1,2,1]], dtype=torch.float32, device=device).view(1,1,3,3)
    return kx.repeat(ch,1,1,1), ky.repeat(ch,1,1,1)

def laplacian_kernel(device, ch=1):
    k = torch.tensor([[0,1,0],[1,-4,1],[0,1,0]], dtype=torch.float32, device=device).view(1,1,3,3)
    return k.repeat(ch,1,1,1)

@torch.no_grad()
def grad2d(u):
    """Channel-wise Sobel gradients. u: [B,C,H,W] -> dx,dy with same shape."""
    kx, ky = sobel_kernels(u.device, ch=u.size(1))
    dx = F.conv2d(u, kx, padding=1, groups=u.size(1))
    dy = F.conv2d(u, ky, padding=1, groups=u.size(1))
    return dx, dy

@torch.no_grad()
def lap2d(u):
    """Channel-wise 5-point Laplacian."""
    k = laplacian_kernel(u.device, ch=u.size(1))
    return F.conv2d(u, k, padding=1, groups=u.size(1))

class TriadFlow(nn.Module):
    """
    Image-space velocity with triad experts (all return 3 channels):
        v = w_exp * v_exp + w_ali * v_ali + w_expl * v_expl
      - v_exp  = Δ φ      (compressive-like, smooth transport)
      - v_ali  = ∂x ψ + ∂y ψ  (edge-/texture-aligned surrogate)
      - v_expl = sθ       (residual/denoising)
    Gates are sample-wise softmax scalars broadcast over channels/spatial.
    """
    def __init__(self, in_ch=3, base=128, tdim=256):
        super().__init__()
        # backbone emits a shared feature map
        self.backbone = UNetSmall(in_ch=in_ch, base=base, tdim=tdim, out_ch=base, attn_levels=set())
        C = base
        # Heads produce 3-channel tensors
        self.head_phi = nn.Conv2d(C, 3, 1)   # scalar field per channel -> laplacian
        self.head_psi = nn.Conv2d(C, 3, 1)   # scalar field per channel -> sobel directional deriv
        self.head_scr = nn.Conv2d(C, 3, 1)   # residual / denoising (free 3ch)
        # Sample-wise gate (3 logits -> softmax)
        self.gate     = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(C, 3, 1))

    def forward(self, x_t, t_idx):
        h = self.backbone(x_t, t_idx)        # [B,C,H,W]
        phi = self.head_phi(h)               # [B,3,H,W]
        psi = self.head_psi(h)               # [B,3,H,W]
        scr = self.head_scr(h)               # [B,3,H,W]

        # Expert 1: compressive-like (Laplacian of phi, per channel)
        v_exp = lap2d(phi)

        # Expert 2: edge-/texture-aligned surrogate (sum of Sobel grads)
        dpx, dpy = grad2d(psi)
        v_ali = dpx + dpy                    # [B,3,H,W], emphasizes edges/texture

        # Expert 3: residual
        v_expl = scr

        # Gates
        logits = self.gate(h).flatten(1)     # [B,3]
        w = torch.softmax(logits, dim=1)[:, :, None, None]  # [B,3,1,1]

        # Mix experts; gates are shared across RGB channels
        v = w[:,0:1]*v_exp + w[:,1:2]*v_ali + w[:,2:3]*v_expl
        return v, (v_exp, v_ali, v_expl, w)
