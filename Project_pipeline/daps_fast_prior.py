# daps_fast_prior.py
import torch
from model_utils import build_triad_from_ckpt  # robust loader (no size-mismatch)


@torch.no_grad()
def heun_step_field(model, x, t0, t1):
    """
    Heun (RK2) update for Triad velocity field between t0->t1.

    Works for both forward (t1 > t0) and backward (t1 < t0) integration
    because dt can be negative.
    """
    dt = (t1 - t0).item()
    tm = ((t0 + t1) * 0.5).expand(x.size(0))
    v_m, _ = model(x, (tm * 999).long())         # predictor at mid
    x_e = x + dt * v_m
    v_c, _ = model(x_e, (tm * 999).long())       # corrector at same mid
    return x + 0.5 * dt * (v_m + v_c)


class FastTriadPrior:
    """
    Triad-Flow prior for DAPS.

    Strategy:
      1) Start from current x (in [-1,1], close to data).
      2) Integrate BACKWARDS in time (t=1 -> t=t_mid) to move toward noise.
      3) Add a small Gaussian perturbation in that "noisier" regime.
      4) Integrate FORWARD (t=t_mid -> t=1) back to the data manifold.

    This acts as a stochastic denoiser / projection operator.
    API: .project(x) -> refreshed x in [-1,1].
    """
    def __init__(self, ckpt_path, device, nfe=20, noise=0.1, t_mid=0.4):
        """
        Args:
            ckpt_path: Triad checkpoint path.
            device: torch.device.
            nfe: total NFEs (split equally backward/forward).
            noise: Gaussian noise level added in the middle of the loop.
            t_mid: mid time in [0,1] where we inject noise.
                   We integrate 1 -> t_mid -> 1.
        """
        self.net = build_triad_from_ckpt(ckpt_path, device)  # eval() inside
        self.net.eval()
        self.nfe = int(max(2, nfe))
        self.noise = float(noise)
        self.device = device
        self.t_mid = float(t_mid)

    @torch.no_grad()
    def project(self, x):
        """
        x: [B,3,32,32] in [-1,1].
        Returns: denoised / projected x in [-1,1].
        """
        z = x.to(self.device).clamp(-1, 1)

        # --- backward: from (near) data at t=1 down to a noisier regime t_mid ---
        n_back = self.nfe // 2
        ts_back = torch.linspace(1.0, self.t_mid, n_back + 1, device=self.device)
        for i in range(n_back):
            z = heun_step_field(self.net, z, ts_back[i], ts_back[i + 1])

        # --- add small noise in that noisier region ---
        if self.noise > 0.0:
            z = z + self.noise * torch.randn_like(z)

        # --- forward: from t_mid back to data at t=1 ---
        n_fwd = self.nfe - n_back
        ts_fwd = torch.linspace(self.t_mid, 1.0, n_fwd + 1, device=self.device)
        for i in range(n_fwd):
            z = heun_step_field(self.net, z, ts_fwd[i], ts_fwd[i + 1])

        return z.clamp(-1, 1)
