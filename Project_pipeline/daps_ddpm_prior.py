# daps_ddpm_prior.py
import torch
from model_utils import build_ddpm_from_ckpt   # returns (net, T_full)
from utils import beta_schedule_linear


class DDPMPrior:
    """
    DDPM prior for DAPS.

    Strategy:
      1) Treat current iterate x as "clean" x_0 in [-1,1].
      2) Forward-diffuse it to an intermediate noise level t_denoise.
      3) Run the standard DDPM reverse chain from t_denoise down to 0.
    """

    def __init__(self, ckpt_path, device, t_denoise=None):
        """
        Args:
            ckpt_path: checkpoint path.
            device: torch.device.
            t_denoise: integer timestep at which we start denoising
                       (0 <= t_denoise < T_full).
                       If None, default to 0.3 * T_full.
        """
        self.net, self.T_full = build_ddpm_from_ckpt(ckpt_path, device)
        self.net.eval()
        self.device = device

        # default denoising level: moderate noise
        if t_denoise is None:
            t_denoise = int(0.3 * self.T_full)
        self.t_denoise = int(max(1, min(self.T_full - 1, t_denoise)))

        # precompute full schedule once
        betas, alphas, ac = beta_schedule_linear(self.T_full, device=self.device)
        self._betas = betas          # [T]
        self._alphas = alphas        # [T]
        self._alphas_cum = ac        # [T]

    @torch.no_grad()
    def project(self, x):
        """
        x: [B,3,32,32] in [-1,1].

        Returns:
            Denoised / projected x in [-1,1].
        """
        x0 = x.to(self.device).clamp(-1, 1)
        B = x0.size(0)
        t0 = self.t_denoise

        # ---- Forward diffuse x0 -> x_t0 ----
        alpha_bar_t = self._alphas_cum[t0]
        # q(x_t | x_0) = sqrt(alpha_bar_t) x_0 + sqrt(1 - alpha_bar_t) eps
        eps = torch.randn_like(x0)
        x_t = torch.sqrt(alpha_bar_t) * x0 + torch.sqrt(1.0 - alpha_bar_t) * eps

        # ---- Reverse chain: t = t0 ... 0 ----
        for t in range(t0, -1, -1):
            tt = torch.full((B,), t, device=self.device, dtype=torch.long)
            eps_theta = self.net(x_t, tt)

            a_t = self._alphas[t]
            ac_t = self._alphas_cum[t]
            b_t = self._betas[t]

            if t > 0:
                mean = (1.0 / torch.sqrt(a_t)) * (
                    x_t - ((1.0 - a_t) / torch.sqrt(1.0 - ac_t)) * eps_theta
                )
                x_t = mean + torch.sqrt(b_t) * torch.randn_like(x_t)
            else:
                # final step: no added noise
                x_t = (1.0 / torch.sqrt(a_t)) * (
                    x_t - ((1.0 - a_t) / torch.sqrt(1.0 - ac_t)) * eps_theta
                )

        return x_t.clamp(-1, 1)
