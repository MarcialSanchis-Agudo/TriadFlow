# Triead/model_utils.py
import torch
from unet import UNetSmall
from triad_flow import TriadFlow

def _infer_ddpm_cfg_from_state(sd: dict):
    # Infer time embedding dim from first time-MLP weight: [hidden, tdim]
    t0 = sd.get('time_mlp.0.weight')
    tdim = int(t0.shape[1]) if t0 is not None else 256

    # Infer base channels from an early norm weight (layer width)
    w = sd.get('down_blocks.0.0.norm1.weight')
    base = int(w.numel()) if w is not None else 128

    # Infer ch_mult by scanning later blocks (crude but robust for 32x32)
    # If we see 4 stages (widths 1,2,2,2)*base -> (1,2,2,2), else fallback (1,2)
    # This is heuristic—good enough for our trained variants.
    ch_mult = (1, 2, 2, 2) if base >= 128 else (1, 2)

    # Attention levels: default to {2,3} for the larger net, else none
    attn_levels = {2, 3} if base >= 128 else set()

    return dict(in_ch=3, out_ch=3, base=base, ch_mult=tuple(ch_mult), tdim=tdim, attn_levels=attn_levels)

def build_ddpm_from_ckpt(ckpt_path: str, device: torch.device):
    ckpt = torch.load(ckpt_path, map_location='cpu')
    sd = ckpt['model']
    cfg = ckpt.get('cfg') or _infer_ddpm_cfg_from_state(sd)
    model = UNetSmall(
        in_ch=cfg.get('in_ch', 3),
        out_ch=cfg.get('out_ch', 3),
        base=cfg.get('base', 128),
        ch_mult=tuple(cfg.get('ch_mult', (1, 2, 2, 2))),
        tdim=cfg.get('tdim', 256),
        attn_levels=set(cfg.get('attn_levels', {2, 3}))
    ).to(device)
    # If minor key mismatches exist, allow non-strict load and warn
    try:
        model.load_state_dict(sd, strict=True)
    except RuntimeError as e:
        print("[warn] strict load failed; retrying with strict=False\n", e)
        missing, unexpected = model.load_state_dict(sd, strict=False)
        print("[warn] missing keys:", missing)
        print("[warn] unexpected keys:", unexpected)
    return model, ckpt.get('T', 1000)

def _infer_triad_cfg_from_state(sd: dict):
    # Try to grab backbone out channels from first conv
    base = 128
    for k, v in sd.items():
        if k.endswith('backbone.0.weight') or k.endswith('backbone.init.0.weight') or k.endswith('backbone.init.conv.weight'):
            base = int(v.shape[0])
            break
    tdim = 256
    return dict(in_ch=3, base=base, tdim=tdim)

def build_triad_from_ckpt(ckpt_path: str, device: torch.device):
    ckpt = torch.load(ckpt_path, map_location='cpu')
    sd = ckpt['model']
    cfg = ckpt.get('cfg') or _infer_triad_cfg_from_state(sd)
    model = TriadFlow(
        in_ch=cfg.get('in_ch', 3),
        base=cfg.get('base', 128),
        tdim=cfg.get('tdim', 256),
    ).to(device)
    try:
        model.load_state_dict(sd, strict=True)
    except RuntimeError as e:
        print("[warn] strict load failed; retrying with strict=False\n", e)
        missing, unexpected = model.load_state_dict(sd, strict=False)
        print("[warn] missing keys:", missing)
        print("[warn] unexpected keys:", unexpected)
    return model
