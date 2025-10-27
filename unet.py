import torch, torch.nn as nn, torch.nn.functional as F
from utils import get_timestep_embedding

def conv3x3(in_ch, out_ch, stride=1):
    return nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1)

def group_norm(c):
    # pick the largest divisor of c from this list; fall back to 1
    for g in [32, 16, 8, 4, 2, 1]:
        if c % g == 0:
            return nn.GroupNorm(g, c)
    return nn.GroupNorm(1, c)

class ResBlock(nn.Module):
    def __init__(self, in_ch, out_ch, tdim):
        super().__init__()
        self.norm1 = group_norm(in_ch)
        self.conv1 = conv3x3(in_ch, out_ch)
        self.emb   = nn.Linear(tdim, out_ch)
        self.norm2 = group_norm(out_ch)
        self.conv2 = conv3x3(out_ch, out_ch)
        self.skip  = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()
    def forward(self, x, t_emb):
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.emb(F.silu(t_emb))[:, :, None, None]
        h = self.conv2(F.silu(self.norm2(h)))
        return h + self.skip(x)

class SelfAttention(nn.Module):
    def __init__(self, ch, heads=4):
        super().__init__()
        self.heads = heads
        self.q = nn.Conv2d(ch, ch, 1); self.k = nn.Conv2d(ch, ch, 1); self.v = nn.Conv2d(ch, ch, 1)
        self.proj = nn.Conv2d(ch, ch, 1)
    def forward(self, x):
        b,c,h,w = x.shape; d = max(1, c // self.heads)
        q = self.q(x).reshape(b, self.heads, d, h*w).permute(0,1,3,2)
        k = self.k(x).reshape(b, self.heads, d, h*w)
        v = self.v(x).reshape(b, self.heads, d, h*w).permute(0,1,3,2)
        attn = (q @ k) / (d ** 0.5)
        attn = attn.softmax(dim=-1)
        out  = (attn @ v).permute(0,1,3,2).reshape(b,c,h,w)
        return self.proj(out)

class UNetSmall(nn.Module):
    """
    Clean U-Net for small images with optional attention.
    - ch_mult controls depth/width (e.g., tiny=(1,2))
    - attn_levels: set() for none, or {2,3,...} to enable at those levels
    """
    def __init__(self, in_ch=3, base=64, ch_mult=(1,2,2,2), tdim=128, out_ch=3, attn_levels=()):
        super().__init__()
        self.tdim = tdim
        self.in_conv  = conv3x3(in_ch, base)
        self.time_mlp = nn.Sequential(nn.Linear(tdim, tdim*2), nn.SiLU(), nn.Linear(tdim*2, tdim))

        chs = [base * m for m in ch_mult]
        nL = len(chs)

        # Down path
        self.down_blocks = nn.ModuleList()
        self.downsamples = nn.ModuleList()
        ch_in = base
        for i in range(nL):
            ch_out = chs[i]
            blocks = nn.ModuleList([
                ResBlock(ch_in, ch_out, tdim),
                ResBlock(ch_out, ch_out, tdim),
                (SelfAttention(ch_out) if i in attn_levels else nn.Identity())
            ])
            self.down_blocks.append(blocks)
            ch_in = ch_out
            if i != nL-1:
                self.downsamples.append(nn.Conv2d(ch_in, ch_in, 4, 2, 1))  # keep channels, /2 spatial

        # Mid
        self.mid1 = ResBlock(ch_in, ch_in, tdim)
        self.mid_attn = SelfAttention(ch_in) if (nL-1) in attn_levels else nn.Identity()
        self.mid2 = ResBlock(ch_in, ch_in, tdim)

        # Up path
        self.up_blocks = nn.ModuleList()
        self.upsamples = nn.ModuleList()
        for i in reversed(range(nL)):
            ch_skip = chs[i]
            # After upsample, concat with skip -> channels = ch_in + ch_skip
            blocks = nn.ModuleList([
                ResBlock(ch_in + ch_skip, ch_skip, tdim),
                ResBlock(ch_skip, ch_skip, tdim),
                (SelfAttention(ch_skip) if i in attn_levels else nn.Identity())
            ])
            self.up_blocks.append(blocks)
            ch_in = ch_skip
            if i != 0:
                self.upsamples.append(nn.ConvTranspose2d(ch_in, ch_in, 4, 2, 1))

        self.out = nn.Sequential(group_norm(ch_in), nn.SiLU(), conv3x3(ch_in, out_ch))

    def forward(self, x, t_idx):
        t_emb = self.time_mlp(get_timestep_embedding(t_idx, self.tdim))

        # Down
        h = self.in_conv(x)
        skips = []
        ds_i = 0
        for i, blocks in enumerate(self.down_blocks):
            for m in blocks:
                h = m(h, t_emb) if isinstance(m, ResBlock) else m(h)
            skips.append(h)
            if i != len(self.down_blocks)-1:
                h = self.downsamples[ds_i](h); ds_i += 1

        # Mid
        h = self.mid1(h, t_emb); h = self.mid_attn(h); h = self.mid2(h, t_emb)

        # Up (reverse)
        us_i = 0
        for i, blocks in enumerate(self.up_blocks):
            if i != 0:
                h = self.upsamples[us_i](h); us_i += 1
            skip = skips[-(i+1)]
            if h.shape[-2:] != skip.shape[-2:]:
                min_h = min(h.shape[-2], skip.shape[-2]); min_w = min(h.shape[-1], skip.shape[-1])
                h = h[..., :min_h, :min_w]; skip = skip[..., :min_h, :min_w]
            h = torch.cat([h, skip], dim=1)
            for m in blocks:
                h = m(h, t_emb) if isinstance(m, ResBlock) else m(h)

        return self.out(h)
