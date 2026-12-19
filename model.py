import math
import torch
from torch import nn
import torch.nn.functional as F

class Block(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.h = heads
        self.norm = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, d*3)
        self.proj = nn.Linear(d, d)
        self.ff = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 4*d),
                                nn.GELU(), nn.Linear(4*d, d))

    def forward(self, x):
        n, l, d = x.shape
        # Preserve qkv parameter names and row order for old checkpoints.
        u = self.norm(x)
        def project(i):
            sl = slice(i*d, (i+1)*d)
            r = F.linear(u, self.qkv.weight[sl], self.qkv.bias[sl])
            r = r.reshape(n, l, self.h, d//self.h).transpose(1, 2).contiguous()
            return r.reshape(n*self.h, l, d//self.h)
        q, k, v = project(0), project(1), project(2)
        logits = torch.bmm(q, k.transpose(1, 2).contiguous())
        w = (logits * ((d//self.h)**-.5)).softmax(-1)
        r = torch.bmm(w, v).reshape(n, self.h, l, d//self.h)
        x = x + self.proj(r.transpose(1, 2).contiguous().reshape(n, l, d))
        return x + self.ff(x)


class RegisterViT(nn.Module):
    def __init__(self, d=192, depth=8, heads=6, registers=4):
        super().__init__()
        self.condition_gain = None
        self.patch = nn.Conv2d(1, d, 4, stride=4)
        self.pos = nn.Parameter(torch.randn(1, 49, d) * .02)
        self.reg = nn.Parameter(torch.randn(1, registers, d) * .02)
        self.label = nn.Embedding(10, d)
        self.register_buffer("omega", 2 * math.pi * torch.logspace(0, 2, d // 2))
        self.time = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, d))
        self.blocks = nn.ModuleList([
            Block(d, heads)
            for _ in range(depth)])
        self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 16))

    def forward(self, x, t, y):
        n = x.size(0)
        p = self.patch(x).flatten(2).transpose(1, 2) + self.pos
        phase = t[:, None] * self.omega
        time = self.time(torch.cat([phase.sin(), phase.cos()], -1))
        condition = torch.stack((time, self.label(y)), dim=1)
        h = self.encode(condition, torch.cat((self.reg.expand(n, -1, -1), p), dim=1))
        p = self.out(h[:, -49:]).float().reshape(n, 7, 7, 4, 4)
        return p.permute(0, 1, 3, 2, 4).reshape(n, 1, 28, 28)

    def encode(self, condition, tokens):
        h = torch.cat((condition, tokens), dim=1)
        for i, block in enumerate(self.blocks):
            if i and self.condition_gain is not None:
                # Reinforce the two dynamic slots without resetting the other tokens.
                slots = h[:, :2] + self.condition_gain[i-1] * condition
                h = torch.cat((slots, h[:, 2:]), dim=1)
            h = block(h)
        return h[:, 2:]


class ViTTiny(RegisterViT):
    """Only registers and patches persist across blocks."""
    def __init__(self):
        super().__init__(d=192, depth=12, heads=3, registers=4)

    def encode(self, condition, tokens):
        for block in self.blocks:
            tokens = block(torch.cat((condition, tokens), dim=1))[:, 2:]
        return tokens


class ResidualViTTiny(RegisterViT):
    """MNIST ViT-Tiny with separate timestep and class residuals."""
    def __init__(self):
        super().__init__(d=192, depth=12, heads=3, registers=4)
        # Block 1 receives the original tokens directly. Blocks 2-12
        # learn separate scalar gains for time and class, broadcast over width.
        self.condition_gain = nn.Parameter(torch.ones(11, 2, 1))


MODELS = {"tiny": ViTTiny, "legacy": RegisterViT, "residual": ResidualViTTiny}
