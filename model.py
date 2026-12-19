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
        # Dynamic tokens. Never restore their original values between blocks.
        h = torch.cat([time[:, None], self.label(y)[:, None],
                       self.reg.expand(n, -1, -1), p], 1)
        for block in self.blocks:
            h = block(h)
        p = self.out(h[:, -49:]).float().reshape(n, 7, 7, 4, 4)
        return p.permute(0, 1, 3, 2, 4).reshape(n, 1, 28, 28)


