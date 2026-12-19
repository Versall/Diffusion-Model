"""Conditional MNIST objectives and respaced ancestral sampling."""
import math
import torch
import torch.nn.functional as F

METHODS = ("two", "one", "ddpm")
STEPS = (2, 3, 4, 5)
T_MAX = 0.999  # Epsilon prediction cannot recover x0 at exactly zero signal.


def ab(t):
    phi = t * (math.pi / 2)
    return torch.cos(phi), torch.sin(phi)


def losses(net, x, y, tb, weight, method):
    # Draw in identical order for paired experiments.
    z, eps = [torch.randn(x.shape).to(x.device) for _ in range(2)]
    end = T_MAX if method == "ddpm" else tb
    t = (end * (1 - torch.rand(len(x)))).to(x.device)
    a, b = ab(t[:, None, None, None])
    xt = a*x + b*eps
    if method == "ddpm":
        loss = F.mse_loss(net(xt, t, y), eps)
        return loss, loss.new_zeros(()), loss

    initial = z if method == "two" else eps
    pred = net(torch.cat([initial, xt]), torch.cat([torch.ones_like(t), t]), y.repeat(2))
    boundary, noise = pred.chunk(2)
    am, bm = ab(x.new_tensor(tb))
    lb = F.mse_loss(boundary, am*x + bm*eps)
    le = F.mse_loss(noise, eps)
    return weight*lb + le, lb, le


@torch.no_grad()
def sample(net, y, tb, steps, seed, method):
    if steps not in STEPS or method not in METHODS:
        raise ValueError("Invalid method or step count")
    net.eval()
    rng = torch.Generator().manual_seed(seed)

    def normal():
        return torch.randn(len(y), 1, 28, 28, generator=rng).to(y.device)

    x = normal()
    t = torch.ones(len(y), device=y.device)
    path = []
    if method == "ddpm":
        grid = torch.linspace(T_MAX, 0., steps+1)
    else:
        grid = torch.linspace(tb, 0., steps)
        x = net(x, t, y)
        innovation = normal()
        if method == "two":
            x = x + math.sin(tb*math.pi/2)*innovation
        # Shared noise is already present in the learned boundary.
        path.append(x)

    # Posterior q(x_s | x_t, predicted x0) for each skipped interval.
    for now, nxt in zip(grid[:-1], grid[1:]):
        at, bt = ab(now)
        a_s, b_s = ab(nxt)
        ratio = at/a_s
        beta = 1-ratio.square()
        eps = net(x, t*now.item(), y)
        clean = ((x-bt.item()*eps)/at.item()).clamp(-1, 1)
        x = (a_s*beta/bt.square()).item()*clean + (ratio*b_s.square()/bt.square()).item()*x
        if nxt.item() > 0:
            x = x + (b_s/bt*beta.sqrt()).item()*normal()
        path.append(x)
    return torch.stack(path)
