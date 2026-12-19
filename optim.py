from torch import nn
import math
import torch

class DirectAdamW(torch.optim.AdamW):
    """Dense FP32 AdamW. Keep PyTorch's checkpoint schema, replace the update."""
    @torch.no_grad()
    def step(self, closure=None):
        if closure is not None:
            raise ValueError("Closures not supported")
        for group in self.param_groups:
            if group.get("amsgrad") or group.get("maximize"):
                raise ValueError("Expected default AdamW options")
            lr, decay = group["lr"], group["weight_decay"]
            b1, b2 = group["betas"]
            for p in group["params"]:
                g = p.grad
                if g is None:
                    continue
                st = self.state[p]
                if not st:
                    st["step"] = torch.tensor(0., device="cpu")
                    st["exp_avg"] = torch.zeros_like(p)
                    st["exp_avg_sq"] = torch.zeros_like(p)
                st["step"].add_(1)
                k = int(st["step"].item())
                m, v = st["exp_avg"], st["exp_avg_sq"]
                m.mul_(b1).add_(g * (1-b1))
                v.mul_(b2).add_(g.square() * (1-b2))
                denom = (v / (1-b2**k)).sqrt() + group["eps"]
                p.mul_(1-lr*decay).add_((m / denom) * (-lr/(1-b1**k)))


def check_optimizer(device):
    # Compare three actual device updates to scalar equations in Python.
    p = nn.Parameter(torch.tensor([1., -2.]).to(device))
    opt = DirectAdamW([p], lr=.001, weight_decay=.01, foreach=False)
    ref, m, v = [1., -2.], [0., 0.], [0., 0.]
    for k, grad in enumerate([[.2,-.3],[-.4,.1],[.05,.2]], 1):
        p.grad = torch.tensor(grad).to(device)
        opt.step()
        for j, g in enumerate(grad):
            m[j] = .9*m[j]+.1*g
            v[j] = .999*v[j]+.001*g*g
            ref[j] *= 1-.001*.01
            ref[j] -= .001*m[j]/(1-.9**k)/(math.sqrt(v[j]/(1-.999**k))+1e-8)
        torch.testing.assert_close(p.detach().cpu(), torch.tensor(ref), rtol=1e-5, atol=1e-6)
    print("AdamW OK")


def cpu_state(obj):
    if isinstance(obj, torch.Tensor):
        return obj.cpu()
    if isinstance(obj, dict):
        return {k: cpu_state(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [cpu_state(v) for v in obj]
    return obj


def checked(tensor, where):
    v = tensor.detach().cpu()
    if not torch.isfinite(v).all():
        raise FloatingPointError(f"{where}: NaN={torch.isnan(v).sum().item()}, Inf={torch.isinf(v).sum().item()}. Stopping before next update.")
    return v


@torch.no_grad()
def clip_checked(net, where):
    if next(net.parameters()).is_cuda:
        return nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True).item()
    # Accumulate on host in double precision. Reject invalid gradients before modifying any.
    entries = []
    total = 0.
    for name, p in net.named_parameters():
        if p.grad is None:
            raise RuntimeError(f"{where}: missing gradient {name}")
        g = checked(p.grad, f"{where} gradient {name}")
        total = math.hypot(total, torch.linalg.vector_norm(g.double()).item())
        entries.append((p, g))
    if not math.isfinite(total):
        raise FloatingPointError(f"{where}: invalid FP64 norm")
    if total > 1.:
        for p, g in entries:
            p.grad.copy_((g / total).to(p.device))
    return total



