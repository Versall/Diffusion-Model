"""Conditional MNIST DDPM with dynamic time, label and register tokens."""
# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = ["torch", "torchvision", "torch-directml==0.2.5.dev240914; sys_platform == 'win32'"]
# ///
# uv run --python 3.12 mnist_checked.py --smoke
# uv run --python 3.12 mnist_checked.py --device dml --epochs 50
# uv run --python 3.12 mnist_checked.py --sample --digit 7 --steps 5
import time
import sys
import argparse
import math
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F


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


def ab(t):
    phi = t * (math.pi / 2)
    return torch.cos(phi), torch.sin(phi)


def losses(net, x, y, tb, weight):
    zT, zb = torch.randn(x.shape).to(x.device), torch.randn(x.shape).to(x.device)
    t = tb * (1 - torch.rand(len(x)).to(x.device))
    a, b = ab(t[:, None, None, None])
    am, bm = ab(x.new_tensor(tb))
    target = am*x + bm*zb
    xt = a*x + b*zb
    pred = net(torch.cat([zT, xt]), torch.cat([torch.ones_like(t), t]), y.repeat(2))
    mean, noise = pred.chunk(2)
    lb, le = F.mse_loss(mean, target), F.mse_loss(noise, zb)
    return weight*lb + le, lb, le


@torch.no_grad()
def sample(net, y, tb, steps, seed):
    # One boundary evaluation and steps-1 epsilon evaluations.
    net.eval()
    generator = torch.Generator().manual_seed(seed)
    def normal():
        return torch.randn(len(y), 1, 28, 28, generator=generator).to(y.device)
    t = torch.ones(len(y), device=y.device)
    grid = torch.linspace(tb, 0., steps).to(y.device)
    x = net(normal(), t, y) + ab(grid[0])[1]*normal()
    path = [x]
    for i in range(steps-1):
        at, bt = ab(grid[i])
        a_s, b_s = ab(grid[i+1])
        alpha = (at/a_s).square()
        beta = (1-alpha).clamp_min(0)
        eps = net(x, t*grid[i], y)
        x = (x - beta/bt*eps) / alpha.sqrt()
        if i < steps-2:
            x = x + b_s/bt*beta.sqrt()*normal()
        path.append(x)
    return torch.stack(path)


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


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    print("MNIST 780M | torch", torch.__version__)
    parser = argparse.ArgumentParser(description=__doc__)
    for key, default in dict(epochs=50, batch=8, seed=42, steps=5, digit=-1,
                             tb=.75, weight=.25, lr=.0001, out="mnist_checked_run", micro=2).items():
        parser.add_argument("--"+key, type=type(default), default=default)
    for key in ("resume", "smoke", "sample"):
        parser.add_argument("--"+key, action="store_true")
    parser.add_argument("--device", choices=["auto","cpu","dml"], default="cpu")
    parser.add_argument("--adapter", type=int, default=None)
    parser.add_argument("--log-every", type=int, default=25)
    parser.add_argument("--quick", action="store_true", help="3 real MNIST training batches, no checkpoint")
    parser.add_argument("--all-steps", action="store_true", help="render all step counts during training")
    parser.add_argument("--sync", action="store_true", help="Synchronize each microbatch for diagnosis")
    a = parser.parse_args()
    if a.micro < 1:
        parser.error("--micro must be positive")
    print("Effective batch:", a.batch, "max joint forward:", 2*min(a.batch,a.micro))
    if a.log_every < 1:
        parser.error("--log-every must be positive")
    if not (.001 <= a.tb <= .999 and a.steps >= 2 and -1 <= a.digit <= 9
            and a.batch > 0 and a.epochs > 0 and a.weight >= 0 and a.lr > 0):
        parser.error("Check tb [0.001,0.999], steps >=2, digit -1 or 0..9 and training settings.")
    torch.set_num_threads(min(6, torch.get_num_threads()))
    torch.manual_seed(a.seed)
    device = torch.device("cpu")
    if a.device != "cpu":
        try:
            import torch_directml as dml
            names = [dml.device_name(i) for i in range(dml.device_count())]
            print("Adapters", names)
            idx = a.adapter if a.adapter is not None else next((i for i,v in enumerate(names) if "780M" in v.upper()), 0)
            print("DirectML:", names[idx])
            device = dml.device(idx)
            torch.ones(1).to(device).cpu()
        except Exception as error:
            if a.device == "dml":
                raise
            print("DirectML unavailable, using CPU:", error)
            device = torch.device("cpu")
    print("Preparing model on", device)
    if a.smoke:
        print("Checking optimizer...")
        check_optimizer(device)
    net = RegisterViT().to(device)
    opt = DirectAdamW(net.parameters(), lr=a.lr, weight_decay=.01, foreach=False)
    print(device, sum(p.numel() for p in net.parameters()), "parameters")
    if a.smoke:
        x = torch.randn(min(2, a.micro), 1, 28, 28).to(device)
        y = torch.tensor([2, 8][:len(x)]).to(device)
        old = net.out[-1].weight.detach().clone()
        print("Smoke: forward")
        ls = losses(net, x, y, a.tb, a.weight)
        assert torch.stack(ls).cpu().isfinite().all()
        print("Smoke: backward")
        ls[0].backward()
        print("CPU FP64 norm", clip_checked(net, "smoke"))
        for p in (net.reg, net.label.weight, net.time[0].weight):
            assert p.grad is not None and p.grad.cpu().isfinite().all() and p.grad.cpu().abs().sum() > 0
        print("Smoke: AdamW")
        opt.step()
        assert not torch.equal(old.cpu(), net.out[-1].weight.cpu())
        for n in range(2, 6):
            print("Smoke: sampling", n)
            path = sample(net, y, a.tb, n, a.seed)
            assert path.shape == (n, len(x), 1, 28, 28) and path.cpu().isfinite().all()
        print("Smoke OK", [float(v.detach()) for v in ls])
        return

    from torchvision import datasets, transforms
    from torchvision.utils import save_image
    out = Path(a.out)
    out.mkdir(exist_ok=True, parents=True)
    ck = out / "last.pt"
    ema = RegisterViT().to(device).eval().requires_grad_(False)
    ema.load_state_dict(net.state_dict())
    start = 0
    if a.resume or a.sample:
        state = torch.load(ck, map_location="cpu", weights_only=True)
        ema.load_state_dict(state["ema"])
        a.tb, a.weight = state["tb"], state["weight"]
        start = state["epoch"]
        if not a.sample:
            net.load_state_dict(state["net"])
            opt.load_state_dict(state["opt"])
            for group in opt.param_groups:
                group["lr"] = a.lr
            for name, p in net.named_parameters():
                checked(p, "checkpoint " + name)
                for key, v in opt.state[p].items():
                    if torch.is_tensor(v):
                        checked(v, "checkpoint " + name + " " + key)
        del state
    elif ck.exists() and not a.quick:
        parser.error("Checkpoint exists. Use --resume or a different --out.")

    def render(n, epoch):
        y = (torch.arange(10).repeat_interleave(4).to(device) if a.digit == -1
             else torch.full((4,), a.digit, device=device, dtype=torch.long))
        path = torch.cat([sample(ema, part, a.tb, n, a.seed+i).cpu() for i,part in enumerate(y.split(min(4,a.micro)))], dim=1)
        if not path.isfinite().all():
            raise FloatingPointError("Nonfinite sampler output")
        name = f"epoch{epoch}_steps{n}_digit{a.digit}_seed{a.seed}"
        images = (path.clamp(-1, 1)+1)/2  # clip only for display
        save_image(images[-1], out / (name+".png"), nrow=4)
        save_image(images[:, :4].flatten(0, 1), out / (name+"_path.png"), nrow=4)
        print(out / (name+".png"))
    if a.sample:
        render(a.steps, start)
        return

    print("Loading MNIST (first run may download data)...")
    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((.5,), (.5,))])
    data = datasets.MNIST("data", train=True, download=True, transform=transform)
    valid = datasets.MNIST("data", train=False, download=True, transform=transform)
    loader = torch.utils.data.DataLoader(data, batch_size=a.batch, shuffle=True)
    test = torch.utils.data.DataLoader(valid, batch_size=a.batch)
    log = out / "loss.csv"
    if start == 0 and not a.quick:
        log.write_text("epoch,train_total,train_boundary,train_noise,test_total,test_boundary,test_noise\n")
    for epoch in range(start+1, a.epochs+1):
        torch.manual_seed(a.seed+epoch)
        net.train()
        metrics = []
        for train, batches, model in [(True, loader, net), (False, test, ema)]:
            if not train:
                torch.manual_seed(a.seed)
            phase = "train" if train else "test"
            print(f"Epoch {epoch}/{a.epochs} {phase} | loading first batch")
            begin = last = time.monotonic()
            sums = torch.zeros(3, device=device)
            for j, (x, y) in enumerate(batches):
                first = j == 0
                where = f"{phase} epoch={epoch} batch={j+1}"
                norm = 0.
                if first:
                    print("Moving batch to", device)
                if train:
                    opt.zero_grad(set_to_none=True)
                vals = torch.zeros(3, device=device)
                for offset in range(0, len(x), a.micro):
                    xb = x[offset:offset+a.micro].to(device)
                    yb = y[offset:offset+a.micro].to(device)
                    fraction = len(xb) / len(x)
                    trace = first and offset == 0
                    if trace:
                        print("Forward, joint batch", 2*len(xb))
                    with torch.set_grad_enabled(train):
                        ls = losses(model, xb, yb, a.tb, a.weight)
                    checked(torch.stack(ls), f"{where} offset={offset} loss [total,boundary,noise]")
                    if trace:
                        print("Forward OK, loss =", ls[0].detach().cpu().item())
                    vals += torch.stack(ls).detach()*fraction
                    if train:
                        if trace:
                            print("Backward...")
                        (ls[0]*fraction).backward()
                        if a.sync:
                            for name, p in net.named_parameters():
                                if p.grad is not None:
                                    checked(p.grad, f"{where} offset={offset} gradient {name}")
                    del ls
                    if a.sync and device.type != "cpu":
                        if train:
                            net.pos.grad.detach().cpu()
                        vals.cpu()
                    if first:
                        print(f"Microbatch OK: {offset+len(xb)}/{len(x)}")
                if train:
                    if first:
                        net.pos.grad.detach().cpu()
                        print("Gradient clipping...")
                    norm = clip_checked(net, where)
                    if first:
                        print("AdamW...")
                    opt.step()
                    if first or a.sync:
                        for name, p in net.named_parameters():
                            checked(p, where + " after AdamW " + name)
                    if first:
                        net.out[-1].weight.detach().cpu()
                        print("EMA...")
                    step = (epoch-1)*len(loader)+j+1
                    with torch.no_grad():
                        for m, p in zip(ema.parameters(), net.parameters()):
                            m.add_((p - m) * max(.001, 1/step))

                sums += vals*len(x)
                if j < 3 or (j+1)%a.log_every == 0 or j+1 == len(batches) or time.monotonic()-last >= 10:
                    total, boundary, noise = vals.cpu().tolist()
                    if not math.isfinite(total):
                        raise FloatingPointError("Nonfinite loss")
                    last = time.monotonic()
                    print(f"{phase} {j+1}/{len(batches)} | loss={total:.4f} boundary={boundary:.4f} noise={noise:.4f} grad_norm={norm:.4g} | {(last-begin)/(j+1):.3f} s/batch")
                if a.quick and j == 2:
                    print("Quick OK: 3 MNIST batches. No checkpoint saved.")
                    return
            metrics.extend((sums/len(batches.dataset)).tolist())
        print(epoch, metrics, flush=True)
        with log.open("a") as f:
            f.write(",".join(map(str, [epoch]+metrics))+"\n")
        print("Saving checkpoint...")
        tmp = out / "next.pt"
        torch.save(cpu_state(dict(epoch=epoch, net=net.state_dict(), ema=ema.state_dict(),
                        opt=opt.state_dict(), tb=a.tb, weight=a.weight)), tmp)
        tmp.replace(ck)
        if epoch == 1 or epoch % 5 == 0 or epoch == a.epochs:
            for n in ((2, 3, 4, 5, 10, 20) if a.all_steps else (a.steps,)):
                print("Rendering", n, "steps...")
                render(n, epoch)


if __name__ == "__main__":
    main()
