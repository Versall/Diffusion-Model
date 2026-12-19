import time
import sys
import argparse
import math
from pathlib import Path
import torch
from model import MODELS
from optim import DirectAdamW, check_optimizer, checked, clip_checked, cpu_state
from diffusion import losses, sample, METHODS, STEPS


LOSS_HEADER = "epoch,train_total,train_boundary,train_noise,test_total,test_boundary,test_noise"
GRAD_COLUMNS = ("boundary_grad_norm", "noise_grad_norm", "grad_cosine_similarity")


def prepare_log(path, resume):
    header = LOSS_HEADER + "," + ",".join(GRAD_COLUMNS)
    if not resume or not path.exists() or not path.stat().st_size:
        path.write_text(header + "\n")
        return
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    if lines[0] == header:
        return
    if lines[0] != LOSS_HEADER:
        raise ValueError(f"Unrecognized loss header in {path}")
    # Old epochs have no recorded gradients. Keep them distinct from zeros.
    tmp = path.with_suffix(".csv.tmp")
    tmp.write_text(header + "\n" + "".join(row + ",nan,nan,nan\n" for row in lines[1:] if row))
    tmp.replace(path)


def accumulate_boundary(loss, params, fraction, previous):
    # autograd.grad leaves .grad untouched for the normal optimizer backward.
    grads = torch.autograd.grad(loss * fraction, params, retain_graph=True)
    if previous is None:
        return [g.detach().clone() for g in grads]
    for buf, g in zip(previous, grads):
        buf.add_(g.detach())
    return previous


@torch.no_grad()
def gradient_metrics(params, boundary, weight):
    # g_total = weight * g_boundary + g_noise, after all microbatches.
    def flat(tensors):
        return torch.cat([g.reshape(-1) for g in tensors])

    gb = flat(boundary)
    gn = flat(p.grad for p in params)
    gn.add_(gb, alpha=-weight)
    if gb.device.type not in ("cpu", "cuda"):
        gb, gn = gb.cpu(), gn.cpu()
    nb, nn = gb.norm(), gn.norm()
    cosine = (torch.dot(gb, gn) / (nb * nn)).clamp(-1, 1)
    return torch.stack((nb, nn, cosine)).cpu().tolist()


def main(*, device="auto", batch=8, micro=2, out="runs/tiny", all_steps=False):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    print("MNIST RegisterViT | torch", torch.__version__)
    parser = argparse.ArgumentParser(description=__doc__)
    for key, default in dict(epochs=50, batch=batch, seed=42, steps=5, digit=-1,
                             tb=.75, weight=.25, lr=.0001, out=out, micro=micro).items():
        parser.add_argument("--"+key, type=type(default), default=default)
    for key in ("resume", "smoke", "sample"):
        parser.add_argument("--"+key, action="store_true")
    parser.add_argument("--device", choices=["auto","cpu","dml","cuda"], default=device)
    parser.add_argument("--adapter", type=int, default=None)
    parser.add_argument("--log-every", type=int, default=25)
    parser.add_argument("--quick", action="store_true", help="3 real MNIST training batches, no checkpoint")
    parser.add_argument("--all-steps", action=argparse.BooleanOptionalAction, default=all_steps, help="render all step counts during training")
    parser.add_argument("--sync", action="store_true", help="Synchronize each microbatch for diagnosis")
    parser.add_argument("--method", choices=(*METHODS, "all"), default="two")
    parser.add_argument("--limit", type=int, default=0, help="Subset size per split for integration tests")
    parser.add_argument("--arch", choices=MODELS, help="Default tiny for training, inferred for saved models")
    a = parser.parse_args()
    if a.steps not in STEPS or a.limit < 0:
        parser.error("Use 2-5 steps and a nonnegative limit")
    for method in METHODS if a.method == "all" else [a.method]:
        run(argparse.Namespace(**vars(a)), method, parser)


def run(a, method, parser):
    print("Method:", method)
    if a.micro < 1:
        parser.error("--micro must be positive")
    print("Effective batch:", a.batch, "max joint forward:", (1 if method == "ddpm" else 2)*min(a.batch,a.micro))
    if a.log_every < 1:
        parser.error("--log-every must be positive")
    if not (.001 <= a.tb <= .999 and a.steps >= 2 and -1 <= a.digit <= 9
            and a.batch > 0 and a.epochs > 0 and a.weight >= 0 and a.lr > 0):
        parser.error("Check tb [0.001,0.999], steps >=2, digit -1 or 0..9 and training settings.")
    torch.set_num_threads(min(6, torch.get_num_threads()))
    torch.manual_seed(a.seed)
    device = torch.device("cpu")
    if a.device == "cuda" or (a.device == "auto" and torch.cuda.is_available()):
        if not torch.cuda.is_available():
            parser.error("CUDA unavailable. Run uv run --locked train_cuda134.py on an NVIDIA machine with a compatible driver.")
        device = torch.device("cuda", a.adapter if a.adapter is not None else 0)
        print("CUDA", torch.version.cuda, torch.cuda.get_device_name(device))
    elif a.device != "cpu":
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
    if a.smoke and device.type != "cuda":
        print("Checking optimizer...")
        check_optimizer(device)
    out = Path(a.out) / method
    ck = out / "last.pt"
    state = None
    if (a.resume or a.sample) and not a.smoke:
        if not ck.is_file():
            parser.error(f"Missing {ck}. Use --out runs for original checkpoints.")
        state = torch.load(ck, map_location="cpu", weights_only=True)
        saved_arch = state.get("arch", "legacy")
        # Earlier tiny checkpoints used learned residual gains.
        if saved_arch == "tiny" and "condition_gain" in state["ema"]:
            saved_arch = "residual"
        if saved_arch not in MODELS or (a.arch and a.arch != saved_arch):
            parser.error(f"Checkpoint architecture mismatch: {saved_arch}")
        a.arch = saved_arch
    a.arch = a.arch or "tiny"
    print("Architecture:", a.arch)
    net = MODELS[a.arch]().to(device)
    if device.type == "cuda":
        opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=.01, fused=True)
    else:
        opt = DirectAdamW(net.parameters(), lr=a.lr, weight_decay=.01, foreach=False)
    print(device, sum(p.numel() for p in net.parameters()), "parameters")
    if a.smoke:
        x = torch.randn(min(2, a.micro), 1, 28, 28).to(device)
        y = torch.tensor([2, 8][:len(x)]).to(device)
        old = net.out[-1].weight.detach().clone()
        print("Smoke: forward")
        ls = losses(net, x, y, a.tb, a.weight, method)
        assert torch.stack(ls).cpu().isfinite().all()
        print("Smoke: backward")
        ls[0].backward()
        print("Gradient norm", clip_checked(net, "smoke"))
        for p in (net.reg, net.label.weight, net.time[0].weight):
            assert p.grad is not None and p.grad.cpu().isfinite().all() and p.grad.cpu().abs().sum() > 0
        if net.condition_gain is not None:
            grad = net.condition_gain.grad.cpu()
            assert torch.isfinite(grad).all() and (grad.abs() > 0).all()
        print("Smoke: AdamW")
        opt.step()
        assert not torch.equal(old.cpu(), net.out[-1].weight.cpu())
        for n in range(2, 6):
            print("Smoke: sampling", n)
            path = sample(net, y, a.tb, n, a.seed, method)
            assert path.shape == (n, len(x), 1, 28, 28) and path.cpu().isfinite().all()
        print("Smoke OK", [float(v.detach()) for v in ls])
        return

    from torchvision import datasets, transforms
    from torchvision.utils import save_image
    out.mkdir(exist_ok=True, parents=True)
    ema = MODELS[a.arch]().to(device).eval().requires_grad_(False)
    ema.load_state_dict(net.state_dict())
    start = 0
    if state is not None:
        if state["method"] != method:
            parser.error("Checkpoint method mismatch")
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
        path = torch.cat([sample(ema, part, a.tb, n, a.seed+i, method).cpu() for i,part in enumerate(y.split(min(4,a.micro)))], dim=1)
        if not path.isfinite().all():
            raise FloatingPointError("Nonfinite sampler output")
        name = f"epoch{epoch}_steps{n}_digit{a.digit}_seed{a.seed}"
        images = (path.clamp(-1, 1)+1)/2  # clip only for display
        save_image(images[-1], out / (name+".png"), nrow=4)
        save_image(images[:, :4].flatten(0, 1), out / (name+"_path.png"), nrow=4)
        print(out / (name+".png"))
    if a.sample:
        for n in STEPS if a.all_steps else (a.steps,):
            render(n, start)
        return

    print("Loading MNIST (first run may download data)...")
    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((.5,), (.5,))])
    data = datasets.MNIST("data", train=True, download=True, transform=transform)
    valid = datasets.MNIST("data", train=False, download=True, transform=transform)
    if a.limit:
        data, valid = [torch.utils.data.Subset(ds, range(min(a.limit, len(ds)))) for ds in (data, valid)]
    loader = torch.utils.data.DataLoader(data, batch_size=a.batch, shuffle=True)
    test = torch.utils.data.DataLoader(valid, batch_size=a.batch)
    log = out / "loss.csv"
    if not a.quick:
        prepare_log(log, start > 0)
    params = tuple(p for p in net.parameters() if p.requires_grad)
    for epoch in range(start+1, a.epochs+1):
        torch.manual_seed(a.seed+epoch)
        net.train()
        metrics = []
        grad_batches = []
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
                    boundary_grad = None
                    opt.zero_grad(set_to_none=True)
                vals = torch.zeros(3, device=device)
                for offset in range(0, len(x), a.micro):
                    xb = x[offset:offset+a.micro].to(device)
                    yb = y[offset:offset+a.micro].to(device)
                    fraction = len(xb) / len(x)
                    trace = first and offset == 0
                    if trace:
                        print("Forward, joint batch", len(xb) if method == "ddpm" else 2*len(xb))
                    with torch.set_grad_enabled(train):
                        ls = losses(model, xb, yb, a.tb, a.weight, method)
                    checked(torch.stack(ls), f"{where} offset={offset} loss [total,boundary,noise]")
                    if trace:
                        print("Forward OK, loss =", ls[0].detach().cpu().item())
                    vals += torch.stack(ls).detach()*fraction
                    if train:
                        if trace:
                            print("Backward...")
                        if method != "ddpm":
                            boundary_grad = accumulate_boundary(ls[1], params, fraction, boundary_grad)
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
                    if boundary_grad is not None:
                        grad_batches.append(gradient_metrics(params, boundary_grad, a.weight))
                        del boundary_grad
                    norm = clip_checked(net, where)
                    if method == "ddpm":
                        grad_batches.append((math.nan, norm, math.nan))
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
        # Average per optimizer step. Ignore undefined cosines for zero norms.
        for name, values in zip(GRAD_COLUMNS, zip(*grad_batches)):
            valid = [v for v in values if not math.isnan(v)]
            value = math.fsum(valid) / len(valid) if valid else math.nan
            metrics.append(value)
            print(f"{name}={value:.6g}")
        with log.open("a") as f:
            f.write(",".join(map(str, [epoch]+metrics))+"\n")
        print("Saving checkpoint...")
        tmp = out / "next.pt"
        torch.save(cpu_state(dict(arch=a.arch, method=method, epoch=epoch, net=net.state_dict(), ema=ema.state_dict(),
                        opt=opt.state_dict(), tb=a.tb, weight=a.weight)), tmp)
        tmp.replace(ck)
        if epoch == 1 or epoch % 5 == 0 or epoch == a.epochs:
            for n in (STEPS if a.all_steps else (a.steps,)):
                print("Rendering", n, "steps...")
                render(n, epoch)


if __name__ == "__main__":
    main()
