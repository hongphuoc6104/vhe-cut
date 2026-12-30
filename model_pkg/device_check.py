import numpy as np
import torch

from model_pkg.settings import protocol_config
from model_pkg.trainer import build_model, cpu_state, init_ema, update_ema
from shared.device import rng_state, seed_all, set_rng_state, synchronize


def _batch(size, batch_size):
    gen = torch.Generator(device="cpu").manual_seed(7)
    shape = (batch_size, 3, size, size)
    return {"A": torch.rand(shape, generator=gen) * 2 - 1, "B": torch.rand(shape, generator=gen) * 2 - 1}


def one_step(device, size=64):
    keep = rng_state(device)
    try:
        protocol = protocol_config(0)
        seed_all(protocol["seed"], device)
        data = _batch(size, protocol["batch_size"])
        model = build_model(protocol, device, data)
        ema = init_ema(model.netG, device)
        before = {n: [p.detach().cpu().clone() for p in getattr(model, "net" + n).parameters()] for n in model.model_names}
        ema_before = cpu_state(ema)
        model.set_input(data)
        model.optimize_parameters()
        update_ema(ema, model.netG, protocol["ema_decay"])
        synchronize(device)
        grads = {n: [p.grad.detach().cpu().clone() for p in getattr(model, "net" + n).parameters()] for n in model.model_names}
        after = {n: [p.detach().cpu().clone() for p in getattr(model, "net" + n).parameters()] for n in model.model_names}
        return {
            "protocol": protocol,
            "losses": model.get_current_losses(),
            "output": model.fake.detach().cpu().clone(),
            "grads": grads,
            "before": before,
            "after": after,
            "ema_before": ema_before,
            "ema_after": cpu_state(ema),
            "gen_after": cpu_state(model.netG.state_dict()),
        }
    finally:
        set_rng_state(keep, device)


def parity(device):
    res = one_step(device)
    out = {"loss_" + k: torch.tensor(v, dtype=torch.float32) for k, v in res["losses"].items()}
    out["output"] = res["output"]
    for n, grads in res["grads"].items():
        for i, grad in enumerate(grads):
            if grad.dim() > 1:
                out[f"grad_norm_{n}_{i}"] = grad.norm()
        out[f"grad_norms_bias_{n}"] = torch.stack([grad.norm() for grad in grads if grad.dim() == 1])
    return out


def update_errors(res):
    lr = res["protocol"]["lr"]
    decay = res["protocol"]["ema_decay"]
    adam_errors, ema_errors = [], []
    for n, grads in res["grads"].items():
        for g, a, b in zip(grads, res["before"][n], res["after"][n]):
            g64 = g.double()
            want = a.double() - lr * g64 / (g64.abs() + 1e-8)
            adam_errors.append(float((want - b.double()).abs().max()) / lr)
    for k, v in res["ema_after"].items():
        want = res["ema_before"][k].double() * decay + res["gen_after"][k].double() * (1.0 - decay)
        ema_errors.append(float((want - v.double()).abs().max()))
    return float(np.max(adam_errors)), float(np.max(ema_errors))
