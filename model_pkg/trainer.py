import json
import math
import os
import resource
import signal
import sys
import threading
import time
from collections import OrderedDict
from pathlib import Path

import torch

from model_pkg.data import BankSteps, make_loader
from model_pkg.settings import KINDS, TEST_KEYS, model_options, protocol_config
from model_pkg.third_party.cut.cut_model import CUTModel
from shared.atomic_io import atomic_torch_save, atomic_write_json
from shared.device import peak_memory_gb, pick_device, reset_peak_memory, rng_state, seed_all, set_rng_state, synchronize

SAVE_EVERY = 500
SAVE_SECONDS = 1200.0
WARMUP_STEPS = 2


def lr_at(step, total, base):
    half = total // 2
    return base if step < half else base * max(0.0, 1.0 - (step - half) / float(total - half))


def cpu_state(sd):
    return OrderedDict((k, v.detach().cpu().clone()) for k, v in sd.items())


def to_cpu(value):
    if torch.is_tensor(value):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {k: to_cpu(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(to_cpu(v) for v in value)
    return value


def init_ema(net, device):
    return OrderedDict((k, v.detach().to(device=device).clone()) for k, v in net.state_dict().items())


@torch.no_grad()
def update_ema(ema, net, decay):
    for k, v in net.state_dict().items():
        src = v.detach()
        dst = ema[k]
        if dst.is_floating_point():
            dst.mul_(decay).add_(src, alpha=1.0 - decay)
        else:
            dst.copy_(src)


def resolve_device(device_str):
    if device_str == "cpu":
        return torch.device("cpu")
    device = pick_device(allow_cpu=False)
    if device_str not in ("auto", device.type):
        raise RuntimeError(f"Requested device {device_str} but this machine has {device.type}.")
    return device


def build_model(protocol, device, first_batch):
    model = CUTModel(model_options(protocol), device)
    model.data_dependent_initialize(first_batch)
    return model


def pack(model, ema, step, protocol, device):
    return {
        "step": step,
        "protocol": protocol,
        "nets": {n: cpu_state(getattr(model, "net" + n).state_dict()) for n in model.model_names},
        "ema": cpu_state(ema),
        "opts": [to_cpu(o.state_dict()) for o in model.optimizers],
        "rng": rng_state(device),
    }


def restore(model, ema, state, device):
    for n, sd in state["nets"].items():
        getattr(model, "net" + n).load_state_dict(sd)
    ema.clear()
    for k, v in state["ema"].items():
        ema[k] = v.detach().to(device=device).clone()
    if len(state["opts"]) != len(model.optimizers):
        raise RuntimeError("Checkpoint is missing an optimizer state.")
    for o, sd in zip(model.optimizers, state["opts"]):
        o.load_state_dict(sd)
    set_rng_state(state["rng"], device)
    return int(state["step"])


def load_latest(run_dir):
    failures = []
    for name in ("latest.pt", "latest_prev.pt"):
        path = run_dir / name
        if not path.is_file():
            continue
        try:
            return torch.load(path, map_location="cpu", weights_only=False)
        except Exception as exc:
            failures.append(f"{name}: {type(exc).__name__}")
            print(f"WARNING: failed to read {name}, trying previous checkpoint.", flush=True)
    if failures:
        raise RuntimeError(
            "Failed to read any checkpoint (" + "; ".join(failures) + "). Keep the runs directory intact for review.")
    return None


def save_latest(run_dir, state):
    latest = run_dir / "latest.pt"
    fresh = run_dir / "latest_new.pt"
    atomic_torch_save(fresh, state)
    if latest.is_file():
        os.replace(latest, run_dir / "latest_prev.pt")
    os.replace(fresh, latest)


def assert_finite(run_dir, model, ema, losses, step):
    bad = [f"{k}={v}" for k, v in losses.items() if not math.isfinite(v)]
    if not bad:
        for n in model.model_names:
            flags = [torch.isfinite(p.detach()).all() for p in getattr(model, "net" + n).parameters()]
            if not bool(torch.stack(flags).all()):
                bad.append(f"net{n} weights")
        flags = [torch.isfinite(v).all() for v in ema.values()]
        if not bool(torch.stack(flags).all()):
            bad.append("EMA weights")
    if bad:
        detail = ", ".join(bad)
        atomic_write_json(run_dir / "non_finite.json", {"step": step, "detail": detail})
        raise FloatingPointError(
            f"STOP: non-finite values (NaN/Inf) at step {step}: {detail}. "
            "Last valid checkpoint preserved in latest.pt. "
            "Do not change settings; keep log.jsonl and non_finite.json for review.")


def trim_log(path, step):
    if not path.is_file():
        return
    kept = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            if int(json.loads(line)["step"]) <= step:
                kept.append(line)
        except (ValueError, KeyError, TypeError):
            continue
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text("".join(x + "\n" for x in kept), encoding="utf-8")
    os.replace(tmp, path)


def peak_ram_mb():
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / 1024 ** 2 if sys.platform == "darwin" else rss / 1024


class StopRequest:
    def __init__(self):
        self.hit = False
        self.old = {}

    def _handle(self, signum, frame):
        if self.hit:
            raise KeyboardInterrupt
        self.hit = True
        print("Stop requested: finishing current step, saving checkpoint, then exiting.", flush=True)

    def __enter__(self):
        if threading.current_thread() is threading.main_thread():
            for s in (signal.SIGINT, signal.SIGTERM):
                self.old[s] = signal.signal(s, self._handle)
        return self

    def __exit__(self, *exc):
        for s, h in self.old.items():
            signal.signal(s, h)
        return False


def resolve_protocol(fold, device, test_overrides):
    protocol = protocol_config(fold)
    save_every, save_seconds = SAVE_EVERY, SAVE_SECONDS
    if test_overrides:
        if device.type != "cpu":
            raise ValueError("Refused: test_overrides is allowed on CPU only.")
        unknown = sorted(set(test_overrides) - set(TEST_KEYS))
        if unknown:
            raise ValueError(f"Refused: cannot override frozen settings: {', '.join(unknown)}")
        save_every = int(test_overrides.get("save_every", save_every))
        save_seconds = float(test_overrides.get("save_seconds", save_seconds))
        for k in ("total_steps", "milestone_every", "crop"):
            if k in test_overrides:
                protocol[k] = int(test_overrides[k])
        protocol["test_only"] = True
    return protocol, save_every, save_seconds


def train(fold, data_dir, run_dir, device_str="auto", stop_after_steps=0, test_overrides=None):
    device = resolve_device(device_str)
    protocol, save_every, save_seconds = resolve_protocol(fold, device, test_overrides)
    try:
        return _train(protocol, Path(data_dir) / "10X_full", Path(run_dir), device, int(stop_after_steps), save_every, save_seconds)
    except RuntimeError as exc:
        if "out of memory" in str(exc).lower():
            raise RuntimeError(
                "OUT OF GPU MEMORY. Do not reduce batch size or crop. Close other applications and rerun the same command; "
                "if the error persists, a machine with more memory is required. Details: " + str(exc)) from exc
        raise


def _train(protocol, bank, run_dir, device, stop_after_steps, save_every, save_seconds):
    run_dir.mkdir(parents=True, exist_ok=True)
    total = protocol["total_steps"]
    milestone_every = protocol["milestone_every"]
    base_lr = protocol["lr"]
    torch.backends.cudnn.benchmark = True
    seed_all(protocol["seed"], device)
    reset_peak_memory(device)

    ds = BankSteps(bank, total, protocol["batch_size"], protocol["crop"], protocol["seed"])
    state = load_latest(run_dir)
    if state is not None and state["protocol"] != protocol:
        changed = sorted(k for k in set(state["protocol"]) | set(protocol) if state["protocol"].get(k) != protocol.get(k))
        raise ValueError(f"Resume refused: settings differ from checkpoint: {', '.join(changed)}")
    model = build_model(protocol, device, ds[0])
    ema = init_ema(model.netG, device)
    start = 0
    if state is not None:
        start = restore(model, ema, state, device)
        print(f"Resuming from step {start}.", flush=True)
    del state
    end = min(total, stop_after_steps) if stop_after_steps > 0 else total

    log_path = run_dir / "log.jsonl"
    trim_log(log_path, start)
    losses, done, clock, sec = {}, 0, None, 0.0
    step_now = start
    if start < end:
        loader = make_loader(ds, start, end, device)
        with open(log_path, "a", buffering=1, encoding="utf-8") as log, StopRequest() as stop:
            begin = last_save = time.monotonic()
            for step, data in zip(range(start, end), loader):
                lr = lr_at(step, total, base_lr)
                for o in model.optimizers:
                    for g in o.param_groups:
                        g["lr"] = lr
                model.set_input(data)
                model.optimize_parameters()
                update_ema(ema, model.netG, protocol["ema_decay"])
                done += 1
                n = step + 1
                step_now = n
                milestone = n % milestone_every == 0
                save = n % save_every == 0 or n == end or milestone or stop.hit or time.monotonic() - last_save >= save_seconds
                if done == WARMUP_STEPS:
                    synchronize(device)
                    clock = time.monotonic()
                if n % 10 == 0 or save:
                    losses = {k: float(v) for k, v in model.get_current_losses().items()}
                    synchronize(device)
                    now = time.monotonic()
                    sec = (now - clock) / (done - WARMUP_STEPS) if done > WARMUP_STEPS else (now - begin) / done
                    bad = any(not math.isfinite(v) for v in losses.values())
                    if n % 50 == 0 or save or bad:
                        row = {"step": n, "lr": lr, "sec_per_step": sec, "peak_gb": peak_memory_gb(device), **losses}
                        log.write(json.dumps(row) + "\n")
                        if n % 500 == 0 or n == end or bad:
                            print(json.dumps(row), flush=True)
                    if bad or save:
                        assert_finite(run_dir, model, ema, losses, n)
                if milestone:
                    atomic_torch_save(run_dir / f"gen_{n:06d}_ema.pt", cpu_state(ema))
                    atomic_torch_save(run_dir / f"gen_{n:06d}_raw.pt", cpu_state(model.netG.state_dict()))
                if save:
                    save_latest(run_dir, pack(model, ema, n, protocol, device))
                    last_save = time.monotonic()
                if stop.hit and n < end:
                    print(f"Saved at step {n}. Rerun the same command to resume.", flush=True)
                    raise KeyboardInterrupt

    expected = [f"gen_{s:06d}_{k}.pt" for s in range(milestone_every, step_now + 1, milestone_every) for k in KINDS]
    missing = [name for name in expected if not (run_dir / name).is_file()]
    if missing:
        raise RuntimeError(f"Missing exported generator files: {', '.join(missing)}. Do not delete files in runs.")
    return {
        "final_step": step_now,
        "total_steps": total,
        "sec_per_step": sec,
        "peak_vram_gb": peak_memory_gb(device) if device.type != "cpu" else 0.0,
        "peak_ram_mb": peak_ram_mb(),
        "milestone_files": expected,
        "last_losses": losses,
        "completed": step_now >= total,
    }
