from pathlib import Path

from model_pkg.settings import MILESTONE_FILES, TOTAL_STEPS, protocol_config

RETURN_FILES = MILESTONE_FILES + ("log.jsonl",)


def get_model_spec():
    return {
        "package_name": "vhe-cut",
        "model_family": "cut",
        "min_vram_gb_default": 34.0,
        "min_disk_gb": 10.0,
        "total_steps": TOTAL_STEPS,
        "precision": "float32",
    }


def get_protocol_config(fold):
    return protocol_config(fold)


def parity_tensors(device, weights_dir=None):
    import torch

    from model_pkg.device_check import parity

    return parity(torch.device(device))


def preflight_check(repo_root, weights_dir, device="auto", allow_cpu_test=False):
    from model_pkg.device_check import one_step, update_errors
    from model_pkg.trainer import resolve_device

    try:
        dev = resolve_device(device)
        if dev.type == "cpu" and not allow_cpu_test:
            raise RuntimeError("không có GPU; CPU chỉ dùng để kiểm thử.")
        res = one_step(dev)
        adam_err, ema_err = update_errors(res)
    except (RuntimeError, NotImplementedError, TypeError) as exc:
        return {
            "ok": False,
            "messages": [f"LỖI khi chạy thử một bước của CUT trên thiết bị: {type(exc).__name__}: {exc}"],
        }
    ok = adam_err < 1e-2 and ema_err < 1e-6
    messages = [f"Thiết bị {dev.type}: Adam lệch {adam_err:.2e} lần lr, trung bình trượt lệch {ema_err:.2e}."]
    if not ok:
        messages.append("LỖI: GPU cập nhật trọng số sai so với công thức. Hãy cập nhật macOS và PyTorch đúng bản khóa rồi kiểm tra lại.")
    return {"ok": ok, "messages": messages}


def run_training(fold, data_dir, run_dir, weights_dir=None, device_str="auto", stop_after_steps=0, test_overrides=None):
    from model_pkg.trainer import train

    return train(fold, data_dir, run_dir, device_str, stop_after_steps, test_overrides)


def list_return_artifacts(run_dir, include_latest=False):
    names = list(RETURN_FILES) + (["latest.pt"] if include_latest else [])
    return [Path(run_dir) / n for n in names if (Path(run_dir) / n).is_file()]
