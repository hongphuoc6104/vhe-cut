from types import SimpleNamespace

TOTAL_STEPS = 41000
MILESTONE_EVERY = 10250
MILESTONES = tuple(range(MILESTONE_EVERY, TOTAL_STEPS + 1, MILESTONE_EVERY))
KINDS = ("ema", "raw")
MILESTONE_FILES = tuple(f"gen_{s:06d}_{k}.pt" for s in MILESTONES for k in KINDS)

OPTIONS = {
    "input_nc": 3,
    "output_nc": 3,
    "ngf": 64,
    "ndf": 64,
    "n_blocks": 9,
    "init_gain": 0.02,
    "netF_nc": 256,
    "lambda_GAN": 1.0,
    "lambda_NCE": 1.0,
    "nce_layers": "0,4,8,12,16",
    "nce_T": 0.07,
    "num_patches": 256,
    "beta1": 0.5,
    "beta2": 0.999,
    "lr": 2e-4,
}

ARCHITECTURE = {
    "netG": "resnet_9blocks",
    "netD": "basic",
    "n_layers_D": 3,
    "netF": "mlp_sample",
    "normG": "instance",
    "normD": "instance",
    "init_type": "xavier",
    "no_dropout": True,
    "no_antialias": False,
    "no_antialias_up": False,
    "gan_mode": "lsgan",
    "nce_idt": True,
}

TEST_KEYS = ("total_steps", "milestone_every", "crop", "save_every", "save_seconds")


def protocol_config(fold):
    if isinstance(fold, bool) or not isinstance(fold, int) or not 0 <= fold <= 4:
        raise ValueError(f"Chỉ số fold phải nằm trong khoảng 0..4, nhận: {fold!r}")
    return {
        "fold": fold,
        "seed": 2026 + fold,
        "crop": 384,
        "batch_size": 4,
        "total_steps": TOTAL_STEPS,
        "milestone_every": MILESTONE_EVERY,
        "exports": list(KINDS),
        "ema_decay": 0.999,
        "pool_size": 0,
        "precision": "float32",
        "optimizer": "adam",
        "lr_policy": "constant_first_half_then_linear_to_zero",
        "augmentation": "d4",
        "pixel_scale": "uint8/127.5-1",
        **ARCHITECTURE,
        **OPTIONS,
    }


def model_options(protocol):
    opt = SimpleNamespace(**{k: protocol[k] for k in OPTIONS})
    opt.batch_size = protocol["batch_size"]
    return opt
