import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model_pkg import adapter, device_check, trainer
from model_pkg.settings import MILESTONE_FILES, protocol_config
from model_pkg.third_party.cut import networks

torch.set_num_threads(2)
OPENED = []
sys.addaudithook(lambda event, args: OPENED.append(str(args[0])) if event == "open" else None)
SMALL = {"total_steps": 4, "milestone_every": 2, "crop": 64, "save_every": 2}
RUN_ORIGINAL = """
import importlib.util, runpy, sys, torch
from unittest.mock import MagicMock
if importlib.util.find_spec("torchvision") is None:
    sys.modules["torchvision"] = sys.modules["torchvision.transforms"] = MagicMock()
torch.set_num_threads(2)
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
"""


def make_bank(root):
    full = Path(root) / "10X_full"
    full.mkdir(parents=True)
    rng = np.random.default_rng(5)
    for dom in ("tho", "he"):
        coarse = rng.integers(0, 256, (6, 9, 9, 3), np.uint8)
        np.save(full / f"train_{dom}.npy", coarse.repeat(8, 1).repeat(8, 2))
        np.save(full / f"val_{dom}.npy", coarse[:2])
    (Path(root) / "10X_test").mkdir()
    np.save(Path(root) / "10X_test" / "test_tho.npy", np.zeros((2, 8, 8, 3), np.uint8))
    return Path(root)


def load(path):
    return torch.load(path, map_location="cpu", weights_only=False)


def tensors(value, prefix=""):
    if torch.is_tensor(value):
        yield prefix, value
    elif isinstance(value, dict):
        for k, v in value.items():
            yield from tensors(v, f"{prefix}/{k}")
    elif isinstance(value, (list, tuple)):
        for i, v in enumerate(value):
            yield from tensors(v, f"{prefix}/{i}")


def largest(a, b):
    ta, tb = dict(tensors(a)), dict(tensors(b))
    if set(ta) != set(tb):
        raise AssertionError(sorted(set(ta) ^ set(tb))[:5])
    return float(np.max([float((ta[k].double() - tb[k].double()).abs().max()) for k in ta]))


def last_log(run):
    return json.loads((run / "log.jsonl").read_text().splitlines()[-1])


class TestCut(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.base = Path(cls.tmp.name)
        cls.bank = make_bank(cls.base / "bank")
        cls.full = cls.base / "full"
        OPENED.clear()
        cls.res = adapter.run_training(0, cls.bank, cls.full, device_str="cpu", test_overrides=SMALL)
        cls.opened = list(OPENED)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_same_as_original(self):
        source = os.environ.get("VHE_CUT_ORIGINAL")
        if not source:
            self.skipTest("VHE_CUT_ORIGINAL not set")
        out = self.base / "original"
        cmd = [sys.executable, "-c", RUN_ORIGINAL,
               str(Path(source) / "train_matched.py"), "--family", "cut", "--repo", str(Path(source) / "cut"),
               "--bank", str(self.bank / "10X_full"), "--out", str(out), "--steps", "4", "--crop", "64",
               "--milestone-every", "2", "--save-every", "2", "--seed", "2026"]
        run = subprocess.run(cmd, capture_output=True, text=True)
        self.assertEqual(run.returncode, 0, run.stderr[-3000:])
        a, b = load(self.full / "latest.pt"), load(out / "latest.pt")
        diffs = {f"net{n}": largest(a["nets"][n], b["nets"][n]) for n in ("G", "F", "D")}
        diffs["ema"] = largest(a["ema"], b["ema"])
        for i, n in enumerate(("G", "D", "F")):
            diffs[f"adam{n}"] = largest(a["opts"][i]["state"], b["opts"][i]["state"])
        for name in ("gen_000002_ema.pt", "gen_000002_raw.pt", "gen_000004_ema.pt", "gen_000004_raw.pt"):
            diffs[name] = largest(load(self.full / name), load(out / name))
        mine, theirs = last_log(self.full), last_log(out)
        for k in ("G_GAN", "D_real", "D_fake", "G", "NCE", "NCE_Y", "lr"):
            diffs["loss_" + k] = abs(mine[k] - theirs[k])
        self.assertTrue(np.array_equal(a["rng"]["numpy"][1], b["np_rng"][1]))
        self.assertLessEqual(float(np.max(list(diffs.values()))), 1e-6)

    def test_resume_equals_uninterrupted(self):
        part = self.base / "part"
        first = adapter.run_training(0, self.bank, part, device_str="cpu", stop_after_steps=3, test_overrides=SMALL)
        self.assertEqual((first["final_step"], first["completed"]), (3, False))
        (part / "latest.pt").write_bytes(b"corrupt")
        second = adapter.run_training(0, self.bank, part, device_str="cpu", test_overrides=SMALL)
        self.assertTrue(second["completed"])
        a, b = load(self.full / "latest.pt"), load(part / "latest.pt")
        diff = max(largest(a[k], b[k]) for k in ("nets", "ema", "opts"))
        self.assertEqual(diff, 0.0)
        self.assertTrue(torch.equal(a["rng"]["torch"], b["rng"]["torch"]))
        self.assertTrue(np.array_equal(a["rng"]["numpy"][1], b["rng"]["numpy"][1]))
        self.assertEqual(a["rng"]["python"], b["rng"]["python"])
        self.assertEqual(self.res["last_losses"], second["last_losses"])
        steps = [json.loads(x)["step"] for x in (part / "log.jsonl").read_text().splitlines()]
        self.assertEqual(steps, sorted(set(steps)))

    def test_changed_settings_refused(self):
        for bad in ({**SMALL, "lr": 1e-3}, {**SMALL, "batch_size": 2}, {"seed": 1}):
            with self.assertRaises(ValueError):
                adapter.run_training(0, self.bank, self.base / "x", device_str="cpu", test_overrides=bad)
        with self.assertRaisesRegex(ValueError, "total_steps"):
            adapter.run_training(0, self.bank, self.full, device_str="cpu", test_overrides={**SMALL, "total_steps": 6})
        with self.assertRaises(ValueError):
            trainer.resolve_protocol(0, torch.device("mps"), SMALL)

    def test_command_line_refuses_changed_settings(self):
        from shared import train_cli

        for flag in ("--lr=1e-3", "--batch-size=2", "--steps=10", "--crop=256", "--pool-size=50", "--lambda_NCE=2"):
            self.assertEqual(train_cli.main(["--fold", "0", flag], adapter=adapter, repo_root=ROOT), 2)

    def test_test_data_never_opened(self):
        names = sorted({Path(p).name for p in self.opened if p.endswith(".npy")})
        self.assertEqual(names, ["train_he.npy", "train_tho.npy"])

    def test_non_finite_stops_and_keeps_checkpoint(self):
        run = self.base / "nan"
        adapter.run_training(0, self.bank, run, device_str="cpu", stop_after_steps=2, test_overrides=SMALL)
        before = (run / "latest.pt").read_bytes()

        def bad_step(model):
            for name in model.loss_names:
                setattr(model, "loss_" + name, torch.tensor(float("nan")))

        with mock.patch.object(trainer.CUTModel, "optimize_parameters", bad_step):
            with self.assertRaisesRegex(FloatingPointError, "NaN/Inf"):
                adapter.run_training(0, self.bank, run, device_str="cpu", test_overrides=SMALL)
        self.assertEqual((run / "latest.pt").read_bytes(), before)
        self.assertTrue((run / "non_finite.json").is_file())
        self.assertIn(run / "non_finite.json", adapter.list_return_artifacts(run))

    def test_ctrl_c_saves_then_stops(self):
        run = self.base / "stop"
        real = trainer.CUTModel.optimize_parameters

        def step_with_signal(model):
            real(model)
            trainer.signal.raise_signal(trainer.signal.SIGINT)

        with mock.patch.object(trainer.CUTModel, "optimize_parameters", step_with_signal):
            with self.assertRaises(KeyboardInterrupt):
                adapter.run_training(0, self.bank, run, device_str="cpu", test_overrides=SMALL)
        self.assertEqual(load(run / "latest.pt")["step"], 1)

    def test_protocol_and_schedule(self):
        p = protocol_config(3)
        want = {"seed": 2029, "crop": 384, "batch_size": 4, "total_steps": 41000, "lr": 2e-4, "beta1": 0.5,
                "beta2": 0.999, "ema_decay": 0.999, "pool_size": 0, "nce_T": 0.07, "num_patches": 256,
                "init_type": "xavier", "precision": "float32"}
        self.assertEqual({k: p[k] for k in want}, want)
        self.assertEqual(MILESTONE_FILES[0], "gen_010250_ema.pt")
        self.assertEqual(MILESTONE_FILES[-1], "gen_041000_raw.pt")
        self.assertEqual(len(MILESTONE_FILES), 8)
        self.assertEqual(adapter.get_model_spec()["checkpoint_milestones"], list(MILESTONE_FILES))
        self.assertEqual(trainer.lr_at(20499, 41000, 2e-4), 2e-4)
        self.assertAlmostEqual(trainer.lr_at(30750, 41000, 2e-4), 1e-4)
        self.assertEqual(trainer.lr_at(41000, 41000, 2e-4), 0.0)

    def test_preflight_and_parity(self):
        res = adapter.preflight_check(ROOT, ROOT, device="cpu", allow_cpu_test=True)
        self.assertTrue(res["ok"])
        out = adapter.parity_tensors(torch.device("cpu"))
        self.assertTrue(all(t.dtype == torch.float32 and bool(torch.isfinite(t).all()) for t in out.values()))
        model = trainer.build_model(protocol_config(0), torch.device("cpu"), device_check._batch(64, 4))
        for n in model.model_names:
            count = sum(1 for _ in getattr(model, "net" + n).parameters())
            single = sum(k.startswith(f"grad_norm_{n}_") for k in out)
            self.assertEqual(single + out[f"grad_norms_bias_{n}"].numel(), count)

    def test_nan_update_is_reported(self):
        res = device_check.one_step(torch.device("cpu"))
        res["after"]["G"][3][0] = float("nan")
        res["ema_after"][next(iter(res["ema_after"]))].view(-1)[0] = float("nan")
        self.assertTrue(all(np.isnan(x) for x in device_check.update_errors(res)))

    def test_upsample_output_is_contiguous(self):
        for size in (16, 17):
            layer = networks.Upsample(8)
            self.assertTrue(layer(torch.rand(2, 8, size, size)).is_contiguous())

    def test_products_receive_contiguous_tensors(self):
        seen, wrong = set(), set()

        def watch(owner, name):
            real = getattr(owner, name)

            def call(*args, **kwargs):
                seen.add(name)
                for i, value in enumerate((*args, *kwargs.values())):
                    if torch.is_tensor(value) and not value.is_contiguous():
                        wrong.add((name, i, tuple(value.shape)))
                return real(*args, **kwargs)

            return mock.patch.object(owner, name, call)

        functional = torch.nn.functional
        with watch(functional, "conv2d"), watch(functional, "conv_transpose2d"), watch(functional, "linear"), watch(torch, "bmm"):
            device_check.one_step(torch.device("cpu"))
        self.assertEqual(seen, {"conv2d", "conv_transpose2d", "linear", "bmm"})
        self.assertEqual(wrong, set())

    def test_no_direct_device_calls(self):
        for path in (ROOT / "model_pkg").rglob("*.py"):
            text = path.read_text(encoding="utf-8")
            for word in ("torch.cuda", ".cuda(", "torch.mps", "DataParallel", "FALLBACK"):
                self.assertNotIn(word, text, path.name)


if __name__ == "__main__":
    unittest.main()
