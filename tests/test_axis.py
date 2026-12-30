"""CPU checks for the two matched encoders and the recorded Table B4 scores."""
import tempfile
import unittest
from pathlib import Path

import torch

from scripts.va_sri.axis_ablation import REFERENCE, SEEDS, scores_csv, summarize
from scripts.va_sri.model import VASRI


class AxisTest(unittest.TestCase):
    def test_paired_encoders(self):
        for channels, expected in [(7, 205592), (21, 210044)]:
            for seed in SEEDS:
                with self.subTest(channels=channels, seed=seed):
                    self.check_pair(channels, expected, seed)

    def check_pair(self, c, expected, seed):
        tt = VASRI(c, seed=seed, second_axis="time").eval()
        tv = VASRI(c, seed=seed).eval()  # original default
        self.assertEqual(tt.state_dict().keys(), tv.state_dict().keys())
        for name, tensor in tt.state_dict().items():
            self.assertTrue(torch.equal(tensor, tv.state_dict()[name]), name)
        self.assertEqual(sum(p.numel() for n, p in tt.named_parameters()
                             if not n.startswith("base.proj.")), expected)

        x = torch.randn(2, 96, c, generator=torch.Generator().manual_seed(seed))
        mask = torch.ones_like(x)
        mask[:, 17:41] = 0
        inputs = torch.cat((x * mask, mask), dim=-1)
        changed = inputs.clone()
        changed[:, :, 0] += 2 * mask[:, :, 0]
        for model, shape in [(tt, (2*c, 11, 64)), (tv, (2*11, c, 64))]:
            shapes = []
            hooks = [layer.register_forward_pre_hook(lambda _, args: shapes.append(tuple(args[0].shape)))
                     for layer in model.base.second_blocks]
            with torch.no_grad():
                first, final = model.forward_recon_refine(inputs)
                for h in hooks:
                    h.remove()
                self.assertEqual(shapes, [shape] * 3)
                self.assertTrue(torch.equal(final[mask.bool()], x[mask.bool()]))
                self.assertFalse(torch.equal(first, final))
                # Before the local convolution, only T+V should mix variables.
                other = model.compose_stage1(changed)
                self.assertEqual(torch.equal(first[..., 1:], other[..., 1:]), model is tt)
            model.train()
            model(inputs).square().mean().backward()
            for layer in model.base.second_blocks:
                self.assertGreater(layer.mha.in_proj_weight.grad.abs().sum().item(), 0)

    def test_reload(self):
        cfg = dict(seed=42, no_identity=False, vga="off")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "best.pt"
            weights = VASRI(7, seed=42).state_dict()
            torch.save({"model": weights}, path)
            self.assertEqual(VASRI.from_run(7, cfg, path).base.variant, "time_channel")
            legacy = dict(cfg, variant="time_time")
            self.assertEqual(VASRI.from_run(7, legacy, path).base.variant, "time_time")
            torch.save({"model": weights, "second_axis": "time"}, path)
            self.assertEqual(VASRI.from_run(7, dict(cfg, second_axis="time"), path).base.variant,
                             "time_time")
            with self.assertRaises(ValueError):
                VASRI.from_run(7, cfg, path)
        with self.assertRaises(ValueError):
            VASRI(7, seed=42, vga="beta_g", second_axis="time")

    def test_reference(self):
        rows = list(scores_csv(REFERENCE))
        means, (tt, tv), better = summarize(rows)
        self.assertEqual(len(means), 5)
        self.assertEqual(better, 15)
        self.assertAlmostEqual(tt, 0.06613067388011774)
        self.assertAlmostEqual(tv, 0.04583212028165108)
        self.assertEqual(f"{1-tv/tt:.2%}", "30.69%")
        for bad in [rows[:-1], rows + rows[:1], [(*rows[0][:-1], float("nan")), *rows[1:]]]:
            with self.assertRaises(ValueError):
                summarize(bad)
