"""torch.optim.AdamW takes the fused list update on CUDA by default.

torch's default AdamW (fused=None, foreach=None) is a multi-tensor kernel on
CUDA. The per-parameter update here built about ten graph nodes per tensor,
and on a 450-tensor diffusers UNet that step alone outweighed the forward:
ddpm training went 210.7 -> 105.6 ms a step with the fused update. What the
fused path must preserve is the answer, and the caller's choice to opt out.
"""

import unittest

import numpy as np
import torch

import jittor as jt
from _helpers import capability as _test_capability


def _train(fused=None, steps=4):
    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(16, 33), torch.nn.GELU(),
                                torch.nn.Linear(33, 4)).to("cuda")
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2, weight_decay=0.1, fused=fused)
    rng = np.random.RandomState(1)
    for _ in range(steps):
        x = torch.tensor(rng.randn(8, 16).astype("float32"), device="cuda")
        loss = model(x).pow(2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return [p.detach().cpu().numpy() for p in model.parameters()]


@unittest.skipIf(not _test_capability.check_accelerator("cuda", backend=jt).enabled,
                 "no usable CUDA in this build")
class TestAdamwDecayRounding(unittest.TestCase):
    def test_explicit_fused_fp32_moments(self):
        # Compute each multiply-add with a single FP32 rounding. These
        # bounded FP32 inputs keep the product and sum exact in FP64.
        def fma(a, b, c):
            return (np.float64(a) * b.astype(np.float64) + c.astype(np.float64)).astype(np.float32)

        b1, b2 = np.float32(.9), np.float32(.95)
        rng = np.random.RandomState(123)
        with jt.flag_scope(use_cuda=1):
            for size in (17, 128):
                m = np.zeros(size, np.float32)
                v = np.zeros_like(m)
                p = torch.nn.Parameter(torch.tensor(m, device="cuda"))
                opt = torch.optim.AdamW([p], lr=1e-4, betas=(.9, .95), weight_decay=.1, fused=True)
                for _ in range(5):
                    g = rng.uniform(-1, 1, size).astype(np.float32)
                    square = g * g
                    m = fma(b1, m, fma(-b1, g, g))
                    v = fma(b2, v, fma(-b2, square, square))
                    p.grad = torch.tensor(g, device="cuda")
                    opt.step()
                    for name, expected in (("exp_avg", m), ("exp_avg_sq", v)):
                        state = opt.state[p][name]
                        self.assertTrue(state.is_cuda)
                        np.testing.assert_array_equal(state.detach().cpu().numpy(), expected)

    def test_explicit_fused_fp32_second_update(self):
        # The cosine schedule changes the learning rate at step two.
        # Starting near zero exposes rounding in the bias correction.
        f = np.float32
        b1, b2 = f(.9), f(.95)
        with jt.flag_scope(use_cuda=1):
            p = torch.nn.Parameter(torch.tensor(np.zeros(17, dtype=f), device="cuda"))
            opt = torch.optim.AdamW([p], lr=1e-4, betas=(.9, .95), weight_decay=.1, fused=True)
            rng = np.random.RandomState(102)
            for step, rate in enumerate((1e-4, 9.045084971874738e-5), 1):
                opt.param_groups[0]["lr"] = rate
                p.grad = torch.tensor(rng.uniform(-1, 1, 17).astype(f), device="cuda")
                before = p.detach().cpu().numpy().copy()
                opt.step()
                m, v = [opt.state[p][k].detach().cpu().numpy() for k in ("exp_avg", "exp_avg_sq")]
                decayed = (before.astype(np.float64) * (1. - float(f(rate) * f(.1)))).astype(f)
                alpha = f(rate) / (f(1) - f(float(b1) ** step))
                correction = np.sqrt(f(1) - f(float(b2) ** step))
                expected = decayed - (m * alpha) / (np.sqrt(v) / correction + f(1e-8))
                np.testing.assert_array_equal(p.detach().cpu().numpy(), expected)

    def test_explicit_fused_and_default_decay(self):
        # These FP32 inputs distinguish subtracting the decay from applying
        # a pre-rounded multiplier. Five values also exercise the scalar tail.
        x = np.array([-.01055908203125, -.01214599609375, 0., 1., .01055908203125],
                     dtype=np.float32)
        rate = np.float32(1e-4) * np.float32(.1)
        subtract = (x.astype(np.float64) * (1. - float(rate))).astype(np.float32)
        multiply = x * (np.float32(1.) - rate)
        self.assertFalse(np.array_equal(subtract, multiply))
        with jt.flag_scope(use_cuda=1):
            for fused, expected in ((True, subtract), (None, multiply), (True, subtract)):
                p = torch.nn.Parameter(torch.tensor(x, device="cuda"))
                opt = torch.optim.AdamW([p], lr=1e-4, weight_decay=.1, fused=fused)
                p.grad = torch.zeros_like(p)
                opt.step()
                self.assertTrue(p.is_cuda)
                np.testing.assert_array_equal(p.detach().cpu().numpy(), expected)


@unittest.skipIf(not _test_capability.check_accelerator("cuda", backend=jt).enabled,
                 "no usable CUDA in this build")
class TestAdamwFusedByDefault(unittest.TestCase):
    def setUp(self):
        from jittor.backends.cuda.kernels.optim import fused_adamw_cuda
        self.module = fused_adamw_cuda
        self.calls = []
        original = fused_adamw_cuda._cuda_fused_adamw_updates

        def counted(*args):
            self.calls.append(1)
            return original(*args)

        from jittor._runtime.dispatch import override_kernel
        scope = override_kernel("optim.adamw_fused", "cuda", counted,
                                supports=fused_adamw_cuda._supports)
        scope.__enter__()
        self.addCleanup(scope.__exit__, None, None, None)

    def test_the_default_is_fused_and_matches_the_per_parameter_update(self):
        with jt.flag_scope(use_cuda=1):
            reference = _train(fused=False)
            self.assertEqual(self.calls, [])
            fused = _train()
        self.assertEqual(len(self.calls), 4)
        for want, got in zip(reference, fused):
            np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-7)


if __name__ == "__main__":
    unittest.main()
