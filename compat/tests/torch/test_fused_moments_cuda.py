"""Check CUDA fused AdamW rounding at the first update."""
import numpy as np
import pytest
import torch
import jittor as jt


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_fused_moments(dtype):
    rng = np.random.default_rng(842)
    baseline = jt.core.backend_fallback_count()
    with jt.flag_scope(use_cuda=1):
        def device(v):
            return torch.tensor(v, device="cuda", dtype=dtype)

        def host(v):
            assert v.is_cuda and v.dtype == dtype
            return v.detach().float().cpu().numpy().copy()

        p = torch.nn.Parameter(device(rng.normal(size=4096).astype("f") * .01))
        opt = torch.optim.AdamW([p], lr=.0001, betas=(.9, .95), weight_decay=.1,
                                eps=1e-8, fused=True)
        p.grad = device(rng.normal(size=4096).astype("f") * .03)
        x, g = host(p), host(p.grad)
        f = np.float32
        u, v = f(1) - f(.9), f(1) - f(.95)
        m, var = u * g, v * (g * g)
        rate = f(.0001)
        decayed = (x.astype("d") * (1. - float(rate * f(.1)))).astype("f")
        expected = decayed - m * (rate / u) / (np.sqrt(var) / np.sqrt(v) + f(1e-8))
        opt.step()
        for actual, ref in [(p, expected), (opt.state[p]["exp_avg"], m),
                            (opt.state[p]["exp_avg_sq"], var)]:
            np.testing.assert_array_equal(host(actual), host(device(ref)))
    assert jt.core.backend_fallback_count() == baseline


def test_fused_second_moments():
    """Nonzero state distinguishes FMA order from separately rounded products."""
    rng = np.random.default_rng(1065)
    baseline = jt.core.backend_fallback_count()
    with jt.flag_scope(use_cuda=1):
        p = torch.nn.Parameter(torch.zeros(4096, device="cuda", dtype=torch.float32))
        opt = torch.optim.AdamW([p], lr=.0001, betas=(.9, .95), fused=True)
        states = {"exp_avg": np.zeros(4096, "f"), "exp_avg_sq": np.zeros(4096, "f")}
        for step in range(2):
            g = rng.normal(size=4096).astype("f") * .03
            p.grad = torch.tensor(g, device="cuda")
            opt.step()
            for key, beta, sample in (("exp_avg", .9, g), ("exp_avg_sq", .95, g * g)):
                old = states[key]
                b = np.float32(beta)
                term = (np.float32(1) - b) * sample
                expected = (old.astype("d") * float(b) + term).astype("f")
                if step:
                    assert np.any(expected != old * b + term)
                actual = opt.state[p][key]
                assert actual.is_cuda and actual.dtype == torch.float32
                np.testing.assert_array_equal(actual.detach().cpu().numpy(), expected)
                states[key] = expected
    assert jt.core.backend_fallback_count() == baseline


def test_fused_bias_correction_rounds_power_before_subtraction():
    baseline = jt.core.backend_fallback_count()
    with jt.flag_scope(use_cuda=1):
        rng = np.random.default_rng(1074)
        expected = np.zeros(4096, dtype="f")
        p = torch.nn.Parameter(torch.zeros(4096, device="cuda", dtype=torch.float32))
        opt = torch.optim.AdamW([p], lr=.00005, betas=(.9, .95), weight_decay=0,
                                eps=1e-8, fused=True)
        f = np.float32
        for step in (1, 2):
            p.grad = torch.tensor(rng.normal(size=4096).astype("f"), device="cuda")
            opt.step()
            m, v = (opt.state[p][k].detach().cpu().numpy().copy()
                    for k in ("exp_avg", "exp_avg_sq"))
            scale = f(.00005) / (f(1) - f(float(f(.9)) ** step))
            corr = np.sqrt(f(1) - f(float(f(.95)) ** step))
            expected -= m * scale / (np.sqrt(v) / corr + f(1e-8))
            assert p.is_cuda
            np.testing.assert_array_equal(p.detach().cpu().numpy(), expected)
    assert jt.core.backend_fallback_count() == baseline
