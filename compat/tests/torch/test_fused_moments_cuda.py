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
