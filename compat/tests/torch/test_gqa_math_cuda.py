"""Grouped heads in explicitly requested CUDA math attention."""
import torch
import pytest
import numpy as np
import jittor as jt


@pytest.mark.parametrize("causal", [False, True])
def test_grouped_math(causal, monkeypatch):
    monkeypatch.setenv("JITTOR_TORCH_GQA_MATH", "1")
    names = ["flash", "cudnn", "math", "mem_efficient"]
    flags = {n: getattr(torch.backends.cuda, n + "_sdp_enabled")() for n in names}
    baseline = jt.core.backend_fallback_count()
    try:
        for name in names:
            getattr(torch.backends.cuda, "enable_" + name + "_sdp")(name == "math")
        with jt.flag_scope(use_cuda=1), torch.no_grad():
            rng = np.random.default_rng(1042)
            def tensor(a):
                return torch.tensor(a, dtype=torch.bfloat16, device="cuda")
            q = tensor(rng.standard_normal((1, 14, 17, 64)).astype("f"))
            k, v = rng.standard_normal((2, 1, 2, 17, 64)).astype("f")
            sdpa = torch.nn.functional.scaled_dot_product_attention
            gold = sdpa(q, tensor(k.repeat(7, axis=1)), tensor(v.repeat(7, axis=1)), is_causal=causal)
            out = sdpa(q, tensor(k), tensor(v), is_causal=causal, enable_gqa=True)
            assert out.is_cuda and out.dtype == torch.bfloat16
            np.testing.assert_array_equal(out.float().cpu().numpy(), gold.float().cpu().numpy())
        assert jt.core.backend_fallback_count() == baseline
    finally:
        for name in names:
            getattr(torch.backends.cuda, "enable_" + name + "_sdp")(flags[name])
