"""Short FP32 row cross entropy with ignored labels."""
import jittor as jt
import numpy as np
import pytest
import torch


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("width,reduction", [(4,"mean"), (7,"none"), (32,"sum")])
def test_short_ce(monkeypatch, width, reduction):
    monkeypatch.setenv("JITTOR_TORCH_SHORT_CE", "1")
    ref = np.random.default_rng(511).normal(size=(4, width)).astype("float32")
    ref += np.float32(500)
    centered = ref.astype("float64") - ref.max(axis=1, keepdims=True)
    logp = centered - np.log(np.exp(centered).sum(axis=1, keepdims=True))
    losses = -logp[np.arange(4), np.arange(4)]
    losses[1] = 0
    grad = np.exp(logp)
    grad[np.arange(4), np.arange(4)] -= 1
    grad[1] = 0
    divisor = 3 if reduction == "mean" else 1
    expected = losses if reduction == "none" else losses.sum() / divisor
    baseline = jt.core.backend_fallback_count()
    with jt.flag_scope(use_cuda=1):
        x = torch.tensor(ref, device="cuda", requires_grad=True)
        t = torch.tensor([0, -100, 2, 3], device="cuda", dtype=torch.long)
        y = torch.nn.functional.cross_entropy(x, t, reduction=reduction)
        dx, = torch.autograd.grad(y.sum(), (x,))
        assert y.is_cuda and dx.is_cuda
        np.testing.assert_allclose(y.detach().cpu().numpy(), expected, atol=1e-6, rtol=1e-6)
        np.testing.assert_allclose(dx.cpu().numpy(), grad / divisor, atol=1e-6, rtol=1e-6)
    assert jt.core.backend_fallback_count() == baseline
