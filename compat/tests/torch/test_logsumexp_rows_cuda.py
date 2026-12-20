"""CUDA row reduction gradients against an independent FP64 reference."""
import numpy as np
import pytest
import torch
import jittor as jt
from _helpers import capability


@pytest.mark.cuda
@pytest.mark.parametrize("keepdim", [False, True])
def test_row_logsumexp_cuda(monkeypatch, keepdim):
    if not capability.check_accelerator("cuda", backend=jt).enabled:
        pytest.skip("CUDA runtime required")
    from jittor.backends.cuda.kernels.math.logsumexp_rows import logsumexp_rows
    monkeypatch.setenv("JITTOR_TORCH_LSE_CUDA_ROWS", "1")
    before = jt.core.backend_fallback_count()
    rng = np.random.default_rng(420)
    values = rng.standard_normal((3, 4100)).astype(np.float32)
    vector = rng.standard_normal(values.shape).astype(np.float32)
    x = torch.tensor(values, device="cuda", requires_grad=True)
    v = torch.tensor(vector, device="cuda")
    assert logsumexp_rows(x[:, :-1].contiguous()) is None
    assert logsumexp_rows(x.half()) is None
    assert logsumexp_rows(x) is not None
    y = torch.logsumexp(x, dim=-1, keepdim=keepdim)
    assert tuple(y.shape) == ((3, 1) if keepdim else (3,))
    g, = torch.autograd.grad(y.sum(), x, create_graph=True)
    h, = torch.autograd.grad(g, x, grad_outputs=v)
    ref = np.logaddexp.reduce(values.astype(np.float64), axis=1, keepdims=True)
    prob = np.exp(values - ref)
    hv = prob * (vector - (prob * vector).sum(1, keepdims=True))
    for actual, expected in ((y, ref), (g, prob), (h, hv)):
        assert actual.is_cuda and actual.dtype == torch.float32
        data = actual.detach().cpu().numpy().reshape(expected.shape)
        np.testing.assert_allclose(data, expected, rtol=3e-6, atol=1e-8)
    assert jt.core.backend_fallback_count() == before
