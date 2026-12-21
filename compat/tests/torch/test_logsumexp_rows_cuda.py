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


@pytest.mark.cuda
@pytest.mark.parametrize("width", [128, 252, 256, 500, 512, 680, 1020, 1024, 1536, 2048])
def test_short_sum_cuda(monkeypatch, width):
    if not capability.check_accelerator("cuda", backend=jt).enabled:
        pytest.skip("CUDA runtime required")
    from jittor.backends.cuda.kernels.math.logsumexp_rows import short_row_sum
    monkeypatch.setenv("JITTOR_TORCH_SHORT_ROW_SUM", "1")
    before = jt.core.backend_fallback_count()
    rng = np.random.default_rng(84 + width)
    values = rng.normal(size=(2, width)).astype(np.float32)
    x = torch.tensor(values, device="cuda", requires_grad=True)
    assert short_row_sum(x.half()) is None
    assert short_row_sum(x[:, :-1]) is None
    threads = min(256, 1 << ((width // 4).bit_length() - 1))
    padded = np.pad(values, ((0, 0), (0, (-width) % (4 * threads))))
    blocks = padded.reshape(2, -1, threads, 4)
    lanes = sum(blocks.transpose(1, 0, 2, 3))
    expected = sum(lanes.transpose(2, 0, 1))
    while expected.shape[1] > 1:
        a, b = np.split(expected, 2, axis=1)
        expected = a + b
    y = x.sum(-1)
    kept = torch.sum(x, dim=1, keepdim=True)
    assert y.is_cuda and kept.is_cuda
    np.testing.assert_array_equal(y.detach().cpu().numpy(), expected[:, 0])
    np.testing.assert_array_equal(kept.detach().cpu().numpy(), expected)
    dy = torch.tensor([0.25, -0.5], device="cuda")
    dx, = torch.autograd.grad(y, x, grad_outputs=dy)
    assert dx.is_cuda
    np.testing.assert_array_equal(dx.cpu().numpy(), np.repeat([[0.25], [-0.5]], width, axis=1))
    assert jt.core.backend_fallback_count() == before
