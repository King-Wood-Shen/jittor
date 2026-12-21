"""Gradients for small FP32 products with a transposed right operand."""
import jittor as jt
import numpy as np
import pytest
import torch


@pytest.mark.parametrize("rows,cols,width", [(4, 4, 1024), (7, 3, 64), (33, 5, 32)])
def test_short_fma(monkeypatch, rows, cols, width):
    monkeypatch.setenv("JITTOR_TORCH_SHORT_FMA", "1")
    rng = np.random.default_rng(413)
    a, b, g = [rng.normal(size=s).astype("float32")
               for s in [(rows, width), (cols, width), (rows, cols)]]
    baseline = jt.core.backend_fallback_count()
    with jt.flag_scope(use_cuda=1):
        x, y = [torch.tensor(v, device="cuda", requires_grad=True) for v in (a, b)]
        z = torch.matmul(x, y.T)
        dx, dy = torch.autograd.grad((z * torch.tensor(g, device="cuda")).sum(), (x, y))
        assert dx.is_cuda and dy.is_cuda
        for actual, ref in [(dx, g.astype("float64") @ b), (dy, g.T.astype("float64") @ a)]:
            np.testing.assert_allclose(actual.cpu().numpy(), ref, atol=5e-6, rtol=1e-5)
    assert jt.core.backend_fallback_count() == baseline
    if rows <= 32:
        expected = np.zeros_like(b)
        for i in range(rows):
            expected = (expected + g[i, :, None].astype("float64") * a[i]).astype("float32")
        np.testing.assert_array_equal(dy.cpu().numpy(), expected)
