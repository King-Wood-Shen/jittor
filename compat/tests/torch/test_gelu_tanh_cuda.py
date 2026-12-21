"""Low precision GELU must keep its negative tail and gradient on CUDA."""
import jittor as jt
import numpy as np
import pytest
import torch


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_gelu_tanh_cuda(dtype):
    before = jt.core.backend_fallback_count()
    with jt.flag_scope(use_cuda=1):
        x = torch.tensor([-4., -3., -1., 0., 1., 3.], device="cuda",
                         dtype=dtype, requires_grad=True)
        y = torch.nn.functional.gelu(x, approximate="tanh")
        assert y.is_cuda and y.dtype == dtype
        v = y.detach().float().cpu().numpy()
        assert v[0] < 0 and v[1] < 0 and v[3] == 0
        np.testing.assert_allclose(v[[1, 2, 4]], [-0.00363739, -0.158808, 0.841192],
                                   rtol=0.005, atol=0.000001)
        y.sum().backward()
        assert x.grad.is_cuda and x.grad.dtype == dtype
        g = x.grad.float().cpu().numpy()
        assert np.isfinite(g).all() and g[3] == 0.5 and g[2] < 0
    assert jt.core.backend_fallback_count() == before
