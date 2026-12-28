"""Low-precision tanh GELU should round once, after evaluating the polynomial."""
import numpy as np
import pytest
import torch
import jittor as jt


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_gelu_tanh_precision(dtype):
    with jt.flag_scope(use_cuda=1), torch.no_grad():
        before = jt.core.backend_fallback_count()
        x = torch.tensor([-.875, -.25, 0., .125, .375, .5, .75, 1., 1.75, 3.5],
                         dtype=dtype, device="cuda")
        got = torch.nn.functional.gelu(x, approximate="tanh")
        expected = torch.nn.functional.gelu(x.float(), approximate="tanh").to(dtype=dtype)
        assert got.is_cuda and got.dtype == dtype
        np.testing.assert_array_equal(got.float().cpu().numpy(), expected.float().cpu().numpy())
        assert jt.core.backend_fallback_count() == before
