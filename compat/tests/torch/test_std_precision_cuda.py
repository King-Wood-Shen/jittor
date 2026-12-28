"""Reduced-precision standard deviation rounds after taking the square root."""
import jittor as jt
import numpy as np
import pytest
import torch


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("unbiased", [False, True])
def test_low_precision_std(dtype, unbiased):
    before = jt.core.backend_fallback_count()
    with jt.flag_scope(use_cuda=1):
        data = [[0., 0., 0.5, 0.75], [0., 0., 512., 1024.]]
        x = torch.tensor(data, device="cuda", dtype=dtype)
        for dim in (-1, (0, 1)):
            got = torch.std(x, dim=dim, unbiased=unbiased, keepdim=True)
            assert got.dtype == dtype and got.is_cuda
            expected = np.std(np.asarray(data, dtype=np.float64), axis=dim,
                              ddof=int(unbiased), keepdims=True)
            rounded = torch.tensor(expected, device="cuda", dtype=dtype)
            np.testing.assert_array_equal(got.float().cpu().numpy(), rounded.float().cpu().numpy())
    assert jt.core.backend_fallback_count() == before
