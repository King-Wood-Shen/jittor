"""Contiguous inference row reductions and partial warp scans."""
import jittor as jt
import numpy as np
import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


@pytest.mark.parametrize("width,length", [(1024, 225), (8192, 449), (1024, 480)])
def test_ordered_rows_cuda(monkeypatch, width, length):
    monkeypatch.setenv("JITTOR_TORCH_ORDERED_ROWS", "1")
    baseline = jt.core.backend_fallback_count()
    a = np.arange(length * width, dtype=np.int32).reshape(1, length, 32, width // 32)
    a = ((a % 13) - 5).astype(np.float32)
    expected = np.cumsum(a.sum((2, 3), keepdims=True), axis=1)
    with jt.flag_scope(use_cuda=1), torch.no_grad():
        x = torch.tensor(a, device="cuda")
        y = x.sum((2, 3), keepdim=True).cumsum(1)
        assert y.is_cuda and y.dtype == torch.float32
        np.testing.assert_array_equal(y.cpu().numpy(), expected)
    assert jt.core.backend_fallback_count() == baseline
