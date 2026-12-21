"""Ordered inference means and reciprocal square roots."""
import jittor as jt
import numpy as np
import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


def test_ordered_rsqrt_cuda(monkeypatch):
    # Float32 input and output bits from the native CUDA rsqrt operation.
    src = np.array([1061518996, 1060870008, 1060873479, 1060263379], dtype=np.uint32)
    expected = np.array([1066515247, 1066764089, 1066762706, 1067015191], dtype=np.uint32)
    monkeypatch.setenv("JITTOR_TORCH_ORDERED_MEAN", "1")
    baseline = jt.core.backend_fallback_count()
    with jt.flag_scope(use_cuda=1), torch.no_grad():
        x = torch.tensor(src.view(np.float32).reshape(-1, 1), device="cuda")
        y = torch.rsqrt(x)
        assert y.is_cuda and y.dtype == torch.float32
        np.testing.assert_array_equal(y.cpu().numpy().view(np.uint32).reshape(-1), expected)
    assert jt.core.backend_fallback_count() == baseline


@pytest.mark.parametrize("width", [128, 1280, 2048])
def test_ordered_mean_cuda(monkeypatch, width):
    monkeypatch.setenv("JITTOR_TORCH_ORDERED_MEAN", "1")
    a = np.random.default_rng(73).normal(size=(14, width)).astype(np.float32)
    lanes = np.zeros((14, 32, 4), dtype=np.float32)
    for tile in a.reshape(14, -1, 32, 4).transpose(1, 0, 2, 3):
        lanes += tile
    sums = lanes[:, :, 0].copy()
    for j in range(1, 4):
        sums += lanes[:, :, j]
    for half in (16, 8, 4, 2, 1):
        sums = sums[:, :half] + sums[:, half:]
    expected = sums.reshape(14, 1) * np.float32(1 / width)
    baseline = jt.core.backend_fallback_count()
    with jt.flag_scope(use_cuda=1), torch.no_grad():
        x = torch.tensor(a, device="cuda")
        y = x.mean(-1, keepdim=True)
        assert y.is_cuda and y.dtype == torch.float32
        np.testing.assert_array_equal(y.cpu().numpy(), expected)
    assert jt.core.backend_fallback_count() == baseline
