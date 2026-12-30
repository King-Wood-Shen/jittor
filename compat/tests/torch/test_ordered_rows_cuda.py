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


def test_ordered_rsqrt_cuda(monkeypatch):
    # Float32 input and output bits from the native CUDA rsqrt operation.
    src = np.array([1061518996, 1060870008, 1060873479, 1060263379], dtype=np.uint32)
    expected = np.array([1066515247, 1066764089, 1066762706, 1067015191], dtype=np.uint32)
    monkeypatch.setenv("JITTOR_TORCH_ORDERED_ROWS", "1")
    baseline = jt.core.backend_fallback_count()
    with jt.flag_scope(use_cuda=1), torch.no_grad():
        x = torch.tensor(src.view(np.float32), device="cuda")
        y = torch.rsqrt(x)
        assert y.is_cuda and y.dtype == torch.float32
        np.testing.assert_array_equal(y.cpu().numpy().view(np.uint32), expected)
    assert jt.core.backend_fallback_count() == baseline


@pytest.mark.parametrize("width", [128, 1536, 2048])
def test_ordered_mean_cuda(monkeypatch, width):
    monkeypatch.setenv("JITTOR_TORCH_ORDERED_MEAN", "1")
    a = np.random.default_rng(73).normal(size=(2, 7, width)).astype(np.float32)
    lanes = np.zeros((14, 32, 4), dtype=np.float32)
    for tile in a.reshape(14, -1, 32, 4).transpose(1, 0, 2, 3):
        lanes += tile
    sums = lanes[:, :, 0].copy()
    for j in range(1, 4):
        sums += lanes[:, :, j]
    for half in (16, 8, 4, 2, 1):
        sums = sums[:, :half] + sums[:, half:]
    expected = sums.reshape(2, 7, 1) * np.float32(1 / width)
    baseline = jt.core.backend_fallback_count()
    with jt.flag_scope(use_cuda=1), torch.no_grad():
        x = torch.tensor(a, device="cuda")
        y = x.mean(-1, keepdim=True)
        assert y.is_cuda and y.dtype == torch.float32
        np.testing.assert_array_equal(y.cpu().numpy(), expected)
    assert jt.core.backend_fallback_count() == baseline


def test_ordered_mean_transposed_cuda(monkeypatch):
    monkeypatch.setenv("JITTOR_TORCH_ORDERED_MEAN", "1")
    raw = np.random.default_rng(481).normal(size=(1, 1536, 225)).astype(np.float32)
    baseline = jt.core.backend_fallback_count()
    with jt.flag_scope(use_cuda=1), torch.no_grad():
        x = torch.tensor(raw, device="cuda").permute(0, 2, 1)
        expected = x.contiguous().mean(-1, keepdim=True)
        actual = x.mean(-1, keepdim=True)
        assert tuple(x.stride())[-2:] == (1, 225)
        assert actual.is_cuda and actual.dtype == torch.float32
        np.testing.assert_array_equal(actual.cpu().numpy(), expected.cpu().numpy())
    assert jt.core.backend_fallback_count() == baseline


@pytest.mark.parametrize("width,length", [(128, 7), (1536, 225), (2048, 17)])
def test_strided_mean_order_cuda(monkeypatch, width, length):
    monkeypatch.setenv("JITTOR_TORCH_ORDERED_MEAN", "1")
    monkeypatch.setenv("JITTOR_TORCH_STRIDED_MEAN", "1")
    raw = np.random.default_rng(938).normal(size=(1, width, length)).astype("f")
    partial = np.zeros((4, 16, length), dtype="f")
    for tile in raw.reshape(-1, 4, 16, length):
        partial += tile
    sums = partial[0] + partial[1] + partial[2] + partial[3]
    for half in (8, 4, 2, 1):
        sums = sums[:half] + sums[half:]
    expected = sums.reshape(1, length, 1) * np.float32(1 / width)
    before = jt.core.backend_fallback_count()
    with jt.flag_scope(use_cuda=1), torch.no_grad():
        x = torch.tensor(raw, device="cuda").permute(0, 2, 1)
        y = x.mean(dim=-1, keepdim=True)
        assert y.is_cuda and tuple(x.stride())[-2:] == (1, length)
        np.testing.assert_array_equal(y.cpu().numpy(), expected)
    assert jt.core.backend_fallback_count() == before


@pytest.mark.parametrize("shape,dim", [((1, 209, 2, 256), -1), ((2, 7, 3, 128), 3)])
def test_ordered_mean_contiguous_four_dimensions(monkeypatch, shape, dim):
    monkeypatch.setenv("JITTOR_TORCH_ORDERED_MEAN", "1")
    values = np.random.default_rng(248).standard_normal(shape).astype(np.float32)
    values = np.square(values)
    width = shape[-1]
    rows = int(np.prod(shape[:-1]))
    lanes = np.zeros((rows, 32, 4), dtype=np.float32)
    for tile in values.reshape(rows, -1, 32, 4).transpose(1, 0, 2, 3):
        lanes += tile
    sums = lanes[:, :, 0].copy()
    for col in range(1, 4):
        sums += lanes[:, :, col]
    for half in (16, 8, 4, 2, 1):
        sums = sums[:, :half] + sums[:, half:]
    expected = sums.reshape(shape[:-1] + (1,)) * np.float32(1 / width)
    before = jt.core.backend_fallback_count()
    with jt.flag_scope(use_cuda=1), torch.no_grad():
        x = torch.tensor(values, device="cuda")
        y = x.mean(dim, keepdim=True)
        assert y.is_cuda and y.dtype == torch.float32
        assert tuple(y.shape) == expected.shape
        np.testing.assert_array_equal(y.cpu().numpy(), expected)
    assert jt.core.backend_fallback_count() == before
