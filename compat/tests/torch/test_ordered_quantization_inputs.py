"""Check detached CUDA reduction and symmetric FP32 endpoints."""
import numpy as np
import pytest
import torch


def _fold(values):
    while values.shape[-1] > 1:
        n = values.shape[-1] // 2
        values = values[:, :n] + values[:, n:]
    return values[:, 0]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="ordered CUDA reduction")
@pytest.mark.parametrize("length", [28672, 200704, 1060864])
def test_detached_quantization_inputs(monkeypatch, length):
    monkeypatch.setenv("JITTOR_TORCH_ORDERED_VECTOR_MEAN", "1")
    monkeypatch.setenv("JITTOR_TORCH_SYMMETRIC_LINSPACE", "1")
    data = np.random.default_rng(77).random(length, dtype=np.float32)
    blocks = (length + 8191) // 8192 if length >= 131072 else 1
    partial = np.zeros((blocks * 512, 4), np.float32)
    for offset in range(0, length, partial.size):
        group = data[offset:offset + partial.size].reshape(-1, 4)
        partial[:len(group)] += group
    a, b, c, d = partial.T
    totals = np.zeros((1, 512), np.float32)
    totals[0, :blocks] = _fold((a + b + c + d).reshape(blocks, 512))
    expected = _fold(totals)[0] * np.float32(1 / length)
    with torch.no_grad():
        value = torch.tensor(data, device="cuda").mean()
        assert value.is_cuda and value.ndim == 0 and value.dtype == torch.float32
        assert value.item() == expected
        for count in (2, 3, 5, 9, 17, 33, 65):
            start = float(np.float32(.1))
            step = float(np.float32((1 - start) / (count - 1)))
            ref = np.array([start + step * i if i < count // 2 else
                            1 + step * (i - count + 1) for i in range(count)], np.float32)
            actual = torch.linspace(.1, 1, count, dtype=torch.float32)
            np.testing.assert_array_equal(actual.cpu().numpy(), ref)
