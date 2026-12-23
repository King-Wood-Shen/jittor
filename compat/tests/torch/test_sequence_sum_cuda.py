import numpy as np
import pytest
import torch


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("length", [1, 17, 54, 64])
def test_ordered_sequence_sum(monkeypatch, length):
    monkeypatch.setenv("JITTOR_TORCH_ORDERED_SEQUENCE_SUM", "1")
    rng = np.random.default_rng(272)
    a = rng.normal(size=(2, length, 257)).astype("f")
    dy = rng.normal(size=(2, 257)).astype("f")
    x = torch.tensor(a, device="cuda", requires_grad=True)
    with torch.autocast("cuda", dtype=torch.float16):
        y = x.sum(dim=1)
    partial = np.zeros((4, 2, 257), dtype="f")
    for i in range(length):
        partial[i % 4] += a[:, i]
    expected = partial[0] + partial[1] + partial[2] + partial[3]
    assert y.is_cuda and y.dtype == torch.float32
    np.testing.assert_array_equal(y.detach().cpu().numpy(), expected)
    y.backward(torch.tensor(dy, device="cuda"))
    np.testing.assert_array_equal(x.grad.cpu().numpy(), np.broadcast_to(dy[:, None], a.shape))
