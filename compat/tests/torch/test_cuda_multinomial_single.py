"""CUDA single-draw sampling with the global generator."""
import numpy as np
import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


@pytest.fixture(autouse=True)
def enable_single_draw(monkeypatch):
    monkeypatch.setenv("JITTOR_CUDA_SINGLE_DRAW", "1")


def test_single_draw_scale_and_dtype():
    samples = []
    for scale in (1.0, 1e-20):
        weights = torch.tensor([[scale, 2 * scale, 3 * scale, 4 * scale]] * 64,
                               device="cuda", dtype=torch.float32)
        torch.cuda.manual_seed_all(42)
        draw = torch.multinomial(weights, num_samples=1)
        assert draw.is_cuda and draw.dtype == torch.int64
        assert tuple(draw.shape) == (64, 1)
        samples.append(draw.cpu().numpy().copy())
    np.testing.assert_array_equal(*samples)
    np.testing.assert_array_equal(np.bincount(samples[0].ravel(), minlength=4),
                                  [8, 10, 18, 28])


def test_single_draw_avoids_zero_weight():
    weights = torch.tensor([0., 1e-20, 0.], device="cuda", dtype=torch.float32)
    draw = torch.multinomial(weights, 1)
    assert tuple(draw.shape) == (1,)
    assert draw.item() == 1


def test_single_draw_stream_order():
    weights = torch.ones((33, 9), device="cuda", dtype=torch.float32)
    torch.cuda.manual_seed_all(128)
    a = torch.multinomial(weights, 1)
    b = torch.multinomial(weights, 1)
    second = b.cpu().numpy().copy()
    first = a.cpu().numpy().copy()
    assert np.any(first != second)
    torch.cuda.manual_seed_all(128)
    for expected in (first, second):
        np.testing.assert_array_equal(torch.multinomial(weights, 1).cpu().numpy(), expected)
