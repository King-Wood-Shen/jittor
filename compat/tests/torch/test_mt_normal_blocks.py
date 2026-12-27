"""CPU MT initialization must preserve the next draw when moving to CUDA."""
import numpy as np
import pytest
import torch


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("size", [16, 32, 1792])
def test_mt_normal_initialization_and_next_draw(size):
    seed = 42
    engine = torch.Generator(device="cpu").manual_seed(seed)
    original = engine.get_state()
    x = torch.randn((size,), device="cpu", dtype=torch.float32, generator=engine)
    y = x.to("cuda")
    assert y.is_cuda
    actual = y.cpu().numpy().copy()
    tail = torch.rand((32,), device="cpu", generator=engine).numpy().copy()

    bits = np.random.RandomState(seed).randint(0, 2**32, size + 32, dtype=np.uint32)
    u = (bits & 0xffffff).astype(np.float32) * np.float32(2**-24)
    blocks = u[:size].reshape(-1, 16)
    radius = np.sqrt(-2 * np.log(1 - blocks[:, :8]))
    angle = blocks[:, 8:] * np.float32(2 * np.pi)
    expected = np.concatenate((radius * np.cos(angle), radius * np.sin(angle)), axis=1)
    np.testing.assert_allclose(actual, expected.ravel(), atol=5e-7, rtol=1e-6)
    np.testing.assert_array_equal(tail, u[size:])
    engine.set_state(original)
    replay = torch.randn((size,), device="cpu", dtype=torch.float32, generator=engine)
    np.testing.assert_array_equal(replay.numpy(), actual)
