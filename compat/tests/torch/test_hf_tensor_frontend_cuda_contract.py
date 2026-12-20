"""CUDA API contracts needed when HF imports native tensors into Torch."""
import pytest
import numpy as np
import torch
import jittor as jt


@pytest.fixture(autouse=True)
def require_cuda():
    if not torch.cuda.is_available():
        pytest.skip("HF tensor frontend contract requires CUDA")


def test_check_tensor_all_with_cuda_and_lazy_message():
    messages = []

    def message():
        messages.append(True)
        return "invalid image grid"

    torch._check_tensor_all_with(ValueError, torch.tensor([True, True], device="cuda"), message)
    torch._check_tensor_all_with(ValueError, torch.empty((0,), dtype=torch.bool, device="cuda"), message)
    assert messages == []
    with pytest.raises(ValueError, match="invalid image grid"):
        torch._check_tensor_all_with(ValueError, torch.tensor([True, False], device="cuda"), message)
    assert messages == [True]
    with pytest.raises(TypeError, match="torch.bool"):
        torch._check_tensor_all_with(ValueError, torch.tensor([1], device="cuda"))
    with pytest.raises(TypeError, match="callable"):
        torch._check_tensor_all_with(ValueError, torch.tensor([False], device="cuda"), "message")


def test_as_tensor_preserves_native_cuda_runtime_placement():
    with jt.flag_scope(use_cuda=1, no_grad=1):
        native = jt.array(np.arange(12, dtype="float32").reshape(3, 4)).to_device(0)
        native.sync()
        assert native.placement_backend == -1
        assert native.device == "cuda:0"
        # Ambient factory placement must not move an imported native tensor.
        with torch.device("cpu"):
            imported = torch.as_tensor(native)
            copied = torch.empty_like(imported)
        assert isinstance(imported, torch.Tensor)
        assert imported.device.type == copied.device.type == "cuda"
        np.testing.assert_array_equal(imported.cpu().numpy(), np.arange(12).reshape(3, 4))


def test_check_with_lazy_bool():
    torch._check_with(ValueError, True, lambda: pytest.fail("eager message"))
    with pytest.raises(ValueError, match="grid"):
        torch._check_with(ValueError, False, lambda: "grid")
    with pytest.raises(TypeError):
        torch._check_with(ValueError, 1)


def test_interpolate_tensor_grid_cuda():
    x = torch.ones((1, 1, 2, 2), device="cuda")
    grid = torch.tensor([60, 72], device="cuda")
    y = torch.nn.functional.interpolate(x, size=(grid[0], grid[1]),
                                        mode="bilinear", align_corners=False)
    assert tuple(y.shape) == (1, 1, 60, 72)
    np.testing.assert_allclose(y.cpu().numpy(), 1., atol=1e-6)


def test_cpu_grid_stack_in_cuda_forward():
    grid = [torch.arange(6, device="cpu") for _ in range(3)]
    token = jt.core._set_tensor_placement(1, 0)
    try:
        expected = jt.core._current_tensor_placement()
        positions = torch.stack(grid)
        assert positions.device.type == "cpu"
        joined = torch.cat([positions, positions], dim=1)
        assert joined.device.type == "cpu"
        np.testing.assert_array_equal(joined.numpy(), np.tile(np.arange(6), (3, 2)))
        assert jt.core._current_tensor_placement() == expected
    finally:
        jt.core._reset_tensor_placement(token)
    np.testing.assert_array_equal(positions.numpy(), np.tile(np.arange(6), (3, 1)))
