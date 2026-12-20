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


def test_gelu_constructor_rejects_inplace_before_forward():
    with pytest.raises(TypeError):
        torch.nn.GELU(inplace=True)
    x = torch.arange(6, dtype=torch.float32, device="cuda")
    for mode in ("none", "tanh"):
        actual = torch.nn.GELU(approximate=mode)(x)
        expected = torch.nn.functional.gelu(x, approximate=mode)
        np.testing.assert_array_equal(actual.cpu().numpy(), expected.cpu().numpy())


def test_normal_quantile_cuda():
    p = torch.tensor([0.25, 0.5, 0.75], device="cuda")
    dist = torch.distributions.normal.Normal(2., 3.)
    values = dist.icdf(p)
    assert values.device.type == "cuda"
    np.testing.assert_allclose(values.cpu().numpy(), [-0.02346925, 2., 4.02346925], atol=1e-6)
    np.testing.assert_allclose(dist.cdf(values).cpu().numpy(), p.cpu().numpy(), atol=1e-6)


def test_extrema_zero_dimensional_float_promotion():
    x = torch.tensor([0., 1.], dtype=torch.bfloat16, device="cuda")
    e = torch.tensor(1e-5, dtype=torch.float32, device="cuda")
    for op in (torch.maximum, torch.minimum):
        for a, b in ((x, e), (e, x)):
            out = op(a, b)
            assert out.dtype == torch.bfloat16
            assert torch.equal(out, op(x, e.bfloat16()))
        assert op(x, e.reshape(1)).dtype == torch.float32
