"""CUDA extrema keep the dimensioned floating tensor's dtype."""
import pytest
import torch


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("op", [torch.maximum, torch.minimum])
@pytest.mark.parametrize("reverse", [True, False])
def test_scalar_extrema(dtype, op, reverse):
    x = torch.tensor([0.25, 4.0], device="cuda", dtype=dtype, requires_grad=True)
    bound = torch.tensor(1.01, dtype=torch.float32).to(x.device)
    assert bound.ndim == 0
    y = op(bound, x) if reverse else op(x, bound)
    assert y.dtype == dtype and y.is_cuda
    expected = [1.01, 4.0] if op is torch.maximum else [0.25, 1.01]
    assert torch.equal(y, torch.tensor(expected, dtype=dtype, device=x.device))
    y.float().sum().backward()
    grad = [0., 1.] if op is torch.maximum else [1., 0.]
    assert torch.equal(x.grad, torch.tensor(grad, dtype=dtype, device=x.device))
    assert op(x, bound.reshape(1)).dtype == torch.float32


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_scalar_floor_before_sqrt():
    x = torch.tensor([0., 2., 3.], device="cuda", dtype=torch.bfloat16)
    floor = torch.tensor(1e-5).to(x.device)
    value = torch.sqrt(torch.maximum(x, floor))
    assert value.dtype == torch.bfloat16
    assert torch.equal(value, torch.tensor([1e-5, 2., 3.], device=x.device, dtype=x.dtype).sqrt())
