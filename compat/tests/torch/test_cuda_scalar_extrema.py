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


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_bfloat16_rms_ratio_rounds_denominator_before_division():
    # sqrt(8.5) rounds to 2.921875 in BF16. Delaying that cut gives
    # 0.34375 instead of 0.341796875 for the first component.
    x = torch.tensor([[[1., 4.] * 1024]], dtype=torch.bfloat16, device="cuda")
    target = torch.mean(torch.ones_like(x)**2, dim=-1, keepdim=True) ** 0.5
    squared = x**2
    mean = torch.mean(squared, dim=-1, keepdim=True)
    floor = torch.tensor(1e-5, dtype=torch.float32).to(target.device)
    bounded = torch.maximum(mean, floor)
    denom = torch.sqrt(bounded)
    result = x * target / denom
    for value in (target, squared, mean, bounded, denom, result):
        assert value.dtype == torch.bfloat16 and value.is_cuda
    expected = torch.tensor([[[0.341796875, 1.3671875] * 1024]], dtype=x.dtype, device=x.device)
    assert torch.equal(result, expected)
    assert denom.item() == 2.921875
