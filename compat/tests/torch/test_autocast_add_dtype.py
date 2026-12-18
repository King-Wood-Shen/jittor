"""Verify FP32 tensor addition and broadcasting in Torch autocast regions."""
import pytest
import torch


@pytest.mark.parametrize("fast_dtype", [torch.bfloat16, torch.float16])
def test_autocast_add_broadcast_dtype_and_grad(fast_dtype):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    x = torch.tensor([256., -256., 0.], device=device, requires_grad=True)
    offset = torch.tensor(0.0625, device=device, requires_grad=True)
    low = x.detach().to(fast_dtype)
    with torch.autocast(device_type=device, dtype=fast_dtype):
        result = x + offset
        reverse = offset + x
        diff = result - offset
        narrow = low + low
    assert result.dtype == reverse.dtype == diff.dtype == torch.float32
    assert narrow.dtype == fast_dtype
    assert result.tolist() == reverse.tolist() == [256.0625, -255.9375, 0.0625]
    assert diff.tolist() == x.tolist()
    result.sum().backward()
    assert x.grad.tolist() == [1., 1., 1.]
    assert offset.grad.item() == 3.
