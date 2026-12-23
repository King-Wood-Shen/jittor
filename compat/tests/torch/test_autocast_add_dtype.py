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


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires real CUDA")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_mixed_residual_preserves_fp32_values_and_gradients(dtype):
    x = torch.tensor([[256.0625], [-256.0625]], device="cuda", requires_grad=True)
    y = torch.tensor([0.5, -0.5], device="cuda", dtype=dtype, requires_grad=True)
    scalar = torch.tensor(1.0, device="cuda", dtype=torch.float32)
    with torch.autocast("cuda", dtype=dtype):
        forward = x + y
        reverse = y + x
        diff = x - y
        opposite = y - x
        residual = forward + y
        weak = y + scalar
    for t in (forward, reverse, diff, opposite, residual):
        assert t.is_cuda and t.dtype == torch.float32
    assert forward.tolist() == reverse.tolist() == [[256.5625, 255.5625], [-255.5625, -256.5625]]
    assert diff.tolist() == [[255.5625, 256.5625], [-256.5625, -255.5625]]
    assert opposite.tolist() == [[-255.5625, -256.5625], [256.5625, 255.5625]]
    assert residual.tolist() == [[257.0625, 255.0625], [-255.0625, -257.0625]]
    assert weak.dtype == dtype and weak.tolist() == [1.5, 0.5]
    residual.sum().backward()
    assert x.grad.dtype == torch.float32 and x.grad.tolist() == [[2.0], [2.0]]
    assert y.grad.dtype == dtype and y.grad.tolist() == [4.0, 4.0]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires real CUDA")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_autocast_integral_mask_and_count(dtype):
    values = torch.tensor([[256.0625, 1.0001220703125], [4.000244140625, 9.]],
                          device="cuda", dtype=torch.float32, requires_grad=True)
    mask = torch.tensor([[1], [0]], device="cuda", dtype=torch.int64)
    count = torch.tensor([2, 4], device="cuda", dtype=torch.int32)
    with torch.autocast("cuda", dtype=dtype):
        masked = values * mask
        reverse = mask * values
        quotient = values / count
        reciprocal = count / values
        narrow = values.to(dtype) * mask
    assert narrow.dtype == dtype
    for actual, expected in ((masked, values * mask), (reverse, mask * values),
                             (quotient, values / count), (reciprocal, count / values)):
        assert actual.dtype == torch.float32
        assert torch.equal(actual, expected)
    (masked + quotient).sum().backward()
    assert values.grad.tolist() == [[1.5, 1.25], [0.5, 0.25]]
