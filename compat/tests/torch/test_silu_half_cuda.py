"""FP16 SiLU rounds once after the FP32 division."""
import pytest
import torch


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_silu_half_forward_and_grad():
    x = torch.tensor([-2.724609375, -100., 0., 100.], device="cuda",
                     dtype=torch.float16, requires_grad=True)
    y = torch.nn.functional.silu(x)
    expected = torch.tensor([-0.1676025390625, 0., 0., 100.],
                            device="cuda", dtype=x.dtype)
    assert y.dtype == x.dtype and torch.equal(y, expected)
    grad, = torch.autograd.grad(y, x, grad_outputs=torch.ones_like(y))
    expected_grad = torch.tensor([-0.0958251953125, 0., 0.5, 1.],
                                 device="cuda", dtype=x.dtype)
    assert grad.dtype == x.dtype and torch.equal(grad, expected_grad)
    with torch.no_grad():
        assert torch.equal(torch.nn.functional.silu(x), expected)
