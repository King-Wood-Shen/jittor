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


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_silu_half_module_shape_change():
    module = torch.nn.SiLU().cuda()
    for width in (776, 587, 587):
        x = torch.linspace(-5., 5., width * 8, device='cuda').half()
        x = x.reshape(8, width).detach().requires_grad_()
        y = module(x)
        ref = torch.nn.functional.silu(x)
        assert torch.equal(y, ref)
        grad, = torch.autograd.grad(y.float().sum(), x)
        expected, = torch.autograd.grad(ref.float().sum(), x)
        assert torch.equal(grad, expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_half_silu_backward_fused_rounding():
    # The derivative nearly cancels around x = -1.278. Rounding x*(1-s)
    # before adding one changes each of these gradients by one half ULP.
    x = torch.tensor([-1.31640625, -1.2783203125, -1.2783203125, -1.2880859375],
                     dtype=torch.float16, device="cuda", requires_grad=True)
    dy = torch.tensor([3., 5., 7., 31.], dtype=x.dtype, device=x.device)
    expected = torch.tensor([-0.0241546630859375, 0.0001571178436279297,
                             0.0002199411392211914, -0.0645751953125],
                            dtype=x.dtype, device=x.device)
    grad, = torch.autograd.grad(torch.nn.functional.silu(x), x, grad_outputs=dy)
    assert grad.dtype == x.dtype
    assert torch.equal(grad, expected)
