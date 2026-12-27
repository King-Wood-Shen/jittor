import pytest
import torch


def _register_triple():
    @torch.library.custom_op("test_handle_registration::triple", mutates_args=())
    def triple(x: torch.Tensor) -> torch.Tensor:
        return x * 3

    def setup_context(ctx, inputs, output):
        ctx.scale = 3

    def backward(ctx, grad):
        return grad * ctx.scale

    with pytest.raises(TypeError):
        triple.register_autograd(None)
    assert triple.register_autograd(backward, setup_context=setup_context) is None
    assert triple is torch.ops.test_handle_registration.triple
    assert triple._backward is backward
    assert triple._setup_context is setup_context
    return triple


def test_handle_registration():
    _register_triple()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_handle_cuda():
    triple = _register_triple()
    x = torch.tensor([2.], device="cuda", requires_grad=True)
    y = triple(x)
    assert y.is_cuda and y.item() == 6.
    grad, = torch.autograd.grad(y.sum(), x)
    assert grad.is_cuda and grad.item() == 3.
