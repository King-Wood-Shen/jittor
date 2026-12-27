"""Static shape annotations used by third-party loss functions."""
import pytest
import torch


def test_static_module_class():
    class Layer(torch.nn.Module):
        pass

    assert torch._dynamo.mark_static(Layer) is Layer
    assert Layer._dynamo_marked_static
    with pytest.raises(TypeError):
        torch._dynamo.mark_static(object())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_static_tensor_metadata():
    x = torch.ones((1, 2, 3), device="cuda", requires_grad=True)
    y = x * 2
    assert torch._dynamo.mark_static(y, (1, 1, 0)) is None
    assert y._dynamo_static_indices == {0, 1}
    torch._dynamo.mark_static(y)
    assert y._dynamo_static_indices == {0, 1, 2}
    y.sum().backward()
    assert x.grad.is_cuda and (x.grad == 2).all().item()
