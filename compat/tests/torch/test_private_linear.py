import pytest
import torch


def test_alias():
    assert torch._C._nn.linear is torch.nn.functional.linear


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_linear_cuda():
    x = torch.tensor([[1., 2.]], device="cuda", requires_grad=True)
    w = torch.tensor([[3., 4.]], device="cuda", requires_grad=True)
    b = torch.tensor([5.], device="cuda", requires_grad=True)
    out = torch._C._nn.linear(x, w, b)
    assert out.is_cuda and out.item() == 16.
    out.sum().backward()
    for v, expected in [(x, [[3., 4.]]), (w, [[1., 2.]]), (b, [1.])]:
        assert v.grad.is_cuda and v.grad.tolist() == expected
