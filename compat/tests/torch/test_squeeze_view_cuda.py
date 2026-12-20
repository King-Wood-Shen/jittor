"""Torch squeeze_ updates view metadata without writing a reshaped base."""
import pytest
import torch


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


def test_squeeze_live_view_aliases():
    parts = [torch.tensor(values, dtype=torch.bfloat16, device="cuda").view(1, -1)
             for values in ([1., 2.], [3.], [4.])]
    root = torch.cat(parts, dim=-1)
    x = root.view(-1, 4)
    sibling = root.view(2, 2)
    before = x.data_ptr()
    assert x.squeeze_() is x
    assert tuple(x.shape) == (4,) and x.data_ptr() == before
    assert tuple(root.shape) == (1, 4) and tuple(sibling.shape) == (2, 2)
    assert x.dtype == torch.bfloat16 and x.is_cuda
    root.add_(1)
    assert x.float().tolist() == [2., 3., 4., 5.]
    x.add_(1)
    assert tuple(x.shape) == (4,)
    assert root.float().tolist() == [[3., 4., 5., 6.]]
    assert sibling.float().tolist() == [[3., 4.], [5., 6.]]


def test_squeeze_view_gradient():
    x = torch.tensor([2., 3.], device="cuda", requires_grad=True)
    y = (x * 2).view(1, 2, 1)
    assert y.squeeze_(1) is y and tuple(y.shape) == (1, 2, 1)
    assert y.squeeze_(-1) is y and tuple(y.shape) == (1, 2)
    y.sum().backward()
    assert x.grad.is_cuda and x.grad.tolist() == [2., 2.]
    with pytest.raises(RuntimeError, match="leaf"):
        x.view(1, 2).squeeze_()
