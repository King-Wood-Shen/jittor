"""The functional mean and Tensor.mean share Torch reduction aliases."""
import pytest
import torch


@pytest.mark.parametrize("axis", [1, -1, (0, 1)])
def test_functional_mean_keeps_axes(axis):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    x = torch.tensor([[1., 3.], [5., 7.]], device=device, requires_grad=True)
    result = torch.mean(input=x, axis=axis, keepdim=True)
    expected = [[4.]] if isinstance(axis, tuple) else [[2.], [6.]]
    assert result.tolist() == expected
    assert result.device == x.device and result.dtype == x.dtype
    assert x.mean(dim=axis, keepdim=True).tolist() == expected
    result.sum().backward()
    assert x.grad.tolist() == [[len(expected) / 4.] * 2] * 2


def test_functional_mean_full_and_positional():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    x = torch.tensor([[1., 3.], [5., 7.]], device=device)
    assert torch.mean(x).item() == 4.
    assert torch.mean(x, 0, True).tolist() == [[3., 5.]]
