"""Compare the in-place lower bound with the Torch public contract."""
import pytest
import torch


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16, torch.int32])
def test_clamp_min_alias_and_dtype(dtype):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    x = torch.tensor([-3, 0, 4], dtype=dtype, device=device)
    alias = x
    assert x.clamp_min_(min=0) is x
    assert alias.dtype == dtype and alias.device.type == device
    assert alias.tolist() == [0, 0, 4]


def test_clamp_min_gradient_and_leaf_check():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    x = torch.tensor([-2., 0., 3.], device=device, requires_grad=True)
    with pytest.raises(RuntimeError, match="leaf"):
        x.clamp_min_(0.)
    y = x * 2.
    y.clamp_min_(0.).sum().backward()
    assert x.grad.tolist() == [0., 2., 2.]
