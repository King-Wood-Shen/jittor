"""Tensor.data and subclass construction during empty weight initialization."""
import pytest
import torch


class SubParameter(torch.nn.Parameter):
    def __new__(cls, data):
        return torch.Tensor._make_subclass(cls, data, False)


@pytest.mark.parametrize("shape", [(4, 8), (), (0, 5)])
def test_meta_data_is_a_detached_tensor(shape):
    weight = torch.nn.Parameter(torch.empty(shape, device="meta", dtype=torch.bfloat16))
    data = weight.data
    assert type(data) is torch.Tensor
    assert data is not weight and data.is_meta and not data.requires_grad
    result = SubParameter(data)
    assert type(result) is SubParameter and result.is_meta
    assert result.is_leaf and not result.requires_grad and weight.requires_grad
    assert tuple(result.shape) == shape and result.dtype == weight.dtype


def test_materialized_subclass_still_aliases_data():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    weight = torch.nn.Parameter(torch.tensor([1., 2.], device=device))
    result = SubParameter(weight.data)
    result.add_(1.)
    assert weight.tolist() == [2., 3.]
    assert weight.requires_grad and not result.requires_grad
    assert result.device == weight.device
