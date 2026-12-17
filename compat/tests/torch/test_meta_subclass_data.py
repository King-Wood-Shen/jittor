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


def test_data_assignment_between_equal_metadata_holders():
    src = torch.empty((4, 8), device="meta")
    param = SubParameter(src)
    before = id(param)
    param.data = src
    assert id(param) == before and param.is_meta and not param.requires_grad
    assert param.shape == src.shape and param.dtype == src.dtype
    weight = torch.nn.Parameter(torch.empty((4, 8), device="meta"))
    weight.data = param.data
    assert weight.is_meta and weight.requires_grad and weight.is_leaf


def test_equal_layout_with_storage_still_rebinds():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    weight = torch.nn.Parameter(torch.zeros(2, device=device))
    src = torch.ones(2, device=device)
    weight.data = src
    src.add_(2.)
    assert weight.tolist() == [3., 3.]
    assert weight.requires_grad and weight.is_leaf
