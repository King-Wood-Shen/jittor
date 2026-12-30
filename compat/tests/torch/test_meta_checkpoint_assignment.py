"""Assigning a metadata-only state dict must not read its storage."""
import pytest
import torch


@pytest.mark.parametrize("initial_device", ["cpu", "meta"])
@pytest.mark.parametrize("trainable", [True, False])
def test_assign_meta_checkpoint(initial_device, trainable):
    model = torch.nn.Sequential(torch.nn.Module())
    layer = model[0]
    old = torch.nn.Parameter(torch.empty(2, 3, device=initial_device), requires_grad=trainable)
    layer.register_parameter("weight", old)
    layer.register_buffer("mask", torch.empty(3, device=initial_device))
    weight = torch.empty(2, 3, device="meta", dtype=torch.float16)
    mask = torch.empty(3, device="meta", dtype=torch.float16)
    with torch.no_grad():
        result = model.load_state_dict({"0.weight": weight, "0.mask": mask}, assign=True)
    assert not result.missing_keys and not result.unexpected_keys
    assert layer.weight is not old and layer.weight.is_meta
    assert layer.weight.dtype == weight.dtype
    assert layer.weight.is_leaf and layer.weight.requires_grad == trainable
    assert layer.mask is mask
    assert dict(model.named_buffers())["0.mask"] is mask
    assert dict(model.named_parameters())["0.weight"] is layer.weight


def test_assign_meta_rejects_bad_shape():
    layer = torch.nn.Linear(3, 2, bias=False)
    old = layer.weight
    with pytest.raises(RuntimeError, match="size mismatch"):
        layer.load_state_dict({"weight": torch.empty(3, 2, device="meta")},
                              strict=False, assign=True)
    assert layer.weight is old
