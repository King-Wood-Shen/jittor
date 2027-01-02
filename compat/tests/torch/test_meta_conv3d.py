"""Construction on meta must leave subsequent parameter draws untouched."""

import pytest
import torch


def test_conv3d_meta_preserves_rng_and_parameters():
    before = torch.get_rng_state().clone()
    with torch.device("meta"):
        projection = torch.nn.Conv3d(3, 1280, [2, 14, 14], stride=[2, 14, 14], bias=False)
        grouped = torch.nn.Conv3d(4, 8, (1, 3, 3), groups=2, dtype=torch.bfloat16)
    explicit = torch.nn.Conv3d(2, 4, 3, device="meta")
    assert torch.equal(before, torch.get_rng_state())
    assert tuple(projection.weight.shape) == (1280, 3, 2, 14, 14)
    assert tuple(projection.stride) == (2, 14, 14)
    assert projection.bias is None
    assert tuple(grouped.weight.shape) == (8, 2, 1, 3, 3)
    assert tuple(grouped.bias.shape) == (8,)
    assert grouped.weight.dtype == grouped.bias.dtype == torch.bfloat16
    assert set(dict(grouped.named_parameters())) == {"weight", "bias"}
    for layer in (projection, grouped, explicit):
        assert layer.weight.is_meta
        if layer.bias is not None:
            assert layer.bias.is_meta


def test_conv3d_meta_explicit_device_and_validation():
    with torch.device("meta"):
        real = torch.nn.Conv3d(2, 4, 3, device="cpu", bias=False)
        assert real.weight.device.type == "cpu"
        with pytest.raises(ValueError, match="groups"):
            torch.nn.Conv3d(2, 4, 3, groups=0)
