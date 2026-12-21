"""CUDA construction dtype contract for convolution checkpoint targets."""
import pytest
import torch


def _device():
    if not torch.cuda.is_available():
        pytest.skip("CUDA construction contract requires a CUDA device")
    return "cuda:0"


@pytest.mark.parametrize("dimension", [3])
@pytest.mark.parametrize("use_bfloat16", [False, True])
@pytest.mark.parametrize("explicit", [False, True])
def test_convolution_construction_dtype_device_and_forward(dimension, use_bfloat16, explicit):
    device = _device()
    dtype = torch.bfloat16 if use_bfloat16 else torch.float32
    previous = torch.get_default_dtype()
    try:
        torch.set_default_dtype((torch.float32 if use_bfloat16 else torch.bfloat16)
                                if explicit else dtype)
        options = {"device": device}
        if explicit:
            options["dtype"] = dtype
        layer = getattr(torch.nn, "Conv%dd" % dimension)(2, 3, 1, **options)
        for parameter in layer.parameters():
            assert str(parameter.device) == device
            assert parameter.dtype == dtype
        with torch.no_grad():
            layer.weight.fill_(2)
            layer.bias.fill_(1)
            output = layer(torch.ones((1, 2) + (2,) * dimension,
                                      device=device, dtype=dtype))
        assert str(output.device) == device and output.dtype == dtype
        assert bool((output == 5).all().item())
    finally:
        torch.set_default_dtype(previous)
