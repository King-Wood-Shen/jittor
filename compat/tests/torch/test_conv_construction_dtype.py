"""CUDA construction dtype contract for convolution checkpoint targets."""
import pytest
import torch


def _device():
    if not torch.cuda.is_available():
        pytest.skip("CUDA construction contract requires a CUDA device")
    return "cuda:0"


@pytest.mark.parametrize("dimension", [1, 2, 3])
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


@pytest.mark.parametrize("kind", ["audio_conv1", "audio_conv2", "vision_patch"])
def test_original_omni_convolution_parameter_dtypes(kind):
    device = _device()
    previous = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.bfloat16)
        with torch.device(device):
            if kind == "audio_conv1":
                layer = torch.nn.Conv1d(128, 1280, 3, padding=1)
                expected = 491520 + 1280
            elif kind == "audio_conv2":
                layer = torch.nn.Conv1d(1280, 1280, 3, stride=2, padding=1)
                expected = 4915200 + 1280
            else:
                layer = torch.nn.Conv3d(3, 1280, [2, 14, 14],
                                        stride=[2, 14, 14], bias=False)
                expected = 1505280
        parameters = list(layer.named_parameters())
        assert sum(p.numel() for _, p in parameters) == expected
        for name, parameter in parameters:
            assert str(parameter.device) == device, name
            assert parameter.dtype == torch.bfloat16, name
    finally:
        torch.set_default_dtype(previous)
