import torch


def test_rotary_scalar_metadata():
    for device in ("meta", "cuda" if torch.cuda.is_available() else "cpu"):
        x = torch.arange(0, 8, 2, dtype=torch.int64).to(device=device, dtype=torch.float)
        y = 1.0 / (10000.0 ** (x / 8))
        assert y.device.type == device and y.dtype == torch.float32
        assert tuple(y.shape) == (4,) and not y.requires_grad
        if device != "meta":
            expected = torch.tensor([1., .1, .01, .001], device=device)
            assert (y - expected).abs().max().item() < 1e-6


def test_clone_detached_rotary_buffer():
    for device in ("meta", "cuda" if torch.cuda.is_available() else "cpu"):
        x = torch.arange(4, dtype=torch.float32).to(device=device)
        y = x.clone()
        assert y is not x and y.device.type == device
        assert y.dtype == x.dtype and tuple(y.shape) == tuple(x.shape)
        assert not y.requires_grad
        if device != "meta":
            y.zero_()
            assert x.sum().item() == 6 and y.sum().item() == 0


def test_rotary_interpolation_pointwise():
    for device in ("meta", "cuda" if torch.cuda.is_available() else "cpu"):
        x = torch.arange(4, dtype=torch.float32).to(device=device)
        ramp = torch.clamp((x - 1) / 2, 0, 1)
        factor = 1 - ramp
        freq = 2.0 ** x
        y = (1.0 / (16.0 * freq)) * (1 - factor) + (1.0 / freq) * factor
        assert tuple(y.shape) == (4,) and y.dtype == x.dtype
        assert y.device.type == device and not y.requires_grad
        assert ramp is not x and y is not freq
        if device != "meta":
            expected = torch.tensor([1., .5, .1328125, .0078125], device=device)
            assert (y - expected).abs().max().item() < 1e-6


def test_rotary_implicit_device():
    for device in ("meta", "cuda" if torch.cuda.is_available() else "cpu"):
        with torch.device(device):
            x = torch.arange(4, dtype=torch.float32)
            offset = x - 1
            ramp = torch.clamp(offset / 2, 0, 1).to(device=None, dtype=torch.float)
            factor = 1 - ramp
            freq = torch.arange(4).to(device=None, dtype=torch.float)
            result = freq * (1 - factor)
        for value in (x, offset, ramp, factor, freq, result):
            assert value.device.type == device and value.dtype == torch.float32
            assert tuple(value.shape) == (4,) and not value.requires_grad
        if device != "meta":
            expected = torch.tensor([0., 0., 1., 3.], device=device)
            assert (result - expected).abs().max().item() < 1e-6
