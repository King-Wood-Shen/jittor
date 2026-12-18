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


def test_proportional_rope_buffers():
    with torch.device("meta"):
        x = torch.arange(0, 128, 2, dtype=torch.int64).to(dtype=torch.float)
        freq = 1.0 / (10000.0 ** (x / 512))
        zeros = torch.zeros(192, dtype=torch.float32)
        y = torch.cat((freq, zeros), dim=-1)
        before = y
        y /= 1.0
        assert y is before and y.is_meta and not y.requires_grad
        assert tuple(y.shape) == (256,) and y.dtype == torch.float32
        assert y.data_ptr() == 0
