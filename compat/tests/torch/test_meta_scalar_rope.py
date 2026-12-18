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
