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


def test_cuda_scalar_rotary_power_rounding():
    import pytest
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    # PyTorch CUDA 2.13.0, sampled at exponents i / 64.
    for base, indices, values in [
        (50000000, [4, 7, 16], [3.028207302093506, 6.951440811157227, 84.08964538574219]),
        (10000, [22, 27, 33], [23.713735580444336, 48.696754455566406, 115.47820281982422]),
        (1000000.0, [18, 22, 37], [48.696754455566406, 115.47820281982422, 2942.72705078125]),
    ]:
        x = torch.tensor([indices], device="cuda", dtype=torch.float32) / 64
        y = base ** x
        assert y.is_cuda and y.dtype == x.dtype and y.shape == x.shape
        assert not y.requires_grad and y.tolist() == [values]
