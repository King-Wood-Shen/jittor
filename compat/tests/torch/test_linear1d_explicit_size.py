"""Explicit-width interpolation on permuted Torch tensors."""
import numpy as np
import pytest
import torch


@pytest.mark.parametrize("align", [False, True])
@pytest.mark.parametrize("length,width", [(27, 79), (127, 79), (1, 79), (79, 1)])
def test_linear_explicit_width(length, width, align):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    values = np.arange(length * 2, dtype=np.float32).reshape(1, length, 2)
    x = torch.tensor(values, device=device, requires_grad=True)
    size = (width,) if align else width
    y = torch.nn.functional.interpolate(x.permute(0, 2, 1), size=size,
                                        mode="linear", align_corners=align)
    pos = np.arange(width) * (length - 1) / max(1, width - 1) if align else (
        (np.arange(width) + 0.5) * length / width - 0.5)
    expected = np.stack([np.interp(pos, np.arange(length), v) for v in values[0].T])
    assert y.device.type == device
    np.testing.assert_allclose(y.detach().cpu().numpy(), expected[None], atol=4e-5, rtol=1e-6)
    y.sum().backward()
    np.testing.assert_allclose(x.grad.detach().cpu().numpy().sum(axis=1), width, atol=4e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA BF16")
@pytest.mark.parametrize("width", [27, 79])
def test_linear_bf16_output(width):
    data = np.arange(27 * 3, dtype=np.float32).reshape(1, 27, 3) / 8
    x = torch.tensor(data, device="cuda", dtype=torch.bfloat16).transpose(1, 2)
    y = torch.nn.functional.interpolate(x, size=width, mode="linear")
    assert y.dtype == x.dtype and y.device == x.device
    pos = (np.arange(width) + 0.5) * 27 / width - 0.5
    ref = np.stack([np.interp(pos, np.arange(27), v) for v in data[0].T])
    expected = torch.tensor(ref[None].astype(np.float32), device="cuda", dtype=torch.bfloat16)
    np.testing.assert_array_equal(y.float().cpu().numpy(), expected.float().cpu().numpy())
