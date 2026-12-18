"""Public CUDA antialias filtering must retain edge contributions."""
import numpy as np
import pytest
import torch
from torchvision.transforms.v2 import functional as image_functional
from torchvision.transforms import InterpolationMode


@pytest.fixture(autouse=True)
def require_cuda():
    if not torch.cuda.is_available():
        pytest.skip("image AA contract requires CUDA")


def test_interpolate_bilinear_antialias_keeps_edge_contributions():
    image = torch.tensor([[[[0., 0., 1., 1.]]]], device="cuda")
    filtered = torch.nn.functional.interpolate(
        image, size=(1, 2), mode="bilinear", align_corners=False, antialias=True)
    unfiltered = torch.nn.functional.interpolate(
        image, size=(1, 2), mode="bilinear", align_corners=False, antialias=False)
    # The widened triangular filter includes one sample beyond each sharp
    # half-image edge; ordinary bilinear sampling would return exactly 0, 1.
    np.testing.assert_allclose(filtered.cpu().numpy(), [[[[1 / 7, 6 / 7]]]], atol=1e-7, rtol=1e-6)
    np.testing.assert_array_equal(unfiltered.cpu().numpy(), [[[[0., 1.]]]])
    assert filtered.device.type == "cuda" and filtered.dtype == torch.float32


def test_torchvision_functional_resize_uint8_antialias():
    image = torch.tensor([[[0, 0, 255, 255]]], dtype=torch.uint8, device="cuda")
    filtered = image_functional.resize(
        image, (1, 2), interpolation=InterpolationMode.BILINEAR, antialias=True)
    np.testing.assert_array_equal(filtered.cpu().numpy(), [[[36, 219]]])
    assert filtered.device.type == "cuda" and filtered.dtype == torch.uint8


def test_legacy_resize_uint8_rounds_after_both_axes():
    from torchvision.transforms import functional as legacy

    # A single unit over a 2x2 footprint averages to 0.25. Rounding each
    # axis separately would produce 1 on the fixed-point CPU path.
    for device in ("cpu", "cuda"):
        image = torch.tensor([[[1, 0], [0, 0]]], dtype=torch.uint8, device=device)
        for mode in (InterpolationMode.BILINEAR, InterpolationMode.BICUBIC):
            result = legacy.resize(image, (1, 1), interpolation=mode, antialias=True)
            np.testing.assert_array_equal(result.cpu().numpy(), [[[0]]])
            assert result.device.type == device and result.dtype == torch.uint8
