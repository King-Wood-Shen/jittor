"""Per-axis bilinear scales must survive rounding the destination size."""
import numpy as np
import pytest
import torch


@pytest.mark.parametrize("scales", [(0.40703123807907104, 0.48515623807907104), (1.7, 0.72)])
@pytest.mark.parametrize("align,recompute", [(False, False), (True, False), (False, True)])
def test_bilinear_scales(scales, align, recompute):
    h, w = 8, 11
    device = "cuda" if torch.cuda.is_available() else "cpu"
    x = torch.tensor(np.arange(h*w, dtype=np.float32).reshape(1, 1, h, w),
                     device=device, requires_grad=True)
    y = torch.nn.functional.interpolate(x, scale_factor=scales, mode="bilinear",
                                        align_corners=align, recompute_scale_factor=recompute)

    def positions(length, scale):
        size = int(length * scale)
        if align:
            return np.linspace(0, length - 1, size)
        ratio = length / size if recompute else 1 / scale
        return np.clip((np.arange(size) + 0.5) * ratio - 0.5, 0, length - 1)

    expected = positions(h, scales[0])[:, None] * w + positions(w, scales[1])
    assert y.device.type == device
    np.testing.assert_allclose(y.detach().cpu().numpy(), expected[None, None], atol=4e-5)
    y.sum().backward()
    np.testing.assert_allclose(x.grad.detach().cpu().numpy().sum(), expected.size, atol=4e-5)
