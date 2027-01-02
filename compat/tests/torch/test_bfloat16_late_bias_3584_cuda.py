"""Exercise the two 4090 K partitions with exactly representable inputs."""

import numpy as np
import pytest
import torch
from torch.utils.checkpoint import checkpoint

pytestmark = pytest.mark.cuda


@pytest.mark.parametrize("rows", [242, 372])
def test_late_bias_frozen_projection(monkeypatch, rows):
    if not torch.cuda.is_available() or "4090" not in torch.cuda.get_device_name(0):
        pytest.skip("cuBLASLt 4090 dispatch regression")
    monkeypatch.setenv("JT_BF16_LATE_BIAS_3584", "1")
    # BF16 rounds 256+1 to 256. Adding the tail and bias before the
    # conversion gives exactly 258. Both split patterns include K-1 last.
    width = 3584
    raw = np.zeros((width, width), dtype=np.float32)
    raw[:, 0] = 256
    raw[:, -1] = 1
    w = torch.tensor(raw, device="cuda", dtype=torch.bfloat16)
    b = torch.ones(width, device="cuda", dtype=torch.bfloat16)
    x = torch.ones((2, rows // 2, width), device="cuda", dtype=torch.bfloat16,
                   requires_grad=True)
    seen = []

    def project(t):
        y = torch.nn.functional.linear(t, w, b)
        seen.append(y.detach().float().cpu().numpy().copy())
        return y

    with torch.autocast("cuda", dtype=torch.bfloat16):
        result = checkpoint(project, x, use_reentrant=True)
    result.backward(torch.ones_like(result))
    assert len(seen) == 2
    for output in seen:
        assert np.all(output == 258)
    expected = np.zeros((2, rows // 2, width), dtype=np.float32)
    expected[..., 0] = width * 256
    expected[..., -1] = width
    np.testing.assert_array_equal(x.grad.float().cpu().numpy(), expected)
    assert w.grad is None and b.grad is None
