"""Distinguish one and two rounds at the BF16 halfway point."""
import numpy as np
import pytest
import torch


@pytest.mark.parametrize("enabled", [False, True])
def test_inference_bias_rounding(monkeypatch, enabled):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    monkeypatch.setenv("JT_CUDA_KERNEL_MATH", "strict")
    if enabled:
        monkeypatch.setenv("JITTOR_BF16_LINEAR_LT_BIAS", "1")
    else:
        monkeypatch.delenv("JITTOR_BF16_LINEAR_LT_BIAS", raising=False)
    x = np.zeros((32, 256), dtype=np.float32)
    x[:, :2] = [1, 1 / 256]
    with torch.no_grad():
        values = torch.tensor(x, dtype=torch.bfloat16, device="cuda")
        weight = torch.ones(256, 256, dtype=torch.bfloat16, device="cuda")
        bias = -torch.ones(256, dtype=torch.bfloat16, device="cuda")
        result = torch.nn.functional.linear(values, weight, bias)
        assert result.is_cuda and result.dtype == torch.bfloat16
        np.testing.assert_array_equal(result.float().cpu().numpy(),
                                      np.full((32, 256), 1 / 256 if enabled else 0))
