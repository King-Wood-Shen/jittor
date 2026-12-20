"""BF16 intermediate precision in CUDA inference."""

import pytest
import torch
from torch.nn import functional as F


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_bf16_depthwise_conv1d_accumulates_before_rounding():
    with torch.no_grad():
        x = torch.tensor([256., 1., -256., 1.], device="cuda", dtype=torch.bfloat16)
        x = x.reshape(1, 1, 4).repeat(1, 4, 1)
        weight = torch.ones((4, 1, 4), device="cuda", dtype=x.dtype)
        result = F.conv1d(x, weight, groups=4, padding=3)
        assert result.dtype == x.dtype and result.is_cuda
        # BF16 rounds 256 + 1 back to 256. A single final rounding gives 2.
        assert torch.equal(result[:, :, 3], torch.full_like(result[:, :, 3], 2.))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_bf16_rsqrt_rounds_only_the_final_result():
    with torch.no_grad():
        x = torch.arange(1, 257, device="cuda", dtype=torch.float32).bfloat16()
        result = torch.rsqrt(x)
        assert result.dtype == x.dtype and result.is_cuda
        assert torch.equal(result, torch.rsqrt(x.float()).bfloat16())
