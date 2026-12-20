import pytest
import torch
from torch.nn import functional as F


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_strided_bf16_linear_bias_rounds_product_first():
    options = dict(device="cuda", dtype=torch.bfloat16)
    with torch.no_grad():
        x = torch.full((2, 3, 16), 1.0078125, **options).transpose(0, 1)
        weight = torch.full((8, 16), 1.0078125, **options)
        bias = torch.full((8,), -16.25, **options)
        assert not x.is_contiguous()
        result = F.linear(x, weight, bias)
        assert result.is_cuda and result.dtype == x.dtype
        assert tuple(result.shape) == (3, 2, 8)
        assert result.abs().max().item() == 0
