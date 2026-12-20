"""Compare the strided cross-attention path to a batched reference."""

import pytest
import torch
from torch.nn import functional as F


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_bfloat16_strided_cross_attention_projection():
    options = dict(device="cuda", dtype=torch.bfloat16)
    length, batch, width = 16, 3, 128
    with torch.no_grad():
        query = torch.zeros((2, batch, width), **options)
        key = torch.zeros((batch, length, width), **options).transpose(0, 1)
        value = torch.full((batch, length, width), 1.0078125, **options).transpose(0, 1)
        weight = torch.full((3 * width, width), 1.0078125, **options)
        bias = torch.full((3 * width,), -130.0, **options)
        proj = torch.eye(width, **options)
        assert not value.is_contiguous()
        result, _ = F.multi_head_attention_forward(
            query, key, value, width, 1, weight, bias, None, None, False,
            0.0, proj, None, training=False)
        # 128 * (1 + 1/128)^2 rounds to 130 before adding the bias.
        assert result.is_cuda and result.dtype == query.dtype
        assert result.abs().max().item() == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_bfloat16_packed_parameter_projection():
    options = dict(device="cuda", dtype=torch.bfloat16)
    length, batch, width = 64, 3, 256
    weight = torch.nn.Parameter(torch.randn((3 * width, width), **options))
    bias = torch.nn.Parameter(torch.randn((3 * width,), **options))
    with torch.no_grad():
        query = torch.zeros((1, batch, width), **options)
        key = torch.zeros((batch, length, width), **options).transpose(0, 1)
        value = torch.randn((batch, length, width), **options).transpose(0, 1)
        proj = torch.eye(width, **options)
        output, _ = F.multi_head_attention_forward(
            query, key, value, width, 1, weight, bias, None, None, False,
            0.0, proj, None, training=False)
        rows = value.contiguous().reshape(-1, width)
        projected = F.linear(rows, weight[2 * width:]) + bias[2 * width:]
        uniform = torch.full((batch, 1, length), 1 / length, **options)
        expected = torch.bmm(uniform, projected.reshape(length, batch, width).transpose(0, 1))
        assert torch.equal(output, expected.transpose(0, 1))
