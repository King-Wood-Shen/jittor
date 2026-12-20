"""Opt-in BF16 batch packing is restricted to inference."""
import os
import pytest
import torch


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_pack_bf16_bmm():
    from jittor.nn.functional.matrix import _pack_bf16_bmm
    key = "JT_CUDA_PACK_BF16_BMM"
    saved = os.environ.get(key)
    try:
        x = torch.arange(24, device="cuda").reshape(2, 2, 2, 3).bfloat16()
        y = x.transpose(-1, -2)
        with torch.no_grad():
            os.environ.pop(key, None)
            assert not _pack_bf16_bmm(x, y)
            os.environ[key] = "1"
            assert _pack_bf16_bmm(x, y)
            assert not _pack_bf16_bmm(x.float(), y.float())
            actual = torch.matmul(x, y)
            assert actual.is_cuda and actual.dtype == torch.bfloat16
            assert actual[0, 0].tolist() == [[5., 14.], [14., 50.]]
        with torch.enable_grad():
            assert not _pack_bf16_bmm(x, y)
    finally:
        if saved is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = saved
