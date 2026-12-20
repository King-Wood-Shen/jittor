"""Check direct inference against the official dense CUDA dispatcher."""

from pathlib import Path

import numpy as np
import pytest
import torch

from jittor.compat.shim.backends import flash_attention as facade


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_flash_fp16_full_self_attention_split_cuda():
    backend, miss = facade.load_backend_for(64, "float16")
    if miss or getattr(backend, "_flashattn_jittor_packed_low_level", None) is None:
        pytest.skip("Official direct FlashAttention backend required")
    dense = facade._make_official_backend(
        backend._flashattn_jittor_low_level, Path(backend.__file__))
    rng = np.random.RandomState(576)
    with torch.no_grad():
        q, k, v = [torch.from_numpy(rng.standard_normal((1, 576, 16, 64))
                                   .astype(np.float16)).cuda() for _ in range(3)]
        expected = dense.flash_attn_func(q, k, v)
        actual = backend.flash_attn_func(q, k, v)
        assert actual.is_cuda and actual.dtype == torch.float16
        assert torch.equal(actual, expected)
