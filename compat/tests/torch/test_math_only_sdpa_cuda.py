"""CUDA dispatch under the explicit math-only SDP backend policy."""
from unittest.mock import patch

import jittor as jt
import torch
from jittor.nn.functional import attention


def test_math_only_sdpa_cuda():
    assert issubclass(torch.Tensor, jt.Var) and torch.cuda.is_available()
    cuda = torch.backends.cuda
    names = ('math', 'flash', 'mem_efficient', 'cudnn')
    previous = {name: getattr(cuda, name + '_sdp_enabled')() for name in names}
    fallback = jt.core.backend_fallback_count()
    try:
        for name in names:
            getattr(cuda, 'enable_' + name + '_sdp')(name == 'math')
        with torch.no_grad(), patch.object(attention, '_composite', wraps=attention._composite) as math:
            q = torch.ones((1, 2, 32, 64), dtype=torch.bfloat16, device='cuda')
            out = torch.nn.functional.scaled_dot_product_attention(q, q, q)
            assert out.is_cuda and out.dtype == q.dtype
            assert (out == q).all().item()
            print('math calls', math.call_count, flush=True)
            assert math.called, 'explicit math-only policy ignored'
        assert jt.core.backend_fallback_count() == fallback
    finally:
        for name, enabled in previous.items():
            getattr(cuda, 'enable_' + name + '_sdp')(enabled)
