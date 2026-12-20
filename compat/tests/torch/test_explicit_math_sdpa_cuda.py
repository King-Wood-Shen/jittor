"""Explicit CUDA math attention and restoration of backend selection."""
import jittor as jt
import numpy as np
import pytest
import torch

from jittor.compat.torch.installers.nn.attention import _bf16_math_requested

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


def test_bf16_math_attention():
    backend = torch.backends.cuda
    names = ("flash", "mem_efficient", "math", "cudnn")
    saved = {n: getattr(backend, n + "_sdp_enabled")() for n in names}
    initial = jt.core.backend_fallback_count()
    try:
        for n in names:
            getattr(backend, "enable_" + n + "_sdp")(n == "math")
        with jt.flag_scope(use_cuda=1):
            def values(rows):
                return torch.tensor([[rows]], dtype=torch.bfloat16, device="cuda",
                                    requires_grad=True)

            q = values([[1., 0.], [0., 1.]])
            k = values([[0., 1.], [1., 0.]])
            v = values([[1., 0.], [0., 1.]])
            mask = torch.tensor([[[[True, False], [False, False]]]],
                                device="cuda", dtype=torch.bool)
            assert _bf16_math_requested(q, k, v, mask, 0., None, False)
            assert not _bf16_math_requested(q, k, v, mask, .1, None, False)
            fn = torch.nn.functional.scaled_dot_product_attention
            out = fn(q, k, v, attn_mask=mask)
            assert out.is_cuda and out.dtype == torch.bfloat16
            np.testing.assert_array_equal(out.float().detach().cpu().numpy(),
                                          [[[[1., 0.], [0., 0.]]]])
            out.sum().backward()
            for t in (q, k):
                assert t.grad is not None and not t.grad.float().abs().max().item()
            np.testing.assert_array_equal(v.grad.float().cpu().numpy(),
                                          [[[[1., 1.], [0., 0.]]]])
            with torch.no_grad():
                inverse = fn(q, k, v, scale=-1.)
                assert abs(inverse[0, 0, 0, 0].item() - .7310586) < .005
            backend.enable_flash_sdp(True)
            assert not _bf16_math_requested(q, k, v, mask, 0., None, False)
    finally:
        for n, flag in saved.items():
            getattr(backend, "enable_" + n + "_sdp")(flag)
    assert jt.core.backend_fallback_count() == initial
