"""Switch reduction policies on the same BF16 linear kernel."""
import jittor as jt
import numpy as np
import torch


def test_bias_policy_cache_isolation():
    mm = torch.backends.cuda.matmul
    prev = (mm.allow_bf16_reduced_precision_reduction,
            mm.allow_bf16_reduced_precision_reduction_split_k)
    baseline = jt.core.backend_fallback_count()
    try:
        with jt.flag_scope(use_cuda=1), torch.no_grad():
            rng = np.random.default_rng(1092)
            def sample(shape):
                return rng.integers(-1, 2, shape).astype('f')
            x, w, b = sample((222, 896)), sample((128, 896)), sample(128)
            expected = x @ w.T + b
            assert np.abs(expected).max() <= 256
            args = [torch.tensor(v, device='cuda', dtype=torch.bfloat16) for v in (x, w, b)]
            for split in (True, False, True):
                mm.allow_bf16_reduced_precision_reduction = (False, split)
                y = torch.nn.functional.linear(*args)
                assert y.is_cuda and y.dtype == torch.bfloat16
                np.testing.assert_array_equal(y.float().cpu().numpy(), expected)
    finally:
        mm.allow_bf16_reduced_precision_reduction = prev
    assert jt.core.backend_fallback_count() == baseline
