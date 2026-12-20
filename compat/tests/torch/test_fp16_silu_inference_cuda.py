"""CUDA FP16 SiLU uses one FP32 division before the public cast."""
import hashlib

import jittor as jt
import numpy as np
import pytest
import torch
from _helpers import capability
from jittor.backends.cuda.kernels.nn.swiglu_cuda import _supports_fp16_silu


pytestmark = pytest.mark.cuda


@pytest.fixture(autouse=True)
def cuda():
    if not capability.check_accelerator("cuda", backend=jt).enabled:
        pytest.skip("CUDA required")
    before = jt.core.backend_fallback_count()
    yield
    assert jt.core.backend_fallback_count() == before


def test_all_finite_half_inputs_and_warm_calls():
    raw = np.arange(65536, dtype=np.uint16).view(np.float16)
    values = raw[np.isfinite(raw)]
    x = torch.tensor(values, dtype=torch.float16, device="cuda")
    module = torch.nn.SiLU()
    with torch.no_grad():
        assert _supports_fp16_silu(x)
        for call in (torch.nn.functional.silu, module, module):
            y = call(x)
            assert y.is_cuda and y.dtype == x.dtype
            # PyTorch 2.11 CUDA SiLU, all 63,488 finite binary16 encodings.
            assert hashlib.sha256(y.cpu().numpy().tobytes()).hexdigest() == (
                "7182beaf522e18b28d92db4ebe87a60dd7003699f6cd09d6faaedceec5e42de4")
        assert not _supports_fp16_silu(x[::2])
        assert not _supports_fp16_silu(x, inplace=True)


def test_trainable_half_keeps_gradient():
    x = torch.tensor([-1., 0., 1.], device="cuda", dtype=torch.float16, requires_grad=True)
    assert not _supports_fp16_silu(x)
    y = torch.nn.SiLU()(x)
    dx, = torch.autograd.grad(y.sum(), x)
    assert dx.is_cuda and dx.dtype == x.dtype
    np.testing.assert_allclose(dx.detach().float().cpu().numpy(),
                               [0.07232949, 0.5, 0.92767051], atol=5e-4, rtol=0)
