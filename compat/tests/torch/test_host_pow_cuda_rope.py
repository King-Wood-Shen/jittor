"""Explicit host frequencies transported to CUDA for rotary embeddings."""
import hashlib

import pytest
import torch
import jittor as jt
from _helpers import capability


@pytest.mark.cuda
@pytest.mark.parametrize("lazy_execution", [0, 1])
def test_vector_power_cuda_transfer(lazy_execution):
    with jt.flag_scope(lazy_execution=lazy_execution):
        _check_vector_power_cuda_transfer()


def _check_vector_power_cuda_transfer():
    from jittor._runtime.environment import getenv
    if getenv("JITTOR_TORCH_SLEEF_AVX2") != "1":
        pytest.skip("requires AVX2 and the optional SLEEF library")
    if not capability.check_accelerator("cuda", backend=jt).enabled:
        pytest.skip("requires CUDA")
    before = jt.core.backend_fallback_count()
    initial_options = dict(jt.flags.compile_options)
    e = torch.arange(0, 128, 2, device="cpu").float() / 128
    freq = 1.0 / (1000000.0 ** e)
    assert jt.flags.compile_options == initial_options
    assert freq.device.type == "cpu" and not freq.requires_grad
    gpu = freq.cuda()
    assert gpu.is_cuda and gpu.dtype == torch.float32
    assert hashlib.sha256(gpu.cpu().numpy().tobytes()).hexdigest() == (
        "138c99b109d7affbfba059e435670918fe4531bce4709b6e86f3f22f7ef80f6e")
    x = torch.zeros(8, device="cuda", requires_grad=True)
    grad, = torch.autograd.grad((2.0 ** x).sum(), x)
    assert grad.is_cuda and (grad - 0.69314718056).abs().max().item() < 1e-6
    assert jt.core.backend_fallback_count() == before
