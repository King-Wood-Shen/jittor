"""Check CUDA gradient clipping across dtype and chunk boundaries."""
import pytest
import torch
import jittor as jt
import numpy as np


@pytest.mark.parametrize("mixed", [False, True])
def test_grouped_clipping(monkeypatch, mixed):
    monkeypatch.setenv("JITTOR_TORCH_FOREACH_L2", "1")
    with jt.flag_scope(use_cuda=1), torch.no_grad():
        params = []
        for i in range(129):
            shape = (65540,) if i == 0 else (4,)
            dtype = torch.bfloat16 if mixed and i == 128 else torch.float32
            grad = torch.ones(shape, dtype=dtype, device="cuda")
            p = torch.nn.Parameter(torch.zeros_like(grad))
            p.grad = grad
            params.append(p)
        norm = torch.nn.utils.clip_grad_norm_(params, 1.)
        expected = np.sqrt(np.float32(np.sqrt(np.float32(65540)) ** 2 + 128 * 4))
        assert norm.is_cuda and norm.item() == float(expected)
        assert params[0].grad[0].item() == float(np.float32(1) / expected)
        assert params[-1].grad.dtype == dtype


def test_multi_chunk_and_tail(monkeypatch):
    monkeypatch.setenv("JITTOR_TORCH_FOREACH_L2", "1")
    from jittor.backends.cuda.kernels.optim.foreach_norm_cuda import foreach_l2
    with jt.flag_scope(use_cuda=1), torch.no_grad():
        sizes = [2, 2049, 65537, 589824] + [4] * 134
        grads = [torch.ones(n, device="cuda", dtype=torch.float32) for n in sizes]
        norm = foreach_l2(grads)
        assert norm.is_cuda
        np.testing.assert_allclose(norm.item(), np.sqrt(sum(sizes)), rtol=2e-7)
        assert foreach_l2(grads[:127]) is None
