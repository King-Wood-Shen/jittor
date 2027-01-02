"""Opt-in FP16 RMSNorm with frozen affine and reentrant recomputation."""
import numpy as np
import pytest
import torch
from torch.utils.checkpoint import checkpoint


def trial(data, gamma, upstream, reentrant, candidate):
    x = torch.tensor(data, dtype=torch.float16, device='cuda', requires_grad=True)
    w = torch.tensor(gamma, dtype=torch.float16, device='cuda')
    dy = torch.tensor(upstream, dtype=torch.float16, device='cuda')
    calls = []

    def norm(t):
        calls.append(torch.is_grad_enabled())
        if candidate:
            from jittor._runtime.dispatch import try_dispatch
            from jittor.compat.torch.frontend import tensor_frontend
            with tensor_frontend(type(t), like=t, default_placement=False):
                result = try_dispatch('nn.rms_norm.training', t, w, 1e-6)
                assert result is not None
                return result
        wide = t.float()
        inverse = torch.rsqrt(wide.pow(2).mean(-1, keepdim=True) + 1e-6)
        return w * (wide * inverse).half()

    with torch.autocast('cuda', dtype=torch.float16):
        y = norm(x) if reentrant is None else checkpoint(norm, x, use_reentrant=reentrant)
    assert y.is_cuda and y.dtype == torch.float16
    y.backward(dy)
    assert x.grad.is_cuda and x.grad.dtype == torch.float16
    if reentrant:
        assert calls == [False, True], calls
    return tuple(t.detach().float().cpu().numpy().copy() for t in (y, x.grad))


@pytest.mark.cuda
def test_frozen_fp16_3584(monkeypatch):
    import jittor as jt
    from jittor.backends.cuda.kernels.nn.rms_norm_training_cuda import _supports_float16_rms_training as accepts
    rng = np.random.default_rng(3584)
    data = rng.standard_normal((17, 3584)).astype('f2')
    gamma = rng.standard_normal(3584).astype('f2')
    dy = rng.standard_normal(data.shape).astype('f2')
    x = torch.tensor(data, device='cuda', requires_grad=True)
    w = torch.tensor(gamma, device='cuda')
    key = 'JITTOR_TORCH_ORDERED_FP16_RMS_3584'
    with jt.flag_scope(amp_reg=0):
        monkeypatch.delenv(key, raising=False)
        assert not accepts(x, w)
        monkeypatch.setenv(key, '1')
        assert accepts(x, w)
        assert not accepts(x, torch.tensor(gamma, device='cuda', requires_grad=True))
        assert not accepts(x[:, :2048].contiguous(), w[:2048])
        assert not accepts(x, w, -1.0)
        direct = trial(data, gamma, dy, None, True)
        for mode in (True, False):
            replay = trial(data, gamma, dy, mode, True)
            for expected, actual in zip(direct, replay):
                assert np.isfinite(actual).all()
                np.testing.assert_array_equal(actual, expected)
