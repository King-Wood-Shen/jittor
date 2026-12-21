"""Check low-precision gating and short depthwise inference on CUDA."""
import jittor as jt
import numpy as np
import pytest
import torch


@pytest.mark.parametrize("kernel,stride", [(5, 1), (3, 2)])
def test_audio_fp32(monkeypatch, kernel, stride):
    monkeypatch.setenv("JITTOR_TORCH_AUDIO_FP32", "1")
    rng = np.random.default_rng(337)
    baseline = jt.core.backend_fallback_count()
    with jt.flag_scope(use_cuda=1), torch.no_grad():
        def bf(x):
            return torch.tensor(x, device="cuda", dtype=torch.bfloat16)

        def host(x):
            return x.float().cpu().numpy()

        x = bf(rng.normal(size=(2, 16, 31)).astype("float32"))
        y = torch.nn.functional.glu(x, dim=1)
        a, b = np.split(host(x), 2, axis=1)
        assert y.is_cuda and y.dtype == torch.bfloat16
        np.testing.assert_array_equal(host(y), host(bf(a / (1 + np.exp(-b)))))
        op = torch.nn.Conv1d(8, 8, kernel, groups=8, bias=False, stride=stride).to(
            device="cuda", dtype=torch.bfloat16)
        op.weight.copy_(bf(rng.normal(size=(8, 1, kernel)).astype("float32")))
        z = op(y)
        w = host(op.weight)[:, 0]
        v = np.lib.stride_tricks.sliding_window_view(host(y), kernel, axis=-1)
        expected = (v[:, :, ::stride] * w[:, None, :]).sum(-1)
        assert z.is_cuda and z.dtype == torch.bfloat16
        np.testing.assert_array_equal(host(z), host(bf(expected)))
    assert jt.core.backend_fallback_count() == baseline
