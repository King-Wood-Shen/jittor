"""Check scale-only training just above the short-row threshold."""
import jittor as jt
import numpy as np
import pytest
import torch


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("rows,width", [(33, 128), (63, 256), (64, 256), (108, 768), (127, 256),
                                         (128, 256), (255, 256), (256, 256),
                                         (257, 256), (1024, 128), (6282, 768), (8192, 128)])
def test_ordered_layer_norm_training(monkeypatch, rows, width):
    monkeypatch.setenv("JITTOR_TORCH_ORDERED_LAYER_NORM", "1")
    rng = np.random.default_rng(991)
    x, w, dy = [rng.normal(size=shape).astype("float32")
                for shape in ((rows, width), (width,), (rows, width))]
    baseline = jt.core.backend_fallback_count()
    with jt.flag_scope(use_cuda=1):
        u = torch.tensor(x, device="cuda", requires_grad=True)
        gamma = torch.tensor(w, device="cuda", requires_grad=True)
        y = torch.nn.functional.layer_norm(u, (width,), gamma, None, 1e-5)
        with torch.no_grad():
            from jittor._runtime.dispatch import select_kernel
            from jittor.backends.cuda.kernels.nn import layer_norm_cuda
            args = (u, (width,), gamma, 0.0, 1e-5)
            assert layer_norm_cuda._supports_layer_norm_inference(*args)
            assert select_kernel("nn.layer_norm.inference", *args) is (
                layer_norm_cuda._layer_norm_no_grad_cuda.__wrapped__)
            with monkeypatch.context() as disabled:
                disabled.setenv("JITTOR_TORCH_ORDERED_LAYER_NORM", "0")
                assert select_kernel("nn.layer_norm.inference", *args) is None
            forward = torch.nn.functional.layer_norm(u, (width,), gamma, None, 1e-5)
        assert not forward.requires_grad and forward.is_cuda and y.requires_grad
        np.testing.assert_array_equal(forward.cpu().numpy(), y.detach().cpu().numpy())
        dx, dw = torch.autograd.grad(y, (u, gamma),
                                     grad_outputs=torch.tensor(dy, device="cuda"))
        centered = x.astype("float64") - x.mean(1, dtype="float64", keepdims=True)
        inv = 1 / np.sqrt((centered ** 2).mean(1, keepdims=True) + 1e-5)
        z = centered * inv
        g = dy.astype("float64") * w
        expected = inv * (g - g.mean(1, keepdims=True) - z * (g*z).mean(1, keepdims=True))
        for value, target in ((y, z*w), (dx, expected), (dw, (z*dy).sum(0))):
            assert value.is_cuda
            np.testing.assert_allclose(value.detach().cpu().numpy(), target,
                                       atol=1e-5, rtol=1e-5)
    assert jt.core.backend_fallback_count() == baseline
