"""Check FP32 LayerNorm arithmetic inside CUDA autocast."""
import numpy as np
import pytest
import torch


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires real CUDA")
@pytest.mark.parametrize("bias", [False, True])
@pytest.mark.parametrize("amp_dtype", [torch.float16, torch.bfloat16])
def test_fp32_layer_norm_cuda_autocast(bias, amp_dtype):
    rng = np.random.default_rng(37)
    data = rng.normal(0, 0.15, (2, 54, 768)).astype(np.float32)
    weights = rng.normal(1, 0.3, 768).astype(np.float32)
    upstream = torch.tensor(rng.standard_normal(data.shape).astype(np.float32), device="cuda")

    def run(enabled):
        layer = torch.nn.LayerNorm(768, bias=bias, device="cuda", dtype=torch.float32)
        with torch.no_grad():
            layer.weight.copy_(torch.tensor(weights, device="cuda"))
        x = torch.tensor(data, device="cuda", requires_grad=True)
        with torch.autocast("cuda", dtype=amp_dtype, enabled=enabled):
            y = layer(x)
        assert y.dtype == torch.float32 and y.is_cuda
        y.backward(upstream)
        tensors = [y, x.grad, layer.weight.grad]
        if bias:
            tensors.append(layer.bias.grad)
        assert all(t.is_cuda and t.dtype == torch.float32 for t in tensors)
        return [t.detach().cpu().numpy().copy() for t in tensors]

    expected = run(False)
    actual = run(True)
    for result, reference in zip(actual, expected):
        assert np.isfinite(result).all()
        np.testing.assert_allclose(result, reference, rtol=1e-5, atol=1e-5)
