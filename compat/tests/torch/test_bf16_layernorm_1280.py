"""CUDA inference with BF16 inputs and a 1280-element affine transform."""
import numpy as np
import pytest
import torch
import torch.nn.functional as F


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_bf16_layernorm_1280_cuda_inference():
    rng = np.random.RandomState(1280)
    arrays = (rng.normal(size=(37, 1280)), rng.uniform(.5, 1.5, 1280),
              rng.uniform(-.125, .125, 1280))
    with torch.no_grad():
        x, weight, bias = [torch.tensor(a.astype("float32"), device="cuda",
                                        dtype=torch.bfloat16) for a in arrays]
        y = F.layer_norm(x, (1280,), weight, bias, eps=1e-6)
        assert y.device == x.device and y.dtype == torch.bfloat16
        assert torch.equal(y, F.layer_norm(x, (1280,), weight, bias, eps=1e-6))
        values, scale, offset = [t.float().cpu().numpy().astype(np.float64)
                                 for t in (x, weight, bias)]
        centered = values - values.mean(-1, keepdims=True)
        ref = centered / np.sqrt((centered ** 2).mean(-1, keepdims=True) + 1e-6)
        np.testing.assert_allclose(y.float().cpu().numpy(), ref * scale + offset,
                                   rtol=4e-3, atol=1e-5)
