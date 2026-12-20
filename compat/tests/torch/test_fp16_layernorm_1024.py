import numpy as np
import pytest
import torch
import torch.nn.functional as F


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_fp16_layernorm_1024_cuda_inference():
    rng = np.random.RandomState(505)
    x, weight, bias = [
        torch.tensor(v.astype(np.float16), device="cuda")
        for v in (rng.standard_normal((2, 16, 1024)), rng.uniform(.5, 1.5, 1024),
                  rng.uniform(-.125, .125, 1024))
    ]
    with torch.no_grad():
        y = F.layer_norm(x, (1024,), weight, bias, eps=1e-6)
        again = F.layer_norm(x, (1024,), weight, bias, eps=1e-6)
    assert y.is_cuda and y.dtype == x.dtype == torch.float16
    assert torch.equal(y, again)
    values, scale, offset = [t.float().cpu().numpy().astype(np.float64)
                             for t in (x, weight, bias)]
    centered = values - values.mean(-1, keepdims=True)
    inv_std = 1 / np.sqrt((centered ** 2).mean(-1, keepdims=True) + 1e-6)
    ref = centered * inv_std * scale + offset
    np.testing.assert_allclose(y.float().cpu().numpy(), ref, rtol=5e-4, atol=1e-6)
