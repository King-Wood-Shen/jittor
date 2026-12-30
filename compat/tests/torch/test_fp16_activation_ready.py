"""A non-leaf activation fans out to four half precision CUDA branches."""
import numpy as np
import pytest
import torch
import jittor as jt


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_half_activation_ready(monkeypatch):
    monkeypatch.setenv("JITTOR_TORCH_ORDERED_FP16_GRAD", "1")
    baseline = jt.core.backend_fallback_count()
    with jt.flag_scope(use_cuda=1):
        x = torch.ones(4, device="cuda", dtype=torch.float16, requires_grad=True)
        h = x * torch.ones_like(x)
        terms = np.array([[2048, -2048, 1, 1], [1, 1, 2048, -2048],
                          [4096, 1, -4096, 1], [1, 2048, -2048, 1]], dtype=np.float16).T
        u, v, w, z = [h * torch.tensor(row.copy(), dtype=h.dtype, device=h.device)
                      for row in terms]
        dx, = torch.autograd.grad(((u + v) + (w + z)).sum(), (x,))
        expected = ((terms[3] + terms[2]) + terms[1]) + terms[0]
        assert dx.is_cuda and dx.dtype == torch.float16
        np.testing.assert_array_equal(dx.detach().float().cpu().numpy(), expected)
        assert jt.core.backend_fallback_count() == baseline
