"""BF16 matmul with one extra leading singleton must preserve BMM rounding."""
import jittor as jt
import numpy as np
import pytest
import torch


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("left", [True, False])
def test_singleton_bmm(monkeypatch, left):
    monkeypatch.setenv("JITTOR_TORCH_SINGLETON_BMM", "1")
    rng = np.random.default_rng(197)
    baseline = jt.core.backend_fallback_count()
    with jt.flag_scope(use_cuda=1), torch.no_grad():
        a = torch.tensor(rng.normal(size=(3, 29, 192)), device="cuda", dtype=torch.bfloat16)
        b = torch.tensor(rng.normal(size=(13, 3, 192)), device="cuda",
                         dtype=torch.bfloat16).permute(1, 2, 0)
        expected = torch.bmm(a, b.contiguous()).unsqueeze(0)
        actual = torch.matmul(a.unsqueeze(0), b) if left else torch.matmul(a, b.unsqueeze(0))
        assert actual.is_cuda and actual.dtype == torch.bfloat16
        assert tuple(actual.shape) == (1, 3, 29, 13)
        np.testing.assert_array_equal(actual.float().cpu().numpy(), expected.float().cpu().numpy())
    assert jt.core.backend_fallback_count() == baseline
