"""CUDA integral full() factories and masked position assignment."""
import torch
import pytest

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


def test_full_integral_cuda():
    p = torch.full(size=(1, 4), fill_value=0, device="cuda")
    assert p.is_cuda and p.dtype == torch.int64
    mask = torch.tensor([True, False, True, False], device="cuda")
    p[0][mask] = torch.tensor([35, 4832], dtype=torch.int64, device="cuda")
    assert p.tolist() == [[35, 0, 4832, 0]]
    assert torch.full((2,), -2, dtype=None, device="cuda").dtype == torch.int64
    assert torch.full((2,), False, device="cuda").dtype == torch.bool
    assert torch.full((2,), 2, dtype=torch.float32, device="cuda").dtype == torch.float32
    assert torch.full_like(p.float(), 2).dtype == torch.float32
