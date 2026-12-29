import pytest
import torch


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_small_embedding_groups_duplicate_indices(monkeypatch):
    monkeypatch.setenv("JITTOR_TORCH_ORDERED_EMBEDDING", "1")
    ids = torch.tensor([1] + [0] * 31 + [1, 1], device="cuda", dtype=torch.long)
    weight = torch.ones((4, 5), device="cuda", requires_grad=True)
    output = torch.nn.functional.embedding(ids, weight, padding_idx=0)
    dy = torch.ones_like(output)
    dy[0] = 1.
    dy[32] = 2 ** 26
    dy[33] = -(2 ** 26)
    output.backward(dy)
    expected = torch.zeros_like(weight)
    expected[1] = 1.
    assert torch.equal(weight.grad, expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("length", [257, 284, 512])
def test_ordered_embedding_crosses_256_indices(monkeypatch, length):
    monkeypatch.setenv("JITTOR_TORCH_ORDERED_EMBEDDING", "1")
    indices = [0] * length
    indices[0] = indices[224] = indices[225] = indices[-1] = 1
    ids = torch.tensor(indices, device="cuda", dtype=torch.long)
    weight = torch.ones((4, 5), device="cuda", requires_grad=True)
    output = torch.nn.functional.embedding(ids, weight, padding_idx=0)
    dy = torch.ones_like(output)
    dy[224] = 2 ** 26
    dy[225] = -(2 ** 26)
    output.backward(dy)
    expected = torch.zeros_like(weight)
    expected[1] = 2.
    assert torch.equal(weight.grad, expected)
