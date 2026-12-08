"""Tensor semantics exercised by adapter initialization and merge/reload."""
import torch
from _helpers.device_types import instantiate_device_type_tests


class TestAdapterTensorProtocol:
    def test_padding_embedding_keeps_precision_and_suppresses_only_gradient(self, device):
        ids = torch.tensor([[0, 1, 2]], dtype=torch.long, device=device)
        values = [[-.0, .25], [-1.5, 1.25], [.5, -.25]]
        for dtype in (torch.float16, torch.bfloat16, torch.float32):
            weights = torch.tensor(values, dtype=dtype, device=device, requires_grad=True)
            result = torch.nn.functional.embedding(ids, weights, padding_idx=0)
            assert result.dtype == dtype
            assert torch.equal(result, torch.tensor([values], dtype=dtype, device=device))
            result.float().sum().backward()
            assert weights.grad.dtype == dtype
            assert torch.equal(weights.grad, torch.tensor([[0., 0.], [1., 1.], [1., 1.]],
                                                         dtype=dtype, device=device))

    def test_merge_add_preserves_destination_precision(self, device):
        value = torch.ones(4, dtype=torch.bfloat16, device=device)
        value.add_(torch.full((4,), 0.5, device=device), alpha=2)
        assert value.dtype == torch.bfloat16
        assert torch.equal(value.float(), torch.full((4,), 2., device=device))

    def test_boolean_list_is_a_mask_and_boolean_sum_is_integer(self, device):
        value = torch.tensor([2., 4., 6.], device=device)
        assert torch.equal(value[[True, False, True]],
                           torch.tensor([2., 6.], device=device))
        count = torch.tensor([True, False, True], device=device).sum()
        assert count.dtype == torch.int64 and count.item() == 2

    def test_scalar_flatten_and_tensor_iteration_preserve_values(self, device):
        value = torch.tensor(3., device=device).flatten()
        assert tuple(value.shape) == (1,) and value.item() == 3.
        source = torch.tensor([2., 4., 6.], device=device)
        assert [x.item() for x in source] == [2., 4., 6.]


instantiate_device_type_tests(TestAdapterTensorProtocol, globals(), only_for=('cpu', 'cuda'))
