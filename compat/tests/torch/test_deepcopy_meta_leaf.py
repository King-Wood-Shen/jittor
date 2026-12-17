"""Metadata-only parameters must not be materialized during module cloning."""
from copy import deepcopy

import pytest
import torch


@pytest.mark.parametrize("requires_grad", [False, True])
def test_tied_meta_weight_copy(requires_grad):
    module = torch.nn.Module()
    module.left = torch.nn.Linear(4, 4, bias=False, device="meta")
    module.right = torch.nn.Linear(4, 4, bias=False, device="meta")
    module.right.weight = module.left.weight
    source = module.left.weight
    source.requires_grad_(requires_grad)
    clone = deepcopy(module)
    copied = clone.left.weight
    assert copied is clone.right.weight and copied is not source
    assert type(copied) is type(source)
    assert copied.is_meta and copied.device.type == "meta"
    assert tuple(copied.shape) == (4, 4) and copied.dtype == source.dtype
    assert copied.requires_grad == requires_grad and copied.is_leaf


def test_mixed_copy():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    real = torch.tensor([3., 4.], device=device)
    meta = torch.empty((2, 3), dtype=torch.bfloat16, device="meta")
    left, right, copied = deepcopy((meta, meta, real))
    assert left is right and left is not meta
    assert left.is_meta and tuple(left.shape) == (2, 3)
    assert left.dtype == meta.dtype and not left.requires_grad
    copied.add_(1.)
    assert copied.device == real.device
    assert copied.tolist() == [4., 5.] and real.tolist() == [3., 4.]
