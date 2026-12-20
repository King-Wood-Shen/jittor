import pytest
import torch
from torchvision.transforms import Normalize


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_normalize_keeps_input_precision(dtype):
    x = torch.arange(12, dtype=torch.float32, device="cuda").reshape(1, 3, 2, 2).to(dtype)
    original = x.clone()
    y = Normalize((0.5, 1., 2.), (0.5, 2., 4.))(x)
    assert y.dtype == dtype and y.device == x.device
    assert torch.equal(x, original)
    expected = torch.tensor([[-1., 1., 3., 5.], [1.5, 2., 2.5, 3.],
                             [1.5, 1.75, 2., 2.25]], dtype=dtype, device="cuda")
    assert torch.equal(y.reshape(3, 4), expected)
