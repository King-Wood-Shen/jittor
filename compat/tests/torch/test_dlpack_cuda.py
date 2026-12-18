"""DLPack interoperability through the public Torch facade on CUDA."""
import gc

import pytest
import torch


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


@pytest.mark.parametrize("dtype", [torch.int32, torch.float32])
def test_cuda_producer_storage_lifetime(dtype):
    source = torch.tensor([5, 8, 13, 21], device="cuda", dtype=dtype)
    result = torch.from_dlpack(source)
    assert isinstance(result, torch.Tensor)
    assert result.device == source.device and result.dtype == dtype
    assert result.data_ptr() == source.data_ptr()
    assert not result.requires_grad
    result.add_(1)
    assert source.tolist() == [6, 9, 14, 22]
    del source
    gc.collect()
    assert result.tolist() == [6, 9, 14, 22]


def test_cuda_capsule_single_use():
    from torch.utils.dlpack import from_dlpack, to_dlpack
    source = torch.tensor([1., 3.], device="cuda")
    capsule = to_dlpack(source)
    result = from_dlpack(capsule)
    assert result.data_ptr() == source.data_ptr()
    assert result.tolist() == [1., 3.]
    with pytest.raises((RuntimeError, ValueError, TypeError)):
        from_dlpack(capsule)
