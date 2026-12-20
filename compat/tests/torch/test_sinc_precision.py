import pytest
import torch


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_sinc_rounds_only_after_division(dtype):
    # Include the removable singularity as well as half-sample filter taps.
    x = torch.arange(-11, 12, device="cuda", dtype=torch.float32) / 4
    with torch.no_grad():
        result = torch.sinc(x.to(dtype))
        reference = torch.sinc(x).to(dtype)
    assert result.dtype == dtype and result.is_cuda
    assert result[11].item() == 1
    assert torch.equal(result, reference)
