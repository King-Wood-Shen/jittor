"""Check half-pixel interpolation and the inference dispatch boundary."""
import pytest
import torch
import torch.nn.functional as F


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_channels_last_bfloat16():
    import jittor as jt
    from jittor.backends.cuda.kernels.nn.bilinear_cuda import _bilinear_cuda
    x = torch.arange(16, device="cuda").reshape(2, 2, 2, 2).bfloat16()
    x = x.permute(0, 3, 1, 2).requires_grad_(True)
    assert _bilinear_cuda(x, (3, 3), "bilinear", False, False) is None
    with torch.no_grad():
        for mode, align, tf in (("nearest", False, False), ("bilinear", True, False),
                                ("bilinear", False, True)):
            assert _bilinear_cuda(x, (3, 3), mode, align, tf) is None
        assert _bilinear_cuda(x, (3, 3), "bilinear", False, False) is not None
        result = F.interpolate(x, size=(3, 3), mode="bilinear", align_corners=False)
        assert result.is_cuda and result.dtype == torch.bfloat16
        expected = torch.tensor([[0, 1, 2], [2, 3, 4], [4, 5, 6]], device="cuda")
        for n in range(2):
            for c in range(2):
                assert torch.equal(result[n, c].float(), (expected + 8*n + c).float())
        assert jt.core.backend_fallback_count() == 0
