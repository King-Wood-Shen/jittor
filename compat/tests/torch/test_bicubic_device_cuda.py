"""Bicubic coordinates for a non-default CUDA image."""
import pytest


def test_bicubic_nondefault_device():
    import jittor as jt
    import torch
    from jittor._core.var import device_scope_like
    import torch.nn.functional as F
    from jittor._runtime.fallback import forbid_backend_fallbacks

    if not jt.compiler.has_cuda or torch.cuda.device_count() < 2:
        pytest.skip("requires two CUDA devices")
    with jt.flag_scope(use_cuda=1), forbid_backend_fallbacks():
        previous = jt.current_device()
        other = 1 if previous == 0 else 0
        table = torch.ones((256, 16), dtype=torch.bfloat16, device=f"cuda:{other}")
        image = table.float().reshape(1, 16, 16, 16).permute(0, 3, 1, 2)
        outer = torch.ones((1,), device=f"cuda:{previous}")
        with device_scope_like(outer):
            placement = jt.core._current_tensor_placement()
            result = F.interpolate(image, size=(32, 32), mode="bicubic", align_corners=False)
            assert result.device == image.device
            assert tuple(result.shape) == (1, 16, 32, 32)
            assert (result - 1).abs().max().item() < 1e-5
            assert jt.current_device() == previous
            assert jt.core._current_tensor_placement() == placement
