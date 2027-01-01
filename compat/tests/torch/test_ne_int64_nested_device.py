"""Integer comparisons must follow the operand across model-parallel devices."""
import pytest


def test_ne_int64_in_opposite_device_scope():
    import jittor as jt
    import torch
    from jittor._core.var import device_scope_like
    from jittor._runtime.fallback import forbid_backend_fallbacks

    if not jt.compiler.has_cuda or torch.cuda.device_count() < 2:
        pytest.skip("two CUDA devices required")
    values = [[1, 0, 1], [0, 1, 0]]
    initial = jt.core._current_tensor_placement()
    with jt.flag_scope(use_cuda=1), forbid_backend_fallbacks():
        for index in (0, 1):
            source = torch.tensor(values, dtype=torch.int64, device=f"cuda:{index}")
            target = source.to(f"cuda:{1-index}")
            with device_scope_like(source):
                scope = jt.core._current_tensor_placement()
                assert scope == (source.placement_backend, index)
                for scalar in (0, 1, -1):
                    result = target != scalar
                    assert result.device == target.device
                    assert result.tolist() == [[v != scalar for v in row] for row in values]
                assert jt.core._current_tensor_placement() == scope
            assert jt.core._current_tensor_placement() == initial
