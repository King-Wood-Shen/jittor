"""Moving a module with a buffer view must leave its external base intact."""
import jittor as jt
import numpy as np
import pytest
import torch


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("persistent", [False, True])
def test_module_buffer_view_migration(persistent):
    initial = jt.core.backend_fallback_count()
    with jt.flag_scope(use_cuda=0):
        base = torch.arange(17, dtype=torch.float32, device="cpu")
        view = base[None, :, None, None]
        model = torch.nn.Module()
        model.register_buffer("positions", view, persistent=persistent)
        model.register_buffer("shared", view, persistent=False)
        param = torch.nn.Parameter(torch.ones(4, device="cpu"))
        model.register_parameter("weight", param)

    with jt.flag_scope(use_cuda=1):
        model.to("cuda:0")
        assert model.weight is param and param.is_cuda and param.requires_grad
        assert model.positions.is_cuda and model.shared is model.positions
        assert not base.is_cuda and not view.is_cuda
        assert ("positions" in model.state_dict()) == persistent
        assert "shared" not in model.state_dict()
        expected = np.arange(17, dtype=np.float32)
        np.testing.assert_array_equal(model.positions.cpu().numpy(), expected[None, :, None, None])
        np.testing.assert_array_equal(base.numpy(), expected)
        model.to("cpu")
        assert model.weight is param and not param.is_cuda
        assert not model.positions.is_cuda and model.shared is model.positions
        np.testing.assert_array_equal(model.positions.numpy(), expected[None, :, None, None])
    assert jt.core.backend_fallback_count() == initial
