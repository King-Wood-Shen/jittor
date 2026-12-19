"""A host-loaded AdamW checkpoint must resume on the parameter device."""
import numpy as np
import pytest
import torch


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_adamw_host_moments_follow_cuda_parameter(dtype):
    def resume(source):
        parameter = torch.nn.Parameter(torch.tensor(
            [1., 2., 3., 4., 5.], device="cuda", dtype=dtype))
        optimizer = torch.optim.AdamW([parameter], lr=0.1)
        saved = optimizer.state_dict()
        saved["state"][0] = {
            "step": torch.tensor(200., device="cpu"),
            "exp_avg": torch.full((5,), 0.125, device=source, dtype=dtype),
            "exp_avg_sq": torch.full((5,), 0.25, device=source, dtype=dtype),
        }
        optimizer.load_state_dict(saved)
        restored = optimizer.state_dict()["state"][0]
        for key, value in (("exp_avg", 0.125), ("exp_avg_sq", 0.25)):
            assert restored[key].device == parameter.device
            assert restored[key].dtype == dtype
            np.testing.assert_array_equal(restored[key].float().cpu().numpy(), np.full(5, value))
        assert restored["step"].item() == 200
        parameter.grad = torch.full((5,), 0.5, device="cuda", dtype=dtype)
        optimizer.step()
        assert optimizer.state_dict()["state"][0]["step"].item() == 201
        assert saved["state"][0]["exp_avg"].device.type == source
        if source == "cpu":
            # A cross-device copy leaves the original host state untouched.
            np.testing.assert_array_equal(
                saved["state"][0]["exp_avg"].float().cpu().numpy(), np.full(5, 0.125))
        return parameter.detach().float().cpu().numpy()

    host = resume("cpu")
    np.testing.assert_array_equal(host, resume("cuda"))
    assert host[0] < 1.0
