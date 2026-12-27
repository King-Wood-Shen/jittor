"""Check the reentrant activation-checkpoint helpers used by external functions."""
import pytest
import torch
import torch.utils.checkpoint as checkpoint


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_checkpoint_detach_and_device_state():
    x = torch.ones(4, device="cuda", requires_grad=True)
    values = checkpoint.detach_variable((2 * x, None, 42))
    y, none, n = values
    assert y.requires_grad and y.is_cuda and none is None and n == 42
    y.sum().backward()
    assert x.grad is None and y.grad is not None
    assert checkpoint._infer_device_type({"states": [x]}) == "cuda"
    assert checkpoint._get_device_module("cuda") is torch.cuda
    with torch.autocast("cuda", dtype=torch.float16):
        cuda, cpu = checkpoint._get_autocast_kwargs("cuda")
        assert cuda["enabled"] and cuda["dtype"] == torch.float16
        assert cpu["enabled"] == torch.is_autocast_enabled("cpu")
    with pytest.warns(UserWarning, match="requires_grad"):
        checkpoint.check_backward_validity((x.detach(),))
    checkpoint.check_backward_validity((x,))
