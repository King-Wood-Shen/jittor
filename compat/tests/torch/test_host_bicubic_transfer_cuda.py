"""Host bicubic preprocessing followed by a device transfer."""
import numpy as np
import pytest
import torch


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_host_bicubic_weights_before_cuda_transfer():
    basis = torch.eye(11, device="cpu").reshape(1, 11, 1, 11).expand(1, 11, 2, 11).contiguous()
    output = torch.nn.functional.interpolate(
        basis, size=(2, 7), mode="bicubic", align_corners=False, antialias=True)
    assert output.device.type == "cpu"
    sent = output.cuda()
    assert sent.is_cuda
    np.testing.assert_array_equal(
        sent.cpu().numpy()[0, :4, 0, 1],
        np.array([-0.038028203, 0.31220663, 0.6126762, 0.15915498], dtype=np.float32))
