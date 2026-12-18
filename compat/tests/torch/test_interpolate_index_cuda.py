def test_interpolate_index_cuda():
    import torch
    import torch.nn.functional as F
    import numpy as np
    import pytest

    assert torch.cuda.is_available()
    x = torch.arange(24, device="cuda", dtype=torch.float32).reshape(1, 2, 3, 4)
    kw = dict(mode="bilinear", align_corners=False)
    expected = F.interpolate(x, size=(5, 6), **kw)
    for device in ("cpu", "cuda"):
        h, w = torch.tensor([5, 6], device=device)
        result = F.interpolate(x, size=(h, w), **kw)
        assert result.device == x.device
        np.testing.assert_array_equal(result.cpu().numpy(), expected.cpu().numpy())
        with pytest.raises(TypeError):
            F.interpolate(x, size=(h.float(), w), **kw)
