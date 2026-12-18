def test_row_assignment_cuda():
    import numpy as np
    import torch

    assert torch.cuda.is_available()
    rows = torch.zeros((4, 64), device="cuda", dtype=torch.bfloat16)
    token = torch.arange(64, device="cuda").to(torch.bfloat16).unsqueeze(0)
    rows[0] = token
    rows[-1] = token.unsqueeze(0)
    expected = np.zeros((4, 64), dtype=np.float32)
    expected[[0, -1]] = np.arange(64)
    np.testing.assert_array_equal(rows.float().cpu().numpy(), expected)
    assert tuple(token.shape) == (1, 64)
    assert rows.device == token.device
