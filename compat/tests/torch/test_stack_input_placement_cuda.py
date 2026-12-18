def test_stack_input_placement_cuda():
    import jittor as jt
    import numpy as np
    import torch
    from jittor.compat.torch.frontend import tensor_frontend

    assert torch.cuda.is_available()
    for src, other in (("cpu", "cuda"), ("cuda", "cpu")):
        grid = torch.arange(24, device=src)
        ambient = torch.ones(1, device=other)
        with tensor_frontend(torch.Tensor, like=ambient, default_placement=False):
            original = jt.core._current_tensor_placement()
            t = grid[:1].view(-1, 1).expand(-1, 576).flatten()
            h = grid.view(1, -1, 1).expand(1, -1, 24).flatten()
            w = grid.view(1, 1, -1).expand(1, 24, -1).flatten()
            indices = torch.stack([t, h, w])
            assert indices.device == grid.device
            assert jt.core._current_tensor_placement() == original
            np.testing.assert_array_equal(indices.cpu().numpy(), np.indices((1, 24, 24)).reshape(3, 576))
