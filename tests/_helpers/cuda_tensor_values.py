"""Host snapshots that assert the original tensor ran on the expected CUDA device."""


def torch_bfloat16_cuda_values(value):
    """Copy a CUDA:0 BF16 tensor after asserting its actual device storage."""
    import torch

    assert value.dtype == torch.bfloat16 and str(value.device) == 'cuda:0'
    value.sync()
    assert value.location() == 'device'
    return value.detach().float().cpu().numpy().copy()
