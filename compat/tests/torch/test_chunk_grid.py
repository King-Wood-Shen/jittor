import torch


def test_single_column_chunks_preserve_device():
    for device in ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",):
        x = torch.arange(12, device=device).reshape(6, 2)
        for count in (2, 3):
            a, b = x.chunk(count, -1)
            assert a.device == b.device == x.device
            assert tuple(a.shape) == tuple(b.shape) == (6, 1)
            assert a[:, 0].tolist() == list(range(0, 12, 2))
            assert b[:, 0].tolist() == list(range(1, 12, 2))
