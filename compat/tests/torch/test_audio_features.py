"""Tensor contracts for the audio frontend."""
def test_audio_features():
    import torch
    from torchaudio import functional as F

    weights = F.melscale_fbanks(257, 0.0, 8000.0, 64, 16000).cuda()
    assert tuple(weights.shape) == (257, 64)
    assert 0 <= weights.min().item() <= weights.max().item() <= 1
    x = torch.tensor([[[[1., 1e-8]]], [[[1e-2, 1e-8]]]], device="cuda")
    db = F.amplitude_to_DB(x, 10, 1e-10, 0, top_db=30)
    assert (db - torch.tensor([[[[0., -30.]]], [[[-20., -50.]]]], device="cuda")).abs().max().item() < 1e-4
