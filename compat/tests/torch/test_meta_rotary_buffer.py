"""RoPE construction must not read storage before the checkpoint is loaded."""

import torch


def test_detached_rotary_buffer_on_meta():
    with torch.device("meta"):
        steps = torch.arange(0, 128, 2, dtype=torch.int64).to(dtype=torch.float32)
        fractions = steps / 128
        powers = 1_000_000.0 ** fractions
        frequencies = 1.0 / powers
        original = frequencies.clone()
    assert original is not frequencies
    for tensor in (steps, fractions, powers, frequencies, original):
        assert tensor.shape == (64,)
        assert tensor.dtype == torch.float32
        assert tensor.device.type == "meta" and tensor.is_meta
        assert not tensor.requires_grad
