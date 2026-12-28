"""Compare the BF16 masked attention kernel to saved CUDA reference arrays."""
import argparse
from pathlib import Path

import numpy as np
import jittor as jt
import torch

from short_mask import apply_kernel


def run(inputs, expected):
    assert issubclass(torch.Tensor, jt.Var)
    assert torch.cuda.device_count() == 1
    before = jt.core.backend_fallback_count()
    with np.load(inputs, allow_pickle=False) as source, np.load(expected, allow_pickle=False) as target:
        indices = sorted({int(k[:-2]) for k in target.files if k.endswith("dq")})
        assert indices
        for index in indices:
            prefix = str(index)
            shape = source[prefix + "q"].shape
            batch, heads, length, width = shape
            assert heads == 14 and width == 64 and length <= 256
            flat = (batch * heads, length, width)

            def tensor(key):
                arr = source[prefix + key]
                assert arr.shape == shape and np.isfinite(arr).all()
                return torch.tensor(arr, device="cuda", dtype=torch.bfloat16).reshape(flat).contiguous()

            q, k, v, y = map(tensor, ("q", "k", "v", "y"))
            dy = tensor("ydy") if prefix + "ydy" in source else torch.tensor(
                np.roll(source[prefix + "q"], 1, axis=-1), device="cuda",
                dtype=torch.bfloat16).reshape(flat).contiguous()
            mask = torch.tensor(source[prefix + "mask"], device="cuda", dtype=torch.uint8)
            mask = mask.expand(batch, heads, length, length).contiguous().reshape(batch * heads, length, length)
            grads = apply_kernel(q, k, v, mask, y, dy)
            for name, value in zip(("dq", "dk", "dv"), grads):
                actual = value.float().cpu().numpy().reshape(shape)
                ref = target[prefix + name]
                assert ref.shape == actual.shape and np.isfinite(ref).all()
                np.testing.assert_array_equal(actual, ref)
    assert jt.core.backend_fallback_count() == before


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("expected", type=Path)
    args = parser.parse_args()
    jt.flags.use_cuda = 1
    run(args.inputs, args.expected)
