"""CUDA extension view semantics used by grouped-query attention."""
from functools import lru_cache

import pytest
import torch

_SOURCE = r"""
#include <torch/extension.h>

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, std::vector<int64_t>>
permute_batch(at::Tensor input) {
    auto swap = input.transpose(1, -2);
    auto back = swap.transpose(-2, 1);
    auto split = swap.reshape({2, 7, 4, 2, -1});
    auto flat = swap.reshape({-1, 4, 128});
    auto dense = swap.contiguous();
    std::vector<int64_t> info = {
        swap.stride(0), swap.stride(1), swap.stride(2), swap.stride(3),
        swap.is_contiguous(), swap.data_ptr() == input.data_ptr(),
        back.data_ptr() == input.data_ptr(), split.data_ptr() == input.data_ptr(),
        flat.data_ptr() == input.data_ptr(), dense.is_contiguous(),
        input.contiguous().data_ptr() == input.data_ptr()};
    return {back, flat, dense, swap.transpose(1, 1).contiguous(), info};
}
at::Tensor swap_outer(at::Tensor input, int64_t d) {
    return input.transpose(0, d).contiguous();
}
"""


@lru_cache(None)
def extension():
    from torch.utils.cpp_extension import load_inline
    return load_inline('jittor_cuda_transpose_contract', cpp_sources=_SOURCE,
                       functions=['permute_batch', 'swap_outer'], with_cuda=True,
                       extra_cflags=['-std=c++17'], verbose=False)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')
def test_gqa_aliases_and_flatten():
    x = torch.arange(2 * 4 * 7 * 128, dtype=torch.float32, device='cuda').reshape(2, 4, 7, 128)
    back, flat, dense, same, layout = extension().permute_batch(x)
    assert list(layout) == [3584, 128, 896, 1, 0, 1, 1, 1, 0, 1, 1]
    assert flat.device.type == dense.device.type == 'cuda'
    assert tuple(flat.shape) == (14, 4, 128)
    assert tuple(dense.shape) == (2, 7, 4, 128)
    expected = [[list(range(((b * 4 + h) * 7 + g) * 128,
                            ((b * 4 + h) * 7 + g + 1) * 128))
                 for h in range(4)] for b in range(2) for g in range(7)]
    assert flat.tolist() == expected
    assert dense.reshape(-1, 4, 128).tolist() == expected
    assert same.tolist() == dense.tolist() and back.tolist() == x.tolist()


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')
def test_transpose_bounds_and_zero_extent():
    x = torch.empty((2, 0, 3), device='cuda')
    assert tuple(extension().swap_outer(x, -1).shape) == (3, 0, 2)
    for dim in (-4, 3):
        with pytest.raises((IndexError, RuntimeError), match='out of range'):
            extension().swap_outer(x, dim)
