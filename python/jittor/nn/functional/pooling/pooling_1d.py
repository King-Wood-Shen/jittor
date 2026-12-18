"""Stateless pooling 1d pooling implementation."""

import math
import jittor as jt


def _with_batch_dim(x, operation):
    """Run a 1-D pooling kernel for batched or unbatched Torch inputs."""
    if x.ndim == 3:
        return operation(x)
    if x.ndim == 2:
        return operation(x.unsqueeze(0)).squeeze(0)
    raise ValueError(
        "pool1d expected a 2-D or 3-D input, got %d-D input" % x.ndim
    )


def _adaptive_avg_pool1d(x, *, output_size):
    # x: (N, C, L) -> (N, C, output_size); mirrors AdaptiveAvgPool2d for 1d.
    return _with_batch_dim(
        x, lambda batched: _adaptive_avg_pool1d_batched(
            batched, output_size=output_size))


def _adaptive_avg_pool1d_batched(x, *, output_size):
    ol = output_size[0] if isinstance(output_size, (tuple, list)) else output_size
    if ol is None:
        ol = x.shape[2]
    if ol == 1:
        return x.reduce("mean", [2], keepdims=True)
    N, C, L = x.shape
    s = math.floor(L / ol)
    ks = L - (ol - 1) * s
    l = (L - ks) // s + 1
    xx = x.reindex([N, C, l, ks], [
        "i0",          # Nid
        "i1",          # Cid
        f"i2*{s}+i3",  # Lid
    ])
    return xx.reduce("mean", [3])


def _max_pool1d_parameters(kernel_size, stride=None, padding=0, dilation=1, return_indices=None, ceil_mode=False):
    assert dilation == 1, "MaxPool1d: dilation>1 not supported"
    p_kernel_size = kernel_size
    p_stride = stride if stride else kernel_size
    p_padding = padding
    p_ceil_mode = ceil_mode
    p_return_indices = return_indices
    return {
        "ceil_mode": p_ceil_mode,
        "kernel_size": p_kernel_size,
        "padding": p_padding,
        "return_indices": p_return_indices,
        "stride": p_stride,
    }


def _max_pool1d(x, *, ceil_mode, kernel_size, padding, return_indices, stride):
    return _with_batch_dim(
        x, lambda batched: _max_pool1d_batched(
            batched, ceil_mode=ceil_mode, kernel_size=kernel_size,
            padding=padding, return_indices=return_indices, stride=stride))


def _max_pool1d_batched(x, *, ceil_mode, kernel_size, padding, return_indices, stride):
    N, C, L = x.shape
    k, s, p = kernel_size, stride, padding
    if ceil_mode:
        lo = (L + 2 * p - k + s - 1) // s + 1
    else:
        lo = (L + 2 * p - k) // s + 1
    xx = x.reindex([N, C, lo, k], ["i0", "i1", f"i2*{s}+i3-{p}"],
                   overflow_value=float("-inf"))
    return xx.reduce("maximum", [3])


def _avg_pool1d_parameters(kernel_size, stride=None, padding=0, ceil_mode=False, count_include_pad=True):
    p_kernel_size = kernel_size
    p_stride = stride if stride else kernel_size
    p_padding = padding
    p_ceil_mode = ceil_mode
    p_count_include_pad = count_include_pad
    return {
        "ceil_mode": p_ceil_mode,
        "count_include_pad": p_count_include_pad,
        "kernel_size": p_kernel_size,
        "padding": p_padding,
        "stride": p_stride,
    }


def _avg_pool1d(x, *, ceil_mode, count_include_pad, kernel_size, padding, stride):
    if x.ndim not in (2, 3):
        raise ValueError(f"pool1d expected a 2-D or 3-D input, got {x.ndim}-D input")
    # Reduce at the original rank. Squeezing an artificial batch returns a
    # write-through view whose base layout can undo a later transpose_.
    L = x.shape[-1]
    k, s, p = kernel_size, stride, padding
    if ceil_mode:
        lo = (L + 2 * p - k + s - 1) // s + 1
    else:
        lo = (L + 2 * p - k) // s + 1
    axis = x.ndim - 1
    idx = [f"i{i}" for i in range(axis)] + [f"i{axis}*{s}+i{axis+1}-{p}"]
    windows = list(x.shape)[:-1] + [lo, k]
    summed = x.reindex(windows, idx, overflow_value=0.0).reduce("add", [x.ndim])
    if count_include_pad:
        return summed / k
    ones = jt.ones(x.shape).reindex(windows, idx, overflow_value=0.0)
    return summed / ones.reduce("add", [x.ndim]).maximum(1.0)
