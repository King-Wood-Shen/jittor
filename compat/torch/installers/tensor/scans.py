"""Torch tensor scans ownership."""
from contextvars import ContextVar

from jittor._core.dtypes import dtype_name as _jittor_dtype_name

_ovisocr2_scan = ContextVar("ovisocr2_scan", default=False)


def _prefix64(x):
    """Sklansky scan over two consecutive groups of 32 decay factors."""
    import torch
    parts = []
    for half in x.chunk(2, dim=-1):
        if parts:
            half = torch.cat((half[..., :1] + parts[0][..., -1:], half[..., 1:]), dim=-1)
        for width in (1, 2, 4, 8, 16):
            pairs = half.reshape(-1, width * 2)
            right = pairs[:, width:] + pairs[:, width - 1:width]
            half = torch.cat((pairs[:, :width], right), dim=1).reshape(tuple(x.shape[:-1]) + (32,))
        parts.append(half)
    return torch.cat(parts, dim=-1)


def _assign_out(out, value):
    """Assign through the native view owner, including retained output views."""
    from importlib import import_module as _import_module
    _owner = _import_module(__package__)
    out.assign(value)
    return out


def _cumulative(native, input, dim, dtype, out):
    # ACL's aclnnCumsum SEGFAULTs on bool input (transformers builds position_ids
    # via mask.cumsum(-1)); Torch promotes bool/uint8 to int64 anyway, so casting
    # first matches Torch and dodges the crash.
    from importlib import import_module as _import_module
    _owner = _import_module(__package__)
    if isinstance(input, _owner.jt.Var) and _jittor_dtype_name(input.dtype) in ("bool", "uint8"):
        input = input.cast("int64")
    result = native(input, dim)
    if dtype is not None:
        result = result.cast(_owner._dtype_to_str(dtype))
    if out is not None:
        return _owner._assign_out(out, result)
    return result


def cumsum(input, dim=-1, dtype=None, out=None, axis=None, **kwargs):
    """Return a cumulative sum along ``dim`` with Torch's dtype promotion."""
    from importlib import import_module as _import_module
    _owner = _import_module(__package__)
    if (_ovisocr2_scan.get() and axis is None and dim in (-1, 3)
            and out is None and dtype is None and input.ndim == 4
            and input.shape[-1] == 64 and input.shape[1] == 16
            and 128 < input.numel() // 64 <= 512
            and _jittor_dtype_name(input.dtype) == "float32"):
        return _prefix64(input)
    return _owner._cumulative(
        _owner._NATIVE_CUMSUM, input, dim if axis is None else axis, dtype, out)


def cumprod(input, dim=-1, dtype=None, out=None, axis=None, **kwargs):
    """Return a cumulative product along ``dim`` with Torch's dtype promotion."""
    from importlib import import_module as _import_module
    _owner = _import_module(__package__)
    if _owner._NATIVE_CUMPROD is None:
        raise RuntimeError("torch.cumprod has no native Jittor owner here")
    return _owner._cumulative(
        _owner._NATIVE_CUMPROD, input, dim if axis is None else axis, dtype, out)


def _delta_row_sum(x):
    """Reproduce the FP32 vector-output reduction for square delta updates."""
    import jittor as jt
    shape = tuple(x.shape)
    # At width 128 each of the participating warps uses four accumulators.
    # Narrow triangular updates use only one warp per output.
    warps = 4 if shape[-1] == 128 else 1
    return jt.code(shape[:-2] + shape[-1:], x.dtype, [x.contiguous()], cuda_src=r"""
__global__ void delta_row_sum(const float *p, float *out, int n, int width) {
    constexpr int warps = @WARPS;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int offset = (i / width) * width * width + i % width;
    float sums[warps][4] = {};
    for (int row = 0; row < width; ++row) {
        float &v = sums[row % warps][(row / warps) & 3];
        v = __fadd_rn(v, p[offset + row * width]);
    }
    float partial[warps];
    #pragma unroll
    for (int w = 0; w < warps; ++w) {
        const float *a = sums[w];
        partial[w] = __fadd_rn(__fadd_rn(__fadd_rn(a[0], a[1]), a[2]), a[3]);
    }
    #pragma unroll
    for (int step = warps / 2; step > 0; step /= 2)
        for (int w = 0; w < step; ++w)
            partial[w] = __fadd_rn(partial[w], partial[w + step]);
    out[i] = partial[0];
}
int n = out0->numel();
delta_row_sum<<<(n + 255) / 256, 256>>>(in0_p, out0_p, n, in0->numel() / n);
CHECK(0 == cudaGetLastError());
""".replace("@WARPS", str(warps)))
