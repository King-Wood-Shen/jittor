"""CUDA inference kernels for multi-head RMS normalization."""
from jittor._core.dtypes import dtype_name as _jittor_dtype_name

import math

import jittor as jt
from jittor._runtime.core_api import _output_requires_grad, _stop_grad_outputs
from jittor._runtime.dispatch import native_rule, optional_kernel

from ._inference import cached_source


_autocast_probe = None


def _autocast_enabled():
    # Resolved once: the attribute lookup showed up in a decode profile at
    # thousands of calls per step, in front of a one-microsecond kernel.
    global _autocast_probe
    if _autocast_probe is None:
        _autocast_probe = getattr(jt, "is_autocast_enabled", None) or False
    probe = _autocast_probe
    if not callable(probe):
        return False
    try:
        return bool(probe())
    except Exception:
        return True


def _rms_norm_contract(x, gamma, epsilon, residual=None):
    if not isinstance(x, jt.Var) or not isinstance(gamma, jt.Var):
        return None
    if residual is not None and not isinstance(residual, jt.Var):
        return None
    if _output_requires_grad(x, gamma, residual):
        return None
    try:
        if _autocast_enabled():
            return None
        x_shape = tuple(int(size) for size in x.shape)
        gamma_shape = tuple(int(size) for size in gamma.shape)
        epsilon_value = float(epsilon)
    except Exception:
        return None
    if not x_shape or any(size <= 0 for size in x_shape):
        return None
    hidden_size = x_shape[-1]
    if hidden_size > 4096 or gamma_shape != (hidden_size,):
        return None
    if residual is not None and tuple(int(size) for size in residual.shape) != x_shape:
        return None
    if _jittor_dtype_name(x.dtype) not in ("float16", "bfloat16", "float32"):
        return None
    if residual is not None and _jittor_dtype_name(residual.dtype) != _jittor_dtype_name(x.dtype):
        return None
    if _jittor_dtype_name(gamma.dtype) not in ("float16", "bfloat16", "float32"):
        return None
    if not math.isfinite(epsilon_value) or epsilon_value <= 0:
        return None

    threads = 32
    while threads < min(hidden_size, 1024):
        threads *= 2
    return hidden_size, threads, threads // 32, epsilon_value


_RMS_NORM_SOURCE = r"""
    __device__ __forceinline__ float warp_sum(float value) {
        for (int offset = 16; offset > 0; offset >>= 1)
            value += __shfl_down_sync(0xffffffff, value, offset);
        return value;
    }
    __global__ static void rms_norm(
            const in0_type* x, const in1_type* gamma, out0_type* y) {
        int row = blockIdx.x;
        int tid = threadIdx.x;
        int lane = tid & 31;
        int warp = tid >> 5;
        __shared__ float warp_buf[%(warps)d];
        __shared__ float inverse_rms;
        float sum = 0.0f;
        for (int dim = tid; dim < %(hidden_size)d; dim += blockDim.x) {
            float value = static_cast<float>(x[row * %(hidden_size)d + dim]);
            sum += value * value;
        }
        sum = warp_sum(sum);
        if (lane == 0) warp_buf[warp] = sum;
        __syncthreads();
        if (warp == 0) {
            float total = lane < %(warps)d ? warp_buf[lane] : 0.0f;
            total = warp_sum(total);
            if (lane == 0)
                inverse_rms = rsqrtf(total / %(hidden_size)d.0f + %(epsilon).9gf);
        }
        __syncthreads();
        for (int dim = tid; dim < %(hidden_size)d; dim += blockDim.x) {
            int index = row * %(hidden_size)d + dim;
            // As ATen and HF's RMSNorm: the normalized value is rounded to the
            // output type before the weight multiplies it -- one bf16/fp16
            // quantum of difference otherwise.
            out0_type normalized = out0_type(static_cast<float>(x[index]) * inverse_rms);
            y[index] = out0_type(static_cast<float>(normalized)
                                 * static_cast<float>(gamma[dim]));
        }
    }
    int rows = in0->num / %(hidden_size)d;
    rms_norm<<<rows, %(threads)d>>>(in0_p, in1_p, out0_p);
    CHECK(0 == cudaGetLastError());
    """



# Contiguous FP32 mean's vector-four reduction order (PyTorch 2.11
# aten/native/cuda/Reduce.cuh). The inputs are BF16, but squaring and every
# accumulation are FP32. Rows share a block; they never share a reduction.
# The four-argument source factory is also used by the native Module shortcut:
# choose row-dependent launch dimensions in CUDA host code, not its source key.
# CodeOp lifts leading device functions only: keep preprocessor guards inside
# the function and use the type support already provided by common headers.
_BF16_RMS_NORM_SOURCE = r"""
    __global__ static void rms_norm_bf16_ordered(
            const in0_type* x, const in1_type* gamma, out0_type* y, int rows) {
    #if !defined(IS_ROCM) && !defined(IS_COREX)
        const int lane = threadIdx.x;
        const int row = blockIdx.x * blockDim.y + threadIdx.y;
        const int address = threadIdx.y * blockDim.x + lane;
        __shared__ float partial[512];
        __shared__ float inverse[512];
        float sums[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (row < rows) {
            for (int column = 4 * lane; column < %(hidden_size)d;
                    column += 4 * blockDim.x) {
                #pragma unroll
                for (int item = 0; item < 4; ++item) {
                    float value = static_cast<float>(
                        x[row * %(hidden_size)d + column + item]);
                    // Keep square and addition separate, like the original
                    // materialized FP32 square then mean; no FMA contraction.
                    sums[item] = __fadd_rn(sums[item], __fmul_rn(value, value));
                }
            }
        }
        float total = __fadd_rn(__fadd_rn(__fadd_rn(
            sums[0], sums[1]), sums[2]), sums[3]);
        partial[address] = total;
        for (int offset = blockDim.x / 2; offset >= 32; offset >>= 1) {
            __syncthreads();
            if (lane < offset) {
                total = __fadd_rn(total, partial[address + offset]);
                partial[address] = total;
            }
        }
        __syncthreads();
        if (lane < 32) {
            for (int offset = 16; offset > 0; offset >>= 1)
                total = __fadd_rn(total, __shfl_down_sync(0xffffffff, total, offset));
            if (lane == 0) {
                float mean = __fmul_rn(total, 1.0f / %(hidden_size)d.0f);
                inverse[threadIdx.y] = rsqrtf(__fadd_rn(mean, %(epsilon).9gf));
            }
        }
        __syncthreads();
        if (row < rows) {
            for (int column = lane; column < %(hidden_size)d; column += blockDim.x) {
                int index = row * %(hidden_size)d + column;
                out0_type normalized = out0_type(__fmul_rn(
                    static_cast<float>(x[index]), inverse[threadIdx.y]));
                y[index] = out0_type(__fmul_rn(static_cast<float>(normalized),
                                             static_cast<float>(gamma[column])));
            }
        }
    #endif
    }
    """

_ORDERED_RMS_LAUNCH = r"""
    int rows = in0->num / %(hidden_size)d;
    #if !defined(IS_ROCM) && !defined(IS_COREX)
    if (std::is_same<in0_type, bfloat16>::value
            && %(hidden_size)d >= 128 && %(hidden_size)d %% 4 == 0) {
        // Pin the continuous F32 mean's block geometry while deriving it from
        // this call's actual row count, including a single-token decode.
        int columns = %(hidden_size)d / 4;
        int column_power = 1, row_power = 1;
        while (column_power < 512 && column_power * 2 <= columns) column_power *= 2;
        while (row_power < 512 && row_power * 2 <= rows) row_power *= 2;
        int width = column_power < 32 ? column_power : 32;
        int height = row_power < 512 / width ? row_power : 512 / width;
        width = column_power < 512 / height ? column_power : 512 / height;
        rms_norm_bf16_ordered<<<(rows + height - 1) / height, dim3(width, height)>>>(
            in0_p, in1_p, out0_p, rows);
    } else
    #endif
    {
        rms_norm<<<rows, %(threads)d>>>(in0_p, in1_p, out0_p);
    }
    CHECK(0 == cudaGetLastError());
    """

# Leave the legacy kernel and its numerical expressions intact for FP16/FP32
# and non-vectorizable BF16. The output dtype selects the BF16-only branch.
_RMS_NORM_CUDA_SOURCE = _BF16_RMS_NORM_SOURCE + _RMS_NORM_SOURCE.replace(
    r"""    int rows = in0->num / %(hidden_size)d;
    rms_norm<<<rows, %(threads)d>>>(in0_p, in1_p, out0_p);
    CHECK(0 == cudaGetLastError());
    """, _ORDERED_RMS_LAUNCH)


_RMS_CUDA_BUILD = bool(getattr(jt.compiler, "is_cuda", False))


def _rms_norm_inference_layout_supported(x, gamma):
    return (not _RMS_CUDA_BUILD or _jittor_dtype_name(x.dtype) != "bfloat16"
            or (x._storage_is_contiguous() and gamma._storage_is_contiguous()))


def _rms_norm_source(hidden_size, threads, warps, epsilon_value):
    """The CUDA source of the kernel below for one contract.

    Also what the native module call (`src/bindings/pyjt/py_module_call.cc`)
    builds the same operator from, so the two cannot drift apart.
    """
    return cached_source(_RMS_NORM_CUDA_SOURCE, {
        "epsilon": epsilon_value,
        "hidden_size": hidden_size,
        "threads": threads,
        "warps": warps,
    })


@native_rule("rms_norm_inference")
def _rms_norm_supported(x, gamma, epsilon=1e-6):
    return (_rms_norm_contract(x, gamma, epsilon) is not None
            and _rms_norm_inference_layout_supported(x, gamma))


@optional_kernel("nn.rms_norm.inference", ("cuda", "rocm_legacy", "corex_legacy"),
                 supports=_rms_norm_supported)
def _rms_norm_cuda(x, gamma, epsilon=1e-6):
    """Inference-only fused CUDA RMSNorm, or ``None`` when unsupported."""
    contract = _rms_norm_contract(x, gamma, epsilon)
    if contract is None or not _rms_norm_inference_layout_supported(x, gamma):
        return None
    hidden_size, threads, warps, epsilon_value = contract
    cuda_src = _rms_norm_source(hidden_size, threads, warps, epsilon_value)
    return _stop_grad_outputs(
        jt.code(x.shape, x.dtype, [x, gamma], cuda_src=cuda_src))


def _add_rms_norm_supported(x, residual, gamma, epsilon=1e-6):
    return _rms_norm_contract(x, gamma, epsilon, residual=residual) is not None


@optional_kernel("nn.add_rms_norm.inference", ("cuda", "rocm_legacy", "corex_legacy"),
                 supports=_add_rms_norm_supported)
def _fused_add_rms_norm_cuda(x, residual, gamma, epsilon=1e-6):
    """Inference-only fused residual add and CUDA RMSNorm."""
    contract = _rms_norm_contract(x, gamma, epsilon, residual=residual)
    if contract is None:
        return None
    hidden_size, threads, warps, epsilon_value = contract
    cuda_src = cached_source(r"""
    __device__ __forceinline__ float warp_sum(float value) {
        for (int offset = 16; offset > 0; offset >>= 1)
            value += __shfl_down_sync(0xffffffff, value, offset);
        return value;
    }
    __global__ static void fused_add_rms_norm(
            const in0_type* x, const in1_type* residual,
            const in2_type* gamma, out0_type* y, out1_type* residual_out) {
        int row = blockIdx.x;
        int tid = threadIdx.x;
        int lane = tid & 31;
        int warp = tid >> 5;
        __shared__ float warp_buf[%(warps)d];
        __shared__ float inverse_rms;
        float sum = 0.0f;
        for (int dim = tid; dim < %(hidden_size)d; dim += blockDim.x) {
            int index = row * %(hidden_size)d + dim;
            // The residual sum in the input's type, as `x + residual` is.
            float value = static_cast<float>(out1_type(static_cast<float>(x[index])
                                                       + static_cast<float>(residual[index])));
            sum += value * value;
        }
        sum = warp_sum(sum);
        if (lane == 0) warp_buf[warp] = sum;
        __syncthreads();
        if (warp == 0) {
            float total = lane < %(warps)d ? warp_buf[lane] : 0.0f;
            total = warp_sum(total);
            if (lane == 0)
                inverse_rms = rsqrtf(total / %(hidden_size)d.0f + %(epsilon).9gf);
        }
        __syncthreads();
        for (int dim = tid; dim < %(hidden_size)d; dim += blockDim.x) {
            int index = row * %(hidden_size)d + dim;
            float value = static_cast<float>(out1_type(static_cast<float>(x[index])
                                                       + static_cast<float>(residual[index])));
            residual_out[index] = out1_type(value);
            out0_type normalized = out0_type(value * inverse_rms);
            y[index] = out0_type(static_cast<float>(normalized)
                                 * static_cast<float>(gamma[dim]));
        }
    }
    int rows = in0->num / %(hidden_size)d;
    fused_add_rms_norm<<<rows, %(threads)d>>>(
        in0_p, in1_p, in2_p, out0_p, out1_p);
    CHECK(0 == cudaGetLastError());
    """, {
        "epsilon": epsilon_value,
        "hidden_size": hidden_size,
        "threads": threads,
        "warps": warps,
    })
    return _stop_grad_outputs(jt.code(
        [x.shape, x.shape], [x.dtype, x.dtype], [x, residual, gamma],
        cuda_src=cuda_src,
    ))


def _multihead_rms_norm_contract(x, gamma, scale=None, min_norm=1e-12):
    if not isinstance(x, jt.Var) or not isinstance(gamma, jt.Var):
        return None
    if _output_requires_grad(x, gamma):
        return None
    if _autocast_enabled():
        return None
    if _jittor_dtype_name(x.dtype) != "bfloat16" or _jittor_dtype_name(gamma.dtype) != "float32":
        return None

    try:
        x_shape = tuple(int(size) for size in x.shape)
        gamma_shape = tuple(int(size) for size in gamma.shape)
        scale_value = math.sqrt(float(x_shape[-1])) if scale is None else float(scale)
        min_norm_value = float(min_norm)
    except Exception:
        return None
    if len(x_shape) < 2:
        return None
    num_heads, head_dim = x_shape[-2:]
    if (
        num_heads <= 0
        or head_dim <= 0
        or head_dim > 4096
        or gamma_shape != (num_heads, head_dim)
        or any(size <= 0 for size in x_shape[:-2])
    ):
        return None
    if not math.isfinite(scale_value) or not math.isfinite(min_norm_value) or min_norm_value <= 0:
        return None
    return num_heads, head_dim, scale_value, min_norm_value


def _multihead_rms_norm_supported(x, gamma, scale=None, min_norm=1e-12):
    return _multihead_rms_norm_contract(x, gamma, scale, min_norm) is not None


@optional_kernel("nn.multihead_rms_norm.inference", ("cuda", "rocm_legacy", "corex_legacy"),
                 supports=_multihead_rms_norm_supported)
def multihead_rms_norm_cuda(x, gamma, scale=None, min_norm=1e-12):
    """Fused inference normalization for matching (..., heads, dim) / (heads, dim).

    The default scale is sqrt(head_dim); unsupported contracts return None.
    """
    num_heads, head_dim, scale_value, min_norm_value = _multihead_rms_norm_contract(
        x, gamma, scale, min_norm)

    if head_dim <= 256:
        rows_per_block = 8
        cuda_src = cached_source(r"""
        __device__ __forceinline__ float warp_sum(float value) {
            for (int offset = 16; offset > 0; offset >>= 1)
                value += __shfl_down_sync(0xffffffff, value, offset);
            return value;
        }
        __global__ static void multihead_rms_norm(
                const in0_type* x, const in1_type* gamma, out0_type* y,
                int rows) {
            int warp = threadIdx.x >> 5;
            int lane = threadIdx.x & 31;
            int row = blockIdx.x * %(rows_per_block)d + warp;
            if (row >= rows) return;

            float sum = 0.0f;
            for (int dim = lane; dim < %(head_dim)d; dim += 32) {
                float value = static_cast<float>(
                    x[row * %(head_dim)d + dim]);
                sum += value * value;
            }
            sum = warp_sum(sum);
            float denominator = sqrtf(
                __shfl_sync(0xffffffff, sum, 0));
            if (denominator < %(min_norm).9g)
                denominator = %(min_norm).9g;
            float factor = %(scale).9g / denominator;

            int head = row %% %(num_heads)d;
            for (int dim = lane; dim < %(head_dim)d; dim += 32) {
                int index = row * %(head_dim)d + dim;
                float value = static_cast<float>(x[index]);
                float weight = static_cast<float>(
                    gamma[head * %(head_dim)d + dim]);
                y[index] = out0_type(value * weight * factor);
            }
        }
        int rows = in0->num / %(head_dim)d;
        multihead_rms_norm<<<
            (rows + %(rows_per_block)d - 1) / %(rows_per_block)d, 256>>>(
                in0_p, in1_p, out0_p, rows);
        CHECK(0 == cudaGetLastError());
        """, {
            "head_dim": head_dim,
            "min_norm": min_norm_value,
            "num_heads": num_heads,
            "rows_per_block": rows_per_block,
            "scale": scale_value,
        })
        return _stop_grad_outputs(
            jt.code(x.shape, x.dtype, [x, gamma], cuda_src=cuda_src))

    threads = 32
    while threads < min(head_dim, 1024):
        threads *= 2
    warps = threads // 32
    cuda_src = r"""
    __device__ __forceinline__ float warp_sum(float value) {
        for (int offset = 16; offset > 0; offset >>= 1)
            value += __shfl_down_sync(0xffffffff, value, offset);
        return value;
    })
    __global__ static void multihead_rms_norm(
            const in0_type* x, const in1_type* gamma, out0_type* y) {
        int row = blockIdx.x;
        int tid = threadIdx.x;
        int lane = tid & 31;
        int warp = tid >> 5;
        __shared__ float warp_buf[%(warps)d];
        __shared__ float denominator;
        float sum = 0.0f;
        for (int dim = tid; dim < %(head_dim)d; dim += blockDim.x) {
            float value = static_cast<float>(x[row * %(head_dim)d + dim]);
            sum += value * value;
        }
        sum = warp_sum(sum);
        if (lane == 0) warp_buf[warp] = sum;
        __syncthreads();
        if (warp == 0) {
            float total = lane < %(warps)d ? warp_buf[lane] : 0.0f;
            total = warp_sum(total);
            if (lane == 0) {
                denominator = sqrtf(total);
                if (denominator < %(min_norm).9g) denominator = %(min_norm).9g;
            }
        }
        __syncthreads();
        int head = row %% %(num_heads)d;
        for (int dim = tid; dim < %(head_dim)d; dim += blockDim.x) {
            float value = static_cast<float>(x[row * %(head_dim)d + dim]);
            float weight = static_cast<float>(
                gamma[head * %(head_dim)d + dim]);
            y[row * %(head_dim)d + dim] = out0_type(
                value / denominator * weight * %(scale).9g);
        }
    }
    int rows = in0->num / %(head_dim)d;
    multihead_rms_norm<<<rows, %(threads)d>>>(in0_p, in1_p, out0_p);
    CHECK(0 == cudaGetLastError());
    """ % {
        "warps": warps,
        "head_dim": head_dim,
        "min_norm": min_norm_value,
        "num_heads": num_heads,
        "scale": scale_value,
        "threads": threads,
    }
    return _stop_grad_outputs(
        jt.code(x.shape, x.dtype, [x, gamma], cuda_src=cuda_src))


__all__ = ["multihead_rms_norm_cuda"]


def _aimv2_patch_mean(square):
    """FP32 mean for the transposed 1024-channel AIMv2 patch projection.

    The reference reduces a strided channel axis. Keep its arithmetic order
    even after the frontend materializes the transposed tensor. Each row uses
    16 groups of 4 lanes, with 4 independent accumulators per lane.
    """
    if int(square.shape[-1]) != 1024 or _jittor_dtype_name(square.dtype) != "float32":
        raise ValueError("Expected 1024 FP32 squared channels")
    return jt.code(tuple(square.shape[:-1]) + (1,), "float32", [square.contiguous()],
                   cuda_src=r"""
    __global__ static void patch_mean(const float* x, float* y) {
        const int t = threadIdx.x;
        const float* row = x + 1024LL * blockIdx.x;
        float sum[4] = {};
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            #pragma unroll
            for (int j = 0; j < 4; ++j)
                sum[j] = __fadd_rn(sum[j], row[256*i + 64*j + t]);
        }
        float s = __fadd_rn(__fadd_rn(__fadd_rn(sum[0], sum[1]), sum[2]), sum[3]);
        s = __fadd_rn(s, __shfl_down_sync(0xffffffffu, s, 2, 4));
        s = __fadd_rn(s, __shfl_down_sync(0xffffffffu, s, 1, 4));
        __shared__ float partial[16];
        if (t % 4 == 0) partial[t / 4] = s;
        __syncthreads();
        if (t < 4) {
            float v = partial[t];
            for (int i = 4; i < 16; i += 4) v = __fadd_rn(v, partial[i+t]);
            v = __fadd_rn(v, __shfl_down_sync(15u, v, 2, 4));
            v = __fadd_rn(v, __shfl_down_sync(15u, v, 1, 4));
            if (t == 0) y[blockIdx.x] = v * (1.0f / 1024);
        }
    }
    patch_mean<<<in0->num / 1024, 64>>>(in0_p, out0_p);
    CHECK(cudaGetLastError() == cudaSuccess);
    """)
