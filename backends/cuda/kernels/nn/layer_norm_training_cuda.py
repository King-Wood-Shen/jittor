"""CUDA training fast path for :func:`jittor.nn.layer_norm`."""

from functools import lru_cache
import math
import os

import jittor as jt
from jittor._runtime.core_api import _output_requires_grad
from jittor._runtime.backend_libraries import library_resource
from jittor._runtime.dispatch import dispatch_context, optional_kernel


#: Rows at most this wide, when there are at least this many of them, go a
#: warp each in the forward and the input gradient; see `_warp_kernels`.
_WARP_ROW_LIMIT = 1024
_WARP_ROWS_MIN = 1024

#: Blocks of the fused backward: eight warps each, every warp walking rows.
#: Each leaves a partial row of each parameter gradient.
_FUSED_BLOCKS = 256



def _warp_kernels(hidden, eps, backward):
    """The forward and the input gradient with a warp per row.

    A block per row is mostly idle at these widths and pays its barriers for
    nothing: ViT-B/16's 12608 rows of 768 took 53 us forward and 115 us for
    the input gradient that way, the gradient reading `grad_y`, `x` and the
    weight three times over. Here a lane keeps its values of the row in
    registers and both reductions are shuffles, so each tensor is read once.
    """
    per = -(-hidden // 32)
    allsum = """
    __device__ __forceinline__ float jt_ln_allsum(float v) {
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        return v;
    }
    """
    forward = f"""
    __global__ static void layer_norm_forward_warp(
            const in0_type* x, const in1_type* weight, const in2_type* bias,
            out0_type* y, out1_type* mean, out2_type* rstd, long long rows) {{
        long long row = ((long long)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
        int lane = threadIdx.x & 31;
        if (row >= rows) return;
        const in0_type* xr = x + row * {hidden};
        float cache[{per}];
        float sum = 0.0f;
        #pragma unroll
        for (int i = 0; i < {per}; i++) {{
            int j = lane + i * 32;
            cache[i] = j < {hidden} ? static_cast<float>(xr[j]) : 0.0f;
            sum += cache[i];
        }}
        float m = jt_ln_allsum(sum) / {hidden}.0f;
        float var = 0.0f;
        #pragma unroll
        for (int i = 0; i < {per}; i++) {{
            float d = cache[i] - m;
            if (lane + i * 32 < {hidden}) var += d * d;
        }}
        float r = rsqrtf(jt_ln_allsum(var) / {hidden}.0f + {eps:.9g}f);
        if (lane == 0) {{
            mean[row] = out1_type(m);
            rstd[row] = out2_type(r);
        }}
        out0_type* yr = y + row * {hidden};
        #pragma unroll
        for (int i = 0; i < {per}; i++) {{
            int j = lane + i * 32;
            if (j < {hidden})
                yr[j] = out0_type((cache[i] - m) * r * static_cast<float>(weight[j])
                                  + static_cast<float>(bias[j]));
        }}
    }}
    """
    # The backward, fused: each warp takes rows `_FUSED_BLOCKS * 8` apart and,
    # besides the row's input gradient, keeps its lanes' share of the
    # parameter gradients in registers, so `grad_y` and `x` are read once for
    # all three -- they were read again for the parameter gradients, which on
    # ViT's rows made that kernel as slow as the input gradient's. A block's
    # warps then fold theirs through shared memory into one partial row, and
    # `layer_norm_backward_finish` sums the blocks' rows in block order: lanes
    # across channels, the partials split down the block. (No comments inside
    # the source: `jt.code` lifts the kernels out by their text.)
    backward_x = f"""
    __global__ static void layer_norm_backward_fused(
            const in0_type* grad_y, const in1_type* x, const in2_type* mean,
            const in3_type* rstd, const in4_type* weight, out0_type* grad_x,
            float* partial, long long rows) {{
        __shared__ float fold[8][{hidden}];
        int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
        float acc_w[{per}], acc_b[{per}], w[{per}];
        #pragma unroll
        for (int i = 0; i < {per}; i++) {{
            int j = lane + i * 32;
            acc_w[i] = acc_b[i] = 0.0f;
            w[i] = j < {hidden} ? static_cast<float>(weight[j]) : 0.0f;
        }}
        for (long long row = (long long)blockIdx.x * 8 + warp; row < rows;
             row += (long long)gridDim.x * 8) {{
            const in0_type* gr = grad_y + row * {hidden};
            const in1_type* xr = x + row * {hidden};
            float m = static_cast<float>(mean[row]), r = static_cast<float>(rstd[row]);
            float dy[{per}], xhat[{per}];
            float sum_g = 0.0f, sum_gx = 0.0f;
            #pragma unroll
            for (int i = 0; i < {per}; i++) {{
                int j = lane + i * 32;
                bool in = j < {hidden};
                dy[i] = in ? static_cast<float>(gr[j]) : 0.0f;
                xhat[i] = in ? (static_cast<float>(xr[j]) - m) * r : 0.0f;
                float g = dy[i] * w[i];
                sum_g += g;
                sum_gx += g * xhat[i];
                acc_w[i] += dy[i] * xhat[i];
                acc_b[i] += dy[i];
            }}
            float mean_g = jt_ln_allsum(sum_g) / {hidden}.0f;
            float mean_gx = jt_ln_allsum(sum_gx) / {hidden}.0f;
            out0_type* dr = grad_x + row * {hidden};
            #pragma unroll
            for (int i = 0; i < {per}; i++) {{
                int j = lane + i * 32;
                if (j < {hidden})
                    dr[j] = out0_type(r * (dy[i] * w[i] - mean_g - xhat[i] * mean_gx));
            }}
        }}
        #pragma unroll
        for (int pass = 0; pass < 2; pass++) {{
            #pragma unroll
            for (int i = 0; i < {per}; i++) {{
                int j = lane + i * 32;
                if (j < {hidden}) fold[warp][j] = pass ? acc_b[i] : acc_w[i];
            }}
            __syncthreads();
            for (int j = threadIdx.x; j < {hidden}; j += 256) {{
                float t = 0.0f;
                #pragma unroll
                for (int k = 0; k < 8; k++) t += fold[k][j];
                partial[((long long)pass * gridDim.x + blockIdx.x) * {hidden} + j] = t;
            }}
            __syncthreads();
        }}
    }}
    __global__ static void layer_norm_backward_finish(
            const float* partial, out1_type* grad_weight, out2_type* grad_bias, int parts) {{
        __shared__ float fold[2][8][33];
        int channel = blockIdx.x * 32 + threadIdx.x;
        float tw = 0.0f, tb = 0.0f;
        if (channel < {hidden}) {{
            for (int p = threadIdx.y; p < parts; p += 8) {{
                tw += partial[(long long)p * {hidden} + channel];
                tb += partial[(long long)(parts + p) * {hidden} + channel];
            }}
        }}
        fold[0][threadIdx.y][threadIdx.x] = tw;
        fold[1][threadIdx.y][threadIdx.x] = tb;
        __syncthreads();
        if (threadIdx.y || channel >= {hidden}) return;
        tw = tb = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; k++) {{
            tw += fold[0][k][threadIdx.x];
            tb += fold[1][k][threadIdx.x];
        }}
        grad_weight[channel] = out1_type(tw);
        grad_bias[channel] = out2_type(tb);
    }}
    """
    return allsum + (backward_x if backward else forward)


@lru_cache(maxsize=128)
def _layer_norm_cuda_cls(hidden, eps, scale_only=False):
    threads = 32
    while threads < min(hidden, 256):
        threads *= 2
    # A warp's worth of channels across, so each read is one coalesced
    # transaction; the rest of the block splits the rows. Capped so the tile
    # stays within one block and the shared buffers stay small.
    tile_x = 32
    tile_y = 1 if scale_only else (32 if hidden >= 32 else 8)
    header = f"#include <{library_resource('cub', 'home')}cub/cub.cuh>"

    class LayerNormCUDA(jt.Function):
        def execute(self, x, weight, bias=None):
            rows = int(x.numel()) // hidden
            # The fused warp backward requires bias and returns three gradients.
            self.warp = not scale_only and hidden <= _WARP_ROW_LIMIT and rows >= _WARP_ROWS_MIN
            if scale_only:
                from .layer_norm_cuda import _BF16_WELFORD_HEADER, _welford_prefix
                outputs = "out0_type* y, out1_type* means, out2_type* invs"
                y, mean, rstd = jt.code(
                    [x.shape, (rows,), (rows,)], [x.dtype, "float32", "float32"],
                    [x, weight], cuda_header=_BF16_WELFORD_HEADER,
                    cuda_src=_welford_prefix(hidden, outputs) + f"""
                        float inv = rsqrtf(variance + {float(eps)!r}f);
                        if (tid == 0) {{ means[row] = mean; invs[row] = inv; }}
                        for (int j = tid; j < {hidden}; j += 128)
                            y[offset+j] = weight[j] * ((x[offset+j] - mean) * inv);
                    }}
                    long long rows = in0->num / {hidden};
                    jt_ln_bf16_welford<<<(unsigned)rows, dim3(32, 4)>>>(
                        in0_p, in1_p, out0_p, out1_p, out2_p);
                    CHECK(0 == cudaGetLastError());
                    """)
                self.saved = x, mean, rstd, weight
                return y
            if self.warp:
                y, mean, rstd = jt.code(
                    [x.shape, (rows,), (rows,)],
                    [x.dtype, "float32", "float32"],
                    [x, weight, bias],
                    cuda_src=_warp_kernels(hidden, eps, False) + f"""
                    long long rows = in0->num / {hidden};
                    layer_norm_forward_warp<<<(unsigned)((rows + 7) / 8), 256>>>(
                        in0_p, in1_p, in2_p, out0_p, out1_p, out2_p, rows);
                    CHECK(0 == cudaGetLastError());
                    """)
                self.saved = x, mean, rstd, weight
                return y
            y, mean, rstd = jt.code(
                [x.shape, (rows,), (rows,)],
                [x.dtype, "float32", "float32"],
                [x, weight, bias],
                cuda_header=header,
                cuda_src=f"""
                __global__ static void layer_norm_forward(
                        const in0_type* x, const in1_type* weight,
                        const in2_type* bias, out0_type* y,
                        out1_type* mean, out2_type* rstd, int rows) {{
                    typedef cub::BlockReduce<float, {threads}> BlockReduce;
                    __shared__ typename BlockReduce::TempStorage storage;
                    __shared__ float mean_shared;
                    __shared__ float rstd_shared;
                    int row = blockIdx.x;
                    if (row >= rows) return;
                    int base = row * {hidden};
                    // The row is read once and kept in registers: the mean
                    // pass, the variance pass and the write all want the same
                    // values. Re-reading made this move 4x the row where
                    // torch's Welford moves 2x. Capped so a wide row falls
                    // back to re-reading rather than spilling.
                    constexpr int kPer = ({hidden} + {threads} - 1) / {threads};
                    constexpr bool kCache = kPer <= 8;
                    float cache[kCache ? kPer : 1];
                    float local = 0.0f;
                    if (kCache) {{
                        int i = 0;
                        for (int j = threadIdx.x; j < {hidden}; j += blockDim.x, ++i) {{
                            cache[i] = static_cast<float>(x[base + j]);
                            local += cache[i];
                        }}
                    }} else {{
                        for (int j = threadIdx.x; j < {hidden}; j += blockDim.x)
                            local += static_cast<float>(x[base + j]);
                    }}
                    float reduced = BlockReduce(storage).Sum(local);
                    if (threadIdx.x == 0) {{
                        mean_shared = reduced / {hidden}.0f;
                        mean[row] = out1_type(mean_shared);
                    }}
                    __syncthreads();

                    float row_mean = mean_shared;
                    local = 0.0f;
                    if (kCache) {{
                        int i = 0;
                        for (int j = threadIdx.x; j < {hidden}; j += blockDim.x, ++i) {{
                            float delta = cache[i] - row_mean;
                            local += delta * delta;
                        }}
                    }} else {{
                        for (int j = threadIdx.x; j < {hidden}; j += blockDim.x) {{
                            float delta = static_cast<float>(x[base + j]) - row_mean;
                            local += delta * delta;
                        }}
                    }}
                    __syncthreads();
                    reduced = BlockReduce(storage).Sum(local);
                    if (threadIdx.x == 0) {{
                        rstd_shared = rsqrtf(
                            reduced / {hidden}.0f + {eps:.9g}f);
                        rstd[row] = out2_type(rstd_shared);
                    }}
                    __syncthreads();

                    float row_rstd = rstd_shared;
                    int wi = 0;
                    for (int j = threadIdx.x; j < {hidden}; j += blockDim.x, ++wi) {{
                        float xv = kCache ? cache[wi]
                                          : static_cast<float>(x[base + j]);
                        float normalized = (xv - row_mean) * row_rstd;
                        y[base + j] = out0_type(
                            normalized * static_cast<float>(weight[j])
                            + static_cast<float>(bias[j]));
                    }}
                }}
                int rows = in0->num / {hidden};
                layer_norm_forward<<<rows, {threads}>>>(
                    in0_p, in1_p, in2_p, out0_p, out1_p, out2_p, rows);
                CHECK(0 == cudaGetLastError());
                """,
            )
            self.saved = x, mean, rstd, weight
            return y

        def grad(self, grad_y):
            x, mean, rstd, weight = self.saved
            rows = int(x.numel()) // hidden
            if scale_only and not grad_y._storage_is_contiguous():
                grad_y = grad_y.contiguous()
            if self.warp:
                blocks = min(_FUSED_BLOCKS, -(-rows // 8))
                grad_x, grad_weight, grad_bias, _ = jt.code(
                    [grad_y.shape, weight.shape, weight.shape, (2 * blocks * hidden,)],
                    [grad_y.dtype, weight.dtype, weight.dtype, "float32"],
                    [grad_y, x, mean, rstd, weight],
                    cuda_src=_warp_kernels(hidden, eps, True) + f"""
                    long long rows = in0->num / {hidden};
                    layer_norm_backward_fused<<<{blocks}, 256>>>(
                        in0_p, in1_p, in2_p, in3_p, in4_p, out0_p, out3_p, rows);
                    layer_norm_backward_finish<<<{-(-hidden // 32)}, dim3(32, 8)>>>(
                        out3_p, out1_p, out2_p, {blocks});
                    CHECK(0 == cudaGetLastError());
                    """)
                return grad_x, grad_weight, grad_bias
            # Each ordered lane takes eight adjacent rows per iteration,
            # advancing by the full tile before the tree sum.
            ordered = scale_only and os.getenv("JITTOR_TORCH_ORDERED_LAYER_NORM") == "1"
            reduction_rows = (1 if rows < 64 else 8 if rows < 128 else
                              16 if rows < 256 else 32) if ordered else tile_y
            run = 8 if ordered else 1
            x_threads = 128 if ordered else threads
            grad_x, grad_weight, grad_bias = jt.code(
                [grad_y.shape, weight.shape, weight.shape],
                [grad_y.dtype, weight.dtype, weight.dtype],
                [grad_y, x, mean, rstd, weight],
                cuda_header=header,
                cuda_src=f"""
                __global__ static void layer_norm_backward_x(
                        const in0_type* grad_y, const in1_type* x,
                        const in2_type* mean, const in3_type* rstd,
                        const in4_type* weight, out0_type* grad_x,
                        int rows) {{
                    if ({int(ordered)}) {{
                        const int base = blockIdx.x * {hidden};
                        const float mu = mean[blockIdx.x], inv = rstd[blockIdx.x];
                        const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
                        __shared__ float partial[2][4];
                        float a = 0.f, b = 0.f;
                        for (int col = threadIdx.x * 4; col < {hidden}; col += 512) {{
                            #pragma unroll
                            for (int t = 0; t < 4; ++t) {{
                                const int j = col + t;
                                float dy = grad_y[base+j], w = weight[j];
                                // Round dy*w before adding it to the first sum.
                                a = __fadd_rn(a, __fmul_rn(dy, w));
                                b = __fmaf_rn((dy*w)*(x[base+j]-mu), inv, b);
                            }}
                        }}
                        for (int offset=16; offset; offset/=2) {{
                            a += __shfl_down_sync(0xffffffff, a, offset);
                            b += __shfl_down_sync(0xffffffff, b, offset);
                        }}
                        if (!lane) {{ partial[0][warp]=a; partial[1][warp]=b; }}
                        __syncthreads();
                        if (!warp) {{
                            a = lane < 4 ? partial[0][lane] : 0.f;
                            b = lane < 4 ? partial[1][lane] : 0.f;
                            for (int offset=2; offset; offset/=2) {{
                                a += __shfl_down_sync(0xffffffff, a, offset);
                                b += __shfl_down_sync(0xffffffff, b, offset);
                            }}
                            if (!lane) {{ partial[0][0]=a; partial[1][0]=b; }}
                        }}
                        __syncthreads();
                        const float scale = (1.f / {hidden}.f) * inv;
                        for (int j=threadIdx.x; j<{hidden}; j+=128) {{
                            float proj = (x[base+j]-mu)*inv*partial[1][0];
                            float term = __fmaf_rn({hidden}.f*weight[j], grad_y[base+j], -proj);
                            grad_x[base+j] = (term-partial[0][0])*scale;
                        }}
                        return;
                    }}
                    typedef cub::BlockReduce<float, {threads}> BlockReduce;
                    __shared__ typename BlockReduce::TempStorage storage;
                    __shared__ float mean_g_shared;
                    __shared__ float mean_gx_shared;
                    int row = blockIdx.x;
                    if (row >= rows) return;
                    int base = row * {hidden};
                    float row_mean = static_cast<float>(mean[row]);
                    float row_rstd = static_cast<float>(rstd[row]);
                    float local = 0.0f;
                    for (int j = threadIdx.x; j < {hidden}; j += blockDim.x)
                        local += static_cast<float>(grad_y[base + j])
                            * static_cast<float>(weight[j]);
                    float reduced = BlockReduce(storage).Sum(local);
                    if (threadIdx.x == 0)
                        mean_g_shared = reduced / {hidden}.0f;
                    __syncthreads();

                    local = 0.0f;
                    for (int j = threadIdx.x; j < {hidden}; j += blockDim.x) {{
                        float normalized =
                            (static_cast<float>(x[base + j]) - row_mean)
                            * row_rstd;
                        local += static_cast<float>(grad_y[base + j])
                            * static_cast<float>(weight[j]) * normalized;
                    }}
                    __syncthreads();
                    reduced = BlockReduce(storage).Sum(local);
                    if (threadIdx.x == 0)
                        mean_gx_shared = reduced / {hidden}.0f;
                    __syncthreads();

                    float mean_g = mean_g_shared;
                    float mean_gx = mean_gx_shared;
                    for (int j = threadIdx.x; j < {hidden}; j += blockDim.x) {{
                        float normalized =
                            (static_cast<float>(x[base + j]) - row_mean)
                            * row_rstd;
                        float g = static_cast<float>(grad_y[base + j])
                            * static_cast<float>(weight[j]);
                        grad_x[base + j] = out0_type(row_rstd * (
                            g - mean_g - normalized * mean_gx));
                    }}
                }}

                __global__ static void layer_norm_backward_affine(
                        const in0_type* grad_y, const in1_type* x,
                        const in2_type* mean, const in3_type* rstd,
                        out1_type* grad_weight, out2_type* grad_bias,
                        int rows) {{
                    // The parameter gradients reduce down the rows, one result
                    // per channel. Giving each block a channel and walking its
                    // threads along rows makes every lane of a warp touch a
                    // different cache line -- consecutive lanes would be
                    // {hidden} floats apart. Lanes run along channels instead
                    // and the rows are split across threadIdx.y, so a warp's
                    // read is one contiguous transaction. Both gradients come
                    // out of a single pass over grad_y rather than two.
                    __shared__ float shared_weight[{reduction_rows}][{tile_x}];
                    __shared__ float shared_bias[{reduction_rows}][{tile_x}];
                    int channel = blockIdx.x * {tile_x} + threadIdx.x;
                    float local_weight = 0.0f;
                    float local_bias = 0.0f;
                    if (channel < {hidden}) {{
                        for (int group = threadIdx.y * {run}; group < rows;
                             group += {reduction_rows} * {run}) {{
                          for (int row = group; row < rows && row < group + {run}; ++row) {{
                            int index = row * {hidden} + channel;
                            float g = static_cast<float>(grad_y[index]);
                            float normalized =
                                (static_cast<float>(x[index])
                                 - static_cast<float>(mean[row]))
                                * static_cast<float>(rstd[row]);
                            if ({int(scale_only)}) {{
                                // Small batches accumulate in row order with one
                                // final rounding of the multiply-add per row.
                                float centered = x[index] - mean[row];
                                local_weight = __fmaf_rn(g * centered, rstd[row], local_weight);
                            }} else {{
                                local_weight += g * normalized;
                            }}
                            local_bias += g;
                          }}
                        }}
                    }}
                    shared_weight[threadIdx.y][threadIdx.x] = local_weight;
                    shared_bias[threadIdx.y][threadIdx.x] = local_bias;
                    __syncthreads();
                    for (int stride = {reduction_rows} / 2; stride > 0; stride >>= 1) {{
                        if (threadIdx.y < stride) {{
                            shared_weight[threadIdx.y][threadIdx.x] +=
                                shared_weight[threadIdx.y + stride][threadIdx.x];
                            shared_bias[threadIdx.y][threadIdx.x] +=
                                shared_bias[threadIdx.y + stride][threadIdx.x];
                        }}
                        __syncthreads();
                    }}
                    if (threadIdx.y == 0 && channel < {hidden}) {{
                        grad_weight[channel] =
                            out1_type(shared_weight[0][threadIdx.x]);
                        grad_bias[channel] =
                            out2_type(shared_bias[0][threadIdx.x]);
                    }}
                }}

                int rows = in0->num / {hidden};
                layer_norm_backward_x<<<rows, {x_threads}>>>(
                    in0_p, in1_p, in2_p, in3_p, in4_p, out0_p, rows);
                layer_norm_backward_affine
                    <<<({hidden} + {tile_x} - 1) / {tile_x},
                       dim3({tile_x}, {reduction_rows})>>>(
                    in0_p, in1_p, in2_p, in3_p, out1_p, out2_p, rows);
                CHECK(0 == cudaGetLastError());
                """,
            )
            if scale_only:
                return grad_x, grad_weight
            return grad_x, grad_weight, grad_bias

    return LayerNormCUDA


def _supports_layer_norm_training(x, normalized_shape, weight, bias, eps):
    if not (
        _output_requires_grad(x, weight, bias)
        and isinstance(weight, jt.Var)
        and (isinstance(bias, jt.Var) or (isinstance(bias, float) and bias == 0.0))
    ):
        return False
    # This runs on every layer_norm of every step, so the cheap disqualifiers
    # go first and nothing is converted before it is needed: the two
    # `tuple(int(size) for size in ...)` builds and the `any(...)` genexpr used
    # to run even when the rank was already wrong. `x.shape` entries and
    # `numel()` are native ints already, and the last axis is the only one the
    # kernel reads, so only it is compared.
    if len(normalized_shape) != 1:
        return False
    shape = x.shape
    if not len(shape):
        return False
    hidden = shape[-1]
    if not isinstance(bias, jt.Var):
        # Preserve the default cutoff for serial per-channel accumulation.
        # The ordered variant shares vectorized Welford statistics with inference.
        limit = 32
        if (os.getenv("JITTOR_TORCH_ORDERED_LAYER_NORM") == "1"
                and dispatch_context(x, weight).backend == "cuda"):
            from .layer_norm_cuda import _ORDERED_SCALE_ROWS
            limit = _ORDERED_SCALE_ROWS
        return (normalized_shape[0] == hidden and 128 <= hidden <= 4096
                and hidden % 4 == 0 and weight.numel() == hidden
                and 0 < x.numel() <= limit * hidden
                and x._storage_is_contiguous() and weight._storage_is_contiguous()
                and dispatch_context(x, weight).backend == "cuda"
                and math.isfinite(float(eps)) and float(eps) > 0)
    if (normalized_shape[0] != hidden
            or weight.numel() != hidden
            or bias.numel() != hidden):
        return False
    for size in shape:
        if size <= 0:
            return False
    eps = float(eps)
    return eps > 0.0 and math.isfinite(eps)


@optional_kernel("nn.layer_norm.training", ("cuda", "rocm_legacy", "corex_legacy"),
                 dtypes=("float32",),
                 supports=_supports_layer_norm_training)
def _layer_norm_cuda(x, normalized_shape, weight, bias, eps):
    if not isinstance(bias, jt.Var):
        return _layer_norm_cuda_cls(int(x.shape[-1]), float(eps), True).apply(x, weight)
    cls = _layer_norm_cuda_cls(int(x.shape[-1]), float(eps))
    return cls.apply(x, weight, bias)
