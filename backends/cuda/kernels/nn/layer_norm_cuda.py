"""CUDA inference fast path for :func:`jittor.nn.layer_norm`."""
from jittor._core.dtypes import dtype_name as _jittor_dtype_name

import functools
import math
import os

import jittor as jt
from jittor._runtime.core_api import _output_requires_grad, _stop_grad_outputs
from jittor._runtime.dispatch import dispatch_context, native_rule, optional_kernel


# Keep checkpointed forwards and scale-only training on the same reduction.
_ORDERED_SCALE_ROWS = 8192


@native_rule("layer_norm_inference")
def _supports_layer_norm_inference(
        x, normalized_shape, weight, bias, eps, *, allow_bfloat16=False):
    if _output_requires_grad(x, weight, bias):
        return False
    input_dtype = _jittor_dtype_name(x.dtype)
    supported_dtypes = ("float16", "float32")
    if allow_bfloat16:
        supported_dtypes += ("bfloat16",)
    if len(normalized_shape) != 1 or _jittor_dtype_name(input_dtype) not in supported_dtypes:
        return False
    hidden = int(normalized_shape[0])
    var_affine = isinstance(weight, jt.Var) and isinstance(bias, jt.Var)
    scalar_affine = not isinstance(weight, jt.Var) and not isinstance(bias, jt.Var)
    # Checkpointed no-grad forwards must use the same reduction as replay.
    if isinstance(weight, jt.Var) and isinstance(bias, float) and bias == 0.0:
        return (os.getenv("JITTOR_TORCH_ORDERED_LAYER_NORM") == "1"
                and input_dtype == _jittor_dtype_name(weight.dtype) == "float32"
                and 128 <= hidden <= 4096 and hidden % 4 == 0
                and x.shape[-1] == hidden and weight.numel() == hidden
                and 0 < x.numel() <= _ORDERED_SCALE_ROWS * hidden
                and x._storage_is_contiguous() and weight._storage_is_contiguous()
                and dispatch_context(x, weight).backend == "cuda"
                and math.isfinite(float(eps)) and float(eps) > 0)
    if not var_affine:
        if not scalar_affine or os.environ.get("JITTOR_LAYERNORM_SCALAR_FAST", "1") == "0":
            return False
    if int(x.shape[-1]) != hidden:
        return False
    if var_affine and (int(weight.numel()) != hidden or int(bias.numel()) != hidden):
        return False
    return True


#: Rows at most this wide go a warp each, when there are at least this many
#: of them; see `_warp_rows_source`. Fewer rows leave the device mostly idle
#: at eight a block: BERT inference's 128 x 768 took 4.7 us that way, 3.4 a
#: block per row.
_WARP_ROW_LIMIT = 1024
_WARP_ROWS_MIN = 1024


def _warp_rows(x, hidden):
    return hidden <= _WARP_ROW_LIMIT and int(x.numel()) // hidden >= _WARP_ROWS_MIN


@functools.lru_cache(maxsize=256)
def _warp_rows_source(hidden, eps, affine):
    """A warp per row: the row in registers, both reductions by shuffles.

    The block-per-row kernel below gives a 320-wide row -- a Stable Diffusion
    transformer's -- 128 threads with two or three values each and four block
    barriers, and an SD1.5 sampling step spent 7.6 us a call on it, PyTorch
    4. A warp per row needs no shared memory and no barrier. The double-
    precision pass for a row whose float sums overflow is kept, warp-wide.

    `affine` is (args, float expression, double expression) of the scale and
    offset of element `j`.
    """
    args, scale_f, scale_d = affine
    per = -(-hidden // 32)
    return f"""
    __device__ __forceinline__ float jt_ln_allsum(float v) {{
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        return v;
    }}
    __device__ __forceinline__ double jt_ln_allsum_double(double v) {{
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        return v;
    }}
    __global__ static void kernel_warp_rows(in0_type* x, {args}out0_type* y, long long rows) {{
        long long row = ((long long)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
        int lane = threadIdx.x & 31;
        if (row >= rows) return;
        const in0_type* xr = x + row * {hidden};
        out0_type* yr = y + row * {hidden};
        float cache[{per}];
        float sum = 0.0f;
        #pragma unroll
        for (int i = 0; i < {per}; i++) {{
            int j = lane + i * 32;
            cache[i] = j < {hidden} ? static_cast<float>(xr[j]) : 0.0f;
            sum += cache[i];
        }}
        sum = jt_ln_allsum(sum);
        bool use_double = !isfinite(sum);
        float mean = sum / {hidden}, inv_std = 0.0f;
        if (!use_double) {{
            float var = 0.0f;
            #pragma unroll
            for (int i = 0; i < {per}; i++) {{
                float d = cache[i] - mean;
                if (lane + i * 32 < {hidden}) var += d * d;
            }}
            var = jt_ln_allsum(var);
            use_double = !isfinite(var);
            inv_std = rsqrtf(var / {hidden} + {eps:.9g}f);
        }}
        if (use_double) {{
            double dsum = 0.0;
            for (int j = lane; j < {hidden}; j += 32) dsum += static_cast<double>(xr[j]);
            double dmean = jt_ln_allsum_double(dsum) / {hidden};
            double dvar = 0.0;
            for (int j = lane; j < {hidden}; j += 32) {{
                double d = static_cast<double>(xr[j]) - dmean;
                dvar += d * d;
            }}
            double dinv = 1.0 / sqrt(jt_ln_allsum_double(dvar) / {hidden} + {eps:.17g});
            for (int j = lane; j < {hidden}; j += 32)
                yr[j] = out0_type((static_cast<double>(xr[j]) - dmean) * dinv {scale_d});
            return;
        }}
        #pragma unroll
        for (int i = 0; i < {per}; i++) {{
            int j = lane + i * 32;
            if (j < {hidden}) yr[j] = out0_type((cache[i] - mean) * inv_std {scale_f});
        }}
    }}
    """


@functools.lru_cache(maxsize=256)
def _warp_rows_launch(hidden, pointers):
    return f"""
    long long rows = in0->num / {hidden};
    kernel_warp_rows<<<(unsigned)((rows + 7) / 8), 256>>>({pointers}, rows);
    """


@functools.lru_cache(maxsize=256)
def _block_rows_source_scalar(eps_value, hidden, offset_literal, scale_literal):
    # Formatted once per configuration: the source is a pure function
    # of these, and a BERT-base forward built it 25 times.
    return f"""
            __device__ __forceinline__ float warp_sum(float value) {{
                for (int offset = 16; offset > 0; offset >>= 1)
                    value += __shfl_down_sync(0xffffffff, value, offset);
                return value;
            }}
            __device__ __forceinline__ double warp_sum_double(double value) {{
                for (int offset = 16; offset > 0; offset >>= 1)
                    value += __shfl_down_sync(0xffffffff, value, offset);
                return value;
            }}
            __global__ static void kernel(
                    in0_type* x, out0_type* y, int hidden) {{
                int row = blockIdx.x;
                int tid = threadIdx.x;
                int lane = tid & 31;
                int warp = tid >> 5;
                __shared__ float warp_buf[4];
                __shared__ float mean_shared;
                __shared__ float inv_std_shared;
                __shared__ double warp_double_buf[4];
                __shared__ double mean_double_shared;
                __shared__ double inv_std_double_shared;
                __shared__ int use_double;
                // Row kept in registers; see the affine kernel below.
                constexpr int kPer = ({hidden} + 127) / 128;
                constexpr bool kCache = kPer <= 8;
                float cache[kCache ? kPer : 1];
                float sum = 0.0f;
                if (kCache) {{
                    int i = 0;
                    for (int j = tid; j < hidden; j += blockDim.x, ++i) {{
                        cache[i] = static_cast<float>(x[row * hidden + j]);
                        sum += cache[i];
                    }}
                }} else {{
                    for (int j = tid; j < hidden; j += blockDim.x)
                        sum += static_cast<float>(x[row * hidden + j]);
                }}
                sum = warp_sum(sum);
                if (lane == 0) warp_buf[warp] = sum;
                __syncthreads();
                if (warp == 0) {{
                    float total = lane < 4 ? warp_buf[lane] : 0.0f;
                    total = warp_sum(total);
                    if (lane == 0) {{
                        use_double = !isfinite(total);
                        if (!use_double) mean_shared = total / hidden;
                    }}
                }}
                __syncthreads();
                if (!use_double) {{
                    float mean = mean_shared;
                    float var = 0.0f;
                    if (kCache) {{
                        int i = 0;
                        for (int j = tid; j < hidden; j += blockDim.x, ++i) {{
                            float d = cache[i] - mean;
                            var += d * d;
                        }}
                    }} else {{
                        for (int j = tid; j < hidden; j += blockDim.x) {{
                            float d = static_cast<float>(
                                x[row * hidden + j]) - mean;
                            var += d * d;
                        }}
                    }}
                    var = warp_sum(var);
                    if (lane == 0) warp_buf[warp] = var;
                    __syncthreads();
                    if (warp == 0) {{
                        float total = lane < 4 ? warp_buf[lane] : 0.0f;
                        total = warp_sum(total);
                        if (lane == 0) {{
                            use_double = !isfinite(total);
                            if (!use_double)
                                inv_std_shared = rsqrtf(
                                    total / hidden + {eps_value:.9g}f);
                        }}
                    }}
                    __syncthreads();
                }}
                if (use_double) {{
                    double double_sum = 0.0;
                    for (int j = tid; j < hidden; j += blockDim.x)
                        double_sum += static_cast<double>(
                            x[row * hidden + j]);
                    double_sum = warp_sum_double(double_sum);
                    if (lane == 0) warp_double_buf[warp] = double_sum;
                    __syncthreads();
                    if (warp == 0) {{
                        double total = lane < 4 ? warp_double_buf[lane] : 0.0;
                        total = warp_sum_double(total);
                        if (lane == 0)
                            mean_double_shared = total / hidden;
                    }}
                    __syncthreads();
                    double double_mean = mean_double_shared;
                    double double_var = 0.0;
                    for (int j = tid; j < hidden; j += blockDim.x) {{
                        double d = static_cast<double>(
                            x[row * hidden + j]) - double_mean;
                        double_var += d * d;
                    }}
                    double_var = warp_sum_double(double_var);
                    if (lane == 0) warp_double_buf[warp] = double_var;
                    __syncthreads();
                    if (warp == 0) {{
                        double total = lane < 4 ? warp_double_buf[lane] : 0.0;
                        total = warp_sum_double(total);
                        if (lane == 0)
                            inv_std_double_shared = 1.0 / sqrt(
                                total / hidden + {eps_value:.17g});
                    }}
                    __syncthreads();
                    double double_inv_std = inv_std_double_shared;
                    for (int j = tid; j < hidden; j += blockDim.x)
                        y[row * hidden + j] = out0_type(
                            (static_cast<double>(x[row * hidden + j])
                             - double_mean)
                            * double_inv_std * {scale_literal}
                            + {offset_literal});
                }} else {{
                    float mean = mean_shared;
                    float inv_std = inv_std_shared;
                    int i = 0;
                    for (int j = tid; j < hidden; j += blockDim.x, ++i) {{
                        float xv = kCache ? cache[i]
                                          : static_cast<float>(x[row * hidden + j]);
                        y[row * hidden + j] = out0_type(
                            (xv - mean) * inv_std * {scale_literal}
                            + {offset_literal});
                    }}
                }}
            }}
            int rows = in0->num / {hidden};
            kernel<<<rows, 128>>>(in0_p, out0_p, {hidden});
            """


@functools.lru_cache(maxsize=256)
def _block_rows_source(eps_value, hidden):
    # Formatted once per configuration: the source is a pure function
    # of these, and a BERT-base forward built it 25 times.
    return f"""
        __device__ __forceinline__ float warp_sum(float value) {{
            for (int offset = 16; offset > 0; offset >>= 1)
                value += __shfl_down_sync(0xffffffff, value, offset);
            return value;
        }}
        __device__ __forceinline__ double warp_sum_double(double value) {{
            for (int offset = 16; offset > 0; offset >>= 1)
                value += __shfl_down_sync(0xffffffff, value, offset);
            return value;
        }}
        __global__ static void kernel(
                in0_type* x, in1_type* weight, in2_type* bias,
                out0_type* y, int hidden) {{
            int row = blockIdx.x;
            int tid = threadIdx.x;
            int lane = tid & 31;
            int warp = tid >> 5;
            __shared__ float warp_buf[4];
            __shared__ float mean_shared;
            __shared__ float inv_std_shared;
            __shared__ double warp_double_buf[4];
            __shared__ double mean_double_shared;
            __shared__ double inv_std_double_shared;
            __shared__ int use_double;
            // The row is read once and kept in registers: the mean pass, the
            // variance pass and the write all want the same values, and
            // re-reading them made this kernel move 4x the row where torch's
            // Welford moves 2x -- measured 44.1 us against its 29.7 at
            // b8 s256 d512, which is that ratio. Capped at 8 values per thread
            // so a wide row falls back to re-reading rather than spilling.
            constexpr int kPer = ({hidden} + 127) / 128;
            constexpr bool kCache = kPer <= 8;
            float cache[kCache ? kPer : 1];
            float sum = 0.0f;
            if (kCache) {{
                int i = 0;
                for (int j = tid; j < hidden; j += blockDim.x, ++i) {{
                    cache[i] = static_cast<float>(x[row * hidden + j]);
                    sum += cache[i];
                }}
            }} else {{
                for (int j = tid; j < hidden; j += blockDim.x)
                    sum += static_cast<float>(x[row * hidden + j]);
            }}
            sum = warp_sum(sum);
            if (lane == 0) warp_buf[warp] = sum;
            __syncthreads();
            if (warp == 0) {{
                float total = lane < 4 ? warp_buf[lane] : 0.0f;
                total = warp_sum(total);
                if (lane == 0) {{
                    use_double = !isfinite(total);
                    if (!use_double) mean_shared = total / hidden;
                }}
            }}
            __syncthreads();
            if (!use_double) {{
                float mean = mean_shared;
                float var = 0.0f;
                if (kCache) {{
                    int i = 0;
                    for (int j = tid; j < hidden; j += blockDim.x, ++i) {{
                        float d = cache[i] - mean;
                        var += d * d;
                    }}
                }} else {{
                    for (int j = tid; j < hidden; j += blockDim.x) {{
                        float d = static_cast<float>(
                            x[row * hidden + j]) - mean;
                        var += d * d;
                    }}
                }}
                var = warp_sum(var);
                if (lane == 0) warp_buf[warp] = var;
                __syncthreads();
                if (warp == 0) {{
                    float total = lane < 4 ? warp_buf[lane] : 0.0f;
                    total = warp_sum(total);
                    if (lane == 0) {{
                        use_double = !isfinite(total);
                        if (!use_double)
                            inv_std_shared = rsqrtf(
                                total / hidden + {eps_value:.9g}f);
                    }}
                }}
                __syncthreads();
            }}
            if (use_double) {{
                double double_sum = 0.0;
                for (int j = tid; j < hidden; j += blockDim.x)
                    double_sum += static_cast<double>(
                        x[row * hidden + j]);
                double_sum = warp_sum_double(double_sum);
                if (lane == 0) warp_double_buf[warp] = double_sum;
                __syncthreads();
                if (warp == 0) {{
                    double total = lane < 4 ? warp_double_buf[lane] : 0.0;
                    total = warp_sum_double(total);
                    if (lane == 0)
                        mean_double_shared = total / hidden;
                }}
                __syncthreads();
                double double_mean = mean_double_shared;
                double double_var = 0.0;
                for (int j = tid; j < hidden; j += blockDim.x) {{
                    double d = static_cast<double>(
                        x[row * hidden + j]) - double_mean;
                    double_var += d * d;
                }}
                double_var = warp_sum_double(double_var);
                if (lane == 0) warp_double_buf[warp] = double_var;
                __syncthreads();
                if (warp == 0) {{
                    double total = lane < 4 ? warp_double_buf[lane] : 0.0;
                    total = warp_sum_double(total);
                    if (lane == 0)
                        inv_std_double_shared = 1.0 / sqrt(
                            total / hidden + {eps_value:.17g});
                }}
                __syncthreads();
                double double_inv_std = inv_std_double_shared;
                for (int j = tid; j < hidden; j += blockDim.x) {{
                    double scale = static_cast<double>(weight[j]);
                    double offset = static_cast<double>(bias[j]);
                    y[row * hidden + j] = out0_type(
                        (static_cast<double>(x[row * hidden + j])
                         - double_mean)
                        * double_inv_std * scale + offset);
                }}
            }} else {{
                float mean = mean_shared;
                float inv_std = inv_std_shared;
                int i = 0;
                for (int j = tid; j < hidden; j += blockDim.x, ++i) {{
                    float scale = static_cast<float>(weight[j]);
                    float offset = static_cast<float>(bias[j]);
                    float xv = kCache ? cache[i]
                                      : static_cast<float>(x[row * hidden + j]);
                    y[row * hidden + j] = out0_type(
                        (xv - mean) * inv_std * scale + offset);
                }}
            }}
        }}
        int rows = in0->num / {hidden};
        kernel<<<rows, 128>>>(
            in0_p, in1_p, in2_p, out0_p, {hidden});
        """


@optional_kernel("nn.layer_norm.inference", ("cuda", "rocm_legacy", "corex_legacy"),
                 dtypes=("float16", "bfloat16", "float32"),
                 supports=_supports_layer_norm_inference)
def _layer_norm_no_grad_cuda(
        x, normalized_shape, weight, bias, eps, *, allow_bfloat16=False):
    hidden = int(normalized_shape[0])
    scalar_affine = not isinstance(weight, jt.Var) and not isinstance(bias, jt.Var)
    eps_value = float(eps)
    if isinstance(weight, jt.Var) and not isinstance(bias, jt.Var):
        y = jt.code(
            x.shape, x.dtype, [x, weight], cuda_header=_BF16_WELFORD_HEADER,
            cuda_src=_welford_prefix(hidden, "out0_type* y") + f"""
                float inv = rsqrtf(variance + {eps_value!r}f);
                for (int j = tid; j < {hidden}; j += 128)
                    y[offset+j] = weight[j] * ((x[offset+j] - mean) * inv);
            }}
            long long rows = in0->num / {hidden};
            jt_ln_bf16_welford<<<(unsigned)rows, dim3(32, 4)>>>(in0_p, in1_p, out0_p);
            CHECK(0 == cudaGetLastError());
            """)
        return _stop_grad_outputs(y)
    if scalar_affine:
        scale_value = float(weight)
        offset_value = float(bias)
        scale_literal = f"{scale_value:.9e}f"
        offset_literal = f"{offset_value:.9e}f"
        if _warp_rows(x, hidden):
            affine = ("", f"* {scale_literal} + {offset_literal}",
                      f"* {scale_value!r} + {offset_value!r}")
            return jt.code(
                x.shape, x.dtype, [x],
                cuda_src=_warp_rows_source(hidden, eps_value, affine)
                + _warp_rows_launch(hidden, "in0_p, out0_p"))
        y = jt.code(
            x.shape,
            x.dtype,
            [x],
            cuda_src=_block_rows_source_scalar(eps_value, hidden, offset_literal, scale_literal),
        )
        return y
    if (allow_bfloat16 and hidden in (1024, 4096) and int(x.numel()) > 0
            and all(_jittor_dtype_name(v.dtype) == "bfloat16" for v in (x, weight, bias))
            and dispatch_context(x, weight, bias).backend == "cuda"):
        y = jt.code(x.shape, x.dtype, [x, weight, bias],
                    cuda_header=_BF16_WELFORD_HEADER,
                    cuda_src=_bf16_welford_affine_source(hidden, eps_value))
        return _stop_grad_outputs(y)
    y = jt.code(x.shape, x.dtype, [x, weight, bias],
                cuda_src=_affine_source(hidden, eps_value, _warp_rows(x, hidden)))
    return _stop_grad_outputs(y)


@functools.lru_cache(maxsize=256)
def _affine_source(hidden, eps_value, warp):
    """The kernel for a Var weight and bias: a warp a row, or a block.

    Also what the native module call builds a `LayerNorm`'s inference
    operator from (`src/bindings/pyjt/py_module_call.cc`).
    """
    if warp:
        affine = ("in1_type* weight, in2_type* bias, ",
                  "* static_cast<float>(weight[j]) + static_cast<float>(bias[j])",
                  "* static_cast<double>(weight[j]) + static_cast<double>(bias[j])")
        return (_warp_rows_source(hidden, eps_value, affine)
                + _warp_rows_launch(hidden, "in0_p, in1_p, in2_p, out0_p"))
    return _block_rows_source(eps_value, hidden)


_BF16_WELFORD_HEADER = "struct jt_ln_bf16_state { float mean, sigma, count; };\n"

@functools.lru_cache(maxsize=256)
def _bf16_welford_affine_source(hidden, eps):
    """BF16 affine inference, width1024/4096: FP32 Welford with explicit FMA.

    BF16 rounds differences near halfway values to different outputs when the
    statistics or affine contraction change. Keep the vec4/128-thread reduction
    order of the independently verified Native CUDA reference. This entry is
    deliberately restricted to BF16 input/affine and the verified width; the
    existing float16/float32, scalar and other-width paths are unchanged.
    """
    assert hidden in (1024, 4096)
    return _welford_prefix(hidden, "in2_type* bias, out0_type* y") + f"""
        // Retain FP64 overflow protection for finite extreme BF16 operands.
        if (!isfinite(mean) || !isfinite(variance)) {{
            if (tid == 0) {{
                double sum = 0.0;
                for (int j = 0; j < {hidden}; ++j) sum += double(x[offset + j]);
                double m = sum / {hidden}, var = 0.0;
                for (int j = 0; j < {hidden}; ++j) {{
                    double d = double(x[offset + j]) - m; var += d * d;
                }}
                wide[0] = m;
                wide[1] = 1.0 / sqrt(var / {hidden} + {eps:.17g});
            }}
            __syncthreads();
            for (int j = tid; j < {hidden}; j += 128)
                y[offset + j] = out0_type((double(x[offset + j]) - wide[0])
                    * wide[1] * double(weight[j]) + double(bias[j]));
            return;
        }}
        float inv = rsqrtf(variance + {eps:.9g}f);
        for (int j = tid; j < {hidden}; j += 128) {{
            float normalized = inv * (float(x[offset + j]) - mean);
            y[offset + j] = out0_type(__fmaf_rn(float(weight[j]), normalized, float(bias[j])));
        }}
    }}
    long long rows = in0->num / {hidden};
    jt_ln_bf16_welford<<<(unsigned)rows, dim3(32, 4)>>>(in0_p, in1_p, in2_p, out0_p);
    """



def _welford_prefix(hidden, outputs):
    """Shared FP32 row statistics for vectorized CUDA normalization."""
    assert hidden > 0 and hidden % 4 == 0
    return f"""
    __device__ __forceinline__ jt_ln_bf16_state jt_ln_bf16_online(
            jt_ln_bf16_state s, float value) {{
        float delta = value - s.mean, count = s.count + 1.f;
        float mean = __fmaf_rn(delta, 1.f / count, s.mean);
        return {{mean, __fmaf_rn(delta, value - mean, s.sigma), count}};
    }}
    __device__ __forceinline__ jt_ln_bf16_state jt_ln_bf16_combine(
            jt_ln_bf16_state b, jt_ln_bf16_state a) {{
        float delta = b.mean - a.mean, count = a.count + b.count;
        if (count == 0.f) return {{0.f, 0.f, 0.f}};
        float reciprocal = 1.f / count;
        float na = a.count * reciprocal, nb = b.count * reciprocal;
        return {{__fmaf_rn(na, a.mean, nb * b.mean),
                 __fmaf_rn(delta * delta * a.count, nb, a.sigma + b.sigma),
                 count}};
    }}
    __global__ void jt_ln_bf16_welford(
            in0_type* x, in1_type* weight, {outputs}) {{
        long long row = blockIdx.x, offset = row * {hidden};
        int lane = threadIdx.x, warp = threadIdx.y, tid = lane + 32 * warp;
        __shared__ float shared[6];
        __shared__ double wide[2];
        jt_ln_bf16_state s = {{0.f, 0.f, 0.f}};
        for (int vec = tid; vec < {hidden // 4}; vec += 128) {{
            #pragma unroll
            for (int k = 0; k < 4; ++k)
                s = jt_ln_bf16_online(s, float(x[offset + 4 * vec + k]));
        }}
        for (int o = 16; o; o >>= 1) {{
            jt_ln_bf16_state other = {{
                __shfl_down_sync(0xffffffffu, s.mean, o),
                __shfl_down_sync(0xffffffffu, s.sigma, o),
                __shfl_down_sync(0xffffffffu, s.count, o)}};
            s = jt_ln_bf16_combine(s, other);
        }}
        for (int o = 2; o; o >>= 1) {{
            if (lane == 0 && warp >= o && warp < 2 * o) {{
                int j = warp - o;
                shared[2 * j] = s.mean;
                shared[2 * j + 1] = s.sigma;
                shared[4 + j] = s.count;
            }}
            __syncthreads();
            if (lane == 0 && warp < o) {{
                jt_ln_bf16_state other = {{
                    shared[2 * warp], shared[2 * warp + 1], shared[4 + warp]}};
                s = jt_ln_bf16_combine(s, other);
            }}
            __syncthreads();
        }}
        if (tid == 0) {{ shared[0] = s.mean; shared[1] = s.sigma / {hidden}.f; }}
        __syncthreads();
        float mean = shared[0], variance = shared[1];
    """
