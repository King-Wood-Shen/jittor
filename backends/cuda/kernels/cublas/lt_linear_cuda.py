"""cuBLASLt for `nn.Linear`: the bias folded into the GEMM, and the algorithm
chosen by measurement rather than by the first heuristic.

Two separate things, both measured on this machine:

**The bias.** The portable path is a matmul and then a broadcast add, so every
linear layer is two kernels and two operators. Folding the add into the GEMM's
epilogue removes one of each. For a decode step of an 8-layer transformer that
is 32 of the step's operators, and dropping the add entirely (wrong answers,
just to see the ceiling) measured 7.3% of the step.

**The algorithm.** cuBLAS picks by heuristic and its first answer is not always
good. `fc2` of the same model -- [2048,2048] x [2048,512]^T -- measured 509 us
through `cublasGemmEx`, which is exactly what PyTorch's `x @ W.t()` measures
too; but PyTorch's `Linear` goes through cuBLASLt and measures 424.6. Timing
cuBLASLt's own heuristic candidates one by one: the first is 509.4 us and the
sixth is 422.3. So the difference is which kernel gets picked, not arithmetic.
This picks by timing them, once per problem shape, and remembers the winner.

Determinism is kept: the algorithm is chosen once and then fixed, and this
cuBLASLt exposes only deterministic reduction schemes (NONE, INPLACE,
COMPUTE_TYPE, OUTPUT_TYPE -- there is no atomic one to pick by accident), so
the answer does not move from run to run. A split-k candidate can still sum in
a different order than the non-split kernel, which is also true of whatever
cuBLAS's own heuristic picks.

**float16 is the same op, not a second one.** The compute dtype is not a
parameter of this module: it is `dtype_infer(x, weight)`'s answer, the same
inference `CublasMatmulOp` uses, so an autocast scope falls out of it rather
than needing a branch here. That matters beyond style -- deciding it any other
way is how `nn.Linear` came to return float32 out of a float16 graph, one
linear layer at a time. The operands are cast to that dtype exactly as the
portable path casts them, and the accumulate stays float32, which is what
`cublas_gemm_mode` picks for float16.

The one attribute that must *not* follow the operands is the scale type: it
belongs to the compute type, and cuBLASLt answers every fp16 query with
`CUBLAS_STATUS_INVALID_VALUE` if it is handed `CUDA_R_16F` there. That failure
is silent -- the fallback below is correct, so the only symptom is speed -- and
it cost a 2.4x regression before it was traced.

**Training: the weight gradient timed, the bias gradient folded where it is
cheap.** `lt_linear_train_cuda` keeps the portable forward and takes the
backward's dW through cuBLASLt with the algorithm picked by timing, as the
forward route does: ViT-B/16's 72 weight-gradient GEMMs went 28.6 -> 27.5 ms.
The portable backward sums the output gradient over every row for `db`, and
jittor fuses that sum into whatever produced the gradient -- BERT's GELU
backward became a column reduction, 123 us a call where the elementwise kernel
alone is 96. cuBLASLt's BGRADB epilogue answers the same sums, but on this
cuBLASLt as a kernel of its own that reads the gradient again: 5-16 us while
the gradient is still in L2, 270 us for ViT's 148 MB one, against ~60 us for
the sum fused into its producer. So the fold is taken only for a gradient
that fits the L2 cache (`_FOLD_L2_FRACTION`); a larger one keeps the fused
sum.

Kept out on purpose:

  - **General differentiable forwards.** The raw Lt code has no backward
    source. Explicit BF16 full reduction uses a Function with the native
    accumulator adjoint, keeping its forward independent of gradient masks;
    other training calls retain `lt_linear_train_cuda` or the portable path.
  - Anything whose compute dtype is not float16, bfloat16 or float32, or not
    dense, or that leaves a non-contiguous operand; those fall back to the
    portable path.
"""

import functools
import os

import jittor as jt
from jittor._core.dtypes import dtype_name as _jittor_dtype_name
from jittor._runtime.core_api import _output_requires_grad
from jittor._runtime.backend_libraries import get_library_ops
from jittor._runtime.dispatch import register_kernel


#: Heuristic candidates to time. Beyond this the returns are gone and the
#: one-off cost is not.
_CANDIDATES = 8

#: Per-problem workspace. cuBLASLt reports what each candidate wants; the
#: fast ones for these shapes asked for 8 MB. It is borrowed from the tensor
#: pool on every call, so asking for more than the winners use only leaves a
#: larger hole in that pool between calls.
_WORKSPACE = 8 << 20

# Native BF16 bias inference keeps the first heuristic within its 1 MiB cap.
_BF16_BIAS_WORKSPACE = 1 << 20

#: `dsize_` as `src/type/nano_string.h` defines it: 2**code is the byte width.
_DSIZE = {"float16": 1, "bfloat16": 1, "float32": 2, "float64": 3}

_HEADER = r"""
#include <cublasLt.h>
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdio>
#include <cstdint>
#include "core/executor.h"
#include "mem/allocator.h"
#include "runtime/float32_precision.h"
#include "libraries/cublas/include/cublas_reduction_policy.h"

static cublasLtHandle_t jt_lt_handle() {
    static cublasLtHandle_t handle = nullptr;
    if (!handle) cublasLtCreate(&handle);
    return handle;
}

static cublasHandle_t jt_blas_handle() {
    static cublasHandle_t handle = nullptr;
    if (!handle) cublasCreate(&handle);
    return handle;
}

// Native preferences describe actual pointer alignment, including offset views.
static uint32_t jt_lt_alignment(const void* pointer) {
    uintptr_t address = reinterpret_cast<uintptr_t>(pointer);
    uint32_t result = 256;
    while (result > 1 && address % result) result /= 2;
    return result;
}

// The workspace of one call, from the executor's temporary pool, as cuDNN's
// are (see `CudnnWorkspace`). It was a function-local static -- and every
// problem shape compiles its own kernel, so that was one 32 MB cudaMalloc per
// shape, held for the life of the process and outside every pool: 512 MB of
// an SD1.5 UNet's device memory, for sixteen shapes.
struct JtLtWorkspace {
    void* ptr = nullptr;
    size_t size = 0, allocation = 0;
    jittor::Allocator* allocator = nullptr;
    explicit JtLtWorkspace(size_t bytes) : size(bytes) {
        if (!bytes) return;
        allocator = jittor::runtime_executor().temp_allocator;
        ptr = allocator->alloc(size, allocation);
    }
    ~JtLtWorkspace() { if (ptr) allocator->free(ptr, size, allocation); }
    JtLtWorkspace(const JtLtWorkspace&) = delete;
    JtLtWorkspace& operator=(const JtLtWorkspace&) = delete;
};

// Chosen once per problem shape. Each shape compiles its own kernel, so a
// function-local static here IS per shape.
//
// Templated on the element type: the epilogue bias must be the same type as
// the output matrix, so the float16 route has a half version of this.
template <typename T>
__global__ static void jt_lt_add_bias(T* out, const T* bias,
                                      int total, int cout) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) out[i] = out[i] + bias[i % cout];
}

struct JtLtChoice {
    bool ready = false;
    bool usable = false;
    cublasLtMatmulAlgo_t algo;
    // What the chosen algorithm asks for; most ask for none.
    size_t workspace = 0;
};
"""

_WGRAD_HEADER = _HEADER + r"""
#include <cuda_bf16.h>
// The bias gradient when cuBLASLt offers no algorithm: g's column sums.
template <typename T>
__global__ static void jt_lt_column_sum(const T* g, T* out, int rows, int cols) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= cols) return;
    float s = 0.f;
    for (int r = 0; r < rows; r++) s += (float)g[(size_t)r * cols + c];
    out[c] = (T)s;
}
"""

#: cuBLASLt's name and the kernel's for each element type the training route
#: serves. bfloat16 is here though the forward route leaves it out: BGRADB
#: takes it with the same float32 accumulate.
_LT_TYPES = {"float32": ("CUDA_R_32F", "float"), "float16": ("CUDA_R_16F", "half"),
             "bfloat16": ("CUDA_R_16BF", "__nv_bfloat16")}


def compute_dtype_name(x, weight):
    """`dtype_infer(x, weight)` -- jittor's own answer, from Python.

    Mirrors `float_dtype` in `src/type/nano_string.h`, which is the rule
    `dtype_infer` applies to two non-scalar floating operands: an explicit
    `prefer32` wins, then `prefer16`, and only with neither set does the
    operands' own width decide. Reimplemented rather than reached for because
    the binding exposes `binary_dtype_infer` but not `dtype_infer`.

    Both operands here are always tensors, never scalars, so the `has_scalar`
    branch of `float_dtype` is not reachable and is not reproduced.
    """
    amp = jt.flags.amp_reg
    if amp & jt.amp_flags.prefer32:
        return "float32"
    if amp & jt.amp_flags.prefer_bfloat16:
        return "bfloat16"
    if amp & jt.amp_flags.prefer16:
        return _bfloat16_or(x, weight, "float16")
    dsize = max(_DSIZE[_jittor_dtype_name(x.dtype)],
                _DSIZE[_jittor_dtype_name(weight.dtype)])
    if dsize == 3:
        return "float64"
    if dsize == 2:
        return "float32"
    return _bfloat16_or(x, weight, "float16")


def _bfloat16_or(x, weight, fallback):
    if ("bfloat16" in (_jittor_dtype_name(x.dtype), _jittor_dtype_name(weight.dtype))):
        return "bfloat16"
    return fallback


def _supports_bias_accumulator(x, weight, bias):
    return (bias is not None and compute_dtype_name(x, weight) == "bfloat16"
            and (_jittor_dtype_name(bias.dtype) == "bfloat16" or jt.flags.amp_reg)
            and get_library_ops("cublas") is not None)


def _linear_bias_accumulator(x, weight, bias):
    # Preserve BF16 operands and the native GEMM's differentiable backward;
    # only the output accumulator is FP32 until the bias has been added.
    with jt.flag_scope(amp_reg=0):
        x, weight, bias = (value.cast("bfloat16") for value in (x, weight, bias))
        shape = x.shape[:-1] + (weight.shape[0],)
        matrix = x.contiguous() if x.ndim >= 2 else x.reshape((1, -1))
        product = get_library_ops("cublas").cublas_matmul(
            matrix, weight.contiguous(), False, True, True).reshape(shape)
        return (product + bias.float32()).cast("bfloat16")


register_kernel("linear_bias_accumulator", "cuda", _linear_bias_accumulator,
                dtypes={"float16", "bfloat16", "float32", "float64"},
                supports=_supports_bias_accumulator)


#: cuBLASLt is CUDA's own. `use_cuda` is also set on ACL and ROCm builds, whose
#: accelerator cannot compile this source: there `nn.Linear` raised (or, with
#: fallbacks allowed, ran the code op on the host).
_CUDA_BUILD = bool(getattr(jt.compiler, "is_cuda", False))


def _on_the_device(*values):
    """Whether every operand is placed on the CUDA device.

    `jt.flags.use_cuda` says where a *new* tensor would go, not where these
    live. The Torch frontend keeps a `torch.tensor(...)` on the host -- with an
    explicit placement of its own -- until the caller moves it, while the flag
    the shim sets for the process says CUDA. This op carries no `cpu_src`, so
    built for such an operand it failed in codegen ("code requires source for
    the selected backend") instead of declining: ConvNeXt's channel-last
    linears, under `test_torch_hf_models`.

    The placement is read the way `ops/concatenation.py` reads it: 1 is
    `BackendId::Cuda` and -1 means "no explicit placement", where the ambient
    one -- CUDA, since `use_cuda` is on -- decides. Reading it costs 0.04 us an
    operand; asking `dispatch_context` instead materialized a tuple and three
    backend names, 3 us a layer.
    """
    for value in values:
        placement = int(value.placement_backend)
        if placement >= 0 and placement != 1:
            return False
    return True


def _supports(x, weight, bias, *args, allow_grad=False, **kwargs):
    # Only cuda_src is provided, so this op is CUDA-only; under use_cuda=0 the
    # portable path is the only correct one.
    if not jt.flags.use_cuda or not _CUDA_BUILD:
        return False
    # The raw code kernel has no backward source. Only a caller supplying
    # its own native adjoint may explicitly admit differentiable inputs.
    if not allow_grad and _output_requires_grad(x, weight, bias):
        return False
    if not isinstance(x, jt.Var) or not isinstance(weight, jt.Var):
        return False
    if not isinstance(bias, jt.Var):
        return False
    if not _on_the_device(x, weight, bias):
        return False
    for v in (x, weight, bias):
        if _jittor_dtype_name(v.dtype) not in ("float16", "float32", "bfloat16"):
            return False
        if not v._storage_is_contiguous():
            return False
    # float64 would need its own accumulate rule; the portable path has it.
    # bfloat16 shares the float32 accumulator with half (CUBLAS_COMPUTE_32F),
    # which is exactly the one-rounding order `linear_bias_accumulator` exists
    # to preserve for a bias added after a bf16 product.
    if compute_dtype_name(x, weight) not in ("float16", "float32", "bfloat16"):
        return False
    if len(weight.shape) != 2 or len(bias.shape) != 1:
        return False
    if len(x.shape) < 2 or int(x.shape[-1]) != int(weight.shape[1]):
        return False
    if int(bias.shape[0]) != int(weight.shape[0]):
        return False
    rows = 1
    for d in x.shape[:-1]:
        rows *= int(d)
    # The strict single-row BF16 inference product uses the existing FP32
    # output accumulator, adding bias before its sole BF16 rounding. The Lt
    # epilogue's single-row algorithm can round differently even with full
    # reduction. Keep training, AMP and other precision modes on their routes.
    if (rows == 1 and jt.flags.no_grad and not jt.flags.amp_reg
            and jt.core.bf16_reduction_state() == 1
            and all(_jittor_dtype_name(v.dtype) == "bfloat16"
                    for v in (x, weight, bias))):
        return False
    # A tiny problem is all overhead: the autotune costs more than it can ever
    # return, and cuBLAS's heuristic is fine at that size.
    return rows * int(weight.shape[0]) * int(weight.shape[1]) >= (1 << 18)


_LATE_HEADER = r"""
#include <cuda_bf16.h>
// Keep the last partial product and both additions in FP32. The BF16
// epilogue on CUDA 12 can round D before adding the bias.
__global__ static void jt_lt_finish_bias(__nv_bfloat16* out, const float* tail,
                                         const __nv_bfloat16* bias, size_t count, int cols) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) {
        float sum = __fadd_rn(__bfloat162float(out[i]), tail[i]);
        out[i] = __float2bfloat16_rn(__fadd_rn(sum, __bfloat162float(bias[i % cols])));
    }
}
"""


# CUDA 12 Lt may apply the bias to the first BF16 split. Accumulate the
# same K ranges into D and attach the bias epilogue to the final range.
_LATE_BIAS = r"""
    auto late_bias = [&]() -> bool {
        if (!native_bias || !choice.usable) return false;
        int id = -1, splits = 0, reduction = 0;
        size_t got = 0;
        auto attr = [&](cublasLtMatmulAlgoConfigAttributes_t key, int* value) {
            return cublasLtMatmulAlgoConfigGetAttribute(
                &choice.algo, key, value, sizeof(int), &got) == CUBLAS_STATUS_SUCCESS;
        };
        if (!attr(CUBLASLT_ALGO_CONFIG_ID, &id) || id != 21 ||
            !attr(CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &splits) ||
            (splits != 3 && splits != 4) ||
            !attr(CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, &reduction) ||
            reduction != CUBLASLT_REDUCTION_SCHEME_INPLACE) return false;

        // The inner dimension is tiled in groups of 32 elements.
        const int width = ((cin + 32*splits - 1) / (32*splits)) * 32;
        struct Plan {
            cublasLtMatrixLayout_t a[2] = {}, b[2] = {};
            cublasLtMatmulDesc_t plain = nullptr;
            cublasLtMatrixLayout_t fp32 = nullptr;
            cublasLtMatmulPreference_t pref = nullptr;
            cublasLtMatmulAlgo_t algo;
            ~Plan() {
                if (plain) cublasLtMatmulDescDestroy(plain);
                if (fp32) cublasLtMatrixLayoutDestroy(fp32);
                if (pref) cublasLtMatmulPreferenceDestroy(pref);
                for (int i=0; i<2; ++i) {
                    if (a[i]) cublasLtMatrixLayoutDestroy(a[i]);
                    if (b[i]) cublasLtMatrixLayoutDestroy(b[i]);
                }
            }
        } plan;
        plan.algo = choice.algo;
        const uint32_t zero = 0;
        const uint32_t none = CUBLASLT_REDUCTION_SCHEME_NONE;
        if (cublasLtMatmulAlgoConfigSetAttribute(&plan.algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM,
                &zero, sizeof(zero)) != CUBLAS_STATUS_SUCCESS ||
            cublasLtMatmulAlgoConfigSetAttribute(&plan.algo, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME,
                &none, sizeof(none)) != CUBLAS_STATUS_SUCCESS) return false;
        checkCudaErrors(cublasLtMatmulDescCreate(&plan.plain, compute, CUDA_R_32F));
        cublasOperation_t ta = CUBLAS_OP_T;
        checkCudaErrors(cublasLtMatmulDescSetAttribute(plan.plain, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)));
        // Check both layouts before writing D. Unsupported algorithms keep
        // the original dispatch and never consume a partial result.
        for (int i=0; i<2; ++i) {
            const int k = i ? cin - width*(splits-1) : width;
            checkCudaErrors(cublasLtMatrixLayoutCreate(&plan.a[i], CUDA_R_16BF, k, cout, cin));
            checkCudaErrors(cublasLtMatrixLayoutCreate(&plan.b[i], CUDA_R_16BF, k, rows, cin));
        }
        cublasLtMatmulHeuristicResult_t result = {};
        if (cublasLtMatmulAlgoCheck(lt, plan.plain, plan.a[0], plan.b[0], lc, lc,
                &plan.algo, &result) != CUBLAS_STATUS_SUCCESS ||
            result.state != CUBLAS_STATUS_SUCCESS || result.workspaceSize) return false;
        checkCudaErrors(cublasLtMatrixLayoutCreate(&plan.fp32, CUDA_R_32F, cout, rows, cout));
        checkCudaErrors(cublasLtMatmulPreferenceCreate(&plan.pref));
        jittor::cublaslt_bf16_reduction_preference(plan.pref, jittor::BF16_NO_SPLIT_K);
        int count = 0;
        if (cublasLtMatmulAlgoGetHeuristic(lt, plan.plain, plan.a[1], plan.b[1],
                plan.fp32, plan.fp32, plan.pref, 1, &result, &count) != CUBLAS_STATUS_SUCCESS ||
            !count || result.state != CUBLAS_STATUS_SUCCESS || result.workspaceSize) return false;
        size_t elements = size_t(rows)*cout;
        JtLtWorkspace tail(elements*sizeof(float));
        if (!tail.ptr) return false;
        for (int part=0; part<splits-1; ++part) {
            const float accumulate = part ? 1.0f : 0.0f;
            checkCudaErrors(cublasLtMatmul(lt, plan.plain, &alpha,
                in1_p + part*width, plan.a[0], in0_p + part*width, plan.b[0], &accumulate,
                out0_p, lc, out0_p, lc, &plan.algo, nullptr, 0, cudaStreamPerThread));
        }
        int start = (splits-1)*width;
        checkCudaErrors(cublasLtMatmul(lt, plan.plain, &alpha, in1_p+start, plan.a[1],
            in0_p+start, plan.b[1], &beta, tail.ptr, plan.fp32, tail.ptr, plan.fp32,
            &result.algo, nullptr, 0, cudaStreamPerThread));
        jt_lt_finish_bias<<<(elements+255)/256,256,0,cudaStreamPerThread>>>(
            reinterpret_cast<__nv_bfloat16*>(out0_p), static_cast<float*>(tail.ptr),
            reinterpret_cast<const __nv_bfloat16*>(in2_p), elements, cout);
        checkCudaErrors(cudaGetLastError());
        return true;
    };
    if (!late_bias())
"""


@functools.lru_cache(maxsize=256)
def _source(rows, cin, cout, dtype, has_bias=True, weight_adjoint_layout=False, late_bias=False):
    # The one place the element type enters the kernel. The accumulate is
    # float32 for both -- `cublas_gemm_mode`'s choice for float16 -- so alpha
    # and beta stay floats either way.
    ct, kt = _LT_TYPES[dtype]
    if weight_adjoint_layout and (dtype != "bfloat16" or has_bias):
        raise ValueError("natural weight-adjoint layout requires a two-input BF16 product")
    # The weight adjoint consumes ORIGINAL dense X/G, rather than copied
    # transposes: column-major dW.T=X.T@G uses A(N), B(T). This preserves
    # the native physical reduction layout without changing its formula.
    transpose_a = "CUBLAS_OP_N" if weight_adjoint_layout else "CUBLAS_OP_T"
    transpose_b = "CUBLAS_OP_T" if weight_adjoint_layout else "CUBLAS_OP_N"
    layout_a = "cout, cin, cout" if weight_adjoint_layout else "cin, cout, cin"
    layout_b = "rows, cin, rows" if weight_adjoint_layout else "cin, rows, cin"
    # A complete FP32 reduction may still pick split-K. On BF16 bias
    # epilogues its intermediate rounding can differ substantially from the
    # unsplit dot product. Choose the unsplit subset in the explicit full
    # reduction forward; permitting split-K does not require using it.
    forward_reduction = ("(reduction_policy == jittor::BF16_FULL_REDUCTION ? "
                         "jittor::BF16_NO_SPLIT_K : reduction_policy)"
                         if dtype == "bfloat16" else "reduction_policy")
    epilogue = "CUBLASLT_EPILOGUE_BIAS" if has_bias else "CUBLASLT_EPILOGUE_DEFAULT"
    bias_pointer = """    void* biasp = (void*)in2_p;
    cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &biasp, sizeof(biasp));""" if has_bias else ""
    fallback = f"""        // Nothing cuBLASLt offered was usable. The portable GEMM plus a bias
        // add is still correct, so do that rather than answer with garbage.
        // The handle is hoisted: creating and destroying one per call here
        // turned a 17 s decode into a 48 s one, so a route that has fallen
        // back must at least not pay for that on every layer.
        cublasHandle_t h = jt_blas_handle();
        jittor::CublasBf16ReductionGuard reduction_guard(h, {"true" if dtype == "bfloat16" else "false"});
        checkCudaErrors(cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, cout, rows, cin, &alpha,
                     in1_p, {ct}, cin, in0_p, {ct}, cin, &beta,
                     out0_p, {ct}, cout,
                     compute, CUBLAS_GEMM_DEFAULT));
        reduction_guard.restore();
        int total = rows * cout;
        jt_lt_add_bias<{kt}><<<(total + 255) / 256, 256>>>(out0_p, in2_p, total, cout);""" if has_bias else (
        '        throw std::runtime_error("no usable strict cuBLASLt biasless Linear algorithm");'
    )
    return f"""
    const int rows = {rows}, cin = {cin}, cout = {cout};
    const float alpha = 1.0f, beta = 0.0f;
    cublasLtHandle_t lt = jt_lt_handle();

    // float32 follows the float32 matmul policy (`allow_tf32`,
    // `set_float32_matmul_precision`), as `cublas_gemm_mode` does for the
    // portable path: this route used to compute every float32 linear layer in
    // full float32 on the SIMT kernels while the policy asked for TF32 -- BERT
    // inference ran its GEMMs 24% slower than PyTorch's for no difference the
    // caller asked for. The tier is read when the op runs, so each tier keeps
    // its own measured algorithm.
    int tier = {"jittor::float32_matmul_tier()" if dtype == "float32" else "0"};
    cublasComputeType_t compute = tier == jittor::F32_HIGH ? CUBLAS_COMPUTE_32F_FAST_TF32
        : tier == jittor::F32_MEDIUM ? CUBLAS_COMPUTE_32F_FAST_16BF : CUBLAS_COMPUTE_32F;
    int reduction_policy = {"jittor::bf16_reduction_policy()" if dtype == "bfloat16" else "0"};
    int slot = tier < 0 || tier > 2 ? 0 : tier;
    int choice_slot = slot * 3 + reduction_policy;
    // The descriptors depend only on the shape -- this kernel's -- and the
    // tier, so they are made once; the bias pointer is the one attribute that
    // changes from call to call. Creating, filling and destroying them on every
    // launch was about 1 us of host time per linear layer.
    //
    // The scale type follows the *compute* type and the float alpha/beta, not
    // the operand type. Handing it the operand type is rejected outright --
    // cuBLASLt answers `CUBLAS_STATUS_INVALID_VALUE` to
    // `cublasLtMatmulAlgoGetHeuristic` for every algorithm, and the only trace
    // of it is the fallback running underneath (which is how the whole fused
    // route came to be 2.4x slower than not using it at all while still
    // producing correct numbers).
    static cublasLtMatmulDesc_t ops[3] = {{}};
    if (!ops[slot]) {{
        cublasLtMatmulDescCreate(&ops[slot], compute, CUDA_R_32F);
        cublasOperation_t ta = {transpose_a}, tb = {transpose_b};
        cublasLtMatmulDescSetAttribute(ops[slot], CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta));
        cublasLtMatmulDescSetAttribute(ops[slot], CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb));
        cublasLtEpilogue_t ep = {epilogue};
        cublasLtMatmulDescSetAttribute(ops[slot], CUBLASLT_MATMUL_DESC_EPILOGUE, &ep, sizeof(ep));
    }}
    cublasLtMatmulDesc_t op = ops[slot];
{bias_pointer}

    // Column-major, which is what cuBLAS speaks: the row-major product
    // A[rows,cin] * B[cout,cin]^T is computed as B^T * A with the operands
    // swapped, so `la` describes the weight and `lb` the activations.
    static cublasLtMatrixLayout_t la = nullptr, lb = nullptr, lc = nullptr;
    if (!la) {{
        cublasLtMatrixLayoutCreate(&la, {ct}, {layout_a});
        cublasLtMatrixLayoutCreate(&lb, {ct}, {layout_b});
        cublasLtMatrixLayoutCreate(&lc, {ct}, cout, rows, cout);
    }}

    const bool native_bias = {"true" if dtype == "bfloat16" and has_bias else "false"}
        && reduction_policy == jittor::BF16_ALLOW_REDUCED;
    static JtLtChoice choices[9];
    static uint32_t previous_alignments[9][4] = {{}};
    uint32_t alignments[4] = {{}};
    bool alignment_changed = false;
    if (native_bias) {{
        alignments[0] = jt_lt_alignment(in1_p);
        alignments[1] = jt_lt_alignment(in0_p);
        alignments[2] = jt_lt_alignment(out0_p);
        // Native gemm_and_bias derives D alignment from the bias pointer.
        alignments[3] = jt_lt_alignment({"in2_p" if has_bias else "out0_p"});
        for (int k = 0; k < 4; ++k)
            alignment_changed |= alignments[k] != previous_alignments[choice_slot][k];
    }}
    JtLtChoice& choice = choices[choice_slot];
    if (!choice.ready || alignment_changed) {{
        choice.ready = false;
        choice.usable = false;
        size_t limit = native_bias ? {_BF16_BIAS_WORKSPACE} : {_WORKSPACE};
        JtLtWorkspace probe(limit);
        void* ws = probe.ptr;
        size_t wsize = ws ? limit : 0;
        cublasLtMatmulPreference_t pref = nullptr;
        cublasLtMatmulPreferenceCreate(&pref);
        cublasLtMatmulPreferenceSetAttribute(
            pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &wsize, sizeof(wsize));
        jittor::cublaslt_bf16_reduction_preference(pref, {forward_reduction});
        if (native_bias) {{
            const cublasLtMatmulPreferenceAttributes_t attrs[4] = {{
                CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES,
                CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_B_BYTES,
                CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_C_BYTES,
                CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_D_BYTES
            }};
            for (int k = 0; k < 4; ++k) {{
                checkCudaErrors(cublasLtMatmulPreferenceSetAttribute(pref, attrs[k],
                                                     &alignments[k], sizeof(uint32_t)));
                previous_alignments[choice_slot][k] = alignments[k];
            }}
        }}
        cublasLtMatmulHeuristicResult_t cand[{_CANDIDATES}];
        int found = 0;
        cublasStatus_t heuristic_status = cublasLtMatmulAlgoGetHeuristic(
            lt, op, la, lb, lc, lc, pref,
            native_bias ? 1 : {_CANDIDATES}, cand, &found);
        if (native_bias) {{
            // Match Native's preference and first-candidate selection.
            // Sorting this candidate set changed the rounded BF16 dot product.
            checkCudaErrors(heuristic_status);
            if (found > 0 && cand[0].state == CUBLAS_STATUS_SUCCESS
                    && cand[0].workspaceSize <= wsize) {{
                choice.algo = cand[0].algo;
                choice.workspace = cand[0].workspaceSize;
                choice.usable = true;
            }}
        }} else {{
        // A wall-clock winner changes with process timing. For the same
        // shape/weights, split-K 28 and 32 rounded logits differently. Keep
        // the cuBLASLt capability probe, then select by algorithm config.
        // This makes the result independent of candidate timing and order.
        const cublasLtMatmulAlgoConfigAttributes_t attrs[7] = {{
            CUBLASLT_ALGO_CONFIG_SPLITK_NUM, CUBLASLT_ALGO_CONFIG_ID,
            CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, CUBLASLT_ALGO_CONFIG_TILE_ID,
            CUBLASLT_ALGO_CONFIG_STAGES_ID, CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING,
            CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION
        }};
        int best_key[7] = {{}};
        bool have_rank = false;
        for (int c = 0; c < found; c++) {{
            auto once = [&]() {{
                return cublasLtMatmul(lt, op, &alpha, in1_p, la, in0_p, lb, &beta,
                                      out0_p, lc, out0_p, lc, &cand[c].algo,
                                      ws, wsize, cudaStreamPerThread);
            }};
            if (once() != CUBLAS_STATUS_SUCCESS) continue;
            if (cudaDeviceSynchronize() != cudaSuccess) continue;
            int key[7] = {{}};
            bool attributes_ok = true;
            for (int k = 0; k < 7; k++) {{
                size_t got = 0;
                if (cublasLtMatmulAlgoConfigGetAttribute(&cand[c].algo, attrs[k],
                        &key[k], sizeof(key[k]), &got) != CUBLAS_STATUS_SUCCESS
                        || got != sizeof(key[k])) {{
                    attributes_ok = false;
                    break;
                }}
            }}
            if (!attributes_ok) continue;
            bool better = !have_rank;
            bool equal = have_rank;
            if (have_rank) {{
                for (int k = 0; k < 7; k++) {{
                    if (key[k] != best_key[k]) {{
                        better = key[k] < best_key[k];
                        equal = false;
                        break;
                    }}
                }}
                if (equal && cand[c].workspaceSize < choice.workspace) better = true;
            }}
            if (better) {{
                for (int k = 0; k < 7; k++) best_key[k] = key[k];
                have_rank = true;
                choice.algo = cand[c].algo;
                choice.workspace = cand[c].workspaceSize;
                choice.usable = true;
            }}
        }}
        }}
        checkCudaErrors(cublasLtMatmulPreferenceDestroy(pref));
        // Commit only a completed selection; exceptions must retry the query.
        choice.ready = true;
        // Task-isolated diagnostic: observe the already selected algorithm.
        // This runs after timing and never changes the choice or GEMM inputs.
        int algo_id = -1, split_k = -1, reduction = -1;
        size_t got = 0;
        if (choice.usable) {{
            cublasLtMatmulAlgoConfigGetAttribute(&choice.algo, CUBLASLT_ALGO_CONFIG_ID,
                                                 &algo_id, sizeof(algo_id), &got);
            cublasLtMatmulAlgoConfigGetAttribute(&choice.algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM,
                                                 &split_k, sizeof(split_k), &got);
            cublasLtMatmulAlgoConfigGetAttribute(&choice.algo, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME,
                                                 &reduction, sizeof(reduction), &got);
        }}
        fprintf(stderr, "JT_LT_CHOICE rows=%d cin=%d cout=%d tier=%d reduction_policy=%d usable=%d id=%d splitk=%d reduction=%d workspace=%zu\\n",
                rows, cin, cout, tier, reduction_policy, (int)choice.usable, algo_id, split_k,
                reduction, choice.workspace);
        fflush(stderr);
    }}

    { _LATE_BIAS if late_bias else "" }
    if (choice.usable) {{
        JtLtWorkspace workspace(choice.workspace);
        checkCudaErrors(cublasLtMatmul(lt, op, &alpha, in1_p, la, in0_p, lb, &beta,
                       out0_p, lc, out0_p, lc, &choice.algo,
                       workspace.ptr, workspace.ptr ? choice.workspace : 0,
                       cudaStreamPerThread));
    }} else {{
{fallback}
    }}
    """


#: The share of the L2 cache an output gradient may fill and still have its
#: bias gradient folded into the weight gradient's GEMM; see the module notes.
_FOLD_L2_FRACTION = 0.75

#: The L2 cache of each CUDA device, by ordinal, as the driver reports it.
_L2_BYTES = {}


def _l2_bytes():
    """The current CUDA device's L2 cache in bytes, or 0 if the driver cannot say."""
    index = int(jt.core.current_device())
    if index in _L2_BYTES:
        return _L2_BYTES[index]
    import ctypes
    size = 0
    try:
        driver = ctypes.CDLL("nvcuda" if os.name == "nt" else "libcuda.so.1")
    except OSError:
        driver = None
    if driver is not None:
        dev, value = ctypes.c_int(0), ctypes.c_int(0)
        # CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE
        if (driver.cuInit(0) == 0 and driver.cuDeviceGet(ctypes.byref(dev), index) == 0
                and driver.cuDeviceGetAttribute(ctypes.byref(value), 38, dev) == 0):
            size = int(value.value)
    _L2_BYTES[index] = size
    return size


#: The three products of a linear layer in cuBLAS's column-major terms, the
#: row-major operands being `x` [rows, cin], `W` [cout, cin], `g` [rows, cout]:
#:   fwd  y  = x W^T   inputs (x, W)
#:   dx   dx = g W     inputs (g, W)
#:   dw   dW = g^T x   inputs (x, g) -- computed as dW^T = x^T g, so the bias
#:                     gradient, B summed over k, is BGRADB
#: Each is (m, n, k, A, op(A), A's stored rows and columns, B, op(B), B's
#: stored rows and columns); a stored matrix's leading dimension is its rows,
#: and C's is m.
_GEMMS = {
    "fwd": ("cout", "rows", "cin", "in1_p", "CUBLAS_OP_T", "cin", "cout",
            "in0_p", "CUBLAS_OP_N", "cin", "rows"),
    "dx": ("cin", "rows", "cout", "in1_p", "CUBLAS_OP_N", "cin", "cout",
           "in0_p", "CUBLAS_OP_N", "cout", "rows"),
    "dw": ("cin", "cout", "rows", "in0_p", "CUBLAS_OP_N", "cin", "rows",
           "in1_p", "CUBLAS_OP_T", "cout", "rows"),
}


@functools.lru_cache(maxsize=256)
def _gemm_source(kind, rows, cin, cout, dtype, fold_bias=False):
    ct, kt = _LT_TYPES[dtype]
    m, n, k, a, ta, a_rows, a_cols, b, tb, b_rows, b_cols = _GEMMS[kind]
    lda, ldb, ldc = a_rows, b_rows, m
    fold_bias = fold_bias and kind == "dw"
    epilogue = "CUBLASLT_EPILOGUE_BGRADB" if fold_bias else "CUBLASLT_EPILOGUE_DEFAULT"
    column_sum = (f"jt_lt_column_sum<{kt}><<<(cout + 255) / 256, 256>>>(\n"
                  f"            ({kt}*)in1_p, ({kt}*)out1_p, rows, cout);") if fold_bias else ""
    bias_pointer = ("void* biasp = (void*)out1_p;\n    cublasLtMatmulDescSetAttribute(op, "
                    "CUBLASLT_MATMUL_DESC_BIAS_POINTER, &biasp, sizeof(biasp));") if fold_bias else ""

    return f"""
    const int rows = {rows}, cin = {cin}, cout = {cout};
    const float alpha = 1.0f, beta = 0.0f;
    cublasLtHandle_t lt = jt_lt_handle();
    int tier = {"jittor::float32_matmul_tier()" if dtype == "float32" else "0"};
    int reduction_policy = {"jittor::bf16_reduction_policy()" if dtype == "bfloat16" else "0"};
    int choice_slot = (tier < 0 || tier > 2 ? 0 : tier) * 3 + reduction_policy;
    cublasComputeType_t compute = tier == jittor::F32_HIGH ? CUBLAS_COMPUTE_32F_FAST_TF32
        : tier == jittor::F32_MEDIUM ? CUBLAS_COMPUTE_32F_FAST_16BF : CUBLAS_COMPUTE_32F;
    cublasLtMatmulDesc_t op = nullptr;
    cublasLtMatmulDescCreate(&op, compute, CUDA_R_32F);
    cublasOperation_t ta = {ta}, tb = {tb};
    cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta));
    cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb));
    cublasLtEpilogue_t ep = {epilogue};
    cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_EPILOGUE, &ep, sizeof(ep));
    {bias_pointer}
    cublasLtMatrixLayout_t la = nullptr, lb = nullptr, lc = nullptr;
    cublasLtMatrixLayoutCreate(&la, {ct}, {a_rows}, {a_cols}, {lda});
    cublasLtMatrixLayoutCreate(&lb, {ct}, {b_rows}, {b_cols}, {ldb});
    cublasLtMatrixLayoutCreate(&lc, {ct}, {m}, {n}, {ldc});

    JtLtWorkspace workspace({_WORKSPACE});
    void* ws = workspace.ptr;
    size_t wsize = ws ? (size_t){_WORKSPACE} : 0;
    auto once = [&](const cublasLtMatmulAlgo_t* algo) {{
        return cublasLtMatmul(lt, op, &alpha, {a}, la, {b}, lb, &beta,
                              out0_p, lc, out0_p, lc, algo, ws, wsize, cudaStreamPerThread);
    }};

    static JtLtChoice choices[9];
    JtLtChoice& choice = choices[choice_slot];
    if (!choice.ready) {{
        choice.ready = true;
        cublasLtMatmulPreference_t pref = nullptr;
        cublasLtMatmulPreferenceCreate(&pref);
        cublasLtMatmulPreferenceSetAttribute(
            pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &wsize, sizeof(wsize));
        jittor::cublaslt_bf16_reduction_preference(pref, reduction_policy);
        cublasLtMatmulHeuristicResult_t cand[{_CANDIDATES}];
        int found = 0;
        cublasLtMatmulAlgoGetHeuristic(lt, op, la, lb, lc, lc, pref,
                                       {_CANDIDATES}, cand, &found);
        cudaEvent_t beg, end;
        cudaEventCreate(&beg); cudaEventCreate(&end);
        float best = 1e30f;
        for (int c = 0; c < found; c++) {{
            if (once(&cand[c].algo) != CUBLAS_STATUS_SUCCESS) continue;
            cudaDeviceSynchronize();
            cudaEventRecord(beg, cudaStreamPerThread);
            for (int r = 0; r < 3; r++) once(&cand[c].algo);
            cudaEventRecord(end, cudaStreamPerThread);
            if (cudaEventSynchronize(end) != cudaSuccess) continue;
            float ms = 0.0f;
            cudaEventElapsedTime(&ms, beg, end);
            if (ms > 0.0f && ms < best) {{
                best = ms;
                choice.algo = cand[c].algo;
                choice.usable = true;
            }}
        }}
        cudaEventDestroy(beg); cudaEventDestroy(end);
        cublasLtMatmulPreferenceDestroy(pref);
    }}

    if (choice.usable) {{
        checkCudaErrors(once(&choice.algo));
    }} else {{
        cublasHandle_t h = jt_blas_handle();
        jittor::CublasBf16ReductionGuard reduction_guard(h, {"true" if dtype == "bfloat16" else "false"});
        checkCudaErrors(cublasGemmEx(h, {ta}, {tb}, {m}, {n}, {k}, &alpha,
                     {a}, {ct}, {lda}, {b}, {ct}, {ldb}, &beta, out0_p, {ct}, {ldc},
                     compute, CUBLAS_GEMM_DEFAULT));
        reduction_guard.restore();
        {column_sum}
    }}

    cublasLtMatrixLayoutDestroy(la);
    cublasLtMatrixLayoutDestroy(lb);
    cublasLtMatrixLayoutDestroy(lc);
    cublasLtMatmulDescDestroy(op);
    """


def _rows_of(t):
    rows = 1
    for d in t.shape[:-1]:
        rows *= int(d)
    return rows


def lt_linear_gemm_cuda(kind, a, b, rows, cin, cout):
    """One product of a linear layer through cuBLASLt, the algorithm picked by
    timing once per shape; see `_GEMMS` for `kind` and its operands. Returns
    [rows, cout] for fwd, [rows, cin] for dx, [cout, cin] for dw."""
    dtype = _jittor_dtype_name(a.dtype)
    shape = {"fwd": list(a.shape[:-1]) + [cout], "dx": list(a.shape[:-1]) + [cin],
             "dw": [cout, cin]}[kind]
    return jt.code(shape, dtype, [a, b], cuda_header=_WGRAD_HEADER,
                   cuda_src=_gemm_source(kind, rows, cin, cout, dtype))


def lt_linear_wgrad_cuda(x, grad, fold_bias=True):
    """dW of `x @ W.T + b` for the output gradient `grad` -- and db with it,
    from the same cuBLASLt call, when `fold_bias`.

    `x` and `grad` are dense, of one dtype, with the rows in their leading
    dimensions; dW is [cout, cin] and db [cout], in that dtype. Returns
    (dW, db), or dW alone without `fold_bias`.
    """
    cin, cout = int(x.shape[-1]), int(grad.shape[-1])
    rows = _rows_of(x)
    if not fold_bias:
        return lt_linear_gemm_cuda("dw", x, grad, rows, cin, cout)
    dtype = _jittor_dtype_name(x.dtype)
    return jt.code([(cout, cin), (cout,)], [dtype, dtype], [x, grad], cuda_header=_WGRAD_HEADER,
                   cuda_src=_gemm_source("dw", rows, cin, cout, dtype, True))


class _LtLinearProduct(jt.Function):
    """`x @ W.T` -- each of its three products a cuBLASLt GEMM picked by
    timing -- whose backward also answers for the bias added after it.

    The bias, when there is one, is an input so that its gradient comes from
    here -- folded into the weight gradient's GEMM, or summed where that is
    cheaper; the caller adds a detached copy of it. Adding it in here instead
    would make the sum this Function's output -- and a Function's output is a
    tape, which shares its input's storage, so the sum would have to be
    written out rather than fused into whatever reads it.
    """

    def execute(self, x, weight, *bias):
        self.x, self.weight, self.has_bias = x, weight, bool(bias)
        self.wants_dx = not x.is_stop_grad()
        self.rows, self.cout, self.cin = _rows_of(x), int(weight.shape[0]), int(weight.shape[1])
        return lt_linear_gemm_cuda("fwd", x, weight, self.rows, self.cin, self.cout)

    def grad(self, grad):
        if grad is None:
            return (None, None) + (None,) * self.has_bias
        x, rows, cin, cout = self.x, self.rows, self.cin, self.cout
        dense = (_jittor_dtype_name(grad.dtype) == _jittor_dtype_name(x.dtype)
                 and grad._storage_is_contiguous() and x._storage_is_contiguous())
        db = None
        if not dense:
            rows_x = x.reshape((-1, cin))
            rows_g = grad.reshape((-1, cout))
            dw = jt.nn.matmul(rows_g.transpose(), rows_x)
            if self.has_bias:
                db = rows_g.sum(0)
            dx = jt.nn.matmul(grad, self.weight) if self.wants_dx else None
        else:
            if self.has_bias and grad.nbytes <= _l2_bytes() * _FOLD_L2_FRACTION:
                dw, db = lt_linear_wgrad_cuda(x, grad)
            else:
                dw = lt_linear_gemm_cuda("dw", x, grad, rows, cin, cout)
                if self.has_bias:
                    # Over the leading dimensions as they are: a reshape in
                    # between keeps the sum out of the kernel producing `grad`.
                    db = grad.sum(tuple(range(grad.ndim - 1)))
            dx = lt_linear_gemm_cuda("dx", grad, self.weight, rows, cin, cout) \
                if self.wants_dx else None
        return (dx, dw) + ((db,) if self.has_bias else ())


def _supports_training(x, weight, bias):
    if not jt.flags.use_cuda or jt.flags.no_grad or not _CUDA_BUILD:
        return False
    if not (isinstance(x, jt.Var) and isinstance(weight, jt.Var)):
        return False
    if bias is not None and not isinstance(bias, jt.Var):
        return False
    if not _on_the_device(*(x, weight) if bias is None else (x, weight, bias)):
        return False
    # A frozen weight leaves only the input gradient, which the portable path
    # serves as well; an autocast register casts inside the portable path,
    # which this does not reproduce.
    if weight.is_stop_grad() or jt.flags.amp_reg:
        return False
    dtype = _jittor_dtype_name(x.dtype)
    if dtype not in _LT_TYPES or _jittor_dtype_name(weight.dtype) != dtype:
        return False
    if bias is not None and (_jittor_dtype_name(bias.dtype) != dtype or len(bias.shape) != 1
                             or int(bias.shape[0]) != int(weight.shape[0])):
        return False
    if len(weight.shape) != 2 or len(x.shape) < 2:
        return False
    cout, cin = int(weight.shape[0]), int(weight.shape[1])
    if int(x.shape[-1]) != cin or not x._storage_is_contiguous():
        return False
    rows = _rows_of(x)
    # The route costs a Function call -- tapes, a context, a second operator
    # in the backward -- about 70 us of host time a layer, forward and
    # backward together. A product too small for a better GEMM or for its
    # bias sum to matter pays that for nothing: a DDPM UNet's forty-odd
    # 16-row time-embedding projections made its eager step 64.0 -> 68.3 ms
    # at an unchanged device time.
    return rows >= _MIN_ROWS and rows * cin * cout >= _MIN_PRODUCT


#: The smallest problem the training route takes: rows, and rows x cin x cout.
_MIN_ROWS = 1024
_MIN_PRODUCT = 1 << 28


def lt_linear_train_cuda(x, weight, bias=None):
    """`x @ weight.T (+ bias)` for a call that records gradients, its three
    GEMMs picked by timing and its bias gradient folded into the weight
    gradient's where that pays, or None if this cannot serve it.

    cuBLAS's heuristic pick is not the fastest for every shape: Qwen3's MLP
    weight gradients, [1024, 3072] over 2048 rows, ran 219 us against the
    172 of the best of cuBLASLt's candidates, and its 151936-wide output
    projection 8.23 ms against 7.50."""
    if not _supports_training(x, weight, bias):
        return None
    if bias is None:
        return _LtLinearProduct.apply(x, weight)
    return _LtLinearProduct.apply(x, weight, bias) + bias.detach()


def _supports_full_reduction_bf16_backward(x, weight, bias):
    # This explicit mode uses the same FP32-reduction Lt forward regardless
    # of autograd eligibility. Other dtypes and the default mode keep their
    # established routes. Weight adjoints use the qualified strict Lt
    # product; the bias rule and separate policy-2 admission remain intact.
    return (isinstance(x, jt.Var) and isinstance(weight, jt.Var)
            and isinstance(bias, jt.Var)
            and int(jt.flags.amp_reg) in (0, int(jt.amp_flags.prefer_bfloat16))
            and all(_jittor_dtype_name(v.dtype) == "bfloat16"
                    for v in (x, weight, bias))
            and jt.core.bf16_reduction_state() == 1
            and get_library_ops("cublas") is not None
            and _output_requires_grad(x, weight, bias)
            and _supports(x, weight, bias, allow_grad=True))


class _FullReductionBf16Linear(jt.Function):
    """Lt bias epilogue with captured precision and native bias adjoint."""

    def execute(self, x, weight, bias):
        self.precision_snapshot = jt.core._get_float32_precision()
        self.saved = (x, weight, bias)
        self.wants = tuple(bool(value.requires_grad) for value in self.saved)
        self.cublas_ops = get_library_ops("cublas")
        return _lt_linear_forward(x, weight, bias)

    def grad(self, grad):
        if grad is None:
            return None, None, None
        x, weight, bias = self.saved
        # Match the old BF16 accumulator graph, including its cast boundary:
        # output BF16 -> FP32 cotangent; GEMM adjoints cast it back to BF16,
        # whereas the bias reduction stays FP32 until the bias-cast adjoint.
        # These are native differentiable ops, and Function rebinds saved
        # inputs to their original graphs for higher-order derivatives.
        core = jt.core
        previous_precision = core._get_float32_precision()
        # A frontend callback can re-read mutable Torch flags before entering
        # this method. Native Var scopes leave precision untouched, so all
        # adjoints below retain the forward's captured policy, even if those
        # flags changed between forward and backward.
        frontend_token = core._set_tensor_frontend_type(jt.Var)
        try:
            core._reset_float32_precision(self.precision_snapshot)
            with jt.flag_scope(amp_reg=0):
                wide = grad.float32()
                gemm_grad = wide.bfloat16().contiguous()
                ops = self.cublas_ops
                if self.wants[0]:
                    # The same strict product as the biasless Linear owns dX.
                    # Bias participates only in forward and its original sum;
                    # no zero-bias GEMM or alternate bias rule is added.
                    dx = lt_linear_biasless_cuda(gemm_grad, weight.transpose(0, 1).contiguous())
                    if dx is None:
                        dx = ops.cublas_matmul(gemm_grad, weight.contiguous(), False, False, False)
                    dx = dx.reshape(x.shape)
                else:
                    dx = None
                dw = _full_reduction_bf16_weight_adjoint(gemm_grad, x) \
                    if self.wants[1] else None
                db = wide.sum(tuple(range(wide.ndim - 1))).cast(bias.dtype) \
                    if self.wants[2] else None
        finally:
            # Restore precision while the native frontend is still active.
            try:
                core._reset_float32_precision(previous_precision)
            finally:
                core._reset_tensor_frontend_type(frontend_token)
        return dx, dw, db


def _supports_full_reduction_bf16_biasless(x, weight, *, require_forward_scale=True):
    """Dense BF16 computation under native/BF16 AMP and full reduction.

    AMP64 can read FP32 parameter/input storage through differentiable BF16
    casts. Qualify the ORIGINAL operands before any cast can hide a layout or
    dtype exclusion; the raw Lt kernel still receives BF16 pointers only.
    """
    if not jt.flags.use_cuda or not _CUDA_BUILD:
        return False
    if not isinstance(x, jt.Var) or not isinstance(weight, jt.Var):
        return False
    if int(jt.flags.amp_reg) not in (0, int(jt.amp_flags.prefer_bfloat16)):
        return False
    allowed_storage = ("float32", "bfloat16") if int(jt.flags.amp_reg) == int(
        jt.amp_flags.prefer_bfloat16) else ("bfloat16",)
    if any(_jittor_dtype_name(v.dtype) not in allowed_storage for v in (x, weight)):
        return False
    if compute_dtype_name(x, weight) != "bfloat16" or jt.core.bf16_reduction_state() != 1:
        return False
    if not _on_the_device(x, weight):
        return False
    if not all(v._storage_is_contiguous() for v in (x, weight)):
        return False
    if len(weight.shape) != 2 or len(x.shape) < 2:
        return False
    if (int(x.shape[-1]) != int(weight.shape[1])
            or int(weight.shape[0]) <= 0 or int(weight.shape[1]) <= 0):
        return False
    rows = _rows_of(x)
    if rows <= 0:
        return False
    if require_forward_scale and rows * int(weight.shape[0]) * int(weight.shape[1]) < (1 << 18):
        return False
    return get_library_ops("cublas", load=True) is not None


def _lt_linear_biasless_forward(x, weight):
    # Both operands already have the original BF16 storage. Do not synthesize
    # a bias or an epilogue input: DEFAULT is the real two-input GEMM.
    shape = [int(d) for d in x.shape]
    rows, cin, cout = _rows_of(x), int(weight.shape[1]), int(weight.shape[0])
    with jt.flag_scope(amp_reg=0):
        return jt.code(shape[:-1] + [cout], "bfloat16", [x, weight],
                       cuda_header=_HEADER + "\n#include <stdexcept>\n",
                       cuda_src=_source(rows, cin, cout, "bfloat16", has_bias=False))


class _FullReductionBf16BiaslessLinear(jt.Function):
    """Strict two-input Lt forward with differentiable full-reduction adjoints."""

    def execute(self, x, weight):
        self.precision_snapshot = jt.core._get_float32_precision()
        self.saved = (x, weight)
        self.wants = tuple(bool(value.requires_grad) for value in self.saved)
        self.cublas_ops = get_library_ops("cublas")
        return _lt_linear_biasless_forward(x, weight)

    def grad(self, grad):
        if grad is None:
            return None, None
        x, weight = self.saved
        core = jt.core
        previous_precision = core._get_float32_precision()
        frontend_token = core._set_tensor_frontend_type(jt.Var)
        try:
            core._reset_float32_precision(self.precision_snapshot)
            with jt.flag_scope(amp_reg=0):
                gemm_grad = grad.float32().bfloat16().contiguous()
                ops = self.cublas_ops
                dx = None
                if self.wants[0] and getattr(self, "classic_input_adjoint", False):
                    # The small Linear keeps its established forward and dX.
                    dx = ops.cublas_matmul(
                        gemm_grad, weight.contiguous(), False, False, False).reshape(x.shape)
                elif self.wants[0]:
                    # Reuse the differentiable two-input strict Lt product for
                    # dX as well; its Function keeps the higher-order path.
                    dx = lt_linear_biasless_cuda(
                        gemm_grad, weight.transpose(0, 1).contiguous())
                    if dx is None:
                        dx = ops.cublas_matmul(
                            gemm_grad, weight.contiguous(), False, False, False)
                    dx = dx.reshape(x.shape)
                # The direct strict product flattens all leading rows and
                # preserves the original rank-2 weight-gradient shape.
                dw = _full_reduction_bf16_weight_adjoint(gemm_grad, x) \
                    if self.wants[1] else None
        finally:
            try:
                core._reset_float32_precision(previous_precision)
            finally:
                core._reset_tensor_frontend_type(frontend_token)
        return dx, dw



class _FullReductionBf16ClassicLinear(_FullReductionBf16BiaslessLinear):
    """Small Linear: original classic forward/dX, strict weight adjoint only."""

    def execute(self, x, weight):
        self.precision_snapshot = jt.core._get_float32_precision()
        self.saved = (x, weight)
        self.wants = tuple(bool(value.requires_grad) for value in self.saved)
        self.cublas_ops = get_library_ops("cublas")
        self.classic_input_adjoint = True
        with jt.flag_scope(amp_reg=0):
            return self.cublas_ops.cublas_matmul(x, weight, False, True, False)


def _lt_bf16_weight_adjoint_forward(grad, x):
    rows, cin, cout = int(x.shape[0]), int(x.shape[1]), int(grad.shape[1])
    return jt.code([cout, cin], "bfloat16", [grad, x],
                   cuda_header=_HEADER + "\n#include <stdexcept>\n",
                   cuda_src=_source(cout, rows, cin, "bfloat16", has_bias=False,
                                    weight_adjoint_layout=True))


class _FullReductionBf16WeightAdjoint(jt.Function):
    """Natural-layout dW with differentiable G and X for mixed derivatives."""

    def execute(self, grad, x):
        self.precision_snapshot = jt.core._get_float32_precision()
        self.saved = (grad, x)
        self.wants = tuple(bool(value.requires_grad) for value in self.saved)
        return _lt_bf16_weight_adjoint_forward(grad, x)

    def grad(self, grad):
        if grad is None:
            return None, None
        g, x = self.saved
        core = jt.core
        previous_precision = core._get_float32_precision()
        frontend_token = core._set_tensor_frontend_type(jt.Var)
        try:
            core._reset_float32_precision(self.precision_snapshot)
            with jt.flag_scope(amp_reg=0):
                h = grad.float32().bfloat16().contiguous()
                # dG=X@H.T; dX=G@H. The existing strict Function keeps
                # the graph connected to both inputs and the external H.
                dg = _FullReductionBf16BiaslessLinear.apply(x, h) if self.wants[0] else None
                dx = _FullReductionBf16BiaslessLinear.apply(
                    g, h.transpose(0, 1).contiguous()) if self.wants[1] else None
        finally:
            try:
                core._reset_float32_precision(previous_precision)
            finally:
                core._reset_tensor_frontend_type(frontend_token)
        return dg, dx


def _full_reduction_bf16_weight_adjoint(grad, x):
    """dW=G.T@X using original dense G/X and full FP32 Lt reduction."""
    g = grad.reshape((-1, int(grad.shape[-1]))).contiguous()
    x = x.reshape((-1, int(x.shape[-1]))).contiguous()
    qualified = (jt.flags.use_cuda and _CUDA_BUILD and int(jt.flags.amp_reg) == 0
                 and jt.core.bf16_reduction_state() == 1
                 and all(_jittor_dtype_name(v.dtype) == "bfloat16" for v in (g, x))
                 and _on_the_device(g, x)
                 and all(v._storage_is_contiguous() for v in (g, x))
                 and int(g.shape[0]) == int(x.shape[0])
                 and min(int(g.shape[0]), int(g.shape[1]), int(x.shape[1])) > 0)
    if not qualified:
        raise RuntimeError("full-reduction BF16 weight adjoint requires qualified CUDA operands")
    if _output_requires_grad(g, x):
        return _FullReductionBf16WeightAdjoint.apply(g, x)
    return _lt_bf16_weight_adjoint_forward(g, x)


def lt_linear_biasless_cuda(x, weight):
    """Explicit full-reduction BF16 Linear without a bias, or None."""
    if not _supports_full_reduction_bf16_biasless(x, weight, require_forward_scale=False):
        return None
    forward_scale = _rows_of(x) * int(weight.shape[0]) * int(weight.shape[1]) >= (1 << 18)
    small_weight_adjoint = (not forward_scale and _output_requires_grad(x, weight)
                            and bool(weight.requires_grad))
    if not forward_scale and not small_weight_adjoint:
        return None
    # Follow native AMP's compute dtype without replacing Parameters. The
    # ordinary cast adjoint restores each leaf's original storage dtype; the
    # BF16 Function keeps differentiable full-reduction adjoints.
    if _jittor_dtype_name(x.dtype) != "bfloat16":
        x = x.bfloat16()
    if _jittor_dtype_name(weight.dtype) != "bfloat16":
        weight = weight.bfloat16()
    if small_weight_adjoint:
        return _FullReductionBf16ClassicLinear.apply(x, weight)
    if _output_requires_grad(x, weight):
        return _FullReductionBf16BiaslessLinear.apply(x, weight)
    return _lt_linear_biasless_forward(x, weight)


def lt_linear_cuda(x, weight, bias):
    """Fused bias Linear with native adjoints for eligible BF16 inputs."""
    if _supports(x, weight, bias):
        return _lt_linear_forward(x, weight, bias)
    # Reentrant checkpointing replays a frozen projection with a live input.
    # Keep the inference Lt bias epilogue on replay. Only dX is required,
    # and its native GEMM uses the precision captured during this forward.
    frozen_replay = (
        jt.flags.use_cuda and _CUDA_BUILD and not jt.flags.no_grad
        and int(jt.flags.amp_reg) in (0, int(jt.amp_flags.prefer_bfloat16))
        and jt.core.bf16_reduction_state() == 0
        and all(isinstance(v, jt.Var) and _jittor_dtype_name(v.dtype) == "bfloat16"
                for v in (x, weight, bias))
        and x.requires_grad and not weight.requires_grad and not bias.requires_grad
        and get_library_ops("cublas") is not None
        and _supports(x, weight, bias, allow_grad=True)
    )
    if frozen_replay or _supports_full_reduction_bf16_backward(x, weight, bias):
        return _FullReductionBf16Linear.apply(x, weight, bias)
    return None


def _lt_linear_forward(x, weight, bias):
    # Dense leading axes are already the GEMM's [rows, cin] matrix; the
    # output preserves them without extra flatten/unflatten graph nodes.
    shape = [int(d) for d in x.shape]
    cout = int(weight.shape[0])
    cin = int(weight.shape[1])
    rows = 1
    for d in shape[:-1]:
        rows *= int(d)
    # The truth of this op is `linear()`'s answer, so the operands are cast to
    # exactly what the portable path would cast them to and nothing here
    # second-guesses the dtype. Under an autocast scope that is float16 for all
    # three; with no scope it is float32 and the casts are no-ops.
    dtype = compute_dtype_name(x, weight)
    late_bias = (
        cin == cout == 3584 and dtype == "bfloat16"
        and os.environ.get("JT_BF16_LATE_BIAS_3584") == "1"
        and not weight.requires_grad and not bias.requires_grad
        and all(_jittor_dtype_name(v.dtype) == dtype for v in (x, weight, bias))
    )
    if _jittor_dtype_name(x.dtype) != dtype:
        x = x.cast(dtype)
    if _jittor_dtype_name(weight.dtype) != dtype:
        weight = weight.cast(dtype)
    if _jittor_dtype_name(bias.dtype) != dtype:
        bias = bias.cast(dtype)
    return jt.code(shape[:-1] + [cout], dtype, [x, weight, bias],
                   cuda_header=_HEADER + (_LATE_HEADER if late_bias else ""),
                   cuda_src=_source(rows, cin, cout, dtype, late_bias=late_bias))


__all__ = ["lt_linear_cuda", "lt_linear_biasless_cuda", "lt_linear_train_cuda", "lt_linear_wgrad_cuda",
           "compute_dtype_name"]
