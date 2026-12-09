#pragma once
// BF16 reduction controls belong to the handle used by the actual call.
#include "cublas_wrapper.h"
#include "runtime/float32_precision.h"
#if !defined(IS_ROCM) && CUDART_VERSION >= 11000
#include <cublasLt.h>
#endif

namespace jittor {

struct CublasBf16ReductionGuard {
    cublasHandle_t handle;
    bool changed = false;
    bool restricted_policy = false;
#if !defined(IS_ROCM) && CUDART_VERSION >= 11000
    cublasMath_t previous = CUBLAS_DEFAULT_MATH;
#endif
    explicit CublasBf16ReductionGuard(cublasHandle_t handle, bool bf16)
        : handle(handle) {
        if (!bf16) return;
        int policy = bf16_reduction_policy();
        USER_CHECK(policy != BF16_NO_SPLIT_K)
            << "BF16 no-split-K reduction requires cuBLASLt; classic cuBLAS GEMM cannot enforce it";
        if (policy == BF16_ALLOW_REDUCED) return;
#if !defined(IS_ROCM) && CUDART_VERSION >= 11000
        checkCudaErrors(cublasGetMathMode(handle, &previous));
        auto restricted = static_cast<cublasMath_t>(static_cast<unsigned>(previous)
            | static_cast<unsigned>(CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION));
        if (restricted != previous) {
            checkCudaErrors(cublasSetMathMode(handle, restricted));
            changed = true;
        }
        restricted_policy = true;
        LOGvvv << "cublas_bf16_reduction policy=" >> policy
            << "previous_math_mode=" >> static_cast<unsigned>(previous)
            << "effective_math_mode=" >> static_cast<unsigned>(restricted);
#else
        USER_CHECK(false) << "BF16 full-precision reduction requires CUDA 11 or newer NVIDIA cuBLAS";
#endif
    }
    void restore() {
#if !defined(IS_ROCM) && CUDART_VERSION >= 11000
        if (changed) {
            checkCudaErrors(cublasSetMathMode(handle, previous));
            changed = false;
        }
        if (restricted_policy) {
            LOGvvv << "cublas_bf16_reduction restored_math_mode=" >> static_cast<unsigned>(previous);
            restricted_policy = false;
        }
#endif
    }
    ~CublasBf16ReductionGuard() {
#if !defined(IS_ROCM) && CUDART_VERSION >= 11000
        // An exception from GEMM must still restore every previous math bit.
        // Normal calls use restore(), whose failure propagates to the caller.
        if (changed) peekCudaErrorsAlways(cublasSetMathMode(handle, previous));
#endif
    }
    CublasBf16ReductionGuard(const CublasBf16ReductionGuard&) = delete;
    CublasBf16ReductionGuard& operator=(const CublasBf16ReductionGuard&) = delete;
};

#if !defined(IS_ROCM) && CUDART_VERSION >= 11000
inline void cublaslt_bf16_reduction_preference(cublasLtMatmulPreference_t preference,
                                              int policy) {
    if (policy == BF16_ALLOW_REDUCED) return;
    uint32_t mask = policy == BF16_NO_SPLIT_K ? CUBLASLT_REDUCTION_SCHEME_NONE
        : CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE | CUBLASLT_REDUCTION_SCHEME_NONE;
    checkCudaErrors(cublasLtMatmulPreferenceSetAttribute(preference,
        CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK, &mask, sizeof(mask)));
}
#endif

} // namespace jittor
