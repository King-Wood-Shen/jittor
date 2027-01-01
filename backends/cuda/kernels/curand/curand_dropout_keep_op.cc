// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions in LICENSE.txt.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include "core/var.h"
#include "runtime/device.h"
#include "runtime/rematerialization_scope.h"
#include "curand_dropout_keep_op.h"
#include "curand_wrapper.h"
#include "helper_cuda.h"
#include <cuda_runtime.h>
#ifdef JIT_cuda
#include <curand_kernel.h>
#endif

namespace jittor {
#ifndef JIT
CurandDropoutKeepOp::CurandDropoutKeepOp(Var* x, double dropout_probability)
    : x(x), keep_probability(float(1.0-dropout_probability)),
      preserve_rng(rematerialization_preserves_rng()) {
    USER_CHECK(construction_target_backend(x) == BackendId::Cuda)
        << "Philox dropout mask requires CUDA placement";
    USER_CHECK(x->is_contiguous() && (x->dtype() == ns_float32 ||
               (x->dtype() == ns_float16 && x->num % 8 == 0)))
        << "Philox dropout mask requires contiguous float32 or vectorizable float16 input";
    USER_CHECK(std::isfinite(dropout_probability) && dropout_probability > 0.0
               && dropout_probability < 1.0) << "Dropout probability must be in (0,1)";
    set_flag(OpFlags::_cpu, 0);
    set_flag(OpFlags::_cuda, 1);
    output = create_output(x->shape, ns_uint8);
    const int64 n = x->num;
    if (n == 0) return;
    cudaDeviceProp properties;
    checkCudaErrors(cudaGetDeviceProperties(&properties, current_device()));
    const int block = 256;
    const int64 limit = properties.multiProcessorCount
        * (properties.maxThreadsPerMultiProcessor / block);
    USER_CHECK(limit > 0) << "CUDA device cannot launch dropout blocks";
    grid_blocks = int(std::min((n-1)/block+1, limit));
    increment = ((n-1)/(int64(block)*grid_blocks*4)+1)*4;
    // Reserve at issue time, including unused draws and reverse read order.
    // Geometry is metadata only; no input materialization is needed here.
    const auto span = curand_reserve_philox(increment);
    seed = static_cast<uint64>(span.at(0));
    offset = static_cast<uint64>(span.at(1));
}

void CurandDropoutKeepOp::jit_prepare(JK& jk) {
    jk << "«T:uint8";
}
#else
#ifdef JIT_cuda
// Match the public CUDA dropout protocol: one Philox subsequence per thread.
// Vector4 writes consecutive lanes. Scalar writes four grid-strided lanes.
// Vector2 follows the fixed native uniform4 consumption (two values used).
template<int VEC>
__global__ static void dropout_keep_kernel(uint8* keep, index_t n, float p,
        unsigned long long seed, unsigned long long offset) {
    const index_t tid = (index_t)blockIdx.x * blockDim.x + threadIdx.x;
    const index_t stride = (index_t)blockDim.x * gridDim.x;
    curandStatePhilox4_32_10_t state;
    curand_init(seed, tid, offset, &state);
    if (VEC > 1) {
        for (index_t base = tid * VEC; base < n; base += stride * VEC) {
            float4 random = curand_uniform4(&state);
            keep[base] = random.x < p;
            keep[base+1] = random.y < p;
            if (VEC >= 4) {
                keep[base+2] = random.z < p;
                keep[base+3] = random.w < p;
            }
            if (VEC == 8) {
                const float4 next = curand_uniform4(&state);
                keep[base+4] = next.x < p;
                keep[base+5] = next.y < p;
                keep[base+6] = next.z < p;
                keep[base+7] = next.w < p;
            }
        }
    } else {
        const index_t rounds = (n-1)/(stride*4)+1;
        for (index_t round = 0; round < rounds; ++round) {
            const index_t base = tid + round * stride * 4;
            float4 random = curand_uniform4(&state);
            if (base < n) keep[base] = random.x < p;
            if (base+stride < n) keep[base+stride] = random.y < p;
            if (base+2*stride < n) keep[base+2*stride] = random.z < p;
            if (base+3*stride < n) keep[base+3*stride] = random.w < p;
        }
    }
}
#endif

void CurandDropoutKeepOp::jit_run() {
#ifdef JIT_cuda
    const index_t n = output->num;
    if (n == 0) return;
    const int block = 256;
    const index_t grid = grid_blocks;
    // Initial execution uses the constructor's call-ordered span. Preserved
    // rematerialization repeats it; unpreserved graph replay advances normally.
    if (executed && !preserve_rng) {
        const auto span = curand_reserve_philox(increment);
        seed = static_cast<uint64>(span.at(0));
        offset = static_cast<uint64>(span.at(1));
    }
    executed = true;
    auto* keep = output->ptr<uint8>();
    const auto address = reinterpret_cast<uintptr_t>(x->ptr<uint8>());
    if (x->dtype() == ns_float16) {
        USER_CHECK(address % 16 == 0 && n % 8 == 0)
            << "FP16 dropout vector requires 16-byte alignment";
        dropout_keep_kernel<8><<<(unsigned)grid, block>>>(keep, n, keep_probability, seed, offset);
        checkCudaErrors(cudaGetLastError());
        return;
    }
    int vector = 4;
    while (vector > 1 && (n % vector != 0 || address % (vector*sizeof(float)) != 0))
        vector /= 2;
    if (vector == 4)
        dropout_keep_kernel<4><<<(unsigned)grid, block>>>(keep, n, keep_probability, seed, offset);
    else if (vector == 2)
        dropout_keep_kernel<2><<<(unsigned)grid, block>>>(keep, n, keep_probability, seed, offset);
    else
        dropout_keep_kernel<1><<<(unsigned)grid, block>>>(keep, n, keep_probability, seed, offset);
    checkCudaErrors(cudaGetLastError());
#else
    USER_CHECK(false) << "Philox dropout mask has no CPU implementation";
#endif
}
#endif
} // namespace jittor
