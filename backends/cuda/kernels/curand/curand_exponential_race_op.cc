// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions in LICENSE.txt.
#include <algorithm>
#include <cmath>
#include <cfloat>
#include "core/var.h"
#include "runtime/device.h"
#include "runtime/rematerialization_scope.h"
#include "curand_exponential_race_op.h"
#include "curand_wrapper.h"
#include "helper_cuda.h"
#include <cuda_runtime.h>
#ifdef JIT_cuda
#include <curand_kernel.h>
#endif

namespace jittor {
#ifndef JIT
CurandExponentialRaceOp::CurandExponentialRaceOp(Var* x)
    : x(x),
      preserve_rng(rematerialization_preserves_rng()) {
    USER_CHECK(construction_target_backend(x) == BackendId::Cuda)
        << "CUDA exponential race requires CUDA placement";
    USER_CHECK(x->dtype() == ns_float32 && x->is_contiguous())
        << "CUDA exponential race requires contiguous float32 input";
    set_flag(OpFlags::_cpu, 0);
    set_flag(OpFlags::_cuda, 1);
    output = create_output(x->shape, ns_float64);
    const int64 n = x->num;
    if (n == 0) return;
    cudaDeviceProp properties;
    checkCudaErrors(cudaGetDeviceProperties(&properties, current_device()));
    const int block = 256;
    const int64 limit = properties.multiProcessorCount
        * (properties.maxThreadsPerMultiProcessor / block);
    USER_CHECK(limit > 0) << "CUDA device cannot launch sampling blocks";
    grid_blocks = int(std::min((n-1)/block+1, limit));
    increment = ((n-1)/(int64(block)*grid_blocks*4)+1)*4;
    // Reserve at issue time, including unused draws and reverse read order.
    // Geometry is metadata only; no input materialization is needed here.
    const auto span = curand_reserve_philox(increment);
    seed = static_cast<uint64>(span.at(0));
    offset = static_cast<uint64>(span.at(1));
}

void CurandExponentialRaceOp::jit_prepare(JK& jk) {
    jk << "«T:float64";
}
#else
#ifdef JIT_cuda
// One Philox subsequence per thread, four grid-strided draws per round.
// Positive weights divided by independent unit exponentials rank the same
// as U ** (1 / weight) without collapsing small weights to zero.
__global__ static void exponential_race_kernel(
        const float* weights, double* keys, index_t n,
        unsigned long long seed, unsigned long long offset) {
    const index_t tid = (index_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n) return;
    const index_t stride = (index_t)blockDim.x * gridDim.x;
    curandStatePhilox4_32_10_t state;
    curand_init(seed, tid, offset, &state);
    for (index_t base = tid; base < n; base += 4 * stride) {
        const float4 r = curand_uniform4(&state);
        const float draws[] = {r.x, r.y, r.z, r.w};
        #pragma unroll
        for (int lane = 0; lane < 4; ++lane) {
            const index_t i = base + lane * stride;
            if (i >= n) break;
            const float u = draws[lane];
            // cuRAND can return 1. Keep the exponential strictly positive.
            const float e = u >= 1.f - FLT_EPSILON / 2 ? FLT_EPSILON / 2 : -logf(u);
            // Preserve the ordering even near the limits of float32.
            keys[i] = double(weights[i]) / double(e);
        }
    }
}
#endif

void CurandExponentialRaceOp::jit_run() {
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
    exponential_race_kernel<<<(unsigned)grid, block>>>(
        x->ptr<float>(), output->ptr<double>(), n, seed, offset);
    checkCudaErrors(cudaGetLastError());
#else
    USER_CHECK(false) << "CUDA exponential race has no CPU implementation";
#endif
}
#endif
} // namespace jittor
