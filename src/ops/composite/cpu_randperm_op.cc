// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms in LICENSE.txt.
#include <algorithm>
#include <limits>
#include "core/var.h"
#include "runtime/rng_state.h"
#include "ops/composite/cpu_randperm_op.h"

namespace jittor {
#ifndef JIT
CpuRandpermOp::CpuRandpermOp(int64 n, RandomGenerator* generator) {
    USER_CHECK(n >= 0 && n <= std::numeric_limits<int64>::max() / 8) << "Invalid permutation size";
    USER_CHECK(construction_target_backend() == BackendId::Cpu)
        << "Integer MT19937 permutation requires CPU output placement";
    if (generator) {
        gen = generator->state;
        std::lock_guard<std::mutex> guard(gen->cpu_mutex);
        USER_CHECK(gen->device_id < 0 && gen->cpu_mt)
            << "Integer permutation requires a CPU MT19937 generator";
    } else {
        USER_CHECK(rng_cpu_engine() == "mt19937")
            << "Integer permutation requires the CPU MT19937 global mode";
    }
    output = create_output({n}, ns_int64);
}

void CpuRandpermOp::jit_prepare(JK& jk) {
    jk << "«T:int64";
}
#else
void CpuRandpermOp::jit_run() {
    auto* values = output->ptr<int64>();
    const int64 n = output->num;
    auto& global = runtime_rng_state();
    std::lock_guard<std::mutex> guard(gen ? gen->cpu_mutex : global.host_mutex);
    auto* mt = gen ? gen->cpu_mt.get() : global.host_mt.get();
    USER_CHECK(mt) << "Integer permutation owner is no longer MT19937";
    // Preserve the raw-word contract for both integer-width regimes.
    if (uint64(n) < uint64(0xffffffffu) / 20) {
        for (int64 i = 0; i < n; ++i) values[i] = i;
        for (int64 i = 0; i + 1 < n; ++i) {
            int64 j = i + uint64((*mt)()) % uint64(n - i);
            std::swap(values[i], values[j]);
        }
    } else {
        for (int64 i = 0; i < n; ++i) {
            uint64 hi = (*mt)();
            uint64 lo = (*mt)();
            int64 j = ((hi << 32) | lo) % uint64(i + 1);
            values[i] = i;
            values[i] = values[j];
            values[j] = i;
        }
    }
}
#endif
} // namespace jittor
