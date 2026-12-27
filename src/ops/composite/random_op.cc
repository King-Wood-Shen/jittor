// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved. 
// Maintainers: Dun Liang <randonlang@gmail.com>. 
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include <cmath>
#include <random>

#include "core/var.h"
#include "runtime/init.h"
#include "runtime/rng_state.h"
#include "ops/composite/random_op.h"
#include "runtime/device.h"
#include "ops/op_register.h"
#include "ops/composite/op_capability.h"
#include "runtime/rematerialization_scope.h"

namespace jittor {

#ifndef JIT
RandomOp::RandomOp(NanoVector shape, NanoString dtype, NanoString type, RandomGenerator* generator) {
    #ifdef HAS_ACCELERATOR
    const auto backend = construction_target_backend();
    if (backend != BackendId::Cpu) {
        auto accelerated_random = find_op_capability<VarPtr, NanoVector, NanoString, NanoString, RandomGenerator*>(
            backend, OpCapability::Random, shape, dtype, type, generator);
        if (accelerated_random) {
            auto var = accelerated_random(shape, dtype, type, generator);
            forward(var);
            return;
        }
    }
    #endif
    output = create_output(shape, dtype);
    this->type = type;
    if (generator) this->gen = generator->state;
    else rematerialization_preserve_rng = rematerialization_preserves_rng();
    USER_CHECK(type == ns_normal || type == ns_uniform);
    #ifdef HAS_ACCELERATOR
    // No capability op, but the backend may run `random` itself -- ACL does,
    // through its own launcher. Without this flag the executor treats the op
    // as CPU-only and reports a backend fallback for every weight
    // initialisation, dropout mask and sampled tensor.
    if (backend != BackendId::Cpu && backend_runs_op_natively(backend, "random"))
        set_flag(OpFlags::_cuda);
    #endif
}

void RandomOp::jit_prepare(JK& jk) {
    jk << "«T:" << output->dtype();
    jk << "«R:" << type;
}

#else // JIT
#ifdef JIT_cpu
void RandomOp::jit_run() {
    auto& global = runtime_rng_state();
    std::unique_lock<std::mutex> guard(gen ? gen->cpu_mutex : global.host_mutex);
    auto* generator = gen ? &gen->cpu_engine : get_random_engine();
    auto* mt = gen ? gen->cpu_mt.get() : global.host_mt.get();
    std::default_random_engine replay_engine;
    std::mt19937 replay_mt;
    // The saved forward mode takes precedence over the owner's current mode.
    // Restoring a different mode between forward and rematerialization must
    // neither change the original values nor consume the newly restored stream.
    if (rematerialization_mt_rng) {
        replay_mt = *rematerialization_mt_rng;
        mt = &replay_mt;
    } else if (rematerialization_rng) {
        replay_engine = *rematerialization_rng;
        generator = &replay_engine;
        mt = nullptr;
    } else if (rematerialization_preserve_rng) {
        if (mt) rematerialization_mt_rng = std::make_shared<std::mt19937>(*mt);
        else rematerialization_rng = std::make_shared<std::default_random_engine>(*generator);
    }
    if (mt) {
        auto* __restrict__ x = output->ptr<T>();
        index_t num = output->num;
        // In MT mode, complete FP32 blocks use one uniform per output.
        // Drawing from std::normal_distribution consumes a variable number
        // of words and shifts every subsequent initialization.
        @if(@strcmp(@R,normal)==0,
            @if(@strcmp(@T,float32)==0,
                if (num >= 16 && num % 16 == 0) {
                    for (index_t base=0; base<num; base+=16) {
                        float u[16];
                        for (int j=0; j<16; ++j)
                            u[j] = ((*mt)() & 0xffffffu) * (1.0f/16777216.0f);
                        for (int j=0; j<8; ++j) {
                            float radius = sqrtf(-2.0f * logf(1.0f - u[j]));
                            float angle = 6.2831853071795864769f * u[j+8];
                            x[base+j] = radius * cosf(angle);
                            x[base+j+8] = radius * sinf(angle);
                        }
                    }
                    return;
                }
            ,)
        ,)
        @if(@strcmp(@R,uniform)==0,
            std::uniform_real_distribution<T> distribution(0.0,1.0);,
            std::normal_distribution<T> distribution(0.0,1.0);
        )
        for (index_t i=0; i<num; ++i) {
            @if(@strcmp(@R,uniform)==0,
                @if(@strcmp(@T,float32)==0,
                    x[i] = T(((*mt)() & 0xffffffu) * (1.0f/16777216.0f));,
                    x[i] = distribution(*mt);
                ),
                x[i] = distribution(*mt);
            )
        }
        return;
    }
    @if(@strcmp(@R,uniform)==0,
        std::uniform_real_distribution<T> distribution(0.0,1.0);,
        std::normal_distribution<T> distribution(0.0,1.0);
    )
    auto* __restrict__ x = output->ptr<T>();
    index_t num = output->num;
    for (index_t i=0; i<num; i++)
        x[i] = distribution(*generator);
}
#else // JIT_cuda
void RandomOp::jit_run() {
    // cuda device code
}
#endif // JIT_cpu
#endif // JIT

} // jittor
