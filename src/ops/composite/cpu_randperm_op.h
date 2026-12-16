// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms in LICENSE.txt.
#pragma once
#include "core/op.h"
#include "runtime/random_generator.h"

namespace jittor {

struct CpuRandpermOp : Op {
    static constexpr uint32 backend_mask = OpBackendCpu;
    Var* output;
    shared_ptr<RandomGeneratorState> gen;

    // Integer Fisher-Yates over one explicit CPU MT19937 owner. The Python
    // entry point completes the draw before issuing another on that owner.
    CpuRandpermOp(int64 n, RandomGenerator* generator=nullptr);
    const char* name() const override { return "cpu_randperm"; }
    DECLARE_jit_run;
};

} // namespace jittor
