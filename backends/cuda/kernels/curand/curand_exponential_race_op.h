// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions in LICENSE.txt.
#pragma once
#include "core/op.h"

namespace jittor {

// One exponential race key per weight. The largest key wins the draw.
struct CurandExponentialRaceOp : Op {
    static constexpr bool accepts_storage_strides = true;
    Var* x;
    Var* output;
    bool preserve_rng = false;
    bool executed = false;
    int grid_blocks = 0;
    int64 increment = 0;
    uint64 seed = 0;
    uint64 offset = 0;
    CurandExponentialRaceOp(Var* x);
    const char* name() const override { return "curand_exponential_race"; }
    DECLARE_jit_run;
};

} // namespace jittor
