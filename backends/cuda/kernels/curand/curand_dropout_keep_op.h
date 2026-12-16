// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions in LICENSE.txt.
#pragma once
#include "core/op.h"

namespace jittor {

// A byte mask from the shared CUDA owner. The input is a scheduling dependency;
// its values are never read or retained by the mask's backward.
struct CurandDropoutKeepOp : Op {
    static constexpr bool accepts_storage_strides = true;
    Var* x;
    Var* output;
    float keep_probability;
    bool preserve_rng = false;
    bool executed = false;
    int grid_blocks = 0;
    int64 increment = 0;
    uint64 seed = 0;
    uint64 offset = 0;
    CurandDropoutKeepOp(Var* x, double dropout_probability);
    const char* name() const override { return "curand_dropout_keep"; }
    DECLARE_jit_run;
};

} // namespace jittor
