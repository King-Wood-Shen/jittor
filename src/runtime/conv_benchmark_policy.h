#pragma once
#include "core/common.h"

namespace jittor {

// Construction policy only. Native -1 follows the existing cuDNN runtime;
// frontend 0/1 is captured by each convolution, never written to that runtime.
EXTERN_LIB int get_conv_benchmark_policy();
EXTERN_LIB int set_conv_benchmark_policy(int policy);
EXTERN_LIB void reset_conv_benchmark_policy(int previous);
EXTERN_LIB int capture_conv_benchmark_policy(int requested);

// Plain return types below are required by the generated binding parser.
// The declarations above retain visibility for internal JIT consumers.
// @pyjt(_get_conv_benchmark_policy)
int get_conv_benchmark_policy();
// @pyjt(_set_conv_benchmark_policy)
int set_conv_benchmark_policy(int policy);
// @pyjt(_reset_conv_benchmark_policy)
void reset_conv_benchmark_policy(int previous);

struct ConvBenchmarkPolicyRestore {
    int previous;
    explicit ConvBenchmarkPolicyRestore(int previous) : previous(previous) {}
    ~ConvBenchmarkPolicyRestore() noexcept { reset_conv_benchmark_policy(previous); }
    ConvBenchmarkPolicyRestore(const ConvBenchmarkPolicyRestore&) = delete;
    ConvBenchmarkPolicyRestore& operator=(const ConvBenchmarkPolicyRestore&) = delete;
};

inline bool conv_benchmark_enabled(int policy, int native, bool channels_last=false) {
    return policy < 0 ? native != 0 || channels_last : policy != 0;
}

} // namespace jittor
