#include "runtime/conv_benchmark_policy.h"

namespace jittor {
namespace {
thread_local int construction_conv_benchmark = -1;
}

int get_conv_benchmark_policy() { return construction_conv_benchmark; }

int set_conv_benchmark_policy(int policy) {
    USER_CHECK(policy >= -1 && policy <= 1)
        << "Conv benchmark policy must be native (-1), disabled (0), or enabled (1)";
    int previous = construction_conv_benchmark;
    construction_conv_benchmark = policy;
    return previous;
}

void reset_conv_benchmark_policy(int previous) {
    set_conv_benchmark_policy(previous);
}

int capture_conv_benchmark_policy(int requested) {
    int policy = requested == -2 ? get_conv_benchmark_policy() : requested;
    USER_CHECK(policy >= -1 && policy <= 1) << "Invalid convolution benchmark policy";
    return policy;
}
} // namespace jittor
