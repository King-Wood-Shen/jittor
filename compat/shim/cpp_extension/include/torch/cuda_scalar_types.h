#pragma once
// Opt in explicitly so CUDA vector types do not leak into CPU-only extensions.
#include <c10/util/Half.h>
#include <cuda_bf16.h>
#include <type_traits>

namespace c10 {
using BFloat16 = ::__nv_bfloat16;
static_assert(sizeof(Half) == 2 && alignof(Half) == 2);
static_assert(sizeof(BFloat16) == 2 && alignof(BFloat16) == 2);
static_assert(std::is_trivially_copyable_v<Half>);
static_assert(std::is_trivially_copyable_v<BFloat16>);

template <typename T> struct CppTypeToScalarType;
template <> struct CppTypeToScalarType<Half>
    : std::integral_constant<ScalarType, ScalarType::Half> {};
template <> struct CppTypeToScalarType<BFloat16>
    : std::integral_constant<ScalarType, ScalarType::BFloat16> {};
template <> struct CppTypeToScalarType<float>
    : std::integral_constant<ScalarType, ScalarType::Float> {};

inline constexpr const char* toString(ScalarType type) {
    switch (type) {
        case ScalarType::Half: return "Half";
        case ScalarType::BFloat16: return "BFloat16";
        case ScalarType::Float: return "Float";
        case ScalarType::Double: return "Double";
        default: return "Unsupported scalar type";
    }
}
}  // namespace c10

namespace at {
using BFloat16 = c10::BFloat16;
inline constexpr ScalarType typeMetaToScalarType(ScalarType type) { return type; }
}  // namespace at
namespace torch { using BFloat16 = c10::BFloat16; }
