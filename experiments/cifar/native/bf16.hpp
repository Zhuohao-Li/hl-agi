#pragma once

#include <cstdint>
#include <cstring>

namespace cifar {

// Keep the upper 16 bits of an IEEE single after ties-to-even rounding.
// All operands are finite. Using memcpy keeps the bit casts alias-safe in C++17.
inline uint16_t compress(float value) {
    uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    return (bits + 0x7fffu + ((bits >> 16) & 1)) >> 16;
}

inline float expand(uint16_t value) {
    uint32_t bits = uint32_t(value) << 16;
    float result;
    std::memcpy(&result, &bits, sizeof(result));
    return result;
}

inline void round_bf16(float* data, int count) {
    for (int i = 0; i < count; ++i) data[i] = expand(compress(data[i]));
}

}  // namespace cifar
