#pragma once

#include "bf16.hpp"
#include <Accelerate/Accelerate.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <vector>

namespace cifar {
namespace wave_detail {

// One DC coefficient and 13 quadrature pairs. Two unused lanes on each
// half keep the responses aligned for a single 32-column matrix product.
using Bank = std::array<float, 36 * 32>;

inline Bank make_bank() {
    constexpr int wave[13][2] = {
        {0, 1}, {1, 0}, {-1, 1}, {1, 1}, {0, 2}, {2, 0}, {-2, 1},
        {-1, 2}, {1, 2}, {2, 1}, {-2, 2}, {2, 2}, {0, 3}
    };
    Bank bank{};
    for (int k = 0; k < 36; ++k) {
        float x = (k % 6) * 2.f / 5 - 1;
        float y = (k / 6) * 2.f / 5 - 1;
        double gaussian = std::exp(-1.5 * (x * x + y * y));
        float* row = bank.data() + 32 * k;
        row[0] = 1.f / 144;
        for (int f = 0; f < 13; ++f) {
            double phase = 2 * (x * wave[f][0] + y * wave[f][1]);
            row[3 + f] = float(gaussian * std::cos(phase));
            row[19 + f] = float(gaussian * std::sin(phase));
        }
    }
    // Zero mean and unit energy on the 6x6 support, before BF16 rounding.
    for (int col = 3; col < 32; ++col) {
        if (col >= 16 && col < 19) continue;
        float mean = 0, energy = 1.e-8f;
        for (int k = 0; k < 36; ++k) mean += bank[k * 32 + col] / 36;
        for (int k = 0; k < 36; ++k) {
            float& value = bank[k * 32 + col];
            value -= mean;
            energy += value * value;
        }
        float norm = std::sqrt(energy);
        for (int k = 0; k < 36; ++k) bank[k * 32 + col] /= norm;
    }
    round_bf16(bank.data(), int(bank.size()));
    return bank;
}

struct Scratch {
    std::vector<float> planes, tiles, products, features, horizontal, pooled;
};
}  // namespace wave_detail

// Input: HWC RGB. Output: row-major patch grid, each patch laid out as
// 4 rows x 4 columns x 16 features. The caller supplies m*m*256 floats.
inline int patches(const float* image, int size, float* out) {
    if (size < 22) return 0;
    const int n = (size - 6) / 2 + 1;
    const int p = (n - 3) / 2 + 1;
    const int m = p - 3;
    const int area = size * size;
    static const auto bank = wave_detail::make_bank();
    thread_local wave_detail::Scratch work;
    work.planes.resize(3 * area);
    work.features.resize(n * n * 16);
    work.horizontal.resize(n * p * 16);
    work.pooled.resize(p * p * 16);
    auto* planes = work.planes.data();
    for (int k = 0; k < area; ++k) {
        planes[k] = image[3 * k];
        planes[area + k] = image[3 * k + 1];
        planes[2 * area + k] = image[3 * k + 2];
    }
    round_bf16(planes, 3 * area);

    // Group rows to keep the im2col and GEMM buffers in the local cache.
    constexpr int rows = 8;
    const int capacity = 3 * rows * n;
    work.tiles.resize(capacity * 36);
    work.products.resize(capacity * 32);
    const auto* products = work.products.data();
    for (int base = 0; base < n; base += rows) {
        int count = std::min(n - base, rows) * n;
        for (int c = 0; c < 3; ++c) {
            for (int pos = 0; pos < count; ++pos) {
                const float* src = planes + c * area + 2 * ((base + pos / n) * size + pos % n);
                float* dest = work.tiles.data() + 36 * (c * count + pos);
                for (int i = 0; i < 6; ++i)
                    std::memcpy(dest + 6 * i, src + size * i, 6 * sizeof(float));
            }
        }
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, 3 * count, 32, 36,
                    1.f, work.tiles.data(), 36, bank.data(), 32, 0.f, work.products.data(), 32);
        for (int pos = 0; pos < count; ++pos) {
            float* dest = work.features.data() + 16 * (base * n + pos);
            const float* r = products + 32 * pos;
            const float* g = r + 32 * count;
            const float* b = g + 32 * count;
            for (int j = 0; j < 16; ++j) {
                auto power = [j](const float* v) { return v[j] * v[j] + v[j+16] * v[j+16]; };
                dest[j] = std::sqrt(std::max(power(r), std::max(power(g), power(b))) + 1.e-6f);
            }
            dest[0] = r[0];
            dest[1] = g[0];
            dest[2] = b[0];
        }
    }

    // Valid 3x3 average pooling with stride two, horizontally then vertically.
    for (int y = 0; y < n; ++y) {
        for (int x = 0; x < p; ++x) {
            const float* src = work.features.data() + 16 * (y * n + 2 * x);
            float* dest = work.horizontal.data() + 16 * (y * p + x);
            for (int k = 0; k < 16; ++k)
                dest[k] = (src[k] + src[k + 16] + src[k + 32]) * (1.f / 3);
        }
    }
    for (int y = 0; y < p; ++y) {
        const int pitch = 16 * p;
        const float* src = work.horizontal.data() + 2 * y * pitch;
        float* dest = work.pooled.data() + y * pitch;
        for (int k = 0; k < pitch; ++k)
            dest[k] = (src[k] + src[k + pitch] + src[k + 2 * pitch]) * (1.f / 3);
    }
    for (int y = 0; y < m; ++y) {
        for (int x = 0; x < m; ++x) {
            const float* src = work.pooled.data() + 16 * (y * p + x);
            for (int row = 0; row < 4; ++row) {
                std::memcpy(out, src + row * p * 16, 64 * sizeof(float));
                out += 64;
            }
        }
    }
    return m;
}
}  // namespace cifar
