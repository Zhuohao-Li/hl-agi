#pragma once

// Portable reconstruction of the CIFAR-100 input transforms described in
// Trinkle23897/beating-neural-nets, cifar100/no-imports/native/vision.c.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace cifar {

// Input is the official planar RGB record. Output is a centered HWC image.
inline void prepare_image(const std::uint8_t* chw, int material, float* rgb) {
    for (int p = 0; p < 1024; ++p) {
        for (int c = 0; c < 3; ++c)
            rgb[3 * p + c] = chw[c * 1024 + p] * (1.0f / 255) - 0.5f;
    }
    switch (material) {
    case 0:
        break;
    case 1:
        for (int p = 0; p < 3072; p += 3) {
            const float gray = (rgb[p] + rgb[p + 1] + rgb[p + 2]) * (2.0f / 3);
            for (int c = 0; c < 3; ++c)
                rgb[p + c] = 3 * rgb[p + c] - gray;
        }
        break;
    case 2: {
        // Zero padding here is intentional. Reflected edges apply only later.
        float bordered[34 * 34 * 3] = {};
        for (int y = 0; y < 32; ++y)
            std::copy_n(rgb + 96 * y, 96, bordered + 3 * (34 * (y + 1) + 1));
        for (int y = 0; y < 32; ++y) {
            for (int x = 0; x < 32; ++x) {
                for (int c = 0; c < 3; ++c) {
                    float sum = 0;
                    for (int j = y; j < y + 3; ++j)
                        for (int i = x; i < x + 3; ++i)
                            sum += bordered[3 * (34 * j + i) + c];
                    rgb[96 * y + 3 * x + c] -= sum * (1.0f / 9);
                }
            }
        }
        break;
    }
    case 3:
        for (int p = 0; p < 3072; ++p) {
            const float u = std::sqrt(std::sqrt(rgb[p] + 0.6f));
            const float t = (u - 1) / (u + 1);
            const float sq = t * t;
            rgb[p] = t * (3.6f * (1 + sq * (1.0f / 3 + 0.2f * sq)));
        }
        break;
    default:
        throw std::invalid_argument("CIFAR material must be in [0,3]");
    }
}

namespace views {
constexpr std::array<int, 5> sizes{32, 46, 64, 90, 126};
constexpr int side = 48;
constexpr int row = side * 3;

// Keys' cubic convolution (a = -3/4), evaluated at offsets -1, 0, 1, 2.
struct Axis {
    int first;
    float weight[4];

    explicit Axis(float relative) {
        const float pos = relative + 31.5f;
        first = static_cast<int>(pos) - 1;
        for (int k = 0; k < 4; ++k) {
            const float d = std::abs(first + k - pos);
            weight[k] = d < 1 ? 1 + d * d * (1.25f * d - 2.25f)
                              : -0.75f * (d - 1) * (d - 2) * (d - 2);
        }
        first -= 8;  // shift the reference coordinates into a 48-wide canvas
    }
};

struct Stencil {
    int offset;
    std::array<float, 4> x, y;
};

inline const std::vector<Stencil>& plan(int view, int size) {
    using Grid = std::array<std::array<std::vector<Stencil>, sizes.size()>, 6>;
    // C++11 static initialization is synchronized. No mutable shared scratch.
    static const Grid all = [] {
        Grid grids;
        constexpr float sine[] = {0, 0.30901699f, -0.30901699f};
        for (int v = 0; v < 6; ++v) {
            const float s = sine[v / 2], c = std::sqrt(1 - s * s);
            const float sign = (v & 1) ? -1.0f : 1.0f;
            for (std::size_t i = 0; i < sizes.size(); ++i) {
                auto& grid = grids[v][i];
                const int n = sizes[i];
                grid.reserve(n * n);
                for (int p = 0; p < n * n; ++p) {
                    const float x = (p % n) * 32.0f / (n - 1) - 16;
                    const float y = (p / n) * 32.0f / (n - 1) - 16;
                    const Axis a(sign * (x * c - y * s)), b(x * s + y * c);
                    Stencil map;
                    map.offset = b.first * row + a.first * 3;
                    std::copy_n(a.weight, 4, map.x.begin());
                    std::copy_n(b.weight, 4, map.y.begin());
                    grid.push_back(map);
                }
            }
        }
        return grids;
    }();
    const auto choice = std::find(sizes.begin(), sizes.end(), size);
    if (choice == sizes.end() || view < 0 || view >= 6)
        throw std::invalid_argument("Unknown CIFAR view or size");
    return all[view][choice - sizes.begin()];
}
}  // namespace views

inline void resample(const float* rgb, int view, int size, float* out) {
    using namespace views;
    // All rotated coordinates, including all four taps, lie in [-8,39].
    alignas(64) float tile[side * row];
    auto reflect = [](int p) { return p < 0 ? -1 - p : p >= 32 ? 63 - p : p; };
    for (int y = 0; y < side; ++y) {
        const float* src = rgb + 96 * reflect(y - 8);
        float* dst = tile + row * y;
        std::copy_n(src, 96, dst + 24);
        for (int x = 0; x < 8; ++x) {
            std::copy_n(src + 3 * (7 - x), 3, dst + 3 * x);
            std::copy_n(src + 3 * (31 - x), 3, dst + 120 + 3 * x);
        }
    }
    for (const auto& map : plan(view, size)) {
        const float* block = tile + map.offset;
        float columns[12];
        for (int i = 0; i < 12; ++i)
            columns[i] = block[i] * map.y[0] + block[row + i] * map.y[1]
                       + block[2 * row + i] * map.y[2] + block[3 * row + i] * map.y[3];
        for (int c = 0; c < 3; ++c)
            out[c] = columns[c] * map.x[0] + columns[3 + c] * map.x[1]
                   + columns[6 + c] * map.x[2] + columns[9 + c] * map.x[3];
        out += 3;
    }
}
}  // namespace cifar
