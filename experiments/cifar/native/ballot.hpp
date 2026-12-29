#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#endif

namespace cifar {

// The published little-endian model contains 64 signed choices per class per
// page. Decode once, then share an immutable Ballot across inference workers.
struct Ballot {
    static constexpr int pages = 289, lines = 64, classes = 100;
    static constexpr int width = lines * 16, facts_count = pages * width;
    static constexpr int basis_bytes = 4 * 224 * 256 * 2;
    static constexpr int model_bytes = basis_bytes + 4 * (pages + classes)
        + (pages * lines * classes * 5) / 8;

    explicit Ballot(const uint8_t* model) : choices(pages * lines * stride) {
        const uint8_t* src = model + basis_bytes;
        std::memcpy(prices.data(), src, sizeof(prices));
        src += sizeof(prices);
        std::memcpy(opening.data(), src, sizeof(opening));
        src += sizeof(opening);

        // Read a continuous stream of 5-bit codes, least significant bit first.
        unsigned reservoir = 0, bits = 0;
        for (int row = 0; row < pages * lines; ++row) {
            for (int c = 0; c < classes; ++c) {
                if (bits < 5) {
                    reservoir |= unsigned(*src++) << bits;
                    bits += 8;
                }
                choices[row * stride + c] = reservoir & 31;
                reservoir >>= 5;
                bits -= 5;
            }
        }
    }

    // Each row is a normalized length-16 Walsh-Hadamard transform. Preserve
    // the order of the four butterfly stages to match float32 rounding.
    static void project(const float* facts, int page, float* out) {
        const int* indices = permutation().data() + page * width;
        for (int row = 0; row < width; row += 16) {
            float* v = out + row;
            for (int j = 0; j < 16; ++j) v[j] = facts[indices[row + j]];
            for (int half = 1; half < 16; half *= 2) {
                for (int start = 0; start < 16; start += 2 * half) {
                    for (int i = start; i < start + half; ++i) {
                        float a = v[i], b = v[i + half];
                        v[i] = a + b;
                        v[i + half] = a - b;
                    }
                }
            }
            for (int j = 0; j < 16; ++j) v[j] *= 0.25f;
        }
    }

    static void options(const float* facts, int page, float price, int8_t* out) {
        alignas(16) float projected[width];
        project(facts, page, projected);
        for (int j = 0; j < width; ++j) {
            float scaled = std::clamp(projected[j] * price, -127.f, 127.f);
            out[j] = static_cast<int8_t>(std::nearbyint(scaled));
        }
    }

    void options(const float* facts, int page, int8_t* out) const {
        options(facts, page, prices[page], out);
    }

    void scores(const float* facts, int32_t* output) const {
        std::copy(opening.begin(), opening.end(), output);
        alignas(16) int8_t values[width];
        for (int p = 0; p < pages; ++p) {
            options(facts, p, values);
            const uint8_t* codes = choices.data() + p * lines * stride;
            // 64 votes in [-127, 127] fit in a signed 16-bit page sum.
            alignas(16) int16_t sums[stride] = {};
            for (int w = 0; w < lines; ++w, codes += stride) {
                const int8_t* v = values + 16 * w;
#if defined(__aarch64__) && defined(__ARM_NEON)
                int8x16x2_t table;
                table.val[0] = vld1q_s8(v);
                table.val[1] = vnegq_s8(table.val[0]);
                for (int c = 0; c < stride; c += 16) {
                    auto picked = vqtbl2q_s8(table, vld1q_u8(codes + c));
                    vst1q_s16(sums + c, vaddw_s8(vld1q_s16(sums + c), vget_low_s8(picked)));
                    vst1q_s16(sums + c + 8, vaddw_high_s8(vld1q_s16(sums + c + 8), picked));
                }
#else
                for (int c = 0; c < classes; ++c) {
                    int vote = v[codes[c] & 15];
                    sums[c] += (codes[c] & 16) ? -vote : vote;
                }
#endif
            }
            for (int c = 0; c < classes; ++c) output[c] += sums[c];
        }
    }

private:
    static constexpr int stride = ((classes + 15) / 16) * 16;
    std::array<float, pages> prices;
    std::array<int32_t, classes> opening;
    std::vector<uint8_t> choices;

    static const std::vector<int>& permutation() {
        static const auto order = [] {
            std::vector<int> indices(facts_count);
            for (int i = 0; i < facts_count; ++i)
                indices[i] = (997u + 8191u * unsigned(i)) % facts_count;
            return indices;
        }();
        return order;
    }
};

} // namespace cifar
