#pragma once

// Cross-moments of projected local patches, following the published rules
// feature definition. All matrix storage here is row-major float32.
#include "bf16.hpp"
#include "views.hpp"
#include "waves.hpp"
#include <Accelerate/Accelerate.h>
#include <algorithm>
#include <cmath>
#include <vector>

namespace cifar {

constexpr int rank = 224, dim = 544, cells = dim * dim, features = cells / 4;
constexpr int tile = 32, positions = 32 * 32;

// Decode the on-disk 32x32 tiles to a conventional 224x256 matrix.
inline void read_basis(const uint8_t* bytes, float* out) {
    for (int i = 0; i < rank; ++i) {
        for (int j = 0; j < 256; ++j) {
            const int block = i / tile * 8 + j / tile;
            const int offset = 2 * (block * tile * tile + i % tile * tile + j % tile);
            out[i * 256 + j] = expand(bytes[offset] | (bytes[offset + 1] << 8));
        }
    }
}

inline void unit(float* values, int count) {
    const float inv = 1 / std::sqrt(1e-10f + cblas_sdot(count, values, 1, values, 1));
    for (int k = 0; k < count; ++k) values[k] *= inv;
}

// Each row contains unit-length responses and squared responses, then
// 24 location-sensitive channels expanded along four coordinate functions.
inline void describe(float* words, int side, const float* basis, float* rows) {
    const int count = side * side;
    round_bf16(words, count * 256);
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, count, rank, 256, 1,
                words, 256, basis, 256, 0, rows, dim);
    const float gain = 1 / std::sqrt(float(side));
    for (int p = 0; p < count; ++p) {
        float* r = rows + p * dim;
        float second = 0, fourth = 0;
        for (int j = 0; j < rank; ++j) {
            const float sq = r[j] * r[j];
            second += sq;
            fourth += sq * sq;
            r[j + rank] = sq;
        }
        const float a = gain / std::sqrt(std::max(second, .0004f));
        const float b = gain / std::sqrt(std::max(fourth, 1e-12f));
        for (int j = 0; j < rank; ++j) {
            r[j] *= a;
            r[j + rank] *= b;
        }
        const float x = 2.f * (p % side) / (side - 1) - 1;
        const float y = 2.f * (p / side) / (side - 1) - 1;
        for (int j = 0; j < 24; ++j) {
            float* pos = r + 2 * rank + 4 * j;
            pos[0] = r[j] * x;
            pos[1] = r[j] * y;
            pos[2] = r[j] * (.5f - x * x);
            pos[3] = r[j] * (.5f - y * y);
        }
    }
    round_bf16(rows, dim * count);
}

// Reuse the large buffers across pictures, once per worker.
class Encoder {
    std::vector<float> scratch;
    float* image;
    float* words;
    float* rows;
    float* gram;
    float* rounded;
    float* square;
    float* combined;

    void summarize(float* result) {
        unit(gram, cells);
        // Only entries at (even, odd) survive the polynomial, so keep the
        // running sum at quarter size. Each square still needs every entry.
        std::fill_n(combined, features, 0.f);
        for (int iteration = 0; iteration < 7; ++iteration) {
            for (int k = 0; k < cells; ++k) rounded[k] = expand(compress(gram[k]));
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, dim, dim, dim, 1,
                        rounded, dim, rounded, dim, 0, square, dim);
            for (int i = 0; i < dim; i += 2) {
                for (int j = 1; j < dim; j += 2) {
                    const int k = i / 2 * (dim / 2) + j / 2;
                    combined[k] = 1.25f * (combined[k] + gram[i * dim + j]);
                }
            }
            for (int k = 0; k < cells; ++k) gram[k] = 3 * gram[k] - square[k];
        }
        for (int i = 0; i < dim; i += 2)
            for (int j = 1; j < dim; j += 2)
                combined[i / 2 * (dim / 2) + j / 2] += gram[i * dim + j];
        unit(combined, features);
        for (int k = 0; k < features; ++k) result[k] += combined[k];
    }

public:
    Encoder() : scratch(3 * 128 * 128 + positions * (256 + dim) + 3 * cells + features),
        image(scratch.data()), words(image + 3 * 128 * 128), rows(words + positions * 256),
        gram(rows + positions * dim), rounded(gram + cells), square(rounded + cells),
        combined(square + cells) {}

    void encode(const uint8_t* pixels, const float* bases, float* output, int views = 6) {
        float rgb[3072];
        for (int material = 0; material < 4; ++material) {
            prepare_image(pixels, material, rgb);
            float* result = output + material * features;
            std::fill_n(result, features, 0.f);
            for (int v = 0; v < views; ++v) {
                float beta = 0;
                for (int size : views::sizes) {
                    resample(rgb, v, size, image);
                    int m = patches(image, size, words);
                    describe(words, m, bases + material * rank * 256, rows);
                    cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, dim, dim, m * m, 1,
                                rows, dim, rows, dim, beta, gram, dim);
                    beta = 1;
                }
                summarize(result);
            }
            round_bf16(result, features);
        }
    }
};

}  // namespace cifar
