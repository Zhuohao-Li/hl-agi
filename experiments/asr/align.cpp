// Forced alignment. The caller validates state IDs and owns all the buffers.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

extern "C" bool align_path(const float* cost, std::size_t frames, std::size_t states,
                           const std::int32_t* path, std::size_t length, double* scores,
                           std::uint8_t* back, std::int32_t* result) noexcept {
    // At frame zero, only the first state or the state after an initial
    // optional silence can be occupied. Index by position, not state ID.
    double* prev = scores;
    double* next = scores + length;
    std::fill_n(prev, length, std::numeric_limits<double>::infinity());
    prev[0] = cost[path[0]];
    if (path[0] == 0 && length > 1) prev[1] = cost[path[1]];

    for (std::size_t t = 1; t < frames; ++t) {
        const float* row = cost + t * states;
        auto* jumps = back + t * length;
        next[0] = prev[0] + row[path[0]];
        jumps[0] = 0;
        for (std::size_t j = 1; j < length; ++j) {
            // Stay, advance one, or skip one optional silence. Ties keep
            // the shorter jump so retraining produces stable labels.
            bool advance = prev[j - 1] < prev[j];
            double best = advance ? prev[j - 1] : prev[j];
            bool skip = j > 1 && path[j - 1] == 0 && prev[j - 2] < best;
            next[j] = (skip ? prev[j - 2] : best) + row[path[j]];
            jumps[j] = skip ? 2 : advance;
        }
        std::swap(prev, next);
    }

    std::size_t j = length - 1;
    if (j && path[j] == 0 && prev[j - 1] <= prev[j]) --j;
    if (!std::isfinite(prev[j])) return false;
    for (std::size_t t = frames - 1; t > 0; --t) {
        result[t] = path[j];
        j -= back[t * length + j];
    }
    result[0] = path[j];
    return true;
}
