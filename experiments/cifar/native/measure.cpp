// Training-only entry points. Neither routine accepts labels or a fitted model.
#include "ballot.hpp"
#include "moments.hpp"

extern "C" int samples(const uint8_t* images, int count, int material, float* output) {
    using namespace cifar;
    if (material < 0 || material > 3 || count <= 0) return 1;
    try {
        float rgb[3072], view[64 * 64 * 3];
        for (int i = 0; i < count; ++i) {
            prepare_image(images + 3072 * i, material, rgb);
            resample(rgb, 0, 64, view);
            if (patches(view, 64, output) != 11) return 2;
            round_bf16(output, 121 * 256);
            output += 121 * 256;
        }
        return 0;
    } catch (...) {
        return 3;
    }
}

// Without prices, export full-precision projections for scale calibration.
// Otherwise write int8 options directly into disjoint ranges of a page-major map.
extern "C" int measure(const uint8_t* images, int count, const float* bases,
                       const float* prices, void* dest, size_t stride) {
    using namespace cifar;
    if (count <= 0 || stride < size_t(count)) return 1;
    try {
        Encoder encoder;
        std::vector<float> facts(Ballot::facts_count);
        for (int i = 0; i < count; ++i) {
            encoder.encode(images + 3072 * i, bases, facts.data());
            for (int page = 0; page < Ballot::pages; ++page) {
                size_t k = (page * stride + i) * Ballot::width;
                if (prices)
                    Ballot::options(facts.data(), page, prices[page], static_cast<int8_t*>(dest) + k);
                else
                    Ballot::project(facts.data(), page, static_cast<float*>(dest) + k);
            }
        }
        return 0;
    } catch (...) {
        return 2;
    }
}
