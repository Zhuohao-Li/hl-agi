#include "views.hpp"

#include <cassert>
#include <cmath>
#include <vector>

int main() {
    using namespace cifar;
    std::uint8_t chw[3072] = {};
    std::fill_n(chw, 1024, 255);  // Solid red with three separate input planes.
    float rgb[3072];
    prepare_image(chw, 0, rgb);
    assert(std::abs(rgb[0] - 0.5f) < 1e-6 && rgb[1] == -0.5f && rgb[2] == -0.5f);
    prepare_image(chw, 1, rgb);
    assert(std::abs(rgb[0] - 11.0 / 6) < 1e-6 && std::abs(rgb[1] + 7.0 / 6) < 1e-6);
    prepare_image(chw, 2, rgb);
    assert(std::abs(rgb[0] - 5.0 / 18) < 1e-6);  // Only four of nine neighbors exist.
    assert(std::abs(rgb[3 * 33]) < 1e-6);
    prepare_image(chw, 3, rgb);
    assert(std::abs(rgb[0] - 0.45 * std::log(1.1)) < 1e-6);
    assert(std::abs(rgb[1] - 0.45 * std::log(0.1)) < 1e-4);

    // Use independent horizontal and vertical ramps and one constant channel.
    for (int i = 0; i < 1024; ++i) {
        rgb[3 * i] = (i % 32) / 32.0f;
        rgb[3 * i + 1] = (i / 32) / 32.0f;
        rgb[3 * i + 2] = 1;
    }
    for (int n : {32, 46, 64, 90, 126}) {
        std::vector<float> a(3 * n * n), b(a.size());
        for (int v : {0, 2, 4}) {
            resample(rgb, v, n, a.data());
            // Reflecting the input after rotating swaps the sign of the tilt.
            resample(rgb, v == 0 ? 1 : 7 - v, n, b.data());
            if (v == 0) {
                // Sampling the ramp at -0.5 repeats its edge pixel, with two
                // cubic sidelobes of -3/32 each applied to its next pixel.
                assert(std::abs(a[0] + 3.0 / 512) < 1e-6);
            } else {
                assert((a[0] > a[1]) == (v == 2));
            }
            for (int i = 0; i < n * n; ++i) {
                const int mirror = i - i % n + (n - 1 - i % n);
                assert(std::abs(a[3 * i + 2] - 1) < 1e-5);
                for (int c = 0; c < 3; ++c)
                    assert(std::abs(a[3 * i + c] - b[3 * mirror + c]) < 1e-5);
            }
        }
    }
}
