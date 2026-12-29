#include "waves.hpp"

#include <array>
#include <cassert>
#include <cmath>
#include <vector>

static void test_rounding() {
    // Near one, adjacent BF16 values differ by 1/128.
    constexpr float h = 1.f / 256;
    float values[] = {1 + h, 1 + 3 * h, -1 - h, -1 - 3 * h, std::nextafter(1 + h, 2.f)};
    cifar::round_bf16(values, 5);
    assert(values[0] == 1 && values[1] == 1 + 4 * h);
    assert(values[2] == -1 && values[3] == -1 - 4 * h);
    assert(values[4] == 1 + 2 * h);
}

static void test_empty_and_black() {
    assert(cifar::patches(nullptr, 21, nullptr) == 0);
    constexpr int shapes[][2] = {{22, 1}, {32, 3}, {46, 7}, {64, 11}, {90, 18}, {126, 27}};
    for (auto [size, m] : shapes) {
        std::vector<float> image(size * size * 3);
        std::vector<float> out(m * m * 256 + 1, -1.f);
        assert(cifar::patches(image.data(), size, out.data()) == m);
        assert(out.back() == -1.f);
        for (int i = 0; i < m * m * 256; ++i) {
            const float expected = i % 16 < 3 ? 0.f : 0.001f;  // sqrt(energy + 1e-6)
            assert(std::abs(out[i] - expected) < 1e-8f);
        }
    }
}

static void test_patch_layout_and_pooling() {
    // A linear ramp averages to its value at the receptive field center.
    // The green impulse hits 2 columns and 3 rows of the first pooling box.
    std::array<float, 32 * 32 * 3> image{};
    for (int y = 0; y < 32; ++y) {
        for (int x = 0; x < 32; ++x) {
            image[3 * (32 * y + x)] = x / 32.f;
            image[3 * (32 * y + x) + 2] = -y / 32.f;
        }
    }
    image[3 * (32 * 4 + 2) + 1] = 1.f;
    std::array<float, 9 * 256> out;
    assert(cifar::patches(image.data(), 32, out.data()) == 3);
    constexpr float dc = 228.f / 32768;  // 1/144 rounded to BF16
    for (int patch = 0; patch < 9; ++patch) {
        for (int cell = 0; cell < 16; ++cell) {
            int x = patch % 3 + cell % 4;
            int y = patch / 3 + cell / 4;
            const float* v = out.data() + 256 * patch + 16 * cell;
            assert(std::abs(v[0] - dc * 36 * (4 * x + 4.5f) / 32) < 1e-6f);
            assert(std::abs(v[2] + dc * 36 * (4 * y + 4.5f) / 32) < 1e-6f);
            const float green = x == 0 ? dc * (y == 0 ? 6 : y == 1 ? 2 : 0) / 9 : 0;
            assert(std::abs(v[1] - green) < 1e-7f);
        }
    }
}

static void test_directional_response() {
    // Transposing a wave swaps horizontal and vertical responses. Moving the
    // strongest signal to another color should preserve the maximum energy.
    std::array<float, 22 * 22 * 3> horizontal{}, vertical{};
    for (int y = 0; y < 22; ++y) {
        for (int x = 0; x < 22; ++x) {
            const float wave = std::cos(0.8f * x);
            horizontal[3 * (22 * y + x)] = wave;
            horizontal[3 * (22 * y + x) + 1] = wave / 2;
            vertical[3 * (22 * x + y) + 2] = wave;
        }
    }
    std::array<float, 256> a, b;
    assert(cifar::patches(horizontal.data(), 22, a.data()) == 1);
    assert(cifar::patches(vertical.data(), 22, b.data()) == 1);
    for (int i = 0; i < 16; ++i) {
        int j = (i % 4) * 4 + i / 4;
        assert(a[i * 16 + 4] > a[i * 16 + 3]);
        assert(std::abs(a[i * 16 + 4] - b[j * 16 + 3]) < 1e-5f);
    }
}

int main() {
    test_rounding();
    test_empty_and_black();
    test_patch_layout_and_pooling();
    test_directional_response();
}
