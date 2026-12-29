#include "ballot.hpp"

#include <array>
#include <bitset>
#include <cassert>
#include <cstring>
#include <vector>

using cifar::Ballot;

static int index_of(int i) {
    return (997LL + 8191LL * i) % Ballot::facts_count;
}

static void test_projection_and_rounding() {
    std::vector<float> facts(Ballot::facts_count);
    float row[Ballot::width];
    for (int j = 0; j < 16; ++j) {
        // The normalized Hadamard matrix has sign (-1)^popcount(i & j).
        facts[index_of(j)] = 4;
        Ballot::project(facts.data(), 0, row);
        for (int i = 0; i < 16; ++i)
            assert(row[i] == (std::bitset<4>(i & j).count() % 2 ? -1.f : 1.f));
        facts[index_of(j)] = 0;
    }

    constexpr float inputs[] = {0.5f, 1.5f, 2.5f, -0.5f, -1.5f, -3.5f, 128.f, -128.f};
    constexpr int expected[] = {0, 2, 2, 0, -2, -4, 127, -127};
    for (int i = 0; i < 8; ++i) facts[index_of(16 * i)] = 2 * inputs[i];
    int8_t values[Ballot::width];
    Ballot::options(facts.data(), 0, 2.f, values);
    for (int i = 0; i < Ballot::width; ++i)
        assert(values[i] == (i < 128 ? expected[i / 16] : 0));
}

static void test_packed_votes() {
    static_assert(Ballot::model_bytes == 1616308);
    std::vector<uint8_t> model(Ballot::model_bytes);
    std::vector<float> facts(Ballot::facts_count);
    std::array<int32_t, Ballot::classes> expected{};
    for (int c = 0; c < Ballot::classes; ++c) expected[c] = 1000 * (c - 50);

    auto* prices = model.data() + Ballot::basis_bytes;
    auto* opening = prices + Ballot::pages * sizeof(float);
    std::memcpy(opening, expected.data(), sizeof(expected));
    auto* packed = opening + sizeof(expected);
    for (int page : {0, 1, Ballot::pages - 1}) {
        float price = 1.f + page % 3;
        std::memcpy(prices + page * sizeof(float), &price, sizeof(price));
        for (int line : {0, 1, Ballot::lines - 1}) {
            int row = page * Ballot::lines + line;
            // Construct inputs whose transformed values are 1, 3, 5, ..., 31.
            facts[index_of(16 * row)] = 64;
            for (int j : {1, 2, 4, 8}) facts[index_of(16 * row + j)] = -4 * j;
            for (int c = 0; c < Ballot::classes; ++c) {
                int code = (row + c) % 32;
                // Bit-by-bit packing also tests fields split across two bytes.
                for (int k = 0; k < 5; ++k) {
                    int bit = 5 * (row * Ballot::classes + c) + k;
                    packed[bit / 8] |= ((code >> k) & 1) << (bit % 8);
                }
                int vote = int(price) * (1 + 2 * (code % 16));
                expected[c] += code < 16 ? vote : -vote;
            }
        }
    }
    Ballot ballot(model.data());
    std::array<int32_t, Ballot::classes> scores{};
    ballot.scores(facts.data(), scores.data());
    assert(scores == expected);
}

int main() {
    test_projection_and_rounding();
    test_packed_votes();
}
