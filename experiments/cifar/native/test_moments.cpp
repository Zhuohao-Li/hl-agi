#include "moments.hpp"
#include <cassert>
#include <cmath>
#include <vector>

int main() {
    using namespace cifar;
    std::vector<uint8_t> packed(rank * 256 * 2);
    // Row 35, column 67 is in block row 1 and block column 2.
    const int index = (8 + 2) * 1024 + 3 * 32 + 3;
    packed[2 * index] = 0x80;
    packed[2 * index + 1] = 0x3f;
    std::vector<float> basis(rank * 256);
    read_basis(packed.data(), basis.data());
    assert(basis[35 * 256 + 67] == 1);
    basis[0] = 1;
    std::vector<float> words(4 * 256, 0), rows(4 * dim);
    words[0] = -1;
    describe(words.data(), 2, basis.data(), rows.data());
    assert(std::abs(rows[0] + 0.7071f) < .003f);
    assert(rows[rank] == -rows[0]);
    assert(rows[2 * rank] == -rows[0]);
    for (int j = dim; j < 4 * dim; ++j) assert(rows[j] == 0);
}
