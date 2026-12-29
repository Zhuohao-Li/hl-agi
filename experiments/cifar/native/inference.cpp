// No training data or evaluation labels enter the classifier.
#include "moments.hpp"
#include "ballot.hpp"

namespace cifar {
static_assert(4 * features == Ballot::facts_count);
static_assert(Ballot::model_bytes == 1616308);

struct Classifier {
    Ballot votes;
    std::vector<float> bases;
    explicit Classifier(const uint8_t* data) : votes(data), bases(4 * rank * 256) {
        for (int m = 0; m < 4; ++m)
            read_basis(data + 2 * m * rank * 256, bases.data() + m * rank * 256);
    }
};
}  // namespace cifar

extern "C" int classify(const uint8_t* data, size_t bytes, const uint8_t* images,
                        int count, int views, int32_t* scores) {
    using namespace cifar;
    if (bytes != Ballot::model_bytes || count <= 0 || views < 1 || views > 6) return 1;
    try {
        Classifier model(data);
        Encoder encoder;
        std::vector<float> facts(4 * features);
        for (int i = 0; i < count; ++i) {
            encoder.encode(images + size_t(i) * 3072, model.bases.data(), facts.data(), views);
            model.votes.scores(facts.data(), scores + size_t(i) * 100);
        }
        return 0;
    } catch (...) {
        return 2;
    }
}
