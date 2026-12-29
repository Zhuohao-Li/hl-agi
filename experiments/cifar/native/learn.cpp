// Discrete fitting for the 64 x 16 feature groups of a CIFAR-100 vote page.
// Scores are integers in 1/1024 bits. Only the feature page being edited
// needs to be resident. The two passes over it use small contiguous tiles.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

#ifdef __APPLE__
#include <Accelerate/Accelerate.h>
#include <dispatch/dispatch.h>
#else
#include <cblas.h>
#endif

namespace ciflearn {
constexpr int C = 100;   // classes
constexpr int G = 64;    // groups per page
constexpr int K = 16;    // measurements per group
constexpr int D = G * K; // page width
constexpr int B = 1024;  // images per tile
constexpr float unit = 1024;
using Vec = std::vector<float>;
using Totals = std::array<double, C>;
using Progress = int (*)(int, int, int, double, int);

inline void exp2_inplace(float* values, int n) {
#ifdef __APPLE__
    vvexp2f(values, values, &n);
#else
    for (int i = 0; i < n; ++i) values[i] = std::exp2(values[i]);
#endif
}

// A code chooses one coordinate, with either sign. Scatter these choices
// into a sparse matrix so BLAS can score the complete batch at once.
inline void scatter(float* matrix, const uint8_t* codes, float factor) {
    for (int g = 0; g < G; ++g)
        for (int c = 0; c < C; ++c) {
            const int q = codes[g * C + c];
            matrix[(g * K + q % K) * C + c] += q < K ? factor : -factor;
        }
}

inline void apply(const float* x, const float* weights, int n, float* out) {
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, n, C, D, 1, x, D, weights, C, 0, out, C);
}

// Each partition owns its score matrix and reuses its work buffers. Merge
// reductions in partition order for repeatability across schedules.
struct Shard {
    const int n;
    const uint8_t* y;
    Totals mass{}, old{}, updated{}, gain{};
    Vec score, probability, trial, scratch;
    Vec x, option, weights, stat, labelled;
    double bits;
    int hits;

    Shard(int size, const uint8_t* labels)
        : n(size), y(labels), score(n * C), probability(n * C, 1.f / C), trial(n * C),
          scratch(n * C), x(B * D), option(B * D * 2), weights(D * C), stat(C * D * 2),
          labelled(C * D) {}

    // Remove the old page's logits. For a signed option t, the change
    // to the class probability mass uses exp2(t/1024)-1. Compute both signs
    // together. For |ln(2)*t/1024| <= .087 the omitted tail is < 9e-12.
    void describe(const int8_t* data, const uint8_t* current) {
        mass = {};
        std::fill(weights.begin(), weights.end(), 0);
        scatter(weights.data(), current, 1);
        std::fill(labelled.begin(), labelled.end(), 0);
        for (int i = 0; i < n; i += B) {
            const int b = std::min(B, n - i);
            std::copy_n(data + i * D, b * D, x.data());
            float* p = scratch.data();
            apply(x.data(), weights.data(), b, p);
            for (int j = 0; j < b * C; ++j) p[j] *= -1 / unit;
            exp2_inplace(p, b * C);
            for (int r = 0; r < b; ++r) {
                for (int c = 0; c < C; ++c) {
                    p[r * C + c] *= probability[(i + r) * C + c];
                    mass[c] += p[r * C + c];
                }
                float* truth = labelled.data() + y[i + r] * D;
                float* pos = option.data() + r * D * 2;
                for (int j = 0; j < D; ++j) {
                    const float value = x[r * D + j];
                    truth[j] += value;
                    const float t = value * (0.69314718056f / unit), q = t * t;
                    const float even = q * (.5f + q * (1.f / 24 + q / 720));
                    const float odd = t * (1 + q * (1.f / 6 + q / 120));
                    pos[j] = even + odd;
                    pos[D + j] = even - odd;
                }
            }
            cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, C, 2 * D, b, 1, p, C,
                        option.data(), 2 * D, i == 0 ? 0 : 1, stat.data(), 2 * D);
        }
    }

    // Re-evaluate all 64 decisions jointly. Their effects on probabilities
    // don't add, so some classes may be better off keeping the old page.
    void evaluate(const int8_t* data, const uint8_t* next) {
        old = {};
        updated = {};
        gain = {};
        // weights still describes the previous page.
        for (auto& v : weights) v = -v;
        scatter(weights.data(), next, 1);
        for (int i = 0; i < n; i += B) {
            const int b = std::min(B, n - i);
            std::copy_n(data + i * D, b * D, x.data());
            apply(x.data(), weights.data(), b, trial.data() + i * C);
        }
        for (int j = 0; j < n * C; ++j) scratch[j] = trial[j] / unit;
        exp2_inplace(scratch.data(), n * C);
        for (int i = 0; i < n; ++i) {
            gain[y[i]] += trial[i * C + y[i]] / unit;
            for (int c = 0; c < C; ++c) {
                const int j = i * C + c;
                old[c] += probability[j];
                updated[c] += probability[j] * scratch[j];
            }
        }
    }

    // Gate updates on actual multiclass log loss in bits. This differs
    // from measuring the length of a quantized entropy-coded byte stream.
    void measure(const std::array<float, C>& offset, const std::array<bool, C>& keep) {
        bits = 0;
        hits = 0;
        for (int i = 0; i < n; ++i) {
            float* row = trial.data() + i * C;
            for (int c = 0; c < C; ++c)
                row[c] = score[i * C + c] + offset[c] + (keep[c] ? row[c] : 0);
            const float* best = std::max_element(row, row + C);
            hits += (best - row) == y[i];
            bits += (*best - row[y[i]]) / unit;
            for (int c = 0; c < C; ++c) scratch[i * C + c] = (row[c] - *best) / unit;
        }
        exp2_inplace(scratch.data(), n * C);
        for (int i = 0; i < n; ++i) {
            float* p = scratch.data() + i * C;
            double sum = 0;
            for (int c = 0; c < C; ++c) sum += p[c];
            bits += std::log2(sum);
            const float scale = float(1 / sum);
            for (int c = 0; c < C; ++c) p[c] *= scale;
        }
    }
};

template <class Method> inline void parallel(size_t jobs, Method method) {
#ifdef __APPLE__
    dispatch_apply_f(jobs, DISPATCH_APPLY_AUTO, &method,
                     [](void* context, size_t task) { (*static_cast<Method*>(context))(task); });
#else
    for (size_t task = 0; task < jobs; ++task) method(task);
#endif
}

struct Fit {
    const int n;
    std::vector<Shard> parts;
    Totals counts{};
    double loss;
    int correct;

    Fit(int size, const uint8_t* labels) : n(size), loss(n * std::log2(C)) {
        for (int i = 0; i < n; ++i) counts[labels[i]]++;
        // Initial code zero selects the same value for every class.
        // Those row constants cancel in softmax and can be omitted.
        correct = int(counts[0]);
        const int jobs = std::min(6, (n + B - 1) / B);
        parts.reserve(jobs);
        for (int i = 0; i < jobs; ++i) {
            const int begin = i * n / jobs;
            parts.emplace_back((i + 1) * n / jobs - begin, labels + begin);
        }
    }

    // Minimize a per-class coding surrogate after re-centering its bias.
    // The first term accounts for the vote on every image, the second
    // for the vote on images carrying this particular class label.
    void propose(uint8_t* next) {
        auto& mass = parts[0].mass;
        auto& stat = parts[0].stat;
        auto& labelled = parts[0].labelled;
        for (size_t t = 1; t < parts.size(); ++t) {
            const auto& part = parts[t];
            for (int i = 0; i < C; ++i) mass[i] += part.mass[i];
            for (int i = 0; i < C * D * 2; ++i) stat[i] += part.stat[i];
            for (int i = 0; i < C * D; ++i) labelled[i] += part.labelled[i];
        }
        for (int c = 0; c < C; ++c)
            for (int g = 0; g < G; ++g) {
                int best = 0;
                double minimum = 1e300;
                for (int q = 0; q < 2 * K; ++q) {
                    const int j = g * K + q % K;
                    const double shift = stat[2 * D * c + (q / K) * D + j];
                    const double credit = labelled[D * c + j] * (q < K ? 1 : -1);
                    const double cost =
                        counts[c] * std::log2(1 + shift / (mass[c] + 1e-15)) - credit / unit;
                    if (cost < minimum) {
                        minimum = cost;
                        best = q;
                    }
                }
                next[g * C + c] = uint8_t(best);
            }
    }

    // A log-ratio bias shift matches predicted class mass to observed
    // frequency. Compare each option at its own optimal bias, then round.
    void calibrate(std::array<float, C>& offset, std::array<bool, C>& keep) const {
        Totals old{}, updated{}, gain{};
        for (const auto& p : parts)
            for (int c = 0; c < C; ++c) {
                old[c] += p.old[c];
                updated[c] += p.updated[c];
                gain[c] += p.gain[c];
            }
        for (int c = 0; c < C; ++c) {
            const double count = counts[c] + 1e-15, a = old[c] + 1e-15, b = updated[c] + 1e-15;
            keep[c] = gain[c] > count * std::log2(b / a);
            offset[c] = float(std::round(unit * std::log2(count / (keep[c] ? b : a))));
        }
    }

    bool update(const int8_t* data, uint8_t* current, int32_t* bias) {
        std::array<uint8_t, G * C> next{};
        std::array<float, C> offset{};
        std::array<bool, C> keep{};
        const auto begin = [&](size_t i) { return data + (i * n / parts.size()) * D; };
        parallel(parts.size(), [&](size_t i) { parts[i].describe(begin(i), current); });
        propose(next.data());
        parallel(parts.size(), [&](size_t i) { parts[i].evaluate(begin(i), next.data()); });
        calibrate(offset, keep);
        parallel(parts.size(), [&](size_t i) { parts[i].measure(offset, keep); });
        double bits = 0;
        int hits = 0;
        for (const auto& p : parts) {
            bits += p.bits;
            hits += p.hits;
        }
        if (!(bits <= loss)) return false;

        for (int c = 0; c < C; ++c) {
            bias[c] += int32_t(offset[c]);
            if (keep[c])
                for (int g = 0; g < G; ++g) current[g * C + c] = next[g * C + c];
        }
        for (auto& p : parts) {
            p.score.swap(p.trial);
            p.probability.swap(p.scratch);
        }
        loss = bits;
        correct = hits;
        return true;
    }
};
} // namespace ciflearn

// X[P,N,64,16] has a byte stride between contiguous pages. This lets us
// fit or score a slice of images without copying all pages. Other arrays
// y[N], codes[P,64,100] and bias[100] must be contiguous.
// A callback sees one-based pass and page, acceptance, mean log loss, hits.
// A nonzero callback return requests a clean stop at the current page.
extern "C" int fit_rules(const int8_t* features, const uint8_t* labels, int pages, int samples,
                         size_t stride, int passes, uint8_t* codes, int32_t* bias,
                         ciflearn::Progress progress) {
    using namespace ciflearn;
    if (!features || !labels || !codes || !bias || pages < 1 || pages > 289 || samples < 1 ||
        samples > 50000 || stride < size_t(samples) * D || passes < 1)
        return -1;
    for (int i = 0; i < samples; ++i)
        if (labels[i] >= C) return -1;
    std::fill_n(codes, pages * G * C, 0);
    std::fill_n(bias, C, 0);
    try {
        Fit fit(samples, labels);
        for (int e = 1; e <= passes; ++e)
            for (int p = 0; p < pages; ++p) {
                const bool accepted = fit.update(features + p * stride, codes + p * G * C, bias);
                if (progress && progress(e, p + 1, accepted, fit.loss / samples, fit.correct))
                    return 1;
            }
        return 0;
    } catch (...) {
        return -2;
    }
}

// Reuse the same signed choices, but start from the actual bias and
// accumulate each page directly. Absolute scores include row constants.
extern "C" int score_rules(const int8_t* features, int pages, int samples, size_t stride,
                           const uint8_t* codes, const int32_t* bias, int32_t* result) {
    using namespace ciflearn;
    if (!features || !codes || !bias || !result || pages < 1 || pages > 289 || samples < 1 ||
        samples > 50000 || stride < size_t(samples) * D)
        return -1;
    try {
        Vec x(B * D), votes(B * C), weights(D * C);
        for (int i = 0; i < samples; ++i) std::copy_n(bias, C, result + i * C);
        for (int p = 0; p < pages; ++p) {
            std::fill(weights.begin(), weights.end(), 0);
            scatter(weights.data(), codes + p * G * C, 1);
            for (int i = 0; i < samples; i += B) {
                const int b = std::min(B, samples - i);
                std::copy_n(features + p * stride + i * D, b * D, x.data());
                apply(x.data(), weights.data(), b, votes.data());
                for (int j = 0; j < b * C; ++j) result[i * C + j] += int32_t(votes[j]);
            }
        }
        return 0;
    } catch (...) {
        return -2;
    }
}
