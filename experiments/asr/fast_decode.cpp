// Shared-prefix word-loop Viterbi. Only the cheapest boundary history is
// needed to recover all completed words, even if a prefix is itself a word.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

extern "C" int word_path(const int32_t* parent, const int32_t* state, const int32_t* ends,
                         const double* frames, const double* penalty, int time, int states,
                         int nodes, int words, int32_t* result) noexcept {
    try {
        std::vector<double> score(nodes, std::numeric_limits<double>::infinity());
        std::vector<int> begin(nodes), back(time), emitted(time);
        score[0] = 0;
        for (int t = 0; t < time; ++t, frames += states) {
            // Parents precede their children in the trie, so descending order
            // reads the previous frame before overwriting it. Ties stay put.
            for (int j = nodes - 1; j > 0; --j) {
                const int p = parent[j];
                const double advance = score[p], stay = score[j];
                const bool move = advance < stay;
                begin[j] = begin[move ? p : j];
                score[j] = (move ? advance : stay) + frames[state[j]];
            }

            // A strict improvement preserves silence, then dictionary order.
            double best = score[0] + frames[state[0]];
            int winner = -1;
            for (int i = 0; i < words; ++i) {
                const double candidate = score[ends[i]] + penalty[i];
                if (candidate < best) {
                    best = candidate;
                    winner = i;
                }
            }
            score[0] = best;
            emitted[t] = winner;
            back[t] = winner < 0 ? t : begin[ends[winner]];
            begin[0] = t + 1;
        }
        if (!std::isfinite(score[0])) return -1;
        int count = 0;
        for (int t = time; t > 0; t = back[t - 1])
            if (emitted[t - 1] >= 0) result[count++] = emitted[t - 1];
        std::reverse(result, result + count);
        return count;
    } catch (...) {
        return -2;
    }
}
