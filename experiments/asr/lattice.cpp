// Keep the Viterbi start of each trie node, then retain several word exits.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <unordered_map>
#include <utility>
#include <vector>

extern "C" int word_arcs(const int32_t* parent, const int32_t* state, const int32_t* ends,
                         const double* frames, const double* penalty, int time, int states,
                         int nodes, int words, int n, int32_t* start, int32_t* ids,
                         double* total, double* best) noexcept {
    try {
        std::vector<double> score(nodes, std::numeric_limits<double>::infinity());
        std::vector<int> begin(nodes);
        std::vector<std::pair<double, int>> exits;
        exits.reserve(std::min(n, words));
        best[0] = score[0] = 0;
        for (int t = 0; t < time; ++t, frames += states, start += n, ids += n, total += n) {
            for (int j = nodes - 1; j > 0; --j) {
                const int p = parent[j];
                const double advance = score[p], stay = score[j];
                const bool move = advance < stay;
                begin[j] = begin[move ? p : j];
                score[j] = (move ? advance : stay) + frames[state[j]];
            }

            // A bounded max heap. Later dictionary IDs lose equal-cost ties.
            exits.clear();
            double cutoff = std::numeric_limits<double>::infinity();
            for (int i = 0; i < words; ++i) {
                const double value = score[ends[i]] + penalty[i];
                if (value >= cutoff || !std::isfinite(value)) continue;
                if (int(exits.size()) == n) {
                    std::pop_heap(exits.begin(), exits.end());
                    exits.pop_back();
                }
                exits.emplace_back(value, i);
                std::push_heap(exits.begin(), exits.end());
                if (int(exits.size()) == n) cutoff = exits.front().first;
            }
            std::sort_heap(exits.begin(), exits.end());
            for (int k = 0; k < int(exits.size()); ++k) {
                total[k] = exits[k].first;
                ids[k] = exits[k].second;
                start[k] = begin[ends[ids[k]]];
            }
            score[0] += frames[state[0]];
            if (!exits.empty()) score[0] = std::min(score[0], total[0]);
            best[t + 1] = score[0];
            begin[0] = t + 1;
        }
        return 0;
    } catch (...) {
        return -2;
    }
}

namespace {
struct Link {
    int previous, word, seen = -1;
};
struct Path {
    double cost;
    int id;
};
struct Cursor {
    double cost, base;
    int start, word, rank = 0;
    bool operator>(const Cursor& other) const {
        return cost == other.cost ? word > other.word : cost > other.cost;
    }
};
}  // namespace

// Merge sorted predecessor lists at each boundary. Interning (prefix, word)
// lets silence share the same transcript as an alternative word alignment.
extern "C" int lattice_nbest(const int32_t* start, const int32_t* ids, const double* total,
                             const double* quiet, int time, int n, double* scores,
                             int32_t* lengths, int32_t* output) noexcept {
    try {
        std::vector<std::vector<Path>> paths(time + 1);
        std::vector<Link> links{{-1, -1}};
        std::unordered_map<uint64_t, int> prefixes;
        std::vector<Cursor> pending;
        paths[0].push_back({0, 0});
        for (int t = 0; t < time; ++t, start += n, ids += n, total += n) {
            pending.clear();
            if (std::isfinite(quiet[t])) pending.push_back({quiet[t], quiet[t], t, -1});
            for (int j = 0; j < n && ids[j] >= 0; ++j)
                pending.push_back({total[j], total[j], start[j], ids[j]});
            std::make_heap(pending.begin(), pending.end(), std::greater<Cursor>());
            auto& result = paths[t + 1];
            while (!pending.empty() && int(result.size()) < n) {
                std::pop_heap(pending.begin(), pending.end(), std::greater<Cursor>());
                Cursor c = pending.back();
                pending.pop_back();
                const auto& prior = paths[c.start];
                int id = prior[c.rank].id;
                if (c.word >= 0) {
                    const uint64_t key = (uint64_t(id) << 32) | uint32_t(c.word);
                    auto [entry, added] = prefixes.emplace(key, links.size());
                    if (added) links.push_back({id, c.word});
                    id = entry->second;
                }
                if (links[id].seen != t) {
                    links[id].seen = t;
                    result.push_back({c.cost, id});
                }
                if (++c.rank < int(prior.size())) {
                    // Keep the first path bit-identical to word_arcs.
                    c.cost = c.base + (prior[c.rank].cost - prior[0].cost);
                    if (std::isfinite(c.cost)) {
                        pending.push_back(c);
                        std::push_heap(pending.begin(), pending.end(), std::greater<Cursor>());
                    }
                }
            }
        }
        int count = 0;
        for (auto [cost, id] : paths.back()) {
            int length = 0;
            for (; id; id = links[id].previous) output[length++] = links[id].word;
            std::reverse(output, output + length);
            output += time;
            scores[count] = cost;
            lengths[count++] = length;
        }
        return count;
    } catch (...) {
        return -2;
    }
}
