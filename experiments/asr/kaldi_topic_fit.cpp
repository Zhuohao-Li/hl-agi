// Count same-line word pairs in the normalized OpenSLR 11 training text.
// Usage: counter source.txt.gz words.txt (run in a private temporary directory).
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>
#include <zlib.h>

namespace {
constexpr int top = 49152, skip = 160, anchors = 2048;

void uppercase(std::string &word) {
    for (char &c : word)
        if (c >= 'a' && c <= 'z') c -= 'a' - 'A';
}

// Cache token IDs on disk until the global frequency ranking is available.
// Zero marks a sentence boundary, so unknown words still occupy one position.
std::vector<int32_t> rank_words(const char *source, const char *words) {
    std::ifstream vocab(words);
    std::unordered_map<std::string, int> ids;
    std::string word;
    int id;
    while (vocab >> word >> id) {
        uppercase(word);
        if (id < 0 || !ids.emplace(word, id).second)
            throw std::runtime_error("Invalid vocabulary");
    }
    if (!vocab.eof() || ids.at("<EPS>") != 0) throw std::runtime_error("Expected epsilon ID 0");
    const int unk = ids.at("<UNK>");
    std::vector<char> seen(ids.size());
    for (const auto &entry : ids)
        if (seen.at(entry.second)++) throw std::runtime_error("Duplicate word ID");

    std::vector<uint32_t> freq(ids.size());
    std::ofstream out("tokens", std::ios::binary);
    out.exceptions(std::ios::failbit | std::ios::badbit);
    gzFile input = gzopen(source, "rb");
    if (!input) throw std::runtime_error("Missing compressed corpus");
    gzbuffer(input, 1 << 22);
    std::vector<int32_t> block;
    block.reserve(1 << 20);
    auto emit = [&](int32_t value) {
        block.push_back(value);
        if (block.size() == block.capacity()) {
            out.write(reinterpret_cast<const char *>(block.data()), block.size() * sizeof(int32_t));
            block.clear();
        }
    };
    char line[1 << 18];
    while (gzgets(input, line, sizeof(line))) {
        if (!std::strchr(line, '\n') && !gzeof(input))
            throw std::runtime_error("Unexpected line length");
        char *p = line;
        while (*p) {
            while (*p && *p <= ' ') ++p;
            const char *start = p;
            while (*p > ' ') ++p;
            if (p == start) break;
            word.assign(start, p - start);
            uppercase(word);
            auto it = ids.find(word);
            int token = it == ids.end() ? unk : it->second;
            if (token == 0) throw std::runtime_error("Unexpected epsilon in training text");
            ++freq[token];
            emit(token);
        }
        emit(0);
    }
    bool complete = gzeof(input);
    if (gzclose(input) != Z_OK || !complete) throw std::runtime_error("Invalid gzip input");
    out.write(reinterpret_cast<const char *>(block.data()), block.size() * sizeof(int32_t));
    out.close();

    // Break frequency ties by ascending Kaldi ID, independent of map traversal.
    std::vector<int32_t> order(freq.size()), ranks(freq.size());
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return freq[a] > freq[b]; });
    for (size_t i = 0; i < order.size(); ++i) ranks[order[i]] = i;
    return ranks;
}

template<class T>
void save(const char *path, const std::vector<T> &data) {
    std::ofstream out(path, std::ios::binary);
    out.exceptions(std::ios::failbit | std::ios::badbit);
    out.write(reinterpret_cast<const char *>(data.data()), data.size() * sizeof(T));
    out.close();
}

void count_pairs(const std::vector<int32_t> &ranks) {
    const int n = std::min<int>(top, ranks.size());
    std::vector<uint32_t> pairs(size_t(n) * anchors);
    std::vector<uint64_t> totals(n);
    std::vector<int32_t> block(1 << 20);
    std::ifstream in("tokens", std::ios::binary);
    int recent[16], pos = 0;
    while (in.read(reinterpret_cast<char *>(block.data()), block.size() * sizeof(int32_t))
           || in.gcount()) {
        const size_t count = in.gcount() / sizeof(int32_t);
        for (size_t k = 0; k < count; ++k) {
            if (block[k] == 0) {
                pos = 0;
                continue;
            }
            int i = ranks[block[k]];
            if (i >= skip && i < n) {
                for (int gap = 4; gap <= std::min(pos, 12); ++gap) {
                    int j = recent[(pos - gap) & 15];
                    if (j < skip || j >= n) continue;
                    // Count both directions, including non-anchor contexts in the marginals.
                    ++totals[i];
                    ++totals[j];
                    if (j < skip + anchors) ++pairs[size_t(i) * anchors + j - skip];
                    if (i < skip + anchors) ++pairs[size_t(j) * anchors + i - skip];
                }
            }
            recent[pos++ & 15] = i;
        }
    }
    if (!in.eof()) throw std::runtime_error("Cannot read cached token stream");
    save("rank", ranks);
    save("context", totals);
    save("co", pairs);
}
}  // namespace

int main(int argc, char **argv) {
    if (argc != 3) return 2;
    try {
        count_pairs(rank_words(argv[1], argv[2]));
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
