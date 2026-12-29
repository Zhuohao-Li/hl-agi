// Stream OpenSLR's trigram or four-gram text through the Kaldi symbol table.
// Preserve the source probabilities and backoffs for every retained n-gram.
#include <array>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>

using namespace std;

static string_view field(string_view& line) {
    const auto start = line.find_first_not_of(" \t\r");
    if (start == line.npos) return {};
    line.remove_prefix(start);
    const auto end = line.find_first_of(" \t\r");
    const auto token = line.substr(0, end);
    line.remove_prefix(token.size());
    return token;
}

int main(int argc, char** argv) try {
    if (argc != 3) throw runtime_error("Expected words.txt and an output ARPA path");
    ios::sync_with_stdio(false);
    cin.tie(nullptr);
    ifstream words(argv[1]);
    unordered_map<string, string> ids;
    string word, id;
    while (words >> word >> id) {
        if (word == "<eps>" || word[0] == '#') continue;
        if (!ids.emplace(word, id).second) throw runtime_error("Duplicate word");
    }
    for (auto key : {"<s>", "</s>", "<unk>"})
        if (!ids.count(key)) throw runtime_error("Missing required word symbol");

    ofstream out(argv[2], ios::binary);
    out.exceptions(ios::failbit | ios::badbit);
    array<long long, 5> counts{}, declared{}, observed{};
    int order = 0;
    auto header = [&] {
        out << "\\data\\\n";
        for (int n = 1; n <= order; ++n)
            out << "ngram " << n << '=' << left << setw(12) << counts[n] << '\n';
    };
    unordered_set<string> unigrams;
    string line, mapped;
    int n = 0;
    bool complete = false;
    while (getline(cin, line)) {
        string_view rest(line);
        const auto probability = field(rest);
        if (probability.empty()) continue;
        if (probability == "\\end\\") {
            complete = true;
            break;
        }
        if (!n && probability == "ngram") {
            istringstream row{string(rest)};
            int index;
            char equals;
            if (!(row >> index >> equals) || index != order + 1 || index > 4 ||
                equals != '=' || !(row >> declared[index]))
                throw runtime_error("Invalid ARPA count");
            ++order;
            continue;
        }
        if (probability.front() == '\\') {
            if (probability == "\\data\\" && !n) continue;
            if (++n > order || probability != "\\" + to_string(n) + "-grams:")
                throw runtime_error("Unexpected ARPA order");
            // Reserve fixed-width counts. Only words with unigrams can occur later.
            if (n == 1) header();
            if (n == 2) {
                for (auto it = ids.begin(); it != ids.end();)
                    if (!unigrams.count(it->first)) it = ids.erase(it);
                    else ++it;
            }
            out << '\n' << probability << '\n';
            continue;
        }
        if (!n) continue;
        ++observed[n];
        mapped.clear();
        bool keep = true, begins = false;
        for (int i = 0; i < n; ++i) {
            word.assign(field(rest));
            if (word.empty()) throw runtime_error("Missing n-gram word");
            for (char& c : word)
                if ('A' <= c && c <= 'Z') c += 'a' - 'A';
            auto it = ids.find(word);
            if (!i) begins = word == "<s>";
            if (it == ids.end() || (i && word == "<s>") ||
                (word == "</s>" && (i + 1 < n || (begins && n == 2)))) {
                keep = false;
                break;
            }
            if (n == 1 && !unigrams.insert(word).second)
                throw runtime_error("Duplicate lowercased unigram");
            mapped += (i ? " " : "\t");
            mapped += it->second;
        }
        if (!keep) continue;
        const auto backoff = field(rest);
        if (!field(rest).empty()) throw runtime_error("Malformed n-gram");
        out << probability << mapped;
        if (n < order && !backoff.empty()) out << '\t' << backoff;
        out << '\n';
        ++counts[n];
    }
    if (!complete) throw runtime_error("Missing ARPA end marker");
    if (order < 3 || observed != declared) throw runtime_error("Invalid n-gram counts");
    for (int i = 1; i <= order; ++i)
        if (!counts[i]) throw runtime_error("Missing n-gram order");
    for (auto key : {"<s>", "</s>", "<unk>"})
        if (!unigrams.count(key)) throw runtime_error("Missing ARPA boundary or unknown word");
    out << "\n\\end\\\n";
    out.seekp(0);
    header();
    out.close();
    return 0;
} catch (const exception& e) {
    cerr << e.what() << '\n';
    return 1;
}
