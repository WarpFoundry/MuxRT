// Read one native vocabulary row for each (development prompt, mode).
#include <nlohmann/json.hpp>
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <set>
#include <stdexcept>
#include <vector>

using Json = nlohmann::json;
constexpr unsigned width = 248320;
static_assert(sizeof(float) == 4);

int main(int argc, char** argv) try {
    if (argc != 3) throw std::runtime_error("expected labels and control output path");
    auto panel = Json::parse(std::ifstream(argv[1]));
    const auto& rows = panel.at("rows");
    if (panel.at("split") != "development" || rows.size() != 384)
        throw std::runtime_error("wrong panel");
    std::ofstream control(argv[2], std::ios::binary);
    control.exceptions(std::ios::failbit | std::ios::badbit);
    std::set<unsigned> seen;
    std::vector<float> scores(width), baseline(width);
    Json results = Json::array();
    for (const auto& row : rows) {
        unsigned id = row.at(0), expected = row.at(1);
        if (!seen.insert(id).second || expected >= width)
            throw std::runtime_error("invalid label");
        Json modes = Json::array();
        for (unsigned mode = 0; mode < 4; ++mode) {
            auto bytes = reinterpret_cast<char*>(scores.data());
            if (!std::cin.read(bytes, width * sizeof(float)))
                throw std::runtime_error("truncated stream");
            unsigned winner = std::max_element(scores.begin(), scores.end()) - scores.begin();
            if (mode == 0) {
                if (winner != row.at(3)) throw std::runtime_error("control mismatch");
                control.write(bytes, width * sizeof(float));
                baseline = scores;
            }
            unsigned rank = 1, changed = 0, ties = 0;
            double delta = 0;
            for (unsigned j = 0; j < width; ++j) {
                float x = scores[j];
                if (!std::isfinite(x)) throw std::runtime_error("nonfinite score");
                rank += x > scores[expected] || (x == scores[expected] && j < expected);
                ties += x == scores[winner];
                changed += x != baseline[j];
                delta = std::max(delta, std::abs(double(x) - baseline[j]));
            }
            modes.push_back({{"winner", winner}, {"rank", rank}, {"ties", ties},
                             {"gap", double(scores[winner]) - scores[expected]},
                             {"changed", changed}, {"max_delta", delta}});
        }
        results.push_back({{"id", id}, {"modes", modes}});
    }
    control.close();
    if (std::cin.peek() != EOF || std::cin.bad()) throw std::runtime_error("stream error");
    std::cout << results.dump() << '\n';
} catch (const std::exception& ex) {
    std::cerr << ex.what() << '\n';
    return 1;
}
