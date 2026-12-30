// Consume one raw vocabulary row per frozen prompt. Discard each row after
// testing a single final BF16 write, leaving all upstream computation fixed.
#include <cuda_bf16.h>
#include <nlohmann/json.hpp>
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <set>
#include <stdexcept>
#include <vector>

using Json=nlohmann::json;
constexpr unsigned width=248320;

static float rounded(float x) {
    float result=__bfloat162float(__float2bfloat16_rn(x));
    if (!std::isfinite(result)) throw std::runtime_error("nonfinite vocabulary score");
    return result;
}

int main(int argc,char** argv) try {
    if (argc!=3) throw std::runtime_error("expected development answers and activation mode");
    const std::string mode=argv[2];
    if (mode!="a8" && mode!="a16" && mode!="terminal") throw std::runtime_error("unknown activation mode");
    auto panel=Json::parse(std::ifstream(argv[1]));
    const auto& rows=panel.at("rows");
    if (panel.at("split")!="development" || rows.size()!=384)
        throw std::runtime_error("wrong panel");
    std::set<unsigned> seen;
    std::vector<float> values(width),bf(width);
    Json results=Json::array();
    for (const auto& row:rows) {
        unsigned id=row.at(0),expected=row.at(1),saved=row.at(3);
        if (!seen.insert(id).second || expected>=width || saved>=width ||
            !std::cin.read(reinterpret_cast<char*>(values.data()),width*sizeof(float)))
            throw std::runtime_error("invalid row or truncated stream");
        std::transform(values.begin(),values.end(),bf.begin(),rounded);
        unsigned first=std::max_element(values.begin(),values.end())-values.begin();
        unsigned pick=std::max_element(bf.begin(),bf.end())-bf.begin();
        if ((mode=="a8" && first!=saved) || bf[first]!=bf[pick]) throw std::runtime_error("winner mismatch");
        Json ties=Json::array();
        unsigned exact_ties=std::count(values.begin(),values.end(),values[first]);
        for (unsigned j=0;j<width;++j)
            if (bf[j]==bf[pick]) ties.push_back(j);
        results.push_back({{"id",id},{"fp32",first},{"best",values[first]},{"expected",values[expected]},{"gap",values[first]-values[expected]},
                           {"rounded_gap",bf[pick]-bf[expected]},{"max_ids",ties},{"exact_ties",exact_ties}});
    }
    if (std::cin.peek()!=EOF || std::cin.bad()) throw std::runtime_error("unexpected trailing data");
    std::cout<<results.dump()<<'\n';
    if (!std::cout) throw std::runtime_error("write failed");
} catch (const std::exception& error) {
    std::cerr<<error.what()<<'\n';
    return 1;
}
