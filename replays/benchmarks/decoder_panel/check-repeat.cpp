// Compare one native FP32 vocabulary row per request. Keep only the
// first row for each distinct input. No prompts or logits leave the check.
#include <nlohmann/json.hpp>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <vector>
using Json=nlohmann::json;
struct Baseline {
    size_t index;
    std::vector<float> scores;
    Baseline(size_t i,const std::vector<float>& row):index(i),scores(row){}
};
int main(int argc,char** argv) try {
    if(argc!=3)throw std::runtime_error("expected REQUESTS.jsonl VOCAB_SIZE");
    const auto width=Json::parse(argv[2]);
    if(!width.is_number_unsigned() || width<1 || width>1048576)
        throw std::runtime_error("invalid vocabulary size");
    const size_t n=width.get<size_t>();
    std::ifstream input(argv[1]);
    if(!input)throw std::runtime_error("missing requests");
    std::map<std::vector<uint32_t>,Baseline> seen;
    size_t index=0,repeats=0;
    bool changed=false;
    std::vector<float> row(n);
    std::string line;
    while(std::getline(input,line)){
        auto request=Json::parse(line);
        auto& tokens=request.at("input_ids");
        if(!tokens.is_array() || tokens.empty() || request.at("max_new_tokens")!=1)
            throw std::runtime_error("expected nonempty one-token request");
        for(auto& t:tokens)if(!t.is_number_unsigned() || t>=n)
            throw std::runtime_error("invalid token ID");
        if(!std::cin.read(reinterpret_cast<char*>(row.data()),n*sizeof(float)))
            throw std::runtime_error("missing score row");
        for(float v:row)if(!std::isfinite(v))throw std::runtime_error("nonfinite score");
        auto [it,first]=seen.try_emplace(tokens.get<std::vector<uint32_t>>(),index,row);
        auto& ref=it->second;
        size_t differences=0;
        if(!first){
            ++repeats;
            for(size_t j=0;j<n;++j)
                differences+=std::memcmp(&row[j],&ref.scores[j],sizeof(float))!=0;
            changed|=differences!=0;
        }
        auto pick=std::max_element(row.begin(),row.end())-row.begin();
        std::cout<<Json{{"index",index++},{"first",ref.index},{"tokens",tokens.size()},
                        {"pick",pick},{"changed_scores",differences}}<<'\n';
    }
    if(!input.eof() || !repeats || std::cin.peek()!=EOF || std::cin.bad() || !std::cout.flush())
        throw std::runtime_error("invalid request or score count");
    return changed?1:0;
}catch(const std::exception& e){
    std::cerr<<e.what()<<'\n';
    return 2;
}
