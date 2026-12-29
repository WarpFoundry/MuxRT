#include <muxrt/greedy_score.hpp>
#include <limits>
#include <iostream>

int main() {
    auto test=[](const std::vector<float>& logits,int32_t expected,double score) {
        int32_t token=-1;
        float p=1;
        muxrt::llm::score_greedy(logits,token,p);
        if (token!=expected || std::abs(double(p)-score)>1.e-6)
            throw std::runtime_error("greedy mismatch");
    };
    test({10000,9999,10000},0,-std::log(2+std::exp(-1.)));
    test({-20000,-10000},1,0.);
    test(std::vector<float>(248320,0.f),0,-std::log(248320.));
    using muxrt::llm::ranked_tokens;
    if (ranked_tokens({-4,0,2,2,2,1},3)!=std::vector<int32_t>({2,3,4}) ||
        ranked_tokens({7,7,8,7},3)!=std::vector<int32_t>({2,0,1}) ||
        ranked_tokens(std::vector<float>(248320,0),1)!=std::vector<int32_t>({0}))
        throw std::runtime_error("unstable ranking");
    for (unsigned k : {0u,21u}) {
        try {
            ranked_tokens(std::vector<float>(32,1),k);
            return 1;
        } catch (const std::invalid_argument&) {}
    }
    int32_t token;
    float p;
    try {
        muxrt::llm::score_greedy({1,std::numeric_limits<float>::quiet_NaN()},token,p);
        return 1;
    } catch (const std::runtime_error&) {}
    std::cout<<"Greedy scores match the unfiltered distribution\n";
}
