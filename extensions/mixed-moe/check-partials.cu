#include <muxrt/greedy_partials.cuh>
#include <muxrt/greedy_score.hpp>
#include <iostream>
#include <random>
#include <cstring>

namespace pick=muxrt::cuda::greedy;
static void check(cudaError_t rc) {
    if (rc!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
}
int main() try {
    constexpr unsigned vocab=248320;
    float* device;
    pick::Partial* scratch;
    check(cudaMalloc(&device,vocab*sizeof(float)));
    check(cudaMalloc(&scratch,sizeof(pick::Partials)));
    unsigned direct=0,fallback=0;
    auto test=[&](const std::vector<float>& logits,bool invalid=false) {
        check(cudaMemcpy(device,logits.data(),logits.size()*sizeof(float),cudaMemcpyHostToDevice));
        int32_t expected=-1;
        float score=0;
        if (!invalid) muxrt::llm::score_greedy(logits,expected,score);
        for (bool scored:{false,true}) {
            if (scored) pick::partials<true><<<pick::partitions,256>>>(device,logits.size(),scratch);
            else pick::partials<false><<<pick::partitions,256>>>(device,logits.size(),scratch);
            check(cudaGetLastError());
            pick::Partials records;
            check(cudaMemcpy(records.data(),scratch,sizeof(records),cudaMemcpyDeviceToHost));
            int32_t token=-1;
            float result=1;
            bool selected=false;
            try {
                selected=pick::finish(records,logits.size(),token,scored ? &result : nullptr);
            } catch (const std::runtime_error&) {
                if (!invalid) throw;
                continue;
            }
            if (invalid) throw std::logic_error("accepted nonfinite score");
            if (!selected) {
                if (!scored || token!=-1 || result!=1) throw std::logic_error("partial fallback");
                ++fallback;
            } else {
                if (token!=expected || (scored && std::memcmp(&result,&score,sizeof(float))))
                    throw std::logic_error("GPU selection changed ID or score");
                if (scored) ++direct;
            }
        }
    };
    test({1.f});
    test({-0.f,0.f,-1.f});
    test({-100.f,40.f,-10.f});
    std::vector<float> values(vocab,-5.f);
    test(values);
    values.back()=values[65536]=values[257]=3;
    test(values);
    std::mt19937 rng(342);
    for (unsigned trial=0;trial<96;++trial) {
        for (auto& x:values) x=(int(rng()%100001)-50000)*0.0004f;
        values[trial*113]=22.f+0.25f*trial;
        test(values);
    }
    for (float x:{INFINITY,-INFINITY,NAN}) {
        values.back()=x;
        test(values,true);
    }
    if (direct<40 || fallback<2) throw std::logic_error("missing selection path");
    check(cudaFree(scratch));
    check(cudaFree(device));
    std::cout<<"direct "<<direct<<" fallback "<<fallback<<'\n';
} catch (const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
