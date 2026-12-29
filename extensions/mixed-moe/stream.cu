// Checkpoint integration harness. One JSON request per line.
#include "decoder.cuh"
#include <chrono>
#include <iostream>
using namespace mixed_moe;
using Clock=std::chrono::steady_clock;
double elapsed(Clock::time_point start) {
    return std::chrono::duration<double,std::milli>(Clock::now()-start).count();
}

int main(int argc,char** argv) try {
    bool fp8=false,a4=false;
    if (argc<4) throw std::invalid_argument("expected CHECKPOINT LAYOUT SLOTS [--kv-e4m3] [--moe-a4]");
    for (int i=4;i<argc;++i) {
        if (std::string(argv[i])=="--kv-e4m3" && !fp8) fp8=true;
        else if (std::string(argv[i])=="--moe-a4" && !a4) a4=true;
        else throw std::invalid_argument("invalid replay flag");
    }
    auto started=Clock::now();
    const Layout layout(argv[1],std::string(argv[2])=="-" ? "" : argv[2]);
    std::cerr<<"Layout "<<elapsed(started)<<" ms\n";
    const auto config=Json::parse(std::ifstream(fs::path(argv[1])/"config.json"));
    if (fp8) TextDecoder::validate_kv(layout,config);
    const auto& text=config.at("text_config");
    unsigned slots=std::stoul(argv[3]);
    TextDecoder model(layout,text,slots,0,0,fp8);
    TextDecoder::Session session(model,2048);
    std::cerr<<"Ready "<<elapsed(started)<<" ms\n";
    std::unique_ptr<TextDecoder::Session> reference;
    std::string line;
    while (std::getline(std::cin,line)) try {
        auto request=Json::parse(line);
        auto& prompt=request.at("input_ids");
        auto& limit=request.at("max_new_tokens");
        if (!prompt.is_array() || prompt.empty() || prompt.size()>2048 || !limit.is_number_unsigned() ||
            limit<1 || limit>2049-prompt.size()) throw std::invalid_argument("invalid request length");
        for (auto& t:prompt) if (!t.is_number_unsigned() || t>=248320)
            throw std::invalid_argument("invalid input ID");
        auto ids=prompt.get<std::vector<uint32_t>>();
        unsigned count=limit.get<unsigned>();
        auto history=ids;
        bool verify=request.value("verify_recompute",false);
        if (verify && !reference) reference=std::make_unique<TextDecoder::Session>(model,2048);
        Json result=Json::object();
        auto begin=Clock::now();
        auto loads=model.cache().loads(),hits=model.cache().hits();
        session.reset();
        for (unsigned i=0;i<count;++i) {
            auto start=Clock::now();
            std::vector<float> scores;
            size_t step=request.value("step",32u);
            if (!step || step>32) throw std::invalid_argument("invalid chunk");
            for (size_t j=0;j<ids.size();j+=step) {
                const bool emit=j+step>=ids.size();
                scores=model.forward(session,ids.data()+j,std::min(step,ids.size()-j),a4 && i==0,emit);
                if (!emit && !scores.empty()) throw std::runtime_error("unexpected intermediate logits");
            }
            if (verify) {
                reference->reset();
                // Preserve the prompt boundary when replaying A16 decode history.
                auto all=model.forward(*reference,history.data(),a4 ? prompt.size() : history.size(),a4);
                if (a4 && i) all=model.forward(*reference,history.data()+prompt.size(),i);
                if (all!=scores || reference->position()!=session.position())
                    throw std::runtime_error("incremental logits differ from full recomputation");
                result["verified_positions"]=i+1;
            }
            auto best=std::max_element(scores.begin(),scores.end());
            ids.assign(1,uint32_t(best-scores.begin()));
            history.push_back(ids[0]);
            result["token_ids"].push_back(ids[0]);
            result["logits"].push_back(*best);
            result["ms"].push_back(elapsed(start));
            std::cerr<<ids[0]<<" "<<*best<<" at "<<elapsed(begin)<<" ms\n";
        }
        result["elapsed_ms"]=elapsed(begin);
        result["loads"]=model.cache().loads()-loads;
        result["hits"]=model.cache().hits()-hits;
        result["expert_bytes"]=model.cache().allocated();
        std::cout<<result<<std::endl;
    } catch(const std::exception& e) {
        std::cout<<Json{{"error",e.what()}}<<std::endl;
    }
} catch(const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
