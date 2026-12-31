// Checkpoint integration harness. One JSON request per line.
#include "decoder.cuh"
#include "execution.hpp"
#include <cstring>
#include <optional>
#include <chrono>
#include <iostream>
using namespace mixed_moe;
using Clock=std::chrono::steady_clock;
double elapsed(Clock::time_point start) {
    return std::chrono::duration<double,std::milli>(Clock::now()-start).count();
}

int main(int argc,char** argv) try {
    bool fp8=false,a4=false;
    const bool raw=argc==7 && std::string(argv[6])=="--raw-logits";
    const bool installed=(argc==6 || raw) && std::string(argv[3])=="--execution";
    if (raw && !installed) throw std::invalid_argument("raw logits require an execution plan");
    if (argc<4) throw std::invalid_argument("expected CHECKPOINT LAYOUT (SLOTS [--kv-e4m3] [--moe-a4] | --execution PLUGIN.json GPU_UUID [--raw-logits])");
    for (int i=4;!installed && i<argc;++i) {
        if (std::string(argv[i])=="--kv-e4m3" && !fp8) fp8=true;
        else if (std::string(argv[i])=="--moe-a4" && !a4) a4=true;
        else throw std::invalid_argument("invalid replay flag");
    }
    auto started=Clock::now();
    const auto config=Json::parse(std::ifstream(fs::path(argv[1])/"config.json"));
    Execution profile{2048,32,0};
    if (installed) {
        auto options=Json::parse(std::ifstream(argv[4]));
        if (!options.contains("execution")) throw std::invalid_argument("missing execution plan");
        profile=execution(options);
        fp8=profile.fp8_kv;
        a4=profile.a4_prefill;
    } else profile.slots=std::stoul(argv[3]);
    const Layout layout(argv[1],std::string(argv[2])=="-" ? "" : argv[2],profile.input_cache_bytes);
    std::cerr<<"Layout "<<elapsed(started)<<" ms\n";
    if (fp8) TextDecoder::validate_kv(layout,config);
    const auto& text=config.at("text_config");
    muxrt::CudaFixedPool pool(muxrt::CudaFixedPool::Lifetime::LoadOnly);
    std::optional<LoadMemory> load;
    std::string domain;
    uint64_t peak=0;
    if (installed) {
        checked(cudaSetDeviceFlags(cudaDeviceScheduleYield));
        domain=std::string("cuda:")+argv[5];
        peak=muxrt::CudaFixedPool::resident_mib(profile.resident_bytes())+16+128;
        pool.prepare({{"domain",domain},{"peak_mib",peak},{"outside_pool_mib",192}});
        load.emplace(pool);
    }
    TextDecoder model(layout,text,profile.slots,profile.fixed_per_layer,profile.host_slots,
                      fp8,profile.chunk,profile.first_route,profile.pin_slots,profile.preload_experts);
    TextDecoder::Session session(model,profile.context);
    std::unique_ptr<TextDecoder::Session> reference;
    if (installed) {
        reference=std::make_unique<TextDecoder::Session>(model,profile.context);
        load.reset();
        std::cerr<<pool.ready(Json{{domain,peak}})<<std::endl;
    }
    std::cerr<<"Host pinned "<<model.cache().pinned_bytes()<<" total "<<model.cache().host_bytes()<<"\n";
    std::cerr<<"Ready "<<elapsed(started)<<" ms\n";
    std::string line;
    while (std::getline(std::cin,line)) try {
        auto request=Json::parse(line);
        auto& prompt=request.at("input_ids");
        auto& limit=request.at("max_new_tokens");
        if (!prompt.is_array() || prompt.empty() || prompt.size()>profile.context || !limit.is_number_unsigned() ||
            limit<1 || limit>profile.context+1-prompt.size()) throw std::invalid_argument("invalid request length");
        for (auto& t:prompt) if (!t.is_number_unsigned() || t>=248320)
            throw std::invalid_argument("invalid input ID");
        const auto width=request.value("step",Json(profile.chunk));
        if (!width.is_number_unsigned() || width<1 || width>profile.chunk)
            throw std::invalid_argument("invalid chunk");
        const size_t step=width.get<unsigned>();
        auto ids=prompt.get<std::vector<uint32_t>>();
        unsigned count=limit.get<unsigned>();
        auto history=ids;
        bool verify=request.value("verify_recompute",false);
        if (verify && !reference) reference=std::make_unique<TextDecoder::Session>(model,profile.context);
        Json result=Json::object();
        auto begin=Clock::now();
        auto loads=model.cache().loads(),hits=model.cache().hits();
        size_t prefill_restores=0,decode_restores=0;
        session.reset();
        for (unsigned i=0;i<count;++i) {
            const auto restores=model.cache().restores();
            auto start=Clock::now();
            std::vector<float> scores;
            for (size_t j=0;j<ids.size();j+=step) {
                const bool emit=j+step>=ids.size();
                scores=model.forward(session,ids.data()+j,std::min(step,ids.size()-j),a4 && i==0,emit);
                if (!emit && !scores.empty()) throw std::runtime_error("unexpected intermediate logits");
            }
            // Count only requested work, excluding the verification replay.
            // A host-backed miss transfers weights even when loads stays zero.
            (i ? decode_restores : prefill_restores)+=model.cache().restores()-restores;
            if (verify) {
                reference->reset();
                // Preserve the prompt boundary when replaying A16 decode history.
                auto all=model.forward(*reference,history.data(),a4 ? prompt.size() : history.size(),a4);
                if (a4 && i) all=model.forward(*reference,history.data()+prompt.size(),i);
                if (all.size()!=248320 || scores.size()!=all.size() ||
                    reference->position()!=session.position())
                    throw std::runtime_error("invalid recomputation shape or position");
                if (std::memcmp(all.data(),scores.data(),scores.size()*sizeof(float))) {
                    // Keep the strict full-history failure. Rebuild the same
                    // history again with the original prompt/decode boundary
                    // to distinguish a schedule change from state drift.
                    reference->reset();
                    std::vector<float> replay;
                    for (size_t j=0;j<prompt.size();j+=step) {
                        const auto n=std::min(step,prompt.size()-j);
                        replay=model.forward(*reference,history.data()+j,n,a4,j+n==prompt.size());
                    }
                    for (size_t j=prompt.size();j<history.size();++j)
                        replay=model.forward(*reference,history.data()+j,1);
                    size_t different=0;
                    for (size_t j=0;j<scores.size();++j)
                        different+=std::memcmp(&scores[j],&all[j],sizeof(float))!=0;
                    auto winner=[](const auto& v){return std::max_element(v.begin(),v.end())-v.begin();};
                    const bool identical=reference->position()==session.position() &&
                        replay.size()==scores.size() &&
                        !std::memcmp(replay.data(),scores.data(),scores.size()*sizeof(float));
                    std::cerr<<Json{{"history",history.size()},{"prompt",prompt.size()},
                        {"step",step},{"different_scores",different},{"width",scores.size()},
                        {"same_schedule_exact",identical},{"incremental_id",winner(scores)},
                        {"recomputed_id",winner(all)}}<<std::endl;
                    throw std::runtime_error("incremental logits differ from full recomputation");
                }
                result["verified_positions"]=i+1;
                result["verified_width"]=scores.size();
            }
            if (raw) {
                // One native FP32 vocabulary row per generated token. All
                // diagnostics stay on stderr and any failure aborts the run.
                if (scores.size()!=248320 || !std::cout.write(reinterpret_cast<const char*>(scores.data()),
                                                              scores.size()*sizeof(float)))
                    throw std::runtime_error("invalid or unwritable score row");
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
        if (installed && !raw) {
            result["host_restores"]={{"prefill",prefill_restores},{"decode",decode_restores},
                                     {"slot_bytes",model.cache().slot_bytes()}};
        }
        if (!raw) std::cout<<result<<std::endl;
    } catch(const std::exception& e) {
        if (raw) throw;
        std::cout<<Json{{"error",e.what()}}<<std::endl;
    }
    if (raw && !std::cout.flush()) throw std::runtime_error("cannot flush scores");
} catch(const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
