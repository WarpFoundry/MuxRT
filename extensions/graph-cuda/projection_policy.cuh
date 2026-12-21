#pragma once
#include <muxrt/tensor_timing.hpp>

namespace graph {
struct ProjectionChoice {
    std::string key, record;
    std::shared_ptr<TensorTuning> calibration;
    std::vector<double> medians;
    size_t selected=0, candidates=2;
};

// One policy per lowered graph. A deployed dispatch never consults the
// offline timing cache. Only a live probe may defer binding short tails.
class ProjectionPolicy {
    std::shared_ptr<TensorTuning> timer;
    bool calibrate=false, gates_only=false;
    // A measured plan is immutable. Never merge it with process-local timing records.
    std::map<string,size_t> fixed;
    std::set<string> bound;
    std::function<std::string(const std::string&)> record_name;
    std::map<std::tuple<int,int,int,bool,bool>,std::shared_ptr<ProjectionChoice>> choices;

public:
    bool enabled() const { return timer || !fixed.empty(); }
    bool calibrating() const { return timer && calibrate; }
    bool dynamic_prompts() const { return timer && !gates_only; }
    void verify() const {
        require(bound.size()==fixed.size(),"unbound linear dispatch");
    }

    ProjectionPolicy(const Json& plan,bool enabled,const Json* dispatch) {
        if (dispatch) {
            const auto& entries=dispatch->at("choices");
            require(entries.is_object() && !entries.empty(),"empty linear dispatch");
            for (const auto& entry:entries.items()) {
                const auto& index=entry.value();
                require(index.is_number_unsigned() && index>0 && index<=2,"invalid linear candidate");
                fixed.emplace(entry.key(),index.get<size_t>());
            }
            return;
        }
        const char* mode=std::getenv("MUXRT_GRAPH_TUNING");
        const char* cache=std::getenv("MUXRT_CACHE");
        if (!enabled || !mode || !cache || !*cache) return;
        calibrate=string(mode)=="calibrate";
        if (!calibrate && string(mode)!="reuse") return;
        const char* scope=std::getenv("MUXRT_GRAPH_TUNING_SCOPE");
        if (scope && *scope) {
            if (string(scope)!="gates") return;
            gates_only=true;
        }
        // The resolved plan binds the package revision and selected GPU.
        auto id=plan.value("id","");
        if (id.empty() || !plan.contains("release")) return;
        const auto& release=plan.at("release");
        auto revision=Json::array({"graph-projections-v2",id});
        for (auto file:{"worker","weights.bin","muxrt_model.json"}) {
            if (!release.contains(file)) return;
            const auto hash=release.at(file).value("sha256","");
            if (hash.size()!=64) return;
            revision.push_back(hash);
        }
        timer=muxrt::cuda::tensor_timing_cache(cudaStreamPerThread,cache,revision.dump(),128,&record_name);
    }
    std::shared_ptr<ProjectionChoice> bind(int rows,int k,int n,bool gated=false,bool eight=false) {
        if ((gates_only && !gated) || (gated && k%64!=0)) return {};
        if ((!timer && fixed.empty()) || !(rows==1 ? k%64==0 : (eight || rows>=32) && n%32==0)) return {};
        auto& choice=choices[{rows,k,n,gated,eight}];
        if (!choice) {
            auto key=Json::array({eight ? "packed8" : "packed",rows,k,n,gated}).dump();
            auto selected=fixed.find(key);
            if (!fixed.empty() && selected==fixed.end()) return {};
            choice=std::make_shared<ProjectionChoice>();
            choice->key=key;
            if (eight) choice->candidates=panels::GridPolicy::eight_candidates(rows,k,n);
            else if (gated) choice->candidates=rows>1 ? 3 : 2;
            else choice->candidates=panels::GridPolicy::candidates(rows,k,n);
            if (!fixed.empty()) {
                choice->selected=selected->second;
                require(choice->selected<choice->candidates,"ineligible linear candidate");
                bound.insert(key);
            } else if (calibrate) choice->calibration=timer;
            else if (auto winner=timer->cached_winner(key,choice->candidates,choice->medians)) {
                choice->selected=*winner;
                choice->record=record_name(key);
            } else choice->medians.clear();
        }
        return choice;
    }
};

} // namespace graph
