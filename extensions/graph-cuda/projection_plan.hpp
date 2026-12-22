#pragma once
#include <nlohmann/json.hpp>
#include <algorithm>
#include <array>
#include <cstdint>
#include <map>
#include <set>
#include <stdexcept>
#include <string>

namespace graph {

// Pure host-side layout proof. No device handles, allocations or launch callbacks.
class ProjectionPlan {
    using Json=nlohmann::json;
    using Id=std::string;
    static void check(bool ok,const char* message) {
        if (!ok) throw std::runtime_error(message);
    }
public:
    enum class Storage { Native, Canonical, Copy, Shared };
    struct Weight {
        Storage storage=Storage::Native;
        Id native_phase;
        int min_rows=1;
        bool packed=false, eight=false;
        uint64_t stripe=0;
        const char* reason=nullptr;
    };
    std::map<Id,Weight> weights;
    uint64_t copy_bytes=0, shared_bytes=0, staging=0;
    size_t providers=0;

    // The host and CUDA loader supply the same validated operand table.
    // The grid chooses panel width only for eligible packed weights.
    template<class Values,class Grid>
    ProjectionPlan(const Json& graph,const std::map<Id,std::array<Id,3>>& gates,
                   const Values& values,const Grid& grid,uint64_t batch,uint64_t limit,
                   bool routed,bool require_packed) {
        std::set<Id> canonical,standard;
        for (const auto& item:gates) {
            standard.insert(item.second[1]);
            standard.insert(item.second[2]);
        }
        for (const auto& node:graph.at("nodes")) {
            const auto& args=node.at("args");
            for (size_t i=0;i<args.size();++i) {
                auto name=args.at(i).get<Id>();
                if (!values.count(name)) continue;
                if (node.at("op")=="linear" && i==1) weights.try_emplace(name);
                else if (node.at("op")=="embedding" && i==0) standard.insert(name);
                else canonical.insert(name);
            }
        }
        if (graph.contains("prefix") && graph.at("prefix").contains("linear_providers")) {
            const auto& entries=graph.at("prefix").at("linear_providers");
            check(entries.is_object() && !entries.empty() && batch==1 && limit && !routed,
                  "invalid linear provider plan");
            for (const auto& item:entries.items()) {
                check(weights.count(item.key()),"unbound linear provider weight");
                weights.at(item.key())=provider(item.value(),limit,require_packed);
            }
            providers=entries.size();
        }
        for (auto& [id,w]:weights) {
            const auto& op=values.at(id);
            uint64_t n=op.shape[0], k=op.shape[1];
            if (w.storage==Storage::Canonical) w.reason="cublas";
            else if (canonical.count(id)) w.reason="canonical_reader";
            else if (n%16 || k%16) w.reason="channel_alignment";
            else if (uintptr_t(op.weight)%16) w.reason="address_alignment";
            w.packed=!w.reason;
            w.eight=w.packed && batch==1 && limit && !standard.count(id) && grid.eight_outputs(k,n);
            if (w.storage==Storage::Shared) {
                check(w.packed && n/16<=65535,"requested shared layout is unavailable");
                shared_bytes=std::max(shared_bytes,n*k*2);
            } else if (w.storage==Storage::Copy) {
                check(w.packed,"requested native layout is unavailable");
                copy_bytes+=n*k*2;
            }
            // Wide BF16 panels share one bounded packing workspace.
            uint64_t panel=16*k*2;
            if (w.packed && panel>48*1024) {
                w.stripe=std::min(n/16,(8u<<20)/panel)*panel;
                check(w.stripe>0,"projection exceeds packing workspace");
                staging=std::max(staging,w.stripe);
            }
        }
    }

    Json describe() const {
        Json out=Json::object();
        for (const auto& [id,w]:weights) {
            auto& row=out[id];
            row={{"layout",w.packed ? "packed" : "row_major"},{"paired_gate",w.packed}};
            if (w.reason) row["reason"]=w.reason;
            if (w.stripe) row["staging_bytes"]=w.stripe;
        }
        return out;
    }

private:
    static Weight provider(const Json& binding,uint64_t limit,bool require_packed) {
        Weight w;
        w.storage=Storage::Canonical;
        if (require_packed)
            check(binding.is_object() && binding.value("decode_layout","")=="packed" &&
                  binding.value("decode","")=="native" && binding.value("prefill","")=="cublas",
                  "linear dispatch or graph replay requires packed native decode");
        if (!binding.is_object()) {
            check(binding=="cublas","unknown linear provider");
            return w;
        }
        bool threshold=binding.contains("min_rows");
        bool shared=binding.size()==(threshold ? 5 : 4) && binding.value("prefill_storage","")=="shared";
        bool packed=binding.value("decode_layout","")=="packed" && binding.value("prefill","")=="cublas";
        if (threshold) {
            const auto& rows=binding.at("min_rows");
            check(shared && packed && binding.value("decode","")=="native" &&
                  rows.is_number_unsigned() && rows>=2 && rows<=limit,"invalid shared prefill threshold");
            w.min_rows=rows.get<int>();
        }
        bool separate=(binding.size()==3 || shared) && packed;
        check((binding.size()==2 || separate) && binding.contains("prefill") && binding.contains("decode") &&
              ((binding.at("prefill")=="cublas" && binding.at("decode")=="native") ||
               (binding.at("prefill")=="native" && binding.at("decode")=="cublas")),
              "invalid phase providers");
        if (separate) w.storage=shared ? Storage::Shared : Storage::Copy;
        w.native_phase=binding.at("prefill")=="native" ? "prefill" : "decode";
        return w;
    }
};
} // namespace graph
