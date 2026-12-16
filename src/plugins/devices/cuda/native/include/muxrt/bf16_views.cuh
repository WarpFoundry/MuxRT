#pragma once
#include "bf16_panel.cuh"
#ifdef MUXRT_SHORT_BF16
#include "bf16_short_plan.cuh"
#endif
#include "view_budget.hpp"
#include "kernel_timing_file.hpp"
#include <algorithm>
#include <array>
#include <vector>

namespace muxrt::cuda {
// Load-time only. Storage belongs to the worker's fixed grant. Projection
// pointers are published only after all final materializations complete.
class Bf16Views {
    using B=__nv_bfloat16;
    struct Binding { const unsigned* packed; const B** view; };
    struct Group {
        ProjectionSite site;
        std::vector<Binding> bindings;
        size_t elements() const { return size_t(site.m)*site.k; }
    };
    std::vector<Group> groups;
    static void check(cudaError_t rc) {
        if (rc!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
    }
    struct Event {
        cudaEvent_t handle;
        Event() { check(cudaEventCreate(&handle)); }
        ~Event() { cudaEventDestroy(handle); }
        Event(const Event&)=delete;
        void record() { check(cudaEventRecord(handle,cudaStreamPerThread)); }
    };
    static void restore(const Group& g,size_t index,B* dst) {
        const unsigned tiles=g.elements()/bf16_rows::tile_elements;
        auto kernel=g.site.lanes==32 ? bf16_rows::materialize<32> : bf16_rows::materialize<16>;
        kernel<<<tiles/4,128,0,cudaStreamPerThread>>>(g.bindings[index].packed,dst,tiles,g.site.k,0);
        check(cudaGetLastError());
    }

    // Keep all probe timing and numerical decisions separate from the
    // request plans. Real prompts still have to qualify every candidate.
    static double measure(const Group& g,const Bf16Gemm& gemm,unsigned n,
                          B* arena,size_t copies,B* scratch,const B* input,B* out,
                          size_t capacity,const muxrt_cuda_device_v1& device) {
        Bf16PanelPlan<1> panels;
        panels.prepare(device,capacity);
#ifdef MUXRT_SHORT_BF16
        ShortBf16Plan<1> direct;
        direct.prepare(capacity);
#endif
        const unsigned m=g.site.m,k=g.site.k,lanes=g.site.lanes;
        for (size_t i=0;i<copies;++i) restore(g,i,arena+i*g.elements());
        auto product=[&](bool resident,unsigned i) {
            const B* w=arena+(i%copies)*g.elements();
            if (!resident) {
                auto packed=g.bindings[i%g.bindings.size()].packed;
                if (lanes==32 ? panels.try_product<32>(gemm,packed,scratch,input,out,m,k,n)
                              : panels.try_product<16>(gemm,packed,scratch,input,out,m,k,n)) return;
                restore(g,i%g.bindings.size(),scratch);
                w=scratch;
            }
#ifdef MUXRT_SHORT_BF16
            if ((!resident || n>256) && direct.try_product(gemm,w,input,out,m,k,n)) return;
#endif
            gemm.product(w,input,out,m,k,n);
        };
        // First qualify, then allow three samples for each short panel candidate.
        Event start,end;
        auto pass=[&](bool resident,unsigned runs) {
            panels.begin();
#ifdef MUXRT_SHORT_BF16
            direct.begin();
#endif
            start.record();
            for (unsigned i=0;i<runs;++i) product(resident,i);
            end.record();
            check(cudaEventSynchronize(end.handle));
            panels.finish();
#ifdef MUXRT_SHORT_BF16
            direct.finish();
#endif
            float ms;
            check(cudaEventElapsedTime(&ms,start.handle,end.handle));
            return ms*1000.0/runs;
        };
        for (bool resident:{false,true}) {
            pass(resident,1);
            pass(resident,18);
        }
        std::array<double,3> savings{};
        for (unsigned j=0;j<savings.size();++j) {
            const double first=pass(j%2,copies);
            const double second=pass(!(j%2),copies);
            savings[j]=j%2 ? second-first : first-second;
        }
        std::sort(savings.begin(),savings.end());
        return savings[1];
    }
public:
    struct Result {
        bool restored=false;
        std::vector<ProjectionSite> sites;
        std::vector<ViewCost> costs;
        std::vector<unsigned> counts;
    };
    void add(ProjectionSite site,const unsigned* packed,const B** view) {
        if (!packed || !view || *view || !site.m || site.m%256 ||
            size_t(site.m)*site.k>UINT32_MAX)
            throw std::invalid_argument("invalid BF16 view binding");
        bf16_rows::RowLayout layout(site.k,site.lanes);
        for (auto& g:groups)
            if (g.site.m==site.m && g.site.k==site.k && g.site.lanes==site.lanes) {
                g.bindings.push_back({packed,view});
                return;
            }
        groups.push_back({site,{{packed,view}}});
    }
    // All capacities here count BF16 elements. Input and output are
    // temporary activation buffers borrowed before the first request.
    Result prepare(const Bf16Gemm& gemm,const muxrt_cuda_device_v1& device,unsigned n,
                   B* arena,size_t grant,B* scratch,size_t weights,
                   B* input,size_t inputs,B* out,size_t outputs,
                   const std::filesystem::path& root={},const std::string& provenance={}) const {
        if (!arena || !scratch || !input || !out || n<32 || n>512 || grant>SIZE_MAX/sizeof(B))
            throw std::invalid_argument("invalid BF16 view workspace");
        Result result;
        TimingRecord file;
        std::vector<double> savings(groups.size());
        for (const auto& g:groups) {
            if (weights<g.elements() || inputs<size_t(n)*g.site.k || outputs<size_t(n)*g.site.m)
                throw std::invalid_argument("insufficient BF16 view workspace");
        }
        // Persist only measured deltas. Shape, availability, grants and
        // numerical eligibility come exclusively from this worker.
        if (!root.empty() && !provenance.empty()) {
            const auto math=gemm.timing_identity();
            if (!math.empty()) {
                auto key="muxrt-views-v4/"+math+"/"+std::to_string(n)+"/"+
                    std::to_string(grant)+"/"+std::to_string(outputs);
                for (const auto& g:groups)
                    key+="/"+std::to_string(g.site.m)+"x"+std::to_string(g.site.k)+"x"+
                        std::to_string(g.site.lanes)+"x"+std::to_string(g.bindings.size());
                file.bind(root,key+"/"+provenance);
                result.restored=file.read(savings);
                for (size_t i=0;i<groups.size();++i) {
                    if (!std::isfinite(savings[i]) || std::abs(savings[i])>1e9 ||
                        (groups[i].elements()>grant && savings[i]!=0))
                        result.restored=false;
                }
            }
        }
        for (size_t i=0;i<groups.size();++i) {
            const auto& g=groups[i];
            const size_t copies=std::min({grant/g.elements(),g.bindings.size(),size_t(3)});
            if (!result.restored) {
                savings[i]=0;
                if (copies) {
                    check(cudaMemsetAsync(input,0x3c,size_t(n)*g.site.k*sizeof(B),cudaStreamPerThread));
                    savings[i]=measure(g,gemm,n,arena,copies,scratch,input,out,outputs,device);
                }
            }
            result.sites.push_back(g.site);
            result.costs.push_back({g.elements()*sizeof(B),unsigned(g.bindings.size()),savings[i]});
        }
        result.counts=place_views(result.costs,grant*sizeof(B));
        size_t offset=0;
        for (size_t i=0;i<groups.size();++i) {
            const auto& g=groups[i];
            for (unsigned j=0;j<result.counts[i];++j) {
                restore(g,j,arena+offset);
                offset+=g.elements();
            }
        }
        check(cudaStreamSynchronize(cudaStreamPerThread));
        offset=0;
        for (size_t i=0;i<groups.size();++i) {
            const auto& g=groups[i];
            for (unsigned j=0;j<result.counts[i];++j) {
                *g.bindings[j].view=arena+offset;
                offset+=g.elements();
            }
        }
        if (!result.restored) file.publish(savings);
        return result;
    }
};
} // namespace muxrt::cuda
