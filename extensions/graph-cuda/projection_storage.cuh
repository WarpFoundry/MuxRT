#pragma once
namespace graph {

// One loader owns packing. Routed graphs borrow the same allocation.
using PanelLayouts=std::map<string,std::pair<bool,bool>>;

class ProjectionStorage {
    using Storage=ProjectionPlan::Storage;
    const ProjectionPlan& plan;
    std::map<string,B*> copies;
    B* shared=nullptr;
#ifdef MUXRT_GRAPH_BLAS
    std::shared_ptr<muxrt::cuda::Bf16Gemm> blas;
#endif
public:
    ProjectionStorage(const ProjectionPlan& layout,CudaFixedPool* pool,
                      std::map<string,Operand>& values,PanelLayouts* layouts,bool reuse):plan(layout) {
        for (const auto& [id,w]:plan.weights) {
            auto& op=values.at(id);
            op.packed=w.packed;
            op.eight=w.eight;
            if (layouts) {
                auto pair=std::make_pair(w.packed,w.eight);
                if (reuse) require(layouts->at(id)==pair,"incompatible shared projection layout");
                else layouts->emplace(id,pair);
            }
        }
        if (!plan.providers) return;
#ifdef MUXRT_GRAPH_BLAS
        require(muxrt::cuda::Bf16Gemm::supports_full_reduction(),"cuBLAS 13 unavailable");
        if (!pool) return;
        blas=std::make_shared<muxrt::cuda::Bf16Gemm>();
        blas->prepare(nullptr,true);
        for (const auto& [id,w]:plan.weights) if (w.storage==Storage::Copy) {
            const auto& shape=values.at(id).shape;
            copies[id]=static_cast<B*>(pool->take(shape[0]*shape[1]*sizeof(B),"prefill weight"));
        }
        if (plan.shared_bytes)
            shared=static_cast<B*>(pool->take(plan.shared_bytes,"shared prefill weights"));
#else
        throw std::runtime_error("worker built without cuBLAS headers");
#endif
    }

    void bind(const string& id,Instruction& inst) const {
#ifdef MUXRT_GRAPH_BLAS
        const auto& w=plan.weights.at(id);
        if (w.storage==Storage::Copy) {
            inst.args[1].weight=blas ? copies.at(id) : nullptr;
            inst.args[1].packed=inst.args[1].eight=false;
        }
        if (w.storage==Storage::Shared) {
            inst.shared_prefill=shared;
            inst.min_blas_rows=w.min_rows;
        }
        inst.blas=blas;
#endif
    }

    // Only called for a verified execution plan, never during inspection.
    // Preserve canonical copies before packing their native counterparts.
    void pack(CudaFixedPool& pool,B* weights,const Json& constants,
              const std::map<string,Operand>& values) const {
        auto address=[&](const string& id) {
            return reinterpret_cast<uint4*>(weights+constants.at(id).at("offset").get<size_t>()/2);
        };
        for (const auto& [id,copy]:copies) {
            const auto& op=values.at(id);
            check(cudaMemcpyAsync(copy,op.weight,op.shape[0]*op.shape[1]*sizeof(B),
                                  cudaMemcpyDeviceToDevice,cudaStreamPerThread));
        }
        for (const auto& [id,w]:plan.weights) if (w.packed && !w.stripe) {
            const auto& shape=values.at(id).shape;
            size_t k=shape[1];
            panels::pack_projection<<<shape[0]/16,256,16*k*sizeof(B)>>>(address(id),k,w.eight);
            check(cudaGetLastError());
        }
        if (!plan.staging) return;
        bool packed=pool.with_workspace(plan.staging,cudaStreamPerThread,[&](void* block) {
            auto* dst=static_cast<uint4*>(block);
            for (const auto& [id,w]:plan.weights) if (w.stripe) {
                const auto& shape=values.at(id).shape;
                size_t k=shape[1], panel_bytes=16*k*sizeof(B);
                auto* src=address(id);
                for (size_t left=shape[0]/16;left;) {
                    size_t count=std::min<size_t>(left,plan.staging/panel_bytes);
                    panels::pack_projection_wide<<<dim3((2*k+255)/256,count),256>>>(src,dst,k,w.eight);
                    check(cudaGetLastError());
                    check(cudaMemcpyAsync(src,dst,count*panel_bytes,cudaMemcpyDeviceToDevice,cudaStreamPerThread));
                    src+=count*2*k;
                    left-=count;
                }
            }
        });
        require(packed,"insufficient projection packing workspace");
    }
};
} // namespace graph
