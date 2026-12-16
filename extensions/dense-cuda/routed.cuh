#pragma once
#include "upload.cuh"
#include <muxrt/bf16_router.cuh>

namespace dense {

struct RoutedWeights {
    Matrix router=nullptr;
    Weight *gate=nullptr,*up=nullptr,*down=nullptr;
    unsigned* index=nullptr;

    template<class Pool,class Weights>
    void load(Pool& pool,const Weights& cp,Uploads& uploads,const std::string& prefix) {
        const auto& s=cp.shape;
        const auto& tensor=cp.get(prefix+"gate");
        auto* dst=static_cast<Weight*>(pool.take(tensor.bytes,"router"));
        uploads.add(tensor,dst,false);
        router=dst;
        // Upload each source directly into its final expert-major slice.
        auto stack=[&](const char* name) {
            const size_t stride=size_t(s.hidden)*s.expert_width;
            auto* base=static_cast<Weight*>(pool.take(stride*s.experts*sizeof(Weight),name));
            for (unsigned j=0;j<s.experts;++j) {
                auto key=prefix+"experts."+std::to_string(j)+"."+name;
                uploads.add(cp.get(key),base+j*stride,false);
            }
            return base;
        };
        gate=stack("gate_proj");
        up=stack("up_proj");
        down=stack("down_proj");
        if (s.expert_index_bytes)
            index=static_cast<unsigned*>(pool.take(s.expert_index_bytes,"BF16 expert index"));
    }
};

static __global__ void add_experts(float* residual,Matrix values,unsigned count,bool round) {
    unsigned i=blockIdx.x*256+threadIdx.x;
    if (i<count) residual[i]=(round ? float(B(residual[i])) : residual[i])+float(values[i]);
}

// One fixed workspace per decoder. Every layer runs on the same turn stream.
class RoutedStep {
    muxrt::cuda::RouterPlan plan;
    muxrt::cuda::ExpertPlan experts;
    int* ids=nullptr;
    float* scores=nullptr;
    void* scratch=nullptr;
    size_t bytes=0;
public:
    template<class Pool>
    void prepare(Pool& pool,const Shape& s,const muxrt_cuda_device_v1& device) {
        check(plan.prepare(&device));
        experts={device.l2_bytes};
        const size_t slots=s.rows()*s.top_k;
        ids=static_cast<int*>(pool.take(s.expert_bytes(),"routed feed-forward"));
        scores=reinterpret_cast<float*>(ids+slots);
        scratch=scores+slots;
        bytes=s.expert_bytes()-slots*(sizeof(int)+sizeof(float));
    }

    void run(const Shape& s,const RoutedWeights& w,unsigned rows,Matrix norm,
             float* residual,float* normalized,Weight* input) const {
        const auto shape=s.expert_shape(rows);
        const unsigned count=rows*s.hidden;
        rms<<<rows,256>>>(residual,norm,input,s.hidden,s.eps);
        check(cudaGetLastError());
        const muxrt::cuda::RouterPolicy policy{
            muxrt::cuda::RouterScore::softmax,0,s.normalize_routes,1.f};
        check(muxrt::cuda::bf16_route(shape,policy,input,w.router,nullptr,ids,scores,
                                      cudaStreamPerThread,plan));
        auto* output=reinterpret_cast<Weight*>(normalized);
        check(muxrt::cuda::bf16_experts(shape,ids,scores,input,w.gate,w.up,w.down,
                                        output,scratch,bytes,cudaStreamPerThread,experts,w.index));
        add_experts<<<(count+255)/256,256>>>(residual,output,count,s.bf16_activations);
        check(cudaGetLastError());
    }
};
} // namespace dense
