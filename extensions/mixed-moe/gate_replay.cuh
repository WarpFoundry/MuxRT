#pragma once
// Included inside mixed_moe after Wave and RouteGroups are defined.
#ifdef MUXRT_EXPERIMENTAL_GATE_REPLAY
__device__ inline float2 retry(const Expert& e,const __nv_bfloat16* in,unsigned row) {
    const unsigned lane=threadIdx.x%32;
    float4 g={},u={};
    #pragma unroll 4
    for (unsigned j=lane*4;j<e.gate.cols;j+=128) {
        size_t index=size_t(row)*e.gate.cols+j;
        auto wg=weight_quad<Encoding::NVFP4,true>(e.gate,index);
        auto wu=weight_quad<Encoding::NVFP4,true>(e.up,index);
        auto a=aligned_bf_quad(in+j);
        g.x=fmaf(wg.x,a.x,g.x);
        g.y=fmaf(wg.y,a.y,g.y);
        g.z=fmaf(wg.z,a.z,g.z);
        g.w=fmaf(wg.w,a.w,g.w);
        u.x=fmaf(wu.x,a.x,u.x);
        u.y=fmaf(wu.y,a.y,u.y);
        u.z=fmaf(wu.z,a.z,u.z);
        u.w=fmaf(wu.w,a.w,u.w);
    }
    return {quad_total(g)*e.gate.global,quad_total(u)*e.up.global};
}
// Experimental. Estimate the error scale locally, then recompute
// ambiguous products in the control order. This is not a rigorous bound.
template<unsigned N>
__global__ void repair_gate(const __grid_constant__ Wave<N> wave,const __nv_bfloat16* x,
                            float* projections,__nv_bfloat16* mid,unsigned width,unsigned count) {
    unsigned row=blockIdx.y,j=blockIdx.x*128+threadIdx.x;
    unsigned lane=threadIdx.x%32;
    unsigned i=row*width+j;
    float g=projections[i],u=projections[i+width*count];
    float gate=g/(1.f+expf(-g)),y=gate*u;
    float gm=fabsf(g),um=fabsf(u);
    for (int d=16;d;d/=2) {
        gm=fmaxf(gm,__shfl_xor_sync(0xffffffff,gm,d));
        um=fmaxf(um,__shfl_xor_sync(0xffffffff,um,d));
    }
    float error=0.000004f*(gm*fabsf(u)+um*fabsf(gate));
    bool near=float(__float2bfloat16(y-error))!=float(__float2bfloat16(y+error));
    unsigned mask=__ballot_sync(0xffffffff,near);
    if (!near) mid[i]=__float2bfloat16(y);
    const auto& job=wave.jobs[row];
    while (mask) {
        unsigned col=j-lane+__ffs(mask)-1;
        mask&=mask-1;
        auto input=x+job.row*job.expert.gate.cols;
        auto p=retry(job.expert,input,col);
        if (!lane) mid[row*width+col]=__float2bfloat16((p.x/(1.f+expf(-p.x)))*p.y);
    }
}
#endif
// A warp computes sixteen output channels for one or two blocks of eight routed rows.
// The E2M1 x E4M3 product fits exactly in half and BF16. Keep the FP32
// accumulator until applying the untouched global scale.
__device__ __forceinline__ unsigned bf_pair(uint8_t codes,__half2 scale) {
    __half2 pair=__nv_cvt_fp4x2_to_halfraw2(codes,__NV_E2M1);
    auto packed=__float22bfloat162_rn(__half22float2(__hmul2(pair,scale)));
    unsigned bits;
    static_assert(sizeof(bits)==sizeof(packed));
    memcpy(&bits,&packed,sizeof(bits));
    return bits;
}

template<bool down,unsigned N>
__global__ void tensor_wave(const __grid_constant__ Wave<N> wave,RouteGroups groups,unsigned count,
                            const __nv_bfloat16* input,float* target) {
    unsigned start=groups.start[blockIdx.y],jobs=groups.start[blockIdx.y+1]-start;
    const auto& e=wave.jobs[start].expert;
    auto p=down ? e.down : (blockIdx.z ? e.up : e.gate);
    unsigned lane=threadIdx.x%32,group=lane/4,col=lane%4;
    unsigned first=(blockIdx.x*4+threadIdx.x/32)*16;
    if (first>=p.rows) return;
    unsigned row=first+group;
    unsigned job=start+(group<jobs ? group : 0);
    size_t src=down ? job : wave.jobs[job].row;
    auto x=reinterpret_cast<const unsigned*>(input+src*p.cols)+col;
#ifdef MUXRT_EXPERIMENTAL_MATRIX
    // Adjacent jobs for the same expert share the decoded weight fragment.
    // Each independent accumulator still visits every K tile in original order.
    unsigned next=start+(group+8<jobs ? group+8 : 0);
    size_t src2=down ? next : wave.jobs[next].row;
    auto x2=reinterpret_cast<const unsigned*>(input+src2*p.cols)+col;
    float a8=0,b8=0,c8=0,d8=0;
#endif
    auto v=p.values+size_t(row)*p.cols/2+col;
    auto s=p.scales+size_t(row)*p.cols/16;
    float a=0,b=0,c=0,d=0;
    #pragma unroll 4
    for (unsigned i=0;i<p.cols/16;++i) {
        auto u=v+i*8;
        auto w=u+4*p.cols;
        __half low=__nv_cvt_fp8_to_halfraw(s[i],__NV_E4M3);
        __half high=__nv_cvt_fp8_to_halfraw(s[i+p.cols/2],__NV_E4M3);
        auto l=__half2half2(low),h=__half2half2(high);
        unsigned a0=bf_pair(u[0],l),a1=bf_pair(w[0],h);
        unsigned a2=bf_pair(u[4],l),a3=bf_pair(w[4],h);
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                     "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                     : "+f"(a),"+f"(b),"+f"(c),"+f"(d)
                     : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(x[i*8]),"r"(x[i*8+4]));
#ifdef MUXRT_EXPERIMENTAL_MATRIX
        if (jobs>8)
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                         "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                         : "+f"(a8),"+f"(b8),"+f"(c8),"+f"(d8)
                         : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(x2[i*8]),"r"(x2[i*8+4]));
#endif
    }
    #pragma unroll
    for (unsigned j=0;j<2;++j) {
        unsigned r=col*2+j;
        if (r<jobs) {
            size_t slot=down ? wave.jobs[start+r].slot : blockIdx.z*count+start+r;
            target[slot*p.rows+row]=(j ? b : a)*p.global;
            target[slot*p.rows+row+8]=(j ? d : c)*p.global;
        }
#ifdef MUXRT_EXPERIMENTAL_MATRIX
        if (r+8<jobs) {
            size_t slot=down ? wave.jobs[start+r+8].slot : blockIdx.z*count+start+r+8;
            target[slot*p.rows+row]=(j ? b8 : a8)*p.global;
            target[slot*p.rows+row+8]=(j ? d8 : c8)*p.global;
        }
#endif
    }
}
