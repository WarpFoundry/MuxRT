// Private Qwen3 experiment. Both operands use reversed 16-channel groups.
// The resident weight is transformed once after upload, before graph capture.
namespace early {
namespace nv=muxrt::cuda::nvfp4;
constexpr unsigned k=9728,groups=k/16,h=2560,depth=5;
__global__ void arrange(nv::Weight w) {
    unsigned i=blockIdx.x*256+threadIdx.x;
    unsigned row=i/(groups/2),g=i%(groups/2),other=groups-1-g;
    auto codes=reinterpret_cast<uint2*>(w.codes)+row*groups;
    auto tmp=codes[g];
    codes[g]=codes[other];
    codes[other]=tmp;
    unsigned a=nv::scale_slot(row,g,groups),b=nv::scale_slot(row,other,groups);
    auto scale=w.scales[a];
    w.scales[a]=w.scales[b];
    w.scales[b]=scale;
}

template<unsigned Width>
__global__ void gated(const B* in,unsigned char* dst,unsigned rows,float global) {
    static_assert(Width==4 || Width==8);
    constexpr unsigned lanes=16/Width;
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=rows*(k/Width)) return;
    unsigned row=i/(k/Width),g=(i/lanes)%groups;
    const B* src=in+row*2*k+(groups-1-g)*16+(i%lanes)*Width;
    using Word=std::conditional_t<Width==8,uint4,uint2>;
    Word a=*reinterpret_cast<const Word*>(src);
    Word b=*reinterpret_cast<const Word*>(src+k);
    B gate[Width],up[Width];
    memcpy(gate,&a,sizeof(a));
    memcpy(up,&b,sizeof(b));
    float values[Width];
    #pragma unroll
    for(unsigned j=0;j<Width;++j) {
        float v=float(gate[j]);
        values[j]=float(B(__fdividef(v,1.f+expf(-v))*float(up[j])));
    }
    nv::store<Width>(dst,dst+rows*k/2,global,i,groups,values);
}

inline void project(nv::Gemm& gemm,nv::Weight w,B* out,unsigned rows,B* storage) {
    auto dst=reinterpret_cast<unsigned char*>(storage);
    if(rows>=16) gated<8><<<rows*(k/512),64>>>(out,dst,rows,w.global);
    else gated<4><<<rows*(k/512),128>>>(out,dst,rows,w.global);
    gemm.packed_product(w,out,h,k,rows,dst);
}
} // namespace early
