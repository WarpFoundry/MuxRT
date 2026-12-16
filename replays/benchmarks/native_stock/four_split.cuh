// Private prefill experiment. Split K only between whole NVFP4 scale tiles.
// Each slice is accumulated in FP32 without scaling. Scale once after summing.
namespace segment {
namespace nv=muxrt::cuda::nvfp4;
constexpr unsigned K=9728,H=2560,Max=2048;
inline unsigned parts=0;
inline unsigned char* buffer=nullptr;

__global__ void extract(const unsigned char* codes,const unsigned char* scales,
                        unsigned char* dst,unsigned rows,unsigned start,unsigned width) {
    unsigned i=blockIdx.x*256+threadIdx.x;
    unsigned groups=width/16;
    if (i>=rows*groups) return;
    unsigned row=i/groups,g=i%groups,source=start/16+g;
    reinterpret_cast<uint2*>(dst)[i]=reinterpret_cast<const uint2*>(codes)[row*(K/16)+source];
    dst[rows*width/2+nv::scale_slot(row,g,groups)]=scales[nv::scale_slot(row,source,K/16)];
}

__global__ void merge(const float* sums,B* out,unsigned stride,unsigned count,float alpha) {
    unsigned i=blockIdx.x*256+threadIdx.x;
    float v=sums[i];
    for(unsigned j=1;j<count;++j) v=__fadd_rn(v,sums[i+j*stride]);
    out[i]=B(__fmul_rn(v,alpha));
}

inline void start() {
    auto mode=std::getenv("MUXRT_SPLIT_DOWN");
    require(mode && std::string(mode).size()==1 && (*mode=='1'||*mode=='2'||*mode=='4'),"expected 1, 2 or 4 parts");
    parts=*mode-'0';
    check(cudaMalloc(&buffer,(H+Max)*(K/parts)*9/16+parts*Max*H*sizeof(float)));
}

inline void project(nv::Gemm& gemm,nv::Weight w,unsigned char* packed,B* out,unsigned n) {
    require(n && n<=Max && buffer,"invalid split geometry");
    const unsigned width=K/parts;
    auto x=buffer+H*width*9/16;
    auto sums=reinterpret_cast<float*>(x+Max*width*9/16);
    for(unsigned j=0;j<parts;++j) {
        extract<<<H*width/4096,256>>>(w.codes,w.scales,buffer,H,j*width,width);
        extract<<<(n*width+4095)/4096,256>>>(packed,packed+n*K/2,x,n,j*width,width);
        nv::Weight slice{buffer,buffer+H*width/2,w.global,1.f};
        gemm.packed_product(slice,sums+j*n*H,H,width,n,x);
    }
    merge<<<n*H/256,256>>>(sums,out,n*H,parts,w.alpha);
    check(cudaGetLastError());
}
}
