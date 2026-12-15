// Private prefill diagnostic. Reverse complete 16-channel groups in both
// operands, leaving the elements inside each group and its scale intact.
namespace order {
namespace nv=muxrt::cuda::nvfp4;
__device__ unsigned counts[36][2][4];
inline unsigned char* buffer=nullptr;
inline unsigned mask=0;

template<unsigned K>
__global__ void reverse(const unsigned char* codes,const unsigned char* scales,
                        unsigned char* dst,unsigned rows) {
    constexpr unsigned groups=K/16;
    unsigned i=blockIdx.x*256+threadIdx.x;
    if(i>=rows*groups) return;
    unsigned row=i/groups,g=i%groups,src=groups-1-g;
    reinterpret_cast<uint2*>(dst)[i]=reinterpret_cast<const uint2*>(codes)[row*groups+src];
    dst[rows*K/2+nv::scale_slot(row,g,groups)]=scales[nv::scale_slot(row,src,groups)];
}

template<unsigned Site>
__global__ void compare(B* actual,const B* alternate,const float* residual,unsigned layer,bool apply) {
    unsigned i=blockIdx.x*256+threadIdx.x;
    auto p=counts[layer][Site];
    if(i==0) atomicAdd(p,gridDim.x*256);
    B a=actual[i],b=alternate[i];
    if (__bfloat16_as_ushort(a)==__bfloat16_as_ushort(b)) return;
    atomicAdd(p+1,1u);
    float x=Site ? residual[i] : bf(residual[i]);
    float u=x+float(a),v=x+float(b);
    if(u!=v) atomicAdd(p+2,1u);
    if(__bfloat16_as_ushort(B(u))!=__bfloat16_as_ushort(B(v))) atomicAdd(p+3,1u);
    if(apply) actual[i]=b;
}

template<unsigned Site,unsigned K>
void observe(nv::Gemm& gemm,nv::Weight w,B* scratch,B* out,const float* residual,unsigned n,unsigned layer) {
    constexpr unsigned h=2560;
    require(n<=2048 && layer<36 && buffer,"unexpected order probe shape");
    auto input=reinterpret_cast<unsigned char*>(scratch);
    auto x=buffer+h*K*9/16;
    auto y=reinterpret_cast<B*>(x+2048*K*9/16);
    reverse<K><<<h*K/4096,256>>>(w.codes,w.scales,buffer,h);
    reverse<K><<<(n*K+4095)/4096,256>>>(input,input+n*K/2,x,n);
    w.codes=buffer;
    w.scales=buffer+h*K/2;
    gemm.packed_product(w,y,h,K,n,x);
    compare<Site><<<n*h/256,256>>>(out,y,residual,layer,mask&(1u<<Site));
    check(cudaGetLastError());
}

inline void start() {
    const char* arg=std::getenv("MUXRT_ORDER");
    require(arg && std::string(arg).size()==1 && *arg>='0' && *arg<='3',"invalid order");
    mask=*arg-'0';
    check(cudaMalloc(&buffer,(2560+2048)*9728*9/16+2048*2560*sizeof(B)));
}
inline void finish() {
    unsigned host[36][2][4];
    check(cudaMemcpyFromSymbol(host,counts,sizeof(host)));
    check(cudaFree(buffer));
    std::ofstream file(std::getenv("MUXRT_ORDER_LOG"),std::ios::app);
    file<<Json{{"mask",mask},{"layers",host}}<<'\n';
    file.close();
    require(bool(file),"missing order report");
}
} // namespace order
