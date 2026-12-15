// Single-request diagnostic only. Both down kernels see the same packed input.
namespace flow {
__global__ void compare(const float* x,const B* a,const B* b,unsigned* counts) {
    const unsigned i=blockIdx.x*256+threadIdx.x;
    if (__bfloat16_as_ushort(a[i])==__bfloat16_as_ushort(b[i])) return;
    atomicAdd(counts,1u);
    if (__bfloat16_as_ushort(B(x[i]+float(a[i])))!=__bfloat16_as_ushort(B(x[i]+float(b[i]))))
        atomicAdd(counts+1,1u);
}

inline void observe(unsigned layer,unsigned n,float* x,B* actual,Matrix next,float eps,float global,
                    muxrt::cuda::nvfp4::Gemm& gemm,const muxrt::cuda::nvfp4::Weight& weight,B* input) {
    constexpr unsigned h=2560;
    unsigned size=n*h, bytes=size/2+((n+127)/128)*128*160;
    unsigned char* tmp;
    check(cudaMalloc(&tmp,6*size+2*bytes+5*sizeof(unsigned)));
    auto copy=reinterpret_cast<float*>(tmp);
    auto base=reinterpret_cast<B*>(copy+size);
    auto codes=reinterpret_cast<unsigned char*>(base+size);
    auto result=reinterpret_cast<unsigned*>(codes+2*bytes);
    unsigned host[]={0,0,0,0,size};
    check(cudaMemcpy(result,host,sizeof(host),cudaMemcpyHostToDevice));
    gemm.packed_product(weight,base,h,9728,n,reinterpret_cast<unsigned char*>(input));
    compare<<<size/256,256>>>(x,base,actual,result);
    if (next) {
        // Reproduce both next-layer QKV inputs without modifying live residuals.
        for (unsigned arm=0;arm<2;++arm) {
            check(cudaMemcpyAsync(copy,x,size*sizeof(float),cudaMemcpyDeviceToDevice));
            grouped_rms<true,true><<<n,512>>>(copy,next,reinterpret_cast<B*>(codes+arm*bytes),
                                             eps,arm ? actual : base,global);
        }
        causal::differences<<<size/256,256>>>(codes,codes+bytes,size,result+2);
    }
    check(cudaMemcpy(host,result,sizeof(host),cudaMemcpyDeviceToHost));
    check(cudaFree(tmp));
    std::ofstream file(std::getenv("MUXRT_SITE_LOG"),std::ios::app);
    file<<layer<<" "<<n;
    for(auto v:host) file<<" "<<v;
    file<<"\n";
    require(bool(file),"down flow log failed");
}
} // namespace flow
