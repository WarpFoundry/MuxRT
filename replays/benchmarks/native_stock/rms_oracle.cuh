// Included only in the temporary audit build inside dense::window.
// Recompute the norm of the exact residual already committed by the worker.
namespace oracle {
__global__ void reference(const float* x, Matrix w, B* y, float eps) {
    __shared__ double sums[256];
    unsigned lane=threadIdx.x;
    unsigned start=blockIdx.x*2560;
    double sum=0;
    for (unsigned i=lane; i<2560; i+=256) {
        double v=x[start+i];
        sum+=v*v;
    }
    sums[lane]=sum;
    __syncthreads();
    for (unsigned step=128; step; step/=2) {
        if (lane<step) sums[lane]+=sums[lane+step];
        __syncthreads();
    }
    double scale=1.0/sqrt(sums[0]/2560.0+double(eps));
    for (unsigned i=lane; i<2560; i+=256)
        y[start+i]=__double2bfloat16(double(x[start+i])*scale*double(float(w[i])));
}

__global__ void compare(const B* actual,const B* expected,const unsigned char* packed,
                        const unsigned char* control,unsigned* errors) {
    unsigned i=blockIdx.x*256+threadIdx.x;
    const unsigned count=gridDim.x*256;
    if (__bfloat16_as_ushort(actual[i])!=__bfloat16_as_ushort(expected[i]))
        atomicAdd(errors,1u);
    unsigned shift=4*(i%2);
    if (((packed[i/2]^control[i/2])>>shift)&15) atomicAdd(errors+1,1u);
    if (i%16==0) {
        auto slot=count/2+muxrt::cuda::nvfp4::scale_slot(i/2560,(i%2560)/16,160);
        if (packed[slot]!=control[slot]) atomicAdd(errors+2,1u);
    }
}

inline void observe(const char* site,bool striped,float* x,Matrix w,const B* actual,
                    float eps,float global,unsigned n) {
    const unsigned count=n*2560;
    const unsigned bytes=count/2+((n+127)/128)*128*160;
    unsigned char* storage;
    check(cudaMalloc(&storage,4*count+2*bytes+9*sizeof(unsigned)));
    auto expected=reinterpret_cast<B*>(storage);
    auto trial=expected+count;
    auto control=storage+4*count;
    auto codes=control+bytes;
    auto errors=reinterpret_cast<unsigned*>(codes+bytes);
    check(cudaMemsetAsync(errors,0,9*sizeof(unsigned)));
    auto pack=[&](const B* src,unsigned char* dest) {
        muxrt::cuda::nvfp4::pack<false,8><<<n*5,64>>>(src,dest,dest+count/2,n,160,global);
    };
    reference<<<n,256>>>(x,w,expected,eps);
    pack(expected,control);
    pack(actual,codes);
    compare<<<n*10,256>>>(actual,expected,codes,control,errors);
    if (striped) post_rms<<<n,256>>>(x,w,trial,eps);
    else grouped_rms<<<n,512>>>(x,w,trial,eps);
    compare<<<n*10,256>>>(trial,actual,codes,codes,errors+6);
#ifdef MUXRT_AUDIT_STABLE
    stable_rms<false><<<n,320>>>(x,w,trial,eps);
#else
    if (striped) refined_post_rms<<<n,256>>>(x,w,trial,eps);
    else refined_grouped_rms<<<n,512>>>(x,w,trial,eps);
#endif
    pack(trial,codes);
    compare<<<n*10,256>>>(trial,expected,codes,control,errors+3);
    unsigned result[9];
    check(cudaMemcpy(result,errors,sizeof(result),cudaMemcpyDeviceToHost));
    check(cudaFree(storage));
    require(!result[6],"residual replay differs from live normalization");
    auto path=std::getenv("MUXRT_RMS_AUDIT");
    require(path,"missing audit output");
    std::ofstream out(path,std::ios::app);
    out<<Json{{"site",site},{"rows",n},{"baseline",{result[0],result[1],result[2]}},
              {"refined",{result[3],result[4],result[5]}}}.dump()<<'\n';
    require(bool(out),"audit write failed");
}
} // namespace oracle
