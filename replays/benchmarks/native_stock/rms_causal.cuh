// Only used by the private, single-request prefill observer.
namespace causal {
__global__ void differences(const unsigned char* actual,const unsigned char* control,
                            unsigned count,unsigned* result) {
    unsigned i=blockIdx.x*256+threadIdx.x;
    unsigned shift=4*(i%2);
    if (((actual[i/2]^control[i/2])>>shift)&15) {
        atomicAdd(result,1u);
        atomicMin(result+2,i);
    }
    if (i%16==0) {
        unsigned slot=count/2+muxrt::cuda::nvfp4::scale_slot(i/2560,i%2560/16,160);
        if (actual[slot]!=control[slot]) {
            atomicAdd(result+1,1u);
            atomicMin(result+2,i);
        }
    }
}

template<bool Post>
void observe(unsigned site,unsigned n,float* x,Matrix weight,B* actual,float eps,float global) {
    const unsigned count=n*2560;
    const unsigned bytes=count/2+((n+127)/128)*128*160;
    unsigned char* tmp;
    check(cudaMalloc(&tmp,bytes+3*sizeof(unsigned)));
    auto result=reinterpret_cast<unsigned*>(tmp+bytes);
    unsigned host[]={0,0,count};
    check(cudaMemcpy(result,host,sizeof(host),cudaMemcpyHostToDevice));
    // The alternative already added exactly the same residual. Replay
    // the production reduction on that residual without adding it twice.
    auto control=reinterpret_cast<B*>(tmp);
    if constexpr(Post) post_rms<false,true><<<n,256>>>(x,weight,control,eps,nullptr,global);
    else grouped_rms<false,true><<<n,512>>>(x,weight,control,eps,nullptr,global);
    differences<<<count/256,256>>>(reinterpret_cast<unsigned char*>(actual),tmp,count,result);
    check(cudaMemcpy(host,result,sizeof(host),cudaMemcpyDeviceToHost));
    check(cudaFree(tmp));
    std::ofstream file(std::getenv("MUXRT_SITE_LOG"),std::ios::app);
    file<<site<<" "<<n<<" "<<host[0]<<" "<<host[1]<<" "<<host[2]<<"\n";
    require(bool(file),"site log failed");
}
} // namespace causal
