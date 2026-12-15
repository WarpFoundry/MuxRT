// Compare fused RMS -> E2M1 against the two independent launches.
#include "../decoder.cuh"
#include <cstdio>
#ifdef MUXRT_DENSE_NVFP4
using namespace dense;

template<class T> T* managed(size_t n) {
    T* p;
    check(cudaMallocManaged(&p,n*sizeof(T)));
    return p;
}

template<bool Post,bool Add>
void verify(unsigned n) {
    constexpr unsigned h=2560;
    unsigned count=n*h, bytes=count/2+((n+127)/128)*128*h/16;
    auto x=managed<float>(count),ref=managed<float>(count);
    auto w=managed<B>(h),add=managed<B>(count),norm=managed<B>(count);
    auto a=managed<unsigned char>(bytes),b=managed<unsigned char>(bytes);
    for(unsigned i=0;i<h;++i) w[i]=B(i%64<16 ? 0.f : 0.75f+sinf(i*0.13f));
    for(unsigned i=0;i<count;++i) add[i]=B(cosf(i*0.037f));
    for(float global : {0.25f,1.f,47.f,256.f}) {
        for(unsigned i=0;i<count;++i)
            x[i]=ref[i]=sinf(i*0.000017f+i%71)*float(i%31-15.f);
        check(cudaMemset(a,0xbd,bytes));
        check(cudaMemset(b,0xbd,bytes));
        if constexpr(Post) {
            window::post_rms<Add><<<n,256>>>(ref,w,norm,1.e-6f,add);
            window::post_rms<Add,true><<<n,256>>>(x,w,reinterpret_cast<B*>(a),1.e-6f,add,global);
        } else {
            window::grouped_rms<Add><<<n,512>>>(ref,w,norm,1.e-6f,add);
            window::grouped_rms<Add,true><<<n,512>>>(x,w,reinterpret_cast<B*>(a),1.e-6f,add,global);
        }
        muxrt::cuda::nvfp4::pack<false><<<count/512,128>>>(norm,b,b+count/2,n,h/16,global);
        check(cudaDeviceSynchronize());
        if(memcmp(a,b,bytes) || memcmp(x,ref,count*sizeof(float)))
            throw std::runtime_error("NVFP4 normalization changed codes, scales or residuals");
    }
    for(void* p:std::vector<void*>{x,ref,w,add,norm,a,b}) check(cudaFree(p));
}

// Exercise the actual four- and eight-part graph reductions including
// unequal contexts, empty channel groups and sentinel scale padding.
template<unsigned Parts>
void verify_attention(unsigned n) {
    constexpr unsigned heads=32, channels=4096;
    const unsigned count=n*channels, bytes=count/2+128*channels/16;
    auto pos=managed<muxrt::cuda::Position>(n);
    auto parts=managed<float>(n*muxrt::cuda::split_elements(8));
    auto attention=managed<B>(count);
    auto a=managed<unsigned char>(bytes),b=managed<unsigned char>(bytes);
    for(unsigned i=0;i<n*heads*8;++i) {
        for(unsigned d=0;d<128;++d)
            parts[132*i+d]=d<16 ? 0.f : 10.f*sinf(i*.17f+d*.7f);
        parts[132*i+128]=cosf(i*.311f)*9.f;
    }
    for(unsigned end : {0,127,128,255,256,511,512,768,1023}) {
        pos[0]={0,end};
        if(n==2) pos[1]={0,1023-end};
        for(float global : {0.25f,1.f,47.f,256.f}) {
            check(cudaMemset(a,0xbd,bytes));
            check(cudaMemset(b,0xbd,bytes));
            muxrt::cuda::bf16_detail::merge<Parts><<<dim3(heads,n),128>>>(
                pos,parts,attention,muxrt::cuda::bf16_detail::ScalarStore{});
            muxrt::cuda::nvfp4::pack<false><<<count/512,128>>>(attention,b,b+count/2,n,channels/16,global);
            muxrt::cuda::bf16_detail::merge<Parts><<<dim3(heads,n),32>>>(
                pos,parts,a,window::AttentionPack{global});
            check(cudaDeviceSynchronize());
            if(memcmp(a,b,bytes)) throw std::runtime_error("NVFP4 attention changed codes or scales");
        }
    }
    for(void* p:std::vector<void*>{pos,parts,attention,a,b}) check(cudaFree(p));
}

int main() {
    verify_attention<8>(1);
    verify_attention<4>(2);
    puts("NVFP4 attention packing matched 72 separate kernel cases");
    for(unsigned n : {1,2,3,17,127,128,129,320,960}) {
        verify<true,false>(n);
        verify<true,true>(n);
        verify<false,false>(n);
        verify<false,true>(n);
    }
    puts("NVFP4 normalized packing matched 144 separate kernel cases");
}
#else
int main() {
    puts("NVFP4 normalization test requires a CUDA 13 worker with cuBLASLt");
}
#endif
