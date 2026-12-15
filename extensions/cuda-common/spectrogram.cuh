#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace muxrt_audio {
constexpr int bins=201;
inline void check(cudaError_t code) {
    if(code!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(code));
}

__global__ void power(const short* pcm,const float2* basis,float* out,int length,int active,bool reflect) {
    int freq=threadIdx.x,frame=blockIdx.x;
    __shared__ float wave[400];
    for(int i=freq;i<400;i+=256) {
        int index=abs(frame*160+i-200);
        if(reflect && index>=length) index=2*length-2-index;
        wave[i]=index<length ? pcm[index]/32768.f : 0.f;
    }
    __syncthreads();
    if(freq>=bins) return;
    float a=0,b=0;
    if(frame<active) {
        for(int i=0;i<400;i++) {
            auto coeff=basis[i*bins+freq];
            a+=wave[i]*coeff.x;
            b+=wave[i]*coeff.y;
        }
    }
    out[frame*bins+freq]=a*a+b*b;
}

template<int filters>
__global__ void logmel(const float* energy,const float* bank,float* output) {
    int f=threadIdx.x,t=blockIdx.x;
    float sum=0;
    for(int k=0;k<bins;k++) sum+=energy[t*bins+k]*bank[k*filters+f];
    output[t*filters+f]=log10f(fmaxf(sum,1e-10f));
}

__global__ void maximum(const float* x,float* peak,int count) {
    __shared__ float maxima[256];
    int t=threadIdx.x;
    float value=-10;
    for(int i=t;i<count;i+=256) value=fmaxf(value,x[i]);
    maxima[t]=value;
    __syncthreads();
    for(int stride=128;stride;stride/=2) {
        if(t<stride) maxima[t]=fmaxf(maxima[t],maxima[t+stride]);
        __syncthreads();
    }
    if(t==0) *peak=maxima[0];
}

template<int filters,class Output>
__global__ void normalize(const float* x,const float* peak,Output* output) {
    int i=blockIdx.x*filters+threadIdx.x;
    output[i]=Output((fmaxf(x[i],*peak-8)+4)*.25f);
}

// Mono PCM16LE, 16 kHz, 400-sample periodic Hann window and 160-sample
// stride. Models supply filters, valid frame count and right-edge policy.
template<int filters,int max_frames>
class Spectrogram {
    float2* basis=nullptr;
    short* pcm=nullptr;
    float *energy=nullptr,*bank=nullptr,*spec=nullptr,*peak=nullptr;
public:
    template<class Allocate> void allocate(Allocate alloc) {
        basis=static_cast<float2*>(alloc(400*bins*sizeof(float2),"hann"));
        pcm=static_cast<short*>(alloc(max_frames*160*2,"pcm"));
        energy=static_cast<float*>(alloc(max_frames*bins*4,"power"));
        bank=static_cast<float*>(alloc(bins*filters*4,"mel"));
        spec=static_cast<float*>(alloc(max_frames*filters*4,"features"));
        peak=static_cast<float*>(alloc(sizeof(float),"peak"));
    }
    template<class Allocate> void load(Allocate alloc,const std::vector<float>& coefficients) {
        allocate(alloc);
        upload(coefficients);
    }
    void upload(const std::vector<float>& coefficients) {
        if(coefficients.size()!=bins*filters) throw std::runtime_error("invalid filter bank");
        std::vector<float2> host(400*bins);
        for(int i=0;i<400;i++) {
            double phase=6.283185307179586*i/400;
            double window=.5-.5*std::cos(phase);
            for(int k=0;k<bins;k++)
                host[i*bins+k]=make_float2(window*std::cos(k*phase),window*std::sin(k*phase));
        }
        check(cudaMemcpy(basis,host.data(),host.size()*sizeof(float2),cudaMemcpyHostToDevice));
        check(cudaMemcpy(bank,coefficients.data(),coefficients.size()*4,cudaMemcpyHostToDevice));
    }
    template<class Output>
    void run(const std::vector<uint8_t>& bytes,Output* out,int frames,bool reflect) {
        int length=bytes.size()/2;
        if(bytes.empty() || bytes.size()%2 || bytes.size()>max_frames*320 ||
           frames<=0 || frames>max_frames || (reflect && (length<400 || frames*160>length)))
            throw std::runtime_error("invalid PCM16LE window");
        check(cudaMemcpy(pcm,bytes.data(),bytes.size(),cudaMemcpyHostToDevice));
        power<<<frames,256>>>(pcm,basis,energy,length,(length+359)/160,reflect);
        logmel<filters><<<frames,filters>>>(energy,bank,spec);
        maximum<<<1,256>>>(spec,peak,frames*filters);
        normalize<filters><<<frames,filters>>>(spec,peak,out);
        check(cudaGetLastError());
    }
};
}
