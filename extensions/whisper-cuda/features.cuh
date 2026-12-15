#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <nlohmann/json.hpp>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <vector>

namespace whisper {
using Json=nlohmann::json;
namespace fs=std::filesystem;

inline void check(cudaError_t code) {
    if(code!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(code));
}

// One 30 second segment at 16 kHz. Use the checkpoint's Slaney filter
// bank and a periodic Hann window. The window reflects at the left edge
// and the recording is padded with silence on the right.
namespace audio {
constexpr int samples=480000,frames=3000,filters=80,bins=201;
__global__ void power(const short* pcm,const float2* basis,float* out,int length,int active) {
    int freq=threadIdx.x,frame=blockIdx.x;
    __shared__ float wave[400];
    for(int i=freq;i<400;i+=256) {
        int index=abs(frame*160+i-200);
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

__global__ void logmel(const float* energy,const float* bank,float* output) {
    int f=threadIdx.x,t=blockIdx.x;
    float sum=0;
    for(int k=0;k<bins;k++) sum+=energy[t*bins+k]*bank[k*filters+f];
    output[t*filters+f]=log10f(fmaxf(sum,1e-10f));
}

__global__ void maximum(const float* x,float* peak) {
    __shared__ float maxima[256];
    int t=threadIdx.x;
    float value=-10;
    for(int i=t;i<frames*filters;i+=256) value=fmaxf(value,x[i]);
    maxima[t]=value;
    __syncthreads();
    for(int stride=128;stride;stride/=2) {
        if(t<stride) maxima[t]=fmaxf(maxima[t],maxima[t+stride]);
        __syncthreads();
    }
    if(t==0) *peak=maxima[0];
}

__global__ void normalize(const float* x,const float* peak,half* output) {
    int i=blockIdx.x*filters+threadIdx.x;
    output[i]=__float2half((fmaxf(x[i],*peak-8)+4)*.25f);
}

class Features {
    std::vector<float> coefficients;
    float2* basis=nullptr;
    short* pcm=nullptr;
    float *energy=nullptr,*bank=nullptr,*spec=nullptr,*peak=nullptr;
public:
    explicit Features(const fs::path& root):coefficients(bins*filters) {
        auto path=root/"preprocessor_config.json";
        if(fs::file_size(path)>2*1024*1024) throw std::runtime_error("oversized audio config");
        auto config=Json::parse(std::ifstream(path));
        auto& mel=config.at("mel_filters");
        if(config.at("feature_size")!=filters || config.at("n_fft")!=400 ||
           config.at("sampling_rate")!=16000 || config.at("hop_length")!=160 ||
           config.at("n_samples")!=samples || !mel.is_array() || mel.size()!=filters)
            throw std::runtime_error("unsupported Whisper feature extraction");
        for(int f=0;f<filters;f++) {
            if(!mel[f].is_array() || mel[f].size()!=bins) throw std::runtime_error("invalid filter length");
            for(int k=0;k<bins;k++) {
                float weight=mel[f][k].get<float>();
                if(!(weight>=0 && weight<=1)) throw std::runtime_error("invalid filter coefficient");
                coefficients[k*filters+f]=weight;
            }
        }
    }
    template<class Allocate> void load(Allocate alloc) {
        std::vector<float2> host(400*bins);
        for(int i=0;i<400;i++) {
            double phase=6.283185307179586*i/400;
            double window=.5-.5*std::cos(phase);
            for(int k=0;k<bins;k++)
                host[i*bins+k]=make_float2(window*std::cos(k*phase),window*std::sin(k*phase));
        }
        basis=static_cast<float2*>(alloc(host.size()*sizeof(float2),"hann"));
        pcm=static_cast<short*>(alloc(samples*2,"pcm"));
        energy=static_cast<float*>(alloc(frames*bins*4,"power"));
        bank=static_cast<float*>(alloc(bins*filters*4,"mel"));
        spec=static_cast<float*>(alloc(frames*filters*4,"features"));
        peak=static_cast<float*>(alloc(sizeof(float),"peak"));
        check(cudaMemcpy(basis,host.data(),host.size()*sizeof(float2),cudaMemcpyHostToDevice));
        check(cudaMemcpy(bank,coefficients.data(),coefficients.size()*4,cudaMemcpyHostToDevice));
    }
    void run(const std::vector<uint8_t>& bytes,half* out) {
        if(bytes.empty() || bytes.size()%2 || bytes.size()>samples*2)
            throw std::runtime_error("expected up to 30 s mono 16 kHz PCM16LE");
        int length=bytes.size()/2;
        check(cudaMemcpy(pcm,bytes.data(),bytes.size(),cudaMemcpyHostToDevice));
        power<<<frames,256>>>(pcm,basis,energy,length,(length+359)/160);
        logmel<<<frames,filters>>>(energy,bank,spec);
        maximum<<<1,256>>>(spec,peak);
        normalize<<<frames,filters>>>(spec,peak,out);
        check(cudaGetLastError());
    }
};
}
}
