#pragma once
#include "../cuda-common/spectrogram.cuh"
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
class Features {
    std::vector<float> coefficients;
    muxrt_audio::Spectrogram<filters,frames> mel;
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
    template<class Allocate> void allocate(Allocate alloc) { mel.allocate(alloc); }
    void upload() { mel.upload(coefficients); }
    template<class Allocate> void load(Allocate alloc) { mel.load(alloc,coefficients); }
    void run(const std::vector<uint8_t>& bytes,half* out) {
        mel.run(bytes,out,frames,false);
    }
};
}
}
