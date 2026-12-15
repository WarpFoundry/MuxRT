#include "features.cuh"
#include <iostream>
int main(int argc,char** argv) {
    using namespace whisper;
    if(argc!=2) return 2;
    audio::Features features(argv[1]);
    auto alloc=[](size_t n,const char*) {void* p; check(cudaMalloc(&p,n));return p;};
    features.load(alloc);
    std::vector<uint8_t> pcm(std::istreambuf_iterator<char>(std::cin),{});
    std::vector<half> host(audio::frames*audio::filters);
    half* output=static_cast<half*>(alloc(host.size()*2,"features"));
    features.run(pcm,output);
    check(cudaMemcpy(host.data(),output,host.size()*2,cudaMemcpyDeviceToHost));
    std::cout.write(reinterpret_cast<char*>(host.data()),host.size()*2);
    check(cudaDeviceReset());
}
