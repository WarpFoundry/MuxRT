#include "pipeline.cuh"
#include <iostream>
#include <cstdlib>
using namespace sd15;

int main(int argc,char** argv) try {
    require(argc>2,"expected checkpoint and prompts");
    const bool all_steps=std::getenv("MUXRT_TEST_ALL_LATENTS")!=nullptr;
    auto descriptor=std::getenv("MUXRT_TEST_DESCRIPTOR");
    Pipeline pipe(argv[1],metadata(descriptor ? descriptor : "extensions/sd15-cuda/plugin.json"));
    pipe.load([](size_t n,const char*) {void* p;check(cudaMalloc(&p,n));return p;});
    for(int j=2;j<argc;j++) {
        std::vector<half> cpu(16384);
        require(bool(std::cin.read((char*)cpu.data(),32768)),"missing noise");
        auto latent=pipe.noise(cpu);
        auto ctx=pipe.condition(argv[j],"");
        for(int i=0;i<20;++i) {
            pipe.denoise(latent,ctx,i,20,7.5f);
            if(all_steps || i==0 || i==19) {
                check(cudaMemcpy(cpu.data(),latent.ptr(),32768,cudaMemcpyDeviceToHost));
                std::cout.write((char*)cpu.data(),32768);
            }
        }
        auto rgb=pipe.decode(latent);
        std::cout.write((char*)rgb.data(),rgb.size());
    }
    check(cudaDeviceReset());
} catch(const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
