#include "clip.cuh"
#include <iostream>
using namespace sd15;
int main(int argc,char** argv) {
    require(argc==3,"expected checkpoint and prompt");
    Tokenizer tokenize(argv[1]);
    clip::Encoder enc(argv[1]);
    auto alloc=[](size_t bytes, const char*){ void* p;check(cudaMalloc(&p,bytes));return p; };
    enc.load(alloc);
    half* out=(half*)alloc(clip::elements*2,"context");
    auto ids=tokenize(""), p=tokenize(argv[2]);
    ids.insert(ids.end(),p.begin(),p.end());
    enc.encode(ids,out);
    std::vector<half> result(clip::elements);
    check(cudaMemcpy(result.data(),out,clip::elements*2,cudaMemcpyDeviceToHost));
    std::cout.write((char*)result.data(),clip::elements*2);
    check(cudaDeviceReset());
}
