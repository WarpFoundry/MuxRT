#pragma once

// Diagnostic builds only. Capture a single complete prefill, never a
// continuation, partial chunk or CUDA graph. Each record uses the native
// decoder replay header (role, rows, columns) followed by packed BF16.
#ifdef MUXRT_CAPTURE_OPERANDS
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <vector>
namespace hybrid {
class Operands {
    std::FILE* file=nullptr;
public:
    void begin(int first,bool logits) {
        auto path=std::getenv("MUXRT_OPERANDS");
        if(!path) return;
        if(first || !logits || file || !(file=std::fopen(path,"wbx")))
            throw std::runtime_error("expected one fresh prefill and new operand file");
    }
    void record(uint64_t role,const void* source,uint64_t rows,uint64_t cols) {
        if(!file) return;
        uint64_t header[]={role,rows,cols};
        std::vector<uint16_t> data(rows*cols);
        if(cudaMemcpy(data.data(),source,data.size()*2,cudaMemcpyDeviceToHost)!=cudaSuccess ||
           std::fwrite(header,sizeof(header),1,file)!=1 ||
           std::fwrite(data.data(),2,data.size(),file)!=data.size())
            throw std::runtime_error("operand capture failed");
    }
    void end() {
        auto output=file;
        file=nullptr;
        if(output && std::fclose(output)) throw std::runtime_error("operand flush failed");
    }
    ~Operands() { if(file) std::fclose(file); }
};
}
#define CAPTURE(...) operands.record(__VA_ARGS__)
#else
#define CAPTURE(...) ((void)0)
#endif
