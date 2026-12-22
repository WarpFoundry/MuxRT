#pragma once

// Diagnostic builds only. Full operands require a single fresh prefill.
// Residual mode follows one contiguous sequence across window boundaries.
#ifdef MUXRT_CAPTURE_OPERANDS
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <vector>
namespace hybrid {
class Operands {
    std::FILE* file=nullptr;
    int next=0;
public:
    bool streaming() const { return next!=0; }
    void begin(int first,int rows,bool logits) {
        auto path=std::getenv("MUXRT_OPERANDS");
        if(auto trace=std::getenv("MUXRT_RESIDUALS")) {
            if(path || first!=next || (!file && !(file=std::fopen(trace,"wbx"))))
                throw std::runtime_error("expected a single contiguous sequence and new residual file");
            // A segment starts with (position, rows, produces logits).
            uint64_t header[]={uint64_t(first),uint64_t(rows),uint64_t(logits)};
            if(std::fwrite(header,sizeof(header),1,file)!=1)
                throw std::runtime_error("residual header failed");
            next+=rows;
            return;
        }
        if(!path) return;
        if(first || !logits || file || !(file=std::fopen(path,"wbx")))
            throw std::runtime_error("expected one fresh prefill and new operand file");
    }
    void record(uint64_t role,const void* source,uint64_t rows,uint64_t cols) {
        if(!file || (streaming() && role!=1 && role!=14)) return;
        uint64_t header[]={role,rows,cols};
        std::vector<uint16_t> data(rows*cols);
        if(cudaMemcpy(data.data(),source,data.size()*2,cudaMemcpyDeviceToHost)!=cudaSuccess ||
           std::fwrite(header,sizeof(header),1,file)!=1 ||
           std::fwrite(data.data(),2,data.size(),file)!=data.size())
            throw std::runtime_error("operand capture failed");
    }
    void end() {
        if(streaming()) {
            if(std::fflush(file)) throw std::runtime_error("residual flush failed");
            return;
        }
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
