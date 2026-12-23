#pragma once

#ifdef MUXRT_CAPTURE_RANKS
#include <fstream>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <vector>
namespace hybrid {
class RankedOutput {
    std::FILE* file=nullptr;
    std::FILE* reference=nullptr;
    std::ifstream table;
    std::streamoff base=0;
public:
    ~RankedOutput() {
        if(file) std::fclose(file);
        if(reference) std::fclose(reference);
    }
    void bind(const Tensor& embedding) {
        if(auto path=std::getenv("MUXRT_RANK_REFERENCE")) {
            table.open(embedding.file,std::ios::binary);
            base=embedding.offset;
            if(!table || !(reference=std::fopen(path,"wx")))
                throw std::runtime_error("expected readable embedding and fresh reference file");
        }
    }
    void record(const B* logits,int vocab,int winner,const B* unit,int hidden) {
        constexpr int width=16;
        const char* path=std::getenv("MUXRT_RANKED");
        if(vocab<width || !path || (!file && !(file=std::fopen(path,"wx"))))
            throw std::runtime_error("expected at least 16 logits and a fresh rank file");
        std::vector<B> raw(vocab);
        if(cudaMemcpy(raw.data(),logits,raw.size()*sizeof(B),cudaMemcpyDeviceToHost)!=cudaSuccess)
            throw std::runtime_error("rank copy failed");
        std::vector<std::pair<float,int>> scores;
        scores.reserve(vocab);
        for(int i=0;i<vocab;++i) {
            if(!std::isfinite(float(raw[i]))) throw std::runtime_error("invalid logit");
            scores.emplace_back(-float(raw[i]),i);
        }
        std::partial_sort(scores.begin(),scores.begin()+width,scores.end());
        if(scores.front().second!=winner) throw std::runtime_error("greedy rank mismatch");
        for(int j=0;j<width;++j)
            if(std::fprintf(file,"%c[%d,%.9g]",j?',':'[',scores[j].second,-scores[j].first)<0)
                throw std::runtime_error("rank write failed");
        if(std::fprintf(file,"]\n")<0 || std::fflush(file)) throw std::runtime_error("rank flush failed");
        if(!reference) return;
        // Compare only the selected rows. Read original BF16 weights independently
        // of the resident codec and accumulate in column order on the host.
        std::vector<B> x(hidden), row(hidden);
        const auto bytes=std::streamsize(hidden)*sizeof(B);
        if(cudaMemcpy(x.data(),unit,bytes,cudaMemcpyDeviceToHost)!=cudaSuccess)
            throw std::runtime_error("rank input copy failed");
        for(int j=0;j<width;++j) {
            int id=scores[j].second;
            table.seekg(base+id*bytes);
            if(!table.read(reinterpret_cast<char*>(row.data()),bytes))
                throw std::runtime_error("short rank reference row");
            double dot=0;
            for(int k=0;k<hidden;++k) dot+=double(float(x[k]))*double(float(row[k]));
            if(!std::isfinite(dot) || std::fprintf(reference,"%c[%d,%.17g]",j?',':'[',id,dot)<0)
                throw std::runtime_error("invalid rank reference");
        }
        if(std::fprintf(reference,"]\n")<0 || std::fflush(reference))
            throw std::runtime_error("rank reference flush failed");
    }
};
}
#endif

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
    bool panel=false,terminal=false;
public:
    bool streaming() const { return panel || next!=0; }
    void begin(int first,int rows,bool logits,const int* ids) {
        auto path=std::getenv("MUXRT_OPERANDS");
        if(auto trace=std::getenv("MUXRT_LAST_ROWS")) {
            if(path || std::getenv("MUXRT_RESIDUALS") || first!=next ||
               (!file && !(file=std::fopen(trace,"wbx"))))
                throw std::runtime_error("expected sequential prompts and a fresh last-row file");
            panel=true;
            terminal=logits;
            // Keep every input ID, and only the final position of the
            // grant producing the classifier for each independent prompt.
            uint64_t header[]={uint64_t(first),uint64_t(rows),uint64_t(logits)};
            if(std::fwrite(header,sizeof(header),1,file)!=1 ||
               std::fwrite(ids,sizeof(int),rows,file)!=size_t(rows))
                throw std::runtime_error("last-row header failed");
            next=logits ? 0 : first+rows;
            return;
        }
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
        if(!file) return;
        if(panel) {
            if(!terminal || (role!=1 && role!=2 && role!=9 && role!=10 &&
                             role!=12 && role!=13)) return;
            source=static_cast<const uint16_t*>(source)+(rows-1)*cols;
            rows=1;
        } else if(streaming() && role!=1 && role!=14) return;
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
