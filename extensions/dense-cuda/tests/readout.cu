#include <cstring>
#include <stdexcept>
#include <vector>
#include "../readout.cuh"
#include <muxrt/greedy.cuh>
#include "../compact_vocab.hpp"

using namespace dense;
using muxrt::cuda::greedy::Choice;
using muxrt::cuda::greedy::argmax;

template<class T> T* managed(size_t n) {
    T* p;
    check(cudaMallocManaged(&p,n*sizeof(T)));
    return p;
}

void verify(unsigned hidden) {
    constexpr unsigned rows=37;
    const unsigned n=rows*hidden;
    auto table=managed<Weight>(n);
    auto descriptors=managed<unsigned>(n/256);
    auto compact=managed<Weight>(n);
    auto ids=managed<int>(rows);
    auto masks=managed<unsigned>(rows);
    auto x=managed<float>(4*hidden);
    auto expected=managed<float>(n+4*rows);
    auto actual=managed<float>(n+4*rows);
    for (unsigned i=0;i<4*hidden;++i) x[i]=(int(i*71%137)-68)/19.3f;
    for (unsigned r=0;r<rows;++r) ids[r]=(r*13)%rows;
    for (unsigned mode=0;mode<3;++mode) {
        std::vector<unsigned> raw(rows);
        for (unsigned i=0;i<n;++i) {
            // Exercise all 4096 codes, then mixed slots and exceptional values.
            unsigned short bits=0x3600+(i&2047)+((i&2048)<<4);
            const unsigned row=i/hidden, group=i%hidden/256;
            if (mode && i%256==255 && (mode==2 || (group+row)%3==1)) {
                constexpr unsigned short outliers[]={0x35ff,0xbe00,0x8000,0x7f80,0xff80,0x7fc1};
                bits=outliers[(group+row)%(mode==1?2:6)];
                raw[row]|=1u<<group;
            }
            memcpy(table+i,&bits,2);
        }
        unsigned offset=0;
        for (unsigned i=0;i<n;i+=256) {
            uint16_t tile[256];
            memcpy(tile,table+i,sizeof(tile));
            const auto base=compact_vocab::base(tile);
            descriptors[i/256]=(base<<24)|offset;
            uint32_t words[128];
            compact_vocab::pack(tile,base,words);
            const unsigned size=base==255 ? 4 : 3;
            memcpy(compact+offset*64,words,size*128);
            offset+=size;
        }
        pack<<<n/256,256>>>(table);
        embed<<<rows,256>>>(table,ids,expected,hidden);
        if (mode!=2) linear(table,x,expected+n,hidden,rows,1);
        check(cudaDeviceSynchronize());
        std::vector<Weight> original(table,table+n);
        readout::encode<<<(rows+3)/4,dim3(32,4)>>>(table,masks,hidden,rows);
        readout::lookup<<<rows,256>>>(table,masks,ids,actual,hidden);
        if (mode!=2) readout::logits<<<(rows+3)/4,dim3(32,4)>>>(table,masks,x,actual+n,hidden,rows);
        check(cudaDeviceSynchronize());
        if (memcmp(raw.data(),masks,rows*sizeof(unsigned))) throw std::runtime_error("raw mask");
        for (unsigned i=0;i<n;i+=256)
            if ((raw[i/hidden]>>(i%hidden/256))&1)
                if (memcmp(table+i,original.data()+i,512)) throw std::runtime_error("raw slot");
        if (memcmp(expected,actual,n*sizeof(float))) throw std::runtime_error("embedding");
        if (mode!=2 && memcmp(expected+n,actual+n,rows*sizeof(float)))
            throw std::runtime_error("logits");
        readout::lookup<true><<<rows,256>>>(compact,descriptors,ids,actual,hidden);
        check(cudaDeviceSynchronize());
        if (memcmp(expected,actual,n*sizeof(float))) throw std::runtime_error("compact embedding");
        if (mode!=2) {
            readout::round_logits<<<(rows+255)/256,256>>>(actual+n,rows);
            check(cudaDeviceSynchronize());
            for (unsigned i=0;i<rows;++i)
                if (actual[n+i]!=float(B(expected[n+i]))) throw std::runtime_error("score rounding");
            for (unsigned i=0;i<2;++i)
                readout::logits<true><<<(rows+3)/4,dim3(32,4)>>>(
                    table,masks,x+i*hidden,expected+n+i*rows,hidden,rows);
            readout::logits<true,2><<<(rows+3)/4,dim3(32,4)>>>(table,masks,x,actual+n,hidden,rows);
            check(cudaDeviceSynchronize());
            if (memcmp(expected+n,actual+n,2*rows*sizeof(float)))
                throw std::runtime_error("paired logits");
            readout::logits<true,4><<<(rows+3)/4,dim3(32,4)>>>(table,masks,x,expected+n,hidden,rows);
            readout::four_logits(table,masks,x,actual+n,hidden,rows);
            check(cudaDeviceSynchronize());
            if (memcmp(expected+n,actual+n,4*rows*sizeof(float)))
                throw std::runtime_error("four-way vocabulary rows");
            readout::four_logits<true>(compact,descriptors,x,actual+n,hidden,rows);
            check(cudaDeviceSynchronize());
            if (memcmp(expected+n,actual+n,4*rows*sizeof(float)))
                throw std::runtime_error("compact four-way logits");
            readout::logits<true,1,true><<<(rows+3)/4,dim3(32,4)>>>(
                compact,descriptors,x,actual+n,hidden,rows);
            check(cudaDeviceSynchronize());
            if (memcmp(expected+n,actual+n,rows*sizeof(float)))
                throw std::runtime_error("compact single logits");
            readout::logits<true,2,true><<<(rows+3)/4,dim3(32,4)>>>(
                compact,descriptors,x,actual+n,hidden,rows);
            check(cudaDeviceSynchronize());
            if (memcmp(expected+n,actual+n,2*rows*sizeof(float)))
                throw std::runtime_error("compact paired logits");
            readout::logits<true,3,true><<<(rows+3)/4,dim3(32,4)>>>(
                compact,descriptors,x,actual+n,hidden,rows);
            check(cudaDeviceSynchronize());
            if (memcmp(expected+n,actual+n,3*rows*sizeof(float)))
                throw std::runtime_error("compact three-way logits");
        }
    }
    for (void* p:std::vector<void*>{table,descriptors,compact,ids,masks,x,expected,actual}) check(cudaFree(p));
}

// Raw vocabularies have no exponent masks. Exercise a partial output
// warp group, natural and transposed storage and both score precisions.
void verify_plain(unsigned hidden) {
    constexpr unsigned rows=259;
    auto table=managed<Weight>(rows*hidden);
    auto x=managed<float>(4*hidden);
    auto expected=managed<float>(4*rows+1);
    auto actual=managed<float>(4*rows+1);
    for (unsigned i=0;i<rows*hidden;++i) table[i]=float(int(i*29%131)-65)/31.f;
    for (unsigned i=0;i<4*hidden;++i) x[i]=float(int(i*71%137)-68)/19.3f;
    if (packed(hidden)) pack<<<rows*hidden/256,256>>>(table);
    for (bool round:{false,true}) for (unsigned width=1;width<=4;++width) {
        const auto bytes=(4*rows+1)*sizeof(float);
        check(cudaMemset(expected,0xff,bytes));
        check(cudaMemset(actual,0xff,bytes));
        for (unsigned i=0;i<width;++i) {
            linear(table,x+i*hidden,expected+i*rows,hidden,rows,1);
            if (round) readout::round_logits<<<2,256>>>(expected+i*rows,rows);
        }
        readout::plain_logits(table,x,actual,hidden,rows,width,round);
        check(cudaDeviceSynchronize());
        if (memcmp(expected,actual,bytes))
            throw std::runtime_error("batched raw logits or guard differs from isolated rows");
    }
    check(cudaFree(table));
    check(cudaFree(x));
    check(cudaFree(expected));
    check(cudaFree(actual));
}

void verify_tie() {
    // Distinct FP32 scores round to one BF16 value across a block boundary.
    auto scores=managed<float>(258);
    auto winner=managed<Choice>(1);
    for (unsigned i=0;i<258;++i) scores[i]=0.f;
    scores[3]=1.0f;
    scores[256]=1.001f;
    scores[257]=9.f;
    auto pick=[&]() {
        check(cudaMemsetAsync(winner,0,sizeof(Choice)));
        argmax<<<2,256>>>(scores,257,winner);
        check(cudaDeviceSynchronize());
        return ~unsigned(*winner);
    };
    if (pick()!=256) throw std::runtime_error("FP32 winner");
    readout::round_logits<<<2,256>>>(scores,257);
    if (pick()!=3 || scores[256]!=1.f || scores[257]!=9.f)
        throw std::runtime_error("BF16 tie or out-of-bounds score");
    check(cudaFree(scores));
    check(cudaFree(winner));
}

int main() {
    verify_tie();
    for (unsigned hidden:{257,576,8448}) verify_plain(hidden);
    for (unsigned hidden:{256,1024,2048,2560,8192}) verify(hidden);
}
