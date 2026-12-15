#include <cstring>
#include <stdexcept>
#include <vector>
#include "../readout.cuh"

using namespace dense;

template<class T> T* managed(size_t n) {
    T* p;
    check(cudaMallocManaged(&p,n*sizeof(T)));
    return p;
}

void verify(unsigned hidden) {
    constexpr unsigned rows=37;
    const unsigned n=rows*hidden;
    auto table=managed<Weight>(n);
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
        if (mode!=2) {
            for (unsigned i=0;i<2;++i)
                readout::logits<true><<<(rows+3)/4,dim3(32,4)>>>(
                    table,masks,x+i*hidden,expected+n+i*rows,hidden,rows);
            readout::logits<true,2><<<(rows+3)/4,dim3(32,4)>>>(table,masks,x,actual+n,hidden,rows);
            check(cudaDeviceSynchronize());
            if (memcmp(expected+n,actual+n,2*rows*sizeof(float)))
                throw std::runtime_error("paired logits");
            if (hidden==2560) {
                readout::logits<true,4><<<(rows+3)/4,dim3(32,4)>>>(table,masks,x,expected+n,hidden,rows);
                readout::paired_logits<2560><<<(rows+7)/8,dim3(32,4)>>>(table,masks,x,actual+n,rows);
                check(cudaDeviceSynchronize());
                if (memcmp(expected+n,actual+n,4*rows*sizeof(float)))
                    throw std::runtime_error("four-way paired vocabulary rows");
            }
        }
    }
    for (void* p:std::vector<void*>{table,ids,masks,x,expected,actual}) check(cudaFree(p));
}

int main() {
    for (unsigned hidden:{256,2560,8192}) verify(hidden);
}
