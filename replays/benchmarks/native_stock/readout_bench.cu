// Feed the contiguous BF16 vocabulary tensor on stdin, with no file header.
#include <cstdio>
#include <stdexcept>
#include <vector>
#include "readout.cuh"

using namespace dense;

template<class F> float micros(F launch) {
    cudaEvent_t start, end;
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&end));
    for (int i=0;i<5;++i) launch();
    check(cudaEventRecord(start));
    for (int i=0;i<50;++i) launch();
    check(cudaEventRecord(end));
    check(cudaEventSynchronize(end));
    float ms;
    check(cudaEventElapsedTime(&ms,start,end));
    check(cudaEventDestroy(start));
    check(cudaEventDestroy(end));
    return ms*1000/50;
}

int main() {
    constexpr unsigned rows=151936, hidden=2560, n=rows*hidden;
    std::vector<Weight> host(n);
    if (fread(host.data(),sizeof(Weight),n,stdin)!=n || getchar()!=EOF)
        throw std::runtime_error("expected one Qwen3-4B vocabulary");
    Weight* table;
    float *x,*y;
    unsigned* masks;
    check(cudaMalloc(&table,n*sizeof(Weight)));
    check(cudaMalloc(&x,hidden*sizeof(float)));
    check(cudaMalloc(&y,rows*sizeof(float)));
    check(cudaMalloc(&masks,rows*sizeof(unsigned)));
    std::vector<float> input(hidden), before(rows), after(rows);
    for (unsigned i=0;i<hidden;++i) input[i]=(int(i*71%137)-68)/19.3f;
    check(cudaMemcpy(x,input.data(),hidden*sizeof(float),cudaMemcpyHostToDevice));
    check(cudaMemcpy(table,host.data(),n*sizeof(Weight),cudaMemcpyHostToDevice));
    pack<<<n/256,256>>>(table);
    float base=micros([&]{linear(table,x,y,hidden,rows,1);});
    check(cudaMemcpy(before.data(),y,rows*sizeof(float),cudaMemcpyDeviceToHost));
    readout::encode<<<rows/4,dim3(32,4)>>>(table,masks,hidden,rows);
    float compact=micros([&]{readout::logits<<<rows/4,dim3(32,4)>>>(table,masks,x,y,hidden,rows);});
    check(cudaMemcpy(after.data(),y,rows*sizeof(float),cudaMemcpyDeviceToHost));
    if (memcmp(before.data(),after.data(),rows*sizeof(float))) throw std::runtime_error("logits changed");
    std::vector<unsigned> flags(rows);
    check(cudaMemcpy(flags.data(),masks,rows*sizeof(unsigned),cudaMemcpyDeviceToHost));
    unsigned raw=0;
    for (auto mask:flags) raw+=__builtin_popcount(mask);
    printf("rows %u groups %u raw %u original_us %.3f compact_us %.3f\n",
           rows,n/256,raw,base,compact);
    check(cudaFree(masks));
    check(cudaFree(y));
    check(cudaFree(x));
    check(cudaFree(table));
}
