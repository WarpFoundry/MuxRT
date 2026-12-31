#include "projection.cuh"
#include <cstring>
#include <iostream>

using namespace mixed_moe;

// Compare grouped and independent projections, including padding around
// each destination. Vary scale, stride and weight bytes across boundaries.
template<unsigned N>
void compare(const unsigned (&widths)[N],unsigned rows) {
    constexpr unsigned k=2048,guard=32;
    unsigned total=0;
    for (auto width:widths) total+=width;
    std::vector<__nv_bfloat16> input(rows*k);
    std::vector<uint8_t> weights(total*k),scales(total*k/32);
    for (unsigned i=0;i<input.size();++i) input[i]=__float2bfloat16(int(i%53)-26);
    for (unsigned i=0;i<weights.size();++i) weights[i]=16+i%49;
    for (unsigned i=0;i<scales.size();++i) scales[i]=125+i%5;
    Buffer<__nv_bfloat16> x(input.size());
    Buffer<uint8_t> w(weights.size()),s(scales.size());
    checked(cudaMemcpy(x.data(),input.data(),input.size()*sizeof(input[0]),cudaMemcpyHostToDevice));
    checked(cudaMemcpy(w.data(),weights.data(),weights.size(),cudaMemcpyHostToDevice));
    checked(cudaMemcpy(s.data(),scales.data(),scales.size(),cudaMemcpyHostToDevice));
    unsigned count=rows*total+(N+1)*guard;
    size_t bytes=count*sizeof(float);
    Buffer<float> expected(count),actual(count),scratch(input.size());
    checked(cudaMemset(expected.data(),0xa5,bytes));
    checked(cudaMemset(actual.data(),0xa5,bytes));
    Target targets[N];
    auto packed=mx_span::pack(x.data(),scratch.data(),rows*k);
    unsigned offset=0;
    for (unsigned i=0;i<N;++i) {
        unsigned start=offset*rows+(i+1)*guard;
        Projection p{w.data()+offset*k,s.data()+offset*k/32,widths[i],k,Encoding::MXFP8,0.25f*(i+1)};
        targets[i]={p,actual.data()+start};
        mx_span::apply(p,packed,expected.data()+start,rows);
        offset+=widths[i];
    }
    fanout<Encoding::MXFP8>(x.data(),scratch.data(),rows,targets);
    std::vector<float> a(count),b(count);
    checked(cudaMemcpy(a.data(),expected.data(),bytes,cudaMemcpyDeviceToHost));
    checked(cudaMemcpy(b.data(),actual.data(),bytes,cudaMemcpyDeviceToHost));
    if (std::memcmp(a.data(),b.data(),bytes))
        throw std::runtime_error("fanout mismatch for "+std::to_string(N)+" targets at "+std::to_string(rows)+" rows");
}

int main() {
    for (unsigned n:{1,2,7,8,16,24,32,40,64}) {
        compare({32,64},n);
        compare({48,32,16},n);
        compare({96,32,64,32},n);
    }
    std::cout<<"27 fanout cases passed\n";
}
