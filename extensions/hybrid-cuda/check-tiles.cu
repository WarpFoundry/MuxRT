// Compare the single-row and grouped schedules bit for bit on the same GPU.
#include "ops.cuh"
#include "scan.cuh"
#ifdef MUXRT_HYBRID_CUBLAS
#include "batched.cuh"
#endif
#include <initializer_list>
#include <cstdio>
#include <cstring>
#include <stdexcept>

namespace {
using namespace hybrid;
void check(cudaError_t rc) {
    if(rc!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
}
template<class T> struct Buffer {
    T* data;
    size_t bytes;
    explicit Buffer(size_t count):bytes(count*sizeof(T)) {
        check(cudaMallocManaged(&data,bytes));
    }
    ~Buffer() { cudaFree(data); }
    Buffer(const Buffer&)=delete;
    void compare(const Buffer& other) const {
        if(bytes!=other.bytes || std::memcmp(data,other.data,bytes))
            throw std::runtime_error("grouped result differs");
    }
};
void fill(B* data,int count,int seed) {
    for(int i=0;i<count;++i) data[i]=B(((i*seed+i/19)%239-119)/128.f);
}
void projection_case(int rows,int n,int k,bool expected) {
    if(stream_projection(rows,n,k)!=expected)
        throw std::runtime_error("unexpected projection plan");
    Buffer<B> x(rows*k),w(n*k),scalar(rows*n),candidate(rows*n);
    // Mix exponents so reordering the accumulation can change rounding.
    for(int i=0;i<rows*k;++i) x.data[i]=B(ldexpf(float(i%29-13),i%13-7));
    for(int i=0;i<n*k;++i) w.data[i]=B(ldexpf(float(i%43-20),i%19-11));
    linear(x.data,w.data,scalar.data,rows,n,k);
    linear(x.data,w.data,candidate.data,rows,n,k,true);
    check(cudaDeviceSynchronize());
    scalar.compare(candidate);
}
template<bool Tiled>
void window_case(int channels,int rows) {
    Buffer<B> input(rows*channels),history(3*channels),weights(4*channels);
    Buffer<B> one(rows*channels),many(rows*channels);
    fill(input.data,rows*channels,11);
    fill(history.data,3*channels,71);
    fill(weights.data,4*channels,17);
    int qk=channels/64*64,blocks=(channels+127)/128;
    for(bool reset:{true,false}) {
        filter_window<Tiled><<<dim3(blocks,rows),128>>>(input.data,history.data,weights.data,
            one.data,channels,4,reset,qk);
        rolling_window<Tiled,4><<<dim3(blocks,rows/4),128>>>(input.data,history.data,weights.data,
            many.data,channels,reset,qk);
        check(cudaDeviceSynchronize());
        one.compare(many);
    }
}
template<bool Tiled>
void grouped_window(int heads,int groups,int key,int value,int rows) {
    const int qk=2*heads*key,values=heads*groups*value;
    const int n=qk+values,expanded=qk*groups+values;
    Buffer<B> x(rows*n),w(4*n),history(3*n),tmp(rows*n);
    Buffer<B> original(rows*expanded),direct(rows*expanded);
    fill(x.data,rows*n,13);
    fill(w.data,4*n,79);
    fill(history.data,3*n,37);
    dim3 grid((n+127)/128,rows/4);
    for(bool reset:{false,true}) {
        rolling_window<Tiled,4><<<grid,128>>>(x.data,history.data,w.data,tmp.data,n,reset,qk);
        group_queries<<<dim3((expanded+127)/128,rows),128>>>(tmp.data,original.data,key,heads,groups,values);
        rolling_window<Tiled,4><<<grid,128>>>(x.data,history.data,w.data,direct.data,n,reset,qk,key,groups);
        check(cudaDeviceSynchronize());
        original.compare(direct);
    }
}
void activation_case(int width,int rows) {
    int n=width*rows;
    Buffer<B> packed(2*n),gate(n),up(n),out(n);
    fill(gate.data,n,59);
    fill(up.data,n,89);
    for(int r=0;r<rows;++r) {
        std::memcpy(packed.data+2*r*width,gate.data+r*width,width*sizeof(B));
        std::memcpy(packed.data+(2*r+1)*width,up.data+r*width,width*sizeof(B));
    }
    combine<<<(n+255)/256,256>>>(gate.data,up.data,n,true);
    packed_activation<<<(n+2047)/2048,256>>>(packed.data,out.data,width,n);
    check(cudaDeviceSynchronize());
    gate.compare(out);
}
// Compare a partial branch and its last row against the same weights in
// a complete WMMA tile. Guard the compact output at both ends.
void branch_case(int n,int k,int rows) {
    int width=(n+15)/16*16, count=(rows+15)/16*16;
    Buffer<B> input(count*k),weight(width*k),full(count*width),tail(rows*n+2);
    fill(input.data,count*k,41);
    fill(weight.data,width*k,137);
    tail.data[0]=tail.data[rows*n+1]=B(9.f);
    tiles<1><<<dim3(width/16,count/16),32>>>(input.data,weight.data,full.data,width,k);
    matrix_tail(input.data,weight.data,tail.data+1,rows,n,k);
    check(cudaDeviceSynchronize());
    if(float(tail.data[0])!=9.f || float(tail.data[rows*n+1])!=9.f)
        throw std::runtime_error("branch projection overrun");
    for(int r=0;r<rows;++r)
        if(std::memcmp(full.data+r*width,tail.data+1+r*n,n*sizeof(B)))
            throw std::runtime_error("partial projection disagrees with full tile");
}

__global__ void evaluate_mean(float* means,int width) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    means[i]=mean_square(float(i+1),width);
}
void mean_case(int width) {
    constexpr int count=4096;
    Buffer<float> results(count);
    evaluate_mean<<<count/256,256>>>(results.data,width);
    check(cudaDeviceSynchronize());
    for(int i=0;i<count;++i) {
        float expected=float(i+1)*(1.f/float(width));
        if(results.data[i]!=expected) throw std::runtime_error("unexpected mean rounding");
    }
}
// Include small magnitudes. The original fixed-point fixture has exact
// squared sums for many rows and can hide a change in reduction order.
void split_norm_case(int width) {
    constexpr int rows=509;
    Buffer<B> x(rows*width),w(width),whole(rows*width),part(rows*width);
    unsigned seed=17;
    for(int i=0;i<rows*width;++i) {
        seed=1664525u*seed+1013904223u;
        x.data[i]=B(ldexpf(float(int(seed>>16)-32768),-15-int(seed%11)));
    }
    fill(w.data,width,11);
    normalize(x.data,w.data,whole.data,width,1e-6f,rows);
    for(int limit:{1,7,16,17,31}) {
        check(cudaMemset(part.data,0,part.bytes));
        for(int start=0;start<rows;start+=limit) {
            int count=rows-start<limit ? rows-start : limit;
            normalize(x.data+start*width,w.data,part.data+start*width,width,1e-6f,count,rows);
        }
        check(cudaDeviceSynchronize());
        whole.compare(part);
    }
}
void norm_case(int width,int rows,int offset=0) {
    Buffer<B> x(rows*width),weights(width+offset),one(rows*width),many(rows*width);
    B* w=weights.data+offset;
    fill(x.data,rows*width,7);
    fill(w,width,11);
    norm<<<rows,32>>>(x.data,w,one.data,width,1e-6f);
    normalize(x.data,w,many.data,width,1e-6f,rows);
    check(cudaDeviceSynchronize());
    one.compare(many);
    int size=rows*width;
    Buffer<B> add(size),expected(size);
    fill(add.data,size,43);
    for(int i=0;i<size;++i) {
        add.data[i]=B(float(add.data[i])*0.071f);
        expected.data[i]=x.data[i];
    }
    combine<<<(size+255)/256,256>>>(expected.data,add.data,size,false);
    norm<<<rows,32>>>(expected.data,w,one.data,width,1e-6f);
    residual_norm(x.data,add.data,w,many.data,width,1e-6f,rows);
    check(cudaDeviceSynchronize());
    expected.compare(x);
    one.compare(many);
}
void decode_case(int width,int heads,int kv,int end) {
    int stride=end+17,size=heads*width,cached=stride*kv*width;
    Buffer<B> q(2*size),k(cached),v(cached),one(size),many(size);
    Buffer<DecodeInput> step(1);
    Buffer<float> scores(stride*heads);
    *step.data={0,end-1};
    fill(q.data,2*size,29);
    fill(k.data,cached,71);
    fill(v.data,cached,107);
    attend_tile<1><<<heads,256,stride*sizeof(float)>>>(q.data,k.data,v.data,one.data,
        heads,kv,width,end-1,stride,nullptr);
    scores_for<<<dim3((stride+7)/8,heads),dim3(32,8)>>>(q.data,k.data,scores.data,
        heads,kv,width,stride,step.data);
    normalize_scores<<<heads,32>>>(scores.data,stride,step.data);
    read_values<<<dim3((width+31)/32,heads),dim3(32,8)>>>(q.data,v.data,scores.data,
        many.data,heads,kv,width,stride,step.data);
    check(cudaDeviceSynchronize());
    one.compare(many);
}
void attention_case(int width,int heads,int kv,int rows,int first) {
    int stride=first+rows, size=rows*heads*width, cached=stride*kv*width;
    Buffer<B> q(2*size),k(cached),v(cached),one(size),eight(size);
    fill(q.data,2*size,31);
    fill(k.data,cached,67);
    fill(v.data,cached,101);
    attend_tile<1><<<rows*heads,256,stride*sizeof(float)>>>(q.data,k.data,v.data,one.data,
        heads,kv,width,first,stride,nullptr);
    check(cudaGetLastError());
    attend_tile<8><<<rows/8*heads,256,8*stride*sizeof(float)>>>(q.data,k.data,v.data,eight.data,
        heads,kv,width,first,stride,nullptr);
    check(cudaDeviceSynchronize());
    one.compare(eight);
}
#ifdef MUXRT_HYBRID_CUBLAS
void attention_limits() {
    if(causal_slice_rows(512,0,512,8,256,true)!=256 ||
       causal_slice_rows(512,512,512,16,256,true)!=512 ||
       causal_slice_rows(512,0,511,8,256,true)!=512 ||
       causal_slice_rows(496,0,512,8,256,true)!=496 ||
       causal_slice_rows(512,0,512,4,256,true)!=512 ||
       causal_slice_rows(512,0,512,8,128,true)!=512 ||
       causal_slice_rows(512,0,512,8,256,false)!=512)
        throw std::runtime_error("invalid causal slice schedule");
    constexpr size_t partial=32*512*4;
    if(attention_grant(511,511,4,511,2048,partial,0) ||
       attention_grant(511,511,4,512,2044,partial,0) ||
       attention_grant(511,511,4,512,2048,partial/2-1,0))
        throw std::runtime_error("invalid padded KV grant");
#ifdef MUXRT_TRIAL_PREFILL
    if(attention_grant(511,511,4,512,2048,partial,0)!=32 ||
       attention_grant(511,511,4,512,2048,512*512*4,0))
#else
    if(attention_grant(511,511,4,512,2048,partial,0)!=32 ||
       attention_grant(511,511,4,512,2048,512*512*4,0)!=512 ||
       attention_grant(511,511,4,512,2048,511*511*4,0)!=496 ||
       attention_grant(257,257,4,512,2048,512*512*4,0)!=272)
#endif
        throw std::runtime_error("missing partial attention grant");
    constexpr size_t reserved=12345;
    for(int rows:{255,256,272,512})
        for(int length:{512,1024,8192})
            for(int heads:{1,6,32})
                for(int free:{-1,0,1,15,16,17,31,32,63,255,256,511,512,513}) {
                    size_t pool=free<0 ? reserved-1 : reserved+size_t(free)*length*heads;
                    int want=0;
                    if(rows%16==0 && length%16==0 && free>=rows) want=rows;
                    else if(rows%16==0 && length%16==0 && free>=16) want=free/16*16;
                    if(attention_grant(rows,length,heads,8192,32768,pool,reserved)!=want)
                        throw std::runtime_error("bad attention scratch grant");
                }
}
void first_window(const muxrt::cuda::Bf16Gemm& gemm,int heads,int kv) {
    constexpr int rows=512,width=256;
    int size=rows*heads*width,cache=rows*kv*width;
    int slice=causal_slice_rows(rows,0,rows,heads,width,true);
    Buffer<B> q(2*size),k(cache),v(cache),full(size),split(size);
    Buffer<B> scores(heads*rows*rows),work(heads*slice*rows);
    // Mixed exponents expose rounding differences hidden by small integer inputs.
    auto init=[](Buffer<B>& b,unsigned seed) {
        for(size_t i=0;i<b.bytes/sizeof(B);++i) {
            seed=1664525u*seed+1013904223u;
            b.data[i]=B(ldexpf(float(int(seed>>16)-32768),int(seed%9)-19));
        }
    };
    init(q,3);init(k,5);init(v,13);
    batched_attention(gemm,q.data,k.data,v.data,full.data,scores.data,heads,kv,width,rows,rows,rows);
    attention_slices(gemm,q.data,k.data,v.data,split.data,work.data,heads,kv,width,rows,0,slice);
    check(cudaDeviceSynchronize());
    full.compare(split);
}
void matrix_case(const muxrt::cuda::Bf16Gemm& gemm,int width,int heads,int kv,int rows,int first) {
    int length=(first+rows+15)/16*16, size=rows*heads*width, cached=length*kv*width;
    Buffer<B> q(2*size),k(cached),v(cached),one(size),many(size),scores(heads*rows*length);
    // Dyadic inputs keep the reordered products exact through the FP32
    // accumulation, isolating offsets, masking, and gate placement.
    auto init=[](Buffer<B>& b,int seed) {
        for(size_t i=0;i<b.bytes/sizeof(B);++i)
            b.data[i]=B((int((i*seed+i/19)%17)-8)/16.f);
    };
    init(q,3);init(k,5);init(v,13);
    attend_tile<1><<<rows*heads,256,length*sizeof(float)>>>(q.data,k.data,v.data,one.data,
        heads,kv,width,first,length,nullptr);
    batched_attention(gemm,q.data,k.data,v.data,many.data,scores.data,heads,kv,width,rows,length,first+rows);
    check(cudaDeviceSynchronize());
    one.compare(many);
    // Uneven last slice and a resumed prefix. Boundary sentinels protect
    // the score arena independently of the output comparison.
    for(int grant:{16,112}) {
        size_t capacity=size_t(heads)*grant*length;
        Buffer<B> work(capacity+16);
        std::memset(many.data,0xff,many.bytes);
        for(int i=0;i<8;++i) work.data[i]=work.data[capacity+8+i]=B(9.f);
        attention_slices(gemm,q.data,k.data,v.data,many.data,work.data+8,heads,kv,width,rows,first,grant);
        check(cudaDeviceSynchronize());
        one.compare(many);
        for(int i=0;i<8;++i)
            if(float(work.data[i])!=9.f || float(work.data[capacity+8+i])!=9.f)
                throw std::runtime_error("attention scratch overrun");
    }
}
#endif
template<int K> void scan_case(int heads,int values,int rows) {
    int cols=heads*values, packed=rows*heads*(2*K+values);
    Buffer<B> input(packed),one(rows*cols),four(rows*cols);
    Buffer<float4> controls(rows*heads);
    Buffer<float> single(cols*K),grouped(cols*K);
    fill(input.data,packed,53);
    for(int i=0;i<rows*heads;++i)
        controls.data[i]=make_float4(.06f,.09f,.89f+(i%9)*.01f,.3f+(i%7)*.1f);
    for(bool reset:{true,false}) {
        update<K,1><<<cols/4,dim3(32,4)>>>(input.data,controls.data,single.data,one.data,heads,K,values,rows,reset);
        check(cudaGetLastError());
        update<K,4><<<cols/16,dim3(32,4)>>>(input.data,controls.data,grouped.data,four.data,heads,K,values,rows,reset);
        check(cudaDeviceSynchronize());
        single.compare(grouped);
        one.compare(four);
    }
}
template<int K,int C> void layout_case(int heads,int values,int rows,int taps) {
    int cols=heads*values, packed=heads*(2*K+values);
    int groups=rows*heads;
    Buffer<B> input(rows*packed),weights(taps*packed),history((taps-1)*packed);
    Buffer<B> x(rows*packed),y(rows*packed),a(groups),b(groups),bias(heads);
    Buffer<float> rate(heads),left(cols*K),right(cols*K);
    Buffer<float4> p(groups),q(groups);
    Buffer<B> gates(2*groups);
    Buffer<B> one(rows*cols),many(rows*cols);
    fill(input.data,rows*packed,43);
    fill(weights.data,taps*packed,29);
    fill(history.data,(taps-1)*packed,13);
    fill(a.data,groups,23);
    fill(b.data,groups,31);
    for(int i=0;i<groups;++i) {
        int base=i+i/heads*heads;
        gates.data[base]=a.data[i];
        gates.data[base+heads]=b.data[i];
    }
    fill(bias.data,heads,61);
    for(int h=0;h<heads;++h) rate.data[h]=-2.f-h*.01f;
    for(bool reset:{true,false}) {
        dim3 grid((packed+127)/128,rows);
        filter_window<<<grid,128>>>(input.data,history.data,weights.data,x.data,packed,taps,reset);
        filter_window<true><<<grid,128>>>(input.data,history.data,weights.data,y.data,packed,taps,reset,2*heads*K);
        controls<<<groups,32>>>(x.data,a.data,b.data,bias.data,rate.data,p.data,heads,K,values);
        controls<true><<<groups,32>>>(y.data,gates.data,gates.data+heads,bias.data,rate.data,
                                      q.data,heads,K,values,heads);
        update<K,1><<<cols/4,dim3(32,4)>>>(x.data,p.data,left.data,one.data,heads,K,values,rows,reset);
        subscan<K,8,C><<<cols/(8*C),dim3(32,2)>>>(y.data,q.data,right.data,many.data,heads,K,values,rows,reset);
        check(cudaDeviceSynchronize());
        p.compare(q);
        left.compare(right);
        one.compare(many);
    }
}
}
void grouped_case(int heads,int groups,int key,int value,int rows) {
    int values=heads*groups*value, packed=2*heads*key+values, width=2*heads*groups*key+values;
    Buffer<B> input(rows*packed),actual(rows*width),expected(rows*width);
    fill(input.data,rows*packed,173);
    for(int r=0;r<rows;++r) {
        B* dst=expected.data+r*width;
        B* src=input.data+r*packed;
        for(int i=0;i<2*heads;++i) {
            for(int j=0;j<groups;++j) {
                std::memcpy(dst,src,key*sizeof(B));
                dst+=key;
            }
            src+=key;
        }
        std::memcpy(dst,src,values*sizeof(B));
    }
    group_queries<<<dim3((width+127)/128,rows),128>>>(input.data,actual.data,key,heads,groups,values);
    check(cudaDeviceSynchronize());
    actual.compare(expected);
}

int main() try {
    for(int k:{256,1024,2048,2560,6144,9216}) projection_case(1,132,k,true);
    projection_case(1,131,2048,false);
    projection_case(1,132,2032,false);
    projection_case(2,132,2048,false);
    for(int tail=1;tail<16;++tail) {
        projection_case(tail+16,144,2560,false);
        projection_case(tail,131,2032,false);
        projection_case(tail+32,128,9216,false);
        projection_case(tail+16,1024,2560,false);
        projection_case(tail,1032,2048,tail==1);
        projection_case(tail,1028,1024,tail==1);
    }
    puts("99 streaming, partial-tile and fallback projection shapes matched");
    grouped_case(16,2,128,128,1);
    grouped_case(3,3,64,32,17);
    grouped_case(2,4,96,48,64);
    puts("3 grouped query/key layouts matched explicit head repetition");
    for(int rows:{4,16,128,512}) {
        grouped_window<false>(16,2,128,128,rows);
        grouped_window<true>(3,3,64,32,rows);
        grouped_window<false>(2,4,96,48,rows);
    }
    puts("12 direct grouped windows matched on reset and resume");
    for(int width:{16,144,768,3584})
        for(int rows:{16,48,128,512}) activation_case(width,rows);
    puts("16 interleaved activation shapes matched");
    for(int width:{1,2,3,7,8,9,15,16,17,31,32,33,63,129,486})
        for(int depth:{16,96,176,1024})
            for(int rows=1;rows<=17;++rows) branch_case(width,depth,rows);
    puts("1020 partial projection shapes matched complete tiles");
    for(int rows:{4,12,128,512}) {
        window_case<false>(144,rows);
        window_case<true>(464,rows);
    }
    puts("8 rolling window shapes matched on reset and resume");
    for(int rows:{32,47,128,512}) {
        layout_case<64,1>(3,16,rows,2);
        layout_case<128,4>(4,48,rows,4);
        layout_case<256,1>(5,80,rows,7);
    }
    puts("12 tiled scan shapes matched controls, outputs and resumed states");
    for(int end:{1,15,32,255,256,257,512,527,1023}) {
        decode_case(16,3,3,end);
        decode_case(80,6,2,end);
        decode_case(256,8,1,end);
    }
    puts("27 decode attention shapes matched");
    for(int width:{16,48,96,128,240,1024,2032}) mean_case(width);
    puts("7 FP32 mean rounding cases matched");
    for(int width:{16,240,256,272,768,1024,1536,2032,2048,2064})
        for(int rows:{1,3,16,17}) norm_case(width,rows);
    puts("40 normalization shapes matched with and without residuals");
    for(int width:{2304,2560,3072,4096,4352})
        for(int rows:{127,128,512}) norm_case(width,rows);
    norm_case(2560,128,1);  // Unaligned scale uses the warp fallback.
    puts("16 wide residual shapes matched the original rounding");
    for(int width:{256,768,1024,1536,2048,2064}) split_norm_case(width);
    puts("30 split input normalization shapes matched");
#ifdef MUXRT_HYBRID_CUBLAS
    muxrt::cuda::Bf16Gemm gemm;
    if(!gemm.supports_full_reduction()) return 2;
    gemm.prepare(nullptr,true);
    if(!gemm.supports_batch()) return 2;
    attention_limits();
    for(int heads:{8,16})
        for(int kv=1;kv<=heads;kv*=2)
            first_window(gemm,heads,kv);
    puts("9 first-window layouts matched full batched attention");
    for(int width:{16,64,128,192,256}) {
        matrix_case(gemm,width,3,3,256,0);
        matrix_case(gemm,width,6,2,256,16);
        matrix_case(gemm,width,8,4,256,32);
        matrix_case(gemm,width,8,1,512,128);
        matrix_case(gemm,width,4,2,511,0);
        matrix_case(gemm,width,4,1,257,7);
    }
    puts("30 batched and 60 sliced layouts matched the causal reference");
#endif
    for(int width:{16,64,128,192,256}) {
        attention_case(width,3,3,8,0);
        attention_case(width,6,2,24,17);
        attention_case(width,8,1,128,896);
    }
    scan_case<64>(3,16,17);
    scan_case<128>(4,64,128);
    scan_case<256>(2,128,512);
    puts("15 causal attention shapes and 3 reset/resume scans matched");
} catch(const std::exception& e) {
    fprintf(stderr,"%s\n",e.what());
    return 1;
}
