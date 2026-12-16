#include <muxrt/bf16_prefix.cuh>
#include <array>
#include <cassert>
#include <stdexcept>

using namespace muxrt::cuda;
using B=__nv_bfloat16;

void check(cudaError_t rc) {
    if (rc!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
}

template<class T>
T* alloc(size_t n) {
    T* p=nullptr;
    check(cudaMallocManaged(&p,n*sizeof(T)));
    return p;
}

void selection() {
    struct Row {
        const int32_t* tokens;
        struct { unsigned committed, pending; } cache;
    };
    int32_t tokens[4][65]={};
    std::array<Row,4> rows{};
    for (unsigned i=0;i<4;++i) rows[i]={tokens[i],{0,65}};
    assert(batch_prefix(rows)==64); // always preserve a terminal query
    rows[2].cache.pending=34;
    assert(batch_prefix(rows)==33);
    tokens[3][24]=8;
    assert(batch_prefix(rows)==24);
    rows[2].cache.committed=1;
    assert(!batch_prefix(rows));
    rows[2].cache.committed=0;
    tokens[1][10]=1;
    assert(!batch_prefix(rows)); // fewer than 32 redundant queries
    tokens[1][10]=0;
    tokens[2][11]=2;
    assert(batch_prefix(rows)==11);
    rows[3].tokens=nullptr;
    assert(!batch_prefix(rows));
}

template<unsigned Channels>
void replicate(unsigned width,unsigned common) {
    // Three shuffled pages per request. Check every element, including
    // the unshared suffix of the last copied page and all unused pages.
    constexpr unsigned length=48, count=4*length*Channels;
    auto ids=alloc<uint32_t>(12);
    auto pos=alloc<Position>(4*length);
    auto k=alloc<B>(count),v=alloc<B>(count);
    for (unsigned i=0;i<12;++i) ids[i]=(5*i+7)%12;
    unsigned ends[4]={};
    unsigned n=0;
    for (unsigned i=0;i<width;++i) {
        for (unsigned t=i ? common : 0;t<length-i;++t) pos[n++]={3*i,t};
        ends[i]=n;
    }
    auto slot=[&](unsigned i,unsigned t) { return ids[3*i+t/16]*16+t%16; };
    for (unsigned i=0;i<count;++i) {
        k[i]=B(float(i%241));
        v[i]=B(float(i%229));
    }
    check(replicate_prefix<Channels,16>(pos,ids,k,v,common,ends,width,nullptr));
    check(cudaDeviceSynchronize());
    for (unsigned i=0;i<4;++i) for (unsigned t=0;t<length;++t)
        for (unsigned c=0;c<Channels;++c) {
            const auto at=slot(i,t)*Channels+c;
            const auto src=slot(i<width && t<common ? 0 : i,t)*Channels+c;
            assert(float(k[at])==float(src%241));
            assert(float(v[at])==float(src%229));
        }
    check(cudaFree(k)); check(cudaFree(v)); check(cudaFree(pos)); check(cudaFree(ids));
}

// Packed attention appends each omitted prefix directly from the leader's
// projection. Compare every retained query and every destination slot to
// a full, uncompressed launch. Page IDs are deliberately out of order.
template<unsigned Dim>
void attention(unsigned width,unsigned common) {
    constexpr unsigned length=32, heads=4, kv=2;
    const unsigned rows=length*width;
    auto ids=alloc<uint32_t>(width*2);
    auto pos=alloc<Position>(rows);
    auto q=alloc<float>(rows*heads*Dim), k=alloc<float>(rows*kv*Dim), v=alloc<float>(rows*kv*Dim);
    auto expected=alloc<float>(rows*heads*Dim), out=alloc<float>(rows*heads*Dim);
    auto keys=alloc<B>(rows*kv*Dim), values=alloc<B>(rows*kv*Dim);
    auto fill=[&](unsigned skip) {
        unsigned n=0;
        for (unsigned i=0;i<width;++i) {
            for (unsigned t=i ? skip : 0;t<length;++t,++n) {
                pos[n]={2*i,t};
                const unsigned source=t+(t<common ? 0 : length*i);
                for (unsigned c=0;c<heads*Dim;++c)
                    q[n*heads*Dim+c]=float((source+c)%11)/11;
                for (unsigned c=0;c<kv*Dim;++c) {
                    k[n*kv*Dim+c]=float((source+c)%13)/13;
                    v[n*kv*Dim+c]=float((source+c)%17)/17;
                }
            }
        }
        return n;
    };
    for (unsigned i=0;i<2*width;++i) ids[i]=2*width-1-i;
    fill(0);
    check(planned_attention<Dim>(pos,ids,16,q,k,v,keys,values,expected,rows,heads,kv,nullptr,{}));
    check(cudaDeviceSynchronize());
    const auto n=fill(common);
    BatchPrefix prefix{common,width-1};
    for (unsigned i=0;i<width-1;++i) prefix.start[i]=length+i*(length-common);
    check(cudaMemset(keys,0xff,rows*kv*Dim*sizeof(B)));
    check(cudaMemset(values,0xff,rows*kv*Dim*sizeof(B)));
    check(planned_attention<Dim>(pos,ids,16,q,k,v,keys,values,out,n,heads,kv,nullptr,{},false,prefix));
    check(cudaDeviceSynchronize());
    for (unsigned j=0;j<n;++j) {
        const unsigned full=pos[j].table/2*length+pos[j].index;
        for (unsigned c=0;c<heads*Dim;++c)
            assert(out[j*heads*Dim+c]==expected[full*heads*Dim+c]);
    }
    for (unsigned i=0;i<width;++i) for (unsigned t=0;t<length;++t) {
        const auto source=t+(t<common ? 0 : i*length);
        const auto slot=ids[i*2+t/16]*16+t%16;
        for (unsigned c=0;c<kv*Dim;++c) {
            assert(float(keys[slot*kv*Dim+c])==float(B(float((source+c)%13)/13)));
            assert(float(values[slot*kv*Dim+c])==float(B(float((source+c)%17)/17)));
        }
    }
    auto invalid=[&](bool decode) {
        return planned_attention<Dim>(pos,ids,16,q,k,v,keys,values,out,n,heads,kv,nullptr,{},decode,prefix);
    };
    assert(invalid(true)==cudaErrorInvalidValue);
    prefix.start[0]=n;
    assert(invalid(false)==cudaErrorInvalidValue);
    check(cudaFree(ids)); check(cudaFree(pos)); check(cudaFree(k)); check(cudaFree(v));
    check(cudaFree(keys)); check(cudaFree(values)); check(cudaFree(q));
    check(cudaFree(expected)); check(cudaFree(out));
}

int main() {
    selection();
    for (unsigned width:{3u,4u})
        for (unsigned common:{15u,16u,17u,31u}) {
            attention<64>(width,common);
            attention<128>(width,common);
        }
    for (unsigned width:{3u,4u})
        for (unsigned common:{0u,15u,16u,17u,24u,32u,44u}) {
            replicate<1024>(width,common);
            replicate<2048>(width,common);
        }
}
