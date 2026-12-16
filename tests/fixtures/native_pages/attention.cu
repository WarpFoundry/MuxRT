#include <muxrt/bf16_span.cuh>
#include <cassert>
#include <cmath>
#include <cstring>
#include <cstdio>
#include <stdexcept>

void check(cudaError_t rc) {
    if (rc != cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
}
template<class T>
T* managed(size_t n) {
    T* ptr;
    check(cudaMallocManaged(&ptr, n * sizeof(T)));
    return ptr;
}

template<int D, int W, int H=4>
void verify() {
    constexpr int K = 2, N = 61;
    auto pos = managed<muxrt::cuda::Position>(N);
    auto ids = managed<uint32_t>(8);
    auto q = managed<float>(N*H*D), out = managed<float>(N*H*D);
    auto k = managed<float>(N*K*D), v = managed<float>(N*K*D);
    auto kp = managed<float>(8*W*K*D), vp = managed<float>(8*W*K*D);
    for (int i=0; i<8; ++i) ids[i] = (3*i + 1) % 8;
    // Two sequences of 37 and 24 tokens, interleaved in the first launch.
    for (unsigned i=0; i<N; ++i) {
        pos[i] = i < 48 ? muxrt::cuda::Position{4*(i%2), i/2} : muxrt::cuda::Position{0,i-24};
        for (int j=0; j<H*D; ++j) q[i*H*D+j] = sin(0.1*(i*13+j));
        for (int j=0; j<K*D; ++j) {
            k[i*K*D+j] = cos(0.15*(i*7+j));
            v[i*K*D+j] = sin(0.2*(i*23+j));
        }
    }
    auto launch = [&](int begin, int count, int heads) {
        return muxrt::cuda::paged_attention<D>(pos+begin, ids, W, q+begin*H*D, k+begin*K*D,
                v+begin*K*D, kp, vp, out+begin*H*D, count, heads, K);
    };
    assert(launch(0,48,3) == cudaErrorInvalidValue);
    check(launch(0,48,H));
    check(launch(48,13,H));
    check(cudaDeviceSynchronize());
    // Replay the same interleaved turns with the worker's hardware plan.
    muxrt::cuda::AttentionPlan plan;
    muxrt_cuda_device_v1 hardware{};
    check(muxrt::cuda::inspect_device(hardware));
    muxrt::cuda::AttentionPlan standalone;
    check(standalone.prepare<D>(H,K,W));
    check(plan.prepare<D>(H,K,W,&hardware));
    assert(plan.decode_profile.sms==standalone.decode_profile.sms);
    assert(plan.decode_profile.blocks_per_sm==standalone.decode_profile.blocks_per_sm);
    if constexpr (W==16) {
        muxrt::cuda::LaunchProfile fused;
        check(fused.inspect(muxrt::cuda::detail::attend<D,true,float,float*>,512,0,&hardware));
        assert(plan.decode_profile.blocks_per_sm==fused.blocks_per_sm);
        assert(plan.decode_profile.registers_per_thread==fused.registers_per_thread);
    } else assert(!plan.decode_profile.sms);
    assert(plan.group==standalone.group && plan.unroll==standalone.unroll &&
           plan.min_tokens==standalone.min_tokens);
    const unsigned expected=W!=16 ? 1 : H==16 || H==8 ? 4 : H/K;
    assert(plan.group==expected);
    if (expected>1) {
        assert(plan.profile.sms==hardware.sms && hardware.sms>0 && plan.profile.blocks_per_sm>0 && plan.min_tokens>=4);
        assert(plan.unroll==2 || plan.unroll==4);
    }
    auto actual=managed<float>(N*H*D);
    auto replay = [&](int begin,int count) {
        check(muxrt::cuda::planned_attention<D>(pos+begin,ids,W,q+begin*H*D,k+begin*K*D,v+begin*K*D,
                kp,vp,actual+begin*H*D,count,H,K,nullptr,plan));
    };
    for (unsigned variant : {0u,2u,4u}) {
        if (variant) {
            plan.unroll=variant;
            plan.min_tokens=4;
        }
        check(cudaMemset(kp,0xff,8*W*K*D*sizeof(float)));
        check(cudaMemset(vp,0xff,8*W*K*D*sizeof(float)));
        check(cudaMemset(actual,0xff,N*H*D*sizeof(float)));
        replay(0,48);
        replay(48,12);
        replay(60,1);
        check(cudaDeviceSynchronize());
        assert(!std::memcmp(out,actual,N*H*D*sizeof(float)));
    }
    // Each interleaved pair is one new token per sequence. Cross a page
    // boundary and then read the appended slots from later turns.
    check(cudaMemset(kp,0xff,8*W*K*D*sizeof(float)));
    check(cudaMemset(vp,0xff,8*W*K*D*sizeof(float)));
    check(cudaMemset(actual,0xff,N*H*D*sizeof(float)));
    for (unsigned i=0;i<48;i+=2)
        check(muxrt::cuda::planned_attention<D>(pos+i,ids,W,q+i*H*D,k+i*K*D,v+i*K*D,
            kp,vp,actual+i*H*D,2,H,K,nullptr,plan,true));
    replay(48,13);
    check(cudaDeviceSynchronize());
    assert(!std::memcmp(out,actual,N*H*D*sizeof(float)));
    check(plan.prepare<D>(H,K,12));
    assert(plan.group==1 && !plan.profile.blocks_per_sm && !plan.decode_profile.blocks_per_sm);
    {
        // Compare the BF16 pool to the same rounded K/V in the FP32 pool.
        // The scalar path reads its current token directly, as in Decode.
        using B=__nv_bfloat16;
        auto bk=managed<B>(8*W*K*D), bv=managed<B>(8*W*K*D);
        auto rk=managed<float>(N*K*D), rv=managed<float>(N*K*D);
        for (int i=0;i<N*K*D;++i) {
            rk[i]=float(B(k[i]));
            rv[i]=float(B(v[i]));
        }
        auto ref=managed<float>(N*H*D);
        check(muxrt::cuda::paged_attention<D>(pos,ids,W,q,rk,rv,kp,vp,ref,N,H,K));
        auto reset=[&] {
            check(cudaMemset(bk,0xff,8*W*K*D*sizeof(B)));
            check(cudaMemset(bv,0xff,8*W*K*D*sizeof(B)));
            check(cudaMemset(actual,0xff,N*H*D*sizeof(float)));
        };
        auto compare=[&] {
            check(cudaDeviceSynchronize());
            for (int j=0;j<N*H*D;++j) assert(float(B(ref[j]))==actual[j]);
            for (int i=0;i<N;++i) {
                auto offset=(ids[pos[i].table+pos[i].index/W]*W+pos[i].index%W)*K*D;
                for(int j=0;j<K*D;++j) {
                    assert(float(bk[offset+j])==rk[i*K*D+j]);
                    assert(float(bv[offset+j])==rv[i*K*D+j]);
                }
            }
        };
        check(plan.prepare<D,B>(H,K,W,&hardware));
        assert(plan.group==expected);
        auto run=[&](unsigned begin,unsigned n) {
            check(muxrt::cuda::planned_attention<D>(pos+begin,ids,W,q+begin*H*D,k+begin*K*D,
                v+begin*K*D,bk,bv,actual+begin*H*D,n,H,K,nullptr,plan));
        };
        for (unsigned unroll:{0u,2u,4u}) {
            if (unroll) {
                plan.unroll=unroll;
                plan.min_tokens=4;
            }
            reset();
            run(0,48);
            run(48,12);
            run(60,1);
            compare();
        }
        reset();
        for (unsigned i=0;i<48;i+=2)
            check(muxrt::cuda::planned_attention<D>(pos+i,ids,W,q+i*H*D,k+i*K*D,v+i*K*D,
                bk,bv,actual+i*H*D,2,H,K,nullptr,plan,true));
        run(48,13);
        compare();
        reset();
        for (unsigned i=0;i<N;++i) run(i,1);
        compare();
        if constexpr (D==128 && W==16 && H==8) {
            auto turn=[&](unsigned begin,unsigned n,bool contiguous) {
                check(muxrt::cuda::bf16_turn(pos+begin,ids,q+begin*H*D,k+begin*K*D,
                    v+begin*K*D,bk,bv,actual+begin*H*D,n,H,K,contiguous));
            };
            reset();
            turn(0,48,false);
            turn(48,12,true);
            turn(60,1,true);
            compare();
        }
        check(cudaFree(bk)); check(cudaFree(bv));
        check(cudaFree(rk)); check(cudaFree(rv)); check(cudaFree(ref));
    }
    check(cudaFree(actual));
    // Reset both pools and replay every token individually. This exercises
    // two independent page tables, including boundaries and odd tails.
    auto single = managed<float>(N*H*D);
    check(cudaMemset(kp,0xff,8*W*K*D*sizeof(float)));
    check(cudaMemset(vp,0xff,8*W*K*D*sizeof(float)));
    for (int i=0; i<N; ++i) {
        check(muxrt::cuda::paged_attention<D>(pos+i,ids,W,q+i*H*D,k+i*K*D,v+i*K*D,
                                               kp,vp,single+i*H*D,1,H,K));
    }
    check(cudaDeviceSynchronize());
    for (int i=0; i<N; ++i) {
        unsigned at = (ids[pos[i].table+pos[i].index/W]*W+pos[i].index%W)*K*D;
        for (int j=0; j<K*D; ++j) {
            assert(kp[at+j] == k[i*K*D+j]);
            assert(vp[at+j] == v[i*K*D+j]);
        }
        for (int j=0; j<H*D; ++j) assert(out[i*H*D+j] == single[i*H*D+j]);
    }
    check(cudaFree(single));
    double error = 0;
    for (int i=0; i<N; ++i) for (int h=0; h<H; ++h) {
        double denom=0, total[D]={};
        for (int j=0; j<=i; ++j) if (pos[j].table == pos[i].table) {
            const int at = (j*K+h/(H/K))*D;
            double score=0;
            for (int d=0; d<D; ++d) score += double(q[(i*H+h)*D+d])*k[at+d];
            const double weight = exp(score/sqrt(double(D)));
            denom += weight;
            for (int d=0; d<D; ++d) total[d] += weight*v[at+d];
        }
        for (int d=0; d<D; ++d) {
            const auto diff = fabs(total[d]/denom - out[(i*H+h)*D+d]);
            assert(diff < 2e-5);
            error = fmax(error,diff);
        }
    }
    printf("maximum absolute error %.9g\n",error);
    check(cudaFree(pos)); check(cudaFree(ids)); check(cudaFree(q)); check(cudaFree(out));
    check(cudaFree(k)); check(cudaFree(v)); check(cudaFree(kp)); check(cudaFree(vp));
}

// Compare every tail length against grouped prefill, including the exact
// four-page boundary and histories spanning multiple unrolled iterations.
template<int D>
void history() {
    using namespace muxrt::cuda;
    using B=__nv_bfloat16;
    constexpr unsigned n=1024, heads=2, pages=n/16;
    auto pos=managed<Position>(n);
    auto ids=managed<unsigned>(pages);
    auto q=managed<float>(n*heads*D), k=managed<float>(n*D), v=managed<float>(n*D);
    auto keys=managed<B>(n*D), values=managed<B>(n*D);
    auto ref=managed<float>(n*heads*D), out=managed<float>(n*heads*D);
    for (unsigned i=0;i<pages;++i) ids[i]=(i*13+7)%pages;
    for (unsigned i=0;i<n;++i) pos[i]={0,i};
    for (unsigned i=0;i<n*heads*D;++i) q[i]=sin(0.07*i);
    for (unsigned i=0;i<n*D;++i) {
        k[i]=cos(0.13*i);
        v[i]=sin(0.31*i);
    }
    AttentionPlan grouped;
    check(grouped.prepare<D,B>(heads,1,16));
    assert(grouped.group==2 && grouped.min_tokens<=n);
    check(planned_attention<D>(pos,ids,16,q,k,v,keys,values,ref,n,heads,1,nullptr,grouped));
    for (unsigned step : {n,1u}) {
        check(cudaMemset(keys,0xff,n*D*sizeof(B)));
        check(cudaMemset(values,0xff,n*D*sizeof(B)));
        check(cudaMemset(out,0xff,n*heads*D*sizeof(float)));
        for (unsigned i=0;i<n;i+=step)
            check(planned_attention<D>(pos+i,ids,16,q+i*heads*D,k+i*D,v+i*D,
                keys,values,out+i*heads*D,step,heads,1,nullptr,AttentionPlan{}));
        check(cudaDeviceSynchronize());
        assert(!std::memcmp(out,ref,n*heads*D*sizeof(float)));
    }
    check(cudaFree(pos)); check(cudaFree(ids));
    check(cudaFree(q)); check(cudaFree(k)); check(cudaFree(v));
    check(cudaFree(keys)); check(cudaFree(values));
    check(cudaFree(ref)); check(cudaFree(out));
}

// Four independent rows may now share one resident wave with more
// query blocks than SMs. Compare every generated value and page against
// the ordered append path, including mixed lengths and page boundaries.
template<int D>
void independent_wave() {
    using namespace muxrt::cuda;
    using B=__nv_bfloat16;
    constexpr unsigned n=4, heads=16, kv=8, count=n*64*kv*D, width=n*heads*D;
    auto ids=managed<unsigned>(n*4);
    auto pos=managed<Position>(n);
    auto q=managed<float>(width), k=managed<float>(n*kv*D), v=managed<float>(n*kv*D);
    auto ref=managed<float>(width), out=managed<float>(width);
    auto keys=managed<B>(count), values=managed<B>(count);
    auto old_k=managed<B>(count), old_v=managed<B>(count);
    for (unsigned i=0;i<n*4;++i) ids[i]=(7*i+3)%(n*4);
    for (unsigned i=0;i<n;++i) pos[i]={4*i,16*i+15*(i%2)};
    for (unsigned i=0;i<width;++i) q[i]=sin(0.05*i);
    for (unsigned i=0;i<n*kv*D;++i) {
        k[i]=cos(0.21*i);
        v[i]=sin(0.07*i);
    }
    for (unsigned i=0;i<count;++i) {
        old_k[i]=keys[i]=B(sin(0.13*i));
        old_v[i]=values[i]=B(cos(0.37*i));
    }
    AttentionPlan plan;
    check(plan.prepare<D,B>(heads,kv,16));
    assert(plan.decode_profile.blocks_per_sm>0);
    plan.min_tokens=n+1;
    check(planned_attention<D>(pos,ids,16,q,k,v,old_k,old_v,ref,n,heads,kv,nullptr,plan));
    check(planned_attention<D>(pos,ids,16,q,k,v,keys,values,out,n,heads,kv,nullptr,plan,true));
    check(cudaDeviceSynchronize());
    assert(!std::memcmp(ref,out,width*sizeof(float)));
    assert(!std::memcmp(old_k,keys,count*sizeof(B)));
    assert(!std::memcmp(old_v,values,count*sizeof(B)));
    check(cudaFree(pos)); check(cudaFree(ids));
    check(cudaFree(q)); check(cudaFree(k)); check(cudaFree(v));
    check(cudaFree(ref)); check(cudaFree(out));
    check(cudaFree(keys)); check(cudaFree(values));
    check(cudaFree(old_k)); check(cudaFree(old_v));
}

int main() {
    independent_wave<64>();
    independent_wave<128>();
    history<64>();
    history<128>();
    using muxrt::cuda::AttentionPlan;
    AttentionPlan selection;
    assert(!selection.inline_decode(4,0,36));
    assert(!selection.inline_decode(0,9,36));
    assert(selection.inline_decode(4,9,36));
    assert(!selection.inline_decode(4,9,35));
    assert(!selection.inline_decode(4,16,36));
    assert(selection.inline_decode(2,16,36));
    assert(selection.inline_decode(4,16,64));
    selection.decode_profile.sms=36;
    selection.decode_profile.blocks_per_sm=2;
    assert(selection.inline_decode(4,16,36));
    assert(selection.inline_decode(4,18,36));
    assert(!selection.inline_decode(4,19,36));
    assert(!selection.inline_decode(4,16,35));
    assert(!selection.inline_decode(1u<<30,16,36));
    selection.group=2;
    selection.min_tokens=4;
    assert(selection.inline_decode(3,16,36));
    assert(!selection.inline_decode(4,16,36));
    assert(selection.inline_decode(3,16,64));
    assert(!selection.inline_decode(4,16,64));
    assert(AttentionPlan::grouping(16,0)==1);
    assert(AttentionPlan::grouping(3,2)==1);
    assert(AttentionPlan::grouping(10,2)==1);
    assert(AttentionPlan::grouping(16,8)==2);
    assert(AttentionPlan::grouping(9,3)==3);
    assert(AttentionPlan::grouping(32,8)==4);
    verify<64,12>();
    verify<64,16>();
    verify<64,16,8>();
    verify<64,16,6>();
    verify<128,16>();
    verify<128,16,16>();
    verify<128,16,6>();
    verify<128,16,8>();
    verify<128,16,2>();
}
