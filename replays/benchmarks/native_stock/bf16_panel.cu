// Exercise restored projections independently of the optional CUTLASS build.
#include "bf16_fixture.cuh"
#include <muxrt/bf16_panel.cuh>
#include <cassert>
#include <cstdio>
#include <vector>

using Plan=muxrt::cuda::Bf16PanelPlan<1>;
namespace rows=muxrt::cuda::bf16_rows;

// Include exception tiles in every panel, with ordinary tiles between them.
__global__ void spills(B* w) {
    w[(blockIdx.x*blockDim.x+threadIdx.x)*4096]=B(0.f);
}

template<unsigned m,unsigned k,unsigned lanes>
void verify() {
    constexpr unsigned tiles=m*k/256,limit=4096,capacity=m*limit;
    int cache,sms;
    check(cudaDeviceGetAttribute(&sms,cudaDevAttrMultiProcessorCount,0));
    check(cudaDeviceGetAttribute(&cache,cudaDevAttrL2CacheSize,0));
    if (!Plan::panel_rows(m,k,cache)) {
        printf("%u x %u fits half of L2 or has no eligible panel\n",m,k);
        return;
    }
    auto w=alloc<B>(m*k),scratch=alloc<B>(m*k+2),x=alloc<B>(limit*k);
    auto ref=alloc<B>(limit*m),out=alloc<B>(capacity+2);
    auto packed=alloc<unsigned>(tiles*129),used=alloc<unsigned>(1),errors=alloc<unsigned>(1);
    init<<<tiles,256>>>(w,71);
    spills<<<m*k/4096/128,128>>>(w);
    check(cudaMemset(used,0,4));
    rows::encode_standalone<lanes><<<tiles/4,128>>>(w,packed,tiles,k,used,tiles);
    unsigned count;
    check(cudaMemcpy(&count,used,4,cudaMemcpyDeviceToHost));
    assert(count && count<tiles);
    // The driver-free inspector must predict the encoder's exact charge.
    std::vector<uint16_t> host(m*k);
    check(cudaMemcpy(host.data(),w,m*k*sizeof(B),cudaMemcpyDeviceToHost));
    rows::RowLayout layout(k,lanes);
    assert(layout.packed_bytes(host.data(),m*k*sizeof(B))==size_t(tiles)*388+count*128);
    muxrt::cuda::Bf16Gemm gemm;
    gemm.prepare(nullptr,true);
    Plan plan;
    plan.prepare(0,capacity);
    assert(!plan.try_product<lanes>(gemm,packed,scratch,x,out,m,k,limit+1));
    check(cudaMemset(errors,0,4));
    const unsigned panel=Plan::panel_rows(m,k,cache);
    // Check the streaming loads directly. A policy fallback must not
    // hide a corrupt spill, wrong panel offset or overrun.
    const unsigned elements=panel*k;
    check(cudaMemsetAsync(scratch+elements,0xff,4));
    for (unsigned row=0;row<m;row+=panel) {
        check(cudaMemsetAsync(scratch,0xff,elements*sizeof(B)));
        rows::materialize<lanes,true><<<elements/1024,128>>>(packed,scratch,tiles,k,row*k/256);
        compare<<<elements/256,256>>>(scratch,w+row*k,errors);
        unsigned guard;
        check(cudaMemcpy(&guard,scratch+elements,4,cudaMemcpyDeviceToHost));
        assert(guard==~0u);
    }
#ifdef MUXRT_SHORT_BF16
    // Exercise graph replay independently of which candidate wins.
    // Keep addresses stable, change packed sources, then move the
    // scratch and output. Every loan has an immediate guard word.
    {
        muxrt::cuda::bf16_panel_detail::Pipeline pipeline;
        auto second=alloc<unsigned>(tiles*129);
        init<<<tiles,256>>>(scratch,1023);
        check(cudaMemsetAsync(used,0,4));
        rows::encode_standalone<lanes><<<tiles/4,128>>>(scratch,second,tiles,k,used,tiles);
        for (unsigned n:{263u,320u}) {
            init<<<n*k/256,256>>>(x,n);
            constexpr unsigned width=384;
            const size_t space=size_t(2)*width*k+sizeof(void*)/sizeof(B);
            for (unsigned j=0;j<8;++j) {
                auto input=j%2 ? second : packed;
                auto dst=out+(j/4)*n*m;
                auto tmp=scratch+(j/4)*256;
                rows::materialize<lanes><<<tiles/4,128>>>(input,scratch,tiles,k);
                gemm.product(scratch,x,ref,m,k,n);
                check(cudaMemsetAsync(tmp,0xff,(space+2)*sizeof(B)));
                pipeline.run<lanes>(input,tmp,x,dst,m,k,n,width);
                compare<<<n*m/256,256>>>(dst,ref,errors);
                unsigned guard;
                check(cudaMemcpy(&guard,tmp+space,4,cudaMemcpyDeviceToHost));
                assert(guard==~0u);
            }
        }
        check(cudaFree(second));
    }
#endif
    // A failed scratch check must not consume the plan's only shape slot.
    assert(!plan.try_product<lanes>(gemm,packed,scratch,x,out,m*2,k,128,size_t(m)*k*sizeof(B)));
    check(cudaMemsetAsync(scratch+m*k,0xff,4));
    auto test=[&](unsigned n) {
        const unsigned end=n<=512 ? 2*n*m+2 : n*m;
        if(n>512 && (m/panel<4 || panel%512 || size_t(panel/2)*(k+n)+2>size_t(m)*k)) {
            assert(!plan.try_product<lanes>(gemm,packed,scratch,x,out,m,k,n));
            return;
        }
        plan.begin();
        const unsigned wave=Plan::wave_rows(m,n,panel,sms);
        const size_t partial=size_t(n>512 ? panel/2 : wave ? wave : panel)*k;
        const size_t bytes=partial*sizeof(B);
        // A fresh shape still needs the full reference comparison.
        assert(!plan.try_product<lanes>(gemm,packed,scratch,x,out,m,k,n,bytes));
        check(cudaMemsetAsync(out+end,0xff,4));
        for(unsigned layer=0;layer<(n<=512 ? 5 : 8);++layer) {
            init<<<n*k/256,256>>>(x,9213+layer*1337+n);
            gemm.product(w,x,ref,m,k,n);
            if(!plan.try_product<lanes>(gemm,packed,scratch,x,out,m,k,n))
                throw std::runtime_error("unexpected panel fallback");
            compare<<<n*m/256,256>>>(out,ref,errors);
        }
        unsigned guard;
        if (n==128 || n==263 || n==320 || n==1024) {
            check(cudaMemsetAsync(scratch+partial,0xff,4));
            assert(!plan.try_product<lanes>(gemm,packed,scratch,x,out,m,k,n,bytes-1));
            for (unsigned j=0;j<6;++j) {
                assert(plan.try_product<lanes>(gemm,packed,scratch,x,out,m,k,n,bytes));
                compare<<<n*m/256,256>>>(out,ref,errors);
            }
            check(cudaMemcpy(&guard,scratch+partial,4,cudaMemcpyDeviceToHost));
            assert(guard==~0u);
        }
        check(cudaMemcpy(&guard,out+end,4,cudaMemcpyDeviceToHost));
        assert(guard==~0u);
        check(cudaMemcpy(&guard,scratch+m*k,4,cudaMemcpyDeviceToHost));
        assert(guard==~0u);
        plan.finish();
    };
    for(unsigned n=2;n<=512;++n) test(n);
    for(unsigned n:{513u,544u,545u,582u,768u,1024u,1062u,1542u,2048u,3084u,4096u}) test(n);
    Plan small;
    small.prepare(0,513*m-1);
    assert(!small.try_product<lanes>(gemm,packed,scratch,x,out,m,k,513));
    unsigned diff;
    check(cudaMemcpy(&diff,errors,4,cudaMemcpyDeviceToHost));
    if(diff) throw std::runtime_error("panel BF16 mismatch");
    printf("%u x %u: widths 2-512 and selected long widths through %u checked with intact guards\n",m,k,limit);
    for(auto p:{w,scratch,x,ref,out}) check(cudaFree(p));
    for(auto p:{packed,used,errors}) check(cudaFree(p));
}

// A bad candidate must leave the original strided result untouched.
void verify_restore() {
    namespace detail=muxrt::cuda::bf16_panel_detail;
    constexpr unsigned stride=1024,n=513,offset=256,columns=512;
    auto out=alloc<B>(stride*n),ref=alloc<B>(stride*n),saved=alloc<B>(columns*n);
    auto flag=alloc<unsigned>(1);
    init<<<stride*n/256,256>>>(out,77);
    check(cudaMemcpy(ref,out,stride*n*sizeof(B),cudaMemcpyDeviceToDevice));
    check(cudaMemsetAsync(flag,0,4));
    const dim3 grid(columns/256,n);
    detail::reference_panel<false><<<grid,256>>>(out+offset,stride,saved,flag);
    check(cudaMemsetAsync(out+offset+stride*(n-1)+columns-1,0xff,sizeof(B)));
    detail::reference_panel<true><<<grid,256>>>(out+offset,stride,saved,flag);
    unsigned value;
    check(cudaMemcpy(&value,flag,4,cudaMemcpyDeviceToHost));
    assert(value==1);
    check(cudaMemsetAsync(flag,0,4));
    compare<<<stride*n/256,256>>>(out,ref,flag);
    check(cudaMemcpy(&value,flag,4,cudaMemcpyDeviceToHost));
    assert(!value);
    for(auto ptr:{out,ref,saved}) check(cudaFree(ptr));
    check(cudaFree(flag));
}

#ifdef MUXRT_SHORT_BF16
// Inspect what CUTLASS actually launches. Checking only the arithmetic
// in wave_rows would miss a transposed threadblock shape.
void verify_grid() {
    using namespace muxrt::cuda;
    auto w=alloc<B>(4096*256),x=alloc<B>(512*256),out=alloc<B>(512*4096);
    for (unsigned n:{129u,257u,263u,288u,289u,320u,321u,385u,512u}) {
        const unsigned candidate=Plan::wave_rows(16384,n,4096,36);
        const unsigned m=candidate ? candidate : 4096;
        cudaGraph_t graph;
        check(cudaStreamBeginCapture(cudaStreamPerThread,cudaStreamCaptureModeThreadLocal));
        auto launch=(n-1)%64<32 ? TailPanel::product : SquarePanel::product;
        launch(w,x,out,m,n,256,4096);
        check(cudaStreamEndCapture(cudaStreamPerThread,&graph));
        size_t count=0;
        check(cudaGraphGetNodes(graph,nullptr,&count));
        assert(count==1);
        cudaGraphNode_t node;
        check(cudaGraphGetNodes(graph,&node,&count));
        cudaKernelNodeParams params{};
        check(cudaGraphKernelNodeGetParams(node,&params));
        auto grid=params.gridDim;
        assert(grid.z==1);
        if (candidate) assert(grid.x*grid.y%36==0);
        if (n==263) assert(grid.x==9 && grid.y==24);
        if (n==321) assert(grid.x==11 && grid.y==32);
        check(cudaGraphDestroy(graph));
    }
    for (auto ptr:{w,x,out}) check(cudaFree(ptr));
}
#endif

int main() {
    verify_restore();
    assert(!Plan::wave_rows(16384,263,4096,0));
    assert(!Plan::wave_rows(16384,263,0,36));
    assert(!Plan::wave_rows(6144,263,3072,36));
#ifdef MUXRT_SHORT_BF16
    verify_grid();
    assert(Plan::wave_rows(16384,263,4096,36)==3072);
    assert(Plan::wave_rows(16384,320,4096,36)==2304);
    // 321 tokens require 11 blocks per 128 channels. A full wave on
    // 36 SMs needs at least 4608 rows, beyond this panel's capacity.
    assert(!Plan::wave_rows(16384,321,4096,36));
    for (unsigned units:{1,16,28,36,60,128,192}) for (unsigned n=2;n<=513;++n) {
        const unsigned rows=Plan::wave_rows(16384,n,4096,units);
        const bool tail=(n-1)%64<32;
        const unsigned tokens=tail ? 32 : 64,channels=tail ? 128 : 64;
        unsigned expected=0;
        if (n>=128 && n<=512) for (unsigned r=2048;r<=3072;r+=channels)
            if ((r/channels*((n+tokens-1)/tokens))%units==0) expected=r;
        assert(rows==expected);
        if (!rows) continue;
        assert(n>=128 && n<=512 && rows>=2048 && rows<=3072);
        assert(rows%channels==0 && (rows/channels*((n+tokens-1)/tokens))%units==0);
    }
#else
    assert(!Plan::wave_rows(16384,263,4096,36));
#endif
    constexpr size_t cache=32u<<20;
    assert(!Plan::panel_rows(6144,1024,cache));
    assert(!Plan::panel_rows(16384,2048,0));
    assert(!Plan::panel_rows(4096,2048,cache));
    assert(Plan::panel_rows(6144,2048,cache)==3072);
    assert(Plan::panel_rows(16384,2048,cache)==4096);
    assert(Plan::panel_rows(2048,8192,cache)==1024);
    verify<6144,2048,16>();
    verify<16384,2048,16>();
    verify<2048,8192,32>();
}
