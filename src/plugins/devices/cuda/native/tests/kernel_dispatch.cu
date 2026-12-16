// Real stream events, synthetic relative costs. No model or BLAS dependency.
#include <muxrt/kernel_pair_tuning.cuh>
#include <muxrt/kernel_timing_file.hpp>
#include <cassert>
#include <fstream>
#include <limits>
#include <cstdio>

static void check(cudaError_t status) {
    if (status!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

__global__ void write_value(unsigned* dst,unsigned delay) {
    const auto start=clock64();
    while (clock64()-start<delay) {}
    *dst=17;
}

int main() {
    using namespace muxrt::cuda;
    cudaStream_t stream;
    check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    unsigned* output;
    check(cudaMalloc(&output,sizeof(unsigned)));
    KernelTuning<2,1,3> plan;
    std::array<KernelOption,3> options{{{0},{64},{128}}};
    auto launch=[&](unsigned v) {
        write_value<<<1,1,0,stream>>>(output,(2-v)*2000000);
    };
    auto finish=[&]() {
        check(cudaStreamSynchronize(stream));
        plan.finish();
    };
    auto selected=[&](unsigned bucket,size_t bytes) {
        return plan.select(0,bucket,options,bytes);
    };

    assert(selected(0,128)==0);
    plan.begin();
    for (unsigned j=0;j<9;++j) {
        assert(plan.try_run(0,0,options,128,[&](unsigned v){
            assert(v==j%3);
            launch(v);
        },stream));
        // A temporary reduction cannot complete or pollute this comparison.
        assert(plan.try_run(0,0,options,64,[&](unsigned v){
            assert(v<2);
            launch(v);
        },stream));
    }
    finish();
    assert(selected(0,128)==2 && selected(0,127)==1 && selected(0,63)==0);
    assert(selected(1,128)==0);
    options[2].eligible=false;
    assert(selected(0,128)==1);
    plan.begin();
    assert(plan.try_run(0,0,options,128,[](unsigned v){assert(v==1);},stream));
    options[0].eligible=false;
    assert(!selected(0,63));
    assert(!plan.try_run(0,0,options,63,[](unsigned){assert(false);},stream));
    finish();

    // The other shape can train with a hole in its candidate list.
    options[0].eligible=true;
    options[1].eligible=false;
    options[2].eligible=true;
    plan.begin();
    for (unsigned j=0;j<6;++j)
        assert(plan.try_run(0,1,options,128,[&](unsigned v){
            assert(v==2*(j%2));
            launch(v);
        },stream));
    finish();
    assert(selected(1,128)==2);
    options[1].eligible=true;
    plan.begin();
    for (unsigned j=0;j<8;++j)
        assert(plan.try_run(0,1,options,128,[&](unsigned v){
            assert(v==2-j%3);
            launch(v);
        },stream));
    finish();
    assert(selected(1,64)==0); // No publication after eight of nine samples.
    assert(selected(0,64)==1);

    // One projection per step: keep timing across completed turns only.
    KernelTuning<2,1,3> sparse;
    auto step=[&](unsigned bucket,size_t bytes,unsigned expected,bool commit=true) {
        sparse.begin();
        assert(sparse.try_run(0,bucket,options,bytes,[&](unsigned v){
            assert(v==expected);
            launch(v);
        },stream));
        check(cudaStreamSynchronize(stream));
        if (commit) sparse.finish_incremental();
    };
    step(0,128,0);
    step(0,0,0); // one eligible implementation interrupts a comparison
    step(0,128,0);
    step(1,128,0); // different bucket
    step(1,64,0);  // smaller eligible set
    options[1].eligible=false;
    step(1,128,0); // same cardinality, different IDs
    step(1,128,2,false); // abandoned before finish
    step(1,128,0);
    options[1].eligible=true;
    for (unsigned j=0;j<9;++j) {
        assert(sparse.select(0,1,options,128)==0);
        step(1,128,j%3);
        for (unsigned idle=0;idle<64;++idle) {
            sparse.begin();
            sparse.finish_incremental();
        }
    }
    assert(sparse.select(0,1,options,128)==2);
    assert(sparse.select(0,1,options,64)==1);
    assert(sparse.select(0,0,options,128)==0);

    // Interleaved input shapes must each finish calibration. Each
    // visit contributes one launch, with different grants and winners.
    KernelTuning<2,1,3> alternating;
    for (unsigned round=0;round<9;++round) {
        for (unsigned bucket=0;bucket<2;++bucket) {
            alternating.begin();
            const auto grant=bucket ? 128 : 64;
            assert(alternating.try_run(0,bucket,options,grant,[&](unsigned v) {
                if (round<3*(bucket+2)) assert(v==round%(bucket+2));
                else assert(v==1);
                launch(v);
            },stream));
            check(cudaStreamSynchronize(stream));
            alternating.finish_incremental();
            const auto winner=round+1<3*(bucket+2) ? 0 : bucket+1;
            assert(alternating.select(0,bucket,options,grant)==winner);
            if (round<5) assert(alternating.snapshot().empty());
        }
    }

    // A partial turn may contain several layers. Abandoning the next
    // turn consumes just that bucket. Nonincremental finish clears both.
    KernelTuning<2,1,3> mixed;
    auto visit=[&](unsigned bucket,unsigned first,unsigned count,bool commit=true) {
        mixed.begin();
        for (unsigned j=0;j<count;++j) {
            assert(mixed.try_run(0,bucket,options,128,[&](unsigned v) {
                assert(v==(first+j)%3);
                launch(v);
            },stream));
        }
        check(cudaStreamSynchronize(stream));
        if (commit) mixed.finish_incremental();
    };
    visit(0,0,2);
    visit(1,0,4);
    visit(0,2,1,false);
    visit(1,4,5);
    assert(mixed.select(0,1,options,128)==2);
    visit(0,0,2);
    mixed.begin();
    mixed.finish();
    visit(0,0,9);
    assert(mixed.select(0,0,options,128)==2);

    // Only completed comparisons survive a worker restart. A new grant
    // and new eligibility flags must still constrain the restored winner.
    using Table=decltype(sparse);
    auto rows=sparse.snapshot();
    assert(rows.size()==2 && rows[1].reverse==1);
    Table restored;
    auto bad=rows;
    bad[0]=rows[1];
    bad[1].ms[0]=std::numeric_limits<float>::quiet_NaN();
    assert(!restored.restore(bad) && restored.snapshot().empty());
    bad[1]=rows[1];
    bad[1].reuse=65;
    assert(!restored.restore(bad));
    bad[1].reuse=64;
    assert(restored.restore(bad));
    restored.begin();
    assert(!restored.restore(rows));
    assert(restored.try_run(0,1,options,128,[&](unsigned v){
        assert(v==2); // refresh starts in the opposite order
        launch(v);
    },stream));
    check(cudaStreamSynchronize(stream));
    restored.finish_incremental();
    assert(restored.snapshot()[1].reuse==64);

    // An unseen exact shape can bypass a numerical probe when the
    // primary wins. Reuse must still expire once per turn, not per layer.
    // A cached two-way decision cannot suppress a newly eligible tile.
    Table partial;
    auto subset=rows;
    subset[1].ms={1.f,2.f,-1.f};
    assert(partial.restore(subset));
    Table::Options eligible{};
    eligible[2].eligible=false;
    partial.begin();
    assert(partial.reuse_primary(0,1,eligible));
    eligible[2].eligible=true;
    assert(!partial.reuse_primary(0,1,eligible));
    eligible[0].eligible=false;
    eligible[1].eligible=false;
    eligible[2].eligible=false;
    assert(!partial.prefers_primary(0,1,eligible));
    partial.finish();

    Table primary;
    auto seeded=rows;
    seeded[1].ms={1.f,2.f,3.f};
    assert(primary.restore(seeded));
    for (unsigned turn=0;turn<64;++turn) {
        primary.begin();
        for (unsigned layer=0;layer<8;++layer) assert(primary.reuse_primary(0,1));
        primary.finish();
    }
    primary.begin();
    assert(!primary.reuse_primary(0,1));

    char root[]="/tmp/muxrt-timing-XXXXXX";
    assert(mkdtemp(root));
    {
        Table t;
        KernelTimingFile<Table> cache;
        cache.attach(t,root,"device-a/v1");
        assert(!cache.restored() && t.restore(rows));
    }
    auto path=std::filesystem::directory_iterator(std::filesystem::path(root)/"kernel-timings")->path();
    {
        Table t;
        KernelTimingFile<Table> cache;
        cache.attach(t,root,"device-a/v1");
        assert(cache.restored());
        assert(t.select(0,1,options,128)==2 && t.select(0,1,options,64)==1);
        options[2].eligible=false;
        assert(t.select(0,1,options,128)==1);
        options[2].eligible=true;
        t.begin();
        assert(t.try_run(0,1,options,128,[&](unsigned v){ assert(v==2); launch(v); },stream));
        check(cudaStreamSynchronize(stream));
        t.finish();
    }
    {
        Table t;
        KernelTimingFile<Table> cache;
        cache.attach(t,root,"device-b/v1");
        assert(!cache.restored() && t.snapshot().empty());
    }
    {
        Table t;
        KernelTimingFile<Table> cache;
        cache.attach(t,root,"device-a/v1");
        assert(cache.restored() && t.snapshot()[1].reuse==1);
    }
    for (bool truncate:{false,true}) {
        if (truncate) std::filesystem::resize_file(path,7);
        else {
            std::fstream f(path,std::ios::binary|std::ios::in|std::ios::out);
            int c=f.get();
            f.seekp(0);
            f.put(char(c^1));
        }
        Table t;
        KernelTimingFile<Table> cache;
        cache.attach(t,root,"device-a/v1");
        assert(!cache.restored() && t.snapshot().empty());
    }
    std::filesystem::remove_all(root);

    // Query the cached order during capture without recording timing events.
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    check(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
    const auto winner=selected(0,64);
    assert(winner==1);
    launch(*winner);
    check(cudaStreamEndCapture(stream,&graph));
    check(cudaGraphInstantiate(&exec,graph,0));
    check(cudaMemsetAsync(output,0,sizeof(unsigned),stream));
    check(cudaGraphLaunch(exec,stream));
    check(cudaStreamSynchronize(stream));
    unsigned value;
    check(cudaMemcpy(&value,output,sizeof(value),cudaMemcpyDeviceToHost));
    assert(value==17);
    check(cudaGraphExecDestroy(exec));
    check(cudaGraphDestroy(graph));
    check(cudaFree(output));
    check(cudaStreamDestroy(stream));
    puts("workspace, shape, partial timing and capture checks passed");
}
