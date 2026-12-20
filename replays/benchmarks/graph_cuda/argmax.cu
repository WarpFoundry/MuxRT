// Standalone GPU regression for large-vocabulary greedy generation.
#define main graph_worker_main
#include "../../../extensions/graph-cuda/worker.cu"
#undef main

int main() {
    using namespace graph;
    constexpr int n=151937;
    B* logits;
    int* out;
    selection::Choice* scratch;
    check(cudaMallocManaged(&scratch,scan_bytes));
    auto split=[&](const B* row,unsigned unused,int expected) {
        selection::argmax<true><<<scan_blocks,scan_threads>>>(row,n,scratch);
        check(cudaGetLastError());
        argmax_token<<<1,partials>>>(row,n,out,unused,scratch);
        check(cudaDeviceSynchronize());
        require(out[unused]==expected,"split reduction");
        for (unsigned i=0;i<unused;++i) require(out[i]==0,"stale split slot");
    };
    check(cudaMallocManaged(&logits,3*n*sizeof(B)));
    check(cudaMallocManaged(&out,513*sizeof(int)));
    for (int i=0;i<3*n;++i) logits[i]=B(-2.f);
    // A later lane in a different warp ties the earliest winning index.
    logits[2047]=logits[2048]=B(3.f);
    logits[2*n-1]=B(4.f);
    logits[2*n+63]=B(NAN);
    argmax_token<<<3,1024>>>(logits,n,out,0);
    check(cudaDeviceSynchronize());
    require(out[0]==2047 && out[1]==n-1 && out[2]==-1,"row reduction");
    split(logits+2*n,0,-1);
    split(logits,511,2047);
    split(logits+n,0,n-1);
    logits[n-2]=B(-INFINITY);
    split(logits,511,-1);
    argmax_token<<<1,1024>>>(logits,n,out,511);
    check(cudaDeviceSynchronize());
    for (int i=0;i<511;++i) require(out[i]==0,"stale prompt slot");
    require(out[511]==-1,"invalid lane");
    argmax_token<<<1,32>>>(logits,31,out,0);
    check(cudaDeviceSynchronize());
    require(out[0]==0,"small vocabulary tie");
    logits[n-2]=B(-2.f);
    logits[2047]=B(-0.f);
    logits[2048]=B(0.f);
    split(logits,0,2047);
    logits[0]=B(INFINITY);
    split(logits,0,-1);
    check(cudaFree(scratch));
    check(cudaFree(out));
    check(cudaFree(logits));
}
