// Standalone GPU regression for large-vocabulary greedy generation.
#define main graph_worker_main
#include "../../../extensions/graph-cuda/worker.cu"
#undef main

int main() {
    using namespace graph;
    constexpr int n=151937;
    B* logits;
    int* out;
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
    logits[n-2]=B(-INFINITY);
    argmax_token<<<1,1024>>>(logits,n,out,511);
    check(cudaDeviceSynchronize());
    for (int i=0;i<511;++i) require(out[i]==0,"stale prompt slot");
    require(out[511]==-1,"invalid lane");
    argmax_token<<<1,32>>>(logits,31,out,0);
    check(cudaDeviceSynchronize());
    require(out[0]==0,"small vocabulary tie");
    check(cudaFree(out));
    check(cudaFree(logits));
}
