// Every lane contributes up to eight terms. Pairwise reduction keeps the
// summation depth logarithmic, including across the eight warps.
template<int Items,bool Add=false>
__global__ void short_norm(B* x,const B* w,B* y,int n,float eps,const B* add=nullptr) {
    static_assert(Items==8);
    __shared__ float partial[8];
    int lane=threadIdx.x;
    x+=blockIdx.x*n;
    y+=blockIdx.x*n;
    float values[Items]={},weights[Items]={},squares[Items]={};
    #pragma unroll
    for(int t=0;t<Items;++t) {
        int i=lane+t*256;
        if(i<n) {
            B item=x[i];
            if constexpr(Add) {
                item=B(float(item)+float(add[blockIdx.x*n+i]));
                x[i]=item;
            }
            values[t]=float(item);
            weights[t]=1.f+float(w[i]);
            squares[t]=values[t]*values[t];
        }
    }
    #pragma unroll
    for(int half=Items/2;half;half/=2)
        for(int j=0;j<half;++j) squares[j]+=squares[j+half];
    float ss=sum(squares[0]);
    if(lane%32==0) partial[lane/32]=ss;
    __syncthreads();
    ss=partial[lane%8];
    #pragma unroll
    for(int j=4;j;j/=2) ss+=__shfl_xor_sync(0xffffffff,ss,j);
    float inv=rsqrtf(mean_square(ss,n)+eps);
    #pragma unroll
    for(int t=0;t<Items;++t) {
        int i=lane+t*256;
        if(i<n) y[i]=B(values[t]*inv*weights[t]);
    }
}
