// Each block evaluates a query head in groups of 32 causal positions.
// Retain the 8 x 32 dot reduction and the sequential FP32 softmax update.
template<class T> __global__ void span_attention(const B* query,const float* raw,const T* keys,const T* values,
                                                int length,B* out) {
    const int i=threadIdx.x,head=blockIdx.x,kv=(head/8)*256;
    length+=blockIdx.y;
    query+=blockIdx.y*4096+head*256;
    raw+=blockIdx.y*8192+head*512;
    out+=blockIdx.y*4096+head*256;
    const int lane=i%32,warp=i/32;
    float q[8];
    #pragma unroll
    for(int j=0;j<8;++j) q[j]=float(query[j*32+lane]);
    __shared__ float scores[32];
    float peak=-CUDART_INF_F,den=0,acc[4]={};
    for(int t=0;t<length;t+=32) {
        int count=min(32,length-t);
        #pragma unroll
        for(int r=0;r<32;r+=2) {
            if(r+warp>=count) break;
            float score=0;
            #pragma unroll
            for(int j=0;j<8;++j) {
                float part=q[j]*float(keys[(t+r+warp)*512+kv+j*32+lane]);
                for(int d=16;d;d/=2) part+=__shfl_down_sync(0xffffffff,part,d);
                score+=part;
            }
            if (!lane) scores[r+warp]=score/16.f;
        }
        __syncthreads();
        #pragma unroll 8
        for(int j=0;j<count;++j) {
            float s=scores[j],next=fmaxf(peak,s),a=expf(peak-next),b=expf(s-next);
            #pragma unroll
            for(int part=0;part<4;++part) acc[part]=acc[part]*a+b*float(values[(t+j)*512+kv+4*i+part]);
            den=den*a+b;
            peak=next;
        }
        __syncthreads();
    }
    #pragma unroll
    for(int j=0;j<4;++j) {
        float gate=round_bf(sigmoid(round_bf(raw[256+i*4+j])));
        out[i*4+j]=__float2bfloat16(round_bf(acc[j]/den)*gate);
    }
}
