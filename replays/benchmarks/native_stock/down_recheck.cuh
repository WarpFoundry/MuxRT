// Private numerical experiment. Compare only positions on which two
// Tensor Core reductions disagree. Only the compensated FP32 sum can
// enter the candidate. The fixed-point sum goes to the offline verifier.
namespace recheck {
namespace nv=muxrt::cuda::nvfp4;
struct Record {
    long long dot;
    unsigned index,base,tile,corrected;
};

__device__ int twice(unsigned value) {
    constexpr int levels[]={0,1,2,3,4,6,8,12};
    return (value&8 ? -1 : 1)*levels[value&7];
}

__device__ unsigned scale512(unsigned char value) {
    unsigned exponent=value>>3;
    return exponent ? (8+(value&7))<<(exponent-1) : value;
}

__global__ void compare(nv::Weight w,const unsigned char* input,unsigned n,B* out,const B* tile,
                        Record* records,unsigned* count,unsigned capacity,bool patch) {
    constexpr unsigned h=2560,k=9728,groups=k/16;
    unsigned i=blockIdx.x*256+threadIdx.x;
    unsigned a=__bfloat16_as_ushort(out[i]),b=__bfloat16_as_ushort(tile[i]);
    if (a==b) return;
    unsigned slot=atomicAdd(count,1u);
    if (slot>=capacity) return;
    unsigned row=i/h,col=i%h;
    long long exact=0;
    float sum=0,err=0;
    for (unsigned g=0;g<groups;++g) {
        unsigned char sa=input[n*k/2+nv::scale_slot(row,g,groups)];
        unsigned char sb=w.scales[nv::scale_slot(col,g,groups)];
        if (sa>=127 || sb>=127) {
            atomicExch(count+1,1u);
            return;
        }
        int dot=0;
        #pragma unroll
        for (int j=0;j<8;++j) {
            unsigned x=input[row*k/2+g*8+j],y=w.codes[col*k/2+g*8+j];
            dot+=twice(x)*twice(y)+twice(x>>4)*twice(y>>4);
        }
        unsigned sx=scale512(sa),sy=scale512(sb);
        exact+=static_cast<long long>(dot)*sx*sy;
        // At most 2304 * 15 * 15 significant integer units per group.
        float term=(float(dot)*float(sx))*float(sy);
        float total=__fadd_rn(sum,term);
        float z=__fsub_rn(total,sum);
        err+=__fadd_rn(__fsub_rn(sum,__fsub_rn(total,z)),__fsub_rn(term,z));
        sum=total;
    }
    float scaled=w.alpha*0x1p-20f;
    float value=__fmul_rn(sum,scaled);
    float low=__fmaf_rn(err,scaled,__fmaf_rn(sum,scaled,-value));
    // Break a BF16 midpoint tie in the direction of the retained error.
    float result=__fadd_rn(value,low);
    if ((__float_as_uint(result)&65535u)==32768u) {
        float delta=__fadd_rn(__fsub_rn(value,result),low);
        if (delta!=0) result=nextafterf(result,delta>0 ? CUDART_INF_F : -CUDART_INF_F);
    }
    B corrected=B(result);
    records[slot]={exact,i,a,b,__bfloat16_as_ushort(corrected)};
    if (patch) out[i]=corrected;
}

inline void run(unsigned layer,unsigned n,nv::Gemm& gemm,const nv::Weight& w,B* scratch,B* out,bool patch) {
    constexpr unsigned capacity=8192,h=2560,k=9728;
    auto codes=reinterpret_cast<unsigned char*>(scratch);
    auto scales=codes+n*k/2;
    B* tile;
    check(cudaMalloc(&tile,n*h*sizeof(B)+capacity*sizeof(Record)+2*sizeof(unsigned)));
    auto records=reinterpret_cast<Record*>(tile+n*h);
    auto count=reinterpret_cast<unsigned*>(records+capacity);
    check(cudaMemsetAsync(count,0,2*sizeof(unsigned)));
    for(unsigned i=0;i<n;i+=128)
        gemm.multiply(w,tile+i*h,h,k,n-i>128 ? 128 : n-i,codes+i*k/2,scales+i*k/16,true);
    compare<<<n*h/256,256>>>(w,codes,n,out,tile,records,count,capacity,patch);
    unsigned meta[2];
    check(cudaMemcpy(meta,count,sizeof(meta),cudaMemcpyDeviceToHost));
    require(meta[0]<=capacity && !meta[1],"invalid sparse down comparison");
    std::vector<Record> host(meta[0]);
    if(meta[0]) check(cudaMemcpy(host.data(),records,host.size()*sizeof(Record),cudaMemcpyDeviceToHost));
    check(cudaFree(tile));
    unsigned alpha;
    memcpy(&alpha,&w.alpha,4);
    std::ofstream log(std::getenv("MUXRT_SITE_LOG"),std::ios::app);
    log<<layer<<" "<<alpha;
    for(auto r:host) log<<" "<<r.index<<" "<<r.dot<<" "<<r.base<<" "<<r.tile<<" "<<r.corrected;
    log<<"\n";
    require(bool(log),"failed to write sparse projection results");
}
} // namespace recheck
