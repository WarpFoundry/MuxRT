// Included inside the private segment namespace. Never write to the live output.
inline void save(const void* data,size_t bytes) {
    static std::ofstream file(std::getenv("MUXRT_ORACLE_FILE"),std::ios::binary);
    std::vector<char> host(bytes);
    check(cudaMemcpy(host.data(),data,bytes,cudaMemcpyDeviceToHost));
    file.write(host.data(),bytes).flush();
    require(bool(file),"failed to write down projection sample");
}

__global__ void activate_last(const B* src,B* dst) {
    unsigned i=blockIdx.x*256+threadIdx.x;
    float a=float(src[i]);
    dst[i]=B(__fdividef(a,1.f+expf(-a))*float(src[K+i]));
}

inline void before(const B* src,unsigned n) {
    require(buffer && n,"missing activation");
    activate_last<<<K/256,256>>>(src+(n-1)*2*K,reinterpret_cast<B*>(buffer));
    save(buffer,K*sizeof(B));
}

__global__ void linearize(const unsigned char* scales,unsigned row,unsigned char* dst) {
    unsigned i=threadIdx.x;
    dst[i]=scales[nv::scale_slot(row,i,K/16)];
}

inline void observe(nv::Gemm& gemm,nv::Weight w,unsigned char* packed,B* out,unsigned n) {
    save(out+(n-1)*H,H*sizeof(B));
    save(packed+(n-1)*K/2,K/2);
    linearize<<<1,K/16>>>(packed+n*K/2,n-1,buffer);
    save(buffer,K/16);
    for (unsigned count : {1u,2u,4u}) {
        parts=count;
        project(gemm,w,packed,out,n);
    }
}
