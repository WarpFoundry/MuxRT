#include <muxrt/nvfp4.cuh>

// Compare both lane widths at the same BF16 boundary as fused RMSNorm.
extern "C" int pack_rows(const __nv_bfloat16* src, unsigned char* dst, unsigned rows,
                         unsigned cols, float global, unsigned width, int gated) {
    using muxrt::cuda::nvfp4::pack;
    const unsigned count=rows*cols;
    if (count%1024 || cols%64) return -1;
    if (gated && width==4)
        pack<true,4><<<count/512,128>>>(src,dst,dst+count/2,rows,cols/16,global);
    else if (gated && width==8)
        pack<true,8><<<count/1024,128>>>(src,dst,dst+count/2,rows,cols/16,global);
    else if (width==4)
        pack<false,4><<<count/512,128>>>(src,dst,dst+count/2,rows,cols/16,global);
    else if (width==8)
        pack<false,8><<<count/1024,128>>>(src,dst,dst+count/2,rows,cols/16,global);
    else return -1;
    return cudaDeviceSynchronize();
}
