#pragma once
#include <cuda_runtime.h>

namespace muxrt::cuda::bf16_detail {
struct A { unsigned x[4]; };
struct R { unsigned x[2]; };
struct F { float x[4]; };

__device__ inline void dot(F& c,A a,R b) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+f"(c.x[0]),"+f"(c.x[1]),"+f"(c.x[2]),"+f"(c.x[3])
        : "r"(a.x[0]),"r"(a.x[1]),"r"(a.x[2]),"r"(a.x[3]),"r"(b.x[0]),"r"(b.x[1]));
}
} // namespace muxrt::cuda::bf16_detail
