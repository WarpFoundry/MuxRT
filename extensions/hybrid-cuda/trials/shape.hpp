#pragma once
#include <cstddef>
namespace hybrid {
namespace chunk {
// qkv is free after convolution. The output buffer is free until the
// output projection. One record per head per 16 rows occupies 544 BF16
// slots there. Partial grants also reserve session-local history.
constexpr int record_size=544;
// A portable package can carry multiple device images. Select the validated
// scan only after the worker has bound its device and projection backend.
constexpr bool aligned_device(int major,int minor,bool full_reduction) {
    return major==12 && minor==0 && full_reduction;
}
inline int padded_rows(int n,int taps,int limit,int key,int value,int hidden,int heads) {
    int rows=(n+15)/16*16;
    if(n<16 || n<taps || rows>limit || key!=128 || value!=key ||
       std::size_t(rows/16)*record_size*heads>std::size_t(n)*hidden) return 0;
    return rows;
}
inline int grant_rows(int window,int n,int taps,int limit,int key,int value,int hidden,int heads) {
#ifndef MUXRT_TRIAL_PREFILL
    if(window%16) return 0;
#endif
    return padded_rows(window,taps,limit,key,value,hidden,heads) ? (n+15)/16*16 : 0;
}
// The largest complete tile is also the least restrictive scratch test.
// If it cannot run, no smaller or partially filled tile can run either.
inline unsigned alignment(int limit,int taps,int key,int value,int hidden,int heads) {
    int complete=limit/16*16;
    return padded_rows(complete,taps,limit,key,value,hidden,heads) ? 16u : 1u;
}
}}
