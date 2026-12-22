#pragma once
#include <cstddef>
namespace hybrid {
namespace chunk {
// qkv is free after convolution. The output buffer is free until the
// output projection. One record per head per 16 rows occupies 544 BF16
// slots there. Partial grants also reserve session-local history.
constexpr int record_size=544;
inline int padded_rows(int n,int taps,int limit,int key,int value,int hidden,int heads) {
    int rows=(n+15)/16*16;
    if(n<16 || n<taps || rows>limit || key!=128 || value!=key ||
       std::size_t(rows/16)*record_size*heads>std::size_t(n)*hidden) return 0;
    return rows;
}
// The largest complete tile is also the least restrictive scratch test.
// If it cannot run, no smaller or partially filled tile can run either.
inline unsigned alignment(int limit,int taps,int key,int value,int hidden,int heads) {
    int complete=limit/16*16;
    return padded_rows(complete,taps,limit,key,value,hidden,heads) ? 16u : 1u;
}
}}
