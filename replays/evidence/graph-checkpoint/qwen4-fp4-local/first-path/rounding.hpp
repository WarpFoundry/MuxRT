#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <vector>

static float decode(uint16_t bits) {
    uint32_t word=uint32_t(bits)<<16;
    float x;
    std::memcpy(&x,&word,4);
    if(!std::isfinite(x)) throw std::runtime_error("nonfinite input");
    return x;
}
static float bf(float x) {
    uint32_t word;
    std::memcpy(&word,&x,4);
    return decode((word+0x7fff+((word>>16)&1))>>16);
}
