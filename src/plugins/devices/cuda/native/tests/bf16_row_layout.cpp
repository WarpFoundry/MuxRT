#include <muxrt/bf16_row_layout.hpp>
#include <cassert>
#include <vector>

using muxrt::cuda::bf16_rows::RowLayout;

template<class Call>
void invalid(Call run) {
    try { run(); }
    catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("invalid row layout accepted");
}

int main() {
    invalid([] { RowLayout(0,16); });
    invalid([] { RowLayout(256,0); });
    invalid([] { RowLayout(256,8); });
    invalid([] { RowLayout(128,32); });
    invalid([] { RowLayout(257,16); });
    // 16 lanes join two adjacent rows at a shared column. At 32
    // lanes each row stands alone. Absolute magnitudes ignore signs.
    std::vector<uint16_t> data(4*256,0x8000);
    std::fill(data.begin()+256,data.begin()+512,2047);
    std::fill(data.begin()+768,data.end(),2048);
    for (unsigned lanes:{16,32}) {
        RowLayout layout(256,lanes);
        auto group=layout.group_bytes();
        assert(group==(lanes==16 ? 1024 : 512));
        assert(layout.packed_bytes(nullptr,0)==0);
        invalid([&] { layout.packed_bytes(nullptr,group); });
        invalid([&] { layout.packed_bytes(data.data(),group-1); });
        const auto expected=4*388+(lanes==16 ? 2*128 : 0);
        assert(layout.packed_bytes(data.data(),2048)==size_t(expected));
        size_t chunks=0;
        for (size_t i=0;i<data.size();i+=group/2)
            chunks+=layout.packed_bytes(data.data()+i,group);
        assert(chunks==size_t(expected));
    }
    data[255]=0xffff;
    assert(RowLayout(256,32).packed_bytes(data.data(),512)==516);
}
