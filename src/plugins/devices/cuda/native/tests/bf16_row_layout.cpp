#include <muxrt/bf16_row_layout.hpp>
#include <sstream>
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
        RowLayout wide(768,lanes);
        // More than one 4 MiB read, with a spill in the final group.
        std::vector<uint16_t> src(2732*768,0x3c00);
        src.back()=0;
        size_t bytes=src.size()*sizeof(uint16_t);
        std::string raw(reinterpret_cast<const char*>(src.data()),bytes);
        std::istringstream input(raw+"!");
        assert(wide.packed_bytes(input,0)==0);
        invalid([&] { wide.packed_bytes(input,bytes-2); });
        assert(wide.packed_bytes(input,bytes)==wide.packed_bytes(src.data(),bytes));
        assert(input.get()=='!');
        std::istringstream truncated(raw.substr(0,bytes-2));
        bool rejected=false;
        try { wide.packed_bytes(truncated,bytes); }
        catch(const std::runtime_error&) { rejected=true; }
        assert(rejected);
    }
    data[255]=0xffff;
    assert(RowLayout(256,32).packed_bytes(data.data(),512)==516);
}
