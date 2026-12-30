#include "lookup.hpp"
#include <iostream>
#include <set>

int main(int argc, char** argv) try {
    using namespace mixed_moe;
    if (argc!=3 && argc!=4) throw std::invalid_argument("expected CHECKPOINT LAYOUT [ROWS]");
    const auto text=Json::parse(std::ifstream(fs::path(argv[1])/"config.json")).at("text_config");
    const Layout layout(argv[1],argv[2]);
    const std::string prefix="model.language_model.layers.1.ple.ple_embedding";
    Lookup lookup(layout,prefix,text);
    std::vector<uint32_t> ids;
    for (unsigned i=0; i<512; ++i)
        ids.push_back(i==127 || i==128 || i==255 ? 248044 : (i*32771u+248045u)%248320u);
    const auto initial=lookup.initial();
    const auto all=lookup.gather(initial,ids.data(),ids.size());
    // The request can release its input buffer before the layer consumes
    // the result. Neither discarded work nor a failed read owns the history.
    auto input=ids;
    auto pending=lookup.prepare(initial,input.data(),input.size());
    std::fill(input.begin(),input.end(),248320);
    auto prepared=pending.get();
    if (prepared.indices!=all.indices || prepared.weights!=all.weights ||
        prepared.scales!=all.scales || prepared.next.previous!=all.next.previous)
        throw std::runtime_error("prepared lookup differs from serial lookup");
    // Exercise each lane count, including non-divisible partitions,
    // with real prior history and stop tokens inside the grant.
    auto seed=lookup.gather(initial,ids.data(),2).next;
    for (size_t n : {63,64,97,129,161,193,225,257,509}) {
        auto expected=lookup.gather(seed,ids.data()+2,n);
        auto actual=lookup.prepare(seed,ids.data()+2,n).get();
        if (actual.indices!=expected.indices || actual.weights!=expected.weights ||
            actual.scales!=expected.scales || actual.next.previous!=expected.next.previous)
            throw std::runtime_error("parallel partition differs from serial lookup");
    }
    { auto discarded=lookup.prepare(initial,ids.data(),ids.size()); }
    try {
        lookup.prepare(initial,input.data(),8).get();
        throw std::runtime_error("invalid prepared ID accepted");
    } catch (const std::invalid_argument&) {}
    try {
        lookup.prepare(initial,ids.data(),513);
        throw std::runtime_error("oversized grant accepted");
    } catch (const std::invalid_argument&) {}
    if (initial.previous!=lookup.initial().previous)
        throw std::runtime_error("lookup modified caller history");
    if (argc==4) {
        std::ofstream rows(argv[3],std::ios::binary);
        rows.exceptions(std::ios::badbit|std::ios::failbit);
        rows.write(reinterpret_cast<const char*>(all.weights.data()),all.weights.size());
        rows.write(reinterpret_cast<const char*>(all.scales.data()),all.scales.size());
        rows.close();
    }
    if (all.indices.size()!=8192 || all.weights.size()!=8192*64 || all.scales.size()!=8192*8)
        throw std::runtime_error("unexpected batch size");
    std::set<size_t> parts;
    for (auto id : all.indices) parts.insert(id/1250028);
    if (parts.size()!=128) throw std::runtime_error("incomplete lookup coverage");
    for (size_t width : {1,16,127,128,256}) {
        auto state=initial;
        for (size_t start=0; start<ids.size(); start+=width) {
            auto slice=lookup.gather(state,ids.data()+start,std::min(width,ids.size()-start));
            if (!std::equal(slice.indices.begin(),slice.indices.end(),all.indices.begin()+start*16) ||
                !std::equal(slice.weights.begin(),slice.weights.end(),all.weights.begin()+start*1024) ||
                !std::equal(slice.scales.begin(),slice.scales.end(),all.scales.begin()+start*128))
                throw std::runtime_error("different chunk output");
            state=std::move(slice.next);
        }
        if (state.previous!=all.next.previous) throw std::runtime_error("different history");
    }
    const uint32_t invalid=248320;
    try {
        lookup.gather(initial,&invalid,1);
        throw std::runtime_error("invalid ID accepted");
    } catch (const std::invalid_argument&) {}
    std::cout << Json{{"ids",ids},{"indices",all.indices},{"planes",parts.size()},
        {"packed_bytes",all.weights.size()},{"scale_bytes",all.scales.size()},
        {"global_scale",lookup.global_scale()}} << '\n';
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
