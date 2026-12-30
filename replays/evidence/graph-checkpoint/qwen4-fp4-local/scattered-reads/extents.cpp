// Count adjacent ranges from immutable shard metadata, without reading
// payloads. Only adjacent ranges in a single expert and file can merge.
#include "layout.hpp"
#include <algorithm>
#include <iostream>

int main(int argc,char** argv) try {
    using namespace mixed_moe;
    if (argc!=2) throw std::invalid_argument("expected CHECKPOINT");
    Layout layout(argv[1]);
    size_t bytes=0,spans=0;
    Json histogram=Json::object();
    for (unsigned layer=0;layer<40;++layer) for (unsigned id=0;id<256;++id) {
        const auto prefix="model.language_model.layers."+std::to_string(layer)+
                          ".mlp.experts."+std::to_string(id)+".";
        using Range=std::pair<size_t,size_t>;
        std::map<const Shard*,std::vector<Range>> files;
        for (auto name : {"gate","up","down"}) {
            const auto& matrix=layout.matrix(prefix+name+"_proj.weight");
            for (auto t : {matrix.weight,matrix.blocks}) {
                files[t->source].emplace_back(t->offset,t->bytes);
                bytes+=t->bytes;
            }
        }
        unsigned count=0;
        for (auto& item : files) {
            auto& ranges=item.second;
            std::sort(ranges.begin(),ranges.end());
            size_t next=0;
            bool first=true;
            for (auto [offset,length] : ranges) {
                if (first || offset!=next) ++count;
                first=false;
                next=offset+length;
            }
        }
        auto key=std::to_string(count);
        histogram[key]=histogram.value(key,0u)+1;
        spans+=count;
    }
    std::cout<<Json{{"experts",10240},{"payload_bytes",bytes},{"slices",6*10240},
                    {"extents",spans},{"extents_per_expert",histogram}}.dump(2)<<'\n';
} catch (const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
