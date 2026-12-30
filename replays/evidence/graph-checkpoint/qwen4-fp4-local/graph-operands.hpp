// Optional static audit for the pinned local GB206 graph. Field numbers
// follow core.proto and runtime_core.proto (Kernel, Blob and Edge).
// Reports direct argument bindings only. It cannot see indirect accesses.
struct OperandAudit {
    uint64_t base=0,bytes=0,staging=0;
    std::map<uint64_t,unsigned> layers;
    std::vector<std::pair<size_t,size_t>> pairs;
    std::set<size_t> next;
    std::set<uint64_t> before_gather;
    std::vector<unsigned> counts;
    size_t pending=0;
    unsigned total=0;

    void configure(View body) {
        for (auto a:fields(body,5)) if (one(a,1)=="device-39") {
            require(!base,"duplicate device allocation");
            base=number(a,4);
            bytes=number(a,2);
        }
        require(base && bytes>4096 && base<=UINT64_MAX-bytes,"missing device address");
        // Same 160 ordered layer vectors as verify-scales.cpp. The three
        // other 1 KiB initializers belong to a separate misc payload.
        std::map<View,std::set<uint64_t>> by_payload;
        for (auto init:fields(body,6)) if (one(init,1)=="device-39") {
            auto slice=one(one(init,3),1);
            if (number(slice,3)!=1024) continue;
            auto off=number(init,2);
            require(off<=bytes-1024,"initializer outside allocation");
            require(by_payload[one(slice,1)].insert(base+off).second,"duplicate scale destination");
        }
        require(by_payload.size()==41,"unexpected scale payload count");
        for (const auto& [id,starts]:by_payload) {
            if (starts.size()==3) continue;
            require(starts.size()==4,"missing scale vectors");
            unsigned slot=0;
            for (auto addr:starts) require(addr==*starts.begin()+1024*slot++,"scale spacing");
            require(layers.emplace(*starts.begin(),0).second,"duplicate layer base");
        }
        require(layers.size()==40,"unexpected layer count");
        unsigned i=0;
        for (auto& layer:layers) layer.second=i++;
    }

    static uint64_t word(View data) {
        require(data.size()>=8,"short pointer");
        uint64_t value=0;
        for (unsigned j=0;j<8;++j) value|=uint64_t(uint8_t(data[j]))<<(8*j);
        return value;
    }
    void inspect(View call,View symbol,size_t index) {
        bool gather=symbol.find("tiered_moe_gather_kernel")!=View::npos;
        bool fused=symbol.find("W4A16FusedMoeKernel")!=View::npos;
        auto args=fields(call,5);
        auto ptr=[&](unsigned k) {return word(one(args.at(k),1));};
        if (gather) {
            require(!pending && args.size()==21,"unexpected gather");
            if (!staging) staging=ptr(8);
            require(staging>=base && staging<=base+bytes-2048,"invalid staging");
            auto prior=before_gather.lower_bound(staging);
            require(prior==before_gather.end() || *prior>=staging+2048,"staging reference before first gather");
            before_gather.clear();
            auto layer=layers.at(ptr(12));
            if (counts.empty()) counts.resize(40);
            ++counts[layer];
            for (unsigned k=0;k<4;++k) {
                require(ptr(8+k)==staging+512*k,"unexpected staging layout");
                require(ptr(12+k)==ptr(12)+1024*k,"unexpected layer vector order");
            }
            pending=index+1;
        }
        if (fused) {
            require(pending && index>=pending,"unpaired W4A16 call");
            pairs.emplace_back(pending-1,index);
            pending=0;
            require(ptr(10)==staging+512 && ptr(11)==staging+1536 &&
                    ptr(15)==staging+512,"unexpected W4A16 scale arguments");
        }
        for (size_t k=0;k<args.size();++k) {
            require(fields(args[k],2).empty(),"relocated argument requires separate analysis");
            for (auto blob:fields(args[k],1)) for (size_t j=0;j+8<=blob.size();++j) {
                auto value=word(blob.substr(j));
                if (value<base || value>=base+bytes) continue;
                if (!staging) before_gather.insert(value);
                auto it=layers.upper_bound(value);
                if (it!=layers.begin() && value-std::prev(it)->first<4096)
                    require(gather && k>=12 && k<16 && !j,"other direct layer vector reference");
                if (staging && value>=staging && value-staging<2048)
                    require(!j && ((gather && k>=8 && k<12) || (fused && (k==10 || k==11 || k==15))),
                            "other direct staging reference");
            }
        }
    }
    void edge(View e) {
        auto from=number(e,1);
        if (number(e,2)==from+1) next.insert(from);
    }
    void finish(Json& graph,unsigned fused) {
        require(!pending && pairs.size()==fused,"missing gather or fused call");
        for (auto [a,b]:pairs) for (;a<b;++a)
            require(next.count(a),"missing dependency between gather and fused kernel");
        if (fused) graph["operands"]={{"gather_to_fused_paths",fused},{"calls_per_layer",counts},
            {"weight_arguments",{10,11,15}},{"direct_activation_scale_arguments",0}};
        total+=fused;
        pairs.clear();
        counts.clear();
        next.clear();
    }
};
