        // Test-only replay. Each request visits 39 nonterminal layers.
        if (rows==128 || rows==256) {
            static unsigned call=0;
            unsigned round=call/78,layer=call%39;
            if (rows!=((call/39)%2?256:128) || round>16 || k_!=8 || count_!=256)
                throw std::runtime_error("unexpected request order");
            ++call;
            if (round) {
                static auto maps=std::fopen(std::getenv("MUXRT_ORDER_FILE"),"rb");
                std::vector<int> positions(rows*k_);
                for (unsigned half=0;half<2;++half) {
                    size_t first=rows==128?0:39*2*16*128*8;
                    size_t index=first+((2*layer+half)*16+round-1)*positions.size();
                    if (!maps || std::fseek(maps,index*sizeof(int),SEEK_SET) ||
                        std::fread(positions.data(),sizeof(int),positions.size(),maps)!=positions.size())
                        throw std::runtime_error("bad order file");
                    for (unsigned j=128*half;j<128*(half+1);++j) {
                        for (auto i:work[j]) if (positions[i]<0)
                            throw std::runtime_error("unexpected expert partition");
                        std::sort(work[j].begin(),work[j].end(),
                            [&](auto a,auto b){return positions[a]<positions[b];});
                    }
                }
            }
        }
