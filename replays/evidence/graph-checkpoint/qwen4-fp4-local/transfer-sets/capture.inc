        static auto slots=std::fopen(std::getenv("MUXRT_ROUTE_FILE"),"wb");
        if (!slots) throw std::runtime_error("route output");
        unsigned count=0;
        if (single) count=k_;
        else for (unsigned j=0;j<count_;++j) count+=!work[j].empty();
        if (std::fprintf(slots,"%u %u\n",rows,count)<0) throw std::runtime_error("route write");
