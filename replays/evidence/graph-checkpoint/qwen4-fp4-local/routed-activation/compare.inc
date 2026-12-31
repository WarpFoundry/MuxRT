            std::ifstream native(std::string(argv[2])+std::to_string(n),std::ios::binary);
            Words inter(count*512),ref(count*512);
            std::vector<float> product(count),raw(count*2048),scale(128);
            require(bool(native.read(reinterpret_cast<char*>(inter.data()),inter.size()*2)),"mid");
            require(bool(native.read(reinterpret_cast<char*>(product.data()),count*4)),"product");
            require(bool(native.read(reinterpret_cast<char*>(raw.data()),raw.size()*4)),"down");
            std::vector<float> pair(count*1024);
            require(bool(native.read(reinterpret_cast<char*>(pair.data()),pair.size()*4)) && native.peek()==EOF,"pair");
            unsigned models[16]={};
            check(cuMemcpyDtoH(ref.data(),act.p,ref.size()*2));
            check(cuMemcpyDtoH(scale.data(),w.dg.p,512));
            auto value=[](uint16_t x){
                uint32_t u=uint32_t(x)<<16;
                float v;std::memcpy(&v,&u,4);return v;
            };
            auto word=[](float x){
                uint32_t u;std::memcpy(&u,&x,4);
                return uint16_t((u+32767+((u>>16)&1))>>16);
            };
            auto bf=[&](float x){return value(word(x));};
            unsigned rows=0,mid_diff=0,nonzero=0,exact=0,exact_out=0,wrong=0;
            unsigned diff[5]={};
            double err=0,norm=0;
            for(unsigned i=0;i<count;i++)if(mapped[i]>=0){
                rows++;
                auto gain=std::ldexp(scale[mapped[i]],-119);
                require(product[i]==weights[i]*gain,"down scale");
                unsigned bad=0;
                for(unsigned j=0;j<512;j++){
                    auto h=ref[i*512+j];
                    nonzero+=(h&32767)!=0;
                    bad+=h!=inter[i*512+j];
                    for(unsigned mode=0;mode<16;++mode){
                        float g=pair[i*512+j],u=pair[(count+i)*512+j];
                        if(mode&1)g=bf(g);
                        if(mode&2)u=bf(u);
                        float inv=1.f/(1.f+std::exp(-g));
                        float a=g*((mode&8)?bf(inv):inv);
                        if(mode&4)a=bf(a);
                        models[mode]+=word(a*u)!=h;
                    }
                }
                mid_diff+=bad;
                exact+=bad==0;
                unsigned misses=0;
                for(unsigned j=0;j<2048;j++){
                    unsigned t=i*2048+j;
                    float x=raw[t],f=value(jobs[t]);
                    require(std::isfinite(x)&&std::isfinite(f),"nonfinite");
                    float trials[]={bf(x)*bf(product[i]),x*product[i],bf(x*gain)*bf(weights[i]),
                                    bf(x*gain)*weights[i],x*bf(product[i])};
                    for(int k=0;k<5;k++)diff[k]+=word(trials[k])!=jobs[t];
                    misses+=word(trials[0])!=jobs[t];
                    double delta=bf(trials[0])-f;
                    err+=delta*delta;norm+=double(f)*f;
                }
                exact_out+=misses==0;
                if(!bad)wrong+=misses;
            }
            require(norm>0,"empty reference");
            std::cout<<n<<" "<<part<<" "<<rows<<" "<<nonzero<<" "<<mid_diff<<" "<<exact<<" "<<exact_out<<" "<<wrong;
            for(auto v:diff)std::cout<<" "<<v;
            for(auto k:models)std::cout<<" "<<k;
            std::cout<<" "<<std::sqrt(err/norm)<<"\n";
        }
    }
    return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
