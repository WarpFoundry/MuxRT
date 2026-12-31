#pragma once
#include <array>
// Offline reference only. Use the pinned, verified GB206 deployment.
#include "graph-summary.hpp"
#include <cuda.h>
#include <filesystem>
using Path=std::filesystem::path;
void check(CUresult r){
    if(r==CUDA_SUCCESS) return;
    const char* message=nullptr;
    cuGetErrorString(r,&message);
    throw std::runtime_error(message?message:"CUDA failure");
}
struct Memory {
    CUdeviceptr p{};
    explicit Memory(size_t n){check(cuMemAlloc(&p,n));check(cuMemsetD8(p,0,n));}
    ~Memory(){cuMemFree(p);}
    void read(const Path& path,size_t offset,size_t size) {
        muxrt::SafeTensorFile file(path,4096);
        auto t=file.entries.at("flare.payload");
        require(offset<=t.bytes && size<=t.bytes-offset,"payload range");
        std::ifstream in(path,std::ios::binary);
        in.seekg(file.offset+t.begin+offset);
        std::vector<char> block(1<<20);
        for(size_t i=0;i<size;i+=block.size()){
            auto n=std::min(block.size(),size-i);
            require(bool(in.read(block.data(),n)),"short payload");
            check(cuMemcpyHtoD(p+i,block.data(),n));
        }
    }
    void save(std::ofstream& out,size_t n){
        std::vector<char> bytes(n);
        check(cuMemcpyDtoH(bytes.data(),p,n));
        out.write(bytes.data(),n);
    }
};
struct Kernel {
    CUmodule module{};
    CUfunction fn{};
    std::array<unsigned,3> grid{},block{};
    unsigned shared=0;
    ~Kernel(){if(module)cuModuleUnload(module);}
    void init(View body,View payload,View symbol,View call,View globals={}) {
        auto function=fields(body,10).at(number(call,1));
        for(auto mod:fields(body,9)) if(one(mod,1)==one(function,1)){
            auto entries=fields(mod,3);
            require(!module && entries.size()==(globals.empty()?0u:1u),"unexpected globals");
            auto res=fields(body,8).at(number(mod,2)),sl=one(res,3);
            auto off=number(sl,2),n=number(sl,3),size=number(res,4);
            require(number(res,2)==1 && off<=payload.size() && n<=payload.size()-off && size<=262144,"cubin range");
            std::string code(size,0);
            require(ZSTD_decompress(code.data(),size,payload.data()+off,n)==size,"bad cubin");
            check(cuModuleLoadData(&module,code.data()));
            if(!globals.empty()){
                auto entry=entries.at(0),use=one(entry,3),slice=one(use,1);
                auto start=number(slice,2);
                constexpr View expected("__CUDA_FTZ\0",11);
                require(symbol=="_combine_norm_512" && one(entry,1)=="_$_str" &&
                        fields(entry,4).empty() && number(entry,2)==expected.size() &&
                        number(slice,3)==expected.size() && number(use,2)==3 &&
                        globals.substr(start,expected.size())==expected,"unexpected global value");
                size_t bytes=0;
                CUdeviceptr dest{};
                check(cuModuleGetGlobal(&dest,&bytes,module,"_$_str"));
                require(bytes==expected.size(),"global size");
                check(cuMemcpyHtoD(dest,globals.data()+start,bytes));
            }
            check(cuModuleGetFunction(&fn,module,std::string(symbol).c_str()));
        }
        auto dim=[](View v,unsigned limit){
            std::array<unsigned,3> result{};
            for(auto& n:result){auto x=varint(v);require(x>0 && x<=limit,"dimension");n=x;}
            require(v.empty(),"rank");
            return result;
        };
        grid=dim(one(call,2),globals.empty()?1024:2048);block=dim(one(call,3),1024);shared=number(call,4);
        require(fn && block[0]*block[1]*block[2]<=1024,"invalid launch");
        if(shared>49152) check(cuFuncSetAttribute(fn,CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,shared));
    }
    template<class... T>void run(T... params){
        void* args[]={&params...};
        check(cuLaunchKernel(fn,grid[0],grid[1],grid[2],block[0],block[1],block[2],shared,nullptr,args,nullptr));
        check(cuCtxSynchronize());
    }
};
