// Benchmark only. The host returns a sparse list of replacement BF16 words.
namespace dense::window {
inline void compare_projection_bytes(unsigned rows,unsigned cols,unsigned inner,
                                     const B* packed,B* out) {
    static int peer=[] {
        int fd=socket(AF_UNIX,SOCK_STREAM,0);
        sockaddr_un address{};
        address.sun_family=AF_UNIX;
        const char* path=std::getenv("MUXRT_LIVE_PROJECTION");
        require(path && strlen(path)<sizeof(address.sun_path),"invalid observer path");
        strcpy(address.sun_path,path);
        require(fd>=0 && connect(fd,reinterpret_cast<sockaddr*>(&address),sizeof(address))==0,
                "projection observer unavailable");
        return fd;
    }();
    auto transfer=[](void* data,size_t bytes,bool send_data) {
        auto ptr=static_cast<char*>(data);
        while (bytes) {
            auto count=send_data ? send(peer,ptr,bytes,MSG_NOSIGNAL) : recv(peer,ptr,bytes,0);
            require(count>0,"projection observer disconnected");
            ptr+=count;
            bytes-=count;
        }
    };
    unsigned dims[]={rows,cols,inner};
    transfer(dims,sizeof(dims),true);
    unsigned packed_bytes=rows*inner/2+((rows+127)/128)*128*(inner/16);
    std::vector<unsigned char> host(packed_bytes+rows*cols*2);
    check(cudaMemcpy(host.data(),packed,packed_bytes,cudaMemcpyDeviceToHost));
    check(cudaMemcpy(host.data()+packed_bytes,out,rows*cols*2,cudaMemcpyDeviceToHost));
    transfer(host.data(),host.size(),true);
    unsigned count;
    transfer(&count,sizeof(count),false);
    require(count<=rows*cols,"invalid patch count");
    for (unsigned i=0;i<count;++i) {
        unsigned patch[2];
        transfer(patch,sizeof(patch),false);
        require(patch[0]<rows*cols && patch[1]<=65535,"invalid patch");
        check(cudaMemcpy(out+patch[0],patch+1,2,cudaMemcpyHostToDevice));
    }
}
}
