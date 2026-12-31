#pragma once
// Private replay storage only. Test the beginning and end of each vector
// separately, because CUDA virtual memory protection has page granularity.
class GuardedScale {
    CUdeviceptr base{};
    CUmemGenericAllocationHandle allocation{};
    size_t page{};
    CUmemAccessDesc access{};

    void expect(CUdeviceptr address,unsigned long long expected) {
        unsigned long long flags=0;
        check(cuMemGetAccess(&flags,&access.location,address));
        require(flags==expected,"scale page permissions");
    }
public:
    GuardedScale() {
        CUmemAllocationProp prop{};
        prop.type=CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type=CU_MEM_LOCATION_TYPE_DEVICE;
        prop.location.id=0;
        access.location=prop.location;
        check(cuMemGetAllocationGranularity(&page,&prop,CU_MEM_ALLOC_GRANULARITY_MINIMUM));
        require(page>=2048,"scale page size");
        check(cuMemAddressReserve(&base,3*page,0,0,0));
        check(cuMemCreate(&allocation,page,&prop,0));
        for(unsigned i=0;i<3;++i)check(cuMemMap(base+i*page,page,0,allocation,0));
    }
    GuardedScale(const GuardedScale&)=delete;
    GuardedScale& operator=(const GuardedScale&)=delete;
    ~GuardedScale() {
        for(unsigned i=0;i<3;++i)cuMemUnmap(base+i*page,page);
        cuMemRelease(allocation);
        cuMemAddressFree(base,3*page);
    }
    CUdeviceptr place(CUdeviceptr source,bool end) {
        access.flags=CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        check(cuMemSetAccess(base+page,page,&access,1));
        auto dest=base+page+(end?page-512:0);
        check(cuMemcpyDtoD(dest,source,512));
        check(cuCtxSynchronize());
        access.flags=CU_MEM_ACCESS_FLAGS_PROT_READ;
        check(cuMemSetAccess(base+page,page,&access,1));
        expect(base,CU_MEM_ACCESS_FLAGS_PROT_NONE);
        expect(base+page,CU_MEM_ACCESS_FLAGS_PROT_READ);
        expect(base+2*page,CU_MEM_ACCESS_FLAGS_PROT_NONE);
        return dest;
    }
};
