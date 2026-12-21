// Compare every eligible load grouping with the original contiguous MMA order.
#include <muxrt/bf16_projection_rows.cuh>
#include <cstring>
#include <vector>
#include <random>
#include <stdexcept>
#include <iostream>

using namespace muxrt::cuda::projection;

void check(cudaError_t result) {
    if (result!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(result));
}

B* allocate(size_t elements) {
    B* p;
    check(cudaMallocManaged(&p,elements*sizeof(B)));
    return p;
}

void verify_restore(int k,bool eight) {
    const int n=48;
    auto* packed=allocate(n*k);
    auto* output=allocate(n*k+8);
    std::mt19937 rng(145);
    std::vector<unsigned short> source(n*k);
    for (auto& v:source) v=rng();
    std::memcpy(packed,source.data(),n*k*sizeof(B));
    std::memset(output,0xa5,(n*k+8)*sizeof(B));
    if (16*k*sizeof(B)<=48*1024)
        pack_projection<<<n/16,256,16*k*sizeof(B)>>>(reinterpret_cast<uint4*>(packed),k,eight);
    else {
        pack_projection_wide<<<dim3((2*k+255)/256,n/16),256>>>(
            reinterpret_cast<uint4*>(packed),reinterpret_cast<uint4*>(output),k,eight);
        std::swap(packed,output);
    }
    auto restore=eight ? restore_projection<true> : restore_projection<false>;
    restore<<<dim3((k+127)/128,n/16),256>>>(packed,output,k);
    check(cudaDeviceSynchronize());
    if (std::memcmp(source.data(),output,n*k*sizeof(B))) throw std::runtime_error("weight restoration");
    check(cudaFree(output));
    check(cudaFree(packed));
}

void verify(int k,int n,int rows) {
    std::mt19937 rng(493);
    B *x=allocate(rows*k), *w=allocate(n*k), *gold=allocate(rows*n), *y=allocate(rows*n+1);
    // Every packed fragment contains independent finite values.
    auto sample=[&](){return B((int(rng()%2049)-1024)/512.f);};
    for (int i=0;i<rows*k;++i) x[i]=sample();
    for (int i=0;i<n*k;++i) w[i]=sample();
    tiled<1,true>(ContiguousRows{x,gold},w,k,n,rows);
    check(cudaDeviceSynchronize());
    const int count=GridPolicy::candidates(rows,k,n);
    for (int units:{1,36,128}) {
        GridPolicy grid{units};
        unsigned visited=0;
        for (int index=0;index<count;++index) {
            visited|=1u<<grid.variant(rows,k,n,index);
            check(cudaMemset(y,0xff,(rows*n+1)*sizeof(B)));
            launch_projection<true>(ContiguousRows{x,y},w,k,n,rows,index,grid);
            check(cudaDeviceSynchronize());
            unsigned short guard;
            std::memcpy(&guard,y+rows*n,sizeof(guard));
            if (guard!=0xffff || std::memcmp(y,gold,rows*n*sizeof(B)))
                throw std::runtime_error("projection mismatch or tail overwrite");
        }
        if (visited!=(1u<<count)-1) throw std::runtime_error("candidate permutation");
    }
    for (auto p:{x,w,y,gold}) check(cudaFree(p));
}

void verify_mixed(int k) {
    constexpr int a=2048,b=1024,cap=96;
    GridPolicy grid{36};
    B *x=allocate(cap*k), *w=allocate(a*k), *v=allocate(b*k);
    B *gold=allocate(cap*(a+b)), *y=allocate(cap*(a+b)+1);
    std::mt19937 rng(716);
    auto sample=[&](){return B((int(rng()%2049)-1024)/512.f);};
    for (int i=0;i<cap*k;++i) x[i]=sample();
    for (int i=0;i<a*k;++i) w[i]=sample();
    for (int i=0;i<b*k;++i) v[i]=sample();
    for (int rows:{1,2,7,8,9,31,32,64,95,96}) {
        for (bool reverse:{false,true}) {
            launch_projection<true>(ContiguousRows{x,reverse ? gold+rows*b : gold},w,k,a,rows,0,grid);
            launch_eight({x,reverse ? gold : gold+rows*a},v,k,b,rows,0,grid);
            int size=rows*(a+b);
            check(cudaMemset(y,0xff,(size+1)*sizeof(B)));
            auto dispatch=launch_mixed({x,y},reverse ? v : w,reverse ? w : v,k,
                                       reverse ? b : a,reverse ? a : b,rows,reverse,grid);
            if (bool(dispatch.name)!=(rows<96)) throw std::runtime_error("mixed grid selection");
            check(cudaDeviceSynchronize());
            unsigned short guard;
            std::memcpy(&guard,y+size,sizeof(guard));
            if (guard!=0xffff || (dispatch.name && std::memcmp(y,gold,size*sizeof(B))))
                throw std::runtime_error("mixed projection mismatch or tail overwrite");
        }
    }
    for (int sm:{16,64})
        if (launch_mixed({x,y},w,v,k,a,b,1,false,GridPolicy{sm}).name)
            throw std::runtime_error("mixed grid outside SM range");
    for (auto p:{x,w,v,y,gold}) check(cudaFree(p));
}

void verify_eight(int k,int n) {
    constexpr int cap=512;
    B *x=allocate(cap*k), *w=allocate(n*k), *packed=allocate(n*k);
    B *gold=allocate(cap*n), *y=allocate(cap*n+1);
    std::mt19937 rng(1597);
    auto sample=[&](){return B((int(rng()%2049)-1024)/512.f);};
    for (int i=0;i<cap*k;++i) x[i]=sample();
    for (int i=0;i<n*k;++i) w[i]=sample();
    auto dst=reinterpret_cast<uint4*>(packed);
    if (k<=1536) {
        check(cudaMemcpy(packed,w,n*k*sizeof(B),cudaMemcpyDefault));
        pack_projection<<<n/16,256,16*k*sizeof(B)>>>(dst,k,true);
    } else {
        pack_projection_wide<<<dim3((2*k+255)/256,n/16),256>>>(reinterpret_cast<uint4*>(w),dst,k,true);
    }
    check(cudaDeviceSynchronize());
    for (int rows:{1,2,7,8,9,15,16,17,31,32,33,64,95,96,97,127,128,129,224,255,256,480,481,511,512}) {
        tiled<1,false>(ContiguousRows{x,gold},w,k,n,rows);
        if (rows==1) {
            int a=n-64;
            check(cudaMemset(y,0xff,(n+1)*sizeof(B)));
            bool joined=launch_parallel({x,y},packed,packed+a*k,k,a,64,GridPolicy{36});
            if (joined!=(k!=576 || a<=1152)) throw std::runtime_error("incorrect parallel dispatch");
            check(cudaDeviceSynchronize());
            unsigned short guard;
            std::memcpy(&guard,y+n,sizeof(guard));
            if (guard!=0xffff || (joined && std::memcmp(y,gold,n*sizeof(B))))
                throw std::runtime_error("parallel projection mismatch or tail overwrite");
        }
        if (rows>1) {
            const int a=n-64, b=n-a;
            auto depth=[&](int width) {
                if (width/16>(k<768 ? 108 : 72) || (rows>=32 && ((rows+31)/32)*(width/32)>=256))
                    return 0;
                if (rows>=96 && k%192==0 && ((rows+7)/8)*(width/32)<=288) return 12;
                return k%256 ? 12 : 16;
            };
            check(cudaMemset(y,0xff,(rows*n+1)*sizeof(B)));
            auto dispatch=launch_parallel_prompt({x,y},packed,packed+a*k,k,a,b,rows,GridPolicy{36});
            int expected=depth(a)==depth(b) ? depth(a) : 0;
            if (dispatch.tiles!=expected || bool(dispatch.name)!=bool(expected))
                throw std::runtime_error("incorrect parallel prompt dispatch");
            check(cudaDeviceSynchronize());
            unsigned short guard;
            std::memcpy(&guard,y+rows*n,sizeof(guard));
            if (guard!=0xffff) throw std::runtime_error("parallel prompt tail overwrite");
            if (expected) {
                for (int r=0;r<rows;++r)
                    if (std::memcmp(y+r*a,gold+r*n,a*sizeof(B)) ||
                        std::memcmp(y+rows*a+r*b,gold+r*n+a,b*sizeof(B)))
                        throw std::runtime_error("parallel prompt plane mismatch");
            }
        }
        int other=GridPolicy::paired_alternate(rows,k,n);
        unsigned depths=0;
        for (int index=0;index<GridPolicy::eight_candidates(rows,k,n);++index) {
            check(cudaMemset(y,0xff,(rows*n+1)*sizeof(B)));
            auto dispatch=launch_eight(ContiguousRows{x,y},packed,k,n,rows,index,GridPolicy{36});
            if (rows==1) {
                int expected=index==1 ? (k%256 ? 12 : 16) :
                             k==576 && index==(n<=1152 ? 0 : 2) ? 36 : k==512 && index==2 ? 32 : 4;
                if (dispatch.tiles!=expected) throw std::runtime_error("missing decode candidate");
            }
            bool paired=!std::strcmp(dispatch.name,"paired_prompt");
            bool small=((rows+31)/32)*(n/32)<256;
            if (paired!=(rows>=96 && (index==2 || small != bool(index))))
                throw std::runtime_error("paired prompt dispatch mismatch");
            bool large=rows%64==0 && (rows/64)*(n/32)>=12*36;
            bool column=rows>=481 && k>=3072 && !paired && !large;
            if (column!=(!std::strcmp(dispatch.name,"column_block")))
                throw std::runtime_error("column block dispatch mismatch");
            if (paired) depths|=1u<<dispatch.tiles;
            if ((paired || !std::strcmp(dispatch.name,"narrow_prompt")) && k%(dispatch.tiles*16))
                throw std::runtime_error("partial MMA load group");
            check(cudaDeviceSynchronize());
            unsigned short guard;
            std::memcpy(&guard,y+rows*n,sizeof(guard));
            if (guard!=0xffff || std::memcmp(y,gold,rows*n*sizeof(B)))
                throw std::runtime_error("eight-output projection mismatch or tail overwrite");
        }
        if (other && depths!=((1u<<16)|(1u<<other)))
            throw std::runtime_error("incomplete paired depth search");
    }
    for (auto p:{x,w,packed,y,gold}) check(cudaFree(p));
}

// Isolate the single-row grid choice with a rotating 192 MiB weight working set.
// Uniform data has the same bytes in both packed layouts. Nonuniform values
// and output guards are covered separately by verify_eight.
void measure_panels() {
    int device, sm;
    check(cudaGetDevice(&device));
    check(cudaDeviceGetAttribute(&sm,cudaDevAttrMultiProcessorCount,device));
    GridPolicy grid{sm};
    constexpr int bytes=192<<20, repeats=4, launches=512;
    B *x,*w,*y;
    check(cudaMalloc(&x,768*sizeof(B)));
    check(cudaMalloc(&y,1760*sizeof(B)));
    check(cudaMalloc(&w,bytes));
    check(cudaMemset(w,0x3c,bytes));
    check(cudaMemset(x,0x3d,768*sizeof(B)));
    cudaEvent_t start,end;
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&end));
    std::cout<<"sm inputs outputs tiled_us narrow_us narrow_us tiled_us\n";
    for (int k:{512,576,768}) for (int n:{1184,1280,1536,1728,1760}) {
        std::cout<<sm<<" "<<k<<" "<<n;
        for (bool eight:{false,true,true,false}) {
            auto run=[&] {
                for (int i=0;i<launches;++i) {
                    auto panel=w+k*n*(i%(bytes/sizeof(B)/(k*n)));
                    if (eight) launch_eight({x,y},panel,k,n,1,0,grid);
                    else launch_projection<true>(ContiguousRows{x,y},panel,k,n,1,0,grid);
                }
            };
            run();
            check(cudaEventRecord(start));
            for (int j=0;j<repeats;++j) run();
            check(cudaEventRecord(end));
            check(cudaEventSynchronize(end));
            float ms;
            check(cudaEventElapsedTime(&ms,start,end));
            std::cout<<" "<<ms*1000/(repeats*launches);
        }
        std::cout<<"\n";
    }
    check(cudaEventDestroy(start));
    check(cudaEventDestroy(end));
    for (auto p:{x,w,y}) check(cudaFree(p));
}

// Capture the rotating panel sequence to exclude host submission gaps.
// A and B use different load depths on one fixed packed layout.
void measure_depth(bool decode) {
    int device, sm;
    check(cudaGetDevice(&device));
    check(cudaDeviceGetAttribute(&sm,cudaDevAttrMultiProcessorCount,device));
    GridPolicy grid{sm};
    constexpr int bytes=192<<20;
    // Short projections need a longer rotation to miss the device L2.
    const int launches=decode ? 1024 : 128, repeats=decode ? 2 : 4;
    B *x,*w,*y;
    check(cudaMalloc(&x,128*3072*sizeof(B)));
    check(cudaMalloc(&y,128*576*sizeof(B)));
    check(cudaMalloc(&w,bytes));
    check(cudaMemset(w,0x3c,bytes));
    check(cudaMemset(x,0x3d,128*3072*sizeof(B)));
    cudaEvent_t start,end;
    cudaStream_t stream;
    check(cudaStreamCreate(&stream));
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&end));
    auto measure=[&](int k,int n,auto launch) {
        check(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
        for (int i=0;i<launches;++i) {
            auto panel=w+k*n*(i%(bytes/sizeof(B)/(k*n)));
            launch(panel);
        }
        cudaGraph_t graph;
        cudaGraphExec_t exec;
        check(cudaStreamEndCapture(stream,&graph));
        check(cudaGraphInstantiate(&exec,graph,0));
        check(cudaGraphLaunch(exec,stream));
        check(cudaEventRecord(start,stream));
        for (int i=0;i<repeats;++i) check(cudaGraphLaunch(exec,stream));
        check(cudaEventRecord(end,stream));
        check(cudaEventSynchronize(end));
        float ms;
        check(cudaEventElapsedTime(&ms,start,end));
        std::cout<<" "<<ms*1000/(repeats*launches);
        check(cudaGraphExecDestroy(exec));
        check(cudaGraphDestroy(graph));
    };
    if (decode) {
        std::cout<<"sm inputs outputs tiles d4_us full_us full_us d4_us\n";
        for (int k:{512,576}) for (int n:{128,192,256,576,1024,1536}) {
            std::cout<<sm<<" "<<k<<" "<<n<<" "<<k/16;
            for (int depth:{4,k/16,k/16,4}) {
                auto kernel=depth==4 ? narrow_projection<4> :
                            depth==32 ? narrow_projection<32> : narrow_projection<36>;
                measure(k,n,[&](B* panel) {
                    kernel<<<n/8,32,0,stream>>>(x,reinterpret_cast<const uint2*>(panel),y,k);
                });
            }
            std::cout<<"\n";
        }
    } else {
        std::cout<<"sm rows inputs outputs default alternate d16_us alt_us alt_us d16_us\n";
        for (int rows:{96,128}) for (int k:{768,1024,1536,2048,3072}) for (int n:{192,576}) {
            int other=grid.paired_alternate(rows,k,n);
            std::cout<<sm<<" "<<rows<<" "<<k<<" "<<n<<" "<<grid.paired_depth(rows,k,n,0)<<" "<<other;
            for (int depth:{16,other,other,16}) {
                auto kernel=depth==16 ? paired_prompt<16> : depth==12 ? paired_prompt<12> : paired_prompt<8>;
                measure(k,n,[&](B* panel) {
                    kernel<<<dim3(n/32,rows/8),dim3(32,2),0,stream>>>({x,y},panel,k,n,rows);
                });
            }
            std::cout<<"\n";
        }
    }
    check(cudaStreamDestroy(stream));
    check(cudaEventDestroy(start));
    check(cudaEventDestroy(end));
    for (auto p:{x,w,y}) check(cudaFree(p));
}

int main(int argc,char** argv) {
    if (argc==2 && !std::strcmp(argv[1],"--measure-decode")) {
        measure_depth(true);
        return 0;
    }
    if (argc==2 && !std::strcmp(argv[1],"--measure-depth")) {
        measure_depth(false);
        return 0;
    }
    if (argc==2 && !std::strcmp(argv[1],"--measure-panels")) {
        measure_panels();
        return 0;
    }
    if (argc!=1) throw std::invalid_argument("expected no arguments, --measure-depth, --measure-decode or --measure-panels");
    if (GridPolicy{16}.eight_outputs(1024,1024) || !GridPolicy{36}.eight_outputs(1024,1024) ||
        GridPolicy{36}.eight_outputs(1024,2048) || GridPolicy{36}.eight_outputs(1024,1008) ||
        !GridPolicy{36}.eight_outputs(768,1024) || GridPolicy{36}.eight_outputs(1088,1024) ||
        !GridPolicy{36}.eight_outputs(576,192) || GridPolicy{36}.eight_outputs(384,192) ||
        !GridPolicy{36}.eight_outputs(576,1728) || GridPolicy{36}.eight_outputs(576,1760) ||
        !GridPolicy{32}.eight_outputs(512,1536) || GridPolicy{31}.eight_outputs(512,1536) ||
        GridPolicy{36}.eight_outputs(768,1184) || GridPolicy{36}.eight_outputs(576,1520))
        throw std::runtime_error("eight-output dispatch policy");
    GridPolicy grid{36};
    if (grid.decode_depth(576,1152,0)!=36 || grid.decode_depth(576,1184,0)!=4 ||
        grid.decode_depth(576,1152,2)!=4 || grid.decode_depth(576,1184,2)!=36 ||
        GridPolicy{35}.decode_depth(576,1152,0)!=4 || GridPolicy{48}.decode_depth(576,1536,0)!=36)
        throw std::runtime_error("decode grid boundary");
    if (grid.eight_candidates(1,512,1024)!=3 || grid.eight_candidates(1,576,192)!=3 ||
        grid.eight_candidates(1,1024,1024)!=2 || grid.eight_candidates(2,576,192)!=2)
        throw std::runtime_error("single-row reduction eligibility");
    if (grid.prompt_alternate(16,1024,1024)!=32 || grid.prompt_alternate(17,1024,1024)!=0 ||
        grid.prompt_alternate(16,1536,1024)!=24 || grid.prompt_alternate(32,1536,1024)!=0 ||
        grid.prompt_alternate(16,576,1024)!=0 || grid.prompt_alternate(16,1280,1024)!=0 ||
        GridPolicy{32}.prompt_alternate(16,768,1024)!=24 || GridPolicy{31}.prompt_alternate(16,768,1024)!=0)
        throw std::runtime_error("prompt load depth policy");
    if (grid.paired_alternate(95,1536,576) || grid.paired_alternate(96,1536,576)!=12 ||
        grid.paired_alternate(128,1024,1024)!=8 || grid.paired_alternate(128,512,576) ||
        grid.paired_alternate(128,576,576) || grid.paired_alternate(128,1024,1008))
        throw std::runtime_error("paired depth eligibility");
    if (grid.paired_depth(128,1536,576,0)!=12 || grid.paired_depth(128,1536,576,2)!=16 ||
        GridPolicy{35}.paired_depth(128,1536,576,0)!=16 || grid.paired_depth(129,1536,576,0)!=16 ||
        grid.paired_depth(128,1024,576,0)!=16 || grid.paired_depth(128,1024,576,2)!=8)
        throw std::runtime_error("paired depth preference");
    for (int k:{16,48,128,192,576,1024,1536,1552,3072})
        for (bool eight:{false,true}) verify_restore(k,eight);
    std::cout<<"Both packed layouts restored all BF16 bits across 18 cases\n";
    for (int k:{768,1024,1536}) verify_mixed(k);
    std::cout<<"Mixed projections matched both plane orders and rejected incompatible grids\n";
    for (int k:{512,576,768,960,1024,1280,1536,1728,2048,3072}) verify_eight(k,1024);
    verify_eight(576,192);
    verify_eight(512,1536);
    verify_eight(576,1536);
    verify_eight(576,1728);
    verify_eight(1536,576);
    std::cout<<"375 eight-output shapes matched canonical rows for all candidates\n";
    for (int k:{64,192,256,1024,2048,3072}) verify(k,1024,1);
    for (int rows:{32,63,64,65,127,128,512}) verify(256,2048,rows);
    if (GridPolicy{36}.variant(1,1024,2048,0)!=2 ||
        GridPolicy{16}.variant(1,1024,2048,0)!=0 ||
        GridPolicy{36}.variant(512,1024,2048,0)!=2 ||
        GridPolicy{128}.variant(512,1024,2048,0)!=0)
        throw std::runtime_error("device preference");
    std::cout<<"13 projection shapes matched at three device sizes\n";
}
