// Measure alternating four-input vocabulary projections from BF16 embedding data.
#include <algorithm>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <vector>
#include "readout.cuh"

using namespace dense;

template<class T> T* buffer(size_t n) {
    T* p;
    check(cudaMalloc(&p,n*sizeof(T)));
    return p;
}

int main(int argc,char** argv) {
    if (argc!=3 && argc!=5) throw std::runtime_error("expected shard, byte offset and optional hidden, rows");
    const auto hidden=argc==3 ? 2560ul : std::stoul(argv[3]);
    const auto rows=argc==3 ? 151936ul : std::stoul(argv[4]);
    if ((hidden!=1024 && hidden!=2048 && hidden!=2560) || !rows || rows>1048576)
        throw std::runtime_error("unsupported readout dimensions");
    std::vector<Weight> weights(hidden*rows);
    std::ifstream shard(argv[1],std::ios::binary);
    if (!shard.seekg(std::stoll(argv[2])).read(reinterpret_cast<char*>(weights.data()),weights.size()*2))
        throw std::runtime_error("incomplete BF16 table");
    auto table=buffer<Weight>(hidden*rows);
    check(cudaMemcpy(table,weights.data(),weights.size()*2,cudaMemcpyHostToDevice));
    auto masks=buffer<unsigned>(rows);
    pack<<<hidden*rows/256,256>>>(table);
    readout::encode<<<(rows+3)/4,dim3(32,4)>>>(table,masks,hidden,rows);
    auto x=buffer<float>(4*hidden), y=buffer<float>(4*rows);
    std::vector<float> v(4*hidden), reference(4*rows), out(4*rows);
    for (unsigned i=0;i<v.size();++i) v[i]=float(B(sinf(i*.0182f)));
    check(cudaMemcpy(x,v.data(),v.size()*4,cudaMemcpyHostToDevice));
    cudaEvent_t start,end;
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&end));
    std::vector<float> times[2];
    for (int rep=0;rep<16;++rep) for (int j=0;j<2;++j) {
        int mode=(j+rep)%2;
        check(cudaEventRecord(start));
        for (int t=0;t<8;++t) {
            if (mode==0) readout::logits<true,4><<<(rows+3)/4,dim3(32,4)>>>(table,masks,x,y,hidden,rows);
            else readout::four_logits(table,masks,x,y,hidden,rows);
        }
        check(cudaEventRecord(end));
        check(cudaEventSynchronize(end));
        float ms;
        check(cudaEventElapsedTime(&ms,start,end));
        if (!rep) {
            check(cudaMemcpy(out.data(),y,out.size()*4,cudaMemcpyDeviceToHost));
            if (!mode) reference=out;
            if (std::memcmp(out.data(),reference.data(),out.size()*4))
                throw std::runtime_error("four-way logits changed");
        }
        if (rep>=3) times[mode].push_back(ms*125);
    }
    for (auto& t:times) {
        std::sort(t.begin(),t.end());
        printf("%.3f us per launch\n",t[6]);
    }
}
