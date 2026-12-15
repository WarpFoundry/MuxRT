// Run with an unused temporary filename. No model files are required.
#include "../upload.cuh"
#include <iostream>

using namespace dense;

int main(int argc, char** argv) try {
    require(argc == 2 && !fs::exists(argv[1]), "expected a new temporary file");
    constexpr size_t rows = 3401, width = 1023, pitch = 1024;
    std::vector<uint16_t> source(rows*width);
    for (size_t i=0; i<source.size(); ++i) source[i]=uint16_t(i*17+i/1024);
    {
        std::ofstream file(argv[1],std::ios::binary);
        file.write("header",6);
        file.write(reinterpret_cast<const char*>(source.data()),source.size()*2);
        require(bool(file),"could not write fixture");
    }
    Tensor tensor{argv[1],6,source.size()*2,{}};
    Weight* device=nullptr;
    const size_t bytes=rows*pitch*2;
    check(cudaMalloc(&device,bytes));
    for (bool reorder:{false,true}) {
        check(cudaMemset(device,0,bytes));
        Uploads uploads;
        uploads.add(tensor,device,reorder,width*2,pitch*2);
        uploads.finish();
        std::vector<uint16_t> result(rows*pitch);
        check(cudaMemcpy(result.data(),device,bytes,cudaMemcpyDeviceToHost));
        for (size_t i=0; i<result.size(); ++i) {
            size_t col=i%pitch;
            if (reorder) col=col/256*256+(col%8)*32+col%256/8;
            const auto expected=col==width ? 0 : source[i/pitch*width+col];
            require(result[i]==expected,"pitched upload or tile order mismatch");
        }
    }
    fs::resize_file(argv[1],6+tensor.bytes-1);
    Uploads truncated;
    truncated.add(tensor,device,false);
    bool failed=false;
    try { truncated.finish(); }
    catch(const std::runtime_error& e) {
        failed=std::string(e.what()).find("short tensor read")!=std::string::npos;
    }
    require(failed,"accepted truncated tensor");
    Tensor scale{argv[1],0,sizeof(float),{1,1},"F32"};
    for (float value : {0.f,-1.f,INFINITY,NAN}) {
        std::ofstream(argv[1],std::ios::binary).write(reinterpret_cast<char*>(&value),sizeof(value));
        Uploads invalid;
        invalid.add(scale,device,false);
        bool rejected=false;
        try { invalid.finish(); }
        catch(const std::runtime_error& e) {
            rejected=std::string(e.what())=="invalid W8 row scale";
        }
        require(rejected,"accepted invalid row scale");
    }
    check(cudaFree(device));
    fs::remove(argv[1]);
    std::cout<<"upload checks passed\n";
} catch (const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
