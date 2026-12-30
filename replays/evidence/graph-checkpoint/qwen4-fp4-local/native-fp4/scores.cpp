// Preserve only development bytes on stdout and ordered winning IDs in a side file.
#include <algorithm>
#include <cmath>
#include <iostream>
#include <fstream>
#include <vector>
int main(int argc,char** argv) {
    if(argc!=2) return 1;
    std::ofstream picks(argv[1]);
    std::vector<float> row(248320);
    for(int i=0;i<768;++i) {
        auto data=reinterpret_cast<char*>(row.data());
        auto size=row.size()*sizeof(float);
        if(!std::cin.read(data,size)) return 2;
        for(float x:row) if(!std::isfinite(x)) return 3;
        picks<<std::max_element(row.begin(),row.end())-row.begin()<<std::endl;
        if(i<384 && !std::cout.write(data,size)) return 4;
    }
    return !picks || std::cin.peek()!=EOF;
}
