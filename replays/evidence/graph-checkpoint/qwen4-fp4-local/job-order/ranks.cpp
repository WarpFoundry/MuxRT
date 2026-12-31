#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <vector>

// Read label IDs in the same order as the archived greedy predictions.
// No model inputs or sampler settings are derived from the labels.
int main(int argc,char** argv) try {
    if(argc!=2) return 2;
    std::ifstream file(argv[1],std::ios::binary);
    std::vector<float> scores(248320);
    unsigned expected,label;
    for(unsigned i=0;i<1104;++i) {
        if(!(std::cin>>expected>>label) || label>=scores.size() ||
           !file.read(reinterpret_cast<char*>(scores.data()),scores.size()*sizeof(float)))
            throw std::runtime_error("missing row");
        if(!std::all_of(scores.begin(),scores.end(),[](float x){return std::isfinite(x);}))
            throw std::runtime_error("nonfinite scores");
        auto best=std::max_element(scores.begin(),scores.end());
        if(unsigned(best-scores.begin())!=expected)
            throw std::runtime_error("changed greedy prediction at row "+std::to_string(i));
        if(i<720) continue;
        auto higher=std::count_if(scores.begin(),scores.end(),[&](float x){return x>scores[label];});
        std::cout<<"["<<expected<<","<<higher<<","<<std::count(scores.begin(),scores.end(),*best)<<"]\n";
    }
    if(file.peek()!=EOF || !file.eof() || !(std::cin>>std::ws).eof())
        throw std::runtime_error("extra rows");
} catch(const std::exception& e) {
    std::cerr<<e.what()<<"\n";
    return 1;
}
