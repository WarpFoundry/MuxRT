// CPU-only oracle probe for the native plugin, built by sd15_conditioning.py.
#include "conditioning.hpp"
#include <iostream>
int main(int argc,char** argv) {
    using namespace sd15;
    require(argc==2,"expected checkpoint directory");
    Tokenizer tokenize(argv[1]);
    Schedule schedule(argv[1]);
    Json prompts=Json::parse(std::cin), result;
    for (const auto& text:prompts) result["ids"].push_back(tokenize(text.get<string>()));
    for (int i=0;i<20;++i) {
        auto step=schedule.at(i,20);
        result["steps"].push_back({step.t,step.sample,step.noise});
    }
    std::cout<<result<<'\n';
}
