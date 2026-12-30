#include "graph-summary.hpp"
int main(int argc,char** argv) try {
    const bool audit=argc==4 && View(argv[3])=="--gb206-operands";
    const bool local=audit || (argc==4 && View(argv[3])=="--gb206-native");
    require(argc==3 || local,"expected model.safetensors graphs.safetensors [--gb206-native|--gb206-operands]");
    auto result=graph_summary(argv[1],argv[2],local,audit,[](auto&&...){ });
    std::cout<<result.dump(2)<<'\n';
} catch(const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
