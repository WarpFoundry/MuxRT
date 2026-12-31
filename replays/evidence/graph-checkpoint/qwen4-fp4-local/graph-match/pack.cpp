#include <nlohmann/json.hpp>
#include <array>
#include <fstream>
#include <iostream>
using Json=nlohmann::json;
int main(int argc,char** argv) try {
    if(argc!=4)return 2;
    const auto plan=Json::parse(std::ifstream(argv[1]));
    std::ifstream requests(argv[2]),payload(argv[3],std::ios::binary);
    if(plan.at("graph").size()!=81 || !requests || !payload)throw std::runtime_error("inputs");
    std::cout<<Json{{"format","axonmill.residuals.v1"},{"plan",plan},{"width",8192},
                    {"observer","flare-gb206-prefill128"}}.dump()<<'\n';
    std::array<char,16384> row;
    std::string line;
    unsigned count=0;
    while(std::getline(requests,line)){
        auto ids=Json::parse(line).at("input_ids");
        if(ids.size()!=128)throw std::runtime_error("expected exactly 128 IDs");
        std::cout<<Json{{"position",0},{"ids",ids}}.dump()<<'\n';
        for(const auto& op:plan.at("graph")){
            if(!payload.read(row.data(),row.size()))throw std::runtime_error("short reference");
            std::cout<<op.dump()<<'\n';
            std::cout.write(row.data(),row.size());
        }
        ++count;
    }
    if(count!=7 || payload.peek()!=EOF || !std::cout.flush())throw std::runtime_error("trace extent");
} catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}
