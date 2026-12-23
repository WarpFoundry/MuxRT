#include <muxrt/replay_shapes.hpp>
#include <iostream>
struct Graph { int uses=0; };
int main() {
    muxrt::cuda::ReplayShapes<int,Graph> shapes;
    int n, count=0;
    while(std::cin>>n) {
        ++count;
        if(n<2||n>512) continue;
        auto* g=shapes.find_or_prepare(n);
        std::cout<<count<<' '<<n<<' '<<(g?++g->uses:0)<<'\n';
    }
}
