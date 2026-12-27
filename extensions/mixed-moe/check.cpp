#include "layout.hpp"
#include <iostream>

int main(int argc, char** argv) try {
    if (argc!=2 && argc!=3) throw std::invalid_argument("expected CHECKPOINT [LAYOUT]");
    mixed_moe::Layout layout(argv[1],argc==3 ? argv[2] : "");
    std::cerr << layout.size() << " tensors, " << layout.matrices() << " mixed matrices\n";
    std::vector<char> buffer;
    const auto emit = [&](const mixed_moe::Tensor* t, size_t index) {
        if (!t) return;
        if (t->shape.size()==2) {
            buffer.resize(t->bytes/t->shape[0]);
            t->row(index,buffer.data(),buffer.size());
        } else {
            buffer.resize(t->bytes);
            t->read(buffer.data(),0,buffer.size());
        }
        std::cout.write(buffer.data(),buffer.size());
    };
    std::string name;
    size_t index;
    while (std::cin >> name) {
        if (!(std::cin >> index)) throw std::invalid_argument("missing row");
        const auto& m = layout.matrix(name);
        emit(m.weight,index);
        emit(m.blocks,index);
        emit(m.global,0);
        emit(m.input,0);
    }
    return std::cout.good() ? 0 : 1;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
