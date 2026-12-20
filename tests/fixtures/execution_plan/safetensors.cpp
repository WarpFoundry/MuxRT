#include <muxrt/safetensors.hpp>
#include <iostream>

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    try {
        muxrt::SafeTensorFile source(argv[1], 4096, 8);
        const auto& weight = source.expect("weight", "F16", {2, 2}, 4);
        std::cout << source.offset << ' ' << source.bytes << ' '
                  << weight.begin << ' ' << weight.bytes << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
