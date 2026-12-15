#include "decoder.cuh"

int main(int argc, char** argv) try {
    using namespace dense;
    if (argc == 4 && std::string(argv[1]) == "--inspect") {
        std::cout << Checkpoint(argv[2], read_json(argv[3])).describe(muxrt::CudaFixedPool::resident_mib) << '\n';
        return 0;
    }
    require(argc == 1, "expected --inspect CHECKPOINT DESCRIPTOR");
    muxrt::CudaFixedPool pool;
    return muxrt::serve_model([&](const fs::path& root, const Json& plan) {
        return std::make_unique<Decoder>(pool, Checkpoint(root,read_json(root/"plugin.json")), plan);
    }, &pool);
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
