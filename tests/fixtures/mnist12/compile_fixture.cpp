// Offline fixture builder for MNIST-12 on the Intel NPU used in the regression.
#include "npu_driver_compiler.h"

#include <cstdint>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

using Bytes = std::vector<uint8_t>;

template <typename T>
void append_value(Bytes& bytes, const T& value) {
    const auto* ptr = reinterpret_cast<const uint8_t*>(&value);
    bytes.insert(bytes.end(), ptr, ptr + sizeof(value));
}

void append_file(Bytes& ir, const char* path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) throw std::runtime_error(std::string("cannot open ") + path);
    Bytes part(std::istreambuf_iterator<char>(file), {});
    if (file.bad()) throw std::runtime_error(std::string("cannot read ") + path);
    append_value(ir, static_cast<uint64_t>(part.size()));
    ir.insert(ir.end(), part.begin(), part.end());
}

struct Compiler {
    vcl_compiler_handle_t compiler = nullptr;
    vcl_executable_handle_t executable = nullptr;
    vcl_log_handle_t log = nullptr;

    ~Compiler() {
        if (executable) vclExecutableDestroy(executable);
        if (compiler) vclCompilerDestroy(compiler);
    }

    void check(vcl_result_t status) const {
        if (status == VCL_RESULT_SUCCESS) return;
        size_t size = 0;
        if (log && vclLogHandleGetString(log, &size, nullptr) == VCL_RESULT_SUCCESS && size) {
            std::vector<char> message(size);
            if (vclLogHandleGetString(log, &size, message.data()) == VCL_RESULT_SUCCESS)
                std::cerr.write(message.data(), size);
        }
        throw std::runtime_error("VCL status " + std::to_string(status));
    }
};

int main(int argc, char** argv) try {
    if (argc != 4 && argc != 5) {
        std::cerr << "compile_fixture MODEL.xml MODEL.bin OUTPUT.blob [COMPILER_FLAGS]\n";
        return 2;
    }
    Compiler ctx;
    vcl_compiler_desc_t api{{VCL_COMPILER_VERSION_MAJOR, VCL_COMPILER_VERSION_MINOR}, VCL_LOG_ERROR};
    vcl_device_desc_t device{sizeof(device), 0xad1d, 1, 2};
    ctx.check(vclCompilerCreate(&api, &device, &ctx.compiler, &ctx.log));
    vcl_compiler_properties_t properties{};
    ctx.check(vclCompilerGetProperties(ctx.compiler, &properties));
    Bytes ir;
    append_value(ir, properties.version);
    append_value(ir, uint32_t{2});
    append_file(ir, argv[1]);
    append_file(ir, argv[2]);
    const std::string flags = argc == 5 ? argv[4] : R"(--inputs_precisions="Input3:FP32" --inputs_layouts="Input3:NCHW" --outputs_precisions="Plus214_Output_0:FP32" --outputs_layouts="Plus214_Output_0:NC" --config NPU_PLATFORM="3720")";
    vcl_executable_desc_t desc{ir.data(), ir.size(), flags.c_str(), flags.size() + 1};
    ctx.check(vclExecutableCreate(ctx.compiler, desc, &ctx.executable));
    uint64_t size = 0;
    ctx.check(vclExecutableGetSerializableBlob(ctx.executable, nullptr, &size));
    Bytes blob(size);
    ctx.check(vclExecutableGetSerializableBlob(ctx.executable, blob.data(), &size));
    std::ofstream out;
    out.exceptions(std::ios::badbit | std::ios::failbit);
    out.open(argv[3], std::ios::binary);
    out.write(reinterpret_cast<const char*>(blob.data()), size);
    out.close();
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
