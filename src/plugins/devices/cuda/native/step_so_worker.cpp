// Worker for step programs of format muxrt.step.cuda-so (see muxrt/step_abi.h).
//
// The program directory holds program.json and the shared object a builder compiled; the object
// must match library_digest and the model file the declared size. The worker prepares the private
// CUDA pool, dlopens the object and hands it the pool as muxrt_step_memory; every device block the
// program keeps comes from the fixed grant.
//
// load plan options: {"program": DIR, "model": PATH}
// request input:     {"tokens": [ids], "max_tokens": N, "stop_ids": optional [ids],
//                     "temperature"/"top_k"/"top_p"/"seed": optional (muxrt/sampling.hpp),
//                     "logits_path": optional file}
// The first tick processes the prompt, every later tick decodes one token. Without a temperature the
// program's own greedy pick is used; with one the worker samples the logits row. A token in stop_ids
// is emitted and ends the request. With logits_path the worker appends the vocab floats of every
// picked position (f32, one row per generated token).
#include <muxrt/cuda_fixed_pool.hpp>
#include <muxrt/sampling.hpp>
#include <muxrt/cuda_step_workspace.h>

#include <dlfcn.h>
#include <openssl/evp.h>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <unordered_set>

namespace {
muxrt::CudaFixedPool memory;

extern "C" void* pool_take(void* ctx, uint64_t bytes, const char* purpose) {
    try {
        return static_cast<muxrt::CudaFixedPool*>(ctx)->take(bytes, purpose ? purpose : "step program");
    } catch (const std::exception& e) {
        std::fprintf(stderr, "muxrt step worker: %s\n", e.what());
        return nullptr;
    }
}
extern "C" int pool_give(void* ctx, void* block) {
    auto* pool = static_cast<muxrt::CudaFixedPool*>(ctx);
    if (!pool->owns(block)) return 1;
    try {
        pool->release(block);
        return 0;
    } catch (const std::exception&) {
        return 1;
    }
}
extern "C" uint64_t pool_free(void* ctx) {
    auto* pool = static_cast<muxrt::CudaFixedPool*>(ctx);
    return pool->grant_bytes() - pool->used_bytes();
}
extern "C" uint64_t pool_grant(void* ctx) { return static_cast<muxrt::CudaFixedPool*>(ctx)->grant_bytes(); }

extern "C" int pool_borrow(void* ctx, uint64_t bytes, cudaStream_t stream, muxrt_cuda_use_v1 use,
                           void* user, char* err, size_t errlen) {
    try {
        if (!use) throw std::invalid_argument("missing CUDA workspace callback");
        auto& pool = *static_cast<muxrt::CudaFixedPool*>(ctx);
        return pool.with_workspace(bytes, stream, [&](void* ptr) { use(user, ptr); }) ? 0 : 1;
    } catch (const std::exception& e) {
        if (err && errlen) std::snprintf(err, errlen, "%s", e.what());
        return -1;
    }
}

template<class F>
F symbol(void* lib, const char* name) {
    auto* f = reinterpret_cast<F>(dlsym(lib, name));
    if (!f) throw std::runtime_error(std::string("step program lacks ") + name);
    return f;
}

struct CloseFile {
    void operator()(FILE* f) const { std::fclose(f); }
};

std::string sha256_file(const std::filesystem::path& path) {
    std::unique_ptr<FILE, CloseFile> in(std::fopen(path.c_str(), "rb"));
    if (!in) throw std::runtime_error("cannot read " + path.string());
    std::unique_ptr<EVP_MD_CTX, decltype(&EVP_MD_CTX_free)> ctx(EVP_MD_CTX_new(), EVP_MD_CTX_free);
    if (!ctx || EVP_DigestInit_ex(ctx.get(), EVP_sha256(), nullptr) != 1) throw std::runtime_error("sha256 init");
    std::vector<unsigned char> block(1 << 20);
    for (size_t n; (n = std::fread(block.data(), 1, block.size(), in.get())) > 0;)
        EVP_DigestUpdate(ctx.get(), block.data(), n);
    unsigned char digest[EVP_MAX_MD_SIZE];
    unsigned len = 0;
    EVP_DigestFinal_ex(ctx.get(), digest, &len);
    std::string hex = "sha256:";
    char byte[3];
    for (unsigned i = 0; i < len; ++i) {
        std::snprintf(byte, sizeof byte, "%02x", digest[i]);
        hex += byte;
    }
    return hex;
}

struct Api {
    decltype(&muxrt_step_abi) abi;
    decltype(&muxrt_step_create) create;
    decltype(&muxrt_step_vocab) vocab;
    decltype(&muxrt_step_process) process;
    decltype(&muxrt_step_greedy) greedy;
    decltype(&muxrt_step_logits) logits;
    decltype(&muxrt_step_reset) reset;
    decltype(&muxrt_step_destroy) destroy;
};

class Program final : public muxrt::Model {
    muxrt::StepProgram program;
    muxrt_step_memory grant{&memory, pool_take, pool_give, pool_free, pool_grant};
    muxrt_cuda_workspace_v1 workspace{};
    void* lib = nullptr;
    Api api{};
    muxrt_step* step = nullptr;
    double load_ms = 0;

public:
    char err[1024] = {};
    int vocab = 0;
    bool busy = false;

    Program(const std::filesystem::path& dir, const std::filesystem::path& model)
        : program(muxrt::StepProgram::open(dir, "muxrt.step.cuda-so")) {
        const auto t0 = std::chrono::steady_clock::now();
        const auto& manifest = program.manifest();
        const auto expected = manifest.at("model").at("bytes").get<uint64_t>();
        if (std::filesystem::file_size(model) != expected)
            throw std::runtime_error("model " + model.string() + " is not the one the program was built for");
        const auto so = program.file(manifest.at("library").get<std::string>());
        if (sha256_file(so) != manifest.at("library_digest").get<std::string>())
            throw std::runtime_error("step program library does not match library_digest");
        lib = dlopen(so.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (!lib) throw std::runtime_error(std::string("dlopen: ") + dlerror());
        api = {symbol<decltype(api.abi)>(lib, "muxrt_step_abi"), symbol<decltype(api.create)>(lib, "muxrt_step_create"),
               symbol<decltype(api.vocab)>(lib, "muxrt_step_vocab"), symbol<decltype(api.process)>(lib, "muxrt_step_process"),
               symbol<decltype(api.greedy)>(lib, "muxrt_step_greedy"), symbol<decltype(api.logits)>(lib, "muxrt_step_logits"),
               symbol<decltype(api.reset)>(lib, "muxrt_step_reset"), symbol<decltype(api.destroy)>(lib, "muxrt_step_destroy")};
        if (api.abi() != MUXRT_STEP_ABI) throw std::runtime_error("step program ABI " + std::to_string(api.abi()));
        const auto options = manifest.value("options", muxrt::Json::object()).dump();
        step = api.create(model.c_str(), options.c_str(), &grant, err, sizeof err);
        if (!step) throw std::runtime_error(std::string("step program: ") + err);
        auto bind = reinterpret_cast<decltype(&muxrt_step_bind_cuda_workspace_v1)>(
            dlsym(lib, "muxrt_step_bind_cuda_workspace_v1"));
        if (bind) {
            workspace = {&memory, memory.grant_bytes(), pool_borrow};
            if (bind(step, &workspace, err, sizeof err) != 0) {
                api.destroy(step);
                throw std::runtime_error(std::string("CUDA workspace binding: ") + err);
            }
        }
        vocab = api.vocab(step);
        load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }
    // The program owns its blocks until the worker exits; the pool returns them in one piece.
    ~Program() override {
        if (step) api.destroy(step);
    }

    void check(int rc) const {
        if (rc != 0) throw std::runtime_error(std::string("step program: ") + err);
    }
    void process(const std::vector<int32_t>& tokens) { check(api.process(step, tokens.data(), (int64_t) tokens.size(), err, sizeof err)); }
    int32_t greedy() {
        const auto t = api.greedy(step, err, sizeof err);
        if (t < 0) throw std::runtime_error(std::string("step program: ") + err);
        return t;
    }
    void logits(std::vector<float>& out) {
        out.resize((size_t) vocab);
        check(api.logits(step, out.data(), out.size(), err, sizeof err));
    }
    void reset() { check(api.reset(step, err, sizeof err)); }
    uint32_t bucket(size_t rows) const { return program.bucket_for(rows); }

    std::unique_ptr<muxrt::Session> open(std::string, muxrt::Json input) override;
    muxrt::Json load_report() const override {
        auto r = program.receipt(memory);
        if (workspace.borrow) r["cuda_workspace_abi"] = 1;
        r["vocab"] = vocab;
        r["load_ms"] = load_ms;
        return {{"program", r}};
    }
};

// One sequence at a time: the program holds a single state, reset when a request opens.
class Request final : public muxrt::Session {
    Program& model;
    std::vector<int32_t> prompt, out;
    size_t max_tokens;
    muxrt::SamplingParams sampling;
    muxrt::Sampler sampler;
    std::unordered_set<int32_t> stops;
    std::unique_ptr<FILE, CloseFile> dump;
    std::vector<float> row;
    int32_t next = -1;
    bool stopped = false;
    double prefill_ms = 0, decode_ms = 0;

    bool finished() const { return stopped || out.size() >= max_tokens; }
    void pick() {
        if (sampling.greedy()) {
            next = model.greedy();
            if (dump) model.logits(row);
        } else {
            model.logits(row);
            next = sampler.pick(row.data(), row.size());
        }
        out.push_back(next);
        stopped = stops.count(next) > 0;
        if (dump) {
            if (std::fwrite(row.data(), sizeof(float), row.size(), dump.get()) != row.size())
                throw std::runtime_error("cannot write logits");
        }
    }
    muxrt::Json progress(const char* phase, size_t count) {
        muxrt::Json p = {{"phase", phase}, {"work", {{"unit", "tokens"}, {"count", count}}}, {"output", nullptr}};
        if (finished()) {
            if (dump) dump.reset();
            p["output"] = {{"tokens", out}, {"prefill_ms", prefill_ms}, {"decode_ms", decode_ms}};
        }
        return p;
    }

public:
    Request(Program& model, const muxrt::Json& input)
        : model(model), prompt(input.at("tokens").get<std::vector<int32_t>>()),
          max_tokens(input.value("max_tokens", size_t(1))), sampling(muxrt::SamplingParams::from(input)),
          sampler(sampling) {
        if (model.busy) throw std::runtime_error("the step program holds one sequence and it is in use");
        if (prompt.empty() || max_tokens == 0) throw std::invalid_argument("tokens and max_tokens must be non-empty");
        for (auto t : prompt)
            if (t < 0 || t >= model.vocab) throw std::invalid_argument("token outside the vocabulary");
        model.bucket(prompt.size());
        for (auto t : input.value("stop_ids", std::vector<int32_t>{})) stops.insert(t);
        if (input.contains("logits_path")) {
            dump.reset(std::fopen(input.at("logits_path").get<std::string>().c_str(), "wb"));
            if (!dump) throw std::runtime_error("cannot open logits_path");
        }
        model.reset();
        model.busy = true;
    }
    ~Request() override { model.busy = false; }
    muxrt::Json step() override {
        using Clock = std::chrono::steady_clock;
        const auto t0 = Clock::now();
        if (out.empty()) {
            model.process(prompt);
            pick();
            prefill_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
            return progress("prefill", prompt.size());
        }
        if (finished()) throw std::runtime_error("request already finished");
        model.process({next});
        pick();
        decode_ms += std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        return progress("decode", 1);
    }
};

std::unique_ptr<muxrt::Session> Program::open(std::string, muxrt::Json input) {
    return std::make_unique<Request>(*this, input);
}
} // namespace

int main() {
    return muxrt::serve_model(
        [](const std::filesystem::path& dir, const muxrt::Json& plan) {
            const auto& options = plan.at("options");
            return std::make_unique<Program>(dir / options.at("program").get<std::string>(),
                                             options.at("model").get<std::string>());
        },
        &memory);
}
