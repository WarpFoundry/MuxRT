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
// A tick consumes one prompt chunk or decodes one token. Without a temperature the
// program's own greedy pick is used; with one the worker samples the logits row. A token in stop_ids
// is emitted and ends the request. With logits_path the worker appends the vocab floats of every
// picked position (f32, one row per generated token).
#include <muxrt/cuda_fixed_pool.hpp>
#include <muxrt/sampling.hpp>
#include <muxrt/cuda_step_workspace.h>
#include <muxrt/cuda_step_device.h>
#include <muxrt/cuda_device_profile.hpp>
#include <muxrt/step_residency.hpp>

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

class Program final : public muxrt::Model, public muxrt::StepBatch {
    muxrt::StepProgram program;
    muxrt_step_memory grant{&memory, pool_take, pool_give, pool_free, pool_grant};
    muxrt_cuda_workspace_v1 workspace{};
    muxrt_cuda_device_v1 device{};
    bool device_constructor = false;
    void* lib = nullptr;
    Api api{};
    muxrt_step* step = nullptr;
    double load_ms = 0;
    size_t chunk = 0, context = 0;
    const muxrt_step_batch_api_v1* batch = nullptr;
    std::vector<uint32_t> free_slots;
    std::unique_ptr<muxrt::StepResidency> residency;
    uint32_t sessions = 0;
    std::vector<muxrt_step_row_v1> rows;

public:
    char err[1024] = {};
    int vocab = 0;


    Program(const std::filesystem::path& dir, const std::filesystem::path& model,
            const muxrt::Json& plan)
        : program(muxrt::StepProgram::open(dir, "muxrt.step.cuda-so")) {
        const auto t0 = std::chrono::steady_clock::now();
        const auto& manifest = program.manifest();
        auto limit = [&](const char* name) -> size_t {
            if (!plan.contains(name)) return 0;
            const auto& n = plan.at(name);
            if (!n.is_number_unsigned() || n == 0)
                throw std::invalid_argument(std::string("invalid step ") + name);
            return n.get<size_t>();
        };
        context = limit("context");
        chunk = std::min(limit("chunk"), size_t(program.buckets().back()));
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
        auto status = muxrt::cuda::inspect_device(device);
        if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
        auto create_cuda = reinterpret_cast<decltype(&muxrt_step_create_cuda_v1)>(
            dlsym(lib, "muxrt_step_create_cuda_v1"));
        device_constructor = create_cuda != nullptr;
        step = create_cuda ? create_cuda(model.c_str(), options.c_str(), &grant, &device, err, sizeof err)
                           : api.create(model.c_str(), options.c_str(), &grant, err, sizeof err);
        if (!step) throw std::runtime_error(std::string("step program: ") + err);
        std::unique_ptr<muxrt_step, decltype(api.destroy)> guard(step, api.destroy);
        auto bind = reinterpret_cast<decltype(&muxrt_step_bind_cuda_workspace_v1)>(
            dlsym(lib, "muxrt_step_bind_cuda_workspace_v1"));
        if (bind) {
            workspace = {&memory, memory.grant_bytes(), pool_borrow};
            if (bind(step, &workspace, err, sizeof err) != 0) {
                throw std::runtime_error(std::string("CUDA workspace binding: ") + err);
            }
        }
        vocab = api.vocab(step);
        if (vocab <= 0) throw std::runtime_error("invalid step vocabulary");
        auto query = reinterpret_cast<decltype(&muxrt_step_batch_v1)>(dlsym(lib, "muxrt_step_batch_v1"));
        if (query) {
            batch = query(step);
            if (!batch || !batch->slots || !batch->process || !batch->release)
                throw std::runtime_error("invalid step batch API");
        }
        const uint32_t capacity = batch ? batch->slots : 1;
        const auto requested = plan.contains("max_sessions") ? limit("max_sessions") : capacity;
        if (requested > UINT32_MAX) throw std::invalid_argument("invalid step session count");
        sessions = static_cast<uint32_t>(requested);
        if (plan.value("decode_batch", uint64_t(1)) > capacity)
            throw std::runtime_error("decode_batch exceeds program slots");
        if (plan.contains("step_batch"))
            for (const auto& width : plan.at("step_batch"))
                if (width.get<uint64_t>() > capacity)
                    throw std::runtime_error("step_batch exceeds program slots");
        if (sessions > capacity) {
            auto lookup = reinterpret_cast<decltype(&muxrt_step_snapshot_v1)>(dlsym(lib, "muxrt_step_snapshot_v1"));
            auto* transfers = batch && lookup ? lookup(step) : nullptr;
            const auto& budgets = plan.value("session_mib", muxrt::Json::object());
            const auto host = budgets.value("cpu:0", muxrt::Json(0u));
            if (!transfers || !transfers->save || !transfers->restore || !transfers->bytes ||
                !host.is_number_unsigned() || 1 + ((transfers->bytes - 1) >> 20) > host.get<uint64_t>())
                throw std::runtime_error("max_sessions exceeds program slots without budgeted state transfers");
            auto size = reinterpret_cast<decltype(&muxrt_step_snapshot_size_v1)>(
                dlsym(lib, "muxrt_step_snapshot_size_v1"));
            residency = std::make_unique<muxrt::StepResidency>(step, *batch, *transfers, sessions, size);
        }
        free_slots.reserve(sessions);
        for (auto n = sessions; n; --n) free_slots.push_back(n-1);
        guard.release();
        load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }
    // The program owns its blocks until the worker exits; the pool returns them in one piece.
    ~Program() override {
        if (step) api.destroy(step);
    }

    void check(int rc) const {
        if (rc != 0) throw std::runtime_error(std::string("step program: ") + err);
    }
    size_t prompt_width(size_t remaining) const {
        return chunk ? std::min(remaining, chunk) : remaining;
    }
    void validate(size_t prompt, size_t outputs) const {
        // The last generated token is returned without being appended.
        if (context && (prompt > context || outputs - 1 > context - prompt))
            throw std::invalid_argument("request exceeds step context");
        bucket(prompt_width(prompt));
    }
    const char* batch_key() const { return chunk ? "mixed" : "decode"; }
    bool can_batch() const { return batch && batch->slots > 1; }
    void process(muxrt_step_row_v1* input, size_t count) {
        if (batch) {
            if (residency) residency->bind(input, count);
            check(batch->process(step, input, count, err, sizeof err));
            return;
        }
        if (count != 1) throw std::runtime_error("single-sequence step program");
        auto& row = *input;
        check(api.process(step, row.tokens, row.count, err, sizeof err));
        if (row.need_greedy) {
            row.greedy = api.greedy(step, err, sizeof err);
            if (row.greedy < 0) check(1);
        }
        if (row.logits) check(api.logits(step, row.logits, vocab, err, sizeof err));
    }
    void report_transfers(uint32_t slot, bool terminal, muxrt::Json& progress) const {
        if (!residency) return;
        progress["telemetry"]["state_slot"] = {
            {"index", residency->physical(slot)}, {"capacity", batch->slots},
            {"bytes", terminal ? 0 : residency->current_bytes(slot)}};
        const auto& t = residency->transfers(slot);
        if (t.saved) {
            progress["telemetry"]["slot_saved_bytes"] = t.saved;
            progress["telemetry"]["slot_save_ms"] = t.save_ms;
        }
        if (t.restored) {
            progress["telemetry"]["slot_restored_bytes"] = t.restored;
            progress["telemetry"]["slot_restore_ms"] = t.restore_ms;
        }
    }
    bool full() const { return free_slots.empty(); }
    uint32_t acquire() {
        if (full()) throw std::runtime_error("no free step program slot");
        if (!batch) check(api.reset(step, err, sizeof err));
        auto slot = free_slots.back();
        free_slots.pop_back();
        return slot;
    }
    void release(uint32_t slot) {
        if (residency) residency->release(slot);
        else if (batch) batch->release(step, slot);
        free_slots.push_back(slot);
    }
    muxrt::BatchRows step_batch(const std::vector<muxrt::Session*>& sessions) override;
    uint32_t bucket(size_t rows) const { return program.bucket_for(rows); }

    std::unique_ptr<muxrt::Session> open(std::string, muxrt::Json input) override;
    muxrt::Json load_report() const override {
        auto r = program.receipt(memory);
        r["cuda_device"] = muxrt::cuda::device_report<muxrt::Json>(device);
        r.erase("cuda_device_abi");
        if (device_constructor) r["cuda_device_abi"] = 1;
        r.erase("step_batch_abi");
        r.erase("cuda_workspace_abi");
        r.erase("prefill_chunk");
        if (chunk) r["prefill_chunk"] = chunk;
        r["max_sessions"] = sessions;
        r.erase("slot_snapshot_bytes");
        if (residency) r["slot_snapshot_bytes"] = residency->image_bytes();
        r["sequence_slots"] = batch ? batch->slots : 1;
        if (batch) r["step_batch_abi"] = 1;
        if (workspace.borrow) r["cuda_workspace_abi"] = 1;
        r["vocab"] = vocab;
        r["load_ms"] = load_ms;
        return {{"program", r}};
    }
};

// The request owns its sampler and the lease on a program state slot.
class Request final : public muxrt::Session {
    friend class Program;
    Program& model;
    uint32_t slot;
    std::vector<int32_t> prompt, out;
    size_t max_tokens, consumed = 0;
    muxrt::SamplingParams sampling;
    muxrt::Sampler sampler;
    std::unordered_set<int32_t> stops;
    std::unique_ptr<FILE, CloseFile> dump;
    std::vector<float> row;
    int32_t next = -1;
    bool stopped = false;
    double prefill_ms = 0, decode_ms = 0;

    bool finished() const { return stopped || out.size() >= max_tokens; }
    muxrt_step_row_v1 descriptor() {
        if (finished()) throw std::runtime_error("request already finished");
        const auto remaining = prompt.size() - consumed;
        const auto count = remaining ? model.prompt_width(remaining) : 1;
        const bool emit = count >= remaining;
        const bool scores = emit && (!sampling.greedy() || dump);
        if (scores) row.resize(model.vocab);
        return {slot, consumed == 0, remaining ? prompt.data() + consumed : &next,
                static_cast<uint32_t>(count), model.bucket(count), emit && sampling.greedy(),
                scores ? row.data() : nullptr, -1, {}};
    }
    void pick(int32_t greedy) {
        next = sampling.greedy() ? greedy : sampler.pick(row.data(), row.size());
        if (next < 0 || next >= model.vocab) throw std::runtime_error("invalid step output token");
        out.push_back(next);
        stopped = stops.count(next) > 0;
        if (dump) {
            if (std::fwrite(row.data(), sizeof(float), row.size(), dump.get()) != row.size())
                throw std::runtime_error("cannot write logits");
        }
    }
    using Clock = std::chrono::steady_clock;
    muxrt::Json complete(muxrt_step_row_v1& result, Clock::time_point start) {
        if (result.error[0]) {
            result.error[sizeof result.error-1] = 0;
            throw std::runtime_error(result.error);
        }
        const bool prefill = consumed < prompt.size();
        if (prefill) consumed += result.count;
        const bool emit = consumed == prompt.size();
        if (emit) pick(result.greedy);
        auto& elapsed = prefill ? prefill_ms : decode_ms;
        elapsed += std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        const auto phase = prefill ? "prefill" : "decode";
        const auto count = result.count;
        muxrt::Json p = {{"phase", phase}, {"work", {{"unit", "tokens"}, {"count", count}}}, {"output", nullptr}};
        model.report_transfers(slot, finished(), p);
        p["tokens"] = emit ? 1 : 0;
        if (finished()) {
            if (dump) dump.reset();
            p["output"] = {{"tokens", out}, {"prefill_ms", prefill_ms}, {"decode_ms", decode_ms}};
        } else {
            if (emit) p["remaining_steps"] = max_tokens - out.size();
            p["next_phase"] = emit ? "decode" : "prefill";
            if (model.can_batch()) p["batch_key"] = model.batch_key();
        }
        return p;
    }

public:
    Request(Program& model, const muxrt::Json& input)
        : model(model), prompt(input.at("tokens").get<std::vector<int32_t>>()),
          max_tokens(input.value("max_tokens", size_t(1))), sampling(muxrt::SamplingParams::from(input)),
          sampler(sampling) {
        if (model.full()) throw std::runtime_error("no free step program slot");
        if (prompt.empty() || max_tokens == 0) throw std::invalid_argument("tokens and max_tokens must be non-empty");
        for (auto t : prompt)
            if (t < 0 || t >= model.vocab) throw std::invalid_argument("token outside the vocabulary");
        model.validate(prompt.size(), max_tokens);
        for (auto t : input.value("stop_ids", std::vector<int32_t>{})) stops.insert(t);
        if (input.contains("logits_path")) {
            dump.reset(std::fopen(input.at("logits_path").get<std::string>().c_str(), "wb"));
            if (!dump) throw std::runtime_error("cannot open logits_path");
        }
        slot = model.acquire();
    }
    ~Request() override { model.release(slot); }
    muxrt::Json step() override {
        const auto start = Clock::now();
        auto item = descriptor();
        model.process(&item, 1);
        return complete(item, start);
    }
};

muxrt::BatchRows Program::step_batch(const std::vector<muxrt::Session*>& sessions) {
    using Clock = std::chrono::steady_clock;
    const auto t0 = Clock::now();
    if (sessions.empty()) return {};
    rows.clear();
    rows.reserve(sessions.size());
    for (auto* state : sessions) rows.push_back(static_cast<Request*>(state)->descriptor());
    process(rows.data(), rows.size());
    muxrt::BatchRows results;
    results.reserve(rows.size());
    for (size_t i = 0; i < rows.size(); ++i) {
        auto& request = *static_cast<Request*>(sessions[i]);
        try {
            results.emplace_back(request.complete(rows[i], t0));
        } catch (const std::exception& e) {
            results.emplace_back(std::string(e.what()));
        }
    }
    return results;
}

std::unique_ptr<muxrt::Session> Program::open(std::string, muxrt::Json input) {
    return std::make_unique<Request>(*this, input);
}
} // namespace

int main() {
    return muxrt::serve_model(
        [](const std::filesystem::path& dir, const muxrt::Json& plan) {
            const auto& options = plan.at("options");
            return std::make_unique<Program>(dir / options.at("program").get<std::string>(),
                                             options.at("model").get<std::string>(), plan);
        },
        &memory);
}
