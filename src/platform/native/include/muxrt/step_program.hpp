// Step programs: an executable graph built on the target device, one entry per bucket.
// Weights, KV or recurrent state and workspaces all come from the worker's fixed grant,
// and the load report lists the program and how much of the grant it used.
#pragma once
#include <muxrt/model_worker.hpp>

#include <fstream>
#include <memory>

namespace muxrt {

// Memory a step program draws from. `take` throws instead of growing past the grant.
// `release` returns a block for reuse; memory that cannot reuse blocks keeps them counted.
class ProgramMemory {
public:
    virtual ~ProgramMemory() = default;
    virtual void* take(uint64_t bytes, const std::string& purpose) = 0;
    virtual void release(void* block) = 0;
    // Bytes currently taken and not released.
    virtual uint64_t used_bytes() const = 0;
    virtual uint64_t grant_bytes() const = 0;
    virtual uint64_t high_water_bytes() const = 0;
};

class StepProgram {
    std::filesystem::path dir_;
    Json manifest_;
    std::vector<uint32_t> buckets_;

public:
    // Reads `dir/program.json` and checks it is an ABI 1 program of `format`
    // whose listed files all exist inside `dir`.
    static StepProgram open(const std::filesystem::path& dir, const std::string& format) {
        StepProgram program;
        program.dir_ = std::filesystem::weakly_canonical(dir);
        std::ifstream in(program.dir_ / "program.json");
        if (!in) throw std::runtime_error("missing program.json in " + program.dir_.string());
        program.manifest_ = Json::parse(in);
        const auto& m = program.manifest_;
        if (m.value("abi", 0) != 1) throw std::runtime_error("step program is not ABI 1");
        if (m.at("format") != format)
            throw std::runtime_error("step program format " + m.at("format").get<std::string>() +
                                     " is not " + format);
        for (const auto& name : m.at("files")) program.file(name.get<std::string>());
        program.buckets_ = m.at("buckets").get<std::vector<uint32_t>>();
        std::sort(program.buckets_.begin(), program.buckets_.end());
        if (program.buckets_.empty() || program.buckets_.front() == 0)
            throw std::runtime_error("step program declares no usable buckets");
        return program;
    }

    const Json& manifest() const { return manifest_; }
    const std::vector<uint32_t>& buckets() const { return buckets_; }

    // Path of a listed program file. Rejects names outside the program directory.
    std::filesystem::path file(const std::string& name) const {
        const auto path = std::filesystem::weakly_canonical(dir_ / name);
        const auto rel = path.lexically_relative(dir_);
        if (rel.empty() || *rel.begin() == "..")
            throw std::runtime_error("program file escapes its directory: " + name);
        if (!std::filesystem::is_regular_file(path))
            throw std::runtime_error("missing program file " + name);
        return path;
    }

    // Smallest bucket that holds `n` rows; throws when the program has none.
    uint32_t bucket_for(uint64_t n) const {
        for (auto bucket : buckets_)
            if (bucket >= n) return bucket;
        throw std::runtime_error("no step program bucket holds " + std::to_string(n) + " rows");
    }

    // The `program` entry of the load report.
    Json receipt(const ProgramMemory& memory) const {
        Json out = manifest_;
        out["memory"] = {{"grant_bytes", memory.grant_bytes()},
                         {"high_water_bytes", memory.high_water_bytes()},
                       {"used_bytes", memory.used_bytes()}};
        return out;
    }
};

// Fixed host memory for CPU reference workers: one block of the granted size, handed out in order.
class HostFixedArena final : public FixedDeviceMemory, public ProgramMemory {
    static constexpr uint64_t kAlign = 256;
    std::unique_ptr<unsigned char[]> block_;
    std::string domain_;
    uint64_t peak_mib_ = 0, grant_ = 0, used_ = 0;

public:
    void prepare(const Json& grant) override {
        if (block_) throw std::runtime_error("fixed host arena already prepared");
        domain_ = grant.at("domain").get<std::string>();
        peak_mib_ = grant.at("peak_mib").get<uint64_t>();
        const auto outside = grant.at("outside_pool_mib").get<uint64_t>();
        if (outside >= peak_mib_ || peak_mib_ - outside > (UINT64_MAX >> 20))
            throw std::runtime_error("fixed peak leaves no room for the arena");
        grant_ = (peak_mib_ - outside) << 20;
        block_.reset(new unsigned char[grant_]);
    }
    Json ready(const Json& peak) override {
        if (!block_ || peak.at(domain_) != peak_mib_) throw std::runtime_error("fixed grant changed");
        return {{"backend", "host-arena"}, {"backed_bytes", grant_}, {"pool_limit_bytes", grant_},
                {"used_bytes", used_}, {"high_water_bytes", used_}};
    }
    void* take(uint64_t bytes, const std::string& purpose) override {
        if (!block_) throw std::runtime_error("fixed host arena is not prepared");
        const auto start = (used_ + kAlign - 1) / kAlign * kAlign;
        if (start > grant_ || bytes > grant_ - start)
            throw std::runtime_error(purpose + " needs " + std::to_string(bytes) +
                                     " bytes beyond the fixed grant of " + std::to_string(grant_));
        used_ = start + bytes;
        return block_.get() + start;
    }
    // A bump arena cannot reuse blocks; released blocks stay counted.
    void release(void*) override {}
    uint64_t used_bytes() const override { return used_; }
    uint64_t grant_bytes() const override { return grant_; }
    uint64_t high_water_bytes() const override { return used_; }
};

} // namespace muxrt
