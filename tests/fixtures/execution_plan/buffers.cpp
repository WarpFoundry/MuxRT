// One MiB grant, two live half-MiB values, seven sequential operations.
#include <muxrt/execution_plan.hpp>
#include <muxrt/step_program.hpp>
#include <muxrt/fixed_workspace.hpp>
#include <muxrt/session_slot.hpp>
#include <cassert>
#include <cstring>
#ifdef __CUDACC__
#include <muxrt/cuda_resident_pool.hpp>
#include <cuda_bf16.h>
using Scalar = __nv_bfloat16;
static void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
__global__ void fill(const Scalar* x, Scalar* y, size_t count) {
    size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) y[i] = Scalar(x ? float(x[i]) + 1.f : float(i % 16));
}
#else
using Scalar = uint16_t;
#endif

using namespace muxrt::execution;
using muxrt::Json;
using Engine = PlanModel<Buffer>;
constexpr uint64_t MiB = 1 << 20;

static std::shared_ptr<muxrt::ProgramMemory> pool() {
#ifdef __CUDACC__
    return std::make_shared<muxrt::CudaResidentPool>("cuda:0", 1);
#else
    auto p = std::make_shared<muxrt::HostFixedArena>();
    p->prepare({{"domain","host"},{"peak_mib",1},{"outside_pool_mib",0}});
    return p;
#endif
}

#ifdef __CUDACC__
static const std::string domain = "cuda:0";
#else
static const std::string domain = "host";
#endif

static void run(size_t bytes, bool cache, bool fits) {
    auto memory = pool();
    Json plan = Json::parse(R"({"execution_plan":{"version":1,"states":{},"tasks":{
        "run":{"entry":"loop","phases":{"loop":{"next":["loop"],"terminal":true,
        "nodes":[{"id":"0","op":"seed","reuse":"dependencies"}]}}}}}})");
    plan["session_mib"][domain] = 1;
    auto& nodes = plan["execution_plan"]["tasks"]["run"]["phases"]["loop"]["nodes"];
    for (int i = 1; i <= 6; ++i)
        nodes.push_back({{"id",std::to_string(i)},{"op","inc"},{"inputs",{std::to_string(i-1)}}});

    std::set<const void*> addresses;
    int seeds = 0;
    Engine model(plan, [&](const std::string& op, const std::string&) -> Engine::Kernel {
        return [&, seed = op == "seed"](const Engine::Frame& f) {
            if (seed) ++seeds;
            const Scalar* x = seed ? nullptr : static_cast<const Scalar*>(f.input(0).data());
            auto out = f.allocate(bytes);
            auto* y = static_cast<Scalar*>(out.writable());
            assert(y != x);
            addresses.insert(y);
            size_t n = bytes / sizeof(Scalar);
#ifdef __CUDACC__
            fill<<<(n + 255) / 256, 256>>>(x, y, n);
            check(cudaGetLastError());
#else
            for (size_t i = 0; i < n; ++i) y[i] = x ? x[i] + 1 : i % 16;
#endif
            return out;
        };
    }, [&](const std::string&, const std::string&, const Json&, uint64_t pos,
           const Buffer& result) -> Decision {
        assert(result.size() == bytes);
        std::vector<Scalar> host(bytes / sizeof(Scalar));
#ifdef __CUDACC__
        check(cudaMemcpy(host.data(), result.data(), bytes, cudaMemcpyDeviceToHost));
#else
        std::memcpy(host.data(), result.data(), bytes);
#endif
        for (size_t i = 0; i < host.size(); ++i) assert(float(host[i]) == float(i % 16 + 6));
        return pos == 3 ? Decision{"", 6} : Decision{"loop"};
    }, [cache](auto&, auto&) { return cache; }, SessionMemory(plan, domain, memory, MiB));

    auto cursor = model.start("run", nullptr);
    assert(memory->used_bytes() == MiB && cursor->temporary_slots() == 2);
    try { model.start("run", nullptr); assert(false); } catch (const std::runtime_error&) {}
    if (fits) {
        for (int i = 0; i < 4; ++i) cursor->step();
        auto stats = cursor->buffer_stats();
        if (bytes == MiB / 2) {
            assert(stats.peak == MiB && addresses.size() == 2 && seeds == 4);
            assert(stats.pressure == (cache ? 4 : 0));
        } else {
            assert(seeds == 1 && stats.pressure == 0 && addresses.size() == 3);
        }
    } else {
        try { cursor->step(); assert(false); }
        catch (const std::runtime_error& e) {
            assert(std::string(e.what()).find("contiguous") != std::string::npos);
        }
    }
    assert(cursor->buffer_stats().live == 0);
    cursor.reset();
    assert(memory->high_water_bytes() == MiB);
#ifdef __CUDACC__
    assert(memory->used_bytes() == 0);
#endif
}

static void pinned_state() {
    auto memory = pool();
    Json plan = Json::parse(R"({
        "state_spec":{"groups":[{"kind":"recurrent","layers":1,"bytes_per_seq":524288,
                                 "dtype":"bf16","format":"vector"}]},
        "execution_plan":{"version":1,"states":{"s":{"group":0,"recovery":"exact"}},
        "tasks":{"run":{"entry":"loop","phases":{"loop":{"next":["loop"],"terminal":true,
            "nodes":[{"id":"x","op":"next","reads":["s"],"write":"s"}]}}}}}})");
    plan["session_mib"][domain] = 1;
    Engine model(plan, [](auto&, auto&) -> Engine::Kernel {
        return [](const Engine::Frame& f) {
            auto result = f.allocate(MiB / 2);
            auto x = f.state(0) ? static_cast<const Scalar*>(f.state(0)->data()) : nullptr;
            auto y = static_cast<Scalar*>(result.writable());
            assert(x != y);
#ifdef __CUDACC__
            fill<<<1, 1>>>(x, y, 1);
            check(cudaGetLastError());
#else
            *y = x ? *x + 1 : 0;
#endif
            return result;
        };
    }, [](auto&, auto&, auto&, uint64_t pos, const Buffer& value) -> Decision {
        Scalar result;
#ifdef __CUDACC__
        check(cudaMemcpy(&result, value.data(), sizeof(result), cudaMemcpyDeviceToHost));
#else
        std::memcpy(&result, value.data(), sizeof(result));
#endif
        assert(float(result) == float(pos));
        return pos == 2 ? Decision{"", 2} : Decision{"loop"};
    }, {}, SessionMemory(plan, domain, memory, MiB));
    auto cursor = model.start("run", nullptr);
    cursor->step();
    {
        auto pinned = cursor->checkpoint();
        cursor->step();
        try { cursor->step(); assert(false); }
        catch (const std::runtime_error& e) {
            assert(std::string(e.what()).find("contiguous") != std::string::npos);
        }
        assert(cursor->buffer_stats().live == MiB);
    }
    assert(cursor->buffer_stats().live == MiB / 2);
    assert(cursor->step().at("output") == 2);
    cursor.reset();
#ifdef __CUDACC__
    assert(memory->used_bytes() == 0);
#endif
}

static void fragmentation() {
    auto memory = pool();
    Json plan;
    plan["session_mib"][domain] = 0;
    try { SessionMemory bad(plan, domain, memory, MiB); assert(false); }
    catch (const std::invalid_argument&) {}
    plan["session_mib"][domain] = 1;
    {
        try { SessionMemory bad(plan, domain, memory, 512, {256, 512}); assert(false); }
        catch (const std::invalid_argument&) {}
        BufferArena fixed(SessionMemory(plan, domain, pool(), 1024, {512, 256}));
        auto page = fixed.allocate(256, [] {});
        auto second = fixed.claim(1, 8);
        const void* address;
        {
            auto first = fixed.claim(0, 1);
            address = first.data();
            assert(address != second.data() && address != page.data());
            assert(fixed.stats().live == 1024);
            try { fixed.claim(0, 256); assert(false); } catch (const std::logic_error&) {}
        }
        try { fixed.allocate(1, [] {}); assert(false); } catch (const std::runtime_error&) {}
        try { fixed.claim(0, 513); assert(false); } catch (const std::length_error&) {}
        assert(fixed.claim(0, 512).data() == address);
    }
    // Handles can outlive the arena, including through cross-owner assignment.
    {
        std::optional<Buffer> kept;
        std::weak_ptr<const void> reservation;
        BufferArena other(SessionMemory(plan, domain, pool(), 512));
        auto target = other.allocate(8, [] {});
        {
            BufferArena arena(SessionMemory(plan, domain, pool(), 512, {256}));
            reservation = arena.reservation();
            auto first = arena.claim(0, 128);
            kept.emplace(first);
            target = std::move(first);
            assert(!other.stats().live && arena.owns(target) && !other.owns(target));
            target = *kept;
            try { target.writable(); assert(false); } catch (const std::logic_error&) {}
            try { arena.claim(0, 1); assert(false); } catch (const std::logic_error&) {}
        }
        assert(!reservation.expired());
        auto address = kept->data();
        kept.reset();
        assert(target.writable() == address);
        target = other.allocate(1, [] {});
        assert(reservation.expired());
    }
    BufferArena arena(SessionMemory(plan, domain, memory, MiB));
    auto take = [&](uint64_t n) { return arena.allocate(n, [] {}); };
    {
        auto first = take(1);
        assert(arena.stats().live == 256);
        auto shared = first;
        try { shared.writable(); assert(false); } catch (const std::logic_error&) {}
        auto middle = take(257);
        auto tail = take(MiB - 768);
        assert(arena.stats().live == MiB);
        middle = first;
        assert(take(512).data() != tail.data());
    }
    assert(arena.stats().live == 0);
    assert(take(MiB).size() == MiB);
}

static void workspace() {
    alignas(256) unsigned char memory[2048]{};
    FixedWorkspace<uint16_t> w(sizeof memory);
    auto a = w.take(256), b = w.take(1), c = w.take(1), d = w.take(1);
    assert(!a && !w && w.bytes() == 1280);
    auto alias = b;
    std::weak_ptr<uint16_t> weak = alias;
    a.reset();
    b.reset();
    c.reset();
    d.reset();
    try { w.bind(memory, 1536); assert(false); } catch (const std::logic_error&) {}
    alias.reset();
    assert(weak.expired());
    try { w.bind(memory, 1024); assert(false); } catch (const std::invalid_argument&) {}
    try { w.bind(memory, 2304); assert(false); } catch (const std::invalid_argument&) {}
    try { w.bind(memory + 2, 1536); assert(false); } catch (const std::invalid_argument&) {}
    w.bind(memory, 1536);
    assert(w && w.bytes() == 1536);
    try { w.bind(memory, 1536); assert(false); } catch (const std::logic_error&) {}
    try { w.take(0); assert(false); } catch (const std::length_error&) {}
    try { w.take(UINT64_MAX); assert(false); } catch (const std::length_error&) {}
    a = w.take(256);
    b = w.take(1);
    c = w.take(1);
    d = w.take(1);
    alias = b;
    b.reset();
    a.reset();
    c.reset();
    try { w.take(384); assert(false); } catch (const std::runtime_error&) {}
    assert(static_cast<void*>(w.take(1).get()) == memory);
    alias.reset();
    d.reset();
    assert(static_cast<void*>(w.take(768).get()) == memory);

    using Ranges = muxrt::execution::detail::BufferRanges;
    Ranges ranges(0, 1280);
    auto large = ranges.take(512, Ranges::Fit::best);
    ranges.take(256, Ranges::Fit::best);
    auto small = ranges.take(256, Ranges::Fit::best);
    ranges.take(256, Ranges::Fit::best);
    ranges.release(large);
    ranges.release(small);
    assert(ranges.take(1, Ranges::Fit::best)->offset == 768);
}

static void serial_sessions() {
    auto backing = pool();
    auto slot = std::make_shared<muxrt::SessionSlot>(backing, MiB);
    assert(backing->used_bytes() == MiB);
    assert(!slot->used_bytes() && slot->grant_bytes() == MiB);
    try { slot->take(256, "short"); assert(false); } catch (const std::logic_error&) {}
    auto* ptr = slot->take(MiB, "first");
    try { slot->take(MiB, "overlap"); assert(false); } catch (const std::logic_error&) {}
    try { slot->release(nullptr); assert(false); } catch (const std::logic_error&) {}
    assert(slot->used_bytes() == MiB);
    slot->release(ptr);
    try { slot->release(ptr); assert(false); } catch (const std::logic_error&) {}
    assert(slot->take(MiB, "next") == ptr);
    slot->release(ptr);
    assert(slot->used_bytes() == 0 && slot->high_water_bytes() == MiB);
    assert(backing->used_bytes() == MiB);
    slot.reset();
#ifdef __CUDACC__
    assert(backing->used_bytes() == 0);
#endif
}

int main() {
    serial_sessions();
    workspace();
    fragmentation();
    pinned_state();
    run(MiB / 4, true, true);
    run(MiB / 2, false, true);
    run(MiB / 2, true, true);
    run(MiB / 2 + 2, true, false);
}
