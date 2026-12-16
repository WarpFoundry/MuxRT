#pragma once
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace muxrt::cuda {
namespace expert_detail {
struct ExpertTile {
    unsigned first;
    uint16_t expert;
    uint16_t count;
};
} // namespace expert_detail

// The package supplies [tokens, slots] routes. Append shared experts as
// ordinary slots with unit weight. A negative id denotes an unused slot.
struct ExpertShape {
    unsigned tokens, slots, experts, hidden, intermediate;
    float limit; // symmetric clamp before SiLU and multiplication, zero disables

    // Sparse batches pay more for padding than they save on weight reads.
    unsigned tile_capacity() const {
        const size_t routes=size_t(tokens)*slots;
        if (experts>256 || routes>4096 || routes<4*experts || tokens<16 ||
            hidden%64 || intermediate%64) return 0;
        return unsigned((routes+7)/8)+experts;
    }

    // One descriptor per warp-sized block in each of gate, up and down.
    size_t packed_index_bytes() const {
        if (hidden%256 || intermediate%256 || !scratch_bytes(false)) return 0;
        const size_t tiles=size_t(experts)*hidden*intermediate/256;
        return tiles<=UINT32_MAX ? 3*tiles*sizeof(unsigned) : 0;
    }

    // The minimum grant (grouped=false) always selects the direct path.
    size_t scratch_bytes(bool grouped=true) const {
        if (!tokens || !slots || !experts || !hidden || !intermediate ||
            hidden%8 || intermediate%8 || limit<0 || !std::isfinite(limit)) return 0;
        const size_t routes=size_t(tokens)*slots;
        // Eight output rows per block. Bound both launch grids and weight offsets.
        const size_t width=hidden>intermediate ? hidden : intermediate;
        if (routes>0x7fffffffULL/(width/8) ||
            size_t(experts)>SIZE_MAX/sizeof(uint16_t)/hidden/intermediate) return 0;
        const unsigned capacity=grouped?tile_capacity():0;
        return routes*(size_t(hidden)+intermediate)*sizeof(uint16_t)+
            (capacity?sizeof(unsigned)+capacity*sizeof(expert_detail::ExpertTile)+routes*sizeof(uint16_t):0);
    }
};

enum class ExpertPath { linear, interleaved, grouped };

// Snapshot L2 at device binding. Selection uses only the validated shape
// and scratch grant, so changing route IDs never invalidates a captured graph.
struct ExpertPlan {
    uint64_t l2_bytes=0;

    // Grouped kernels can share weights across four 8-route tiles when
    // a layer exceeds L2. Avoid the extra registers for cache-resident
    // weights or fewer than eight routes per expert on average.
    bool reuse_tiles(ExpertShape s) const {
        return l2_bytes && size_t(s.tokens)*s.slots>=8ULL*s.experts &&
               uint64_t(s.experts)*s.hidden*s.intermediate>l2_bytes/(3*sizeof(uint16_t));
    }

    ExpertPath select(ExpertShape s,size_t bytes) const {
        if (s.tile_capacity() && bytes>=s.scratch_bytes()) return ExpertPath::grouped;
        if (s.intermediate/8>65535 || s.hidden/8>65535) return ExpertPath::linear;
        const size_t routes=size_t(s.tokens)*s.slots;
        if (routes<=64 && s.tokens<=8) return ExpertPath::interleaved;

        // Budget half of L2 for a stripe of eight output columns. Each
        // distinct expert needs gate and up weights, or one down matrix.
        // Count one input vector per route even when several share a token.
        const uint64_t distinct=routes<s.experts ? routes : s.experts;
        const uint64_t gate=(16*distinct+routes)*s.hidden;
        const uint64_t down=(8*distinct+routes)*s.intermediate;
        const uint64_t budget=l2_bytes/2/sizeof(uint16_t);
        return gate<=budget && down<=budget ? ExpertPath::interleaved : ExpertPath::linear;
    }
};
} // namespace muxrt::cuda
