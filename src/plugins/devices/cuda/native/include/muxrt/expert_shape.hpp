#pragma once
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace muxrt::cuda {
namespace expert_detail {
struct ExpertTile {
    unsigned expert;
    int rows[8];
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
            (capacity?sizeof(unsigned)+capacity*sizeof(expert_detail::ExpertTile):0);
    }
};
} // namespace muxrt::cuda
