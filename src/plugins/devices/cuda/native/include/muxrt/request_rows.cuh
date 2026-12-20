#pragma once
#include <cuda_runtime.h>
#include <stdexcept>
#include <type_traits>

namespace muxrt::cuda {
// Grid Z selects one request. Pass the fixed-size descriptor by value to
// CUDA so no device scratch or host pointer table outlives the launch.
template<class Row, int Count>
struct RequestRows {
    static_assert(Count > 0 && std::is_trivially_copyable_v<Row>);
    Row rows[Count];
    __device__ Row get() const { return rows[Count==1 ? 0 : blockIdx.z]; }
};

template<int Limit, class Batch, class Bind>
auto bind_requests(const Batch& batch, Bind bind) {
    using Row = std::decay_t<decltype(bind(batch.front()))>;
    if (batch.empty() || batch.size()>Limit)
        throw std::invalid_argument("invalid CUDA request count");
    RequestRows<Row,Limit> result{};
    for (size_t i=0;i<batch.size();++i) result.rows[i]=bind(batch[i]);
    return result;
}
} // namespace muxrt::cuda
