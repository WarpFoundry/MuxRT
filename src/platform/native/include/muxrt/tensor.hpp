// A single dense or non-overlapping strided value in a session memory domain.
#pragma once
#include "tensor_pages.hpp"
#include <memory>
#include <numeric>
#include <tuple>

namespace muxrt::execution {
enum class DType { U8, I32, F16, BF16, F32 };
using Shape = std::vector<uint64_t>;

class TensorSpec {
    // Cached plans hand the same immutable layout to many temporary tensors.
    struct Layout {
        DType type_;
        std::string domain_;
        Shape dims_, strides_;
        uint64_t elements_ = 1, bytes_;
        bool dense_ = true;

        static uint64_t mul(uint64_t a, uint64_t b) {
            if (a && b > UINT64_MAX / a) throw std::overflow_error("tensor extent overflow");
            return a * b;
        }
        static uint64_t width(DType type) {
            switch (type) {
                case DType::U8: return 1;
                case DType::F16: case DType::BF16: return 2;
                case DType::I32: case DType::F32: return 4;
            }
            throw std::invalid_argument("unknown tensor type");
        }
        Layout(DType type, std::string domain, Shape dims, Shape strides = {})
            : type_(type), domain_(std::move(domain)), dims_(std::move(dims)), strides_(std::move(strides)) {
            if (domain_.empty()) throw std::invalid_argument("missing tensor memory domain");
            const bool implicit = strides_.empty();
            if (implicit) strides_.resize(dims_.size());
            if (strides_.size() != dims_.size()) throw std::invalid_argument("stride rank mismatch");
            for (size_t i = dims_.size(); i-- > 0;) {
                if (!dims_[i]) throw std::invalid_argument("zero tensor dimension");
                if (implicit) strides_[i] = elements_;
                if (dims_[i] > 1 && strides_[i] != elements_) dense_ = false;
                elements_ = mul(elements_, dims_[i]);
            }
            uint64_t span = elements_;
            if (!dense_) {
                std::vector<size_t> axes(dims_.size());
                std::iota(axes.begin(), axes.end(), 0);
                std::sort(axes.begin(), axes.end(), [&](size_t i, size_t j) { return strides_[i] < strides_[j]; });
                span = 1;
                for (size_t i : axes) {
                    if (dims_[i] == 1) continue;
                    if (strides_[i] < span) throw std::invalid_argument("overlapping or unsupported strides");
                    auto extra = mul(dims_[i] - 1, strides_[i]);
                    if (extra > UINT64_MAX - span) throw std::overflow_error("tensor span overflow");
                    span += extra;
                }
            }
            bytes_ = mul(span, width(type_));
        }
    };
    std::shared_ptr<const Layout> layout_;
public:
    TensorSpec(DType type, std::string domain, Shape dims, Shape strides = {})
        : layout_(std::make_shared<const Layout>(type, std::move(domain),
                                                 std::move(dims), std::move(strides))) {}
    const Shape& shape() const { return layout_->dims_; }
    const Shape& strides() const { return layout_->strides_; } // in elements
    const std::string& domain() const { return layout_->domain_; }
    DType dtype() const { return layout_->type_; }
    bool contiguous() const { return layout_->dense_; }
    uint64_t elements() const { return layout_->elements_; }
    uint64_t bytes() const { return layout_->bytes_; }
    bool operator<(const TensorSpec& other) const {
        if (layout_ == other.layout_) return false;
        auto fields = [](const Layout& l) {
            return std::tie(l.type_, l.domain_, l.dims_, l.strides_);
        };
        return fields(*layout_) < fields(*other.layout_);
    }
    bool operator==(const TensorSpec& other) const {
        return layout_ == other.layout_ ||
               (dtype() == other.dtype() && domain() == other.domain() &&
                shape() == other.shape() && strides() == other.strides());
    }
};

class Tensor {
    TensorSpec spec_;
    std::optional<Buffer> buffer_;
    std::shared_ptr<PagedRow> row_;
    friend struct TensorOp;
    void commit() noexcept { if (row_) row_->commit(); }
public:
    Tensor(TensorSpec spec, Buffer buffer) : spec_(std::move(spec)), buffer_(std::move(buffer)) {
        if (buffer_->domain() != spec_.domain()) throw std::invalid_argument("tensor memory domain mismatch");
        if (buffer_->size() < spec_.bytes()) throw std::length_error("undersized tensor storage");
    }
    Tensor(TensorSpec spec, std::shared_ptr<PagedRow> row)
        : spec_(std::move(spec)), row_(std::move(row)) {
        if (!row_ || row_->bytes()!=spec_.bytes() || row_->domain()!=spec_.domain())
            throw std::invalid_argument("incompatible tensor history");
    }
    uint64_t charge_in(const BufferArena& arena) const {
        if (row_) return row_->charge_in(arena);
        return arena.owns(*buffer_) ? BufferArena::charge(buffer_->size()) : 0;
    }
    const TensorSpec& spec() const { return spec_; }
    const PagedRow* history() const { return row_.get(); }
    const void* data() const { return row_ ? row_->data() : buffer_->data(); }
    void* writable() {
        if (!row_) return buffer_->writable();
        if (!row_.unique()) throw std::logic_error("shared tensor row");
        return row_->writable();
    }
};
} // namespace muxrt::execution
