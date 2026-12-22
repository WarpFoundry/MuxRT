// Exercise completion during preparation and at the stream command limit.
#include <muxrt/model_worker.hpp>
#include <cassert>

using muxrt::Json;

struct Fence final : muxrt::StreamFence {
    Json pending;
    Json resolve() override { return std::exchange(pending, Json(nullptr)); }
    void begin() override {}
    void finish() override { assert(pending.is_null()); }
    void cancel() noexcept override {}
};

struct Cursor final : muxrt::Session {
    Fence fence;
    unsigned submitted = 0;
    bool boundary = false;

    Json step() override {
        auto output = fence.resolve();
        if (!output.is_null()) throw Fence::Completed{std::move(output)};
        Json row = {{"phase", "compute"}, {"next_phase", "compute"},
                    {"batch_key", "compute"}, {"work", {{"unit", "step"}, {"count", 1}}}};
        if (++submitted == 2) {
            fence.pending = {{"value", submitted}};
            if (boundary) row["input_boundary"] = {{"update", true}};
        }
        return row;
    }
};

int main() {
    for (unsigned limit : {2u, 16u}) {
        Cursor cursor;
        auto rows = muxrt::detail::stream_turns(cursor, limit, &cursor.fence);
        assert(rows.size() == 2 && cursor.submitted == 2);
        assert(rows[0].contains("next_phase") && !rows[0].contains("output"));
        assert(rows[1].at("output").at("value") == 2);
        assert(!rows[1].contains("next_phase") && !rows[1].contains("batch_key"));
        assert(rows[1].at("work").at("count") == 1);
        cursor.fence.finish();
    }
    for (bool before_first : {false, true}) {
        Cursor cursor;
        cursor.boundary = true;
        if (before_first) cursor.fence.pending = {{"value", 0}};
        try {
            muxrt::detail::stream_turns(cursor, 16u, &cursor.fence);
            assert(false);
        } catch (const std::runtime_error&) {
            assert(cursor.submitted == (before_first ? 0u : 2u));
        }
    }
}
