#include <muxrt/page_table.hpp>
#include <cassert>
#include <utility>

template<class Error, class F>
void fails(F f) {
    try { f(); assert(false); } catch (const Error&) {}
}

int main() {
    muxrt::PagePool pool(4, 4);
    {
        muxrt::PageTable a(pool), b(pool);
        auto first = a.append(3);
        const auto head = first.view().ids[0];
        first.commit(3);
        fails<std::logic_error>([&] { first.commit(1); });
        auto second = b.append(1);
        assert(second.view().ids[0] != head);
        second.commit(1);
        {
            auto tentative = a.append(7);
            assert(tentative.view().committed == 3 && tentative.view().count == 3);
            assert(tentative.view().ids[0] == head && pool.available() == 0);
            fails<std::logic_error>([&] { a.append(1); });
            fails<std::length_error>([&] { b.append(4); });
            fails<std::logic_error>([&] { tentative.commit(8); });
        }
        assert(a.length() == 3 && b.length() == 1 && pool.available() == 2);
        auto draft = a.append(7);
        auto moved = std::move(draft);
        moved.commit(2);
        assert(a.length() == 5 && pool.available() == 1);
        fails<std::length_error>([&] { a.append(UINT32_MAX); });
        auto final = b.append(7);
        final.commit(0);
        assert(b.length() == 1 && pool.available() == 1);
    }
    assert(pool.available() == 4);

    muxrt::PagePool long_pool(4096, 4, 12);
    {
        muxrt::PageTable seq(long_pool);
        uintptr_t address = 0;
        unsigned moves = 0;
        for (uint32_t i = 0; i < 16384; ++i) {
            auto append = seq.append(1);
            auto view = append.view();
            auto current = reinterpret_cast<uintptr_t>(view.ids);
            moves += current != address;
            address = current;
            assert(view.count == 1 + i / 4 && view.committed == i);
            assert(view.ids[0] == 12 && view.ids[view.count - 1] == 12 + i / 4);
            assert(long_pool.available() + view.count == 4096);
            append.commit(1);
        }
        assert(moves < 32);
        fails<std::length_error>([&] { seq.append(1); });
    }
    assert(long_pool.available() == 4096);
}
