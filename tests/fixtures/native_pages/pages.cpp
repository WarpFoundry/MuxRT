#include <muxrt/page_table.hpp>
#include <cassert>
#include <utility>

template<class Error, class F>
void fails(F f) {
    try { f(); assert(false); } catch (const Error&) {}
}

void check_shared_pages() {
    muxrt::PagePool pool(5, 2, 100), other(1, 2);
    {
        muxrt::PageTable reader(pool), peer(pool), foreign(other);
        uint32_t shared;
        {
            muxrt::PageTable source(pool);
            auto draft = source.append(5);
            shared = draft.view().ids[0];
            fails<std::logic_error>([&] { reader.share_prefix(source, 2); });
            draft.commit(5);
            fails<std::logic_error>([&] { reader.share_prefix(source, 5); });
            fails<std::logic_error>([&] { reader.share_prefix(source, 6); });
            fails<std::logic_error>([&] { foreign.share_prefix(source, 2); });
            reader.share_prefix(source, 4);
            peer.share_prefix(reader, 2);
            fails<std::logic_error>([&] { reader.share_prefix(source, 2); });
            assert(pool.available() == 2);
        }
        assert(reader.length() == 4 && peer.length() == 2 && pool.available() == 3);
        {
            auto a = reader.append(3);
            auto b = peer.append(2);
            assert(pool.available() == 0);
            assert(a.view().ids[0] == shared && b.view().ids[0] == shared);
            assert(a.view().ids[2] != b.view().ids[1]);
            assert(a.view().ids[1] != b.view().ids[1]);
            b.commit(1);
            // The other suffix rolls back. The shared pages survive both operations.
        }
        assert(pool.available() == 2 && reader.length() == 4 && peer.length() == 3);
        fails<std::length_error>([&] { reader.append(5); });
        assert(reader.append(2).view().ids[0] == shared);
    }
    assert(pool.available() == 5);
}

int main() {
    check_shared_pages();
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
