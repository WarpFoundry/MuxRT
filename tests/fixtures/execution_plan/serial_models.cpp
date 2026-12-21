#include <muxrt/serial_models.hpp>
#include <cassert>

using namespace muxrt;

struct Echo final : Model {
    struct State final : Session {
        const Echo& owner;
        int n;
        State(const Echo& m, int v) : owner(m), n(v) {}
        void append(const Json& chunk) override { n += chunk.get<int>(); }
        Json step() override { return owner.offset + n; }
        Json step_with_budget(double ms) override { return owner.offset + n + ms; }
    };
    int offset;
    explicit Echo(int value) : offset(value) {}
    std::unique_ptr<Session> open(std::string task, Json input) override {
        if (task != "count" || input < 0) throw std::invalid_argument("bad input");
        if (input == 0) return nullptr;
        return std::make_unique<State>(*this, input.get<int>());
    }
};

template<class F>
void rejects(F f) {
    try { f(); }
    catch (const std::exception&) { return; }
    throw std::runtime_error("expected rejection");
}

int main() {
    std::unique_ptr<Session> survivor;
    {
        SerialModels group;
        group.bind("first", std::make_unique<Echo>(10), "count");
        group.bind("second", std::make_unique<Echo>(20), "count", 2);
        rejects([&] { group.bind("first", std::make_unique<Echo>(30), "count"); });
        rejects([&] { group.bind("third", nullptr, "count"); });
        rejects([&] { group.open("unknown", 1); });
        rejects([&] { group.open("first", -1); });
        rejects([&] { group.open("first", 0); });
        rejects([&] { group.bind("third", std::make_unique<Echo>(0), "count", 0); });
        auto first = group.open("first", 1);
        survivor = group.open("second", 2);
        auto peer = group.open("second", 8);
        assert(peer->step() == 28);
        rejects([&] { group.open("first", 2); });
        survivor->append(3);
        assert(first->step() == 11);
        assert(survivor->step_with_budget(2.5) == 27.5);
        first.reset();
        assert(group.open("first", 4)->step() == 14);
        rejects([&] { group.open("second", 2); });
        peer.reset();
        assert(group.open("second", 1)->step() == 21);
    }
    assert(survivor->step() == 25);
}
