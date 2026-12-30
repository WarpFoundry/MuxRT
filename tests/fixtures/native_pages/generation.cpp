#include <muxrt/generation.hpp>
#include <cassert>
using namespace muxrt;

struct Counter : llm::Generation {
    explicit Counter(bool mixed=false, llm::GenerationPlan plan={}, bool scored=false, uint32_t entries=0, bool from_logits=false) : Generation({8, 8, 2, 2, 3, 4, 1, mixed ? 3u : 0u, scored, 1, false, from_logits}, nullptr, std::move(plan), entries) {}
    using Generation::free_pages;
    bool fail = false;
    bool handoff = false;
    unsigned pause_decode_at = 0;
    bool yield_requested() override { return handoff; }
    unsigned pause_at = 0, expected_resume = 0;
    int device_pick = -1;
    bool omit_score = false;
    unsigned omit_pick_at = 0;
    double budget = 0;
    bool timed = false;
    std::vector<std::chrono::steady_clock::time_point> starts;
    std::vector<std::vector<float>> forward(const std::vector<llm::Row>& rows, double ms) override {
        budget = ms;
        timed = rows.front().budget_start.has_value();
        if (timed) starts.push_back(*rows.front().budget_start);
        for (const auto& row : rows) assert(row.budget_start == rows.front().budget_start);
        if (fail) throw std::runtime_error("device failed");
        std::vector<std::vector<float>> result;
        for (auto& row : rows) {
            assert(row.cache.count == (row.cache.committed + row.cache.pending + 1) / 2);
            assert((row.resume ? row.resume->layers : 0) == expected_resume);
            if (row.decode_pause && row.cache.committed == pause_decode_at) {
                *row.decode_pause = std::make_unique<llm::PrefillState>(expected_resume + 2);
                result.emplace_back();
                continue;
            }
            if (pause_at) {
                assert(row.pause);
                *row.pause = std::make_unique<llm::PrefillState>(pause_at);
                result.emplace_back();
                continue;
            }
            if (device_pick >= 0 && row.greedy_token) {
                if (row.greedy_logprob && !omit_score) *row.greedy_logprob = -float(row.cache.committed + 1);
                if (!omit_pick_at || row.cache.committed != omit_pick_at) *row.greedy_token = device_pick;
                result.emplace_back();
                continue;
            }
            std::vector<float> scores(8);
            scores[(row.tokens[row.cache.pending - 1] + 1) % 8] = 1;
            result.push_back(scores);
        }
        if (rows.front().decode_pause) expected_resume = 0;
        return result;
    }
};

template<class F>
void rejected(F f) {
    try { f(); assert(false); } catch (const std::exception&) {}
}

void check_generation_timing() {
    Json input = {{"input_ids",{1}}, {"max_new_tokens",7}, {"decode_steps","auto"}};
    const auto* flag = std::getenv("MUXRT_MEASURE_WORKER_STEPS");
    const std::string old = flag ? flag : "";
    const bool present = flag != nullptr;
    setenv("MUXRT_MEASURE_WORKER_STEPS","0",1);
    struct Measured : Counter {
        bool started = false;
        void begin_interval() override { assert(!started); started = true; }
        std::optional<int64_t> finish_interval_ns() override {
            assert(started); started = false; return 42;
        }
    };
    Measured plain;
    assert(!plain.open("generate",input)->step()["telemetry"].contains("generation_timing"));
    setenv("MUXRT_MEASURE_WORKER_STEPS","1",1);
    Measured engine;
    Counter no_clock;
    auto plain_timing = no_clock.open("generate",input)->step().at("telemetry").at("generation_timing");
    assert(!plain_timing.at("steps").at(0).contains("device_stream_ns"));
    if (present) setenv("MUXRT_MEASURE_WORKER_STEPS",old.c_str(),1);
    else unsetenv("MUXRT_MEASURE_WORKER_STEPS");
    auto left = engine.open("generate", input);
    auto right = engine.open("generate", input);
    std::vector<Session*> both{left.get(), right.get()};
    auto run = [&](std::optional<double> ms, size_t steps) {
        auto replies = ms ? engine.step_batch_with_budget(both, *ms) : engine.step_batch(both);
        assert(!std::get<Json>(replies[1])["telemetry"].contains("generation_timing"));
        auto first = std::get<Json>(replies[0]);
        const auto& t = first.at("telemetry").at("generation_timing");
        assert(t.at("width") == 2 && t.at("steps").size() == steps);
        assert(t.contains("grant_ms") == ms.has_value());
        if (ms) assert(t.at("grant_ms") == *ms);
        int64_t previous = 0;
        for (auto& step : t.at("steps")) {
            assert(step.at("device_stream_ns") == 42);
            const auto end = step.at("end_ns").get<int64_t>();
            const auto measured = step.at("forward_ns").get<int64_t>() +
                step.at("sample_ns").get<int64_t>() + step.at("commit_ns").get<int64_t>();
            assert(measured >= 0 && end >= previous + measured);
            previous = end;
        }
        assert(t.at("run_ns") >= previous);
        return first;
    };
    run(std::nullopt,1);
    engine.pause_decode_at = 3;
    assert(run(1000,3)["tokens"] == 2);
    engine.pause_decode_at = 0;
    engine.expected_resume = 2;
    assert(run(0,1)["tokens"] == 1);
    engine.expected_resume = 0;
    assert(run(1000,3)["output"]["token_ids"] == Json::array({2,3,4,5,6,7,0}));
}

void check_auto_decode() {
    using namespace std::chrono;
    llm::DecodeWindow window(15.0);
    const auto start = *window.start;
    assert(window.fits(start + milliseconds(5)));
    assert(window.fits(start + milliseconds(7)));
    assert(!window.fits(start + milliseconds(10))); // reserve the slowest step, including ties
    llm::DecodeWindow resumed(10.);
    resumed.carried = 6.;
    assert(resumed.fits(*resumed.start + milliseconds(1)));
    assert(resumed.slowest == 7. && resumed.carried == 0.);
    assert(!resumed.fits(*resumed.start + milliseconds(3)));
    llm::DecodeWindow tight(8.);
    tight.carried = 6.;
    assert(!tight.fits(*tight.start + milliseconds(1)));
    Counter engine;
    Json input = {{"input_ids",{1}}, {"max_new_tokens",7}, {"decode_steps","auto"}};
    {
        auto row = engine.open("generate", input);
        assert(row->step()["next_phase"] == "decode_auto");
        assert(row->step()["tokens"] == 1);
        assert(row->step_with_budget(0)["tokens"] == 1);
        engine.handoff = true;
        assert(row->step_with_budget(1000)["tokens"] == 1);
        engine.handoff = false;
        engine.starts.clear();
        const auto done = row->step_with_budget(1000);
        assert(done["tokens"] == 3 && done["output"]["token_ids"] == Json::array({2,3,4,5,6,7,0}));
        assert(engine.starts.size() == 3 && engine.starts.front() == engine.starts[1] &&
               engine.starts.front() == engine.starts[2]);
    }
    {
        auto left = engine.open("generate", input);
        auto fixed = input;
        fixed["decode_steps"] = 4;
        auto right = engine.open("generate", fixed);
        std::vector<Session*> both{left.get(), right.get()};
        engine.step_batch(both);
        for (const auto& r : engine.step_batch_with_budget(both, 1000))
            assert(std::get<Json>(r)["tokens"] == 1);
        for (const auto& r : engine.step_batch(both)) assert(std::get<Json>(r)["tokens"] == 1);
        assert(left->step_with_budget(1000)["tokens"] == 1);
    }
    {
        auto left = engine.open("generate", input);
        auto right = engine.open("generate", input);
        std::vector<Session*> both{left.get(), right.get()};
        engine.step_batch(both);
        engine.pause_decode_at = 3;
        for (const auto& r : engine.step_batch_with_budget(both, 1000)) {
            const auto& result = std::get<Json>(r);
            assert(result["phase"] == "decode_layers" && result["tokens"] == 2);
            assert(result["telemetry"]["cached_tokens"] == 3);
        }
        engine.expected_resume = 2;
        for (const auto& r : engine.step_batch_with_budget(both, 1000)) {
            const auto& paused = std::get<Json>(r);
            assert(paused["next_phase"] == "decode_auto_resume");
            assert(paused["telemetry"]["completed_layers"] == 4);
            assert(paused["telemetry"]["cached_tokens"] == 3);
        }
        engine.pause_decode_at = 0;
        engine.expected_resume = 4;
        for (const auto& r : engine.step_batch_with_budget(both, 1000)) {
            assert(std::get<Json>(r)["tokens"] == 4);
            assert(std::get<Json>(r)["output"]["token_ids"] == Json::array({2,3,4,5,6,7,0}));
        }
    }
    {
        auto row = engine.open("generate", input);
        row->step();
        engine.pause_decode_at = 1;
        assert(row->step_with_budget(1000)["next_phase"] == "decode_auto_resume");
        engine.pause_decode_at = 0;
        engine.expected_resume = 2;
        engine.handoff = true;
        assert(row->step_with_budget(1000)["tokens"] == 1);
        engine.handoff = false;
        assert(row->step_with_budget(1000)["tokens"] == 5);
    }
    for (bool timed : {false, true}) {
        auto left = engine.open("generate", input);
        auto right = engine.open("generate", input);
        std::vector<Session*> both{left.get(),right.get()};
        engine.step_batch(both);
        engine.pause_decode_at = 1;
        if (timed) engine.step_batch_with_budget(both, 1000);
        else engine.step_batch(both);
        engine.pause_decode_at = 0;
        engine.expected_resume = 2;
        if (timed) {
            right.reset(); // changed width despite now owning every active session
            assert(left->step_with_budget(1000)["tokens"] == 1);
        } else {
            for (const auto& r : engine.step_batch_with_budget(both, 1000))
                assert(std::get<Json>(r)["tokens"] == 1);
        }
    }
    {
        input["stream"] = true;
        auto row = engine.open("generate", input);
        assert(row->step()["next_phase"] == "decode");
        assert(row->step_with_budget(1000)["delta"]["index"] == 1);
    }
}

void check_turn_rollback() {
    Counter model;
    model.device_pick = 4;
    model.omit_pick_at = 2;
    Json input = {{"input_ids",{1}}, {"max_new_tokens",5}, {"decode_steps",4}};
    {
        auto left = model.open("generate", input);
        auto right = model.open("generate", input);
        std::vector<Session*> rows{left.get(), right.get()};
        model.step_batch(rows);
        // The first decode consumes the rest of the page. The second
        // reserves new pages but returns neither logits nor a fresh pick.
        // A stale pick from the first decode must not validate the second.
        rejected([&] { model.step_batch(rows); });
        assert(model.free_pages() == 6);
        model.omit_pick_at = 0;
        for (const auto& r : model.step_batch(rows)) {
            const auto& reply = std::get<Json>(r);
            assert(reply.at("tokens") == 3);
            assert(reply.at("output").at("token_ids") == Json::array({4,4,4,4,4}));
        }
    }
    assert(model.free_pages() == 8);
}

void check_decode_steps() {
    Counter engine;
    Json input = {{"input_ids",{1}}, {"max_new_tokens",7}, {"decode_steps",4}};
    for (auto cap : Json::array({0,-1,9,2.5,true,nullptr,"2",4294967297ULL})) {
        auto bad = input;
        bad["decode_steps"] = cap;
        rejected([&] { engine.open("generate", bad); });
    }
    {
        auto seq = engine.open("generate", input);
        assert(seq->step()["tokens"] == 1); // prefill always has its own receipt
        auto burst = seq->step();
        assert(burst["tokens"] == 4 && burst["work"]["count"] == 4);
        assert(burst["next_phase"] == "decode_4" && burst["batch_key"] == "decode");
        assert(burst["telemetry"]["cached_tokens"] == 5 && !burst.contains("output"));
        auto done = seq->step();
        assert(done["tokens"] == 2 && done["output"]["token_ids"] == Json::array({2,3,4,5,6,7,0}));
    }
    {
        auto short_row = input;
        short_row["decode_steps"] = 2;
        short_row["stop_ids"] = {5};
        auto left = engine.open("generate", input);
        auto right = engine.open("generate", short_row);
        std::vector<Session*> both{left.get(), right.get()};
        engine.step_batch(both);
        for (const auto& r : engine.step_batch(both)) assert(std::get<Json>(r)["tokens"] == 2);
        auto end = engine.step_batch(both);
        assert(std::get<Json>(end[0])["tokens"] == 1 && !std::get<Json>(end[0]).contains("output"));
        assert(std::get<Json>(end[1])["output"]["token_ids"] == Json::array({2,3,4,5}));
        right.reset();
        assert(left->step()["tokens"] == 3);
    }
    {
        auto seq = engine.open("generate", input);
        seq->step();
        assert(seq->step_with_budget(1.0)["tokens"] == 1);
        engine.handoff = true;
        assert(seq->step()["tokens"] == 1);
        engine.handoff = false;
        auto other = engine.open("generate", input);
        assert(seq->step()["tokens"] == 1); // another active session outside this turn
    }
    {
        auto seq = engine.open("generate", input);
        seq->step();
        engine.pause_decode_at = 3;
        auto paused = seq->step();
        assert(paused["phase"] == "decode_layers" && paused["tokens"] == 2);
        assert(paused["telemetry"]["completed_layers"] == 2 && paused["work"]["count"] == 2);
        engine.pause_decode_at = 0;
        engine.expected_resume = 2;
        assert(seq->step()["tokens"] == 1);
        engine.expected_resume = 0;
        assert(seq->step()["output"]["token_ids"] == Json::array({2,3,4,5,6,7,0}));
    }
    {
        auto generate = [&](unsigned cap) {
            auto sampled = input;
            sampled["temperature"] = 1.0;
            sampled["seed"] = 123;
            sampled["decode_steps"] = cap;
            auto seq = engine.open("generate", sampled);
            for (unsigned turn = 0; turn < 7; ++turn) {
                auto row = seq->step();
                if (row.contains("output")) return row.at("output");
            }
            throw std::runtime_error("nonterminating decode");
        };
        assert(generate(1) == generate(8));
    }
    {
        input["stream"] = true;
        auto seq = engine.open("generate", input);
        for (int i = 0; i < 6; ++i) {
            auto reply = seq->step();
            assert(reply["tokens"] == 1 && reply["delta"]["index"] == i);
        }
        assert(seq->step()["tokens"] == 1);
    }
    assert(engine.free_pages() == 8);
}

void check_plan() {
    using Plan = llm::GenerationPlan;
    auto layout = Plan::layout(1,2,16,"bf16","test");
    Json plan = {{"execution_plan",Plan::program(true)}, {"state_spec",layout}};
    Json input = {{"input_ids",{1}}, {"max_new_tokens",6}};
    Counter engine(false,Plan::bind(plan,layout));
    auto report = engine.load_report().at("execution_plan");
    assert(report["ir"] == plan["execution_plan"] && report["state_spec"] == layout);
    auto check = [&](Counter& model, Json request, unsigned expected) {
        auto row = model.open("generate",request);
        assert(row->step()["tokens"] == 1);
        auto reply = row->step_with_budget(1000);
        assert(reply["tokens"] == expected);
        if (expected == 5) assert(reply["output"]["token_ids"] == Json({2,3,4,5,6,7}));
    };
    check(engine,input,5);
    engine.handoff = true;
    check(engine,input,1);
    engine.handoff = false;
    auto forced = input;
    forced["decode_steps"] = 1;
    check(engine,forced,1);
    auto stream = input;
    stream["stream"] = true;
    check(engine,stream,1);
    plan["execution_plan"] = Plan::program(false);
    Counter single(false,Plan::bind(plan,layout));
    check(single,input,1);
    assert(Counter().load_report().is_null());
    auto bad = plan;
    bad["state_spec"]["groups"][0]["bytes_per_token"] = 8;
    rejected([&]{ Plan::bind(bad,layout); });
    bad = plan;
    bad["execution_plan"]["states"]["kv"]["recovery"] = "truncate";
    rejected([&]{ Plan::bind(bad,layout); });
    bad = plan;
    bad["execution_plan"]["tasks"]["generate"]["phases"]["decode"]["next"] = {"prefill"};
    rejected([&]{ Plan::bind(bad,layout); });
}

void check_scores();
static void check_continuation() {
    Counter model;
    Json request={{"input_ids",{1,2}},{"max_new_tokens",1},{"more_generation",true}};
    auto chunk=[](Json count,bool end) {
        return Json{{"data",{{"max_new_tokens",count}}},{"end",end}};
    };
    {
        auto job=model.open("generate",request);
        rejected([&] { job->append(chunk(1,true)); });
        auto first=job->step();
        assert(!first.contains("output") && !first.contains("batch_key"));
        assert(first["input_boundary"]["update"]["token_ids"]==Json::array({3}));
        assert(first["input_boundary"]["update"]["position"]==2);
        assert(model.free_pages()==7);
        rejected([&] { job->step(); });
        for (const auto& n:Json::array({0,-1,true,1.5,7,UINT64_MAX}))
            rejected([&] { job->append(chunk(n,true)); });
        rejected([&] { job->append(chunk(6,false)); });
        auto invalid=chunk(2,true);
        invalid["data"]["input_ids"]={2};
        rejected([&] { job->append(invalid); });
        assert(model.free_pages()==7);
        job->append(chunk(2,false));
        rejected([&] { job->append(chunk(1,true)); });
        assert(job->step()["phase"]=="decode");
        auto second=job->step().at("input_boundary").at("update");
        assert(second["token_ids"]==Json::array({3,4,5}) && second["position"]==4);
        job->append(chunk(4,true));
        for(int i=0;i<3;++i) assert(!job->step().contains("output"));
        assert(job->step()["output"]["token_ids"]==Json::array({3,4,5,6,7,0,1}));
    }
    assert(model.free_pages()==8);
    {
        auto job=model.open("generate",request);
        assert(job->step().contains("input_boundary"));
    }
    assert(model.free_pages()==8);
    request["stop_ids"]={3};
    assert(model.open("generate",request)->step()["output"]["token_ids"]==Json::array({3}));
    request["max_new_tokens"]=7;
    rejected([&] { model.open("generate",request); });

    Counter scored(false,{},true);
    scored.device_pick=4;
    auto job=scored.open("generate",{{"input_ids",{1}},{"max_new_tokens",2},{"stream",true},
                                     {"return_logprobs",true},{"more_generation",true}});
    assert(job->step()["delta"]["index"]==0);
    assert(job->step()["input_boundary"]["update"]["token_logprobs"]==Json::array({-1,-2}));
    job->append(chunk(2,true));
    assert(job->step()["delta"]["index"]==2);
    assert(job->step()["output"]["token_logprobs"]==Json::array({-1,-2,-3,-4}));

    // The RNG must continue from the same draw even when one member of
    // a batch parks and its sibling runs to completion in the meantime.
    Json sampled={{"input_ids",{1}},{"max_new_tokens",8},{"temperature",1.0},{"seed",17}};
    auto full=model.open("generate",sampled);
    sampled["max_new_tokens"]=3;
    sampled["more_generation"]=true;
    auto split=model.open("generate",sampled);
    for(int i=0;i<3;i++) {
        auto results=model.step_batch({full.get(),split.get()});
        assert(!std::get<Json>(results[0]).contains("input_boundary"));
        assert(std::get<Json>(results[1]).contains("input_boundary")==(i==2));
    }
    for(int i=0;i<4;i++) full->step();
    auto baseline=full->step().at("output");
    full.reset();
    split->append(chunk(5,true));
    for(int i=0;i<4;i++) split->step();
    assert(split->step().at("output")==baseline);
}

void check_prefix_host() {
    struct Memory : llm::PrefixTransfer {
        unsigned char data[8]{};
        bool fail = false;
        void copy_prefix(PageView pages, unsigned char* host, bool restore) override {
            assert(pages.width==2 && pages.count==2);
            for (unsigned i=0; i<pages.count; ++i) {
                auto& value = data[pages.ids[i]];
                if (restore) value = host[i];
                else host[i] = value;
                if (fail) throw std::runtime_error("interrupted transfer");
            }
        }
    } memory;
    PagePool pool(8,2,0);
    llm::PrefixCache cache(pool,1,true);
    cache.enable_host(memory,2,1);
    std::vector<int32_t> ids{1,2,3,4,5,6,7};
    auto put = [&](const char* key, unsigned n=4) {
        PageTable source(pool);
        source.append(n).commit(n);
        auto pages = source.committed_view();
        for (unsigned i=0; i<pages.count; ++i) memory.data[pages.ids[i]]=80+i;
        cache.publish(source,key,2,ids,n,123);
    };
    put("a");
    put("b");
    assert(cache.host_used()==2 && pool.available()==6);
    uint64_t ns=0;
    {
        PageTable held(pool), target(pool);
        held.append(10).commit(10);
        assert(!cache.restore(target,"a",2,ids,4,true,ns));
    }
    {
        PageTable held(pool), target(pool);
        held.append(2).commit(2);
        auto other=ids;
        other[0]++;
        assert(!cache.restore(target,"a",2,other,4,true,ns));
        assert(!cache.restore(target,"a",3,ids,4,true,ns));
        assert(!cache.restore(target,"x",2,ids,4,true,ns));
        memory.fail=true;
        try { cache.restore(target,"a",2,ids,4,true,ns); assert(false); }
        catch (const std::runtime_error&) {}
        assert(target.length()==0 && pool.available()==5);
        memory.fail=false;
        assert(cache.restore(target,"a",2,ids,4,false,ns));
        assert(ns==123 && target.length()==4);
        auto restored=target.committed_view();
        assert(memory.data[restored.ids[0]]==80 && memory.data[restored.ids[1]]==81);
    }
    memory.fail=true;
    try { put("c"); assert(false); } catch (const std::runtime_error&) {}
    assert(cache.host_used()==0 && pool.available()==6);
    memory.fail=false;
    put("c",6);
    cache.make_room(8); // oversized snapshot must leave b intact
    PageTable target(pool);
    assert(!cache.restore(target,"a",2,ids,4,true,ns));
    assert(!cache.restore(target,"c",2,ids,6,true,ns));
    assert(cache.restore(target,"b",2,ids,4,true,ns));
}

void check_prefix_cost() {
    PagePool pool(12,2,0);
    llm::PrefixCache cache(pool,2,true);
    std::vector<int32_t> ids{1,2,3,4,5};
    auto put = [&](const char* key, uint32_t count, uint64_t ns) {
        PageTable source(pool);
        source.append(count).commit(count);
        cache.publish(source,key,2,ids,count,ns);
    };
    auto hit = [&](const char* key, uint32_t count, bool promote=false) {
        PageTable reader(pool);
        return cache.acquire(reader,key,2,ids,count,promote);
    };
    put("small",2,30);
    put("large",4,40);
    assert(hit("large",4)); // read-only, no bonus
    put("next",2,5); // 20 per page evicted ahead of 30
    assert(hit("small",2) && !hit("large",4));
    assert(hit("next",2,true) && hit("next",2,true)); // 20 + 3*5
    put("other",2,10);
    assert(!hit("small",2) && hit("next",2));
    cache.make_room(11);
    assert(!hit("next",2) && hit("other",2));
    for (int i=0; i<10; ++i) assert(hit("other",2,true));
    put("fresh",2,41);
    put("last",2,1); // reuse multiplier capped at four
    assert(hit("fresh",2) && !hit("other",2));
    PageTable reader(pool);
    assert(cache.acquire(reader,"last",2,ids,2,false));
    cache.make_room(12);
    assert(!hit("fresh",2) && hit("last",2) && pool.available()==11);
    assert(cache.evictions()==5);
}

void check_prefix_pressure() {
    PagePool pool(4, 2, 7);
    llm::PrefixCache cache(pool, 2);
    std::vector<int32_t> ids{1, 2, 3, 4, 5};
    for (auto scope : {"pinned", "idle"}) {
        PageTable source(pool);
        source.append(4).commit(4);
        assert(source.reclaimable_pages()==2);
        cache.publish(source,scope,2,ids,4);
        assert(source.reclaimable_pages()==0);
    }
    assert(pool.available()==0);
    {
        PageTable reader(pool);
        // Read-only hits leave LRU order unchanged.
        assert(cache.acquire(reader,"pinned",2,ids,4,false));
        cache.make_room(2);
        assert(cache.evictions()==1 && pool.available()==2);
        PageTable another(pool);
        assert(!cache.acquire(another,"idle",2,ids,4,false));
        assert(cache.acquire(another,"pinned",2,ids,4,false));
        reader.append(2).commit(2);
        assert(reader.reclaimable_pages()==1);
        cache.make_room(4);
        assert(pool.available()==1 && cache.evictions()==1);
    }
    cache.make_room(4);
    assert(pool.available()==4 && cache.evictions()==2);
}

void check_prefix_cache() {
    Counter model(false, {}, false, 1);
    Json input = {{"input_ids",{1,2,3,4,5,6}}, {"max_new_tokens",2},
                  {"kv_prefix",{{"tokens",4},{"scope","tenant"}}}};
    Counter disabled;
    rejected([&] { disabled.open("generate",input); });
    for (Json value : {Json(0),Json(3),Json(6),Json(-2),Json("4")}) {
        auto invalid = input;
        invalid["kv_prefix"]["tokens"] = value;
        rejected([&] { model.open("generate",invalid); });
    }
    {
        auto abandoned = model.open("generate",input);
        abandoned->step();
        abandoned->step();
        model.fail = true;
        rejected([&] { abandoned->step(); });
        model.fail = false;
    }
    assert(model.free_pages() == 8);
    const auto run = [&](Json request, int reuse) {
        auto seq = model.open("generate", request);
        unsigned work = 0;
        for (int i=0; i<8; ++i) {
            auto reply = seq->step();
            assert(reply["telemetry"]["reused_tokens"] == reuse);
            work += reply["work"]["count"].get<unsigned>();
            if (reply.contains("output")) {
                assert(work == 7u - reuse);
                return reply["output"];
            }
        }
        throw std::logic_error("missing output");
    };
    auto read_only = input;
    read_only["kv_prefix"]["store"] = false;
    run(read_only,0);
    assert(model.free_pages() == 8);
    auto baseline = run(input,0);
    assert(model.free_pages() == 6 && run(read_only,4) == baseline);
    auto changed = read_only;
    changed["input_ids"][0] = 7;
    run(changed,0);
    changed = read_only;
    changed["prefill_chunk"] = 2;
    run(changed,0);
    changed = read_only;
    changed["input_ids"][5] = 1;
    assert(run(changed,4) != baseline);
    auto reader = model.open("generate",read_only);
    auto other = input;
    other["kv_prefix"]["scope"] = "other";
    run(other,0);
    assert(model.free_pages() == 4);
    auto reply = reader->step();
    assert(reply["telemetry"]["reused_tokens"] == 4 && reply["telemetry"]["prefix_evictions"] == 1);
    reader.reset();
    run(read_only,0);
    run(other,4);
    // Two uncached sessions must still be able to use the full page pool.
    auto plain = input;
    plain.erase("kv_prefix");
    auto a=model.open("generate",plain), b=model.open("generate",plain);
    for (int i=0;i<3;++i) { a->step(); b->step(); }
    assert(model.free_pages()==0);
    a.reset(); b.reset();
    assert(model.free_pages()==8);
    run(read_only,0);
}

int main() {
    check_prefix_pressure();
    check_prefix_cost();
    check_prefix_host();
    check_prefix_cache();
    check_continuation();
    // Compare every split against an exhaustive search over legal grants.
    llm::Limits limits{8, 512, 1, 512, 512, 512};
    for (unsigned alignment : {1u, 3u, 16u, 64u}) {
        limits.prefill_alignment = alignment;
        for (unsigned start = 0; start < 17; ++start)
            for (unsigned left = 1; left <= 96; ++left)
                for (unsigned cap = 1; cap <= 96; ++cap) {
                    const unsigned turns = (left + cap - 1) / cap;
                    const unsigned even = (left + turns - 1) / turns;
                    unsigned expected = even;
                    int best = 100;
                    for (unsigned n = 1; n <= std::min(cap, left); ++n) {
                        if ((start + n) % alignment || (left - n + cap - 1) / cap != turns - 1)
                            continue;
                        const int distance = std::abs(int(n) - int(even));
                        if (distance < best) {
                            best = distance;
                            expected = n;
                        }
                    }
                    assert(limits.prefill_work(start, left, cap) == expected);
                }
    }
    // Dynamic programming oracle: minimize aligned turns, then choose
    // the first grant closest to the average, preferring shorter ties.
    limits.preserve_tiles = true;
    for (unsigned tile : {2u, 3u, 16u, 64u}) {
        limits.prefill_alignment = tile;
        for (unsigned cap = tile; cap <= 128; ++cap) {
            unsigned turns[513] = {};
            for (unsigned left = 1; left <= 512; ++left) {
                unsigned best = left, distance = 513;
                turns[left] = 1;
                if (left > cap) {
                    turns[left] = 513;
                    for (unsigned n = tile; n <= cap; n += tile)
                        turns[left] = std::min(turns[left], 1 + turns[left-n]);
                    unsigned target = (left + turns[left] - 1) / turns[left];
                    for (unsigned n = tile; n <= cap; n += tile) {
                        unsigned delta = std::abs(int(n) - int(target));
                        if (turns[left] == 1 + turns[left-n] && delta < distance) {
                            distance = delta;
                            best = n;
                        }
                    }
                }
                assert(limits.prefill_work(2*tile, left, cap) == best);
            }
        }
    }
    limits.prefill_alignment = 16;
    assert(limits.prefill_work(0, 254, 127) == 80);
    assert(limits.prefill_work(0, 30, 15) == 15);
    // A partial grant must not span two tiles, even on the final turn.
    for (unsigned tile : {2u, 3u, 16u, 64u}) {
        limits.prefill_alignment = tile;
        for (unsigned cap = 1; cap < tile; ++cap)
            for (unsigned start = 0; start < 2*tile; ++start)
                for (unsigned left = 1; left <= 128; ++left) {
                    unsigned take = limits.prefill_work(start, left, cap);
                    assert(take > 0 && take <= cap && take <= left);
                    assert(start / tile == (start+take-1) / tile);
                    assert(take == cap || take == left || (start+take) % tile == 0);
                }
    }
    limits.preserve_tiles = false;
    limits.prefill_alignment = 0;
    try { limits.pages(); assert(false); } catch (const std::invalid_argument&) {}
    check_scores();
    check_plan();
    check_generation_timing();
    check_auto_decode();
    check_turn_rollback();
    check_decode_steps();
    Counter model, other;
    Json prompt = {{"input_ids",{1,2,3,4,5}}, {"max_new_tokens",4}};
    rejected([&] { model.open("generate", {{"input_ids",{-1}}, {"max_new_tokens",1}}); });
    rejected([&] { model.open("generate", {{"input_ids",{1,2}}, {"max_new_tokens",8}}); });
    {
        Counter mixed(true);
        auto split=prompt;
        split["mix_prefill_decode"]=true;
        rejected([&] { model.open("generate", split); });
        auto bad=split;
        bad["mix_prefill_decode"]="yes";
        rejected([&] { mixed.open("generate", bad); });
        {
            auto smaller=split;
            smaller["prefill_chunk"]=2;
            auto capped=mixed.open("generate",smaller);
            assert(capped->step()["telemetry"]["cached_tokens"]==2);
            assert(capped->step()["telemetry"]["cached_tokens"]==3);
            assert(capped->step()["tokens"]==1);
        }
        auto decode=mixed.open("generate", {{"input_ids",{1}}, {"max_new_tokens",4},
                                           {"mix_prefill_decode",true}});
        auto first=decode->step();
        assert(first["next_phase"]=="decode" && first["batch_key"]=="mixed");
        auto incoming=mixed.open("generate",split);
        auto timed=incoming->step_with_budget(0);
        assert(timed["phase"]=="prefill" && timed["batch_key"]=="prefill");
        incoming.reset();
        incoming=mixed.open("generate",split);
        auto reserve=incoming->step();
        assert(reserve["phase"]=="reserve_pages" && reserve["work"]["count"]==2);
        assert(reserve["telemetry"]["cached_tokens"]==0 && reserve["batch_key"]=="mixed");
        assert(!reserve.contains("tokens") && mixed.free_pages()==5);
        incoming.reset();
        assert(mixed.free_pages()==7);
        incoming=mixed.open("generate",split);
        assert(incoming->step()["phase"]=="reserve_pages");
        auto pair=mixed.step_batch({decode.get(),incoming.get()});
        assert(std::get<Json>(pair[0])["phase"]=="decode");
        const auto& pending=std::get<Json>(pair[1]);
        assert(pending["phase"]=="prefill" && pending["batch_key"]=="mixed");
        assert(pending["telemetry"]["cached_tokens"]==3 && !pending.contains("tokens"));
        pair=mixed.step_batch({incoming.get(),decode.get()});
        assert(std::get<Json>(pair[0])["tokens"]==1);
        assert(std::get<Json>(pair[1])["phase"]=="decode");
        assert(decode->step()["output"]["token_ids"]==Json::array({2,3,4,5}));
        for(int i=0;i<2;++i) incoming->step();
        assert(incoming->step()["output"]["token_ids"]==Json::array({6,7,0,1}));
    }
    for (auto cap : Json::array({0, -1, 4, 2.5, false, nullptr, "2", 4294967297ULL})) {
        auto bad = prompt;
        bad["prefill_chunk"] = cap;
        rejected([&] { model.open("generate", bad); });
    }
    {
        auto split = prompt;
        split["prefill_chunk"] = 2;
        auto left = model.open("generate", split);
        auto right = model.open("generate", split);
        auto pair = model.step_batch({left.get(), right.get()});
        for (auto& result : pair) {
            auto& row = std::get<Json>(result);
            assert(row["work"]["count"] == 2 && !row.contains("tokens"));
            assert(row["telemetry"]["next_batch_work"]["units"] == 1);
        }
        model.fail = true;
        rejected([&] { model.step_batch({left.get(), right.get()}); });
        assert(model.free_pages() == 6);
        model.fail = false;
        auto retry = left->step();
        assert(retry["work"]["count"] == 1 && retry["telemetry"]["cached_tokens"] == 3);
        assert(retry["telemetry"]["next_batch_work"]["units"] == 2);
        auto final = left->step();
        assert(final["batch_key"] == "decode" && final["tokens"] == 1);
        left->step();
        left->step();
        assert(left->step()["output"]["token_ids"] == Json::array({6,7,0,1}));
    }
    assert(model.free_pages() == 8);
    {
        // Pending pages stay owned across a handoff. A cancelled sibling
        // releases its pages without advancing this session or sampling.
        Json short_input = {{"input_ids",{1,2}}, {"max_new_tokens",1}};
        auto left = model.open("generate", short_input);
        auto right = model.open("generate", short_input);
        model.pause_at = 4;
        for (const auto& item : model.step_batch({left.get(), right.get()})) {
            const auto& reply = std::get<Json>(item);
            assert(reply["phase"] == "prefill_layers" && reply["next_phase"] == "prefill");
            assert(reply["telemetry"]["cached_tokens"] == 0 && !reply.contains("tokens"));
        }
        assert(model.free_pages() == 6);
        right.reset();
        assert(model.free_pages() == 7);
        model.expected_resume = 4;
        rejected([&] { model.step_batch({left.get(), left.get()}); });
        rejected([&] { left->step(); }); // no new layers
        model.fail = true;
        rejected([&] { left->step(); });
        model.fail = false;
        model.pause_at = 12;
        auto next = left->step();
        assert(next["work"]["count"] == 8 && next["telemetry"]["completed_layers"] == 12);
        assert(model.free_pages() == 7);
        model.expected_resume = 12;
        model.pause_at = 0;
        auto done = left->step();
        assert(done["telemetry"]["cached_tokens"] == 2 && done["output"]["token_ids"] == Json::array({3}));
        model.expected_resume = 0;
    }
    assert(model.free_pages() == 8);
    auto a = model.open("generate", prompt);
    auto b = model.open("generate", prompt);
    rejected([&] { model.open("generate", prompt); });
    rejected([&] { other.step_batch({a.get()}); });
    rejected([&] { model.step_batch({a.get(), b.get()}); });
    assert(model.free_pages() == 8);
    for (auto* state : {a.get(), b.get()}) {
        auto first = state->step();
        assert(first["phase"] == "prefill" && first["batch_key"] == "prefill");
        assert(first["telemetry"]["next_batch_work"]["units"] == 2);
    }
    assert(model.free_pages() == 4);
    model.fail = true;
    rejected([&] { model.step_batch({a.get(), b.get()}); });
    assert(model.free_pages() == 4);
    model.fail = false;
    auto pair = model.step_batch_with_budget({a.get(), b.get()}, 2.5);
    assert(model.timed && model.budget == 2.5 && model.free_pages() == 2);
    assert(std::get<Json>(pair[0])["batch_key"] == "decode");
    a.reset();
    assert(model.free_pages() == 5);
    assert(b->step()["phase"] == "decode");
    assert(!model.timed && model.budget == 0);
    b->step_with_budget(0);
    assert(model.timed && model.budget == 0);
    assert(b->step()["output"]["token_ids"] == Json::array({6,7,0,1}));
    b.reset();
    assert(model.free_pages() == 8);
    auto stop = model.open("generate", {{"input_ids",{1}}, {"stop_ids",{2}}, {"max_new_tokens",2}});
    assert(stop->step()["output"]["token_ids"] == Json::array({2}));
    model.device_pick = 8;
    auto fast = model.open("generate", {{"input_ids",{1}}, {"max_new_tokens",1}});
    rejected([&] { fast->step(); });
    model.device_pick = 4;
    assert(fast->step()["output"]["token_ids"] == Json::array({4}));
    fast.reset();
    auto sampled = model.open("generate", {{"input_ids",{1}}, {"temperature",1.0},
                                           {"top_k",1}, {"max_new_tokens",1}});
    assert(sampled->step()["output"]["token_ids"] == Json::array({2}));
}
void check_scores() {
    Json input={{"input_ids",{1}},{"max_new_tokens",3},{"stream",true},{"return_logprobs",true}};
    Counter host(false,{},false,0,true);
    host.device_pick=6;
    auto raw=host.open("generate",input);
    auto p=-std::log(1.+7.*std::exp(-1.));
    assert(std::abs(raw->step()["delta"]["token_logprob"].get<double>()-p)<1.e-6);
    raw->step();
    auto scored=raw->step().at("output");
    assert(scored.at("token_ids")==Json::array({2,3,4}));
    assert(scored.at("token_logprobs").size()==3);
    raw.reset();
    assert(!scored.contains("top_logprobs"));
    auto ranking=input;
    ranking["top_logprobs"]=3;
    ranking["max_new_tokens"]=2;
    ranking["more_generation"]=true;
    auto ranked=host.open("generate",ranking);
    auto first=ranked->step().at("delta");
    auto top=first.at("top_logprobs");
    assert(top.size()==3 && top[0]["token_id"]==2 && top[1]["token_id"]==0 && top[2]["token_id"]==1);
    assert(top[0]["logprob"]==first.at("token_logprob"));
    assert(std::abs(top[1]["logprob"].get<double>()-p+1)<1.e-6);
    auto boundary=ranked->step().at("input_boundary").at("update");
    assert(boundary["top_logprobs"].size()==2 && boundary["top_logprobs"][0]==top);
    ranked->append({{"data",{{"max_new_tokens",1}}},{"end",true}});
    auto out=ranked->step().at("output");
    assert(out.at("token_ids")==scored.at("token_ids"));
    assert(out.at("token_logprobs")==scored.at("token_logprobs"));
    assert(out.at("top_logprobs").size()==3 && out["top_logprobs"][2][0]["token_id"]==4);
    ranked.reset();
    for (auto n : Json::array({0,-1,9,1.5,true,nullptr,UINT64_MAX})) {
        ranking["top_logprobs"]=n;
        rejected([&]{ host.open("generate",ranking); });
    }
    ranking["top_logprobs"]=1;
    Counter device_only(false,{},true);
    rejected([&]{ device_only.open("generate",ranking); });
    ranking["return_logprobs"]=false;
    rejected([&]{ host.open("generate",ranking); });
    auto simple=host.open("generate",{{"input_ids",{1}},{"max_new_tokens",1}});
    assert(simple->step().at("output").at("token_ids")==Json::array({6}));
    Counter compact(false,{},true,0,true);
    compact.device_pick=6;
    auto direct=compact.open("generate",input);
    assert(direct->step()["delta"]["token_logprob"]==-1.f);
    compact.device_pick=-1; // Return full logits on the next step.
    assert(std::abs(direct->step()["delta"]["token_logprob"].get<double>()-p)<1.e-6);
    compact.device_pick=6;
    assert(direct->step()["output"]["token_ids"]==Json::array({6,7,6}));
    direct.reset();
    auto alternatives=input;
    alternatives["top_logprobs"]=3;
    assert(compact.open("generate",alternatives)->step()["delta"]["top_logprobs"]==top);
    Counter unsupported;
    rejected([&] { unsupported.open("generate",input); });
    Counter engine(false,{},true);
    engine.device_pick=3;
    auto request=engine.open("generate",input);
    assert(request->step()["delta"]["token_logprob"]==-1.f);
    engine.omit_score=true;
    rejected([&] { request->step(); });
    engine.omit_score=false;
    assert(request->step()["delta"]["token_logprob"]==-2.f);
    auto final=request->step().at("output");
    assert(final.at("token_logprobs")==Json::array({-1,-2,-3}));
    assert(final.at("token_ids")==Json::array({3,3,3}));
    request.reset();
    input["temperature"]=1.0;
    rejected([&] { engine.open("generate",input); });
}
