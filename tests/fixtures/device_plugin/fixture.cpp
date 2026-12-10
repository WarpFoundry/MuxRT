// A C++ device plugin for tests: copies the graph and writes one file per bucket.
#include <muxrt/device_plugin.hpp>

#include <cstdlib>
#include <fstream>
#include <iterator>

namespace {
const char* kFormat = "muxrt.fixture.program";

class Fixture final : public muxrt::DevicePlugin {
public:
    muxrt::Json hello() override {
        return {{"id", "native-fixture"},
                {"family", "fixture"},
                {"class", "cpu"},
                {"interfaces", {"fingerprint", "builder", "executor"}},
                {"builders",
                 {{{"name", "native-fixture"},
                   {"version", "1"},
                   {"source_formats", {"muxrt.reference"}},
                   {"program_format", kFormat}}}},
                {"program_formats", {kFormat}}};
    }

    muxrt::Json discover(muxrt::Json inventory) override {
        inventory["devices"].push_back({{"id", "native-fixture:0"}, {"family", "fixture"}});
        return inventory;
    }

    muxrt::Json fingerprint(const std::string&) override {
        const char* driver = std::getenv("FIXTURE_DRIVER");
        return {{"vendor", "muxrt"},
                {"arch", "test"},
                {"runtime", "native-fixture"},
                {"driver", driver ? driver : "1"}};
    }

    muxrt::Json build(const std::string&, const muxrt::Json& request,
                      const std::function<void(const muxrt::Json&)>& emit) override {
        const std::string out = request.at("output");
        std::ifstream graph(request.at("source").at("path").get<std::string>(), std::ios::binary);
        std::ofstream(out + "/graph.json", std::ios::binary)
            << std::string(std::istreambuf_iterator<char>(graph), {});
        muxrt::Json manifest = muxrt::program_manifest(request, kFormat, "native-fixture", "1");
        manifest["files"].push_back("graph.json");
        const auto& buckets = request.at("buckets");
        for (std::size_t i = 0; i < buckets.size(); ++i) {
            const std::string name = "bucket-" + buckets[i].dump() + ".json";
            std::ofstream(out + "/" + name) << muxrt::Json{{"bucket", buckets[i]}}.dump();
            manifest["files"].push_back(name);
            emit(muxrt::ready_event({buckets[i]}));
            emit(muxrt::progress_event(double(i + 1) / buckets.size(), "bucket " + buckets[i].dump()));
        }
        std::ofstream(out + "/program.json") << manifest.dump();
        return manifest;
    }

    muxrt::Json bind(const std::string& program, const muxrt::Json&, const muxrt::Json&) override {
        return {{"program", "/bin/true"}, {"args", {"--program", program}}, {"env", muxrt::Json::object()}};
    }
};
}  // namespace

int main() {
    Fixture plugin;
    return muxrt::serve_device_plugin(plugin);
}
