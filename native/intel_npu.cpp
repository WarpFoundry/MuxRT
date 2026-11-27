// Intel Level Zero device worker. Each process owns one compiled graph and command queue.
#include <level_zero/ze_graph_ext.h>
#include <nlohmann/json.hpp>
#include <openssl/sha.h>
#include <sys/resource.h>
#include <unistd.h>

#include <cerrno>
#include <map>
#include <vector>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <sstream>

using Json = nlohmann::json;
using Clock = std::chrono::steady_clock;
using std::runtime_error;

static void check(ze_result_t status, const char* operation) {
    if (status != ZE_RESULT_SUCCESS) {
        std::ostringstream error;
        error << operation << " returned Level Zero status 0x" << std::hex << status;
        throw runtime_error(error.str());
    }
}

struct Device {
    ze_driver_handle_t driver{};
    ze_device_handle_t handle{};
    ze_graph_dditable_ext_t* api{};
    uint32_t version{};
    std::string name;
    std::string pci_id;
};

static Device discover(const std::string& bdf) {
    auto sys = std::filesystem::path("/sys/bus/pci/devices") / bdf;
    for (const auto& entry : std::filesystem::directory_iterator(sys / "accel")) {
        auto node = std::filesystem::path("/dev/accel") / entry.path().filename();
        if (access(node.c_str(), R_OK | W_OK) != 0)
            throw std::system_error(errno, std::generic_category(), node.string());
    }
    std::string expected;
    std::ifstream(sys / "device") >> expected;
    unsigned id = std::stoul(expected, nullptr, 16);
    check(zeInit(ZE_INIT_FLAG_VPU_ONLY), "initialize NPU driver");
    uint32_t count = 0;
    check(zeDriverGet(&count, nullptr), "count drivers");
    std::vector<ze_driver_handle_t> drivers(count);
    check(zeDriverGet(&count, drivers.data()), "enumerate drivers");
    std::vector<Device> matches;
    for (auto driver : drivers) {
        uint32_t n = 0;
        check(zeDeviceGet(driver, &n, nullptr), "count devices");
        std::vector<ze_device_handle_t> devices(n);
        check(zeDeviceGet(driver, &n, devices.data()), "enumerate devices");
        for (auto handle : devices) {
            ze_device_properties_t props{ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES};
            check(zeDeviceGetProperties(handle, &props), "read device");
            if (props.type != ZE_DEVICE_TYPE_VPU || props.vendorId != 0x8086 || props.deviceId != id)
                continue;
            ze_pci_ext_properties_t pci{ZE_STRUCTURE_TYPE_PCI_EXT_PROPERTIES};
            if (zeDevicePciGetPropertiesExt(handle, &pci) == ZE_RESULT_SUCCESS) {
                char actual[32];
                auto a = pci.address;
                std::snprintf(actual, sizeof(actual), "%04x:%02x:%02x.%x", a.domain, a.bus, a.device, a.function);
                if (bdf != actual) continue;
            } else {
                size_t identical = 0;
                for (auto& entry : std::filesystem::directory_iterator("/sys/class/accel")) {
                    std::string device, vendor;
                    std::ifstream(entry.path() / "device/device") >> device;
                    std::ifstream(entry.path() / "device/vendor") >> vendor;
                    if (device == expected && vendor == "0x8086") ++identical;
                }
                if (identical != 1) continue;
            }
            matches.push_back({driver, handle, nullptr, 0, props.name, "0x8086:" + expected});
        }
    }
    if (matches.size() != 1) throw runtime_error("cannot uniquely resolve Intel NPU " + bdf);
    Device device = matches.front();
    uint32_t n = 0;
    check(zeDriverGetExtensionProperties(device.driver, &n, nullptr), "count extensions");
    std::vector<ze_driver_extension_properties_t> extensions(n);
    check(zeDriverGetExtensionProperties(device.driver, &n, extensions.data()), "enumerate extensions");
    for (const auto& ext : extensions)
        if (std::string(ext.name) == ZE_GRAPH_EXT_NAME) device.version = ext.version;
    if (ZE_MAJOR_VERSION(device.version) != 1) throw runtime_error("requires Intel graph extension v1");
    void* table = nullptr;
    check(zeDriverGetExtensionFunctionAddress(device.driver, ZE_GRAPH_EXT_NAME, &table), "load graph API");
    if (!table) throw runtime_error("driver supplied no graph API");
    device.api = static_cast<ze_graph_dditable_ext_t*>(table);
    return device;
}

struct Tensor {
    std::string name;
    std::vector<uint32_t> shape;
    bool input;
    size_t count;
    void* buffer{};
};

// Named flat buffers are borrowed only for this synchronous submission.
struct GraphBuffer {
    const char* name;
    void* data;
    size_t bytes;
};

class Graph {
    Device device;
    ze_context_handle_t context{};
    ze_command_queue_handle_t queue{};
    ze_command_list_handle_t list{};
    ze_graph_handle_t graph{};
    std::vector<Tensor> tensors;
    std::vector<uint8_t> binary;
    size_t submitted = 0;
    uint32_t ordinal = 0;

    void execute() {
        check(zeCommandQueueExecuteCommandLists(queue, 1, &list, nullptr), "submit graph");
        check(zeCommandQueueSynchronize(queue, UINT64_MAX), "wait for NPU completion");
    }

    void bind(uint32_t index) {
        ze_graph_argument_properties_t p{ZE_STRUCTURE_TYPE_GRAPH_ARGUMENT_PROPERTIES};
        check(device.api->pfnGetArgumentProperties(graph, index, &p), "read tensor metadata");
        if (p.devicePrecision != ZE_GRAPH_ARGUMENT_PRECISION_FP32)
            throw runtime_error("unsupported graph tensor precision for " + std::string(p.name));
        size_t rank;
        switch (p.deviceLayout) {
            case ZE_GRAPH_ARGUMENT_LAYOUT_NCHW: rank = 4; break;
            case ZE_GRAPH_ARGUMENT_LAYOUT_CHW: rank = 3; break;
            case ZE_GRAPH_ARGUMENT_LAYOUT_NC:
            case ZE_GRAPH_ARGUMENT_LAYOUT_HW: rank = 2; break;
            case ZE_GRAPH_ARGUMENT_LAYOUT_C: rank = 1; break;
            default: throw runtime_error("unsupported tensor layout " + std::to_string(p.deviceLayout));
        }
        Tensor t{p.name, {p.dims, p.dims + rank}, p.type == ZE_GRAPH_ARGUMENT_TYPE_INPUT, 1};
        for (auto dim : t.shape) {
            if (!dim || t.count > SIZE_MAX / sizeof(float) / dim) throw runtime_error("invalid tensor extent");
            t.count *= dim;
        }
        tensors.push_back(t);
        ze_host_mem_alloc_desc_t alloc{ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC};
        auto& buffer = tensors.back().buffer;
        check(zeMemAllocHost(context, &alloc, t.count * sizeof(float), 64, &buffer), "allocate NPU-visible tensor");
        check(device.api->pfnSetArgumentValue(graph, index, buffer), "bind tensor");
    }

public:
    explicit Graph(Device dev) : device(dev) {}
    Graph(const Graph&) = delete;
    ~Graph() {
        if (list) zeCommandListDestroy(list);
        if (queue) zeCommandQueueDestroy(queue);
        if (graph) device.api->pfnDestroy(graph);
        for (const auto& t : tensors) if (t.buffer) zeMemFree(context, t.buffer);
        if (context) zeContextDestroy(context);
    }

    Json load(const Json& options) {
        auto minimum = options.at("min_graph_version").get<std::vector<unsigned>>();
        if (minimum.size() != 2 || ZE_MAJOR_VERSION(device.version) != minimum[0] ||
            ZE_MINOR_VERSION(device.version) < minimum[1] || options.at("pci_id") != device.pci_id)
            throw runtime_error("incompatible device or graph extension version");
        std::ifstream file(options.at("blob").get<std::string>(), std::ios::binary);
        if (!file) throw runtime_error("cannot read NPU graph");
        binary.assign(std::istreambuf_iterator<char>(file), {});
        unsigned char digest[SHA256_DIGEST_LENGTH];
        SHA256(binary.data(), binary.size(), digest);
        char hex[2 * SHA256_DIGEST_LENGTH + 1];
        for (size_t i = 0; i < sizeof(digest); ++i) std::snprintf(hex + 2*i, 3, "%02x", digest[i]);
        if (options.at("sha256") != hex) throw runtime_error("NPU graph digest mismatch");

        ze_context_desc_t ctx{ZE_STRUCTURE_TYPE_CONTEXT_DESC};
        check(zeContextCreate(device.driver, &ctx, &context), "create context");
        uint32_t n = 0;
        check(zeDeviceGetCommandQueueGroupProperties(device.handle, &n, nullptr), "count queue groups");
        std::vector<ze_command_queue_group_properties_t> groups(n, {ZE_STRUCTURE_TYPE_COMMAND_QUEUE_GROUP_PROPERTIES});
        check(zeDeviceGetCommandQueueGroupProperties(device.handle, &n, groups.data()), "read queue groups");
        while (ordinal < n && !(groups[ordinal].flags & ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COMPUTE)) ++ordinal;
        if (ordinal == n) throw runtime_error("no NPU compute queue");
        ze_command_queue_desc_t q{ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC};
        q.ordinal = ordinal;
        check(zeCommandQueueCreate(context, device.handle, &q, &queue), "create queue");
        ze_command_list_desc_t l{ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC};
        l.commandQueueGroupOrdinal = ordinal;
        check(zeCommandListCreate(context, device.handle, &l, &list), "create list");

        ze_graph_desc_t desc{ZE_STRUCTURE_TYPE_GRAPH_DESC};
        desc.format = ZE_GRAPH_FORMAT_NATIVE;
        desc.inputSize = binary.size();
        desc.pInput = binary.data();
        check(device.api->pfnCreate(context, device.handle, &desc, &graph), "load native graph");
        ze_graph_properties_t props{ZE_STRUCTURE_TYPE_GRAPH_PROPERTIES};
        check(device.api->pfnGetProperties(graph, &props), "read graph properties");
        Json ports = Json::object();
        for (uint32_t i = 0; i < props.numGraphArgs; ++i) {
            bind(i);
            const auto& t = tensors.back();
            ports[t.name] = {{"direction",t.input ? "input" : "output"},{"shape",t.shape},{"dtype","fp32"}};
        }
        if (options.at("ports") != ports) {
            throw runtime_error("compiled graph signature differs from manifest: " + ports.dump());
        }
        auto stages = ZE_GRAPH_STAGE_COMMAND_LIST_INITIALIZE;
        if (device.version >= ZE_GRAPH_EXT_VERSION_1_8) {
            ze_graph_properties_2_t extended{ZE_STRUCTURE_TYPE_GRAPH_PROPERTIES_2};
            check(device.api->pfnGetProperties2(graph, &extended), "read initialization stages");
            stages = extended.initStageRequired;
        }
        if (stages & ZE_GRAPH_STAGE_INITIALIZE) check(device.api->pfnGraphInitialize(graph), "initialize graph");
        if (stages & ZE_GRAPH_STAGE_COMMAND_LIST_INITIALIZE) {
            check(device.api->pfnAppendGraphInitialize(list, graph, nullptr, 0, nullptr), "record initialization");
            check(zeCommandListClose(list), "close initialization list");
            execute();
            check(zeCommandListReset(list), "reset initialization list");
        }
        check(device.api->pfnAppendGraphExecute(list, graph, nullptr, nullptr, 0, nullptr), "record execution");
        check(zeCommandListClose(list), "close execution list");
        return {{"device",device.name},{"queue_ordinal",ordinal},{"sha256",hex},{"ports",ports}};
    }

    void run_buffers(const GraphBuffer* buffers, size_t count) {
        if (count != tensors.size()) throw runtime_error("incorrect number of graph buffers");
        std::vector<std::pair<const Tensor*, const GraphBuffer*>> outputs;
        for (const auto& t : tensors) {
            const auto* port = std::find_if(buffers, buffers + count, [&](const GraphBuffer& b) {
                return b.name && t.name == b.name;
            });
            if (port == buffers + count || !port->data || port->bytes != t.count * sizeof(float))
                throw runtime_error("invalid buffer for " + t.name);
            if (t.input) std::memcpy(t.buffer, port->data, port->bytes);
            else outputs.emplace_back(&t, port);
        }
        execute();
        for (auto [tensor, port] : outputs) std::memcpy(port->data, tensor->buffer, port->bytes);
    }

    Json infer(const Json& inputs) {
        size_t bound = 0;
        for (const auto& t : tensors) {
            if (!t.input) continue;
            const auto& x = inputs.at(t.name);
            const auto& values = x.at("values");
            if (x.at("shape") != t.shape || !values.is_array() || values.size() != t.count)
                throw runtime_error("input shape mismatch: " + t.name);
            float* dst = static_cast<float*>(t.buffer);
            for (size_t i = 0; i < t.count; ++i) {
                dst[i] = values.at(i).get<float>();
                if (!std::isfinite(dst[i])) throw runtime_error("non-finite tensor input");
            }
            ++bound;
        }
        if (bound != inputs.size()) throw runtime_error("unexpected tensor input");
        const auto start = Clock::now();
        execute();
        const auto us = std::chrono::duration_cast<std::chrono::microseconds>(Clock::now()-start).count();
        Json output = Json::object();
        for (const auto& t : tensors) {
            if (t.input) continue;
            const float* values = static_cast<const float*>(t.buffer);
            output[t.name] = {{"shape",t.shape},{"values",std::vector<float>(values, values+t.count)}};
        }
        rusage usage{};
        getrusage(RUSAGE_SELF, &usage);
        return {{"phase","npu_graph"},{"work",{{"unit","graphs"},{"count",1}}},{"output",{{"tensors",output}}},
                {"telemetry",{{"worker_pid",getpid()},{"worker_peak_rss_kib",usage.ru_maxrss},{"completed_submissions",++submitted},{"submit_and_wait_us",us},{"queue_ordinal",ordinal}}}};
    }
};

#ifdef EDGE_GRAPH_LIBRARY
// Error text is owned by the calling thread and valid until its next graph operation.
static thread_local std::string last_error;

extern "C" const char* edge_graph_open(const char* bdf, const char* options, Graph** out) {
    try {
        auto graph = std::make_unique<Graph>(discover(bdf));
        graph->load(Json::parse(options));
        *out = graph.release();
        return nullptr;
    } catch (const std::exception& e) { last_error = e.what(); return last_error.c_str(); }
}

extern "C" const char* edge_graph_run(Graph* graph, const GraphBuffer* buffers, size_t count) {
    try {
        graph->run_buffers(buffers, count);
        return nullptr;
    } catch (const std::exception& e) { last_error = e.what(); return last_error.c_str(); }
}

extern "C" void edge_graph_close(Graph* graph) { delete graph; }
#else
static void serve() {
    std::unique_ptr<Graph> graph;
    std::map<std::string, Json> sessions;
    std::string line;
    while (std::getline(std::cin, line)) {
        Json reply;
        bool stop = false;
        try {
            auto req = Json::parse(line);
            auto op = req.at("op").get<std::string>();
            Json result;
            if (op == "hello") result = {{"abi",1}};
            else if (op == "load") {
                const auto& plan = req.at("plan");
                auto id = plan.at("compute").at(0).get<std::string>();
                if (id.rfind("npu:", 0) != 0) throw runtime_error("requires Intel NPU plan");
                auto next = std::make_unique<Graph>(discover(id.substr(4)));
                result = next->load(plan.at("options"));
                graph = std::move(next);
            } else if (op == "open") {
                if (!graph) throw runtime_error("graph not loaded");
                auto& job = req.at("request");
                if (!sessions.emplace(job.at("id").get<std::string>(), job.at("input").at("tensors")).second)
                    throw runtime_error("duplicate session");
            } else if (op == "tick") {
                auto session = sessions.extract(req.at("id").get<std::string>());
                if (session.empty()) throw runtime_error("unknown session");
                result = graph->infer(session.mapped());
            } else if (op == "cancel") sessions.erase(req.at("id").get<std::string>());
            else if (op == "unload") { sessions.clear(); graph.reset(); stop = true; }
            else throw runtime_error("unsupported operation " + op);
            reply = {{"ok",result}};
        } catch (const std::exception& e) { reply = {{"error",e.what()}}; }
        std::cout << reply.dump() << std::endl;
        if (stop) break;
    }
}

int main(int argc, char** argv) {
    try {
        if (argc == 3 && std::string(argv[1]) == "--probe") {
            auto d = discover(argv[2]);
            std::cout << Json({{"name",d.name},{"graph_version",std::to_string(ZE_MAJOR_VERSION(d.version))+"."+std::to_string(ZE_MINOR_VERSION(d.version))}}).dump() << '\n';
        } else if (argc == 1) serve();
        else throw runtime_error("usage: edge_npu [--probe PCI_BDF]");
    } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
#endif
