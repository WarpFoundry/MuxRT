// Intel Level Zero device worker. Each process owns the compiled graphs and queues of one execution plan.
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
#include <type_traits>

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
    std::string bdf;

    Json profile_target() const {
        ze_driver_properties_t properties{ZE_STRUCTURE_TYPE_DRIVER_PROPERTIES};
        check(zeDriverGetProperties(driver, &properties), "read NPU driver revision");
        return {{"queue","npu:" + bdf},{"driver_version",properties.driverVersion},
                {"graph_version",std::to_string(ZE_MAJOR_VERSION(version)) + "." +
                                 std::to_string(ZE_MINOR_VERSION(version))}};
    }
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
            matches.push_back({driver, handle, nullptr, 0, props.name, "0x8086:" + expected, bdf});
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

struct ElementType {
    const char* name;
    size_t width;
    void (*decode)(const Json&, void*);
    Json (*encode)(const void*, size_t);
};

template <typename T>
static T element(const Json& value) {
    if constexpr (std::is_floating_point_v<T>) {
        if (value.is_number()) {
            T number = value.get<T>();
            if (std::isfinite(number)) return number;
        }
    } else if (value.is_number_unsigned()) {
        auto n = value.get<uint64_t>();
        if (n <= static_cast<uint64_t>(std::numeric_limits<T>::max())) return static_cast<T>(n);
    } else if (value.is_number_integer()) {
        auto n = value.get<int64_t>();
        if (n >= static_cast<int64_t>(std::numeric_limits<T>::min()) &&
            n <= static_cast<int64_t>(std::numeric_limits<T>::max())) return static_cast<T>(n);
    }
    throw runtime_error("tensor value outside declared element type");
}

template <typename T>
static ElementType elements(const char* name) {
    return {name, sizeof(T),
            [](const Json& values, void* buffer) {
                auto* dst = static_cast<T*>(buffer);
                for (const auto& v : values) *dst++ = element<T>(v);
            },
            [](const void* buffer, size_t count) -> Json {
                const auto* data = static_cast<const T*>(buffer);
                return std::vector<T>(data, data + count);
            }};
}

static ElementType port_type(ze_graph_argument_precision_t precision) {
    switch (precision) {
        case ZE_GRAPH_ARGUMENT_PRECISION_FP32: return elements<float>("fp32");
        case ZE_GRAPH_ARGUMENT_PRECISION_INT8: return elements<int8_t>("int8");
        case ZE_GRAPH_ARGUMENT_PRECISION_UINT8: return elements<uint8_t>("uint8");
        case ZE_GRAPH_ARGUMENT_PRECISION_INT16: return elements<int16_t>("int16");
        case ZE_GRAPH_ARGUMENT_PRECISION_UINT16: return elements<uint16_t>("uint16");
        case ZE_GRAPH_ARGUMENT_PRECISION_INT32: return elements<int32_t>("int32");
        case ZE_GRAPH_ARGUMENT_PRECISION_UINT32: return elements<uint32_t>("uint32");
        default: throw runtime_error("unsupported graph tensor precision " + std::to_string(precision));
    }
}

struct Tensor {
    std::string name;
    std::vector<uint32_t> shape;
    bool input;
    ElementType type;
    size_t count;
    void* buffer{};
    size_t bytes() const { return count * type.width; }
};

// A null output destination requests the bound graph port until the next submission.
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
    uint64_t input_copied = 0, output_copied = 0;
    bool calibrated = false;
    uint32_t ordinal = 0;

    void execute() {
        check(zeCommandQueueExecuteCommandLists(queue, 1, &list, nullptr), "submit graph");
        check(zeCommandQueueSynchronize(queue, UINT64_MAX), "wait for NPU completion");
    }

    Tensor describe(uint32_t index) {
        ze_graph_argument_properties_t p{ZE_STRUCTURE_TYPE_GRAPH_ARGUMENT_PROPERTIES};
        check(device.api->pfnGetArgumentProperties(graph, index, &p), "read tensor metadata");
        size_t rank;
        switch (p.deviceLayout) {
            case ZE_GRAPH_ARGUMENT_LAYOUT_NCHW: rank = 4; break;
            case ZE_GRAPH_ARGUMENT_LAYOUT_CHW: rank = 3; break;
            case ZE_GRAPH_ARGUMENT_LAYOUT_NC:
            case ZE_GRAPH_ARGUMENT_LAYOUT_HW: rank = 2; break;
            case ZE_GRAPH_ARGUMENT_LAYOUT_C: rank = 1; break;
            default: throw runtime_error("unsupported tensor layout " + std::to_string(p.deviceLayout));
        }
        Tensor t{p.name, {p.dims, p.dims + rank}, p.type == ZE_GRAPH_ARGUMENT_TYPE_INPUT, port_type(p.devicePrecision), 1};
        for (auto dim : t.shape) {
            if (!dim || t.count > SIZE_MAX / t.type.width / dim) throw runtime_error("invalid tensor extent");
            t.count *= dim;
        }
        return t;
    }

    void bind(uint32_t index) {
        auto& t = tensors[index];
        ze_host_mem_alloc_desc_t alloc{ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC};
        auto& buffer = t.buffer;
        check(zeMemAllocHost(context, &alloc, t.bytes(), 64, &buffer), "allocate NPU-visible tensor");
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

    uint64_t context_ddr_bytes() const {
        // This ABI slot first appeared in the v1.5 extension. The Linux driver reports bytes.
        if (ZE_MINOR_VERSION(device.version) < 5 || !device.api->pfnQueryContextMemory)
            throw runtime_error("driver does not support NPU context memory profiling");
        ze_graph_memory_query_t query{};
        check(device.api->pfnQueryContextMemory(context, ZE_GRAPH_QUERY_MEMORY_DDR, &query),
              "query NPU context DDR");
        return query.allocated;
    }

    Json load(const Json& options, uint64_t budget = UINT64_MAX, Json* samples = nullptr) {
        auto sample = [&](const char* phase) {
            if (samples) (*samples)[phase] = context_ddr_bytes();
        };
        auto minimum = options.at("min_graph_version").get<std::vector<unsigned>>();
        if (minimum.size() != 2 || ZE_MAJOR_VERSION(device.version) != minimum[0] ||
            ZE_MINOR_VERSION(device.version) < minimum[1] || options.at("pci_id") != device.pci_id)
            throw runtime_error("incompatible device or graph extension version");
        calibrated = options.contains("memory_profile_target");
        if (calibrated && options.at("memory_profile_target") != device.profile_target())
            throw runtime_error("NPU memory profile target changed; regenerate the deployment catalog");
        std::ifstream file(options.at("blob").get<std::string>(), std::ios::binary | std::ios::ate);
        if (!file) throw runtime_error("cannot read NPU graph");
        auto size = file.tellg();
        if (size <= 0) throw runtime_error("empty or unreadable NPU graph");
        if (static_cast<uint64_t>(size) > budget) throw runtime_error("NPU graph exceeds resident host budget");
        binary.resize(static_cast<size_t>(size));
        file.seekg(0);
        if (!file.read(reinterpret_cast<char*>(binary.data()), size)) throw runtime_error("incomplete NPU graph");
        unsigned char digest[SHA256_DIGEST_LENGTH];
        SHA256(binary.data(), binary.size(), digest);
        char hex[2 * SHA256_DIGEST_LENGTH + 1];
        for (size_t i = 0; i < sizeof(digest); ++i) std::snprintf(hex + 2*i, 3, "%02x", digest[i]);
        if (options.at("sha256") != hex) throw runtime_error("NPU graph digest mismatch");

        ze_context_desc_t ctx{ZE_STRUCTURE_TYPE_CONTEXT_DESC};
        check(zeContextCreate(device.driver, &ctx, &context), "create context");
        sample("context_created");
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

        sample("queue_created");
        ze_graph_desc_t desc{ZE_STRUCTURE_TYPE_GRAPH_DESC};
        desc.format = ZE_GRAPH_FORMAT_NATIVE;
        desc.inputSize = binary.size();
        desc.pInput = binary.data();
        check(device.api->pfnCreate(context, device.handle, &desc, &graph), "load native graph");
        sample("graph_created");
        ze_graph_properties_t props{ZE_STRUCTURE_TYPE_GRAPH_PROPERTIES};
        check(device.api->pfnGetProperties(graph, &props), "read graph properties");
        Json ports = Json::object();
        size_t port_bytes = 0;
        for (uint32_t i = 0; i < props.numGraphArgs; ++i) {
            tensors.push_back(describe(i));
            const auto& t = tensors.back();
            if (t.bytes() > SIZE_MAX - port_bytes) throw runtime_error("graph ports too large");
            port_bytes += t.bytes();
            ports[t.name] = {{"direction",t.input ? "input" : "output"},{"shape",t.shape},{"dtype",t.type.name}};
        }
        if (options.at("ports") != ports) {
            throw runtime_error("compiled graph signature differs from manifest: " + ports.dump());
        }
        if (binary.size() > budget || port_bytes > budget - binary.size())
            throw runtime_error("NPU graph exceeds resident host budget");
        for (uint32_t i = 0; i < tensors.size(); ++i) bind(i);
        auto stages = ZE_GRAPH_STAGE_COMMAND_LIST_INITIALIZE;
        if (device.version >= ZE_GRAPH_EXT_VERSION_1_8) {
            ze_graph_properties_2_t extended{ZE_STRUCTURE_TYPE_GRAPH_PROPERTIES_2};
            check(device.api->pfnGetProperties2(graph, &extended), "read initialization stages");
            stages = extended.initStageRequired;
        }
        sample("ports_bound");
        if (stages & ZE_GRAPH_STAGE_INITIALIZE) check(device.api->pfnGraphInitialize(graph), "initialize graph");
        if (stages & ZE_GRAPH_STAGE_COMMAND_LIST_INITIALIZE) {
            check(device.api->pfnAppendGraphInitialize(list, graph, nullptr, 0, nullptr), "record initialization");
            check(zeCommandListClose(list), "close initialization list");
            execute();
            check(zeCommandListReset(list), "reset initialization list");
        }
        check(device.api->pfnAppendGraphExecute(list, graph, nullptr, nullptr, 0, nullptr), "record execution");
        check(zeCommandListClose(list), "close execution list");
        sample("ready");
        Json report = {{"device",device.name},{"queue_ordinal",ordinal},{"sha256",hex},{"ports",ports},
                       {"npu_graph_storage",{{"blob_bytes",binary.size()},{"port_bytes",port_bytes}}}};
        if (calibrated) report["npu_context_ddr_bytes"] = context_ddr_bytes();
        return report;
    }

    uint64_t warm_fixed() {
        for (const auto& t : tensors) if (t.input) std::memset(t.buffer, 0, t.bytes());
        execute();
        uint64_t port_bytes = 0;
        for (const auto& tensor : tensors) port_bytes += tensor.bytes();
        return binary.size() + std::max(port_bytes, context_ddr_bytes());
    }

    Json profile(const Json& spec) {
        Json samples = Json::object();
        auto report = load(spec, UINT64_MAX, &samples);
        for (const auto& t : tensors) if (t.input) std::memset(t.buffer, 0, t.bytes());
        execute();
        samples["after_forward"] = context_ddr_bytes();
        report["context_ddr_bytes"] = std::move(samples);
        report.update(device.profile_target());
        return report;
    }

    void copy_bytes(uint64_t* input, uint64_t* output) const {
        *input = input_copied;
        *output = output_copied;
    }

    void run_buffers(GraphBuffer* buffers, size_t count) {
        if (count != tensors.size()) throw runtime_error("incorrect number of graph buffers");
        std::vector<std::pair<const Tensor*, GraphBuffer*>> outputs;
        for (const auto& t : tensors) {
            auto* port = std::find_if(buffers, buffers + count, [&](const GraphBuffer& b) {
                return b.name && t.name == b.name;
            });
            if (port == buffers + count || (t.input && !port->data) || port->bytes != t.bytes())
                throw runtime_error("invalid buffer for " + t.name);
            if (t.input) {
                std::memcpy(t.buffer, port->data, port->bytes);
                input_copied += port->bytes;
            } else {
                outputs.emplace_back(&t, port);
            }
        }
        execute();
        for (auto [tensor, port] : outputs) {
            if (port->data) {
                std::memcpy(port->data, tensor->buffer, port->bytes);
                output_copied += port->bytes;
            } else {
                port->data = tensor->buffer;
            }
        }
    }

    // Width one preserves the raw port shape, including graphs that already accept N samples.
    void write_inputs(const Json& inputs, size_t width, size_t row) {
        size_t bound = 0;
        for (const auto& t : tensors) {
            if (!t.input) continue;
            const auto& x = inputs.at(t.name);
            const auto& values = x.at("values");
            auto shape = t.shape;
            if (width > 1) shape.front() = 1;
            if (x.at("shape") != shape || !values.is_array() || values.size() != t.count / width)
                throw runtime_error("input shape mismatch: " + t.name);
            const auto dtype = x.find("dtype");
            if (dtype == x.end() ? std::string(t.type.name) != "fp32" : *dtype != t.type.name)
                throw runtime_error("input dtype mismatch: " + t.name);
            t.type.decode(values, static_cast<uint8_t*>(t.buffer) + row * (t.bytes() / width));
            ++bound;
        }
        if (bound != inputs.size()) throw runtime_error("unexpected tensor input");
    }

    Json submit() {
        const auto start = Clock::now();
        execute();
        const auto us = std::chrono::duration_cast<std::chrono::microseconds>(Clock::now()-start).count();
        rusage usage{};
        getrusage(RUSAGE_SELF, &usage);
        Json report = {{"worker_pid",getpid()},{"worker_peak_rss_kib",usage.ru_maxrss},
                {"completed_submissions",++submitted},{"submit_and_wait_us",us},{"queue_ordinal",ordinal}};
        if (calibrated && submitted == 1) report["npu_context_ddr_bytes"] = context_ddr_bytes();
        return report;
    }

    Json submit_tensors(const Json& inputs) {
        write_inputs(inputs, 1, 0);
        return submit();
    }

    Json read_result(const Json& telemetry, size_t width, size_t row) {
        Json output = Json::object();
        for (const auto& t : tensors) {
            if (t.input) continue;
            auto shape = t.shape;
            if (width > 1) shape.front() = 1;
            const auto* data = static_cast<const uint8_t*>(t.buffer) + row * (t.bytes() / width);
            output[t.name] = {{"shape",shape},{"values",t.type.encode(data, t.count / width)}};
            // Keep the existing FP32 result shape for older clients.
            if (std::string(t.type.name) != "fp32") output[t.name]["dtype"] = t.type.name;
        }
        return {{"phase","npu_graph"},{"work",{{"unit",width == 1 ? "graphs" : "samples"},{"count",1}}},{"output",{{"tensors",output}}},
                {"telemetry",telemetry}};
    }

    Json infer(const Json& inputs) {
        return read_result(submit_tensors(inputs), 1, 0);
    }

    Json infer_batch(const Json& jobs) {
        const size_t width = jobs.size();
        Json rows = Json::array();
        std::vector<size_t> valid;
        for (const auto& job : jobs) {
            size_t row = rows.size();
            rows.push_back({{"id",job.at("id")}});
            try {
                write_inputs(job.at("input").at("tensors"), width, row);
                valid.push_back(row);
            } catch (const std::exception& e) { rows[row]["error"] = e.what(); }
        }
        if (valid.empty()) return rows;
        // Each row is independent by contract. Replace even partially written invalid inputs.
        for (size_t row = 0; row < width; ++row) {
            if (!rows[row].contains("error")) continue;
            for (const auto& t : tensors) {
                if (!t.input) continue;
                auto* data = static_cast<uint8_t*>(t.buffer);
                auto bytes = t.bytes() / width;
                std::memcpy(data + row * bytes, data + valid.front() * bytes, bytes);
            }
        }
        auto telemetry = submit();
        telemetry["graph_batch_width"] = width;
        telemetry["valid_rows"] = valid.size();
        for (size_t row : valid) rows[row]["ok"] = read_result(telemetry, width, row);
        return rows;
    }
};

#ifdef MUXRT_GRAPH_LIBRARY
// Error text is owned by the calling thread and valid until its next graph operation.
static thread_local std::string last_error;

extern "C" const char* muxrt_graph_profile(const char* bdf, const char* options, const char** out) {
    static thread_local std::string receipt;
    try {
        Graph graph(discover(bdf));
        receipt = graph.profile(Json::parse(options)).dump();
        *out = receipt.c_str();
        return nullptr;
    } catch (const std::exception& e) { last_error = e.what(); return last_error.c_str(); }
}

extern "C" const char* muxrt_graph_open(const char* bdf, const char* options, Graph** out) {
    try {
        auto graph = std::make_unique<Graph>(discover(bdf));
        graph->load(Json::parse(options));
        *out = graph.release();
        return nullptr;
    } catch (const std::exception& e) { last_error = e.what(); return last_error.c_str(); }
}

extern "C" const char* muxrt_graph_fixed_ready(Graph* graph, uint64_t* bytes) {
    try {
        *bytes = graph->warm_fixed();
        return nullptr;
    } catch (const std::exception& e) { last_error = e.what(); return last_error.c_str(); }
}

extern "C" const char* muxrt_graph_run(Graph* graph, GraphBuffer* buffers, size_t count) {
    try {
        graph->run_buffers(buffers, count);
        return nullptr;
    } catch (const std::exception& e) { last_error = e.what(); return last_error.c_str(); }
}

extern "C" void muxrt_graph_copy_bytes(const Graph* graph, uint64_t* input, uint64_t* output) {
    graph->copy_bytes(input, output);
}

extern "C" void muxrt_graph_close(Graph* graph) { delete graph; }
// Keep the exported ABI for graph clients deployed before the MuxRT rename.
extern "C" {
const char* edge_graph_profile(const char* d, const char* o, const char** r) { return muxrt_graph_profile(d, o, r); }
const char* edge_graph_open(const char* d, const char* o, Graph** g) { return muxrt_graph_open(d, o, g); }
const char* edge_graph_fixed_ready(Graph* g, uint64_t* b) { return muxrt_graph_fixed_ready(g, b); }
const char* edge_graph_run(Graph* g, GraphBuffer* b, size_t n) { return muxrt_graph_run(g, b, n); }
void edge_graph_copy_bytes(const Graph* g, uint64_t* i, uint64_t* o) { muxrt_graph_copy_bytes(g, i, o); }
void edge_graph_close(Graph* g) { muxrt_graph_close(g); }
}
#else
static void serve() {
    // ABI replies are explicitly flushed. Read tensor frames through the C++ stream buffer.
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);
    std::unique_ptr<Graph> graph;
    std::map<size_t, std::unique_ptr<Graph>> batches;
    Json deferred = Json::object(), batch_budgets = Json::object();
    std::map<size_t, uint64_t> retained_bytes;
    Device batch_device;
    uint64_t quota = 0, allocated = 0;
    auto pool = [&] { return Json{{"cpu:0", {{"quota",quota},{"allocated",allocated}}}}; };
    auto retained_mib = [&] {
        uint64_t amount = 0;
        for (const auto& entry : retained_bytes)
            amount += batch_budgets.at(std::to_string(entry.first)).at("cpu:0").get<uint64_t>();
        return amount;
    };
    auto report_memory = [&](Json& stats) {
        if (quota) stats["resident_pool_bytes"] = pool();
        if (!batch_budgets.empty()) stats["reclaimable_mib"] = {{"cpu:0",retained_mib()}};
    };
    std::map<std::string, Json> sessions;
    std::string line;
    while (std::getline(std::cin, line)) {
        Json reply;
        bool stop = false;
        try {
            auto req = Json::parse(line);
            auto op = req.at("op").get<std::string>();
            Json result;
            if (op == "hello") result = {{"abi",1},{"stateless_infer",true}};
            else if (op == "load") {
                const auto& plan = req.at("plan");
                auto id = plan.at("compute").at(0).get<std::string>();
                if (id.rfind("npu:", 0) != 0) throw runtime_error("requires Intel NPU plan");
                auto device = discover(id.substr(4));
                auto next = std::make_unique<Graph>(device);
                auto mib = plan.at("resident_mib").value("cpu:0", uint64_t{0});
                uint64_t budget = std::min<uint64_t>(mib, UINT64_MAX >> 20) << 20;
                const auto& options = plan.at("options");
                result = next->load(options, budget);
                auto& storage = result.at("npu_graph_storage");
                uint64_t blobs = storage.at("blob_bytes"), ports = storage.at("port_bytes");
                std::map<size_t, std::unique_ptr<Graph>> variants;
                Json pending = Json::object();
                auto limit = plan.contains("fixed_memory") ? 0 : options.value("deferred_graph_bytes", uint64_t{0});
                if (limit > budget || (limit && limit < blobs + ports))
                    throw runtime_error("invalid resident budget for deferred NPU graphs");
                if (options.contains("batch_graphs")) {
                    const auto& graphs = options.at("batch_graphs");
                    for (size_t width = 2; width <= graphs.size() + 1; ++width) {
                        auto key = std::to_string(width);
                        const auto& spec = graphs.at(key);
                        auto expected = result.at("ports");
                        for (auto& port : expected) {
                            auto& leading = port.at("shape").at(0);
                            if (leading != 1) throw runtime_error("base NPU graph requires single sample ports");
                            leading = width;
                        }
                        if (expected != spec.at("ports")) throw runtime_error("incompatible NPU batch graph ports");
                        if (limit) {
                            pending[key] = spec;
                            result["deferred_batch_widths"].push_back(width);
                            continue;
                        }
                        auto wide = std::make_unique<Graph>(device);
                        auto report = wide->load(spec, budget - blobs - ports);
                        const auto& bytes = report.at("npu_graph_storage");
                        blobs += bytes.at("blob_bytes").get<uint64_t>();
                        ports += bytes.at("port_bytes").get<uint64_t>();
                        result["batch_graph_sha256"][key] = report.at("sha256");
                        variants.emplace(width, std::move(wide));
                    }
                }
                storage = {{"blob_bytes",blobs},{"port_bytes",ports}};
                graph = std::move(next);
                batches = std::move(variants);
                deferred = std::move(pending);
                batch_device = device;
                retained_bytes.clear();
                batch_budgets = plan.value("batch_resident_mib", Json::object());
                quota = limit;
                allocated = blobs + ports;
                if (quota) result["resident_pool_bytes"] = pool();
            } else if (op == "fixed_ready") {
                if (!graph || !deferred.empty()) throw runtime_error("NPU graph pool incomplete");
                uint64_t bytes = graph->warm_fixed();
                for (auto& entry : batches) bytes += entry.second->warm_fixed();
                auto peak = req.at("peak_mib").at("cpu:0").get<uint64_t>();
                if ((bytes + 1048575) / 1048576 > peak) throw runtime_error("NPU graphs exceed shared host grant");
                result = {{"backend","intel-native-graphs"},{"backed_bytes",bytes},{"peak_mib",peak},
                          {"resident_graphs",1 + batches.size()}};
            } else if (op == "warmup") {
                if (!graph) throw runtime_error("graph not loaded");
                result = graph->submit_tensors(req.at("config").at("tensors"));
                if (quota) result["resident_pool_bytes"] = pool();
            } else if (op == "batch") {
                const auto& jobs = req.at("requests");
                auto variant = batches.find(jobs.size());
                bool prepared = false;
                if (variant == batches.end()) {
                    auto spec = deferred.find(std::to_string(jobs.size()));
                    if (spec == deferred.end()) throw runtime_error("undeclared NPU batch width");
                    try {
                        auto wide = std::make_unique<Graph>(batch_device);
                        uint64_t grant = 0;
                        if (!batch_budgets.empty()) {
                            const auto& budget = batch_budgets.at(std::to_string(jobs.size()));
                            if (req.value("resident_grant_mib", Json::object()) != budget)
                                throw runtime_error("NPU batch graph requires its resident grant");
                            auto mib = budget.at("cpu:0").get<uint64_t>();
                            if (mib > (UINT64_MAX - quota) >> 20) throw runtime_error("invalid NPU batch grant");
                            grant = mib << 20;
                        }
                        auto report = wide->load(*spec, grant ? grant : quota - allocated);
                        const auto& storage = report.at("npu_graph_storage");
                        uint64_t bytes = storage.at("blob_bytes").get<uint64_t>() + storage.at("port_bytes").get<uint64_t>();
                        variant = batches.emplace(jobs.size(), std::move(wide)).first;
                        allocated += bytes;
                        quota += grant;
                        if (grant) retained_bytes[jobs.size()] = bytes;
                        prepared = true;
                    } catch (const std::exception& error) {
                        result = Json::array();
                        for (const auto& job : jobs) result.push_back({{"id",job.at("id")},{"error",error.what()}});
                    }
                }
                if (variant != batches.end()) {
                    result = variant->second->infer_batch(jobs);
                    if (quota) for (auto& row : result) if (row.contains("ok")) {
                        auto& stats = row["ok"]["telemetry"];
                        stats["graph_prepared_this_turn"] = prepared;
                        report_memory(stats);
                    }
                }
            } else if (op == "trim_memory" && !batch_budgets.empty()) {
                if (req.at("domain") != "cpu:0") throw runtime_error("unknown NPU memory domain");
                auto wanted = req.at("mib").get<uint64_t>();
                uint64_t released = 0, bytes = 0;
                Json widths = Json::array();
                while (released < wanted && !retained_bytes.empty()) {
                    auto entry = std::prev(retained_bytes.end());
                    auto width = entry->first;
                    auto mib = batch_budgets.at(std::to_string(width)).at("cpu:0").get<uint64_t>();
                    batches.erase(width);
                    allocated -= entry->second;
                    bytes += entry->second;
                    quota -= mib << 20;
                    released += mib;
                    retained_bytes.erase(entry);
                    widths.push_back(width);
                }
                result = {{"released_mib",released},{"released_batch_widths",widths},{"released_graph_bytes",bytes}};
                report_memory(result);
            } else if (op == "infer") {
                if (!graph) throw runtime_error("graph not loaded");
                const auto& job = req.at("request");
                if (sessions.count(job.at("id").get<std::string>())) throw runtime_error("duplicate session");
                result = graph->infer(job.at("input").at("tensors"));
                report_memory(result["telemetry"]);
            } else if (op == "open") {
                if (!graph) throw runtime_error("graph not loaded");
                auto& job = req.at("request");
                if (!sessions.emplace(job.at("id").get<std::string>(), std::move(job.at("input").at("tensors"))).second)
                    throw runtime_error("duplicate session");
            } else if (op == "tick") {
                auto session = sessions.extract(req.at("id").get<std::string>());
                if (session.empty()) throw runtime_error("unknown session");
                result = graph->infer(session.mapped());
                report_memory(result["telemetry"]);
            } else if (op == "cancel") sessions.erase(req.at("id").get<std::string>());
            else if (op == "unload") { sessions.clear(); batches.clear(); graph.reset(); stop = true; }
            else throw runtime_error("unsupported operation " + op);
            reply["ok"] = std::move(result);
            if (op == "batch" && quota) {
                report_memory(reply["batch_report"]);
                if (!batch_budgets.empty())
                    reply["batch_report"]["batch_resident_ready"] = batches.count(req.at("requests").size()) != 0;
            }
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
        } else if (argc == 3 && std::string(argv[1]) == "--profile-graph") {
            Json spec;
            std::cin >> spec;
            Graph graph(discover(argv[2]));
            std::cout << graph.profile(spec).dump() << '\n';
        } else if (argc == 1) serve();
        else throw runtime_error("usage: muxrt_npu [--probe PCI_BDF | --profile-graph PCI_BDF]");
    } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
#endif
