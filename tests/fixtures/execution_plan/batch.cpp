// A row updates a variable-length vector. Only the terminal step reads it back.
#include <muxrt/tensor_batch.hpp>
#include <muxrt/step_program.hpp>
#ifdef __CUDACC__
#include <muxrt/cuda_resident_pool.hpp>
#include <cuda_bf16.h>
using Scalar = __nv_bfloat16;
constexpr auto dtype = muxrt::execution::DType::BF16;
constexpr auto domain = "cuda:0";
static void check(cudaError_t rc) {
    if (rc != cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
}
#else
using Scalar = float;
constexpr auto dtype = muxrt::execution::DType::F32;
constexpr auto domain = "cpu:0";
#endif

using namespace muxrt::execution;
using muxrt::Json;
using Frame = TensorModel::Frame;
constexpr unsigned limit = 4;
struct Row {
    const Scalar* delta;
    const Scalar* prior;
    Scalar* out;
    unsigned size;
};
struct Pack { Row rows[limit]; };

#ifdef __CUDACC__
__global__ void initialize(Scalar* out, unsigned n, float base) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i<n) out[i] = Scalar(base + i%5);
}
__global__ void advance(Pack pack) {
    Row row = pack.rows[blockIdx.y];
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < row.size)
        row.out[i] = Scalar(float(row.delta[i]) + (row.prior ? float(row.prior[i]) : 0.f));
}
#endif

static Row bind_row(const Frame& f, const TensorSpec& spec, void* dest) {
    if (f.state(0) && !(f.state(0)->spec() == spec)) throw std::runtime_error("state shape mismatch");
    return {static_cast<const Scalar*>(f.input(0).data()),
            f.state(0) ? static_cast<const Scalar*>(f.state(0)->data()) : nullptr,
            static_cast<Scalar*>(dest), static_cast<unsigned>(spec.elements())};
}
static void submit(const Pack& pack, unsigned width) {
#ifdef __CUDACC__
    unsigned extent = 0;
    for (unsigned i=0; i<width; ++i) extent = std::max(extent,pack.rows[i].size);
    advance<<<dim3((extent+127)/128,width),128>>>(pack);
    check(cudaGetLastError());
#else
    for (unsigned j=0; j<width; ++j) {
        auto row = pack.rows[j];
        for (unsigned i=0; i<row.size; ++i)
            row.out[i] = row.delta[i] + (row.prior ? row.prior[i] : 0.f);
    }
#endif
    std::cerr << "advance " << width << '\n';
}

static bool join_plans = false;
static TensorRegistry registry() {
    TensorRegistry ops(std::make_shared<TensorProfiles>(8, [](const Json& req, uint64_t) {
        return Shape{req.at("width").get<uint64_t>()};
    }));
    ops.add("delta","",[](const ShapeContext& c) {
        auto n = c.request.at("width").get<uint64_t>();
        if (!n || n>4096) throw std::invalid_argument("invalid row width");
        return TensorSpec(dtype,c.domain,{n});
    },{{"initialize",[](auto&,auto&) { return true; },
        [](const Frame& f,const TensorSpec& s,void* dest) {
            auto base = f.request.at("base").get<float>();
            auto out = static_cast<Scalar*>(dest);
#ifdef __CUDACC__
            initialize<<<(s.elements()+127)/128,128>>>(out,s.elements(),base);
            check(cudaGetLastError());
#else
            for (size_t i=0; i<s.elements(); ++i) out[i] = base + i%5;
#endif
            std::cerr << "init\n";
        }}});
    ops.add("advance","",[](const ShapeContext& c) { return c.input(0); },
        {{"single",[](auto&,auto&) { return true; },
          [](const Frame& f,const TensorSpec& s,void* dest) {
              Pack pack{};
              pack.rows[0] = bind_row(f,s,dest);
              submit(pack,1);
          }}});
    auto binding = std::make_shared<const TensorBatch>(TensorBatch{limit,
        [](const Frame& f,const TensorSpec&) -> std::optional<Shape> {
            if (f.request.value("solo",false)) return {};
            if (!f.request.contains("group")) return Shape{};
            return Shape{f.request.at("group").get<unsigned>()};
        },
        [](const std::vector<TensorBatch::Row>& rows) {
            Pack pack{};
            for (size_t i=0; i<rows.size(); ++i) {
                const auto& r = rows[i];
                if (r.frame.request.value("fault",false)) throw std::runtime_error("launch rejected");
                pack.rows[i] = bind_row(r.frame,r.output,r.destination);
            }
            submit(pack,rows.size());
        }, 2});
    static auto common = binding;
    ops.bind_batch("advance","",join_plans ? common : binding);
    return ops;
}

static Decision finish(const std::string&,const std::string&,const Json& req,uint64_t pos,const Tensor& value) {
    if (req.value("reject",false)) throw std::runtime_error("row rejected");
    if (pos+1 < req.at("steps").get<uint64_t>()) return {"loop"};
    std::vector<Scalar> data(value.spec().elements());
#ifdef __CUDACC__
    check(cudaMemcpy(data.data(),value.data(),value.spec().bytes(),cudaMemcpyDeviceToHost));
#else
    std::copy_n(static_cast<const Scalar*>(value.data()),data.size(),data.begin());
#endif
    float sum = 0;
    for (auto x : data) sum += float(x);
    return {"",Json{{"sum",sum},{"steps",pos+1}}};
}

static auto create(const std::filesystem::path&,const Json& plan) {
#ifdef __CUDACC__
        auto pool = std::make_shared<muxrt::CudaResidentPool>(domain,4);
#else
        auto pool = std::make_shared<muxrt::HostFixedArena>();
        pool->prepare({{"domain",domain},{"peak_mib",4},{"outside_pool_mib",0}});
#endif
        return std::make_unique<BatchedTensorModel>(plan,registry(),finish,
            [](auto& op,auto&) { return op == "delta"; },SessionMemory(plan,domain,pool,65536));
}

int main(int argc, char** argv) {
    bool separate = argc == 2 && std::string(argv[1]) == "--different-phase";
    join_plans = separate || (argc == 2 && std::string(argv[1]) == "--joined-test");
    if (!join_plans && (argc != 2 || std::string(argv[1]) != "--peer-test"))
        return muxrt::serve_model(create);
    Json plan;
    std::cin >> plan;
    auto alternate=plan;
    auto& nodes=alternate["execution_plan"]["tasks"]["run"]["phases"]["loop"]["nodes"];
    nodes.insert(nodes.begin(),Json{{"id","extra"},{"op","delta"}});
    if (separate) {
        auto& task=alternate["execution_plan"]["tasks"]["run"];
        auto phase=task.at("phases").at("loop");
        task["phases"]["start"]=phase;
        task["entry"]="start";
    }
    auto left=create({},plan), right=create({},alternate), foreign=create({},plan);
    auto open=[](auto& model,int base) {
        return model->open("run",Json{{"base",base},{"steps",2},{"width",5}});
    };
    auto a=open(left,1), b=open(right,2), c=open(left,3), d=open(right,4), e=open(foreign,5);
    auto rejected=[&](auto* x,auto* y) {
        try { left->step_with_peer({x,y},10,right.get()); }
        catch (const std::invalid_argument&) { return true; }
        return false;
    };
    if (!rejected(a.get(),e.get()) || !rejected(b.get(),b.get())) return 1;
    try {
        left->step_batch({b.get()});
        return 1;
    } catch (const std::invalid_argument&) {}
    left->step_with_peer({a.get(),b.get(),c.get(),d.get()},10,right.get());
    auto rows=left->step_with_peer({d.get(),c.get(),b.get(),a.get()},10,right.get());
    for (const auto& row:rows) std::cout << std::get<Json>(row).dump() << '\n';
}
