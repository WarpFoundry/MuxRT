// Reference BF16 kernels for the shared graph importer. The native tensor
// executor owns dependency order, temporary lifetimes and session admission.
#include <muxrt/cuda_fixed_pool.hpp>
#include <muxrt/tensor_planner.hpp>
#include <cuda_bf16.h>
#include <fstream>
#include <cmath>

namespace graph {
using namespace muxrt;
using namespace muxrt::execution;
using B = __nv_bfloat16;
using std::string;

static void require(bool ok, const string& reason) {
    if (!ok) throw std::invalid_argument(reason);
}
static void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

enum class Op { input, matmul, transpose, add, mul, relu, softmax };
__global__ void compute(Op op, const B* a, const B* b, B* out, int m, int n, int k) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= m*n) return;
    const int row = i/n, col = i%n;
    float v = 0.f;
    if (op == Op::matmul) {
        for (int j=0; j<k; ++j)
            v = fmaf(float(a[row*k+j]), float(b[j*n+col]), v);
    } else if (op == Op::transpose) {
        v = float(a[col*m+row]);
    } else if (op == Op::add) {
        v = float(a[i]) + float(b[i]);
    } else if (op == Op::mul) {
        v = float(a[i]) * float(b[i]);
    } else if (op == Op::relu) {
        v = float(a[i]);
        if (v < 0.f) v = 0.f;
    }
    out[i] = __float2bfloat16(v);
}

__global__ void normalize(const B* a, B* out, int n) {
    const int row = blockIdx.x;
    const int lane = threadIdx.x;
    a += row*n;
    out += row*n;
    float peak = -INFINITY;
    for (int i=lane; i<n; i+=32) peak = fmaxf(peak, float(a[i]));
    for (int d=16; d; d/=2) peak = fmaxf(peak, __shfl_xor_sync(0xffffffff,peak,d));
    float sum = 0;
    for (int i=lane; i<n; i+=32) sum += expf(float(a[i])-peak);
    for (int d=16; d; d/=2) sum += __shfl_xor_sync(0xffffffff,sum,d);
    for (int i=lane; i<n; i+=32) out[i] = __float2bfloat16(expf(float(a[i])-peak)/sum);
}

static Shape matrix(const Json& value) {
    require(value.is_array() && value.size()==2, "expected rank two");
    for (const auto& d:value)
        require(d.is_number_integer() && d>0 && d<=16384, "invalid static extent");
    return value.get<Shape>();
}

struct Operand {
    Shape shape;
    const B* weight = nullptr;
    size_t input = 0;
    const B* get(const TensorModel::Frame& frame) const {
        return weight ? weight : static_cast<const B*>(frame.input(input).data());
    }
};

static std::vector<float> download(const void* ptr, size_t count) {
    std::vector<B> raw(count);
    check(cudaMemcpy(raw.data(), ptr, count*sizeof(B), cudaMemcpyDeviceToHost));
    std::vector<float> result(raw.begin(),raw.end());
    for (float x:result) require(std::isfinite(x), "nonfinite graph output");
    return result;
}

struct Instruction {
    Op op;
    Shape shape;
    std::vector<Operand> args;
    void launch(const TensorModel::Frame& frame, const TensorSpec& spec, void* dst) const {
        auto* out = static_cast<B*>(dst);
        if (op == Op::input) {
            const auto& values = frame.request.at("values");
            require(values.is_array() && values.size()==spec.elements(), "wrong graph input size");
            std::vector<B> data;
            data.reserve(values.size());
            for (auto& v:values) {
                require(v.is_number(), "invalid graph input");
                data.emplace_back(v.get<float>());
                require(std::isfinite(float(data.back())), "nonfinite BF16 input");
            }
            check(cudaMemcpy(out,data.data(),spec.bytes(),cudaMemcpyHostToDevice));
            return;
        }
        const auto* a = args[0].get(frame);
        if (op == Op::softmax) {
            normalize<<<shape[0],32>>>(a,out,shape[1]);
        } else {
            const auto* b = args.size()==2 ? args[1].get(frame) : nullptr;
            compute<<<(spec.elements()+255)/256,256>>>(op,a,b,out,shape[0],shape[1],args[0].shape[1]);
        }
        check(cudaGetLastError());
    }
};

static Op resolve(const string& name, const Shape& shape, const std::vector<Operand>& args) {
    static const std::map<string,Op> ops = {{"input",Op::input},{"matmul",Op::matmul},
        {"transpose",Op::transpose},{"softmax",Op::softmax},{"relu",Op::relu},
        {"add",Op::add},{"mul",Op::mul}};
    require(ops.count(name), "unknown graph op "+name);
    const Op op = ops.at(name);
    size_t count = op==Op::input ? 0 : (op==Op::matmul || op==Op::add || op==Op::mul ? 2 : 1);
    require(args.size()==count, "wrong operand count for "+name);
    if (!count) return op;
    Shape expected = args[0].shape;
    if (op==Op::matmul) {
        require(expected[1]==args[1].shape[0], "incompatible matmul");
        expected[1] = args[1].shape[1];
    } else if (op==Op::transpose) std::swap(expected[0],expected[1]);
    else if (count==2) require(expected==args[1].shape, "broadcast unsupported");
    require(shape==expected,"incorrect output shape for "+name);
    return op;
}

static std::unique_ptr<Model> load(std::shared_ptr<CudaFixedPool> pool,
                                  const std::filesystem::path& root, const Json& plan) {
    const auto& graph = plan.at("options").at("graph");
    const auto& nodes = graph.at("nodes");
    const auto& constants = graph.at("constants");
    require(graph.at("version")==1 && graph.at("dtype")=="bf16" && nodes.is_array() &&
            !nodes.empty() && constants.is_object(), "unsupported graph");
    const auto path = root/"weights.bin";
    const auto bytes = std::filesystem::file_size(path);
    require(bytes%2==0 && bytes<=pool->grant_bytes(), "invalid graph weight extent");
    B* weights = bytes ? static_cast<B*>(pool->take(bytes,"graph weights")) : nullptr;
    std::ifstream file(path,std::ios::binary);
    std::vector<char> chunk(std::min<uint64_t>(bytes,1<<20));
    for (size_t i=0; i<bytes; i+=chunk.size()) {
        size_t n = std::min<size_t>(chunk.size(),bytes-i);
        require(bool(file.read(chunk.data(),n)), "short weight file");
        check(cudaMemcpy(weights+i/2,chunk.data(),n,cudaMemcpyHostToDevice));
    }
    std::map<string,Operand> values;
    size_t offset = 0;
    for (size_t i=0; i<constants.size(); ++i) {
        string id="w"+std::to_string(i);
        const auto& w=constants.at(id);
        auto shape=matrix(w.at("shape"));
        size_t extent=shape[0]*shape[1]*2;
        require(w.at("offset")==offset && extent<=bytes-offset, "invalid graph weight "+id);
        values.emplace(id,Operand{shape,weights+offset/2});
        offset+=extent;
    }
    require(offset==bytes, "unclaimed weights");

    // A single static shape signature per immutable package. Profiles cache
    // descriptors and kernel selections only, never session buffers or values.
    TensorRegistry registry(std::make_shared<TensorProfiles>(
        1, [](const Json&, uint64_t) { return Shape{1}; }));
    Json lowered=Json::array();
    uint64_t workspace=0;
    for (size_t i=0; i<nodes.size(); ++i) {
        const auto& node=nodes.at(i);
        string name=node.at("op"), id="n"+std::to_string(i), key=name+"."+std::to_string(i);
        require((name=="input")==(i==0) && node.at("args").is_array(), "invalid graph input");
        auto shape=matrix(node.at("shape"));
        std::vector<Operand> args;
        std::vector<string> inputs;
        for (const auto& ref:node.at("args")) {
            const auto arg=ref.get<string>();
            require(values.count(arg),id+": unresolved operand "+arg);
            auto value=values.at(arg);
            if (!value.weight) {
                value.input=inputs.size();
                inputs.push_back(arg);
            }
            args.push_back(value);
        }
        auto op=resolve(name,shape,args);
        Instruction inst{op,shape,std::move(args)};
        registry.add(key,"",[shape](const ShapeContext& c) {
            return TensorSpec(DType::BF16,c.domain,shape);
        },{{"cuda.bf16",[](auto&,auto&){return true;},
            [inst](const auto& f,const auto& spec,void* dst){inst.launch(f,spec,dst);}}});
        values.emplace(id,Operand{shape});
        workspace+=(shape[0]*shape[1]*2+255)/256*256;
        lowered.push_back({{"id",id},{"op",key},{"inputs",inputs},{"reads",Json::array()}});
    }
    Json phase={{"nodes",lowered},{"next",Json::array()},{"terminal",true}};
    Json flow={{"entry","forward"},{"phases",{{"forward",phase}}}};
    Json expected={{"version",1},{"states",Json::object()},{"tasks",{{"forward",flow}}}};
    require(plan.at("execution_plan")==expected,"graph and execution plan disagree");
    SessionMemory memory(plan,plan.at("compute").at(0),pool,workspace);
    auto finish=[](const string&,const string&,const Json&,uint64_t,const Tensor& value) -> Decision {
        return {"",Json{{"shape",value.spec().shape()},
                        {"values",download(value.data(),value.spec().elements())}},1,"steps"};
    };
    return std::make_unique<TensorModel>(plan,registry,finish,TensorModel::AllowReuse{},memory);
}
} // namespace graph

int main() {
    auto pool=std::make_shared<muxrt::CudaFixedPool>();
    return muxrt::serve_model([&](const auto& root,const auto& plan){
        return graph::load(pool,root,plan);
    },pool.get());
}
