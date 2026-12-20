// Reference BF16 kernels for the shared graph importer. The native tensor
// executor owns dependency order, temporary lifetimes and session admission.
#include <muxrt/cuda_fixed_pool.hpp>
#include <muxrt/tensor_planner.hpp>
#include <cuda_bf16.h>
#include <fstream>
#include <cmath>
#include <cstdlib>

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

enum class Op { input, embedding, matmul, transpose, add, mul, relu, softmax };
__global__ void map_page(const void** directory, unsigned index, const void* page) {
    directory[index]=page;
}
struct History {
    const B* const* pages=nullptr;
    unsigned width=0;
    bool keys=false;
    __device__ B get(int row, int column, int stride) const {
        return pages[row/width][(row%width)*stride+column];
    }
};
__global__ void compute(History history, Op op, const B* a, const B* b, B* out, int m, int n, int k, int stride, int rows, int cols, bool append) {
    const int local = blockIdx.x * blockDim.x + threadIdx.x;
    if (local >= rows*cols) return;
    const int row = local/cols;
    const int col = local%cols;
    const int i = row*n+col;
    float v = 0.f;
    if (op == Op::matmul) {
        for (int j=0; j<k; ++j) {
            B rhs=!history.pages ? b[j*n+col] : history.keys ?
                history.get(col,j,k) : history.get(j,col,n);
            v = fmaf(float(a[row*stride+j]), float(rhs), v);
        }
    } else if (op == Op::transpose) {
        if (append) { out[local]=a[local]; return; }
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

__global__ void normalize(const B* a, B* out, int n, int stride) {
    const int row = blockIdx.x;
    const int lane = threadIdx.x;
    a += row*stride;
    out += row*stride;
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

enum class Axis { full, weight, rows, keys, scores, bias, probability };

struct Operand {
    Shape shape;
    const B* weight = nullptr;
    size_t input = 0;
    Axis axis = Axis::weight;
    bool compact = false;
    const B* get(const TensorModel::Frame& frame, size_t first) const {
        auto* data = weight ? weight : static_cast<const B*>(frame.input(input).data());
        return compact ? data : data + first*shape[1];
    }
};

} // namespace graph
#include "prefix.cuh"
#include "generation.cuh"
namespace graph {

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
    Axis axis;
    bool append;
    size_t index;
    bool measure, greedy;
    void launch(const TensorModel::Frame& frame, const TensorSpec& spec, void* dst) const {
        auto* out = static_cast<B*>(dst);
        const int m=shape[0], n=shape[1];
        const int first=append ? int(frame.position) : 0;
        const int end=axis==Axis::full ? m : int(frame.position+(append ? spec.shape()[0] : 1));
        const int rows=axis==Axis::keys ? m : end-first;
        const int cols=axis==Axis::full || axis==Axis::rows ? n :
                       axis==Axis::keys ? end-first : end;
        History history;
        unsigned pages=0;
        if (append && op==Op::matmul &&
            (args[1].axis==Axis::keys || args[0].axis==Axis::probability)) {
            auto* rhs=frame.input(args[1].input).history();
            require(rhs && rhs->size()==unsigned(end),"missing attention history");
            history={static_cast<const B* const*>(rhs->directory()),rhs->width(),args[1].axis==Axis::keys};
            pages=rhs->count();
        }
        if (measure) frame.record_work({{"node",index},{"rows",rows},{"columns",cols},
                                        {"rhs_pages",pages},{"storage_bytes",spec.bytes()}});
        if (op==Op::embedding) {
            embedding(frame,args[0],out,m,first,end,greedy);
            return;
        }
        if (op == Op::input) {
            const auto& values = frame.request.at("values");
            require(values.is_array() && values.size()<=size_t(m)*n &&
                    values.size()%n==0 && values.size()/n>=size_t(end), "wrong graph input size");
            std::vector<B> data;
            data.reserve(rows*n);
            for (int i=first*n; i<end*n; ++i) {
                const auto& v=values.at(i);
                require(v.is_number(), "invalid graph input");
                data.emplace_back(v.get<float>());
                require(std::isfinite(float(data.back())), "nonfinite BF16 input");
            }
            check(cudaMemcpy(out,data.data(),data.size()*sizeof(B),cudaMemcpyHostToDevice));
            return;
        }
        const auto* a = args[0].get(frame,first);
        if (op == Op::softmax) {
            normalize<<<rows,32>>>(a,out,cols,n);
        } else {
            const auto* b = args.size()==2 ? args[1].get(frame,op==Op::matmul ? 0 : first) : nullptr;
            int k=args[0].axis==Axis::probability ? end : int(args[0].shape[1]);
            compute<<<(rows*cols+255)/256,256>>>(history,op,a,b,out,m,n,k,args[0].shape[1],rows,cols,append);
        }
        check(cudaGetLastError());
    }
};

static Op resolve(const string& name, const Shape& shape, const std::vector<Operand>& args) {
    static const std::map<string,Op> ops = {{"input",Op::input},{"embedding",Op::embedding},{"matmul",Op::matmul},
        {"transpose",Op::transpose},{"softmax",Op::softmax},{"relu",Op::relu},
        {"add",Op::add},{"mul",Op::mul}};
    require(ops.count(name), "unknown graph op "+name);
    const Op op = ops.at(name);
    size_t count = op==Op::input ? 0 : (op==Op::matmul || op==Op::add || op==Op::mul ? 2 : 1);
    require(args.size()==count, "wrong operand count for "+name);
    if (!count) return op;
    if (op==Op::embedding) {
        require(args[0].weight && shape[1]==args[0].shape[1],"invalid embedding table");
        return op;
    }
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

    Prefix prefix(graph);
    const auto limit=prefix.prefill;
    auto block=[limit](const Json& input,uint64_t pos){return turn_rows(input,pos,limit);};
    // A profile retains descriptors only. Partial pages and decode may have
    // different leading extents even within one request.
    TensorRegistry registry(std::make_shared<TensorProfiles>(
        limit ? 32 : 3, [block](const Json& input,uint64_t pos){return Shape{block(input,pos)};}));
    const char* flag=std::getenv("MUXRT_MEASURE_WORKER_STEPS");
    const bool measure=flag && string(flag)=="1";
    Json lowered=Json::array();
    uint64_t workspace=0;
    auto reserve_pages=[&](const string& key,uint32_t capacity,uint64_t size){
        RowLayout layout{capacity,Prefix::page_rows,[](void* dir,uint32_t index,const void* ptr){
            map_page<<<1,1>>>(static_cast<const void**>(dir),index,ptr);
            check(cudaGetLastError());
        }};
        layout.leading_rows=true;
        workspace+=layout.count()*BufferArena::charge(layout.page_bytes(size))+
                   BufferArena::charge(layout.directory_bytes());
        auto bytes=layout.count()*layout.page_bytes(size)+layout.directory_bytes();
        registry.append_rows(key,"",std::move(layout));
        return bytes;
    };
    for (size_t i=0; i<nodes.size(); ++i) {
        const auto& node=nodes.at(i);
        string name=node.at("op"), id="n"+std::to_string(i), key=name+"."+std::to_string(i);
        require((name=="input" || name=="embedding")==(i==0) && node.at("args").is_array(), "invalid graph input");
        auto shape=matrix(node.at("shape"));
        std::vector<Operand> args;
        std::vector<string> inputs;
        for (const auto& ref:node.at("args")) {
            const auto arg=ref.get<string>();
            require(values.count(arg),id+": unresolved operand "+arg);
            auto value=values.at(arg);
            if (!value.weight) {
                value.input=inputs.size();
                inputs.push_back(prefix.views.count(arg) ? prefix.views.at(arg) : arg);
            }
            args.push_back(value);
        }
        auto op=resolve(name,shape,args);
        auto axis=prefix.verify(i,op,args);
        if (prefix.views.count(id)) {
            // The matrix consumer retains the logical key shape and axis.
            // Its physical input comes from the validated row producer.
            values.emplace(id,Operand{shape,nullptr,0,axis,true});
            continue;
        }
        Instruction inst{op,shape,std::move(args),axis,prefix.phase=="append",i,measure,prefix.greedy};
        auto storage=shape;
        if (axis==Axis::keys && inst.append) std::swap(storage[0],storage[1]);
        auto capacity=uint32_t(storage[0]);
        if (inst.append) storage[0]=1;
        registry.add(key,"",[storage,block](const ShapeContext& c) {
            auto shape=storage;
            if (shape[0]==1) shape[0]=block(c.request,c.position);
            return TensorSpec(DType::BF16,c.domain,shape);
        },{{"cuda.bf16",[](auto&,auto&){return true;},
            [inst](const auto& f,const auto& spec,void* dst){inst.launch(f,spec,dst);}}});
        values.emplace(id,Operand{shape,nullptr,0,axis,inst.append});
        auto size=storage[0]*storage[1]*2;
        if (prefix.history.count(id)) {
            size=reserve_pages(key,capacity,size);
        } else workspace+=BufferArena::charge(size*(limit ? limit : 1));
        lowered.push_back({{"id",id},{"op",key},{"inputs",inputs},{"reads",Json::array()}});
        prefix.bind(lowered.back(),id,size);
    }
    const bool tokens=nodes.front().at("op")=="embedding";
    const bool greedy=prefix.greedy;
    const auto capacity=values.at("n0").shape[0];
    TensorModel::Resume resume;
    if (greedy) {
        auto last="n"+std::to_string(nodes.size()-1);
        auto logits=values.at(last).shape;
        require(tokens && logits[0]==capacity &&
                logits[1]==values.at(nodes.front().at("args").at(0).get<string>()).shape[0],
                "incompatible generation vocabulary");
        resume=[capacity,vocab=logits[1]](const Json& input,uint64_t pos,const Json& chunk){
            return resume_tokens(input,pos,chunk,capacity,vocab);
        };
        lowered.front()["reads"].push_back("sample");
        lowered.push_back({{"id","sample"},{"op","greedy"},{"inputs",{last}}});
        registry.add("greedy","",[block](const ShapeContext& c){
            return TensorSpec(DType::I32,c.domain,{block(c.request,c.position)});
        },
            {{"cuda.argmax",[](auto&,auto&){return true;},
              [measure,stepped_rows=prefix.phase=="append"](const TensorModel::Frame& f,const TensorSpec& spec,void* dst){
                  const auto& scores=f.input(0);
                  auto shape=scores.spec().shape();
                  auto* row=static_cast<const B*>(scores.data())+(stepped_rows ? 0 : f.position*shape[1]);
                  argmax_token<<<spec.elements(),32>>>(row,shape[1],static_cast<int*>(dst));
                  check(cudaGetLastError());
                  if (measure && f.request.value("trace_logits",false))
                      for (uint64_t i=0;i<spec.elements();++i)
                          f.record_work({{"position",f.position+i},{"logits",download(row+i*shape[1],shape[1])}});
              }}});
        prefix.history.insert("sample");
        prefix.bind(lowered.back(),"sample",reserve_pages("greedy",capacity,sizeof(int)),"i32");
    }
    const auto& entry=prefix.phase;
    const bool stepped=entry!="forward";
    Json next=Json::array();
    if (stepped) next.push_back(entry);
    Json phase={{"nodes",lowered},{"next",next},{"terminal",true}};
    Json flow={{"entry",entry},{"phases",{{entry,phase}}}};
    if (limit) {
        phase["next"]={"prefill","decode"};
        flow={{"entry","prefill"},{"phases",{{"prefill",phase}}}};
        phase["next"]={"decode"};
        flow["phases"]["decode"]=phase;
    }
    Json expected={{"version",1},{"states",prefix.states},{"tasks",{{"forward",flow}}}};
    require(plan.at("execution_plan")==expected,"graph and execution plan disagree");
    Json spec=prefix.groups.empty() ? Json(nullptr) : Json{{"groups",prefix.groups}};
    require(plan.value("state_spec",Json(nullptr))==spec,"graph history layout mismatch");
    SessionMemory memory(plan,plan.at("compute").at(0),pool,workspace);
    auto width=values.at("n0").shape[1];
    auto finish=[width,stepped,tokens,greedy,capacity](const string&,const string& phase,const Json& input,
                                uint64_t pos,const Tensor& value) -> Decision {
        if (greedy) return finish_tokens(input,phase,pos,capacity,value);
        auto shape=value.spec().shape();
        if (stepped) {
            if (pos+1<(tokens ? input.at("token_ids").size() : input.at("values").size()/width)) {
                check(cudaStreamSynchronize(cudaStreamPerThread));
                return {phase,nullptr,1,"rows"};
            }
            shape[0]=pos+1;
        }
        std::vector<float> output;
        if (auto* rows=value.history()) {
            require(rows->size()==shape[0],"incomplete graph result");
            output.reserve(shape[0]*shape[1]);
            for (uint32_t i=0;i<rows->count();++i) {
                auto count=std::min(rows->width(),rows->size()-i*rows->width());
                auto part=download(rows->page(i),count*shape[1]);
                output.insert(output.end(),part.begin(),part.end());
            }
        } else output=download(value.data(),shape[0]*shape[1]);
        return {"",Json{{"shape",shape},{"values",output}},
                1,stepped ? "rows" : "steps"};
    };
    return std::make_unique<TensorModel>(plan,registry,finish,TensorModel::AllowReuse{},memory,std::move(resume));
}
} // namespace graph

int main() {
    auto pool=std::make_shared<muxrt::CudaFixedPool>();
    return muxrt::serve_model([&](const auto& root,const auto& plan){
        return graph::load(pool,root,plan);
    },pool.get());
}
