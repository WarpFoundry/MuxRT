// Reference BF16 kernels for the shared graph importer. The native tensor
// executor owns dependency order, temporary lifetimes and session admission.
#include "operator_library.hpp"
#include <muxrt/weight_upload.cuh>
#include <muxrt/cuda_fixed_pool.hpp>
#include <muxrt/session_cache.hpp>
#include <muxrt/session_slot.hpp>
#include <muxrt/tensor_batch.hpp>
#include <muxrt/serial_models.hpp>
#include <muxrt/request_rows.cuh>
#include <muxrt/tensor_timing.hpp>
#include <muxrt/bf16_projection_rows.cuh>
#include <cuda_bf16.h>
#include <muxrt/bf16_mma.cuh>
#if __has_include(<cublas_v2.h>)
#include <muxrt/bf16_gemm.cuh>
#define MUXRT_GRAPH_BLAS 1
#endif
#include <muxrt/bf16_rms.cuh>
#include <muxrt/greedy.cuh>
#include <algorithm>
#include <array>
#include <numeric>
#include <tuple>
#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#include <fstream>
#include <cmath>
#include <cstdlib>

namespace graph {
namespace panels=muxrt::cuda::projection;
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

enum class Op { native, input, embedding, matmul, transpose, add, mul, relu, softmax, linear, parallel_linear, silu, silu_mul, gated, norm, residual_rms, rotary, rms_rotary, gqa };
__global__ void map_pages(const void** directory,unsigned first,const unsigned char* base,
                          unsigned count,uint64_t stride,const unsigned char* prefix=nullptr) {
    if (prefix)
        for (unsigned i=threadIdx.x;i<first;i+=blockDim.x) directory[i]=prefix+i*stride;
    for (unsigned i=threadIdx.x;i<count;i+=blockDim.x) directory[first+i]=base+i*stride;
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
        require(d.is_number_integer() && d>0 && d<=262144, "invalid static extent");
    auto shape=value.get<Shape>();
    require(shape[0]*shape[1]<=(1ull<<30),"matrix index overflow");
    return shape;
}

enum class Axis { full, weight, rows, keys, scores, bias, probability };

struct Operand {
    Shape shape;
    const B* weight = nullptr;
    size_t input = 0;
    Axis axis = Axis::weight;
    bool compact = false;
    bool packed = false;
    bool eight = false;
    size_t plane_offset = 0;
    int score_window = 0;
    const B* get(const TensorModel::Frame& frame, size_t first, bool tail=false) const {
        auto* data = weight ? weight : static_cast<const B*>(frame.input(input).data());
        if (plane_offset) data+=frame.input(input).spec().shape()[0]*plane_offset;
        // Each producer may already have been narrowed independently.
        if (tail && compact) return data + (frame.input(input).spec().shape()[0]-1)*shape[1];
        return compact ? data : data + first*shape[1];
    }
};

} // namespace graph
#include "row_range.hpp"
#include "iteration.hpp"
#include "prefix.cuh"
// One non-owning read view for paged state and contiguous operands.
// The tensor executor retains the directory and all page lifetimes.
namespace graph {
template<class T> struct TokenRows {
    const T* data=nullptr;
    const T* const* pages=nullptr;
    static constexpr unsigned width=Prefix::page_rows;
    __device__ const T* row(unsigned pos,unsigned stride) const {
        return pages ? pages[pos/width]+(pos%width)*stride : data+pos*stride;
    }
    static TokenRows paged(const Tensor& tensor,uint64_t end,unsigned* count=nullptr) {
        const auto* h=tensor.history();
        require(h && h->size()==end && h->width()==Prefix::page_rows,
                "invalid token row history");
        if (count) *count=h->count();
        if (auto base=h->contiguous_data()) return {static_cast<const T*>(base)};
        return {nullptr,static_cast<const T* const*>(h->directory())};
    }
};

__device__ __forceinline__ float element(Op op,const B* a,const B* b,int i) {
    float v=0.f;
    if (op == Op::add) {
        v = float(a[i]) + float(b[i]);
    } else if (op == Op::mul) {
        v = float(a[i]) * float(b[i]);
    } else if (op==Op::silu || op==Op::silu_mul) {
        v=float(a[i]);
        v=v/(1.f+expf(-v));
        // Keep the explicit BF16 boundary even without a temporary buffer.
        if (op==Op::silu_mul) v=float(B(v))*float(b[i]);
    } else if (op == Op::relu) {
        v = float(a[i]);
        if (v < 0.f) v = 0.f;
    }
    return v;
}

// Compact scores have a local stride. The immutable bias stays in
// absolute coordinates and can appear on either side of the add.
__global__ void add_bias(const B* scores,const B* mask,B* out,int stride,int capacity,int rows,int cols) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=rows*cols) return;
    int row=i/cols,col=i%cols;
    int j=row*stride+col;
    out[j]=B(float(scores[j])+float(mask[row*capacity+col]));
}

__global__ void compute(Op op, const B* a, TokenRows<B> rhs, bool keys, B* out, int m, int n, int k, int stride, int rows, int cols, bool append, int retained, int origin) {
    const int local = blockIdx.x * blockDim.x + threadIdx.x;
    if (local >= rows*cols) return;
    const int row = local/cols;
    const int col = local%cols;
    const int i = row*n+col;
    const auto* b=rhs.data;
    float v = 0.f;
    if (op == Op::matmul) {
        // A transposed key column is one physical row for the entire dot.
        // A validated additive mask hides these scores for every query
        // in this block. Never dereference an expired directory entry.
        if (keys && col+origin<retained) { out[i]=B(0.f); return; }
        const auto* key=keys ? rhs.row(col+origin,k) : nullptr;
        for (int j=keys ? 0 : max(retained,origin); j<k; ++j) {
            B value=keys ? key[j] : rhs.row(j,n)[col];
            v = fmaf(float(a[row*stride+j-(keys ? 0 : origin)]), float(value), v);
        }
    } else if (op == Op::transpose) {
        if (append) { out[local]=a[local]; return; }
        v = float(a[col*m+row]);
    } else v=element(op,a,b,i);
    out[i] = __float2bfloat16(v);
}

} // namespace graph
#include "decode_graph.cuh"
#include "command_fence.cuh"
#include "generation.cuh"
#include "transformer.cuh"
namespace graph {

static std::vector<float> download(const void* ptr, size_t count) {
    std::vector<B> raw(count);
    check(cudaMemcpy(raw.data(), ptr, count*sizeof(B), cudaMemcpyDeviceToHost));
    std::vector<float> result(raw.begin(),raw.end());
    for (float x:result) require(std::isfinite(x), "nonfinite graph output");
    return result;
}

// Diagnostic only. Keep production projection widths and greedy selection
// unchanged, including the last-row-only prefill path.
static Json top_scores(const B* row, size_t count) {
    auto scores=download(row,count);
    std::vector<size_t> ids(count);
    std::iota(ids.begin(),ids.end(),0);
    auto end=ids.begin()+std::min<size_t>(8,count);
    std::partial_sort(ids.begin(),end,ids.end(),[&](size_t a,size_t b) {
        return scores[a]==scores[b] ? a<b : scores[a]>scores[b];
    });
    Json result=Json::array();
    for (auto i=ids.begin();i!=end;++i) result.push_back({*i,scores[*i]});
    return result;
}

struct ProjectionChoice {
    std::string key, record;
    std::shared_ptr<TensorTuning> calibration;
    std::vector<double> medians;
    size_t selected=0, candidates=2;
};

struct ProjectionPolicy {
    std::shared_ptr<TensorTuning> timer;
    bool calibrate=false, gates_only=false;
    // A measured plan is immutable. Never merge it with process-local timing records.
    std::map<string,size_t> fixed;
    std::set<string> bound;
    std::function<std::string(const std::string&)> record_name;
    std::map<std::tuple<int,int,int,bool,bool>,std::shared_ptr<ProjectionChoice>> choices;

    ProjectionPolicy(const Json& plan,bool enabled,const Json* dispatch) {
        if (dispatch) {
            const auto& entries=dispatch->at("choices");
            require(entries.is_object() && !entries.empty(),"empty linear dispatch");
            for (const auto& entry:entries.items()) {
                const auto& index=entry.value();
                require(index.is_number_unsigned() && index>0 && index<=2,"invalid linear candidate");
                fixed.emplace(entry.key(),index.get<size_t>());
            }
            return;
        }
        const char* mode=std::getenv("MUXRT_GRAPH_TUNING");
        const char* cache=std::getenv("MUXRT_CACHE");
        if (!enabled || !mode || !cache || !*cache) return;
        calibrate=string(mode)=="calibrate";
        if (!calibrate && string(mode)!="reuse") return;
        const char* scope=std::getenv("MUXRT_GRAPH_TUNING_SCOPE");
        if (scope && *scope) {
            if (string(scope)!="gates") return;
            gates_only=true;
        }
        // The resolved plan binds the package revision and selected GPU.
        auto id=plan.value("id","");
        if (id.empty() || !plan.contains("release")) return;
        const auto& release=plan.at("release");
        auto revision=Json::array({"graph-projections-v2",id});
        for (auto file:{"worker","weights.bin","muxrt_model.json"}) {
            if (!release.contains(file)) return;
            const auto hash=release.at(file).value("sha256","");
            if (hash.size()!=64) return;
            revision.push_back(hash);
        }
        timer=muxrt::cuda::tensor_timing_cache(cudaStreamPerThread,cache,revision.dump(),128,&record_name);
    }
    std::shared_ptr<ProjectionChoice> bind(int rows,int k,int n,bool gated=false,bool eight=false) {
        if ((gates_only && !gated) || (gated && k%64!=0)) return {};
        if ((!timer && fixed.empty()) || !(rows==1 ? k%64==0 : (eight || rows>=32) && n%32==0)) return {};
        auto& choice=choices[{rows,k,n,gated,eight}];
        if (!choice) {
            auto key=Json::array({eight ? "packed8" : "packed",rows,k,n,gated}).dump();
            if (!fixed.empty() && !fixed.count(key)) return {};
            choice=std::make_shared<ProjectionChoice>();
            choice->key=key;
            if (eight) choice->candidates=panels::GridPolicy::eight_candidates(rows,k,n);
            else if (gated) choice->candidates=rows>1 ? 3 : 2;
            else choice->candidates=panels::GridPolicy::candidates(rows,k,n);
            if (!fixed.empty()) {
                choice->selected=fixed.at(key);
                require(choice->selected<choice->candidates,"ineligible linear candidate");
                bound.insert(key);
            } else if (calibrate) choice->calibration=timer;
            else if (auto winner=timer->cached_winner(key,choice->candidates,choice->medians)) {
                choice->selected=*winner;
                choice->record=record_name(key);
            } else choice->medians.clear();
        }
        return choice;
    }
};

struct NativeCall {
    std::shared_ptr<OperatorLibrary> library;
    string operation;
    muxrt_graph_call call{};

    NativeCall(std::shared_ptr<OperatorLibrary> lib,const Json& node,
               const std::vector<Operand>& args,const Shape& shape,const RowRange& range)
        : library(std::move(lib)), operation(node.at("operation").get<string>()) {
        require(library && !operation.empty() && operation.size()<=128 &&
                operation.find(char(0))==string::npos && !args.empty() &&
                args.size()<=MUXRT_GRAPH_MAX_INPUTS,"invalid native graph call");
        call.operation=operation.c_str();
        call.count=args.size();
        for (size_t i=0;i<args.size();++i) {
            require(!args[i].packed && !args[i].compact && !args[i].plane_offset,
                    "native graph call requires canonical matrices");
            call.inputs[i]={args[i].shape[0],args[i].shape[1]};
        }
        call.output={shape[0],shape[1]};
        for (auto rows=range.low ? range.low : shape[0];rows<=shape[0];++rows) {
            auto descriptor=for_rows(args,rows);
            require(library->validate(&descriptor)==0,
                    "unsupported native graph call "+operation+" at rows "+std::to_string(rows));
        }
    }
    muxrt_graph_call for_rows(const std::vector<Operand>& args,uint64_t rows) const {
        auto descriptor=call;
        if (rows!=call.output.rows) {
            descriptor.output.rows=rows;
            for (size_t i=0;i<args.size();++i)
                if (!args[i].weight) descriptor.inputs[i].rows=rows;
        }
        return descriptor;
    }
    NativeCall(const NativeCall&)=delete;
    void run(const std::vector<Operand>& args,const TensorModel::Frame& frame,void* dst,uint64_t rows) const {
        auto descriptor=for_rows(args,rows);
        const void* inputs[MUXRT_GRAPH_MAX_INPUTS];
        for (size_t i=0;i<args.size();++i) inputs[i]=args[i].get(frame,0);
        if (library->launch(&descriptor,inputs,dst,cudaStreamPerThread)!=0)
            throw std::runtime_error("native graph launch failed: "+operation);
        check(cudaGetLastError());
    }
};

struct Instruction {
    Op op;
    Shape shape;
    std::vector<Operand> args;
    Axis axis;
    bool append;
    size_t index;
    bool measure, greedy, last_only;
    float eps;
    int width;
    panels::GridPolicy grid;
    std::shared_ptr<const NativeCall> native;
#ifdef MUXRT_GRAPH_BLAS
    std::shared_ptr<muxrt::cuda::Bf16Gemm> blas;
#endif
    B* shared_prefill=nullptr;
    int min_blas_rows=1;
    int score_window=0;
    bool prompt_tail=false;
    uint32_t skip_limit=0;
    uint32_t coalesce_rows=0;
    bool omitted(const TensorModel::Frame& f) const {
        return skip_limit && prompt_only(f.request,f.position+turn_rows(f.request,f.position,skip_limit,coalesce_rows));
    }
    // A narrowed causal query is at the end of the current K/V append.
    // Its one-row output cannot be used to infer the history length.
    int first_row(const TensorModel::Frame& frame) const {
        if (!append) return 0;
        if (!last_only || op!=Op::gqa) return int(frame.position);
        const auto* keys=frame.input(args[1].input).history();
        require(keys && keys->size()>frame.position && keys->size()<=shape[0],
                "missing terminal attention history");
        return int(keys->size()-1);
    }
    int prompt_rows=0;
    std::shared_ptr<ProjectionChoice> one, prompt;
    // Only tuning-enabled packed panels need a lookup for an actual short
    // prompt or tail. The policy retains one decision per shape across layers.
    std::shared_ptr<ProjectionPolicy> tails;
    const ProjectionChoice* choice(int rows) const {
        if (rows==1) return one.get();
        if (rows==prompt_rows) return prompt.get();
        if (tails && grid.prompt_alternate(rows,args[0].shape[1],shape[1]))
            return tails->bind(rows,args[0].shape[1],shape[1],false,true).get();
        return nullptr;
    }
    bool aligned() const {
        return args[0].shape[1]%16==0 && shape[1]%16==0 && uintptr_t(args[1].weight)%4==0;
    }
    template<class Rows>
    panels::Dispatch project(const Rows& binding,int rows) const {
        const int k=args[0].shape[1], n=shape[1];
        const auto& w=args[1];
        auto packed=[&](int variant) {
            if constexpr (std::is_same_v<Rows,panels::ContiguousRows>) {
                if (w.eight) return panels::launch_eight(binding,w.weight,k,n,rows,variant,grid);
            }
            if (op==Op::gated)
                return panels::launch_gate(binding,w.weight,args[2].weight,k,n,rows,variant,grid);
            return panels::launch_projection<true>(binding,w.weight,k,n,rows,variant,grid);
        };
        if constexpr (std::is_same_v<Rows,panels::ContiguousRows>) {
#ifdef MUXRT_GRAPH_BLAS
            if (blas && rows>=min_blas_rows) {
                const B* matrix=w.weight;
                if (shared_prefill) {
                    // One worker submits each restore and its consumer on
                    // the same stream before the next layer reuses the buffer.
                    auto restore=w.eight ? panels::restore_projection<true> : panels::restore_projection<false>;
                    restore<<<dim3((k+127)/128,n/16),256,0,cudaStreamPerThread>>>(matrix,shared_prefill,k);
                    check(cudaGetLastError());
                    matrix=shared_prefill;
                }
                blas->product(matrix,binding.x,binding.y,n,k,rows);
                return {"cublas"};
            }
#endif
            if (!aligned()) {
                projection<<<dim3((n+3)/4,rows),dim3(32,4)>>>(binding.x,w.weight,binding.y,k,n);
                return {"projection"};
            }
            if (auto* option=choice(rows)) {
                if (!option->calibration)
                    return packed(option->selected);
                panels::Dispatch dispatch{};
                option->calibration->run(option->key,option->candidates,[&](size_t index) {
                    dispatch=packed(index);
                });
                return dispatch;
            }
        }
        if (w.packed) return packed(0);
        return panels::launch_projection<false>(binding,w.weight,k,n,rows);
    }
    void record_projection(const TensorModel::Frame& frame,const TensorSpec& spec,int rows,
                           panels::Dispatch dispatch,size_t requests=0,size_t local=0,panels::Dispatch second={}) const {
        Json work={{"node",index},{"rows",requests ? spec.shape()[0] : size_t(rows)},{"columns",shape[1]},
                   {"rhs_pages",0},{"storage_bytes",spec.bytes()},{"input_columns",args[0].shape[1]},
                   {"projection_kernel",dispatch.name},{"packed",args[1].packed}};
        work["multiprocessors"]=grid.multiprocessors;
        if (dispatch.tiles) work["tiles"]=dispatch.tiles;
        if (dispatch.groups) work["groups"]=dispatch.groups;
        if (auto selected=requests ? nullptr : choice(rows)) {
            const auto& option=*selected;
            work["selection"]=option.calibration ? "calibrate" : option.medians.empty() ? "miss" : "restored";
            if (option.selected && option.medians.empty()) {
                work["selection"]="fixed";
                work["candidate"]=option.selected;
            }
            if (!option.medians.empty()) {
                work["timing_record"]=option.record;
                work["dispatch_key"]=option.key;
                work["medians_ms"]=option.medians;
                work["candidate"]=option.selected;
            }
        }
        if (requests) {
            if (second.name) {
                work["columns"]=shape[1]+args[2].shape[0];
                work["parallel_columns"]={shape[1],args[2].shape[0]};
                work["projection_planes"]=Json::array({
                    {{"projection_kernel",dispatch.name},{"packed",true},{"columns",shape[1]}},
                    {{"projection_kernel",second.name},{"packed",true},{"columns",args[2].shape[0]}}});
            }
            work["projection_requests"]=requests;
            work["projection_rows"]=rows;
            if (local && local<requests) work["profile_requests"]=local;
        }
        frame.record_work(std::move(work));
    }
    void launch(const TensorModel::Frame& frame, const TensorSpec& spec, void* dst) const {
        if (native) return native->run(args,frame,dst,spec.shape()[0]);
        if (omitted(frame)) {
            if (measure) frame.record_work({{"node",index},{"rows",0},
                {prompt_tail ? "skipped_prompt_tail" : "skipped_prompt_logits",true}});
            return;
        }
        auto* out = static_cast<B*>(dst);
        const int m=shape[0], n=shape[1];
        const int first=first_row(frame);
        const int end=axis==Axis::full ? int(spec.shape()[0]) : int(append ? first+spec.shape()[0] : frame.position+1);
        const int rows=axis==Axis::keys ? m : end-first;
        // Preserve the absolute warp lane of each Softmax term, including
        // on a partial prefill block. Dropped terms all have zero mass.
        const int origin=score_window ? std::max(0,first+1-score_window)/32*32 : 0;
        const int stride=score_window ? int(spec.shape()[1]) : n;
        const int cols=axis==Axis::full || axis==Axis::rows ? n :
                       axis==Axis::keys ? end-first : end-origin;
        TokenRows<B> rhs;
        unsigned pages=0, retained=0;
        const bool keys=append && op==Op::matmul && args[1].axis==Axis::keys;
        if (keys || (append && (op==Op::gqa ||
                (op==Op::matmul && args[0].axis==Axis::probability)))) {
            const auto& tensor=frame.input(args[1].input);
            rhs=TokenRows<B>::paged(tensor,end,&pages);
            retained=tensor.history()->first_page()*Prefix::page_rows;
            pages-=tensor.history()->first_page();
        }
        if (op==Op::parallel_linear) {
            auto* x=args[0].get(frame,first);
            int k=args[0].shape[1], right=args[2].shape[0];
            panels::Dispatch emitted[2]{};
            if (args[1].eight && args[2].eight) {
                if (rows>1)
                    emitted[0]=panels::launch_parallel_prompt({x,out},args[1].weight,args[2].weight,k,n,right,rows,grid);
                else if (panels::launch_parallel({x,out},args[1].weight,args[2].weight,k,n,right,grid))
                    emitted[0]={"parallel_projection",grid.decode_depth(k,n,0)};
            } else if (args[1].eight!=args[2].eight) {
                emitted[0]=panels::launch_mixed({x,out},args[1].weight,args[2].weight,
                                                k,n,right,rows,args[1].eight,grid);
            }
            bool joined=emitted[0].name!=nullptr;
            if (!joined) {
                auto project_plane=[&](const Operand& w,B* y,int columns) {
                    panels::ContiguousRows binding{x,y};
                    if (w.eight) return panels::launch_eight(binding,w.weight,k,columns,rows,0,grid);
                    return panels::launch_projection<true>(binding,w.weight,k,columns,rows,0,grid);
                };
                emitted[0]=project_plane(args[1],out,n);
                emitted[1]=project_plane(args[2],out+size_t(rows)*n,right);
            }
            check(cudaGetLastError());
            if (measure) {
                Json planes=Json::array();
                for (int i=0;i<(joined ? 1 : 2);++i) {
                    Json plane={{"projection_kernel",emitted[i].name},{"packed",true},
                                {"columns",joined ? n+right : (i ? right : n)}};
                    if (emitted[i].tiles) plane["tiles"]=emitted[i].tiles;
                    if (emitted[i].groups) plane["groups"]=emitted[i].groups;
                    planes.push_back(plane);
                }
                frame.record_work({{"node",index},{"rows",rows},{"columns",n+right},
                    {"input_columns",k},{"parallel_columns",{n,right}},{"projection_planes",planes},
                    {"multiprocessors",grid.multiprocessors},{"storage_bytes",spec.bytes()},{"rhs_pages",0}});
            }
            return;
        }
        if (measure && op!=Op::linear && op!=Op::gated) {
            Json work={{"node",index},{"rows",rows},{"columns",cols},
                       {"rhs_pages",pages},{"storage_bytes",spec.bytes()}};
            if (score_window) work["score_origin"]=origin;
            if (pages) {
                work["rhs_first_page"]=retained/Prefix::page_rows;
                work["rhs_charged_bytes"]=frame.input(args[1].input).charge_in(frame.arena());
                work["arena_live_bytes"]=frame.arena().stats().live;
            }
            frame.record_work(std::move(work));
        }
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
        const auto* a = args[0].get(frame,first,last_only);
        if (op==Op::linear || op==Op::gated) {
            auto dispatch=project(panels::ContiguousRows{a,out},rows);
            if (measure) record_projection(frame,spec,rows,dispatch);
        } else if (op==Op::residual_rms) {
            muxrt::cuda::bf16_detail::residual_rms<<<rows,32,0,cudaStreamPerThread>>>(
                a,args[1].get(frame,first),args[2].weight,out,n,eps);
        } else if (op==Op::norm) {
            // Group boundaries stay inside a token. History and scheduling still count tokens.
            int features=width ? width : n;
            muxrt::cuda::bf16_rms(a,args[1].weight,out,rows*(n/features),features,eps,cudaStreamPerThread);
        } else if (op==Op::rms_rotary) {
            auto kernel=width==64 ? rms_rotary<64> : rms_rotary<128>;
            kernel<<<rows*(n/width),32>>>(a,args[1].weight,args[2].weight+first*width,
                args[3].weight+first*width,out,n/width,eps);
        } else if (op==Op::rotary) {
            auto d=args[1].shape[1];
            rotate<<<(rows*n+255)/256,256>>>(a,args[1].weight+first*d,args[2].weight+first*d,out,d,n,rows*n);
        } else if (op==Op::gqa) {
            auto k=append ? rhs : TokenRows<B>{args[1].get(frame,0)};
            auto v=append ? TokenRows<B>::paged(frame.input(args[2].input),end)
                          : TokenRows<B>{args[2].get(frame,0)};
            // Bound shared scores to 32 KiB plus padding. Keep the remaining
            // queries on the single-row path without changing KV coordinates.
            int grouped=grouped_queries(first,rows,width);
            if (grouped) {
                int stride=first+grouped+2;
                auto kernel=width==128 ? causal_attention<8,128> :
                            width==64 ? causal_attention<8,64> : causal_attention<8>;
                kernel<<<dim3(n/width,grouped/8),256,8*stride*sizeof(float)>>>(
                    a,k,v,out,n,args[1].shape[1],width,first,stride);
                check(cudaGetLastError());
                if (grouped==rows) return;
            }
            int tail=rows-grouped;
            int warps=tail_warps(width,end,tail);
            if (!warps) {
                auto kernel=width==64 ? staged_kernel<64>(end) : staged_kernel<128>(end);
                kernel<<<dim3(n/width,1,width/ValueStage::features),ValueStage::threads,ValueStage::bytes(end)>>>(
                    a+grouped*n,k,v,out+grouped*n,n,args[1].shape[1],width,first+grouped,end);
                check(cudaGetLastError());
                return;
            }
            direct_kernel(width,end)<<<dim3(n/width,tail),32*warps,end*sizeof(float)>>>(
                a+grouped*n,k,v,out+grouped*n,n,args[1].shape[1],width,first+grouped,end);
        } else if (op == Op::softmax) {
            normalize<<<rows,32>>>(a,out,cols,stride);
        } else if (axis==Axis::bias && score_window) {
            const auto* b=args[1].get(frame,first);
            add_bias<<<(rows*cols+255)/256,256>>>(args[0].weight ? b : a,
                (args[0].weight ? a : b)+origin,out,stride,n,rows,cols);
        } else {
            if (!rhs.pages && !rhs.data && args.size()==2) rhs.data=args[1].get(frame,op==Op::matmul ? 0 : first,last_only);
            int k=args[0].axis==Axis::probability ? end : int(args[0].shape[1]);
            int input_stride=args[0].shape[1], base=origin;
            if (args[0].score_window) {
                input_stride=frame.input(args[0].input).spec().shape()[1];
                base=std::max(0,first+1-args[0].score_window)/32*32;
            }
            compute<<<(rows*cols+255)/256,256>>>(op,a,rhs,keys,out,m,stride,k,input_stride,
                                                 rows,cols,append,retained,base);
        }
        check(cudaGetLastError());
    }
};

static Op resolve(const string& name, const Shape& shape, const std::vector<Operand>& args, float eps, int width) {
    static const std::map<string,Op> ops = {{"input",Op::input},{"embedding",Op::embedding},{"matmul",Op::matmul},
        {"transpose",Op::transpose},{"softmax",Op::softmax},{"relu",Op::relu},
        {"add",Op::add},{"mul",Op::mul},{"linear",Op::linear},{"silu",Op::silu},
        {"rms",Op::norm},{"rotary",Op::rotary},{"causal_gqa",Op::gqa}};
    require(ops.count(name), "unknown graph op "+name);
    const Op op = ops.at(name);
    size_t count = op==Op::input ? 0 : op==Op::rotary || op==Op::gqa ? 3 :
        op==Op::matmul || op==Op::add || op==Op::mul || op==Op::linear || op==Op::norm ? 2 : 1;
    require(args.size()==count, "wrong operand count for "+name);
    if (!count) return op;
    if (op==Op::embedding) {
        require(args[0].weight && shape[1]==args[0].shape[1],"invalid embedding table");
        return op;
    }
    Shape expected = args[0].shape;
    if (op==Op::linear) {
        require(args[1].weight && args[1].shape[1]==expected[1] && expected[0]<=65535,
                "invalid projection");
        expected[1]=args[1].shape[0];
    } else if (op==Op::norm) {
        uint64_t features=width ? uint64_t(width) : expected[1];
        require(args[1].weight && expected[1]%features==0 && args[1].shape==Shape{1,features}
                && eps>0 && std::isfinite(eps),
                "invalid RMS normalization");
    } else if (op==Op::rotary) {
        auto table=args[1].shape;
        require(args[1].weight && args[2].weight && args[2].shape==table && table[0]==expected[0] &&
                table[1]%2==0 && expected[1]%table[1]==0,"invalid rotary tables");
    } else if (op==Op::gqa) {
        auto kv=args[1].shape;
        require(!args[0].weight && !args[1].weight && !args[2].weight && args[2].shape==kv &&
                kv[0]==expected[0] && kv[0]<=8192 && width>0 && width<=256 &&
                kv[1]%width==0 && expected[1]%kv[1]==0,"invalid causal attention");
    } else if (op==Op::matmul) {
        require(expected[1]==args[1].shape[0], "incompatible matmul");
        expected[1] = args[1].shape[1];
    } else if (op==Op::transpose) std::swap(expected[0],expected[1]);
    else if (count==2) require(expected==args[1].shape, "broadcast unsupported");
    require(shape==expected,"incorrect output shape for "+name);
    return op;
}

#include "token_batch.cuh"

// Append rows and bounded forward matrices can share a launch. The registry fixes the
// weight, layout and reduction order; history and output storage stay private.
static TensorBatch projection_batch(const Instruction& inst,size_t limit) {
    using Binding=panels::ScatteredRows;
    return {limit, [inst](const auto& f,const TensorSpec& out) -> std::optional<Shape> {
        if (out.shape()[0]>Binding::per_request || inst.omitted(f)) return {};
        return Shape{};
    }, [inst](const std::vector<TensorBatch::Row>& batch) {
        Binding binding{};
        const int k=inst.args[0].shape[1], n=inst.shape[1];
        int count=0;
        for (const auto& row:batch) {
            const auto& f=row.frame;
            const auto rows=row.output.shape()[0];
            auto* input=inst.args[0].get(f,inst.append ? f.position : 0,inst.last_only);
            auto* result=static_cast<B*>(row.destination);
            for (size_t i=0;i<rows;++i) {
                binding.x[count]=input+i*k;
                binding.y[count++]=result+i*n;
            }
        }
        // Dual outputs are packed per request, so the second plane starts
        // after that request's rows, never after the aggregate batch.
        auto dispatch=inst.project(binding,count);
        panels::Dispatch second{};
        if (inst.op==Op::parallel_linear) {
            check(cudaGetLastError());
            const auto& right=inst.args[2];
            int offset=0;
            for (const auto& row:batch) {
                const auto rows=row.output.shape()[0];
                auto* plane=static_cast<B*>(row.destination)+rows*n;
                for (size_t i=0;i<rows;++i)
                    binding.y[offset++]=plane+i*right.shape[0];
            }
            second=panels::launch_projection<true>(binding,right.weight,k,right.shape[0],count,0,inst.grid);
        }
        check(cudaGetLastError());
        if (inst.measure) for (const auto& row:batch) {
            auto local=std::count_if(batch.begin(),batch.end(),[&](const auto& r){return r.stage==row.stage;});
            inst.record_projection(row.frame,row.output,count,dispatch,batch.size(),local,second);
        }
    }};
}

// A second lowering borrows the first plan's device allocation. The
// original graph and constant offsets are shared, only its prefix changes.
using PanelLayouts = std::map<string,std::pair<bool,bool>>;

// Scope sharing to a pair lowered from the same graph and device allocation.
// Compare launch bindings, including the per-frame
// accessor. Equal logical indices or equal matrix dimensions alone are unsafe.
struct SharedBindings {
    bool attention=false;
    struct Entry {
        Instruction inst;
        std::shared_ptr<const TensorBatch> batch;
    };
    std::map<size_t,Entry> entries;
    static bool compatible(const Instruction& a,const Instruction& b) {
        if (a.op!=b.op || a.shape!=b.shape || a.args.size()!=b.args.size() ||
            a.axis!=b.axis || a.append!=b.append || a.width!=b.width || a.eps!=b.eps ||
            a.last_only!=b.last_only || a.skip_limit!=b.skip_limit || a.measure!=b.measure ||
            a.coalesce_rows!=b.coalesce_rows ||
            a.grid.multiprocessors!=b.grid.multiprocessors) return false;
        for (size_t i=0;i<a.args.size();++i) {
            const auto& x=a.args[i];
            const auto& y=b.args[i];
            if (x.shape!=y.shape || x.weight!=y.weight || x.input!=y.input || x.axis!=y.axis ||
                x.compact!=y.compact || x.packed!=y.packed || x.eight!=y.eight ||
                x.plane_offset!=y.plane_offset) return false;
        }
        return true;
    }
    std::shared_ptr<const TensorBatch> bind(const Instruction& inst,TensorBatch batch) {
        auto it=entries.find(inst.index);
        if (it!=entries.end() && it->second.batch->limit==batch.limit && compatible(it->second.inst,inst))
            return it->second.batch;
        batch.order=inst.index+1;
        auto handle=std::make_shared<const TensorBatch>(std::move(batch));
        entries.emplace(inst.index,Entry{inst,handle});
        return handle;
    }
};
static std::unique_ptr<Model> lower(std::shared_ptr<CudaFixedPool> pool,
                                   const Json& plan, Json* inspected, B* weights,
                                   uint64_t bytes, PanelLayouts* layouts_in_use, bool reuse,
                                   SharedBindings* shared=nullptr,
                                   const std::vector<std::shared_ptr<OperatorLibrary>>& libraries={},
                                   GraphFence* fence=nullptr) {
    const auto& graph = plan.at("options").at("graph");
    const auto& nodes = graph.at("nodes");
    const auto& constants = graph.at("constants");
    require(graph.at("version")==1 && graph.at("dtype")=="bf16" && nodes.is_array() &&
            !nodes.empty() && constants.is_object(), "unsupported graph");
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

    // A projection and its embedding can share one packed allocation.
    // Any other consumer still requires canonical rows.
    RowRange range(graph);
    Iteration iteration(graph);
    Prefix prefix(graph);
    prefix.host_weights=inspected!=nullptr;
    const auto rewrites=RewritePlan(graph,prefix);
    const auto limit=prefix.prefill;
    const auto declared_batch=plan.value("step_batch",Json::object()).value("forward",Json(1u));
    require(declared_batch.is_number_unsigned(),"invalid graph batch width");
    const auto batch=declared_batch.get<uint64_t>();
    require(batch>=1 && batch<=panels::ScatteredRows::requests &&
            (batch==1 || (batch<=plan.at("max_sessions") &&
                          (range.high || (prefix.greedy && limit && prefix.phase=="append")))),"invalid graph batch width");
    panels::GridPolicy grid;
    if (!inspected) {
        int device;
        check(cudaGetDevice(&device));
        check(cudaDeviceGetAttribute(&grid.multiprocessors,cudaDevAttrMultiProcessorCount,device));
    }
    const bool reserved=graph.contains("prefix") && graph.at("prefix").contains("reserved_session");
    const bool replay=graph.contains("prefix") && graph.at("prefix").contains("decode_graph");
    const Json* dispatch=nullptr;
    if (graph.contains("prefix") && graph.at("prefix").contains("linear_dispatch")) {
        dispatch=&graph.at("prefix").at("linear_dispatch");
        const auto& sm=dispatch->at("multiprocessors");
        require(dispatch->is_object() && dispatch->size()==3 && dispatch->at("version")==1 &&
                sm.is_number_unsigned() && sm>0 && sm<=65535 && batch==1 && limit && prefix.greedy &&
                !layouts_in_use,"invalid linear dispatch");
        if (inspected) grid.multiprocessors=sm.get<int>();
        else require(sm==grid.multiprocessors,"linear dispatch device mismatch");
    }
    // Phase-specific layouts share one immutable copy per weight across all users.
    std::map<string,const B*> prefill_rows;
    std::set<string> staged;
    uint64_t extra_bytes=0, shared_bytes=0;
    std::set<string> delegated;
    // Only the launch changes between phases. Infer shapes, page leases
    // and scratch assignments once for the shared physical DAG.
    std::map<string,std::pair<string,Instruction>> phase_native;
    std::map<string,string> native_phase;
#ifdef MUXRT_GRAPH_BLAS
    std::shared_ptr<muxrt::cuda::Bf16Gemm> blas;
#endif
    if (graph.contains("prefix") && graph.at("prefix").contains("linear_providers")) {
        const auto& providers=graph.at("prefix").at("linear_providers");
        require(providers.is_object() && !providers.empty() && batch==1 && limit && !layouts_in_use,
                "invalid linear provider plan");
        for (const auto& item:providers.items()) {
            const auto& binding=item.value();
            if (dispatch || replay)
                require(binding.is_object() && binding.value("decode_layout","")=="packed" &&
                        binding.value("decode","")=="native" && binding.value("prefill","")=="cublas",
                        "linear dispatch or graph replay requires packed native decode");
            if (binding.is_object()) {
                bool threshold=binding.contains("min_rows");
                bool shared=binding.size()==(threshold ? 5 : 4) && binding.value("prefill_storage","")=="shared";
                if (threshold) {
                    const auto& rows=binding.at("min_rows");
                    require(shared && binding.value("decode_layout","")=="packed" &&
                            binding.value("prefill","")=="cublas" && binding.value("decode","")=="native" &&
                            rows.is_number_unsigned() && rows>=2 && rows<=limit,"invalid shared prefill threshold");
                }
                bool separate=(binding.size()==3 || shared) && binding.value("decode_layout","")=="packed" &&
                              binding.at("prefill")=="cublas";
                require((binding.size()==2 || separate) && binding.contains("prefill") && binding.contains("decode") &&
                        ((binding.at("prefill")=="cublas" && binding.at("decode")=="native") ||
                         (binding.at("prefill")=="native" && binding.at("decode")=="cublas")),
                        "invalid phase providers");
                if (shared) staged.insert(item.key());
                else if (separate) prefill_rows.emplace(item.key(),nullptr);
                native_phase[item.key()]=binding.at("prefill")=="native" ? "prefill" : "decode";
            } else require(binding=="cublas","unknown linear provider");
            delegated.insert(item.key());
        }
#ifdef MUXRT_GRAPH_BLAS
        require(muxrt::cuda::Bf16Gemm::supports_full_reduction(),"cuBLAS 13 unavailable");
        if (!inspected) {
            blas=std::make_shared<muxrt::cuda::Bf16Gemm>();
            blas->prepare(nullptr,true);
        }
#else
        throw std::runtime_error("worker built without cuBLAS headers");
#endif
    }
    std::set<string> projections,canonical,standard;
    for (const auto& entry:rewrites.projections) {
        standard.insert(entry.second[1]);
        standard.insert(entry.second[2]);
    }
    for (const auto& node:nodes) {
        const auto& args=node.at("args");
        for (size_t i=0;i<args.size();++i) {
            auto name=args.at(i).get<string>();
            if (!values.count(name)) continue;
            if (node.at("op")=="linear" && i==1) projections.insert(name);
            else if (node.at("op")=="embedding" && i==0) standard.insert(name);
            else canonical.insert(name);
        }
    }
    // A 16-row panel at the largest legal matrix width occupies 8 MiB.
    // Reuse one load-time block within the existing 16 MiB work allowance.
    constexpr size_t stripe_limit=8u<<20;
    size_t staging=0;
    std::vector<string> wide;
    Json layouts;
    if (inspected) layouts=Json::object();
    for (const auto& id:projections) {
        auto& op=values.at(id);
        auto n=op.shape[0], k=op.shape[1];
        const char* reason=nullptr;
        if (delegated.count(id) && !prefill_rows.count(id) && !staged.count(id)) reason="cublas";
        else if (canonical.count(id)) reason="canonical_reader";
        else if (n%16 || k%16) reason="channel_alignment";
        else if (uintptr_t(op.weight)%16) reason="address_alignment";
        if (staged.count(id)) {
            require(!reason && n/16<=65535,"requested shared layout is unavailable");
            shared_bytes=std::max<uint64_t>(shared_bytes,n*k*sizeof(B));
        }
        if (prefill_rows.count(id)) {
            require(!reason,"requested native layout is unavailable");
            uint64_t extent=n*k*sizeof(B);
            extra_bytes+=extent;
            if (!inspected) {
                auto* copy=static_cast<B*>(pool->take(extent,"prefill weight"));
                check(cudaMemcpyAsync(copy,op.weight,extent,cudaMemcpyDeviceToDevice,cudaStreamPerThread));
                prefill_rows.at(id)=copy;
            }
        }
        op.packed=!reason;
        op.eight=op.packed && batch==1 && limit && !standard.count(id) && grid.eight_outputs(k,n);
        if (layouts_in_use) {
            auto layout=std::make_pair(op.packed,op.eight);
            if (reuse) {
                require(layouts_in_use->at(id)==layout,"incompatible shared projection layout");
                if (!inspected) continue; // Already packed in place by the control.
            } else layouts_in_use->emplace(id,layout);
        }
        size_t panel_bytes=16*k*sizeof(B);
        if (op.packed && panel_bytes>48*1024) {
            auto stripe=std::min<size_t>(n/16,stripe_limit/panel_bytes)*panel_bytes;
            require(stripe>0,"projection exceeds packing workspace");
            staging=std::max(staging,stripe);
            wide.push_back(id);
            if (inspected) layouts[id]={{"layout","packed"},{"paired_gate",true},{"staging_bytes",stripe}};
            continue;
        }
        if (inspected) {
            layouts[id]={{"layout",op.packed ? "packed" : "row_major"},
                         {"paired_gate",op.packed}};
            if (reason) layouts[id]["reason"]=reason;
            continue;
        }
        if (!op.packed) continue;
        auto* panel=reinterpret_cast<uint4*>(weights+constants.at(id).at("offset").get<size_t>()/2);
        panels::pack_projection<<<n/16,256,16*k*sizeof(B)>>>(panel,k,op.eight);
        check(cudaGetLastError());
    }

    if (!inspected && staging) {
        bool packed=pool->with_workspace(staging,cudaStreamPerThread,[&](void* block) {
            auto* dst=static_cast<uint4*>(block);
            for (const auto& id:wide) {
                const auto& shape=values.at(id).shape;
                size_t k=shape[1], panel_bytes=16*k*sizeof(B);
                auto* src=reinterpret_cast<uint4*>(weights+constants.at(id).at("offset").get<size_t>()/2);
                for (size_t left=shape[0]/16;left;) {
                    size_t count=std::min(left,staging/panel_bytes);
                    panels::pack_projection_wide<<<dim3((2*k+255)/256,count),256>>>(src,dst,k,values.at(id).eight);
                    check(cudaGetLastError());
                    check(cudaMemcpyAsync(src,dst,count*panel_bytes,cudaMemcpyDeviceToDevice,cudaStreamPerThread));
                    src+=count*2*k;
                    left-=count;
                }
            }
        });
        require(packed,"insufficient projection packing workspace");
    }
    extra_bytes+=shared_bytes;
#ifdef MUXRT_GRAPH_BLAS
    B* shared_prefill=shared_bytes && !inspected ?
        static_cast<B*>(pool->take(shared_bytes,"shared prefill weights")) : nullptr;
#endif
    auto policy=std::make_shared<ProjectionPolicy>(plan,!inspected && limit && batch==1,dispatch);
    bool grouped=false;
    const char* flag=std::getenv("MUXRT_MEASURE_WORKER_STEPS");
    const bool full_trace=inspected || (flag && string(flag)=="1");
    const bool measure=full_trace || (flag && string(flag)=="bindings");
    if (replay) {
        const auto& proof=graph.at("prefix");
        require(proof.at("decode_graph")==true && prefix.contiguous && limit && batch==1 &&
                plan.at("max_sessions")==1 && !layouts_in_use && libraries.empty() &&
                !proof.contains("history_windows"),"invalid decode graph plan");
    }
    if (reserved) require(replay && graph.at("prefix").at("reserved_session")==true,
                          "reserved session requires decode graph replay");
    auto* step_fence=replay && !measure && !policy->calibrate ? fence : nullptr;
    // The native decode variant of a split provider must obey the same
    // graph edges as an instruction used in both phases.
    auto bind_launch=[step_fence](const Instruction& inst) {
        return [inst,step_fence](const auto& f,const auto& spec,void* dst){
                if (!step_fence || !step_fence->streaming()) {
                    inst.launch(f,spec,dst);
                    return;
                }
                auto& step=step_fence->decoder;
                if (inst.op==Op::embedding && f.position>=prompt_size(f.request)) step.begin();
                bool branch=step.edges.before(inst.op,inst.args,f,spec,dst);
                inst.launch(f,spec,dst);
                if (branch) step.edges.after();
            };
    };
    // The production prompt block is independent of the diagnostic
    // projection budget. Validate request overrides against the plan first.
    uint32_t diagnostic_rows=limit;
    if (graph.contains("prefix") && graph.at("prefix").contains("diagnostic_rows")) {
        const auto& rows=graph.at("prefix").at("diagnostic_rows");
        require(graph.at("prefix").contains("last_logits") && rows.is_number_integer() &&
                rows>0 && rows<=limit,"invalid diagnostic_rows");
        diagnostic_rows=rows.get<uint32_t>();
    }
    const auto coalesce_rows=prefix.coalesce_rows;
    auto block=[limit,coalesce_rows,cap=full_trace ? diagnostic_rows : limit](const Json& input,uint64_t pos){
        auto count=turn_rows(input,pos,limit,coalesce_rows);
        return cap ? std::min<uint64_t>(count,cap) : count;
    };
    // A profile retains descriptors only. Partial pages and decode may have
    // different leading extents even within one request.
    TensorRegistry registry(std::make_shared<TensorProfiles>(
        limit ? 32 : 3, [block,range,iteration](const Json& input,uint64_t pos){
            if (iteration.limit || input.contains("iterations"))
                require(pos<iteration.count(input),"invalid iteration position");
            return Shape{range.high ? range.rows(input) : block(input,pos)};
        }));
    bool narrow=false;
    if (graph.contains("prefix") && graph.at("prefix").contains("last_logits")) {
        require(prefix.greedy && prefix.phase=="append" && nodes.back().at("op")=="linear" &&
                graph.at("prefix").at("last_logits")=="n"+std::to_string(nodes.size()-1),
                "invalid terminal projection");
        // Only full logit diagnostics require every prompt row. Binding
        // traces must preserve the production shape and scratch plan.
        narrow=!full_trace;
    }
    bool skip=false;
    if (graph.contains("prefix") && graph.at("prefix").contains("skip_prompt_logits")) {
        const auto& proof=graph.at("prefix");
        require(limit && proof.contains("last_logits") && proof.at("skip_prompt_logits")==true,
                "invalid skip_prompt_logits");
        skip=narrow;
    }
    // Intermediate prompt blocks only publish state. Validate the proposed
    // cut on the logical graph before folding instructions or reusing slots.
    size_t prompt_tail=nodes.size()-1;
    if (graph.contains("prefix") && graph.at("prefix").contains("prompt_tail")) {
        const auto& proof=graph.at("prefix");
        const auto& start=proof.at("prompt_tail");
        require(proof.contains("skip_prompt_logits") && start.is_number_unsigned() &&
                start>0 && start<nodes.size()-1,"invalid prompt tail");
        prompt_tail=start.get<size_t>();
        for (size_t i=prompt_tail;i<nodes.size();++i)
            require(!prefix.history.count("n"+std::to_string(i)) && nodes[i].at("op")!="native",
                    "prompt tail cannot omit state or external calls");
    }
    size_t tail_start=nodes.size()-1;
    if (graph.contains("prefix") && graph.at("prefix").contains("last_rows")) {
        const auto& proof=graph.at("prefix");
        const auto& tail=proof.at("last_rows");
        require(proof.contains("last_logits") && tail.is_array() && !tail.empty() &&
                tail.size()<nodes.size(),"invalid terminal suffix");
        tail_start-=tail.size();
        // Walk the logical DAG before any fusion removes producers. A selected
        // branch may feed a join several instructions later.
        std::set<string> demanded;
        for (size_t i=nodes.size()-1;i>tail_start;--i) {
            for (const auto& arg:nodes.at(i).at("args"))
                demanded.insert(arg.get<string>());
            auto id="n"+std::to_string(i-1);
            require(tail.at(i-1-tail_start)==id && demanded.count(id),"invalid terminal suffix");
        }
    }
    Json lowered=Json::array();
    uint64_t workspace=0;
    std::map<string,uint64_t> scratch;
    auto reserve_pages=[&](const string& key,uint32_t capacity,uint64_t size,const string& state){
        RowLayout layout{capacity,Prefix::page_rows,[](void* dir,uint32_t first,const void* ptr,
                                                        uint32_t count,uint64_t stride){
            map_pages<<<1,32>>>(static_cast<const void**>(dir),first,
                                static_cast<const unsigned char*>(ptr),count,stride);
            check(cudaGetLastError());
        }};
        layout.map_split=[](void* dir,const void* prefix,uint32_t first,const void* ptr,
                            uint32_t count,uint64_t stride) {
            map_pages<<<1,32>>>(static_cast<const void**>(dir),first,
                                static_cast<const unsigned char*>(ptr),count,stride,
                                static_cast<const unsigned char*>(prefix));
            check(cudaGetLastError());
        };
        layout.leading_rows=true;
        if (prefix.windows.count(state)) layout.window=prefix.windows.at(state);
        layout.contiguous=prefix.direct(state);
        if (prefix.rings.count(state)) {
            layout.ring_block=limit ? limit : 1;
            require(layout.physical_pages()<layout.count() &&
                    layout.physical_pages()==prefix.rings.at(state),"incorrect history page reservation");
        }
        auto bytes=layout.reserve(size,workspace);
        registry.append_rows(key,"",std::move(layout));
        return bytes;
    };
    auto unbound=delegated;
    for (size_t i=0; i<nodes.size(); ++i) {
        const auto& node=nodes.at(i);
        string name=node.at("op"), id="n"+std::to_string(i), key=name+"."+std::to_string(i);
        require((name=="input" || name=="embedding")==(i==0) && node.at("args").is_array(), "invalid graph input");
        auto shape=matrix(node.at("shape"));
        std::vector<Operand> args;
        std::vector<string> inputs;
        auto operand=[&](const Json& ref) {
            const auto arg=ref.get<string>();
            require(values.count(arg),id+": unresolved operand "+arg);
            auto value=values.at(arg);
            if (!value.weight) {
                value.input=inputs.size();
                if (auto it=rewrites.second_plane.find(arg);it!=rewrites.second_plane.end()) {
                    value.plane_offset=it->second.second;
                    inputs.push_back(it->second.first);
                } else inputs.push_back(prefix.views.count(arg) ? prefix.views.at(arg) : arg);
            }
            return value;
        };
        for (const auto& ref:node.at("args")) args.push_back(operand(ref));
        if (name=="causal_gqa") require(node.at("width").is_number_integer() &&
            node.at("width")>0 && node.at("width")<=256,"invalid attention width");
        if (name=="rms" && node.contains("width"))
            require(node.at("width").is_number_unsigned() && node.at("width")>0 &&
                    node.at("width")<=shape[1],"invalid RMS group width");
        auto eps=node.value("eps",0.f);
        auto width=node.value("width",0);
        auto op=name=="native" ? Op::native : resolve(name,shape,args,eps,width);
        range.verify(op,args,shape);
        auto axis=prefix.verify(i,op,args);
        // In topological order all consumers are also inside this suffix.
        if (i>=tail_start && i+1<nodes.size()) {
            require(!prefix.history.count(id) && axis==Axis::rows &&
                    (op==Op::norm || op==Op::linear || op==Op::relu || op==Op::silu ||
                     (op==Op::gqa && i==tail_start && prefix.phase=="append") ||
                     ((op==Op::add || op==Op::mul) && !args[0].weight && !args[1].weight)),
                    "invalid terminal suffix");
        }
        if (rewrites.sources.count(id) || rewrites.elided.count(id)) {
            values.emplace(id,Operand{shape,nullptr,0,axis,prefix.phase=="append"});
            continue;
        }
        if (rewrites.parallel.count(id)) {
            auto peer=rewrites.parallel.at(id);
            auto right=operand(nodes.at(peer).at("args").at(1));
            require(peer<tail_start && axis==Axis::rows && args[0].axis==Axis::rows && args[0].compact &&
                    args[1].packed && right.packed && args[1].shape[1]==right.shape[1] &&
                    shape[1]%32==0 && right.shape[0]%32==0,"unsupported parallel projection layout");
            args.push_back(right);
            op=Op::parallel_linear;
            key="parallel_linear."+std::to_string(i);
        } else if (rewrites.sums.count(id)) {
            const auto& add=nodes.at(rewrites.sums.at(id)).at("args");
            inputs.clear();
            args={operand(add.at(0)),operand(add.at(1)),args.at(1)};
            require(i<tail_start && axis==Axis::rows && args[0].axis==Axis::rows &&
                    args[1].axis==Axis::rows && shape[1]<=1024 && shape[1]%4==0,
                    "unsupported residual RMS layout");
            op=Op::residual_rms;
            key="residual_rms."+std::to_string(i);
        } else if (rewrites.rotations.count(id)) {
            const auto& norm=nodes.at(rewrites.rotations.at(id));
            auto source=norm.at("args").at(0).get<string>();
            auto scale=values.at(norm.at("args").at(1).get<string>());
            width=scale.shape[1];
            require((width==64 || width==128) && args[1].shape[1]==size_t(width) &&
                    values.at(source).compact,"incompatible RMS rotary groups");
            inputs.clear();
            args={operand(source),scale,args[1],args[2]};
            eps=norm.at("eps").get<float>();
            op=Op::rms_rotary;
            key="rms_rotary."+std::to_string(i);
        } else if (rewrites.projections.count(id)) {
            const auto& pair=rewrites.projections.at(id);
            inputs={pair[0]};
            args={values.at(pair[0]),values.at(pair[1]),values.at(pair[2])};
            require(args[0].compact && args[1].packed && args[2].packed &&
                    args[1].shape==args[2].shape,"paired projections require matching packed weights");
            args[0].input=0;
            op=Op::gated;
            key="gated."+std::to_string(i);
        } else if (rewrites.consumers.count(id)) {
            auto gate=rewrites.consumers.at(id);
            auto source=rewrites.sources.at(gate);
            if (inputs.at(1)==gate) std::swap(inputs[0],inputs[1]);
            inputs[0]=source;
            args[0]=values.at(source);
            args[0].input=0;
            args[1]=values.at(inputs[1]);
            args[1].input=1;
            op=Op::silu_mul;
            key="silu_mul."+std::to_string(i);
        }
        if (prefix.views.count(id)) {
            // The matrix consumer retains the logical key shape and axis.
            // Its physical input comes from the validated row producer.
            values.emplace(id,Operand{shape,nullptr,0,axis,true});
            continue;
        }
        bool last_only=narrow && i>=tail_start;
        Instruction inst{op,shape,std::move(args),axis,prefix.phase=="append",i,measure,prefix.greedy,last_only,eps,width,grid};
        // Bind packed decode before copying its instruction into the native
        // phase. A combined plan may override only single-row launches.
        if ((policy->timer || dispatch) && (op==Op::linear || op==Op::gated) && inst.args[1].packed) {
            int k=inst.args[0].shape[1], n=shape[1];
            inst.one=policy->bind(1,k,n,op==Op::gated,inst.args[1].eight);
            if (policy->timer && !last_only && inst.args[1].eight && !policy->gates_only) inst.tails=policy;
            if (!(dispatch && !delegated.empty()) && !last_only && limit>=(inst.args[1].eight ? 64 : 32)) {
                inst.prompt_rows=limit;
                inst.prompt=policy->bind(limit,k,n,op==Op::gated,inst.args[1].eight);
            }
        }
        if (op==Op::linear && !delegated.empty() && delegated.count(node.at("args").at(1).get<string>())) {
            key="cublas_linear."+std::to_string(i);
            const auto weight=node.at("args").at(1).get<string>();
            unbound.erase(weight);
            if (native_phase.count(weight))
                phase_native.emplace("linear."+std::to_string(i),std::make_pair(native_phase.at(weight),inst));
#ifdef MUXRT_GRAPH_BLAS
            if (prefill_rows.count(weight)) {
                inst.args[1].weight=prefill_rows.at(weight);
                inst.args[1].packed=inst.args[1].eight=false;
            }
            if (staged.count(weight)) {
                inst.shared_prefill=shared_prefill;
                inst.min_blas_rows=graph.at("prefix").at("linear_providers").at(weight).value("min_rows",1);
            }
            inst.blas=blas;
#endif
        }
        if (op==Op::native) {
            auto slot=node.value("library",0u);
            require(slot<libraries.size(),"missing native operator library");
            inst.native=std::make_shared<NativeCall>(libraries[slot],node,inst.args,shape,range);
        }
        if (axis==Axis::scores && prefix.scores.count(id)) inst.score_window=prefix.scores.at(id);
        if (axis==Axis::bias || axis==Axis::probability)
            for (const auto& arg:inst.args) if (arg.score_window) inst.score_window=arg.score_window;
        if (skip && i>=prompt_tail) {
            inst.prompt_tail=i+1<nodes.size();
            inst.skip_limit=limit;
            inst.coalesce_rows=coalesce_rows;
        }
        auto storage=shape;
        if (op==Op::residual_rms) storage[1]*=2;
        if (op==Op::parallel_linear) storage[1]+=inst.args[2].shape[0];
        if (axis==Axis::keys && inst.append) std::swap(storage[0],storage[1]);
        auto capacity=uint32_t(storage[0]);
        if (inst.append) storage[0]=1;
        if (inst.score_window) {
            // Up to 31 extra columns keep the Softmax reduction order.
            auto bound=inst.score_window+std::max(1u,limit)-1+31;
            storage[1]=std::min<uint64_t>(storage[1],bound);
        }
        registry.add(key,"",[storage,block,last_only,range](const ShapeContext& c) {
            auto shape=storage;
            if (range.high) shape[0]=range.rows(c.request);
            else if (!last_only && shape[0]==1) shape[0]=block(c.request,c.position);
            return TensorSpec(DType::BF16,c.domain,shape);
        },{{"cuda.bf16",[](auto&,auto&){return true;},
            bind_launch(inst)}});
        auto bind=[&](TensorBatch implementation) {
            if (shared) registry.bind_batch(key,"",shared->bind(inst,std::move(implementation)));
            else registry.add_batch(key,"",std::move(implementation));
        };
        if (batch>1 && (op==Op::linear || op==Op::gated || op==Op::parallel_linear) && inst.aligned() &&
                (inst.args[0].compact || (range.high && range.low<=panels::ScatteredRows::per_request))) {
            bind(projection_batch(inst,batch));
            grouped=true;
        } else if (batch>1 && op==Op::gqa && inst.append) {
            if (shared && shared->attention) bind(attention_batch(inst,batch));
            else registry.add_batch(key,"",attention_batch(inst,batch));
        } else if (batch>1 && token_batchable(inst,range.high!=0)) {
            bind(token_batch(inst,batch,range.high!=0));
            if (range.high) grouped=true;
        }
        values.emplace(id,Operand{shape,nullptr,0,axis,inst.append});
        values.at(id).score_window=inst.score_window;
        auto size=storage[0]*storage[1]*2;
        if (prefix.history.count(id)) {
            size=reserve_pages(key,capacity,size,id);
        } else {
            auto rows=limit && !last_only ? limit : 1;
            if (limit && i+1==nodes.size() && !last_only) rows=diagnostic_rows;
            scratch[id]=BufferArena::charge(size*rows);
        }
        lowered.push_back({{"id",id},{"op",key},{"inputs",inputs},{"reads",Json::array()}});
        prefix.bind(lowered.back(),id,size);
    }
    if (dispatch) {
        require(policy->bound.size()==policy->fixed.size(),"unbound linear dispatch");
    }
    iteration.bind(lowered,registry,prefix.states,prefix.groups,scratch,workspace,measure);
    prefix.verify_windows(nodes);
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
        if (logits[1]>=split_vocab) workspace=workspace_sum(workspace,BufferArena::charge(scan_bytes));
        resume=[capacity,vocab=logits[1],incremental=prefix.phase=="append"](const Json& input,uint64_t pos,const Json& chunk){
            return resume_tokens(input,pos,chunk,capacity,vocab,incremental);
        };
        lowered.front()["reads"].push_back("sample");
        lowered.push_back({{"id","sample"},{"op","greedy"},{"inputs",{last}}});
        registry.add("greedy","",[block](const ShapeContext& c){
            return TensorSpec(DType::I32,c.domain,{block(c.request,c.position)});
        },
            {{"cuda.argmax",[](auto&,auto&){return true;},
              [measure,narrow,skip,step_fence,stepped_rows=prefix.phase=="append",routed=bool(layouts_in_use),reuse](const TensorModel::Frame& f,const TensorSpec& spec,void* dst){
                  if (measure && routed)
                      f.record_work({{"graph_profile",reuse ? "candidate" : "control"}});
                  auto count=spec.elements();
                  const bool trace_logits=measure && f.request.value("trace_logits",false);
                  require(!narrow || !trace_logits,"full logits require MUXRT_MEASURE_WORKER_STEPS=1");
                  if (skip && prompt_only(f.request,f.position+count)) {
                      clear_feedback<<<1,32>>>(static_cast<int*>(dst),count);
                      check(cudaGetLastError());
                      return;
                  }
                  const auto& scores=f.input(0);
                  auto shape=scores.spec().shape();
                  auto* row=static_cast<const B*>(scores.data())+(stepped_rows ? 0 : f.position*shape[1]);
                  auto unused=narrow ? count-1 : 0;
                  if (count-unused==1 && shape[1]>=split_vocab) {
                      auto temp=f.allocate(scan_bytes);
                      auto* partial=static_cast<selection::Choice*>(temp.writable());
                      selection::argmax<true><<<scan_blocks,scan_threads>>>(row,shape[1],partial);
                      check(cudaGetLastError());
                      argmax_token<<<1,partials>>>(row,shape[1],static_cast<int*>(dst),unused,partial);
                  } else {
                      argmax_token<<<count-unused,shape[1]>=split_vocab ? 1024 : 32>>>(
                          row,shape[1],static_cast<int*>(dst),unused);
                  }
                  check(cudaGetLastError());
                  if (step_fence && step_fence->decoder.edges.active) step_fence->decoder.submit();
                  if (measure && f.request.value("trace_top_scores",false))
                      f.record_work({{"position",f.position+count-1},
                                     {"top_scores",top_scores(row+(count-unused-1)*shape[1],shape[1])}});
                  if (trace_logits)
                      for (uint64_t i=0;i<spec.elements();++i)
                          f.record_work({{"position",f.position+i},{"logits",download(row+i*shape[1],shape[1])}});
              }}});
        prefix.history.insert("sample");
        prefix.bind(lowered.back(),"sample",reserve_pages("greedy",capacity,sizeof(int),"sample"),"i32");
    }
    require(unbound.empty(),"unbound linear provider weight");
    const auto& entry=prefix.phase;
    const bool stepped=entry!="forward";
    Json next=Json::array();
    if (stepped || iteration.limit) next.push_back(entry);
    Json phase={{"nodes",lowered},{"next",next},{"terminal",true}};
    Json flow={{"entry",entry},{"phases",{{entry,phase}}}};
    if (limit) {
        phase["next"]={"prefill","decode"};
        flow={{"entry","prefill"},{"phases",{{"prefill",phase}}}};
        phase["next"]={"decode"};
        flow["phases"]["decode"]=phase;
        if (!phase_native.empty()) {
            for (auto& stage:flow["phases"].items()) {
                for (auto& node:stage.value()["nodes"]) {
                    auto key=node.at("op").get<string>();
                    if (key.find("cublas_linear.")!=0) continue;
                    auto native=phase_native.find(key.substr(sizeof("cublas_")-1));
                    if (native!=phase_native.end() && native->second.first==stage.key())
                        node["op"]=native->first;
                }
            }
        }
    }
    Json expected={{"version",1},{"states",prefix.states},{"tasks",{{"forward",flow}}}};
    require(batch==1 || grouped,"no batchable graph operations");
    Json spec=prefix.groups.empty() ? Json(nullptr) : Json{{"groups",prefix.groups}};
    if (!inspected) {
        require(plan.at("execution_plan")==expected,"graph and execution plan disagree");
        require(plan.value("state_spec",Json(nullptr))==spec,"graph history layout mismatch");
    }
    const Json* assignments=nullptr;
    if (graph.contains("prefix") && graph.at("prefix").contains("scratch_slots"))
        assignments=&graph.at("prefix").at("scratch_slots");
    auto slots=bind_scratch(lowered,scratch,registry,assignments,&workspace);
    if (layouts_in_use) {
        require(prefix.greedy && limit && plan.at("max_sessions")==batch,
                "shared graphs require incremental generation with matching admission and batch widths");
        require(plan.at("execution_plan")==expected && plan.at("state_spec")==spec,
                "shared graph inspection mismatch");
    }
    if (inspected) {
        *inspected={{"version",1},{"execution_plan",expected},{"state_spec",spec},
                    {"workspace_bytes",workspace},{"scratch_slots",slots},{"scratch_bounds",scratch},
                    {"projection_layouts",{{"version",1},{"weights",std::move(layouts)}}}};
        if (!graph.contains("prefix")) (*inspected)["terminal_query"]=true;
        if (extra_bytes) (*inspected)["prefill_weight_bytes"]=extra_bytes;
        if (dispatch) (*inspected)["linear_dispatch"]=*dispatch;
        if (!delegated.empty()) (*inspected)["linear_providers"]=graph.at("prefix").at("linear_providers");
        if (iteration.limit) (*inspected)["max_iterations"]=iteration.limit;
        if (range.high) {
            (*inspected)["row_range"]=graph.at("row_range");
            (*inspected)["row_batch"]=batch;
        }
        if (!prefix.windows.empty()) (*inspected)["history_windows"]=prefix.windows;
        if (prefix.coalesce_rows) (*inspected)["coalesce_rows"]=prefix.coalesce_rows;
        if (reserved || !graph.contains("prefix")) (*inspected)["reserved_session"]=true;
        if (replay || !graph.contains("prefix")) {
            (*inspected)["decode_graph"]=true;
            (*inspected)["unpaired_decode_graph"]=true;
        }
#ifdef MUXRT_GRAPH_BLAS
        if (!graph.contains("prefix") || (replay && !delegated.empty())) (*inspected)["graph_prefill"]=true;
#endif
        if (prefix.contiguous) (*inspected)["contiguous_history"]=true;
        if (!prefix.scores.empty()) (*inspected)["score_windows"]=prefix.scores;
        if (!prefix.rings.empty()) (*inspected)["history_pages"]=prefix.rings;
        if (graph.contains("prefix") && graph.at("prefix").contains("skip_prompt_logits"))
            (*inspected)["skip_prompt_logits"]=true;
        if (prompt_tail+1<nodes.size()) (*inspected)["prompt_tail"]=prompt_tail;
        if (tail_start+1<nodes.size()) (*inspected)["last_rows"]=graph.at("prefix").at("last_rows");
        if (assignments) (*inspected)["scratch_assignments"]=*assignments;
        return nullptr;
    }
    std::shared_ptr<ProgramMemory> arena=pool;
    if (prefix.contiguous && limit && !layouts_in_use && plan.at("max_sessions")==1)
        arena=std::make_shared<muxrt::cuda::SessionCache>(pool,workspace);
    if (reserved) arena=std::make_shared<SessionSlot>(arena,workspace);
    SessionMemory memory(plan,plan.at("compute").at(0),std::move(arena),workspace,std::move(slots));
    auto width=values.at("n0").shape[1];
    auto finish=[width,stepped,tokens,greedy,capacity,iteration,narrow,skip,measure,checks=measure ? nullptr : fence](const string&,const string& phase,const Json& input,
                                uint64_t pos,const Tensor& value) -> Decision {
        // Preserve the complete forward shape for comparisons with a static
        // export. Only the host readback is narrowed to the requested row.
        if (input.contains("trace_score_row")) {
            const auto& index=input.at("trace_score_row");
            const auto& shape=value.spec().shape();
            require(measure && tokens && !greedy && !stepped && !iteration.limit &&
                    !value.history() && shape.size()==2 && shape[0]==capacity &&
                    index.is_number_unsigned() && index.get<uint64_t>()<capacity,
                    "trace_score_row requires a measured full token graph and a valid row");
            auto row=index.get<uint64_t>();
            auto* scores=static_cast<const B*>(value.data())+row*shape[1];
            return {"",Json{{"position",row},{"top_scores",top_scores(scores,shape[1])}},1,"steps"};
        }
        if (greedy) return finish_tokens(input,phase,pos,capacity,value,checks,narrow,skip);
        if ((iteration.limit && pos+1<iteration.count(input)) ||
            (stepped && pos+1<(tokens ? input.at("token_ids").size() : input.at("values").size()/width))) {
            GraphFence::intermediate(checks);
            return {phase,nullptr,1,stepped ? "rows" : "steps"};
        }
        auto shape=value.spec().shape();
        if (stepped) shape[0]=pos+1;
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
        if (checks) checks->covered();
        return {"",Json{{"shape",shape},{"values",output}},
                1,stepped ? "rows" : "steps"};
    };
    if (grouped) return std::make_unique<BatchedTensorModel>(plan,registry,finish,
        TensorModel::AllowReuse{},memory,std::move(resume));
    auto bind_phase=[&](const string& key,const string& provider) {
        auto native=phase_native.find(key);
        if (native==phase_native.end()) return registry(key,provider);
        auto op=registry("cublas_"+key,provider);
        require(op.variants.size()==1 && !op.tuning && !op.batch,"invalid shared phase binding");
        op.identity=Json::array({key,provider}).dump();
        op.variants.front().launch=bind_launch(native->second.second);
        return op;
    };
    return std::make_unique<TensorModel>(plan,bind_phase,finish,TensorModel::AllowReuse{},memory,std::move(resume));
}

class RoutedDecoder final : public Model, public StepBatch {
    std::unique_ptr<Model> control, candidate;
    std::vector<size_t> lengths;
    string batch_rule;
    bool eligible(const Json& ids) const {
        return ids.is_array() && std::binary_search(lengths.begin(),lengths.end(),ids.size());
    }
public:
    RoutedDecoder(std::unique_ptr<Model> base, std::unique_ptr<Model> alternate,
                  std::vector<size_t> selected,string rule)
        :control(std::move(base)),candidate(std::move(alternate)),lengths(std::move(selected)),batch_rule(std::move(rule)) {}
    Model& initial_batch(const Json& requests) override {
        if (batch_rule!="unanimous") return *this;
        for (const auto& row:requests) {
            // A malformed request must not prevent valid peers from opening.
            if (!row.contains("input") || !row["input"].contains("token_ids") ||
                !eligible(row["input"]["token_ids"])) return *control;
        }
        return *candidate;
    }
    BatchRows step_batch(const std::vector<Session*>& sessions) override {
        return step_batch_with_budget(sessions,0);
    }
    BatchRows step_batch_with_budget(const std::vector<Session*>& sessions,double ms) override {
        auto* base=dynamic_cast<BatchedTensorModel*>(control.get());
        auto* peer=dynamic_cast<BatchedTensorModel*>(candidate.get());
        require(base && peer,"routed graphs do not support batching");
        return base->step_with_peer(sessions,ms,peer);
    }
    Json load_report() const override {
        auto report=control->load_report();
        report["length_route"]={{"lengths",lengths},{"candidate",candidate->load_report()}};
        if (!batch_rule.empty()) report["length_route"]["batch_rule"]=batch_rule;
        return report;
    }
    std::unique_ptr<Session> open(string task,Json input) override {
        const auto& ids=input.at("token_ids");
        require(ids.is_array(),"expected token array");
        bool selected=eligible(ids);
        return (selected ? candidate : control)->open(std::move(task),std::move(input));
    }
};

static std::unique_ptr<Model> bind_graph(std::shared_ptr<CudaFixedPool> pool,
                                        const std::filesystem::path& root, const Json& plan,
                                        Json* inspected, B* weights, size_t bytes, GraphFence* fence) {
    const auto& options=plan.at("options");
    if (options.contains("operator_abi")) {
        const auto& g=options.at("graph");
        const auto& abi=options.at("operator_abi");
        require(abi.is_number_unsigned() && (abi==1 || abi==2) &&
                !options.contains("length_route") && !g.contains("prefix") && !g.contains("generation") &&
                (plan.at("max_sessions")==1 || g.contains("row_range")) && g.at("nodes").at(0).at("op")=="input" &&
                std::any_of(g.at("nodes").begin(),g.at("nodes").end(),
                            [](const Json& n){return n.at("op")=="native";}),
                "native operators require a matrix forward graph and supported ABI");
        // Package format 2 selects a library per call. Each DSO still
        // implements operator ABI 1. Validate all slots before loading any.
        std::set<unsigned> slots;
        for (const auto& node:g.at("nodes")) {
            if (node.contains("library")) {
                const auto& slot=node.at("library");
                require(node.at("op")=="native" && abi==2 && slot.is_number_unsigned() &&
                        slot>0 && slot<16,"invalid operator library slot");
            }
            if (node.at("op")=="native") slots.insert(node.value("library",0u));
        }
        require(*slots.rbegin()+1==slots.size() && (abi==2)==(slots.size()>1),
                "non-contiguous operator library slots");
        std::vector<std::shared_ptr<OperatorLibrary>> libraries;
        for (auto slot:slots) libraries.push_back(std::make_shared<OperatorLibrary>(root,slot));
        return lower(pool,plan,inspected,weights,bytes,nullptr,false,nullptr,libraries,fence);
    }
    if (!options.contains("length_route"))
        return lower(pool,plan,inspected,weights,bytes,nullptr,false,nullptr,{},fence);
    const auto& route=options.at("length_route");
    const auto rule=route.value("batch_rule",string{});
    require(route.is_object() && route.size()==(rule.empty() ? 3 : 4),"invalid shared graph route");
    if (route.contains("batch_rule"))
        require((rule=="unanimous" || rule=="shared_attention") && plan.at("max_sessions")>1 &&
                plan.at("step_batch").at("forward")>1,"invalid shared graph batch rule");
    const auto& selected=route.at("lengths");
    const auto& capacity=options.at("graph").at("nodes").at(0).at("shape").at(0);
    require(selected.is_array() && !selected.empty(),"missing shared graph lengths");
    std::vector<size_t> lengths;
    for (const auto& n:selected) {
        require(n.is_number_unsigned() && n>0 && n<=capacity &&
                (lengths.empty() || n>lengths.back()),"invalid shared graph length");
        lengths.push_back(n.get<size_t>());
    }
    auto alternate=plan;
    alternate["options"].erase("length_route");
    alternate["options"]["graph"]["prefix"]=route.at("prefix");
    alternate["execution_plan"]=route.at("execution_plan");
    PanelLayouts layouts;
    SharedBindings bindings;
    bindings.attention=rule=="shared_attention";
    auto base=lower(pool,plan,inspected,weights,bytes,&layouts,false,&bindings,{},fence);
    Json check;
    auto candidate=lower(pool,alternate,inspected ? &check : nullptr,weights,bytes,&layouts,true,&bindings,{},fence);
    if (inspected) {
        (*inspected)["length_route"]={{"lengths",lengths},{"workspace_bytes",check.at("workspace_bytes")}};
        if (!rule.empty()) (*inspected)["length_route"]["batch_rule"]=rule;
        return nullptr;
    }
    return std::make_unique<RoutedDecoder>(std::move(base),std::move(candidate),std::move(lengths),rule);
}

static std::unique_ptr<Model> load(std::shared_ptr<CudaFixedPool> pool,
                                  const std::filesystem::path& root, const Json& plan,
                                  const char* file, GraphFence* fence) {
    const auto path=root/file;
    const auto bytes=std::filesystem::file_size(path);
    require(bytes%2==0 && bytes<=pool->grant_bytes(),"invalid graph weight extent");
    B* weights=nullptr;
    if (bytes) {
        weights=static_cast<B*>(pool->take(bytes,"graph weights"));
        muxrt::cuda::upload::Ranges ranges(std::min<uint64_t>(bytes,1<<18));
        ranges.add(path,0,bytes);
        ranges.copy_to(weights,bytes);
    }
    return bind_graph(pool,root,plan,nullptr,weights,bytes,fence);
}

// Share only immutable bytes. Each lowering owns its proof, resource accounting
// and result. A failed variant prevents the entire response from being emitted.
static Json inspect(const std::filesystem::path& root,Json request,bool grouped) {
    const auto path=root/"weights.bin";
    const auto bytes=std::filesystem::file_size(path);
    require(bytes%2==0,"invalid graph weight extent");
    auto unmap=[bytes](void* address){munmap(address,bytes);};
    std::unique_ptr<void,decltype(unmap)> mapping(nullptr,unmap);
    if (bytes) {
        int fd=open(path.c_str(),O_RDONLY);
        require(fd>=0,"cannot open graph weights");
        auto address=mmap(nullptr,bytes,PROT_READ,MAP_PRIVATE,fd,0);
        close(fd);
        require(address!=MAP_FAILED,"cannot map graph weights");
        mapping.reset(address);
    }
    auto one=[&] {
        Json result;
        bind_graph(nullptr,root,request,&result,static_cast<B*>(mapping.get()),bytes,nullptr);
        return result;
    };
    if (!grouped) return one();
    auto variants=std::move(request.at("prefix_variants_v1"));
    request.erase("prefix_variants_v1");
    auto& options=request.at("options");
    auto& graph=options.at("graph");
    require(variants.is_array() && !variants.empty() && options.size()==1 &&
            !graph.contains("prefix") && !graph.contains("generation"),"invalid inspection base");
    Json results=Json::array();
    for (auto& variant:variants) {
        require(variant.is_object() && variant.contains("prefix") &&
                variant.size()==(variant.contains("generation") ? 2 : 1),"invalid inspection variant");
        graph["prefix"]=std::move(variant.at("prefix"));
        graph.erase("generation");
        if (variant.contains("generation")) graph["generation"]=std::move(variant.at("generation"));
        results.push_back(one());
    }
    return results;
}

// One host admission domain. Both slots may be assigned to either child.
// File paths and device grants always come from the enclosing deployment.
static std::unique_ptr<Model> load_group(const std::shared_ptr<CudaFixedPool>& pool,
                                        const std::filesystem::path& root,const Json& plan,GraphFence* fence) {
    const auto& options=plan.at("options");
    const auto& members=options.at("resident_graphs");
    require(members.is_array() && members.size()==2 && !options.contains("graph") &&
            !options.contains("length_route") && plan.at("max_sessions")==2 &&
            plan.at("tasks").size()==2 && plan.at("compute").size()==1,"invalid resident graph group");
    auto group=std::make_unique<SerialModels>();
    for (size_t i=0;i<members.size();++i) {
        const auto& item=members.at(i);
        auto task=item.at("task").get<string>();
        const auto& g=item.at("graph");
        require(item.size()==4 && !task.empty() && g.at("generation")=="greedy" &&
                g.at("prefix").at("fallback").is_null() &&
                std::find(plan.at("tasks").begin(),plan.at("tasks").end(),task)!=plan.at("tasks").end(),
                "invalid resident decoder task");
        Json child={{"options",{{"graph",g}}},{"compute",plan.at("compute")},
                    {"session_mib",plan.at("session_mib")},{"max_sessions",2},
                    {"execution_plan",item.at("execution_plan")},{"state_spec",item.at("state_spec")}};
        group->bind(task,load(pool,root,child,i ? "weights1.bin" : "weights0.bin",fence),"forward",2);
    }
    return group;
}
} // namespace graph

int main(int argc,char** argv) try {
    if (argc==3 && (std::string(argv[1])=="--inspect-graph" || std::string(argv[1])=="--inspect-plans")) {
        auto inspected=graph::inspect(argv[2],graph::Json::parse(std::cin),std::string(argv[1])=="--inspect-plans");
        std::cout<<inspected.dump()<<'\n';
        return 0;
    }
    graph::require(argc==1,"invalid worker arguments");
    using Lifetime=muxrt::CudaFixedPool::Lifetime;
    auto pool=std::make_shared<muxrt::CudaFixedPool>(Lifetime::Pending);
    graph::GraphFence fence;
    return muxrt::serve_model([&](const auto& root,const auto& plan){
        const auto& options=plan.at("options");
        // Lowering rejects replay unless a single contiguous session owns
        // the complete workspace. Other graphs can allocate after readiness.
        const bool reserved=options.contains("graph") && options.at("graph").contains("prefix") &&
                            options.at("graph").at("prefix").contains("reserved_session");
        pool->select_lifetime(reserved ? Lifetime::LoadOnly : Lifetime::Dynamic);
        if (options.contains("resident_graphs")) return graph::load_group(pool,root,plan,&fence);
        return graph::load(pool,root,plan,"weights.bin",&fence);
    },pool.get(),true,&fence);
} catch (const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
