#pragma once
#include "ops.cuh"
#include <muxrt/tensor_batch.hpp>
#include <nlohmann/json.hpp>
#include <fstream>
#include <filesystem>
#include <map>
#include <cstdlib>

namespace ddpm {
using Json=nlohmann::json;
using std::string;
namespace fs=std::filesystem;
inline void require(bool ok, const string& reason) {
    if (!ok) throw std::runtime_error(reason);
}
namespace execution=muxrt::execution;
using Frame=execution::TensorModel::Frame;
inline const float* input(const Frame& f,size_t i) {
    return static_cast<const float*>(f.input(i).data());
}
constexpr auto filename="diffusion_pytorch_model.safetensors";

struct Tensor {
    string id;
    int channels, side;
    string second{};
    int boundary=0;
    bool upsampled=false;
    std::vector<string> sources() const {
        if (boundary) return {id,second};
        return {id};
    }
    int pixels() const { return side*side; }
    int size() const { return channels*pixels(); }
};

// Inspection and load lower the same topology. The platform owns all
// intermediate buffers, including convolution columns and long skip edges.
struct Graph {
    size_t logical=0, width=1, sessions=2;
    Json nodes=Json::array();
    const bool measure=[] {
        const char* value=std::getenv("MUXRT_MEASURE_WORKER_STEPS");
        return value && string(value)=="1";
    }();
    std::optional<Json> scratch_plan;
    std::map<string,uint64_t> scratch;
    execution::TensorRegistry ops{std::make_shared<execution::TensorProfiles>(
        1,[](const Json&,uint64_t){return execution::Shape{3,32,32};})};

    using Launch=std::function<void(const Frame&,float*)>;
    using Rows=std::vector<execution::TensorBatch::Row>;
    using Group=std::function<void(const Rows&)>;
    Tensor emit(string kind,int channels,int side,std::vector<string> inputs,Launch launch,Group group={}) {
        auto id="n"+std::to_string(nodes.size());
        auto op=kind+"."+id;
        nodes.push_back({{"op",op},{"id",id},{"inputs",inputs},{"reads",Json::array()}});
        auto shape=execution::Shape{uint64_t(channels),uint64_t(side),uint64_t(side)};
        ops.add(op,"",[shape](const execution::ShapeContext& c) {
            return execution::TensorSpec(execution::DType::F32,c.domain,shape);
        },{{"cuda",[](auto&,auto&){return true;},
            [launch,record=measure,id,origin=logical](const Frame& f,const auto& spec,void* out) {
                launch(f,static_cast<float*>(out));
                check(cudaGetLastError());
                if (record && f.request.value("trace_tensors",false))
                    f.record_work({{"id",id},{"logical",origin},{"bytes",spec.bytes()},{"shape",spec.shape()}});
            }}});
        if (width>1 && group) {
            ops.add_batch(op,"",{width,[](const Frame&,const auto& spec) {
                return std::optional<execution::Shape>(spec.shape());
            },[group,record=measure,id,origin=logical](const Rows& rows) {
                group(rows);
                check(cudaGetLastError());
                if (record) for (const auto& row:rows) {
                    if (row.frame.request.value("trace_tensors",false))
                        row.frame.record_work({{"id",id},{"logical",origin},{"bytes",row.output.bytes()},
                            {"shape",row.output.shape()},{"batch_requests",rows.size()}});
                }
            }});
        }
        scratch[id]=execution::BufferArena::charge(uint64_t(channels)*side*side*sizeof(float));
        return {id,channels,side};
    }

    template<class Bind, class Dispatch>
    Tensor mapped(string kind,int channels,int side,const std::vector<string>& inputs,
                  Bind bind,Dispatch dispatch) {
        using Row=std::invoke_result_t<Bind,const Frame&,float*>;
        return emit(kind,channels,side,inputs,[=](const Frame& f,float* y) {
            dispatch(muxrt::cuda::RequestRows<Row,1>{{bind(f,y)}},1);
        },[=](const Rows& rows) {
            auto batch=muxrt::cuda::bind_requests<max_rows>(rows,[&](const auto& row) {
                return bind(row.frame,static_cast<float*>(row.destination));
            });
            dispatch(batch,rows.size());
        });
    }

    // Keep both source lifetimes for a virtual CHW join. Bind the trailing
    // residual or time tensor separately for each request.
    template<class Dispatch>
    Tensor spatial(string kind,int channels,int side,const Tensor& x,const string& extra,Dispatch dispatch) {
        auto inputs=x.sources();
        bool aux=!extra.empty();
        if (aux) inputs.push_back(extra);
        if (int split=x.boundary) {
            return mapped(kind,channels,side,inputs,[=](const Frame& f,float* y) {
                return Spatial<ChannelView>{{input(f,0),input(f,1),split},y,aux ? input(f,2) : nullptr};
            },dispatch);
        }
        return mapped(kind,channels,side,inputs,[=](const Frame& f,float* y) {
            return Spatial<const float*>{input(f,0),y,aux ? input(f,1) : nullptr};
        },dispatch);
    }
};

class UNet {
    Graph& graph;
    Json meta;
    float* weights=nullptr;
    size_t bytes=0, offset=0;

    const float* param(const string& name, Json shape) const {
        const auto& item=meta.at(name);
        auto bounds=item.at("data_offsets");
        require(item.at("dtype")=="F32" && item.at("shape")==shape && bounds.is_array() &&
                bounds.size()==2 && bounds[0].is_number_unsigned() && bounds[1].is_number_unsigned(),
                "invalid tensor "+name);
        size_t begin=bounds[0], end=bounds[1], length=sizeof(float);
        for (const auto& d:shape) length*=d.get<unsigned>();
        require(begin%4==0 && begin<end && end<=bytes && end-begin==length,"bad range "+name);
        return weights ? weights+begin/4 : nullptr;
    }
    Tensor project(const string& name, Tensor x, int out, int kernel, int stride,
                   string skip, bool activate, bool implicit) {
        Json shape={out,x.channels};
        if (kernel) { shape.push_back(kernel); shape.push_back(kernel); }
        auto w=param(name+".weight",shape), bias=param(name+".bias",{out});
        int side=x.side/stride, pixels=side*side;
        int in=x.channels*(kernel==3 ? 9 : 1);
        bool upsampled=x.upsampled;
        if (implicit) {
            require(kernel==3 && (side&(side-1))==0,"unsupported implicit convolution");
            return graph.mapped("conv3x3",out,side,skip.empty() ? std::vector<string>{x.id}
                : std::vector<string>{x.id,skip},[residual=!skip.empty()](const Frame& f,float* y) {
                    return Spatial<const float*>{input(f,0),y,residual ? input(f,1) : nullptr};
                },[=](auto rows,int n) {
                    dim3 grid((pixels+31)/32,(out+63)/64,n);
                    if (upsampled)
                        muxrt::cuda::conv3x3<true><<<grid,128>>>(w,rows,bias,out,in,side,stride,activate);
                    else
                        muxrt::cuda::conv3x3<<<grid,128>>>(w,rows,bias,out,in,side,stride,activate);
                });
        }
        if (kernel==3) {
            int size=in*pixels, source=x.side;
            x=graph.spatial("unfold",in,side,x,"",[=](auto rows,int n) {
                dim3 grid((size+255)/256,1,n);
                if (upsampled) unfold<true><<<grid,256>>>(rows,source,stride,size);
                else unfold<<<grid,256>>>(rows,source,stride,size);
            });
        }
        return graph.spatial("gemm",out,side,x,skip,[=](auto rows,int n) {
            gemm<<<dim3((pixels+31)/32,(out+63)/64,n),dim3(32,8)>>>(w,rows,bias,out,in,pixels,activate);
        });
    }
    Tensor normalize(const string& name, Tensor x, bool activate=true, string time={}) {
        auto g=param(name+".weight",{x.channels}), b=param(name+".bias",{x.channels});
        int size=x.size()/32,pixels=x.pixels();
        return graph.spatial("group_norm",x.channels,x.side,x,time,[=](auto rows,int n) {
            norm<<<dim3(32,1,n),256>>>(rows,g,b,size,pixels,activate);
        });
    }
    Tensor apply(const Json& node,const std::vector<Tensor>& args) {
        auto op=node.at("op").get<string>();
        auto x=args.at(0);
        auto same=[&](Tensor y){return x.channels==y.channels && x.side==y.side;};
        bool implicit=op=="project" && node.contains("implementation");
        bool resize=op=="nearest" && node.contains("implementation");
        bool view=op=="concat" && node.contains("implementation");
        require(!node.contains("implementation") ||
                (implicit && node.at("implementation")=="implicit_3x3") ||
                (resize && node.at("implementation")=="nearest_view") ||
                (view && node.at("implementation")=="channel_view"),
                "unsupported denoiser implementation");
        for (size_t i=0;i<args.size();++i)
            require(!args[i].boundary || (i==0 && (op=="norm" ||
                    (op=="project" && node.at("kernel")==1))),"unsupported channel view consumer");
        for (size_t i=0;i<args.size();++i)
            require(!args[i].upsampled || (i==0 && op=="project" && node.at("kernel")==3 &&
                    node.at("stride")==1),"unsupported nearest view consumer");
        if (op=="project") {
            for (auto field:{"channels","kernel","stride"})
                require(node.at(field).is_number_unsigned() && node.at(field)<=512,"bad projection field");
            int out=node.at("channels"), kernel=node.at("kernel"), stride=node.at("stride");
            require(args.size()<=2 && out>0 && (kernel==0 || kernel==1 || kernel==3) &&
                    (stride==1 || (stride==2 && kernel==3 && x.side%2==0)) &&
                    (kernel==0 || x.side>1),"bad projection");
            if (args.size()==2)
                require(args[1].channels==out && args[1].side==x.side/stride,"bad residual");
            return project(node.at("name"),x,out,kernel,stride,
                           args.size()==2 ? args[1].id : "",node.at("activate"),implicit);
        }
        if (op=="norm") {
            require(x.channels%32==0 && x.side>1 && args.size()<=2,"bad group norm");
            if (args.size()==2)
                require(args[1].channels==x.channels && args[1].side==1,"bad time bias");
            return normalize(node.at("name"),x,node.at("activate"),args.size()==2 ? args[1].id : "");
        }
        if (op=="attention") {
            require(args.size()==3 && same(args[1]) && same(args[2]) && x.channels==256 &&
                    x.side>1 && x.side<=16,"bad attention");
            int pixels=x.pixels();
            return graph.mapped(op,256,x.side,{x.id,args[1].id,args[2].id},[](const Frame& f,float* y) {
                return Attention{input(f,0),input(f,1),input(f,2),y};
            },[pixels](auto rows,int n) {
                attend<<<dim3(pixels,1,n),256>>>(rows,pixels);
            });
        }
        if (op=="concat") {
            require(args.size()==2 && x.side==args[1].side && x.side>1 &&
                    x.channels+args[1].channels<=512,"bad concat");
            if (view) {
                require(x.id!=args[1].id,"duplicate channel view source");
                return {x.id,x.channels+args[1].channels,x.side,args[1].id,x.size()};
            }
            int a=x.size(),b=args[1].size();
            return graph.emit(op,x.channels+args[1].channels,x.side,{x.id,args[1].id},
                [a,b](const Frame& f,float* y) {
                    check(cudaMemcpyAsync(y,input(f,0),a*sizeof(float),cudaMemcpyDeviceToDevice));
                    check(cudaMemcpyAsync(y+a,input(f,1),b*sizeof(float),cudaMemcpyDeviceToDevice));
                });
        }
        require(op=="nearest" && args.size()==1 && x.side>1 && x.side<=16,"bad upsample or unknown op");
        if (resize) return {x.id,x.channels,2*x.side,{},0,true};
        int size=4*x.size(),side=x.side;
        return graph.spatial(op,x.channels,2*side,x,"",[=](auto rows,int n) {
            nearest<<<dim3((size+255)/256,1,n),256>>>(rows,side,size);
        });
    }
public:
    UNet(Graph& g,const fs::path& root) : graph(g) {
        auto read=[&](const char* name) {
            require(fs::file_size(root/name)<65536,"oversized configuration");
            return Json::parse(std::ifstream(root/name));
        };
        auto c=read("config.json"), s=read("scheduler_config.json");
        require(c.at("_class_name")=="UNet2DModel" && c.at("sample_size")==32 &&
                c.at("layers_per_block")==2 && c.at("norm_num_groups")==32 &&
                c.at("block_out_channels")==Json::array({128,256,256,256}) &&
                c.at("downsample_padding")==0 && c.at("act_fn")=="silu" &&
                c.at("freq_shift")==1 && c.at("flip_sin_to_cos")==false &&
                c.at("norm_eps")==1e-6 && c.at("attention_head_dim").is_null() &&
                c.at("center_input_sample")==false && c.at("time_embedding_type")=="positional" &&
                c.at("down_block_types")==Json::array({"DownBlock2D","AttnDownBlock2D","DownBlock2D","DownBlock2D"}) &&
                c.at("up_block_types")==Json::array({"UpBlock2D","UpBlock2D","AttnUpBlock2D","UpBlock2D"}) &&
                s.at("beta_start")==0.0001 && s.at("beta_end")==0.02 &&
                s.at("beta_schedule")=="linear" && s.at("num_train_timesteps")==1000 &&
                s.at("clip_sample")==true && s.at("trained_betas").is_null(),"unsupported DDPM configuration");
        std::ifstream file(root/filename,std::ios::binary);
        uint64_t size=0;
        file.read(reinterpret_cast<char*>(&size),8);
        require(file && size>0 && size<=1048576,"bad tensor header");
        string header(size,' ');
        require(bool(file.read(header.data(),size)),"short tensor header");
        meta=Json::parse(header);
        offset=8+size;
        require(fs::file_size(root/filename)==143020084,"expected CIFAR-10 checkpoint");
        bytes=fs::file_size(root/filename)-offset;
    }
    template<class Pool> void load(Pool& pool, const fs::path& root) {
        weights=static_cast<float*>(pool.take(bytes,"UNet"));
        std::ifstream file(root/filename,std::ios::binary);
        file.seekg(offset);
        std::vector<char> chunk(4<<20);
        for (size_t i=0; i<bytes; i+=chunk.size()) {
            size_t n=std::min(chunk.size(),bytes-i);
            require(bool(file.read(chunk.data(),n)),"truncated weights");
            check(cudaMemcpy(weights+i/4,chunk.data(),n,cudaMemcpyHostToDevice));
        }
    }
    Tensor lower(Tensor image,Tensor time,const fs::path& descriptor) {
        require(fs::file_size(descriptor)<=1048576,"oversized descriptor");
        auto config=Json::parse(std::ifstream(descriptor));
        auto width=config.value("batch_size",Json(1u));
        require(width.is_number_unsigned() && width>=1 && width<=max_rows,"bad batch size");
        graph.width=width.get<size_t>();
        auto sessions=config.value("max_sessions",Json(std::max(size_t(2),graph.width)));
        require(sessions.is_number_unsigned() && sessions>=width && sessions<=64,"bad session count");
        graph.sessions=sessions.get<size_t>();
        auto& program=config.at("denoiser");
        if (program.contains("scratch_slots")) graph.scratch_plan=program.at("scratch_slots");
        auto& nodes=program.at("nodes");
        require(program.at("version")==1 && nodes.is_array() && !nodes.empty() && nodes.size()<=1024,
                "unsupported denoiser graph");
        std::vector<Tensor> values{image,time};
        std::vector<bool> consumed(nodes.size()+2);
        for (const auto& node:nodes) {
            auto& edges=node.at("inputs");
            require(edges.is_array() && !edges.empty() && edges.size()<=3,"bad denoiser arity");
            std::vector<Tensor> args;
            for (const auto& edge:edges) {
                require(edge.is_number_unsigned() && edge<values.size(),"invalid denoiser edge");
                auto index=edge.get<size_t>();
                args.push_back(values[index]);
                consumed[index]=true;
            }
            graph.logical=values.size();
            values.push_back(apply(node,args));
        }
        for (size_t i=0;i+1<values.size();++i) require(consumed[i],"unused denoiser value");
        graph.logical=0;
        auto result=values.back();
        require(!result.boundary && !result.upsampled && result.channels==3 && result.side==32,"bad noise shape");
        return result;
    }
};
} // namespace ddpm
