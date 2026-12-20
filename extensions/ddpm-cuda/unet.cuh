#pragma once
#include "ops.cuh"
#include <muxrt/tensor_planner.hpp>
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
    int pixels() const { return side*side; }
    int size() const { return channels*pixels(); }
};

// Inspection and load lower the same topology. The platform owns all
// intermediate buffers, including convolution columns and long skip edges.
struct Graph {
    Json nodes=Json::array();
    const bool measure=[] {
        const char* value=std::getenv("MUXRT_MEASURE_WORKER_STEPS");
        return value && string(value)=="1";
    }();
    std::map<string,uint64_t> scratch;
    execution::TensorRegistry ops{std::make_shared<execution::TensorProfiles>(
        1,[](const Json&,uint64_t){return execution::Shape{3,32,32};})};

    using Launch=std::function<void(const Frame&,float*)>;
    Tensor emit(string kind,int channels,int side,std::vector<string> inputs,Launch launch) {
        auto id="n"+std::to_string(nodes.size());
        auto op=kind+"."+id;
        nodes.push_back({{"op",op},{"id",id},{"inputs",inputs},{"reads",Json::array()}});
        auto shape=execution::Shape{uint64_t(channels),uint64_t(side),uint64_t(side)};
        ops.add(op,"",[shape](const execution::ShapeContext& c) {
            return execution::TensorSpec(execution::DType::F32,c.domain,shape);
        },{{"cuda",[](auto&,auto&){return true;},
            [launch,record=measure,id](const Frame& f,const auto& spec,void* out) {
                launch(f,static_cast<float*>(out));
                check(cudaGetLastError());
                if (record && f.request.value("trace_tensors",false))
                    f.record_work({{"id",id},{"bytes",spec.bytes()},{"shape",spec.shape()}});
            }}});
        scratch[id]=execution::BufferArena::charge(uint64_t(channels)*side*side*sizeof(float));
        return {id,channels,side};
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
    Tensor project(const string& name, Tensor x, int out, int kernel=0, int stride=1,
                   string skip={}, bool activate=false) {
        Json shape={out,x.channels};
        if (kernel) { shape.push_back(kernel); shape.push_back(kernel); }
        auto w=param(name+".weight",shape), bias=param(name+".bias",{out});
        int side=x.side/stride, pixels=side*side;
        int in=x.channels*(kernel==3 ? 9 : 1);
        if (kernel==3) {
            int size=in*pixels, source=x.side;
            x=graph.emit("unfold",in,side,{x.id},[=](const Frame& f,float* y) {
                unfold<<<(size+255)/256,256>>>(input(f,0),y,source,stride,size);
            });
        }
        std::vector<string> inputs{x.id};
        bool residual=!skip.empty();
        if (residual) inputs.push_back(skip);
        return graph.emit("gemm",out,side,inputs,[=](const Frame& f,float* y) {
            gemm<<<dim3((pixels+31)/32,(out+63)/64),dim3(32,8)>>>(
                w,input(f,0),y,bias,out,in,pixels,residual ? input(f,1) : nullptr,activate);
        });
    }
    Tensor normalize(const string& name, Tensor x, bool activate=true, string time={}) {
        auto g=param(name+".weight",{x.channels}), b=param(name+".bias",{x.channels});
        std::vector<string> inputs{x.id};
        bool timed=!time.empty();
        if (timed) inputs.push_back(time);
        int size=x.size()/32,pixels=x.pixels();
        return graph.emit("group_norm",x.channels,x.side,inputs,[=](const Frame& f,float* y) {
            norm<<<32,256>>>(input(f,0),y,g,b,size,pixels,activate,timed ? input(f,1) : nullptr);
        });
    }
    Tensor residual(const string& name, Tensor x, int out, Tensor time) {
        auto h=project(name+".conv1",normalize(name+".norm1",x),out,3);
        auto t=project(name+".time_emb_proj",time,out);
        auto y=normalize(name+".norm2",h,true,t.id);
        auto skip=x.channels==out ? x : project(name+".conv_shortcut",x,out,1);
        return project(name+".conv2",y,out,3,1,skip.id);
    }
    Tensor attention(const string& name, Tensor x) {
        require(x.channels==256 && x.pixels()<=256,"unsupported attention dimensions");
        auto h=normalize(name+".group_norm",x,false);
        auto q=project(name+".query",h,256), k=project(name+".key",h,256);
        auto v=project(name+".value",h,256);
        int pixels=x.pixels();
        h=graph.emit("attention",x.channels,x.side,{q.id,k.id,v.id},[pixels](const Frame& f,float* y) {
            attend<<<pixels,256>>>(input(f,0),input(f,1),input(f,2),y,pixels);
        });
        return project(name+".proj_attn",h,256,0,1,x.id);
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
    Tensor lower(Tensor image,Tensor time) {
        for (int i=1;i<=2;++i)
            time=project("time_embedding.linear_"+std::to_string(i),time,512,0,1,{},true);
        auto x=project("conv_in",image,128,3);
        std::vector<Tensor> stored{x};
        for (int i=0;i<4;++i) {
            string p="down_blocks."+std::to_string(i)+".";
            for (int j=0;j<2;++j) {
                x=residual(p+"resnets."+std::to_string(j),x,i ? 256 : 128,time);
                if (i==1) x=attention(p+"attentions."+std::to_string(j),x);
                stored.push_back(x);
            }
            if (i<3) {
                x=project(p+"downsamplers.0.conv",x,x.channels,3,2);
                stored.push_back(x);
            }
        }
        x=residual("mid_block.resnets.0",x,256,time);
        x=attention("mid_block.attentions.0",x);
        x=residual("mid_block.resnets.1",x,256,time);
        for (int i=0;i<4;++i) {
            string p="up_blocks."+std::to_string(i)+".";
            for (int j=0;j<3;++j) {
                auto skip=stored.back(); stored.pop_back();
                require(x.side==skip.side,"UNet skip mismatch");
                int a=x.size(),b=skip.size();
                auto joined=graph.emit("concat",x.channels+skip.channels,x.side,{x.id,skip.id},
                    [a,b](const Frame& f,float* y) {
                        check(cudaMemcpyAsync(y,input(f,0),a*sizeof(float),cudaMemcpyDeviceToDevice));
                        check(cudaMemcpyAsync(y+a,input(f,1),b*sizeof(float),cudaMemcpyDeviceToDevice));
                    });
                x=residual(p+"resnets."+std::to_string(j),joined,
                           i==3 ? 128 : 256,time);
                if (i==2) x=attention(p+"attentions."+std::to_string(j),x);
            }
            if (i<3) {
                int size=4*x.size(),side=x.side;
                auto up=graph.emit("nearest",x.channels,2*side,{x.id},[=](const Frame& f,float* y) {
                    nearest<<<(size+255)/256,256>>>(input(f,0),y,side,size);
                });
                x=project(p+"upsamplers.0.conv",up,x.channels,3);
            }
        }
        return project("conv_out",normalize("conv_norm_out",x),3,3);
    }
};
} // namespace ddpm
