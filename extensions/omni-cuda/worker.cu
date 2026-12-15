#include "encoders.cuh"
#include "../cuda-common/media.hpp"

namespace omni {
using Position=muxrt::cuda::Position;
struct Axis { int time,row,column,feature; };

__global__ void replace_features(float* x,const Position* pos,const Axis* axes,const float* embeddings) {
    int i=blockIdx.x;
    int at=axes[pos[i].index].feature;
    if (at>=0) for (int d=threadIdx.x;d<2048;d+=256) x[i*2048+d]=embeddings[at*2048+d];
}

__global__ void mrope(float* q,float* k,float* v,Matrix qb,Matrix kb,Matrix vb,
                      const Position* pos,const Axis* axes) {
    int i=blockIdx.x, h=blockIdx.y, d=threadIdx.x;
    auto a=axes[pos[i].index];
    int coordinate=d<16?a.time:d<40?a.row:a.column;
    float s,c;
    sincosf(coordinate*powf(1000000.f,-float(d)/64),&s,&c);
    int j=(h%16)*128+d;
    auto x=(h<16?q:k)+i*(h<16?2048:256);
    auto b=h<16?qb:kb;
    float left=x[j]+__bfloat162float(b[j]),right=x[j+64]+__bfloat162float(b[j+64]);
    x[j]=left*c-right*s; x[j+64]=right*c+left*s;
    if (h>=16) {
        v[i*256+j]+=__bfloat162float(vb[j]);
        v[i*256+j+64]+=__bfloat162float(vb[j+64]);
    }
}

class Thinker final : public Decoder {
public:
    Encoders enc;
    Axis* axes;
    float* embeddings;
    // Match BF16 projection inputs in the Thinker. Dense text models keep
    // the extra BF16 correction pass. Both paths accumulate in FP32.
    Thinker(ProgramMemory& pool,const Weights& weights,const Json& plan)
        : Decoder(pool,weights,plan,false), enc(weights,&pool) {
        axes=static_cast<Axis*>(pool.take(1024*sizeof(Axis),"rotary coordinates"));
        embeddings=static_cast<float*>(pool.take(116*2048*4,"media embeddings"));
    }
    void condition(float* x,const Position* pos,unsigned n) override {
        replace_features<<<n,256>>>(x,pos,axes,embeddings);
    }
    void heads(unsigned layer,float* q,float* k,float* v,Matrix,Matrix,
               const Position* pos,unsigned n) override {
        auto b=enc.biases[layer];
        mrope<<<dim3(n,18),64>>>(q,k,v,b[0],b[1],b[2],pos,axes);
    }
};

// Media scratch is exclusive to a single session. Every step finishes
// device access before returning control to the machine scheduler.
class Model final : public muxrt::Model {
    Thinker thinker;
    bool busy=false;
    struct Request final : Session {
        Model& owner;
        std::unique_ptr<Session> text;
        std::vector<uint8_t> rgb,pcm;
        Request(Model& model,Json input) : owner(model) {
            if (input.contains("attachments")) {
                auto& media=input.at("attachments");
                require(media.is_object(),"expected attachments object");
                for (const auto& [key,value]:media.items()) {
                    require(key=="rgb" || key=="pcm","expected rgb or pcm bytes");
                    auto& dest=key=="rgb"?rgb:pcm;
                    if(value.is_string()) {
                        dest=muxrt_media::decode(value.get_ref<const string&>(),128000);
                    } else {
                        require(value.is_array() && value.size()<=128000,"invalid attachment");
                        for(const auto& byte:value) {
                            require(byte.is_number_unsigned() && byte<=255,"invalid attachment byte");
                            dest.push_back(byte.get<unsigned>());
                        }
                    }
                    require(key=="rgb" ? dest.size()==112*112*3 : !dest.empty() && dest.size()%1280==0,
                            "expected 112x112 RGB8 or 40ms units of mono 16kHz PCM16LE");
                }
                input.erase("attachments");
            }
            bool image=false,audio=false;
            std::vector<Axis> axes;
            std::vector<int> tokens;
            int next=0;
            auto append=[&](int token,int source) {
                axes.push_back({next,next,next,source});
                tokens.push_back(token);
                ++next;
            };
            const auto& ids=input.at("input_ids");
            require(ids.is_array() && !ids.empty() && ids.size()<=1024,"invalid prompt");
            for (const auto& id:ids) {
                require(id.is_number_unsigned() && id<151936,"invalid Thinker token");
                int token=id.get<int>();
                if (token==151655) {
                    require(!image && !rgb.empty(),"expected one image marker and rgb");
                    image=true;
                    for (int j=0;j<16;++j) {
                        axes.push_back({next,next+j/4,next+j%4,j});
                        tokens.push_back(token);
                    }
                    next+=4;
                } else if (token==151646) {
                    require(!audio && !pcm.empty(),"expected one audio marker and pcm");
                    audio=true;
                    for (unsigned j=0;j<pcm.size()/1280;++j) append(token,16+j);
                } else {
                    require(token!=151656,"video input is unsupported");
                    append(token,-1);
                }
            }
            require(image==!rgb.empty() && audio==!pcm.empty() && axes.size()<=1024,
                    "missing media marker or expanded prompt too long");
            while (axes.size()<1024) {
                axes.push_back({next,next,next,-1});
                ++next;
            }
            input["input_ids"]=tokens;
            text=owner.thinker.open("generate",std::move(input));
            check(cudaMemcpy(owner.thinker.axes,axes.data(),axes.size()*sizeof(Axis),cudaMemcpyHostToDevice));
            owner.busy=true;
        }
        ~Request() override { owner.busy=false; }
        Json step() override {
            auto& net=owner.thinker;
            if (!pcm.empty()) {
                net.enc.audio(pcm,net.embeddings+16*2048);
                pcm.clear();
                return {{"phase","audio"},{"next_phase",rgb.empty()?"prefill":"vision"}};
            }
            if (!rgb.empty()) {
                net.enc.vision(rgb,net.embeddings);
                rgb.clear();
                return {{"phase","vision"},{"next_phase","prefill"}};
            }
            return text->step();
        }
    };
public:
    Model(ProgramMemory& pool,const Weights& cp,const Json& plan):thinker(pool,cp,plan) {}
    std::unique_ptr<Session> open(string task,Json input) override {
        require(!busy && task=="generate","expected one active generation");
        return std::make_unique<Request>(*this,std::move(input));
    }
};
} // namespace omni

int main(int argc,char** argv) try {
    if (argc==4 && std::string(argv[1])=="--inspect") {
        omni::Weights cp(argv[2]);
        omni::Encoders validate(cp,nullptr);
        std::cout << cp.describe() << '\n';
        return 0;
    }
    dense::require(argc==1,"invalid arguments");
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);
    muxrt::CudaFixedPool pool;
    return muxrt::serve_model([&](const std::filesystem::path& root,const muxrt::Json& plan) {
        return std::make_unique<omni::Model>(pool,omni::Weights(root),plan);
    },&pool);
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
