#include <algorithm>
#include "network.cuh"
#include "../cuda-common/media.hpp"
#include <muxrt/model_worker.hpp>
#include <muxrt/cuda_fixed_pool.hpp>

namespace whisper {
class Model final:public muxrt::Model {
    Network network;
    bool active=false;

    struct Recording final:public muxrt::Session {
        Model& owner;
        std::vector<uint8_t> pcm;
        std::vector<int> tokens;
        int position=0;

        Recording(Model& model,const Json& input):owner(model) {
            require(input.is_object() && input.size()==1 && input.contains("pcm_base64"),
                    "expected pcm_base64 (mono 16 kHz PCM16LE)");
            pcm=muxrt_media::decode(input.at("pcm_base64").get_ref<const string&>(),audio::samples*2);
            require(!pcm.empty() && pcm.size()%2==0,"expected whole PCM16 samples");
            owner.active=true;
        }
        ~Recording() override {owner.active=false;}

        Json step() override {
            if(!pcm.empty()) {
                owner.network.encode(pcm);
                // Digital silence contains no speech. Preserve the encoder work
                // record and avoid inventing words from the decoder prior.
                if (std::all_of(pcm.begin(), pcm.end(), [](uint8_t b){ return b==0; }))
                    return {{"phase","encode_audio"},{"work",{{"unit","frames"},{"count",3000}}},
                            {"output",{{"token_ids",Json::array()},{"truncated",false}}}};
                pcm.clear();
                return {{"phase","encode_audio"},{"work",{{"unit","frames"},{"count",3000}}},
                        {"next_phase","decode"}};
            }
            // English, transcription, no timestamps. Rebuild every prefix
            // after encoding, so the previous recording cannot leak state.
            if(position==0) {
                for(int id:{50258,50259,50359}) owner.network.decode(id,position++);
            }
            int next=owner.network.decode(tokens.empty()?50363:tokens.back(),position++);
            Json reply={{"phase","decode"},{"work",{{"unit","tokens"},{"count",1}}}};
            if(next!=50257) tokens.push_back(next);
            if(next==50257 || position==448)
                reply["output"]={{"token_ids",tokens},{"truncated",next!=50257}};
            else reply["next_phase"]="decode";
            return reply;
        }
    };
public:
    Model(muxrt::CudaFixedPool& pool,const fs::path& root):network(root) {
        network.load([&](size_t bytes,const char* label){return pool.take(bytes,label);});
    }
    std::unique_ptr<muxrt::Session> open(string task,Json input) override {
        require(!active && task=="transcribe","expected one active transcription");
        return std::make_unique<Recording>(*this,input);
    }
};
}

int main(int argc,char** argv) try {
    using namespace whisper;
    if(argc==4 && string(argv[1])=="--inspect") {
        Network inspect{argv[2]};
        Json files={"config.json","generation_config.json","preprocessor_config.json",
                    "tokenizer.json","model.safetensors"};
        auto mib=muxrt::CudaFixedPool::resident_mib(inspect.inspect_bytes());
        Json target={{"max_sessions",1},{"resident_mib",{{"$device",mib},{"cpu:0",256}}},
                     {"work_mib",{{"$device",16}}},{"session_mib",Json::object()}};
        std::cout<<Json{{"files",files},{"target",target}}<<'\n';
        return 0;
    }
    require(argc==1,"invalid arguments");
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);
    muxrt::CudaFixedPool pool;
    return muxrt::serve_model([&](const fs::path& root,const Json&) {
        return std::make_unique<Model>(pool,root);
    },&pool);
} catch(const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
