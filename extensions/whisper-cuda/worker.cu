#include <algorithm>
#include "network.cuh"
#include "../cuda-common/media.hpp"
#include <muxrt/model_worker.hpp>
#include <muxrt/cuda_fixed_pool.hpp>

namespace whisper {
class Model final:public muxrt::Model, public muxrt::StepBatch {
    // Bound unbudgeted decoder work. Yield earlier on either EOS and
    // preserve single-token safe points whenever the host supplies a budget.
    static constexpr int window=4;
    Network network;
    bool active[Network::slots]={};

    struct Recording final:public muxrt::Session {
        Model& owner;
        std::vector<uint8_t> pcm;
        std::vector<int> tokens;
        const int slot;
        int position=0;
        bool truncated=false;

        Recording(Model& model,int index,const Json& input):owner(model),slot(index) {
            require(input.is_object() && input.size()==1 && input.contains("pcm_base64"),
                    "expected pcm_base64 (mono 16 kHz PCM16LE)");
            pcm=muxrt_media::decode(input.at("pcm_base64").get_ref<const string&>(),audio::samples*2);
            require(!pcm.empty() && pcm.size()%2==0,"expected whole PCM16 samples");
            owner.active[slot]=true;
        }
        ~Recording() override {owner.active[slot]=false;}

        Json offer(Json reply) const {
            reply["next_phase"]="decode";
            reply["batch_key"]="decode/"+std::to_string(position);
            return reply;
        }
        int previous() const {return tokens.empty()?50363:tokens.back();}
        bool commit(int next) {
            position=position ? position+1 : 4;
            if(next!=50257) tokens.push_back(next);
            truncated=next!=50257 && position==448;
            return next==50257 || truncated;
        }
        Json report(int count,bool done) {
            Json reply={{"phase","decode"},{"work",{{"unit","tokens"},{"count",count}}}};
            if(!done) return offer(std::move(reply));
            reply["output"]={{"token_ids",tokens},{"truncated",truncated}};
            return reply;
        }
        Json step() override {return advance(window);}
        Json step_with_budget(double) override {return advance(1);}
        Json advance(int limit) {
            if(!pcm.empty()) {
                owner.network.encode(pcm,slot);
                // Digital silence contains no speech. Preserve the encoder work
                // record and avoid inventing words from the decoder prior.
                if (std::all_of(pcm.begin(), pcm.end(), [](uint8_t b){ return b==0; }))
                    return {{"phase","encode_audio"},{"work",{{"unit","frames"},{"count",3000}}},
                            {"output",{{"token_ids",Json::array()},{"truncated",false}}}};
                pcm.clear();
                return offer({{"phase","encode_audio"},{"work",{{"unit","frames"},{"count",3000}}}});
            }
            for(int count=1;;count++) {
                int result[Network::slots];
                owner.decode(*this,nullptr,result);
                bool done=commit(result[0]);
                if(done || count==limit) return report(count,done);
            }
        }
    };
    void decode(Recording& a,Recording* b,int* result) {
        const int width=b ? 2 : 1;
        int pos=a.position;
        if(!pos) {
            for(int id:{50258,50259,50359})
                network.decode(a.slot,width,pos++,id,id,result);
        }
        network.decode(a.slot,width,pos,a.previous(),b ? b->previous() : 0,result);
    }
public:
    Model(muxrt::CudaFixedPool& pool,const fs::path& root):network(root) {
        network.load([&](size_t bytes,const char* label){return pool.take(bytes,label);});
    }
    std::unique_ptr<muxrt::Session> open(string task,Json input) override {
        require(task=="transcribe","expected transcription");
        for(int i=0;i<Network::slots;i++)
            if(!active[i]) return std::make_unique<Recording>(*this,i,input);
        throw std::runtime_error("transcription slots exhausted");
    }
    muxrt::BatchRows step_batch(const std::vector<muxrt::Session*>& sessions) override {
        return paired(sessions,window);
    }
    muxrt::BatchRows step_batch_with_budget(const std::vector<muxrt::Session*>& sessions,double) override {
        return paired(sessions,1);
    }
private:
    muxrt::BatchRows paired(const std::vector<muxrt::Session*>& sessions,int limit) {
        require(sessions.size()==2,"expected two recordings");
        auto& a=static_cast<Recording&>(*sessions[0]);
        auto& b=static_cast<Recording&>(*sessions[1]);
        // Older hosts may open both sessions together. Encoding uses the
        // full shared workspace, so finish each encoder before reusing it.
        if(!a.pcm.empty() || !b.pcm.empty() || a.position!=b.position)
            return {a.advance(limit),b.advance(limit)};
        int ids[Network::slots];
        // The scheduler can reverse the order of live slots between turns.
        for(int count=1;;count++) {
            if(a.slot==0) decode(a,&b,ids);
            else decode(b,&a,ids);
            bool left=a.commit(ids[a.slot]),right=b.commit(ids[b.slot]);
            if(left || right || count==limit) return {a.report(count,left),b.report(count,right)};
        }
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
        Json target={{"max_sessions",Network::slots},{"open_batch",{"transcribe"}},
                     {"open_batch_limit",{{"transcribe",1}}},{"step_batch",{{"transcribe",Network::slots}}},{"resident_mib",{{"$device",mib},{"cpu:0",256}}},
                     {"work_mib",{{"$device",16}}},{"session_mib",Json::object()}};
        std::cout<<Json{{"files",files},{"target",target}}<<'\n';
        return 0;
    }
    require(argc==1,"invalid arguments");
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);
    muxrt::CudaFixedPool pool(muxrt::CudaFixedPool::Lifetime::LoadOnly);
    return muxrt::serve_model([&](const fs::path& root,const Json&) {
        return std::make_unique<Model>(pool,root);
    },&pool);
} catch(const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
