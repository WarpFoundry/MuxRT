// Replay the installed cache policy. Compare each returned descriptor against
// separately named original tensors, without passing through ExpertReader.
#include "experts.cuh"
#include "execution.hpp"
#include <iostream>

namespace {
using namespace mixed_moe;

float scalar(const Layout& layout,const std::string& name) {
    const auto& t=layout.tensor(name);
    float f;
    if (t.dtype!="F32" || !t.shape.empty() || t.bytes!=sizeof(f))
        throw std::runtime_error("invalid scalar "+name);
    t.read(&f,0,sizeof(f));
    if (!(f>0 && std::isfinite(f))) throw std::runtime_error("invalid scale "+name);
    return f;
}

struct Mismatch : std::runtime_error { using std::runtime_error::runtime_error; };

struct Audit {
    const Layout& layout;
    std::vector<uint8_t> source,device;
    size_t bytes=0,projections=0;

    void compare(const std::string& name,const uint8_t* data) {
        auto& t=layout.tensor(name);
        source.resize(t.bytes);
        device.resize(t.bytes);
        t.read(source.data(),0,t.bytes);
        checked(cudaMemcpy(device.data(),data,t.bytes,cudaMemcpyDeviceToHost));
        if (source!=device) throw Mismatch("packed mismatch "+name);
        bytes+=t.bytes;
    }

    void projection(const std::string& name,Projection p,unsigned rows,unsigned cols) {
        const float global=scalar(layout,name+".weight_scale_2");
        const float gain=1.f/scalar(layout,name+".input_scale");
        if (p.encoding!=Encoding::NVFP4 || p.rows!=rows || p.cols!=cols ||
            !(gain>0 && std::isfinite(gain)) || p.global!=global || p.input_gain!=gain)
            throw Mismatch("descriptor mismatch "+name);
        compare(name+".weight",p.values);
        compare(name+".weight_scale",p.scales);
        ++projections;
    }

    void expert(const std::string& key,const Expert& e) {
        projection(key+"gate_proj",e.gate,512,2048);
        projection(key+"up_proj",e.up,512,2048);
        projection(key+"down_proj",e.down,2048,512);
    }
};

std::string layer(unsigned i) {
    return "model.language_model.layers."+std::to_string(i)+".mlp.experts.";
}
} // namespace

int main(int argc,char** argv) try {
    if (argc!=4) throw std::invalid_argument("expected MODEL LAYOUT PLUGIN");
    const auto config=execution(Json::parse(std::ifstream(argv[3])));
    if (!config.preload_experts || !config.first_route || !config.fixed_per_layer ||
        config.pin_slots!=config.host_slots || config.a4_prefill)
        throw std::invalid_argument("expected fully pinned first-route BF16 expert plan");
    const Layout layout(argv[1],argv[2]);
    constexpr unsigned layers=40,experts=256;
    ExpertCache cache(layout,2048,512,config.slots,config.fixed_per_layer,config.host_slots,config.pin_slots);
    std::vector<std::vector<std::string>> pending;
    for (unsigned i=0;i<layers;++i) pending.push_back(cache.stage(layer(i),experts));
    cache.finish_staging(layers,experts);
    if (!cache.pinned_bytes() || cache.pinned_bytes()!=cache.host_bytes() ||
        cache.replaceable()<experts-config.fixed_per_layer)
        throw std::runtime_error("missing pinned backing or replacement capacity");
    // Reverse first-use order forces provisional swaps, including reuse of
    // displaced images. Rank is independent of all evaluation prompts.
    for (unsigned i=0;i<layers;++i) {
        for (unsigned rank=0;rank<config.fixed_per_layer;++rank)
            cache.promote(layer(i)+std::to_string(experts-1-rank)+".",pending[i]);
        if (!pending[i].empty()) throw std::runtime_error("incomplete promotion");
    }
    Audit audit{layout};
    for (unsigned i=0;i<layers;++i) {
        const auto prefix=layer(i);
        ExpertCache::Batch batch(cache,experts-config.fixed_per_layer);
        std::vector<Expert> views;
        for (unsigned id=0;id<experts;++id)
            views.push_back(cache.acquire(prefix+std::to_string(id)+".",experts-1-id,nullptr,&batch));
        batch.consume();
        if (i==0) {
            const auto gate=views[0].gate;
            auto reject=[&](Projection p) {
                try {
                    Audit{layout}.projection(prefix+"0.gate_proj",p,512,2048);
                } catch (const Mismatch&) { return; }
                throw std::runtime_error("accepted corrupted descriptor");
            };
            auto bad=gate;
            bad.input_gain=std::nextafter(gate.input_gain,0.f);
            reject(bad);
            bad=gate;
            bad.global=std::nextafter(gate.global,0.f);
            reject(bad);
            bad=gate;
            bad.values=views[0].up.values;
            reject(bad);
            bad=gate;
            bad.scales=views[0].up.scales;
            reject(bad);
        }
        for (unsigned id=0;id<experts;++id)
            audit.expert(prefix+std::to_string(id)+".",views[id]);
    }
    if (cache.loads()!=layers*experts || cache.restores()!=config.host_slots ||
        cache.hits()!=layers*config.fixed_per_layer || audit.bytes!=layers*experts*cache.slot_bytes() ||
        audit.projections!=layers*experts*3)
        throw std::runtime_error("incomplete cache traversal");
    std::cout<<Json{{"experts",cache.loads()},{"fixed",cache.hits()},{"restored",cache.restores()},
        {"pinned_bytes",cache.pinned_bytes()},{"packed_bytes",audit.bytes},
        {"projections",audit.projections},{"global_scales",audit.projections},
        {"input_reciprocals",audit.projections}}.dump(2)<<'\n';
} catch (const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
