// Completion checks shared by the native graph worker's execution paths.
#pragma once
namespace graph {

static std::vector<int> read_predictions(const Tensor& sample,uint64_t begin,uint64_t end) {
    auto* rows=sample.history();
    require(rows && rows->size()==end && begin<end,"incomplete token history");
    std::vector<int> ids(end-begin);
    // A contiguous view may span many logical pages. Only use the direct
    // base when the history itself guarantees one physical allocation.
    if (auto* base=static_cast<const int*>(rows->contiguous_data())) {
        check(cudaMemcpy(ids.data(),base+begin,ids.size()*sizeof(int),cudaMemcpyDeviceToHost));
    } else for (auto i=begin;i<end;) {
        auto offset=i%rows->width();
        auto n=std::min<uint64_t>(rows->width()-offset,end-i);
        auto* data=static_cast<const int*>(rows->page(i/rows->width()))+offset;
        check(cudaMemcpy(ids.data()+(i-begin),data,n*sizeof(int),cudaMemcpyDeviceToHost));
        i+=n;
    }
    for (int id:ids) require(id>=0,"nonfinite generation logits");
    return ids;
}

// One direct command has one live session. Matrix iterations need only a
// stream drain. Generation additionally validates the append-only ID pages.
// Never retain pointers into temporary outputs.
class GraphFence final : public StreamFence {
    std::optional<Tensor> latest;
    uint64_t first=0, end=0;
    Json stops;
    bool active=false, pending=false;
public:
    DecodeGraph decoder;
    bool streaming() const { return active; }
    // A single stream owns every input, temporary and carry buffer. Its
    // ordering protects reuse until the next host-visible command boundary.
    static void intermediate(GraphFence* fence) {
        if (fence && fence->active) fence->pending=true;
        else check(cudaStreamSynchronize(cudaStreamPerThread));
    }
    void begin() override { active=true; }
    bool defer(const Tensor& sample,uint64_t pos) {
        if (!active) return false;
        if (!latest) first=pos;
        else require(end==pos,"non-contiguous token validation");
        end=pos+1;
        latest=sample;
        return true;
    }
    void covered() { latest.reset(); pending=false; stops=nullptr; }

    // The last prediction owns its history until it is inspected. Only
    // replay prepares another turn without issuing any work to the GPU.
    void defer_stop(const Tensor& sample,uint64_t begin,uint64_t next,const Json& ids) {
        require(active && !latest && begin<next,"invalid pending stop check");
        latest=sample;
        first=begin;
        end=next;
        stops=ids;
    }
    Json resolve() override {
        if (stops.is_null()) return nullptr;
        int id;
        check(cudaMemcpy(&id,latest->data(),sizeof(id),cudaMemcpyDeviceToHost));
        require(id>=0,"nonfinite generation logits");
        Json output;
        if (std::find(stops.begin(),stops.end(),id)!=stops.end())
            output={{"token_ids",read_predictions(*latest,first,end)}};
        covered();
        return output;
    }
    void submit() {
        decoder.submit([this] {
            auto output=resolve();
            if (!output.is_null()) throw StreamFence::Completed{std::move(output)};
        });
    }
    void finish() override {
        require(!decoder.edges.active,"unfinished decoder capture");
        if (latest) read_predictions(*latest,first,end);
        else if (pending) check(cudaStreamSynchronize(cudaStreamPerThread));
        covered();
        active=false;
    }
    void cancel() noexcept override {
        decoder.cancel();
        if (active) cudaStreamSynchronize(cudaStreamPerThread);
        covered();
        active=false;
    }
};

} // namespace graph
