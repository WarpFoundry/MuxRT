// Immutable views of original SafeTensors shards. No dtype conversion or
// repacking. Each worker owns its own read-only descriptors.
#pragma once
#include <muxrt/safetensors.hpp>
#include <memory>
#include <cstring>
#include <cerrno>
#include <fcntl.h>
#include <system_error>
#include <unistd.h>
#include <sys/uio.h>

namespace mixed_moe {
using Json = nlohmann::json;
namespace fs = std::filesystem;

// A checkpoint mixes small random rows with multi-MiB weight transfers.
// Keep positional reads exact so a scalar never fills a stream buffer.
class Shard {
    int fd_;
public:
    explicit Shard(const fs::path& path):fd_(::open(path.c_str(),O_RDONLY|O_CLOEXEC)) {
        if (fd_==-1) throw std::system_error(errno,std::generic_category(),path.string());
    }
    Shard(const Shard&)=delete;
    Shard& operator=(const Shard&)=delete;
    ~Shard() { ::close(fd_); }
    // Issue independent sparse reads before waiting for the first page.
    // This is only a hint. The checked positional read remains mandatory.
    void prefetch(size_t offset,size_t bytes) const {
        (void)::posix_fadvise(fd_,static_cast<off_t>(offset),static_cast<off_t>(bytes),POSIX_FADV_WILLNEED);
    }
    // Consume a contiguous file extent into disjoint destinations. The
    // caller supplies a private, nonempty list of nonempty slices.
    void scatter(size_t offset,iovec* parts,int count) const {
        while (count>0) {
            auto n=::preadv(fd_,parts,count,static_cast<off_t>(offset));
            if (n<0 && errno==EINTR) continue;
            if (n<0) throw std::system_error(errno,std::generic_category(),"tensor scatter read");
            if (!n) throw std::runtime_error("incomplete tensor scatter read");
            offset+=n;
            auto left=static_cast<size_t>(n);
            while (count && left>=parts->iov_len) {
                left-=parts->iov_len;
                ++parts;
                --count;
            }
            if (left) {
                parts->iov_base=static_cast<char*>(parts->iov_base)+left;
                parts->iov_len-=left;
            }
        }
    }
    void read(void* dst, size_t offset, size_t bytes) const {
        auto* out=static_cast<char*>(dst);
        while (bytes) {
            const auto n=::pread(fd_,out,bytes,static_cast<off_t>(offset));
            if (n<0 && errno==EINTR) continue;
            if (n<0) throw std::system_error(errno,std::generic_category(),"tensor read");
            if (!n) throw std::runtime_error("incomplete tensor read");
            bytes-=n;
            offset+=n;
            out+=n;
        }
    }
};

struct Tensor {
    const Shard* source;
    std::string dtype;
    std::vector<size_t> shape;
    size_t offset, bytes;
    std::shared_ptr<const uint8_t[]> cached{};

    void read(void* destination, size_t start, size_t length) const {
        if (start > bytes || !length || length > bytes-start || !destination)
            throw std::out_of_range("invalid tensor slice");
        if (cached) std::memcpy(destination,cached.get()+start,length);
        else source->read(destination,offset+start,length);
    }
    void row(size_t index, void* destination, size_t length) const {
        if (shape.size()!=2 || index>=shape[0] || length!=bytes/shape[0])
            throw std::out_of_range("invalid matrix row");
        read(destination,index*length,length);
    }
    void prefetch_row(size_t index) const {
        if (shape.size()!=2 || index>=shape[0]) throw std::out_of_range("invalid matrix row");
        auto stride=bytes/shape[0];
        if (!cached) source->prefetch(offset+index*stride,stride);
    }
};

struct Matrix {
    const Tensor *weight, *blocks, *global, *input;
    size_t columns;
};

class Layout {
    std::map<std::string,Shard> files_;
    std::map<std::string,Tensor> tensors_;
    std::map<std::string,Matrix> matrices_;

    static Json metadata(const fs::path& path) {
        if (fs::file_size(path) > 256u<<20) throw std::runtime_error("oversized mixed metadata");
        return Json::parse(std::ifstream(path));
    }
    static void require(bool ok, const std::string& key) {
        if (!ok) throw std::runtime_error("inconsistent mixed layout: "+key);
    }
    void bind(const std::string& name, const Json* item, const Json& rules) {
        const auto& weight = tensors_.at(name);
        require(name.size()>7 && name.substr(name.size()-7)==".weight" && weight.shape.size()==2,name);
        auto base = name.substr(0,name.size()-7);
        auto rule = base;
        const auto expert = base.find(".experts.");
        const auto shard = base.rfind(".shard_");
        if (expert!=std::string::npos) rule.resize(expert+8);
        else if (shard!=std::string::npos) rule.resize(shard);
        const auto& spec = rules.at(rule);
        const auto& encoding = spec.at("quant_algo");
        const bool mx = encoding=="MXFP8";
        // The text execution plan requires calibrated W4A16 routed experts.
        // An optional layout cannot supply a missing checkpoint tensor.
        if (base.rfind("model.language_model.layers.",0)==0 &&
            base.find(".mlp.experts.")!=std::string::npos)
            require(encoding=="W4A16_NVFP4" && tensors_.count(base+".input_scale"),name);
        require((!item || item->at("encoding")==encoding) &&
                (mx || encoding=="W4A16_NVFP4" || encoding=="NVFP4"),name);
        const size_t group = mx ? 32 : 16;
        const size_t cols = weight.shape[1]*(mx ? 1 : 2);
        require(weight.dtype==(mx ? "F8_E4M3" : "U8") && cols%group==0 &&
                (!item || item->at("columns")==cols) && spec.at("group_size")==group,name);
        auto scale = [&](const char* key, const std::string& target, const char* type,
                         std::vector<size_t> shape) {
            require(!item || item->at(key)==target,name);
            const auto& value = tensors_.at(target);
            require(value.dtype==type && value.shape==shape,target);
            return &value;
        };
        const auto* blocks = scale("block_scale",base+".weight_scale",mx ? "U8" : "F8_E4M3",
                                    {weight.shape[0],cols/group});
        const Tensor *global=nullptr, *input=nullptr;
        if (!mx) {
            bool table = shard!=std::string::npos;
            global = scale("global_scale",(table ? rule : base)+".weight_scale_2","F32",
                           table ? std::vector<size_t>{1} : std::vector<size_t>{});
        } else require(!item || !item->contains("global_scale"),name);
        if (tensors_.count(base+".input_scale"))
            input = scale("input_scale",base+".input_scale","F32",{});
        else require(!item || !item->contains("input_scale"),name);
        matrices_.emplace(name, Matrix{&weight,blocks,global,input,cols});
    }
public:
    explicit Layout(const fs::path& root, const fs::path& plan = {}, uint64_t cache_bytes=0) {
        const bool audit = !plan.empty();
        const auto layout = audit ? metadata(plan) : Json{};
        const auto config = metadata(root/"config.json");
        const auto index = metadata(root/"model.safetensors.index.json");
        const auto& mapping = index.at("weight_map");
        const auto& descriptors = audit ? layout.at("tensors") : layout;
        require(mapping.is_object() && !mapping.empty(),"index");
        if (audit) require(layout.at("format")=="axonmill.mixed-layout.v1" &&
                layout.at("model_type")==config.at("model_type") &&
                descriptors.is_object() &&
                mapping.size()==descriptors.size(),"header");
        for (const auto& shard : mapping) {
            auto file = shard.get<std::string>();
            if (files_.count(file)) continue;
            require(fs::path(file).filename()==file && fs::path(file).extension()==".safetensors" &&
                    file.find('\0')==std::string::npos,file);
            const auto path = root/file;
            muxrt::SafeTensorFile data(path,100u<<20);
            auto& stream = files_.try_emplace(file,path).first->second;
            for (const auto& [key,entry] : data.entries) {
                require(mapping.at(key)==file,key);
                if (audit) {
                    const auto& d = descriptors.at(key);
                    require(d.at("shard")==file && d.at("dtype")==entry.dtype &&
                            d.at("shape")==entry.shape && d.at("offset")==data.offset+entry.begin &&
                            d.at("bytes")==entry.bytes,key);
                }
                tensors_.emplace(key,Tensor{&stream,entry.dtype,entry.shape.get<std::vector<size_t>>(),
                                           data.offset+entry.begin,entry.bytes});
            }
        }
        require(tensors_.size()==mapping.size(),"incomplete index");
        const auto& rules = config.at("quantization_config").at("quantized_layers");
        for (const auto& [key,t] : tensors_) {
            const auto* item = audit ? &descriptors.at(key) : nullptr;
            bool packed = (t.dtype=="U8" || t.dtype=="F8_E4M3") &&
                          key.size()>7 && key.substr(key.size()-7)==".weight";
            if (item) require(item->contains("encoding")==packed,key);
            if (packed) bind(key,item,rules);
        }
        if (cache_bytes) {
            check_input_cache(cache_bytes);
            for (auto& [key,t]:tensors_) if (input_table(key)) {
                std::shared_ptr<uint8_t[]> data(new uint8_t[t.bytes]);
                t.read(data.get(),0,t.bytes);
                t.cached=std::move(data);
            }
        }
    }
    // Inspection checks the full payload against the grant before any
    // allocation. Only the worker materializes the original packed bytes.
    static bool input_table(const std::string& key) {
        return key=="model.language_model.embed_tokens.weight" ||
               key.find(".ngram_embedding.shard_")!=std::string::npos;
    }
    void check_input_cache(uint64_t remaining) const {
        for (const auto& [key,t]:tensors_) if (input_table(key)) {
            require(t.bytes<=remaining,"input cache allocation");
            remaining-=t.bytes;
        }
        require(!remaining,"input cache allocation");
    }
    bool contains(const std::string& key) const { return tensors_.count(key)!=0; }
    const Matrix& matrix(const std::string& key) const { return matrices_.at(key); }
    const Tensor& tensor(const std::string& key) const { return tensors_.at(key); }
    size_t size() const { return tensors_.size(); }
    size_t matrices() const { return matrices_.size(); }
};
} // namespace mixed_moe
