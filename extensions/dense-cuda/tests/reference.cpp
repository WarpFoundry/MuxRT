// Slow, test-only FP64 oracle. Read checked dense tensors on the CPU. No
// shared attention, page mapping, sampler, CUDA kernels or inference engine.
#include "../checkpoint.hpp"
#include <algorithm>
#include <cstring>
#include <iostream>
#include <numeric>
#include <sys/mman.h>
#include <fcntl.h>
#include <unistd.h>

using namespace dense;
using Vec = std::vector<double>;
struct Weights {
    Checkpoint cp;
    std::map<fs::path, const char*> data;

    Weights(const fs::path& path, const Json& plugin) : cp(path,plugin) {
        for (auto& name : cp.files) {
            auto file = path/name;
            if (file.extension() != ".safetensors") continue;
            int fd = open(file.c_str(), O_RDONLY);
            require(fd >= 0, "open failed");
            auto ptr = mmap(nullptr,fs::file_size(file),PROT_READ,MAP_PRIVATE,fd,0);
            close(fd);
            require(ptr != MAP_FAILED, "mapping failed");
            data[file] = static_cast<const char*>(ptr);
        }
    }
    ~Weights() {
        for (auto [file,ptr] : data) munmap(const_cast<char*>(ptr),fs::file_size(file));
    }
    const uint16_t* at(const std::string& name) const {
        const auto& t = cp.get(name);
        return reinterpret_cast<const uint16_t*>(data.at(t.file)+t.offset);
    }
    static float fp(uint16_t b) {
        uint32_t bits = uint32_t(b) << 16;
        float v;
        std::memcpy(&v,&bits,sizeof v);
        return v;
    }
    Vec matmul(const std::string& name, const Vec& x) const {
        const auto& t = cp.get(name);
        if (t.dtype == "I8" || t.dtype == "I32") {
            const auto& scale = cp.row_scale(name);
            auto codes = reinterpret_cast<const signed char*>(data.at(t.file)+t.offset);
            Vec y(t.bytes/x.size());
            #pragma omp parallel for
            for (size_t r = 0; r < y.size(); ++r) {
                float factor;
                auto ptr = data.at(scale.file)+scale.offset;
                if (scale.dtype=="BF16") {
                    uint16_t bits;
                    std::memcpy(&bits,ptr+r*2,2);
                    factor = fp(bits);
                } else std::memcpy(&factor,ptr+r*sizeof(float),sizeof(float));
                bool biased = t.dtype=="I32";
                double sum = 0;
                #pragma omp simd reduction(+:sum)
                for (size_t i=0; i<x.size(); ++i) {
                    auto c = codes[r*x.size()+i];
                    sum += (biased ? int(static_cast<unsigned char>(c))-128 : int(c))*x[i];
                }
                y[r] = sum * factor;
            }
            return y;
        }
        auto a = at(name);
        Vec y(cp.get(name).bytes/(2*x.size()));
        #pragma omp parallel for
        for (size_t r = 0; r < y.size(); ++r) {
            double sum = 0;
            auto p = a + r*x.size();
            #pragma omp simd reduction(+:sum)
            for (size_t i = 0; i < x.size(); ++i) sum += fp(p[i])*x[i];
            y[r] = sum;
        }
        return y;
    }
    Vec norm(const std::string& name, Vec x) const {
        auto scale = at(name);
        double denom = std::sqrt(std::inner_product(x.begin(),x.end(),x.begin(),0.)/x.size()+cp.shape.eps);
        for (size_t i = 0; i < x.size(); ++i) x[i] *= fp(scale[i])/denom;
        return x;
    }
    Vec rotate(Vec x, unsigned index, const std::string& scale) const {
        const auto& s = cp.shape;
        for (unsigned i = 0; i < x.size(); i += s.dim) {
            auto start = x.begin()+i;
            Vec h(start,start+s.dim);
            if (s.qk_norm) h = norm(scale,h);
            for (unsigned d = 0; d < s.dim/2; ++d) {
                double angle = index / std::pow(double(s.theta),2.0*d/s.dim);
                const auto &f=s.frequencies;
                if (f.factor!=1) {
                    const double wavelength=2*std::acos(-1.)*std::pow(double(s.theta),2.0*d/s.dim);
                    if (wavelength>f.original/f.low) angle/=f.factor;
                    else if (wavelength>=f.original/f.high) {
                        const double t=(f.original/wavelength-f.low)/(f.high-f.low);
                        angle*=t+(1-t)/f.factor;
                    }
                }
                start[d] = h[d]*std::cos(angle)-h[d+s.dim/2]*std::sin(angle);
                start[d+s.dim/2] = h[d]*std::sin(angle)+h[d+s.dim/2]*std::cos(angle);
            }
        }
        return x;
    }
};

struct History {
    std::vector<Vec> keys,values;
    Vec attend(const Shape& s, const Vec& q) const {
        Vec y(q.size());
        for (unsigned i = 0; i < s.heads; ++i) {
            unsigned off = (i/(s.heads/s.kv))*s.dim;
            auto row = q.begin()+i*s.dim;
            Vec scores;
            for (auto& k : keys)
                scores.push_back(std::inner_product(row,row+s.dim,k.begin()+off,0.)/std::sqrt(s.dim));
            double peak = *std::max_element(scores.begin(),scores.end());
            for (double& v : scores) v = std::exp(v-peak);
            double sum = std::accumulate(scores.begin(),scores.end(),0.);
            for (size_t t = 0; t < values.size(); ++t)
                for (unsigned d = 0; d < s.dim; ++d) y[i*s.dim+d] += scores[t]*values[t][off+d]/sum;
        }
        return y;
    }
};

int main(int argc, char** argv) {
    require(argc == 4, "reference CHECKPOINT DESCRIPTOR INPUT_JSON");
    Weights w(argv[1],read_json(argv[2]));
    auto job = Json::parse(argv[3]);
    auto input = job.at("input_ids").get<std::vector<unsigned>>();
    const auto& s = w.cp.shape;
    auto n = dimension(job.at("max_new_tokens"),s.context);
    require(!input.empty() && input.size()+n-1 <= s.context,"context overflow");
    std::vector<History> cache(s.layers);
    std::vector<unsigned> output;
    for (unsigned pos = 0; output.size() < n; ++pos) {
        require(input.at(pos) < s.vocab,"invalid id");
        Vec x(s.hidden);
        auto emb = w.at("model.embed_tokens")+size_t(input[pos])*s.hidden;
        for (unsigned i=0; i<s.hidden; ++i) x[i] = Weights::fp(emb[i]);
        for (unsigned l=0; l<s.layers; ++l) {
            const auto p = "model.layers."+std::to_string(l)+".";
            auto a = p+"self_attn.";
            auto h = w.norm(p+"input_layernorm",x);
            auto q = w.rotate(w.matmul(a+"q_proj",h),pos,a+"q_norm");
            auto& history = cache[l];
            history.keys.push_back(w.rotate(w.matmul(a+"k_proj",h),pos,a+"k_norm"));
            history.values.push_back(w.matmul(a+"v_proj",h));
            auto att = w.matmul(a+"o_proj",history.attend(s,q));
            for (unsigned i=0; i<s.hidden; ++i) x[i] += att[i];
            h = w.norm(p+"post_attention_layernorm",x);
            auto up = w.matmul(p+"mlp.up_proj",h);
            auto gate = w.matmul(p+"mlp.gate_proj",h);
            for (unsigned i=0; i<s.inner; ++i) up[i] *= gate[i]/(1+std::exp(-gate[i]));
            auto down = w.matmul(p+"mlp.down_proj",up);
            for (unsigned i=0; i<s.hidden; ++i) x[i] += down[i];
        }
        if (pos+1==input.size()) {
            auto scores = w.matmul(s.tied?"model.embed_tokens":"lm_head",w.norm("model.norm",x));
            auto token = std::max_element(scores.begin(),scores.end())-scores.begin();
            input.push_back(token);
            output.push_back(token);
        }
    }
    std::cout << Json(output) << '\n';
}
