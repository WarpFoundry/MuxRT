#pragma once
#include <nlohmann/json.hpp>
#include <array>
#include <cmath>
#include <codecvt>
#include <filesystem>
#include <fstream>
#include <locale>
#include <map>
#include <stdexcept>
#include <vector>

namespace sd15 {
using Json = nlohmann::json;
using std::string;
namespace fs = std::filesystem;

inline void require(bool ok, const string& why) {
    if (!ok) throw std::runtime_error(why);
}

inline Json metadata(const fs::path& path) {
    require(fs::file_size(path) <= 4*1024*1024, "oversized " + path.string());
    return Json::parse(std::ifstream(path));
}

// Byte-level CLIP BPE. Keep the two components of a merge separate, even
// when another rule produces the same concatenated spelling.
class Tokenizer {
    using Pair = std::pair<string,string>;
    using Utf8 = std::wstring_convert<std::codecvt_utf8<wchar_t>>;
    std::map<Pair,int> ranks;
    std::array<string,256> alphabet;
    std::map<string,int> vocab;
    const std::locale locale{"C.UTF-8"};

    void encode_word(const string& word, std::vector<int>& ids) const {
        std::vector<string> symbols;
        for (unsigned char c : word) symbols.push_back(alphabet[c]);
        symbols.back() += "</w>";
        while (symbols.size()>1) {
            auto best = ranks.end();
            for (size_t i=1; i<symbols.size(); ++i) {
                auto it = ranks.find({symbols[i-1],symbols[i]});
                if (it!=ranks.end() && (best==ranks.end() || it->second<best->second)) best=it;
            }
            if (best==ranks.end()) break;
            std::vector<string> merged;
            for (size_t i=0; i<symbols.size(); ++i) {
                if (i+1<symbols.size() && symbols[i]==best->first.first &&
                    symbols[i+1]==best->first.second) {
                    merged.push_back(symbols[i]+symbols[i+1]);
                    ++i;
                } else merged.push_back(symbols[i]);
            }
            symbols.swap(merged);
        }
        for (const auto& symbol : symbols) ids.push_back(vocab.at(symbol));
    }
public:
    explicit Tokenizer(const fs::path& root) {
        vocab=metadata(root/"tokenizer/vocab.json").get<std::map<string,int>>();
        require(vocab.size()==49408 && vocab.at("<|startoftext|>")==49406 &&
                vocab.at("<|endoftext|>")==49407,"incompatible CLIP vocabulary");
        for (const auto& entry:vocab)
            require(entry.second>=0 && entry.second<49408,"invalid CLIP token");
        Utf8 utf;
        int next=256;
        for (int i=0;i<256;++i) {
            bool keep=(i>=33 && i<=126) || (i>=161 && i<=172) || i>=174;
            alphabet[i]=utf.to_bytes(wchar_t(keep ? i : next++));
        }
        auto path=root/"tokenizer/merges.txt";
        require(fs::file_size(path)<2097152,"oversized merges");
        std::ifstream file(path);
        string line;
        std::getline(file,line);
        require(line=="#version: 0.2","invalid merges");
        for (int i=0;std::getline(file,line);++i) {
            auto sep=line.find(' ');
            require(sep!=string::npos,"expected BPE pair");
            ranks.emplace(Pair{line.substr(0,sep),line.substr(sep+1)},i);
        }
        require(ranks.size()==48894,"incompatible merge count");
    }

    std::vector<int> operator()(const string& prompt) const {
        require(prompt.size()<=4096,"prompt exceeds 4096 bytes");
        Utf8 utf;
        auto text=utf.from_bytes(prompt);
        for (auto& ch:text) ch=std::tolower(ch,locale);
        std::vector<int> ids{49406};
        auto category=[&](wchar_t ch) {
            if (std::isspace(ch,locale)) return 0;
            if (std::isalpha(ch,locale)) return 1;
            if (std::isdigit(ch,locale)) return 2;
            return 3;
        };
        for (size_t i=0;i<text.size() && ids.size()<76;) {
            int kind=category(text[i]);
            if (!kind) { ++i; continue; }
            size_t end=i;
            if (text[i]==L'\'') {
                for (std::wstring suffix:{L"'s",L"'t",L"'re",L"'ve",L"'m",L"'ll",L"'d"})
                    if (text.compare(i,suffix.size(),suffix)==0) { end=i+suffix.size(); break; }
            }
            if (end==i) {
                ++end;
                if (kind!=2) while (end<text.size() && category(text[end])==kind) ++end;
            }
            encode_word(utf.to_bytes(text.substr(i,end-i)),ids);
            i=end;
        }
        ids.resize(76,49407);
        ids.push_back(49407);
        return ids;
    }
};

struct Schedule {
    std::array<float,1000> alpha;
    explicit Schedule(const fs::path& root) {
        auto s=metadata(root/"scheduler/scheduler_config.json");
        require(s.at("num_train_timesteps")==1000 && s.at("beta_schedule")=="scaled_linear" &&
                s.at("beta_start")==0.00085 && s.at("beta_end")==0.012 &&
                s.at("steps_offset")==1 && s.at("set_alpha_to_one")==false &&
                s.at("clip_sample")==false && s.value("prediction_type","epsilon")=="epsilon" &&
                s.value("timestep_spacing","leading")=="leading" && s["trained_betas"].is_null(),
                "incompatible SD 1.5 schedule");
        double a=std::sqrt(0.00085), b=std::sqrt(0.012), product=1;
        for (int i=0;i<1000;++i) {
            double x=a+(b-a)*i/999;
            alpha[i]=float(product*=1-x*x);
        }
    }
    struct Step { int t; float sample, noise; };
    Step at(int index,int count) const {
        require(count>=1 && count<=100 && index>=0 && index<count,"invalid DDIM step");
        int stride=1000/count, t=1+(count-1-index)*stride;
        float prev=alpha[std::max(t-stride,0)], ratio=std::sqrt(prev/alpha[t]);
        return {t,ratio,std::sqrt(1-prev)-ratio*std::sqrt(1-alpha[t])};
    }
};
}
