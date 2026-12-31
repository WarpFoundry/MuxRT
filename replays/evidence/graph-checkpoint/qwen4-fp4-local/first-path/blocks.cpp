// Replay 128 rows with the same observed inputs at different causal tile sizes.
#include "rounding.hpp"
#include <array>
#include <fstream>
#include <nlohmann/json.hpp>
using Json=nlohmann::json;
using Row=std::array<float,128>;
using Matrix=std::array<Row,128>;

struct Error {
    unsigned changed=0,words=0;
    double energy=0,error=0;
    void add(float actual,float reference) {
        ++words;
        changed+=actual!=reference;
        energy+=double(reference)*reference;
        double diff=double(actual)-reference;
        error+=diff*diff;
    }
    Json report() const {
        if(!energy) throw std::runtime_error("empty reference");
        return {{"words",words},{"changed",changed},{"relative_l2",std::sqrt(error/energy)}};
    }
};
struct Stats {
    Error all,first,later;
    std::array<Error,128> rows;
    Json report() const {
        Json positions=Json::array();
        for(auto& r:rows)positions.push_back(r.report());
        return {{"all",all.report()},{"first16",first.report()},{"later",later.report()},{"positions",positions}};
    }
};
using Parameter=std::array<uint16_t,32>;
Parameter read_parameter(const char* file){
    Parameter param;
    std::ifstream data(file,std::ios::binary);
    if(!data.read(reinterpret_cast<char*>(param.data()),64) || data.peek()!=EOF)
        throw std::runtime_error("expected 32 BF16 values");
    return param;
}
void normalize(Row& x) {
    float sum=1.e-6f;
    for(float v:x)sum+=v*v;
    for(auto& v:x)v=bf(v/std::sqrt(sum));
}
float dot(const Row& x,const Row& y) {
    float sum=0;
    for(int j=0;j<128;++j)sum+=x[j]*y[j];
    return sum;
}
void accumulate(Row& out,float scale,const Row& in) {
    for(int j=0;j<128;++j)out[j]+=scale*in[j];
}
struct Head {
    Matrix q,k,v,expected;
    Row decay,gain;
    Head(const uint16_t* trace,int h,float rate,float bias){
        for(int i=0;i<128;++i){
            auto projection=trace+18432*128+i*12352;
            auto conv=trace+30784*128+i*8192;
            auto result=trace+38976*128+i*4096;
            for(int j=0;j<128;++j){
                q[i][j]=decode(conv[h/2*128+j]);
                k[i][j]=decode(conv[2048+h/2*128+j]);
                v[i][j]=decode(conv[4096+h*128+j]);
                expected[i][j]=decode(result[h*128+j]);
            }
            normalize(q[i]);
            normalize(k[i]);
            gain[i]=bf(1.f/(1.f+std::exp(-decode(projection[12288+h]))));
            decay[i]=-std::exp(rate)*std::log1p(std::exp(decode(projection[12320+h])+bias));
        }
    }
    void run(int tile,Stats& stats) const {
        Matrix state{},inverse{},updates{},residual{};
        for(int start=0;start<128;start+=tile){
            float cumulative=0;
            Row prefix{};
            for(int i=start;i<start+tile;++i){
                prefix[i]=cumulative+=decay[i];
                Row prediction{},output{},weights{},lower{};
                for(int j=0;j<128;++j){
                    accumulate(prediction,k[i][j],state[j]);
                    accumulate(output,q[i][j],state[j]);
                }
                for(int j=0;j<128;++j){
                    output[j]*=std::exp(cumulative)/std::sqrt(128.f);
                    residual[i][j]=bf((v[i][j]-prediction[j]*std::exp(cumulative))*gain[i]);
                }
                // Solve the strictly causal correction inside this tile.
                float log_discount=0;
                for(int t=i;t>=start;--t){
                    float discount=std::exp(log_discount);
                    weights[t]=bf(dot(q[i],k[t])*discount/std::sqrt(128.f));
                    lower[t]=-dot(k[i],k[t])*gain[i]*discount;
                    log_discount+=decay[t];
                }
                inverse[i][i]=1;
                for(int t=start;t<i;++t)
                    for(int l=start;l<=t;++l)
                        inverse[i][l]+=lower[t]*inverse[t][l];
                for(int t=start;t<=i;++t)accumulate(updates[i],bf(inverse[i][t]),residual[t]);
                for(float& x:updates[i])x=bf(x);
                for(int t=start;t<=i;++t)accumulate(output,weights[t],updates[t]);
                for(int j=0;j<128;++j){
                    float x=bf(output[j]),y=expected[i][j];
                    stats.rows[i].add(x,y);
                    stats.all.add(x,y);
                    (i<16?stats.first:stats.later).add(x,y);
                }
            }
            if(start+tile==128)break;
            for(int j=0;j<128;++j){
                for(float& x:state[j])x*=std::exp(cumulative);
                for(int i=start;i<start+tile;++i)
                    accumulate(state[j],k[i][j]*std::exp(cumulative-prefix[i]),updates[i]);
            }
        }
    }
};
int main(int argc,char** argv) try {
    if(argc!=3)return 2;
    auto rate=read_parameter(argv[1]),bias=read_parameter(argv[2]);
    std::vector<uint16_t> trace(53312*128);
    Stats stats[4];
    const int tiles[]={8,16,32,128};
    for(int p=0;p<7;++p){
        if(!std::cin.read(reinterpret_cast<char*>(trace.data()),trace.size()*2))
            throw std::runtime_error("short capture");
        for(int h=0;h<32;++h){
            Head head(trace.data(),h,decode(rate[h]),decode(bias[h]));
            for(int i=0;i<4;++i)head.run(tiles[i],stats[i]);
        }
    }
    if(std::cin.peek()!=EOF)throw std::runtime_error("trailing capture");
    Json report;
    for(int i=0;i<4;++i)report[std::to_string(tiles[i])]=stats[i].report();
    std::cout<<report.dump(2)<<'\n';
} catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
