// Text-only Qwen hybrid block. All storage is managed by ATen tensors.
// Returned state is a new snapshot; callers can fork or discard a sequence.
#include <ATen/ATen.h>
#include <torch/library.h>
#include <cmath>
#include <optional>
#include <string>

namespace {
using at::Tensor;
using Weights = c10::Dict<std::string, Tensor>;
using Cache = std::vector<Tensor>;

Tensor project(const Tensor& x, const Weights& w, const std::string& name) {
    return at::linear(x, w.at(name + ".weight"));
}
Tensor rms(const Tensor& x, const Tensor& scale, double eps, bool offset) {
    auto v = x.to(at::kFloat);
    auto gain = scale.to(at::kFloat);
    if (offset) gain = gain + 1;
    return (v * at::rsqrt(v.square().mean(-1, true) + eps) * gain).to(x.scalar_type());
}
Tensor rotate(const Tensor& t, const Tensor& cos, const Tensor& sin) {
    auto width = cos.size(-1);
    auto a = t.slice(-1, 0, width), b = t.slice(-1, width, 2 * width);
    return at::cat({a*cos-b*sin, a*sin+b*cos, t.slice(-1,2*width)}, -1);
}

struct AttentionInputs {
    Tensor q, k, v, gate;
};
AttentionInputs attention_inputs(const Tensor& x, const Weights& w, at::IntArrayRef shape,
                                 const Tensor& cos, const Tensor& sin, double eps) {
    const auto n=x.size(0), h=shape[0], k_heads=shape[1], d=shape[2];
    auto both=project(x,w,"self_attn.q_proj").reshape({n,h,2*d}).split(d,-1);
    auto q=rotate(rms(both[0],w.at("self_attn.q_norm.weight"),eps,true),cos,sin).transpose(0,1);
    auto k=project(x,w,"self_attn.k_proj").reshape({n,k_heads,d});
    k=rotate(rms(k,w.at("self_attn.k_norm.weight"),eps,true),cos,sin).transpose(0,1);
    auto v=project(x,w,"self_attn.v_proj").reshape({n,k_heads,d}).transpose(0,1);
    return {q,k,v,both[1]};
}

std::tuple<Tensor,Tensor,Tensor,Tensor> paged_inputs(const Tensor& input, const Weights& w,
        at::IntArrayRef shape, const Tensor& cos, const Tensor& sin, double eps) {
    auto x = rms(input, w.at("input_layernorm.weight"), eps, true);
    auto [q,k,v,gate] = attention_inputs(x,w,shape,cos,sin,eps);
    return {q,k,v,gate};
}

std::tuple<Tensor,Tensor> paged_output(const Tensor& input, const Weights& w,
                                       const Tensor& mixed, const Tensor& gate, double eps) {
    auto gated = mixed.transpose(0,1) * gate.sigmoid();
    auto residual = input + project(gated.reshape({input.size(0),-1}),w,"self_attn.o_proj");
    return {residual, rms(residual,w.at("post_attention_layernorm.weight"),eps,true)};
}

std::tuple<Tensor, Cache> attention(const Tensor& x, const Weights& w, const Cache& past,
                                    at::IntArrayRef shape, const Tensor& cos, const Tensor& sin,
                                    double eps, const std::optional<Tensor>& head_map) {
    const auto n=x.size(0), h=shape[0], k_heads=shape[1], d=shape[2];
    auto [q,k,v,gate] = attention_inputs(x,w,shape,cos,sin,eps);
    const auto offset=past.empty()?0:past[0].size(1);
    if (!past.empty()) { k=at::cat({past[0],k},1); v=at::cat({past[1],v},1); }
    auto kk = head_map ? k.index_select(0, *head_map) : k.repeat_interleave(h/k_heads,0);
    auto vv = head_map ? v.index_select(0, *head_map) : v.repeat_interleave(h/k_heads,0);
    auto scores=at::matmul(q,kk.transpose(-2,-1)).to(at::kFloat)/std::sqrt(double(d));
    auto future=at::ones({n,k.size(1)},x.options().dtype(at::kBool)).triu(offset+1);
    auto probabilities=at::softmax(scores.masked_fill(future,-INFINITY),-1).to(v.scalar_type());
    auto mixed=at::matmul(probabilities,vv).transpose(0,1)*gate.sigmoid();
    return {project(mixed.reshape({n,-1}),w,"self_attn.o_proj"), {k,v}};
}
Tensor unit(const Tensor& x) {
    auto v=x.to(at::kFloat);
    return v*at::rsqrt(v.square().sum(-1,true)+1e-6);
}
std::tuple<Tensor, Cache> delta(const Tensor& x,const Weights& w,const Cache& past,
                                at::IntArrayRef shape,double eps) {
    auto n=x.size(0), kh=shape[3], vh=shape[4], kd=shape[5], vd=shape[6];
    auto raw=project(x,w,"linear_attn.in_proj_qkv").transpose(0,1).unsqueeze(0);
    auto filter=w.at("linear_attn.conv1d.weight");
    auto tail=filter.size(-1)-1;
    auto history=past.empty()?at::zeros({1,raw.size(1),tail},raw.options()):past[0];
    auto window=at::cat({history,raw},-1);
    auto conv=at::silu(at::conv1d(window,filter,std::nullopt,{1},at::IntArrayRef{0},{1},raw.size(1))).squeeze(0).transpose(0,1);
    auto fields=conv.split_with_sizes({kh*kd,kh*kd,vh*vd},-1);
    auto q=unit(fields[0].reshape({n,kh,kd})).repeat_interleave(vh/kh,1)/std::sqrt(double(kd));
    auto k=unit(fields[1].reshape({n,kh,kd})).repeat_interleave(vh/kh,1);
    auto v=fields[2].reshape({n,vh,vd}).to(at::kFloat);
    auto beta=project(x,w,"linear_attn.in_proj_b").sigmoid().to(at::kFloat);
    auto dt=project(x,w,"linear_attn.in_proj_a").to(at::kFloat)+w.at("linear_attn.dt_bias").to(at::kFloat);
    auto decay=at::exp(-at::softplus(dt)*at::exp(w.at("linear_attn.A_log").to(at::kFloat)));
    auto memory=past.empty()?at::zeros({vh,kd,vd},q.options()):past[1];
    std::vector<Tensor> outputs;
    for (int64_t i=0;i<n;++i) {
        memory=memory*decay[i].view({vh,1,1});
        auto key=k[i].unsqueeze(1);
        auto change=(v[i]-at::bmm(key,memory).squeeze(1))*beta[i].unsqueeze(-1);
        memory=memory+k[i].unsqueeze(-1)*change.unsqueeze(1);
        outputs.push_back(at::bmm(q[i].unsqueeze(1),memory).squeeze(1));
    }
    auto z=project(x,w,"linear_attn.in_proj_z").reshape({n,vh,vd});
    auto values=at::stack(outputs).to(x.scalar_type());
    auto gated=(rms(values.to(at::kFloat),w.at("linear_attn.norm.weight"),eps,false)*at::silu(z.to(at::kFloat))).to(x.scalar_type());
    return {project(gated.reshape({n,-1}),w,"linear_attn.out_proj"),
            {window.slice(-1,window.size(-1)-tail).contiguous(),memory}};
}

std::tuple<Tensor,Tensor,Cache> prepare(const Tensor& input,const Weights& w,const Cache& past,
                               at::IntArrayRef shape,const Tensor& cos,const Tensor& sin,
                               double eps,bool full,const std::optional<Tensor>& head_map) {
    auto x=rms(input,w.at("input_layernorm.weight"),eps,true);
    auto [update,state]=full?attention(x,w,past,shape,cos,sin,eps,head_map):delta(x,w,past,shape,eps);
    auto residual=input+update;
    auto norm=rms(residual,w.at("post_attention_layernorm.weight"),eps,true);
    return {residual,norm,state};
}
Tensor mlp(const Tensor& norm,const Weights& w) {
    Tensor activation;
    if (w.contains("mlp.gate_up_proj.weight")) {
        auto parts = project(norm, w, "mlp.gate_up_proj").chunk(2, -1);
        activation = at::silu(parts[0]) * parts[1];
    } else {
        activation = at::silu(project(norm,w,"mlp.gate_proj")) * project(norm,w,"mlp.up_proj");
    }
    return project(activation,w,"mlp.down_proj");
}

std::tuple<Tensor,Cache> block(const Tensor& input,const Weights& w,const Cache& past,
                               at::IntArrayRef shape,const Tensor& cos,const Tensor& sin,
                               double eps,bool full,const std::optional<Tensor>& head_map) {
    auto [residual,norm,state] = prepare(input,w,past,shape,cos,sin,eps,full,head_map);
    return {residual+mlp(norm,w),state};
}
} // namespace
static void register_blocks(torch::Library& m) {
    m.def("paged_inputs(Tensor input, Dict(str, Tensor) weights, int[] shape, Tensor cos, Tensor sin, float eps) -> (Tensor, Tensor, Tensor, Tensor)", paged_inputs);
    m.def("paged_output(Tensor input, Dict(str, Tensor) weights, Tensor mixed, Tensor gate, float eps) -> (Tensor, Tensor)", paged_output);
    m.def("mlp(Tensor norm, Dict(str, Tensor) weights) -> Tensor",mlp);
    m.def("prepare(Tensor input, Dict(str, Tensor) weights, Tensor[] past, int[] shape, Tensor cos, Tensor sin, float eps, bool full, Tensor? head_map=None) -> (Tensor, Tensor, Tensor[])", prepare);
    m.def("block(Tensor input, Dict(str, Tensor) weights, Tensor[] past, int[] shape, Tensor cos, Tensor sin, float eps, bool full, Tensor? head_map=None) -> (Tensor, Tensor[])", block);
}

TORCH_LIBRARY(muxrt_native, m) { register_blocks(m); }
TORCH_LIBRARY(edge_native, m) { register_blocks(m); }
