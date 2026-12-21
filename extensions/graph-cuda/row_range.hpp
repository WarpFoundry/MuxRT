// A single symbolic leading dimension. Storage plans use the upper bound,
// while the tensor registry resolves the active extent for each request.
#pragma once
namespace graph {
struct RowRange {
    uint64_t low=0, high=0, columns=0;

    explicit RowRange(const Json& graph) {
        if (!graph.contains("row_range")) return;
        const auto& bounds=graph.at("row_range");
        const auto& first=graph.at("nodes").front();
        const auto shape=matrix(first.at("shape"));
        require(bounds.is_array() && bounds.size()==2 && bounds[0].is_number_unsigned() &&
                bounds[1].is_number_unsigned() && bounds[0]>0 && bounds[0]<bounds[1] &&
                bounds[1]==shape[0] && first.at("op")=="input" && !graph.contains("prefix") &&
                !graph.contains("generation"),"invalid graph row range");
        low=bounds[0].get<uint64_t>();
        high=shape[0];
        columns=shape[1];
    }

    void verify(Op op,const std::vector<Operand>& args,const Shape& shape) const {
        if (!high) return;
        // A square matrix at capacity is not proof that its axes are interchangeable.
        bool valid=false;
        switch (op) {
            case Op::input: valid=true; break;
            case Op::relu: case Op::silu: case Op::softmax:
                valid=!args[0].weight; break;
            case Op::linear: case Op::matmul: case Op::norm:
                valid=!args[0].weight && args[1].weight; break;
            case Op::add: case Op::mul:
                valid=!args[0].weight && !args[1].weight; break;
            case Op::native:
                valid=std::any_of(args.begin(),args.end(),[](const Operand& arg){return !arg.weight;});
                break;
            default: break;
        }
        require(valid && shape[0]==high,"operator does not preserve the dynamic row axis");
    }

    uint64_t rows(const Json& request) const {
        const auto& values=request.at("values");
        const auto count=values.size()/columns;
        require(values.is_array() && values.size()%columns==0 && count>=low && count<=high,
                "input outside graph row range");
        return count;
    }
};
}
