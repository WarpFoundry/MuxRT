"""Independent opset-23 fixtures. No framework or model weights required."""
from pathlib import Path
import tempfile
import unittest

import onnx
from onnx import TensorProto as T, helper as h

from .frontends import onnx_graph


class StandardDecoderTest(unittest.TestCase):
    def graph(self, *, causal=1, scale=0.5, heads=2, kv_heads=1, axis=0, epsilon=1e-5,
              interleaved=0, wrong_dividend=False):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"decoder.onnx"
            def tensor(name, dims):
                count = 1
                for dim in dims:
                    count *= dim
                return h.make_tensor(name, T.BFLOAT16, dims, [1.]*count)

            nodes = []
            def add(kind, args, output, **attrs):
                nodes.append(h.make_node(kind, args, [output], **attrs))

            add("Gather", ["table", "ids"], "x")
            add("RMSNormalization", ["x", "weights"], "y", epsilon=epsilon)
            add("Constant", [], "axis", value=h.make_tensor("axis", T.INT64, [1], [axis]))
            add("Unsqueeze", ["y", "axis"], "q")
            attrs = dict(interleaved=interleaved) if interleaved else {}
            add("RotaryEmbedding", ["q", "cos", "sin"], "rotated", num_heads=2, **attrs)
            add("Constant", [], "factor", value=h.make_tensor("factor", T.BFLOAT16, [], [scale]))
            add("Mul", ["rotated", "factor"], "query")
            add("Gemm", ["y", "kv"], "key", transB=1)
            add("Unsqueeze", ["key", "axis"], "keys")
            add("Attention", ["query", "keys", "keys"], "out", is_causal=causal, scale=1.,
                softmax_precision=T.FLOAT, q_num_heads=heads, kv_num_heads=kv_heads)
            add("Squeeze", ["out", "axis"], "matrix")
            add("Cast", ["matrix"], "a", to=T.FLOAT)
            add("Neg", ["a"], "b")
            add("Exp", ["b"], "c")
            add("Constant", [], "unit", value=h.make_tensor("unit", T.FLOAT, [], [1.]))
            add("Add", ["c", "unit"], "d")
            add("Div", ["b" if wrong_dividend else "a", "d"], "e")
            add("Cast", ["e"], "z", to=T.BFLOAT16)
            graph = h.make_graph(nodes, "decoder", [h.make_tensor_value_info("ids", T.INT64, [2])],
                                 [h.make_tensor_value_info("z", T.BFLOAT16, [2, 8])],
                                 [tensor("table", [8, 8]), tensor("weights", [8]), tensor("kv", [4, 8]),
                                  tensor("cos", [1, 2, 2]), tensor("sin", [1, 2, 2])])
            onnx.save(h.make_model(graph, opset_imports=[h.make_opsetid("", 23)]), path)
            return onnx_graph(path)

    def grouped(self, width=4, scale=4, restore=(3, 8), axis=-1, bypass=False):
        def layout(name, dims):
            return h.make_node("Constant", [], [name], value=h.make_tensor(name, T.INT64, [2], dims))

        nodes = [layout("groups", [-1, width]), h.make_node("Reshape", ["x", "groups"], ["g"]),
                 h.make_node("RMSNormalization", ["g", "w"], ["n"], axis=axis),
                 layout("tokens", restore), h.make_node("Reshape", ["n", "tokens"], ["y"])]
        if bypass:
            nodes[-1] = h.make_node("Relu", ["n"], ["y"])
        graph = h.make_graph(nodes, "grouped", [h.make_tensor_value_info("x", T.BFLOAT16, [3, 8])],
                             [h.make_tensor_value_info("y", T.BFLOAT16, list(restore))],
                             [h.make_tensor("w", T.BFLOAT16, [scale], [1.]*scale)])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"grouped.onnx"
            onnx.save(h.make_model(graph, opset_imports=[h.make_opsetid("", 23)]), path)
            return onnx_graph(path)

    def test_contiguous_group_normalization(self):
        x, norm = self.grouped().nodes
        self.assertEqual((x["shape"], norm["shape"], norm["width"], norm["op"]),
                         ([3, 8], [3, 8], 4, "rms"))
        for change in (dict(width=3, scale=3), dict(scale=8), dict(axis=0),
                       dict(restore=(6, 4)), dict(bypass=True)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.grouped(**change)

    def test_normalize(self):
        graph = self.graph()
        self.assertEqual([n["op"] for n in graph.nodes],
                         ["embedding", "rms", "rotary", "linear", "causal_gqa", "silu"])
        self.assertEqual(graph.nodes[-2]["width"], 4)
        self.assertEqual(graph.constants[graph.nodes[2]["args"][1]]["shape"], [2, 4])

    def test_reject_changed_semantics(self):
        for patch in (dict(causal=0), dict(scale=0.25), dict(heads=3), dict(kv_heads=2),
                      dict(axis=1), dict(epsilon=-1.), dict(interleaved=1), dict(wrong_dividend=True)):
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                self.graph(**patch)
