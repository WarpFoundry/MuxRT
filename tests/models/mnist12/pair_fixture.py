"""Specialize the official MNIST-12 test graph to two images for offline compilation."""

import hashlib
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper

source, output = map(Path, sys.argv[1:])
if (
    hashlib.sha256(source.read_bytes()).hexdigest()
    != "5c688690f8bacf667d4c2074af5ad0646ca328d7ab03eccf944a65b320171bdd"
):
    raise ValueError("expected the official MNIST-12 ONNX graph")
model = onnx.load(source)
for port in [model.graph.input[0], model.graph.output[0]]:
    port.type.tensor_type.shape.dim[0].dim_value = 2
flatten = next(
    t for t in model.graph.initializer if t.name == "Pooling160_Output_0_reshape0_shape"
)
np.testing.assert_array_equal(numpy_helper.to_array(flatten), [1, 256])
flatten.CopyFrom(
    numpy_helper.from_array(np.array([2, 256], dtype=np.int64), name=flatten.name)
)
del model.graph.value_info[:]
model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
onnx.checker.check_model(model)
onnx.save(model, output)
