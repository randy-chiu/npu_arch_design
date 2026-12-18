"""3.2a Compiler Frontend: Real ONNX Protobuf decoder/encoder, importer, and acyclic partitioner."""
from .onnx_importer import TensorDataStore, import_onnx
from .onnx_proto import (
    OnnxAttribute,
    OnnxGraph,
    OnnxModel,
    OnnxNode,
    OnnxTensor,
    OnnxValueInfo,
    build_mlp_2layer_onnx,
    decode_onnx_bytes,
    decode_onnx_file,
    encode_onnx_model,
)
from .partitioner import CapabilityTable, partition_graph_acyclic

__all__ = [
    "OnnxAttribute",
    "OnnxTensor",
    "OnnxValueInfo",
    "OnnxNode",
    "OnnxGraph",
    "OnnxModel",
    "decode_onnx_bytes",
    "decode_onnx_file",
    "encode_onnx_model",
    "build_mlp_2layer_onnx",
    "TensorDataStore",
    "import_onnx",
    "CapabilityTable",
    "partition_graph_acyclic",
]
