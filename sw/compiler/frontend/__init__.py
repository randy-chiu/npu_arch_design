# Design-Doc: sw/compiler/docs/3.2a_frontend_quant_lld.md
# Sections: §1.0, §1.1, §2.1, §3, §3.2.4, §4, §4.2.4
# Contracts: sw/compiler/ir/graph_ir.py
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
from .partitioner import ITER1_SUPPORTED_OPS, VISION_CAP_IM2COL_OPS, CapabilityTable, partition_graph_acyclic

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
    "ITER1_SUPPORTED_OPS",
    "VISION_CAP_IM2COL_OPS",
    "CapabilityTable",
    "partition_graph_acyclic",
]
