# Design-Doc: sw/compiler/docs/3.2a_frontend_quant_lld.md
# Sections: §3.1, §3.2.2, §3.3, §3.4, §8.3, 附录 A.3
# Contracts: sw/compiler/isa_spec.py
"""Zero-dependency pure-Python Protobuf wire-format decoder & encoder for real `.onnx` files.

Implements official ONNX protobuf schema (`onnx.proto3`) field numbers for:
ModelProto, GraphProto, NodeProto, TensorProto, AttributeProto, ValueInfoProto, TypeProto,
TensorShapeProto, Dimension, and OperatorSetIdProto.
"""
from __future__ import annotations

import pathlib
import struct
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Union

from sw.compiler.isa_spec import CompilerError

# Official ONNX TensorProto.DataType enum values
ONNX_DTYPE_FLOAT = 1
ONNX_DTYPE_UINT8 = 2
ONNX_DTYPE_INT8 = 3
ONNX_DTYPE_INT16 = 5
ONNX_DTYPE_INT32 = 6
ONNX_DTYPE_INT64 = 7
ONNX_DTYPE_FLOAT16 = 10
ONNX_DTYPE_DOUBLE = 11

ONNX_DTYPE_TO_STR: Dict[int, str] = {
    ONNX_DTYPE_FLOAT: "FP32",
    ONNX_DTYPE_UINT8: "UINT8",
    ONNX_DTYPE_INT8: "INT8",
    ONNX_DTYPE_INT16: "INT16",
    ONNX_DTYPE_INT32: "INT32",
    ONNX_DTYPE_INT64: "INT64",
    ONNX_DTYPE_FLOAT16: "FP16",
    ONNX_DTYPE_DOUBLE: "FP64",
}

# Official ONNX AttributeProto.AttributeType enum values
ATTR_FLOAT = 1
ATTR_INT = 2
ATTR_STRING = 3
ATTR_TENSOR = 4
ATTR_FLOATS = 6
ATTR_INTS = 7


@dataclass
class OnnxTensor:
    name: str
    dims: List[int]
    data_type: int = ONNX_DTYPE_FLOAT
    values: List[Union[float, int]] = field(default_factory=list)


@dataclass
class OnnxAttribute:
    name: str
    attr_type: int
    f: float = 0.0
    i: int = 0
    s: bytes = b""
    t: Optional[OnnxTensor] = None
    floats: List[float] = field(default_factory=list)
    ints: List[int] = field(default_factory=list)


@dataclass
class OnnxValueInfo:
    name: str
    elem_type: int = ONNX_DTYPE_FLOAT
    dims: List[int] = field(default_factory=list)


@dataclass
class OnnxNode:
    op_type: str
    inputs: List[str]
    outputs: List[str]
    name: str = ""
    attributes: Dict[str, OnnxAttribute] = field(default_factory=dict)


@dataclass
class OnnxGraph:
    name: str
    nodes: List[OnnxNode] = field(default_factory=list)
    initializers: List[OnnxTensor] = field(default_factory=list)
    inputs: List[OnnxValueInfo] = field(default_factory=list)
    outputs: List[OnnxValueInfo] = field(default_factory=list)


@dataclass
class OnnxModel:
    graph: OnnxGraph
    ir_version: int = 8
    producer_name: str = "edge-ai-npu"
    opset_version: int = 13


# ── Low-Level Protobuf Wire Format Primitives ──

def _read_varint(buf: bytes, pos: int) -> Tuple[int, int]:
    result = 0
    shift = 0
    for _ in range(10):
        if pos >= len(buf):
            raise CompilerError("E_FE_PROTO_CORRUPT", "frontend", "Truncated protobuf varint")
        b = buf[pos]
        pos += 1
        result |= (b & 0x7F) << shift
        if b < 0x80:
            return result, pos
        shift += 7
    raise CompilerError("E_FE_PROTO_CORRUPT", "frontend", "Protobuf varint exceeded 10 bytes")


def _to_i64(u: int) -> int:
    u &= 0xFFFF_FFFF_FFFF_FFFF
    return u - (1 << 64) if (u & (1 << 63)) else u


def _encode_varint(v: int) -> bytes:
    if v < 0:
        v &= 0xFFFF_FFFF_FFFF_FFFF
    out = bytearray()
    while True:
        chunk = v & 0x7F
        v >>= 7
        if v:
            out.append(chunk | 0x80)
        else:
            out.append(chunk)
            break
    return bytes(out)


def _encode_tag(field_no: int, wire_type: int) -> bytes:
    return _encode_varint((field_no << 3) | wire_type)


def _encode_len_delim(field_no: int, payload: bytes) -> bytes:
    return _encode_tag(field_no, 2) + _encode_varint(len(payload)) + payload


def _iter_fields(buf: bytes) -> List[Tuple[int, int, Union[int, bytes]]]:
    pos = 0
    n = len(buf)
    fields: List[Tuple[int, int, Union[int, bytes]]] = []
    while pos < n:
        tag, pos = _read_varint(buf, pos)
        field_no = tag >> 3
        wt = tag & 0x7
        if field_no == 0:
            raise CompilerError("E_FE_PROTO_CORRUPT", "frontend", "Invalid protobuf field number 0")
        if wt == 0:
            val, pos = _read_varint(buf, pos)
            fields.append((field_no, wt, val))
        elif wt == 1:
            if pos + 8 > n:
                raise CompilerError("E_FE_PROTO_CORRUPT", "frontend", "Truncated 64-bit fixed field")
            fields.append((field_no, wt, buf[pos : pos + 8]))
            pos += 8
        elif wt == 2:
            length, pos = _read_varint(buf, pos)
            if pos + length > n:
                raise CompilerError("E_FE_PROTO_CORRUPT", "frontend", "Truncated length-delimited field")
            fields.append((field_no, wt, buf[pos : pos + length]))
            pos += length
        elif wt == 5:
            if pos + 4 > n:
                raise CompilerError("E_FE_PROTO_CORRUPT", "frontend", "Truncated 32-bit fixed field")
            fields.append((field_no, wt, buf[pos : pos + 4]))
            pos += 4
        else:
            raise CompilerError("E_FE_PROTO_CORRUPT", "frontend", f"Unsupported protobuf wire type {wt}")
    return fields


def _unpack_packed_varints(payload: bytes) -> List[int]:
    pos = 0
    out: List[int] = []
    while pos < len(payload):
        v, pos = _read_varint(payload, pos)
        out.append(_to_i64(v))
    return out


# ── ONNX Message Decoders ──

def _decode_tensor_proto(buf: bytes) -> OnnxTensor:
    dims: List[int] = []
    data_type = ONNX_DTYPE_FLOAT
    name = ""
    float_data: List[float] = []
    double_data: List[float] = []
    int32_data: List[int] = []
    int64_data: List[int] = []
    raw_data = b""

    for fno, wt, val in _iter_fields(buf):
        if fno == 1:  # dims
            if wt == 0:
                dims.append(_to_i64(val))  # type: ignore[arg-type]
            elif wt == 2:
                dims.extend(_unpack_packed_varints(val))  # type: ignore[arg-type]
        elif fno == 2 and wt == 0:  # data_type
            data_type = int(val)  # type: ignore[arg-type]
        elif fno == 4:  # float_data
            if wt == 5:
                float_data.append(struct.unpack("<f", val)[0])  # type: ignore[arg-type]
            elif wt == 2:
                cnt = len(val) // 4  # type: ignore[arg-type]
                float_data.extend(struct.unpack(f"<{cnt}f", val))  # type: ignore[arg-type]
        elif fno == 5:  # int32_data
            if wt == 0:
                int32_data.append(_to_i64(val))  # type: ignore[arg-type]
            elif wt == 2:
                int32_data.extend(_unpack_packed_varints(val))  # type: ignore[arg-type]
        elif fno == 7:  # int64_data
            if wt == 0:
                int64_data.append(_to_i64(val))  # type: ignore[arg-type]
            elif wt == 2:
                int64_data.extend(_unpack_packed_varints(val))  # type: ignore[arg-type]
        elif fno == 8 and wt == 2:  # name
            name = val.decode("utf-8")  # type: ignore[union-attr]
        elif fno == 9 and wt == 2:  # raw_data
            raw_data = bytes(val)  # type: ignore[arg-type]
        elif fno == 10:  # double_data
            if wt == 1:
                double_data.append(struct.unpack("<d", val)[0])  # type: ignore[arg-type]
            elif wt == 2:
                cnt = len(val) // 8  # type: ignore[arg-type]
                double_data.extend(struct.unpack(f"<{cnt}d", val))  # type: ignore[arg-type]

    values: List[Union[float, int]] = []
    if raw_data:
        fmt_map = {
            ONNX_DTYPE_FLOAT: ("f", 4),
            ONNX_DTYPE_DOUBLE: ("d", 8),
            ONNX_DTYPE_INT8: ("b", 1),
            ONNX_DTYPE_UINT8: ("B", 1),
            ONNX_DTYPE_INT16: ("h", 2),
            ONNX_DTYPE_INT32: ("i", 4),
            ONNX_DTYPE_INT64: ("q", 8),
        }
        if data_type not in fmt_map:
            raise CompilerError("E_FE_UNSUPPORTED_OP", "frontend", f"Unsupported TensorProto raw data_type={data_type}")
        ch, sz = fmt_map[data_type]
        if len(raw_data) % sz != 0:
            raise CompilerError("E_FE_PROTO_CORRUPT", "frontend", f"Tensor {name!r} raw_data size not aligned to {sz}")
        values = list(struct.unpack(f"<{len(raw_data) // sz}{ch}", raw_data))
    elif data_type == ONNX_DTYPE_FLOAT:
        values = list(float_data)
    elif data_type == ONNX_DTYPE_DOUBLE:
        values = list(double_data)
    elif data_type in (ONNX_DTYPE_INT8, ONNX_DTYPE_UINT8, ONNX_DTYPE_INT16, ONNX_DTYPE_INT32):
        values = list(int32_data)
    elif data_type == ONNX_DTYPE_INT64:
        values = list(int64_data)

    return OnnxTensor(name=name, dims=dims, data_type=data_type, values=values)


def _decode_attribute_proto(buf: bytes) -> OnnxAttribute:
    name = ""
    attr_type = 0
    f_val = 0.0
    i_val = 0
    s_val = b""
    t_val: Optional[OnnxTensor] = None
    floats: List[float] = []
    ints: List[int] = []

    for fno, wt, val in _iter_fields(buf):
        if fno == 1 and wt == 2:
            name = val.decode("utf-8")  # type: ignore[union-attr]
        elif fno == 2 and wt == 5:
            f_val = struct.unpack("<f", val)[0]  # type: ignore[arg-type]
        elif fno == 3 and wt == 0:
            i_val = _to_i64(val)  # type: ignore[arg-type]
        elif fno == 4 and wt == 2:
            s_val = bytes(val)  # type: ignore[arg-type]
        elif fno == 5 and wt == 2:
            t_val = _decode_tensor_proto(val)  # type: ignore[arg-type]
        elif fno == 7:
            if wt == 5:
                floats.append(struct.unpack("<f", val)[0])  # type: ignore[arg-type]
            elif wt == 2:
                floats.extend(struct.unpack(f"<{len(val)//4}f", val))  # type: ignore[arg-type]
        elif fno == 8:
            if wt == 0:
                ints.append(_to_i64(val))  # type: ignore[arg-type]
            elif wt == 2:
                ints.extend(_unpack_packed_varints(val))  # type: ignore[arg-type]
        elif fno == 20 and wt == 0:
            attr_type = int(val)  # type: ignore[arg-type]

    return OnnxAttribute(
        name=name, attr_type=attr_type, f=f_val, i=i_val, s=s_val, t=t_val, floats=floats, ints=ints
    )


def _decode_value_info(buf: bytes) -> OnnxValueInfo:
    name = ""
    elem_type = ONNX_DTYPE_FLOAT
    dims: List[int] = []
    for fno, wt, val in _iter_fields(buf):
        if fno == 1 and wt == 2:
            name = val.decode("utf-8")  # type: ignore[union-attr]
        elif fno == 2 and wt == 2:  # TypeProto
            for tfno, twt, tval in _iter_fields(val):  # type: ignore[arg-type]
                if tfno == 1 and twt == 2:  # tensor_type
                    for ttfno, ttwt, ttval in _iter_fields(tval):  # type: ignore[arg-type]
                        if ttfno == 1 and ttwt == 0:
                            elem_type = int(ttval)  # type: ignore[arg-type]
                        elif ttfno == 2 and ttwt == 2:  # TensorShapeProto
                            for dfno, dwt, dval in _iter_fields(ttval):  # type: ignore[arg-type]
                                if dfno == 1 and dwt == 2:  # Dimension
                                    dim_val = -1
                                    for vfno, vwt, vval in _iter_fields(dval):  # type: ignore[arg-type]
                                        if vfno == 1 and vwt == 0:
                                            dim_val = _to_i64(vval)  # type: ignore[arg-type]
                                    dims.append(dim_val)
    return OnnxValueInfo(name=name, elem_type=elem_type, dims=dims)


def _decode_node_proto(buf: bytes) -> OnnxNode:
    inputs: List[str] = []
    outputs: List[str] = []
    name = ""
    op_type = ""
    attrs: Dict[str, OnnxAttribute] = {}
    for fno, wt, val in _iter_fields(buf):
        if fno == 1 and wt == 2:
            inputs.append(val.decode("utf-8"))  # type: ignore[union-attr]
        elif fno == 2 and wt == 2:
            outputs.append(val.decode("utf-8"))  # type: ignore[union-attr]
        elif fno == 3 and wt == 2:
            name = val.decode("utf-8")  # type: ignore[union-attr]
        elif fno == 4 and wt == 2:
            op_type = val.decode("utf-8")  # type: ignore[union-attr]
        elif fno == 5 and wt == 2:
            a = _decode_attribute_proto(val)  # type: ignore[arg-type]
            attrs[a.name] = a
    return OnnxNode(op_type=op_type, inputs=inputs, outputs=outputs, name=name, attributes=attrs)


def _decode_graph_proto(buf: bytes) -> OnnxGraph:
    name = ""
    nodes: List[OnnxNode] = []
    inits: List[OnnxTensor] = []
    inputs: List[OnnxValueInfo] = []
    outputs: List[OnnxValueInfo] = []
    for fno, wt, val in _iter_fields(buf):
        if fno == 1 and wt == 2:
            nodes.append(_decode_node_proto(val))  # type: ignore[arg-type]
        elif fno == 2 and wt == 2:
            name = val.decode("utf-8")  # type: ignore[union-attr]
        elif fno == 5 and wt == 2:
            inits.append(_decode_tensor_proto(val))  # type: ignore[arg-type]
        elif fno == 11 and wt == 2:
            inputs.append(_decode_value_info(val))  # type: ignore[arg-type]
        elif fno == 12 and wt == 2:
            outputs.append(_decode_value_info(val))  # type: ignore[arg-type]
    return OnnxGraph(name=name, nodes=nodes, initializers=inits, inputs=inputs, outputs=outputs)


def decode_onnx_bytes(blob: bytes) -> OnnxModel:
    if not blob:
        raise CompilerError("E_FE_PROTO_CORRUPT", "frontend", "Empty .onnx payload")
    ir_version = 8
    producer_name = ""
    opset_version = 13
    graph: Optional[OnnxGraph] = None
    for fno, wt, val in _iter_fields(blob):
        if fno == 1 and wt == 0:
            ir_version = int(val)  # type: ignore[arg-type]
        elif fno == 2 and wt == 2:
            producer_name = val.decode("utf-8")  # type: ignore[union-attr]
        elif fno == 7 and wt == 2:
            graph = _decode_graph_proto(val)  # type: ignore[arg-type]
        elif fno == 8 and wt == 2:
            for ofno, owt, oval in _iter_fields(val):  # type: ignore[arg-type]
                if ofno == 2 and owt == 0:
                    opset_version = int(oval)  # type: ignore[arg-type]
    if graph is None or not graph.nodes:
        raise CompilerError("E_FE_PROTO_CORRUPT", "frontend", "ONNX model missing GraphProto or has 0 nodes")
    return OnnxModel(graph=graph, ir_version=ir_version, producer_name=producer_name, opset_version=opset_version)


def decode_onnx_file(path: str) -> OnnxModel:
    return decode_onnx_bytes(pathlib.Path(path).read_bytes())


# ── ONNX Message Encoders (produces genuine standard `.onnx` binary files) ──

def _encode_tensor_proto(t: OnnxTensor) -> bytes:
    out = bytearray()
    for d in t.dims:
        out.extend(_encode_tag(1, 0))
        out.extend(_encode_varint(d))
    out.extend(_encode_tag(2, 0))
    out.extend(_encode_varint(t.data_type))
    if t.name:
        out.extend(_encode_len_delim(8, t.name.encode("utf-8")))
    if t.values:
        if t.data_type == ONNX_DTYPE_FLOAT:
            raw = struct.pack(f"<{len(t.values)}f", *[float(v) for v in t.values])
        elif t.data_type == ONNX_DTYPE_DOUBLE:
            raw = struct.pack(f"<{len(t.values)}d", *[float(v) for v in t.values])
        elif t.data_type == ONNX_DTYPE_INT8:
            raw = struct.pack(f"<{len(t.values)}b", *[int(v) for v in t.values])
        elif t.data_type == ONNX_DTYPE_UINT8:
            raw = struct.pack(f"<{len(t.values)}B", *[int(v) for v in t.values])
        elif t.data_type == ONNX_DTYPE_INT16:
            raw = struct.pack(f"<{len(t.values)}h", *[int(v) for v in t.values])
        elif t.data_type == ONNX_DTYPE_INT32:
            raw = struct.pack(f"<{len(t.values)}i", *[int(v) for v in t.values])
        elif t.data_type == ONNX_DTYPE_INT64:
            raw = struct.pack(f"<{len(t.values)}q", *[int(v) for v in t.values])
        else:
            raise CompilerError("E_FE_UNSUPPORTED_OP", "frontend", f"Cannot encode data_type={t.data_type}")
        out.extend(_encode_len_delim(9, raw))
    return bytes(out)


def _encode_attribute_proto(a: OnnxAttribute) -> bytes:
    out = bytearray()
    out.extend(_encode_len_delim(1, a.name.encode("utf-8")))
    if a.attr_type == ATTR_FLOAT:
        out.extend(_encode_tag(2, 5))
        out.extend(struct.pack("<f", float(a.f)))
    elif a.attr_type == ATTR_INT:
        out.extend(_encode_tag(3, 0))
        out.extend(_encode_varint(int(a.i)))
    elif a.attr_type == ATTR_STRING:
        out.extend(_encode_len_delim(4, a.s))
    elif a.attr_type == ATTR_TENSOR and a.t is not None:
        out.extend(_encode_len_delim(5, _encode_tensor_proto(a.t)))
    elif a.attr_type == ATTR_FLOATS:
        for fv in a.floats:
            out.extend(_encode_tag(7, 5))
            out.extend(struct.pack("<f", float(fv)))
    elif a.attr_type == ATTR_INTS:
        for iv in a.ints:
            out.extend(_encode_tag(8, 0))
            out.extend(_encode_varint(int(iv)))
    out.extend(_encode_tag(20, 0))
    out.extend(_encode_varint(a.attr_type))
    return bytes(out)


def _encode_value_info(vi: OnnxValueInfo) -> bytes:
    shape_bytes = bytearray()
    for d in vi.dims:
        dim_msg = bytearray()
        if d > 0:
            dim_msg.extend(_encode_tag(1, 0))
            dim_msg.extend(_encode_varint(d))
        else:
            dim_msg.extend(_encode_len_delim(2, b"dyn"))
        shape_bytes.extend(_encode_len_delim(1, bytes(dim_msg)))
    tensor_type = _encode_tag(1, 0) + _encode_varint(vi.elem_type) + _encode_len_delim(2, bytes(shape_bytes))
    type_proto = _encode_len_delim(1, tensor_type)
    return _encode_len_delim(1, vi.name.encode("utf-8")) + _encode_len_delim(2, type_proto)


def _encode_node_proto(n: OnnxNode) -> bytes:
    out = bytearray()
    for inp in n.inputs:
        out.extend(_encode_len_delim(1, inp.encode("utf-8")))
    for oup in n.outputs:
        out.extend(_encode_len_delim(2, oup.encode("utf-8")))
    if n.name:
        out.extend(_encode_len_delim(3, n.name.encode("utf-8")))
    out.extend(_encode_len_delim(4, n.op_type.encode("utf-8")))
    for attr in n.attributes.values():
        out.extend(_encode_len_delim(5, _encode_attribute_proto(attr)))
    return bytes(out)


def _encode_graph_proto(g: OnnxGraph) -> bytes:
    out = bytearray()
    for n in g.nodes:
        out.extend(_encode_len_delim(1, _encode_node_proto(n)))
    if g.name:
        out.extend(_encode_len_delim(2, g.name.encode("utf-8")))
    for init in g.initializers:
        out.extend(_encode_len_delim(5, _encode_tensor_proto(init)))
    for inp in g.inputs:
        out.extend(_encode_len_delim(11, _encode_value_info(inp)))
    for oup in g.outputs:
        out.extend(_encode_len_delim(12, _encode_value_info(oup)))
    return bytes(out)


def encode_onnx_model(model: OnnxModel) -> bytes:
    out = bytearray()
    out.extend(_encode_tag(1, 0))
    out.extend(_encode_varint(model.ir_version))
    if model.producer_name:
        out.extend(_encode_len_delim(2, model.producer_name.encode("utf-8")))
    out.extend(_encode_len_delim(7, _encode_graph_proto(model.graph)))
    opset_msg = _encode_len_delim(1, b"") + _encode_tag(2, 0) + _encode_varint(model.opset_version)
    out.extend(_encode_len_delim(8, opset_msg))
    return bytes(out)


def build_mlp_2layer_onnx(
    m: int,
    d_in: int,
    d_hid: int,
    d_out: int,
    w1: List[float],
    b1: List[float],
    w2: List[float],
    b2: List[float],
    *,
    residual: bool = True,
    post_res_relu: bool = False,
    trans_b: bool = True,
    model_name: str = "mlp_2layer_int8",
) -> bytes:
    """Build a genuine standard `.onnx` binary for 2-Layer MLP + Bias + ReLU + Residual."""
    if residual and d_in != d_out:
        raise ValueError(f"Residual skip from X requires d_in==d_out, got {d_in} vs {d_out}")

    def _maybe_transpose(mat: List[float], rows_k: int, cols_n: int) -> Tuple[List[int], List[float]]:
        if not trans_b:
            return [rows_k, cols_n], list(mat)
        # Convert [K, N] -> [N, K] for Gemm(transB=1)
        out_t = [0.0] * (cols_n * rows_k)
        for k in range(rows_k):
            for n in range(cols_n):
                out_t[n * rows_k + k] = mat[k * cols_n + n]
        return [cols_n, rows_k], out_t

    w1_dims, w1_vals = _maybe_transpose(w1, d_in, d_hid)
    w2_dims, w2_vals = _maybe_transpose(w2, d_hid, d_out)

    gemm_attrs = {
        "alpha": OnnxAttribute("alpha", ATTR_FLOAT, f=1.0),
        "beta": OnnxAttribute("beta", ATTR_FLOAT, f=1.0),
        "transA": OnnxAttribute("transA", ATTR_INT, i=0),
        "transB": OnnxAttribute("transB", ATTR_INT, i=1 if trans_b else 0),
    }
    nodes: List[OnnxNode] = [
        OnnxNode("Gemm", ["X", "W1", "B1"], ["fc1_out"], name="fc1", attributes=dict(gemm_attrs)),
        OnnxNode("Relu", ["fc1_out"], ["relu1_out"], name="relu1"),
    ]
    if residual:
        nodes.append(OnnxNode("Gemm", ["relu1_out", "W2", "B2"], ["fc2_out"], name="fc2", attributes=dict(gemm_attrs)))
        if post_res_relu:
            nodes.append(OnnxNode("Add", ["fc2_out", "X"], ["res_out"], name="res_add"))
            nodes.append(OnnxNode("Relu", ["res_out"], ["Y"], name="relu2"))
        else:
            nodes.append(OnnxNode("Add", ["fc2_out", "X"], ["Y"], name="res_add"))
    else:
        nodes.append(OnnxNode("Gemm", ["relu1_out", "W2", "B2"], ["Y"], name="fc2", attributes=dict(gemm_attrs)))

    graph = OnnxGraph(
        name=model_name,
        nodes=nodes,
        initializers=[
            OnnxTensor("W1", w1_dims, ONNX_DTYPE_FLOAT, w1_vals),
            OnnxTensor("B1", [d_hid], ONNX_DTYPE_FLOAT, list(b1)),
            OnnxTensor("W2", w2_dims, ONNX_DTYPE_FLOAT, w2_vals),
            OnnxTensor("B2", [d_out], ONNX_DTYPE_FLOAT, list(b2)),
        ],
        inputs=[OnnxValueInfo("X", ONNX_DTYPE_FLOAT, [m, d_in])],
        outputs=[OnnxValueInfo("Y", ONNX_DTYPE_FLOAT, [m, d_out])],
    )
    return encode_onnx_model(OnnxModel(graph=graph))
