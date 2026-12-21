"""GraphIR Contract (Pass 1-2 Output, Owned by 1.3 / Consumed by 3.2a & 3.2b).

Design-Doc: docs/software_design_master.md, sw/compiler/docs/3.2_compiler_overview_lld.md
Sections: §2.3, §3.2, §4.3
Contracts: arch/configs/npu_isa_v1.jsonc
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple


@dataclass(frozen=True)
class QuantParam:
    granularity: str = "per_tensor"  # per_tensor | per_channel | per_group
    scale: Tuple[float, ...] = (1.0,)
    zero_point: Tuple[int, ...] = (0,)
    group_size: int = 0


@dataclass(frozen=True)
class TensorDesc:
    name: str
    shape: Tuple[int, ...]
    dtype: str  # matches DType name e.g. "INT8", "FP16", "INT4"
    layout: str = "NHWC"
    is_const: bool = False
    quant: Optional[QuantParam] = None


@dataclass(frozen=True)
class OpNode:
    name: str
    op_type: str  # e.g. "Conv2D", "Linear", "RMSNorm", "FlashAttn", "NMS"
    inputs: Tuple[str, ...]
    outputs: Tuple[str, ...]
    attrs: Dict[str, Any] = field(default_factory=dict)
    target: str = "NPU"  # "NPU" | "CPU"


@dataclass
class Subgraph:
    subgraph_id: str
    target: str  # "NPU" | "CPU"
    inputs: List[str]
    outputs: List[str]
    nodes: List[OpNode]


@dataclass
class GraphIR:
    model_name: str
    tensors: Dict[str, TensorDesc]
    subgraphs: List[Subgraph]
    schema_version: str = "1.0"

    def validate(self) -> None:
        for sg in self.subgraphs:
            if sg.target not in ("NPU", "CPU"):
                raise ValueError(f"Invalid subgraph target: {sg.target}")
            for t in sg.inputs + sg.outputs:
                if t not in self.tensors:
                    raise ValueError(f"Unknown tensor {t!r} in subgraph {sg.subgraph_id}")
            for node in sg.nodes:
                if node.target != sg.target:
                    raise ValueError(
                        f"Node {node.name!r} target={node.target} mismatches subgraph {sg.target}"
                    )

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2)

    @classmethod
    def from_json(cls, raw: str) -> "GraphIR":
        d = json.loads(raw)
        tensors = {}
        for k, td in d["tensors"].items():
            q = td.get("quant")
            qp = (
                QuantParam(
                    granularity=q["granularity"],
                    scale=tuple(q["scale"]),
                    zero_point=tuple(q["zero_point"]),
                    group_size=q["group_size"],
                )
                if q
                else None
            )
            tensors[k] = TensorDesc(
                name=td["name"],
                shape=tuple(td["shape"]),
                dtype=td["dtype"],
                layout=td["layout"],
                is_const=td["is_const"],
                quant=qp,
            )
        subgraphs = [
            Subgraph(
                subgraph_id=sg["subgraph_id"],
                target=sg["target"],
                inputs=list(sg["inputs"]),
                outputs=list(sg["outputs"]),
                nodes=[
                    OpNode(
                        name=n["name"],
                        op_type=n["op_type"],
                        inputs=tuple(n["inputs"]),
                        outputs=tuple(n["outputs"]),
                        attrs=dict(n.get("attrs", {})),
                        target=n["target"],
                    )
                    for n in sg["nodes"]
                ],
            )
            for sg in d["subgraphs"]
        ]
        return cls(
            model_name=d["model_name"],
            tensors=tensors,
            subgraphs=subgraphs,
            schema_version=d.get("schema_version", "1.0"),
        )
