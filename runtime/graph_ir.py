"""
runtime.graph_ir  —  Graph Intermediate Representation
======================================================

The IR that the tracer produces, the fusion engine transforms,
and the compiler lowers to executable kernel launches.

Hierarchy::

    Graph
    ├── graph_inputs : List[Value]     (tensors fed in from the outside)
    ├── graph_outputs: List[Value]     (tensors returned to the user)
    └── nodes        : List[Node]      (operations)
            ├── inputs  : List[Value]
            └── outputs : List[Value]

Values are the *edges* of the DAG; Nodes are the *vertices*.
"""

from __future__ import annotations

import copy
from collections import deque
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Any, Dict, List, Optional, Tuple

import torch


# ─────────────────────────────────────────────────────────────────
#  Operation category (used by fusion engine + compiler)
# ─────────────────────────────────────────────────────────────────
class OpCategory(Enum):
    ELEMENTWISE   = auto()   # relu, silu, add, mul, sigmoid
    REDUCTION     = auto()   # softmax, rms_norm, layernorm
    GEMM          = auto()   # matmul, linear, quantized_matmul
    MEMORY        = auto()   # kv_cache_update, copy_, contiguous
    COMMUNICATION = auto()   # all_reduce, all_gather
    RESHAPE       = auto()   # view, permute, transpose, reshape
    CUSTOM        = auto()   # flash_attention, rope, moe_*
    FUSED         = auto()   # compiler-generated fused kernels
    OTHER         = auto()


# ─────────────────────────────────────────────────────────────────
#  TensorMeta — shape / dtype / device metadata (no data)
# ─────────────────────────────────────────────────────────────────
@dataclass
class TensorMeta:
    """Lightweight metadata describing a tensor without holding data."""

    shape:  Tuple[int, ...]
    dtype:  torch.dtype
    device: str = "cuda"
    stride: Optional[Tuple[int, ...]] = None
    requires_grad: bool = False

    # ── helpers ──────────────────────────────────────────────────
    def numel(self) -> int:
        n = 1
        for s in self.shape:
            n *= s
        return n

    def nbytes(self) -> int:
        return self.numel() * self.dtype.itemsize

    def shape_signature(self) -> Tuple:
        """Hashable tuple used for graph caching."""
        return (self.shape, self.dtype, self.device)

    @classmethod
    def from_tensor(cls, t: torch.Tensor) -> "TensorMeta":
        return cls(
            shape=tuple(t.shape),
            dtype=t.dtype,
            device=str(t.device),
            stride=tuple(t.stride()),
            requires_grad=t.requires_grad,
        )


# ─────────────────────────────────────────────────────────────────
#  Value — an edge in the graph (a tensor flowing between nodes)
# ─────────────────────────────────────────────────────────────────
class Value:
    """Represents a tensor value (edge) in the compute graph.

    A Value is produced by exactly one Node and consumed by zero or more Nodes.
    It carries :class:`TensorMeta` but does NOT hold a ``torch.Tensor`` until
    the graph is executed (then :meth:`bind` attaches the real tensor).
    """

    __slots__ = ("id", "meta", "name", "producer", "consumers", "_tensor")

    def __init__(self, vid: int, meta: TensorMeta, name: str = ""):
        self.id: int = vid
        self.meta: TensorMeta = meta
        self.name: str = name or f"v{vid}"
        self.producer:  Optional[Node]  = None
        self.consumers: List[Node]      = []
        self._tensor: Optional[torch.Tensor] = None

    # ── tensor binding (set after execution) ─────────────────────
    def bind(self, tensor: torch.Tensor) -> None:
        self._tensor = tensor

    def unbind(self) -> None:
        self._tensor = None

    @property
    def tensor(self) -> Optional[torch.Tensor]:
        return self._tensor

    @property
    def is_bound(self) -> bool:
        return self._tensor is not None

    def __repr__(self) -> str:
        sh = "x".join(str(s) for s in self.meta.shape)
        return f"Value({self.name}, {sh}, {self.meta.dtype})"


# ─────────────────────────────────────────────────────────────────
#  Node — a vertex in the graph (one operation)
# ─────────────────────────────────────────────────────────────────
class Node:
    """Represents a single operation in the compute graph.

    Attributes
    ----------
    op : str
        Fully-qualified op name (e.g. ``"custom_ops::matmul"``, ``"aten::add.Tensor"``).
    category : OpCategory
        Used by fusion and compiler for pattern matching.
    inputs / outputs : list of Value
        Data-flow edges.
    params : dict
        Non-tensor parameters (scalars, enums, etc.).
    fusion_group : int or None
        If set, this node has been assigned to a fusion group by the fusion engine.
    """

    __slots__ = (
        "id", "op", "category", "inputs", "outputs",
        "params", "fusion_group", "execution_order",
    )

    def __init__(
        self,
        nid: int,
        op: str,
        category: OpCategory,
        inputs: List[Value],
        outputs: List[Value],
        params: Optional[Dict[str, Any]] = None,
    ):
        self.id: int              = nid
        self.op: str              = op
        self.category: OpCategory = category
        self.inputs: List[Value]  = list(inputs)
        self.outputs: List[Value] = list(outputs)
        self.params: Dict[str, Any]   = params or {}
        self.fusion_group: Optional[int] = None
        self.execution_order: int        = -1

    @property
    def is_fused(self) -> bool:
        return self.category == OpCategory.FUSED

    def __repr__(self) -> str:
        ins  = ", ".join(v.name for v in self.inputs)
        outs = ", ".join(v.name for v in self.outputs)
        return f"Node({self.id}, {self.op}, [{ins}] -> [{outs}])"


# ─────────────────────────────────────────────────────────────────
#  Graph — directed acyclic graph of Nodes connected by Values
# ─────────────────────────────────────────────────────────────────
class Graph:
    """DAG of operations — the core IR for the GPU runtime.

    Build incrementally via :meth:`create_value` and :meth:`add_node`,
    then run :meth:`topological_sort`, :meth:`get_shape_signature`,
    and hand off to the compiler.
    """

    def __init__(self, name: str = "graph"):
        self.name: str             = name
        self.nodes: List[Node]     = []
        self.values: List[Value]   = []
        self.graph_inputs:  List[Value] = []
        self.graph_outputs: List[Value] = []
        self._next_nid: int = 0
        self._next_vid: int = 0

    # ── factory helpers ──────────────────────────────────────────
    def create_value(
        self, meta: TensorMeta, name: str = "", is_graph_input: bool = False,
    ) -> Value:
        """Create a new Value (edge) in the graph."""
        v = Value(self._next_vid, meta, name)
        self._next_vid += 1
        self.values.append(v)
        if is_graph_input:
            self.graph_inputs.append(v)
        return v

    def add_node(
        self,
        op: str,
        category: OpCategory,
        inputs: List[Value],
        output_metas: List[TensorMeta],
        params: Optional[Dict[str, Any]] = None,
    ) -> Node:
        """Create a new Node, wire it to *inputs*, and create output Values."""
        outputs: List[Value] = []
        for meta in output_metas:
            v = self.create_value(meta)
            outputs.append(v)

        node = Node(self._next_nid, op, category, inputs, outputs, params)
        self._next_nid += 1
        self.nodes.append(node)

        # Wire edges
        for v in outputs:
            v.producer = node
        for v in inputs:
            v.consumers.append(node)

        return node

    def mark_output(self, value: Value) -> None:
        """Tag *value* as a graph-level output."""
        if value not in self.graph_outputs:
            self.graph_outputs.append(value)

    # ── analysis ─────────────────────────────────────────────────
    def topological_sort(self) -> List[Node]:
        """Kahn's algorithm — returns nodes in valid execution order."""
        in_degree: Dict[int, int] = {n.id: 0 for n in self.nodes}
        for n in self.nodes:
            for v in n.inputs:
                if v.producer is not None:
                    pass  # already counted below
            for v in n.outputs:
                for consumer in v.consumers:
                    in_degree[consumer.id] = in_degree.get(consumer.id, 0) + 1

        # Recount properly
        in_degree = {n.id: 0 for n in self.nodes}
        for n in self.nodes:
            for v in n.inputs:
                if v.producer is not None and v.producer in self.nodes:
                    pass
        # Build adjacency
        adj: Dict[int, List[int]] = {n.id: [] for n in self.nodes}
        in_deg: Dict[int, int] = {n.id: 0 for n in self.nodes}
        node_map = {n.id: n for n in self.nodes}
        for n in self.nodes:
            for v in n.outputs:
                for c in v.consumers:
                    if c.id in node_map:
                        adj[n.id].append(c.id)
                        in_deg[c.id] += 1

        queue = deque(nid for nid, d in in_deg.items() if d == 0)
        order: List[Node] = []
        while queue:
            nid = queue.popleft()
            node = node_map[nid]
            node.execution_order = len(order)
            order.append(node)
            for succ_id in adj[nid]:
                in_deg[succ_id] -= 1
                if in_deg[succ_id] == 0:
                    queue.append(succ_id)

        if len(order) != len(self.nodes):
            raise RuntimeError(
                f"Graph has a cycle! Sorted {len(order)}/{len(self.nodes)} nodes."
            )
        return order

    def get_shape_signature(self) -> Tuple:
        """Hashable signature for graph caching (shapes + ops + dtypes).

        Two graphs with the same signature can share a compiled plan.
        """
        node_sigs = []
        for n in self.nodes:
            in_shapes  = tuple(v.meta.shape_signature() for v in n.inputs)
            out_shapes = tuple(v.meta.shape_signature() for v in n.outputs)
            node_sigs.append((n.op, in_shapes, out_shapes))
        return tuple(node_sigs)

    # ── mutation helpers ─────────────────────────────────────────
    def remove_node(self, node: Node) -> None:
        """Remove a node from the graph (does NOT rewire edges)."""
        self.nodes = [n for n in self.nodes if n.id != node.id]

    def replace_node(self, old: Node, new: Node) -> None:
        """Replace *old* with *new*, rewiring all edges."""
        # Remap consumers of old's outputs to new's outputs
        for old_v, new_v in zip(old.outputs, new.outputs):
            for consumer in old_v.consumers:
                consumer.inputs = [
                    new_v if v.id == old_v.id else v for v in consumer.inputs
                ]
                new_v.consumers.append(consumer)
        self.remove_node(old)

    def clone(self) -> "Graph":
        """Deep copy of the graph."""
        return copy.deepcopy(self)

    # ── validation ───────────────────────────────────────────────
    def validate(self) -> bool:
        """Sanity-check graph integrity."""
        node_ids = {n.id for n in self.nodes}
        for n in self.nodes:
            for v in n.inputs:
                if v.producer is not None and v.producer.id not in node_ids:
                    if v not in self.graph_inputs:
                        return False
            for v in n.outputs:
                for c in v.consumers:
                    if c.id not in node_ids:
                        return False
        return True

    # ── summary ──────────────────────────────────────────────────
    @property
    def num_nodes(self) -> int:
        return len(self.nodes)

    @property
    def num_values(self) -> int:
        return len(self.values)

    def summary(self) -> str:
        """Human-readable multi-line summary."""
        lines = [
            f"Graph '{self.name}': {self.num_nodes} nodes, "
            f"{self.num_values} values, "
            f"{len(self.graph_inputs)} inputs, "
            f"{len(self.graph_outputs)} outputs",
        ]
        cats = {}
        for n in self.nodes:
            cats[n.category.name] = cats.get(n.category.name, 0) + 1
        for cat, cnt in sorted(cats.items()):
            lines.append(f"  {cat:15s} : {cnt}")
        if self.nodes:
            lines.append("  Ops:")
            for n in self.nodes:
                lines.append(f"    - {n.op}")
        return "\n".join(lines)

    def __repr__(self) -> str:
        return (
            f"Graph('{self.name}', nodes={self.num_nodes}, "
            f"values={self.num_values})"
        )
