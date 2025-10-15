"""
runtime.fusion  —  Op Fusion Engine
====================================

Pattern-matching fusion that transforms a :class:`Graph` by replacing
sequences of nodes with single fused nodes backed by our custom fused
CUDA kernels (``fused_ops_cuda.cu``).

Supported fusion patterns
-------------------------
1. **linear_relu**        :  ``matmul → relu``  →  ``fused_linear_relu``
2. **linear_gelu**        :  ``matmul → gelu``  →  ``fused_linear_gelu``
3. **linear_silu**        :  ``matmul → silu``  →  ``fused_linear_silu``
4. **residual_rms_norm**  :  ``add → rms_norm`` →  ``fused_residual_rms_norm``
5. **matmul_add**         :  ``matmul → add``   →  ``fused_matmul_bias``

The engine walks the graph in topological order, greedily matches
patterns, and replaces matched subgraphs with a single FUSED node.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

from runtime.graph_ir import Graph, Node, OpCategory, TensorMeta, Value


# ─────────────────────────────────────────────────────────────────
#  Fusion pattern definition
# ─────────────────────────────────────────────────────────────────
@dataclass
class FusionPattern:
    """Describes a sequence of ops that can be replaced by a fused op.

    Attributes
    ----------
    name : str
        Human-readable name (e.g. ``"linear_relu"``).
    ops : list of str
        Ordered op names to match (producer → consumer chain).
        Matching uses the base op name (strips ``.default`` etc.).
    fused_op : str
        The replacement op name (must be registered in the dispatcher).
    constraint : callable or None
        Optional ``(matched_nodes) -> bool`` predicate for extra checks
        (e.g. tensor shapes must satisfy certain conditions).
    priority : int
        Higher priority patterns are tried first.
    """
    name:       str
    ops:        List[str]
    fused_op:   str
    constraint: Optional[Callable[[List[Node]], bool]] = None
    priority:   int = 0


# ─────────────────────────────────────────────────────────────────
#  Built-in fusion patterns
# ─────────────────────────────────────────────────────────────────

def _is_single_consumer(nodes: List[Node]) -> bool:
    """First node's output must go ONLY to the second node."""
    if len(nodes) < 2:
        return True
    first_out = nodes[0].outputs[0]
    return len(first_out.consumers) == 1


def _matmul_2d(nodes: List[Node]) -> bool:
    """First node must be a 2-D matmul."""
    if not _is_single_consumer(nodes):
        return False
    if nodes[0].outputs and nodes[0].outputs[0].meta.shape:
        return len(nodes[0].outputs[0].meta.shape) == 2
    return True


BUILTIN_PATTERNS: List[FusionPattern] = [
    # ── GEMM + activation ────────────────────────────────────────
    FusionPattern(
        name="linear_relu",
        ops=["custom_ops::matmul", "aten::relu"],
        fused_op="custom_ops::fused_linear_relu",
        constraint=_matmul_2d,
        priority=10,
    ),
    FusionPattern(
        name="linear_relu_custom",
        ops=["custom_ops::matmul", "custom_ops::relu_forward"],
        fused_op="custom_ops::fused_linear_relu",
        constraint=_matmul_2d,
        priority=10,
    ),
    FusionPattern(
        name="linear_gelu",
        ops=["custom_ops::matmul", "aten::gelu"],
        fused_op="custom_ops::fused_linear_gelu",
        constraint=_matmul_2d,
        priority=10,
    ),
    FusionPattern(
        name="linear_silu",
        ops=["custom_ops::matmul", "custom_ops::silu"],
        fused_op="custom_ops::fused_linear_relu",
        constraint=_matmul_2d,
        priority=9,
    ),
    FusionPattern(
        name="aten_mm_relu",
        ops=["aten::mm", "aten::relu"],
        fused_op="custom_ops::fused_linear_relu",
        constraint=_is_single_consumer,
        priority=8,
    ),
    FusionPattern(
        name="aten_mm_gelu",
        ops=["aten::mm", "aten::gelu"],
        fused_op="custom_ops::fused_linear_gelu",
        constraint=_is_single_consumer,
        priority=8,
    ),
    # ── residual + norm ──────────────────────────────────────────
    FusionPattern(
        name="residual_rms_norm",
        ops=["aten::add", "custom_ops::rms_norm"],
        fused_op="custom_ops::fused_residual_rms_norm",
        constraint=_is_single_consumer,
        priority=10,
    ),
    FusionPattern(
        name="residual_rms_norm_v2",
        ops=["aten::add.Tensor", "custom_ops::rms_norm"],
        fused_op="custom_ops::fused_residual_rms_norm",
        constraint=_is_single_consumer,
        priority=10,
    ),
]


# ─────────────────────────────────────────────────────────────────
#  Fusion match result
# ─────────────────────────────────────────────────────────────────
@dataclass
class FusionMatch:
    """Records a successful pattern match in the graph."""
    pattern: FusionPattern
    nodes: List[Node]           # matched nodes in order
    root_inputs: List[Value]    # all external inputs to the subgraph
    final_outputs: List[Value]  # outputs of the last matched node


# ─────────────────────────────────────────────────────────────────
#  Fusion engine
# ─────────────────────────────────────────────────────────────────
class FusionEngine:
    """Pattern-matching fusion engine.

    Walks the graph in topological order, tries to match each node
    as the start of a fusion pattern, and replaces matched sub-graphs
    with a single FUSED node.

    Parameters
    ----------
    patterns : list of FusionPattern, optional
        Custom patterns.  Defaults to :data:`BUILTIN_PATTERNS`.
    min_nodes : int
        Minimum number of nodes a pattern must match (default 2).
    """

    def __init__(
        self,
        patterns: Optional[List[FusionPattern]] = None,
        min_nodes: int = 2,
    ):
        self.patterns = sorted(
            BUILTIN_PATTERNS if patterns is None else patterns,
            key=lambda p: -p.priority,
        )
        self.min_nodes = min_nodes
        # Stats
        self._fusions_applied: int = 0
        self._nodes_eliminated: int = 0
        self._pattern_hits: Dict[str, int] = {}

    # ── public API ───────────────────────────────────────────────
    def fuse(self, graph: Graph) -> Graph:
        """Apply all fusion patterns to *graph*, returning a new (possibly smaller) graph.

        The input graph is NOT mutated; a clone is transformed.
        """
        g = graph.clone()
        changed = True
        while changed:
            changed = False
            order = g.topological_sort()
            fused_ids = set()

            for node in order:
                if node.id in fused_ids:
                    continue
                match = self._try_match(g, node)
                if match is None:
                    continue
                if len(match.nodes) < self.min_nodes:
                    continue
                # Apply fusion
                self._apply_fusion(g, match)
                fused_ids.update(n.id for n in match.nodes)
                self._fusions_applied += 1
                self._nodes_eliminated += len(match.nodes) - 1
                self._pattern_hits[match.pattern.name] = (
                    self._pattern_hits.get(match.pattern.name, 0) + 1
                )
                changed = True
                break  # restart topo order after each fusion
        return g

    # ── pattern matching ─────────────────────────────────────────
    def _try_match(self, graph: Graph, start: Node) -> Optional[FusionMatch]:
        """Try every pattern starting from *start*, return first match or None."""
        for pat in self.patterns:
            match = self._match_chain(graph, start, pat)
            if match is not None:
                return match
        return None

    def _match_chain(
        self, graph: Graph, start: Node, pattern: FusionPattern,
    ) -> Optional[FusionMatch]:
        """Walk a producer→consumer chain looking for *pattern.ops*."""
        matched: List[Node] = []
        current = start

        for i, expected_op in enumerate(pattern.ops):
            if current is None:
                return None
            # Compare op names (strip .default suffix)
            cur_base = current.op.split(".")[0]
            exp_base = expected_op.split(".")[0]
            if cur_base != exp_base:
                return None
            matched.append(current)
            # Move to the single consumer (if there is one)
            if i < len(pattern.ops) - 1:
                if not current.outputs:
                    return None
                consumers = current.outputs[0].consumers
                if len(consumers) != 1:
                    return None  # branching — can't fuse
                current = consumers[0]

        # Run constraint
        if pattern.constraint is not None and not pattern.constraint(matched):
            return None

        # Collect root inputs (inputs that come from outside the matched set)
        matched_ids = {n.id for n in matched}
        root_inputs: List[Value] = []
        seen_input_ids = set()
        for n in matched:
            for v in n.inputs:
                if v.id not in seen_input_ids:
                    if v.producer is None or v.producer.id not in matched_ids:
                        root_inputs.append(v)
                        seen_input_ids.add(v.id)

        final_outputs = list(matched[-1].outputs)
        return FusionMatch(pattern, matched, root_inputs, final_outputs)

    # ── applying fusion ──────────────────────────────────────────
    def _apply_fusion(self, graph: Graph, match: FusionMatch) -> None:
        """Replace matched nodes with a single FUSED node."""
        # Merge params from all matched nodes
        merged_params: Dict[str, Any] = {}
        for n in match.nodes:
            for k, v in n.params.items():
                merged_params[f"{n.op}:{k}"] = v
        merged_params["_fused_from"] = [n.op for n in match.nodes]

        # Build output metas from the last node's outputs
        output_metas = [v.meta for v in match.final_outputs]

        # Create the fused node
        fused_node = graph.add_node(
            op=match.pattern.fused_op,
            category=OpCategory.FUSED,
            inputs=match.root_inputs,
            output_metas=output_metas,
            params=merged_params,
        )

        # Rewire: consumers of the old final outputs → new fused outputs
        for old_v, new_v in zip(match.final_outputs, fused_node.outputs):
            for consumer in old_v.consumers:
                if consumer.id != fused_node.id:
                    consumer.inputs = [
                        new_v if inp.id == old_v.id else inp
                        for inp in consumer.inputs
                    ]
                    new_v.consumers.append(consumer)
            # Update graph outputs
            for i, gv in enumerate(graph.graph_outputs):
                if gv.id == old_v.id:
                    graph.graph_outputs[i] = new_v

        # Remove old nodes
        matched_ids = {n.id for n in match.nodes}
        graph.nodes = [n for n in graph.nodes if n.id not in matched_ids]

    # ── stats ────────────────────────────────────────────────────
    @property
    def stats(self) -> Dict[str, Any]:
        return {
            "fusions_applied": self._fusions_applied,
            "nodes_eliminated": self._nodes_eliminated,
            "pattern_hits": dict(self._pattern_hits),
        }

    def reset_stats(self) -> None:
        self._fusions_applied = 0
        self._nodes_eliminated = 0
        self._pattern_hits.clear()

    def summary(self) -> str:
        lines = [
            f"FusionEngine: {self._fusions_applied} fusions applied, "
            f"{self._nodes_eliminated} nodes eliminated",
        ]
        for name, count in self._pattern_hits.items():
            lines.append(f"  {name:30s} × {count}")
        return "\n".join(lines)
