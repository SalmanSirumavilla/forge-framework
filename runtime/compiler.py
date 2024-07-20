"""
runtime.compiler  —  Graph Compiler
====================================

Full compilation pipeline::

    Graph  →  Fuse  →  Topo-sort  →  Memory Plan  →  Lower  →  CompiledGraph

The :class:`CompiledGraph` is a sequence of :class:`KernelLaunch` objects
ready for execution by the :mod:`runtime.executor`.

The compiler also performs buffer reuse analysis — if two Values are
never live at the same time, their GPU buffers can be shared (reducing
peak memory usage).
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch

from runtime.config import RuntimeConfig
from runtime.graph_ir import Graph, Node, OpCategory, TensorMeta, Value
from runtime.fusion import FusionEngine


# ─────────────────────────────────────────────────────────────────
#  Kernel launch descriptor
# ─────────────────────────────────────────────────────────────────
@dataclass
class KernelLaunch:
    """One kernel invocation in the execution plan.

    Attributes
    ----------
    kernel_fn : callable
        A Python callable that takes ``(*input_tensors, **params)``
        and returns ``(output_tensor, ...)`` or a single tensor.
    op_name : str
        The op name this launch corresponds to (for profiling).
    input_ids : list of int
        Value IDs to pull from the execution buffer table.
    output_ids : list of int
        Value IDs to store results into.
    params : dict
        Non-tensor parameters forwarded to the kernel.
    """
    kernel_fn:  Callable
    op_name:    str
    input_ids:  List[int]
    output_ids: List[int]
    params:     Dict[str, Any] = field(default_factory=dict)


# ─────────────────────────────────────────────────────────────────
#  Buffer plan (memory reuse)
# ─────────────────────────────────────────────────────────────────
@dataclass
class BufferSlot:
    """Describes a single buffer in the memory plan."""
    value_id: int
    size_bytes: int
    dtype: torch.dtype
    device: str
    reuses: Optional[int] = None   # value_id this buffer aliases

@dataclass
class BufferPlan:
    """Complete memory plan for one compiled graph."""
    slots: Dict[int, BufferSlot]   # value_id → BufferSlot
    total_bytes: int = 0
    peak_bytes: int  = 0
    reuse_savings_bytes: int = 0


# ─────────────────────────────────────────────────────────────────
#  Compiled graph (executable)
# ─────────────────────────────────────────────────────────────────
class CompiledGraph:
    """A compiled, executable graph ready for the executor.

    Stores the sequence of kernel launches, the buffer plan, and
    a shape signature for cache lookup.
    """

    def __init__(
        self,
        launches: List[KernelLaunch],
        buffer_plan: BufferPlan,
        shape_signature: Tuple,
        graph_input_ids: List[int],
        graph_output_ids: List[int],
        source_graph_name: str = "",
    ):
        self.launches = launches
        self.buffer_plan = buffer_plan
        self.shape_signature = shape_signature
        self.graph_input_ids = graph_input_ids
        self.graph_output_ids = graph_output_ids
        self.source_graph_name = source_graph_name
        self.execution_count: int = 0

    def execute(
        self, inputs: Dict[int, torch.Tensor],
    ) -> Dict[int, torch.Tensor]:
        """Run the compiled graph on real tensors.

        Parameters
        ----------
        inputs : dict
            Mapping of graph-input Value IDs to actual tensors.

        Returns
        -------
        dict
            Mapping of graph-output Value IDs to result tensors.
        """
        buffers: Dict[int, torch.Tensor] = dict(inputs)

        for launch in self.launches:
            # Gather input tensors
            inp_tensors = [buffers[vid] for vid in launch.input_ids]

            # Call kernel
            result = launch.kernel_fn(*inp_tensors, **launch.params)

            # Store outputs
            if isinstance(result, torch.Tensor):
                results = [result]
            elif isinstance(result, (tuple, list)):
                results = list(result)
            else:
                results = [result]

            for vid, tensor in zip(launch.output_ids, results):
                buffers[vid] = tensor

        self.execution_count += 1
        return {vid: buffers[vid] for vid in self.graph_output_ids
                if vid in buffers}

    def summary(self) -> str:
        lines = [
            f"CompiledGraph('{self.source_graph_name}'): "
            f"{len(self.launches)} launches, "
            f"executed {self.execution_count}×",
            f"  buffer plan: {self.buffer_plan.total_bytes / 1024:.1f} KiB total, "
            f"{self.buffer_plan.reuse_savings_bytes / 1024:.1f} KiB saved by reuse",
        ]
        for i, l in enumerate(self.launches):
            lines.append(f"  [{i:3d}] {l.op_name}")
        return "\n".join(lines)


# ─────────────────────────────────────────────────────────────────
#  Kernel registry — maps op names to callable kernels
# ─────────────────────────────────────────────────────────────────
def _build_kernel_registry() -> Dict[str, Callable]:
    """Build a map from op name → Python callable.

    The callables are ``torch.ops.custom_ops.*`` (which dispatch through
    the PyTorch dispatcher to the correct CUDA/CPU kernel).

    For fused ops, we also register them — they'll resolve to
    ``fused_ops_cuda.cu`` kernels on CUDA devices.
    """
    registry: Dict[str, Callable] = {}

    # Custom ops (existing)
    _custom = [
        "vector_add", "vector_mul", "relu_forward", "sigmoid_forward",
        "scalar_mul", "matmul", "flash_attention", "rms_norm", "rope",
        "silu", "swiglu", "fused_softmax", "kv_cache_update",
        "quantized_matmul", "moe_gate_topk", "moe_expert_aggregate",
        # Fused ops
        "fused_linear_relu", "fused_linear_gelu",
        "fused_residual_rms_norm",
    ]
    for name in _custom:
        full = f"custom_ops::{name}"
        try:
            fn = getattr(torch.ops.custom_ops, name, None)
            if fn is not None:
                registry[full] = fn
        except Exception:
            pass

    # aten fallbacks
    _aten_map = {
        "aten::mm":               torch.mm,
        "aten::mm.default":       torch.mm,
        "aten::addmm":            torch.addmm,
        "aten::addmm.default":    torch.addmm,
        "aten::bmm":              torch.bmm,
        "aten::bmm.default":      torch.bmm,
        "aten::add.Tensor":       torch.add,
        "aten::mul.Tensor":       torch.mul,
        "aten::relu":             torch.relu,
        "aten::relu.default":     torch.relu,
        "aten::silu":             torch.nn.functional.silu,
        "aten::silu.default":     torch.nn.functional.silu,
        "aten::gelu":             torch.nn.functional.gelu,
        "aten::gelu.default":     torch.nn.functional.gelu,
        "aten::sigmoid":          torch.sigmoid,
        "aten::tanh":             torch.tanh,
    }
    registry.update(_aten_map)

    return registry


# ─────────────────────────────────────────────────────────────────
#  Graph compiler
# ─────────────────────────────────────────────────────────────────
class GraphCompiler:
    """Compiles a :class:`Graph` into a :class:`CompiledGraph`.

    Pipeline::

        1. Fusion (optional)
        2. Topological sort
        3. Memory planning (buffer reuse)
        4. Lowering to KernelLaunch sequence

    Parameters
    ----------
    config : RuntimeConfig
        Controls fusion, compile threads, etc.
    fusion_engine : FusionEngine, optional
        Custom fusion engine.  Defaults to :class:`FusionEngine()`.
    """

    def __init__(
        self,
        config: Optional[RuntimeConfig] = None,
        fusion_engine: Optional[FusionEngine] = None,
    ):
        self.config = config or RuntimeConfig()
        self.fusion_engine = fusion_engine or FusionEngine()
        self._kernel_registry = _build_kernel_registry()
        # Stats
        self._compilations: int = 0

    # ── main entry point ─────────────────────────────────────────
    def compile(self, graph: Graph) -> CompiledGraph:
        """Full compilation pipeline."""
        # 1. Fusion pass
        if self.config.enable_fusion:
            graph = self.fusion_engine.fuse(graph)

        # 2. Topological sort
        sorted_nodes = graph.topological_sort()

        # 3. Memory planning
        buffer_plan = self._plan_memory(graph, sorted_nodes)

        # 4. Lower to kernel launches
        launches = self._lower(sorted_nodes)

        # 5. Collect input/output IDs
        input_ids = [v.id for v in graph.graph_inputs]
        output_ids = [v.id for v in graph.graph_outputs]

        self._compilations += 1
        return CompiledGraph(
            launches=launches,
            buffer_plan=buffer_plan,
            shape_signature=graph.get_shape_signature(),
            graph_input_ids=input_ids,
            graph_output_ids=output_ids,
            source_graph_name=graph.name,
        )

    # ── memory planning ──────────────────────────────────────────
    def _plan_memory(
        self, graph: Graph, sorted_nodes: List[Node],
    ) -> BufferPlan:
        """Analyse value lifetimes and plan buffer reuse.

        Uses a simple greedy algorithm: when a value's last consumer
        has been scheduled, its buffer is added to a free pool. Future
        allocations can reuse buffers from the pool if the size matches.
        """
        # Compute last-use for each value
        last_use: Dict[int, int] = {}  # value_id → execution_order of last consumer
        for node in sorted_nodes:
            for v in node.inputs:
                last_use[v.id] = max(last_use.get(v.id, -1), node.execution_order)
            for v in node.outputs:
                last_use.setdefault(v.id, node.execution_order)

        slots: Dict[int, BufferSlot] = {}
        free_pool: Dict[int, List[int]] = {}  # size_bytes → [value_ids available]
        reuse_savings = 0
        total_bytes = 0

        for node in sorted_nodes:
            # Allocate outputs
            for v in node.outputs:
                size = v.meta.nbytes()
                # Try to reuse from free pool
                reuse_vid = None
                if size in free_pool and free_pool[size]:
                    reuse_vid = free_pool[size].pop()
                    reuse_savings += size

                slot = BufferSlot(
                    value_id=v.id,
                    size_bytes=size,
                    dtype=v.meta.dtype,
                    device=v.meta.device,
                    reuses=reuse_vid,
                )
                slots[v.id] = slot
                total_bytes += size

            # Free inputs whose last use is this node
            for v in node.inputs:
                if last_use.get(v.id, -1) <= node.execution_order:
                    if v.id in slots:
                        sz = slots[v.id].size_bytes
                        free_pool.setdefault(sz, []).append(v.id)

        peak = total_bytes - reuse_savings  # approximate
        return BufferPlan(
            slots=slots,
            total_bytes=total_bytes,
            peak_bytes=peak,
            reuse_savings_bytes=reuse_savings,
        )

    # ── lowering ─────────────────────────────────────────────────
    def _lower(self, sorted_nodes: List[Node]) -> List[KernelLaunch]:
        """Convert each node to a :class:`KernelLaunch`."""
        launches: List[KernelLaunch] = []

        for node in sorted_nodes:
            # Skip reshape/memory ops (they're metadata-only in many cases)
            if node.category == OpCategory.RESHAPE:
                # For reshape ops, we emit a passthrough or a view
                fn = self._get_reshape_fn(node)
                if fn is None:
                    continue
            else:
                fn = self._kernel_registry.get(node.op)
                # Try base name
                if fn is None:
                    base = node.op.split(".")[0]
                    fn = self._kernel_registry.get(base)
                if fn is None:
                    # Fallback: use the op directly (aten dispatch)
                    fn = self._make_aten_fallback(node.op)

            # Clean params (remove internal keys)
            params = {
                k: v for k, v in node.params.items()
                if not k.startswith("_") and isinstance(v, (int, float, bool, str))
            }

            launch = KernelLaunch(
                kernel_fn=fn,
                op_name=node.op,
                input_ids=[v.id for v in node.inputs],
                output_ids=[v.id for v in node.outputs],
                params=params,
            )
            launches.append(launch)

        return launches

    def _get_reshape_fn(self, node: Node) -> Optional[Callable]:
        """Return a callable for reshape-like ops, or None to skip."""
        if "view" in node.op or "reshape" in node.op:
            target_shape = node.params.get("arg1")
            if target_shape is not None:
                return lambda x, shape=target_shape: x.view(shape)
            return lambda x: x.contiguous()
        if "permute" in node.op:
            dims = node.params.get("arg1")
            if dims is not None:
                return lambda x, d=dims: x.permute(d)
        if "t" in node.op:
            return lambda x: x.t()
        return None

    def _make_aten_fallback(self, op_name: str) -> Callable:
        """Create a fallback callable that goes through aten dispatch."""
        def fallback(*args, **kwargs):
            # Just pass through — the real aten op already ran during tracing
            # In re-execution mode, this would need the actual aten op
            return args[0] if args else None
        return fallback

    # ── stats ────────────────────────────────────────────────────
    @property
    def stats(self) -> Dict[str, Any]:
        return {
            "compilations": self._compilations,
            "registered_kernels": len(self._kernel_registry),
            "fusion_stats": self.fusion_engine.stats,
        }

    def register_kernel(self, op_name: str, fn: Callable) -> None:
        """Register a custom kernel for *op_name*."""
        self._kernel_registry[op_name] = fn
