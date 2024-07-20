"""
runtime.tracer  —  Op Tracer (TorchDispatchMode-based Graph Capture)
====================================================================

Intercepts every PyTorch operation via ``__torch_dispatch__``, executes
it eagerly (to obtain output shapes and real tensors), and simultaneously
records the operation into a :class:`Graph` IR.

This is the first phase of the Forge lazy execution pipeline::

    Trace (this module)  →  Fuse  →  Compile  →  Execute

Usage::

    tracer = OpTracer()
    with tracer:
        out = model(x)
    graph = tracer.graph        # captured Graph IR
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import torch
from torch.utils._pytree import tree_flatten, tree_unflatten

from runtime.graph_ir import Graph, Node, OpCategory, TensorMeta, Value


# ─────────────────────────────────────────────────────────────────
#  Op-name → category mapping
# ─────────────────────────────────────────────────────────────────
_OP_CATEGORY: Dict[str, OpCategory] = {
    # ── aten (stock PyTorch) ───────────────────────────────────
    "aten::mm":                     OpCategory.GEMM,
    "aten::mm.default":             OpCategory.GEMM,
    "aten::addmm":                  OpCategory.GEMM,
    "aten::addmm.default":          OpCategory.GEMM,
    "aten::bmm":                    OpCategory.GEMM,
    "aten::bmm.default":            OpCategory.GEMM,
    "aten::linear":                 OpCategory.GEMM,
    "aten::add.Tensor":             OpCategory.ELEMENTWISE,
    "aten::add_.Tensor":            OpCategory.ELEMENTWISE,
    "aten::mul.Tensor":             OpCategory.ELEMENTWISE,
    "aten::sub.Tensor":             OpCategory.ELEMENTWISE,
    "aten::relu":                   OpCategory.ELEMENTWISE,
    "aten::relu.default":           OpCategory.ELEMENTWISE,
    "aten::relu_":                  OpCategory.ELEMENTWISE,
    "aten::silu":                   OpCategory.ELEMENTWISE,
    "aten::silu.default":           OpCategory.ELEMENTWISE,
    "aten::silu_":                  OpCategory.ELEMENTWISE,
    "aten::gelu":                   OpCategory.ELEMENTWISE,
    "aten::gelu.default":           OpCategory.ELEMENTWISE,
    "aten::sigmoid":                OpCategory.ELEMENTWISE,
    "aten::tanh":                   OpCategory.ELEMENTWISE,
    "aten::_softmax":               OpCategory.REDUCTION,
    "aten::_softmax.default":       OpCategory.REDUCTION,
    "aten::layer_norm":             OpCategory.REDUCTION,
    "aten::native_layer_norm":      OpCategory.REDUCTION,
    "aten::view":                   OpCategory.RESHAPE,
    "aten::view.default":           OpCategory.RESHAPE,
    "aten::reshape":                OpCategory.RESHAPE,
    "aten::permute":                OpCategory.RESHAPE,
    "aten::permute.default":        OpCategory.RESHAPE,
    "aten::transpose.int":          OpCategory.RESHAPE,
    "aten::contiguous":             OpCategory.MEMORY,
    "aten::clone":                  OpCategory.MEMORY,
    "aten::clone.default":          OpCategory.MEMORY,
    "aten::copy_":                  OpCategory.MEMORY,
    "aten::t":                      OpCategory.RESHAPE,
    "aten::t.default":              OpCategory.RESHAPE,
    "aten::expand":                 OpCategory.RESHAPE,
    "aten::slice.Tensor":           OpCategory.RESHAPE,
    # ── custom_ops ─────────────────────────────────────────────
    "custom_ops::matmul":           OpCategory.GEMM,
    "custom_ops::quantized_matmul": OpCategory.GEMM,
    "custom_ops::flash_attention":  OpCategory.CUSTOM,
    "custom_ops::rms_norm":         OpCategory.REDUCTION,
    "custom_ops::rope":             OpCategory.CUSTOM,
    "custom_ops::silu":             OpCategory.ELEMENTWISE,
    "custom_ops::swiglu":           OpCategory.ELEMENTWISE,
    "custom_ops::fused_softmax":    OpCategory.REDUCTION,
    "custom_ops::kv_cache_update":  OpCategory.MEMORY,
    "custom_ops::moe_gate_topk":    OpCategory.CUSTOM,
    "custom_ops::moe_expert_aggregate": OpCategory.CUSTOM,
    # ── fused ops ──────────────────────────────────────────────
    "custom_ops::fused_linear_relu":         OpCategory.FUSED,
    "custom_ops::fused_linear_gelu":         OpCategory.FUSED,
    "custom_ops::fused_residual_rms_norm":   OpCategory.FUSED,
}

# Ops that should NOT be traced (metadata, factory, etc.)
_SKIP_OPS = {
    "aten::empty", "aten::zeros", "aten::ones", "aten::full",
    "aten::empty_like", "aten::zeros_like", "aten::ones_like",
    "aten::detach", "aten::detach.default",
    "aten::is_contiguous", "aten::is_contiguous.default",
    "aten::dim", "aten::size", "aten::stride",
    "aten::to", "aten::to.dtype", "aten::to.device",
    "aten::_to_copy", "aten::_to_copy.default",
}


# ─────────────────────────────────────────────────────────────────
#  Helper: extract op name from torch._ops.OpOverload
# ─────────────────────────────────────────────────────────────────
def _get_op_name(func) -> str:
    """Return a canonical ``namespace::name`` string for *func*."""
    if hasattr(func, "name"):
        name = func.name()
        if callable(name):
            name = name()
        return str(name)
    return str(func)


# ─────────────────────────────────────────────────────────────────
#  OpTracer — TorchDispatchMode subclass
# ─────────────────────────────────────────────────────────────────
class OpTracer(torch.library.Library if False else torch.utils._python_dispatch.TorchDispatchMode):
    """Trace PyTorch ops into a :class:`Graph` IR.

    Operates in **eager-trace** mode: each op is executed normally (producing
    real tensors) AND recorded in the graph.  This avoids the complexity of
    lazy tensors / fake-tensor shape propagation while still capturing a
    complete compute graph for later compilation.

    Parameters
    ----------
    name : str
        Name for the captured graph (useful for debugging / profiling).
    record_shapes_only : bool
        If True, do not bind real tensors to Values (saves memory when you
        only need the graph topology).
    """

    def __init__(self, name: str = "traced", record_shapes_only: bool = False):
        super().__init__()
        self.graph = Graph(name)
        self._tensor_to_value: Dict[int, Value] = {}
        self._enabled: bool   = True
        self._op_count: int   = 0
        self._skip_count: int = 0
        self._record_shapes_only = record_shapes_only

    # ── TorchDispatchMode entry point ────────────────────────────
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}

        # Always execute eagerly first
        result = func(*args, **kwargs)

        if not self._enabled:
            return result

        op_name = _get_op_name(func)

        # Skip factory / metadata ops
        base_name = op_name.split(".")[0] if "." in op_name else op_name
        if base_name in _SKIP_OPS:
            self._skip_count += 1
            return result

        # ── Build input Values ───────────────────────────────────
        flat_args, _ = tree_flatten(args)
        input_values: List[Value] = []
        for a in flat_args:
            if isinstance(a, torch.Tensor):
                v = self._ensure_value(a)
                input_values.append(v)
        for a in (tree_flatten(kwargs)[0] if kwargs else []):
            if isinstance(a, torch.Tensor):
                v = self._ensure_value(a)
                input_values.append(v)

        # ── Build output metas ───────────────────────────────────
        flat_out, out_spec = tree_flatten(result)
        output_metas: List[TensorMeta]   = []
        output_tensors: List[torch.Tensor] = []
        for t in flat_out:
            if isinstance(t, torch.Tensor):
                output_metas.append(TensorMeta.from_tensor(t))
                output_tensors.append(t)

        if not output_metas:
            # Non-tensor output (e.g. scalar) — skip
            self._skip_count += 1
            return result

        # ── Extract non-tensor params ────────────────────────────
        params: Dict[str, Any] = {}
        for i, a in enumerate(flat_args):
            if not isinstance(a, torch.Tensor):
                params[f"arg{i}"] = a
        for k, v in (kwargs.items() if kwargs else []):
            if not isinstance(v, torch.Tensor):
                params[k] = v

        # ── Look up category ────────────────────────────────────
        cat = _OP_CATEGORY.get(op_name) or _OP_CATEGORY.get(base_name, OpCategory.OTHER)

        # ── Add node to graph ────────────────────────────────────
        node = self.graph.add_node(
            op=op_name,
            category=cat,
            inputs=input_values,
            output_metas=output_metas,
            params=params,
        )

        # ── Map output tensors → Values ──────────────────────────
        for t, v in zip(output_tensors, node.outputs):
            self._tensor_to_value[id(t)] = v
            if not self._record_shapes_only:
                v.bind(t)

        self._op_count += 1
        return result

    # ── helpers ──────────────────────────────────────────────────
    def _ensure_value(self, tensor: torch.Tensor) -> Value:
        """Get or create a Value for *tensor*."""
        tid = id(tensor)
        if tid in self._tensor_to_value:
            return self._tensor_to_value[tid]
        # External tensor (graph input)
        meta = TensorMeta.from_tensor(tensor)
        v = self.graph.create_value(meta, is_graph_input=True)
        if not self._record_shapes_only:
            v.bind(tensor)
        self._tensor_to_value[tid] = v
        return v

    # ── control ──────────────────────────────────────────────────
    def pause(self) -> None:
        self._enabled = False

    def resume(self) -> None:
        self._enabled = True

    def reset(self) -> None:
        """Clear the graph and start fresh."""
        self.graph = Graph(self.graph.name)
        self._tensor_to_value.clear()
        self._op_count = 0
        self._skip_count = 0

    # ── stats ────────────────────────────────────────────────────
    def stats(self) -> Dict[str, int]:
        return {
            "ops_traced": self._op_count,
            "ops_skipped": self._skip_count,
            "graph_nodes": self.graph.num_nodes,
            "graph_values": self.graph.num_values,
            "graph_inputs": len(self.graph.graph_inputs),
        }

    @property
    def stats_summary(self) -> Dict[str, int]:
        return self.stats()

    def __repr__(self) -> str:
        return (
            f"OpTracer(ops_traced={self._op_count}, "
            f"graph_nodes={self.graph.num_nodes})"
        )
