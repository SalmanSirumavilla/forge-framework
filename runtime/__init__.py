"""
runtime  —  Forge Runtime Suite
=================================

A complete from-scratch runtime for accelerated LLM inference and training.
Auto-detects hardware: uses NVIDIA GPUs when available, falls back
gracefully to CPU-only execution.

Components
----------
- **Graph IR**          : Intermediate representation for captured compute graphs
- **Op Tracer**         : ``TorchDispatchMode``-based op capture into Graph IR
- **Fusion Engine**     : Pattern-matching op fusion (matmul+relu, residual+norm, …)
- **Graph Compiler**    : Full pipeline: trace → fuse → memory-plan → lower → cache
- **Lazy Executor**     : Lazy execution with ``mark_step()``
- **Memory Pool**       : Caching allocator with size classes (CUDA or CPU)
- **Profiler**          : Kernel timing + memory tracking + trace export
- **Distributed**       : Multi-device NCCL/Gloo wrappers + tensor/pipeline parallelism
- **Mixed Precision**   : FP16/BF16 auto-casting + dynamic loss scaling

Quick Start
-----------
::

    import torch, custom_ops_lib
    from runtime import lazy_mode, mark_step

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)
    with lazy_mode():
        for batch in dataloader:
            out = model(batch)
            loss = criterion(out, labels)
            loss.backward()
            optimizer.step()
            mark_step()   # compile + execute captured graph

Or via the bridge::

    from forge import forge
    model = forge.prepare_model(model)
    forge.enable()
"""

from runtime.config import RuntimeConfig
from runtime.graph_ir import Graph, Node, Value, TensorMeta, OpCategory
from runtime.tracer import OpTracer
from runtime.fusion import FusionEngine, FusionPattern, BUILTIN_PATTERNS
from runtime.compiler import GraphCompiler, CompiledGraph
from runtime.executor import LazyExecutor, lazy_mode, mark_step
from runtime.memory_pool import CUDAMemoryPool
from runtime.profiler import RuntimeProfiler
from runtime.distributed import (
    NCCLCommunicator,
    TensorParallelLinear,
    PipelineStage,
    GradientSynchronizer,
)
from runtime.mixed_precision import MixedPrecisionEngine, DynamicLossScaler

__version__ = "1.3.0"

__all__ = [
    # Config
    "RuntimeConfig",
    # Graph IR
    "Graph", "Node", "Value", "TensorMeta", "OpCategory",
    # Tracer
    "OpTracer",
    # Fusion
    "FusionEngine", "FusionPattern", "BUILTIN_PATTERNS",
    # Compiler
    "GraphCompiler", "CompiledGraph",
    # Executor
    "LazyExecutor", "lazy_mode", "mark_step",
    # Memory
    "CUDAMemoryPool",
    # Profiler
    "RuntimeProfiler",
    # Distributed
    "NCCLCommunicator", "TensorParallelLinear",
    "PipelineStage", "GradientSynchronizer",
    # Mixed Precision
    "MixedPrecisionEngine", "DynamicLossScaler",
]
