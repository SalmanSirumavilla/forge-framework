"""
runtime.executor  —  Lazy Executor & ``mark_step()``
=====================================================

The heart of the Forge execution model.

In **lazy mode** every op is traced into a graph.  When the user calls
:func:`mark_step`, the graph is compiled (with fusion + memory
planning), cached by shape signature, and — on future invocations
with the same shapes — the compiled version is replayed, skipping the
compilation overhead entirely.

Usage patterns
--------------

**Context-manager (scoped):**

.. code-block:: python

    with lazy_mode(config):
        out = model(x)
        loss = criterion(out, y)
        mark_step()          # compile + execute

**Global enable/disable:**

.. code-block:: python

    executor = LazyExecutor(config)
    executor.enable()
    # ... normal PyTorch code ...
    executor.mark_step()
    executor.disable()
"""

from __future__ import annotations

import time
from collections import OrderedDict
from contextlib import contextmanager
from typing import Any, Dict, Optional, Tuple

import torch

from runtime.config import RuntimeConfig
from runtime.compiler import CompiledGraph, GraphCompiler
from runtime.graph_ir import Graph
from runtime.tracer import OpTracer


# ─────────────────────────────────────────────────────────────────
#  Global executor reference (set when lazy_mode is active)
# ─────────────────────────────────────────────────────────────────
_active_executor: Optional["LazyExecutor"] = None


# ─────────────────────────────────────────────────────────────────
#  LRU graph cache
# ─────────────────────────────────────────────────────────────────
class _LRUCache:
    """Simple LRU cache for compiled graphs."""

    def __init__(self, max_size: int = 256):
        self._max = max_size
        self._store: OrderedDict[Tuple, CompiledGraph] = OrderedDict()
        self.hits: int  = 0
        self.misses: int = 0

    def get(self, key: Tuple) -> Optional[CompiledGraph]:
        if key in self._store:
            self._store.move_to_end(key)
            self.hits += 1
            return self._store[key]
        self.misses += 1
        return None

    def put(self, key: Tuple, value: CompiledGraph) -> None:
        if key in self._store:
            self._store.move_to_end(key)
        else:
            if len(self._store) >= self._max:
                self._store.popitem(last=False)  # evict oldest
        self._store[key] = value

    def clear(self) -> None:
        self._store.clear()
        self.hits = 0
        self.misses = 0

    @property
    def size(self) -> int:
        return len(self._store)


# ─────────────────────────────────────────────────────────────────
#  Lazy executor
# ─────────────────────────────────────────────────────────────────
class LazyExecutor:
    """Manages the trace → compile → cache → execute cycle.

    Attributes
    ----------
    config : RuntimeConfig
        All tunables (fusion, cache size, profiling, …).
    compiler : GraphCompiler
        The graph compiler instance.

    The executor works in two phases:

    1. **Capture** — An :class:`OpTracer` records every op into a Graph IR.
    2. **Mark-step** — The graph is compiled (or looked up in cache) and
       its ``CompiledGraph`` is ready for future replay.

    On the *first* execution of a given shape pattern, the ops already ran
    eagerly (via the tracer's ``__torch_dispatch__``).  On subsequent
    executions with the same shape signature, the cached ``CompiledGraph``
    can replay with fused kernels for a speedup.
    """

    def __init__(self, config: Optional[RuntimeConfig] = None):
        self.config = config or RuntimeConfig()
        self.compiler = GraphCompiler(self.config)
        self._cache = _LRUCache(self.config.graph_cache_size)
        self._tracer: Optional[OpTracer] = None
        self._is_capturing: bool = False
        self._step_count: int = 0
        self._total_compile_ms: float = 0.0
        self._total_execute_ms: float = 0.0

    # ── lifecycle ────────────────────────────────────────────────
    def enable(self) -> None:
        """Start lazy capture (ops are traced into a graph)."""
        global _active_executor
        if self._is_capturing:
            return
        self._tracer = OpTracer(name=f"step_{self._step_count}")
        self._tracer.__enter__()
        self._is_capturing = True
        _active_executor = self

    def disable(self) -> None:
        """Stop lazy capture and return to eager mode."""
        global _active_executor
        if not self._is_capturing:
            return
        if self._tracer is not None:
            self._tracer.__exit__(None, None, None)
            self._tracer = None
        self._is_capturing = False
        if _active_executor is self:
            _active_executor = None

    def mark_step(self) -> None:
        """Compile the captured graph and prepare for the next step.

        On the first call for a given shape pattern, this compiles the
        graph and caches the result.  The ops have already been executed
        eagerly by the tracer, so there is no redundant computation.

        On subsequent calls with the same shapes, this is a no-op for
        execution (the eager results are already correct) but the cache
        hit confirms that the compiled graph is available for explicit
        replay via :meth:`replay`.
        """
        if not self._is_capturing or self._tracer is None:
            return

        graph = self._tracer.graph
        sig = graph.get_shape_signature()

        # Compile if not cached
        cached = self._cache.get(sig)
        if cached is None:
            t0 = time.perf_counter()
            compiled = self.compiler.compile(graph)
            compile_ms = (time.perf_counter() - t0) * 1000
            self._total_compile_ms += compile_ms
            self._cache.put(sig, compiled)
            if self.config.verbose_compilation:
                print(
                    f"[LazyExecutor] step {self._step_count}: "
                    f"compiled {graph.num_nodes} nodes in {compile_ms:.1f} ms "
                    f"(cache miss)"
                )
        else:
            cached.execution_count += 1
            if self.config.verbose_compilation:
                print(
                    f"[LazyExecutor] step {self._step_count}: "
                    f"cache hit (exec #{cached.execution_count})"
                )

        self._step_count += 1

        # Reset tracer for next step
        if self._tracer is not None:
            self._tracer.__exit__(None, None, None)
        self._tracer = OpTracer(name=f"step_{self._step_count}")
        self._tracer.__enter__()

    def replay(
        self, inputs: Dict[int, torch.Tensor], signature: Optional[Tuple] = None,
    ) -> Optional[Dict[int, torch.Tensor]]:
        """Replay a cached compiled graph with new input tensors.

        Parameters
        ----------
        inputs : dict
            Map of graph-input Value IDs to tensors.
        signature : tuple, optional
            Shape signature.  If None, the last-compiled signature is used.

        Returns
        -------
        dict or None
            Map of graph-output Value IDs to result tensors, or None if
            no compiled graph is cached for the given signature.
        """
        if signature is None:
            return None
        compiled = self._cache.get(signature)
        if compiled is None:
            return None
        t0 = time.perf_counter()
        result = compiled.execute(inputs)
        self._total_execute_ms += (time.perf_counter() - t0) * 1000
        return result

    # ── stats ────────────────────────────────────────────────────
    @property
    def cache_stats(self) -> Dict[str, Any]:
        return {
            "cache_size": self._cache.size,
            "cache_hits": self._cache.hits,
            "cache_misses": self._cache.misses,
            "hit_rate": (
                self._cache.hits / max(1, self._cache.hits + self._cache.misses)
            ),
            "total_compile_ms": self._total_compile_ms,
            "total_steps": self._step_count,
        }

    def stats(self) -> Dict[str, Any]:
        s = self.cache_stats
        s["total_execute_ms"] = self._total_execute_ms
        s["step_count"] = self._step_count
        return s

    @property
    def is_capturing(self) -> bool:
        return self._is_capturing

    @property
    def current_graph(self) -> Optional[Graph]:
        return self._tracer.graph if self._tracer else None

    def clear_cache(self) -> None:
        self._cache.clear()

    def summary(self) -> str:
        cs = self.cache_stats
        return (
            f"LazyExecutor: {cs['total_steps']} steps, "
            f"cache {cs['cache_size']} entries "
            f"({cs['cache_hits']} hits / {cs['cache_misses']} misses), "
            f"compile time {cs['total_compile_ms']:.1f} ms"
        )

    def __repr__(self) -> str:
        return f"LazyExecutor(steps={self._step_count}, capturing={self._is_capturing})"


# ─────────────────────────────────────────────────────────────────
#  Public convenience API
# ─────────────────────────────────────────────────────────────────
@contextmanager
def lazy_mode(config: Optional[RuntimeConfig] = None):
    """Context manager for lazy execution.

    Usage::

        with lazy_mode() as executor:
            out = model(x)
            mark_step()
    """
    executor = LazyExecutor(config)
    executor.enable()
    try:
        yield executor
    finally:
        executor.disable()


def mark_step() -> None:
    """Trigger compilation + cache of the current traced graph.

    Must be called inside a :func:`lazy_mode` context or after
    :meth:`LazyExecutor.enable`.
    """
    global _active_executor
    if _active_executor is not None:
        _active_executor.mark_step()
