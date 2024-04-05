"""
forge.py — Forge: A From-Scratch Runtime for PyTorch
═════════════════════════════════════════════════════

User-facing API that wraps the full runtime stack (lazy execution,
graph compiler, op fusion, memory pool, profiler, distributed,
mixed-precision) into a clean, unified interface.

Works on **both CUDA (NVIDIA GPUs) and CPU-only machines** — every
subsystem auto-detects the available hardware and falls back gracefully.

Quick start
───────────
    import torch, custom_ops_lib
    from forge import forge

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model  = MyModel().to(device)
    model  = forge.prepare_model(model)

    with forge.lazy_mode() as executor:
        for batch in dataloader:
            out  = model(batch.to(device))
            loss = criterion(out, labels)
            loss.backward()
            optimizer.step()
            forge.mark_step()          # triggers compile + execute

    forge.profiler.summary()
"""

from __future__ import annotations

import os
import sys
import time
import contextlib
from typing import Optional, Dict, Any, List, Union
from dataclasses import dataclass, field

import torch
import torch.nn as nn

# ── runtime imports ─────────────────────────────────────────────
from runtime import (
    RuntimeConfig,
    Graph, Node, Value, TensorMeta, OpCategory,
    OpTracer,
    FusionEngine, FusionPattern, BUILTIN_PATTERNS,
    GraphCompiler, CompiledGraph,
    LazyExecutor, lazy_mode as _lazy_mode_ctx, mark_step as _mark_step,
    CUDAMemoryPool,
    RuntimeProfiler,
    NCCLCommunicator, TensorParallelLinear, PipelineStage, GradientSynchronizer,
    MixedPrecisionEngine, DynamicLossScaler,
)


# ====================================================================
#  ForgeEngine — the single entry-point object
# ====================================================================
class ForgeEngine:
    """Top-level Forge runtime object — the single entry-point for all acceleration.

    Auto-detects CUDA and falls back to CPU-only execution."""

    def __init__(self, config: Optional[RuntimeConfig] = None):
        self.config = config or RuntimeConfig.from_env()
        self._executor: Optional[LazyExecutor] = None
        self._profiler: Optional[RuntimeProfiler] = None
        self._memory_pool: Optional[CUDAMemoryPool] = None
        self._mixed_precision: Optional[MixedPrecisionEngine] = None
        self._grad_sync: Optional[GradientSynchronizer] = None
        self._enabled = False

        # Eagerly create subsystems that are always-on
        if self.config.profiler_enabled:
            self._profiler = RuntimeProfiler()
        if self.config.memory_pool_enabled and torch.cuda.is_available():
            self._memory_pool = CUDAMemoryPool()

    # ── properties ──────────────────────────────────────────────
    @property
    def profiler(self) -> Optional[RuntimeProfiler]:
        return self._profiler

    @property
    def memory_pool(self) -> Optional[CUDAMemoryPool]:
        return self._memory_pool

    @property
    def executor(self) -> Optional[LazyExecutor]:
        return self._executor

    @property
    def is_enabled(self) -> bool:
        return self._enabled

    # ── model preparation ──────────────────────────────────────
    def prepare_model(
        self,
        model: nn.Module,
        *,
        mixed_precision: Optional[str] = None,
        tensor_parallel: bool = False,
        gradient_sync: bool = False,
    ) -> nn.Module:
        """Prepare a model for optimised execution.

        • Moves parameters to CUDA (if not already)
        • Optionally casts to mixed precision (fp16 / bf16)
        • Optionally enables tensor-parallel linear layers
        • Optionally sets up gradient synchronisation for DDP

        Returns the (possibly wrapped) model.
        """
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # 1. Move to device
        model = model.to(device)

        # 2. Mixed precision
        mp = mixed_precision or self.config.mixed_precision
        if mp and mp != "none":
            dtype_map = {"fp16": torch.float16, "bf16": torch.bfloat16}
            target = dtype_map.get(mp)
            if target is None:
                raise ValueError(f"Unsupported mixed-precision mode: {mp}")
            self._mixed_precision = MixedPrecisionEngine(self.config)
            self._mixed_precision.cast_model(model, target)
            print(f"[forge] Mixed precision: {mp}")

        # 3. Gradient synchronisation
        if gradient_sync and self.config.tensor_parallel_size > 1:
            try:
                comm = NCCLCommunicator()
                self._grad_sync = GradientSynchronizer(
                    model, comm,
                    bucket_size_mb=self.config.gradient_bucket_mb,
                )
                print("[forge] Gradient sync enabled")
            except Exception as e:
                print(f"[forge] Could not set up gradient sync: {e}")

        print(f"[forge] Model prepared on {device}")
        return model

    # ── lazy execution ─────────────────────────────────────────
    def enable(self):
        """Enable lazy-mode execution globally."""
        if self._enabled:
            return
        self._executor = LazyExecutor(self.config)
        self._executor.enable()
        self._enabled = True
        print("[forge] Lazy mode ENABLED")

    def disable(self):
        """Disable lazy mode and flush pending graph."""
        if not self._enabled:
            return
        if self._executor is not None:
            self._executor.disable()
        self._executor = None
        self._enabled = False
        print("[forge] Lazy mode DISABLED")

    def lazy_mode(self, config: Optional[RuntimeConfig] = None):
        """Context manager for scoped lazy execution.

        Usage::

            with forge.lazy_mode() as executor:
                out = model(x)
                forge.mark_step()
        """
        return _lazy_mode_ctx(config or self.config)

    @staticmethod
    def mark_step():
        """Trigger compilation and execution of the pending graph."""
        _mark_step()

    # ── memory management ──────────────────────────────────────
    def allocate(self, size: int, dtype: torch.dtype = torch.float32,
                 device: Optional[str] = None) -> torch.Tensor:
        """Allocate a tensor from the custom memory pool.

        *device* defaults to ``"cuda"`` when a GPU is available, else ``"cpu"``.
        """
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if self._memory_pool is not None:
            return self._memory_pool.allocate(size, dtype)
        return torch.empty(size, dtype=dtype, device=device)

    def free(self, tensor: torch.Tensor):
        """Return a tensor to the memory pool."""
        if self._memory_pool is not None:
            self._memory_pool.free(tensor)

    def defragment(self):
        """Release cached memory back to the allocator."""
        if self._memory_pool is not None:
            self._memory_pool.defragment()

    # ── profiling ──────────────────────────────────────────────
    def start_profiling(self):
        """Start the kernel profiler."""
        if self._profiler is None:
            self._profiler = RuntimeProfiler()
        self._profiler.start()
        print("[forge] Profiler started")

    def stop_profiling(self, export_path: Optional[str] = None):
        """Stop profiling and optionally export traces."""
        if self._profiler is None:
            return
        self._profiler.stop()
        if export_path:
            self._profiler.export_chrome_trace(export_path)
            print(f"[forge] Chrome trace exported to {export_path}")

    # ── distributed helpers ────────────────────────────────────
    def init_distributed(self, backend: Optional[str] = None):
        """Initialise torch.distributed if not already initialised.

        *backend* defaults to ``"nccl"`` when CUDA is available, else ``"gloo"``.
        """
        if torch.distributed.is_initialized():
            return
        if backend is None:
            backend = "nccl" if torch.cuda.is_available() else "gloo"
        torch.distributed.init_process_group(backend=backend)
        print(f"[forge] Distributed init: rank={torch.distributed.get_rank()}, "
              f"world={torch.distributed.get_world_size()}")

    def synchronize_gradients(self):
        """All-reduce gradients across workers (call after backward)."""
        if self._grad_sync is not None:
            self._grad_sync.synchronize()

    # ── mixed-precision helpers ────────────────────────────────
    def autocast(self):
        """Return an autocast context manager."""
        if self._mixed_precision is not None:
            return self._mixed_precision.autocast()
        return contextlib.nullcontext()

    def backward_step(self, loss: torch.Tensor, optimizer: torch.optim.Optimizer,
                      max_grad_norm: float = 1.0):
        """Mixed-precision backward: scale → backward → unscale → clip → step."""
        if self._mixed_precision is not None:
            self._mixed_precision.backward_step(loss, optimizer, max_grad_norm)
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for group in optimizer.param_groups for p in group["params"]],
                max_grad_norm)
            optimizer.step()

    # ── status / diagnostics ───────────────────────────────────
    def status(self) -> Dict[str, Any]:
        """Return a summary dict of the runtime state."""
        info: Dict[str, Any] = {
            "lazy_mode_enabled": self._enabled,
            "config": {
                "lazy_mode": self.config.lazy_mode,
                "enable_fusion": self.config.enable_fusion,
                "mixed_precision": self.config.mixed_precision,
                "profiler_enabled": self.config.profiler_enabled,
                "memory_pool_enabled": self.config.memory_pool_enabled,
            },
        }
        if self._executor is not None:
            info["executor"] = self._executor.stats()
        if self._memory_pool is not None:
            info["memory_pool"] = self._memory_pool.summary()
        if self._profiler is not None:
            info["profiler_ops_recorded"] = len(self._profiler._op_stats)
        return info

    def __repr__(self) -> str:
        return (f"ForgeEngine(lazy={self._enabled}, "
                f"fusion={self.config.enable_fusion}, "
                f"mp={self.config.mixed_precision})")


# ====================================================================
#  Module-level singleton & convenience functions
# ====================================================================
forge = ForgeEngine()


def enable_lazy_mode(config: Optional[RuntimeConfig] = None):
    """Enable global lazy mode (convenience wrapper)."""
    global forge
    if config is not None:
        forge = ForgeEngine(config)
    forge.enable()


def disable_lazy_mode():
    """Disable global lazy mode."""
    forge.disable()


def mark_step():
    """Trigger graph compilation + execution (convenience wrapper)."""
    forge.mark_step()


def prepare_model(model: nn.Module, **kwargs) -> nn.Module:
    """Prepare a model for the Forge runtime (convenience wrapper)."""
    return forge.prepare_model(model, **kwargs)
