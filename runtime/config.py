"""
runtime.config  —  Runtime Configuration
=========================================

Central dataclass holding every knob for the Forge runtime suite:
lazy execution, fusion, memory pool, profiling, mixed precision,
distributed training, and graph compilation.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class RuntimeConfig:
    """Master configuration for the Forge runtime suite.

    All booleans can be overridden via environment variables of the form
    ``FORGE_<UPPER_FIELD_NAME>``.  For example::

        FORGE_LAZY_MODE=1 python train.py

    sets ``lazy_mode = True`` regardless of the constructor default.
    """

    # ── Lazy / graph execution ──────────────────────────────────
    lazy_mode: bool = True
    """Enable lazy execution (ops recorded, executed on ``mark_step()``)."""

    eager_fallback: bool = True
    """If True, fall back to eager for ops the tracer cannot capture."""

    # ── Fusion ──────────────────────────────────────────────────
    enable_fusion: bool = True
    """Run fusion passes during graph compilation."""

    fusion_min_nodes: int = 2
    """Minimum subgraph size worth fusing (skip single-op "fusions")."""

    max_fusion_depth: int = 8
    """Maximum number of ops that can be folded into one fused node."""

    # ── Graph compiler / cache ──────────────────────────────────
    graph_cache_size: int = 256
    """Max number of compiled graphs to cache (LRU eviction)."""

    compile_threads: int = 4
    """Threads to use inside the compiler (memory planning etc.)."""

    recompile_on_shape_change: bool = True
    """Re-compile when a new tensor shape is encountered."""

    # ── Memory pool ─────────────────────────────────────────────
    memory_pool_enabled: bool = True
    """Use the custom caching allocator instead of PyTorch's default."""

    memory_pool_initial_mb: int = 256
    """Initial pool size in MiB."""

    memory_pool_growth_factor: float = 2.0
    """Factor by which the pool grows when exhausted."""

    memory_pool_max_mb: int = 0
    """Hard cap (0 = unlimited, use all available device memory)."""

    # ── Profiler ────────────────────────────────────────────────
    profiler_enabled: bool = False
    """Collect per-kernel timing and memory snapshots."""

    profiler_trace_file: str = "runtime_trace.json"
    """Chrome-trace output path."""

    profiler_warmup_steps: int = 2
    """Steps to skip before recording (avoids compilation noise)."""

    # ── Mixed precision ─────────────────────────────────────────
    mixed_precision: str = "none"
    """One of ``"none"``, ``"fp16"``, ``"bf16"``, ``"fp8"``."""

    loss_scale_init: float = 2.0 ** 16
    """Initial loss scale for dynamic loss scaling (FP16 training)."""

    loss_scale_growth_interval: int = 2000
    """Steps between loss-scale growth attempts."""

    loss_scale_backoff: float = 0.5
    """Multiply scale by this on overflow."""

    # ── Distributed ─────────────────────────────────────────────
    distributed_backend: str = "auto"
    """Collective-communication backend: ``"nccl"`` (GPU), ``"gloo"`` (CPU), or ``"auto"``."""

    tensor_parallel_size: int = 1
    """Number of devices for tensor parallelism (1 = disabled)."""

    pipeline_parallel_size: int = 1
    """Number of devices for pipeline parallelism (1 = disabled)."""

    gradient_bucket_mb: float = 25.0
    """Bucket size for gradient all-reduce (MiB)."""

    # ── Logging ─────────────────────────────────────────────────
    log_level: str = "INFO"
    """Python logging level: DEBUG, INFO, WARNING, ERROR."""

    verbose_compilation: bool = False
    """Print compiler passes and fusion decisions."""

    # ── internal ────────────────────────────────────────────────
    _env_prefix: str = field(default="FORGE_", repr=False)

    # ────────────────────────────────────────────────────────────
    #  Constructors
    # ────────────────────────────────────────────────────────────
    @classmethod
    def from_env(cls) -> "RuntimeConfig":
        """Create a config populated from environment variables.

        Boolean fields are set if the env var is ``"1"`` / ``"true"`` (case-insensitive).
        Numeric fields are parsed with ``int()`` or ``float()``.
        String fields are taken as-is.
        """
        cfg = cls()
        prefix = cfg._env_prefix
        for fld in cfg.__dataclass_fields__:
            if fld.startswith("_"):
                continue
            env_key = prefix + fld.upper()
            env_val = os.environ.get(env_key)
            if env_val is None:
                continue
            current = getattr(cfg, fld)
            if isinstance(current, bool):
                setattr(cfg, fld, env_val.lower() in ("1", "true", "yes"))
            elif isinstance(current, int):
                setattr(cfg, fld, int(env_val))
            elif isinstance(current, float):
                setattr(cfg, fld, float(env_val))
            else:
                setattr(cfg, fld, env_val)
        return cfg

    @classmethod
    def fast_inference(cls) -> "RuntimeConfig":
        """Preset tuned for fast inference (no profiling, FP16, fusion ON)."""
        return cls(
            lazy_mode=True,
            enable_fusion=True,
            profiler_enabled=False,
            mixed_precision="fp16",
            memory_pool_enabled=True,
        )

    @classmethod
    def debug(cls) -> "RuntimeConfig":
        """Preset for debugging (eager mode, profiling ON, no fusion)."""
        return cls(
            lazy_mode=False,
            enable_fusion=False,
            profiler_enabled=True,
            verbose_compilation=True,
            log_level="DEBUG",
        )

    @classmethod
    def training(cls, world_size: int = 1) -> "RuntimeConfig":
        """Preset for distributed training."""
        return cls(
            lazy_mode=True,
            enable_fusion=True,
            mixed_precision="bf16",
            profiler_enabled=False,
            tensor_parallel_size=world_size,
            memory_pool_enabled=True,
        )

    # ────────────────────────────────────────────────────────────
    def summary(self) -> str:
        """Human-readable one-line summary."""
        parts = []
        parts.append(f"lazy={'ON' if self.lazy_mode else 'OFF'}")
        parts.append(f"fusion={'ON' if self.enable_fusion else 'OFF'}")
        parts.append(f"precision={self.mixed_precision}")
        parts.append(f"pool={'ON' if self.memory_pool_enabled else 'OFF'}")
        parts.append(f"profiler={'ON' if self.profiler_enabled else 'OFF'}")
        if self.tensor_parallel_size > 1:
            parts.append(f"TP={self.tensor_parallel_size}")
        if self.pipeline_parallel_size > 1:
            parts.append(f"PP={self.pipeline_parallel_size}")
        return "RuntimeConfig(" + ", ".join(parts) + ")"
