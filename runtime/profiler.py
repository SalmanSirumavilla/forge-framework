"""
runtime.profiler  —  Runtime Profiler
======================================

Event-based profiler that measures per-kernel execution time, tracks
memory usage over time, and exports Chrome-compatible trace JSON.

Uses CUDA events for accurate GPU timing when available, falling back
to wall-clock time on CPU-only machines.

Usage::

    profiler = RuntimeProfiler()
    profiler.start()

    with profiler.measure("matmul"):
        out = torch.ops.custom_ops.matmul(A, B)

    profiler.stop()
    print(profiler.summary())
    profiler.export_chrome_trace("trace.json")
"""

from __future__ import annotations

import json
import time
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import torch


# ─────────────────────────────────────────────────────────────────
#  Per-op statistics
# ─────────────────────────────────────────────────────────────────
@dataclass
class OpStats:
    """Accumulated statistics for a single op type."""
    count:        int   = 0
    total_us:     float = 0.0   # microseconds on GPU
    min_us:       float = float("inf")
    max_us:       float = 0.0
    total_bytes_in:  int = 0
    total_bytes_out: int = 0

    @property
    def avg_us(self) -> float:
        return self.total_us / max(1, self.count)

    def record(self, elapsed_us: float, bytes_in: int = 0, bytes_out: int = 0):
        self.count += 1
        self.total_us += elapsed_us
        self.min_us = min(self.min_us, elapsed_us)
        self.max_us = max(self.max_us, elapsed_us)
        self.total_bytes_in += bytes_in
        self.total_bytes_out += bytes_out


# ─────────────────────────────────────────────────────────────────
#  Timeline event
# ─────────────────────────────────────────────────────────────────
@dataclass
class TimelineEvent:
    """One event in the profiler timeline."""
    name:      str
    category:  str
    start_us:  float     # from profiler epoch
    dur_us:    float
    metadata:  Dict[str, Any] = field(default_factory=dict)


# ─────────────────────────────────────────────────────────────────
#  Memory snapshot
# ─────────────────────────────────────────────────────────────────
@dataclass
class MemorySnapshot:
    """Point-in-time GPU memory snapshot."""
    timestamp_us: float
    allocated_mb: float
    reserved_mb:  float
    peak_mb:      float


# ─────────────────────────────────────────────────────────────────
#  RuntimeProfiler
# ─────────────────────────────────────────────────────────────────
class RuntimeProfiler:
    """Runtime profiler with timing, memory, and trace export.

    Uses CUDA events for GPU timing when available, wall-clock otherwise.

    Parameters
    ----------
    warmup_steps : int
        Number of ``mark_step`` calls to skip before recording.
    record_memory : bool
        Whether to take GPU memory snapshots (no-op on CPU).
    """

    def __init__(
        self,
        warmup_steps: int = 0,
        record_memory: bool = True,
    ):
        self._warmup = warmup_steps
        self._record_memory = record_memory
        self._op_stats: Dict[str, OpStats] = defaultdict(OpStats)
        self._timeline: List[TimelineEvent] = []
        self._memory_snapshots: List[MemorySnapshot] = []
        self._active: bool  = False
        self._step: int     = 0
        self._epoch_us: float = 0.0  # reference timestamp
        self._has_cuda: bool = torch.cuda.is_available()

    # ── lifecycle ────────────────────────────────────────────────
    def start(self) -> None:
        self._active = True
        self._epoch_us = time.perf_counter() * 1e6
        if self._has_cuda:
            torch.cuda.synchronize()

    def stop(self) -> None:
        if self._has_cuda:
            torch.cuda.synchronize()
        self._active = False

    def step(self) -> None:
        """Advance the step counter (for warmup tracking)."""
        self._step += 1
        if self._record_memory and self._active and self._step > self._warmup:
            self._take_memory_snapshot()

    def reset(self) -> None:
        self._op_stats.clear()
        self._timeline.clear()
        self._memory_snapshots.clear()
        self._step = 0

    # ── recording ────────────────────────────────────────────────
    @contextmanager
    def measure(self, op_name: str, category: str = "kernel"):
        """Context manager to time a GPU kernel.

        Uses CUDA events for accurate GPU timing when available,
        falling back to wall-clock time on CPU.
        """
        if not self._active or self._step < self._warmup:
            yield
            return

        if self._has_cuda and torch.cuda.is_available():
            start_event = torch.cuda.Event(enable_timing=True)
            end_event = torch.cuda.Event(enable_timing=True)
            start_event.record()
            wall_start = time.perf_counter()
            yield
            end_event.record()
            torch.cuda.synchronize()
            elapsed_us = start_event.elapsed_time(end_event) * 1000  # ms → µs
            wall_start_us = wall_start * 1e6 - self._epoch_us
        else:
            wall_start = time.perf_counter()
            yield
            wall_end = time.perf_counter()
            elapsed_us = (wall_end - wall_start) * 1e6
            wall_start_us = wall_start * 1e6 - self._epoch_us

        self._op_stats[op_name].record(elapsed_us)
        self._timeline.append(TimelineEvent(
            name=op_name, category=category,
            start_us=wall_start_us, dur_us=elapsed_us,
        ))

    def record_op(
        self,
        op_name: str,
        elapsed_us: float,
        category: str = "kernel",
        bytes_in: int = 0,
        bytes_out: int = 0,
    ) -> None:
        """Manually record an op execution."""
        if not self._active or self._step < self._warmup:
            return
        self._op_stats[op_name].record(elapsed_us, bytes_in, bytes_out)
        self._timeline.append(TimelineEvent(
            name=op_name, category=category,
            start_us=time.perf_counter() * 1e6 - self._epoch_us,
            dur_us=elapsed_us,
        ))

    # ── memory ───────────────────────────────────────────────────
    def _take_memory_snapshot(self) -> None:
        if not self._has_cuda:
            return
        try:
            alloc = torch.cuda.memory_allocated() / (1 << 20)
            reserved = torch.cuda.memory_reserved() / (1 << 20)
            peak = torch.cuda.max_memory_allocated() / (1 << 20)
            self._memory_snapshots.append(MemorySnapshot(
                timestamp_us=time.perf_counter() * 1e6 - self._epoch_us,
                allocated_mb=alloc,
                reserved_mb=reserved,
                peak_mb=peak,
            ))
        except Exception:
            pass

    # ── reporting ────────────────────────────────────────────────
    def summary(self) -> str:
        """Multi-line summary of all recorded ops."""
        lines = [
            "=" * 70,
            "  Forge Runtime Profiler — Summary",
            "=" * 70,
            f"  Steps recorded: {max(0, self._step - self._warmup)}",
            f"  Timeline events: {len(self._timeline)}",
            "",
        ]
        if self._op_stats:
            lines.append(
                f"  {'Op':<40s} {'Count':>6s} {'Total(ms)':>10s} "
                f"{'Avg(µs)':>10s} {'Min(µs)':>10s} {'Max(µs)':>10s}"
            )
            lines.append("  " + "-" * 88)
            for name, st in sorted(
                self._op_stats.items(), key=lambda x: -x[1].total_us
            ):
                lines.append(
                    f"  {name:<40s} {st.count:>6d} "
                    f"{st.total_us / 1000:>10.2f} "
                    f"{st.avg_us:>10.1f} "
                    f"{st.min_us:>10.1f} "
                    f"{st.max_us:>10.1f}"
                )

        if self._memory_snapshots:
            last = self._memory_snapshots[-1]
            lines.append("")
            lines.append(f"  Memory: alloc={last.allocated_mb:.1f} MiB, "
                         f"reserved={last.reserved_mb:.1f} MiB, "
                         f"peak={last.peak_mb:.1f} MiB")

        lines.append("=" * 70)
        return "\n".join(lines)

    def top_ops(self, n: int = 10) -> List[Tuple[str, OpStats]]:
        """Return the top-*n* ops by total GPU time."""
        return sorted(
            self._op_stats.items(), key=lambda x: -x[1].total_us
        )[:n]

    # ── export ───────────────────────────────────────────────────
    def export_chrome_trace(self, path: str) -> None:
        """Write a Chrome ``about:tracing`` compatible JSON trace.

        Open in ``chrome://tracing`` or https://ui.perfetto.dev/.
        """
        events = []
        for ev in self._timeline:
            events.append({
                "name": ev.name,
                "cat": ev.category,
                "ph": "X",          # complete event
                "ts": ev.start_us,
                "dur": ev.dur_us,
                "pid": 0,
                "tid": 0,
                "args": ev.metadata,
            })
        # Memory counter events
        for snap in self._memory_snapshots:
            events.append({
                "name": "GPU Memory (MiB)",
                "cat": "memory",
                "ph": "C",
                "ts": snap.timestamp_us,
                "pid": 0,
                "tid": 1,
                "args": {
                    "allocated": snap.allocated_mb,
                    "reserved": snap.reserved_mb,
                },
            })
        with open(path, "w") as f:
            json.dump({"traceEvents": events}, f)

    def export_json(self, path: str) -> None:
        """Export stats as structured JSON."""
        data = {
            "steps": self._step,
            "ops": {
                name: {
                    "count": st.count,
                    "total_us": st.total_us,
                    "avg_us": st.avg_us,
                    "min_us": st.min_us,
                    "max_us": st.max_us,
                }
                for name, st in self._op_stats.items()
            },
            "memory_snapshots": [
                {
                    "timestamp_us": s.timestamp_us,
                    "allocated_mb": s.allocated_mb,
                    "reserved_mb": s.reserved_mb,
                    "peak_mb": s.peak_mb,
                }
                for s in self._memory_snapshots
            ],
        }
        with open(path, "w") as f:
            json.dump(data, f, indent=2)

    def __repr__(self) -> str:
        return (
            f"RuntimeProfiler(active={self._active}, "
            f"ops={len(self._op_stats)}, events={len(self._timeline)})"
        )
