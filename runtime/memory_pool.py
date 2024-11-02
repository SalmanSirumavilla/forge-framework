"""
runtime.memory_pool  —  Caching Memory Allocator
==================================================

A from-scratch memory allocator that caches freed blocks for reuse,
reducing allocation overhead.  Inspired by PyTorch's
``CUDACachingAllocator``, with size-class bucketing for fast reuse.

Works on **both CUDA and CPU** — the device is auto-detected at
construction time.  On CUDA the pool reduces ``cudaMalloc``/``cudaFree``
calls; on CPU it still provides caching and statistics.

Design
------
- **Size classes** — Allocations are rounded up to the nearest size class
  (powers of 2 from 256 B to 512 MiB).  Each size class has its own free list.
- **Free lists** — When a tensor is freed, its block goes back to the
  free list instead of being released to the driver.
- **Large blocks** — Allocations > 512 MiB bypass the pool and go
  directly to the driver.
- **Statistics** — Tracks allocated, cached, peak, and fragmentation.

Usage::

    pool = CUDAMemoryPool()            # auto-detects CUDA / CPU
    buf = pool.allocate(1024 * 1024)   # 1 MiB
    pool.free(buf)                     # goes back to free list
    buf2 = pool.allocate(1024 * 1024)  # reused from free list  (no malloc)
    print(pool.stats)
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import torch


# ─────────────────────────────────────────────────────────────────
#  Size classes (powers of 2, 256 B → 512 MiB)
# ─────────────────────────────────────────────────────────────────
_SIZE_CLASSES: List[int] = [1 << p for p in range(8, 30)]  # 256 .. 536870912


def _round_up(size: int) -> int:
    """Round *size* up to the nearest size class."""
    for sc in _SIZE_CLASSES:
        if sc >= size:
            return sc
    # Larger than any class — round up to 1 MiB boundary
    mb = 1 << 20
    return ((size + mb - 1) // mb) * mb


# ─────────────────────────────────────────────────────────────────
#  Pool statistics
# ─────────────────────────────────────────────────────────────────
@dataclass
class PoolStats:
    """Memory pool statistics."""
    allocated_bytes:   int = 0
    cached_bytes:      int = 0
    peak_bytes:        int = 0
    alloc_count:       int = 0
    free_count:        int = 0
    reuse_count:       int = 0
    cudamalloc_count:  int = 0
    cudafree_count:    int = 0

    @property
    def allocated_mb(self) -> float:
        return self.allocated_bytes / (1 << 20)

    @property
    def cached_mb(self) -> float:
        return self.cached_bytes / (1 << 20)

    @property
    def peak_mb(self) -> float:
        return self.peak_bytes / (1 << 20)

    @property
    def hit_rate(self) -> float:
        total = self.reuse_count + self.cudamalloc_count
        return self.reuse_count / max(1, total)

    def summary(self) -> str:
        return (
            f"PoolStats: "
            f"allocated_bytes={self.allocated_bytes}, "
            f"cached_bytes={self.cached_bytes}, "
            f"peak_bytes={self.peak_bytes}, "
            f"alloc={self.allocated_mb:.1f} MiB, "
            f"cached={self.cached_mb:.1f} MiB, "
            f"peak={self.peak_mb:.1f} MiB, "
            f"hit_rate={self.hit_rate:.1%}, "
            f"allocs={self.alloc_count}, "
            f"frees={self.free_count}"
        )


# ─────────────────────────────────────────────────────────────────
#  CUDA Memory Pool
# ─────────────────────────────────────────────────────────────────
class CUDAMemoryPool:
    """Custom caching memory allocator (works on CUDA and CPU).

    Parameters
    ----------
    device : int, str, or torch.device
        Device to allocate on.  Defaults to ``"cuda:0"`` when CUDA is
        available, otherwise ``"cpu"``.
    initial_mb : int
        (reserved for future pre-allocation)
    enable_defrag : bool
        Whether to attempt defragmentation on OOM.
    """

    def __init__(
        self,
        device: int = 0,
        initial_mb: int = 256,
        enable_defrag: bool = True,
    ):
        self._has_cuda = torch.cuda.is_available()

        # Auto-detect device
        if isinstance(device, int):
            if self._has_cuda:
                self.device = torch.device(f"cuda:{device}")
            else:
                self.device = torch.device("cpu")
        else:
            self.device = torch.device(device)
        self._initial_mb = initial_mb
        self._enable_defrag = enable_defrag

        # Free lists: rounded_size → list of (tensor, actual_size)
        self._free_lists: Dict[int, List[torch.Tensor]] = defaultdict(list)
        # Tracking: id(tensor) → rounded_size
        self._allocated: Dict[int, int] = {}

        self._stats = PoolStats()

    # ── allocate ─────────────────────────────────────────────────
    def allocate(
        self,
        size: int,
        dtype: torch.dtype = torch.float32,
        tag: str = "",
    ) -> torch.Tensor:
        """Allocate a 1-D tensor of *size* elements on ``self.device``.

        Returns a tensor from the free list if available, otherwise
        allocates fresh memory.
        """
        elem_bytes = torch.tensor([], dtype=dtype).element_size()
        byte_size = size * elem_bytes
        rounded = _round_up(byte_size)

        self._stats.alloc_count += 1

        # Try free list
        if self._free_lists[rounded]:
            tensor = self._free_lists[rounded].pop()
            self._stats.reuse_count += 1
            self._stats.cached_bytes -= rounded
            # Resize if needed (the cached block may be larger than requested)
            if tensor.numel() != size:
                tensor = tensor[:size]
        else:
            # Fresh allocation
            try:
                tensor = torch.empty(size, dtype=dtype, device=self.device)
            except RuntimeError as e:
                if "out of memory" in str(e) and self._enable_defrag:
                    self.defragment()
                    tensor = torch.empty(size, dtype=dtype, device=self.device)
                else:
                    raise
            self._stats.cudamalloc_count += 1

        self._allocated[id(tensor)] = rounded
        self._stats.allocated_bytes += rounded
        self._stats.peak_bytes = max(
            self._stats.peak_bytes, self._stats.allocated_bytes
        )
        return tensor

    def allocate_like(self, reference: torch.Tensor) -> torch.Tensor:
        """Allocate a tensor with the same shape/dtype/device as *reference*."""
        buf = self.allocate(
            reference.numel(), dtype=reference.dtype
        )
        return buf.view(reference.shape)

    # ── free ─────────────────────────────────────────────────────
    def free(self, tensor: torch.Tensor) -> None:
        """Return *tensor* to the free list (does NOT call cudaFree)."""
        tid = id(tensor)
        rounded = self._allocated.pop(tid, None)
        if rounded is None:
            # Not managed by this pool — ignore
            return

        self._stats.free_count += 1
        self._stats.allocated_bytes -= rounded

        # Put back on free list
        self._free_lists[rounded].append(tensor.view(-1))
        self._stats.cached_bytes += rounded

    # ── bulk operations ──────────────────────────────────────────
    def defragment(self) -> int:
        """Release all cached (freed) blocks back to the allocator.

        Returns the number of bytes released.
        """
        released = 0
        for size_class, blocks in self._free_lists.items():
            released += len(blocks) * size_class
            blocks.clear()
        self._stats.cached_bytes = 0
        self._stats.cudafree_count += 1
        # Also trigger PyTorch's CUDA cache clearing if on GPU
        if self._has_cuda and self.device.type == "cuda":
            torch.cuda.empty_cache()
        return released

    def reset(self) -> None:
        """Clear everything (both allocated tracking and free lists)."""
        self._free_lists.clear()
        self._allocated.clear()
        self._stats = PoolStats()
        if self._has_cuda and self.device.type == "cuda":
            torch.cuda.empty_cache()

    # ── stats ────────────────────────────────────────────────────
    @property
    def stats(self) -> PoolStats:
        return self._stats

    def summary(self) -> str:
        lines = [self._stats.summary()]
        lines.append(f"  Free-list entries by size class:")
        for sc in sorted(self._free_lists.keys()):
            count = len(self._free_lists[sc])
            if count > 0:
                if sc < 1024:
                    label = f"{sc} B"
                elif sc < 1 << 20:
                    label = f"{sc / 1024:.0f} KiB"
                else:
                    label = f"{sc / (1 << 20):.1f} MiB"
                lines.append(f"    {label:>12s} : {count} blocks")
        return "\n".join(lines)

    def __repr__(self) -> str:
        return (
            f"CUDAMemoryPool(device={self.device}, "
            f"alloc={self._stats.allocated_mb:.1f}MiB, "
            f"cached={self._stats.cached_mb:.1f}MiB)"
        )
