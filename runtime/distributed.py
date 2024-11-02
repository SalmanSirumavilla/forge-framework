"""
runtime.distributed  —  Multi-Device Distributed Support
=========================================================

Collective communications, tensor parallelism helpers,
pipeline parallelism stages, and gradient synchronisation.

Uses NCCL backend when CUDA is available, falls back to Gloo for
CPU-only machines.

Components
----------
- :class:`NCCLCommunicator`   — thin wrapper around ``torch.distributed``
- :class:`TensorParallelLinear`  — column/row-parallel linear layer
- :class:`PipelineStage`        — one stage in pipeline parallelism
- :class:`GradientSynchronizer` — bucketed all-reduce for DDP
"""

from __future__ import annotations

import os
from typing import List, Optional

import torch
import torch.nn as nn


# ─────────────────────────────────────────────────────────────────
#  NCCL Communicator
# ─────────────────────────────────────────────────────────────────
class NCCLCommunicator:
    """Thin wrapper around ``torch.distributed`` for collective ops.

    Parameters
    ----------
    rank : int
        This process's rank (0-indexed).
    world_size : int
        Total number of processes.
    backend : str or None
        ``"nccl"`` (GPU), ``"gloo"`` (CPU), or ``None`` to auto-detect.
        When ``None``, uses ``"nccl"`` if CUDA is available, else ``"gloo"``.
    init_method : str
        PyTorch distributed init method (e.g. ``"env://"``).
    """

    def __init__(
        self,
        rank: int = 0,
        world_size: int = 1,
        backend: Optional[str] = None,
        init_method: str = "env://",
    ):
        self.rank = rank
        self.world_size = world_size
        # Auto-detect: nccl for GPU, gloo for CPU
        if backend is None:
            backend = "nccl" if torch.cuda.is_available() else "gloo"
        self.backend = backend
        self._initialized = False

        if world_size > 1:
            self._init_process_group(backend, init_method)

    def _init_process_group(self, backend: str, init_method: str) -> None:
        """Initialize the process group (safe to call once)."""
        if torch.distributed.is_initialized():
            self._initialized = True
            self.rank = torch.distributed.get_rank()
            self.world_size = torch.distributed.get_world_size()
            return
        try:
            torch.distributed.init_process_group(
                backend=backend,
                init_method=init_method,
                rank=self.rank,
                world_size=self.world_size,
            )
            self._initialized = True
        except Exception as e:
            print(f"[NCCLCommunicator] Warning: init failed: {e}")
            self._initialized = False

    # ── collectives ──────────────────────────────────────────────
    def all_reduce(
        self, tensor: torch.Tensor, op: str = "sum",
    ) -> torch.Tensor:
        """In-place all-reduce across all ranks.

        Parameters
        ----------
        tensor : Tensor
            Must be on the same device across all ranks.  Modified in-place.
        op : str
            ``"sum"``, ``"avg"``, ``"max"``, ``"min"``.
        """
        if not self._initialized or self.world_size <= 1:
            return tensor

        reduce_op = {
            "sum": torch.distributed.ReduceOp.SUM,
            "avg": torch.distributed.ReduceOp.AVG,
            "max": torch.distributed.ReduceOp.MAX,
            "min": torch.distributed.ReduceOp.MIN,
        }.get(op, torch.distributed.ReduceOp.SUM)

        torch.distributed.all_reduce(tensor, op=reduce_op)
        return tensor

    def all_gather(self, tensor: torch.Tensor) -> torch.Tensor:
        """Gather tensors from all ranks → concatenate along dim 0.

        Returns a tensor of shape ``(world_size * N, ...)``.
        """
        if not self._initialized or self.world_size <= 1:
            return tensor

        gathered = [torch.empty_like(tensor) for _ in range(self.world_size)]
        torch.distributed.all_gather(gathered, tensor)
        return torch.cat(gathered, dim=0)

    def reduce_scatter(
        self, tensor: torch.Tensor, op: str = "sum",
    ) -> torch.Tensor:
        """Reduce then scatter: each rank gets a slice of the reduced result.

        *tensor* must be evenly divisible by ``world_size`` along dim 0.
        """
        if not self._initialized or self.world_size <= 1:
            return tensor

        chunk_size = tensor.size(0) // self.world_size
        output = torch.empty(
            chunk_size, *tensor.shape[1:],
            dtype=tensor.dtype, device=tensor.device,
        )
        input_list = list(tensor.chunk(self.world_size, dim=0))

        reduce_op = torch.distributed.ReduceOp.SUM
        torch.distributed.reduce_scatter(output, input_list, op=reduce_op)
        return output

    def broadcast(self, tensor: torch.Tensor, src: int = 0) -> torch.Tensor:
        """Broadcast *tensor* from rank *src* to all ranks."""
        if not self._initialized or self.world_size <= 1:
            return tensor
        torch.distributed.broadcast(tensor, src=src)
        return tensor

    def barrier(self) -> None:
        """Synchronise all ranks."""
        if self._initialized and self.world_size > 1:
            torch.distributed.barrier()

    @property
    def is_initialized(self) -> bool:
        return self._initialized

    def __repr__(self) -> str:
        return (
            f"NCCLCommunicator(rank={self.rank}, "
            f"world_size={self.world_size}, "
            f"init={self._initialized})"
        )


# ─────────────────────────────────────────────────────────────────
#  Tensor-parallel linear layer
# ─────────────────────────────────────────────────────────────────
class TensorParallelLinear(nn.Module):
    """Linear layer split across GPUs for tensor parallelism.

    Parameters
    ----------
    in_features, out_features : int
        Full (un-split) dimensions.
    comm : NCCLCommunicator
        Communicator for collective ops.
    split : str
        ``"column"`` — split output dim (each GPU computes a slice of the output).
        ``"row"``    — split input dim (each GPU holds a slice of the weight,
                        needs all-reduce after matmul).
    bias : bool
        Whether to include a bias term.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        comm: NCCLCommunicator,
        split: str = "column",
        bias: bool = True,
    ):
        super().__init__()
        self.comm = comm
        self.split = split
        ws = comm.world_size

        if split == "column":
            # Each GPU owns out_features // ws columns
            self.local_out = out_features // ws
            self.weight = nn.Parameter(
                torch.empty(self.local_out, in_features)
            )
            self.bias_param = (
                nn.Parameter(torch.zeros(self.local_out)) if bias else None
            )
        elif split == "row":
            # Each GPU owns in_features // ws rows of the weight
            self.local_in = in_features // ws
            self.weight = nn.Parameter(
                torch.empty(out_features, self.local_in)
            )
            self.bias_param = (
                nn.Parameter(torch.zeros(out_features)) if bias else None
            )
        else:
            raise ValueError(f"Unknown split mode: {split!r}")

        nn.init.kaiming_uniform_(self.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.split == "column":
            # Each GPU: x @ weight_shard.T → partial output (shard of output dim)
            out = torch.nn.functional.linear(x, self.weight, self.bias_param)
            # Outputs are different shards — user concatenates or processes
            return out
        else:
            # Row parallel: each GPU holds a shard of input dim
            # x must already be split along the last dim
            out = torch.nn.functional.linear(x, self.weight)
            # All-reduce to sum partial results across GPUs
            out = self.comm.all_reduce(out, op="sum")
            if self.bias_param is not None:
                out = out + self.bias_param
            return out


# ─────────────────────────────────────────────────────────────────
#  Pipeline parallelism stage
# ─────────────────────────────────────────────────────────────────
class PipelineStage(nn.Module):
    """One stage in a pipeline-parallel model.

    Wraps a subset of model layers and handles send/recv of activations
    to adjacent stages.

    Parameters
    ----------
    module : nn.Module
        The layers assigned to this stage.
    stage_id : int
        This stage's index (0 = first, num_stages-1 = last).
    num_stages : int
        Total number of pipeline stages.
    comm : NCCLCommunicator
        For inter-stage communication.
    """

    def __init__(
        self,
        module: nn.Module,
        stage_id: int,
        num_stages: int,
        comm: NCCLCommunicator,
    ):
        super().__init__()
        self.module = module
        self.stage_id = stage_id
        self.num_stages = num_stages
        self.comm = comm

    @property
    def is_first(self) -> bool:
        return self.stage_id == 0

    @property
    def is_last(self) -> bool:
        return self.stage_id == self.num_stages - 1

    def recv_activation(self, shape, dtype, device) -> torch.Tensor:
        """Receive activation tensor from the previous stage."""
        if self.is_first:
            raise RuntimeError("First stage has no predecessor to recv from.")
        buf = torch.empty(shape, dtype=dtype, device=device)
        src_rank = self.stage_id - 1
        if self.comm.is_initialized:
            torch.distributed.recv(buf, src=src_rank)
        return buf

    def send_activation(self, tensor: torch.Tensor) -> None:
        """Send activation tensor to the next stage."""
        if self.is_last:
            raise RuntimeError("Last stage has no successor to send to.")
        dst_rank = self.stage_id + 1
        if self.comm.is_initialized:
            torch.distributed.send(tensor, dst=dst_rank)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.module(x)


# ─────────────────────────────────────────────────────────────────
#  Gradient synchroniser (bucketed all-reduce for DDP)
# ─────────────────────────────────────────────────────────────────
class GradientSynchronizer:
    """Synchronises gradients across GPUs using bucketed all-reduce.

    Groups small gradient tensors into larger buckets before calling
    ``all_reduce``, reducing communication overhead.

    Parameters
    ----------
    model : nn.Module
        The model whose gradients to synchronise.
    comm : NCCLCommunicator
        Communicator for all-reduce.
    bucket_size_mb : float
        Max size (MiB) of each all-reduce bucket.
    """

    def __init__(
        self,
        model: nn.Module,
        comm: NCCLCommunicator,
        bucket_size_mb: float = 25.0,
    ):
        self.model = model
        self.comm = comm
        self.bucket_bytes = int(bucket_size_mb * (1 << 20))
        self._param_list = [
            p for p in model.parameters() if p.requires_grad
        ]

    def synchronize(self) -> None:
        """All-reduce all gradients (bucketed)."""
        if not self.comm.is_initialized or self.comm.world_size <= 1:
            return

        bucket: List[torch.Tensor] = []
        bucket_size = 0

        for param in self._param_list:
            if param.grad is None:
                continue
            grad = param.grad
            bucket.append(grad)
            bucket_size += grad.numel() * grad.element_size()

            if bucket_size >= self.bucket_bytes:
                self._reduce_bucket(bucket)
                bucket = []
                bucket_size = 0

        if bucket:
            self._reduce_bucket(bucket)

    def _reduce_bucket(self, grads: List[torch.Tensor]) -> None:
        """Flatten, all-reduce, unflatten a list of gradient tensors."""
        if not grads:
            return
        # Flatten into one contiguous buffer
        flat = torch.cat([g.reshape(-1) for g in grads])
        # All-reduce (sum)
        self.comm.all_reduce(flat, op="sum")
        # Divide by world size to get average
        flat.div_(self.comm.world_size)
        # Unflatten back
        offset = 0
        for g in grads:
            numel = g.numel()
            g.copy_(flat[offset : offset + numel].view_as(g))
            offset += numel
