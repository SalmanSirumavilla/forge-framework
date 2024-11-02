"""
runtime.mixed_precision  —  Automatic Mixed Precision Engine
=============================================================

Provides FP16/BF16/FP8 auto-casting and dynamic loss scaling for
training and inference, built from scratch as part of the Forge
GPU runtime suite.

Components
----------
- :class:`PrecisionPolicy`     — rules for which ops run in which dtype
- :class:`DynamicLossScaler`   — adaptive loss scaling to prevent underflow
- :class:`MixedPrecisionEngine`— wraps everything: model casting,
  auto-cast context, optimizer integration
"""

from __future__ import annotations

import math
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set

from runtime.config import RuntimeConfig

import torch
import torch.nn as nn


# ─────────────────────────────────────────────────────────────────
#  Precision policy
# ─────────────────────────────────────────────────────────────────
class PrecisionPolicy:
    """Defines which ops should run in reduced precision.

    **Safe for FP16/BF16:**  GEMM, convolution, BMM — these benefit most
    from reduced precision on Tensor Cores.

    **Must stay FP32:** reductions (softmax, layer_norm, rms_norm, loss),
    because they accumulate many small values and are numerically sensitive.
    """

    # Ops that can safely run in FP16/BF16
    REDUCED_PRECISION_OPS: Set[str] = {
        "matmul", "mm", "addmm", "bmm", "linear",
        "conv1d", "conv2d", "conv3d",
        "custom_ops::matmul", "custom_ops::quantized_matmul",
        "custom_ops::flash_attention",
    }

    # Ops that MUST stay in FP32
    FP32_REQUIRED_OPS: Set[str] = {
        "softmax", "_softmax", "log_softmax",
        "layer_norm", "native_layer_norm",
        "rms_norm", "custom_ops::rms_norm",
        "cross_entropy", "nll_loss",
        "batch_norm", "group_norm",
        "custom_ops::fused_softmax",
    }

    def __init__(self, target_dtype: torch.dtype = torch.float16):
        self.target_dtype = target_dtype

    def get_dtype(self, op_name: str) -> torch.dtype:
        """Return the dtype an op should execute in."""
        base = op_name.split("::")[-1].split(".")[0]
        full = op_name

        if full in self.FP32_REQUIRED_OPS or base in self.FP32_REQUIRED_OPS:
            return torch.float32
        if full in self.REDUCED_PRECISION_OPS or base in self.REDUCED_PRECISION_OPS:
            return self.target_dtype
        # Default: keep as-is (usually float32)
        return torch.float32


# ─────────────────────────────────────────────────────────────────
#  Dynamic loss scaler
# ─────────────────────────────────────────────────────────────────
class DynamicLossScaler:
    """Adaptive loss scaling to prevent FP16 gradient underflow.

    Starts at a high scale factor and halves it whenever an ``inf`` or
    ``nan`` is detected in gradients.  Doubles it every
    *growth_interval* successful steps.

    Parameters
    ----------
    init_scale : float
        Initial loss scale (default 2^16 = 65536).
    growth_factor : float
        Multiply scale by this on successful growth (default 2.0).
    backoff_factor : float
        Multiply scale by this on overflow (default 0.5).
    growth_interval : int
        Steps between growth attempts (default 2000).
    min_scale : float
        Minimum loss scale (default 1.0).
    """

    def __init__(
        self,
        init_scale: float = 2.0 ** 16,
        growth_factor: float = 2.0,
        backoff_factor: float = 0.5,
        growth_interval: int = 2000,
        min_scale: float = 1.0,
    ):
        self._scale = init_scale
        self._growth_factor = growth_factor
        self._backoff_factor = backoff_factor
        self._growth_interval = growth_interval
        self._min_scale = min_scale
        self._growth_tracker = 0
        self._overflow_count = 0
        self._step_count = 0

    @property
    def scale(self) -> float:
        return self._scale

    def scale_loss(self, loss: torch.Tensor) -> torch.Tensor:
        """Multiply loss by the current scale factor."""
        return loss * self._scale

    def unscale_gradients(self, optimizer: torch.optim.Optimizer) -> bool:
        """Divide all gradients by the scale. Returns True if grads are finite."""
        inv_scale = 1.0 / self._scale
        found_inf = False

        for group in optimizer.param_groups:
            for param in group["params"]:
                if param.grad is not None:
                    param.grad.mul_(inv_scale)
                    if not torch.isfinite(param.grad).all():
                        found_inf = True

        return not found_inf

    def update(self, grads_finite: bool) -> None:
        """Update the scale factor based on whether gradients were finite."""
        self._step_count += 1

        if not grads_finite:
            # Overflow detected — halve the scale
            self._scale = max(
                self._min_scale, self._scale * self._backoff_factor
            )
            self._growth_tracker = 0
            self._overflow_count += 1
        else:
            # No overflow — consider growing
            self._growth_tracker += 1
            if self._growth_tracker >= self._growth_interval:
                self._scale *= self._growth_factor
                self._growth_tracker = 0

    @property
    def stats(self) -> Dict[str, Any]:
        return {
            "current_scale": self._scale,
            "step_count": self._step_count,
            "overflow_count": self._overflow_count,
            "growth_tracker": self._growth_tracker,
        }


# ─────────────────────────────────────────────────────────────────
#  Mixed precision engine
# ─────────────────────────────────────────────────────────────────
class MixedPrecisionEngine:
    """Full mixed-precision integration for training and inference.

    Parameters
    ----------
    dtype : str
        ``"fp16"``, ``"bf16"``, or ``"fp8"`` (experimental).
    loss_scale_init : float
        Initial loss scale for :class:`DynamicLossScaler`.
    growth_interval : int
        Loss-scaler growth interval.
    """

    _DTYPE_MAP = {
        "fp16": torch.float16,
        "bf16": torch.bfloat16,
        "fp8": torch.float16,   # FP8 not yet native; fall back to FP16
        "none": torch.float32,
    }

    def __init__(
        self,
        dtype: str | RuntimeConfig = "fp16",
        loss_scale_init: float = 2 ** 16,
        growth_interval: int = 2000,
    ):
        if isinstance(dtype, RuntimeConfig):
            dtype = dtype.mixed_precision
        self.dtype_str = dtype
        self.target_dtype = self._DTYPE_MAP.get(dtype, torch.float32)
        self.policy = PrecisionPolicy(self.target_dtype)
        self.scaler = DynamicLossScaler(
            init_scale=loss_scale_init,
            growth_interval=growth_interval,
        )
        self._master_weights: Dict[str, torch.Tensor] = {}
        self._enabled = dtype != "none"

    @property
    def enabled(self) -> bool:
        return self._enabled

    # ── model casting ────────────────────────────────────────────
    def cast_model(
        self,
        model: nn.Module,
        target_dtype: Optional[torch.dtype] = None,
    ) -> nn.Module:
        """Cast model parameters to the target dtype.

        Keeps a copy of FP32 "master weights" for optimizer updates.
        Normalization layers stay in FP32.
        """
        if not self._enabled:
            return model

        dtype = target_dtype if target_dtype is not None else self.target_dtype

        for name, param in model.named_parameters():
            # Keep norms in FP32
            if any(k in name.lower() for k in ("norm", "ln_", "layernorm")):
                continue
            # Store master copy
            self._master_weights[name] = param.data.clone()
            # Cast parameter
            param.data = param.data.to(dtype)

        return model

    def restore_master_weights(self, model: nn.Module) -> None:
        """Copy master FP32 weights back to model parameters."""
        for name, param in model.named_parameters():
            if name in self._master_weights:
                param.data.copy_(self._master_weights[name])

    def update_master_weights(self, model: nn.Module) -> None:
        """Sync master weights from model (after optimizer step)."""
        for name, param in model.named_parameters():
            if name in self._master_weights:
                self._master_weights[name].copy_(param.data.float())

    # ── autocast ─────────────────────────────────────────────────
    @contextmanager
    def autocast(self):
        """Context manager that enables automatic mixed precision.

        Uses PyTorch's native ``torch.cuda.amp.autocast`` for the actual
        dtype casting, configured with our target dtype.
        """
        if not self._enabled:
            yield
            return

        device_type = "cuda" if torch.cuda.is_available() else "cpu"
        with torch.autocast(device_type=device_type, dtype=self.target_dtype):
            yield

    # ── training step ────────────────────────────────────────────
    def backward_step(
        self,
        loss: torch.Tensor,
        optimizer: torch.optim.Optimizer,
        model: Optional[nn.Module] = None,
        clip_grad_norm: Optional[float] = None,
    ) -> bool:
        """Full mixed-precision backward + optimizer step.

        1. Scale loss
        2. Backward
        3. Unscale gradients
        4. (optional) clip gradient norm
        5. Optimizer step (skip if overflow)
        6. Update loss scaler

        Returns True if the step was applied (no overflow).
        """
        if not self._enabled:
            loss.backward()
            if clip_grad_norm and model:
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), clip_grad_norm
                )
            optimizer.step()
            return True

        # 1. Scale loss
        scaled_loss = self.scaler.scale_loss(loss)

        # 2. Backward
        scaled_loss.backward()

        # 3. Unscale
        grads_finite = self.scaler.unscale_gradients(optimizer)

        step_applied = False
        if grads_finite:
            # 4. Clip
            if clip_grad_norm and model:
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), clip_grad_norm
                )
            # 5. Step
            optimizer.step()
            step_applied = True

            # Update master weights
            if model:
                self.update_master_weights(model)
        else:
            # Overflow — skip step, zero grads
            optimizer.zero_grad()

        # 6. Update scaler
        self.scaler.update(grads_finite)
        return step_applied

    # ── stats ────────────────────────────────────────────────────
    @property
    def stats(self) -> Dict[str, Any]:
        return {
            "dtype": self.dtype_str,
            "target_dtype": str(self.target_dtype),
            "enabled": self._enabled,
            "master_weights": len(self._master_weights),
            "scaler": self.scaler.stats,
        }

    def summary(self) -> str:
        s = self.scaler.stats
        return (
            f"MixedPrecision({self.dtype_str}): "
            f"scale={s['current_scale']:.0f}, "
            f"overflows={s['overflow_count']}, "
            f"master_weights={len(self._master_weights)}"
        )
