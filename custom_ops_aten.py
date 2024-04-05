#!/usr/bin/env python3
"""
custom_ops_aten.py
──────────────────
Transparent aten-level interception layer.

When enabled, standard PyTorch operations called by ANY model (HuggingFace
Qwen, LLaMA, Mistral, Gemma, …) are automatically routed to our custom
CUDA/C++ kernels — **no model changes needed**.

Two complementary mechanisms:

  1. **TorchDispatchMode** — intercepts aten-level ops at runtime:
       aten::mm / aten::addmm  →  custom_ops.matmul  (all nn.Linear layers)
       aten::silu              →  custom_ops.silu
       aten::_softmax          →  custom_ops.fused_softmax

  2. **Module patching** — replaces nn.Module sub-classes:
       LlamaRMSNorm / Qwen2RMSNorm / …  →  custom_ops.rms_norm

  3. **INT8 Quantization** (optional) — converts nn.Linear to INT8:
       nn.Linear  →  _QuantizedLinear  →  custom_ops.quantized_matmul

─── Quick Start ────────────────────────────────────────────────
    import custom_ops_lib                        # load extension
    from custom_ops_aten import enable_custom_kernels

    enable_custom_kernels()                      # flip the switch

    model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2-0.5B")
    output = model.generate(input_ids)           # uses custom kernels!

    from custom_ops_aten import get_override_stats
    print(get_override_stats())                  # see what was intercepted
─── Or as a context manager ────────────────────────────────────
    with custom_kernel_mode():
        output = model.generate(input_ids)
────────────────────────────────────────────────────────────────
"""

from __future__ import annotations

import logging
import os
from collections import defaultdict
from contextlib import contextmanager
from typing import Any, Dict, List, Optional, Set, Tuple

import torch
import torch.nn as nn

try:
    from torch.utils._python_dispatch import TorchDispatchMode
except ImportError:
    # Fallback for older PyTorch versions
    TorchDispatchMode = None  # type: ignore[assignment,misc]

logger = logging.getLogger("custom_ops.aten_override")

# ── Ensure the custom ops extension is loaded ─────────────────
_CUSTOM_OPS_LOADED = False
try:
    import custom_ops_lib  # noqa: F401

    _CUSTOM_OPS_LOADED = True
except ImportError:
    logger.warning(
        "custom_ops_lib not found. "
        "Install with:  pip install -e /path/to/simpleEndEndKernels"
    )


# =====================================================================
#  Override Statistics
# =====================================================================
class _OverrideStats:
    """Tracks how many aten ops were intercepted vs. fell back."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.intercepted: Dict[str, int] = defaultdict(int)
        self.fallback: Dict[str, int] = defaultdict(int)

    def record_intercept(self, op_name: str):
        self.intercepted[op_name] += 1

    def record_fallback(self, op_name: str, reason: str):
        self.fallback[f"{op_name} ({reason})"] += 1

    def summary(self) -> str:
        lines = ["─── Custom Kernel Override Statistics ───"]
        if self.intercepted:
            lines.append("  Intercepted (using custom kernels):")
            for op, count in sorted(
                self.intercepted.items(), key=lambda x: -x[1]
            ):
                lines.append(f"    ✓ {op:30s}  ×{count}")
        else:
            lines.append("  (no ops intercepted)")
        if self.fallback:
            lines.append("  Fell back to PyTorch native:")
            for op, count in sorted(
                self.fallback.items(), key=lambda x: -x[1]
            ):
                lines.append(f"    → {op:30s}  ×{count}")
        total_custom = sum(self.intercepted.values())
        total_native = sum(self.fallback.values())
        total = total_custom + total_native
        if total > 0:
            pct = 100 * total_custom / total
            lines.append(f"  Total: {total_custom}/{total} ops "
                         f"routed to custom kernels ({pct:.1f}%)")
        lines.append("─" * 44)
        return "\n".join(lines)


_stats = _OverrideStats()


def get_override_stats() -> str:
    """Return a human-readable summary of override statistics."""
    return _stats.summary()


def reset_override_stats():
    """Reset the statistics counters."""
    _stats.reset()


# =====================================================================
#  TorchDispatchMode — aten op interception
# =====================================================================
if TorchDispatchMode is not None:

    class CustomKernelMode(TorchDispatchMode):
        """
        Intercepts key aten operations and routes them to custom kernels.

        Intercepts:
          aten::mm        →  custom_ops.matmul
          aten::addmm     →  custom_ops.matmul + bias
          aten::silu       →  custom_ops.silu
          aten::_softmax   →  custom_ops.fused_softmax

        Falls back to native PyTorch when:
          • dtype is not float32
          • tensor is not contiguous (and can't be made contiguous cheaply)
          • shape constraints aren't met
        """

        def __init__(self, verbose: bool = False):
            super().__init__()
            self.verbose = verbose

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}

            # ── aten::mm ─────────────────────────────────────────
            if func == torch.ops.aten.mm.default:
                return self._handle_mm(func, args, kwargs)

            # ── aten::addmm (F.linear with bias) ────────────────
            if func == torch.ops.aten.addmm.default:
                return self._handle_addmm(func, args, kwargs)

            # ── aten::silu ───────────────────────────────────────
            if func == torch.ops.aten.silu.default:
                return self._handle_silu(func, args, kwargs)

            # ── aten::_softmax ───────────────────────────────────
            if func == torch.ops.aten._softmax.default:
                return self._handle_softmax(func, args, kwargs)

            # ── everything else: pass through ────────────────────
            return func(*args, **kwargs)

        # ── helpers ──────────────────────────────────────────────
        @staticmethod
        def _is_float32_ok(*tensors: torch.Tensor) -> Tuple[bool, str]:
            """Check that all tensors are float32."""
            for t in tensors:
                if not isinstance(t, torch.Tensor):
                    continue
                if t.dtype != torch.float32:
                    return False, f"dtype={t.dtype}"
            return True, ""

        def _handle_mm(self, func, args, kwargs):
            a, b = args[0], args[1]
            ok, reason = self._is_float32_ok(a, b)
            if ok and a.dim() == 2 and b.dim() == 2:
                _stats.record_intercept("aten::mm")
                if self.verbose:
                    logger.info(
                        "mm: %s @ %s → custom_ops.matmul", a.shape, b.shape
                    )
                return torch.ops.custom_ops.matmul(
                    a.contiguous(), b.contiguous()
                )
            _stats.record_fallback("mm", reason or f"dims={a.dim()},{b.dim()}")
            return func(*args, **kwargs)

        def _handle_addmm(self, func, args, kwargs):
            bias, mat1, mat2 = args[0], args[1], args[2]
            beta = kwargs.get("beta", 1)
            alpha = kwargs.get("alpha", 1)

            ok, reason = self._is_float32_ok(mat1, mat2)
            if (
                ok
                and mat1.dim() == 2
                and mat2.dim() == 2
                and beta == 1
                and alpha == 1
            ):
                _stats.record_intercept("aten::addmm")
                if self.verbose:
                    logger.info(
                        "addmm: %s @ %s + bias → custom_ops.matmul",
                        mat1.shape,
                        mat2.shape,
                    )
                result = torch.ops.custom_ops.matmul(
                    mat1.contiguous(), mat2.contiguous()
                )
                return result + bias
            _stats.record_fallback(
                "addmm",
                reason or f"beta={beta},alpha={alpha}",
            )
            return func(*args, **kwargs)

        def _handle_silu(self, func, args, kwargs):
            x = args[0]
            ok, reason = self._is_float32_ok(x)
            if ok:
                _stats.record_intercept("aten::silu")
                shape = x.shape
                flat = x.contiguous().reshape(-1)
                result = torch.ops.custom_ops.silu(flat)
                return result.reshape(shape)
            _stats.record_fallback("silu", reason)
            return func(*args, **kwargs)

        def _handle_softmax(self, func, args, kwargs):
            x = args[0]
            dim = args[1]
            half_to_float = args[2] if len(args) > 2 else False

            # Only override softmax along the last dimension
            actual_dim = dim if dim >= 0 else x.dim() + dim
            ok, reason = self._is_float32_ok(x)
            if ok and actual_dim == x.dim() - 1 and not half_to_float:
                _stats.record_intercept("aten::_softmax")
                shape = x.shape
                last = shape[-1]
                rows = x.numel() // last
                flat = x.contiguous().reshape(rows, last)
                result = torch.ops.custom_ops.fused_softmax(flat)
                return result.reshape(shape)
            _stats.record_fallback(
                "softmax",
                reason or f"dim={dim},half_to_float={half_to_float}",
            )
            return func(*args, **kwargs)

else:
    # TorchDispatchMode not available (PyTorch < 2.0)
    class CustomKernelMode:  # type: ignore[no-redef]
        """Stub for PyTorch < 2.0 — module patching still works."""

        def __init__(self, verbose: bool = False):
            logger.warning(
                "TorchDispatchMode unavailable (PyTorch < 2.0). "
                "Aten-level interception disabled; module patching still works."
            )

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass


# =====================================================================
#  Module Patching — RMSNorm replacement
# =====================================================================
class _CustomRMSNormWrapper(nn.Module):
    """Drop-in replacement for any HF *RMSNorm using custom_ops.rms_norm."""

    def __init__(self, orig: nn.Module):
        super().__init__()
        self.weight = orig.weight  # share the Parameter
        self.eps = getattr(orig, "variance_epsilon",
                           getattr(orig, "eps", 1e-6))

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        x = hidden_states.float().contiguous()
        out = torch.ops.custom_ops.rms_norm(x, self.weight.float(), self.eps)
        return out.to(input_dtype)


def _replace_module(model: nn.Module, target: str, new_mod: nn.Module):
    """Replace a named sub-module in-place."""
    parts = target.split(".")
    parent = model
    for p in parts[:-1]:
        parent = getattr(parent, p)
    setattr(parent, parts[-1], new_mod)


def patch_hf_model(
    model: nn.Module,
    patch_rmsnorm: bool = True,
    verbose: bool = False,
) -> nn.Module:
    """
    Walk *model* and replace known module types with custom-kernel
    equivalents.

    Currently patches:
      • Any module whose class name ends with ``RMSNorm`` and has a
        ``weight`` parameter  →  uses ``custom_ops.rms_norm``

    Returns the model (modified in-place) for chaining.
    """
    if not _CUSTOM_OPS_LOADED:
        logger.error("custom_ops_lib not loaded — cannot patch model")
        return model

    patched = []

    if patch_rmsnorm:
        for name, module in list(model.named_modules()):
            cls_name = module.__class__.__name__
            if (
                cls_name.endswith("RMSNorm")
                and hasattr(module, "weight")
                and (
                    hasattr(module, "variance_epsilon")
                    or hasattr(module, "eps")
                )
            ):
                _replace_module(model, name, _CustomRMSNormWrapper(module))
                patched.append(name)

    if verbose or logger.isEnabledFor(logging.DEBUG):
        logger.info("Patched %d modules: %s", len(patched), patched)

    if patched:
        print(f"  ✓ Patched {len(patched)} RMSNorm modules → "
              f"custom_ops.rms_norm")

    return model


# =====================================================================
#  INT8 Quantization — convert nn.Linear → custom_ops.quantized_matmul
# =====================================================================
class _QuantizedLinear(nn.Module):
    """
    Drop-in nn.Linear replacement that stores weights as INT8 and uses
    ``custom_ops.quantized_matmul`` for the forward pass (W8A16).

    Quantization: symmetric per-output-channel
        scale[n] = max(|W[n, :]|) / 127
        W_int8[k, n] = round(W[n, k] / scale[n])   (stored transposed)

    Forward:
        out[m, n] = (Σ_k  x[m,k] · W_int8[k,n]) · scale[n]
        ≈ x @ W.T
    """

    def __init__(self, linear: nn.Linear):
        super().__init__()
        w = linear.weight.data.float()          # (out_features, in_features)
        scale = w.abs().amax(dim=1) / 127.0     # (out_features,)
        scale = scale.clamp(min=1e-8)

        w_q = (w / scale.unsqueeze(1)).round().clamp(-128, 127).to(torch.int8)

        # Our kernel expects  w_int8: (in_features, out_features)
        self.register_buffer("w_int8", w_q.t().contiguous())
        self.register_buffer("scale", scale.contiguous())

        if linear.bias is not None:
            self.bias = linear.bias  # share the Parameter
        else:
            self.bias = None

        self.in_features = linear.in_features
        self.out_features = linear.out_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x_2d = x.reshape(-1, self.in_features).float().contiguous()
        out = torch.ops.custom_ops.quantized_matmul(
            x_2d, self.w_int8, self.scale
        )
        if self.bias is not None:
            out = out + self.bias
        return out.reshape(*orig_shape[:-1], self.out_features)

    def extra_repr(self) -> str:
        return (
            f"in={self.in_features}, out={self.out_features}, "
            f"bias={self.bias is not None}, dtype=int8"
        )


def quantize_hf_model(
    model: nn.Module,
    exclude: Optional[List[str]] = None,
    verbose: bool = False,
) -> nn.Module:
    """
    Convert all ``nn.Linear`` layers to INT8 quantized versions that
    use ``custom_ops.quantized_matmul``.

    Args:
        model:    The HuggingFace model to quantize (modified in-place).
        exclude:  List of module name substrings to skip (e.g.
                  ``["lm_head", "embed"]``).  Default: ``["lm_head"]``.
        verbose:  Print each module that is quantized.

    Returns:
        The model for chaining.
    """
    if not _CUSTOM_OPS_LOADED:
        logger.error("custom_ops_lib not loaded — cannot quantize model")
        return model

    exclude = exclude if exclude is not None else ["lm_head"]
    quantized: List[str] = []
    orig_bytes = 0
    quant_bytes = 0

    for name, module in list(model.named_modules()):
        if not isinstance(module, nn.Linear):
            continue
        if any(exc in name for exc in exclude):
            if verbose:
                logger.info("  skip %s (excluded)", name)
            continue

        orig_bytes += module.weight.nelement() * 4  # float32
        _replace_module(model, name, _QuantizedLinear(module))
        quant_bytes += module.weight.nelement() * 1  # int8
        quantized.append(name)

    saved_mb = (orig_bytes - quant_bytes) / (1024 * 1024)
    print(
        f"  ✓ Quantized {len(quantized)} Linear layers to INT8  "
        f"(saved ~{saved_mb:.0f} MB)"
    )
    if verbose:
        for n in quantized:
            print(f"    • {n}")

    return model


# =====================================================================
#  Convenience API
# =====================================================================
_active_mode: Optional[CustomKernelMode] = None


def enable_custom_kernels(verbose: bool = False):
    """
    Enable global aten-level interception.  After calling this, every
    ``torch.mm``, ``torch.addmm``, ``torch.silu``, and
    ``torch.softmax`` in the process is routed to custom kernels
    (for float32 inputs).

    Call :func:`disable_custom_kernels` to turn off.
    """
    global _active_mode
    if not _CUSTOM_OPS_LOADED:
        raise RuntimeError(
            "custom_ops_lib not installed. Run:  pip install -e ."
        )
    if _active_mode is not None:
        logger.info("Custom kernels already enabled")
        return

    _active_mode = CustomKernelMode(verbose=verbose)
    _active_mode.__enter__()
    _stats.reset()
    print("  ✓ Custom kernel aten overrides ENABLED")
    print("    aten::mm / aten::addmm  →  custom_ops.matmul")
    print("    aten::silu              →  custom_ops.silu")
    print("    aten::_softmax          →  custom_ops.fused_softmax")


def disable_custom_kernels():
    """Disable global aten-level interception."""
    global _active_mode
    if _active_mode is not None:
        _active_mode.__exit__(None, None, None)
        _active_mode = None
        print("  ✗ Custom kernel aten overrides DISABLED")


@contextmanager
def custom_kernel_mode(verbose: bool = False):
    """
    Context manager for scoped aten interception::

        with custom_kernel_mode():
            output = model(input_ids)

    Stats are reset on entry and available via :func:`get_override_stats`
    after the block.
    """
    if not _CUSTOM_OPS_LOADED:
        raise RuntimeError(
            "custom_ops_lib not installed. Run:  pip install -e ."
        )
    _stats.reset()
    mode = CustomKernelMode(verbose=verbose)
    with mode:
        yield mode


# =====================================================================
#  Auto-enable via environment variable
# =====================================================================
if os.environ.get("CUSTOM_OPS_ATEN", "").lower() in ("1", "true", "yes"):
    try:
        enable_custom_kernels(
            verbose=os.environ.get("CUSTOM_OPS_VERBOSE", "").lower()
            in ("1", "true", "yes")
        )
    except RuntimeError:
        pass  # extension not installed — silent


# =====================================================================
#  Public API
# =====================================================================
__all__ = [
    "CustomKernelMode",
    "custom_kernel_mode",
    "enable_custom_kernels",
    "disable_custom_kernels",
    "patch_hf_model",
    "quantize_hf_model",
    "get_override_stats",
    "reset_override_stats",
]
