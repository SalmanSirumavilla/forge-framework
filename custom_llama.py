"""
custom_llama.py
───────────────
LLaMA-architecture model built ENTIRELY with custom CUDA/C++ kernels.

Every major computation is routed through torch.ops.custom_ops.*:

  ┌──────────────────────┬─────────────────────────────────────┐
  │ Component            │ Custom Op Used                      │
  ├──────────────────────┼─────────────────────────────────────┤
  │ Layer Normalization  │ custom_ops.rms_norm                 │
  │ Positional Encoding  │ custom_ops.rope                     │
  │ Self-Attention       │ custom_ops.flash_attention           │
  │ KV Cache (decode)    │ custom_ops.kv_cache_update           │
  │ MLP Gating           │ custom_ops.swiglu                   │
  │ Activation           │ custom_ops.silu                     │
  │ Linear Projection    │ custom_ops.matmul                   │
  │ Quantized Linear     │ custom_ops.quantized_matmul         │
  │ Logit Processing     │ custom_ops.fused_softmax            │
  └──────────────────────┴─────────────────────────────────────┘

Supports:
  • Any LLaMA-architecture model (TinyLlama, LLaMA-2, Mistral, …)
  • Grouped Query Attention (GQA)
  • KV-cache autoregressive generation
  • Optional W8A16 INT8 weight quantization
  • HuggingFace weight loading

Target: ≤ 16 GB RAM (TinyLlama-1.1B in float32 ≈ 4.4 GB)
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional, Tuple

import torch
import torch.nn as nn


# ── Ensure custom ops are available ─────────────────────────────────
try:
    _ = torch.ops.custom_ops.rms_norm
except AttributeError:
    try:
        import custom_ops_lib          # standalone extension build
    except ImportError:
        raise RuntimeError(
            "Custom ops not found. Build with:\n"
            "  cd simpleEndEndKernels && pip install -e .\n"
            "Or build the custom PyTorch wheel with build_custom_pytorch.sh"
        )


# =====================================================================
#  Configuration
# =====================================================================
@dataclass
class LlamaConfig:
    """Mirrors HuggingFace LlamaConfig — only the fields we need."""
    vocab_size:              int   = 32000
    hidden_size:             int   = 2048
    intermediate_size:       int   = 5632
    num_hidden_layers:       int   = 22
    num_attention_heads:     int   = 32
    num_key_value_heads:     int   = 4      # GQA (< num_attention_heads)
    max_position_embeddings: int   = 2048
    rms_norm_eps:            float = 1e-5
    rope_theta:              float = 10000.0

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    @classmethod
    def from_hf(cls, hf_config) -> "LlamaConfig":
        """Create from a HuggingFace LlamaConfig object."""
        return cls(
            vocab_size=hf_config.vocab_size,
            hidden_size=hf_config.hidden_size,
            intermediate_size=hf_config.intermediate_size,
            num_hidden_layers=hf_config.num_hidden_layers,
            num_attention_heads=hf_config.num_attention_heads,
            num_key_value_heads=getattr(hf_config, "num_key_value_heads",
                                        hf_config.num_attention_heads),
            max_position_embeddings=hf_config.max_position_embeddings,
            rms_norm_eps=hf_config.rms_norm_eps,
            rope_theta=getattr(hf_config, "rope_theta", 10000.0),
        )


# =====================================================================
#  Custom Linear layer — uses our matmul or quantized_matmul
# =====================================================================
class CustomLinear(nn.Module):
    """
    Linear projection using custom_ops.matmul.

    Weight stored as (in_features, out_features) for efficient matmul
    (no transpose needed in forward).  HuggingFace weights are
    (out_features, in_features), so we transpose at load time.

    When quantized, stores int8 weights + float32 per-column scale.
    """

    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        # Store (in, out) so forward is: matmul(x, weight)
        self.weight = nn.Parameter(
            torch.empty(in_features, out_features), requires_grad=False
        )
        self.in_features = in_features
        self.out_features = out_features
        self._quantized = False

    def quantize(self):
        """Convert float32 weight to W8A16 (int8 weight + float32 scale)."""
        w = self.weight.data                     # (in, out)
        scale = w.abs().amax(dim=0) / 127.0      # (out,) per-column scale
        scale = scale.clamp(min=1e-8)
        w_int8 = (w / scale.unsqueeze(0)).clamp(-128, 127).to(torch.int8)

        # Replace weight param with int8 buffer + scale buffer
        del self.weight
        self.register_buffer("w_int8", w_int8)
        self.register_buffer("scale", scale)
        self._quantized = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (..., in_features) → (..., out_features)
        orig_shape = x.shape[:-1]
        x_2d = x.reshape(-1, self.in_features).contiguous()

        if self._quantized:
            out_2d = torch.ops.custom_ops.quantized_matmul(
                x_2d, self.w_int8, self.scale)
        else:
            out_2d = torch.ops.custom_ops.matmul(x_2d, self.weight)

        return out_2d.view(*orig_shape, self.out_features)

    def load_hf_weight(self, hf_weight: torch.Tensor):
        """Load from HF format (out, in) → our format (in, out)."""
        self.weight.data.copy_(hf_weight.t().contiguous())


# =====================================================================
#  Custom RMSNorm
# =====================================================================
class CustomRMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size), requires_grad=False)
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.ops.custom_ops.rms_norm(x.contiguous(), self.weight, self.eps)


# =====================================================================
#  RoPE cache (precomputed cos/sin tables)
# =====================================================================
def build_rope_cache(
    max_seq: int,
    head_dim: int,
    theta: float = 10000.0,
    device: torch.device = torch.device("cpu"),
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Precompute cos/sin rotation tables for RoPE.

    Returns: (cos_cache, sin_cache)  each of shape (max_seq, head_dim // 2)
    """
    half_d = head_dim // 2
    freq_exponents = torch.arange(0, head_dim, 2, dtype=torch.float32, device=device)
    inv_freq = 1.0 / (theta ** (freq_exponents / head_dim))     # (half_d,)
    positions = torch.arange(max_seq, dtype=torch.float32, device=device)
    freqs = torch.outer(positions, inv_freq)                     # (max_seq, half_d)
    return freqs.cos(), freqs.sin()


# =====================================================================
#  Self-Attention (with GQA + KV cache)
# =====================================================================
class CustomAttention(nn.Module):
    """
    Multi-head self-attention with:
      • Grouped Query Attention (GQA)
      • Rotary Positional Embeddings (RoPE)
      • Flash Attention (tiled, O(N) memory)
      • KV-cache for autoregressive generation
    """

    def __init__(self, config: LlamaConfig):
        super().__init__()
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.hidden_size = config.hidden_size
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.gqa_groups = self.num_heads // self.num_kv_heads

        # Projection layers
        self.q_proj = CustomLinear(self.hidden_size, self.num_heads * self.head_dim)
        self.k_proj = CustomLinear(self.hidden_size, self.num_kv_heads * self.head_dim)
        self.v_proj = CustomLinear(self.hidden_size, self.num_kv_heads * self.head_dim)
        self.o_proj = CustomLinear(self.num_heads * self.head_dim, self.hidden_size)

    def forward(
        self,
        x: torch.Tensor,                       # (B, N, hidden)
        cos_cache: torch.Tensor,                # (max_seq, half_d)
        sin_cache: torch.Tensor,                # (max_seq, half_d)
        k_cache: Optional[torch.Tensor] = None, # (B, num_kv_heads, max_seq, head_dim)
        v_cache: Optional[torch.Tensor] = None,
        start_pos: int = 0,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, N, _ = x.shape

        # ── Q / K / V projections ──
        q = self.q_proj(x).view(B, N, self.num_heads, self.head_dim)
        k = self.k_proj(x).view(B, N, self.num_kv_heads, self.head_dim)
        v = self.v_proj(x).view(B, N, self.num_kv_heads, self.head_dim)

        # ── RoPE ──  (expects B, N, H, D)
        cos_slice = cos_cache[start_pos:start_pos + N].contiguous()
        sin_slice = sin_cache[start_pos:start_pos + N].contiguous()
        q = torch.ops.custom_ops.rope(q.contiguous(), cos_slice, sin_slice)
        k = torch.ops.custom_ops.rope(k.contiguous(), cos_slice, sin_slice)

        # ── Transpose to (B, H, N, D) for flash_attention ──
        k_new = k.transpose(1, 2).contiguous()   # (B, num_kv_heads, N, D)
        v_new = v.transpose(1, 2).contiguous()   # (B, num_kv_heads, N, D)

        # ── KV cache update (autoregressive) ──
        if k_cache is not None:
            k_cache = torch.ops.custom_ops.kv_cache_update(
                k_cache, k_new, start_pos)
            v_cache = torch.ops.custom_ops.kv_cache_update(
                v_cache, v_new, start_pos)
            # Use full cache up to current position for attention
            k_full = k_cache[:, :, :start_pos + N, :].contiguous()
            v_full = v_cache[:, :, :start_pos + N, :].contiguous()
        else:
            k_full = k_new
            v_full = v_new

        # ── GQA: expand KV heads to match Q heads ──
        if self.gqa_groups > 1:
            k_full = k_full.repeat_interleave(self.gqa_groups, dim=1)
            v_full = v_full.repeat_interleave(self.gqa_groups, dim=1)

        # ── Flash Attention ──  (B, H, N, D)
        q_attn = q.transpose(1, 2).contiguous()   # (B, num_heads, N, D)
        o = torch.ops.custom_ops.flash_attention(q_attn, k_full, v_full, self.scale)

        # ── Reshape back and output projection ──
        o = o.transpose(1, 2).contiguous().view(B, N, self.hidden_size)
        o = self.o_proj(o)

        return o, k_cache, v_cache


# =====================================================================
#  SwiGLU MLP
# =====================================================================
class CustomMLP(nn.Module):
    """
    Gated MLP with SwiGLU activation:
      out = down_proj( swiglu(gate_proj(x), up_proj(x)) )
    """

    def __init__(self, config: LlamaConfig):
        super().__init__()
        self.gate_proj = CustomLinear(config.hidden_size, config.intermediate_size)
        self.up_proj   = CustomLinear(config.hidden_size, config.intermediate_size)
        self.down_proj = CustomLinear(config.intermediate_size, config.hidden_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate = self.gate_proj(x)
        up   = self.up_proj(x)
        # Fused SwiGLU: silu(gate) * up — one kernel launch
        hidden = torch.ops.custom_ops.swiglu(gate.contiguous(), up.contiguous())
        return self.down_proj(hidden)


# =====================================================================
#  Transformer Block
# =====================================================================
class CustomTransformerBlock(nn.Module):
    def __init__(self, config: LlamaConfig):
        super().__init__()
        self.attn_norm = CustomRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.attn      = CustomAttention(config)
        self.ffn_norm  = CustomRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.mlp       = CustomMLP(config)

    def forward(self, x, cos_cache, sin_cache,
                k_cache=None, v_cache=None, start_pos=0):
        # Pre-norm → Attention → Residual
        h = self.attn_norm(x)
        attn_out, k_cache, v_cache = self.attn(
            h, cos_cache, sin_cache, k_cache, v_cache, start_pos)
        x = x + attn_out

        # Pre-norm → MLP → Residual
        h = self.ffn_norm(x)
        x = x + self.mlp(h)

        return x, k_cache, v_cache


# =====================================================================
#  Full LLaMA Model
# =====================================================================
class CustomLlamaForCausalLM(nn.Module):
    """
    Complete LLaMA-architecture causal language model.

    All heavy computation uses custom CUDA/C++ kernels.
    Supports text generation with KV-cache.
    """

    def __init__(self, config: LlamaConfig):
        super().__init__()
        self.config = config

        # Token embedding (standard PyTorch — just a lookup table)
        self.embed = nn.Embedding(config.vocab_size, config.hidden_size)

        # Transformer layers
        self.layers = nn.ModuleList([
            CustomTransformerBlock(config) for _ in range(config.num_hidden_layers)
        ])

        # Final norm + LM head
        self.final_norm = CustomRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.lm_head = CustomLinear(config.hidden_size, config.vocab_size)

        # Precompute RoPE tables
        cos_cache, sin_cache = build_rope_cache(
            config.max_position_embeddings, config.head_dim, config.rope_theta)
        self.register_buffer("cos_cache", cos_cache, persistent=False)
        self.register_buffer("sin_cache", sin_cache, persistent=False)

        # Disable gradients (inference-only model)
        for p in self.parameters():
            p.requires_grad_(False)

    def forward(
        self,
        input_ids: torch.Tensor,
        kv_caches: Optional[list] = None,
        start_pos: int = 0,
    ) -> Tuple[torch.Tensor, Optional[list]]:
        """
        Forward pass.

        Args:
            input_ids: (B, N) token ids
            kv_caches: list of (k_cache, v_cache) per layer, or None
            start_pos: position offset for KV cache

        Returns:
            logits: (B, N, vocab_size)
            kv_caches: updated caches (or None if not using cache)
        """
        B, N = input_ids.shape
        x = self.embed(input_ids)   # (B, N, hidden_size)

        new_kv_caches = []
        for i, layer in enumerate(self.layers):
            kc = kv_caches[i][0] if kv_caches else None
            vc = kv_caches[i][1] if kv_caches else None

            x, kc, vc = layer(
                x, self.cos_cache, self.sin_cache,
                k_cache=kc, v_cache=vc, start_pos=start_pos)
            new_kv_caches.append((kc, vc))

        x = self.final_norm(x)

        # LM head → logits
        logits = self.lm_head(x)

        return logits, new_kv_caches if kv_caches is not None else None

    # ── KV cache allocation ─────────────────────────────────────────
    def allocate_kv_caches(self, batch_size: int = 1,
                           max_seq: Optional[int] = None,
                           device: torch.device = torch.device("cpu")):
        """Pre-allocate KV caches for generation."""
        max_seq = max_seq or self.config.max_position_embeddings
        caches = []
        for _ in range(self.config.num_hidden_layers):
            k = torch.zeros(batch_size, self.config.num_key_value_heads,
                            max_seq, self.config.head_dim,
                            dtype=torch.float32, device=device)
            v = torch.zeros_like(k)
            caches.append((k, v))
        return caches

    # ── Text generation ─────────────────────────────────────────────
    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,       # (1, prompt_len)
        max_new_tokens: int = 128,
        temperature: float = 0.7,
        top_k: int = 50,
        eos_token_id: int = 2,
    ) -> torch.Tensor:
        """
        Autoregressive text generation with KV-cache.

        Each step:
          1. Forward pass for new token(s)
          2. Update KV caches with kv_cache_update
          3. Sample next token from logits (fused_softmax + top-k)
        """
        device = input_ids.device
        B, prompt_len = input_ids.shape
        assert B == 1, "Generation currently supports batch_size=1"

        kv_caches = self.allocate_kv_caches(B, device=device)
        generated = input_ids.clone()

        # ── Prefill: process entire prompt at once ──
        logits, kv_caches = self.forward(input_ids, kv_caches, start_pos=0)

        # Sample first new token
        next_logits = logits[:, -1, :]  # (1, vocab)
        next_token = self._sample(next_logits, temperature, top_k)
        generated = torch.cat([generated, next_token], dim=1)

        # ── Decode: one token at a time ──
        for step in range(1, max_new_tokens):
            pos = prompt_len + step - 1

            logits, kv_caches = self.forward(
                next_token, kv_caches, start_pos=pos)

            next_logits = logits[:, -1, :]
            next_token = self._sample(next_logits, temperature, top_k)
            generated = torch.cat([generated, next_token], dim=1)

            if next_token.item() == eos_token_id:
                break

        return generated

    def _sample(self, logits: torch.Tensor, temperature: float,
                top_k: int) -> torch.Tensor:
        """Sample from logits with temperature and top-k."""
        if temperature > 0:
            logits = logits / temperature

        # Use our fused softmax for probabilities
        probs = torch.ops.custom_ops.fused_softmax(logits.contiguous())

        # Top-k filtering
        if top_k > 0 and top_k < probs.size(-1):
            top_vals, top_idx = torch.topk(probs, top_k, dim=-1)
            # Renormalise
            top_vals = top_vals / top_vals.sum(dim=-1, keepdim=True)
            # Sample from top-k
            sample_idx = torch.multinomial(top_vals, num_samples=1)
            next_token = top_idx.gather(-1, sample_idx)
        else:
            next_token = torch.multinomial(probs, num_samples=1)

        return next_token   # (B, 1)

    # ── INT8 quantization ───────────────────────────────────────────
    def quantize_weights(self):
        """
        Quantize all Linear layers to W8A16 INT8.
        Halves weight memory: ~4.4 GB → ~2.2 GB for TinyLlama-1.1B.
        """
        count = 0
        for module in self.modules():
            if isinstance(module, CustomLinear):
                module.quantize()
                count += 1
        print(f"  Quantized {count} linear layers to INT8")
        return self


# =====================================================================
#  Weight loading from HuggingFace
# =====================================================================
def load_hf_weights(
    model: CustomLlamaForCausalLM,
    hf_model_name_or_path: str,
    device: str = "cpu",
) -> CustomLlamaForCausalLM:
    """
    Load weights from a HuggingFace LLaMA-architecture model.

    Supports: TinyLlama, LLaMA-2, CodeLlama, Mistral, OpenLLaMA, …
    (anything with the standard LlamaForCausalLM architecture)

    The function downloads the model, extracts the state_dict, and
    maps it into our custom model's parameter names.
    """
    from transformers import AutoModelForCausalLM, AutoConfig

    print(f"  Loading HuggingFace model: {hf_model_name_or_path}")
    print(f"  (this may download several GB on first run)")

    hf_model = AutoModelForCausalLM.from_pretrained(
        hf_model_name_or_path,
        torch_dtype=torch.float32,
        device_map="cpu",
        low_cpu_mem_usage=True,
    )
    hf_sd = hf_model.state_dict()

    # ── Map HuggingFace names → our names ──
    model.embed.weight.data.copy_(hf_sd["model.embed_tokens.weight"])

    for i in range(model.config.num_hidden_layers):
        prefix = f"model.layers.{i}"
        layer = model.layers[i]

        # Attention projections (HF stores as (out, in), we want (in, out))
        layer.attn.q_proj.load_hf_weight(hf_sd[f"{prefix}.self_attn.q_proj.weight"])
        layer.attn.k_proj.load_hf_weight(hf_sd[f"{prefix}.self_attn.k_proj.weight"])
        layer.attn.v_proj.load_hf_weight(hf_sd[f"{prefix}.self_attn.v_proj.weight"])
        layer.attn.o_proj.load_hf_weight(hf_sd[f"{prefix}.self_attn.o_proj.weight"])

        # MLP projections
        layer.mlp.gate_proj.load_hf_weight(hf_sd[f"{prefix}.mlp.gate_proj.weight"])
        layer.mlp.up_proj.load_hf_weight(hf_sd[f"{prefix}.mlp.up_proj.weight"])
        layer.mlp.down_proj.load_hf_weight(hf_sd[f"{prefix}.mlp.down_proj.weight"])

        # RMSNorm weights (1-D, no transpose needed)
        layer.attn_norm.weight.data.copy_(hf_sd[f"{prefix}.input_layernorm.weight"])
        layer.ffn_norm.weight.data.copy_(hf_sd[f"{prefix}.post_attention_layernorm.weight"])

    model.final_norm.weight.data.copy_(hf_sd["model.norm.weight"])
    model.lm_head.load_hf_weight(hf_sd["lm_head.weight"])

    # Move to target device
    model = model.to(device)

    # Move RoPE caches to same device
    model.cos_cache = model.cos_cache.to(device)
    model.sin_cache = model.sin_cache.to(device)

    del hf_model, hf_sd
    torch.cuda.empty_cache() if device == "cuda" else None

    param_count = sum(p.numel() for p in model.parameters())
    mem_gb = param_count * 4 / (1024 ** 3)  # float32
    print(f"  ✓ Loaded {param_count / 1e6:.1f}M parameters ({mem_gb:.2f} GB float32)")

    return model
