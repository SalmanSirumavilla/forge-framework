"""
custom_mixtral.py
─────────────────
Mixtral-of-Experts model built ENTIRELY with custom CUDA/C++ kernels.

Extends the LLaMA architecture with a Sparse Mixture-of-Experts (MoE) MLP,
where each token is routed to only top-K experts out of E total, cutting
per-token compute while keeping total model capacity high.

  ┌──────────────────────────┬──────────────────────────────────────────┐
  │ Component                │ Custom Op Used                           │
  ├──────────────────────────┼──────────────────────────────────────────┤
  │ Layer Normalization      │ custom_ops.rms_norm                      │
  │ Positional Encoding      │ custom_ops.rope                          │
  │ Self-Attention           │ custom_ops.flash_attention                │
  │ KV Cache (decode)        │ custom_ops.kv_cache_update                │
  │ MoE Router (gating)      │ custom_ops.moe_gate_topk         ← NEW  │
  │ MoE Expert Aggregation   │ custom_ops.moe_expert_aggregate  ← NEW  │
  │ Expert MLP Gating        │ custom_ops.swiglu                        │
  │ Activation               │ custom_ops.silu                          │
  │ Linear Projection        │ custom_ops.matmul                        │
  │ Quantized Linear         │ custom_ops.quantized_matmul              │
  │ Logit Processing         │ custom_ops.fused_softmax                  │
  └──────────────────────────┴──────────────────────────────────────────┘

Architecture:
  Mixtral (Jiang et al., 2024) = LLaMA + Sparse MoE MLP
  - Each Transformer layer has: RMSNorm → Attention → RMSNorm → MoE MLP
  - MoE MLP has E experts (each a SwiGLU MLP), and a learned router
  - Router picks top_k experts per token, normalises their weights
  - Only top_k MLPs are evaluated per token (not all E)

Supports:
  • Any Mixtral-architecture model (Mixtral-8x7B, Mixtral-8x22B)
  • Grouped Query Attention (GQA)
  • KV-cache autoregressive generation
  • Optional W8A16 INT8 weight quantization
  • HuggingFace weight loading
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple, List

import torch
import torch.nn as nn

# Reuse components from custom_llama
from custom_llama import (
    CustomLinear,
    CustomRMSNorm,
    CustomAttention,
    build_rope_cache,
    LlamaConfig,
)


# ── Ensure custom ops are available ─────────────────────────────────
try:
    _ = torch.ops.custom_ops.moe_gate_topk
except AttributeError:
    try:
        import custom_ops_lib
    except ImportError:
        raise RuntimeError(
            "Custom ops not found. Build with:\n"
            "  cd simpleEndEndKernels && pip install -e .\n"
        )


# =====================================================================
#  Configuration
# =====================================================================
@dataclass
class MixtralConfig:
    """Configuration for Mixtral MoE model."""
    vocab_size:              int   = 32000
    hidden_size:             int   = 4096
    intermediate_size:       int   = 14336
    num_hidden_layers:       int   = 32
    num_attention_heads:     int   = 32
    num_key_value_heads:     int   = 8       # GQA
    max_position_embeddings: int   = 32768
    rms_norm_eps:            float = 1e-5
    rope_theta:              float = 1000000.0
    # MoE-specific
    num_experts:             int   = 8
    num_experts_per_tok:     int   = 2       # top-K

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    def to_llama_config(self) -> LlamaConfig:
        """Convert to LlamaConfig for reusing Attention modules."""
        return LlamaConfig(
            vocab_size=self.vocab_size,
            hidden_size=self.hidden_size,
            intermediate_size=self.intermediate_size,
            num_hidden_layers=self.num_hidden_layers,
            num_attention_heads=self.num_attention_heads,
            num_key_value_heads=self.num_key_value_heads,
            max_position_embeddings=self.max_position_embeddings,
            rms_norm_eps=self.rms_norm_eps,
            rope_theta=self.rope_theta,
        )

    @classmethod
    def from_hf(cls, hf_config) -> "MixtralConfig":
        """Create from a HuggingFace MixtralConfig object."""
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
            rope_theta=getattr(hf_config, "rope_theta", 1000000.0),
            num_experts=hf_config.num_local_experts,
            num_experts_per_tok=hf_config.num_experts_per_tok,
        )

    @classmethod
    def tiny(cls) -> "MixtralConfig":
        """Tiny config for testing: ~50M params, 4 experts, top-2."""
        return cls(
            vocab_size=32000,
            hidden_size=512,
            intermediate_size=1408,
            num_hidden_layers=8,
            num_attention_heads=8,
            num_key_value_heads=2,
            max_position_embeddings=2048,
            num_experts=4,
            num_experts_per_tok=2,
        )


# =====================================================================
#  Single Expert MLP (SwiGLU — identical to LLaMA MLP)
# =====================================================================
class ExpertMLP(nn.Module):
    """
    One expert in the MoE layer.
    Architecture: gate_proj → silu → * up_proj → down_proj  (SwiGLU)
    """

    def __init__(self, hidden_size: int, intermediate_size: int):
        super().__init__()
        self.gate_proj = CustomLinear(hidden_size, intermediate_size)
        self.up_proj   = CustomLinear(hidden_size, intermediate_size)
        self.down_proj = CustomLinear(intermediate_size, hidden_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (T_expert, hidden_size) → (T_expert, hidden_size)"""
        gate = self.gate_proj(x)
        up   = self.up_proj(x)
        hidden = torch.ops.custom_ops.swiglu(gate.contiguous(), up.contiguous())
        return self.down_proj(hidden)


# =====================================================================
#  Sparse Mixture of Experts Layer
# =====================================================================
class SparseMoELayer(nn.Module):
    """
    Sparse MoE layer: routes each token to top-K experts.

    Components:
      • Router: learned linear projection (hidden → num_experts)
      • E expert MLPs (each is a SwiGLU MLP)
      • Custom CUDA kernels for gating (moe_gate_topk) and
        aggregation (moe_expert_aggregate)

    Forward flow:
      1. Router computes scores = softmax(x @ gate_weight)
      2. Top-K experts selected per token
      3. Each selected expert processes the token
      4. Outputs are combined with gated weights
    """

    def __init__(self, config: MixtralConfig):
        super().__init__()
        self.num_experts = config.num_experts
        self.top_k = config.num_experts_per_tok
        self.hidden_size = config.hidden_size

        # Router weight: (hidden_size, num_experts)
        self.gate_weight = nn.Parameter(
            torch.empty(config.hidden_size, config.num_experts),
            requires_grad=False,
        )
        nn.init.kaiming_uniform_(self.gate_weight, a=math.sqrt(5))

        # Expert MLPs
        self.experts = nn.ModuleList([
            ExpertMLP(config.hidden_size, config.intermediate_size)
            for _ in range(config.num_experts)
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (B, N, hidden_size) → (B, N, hidden_size)

        Uses custom_ops.moe_gate_topk for routing and
        custom_ops.moe_expert_aggregate for combining.
        """
        B, N, H = x.shape
        T = B * N
        x_flat = x.reshape(T, H).contiguous()

        # ── 1. Router: top-K gating ──
        expert_indices, expert_weights = torch.ops.custom_ops.moe_gate_topk(
            x_flat, self.gate_weight.contiguous(),
            self.num_experts, self.top_k,
        )
        # expert_indices: (T, top_k) int32
        # expert_weights: (T, top_k) float32, normalised

        # ── 2. Run experts ──
        # Strategy: for each expert, gather all assigned tokens, run the expert,
        #           scatter results back.  Then aggregate.
        # We build a full (T, E, H) tensor of expert outputs but only compute
        # the experts that are actually selected (sparse execution).
        expert_outputs = torch.zeros(T, self.num_experts, H,
                                     device=x.device, dtype=x.dtype)

        # Build token→expert assignment mask for efficient batching
        for e_idx in range(self.num_experts):
            # Find which tokens route to this expert
            # expert_indices: (T, top_k) — check if e_idx appears in any column
            mask = (expert_indices == e_idx).any(dim=1)  # (T,)
            token_positions = mask.nonzero(as_tuple=True)[0]

            if token_positions.numel() == 0:
                continue  # no tokens routed here

            # Gather tokens for this expert
            expert_input = x_flat[token_positions]  # (T_e, H)

            # Run the expert MLP
            expert_out = self.experts[e_idx](expert_input)  # (T_e, H)

            # Scatter back
            expert_outputs[token_positions, e_idx, :] = expert_out

        # ── 3. Weighted aggregation ──
        output = torch.ops.custom_ops.moe_expert_aggregate(
            expert_outputs.contiguous(),
            expert_weights.contiguous(),
            expert_indices.contiguous(),
        )   # (T, H)

        return output.view(B, N, H)


# =====================================================================
#  Mixtral Transformer Block
# =====================================================================
class MixtralTransformerBlock(nn.Module):
    """
    Single Mixtral block:
      Pre-norm → Attention → Residual → Pre-norm → MoE MLP → Residual
    """

    def __init__(self, config: MixtralConfig):
        super().__init__()
        llama_cfg = config.to_llama_config()
        self.attn_norm = CustomRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.attn      = CustomAttention(llama_cfg)
        self.ffn_norm  = CustomRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.moe       = SparseMoELayer(config)

    def forward(self, x, cos_cache, sin_cache,
                k_cache=None, v_cache=None, start_pos=0):
        # Pre-norm → Attention → Residual
        h = self.attn_norm(x)
        attn_out, k_cache, v_cache = self.attn(
            h, cos_cache, sin_cache, k_cache, v_cache, start_pos)
        x = x + attn_out

        # Pre-norm → MoE MLP → Residual
        h = self.ffn_norm(x)
        x = x + self.moe(h)

        return x, k_cache, v_cache


# =====================================================================
#  Full Mixtral Model
# =====================================================================
class CustomMixtralForCausalLM(nn.Module):
    """
    Mixtral-of-Experts causal language model using all custom kernels.

    Architecture: Mixtral = LLaMA + Sparse MoE
    - Each layer's dense MLP is replaced by SparseMoELayer
    - Router (moe_gate_topk) selects top-K experts per token
    - Only K out of E expert MLPs run per token
    """

    def __init__(self, config: MixtralConfig):
        super().__init__()
        self.config = config

        # Token embedding
        self.embed = nn.Embedding(config.vocab_size, config.hidden_size)

        # Transformer layers with MoE
        self.layers = nn.ModuleList([
            MixtralTransformerBlock(config)
            for _ in range(config.num_hidden_layers)
        ])

        # Final norm + LM head
        self.final_norm = CustomRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.lm_head = CustomLinear(config.hidden_size, config.vocab_size)

        # Precompute RoPE tables
        cos_cache, sin_cache = build_rope_cache(
            config.max_position_embeddings, config.head_dim, config.rope_theta)
        self.register_buffer("cos_cache", cos_cache, persistent=False)
        self.register_buffer("sin_cache", sin_cache, persistent=False)

        # Disable gradients (inference-only)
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
            kv_caches: updated caches
        """
        B, N = input_ids.shape
        x = self.embed(input_ids)

        new_kv_caches = []
        for i, layer in enumerate(self.layers):
            kc = kv_caches[i][0] if kv_caches else None
            vc = kv_caches[i][1] if kv_caches else None

            x, kc, vc = layer(
                x, self.cos_cache, self.sin_cache,
                k_cache=kc, v_cache=vc, start_pos=start_pos)
            new_kv_caches.append((kc, vc))

        x = self.final_norm(x)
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
        input_ids: torch.Tensor,
        max_new_tokens: int = 128,
        temperature: float = 0.7,
        top_k: int = 50,
        eos_token_id: int = 2,
    ) -> torch.Tensor:
        """Autoregressive text generation with KV-cache."""
        device = input_ids.device
        B, prompt_len = input_ids.shape
        assert B == 1, "Generation currently supports batch_size=1"

        kv_caches = self.allocate_kv_caches(B, device=device)
        generated = input_ids.clone()

        # Prefill
        logits, kv_caches = self.forward(input_ids, kv_caches, start_pos=0)
        next_logits = logits[:, -1, :]
        next_token = self._sample(next_logits, temperature, top_k)
        generated = torch.cat([generated, next_token], dim=1)

        # Decode one at a time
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
        probs = torch.ops.custom_ops.fused_softmax(logits.contiguous())
        if top_k > 0 and top_k < probs.size(-1):
            top_vals, top_idx = torch.topk(probs, top_k, dim=-1)
            top_vals = top_vals / top_vals.sum(dim=-1, keepdim=True)
            sample_idx = torch.multinomial(top_vals, num_samples=1)
            next_token = top_idx.gather(-1, sample_idx)
        else:
            next_token = torch.multinomial(probs, num_samples=1)
        return next_token

    # ── INT8 quantization ───────────────────────────────────────────
    def quantize_weights(self):
        """Quantize all CustomLinear layers to W8A16 INT8."""
        count = 0
        for module in self.modules():
            if isinstance(module, CustomLinear):
                module.quantize()
                count += 1
        print(f"  Quantized {count} linear layers to INT8")
        return self

    # ── Summary ─────────────────────────────────────────────────────
    def print_model_summary(self):
        """Print a summary of the model architecture."""
        total_params = sum(p.numel() for p in self.parameters())
        total_bufs = sum(b.numel() for b in self.buffers())
        total = total_params + total_bufs

        # Active params per token (only top-K experts)
        # Attention + Norm params are always active
        attn_per_layer = (
            self.config.hidden_size * self.config.num_attention_heads * self.config.head_dim  # Q
            + self.config.hidden_size * self.config.num_key_value_heads * self.config.head_dim * 2  # K, V
            + self.config.num_attention_heads * self.config.head_dim * self.config.hidden_size  # O
        )
        expert_per = (
            self.config.hidden_size * self.config.intermediate_size * 3  # gate, up, down
        )
        active_per_layer = attn_per_layer + expert_per * self.config.num_experts_per_tok
        active_total = (
            self.config.vocab_size * self.config.hidden_size  # embed
            + active_per_layer * self.config.num_hidden_layers
            + self.config.hidden_size  # final norm
            + self.config.hidden_size * self.config.vocab_size  # lm_head
        )

        print(f"  ╔═══════════════════════════════════════════╗")
        print(f"  ║  Mixtral MoE Model Summary                ║")
        print(f"  ╠═══════════════════════════════════════════╣")
        print(f"  ║  Layers:        {self.config.num_hidden_layers:>6}                    ║")
        print(f"  ║  Hidden dim:    {self.config.hidden_size:>6}                    ║")
        print(f"  ║  Attn heads:    {self.config.num_attention_heads:>6} (KV: {self.config.num_key_value_heads})            ║")
        print(f"  ║  Experts:       {self.config.num_experts:>6} (top-{self.config.num_experts_per_tok})              ║")
        print(f"  ║  Expert FFN:    {self.config.intermediate_size:>6}                    ║")
        print(f"  ║  Total params:  {total/1e9:>6.2f}B                   ║")
        print(f"  ║  Active/token:  {active_total/1e9:>6.2f}B                   ║")
        print(f"  ║  Memory (fp32): {total * 4 / (1024**3):>6.2f} GB                ║")
        print(f"  ╚═══════════════════════════════════════════╝")


# =====================================================================
#  Weight loading from HuggingFace Mixtral
# =====================================================================
def load_hf_mixtral_weights(
    model: CustomMixtralForCausalLM,
    hf_model_name_or_path: str,
    device: str = "cpu",
) -> CustomMixtralForCausalLM:
    """
    Load weights from a HuggingFace Mixtral model.

    Supports: Mixtral-8x7B-v0.1, Mixtral-8x7B-Instruct-v0.1, Mixtral-8x22B, etc.
    """
    from transformers import AutoModelForCausalLM

    print(f"  Loading HuggingFace model: {hf_model_name_or_path}")
    print(f"  (this may download many GB on first run)")

    hf_model = AutoModelForCausalLM.from_pretrained(
        hf_model_name_or_path,
        torch_dtype=torch.float32,
        device_map="cpu",
        low_cpu_mem_usage=True,
    )
    hf_sd = hf_model.state_dict()

    # Embedding
    model.embed.weight.data.copy_(hf_sd["model.embed_tokens.weight"])

    for i in range(model.config.num_hidden_layers):
        prefix = f"model.layers.{i}"
        layer = model.layers[i]

        # Attention projections (HF: (out, in) → ours: (in, out))
        layer.attn.q_proj.load_hf_weight(hf_sd[f"{prefix}.self_attn.q_proj.weight"])
        layer.attn.k_proj.load_hf_weight(hf_sd[f"{prefix}.self_attn.k_proj.weight"])
        layer.attn.v_proj.load_hf_weight(hf_sd[f"{prefix}.self_attn.v_proj.weight"])
        layer.attn.o_proj.load_hf_weight(hf_sd[f"{prefix}.self_attn.o_proj.weight"])

        # RMSNorm weights
        layer.attn_norm.weight.data.copy_(
            hf_sd[f"{prefix}.input_layernorm.weight"])
        layer.ffn_norm.weight.data.copy_(
            hf_sd[f"{prefix}.post_attention_layernorm.weight"])

        # MoE router gate weight
        # HF stores: block_sparse_moe.gate.weight as (num_experts, hidden_size)
        # We store: gate_weight as (hidden_size, num_experts) → transpose
        gate_key = f"{prefix}.block_sparse_moe.gate.weight"
        layer.moe.gate_weight.data.copy_(hf_sd[gate_key].t().contiguous())

        # Expert weights
        for e in range(model.config.num_experts):
            expert = layer.moe.experts[e]
            ep = f"{prefix}.block_sparse_moe.experts.{e}"
            # HF Mixtral experts: w1=gate_proj, w2=down_proj, w3=up_proj
            expert.gate_proj.load_hf_weight(hf_sd[f"{ep}.w1.weight"])
            expert.down_proj.load_hf_weight(hf_sd[f"{ep}.w2.weight"])
            expert.up_proj.load_hf_weight(hf_sd[f"{ep}.w3.weight"])

    # Final norm + LM head
    model.final_norm.weight.data.copy_(hf_sd["model.norm.weight"])
    model.lm_head.load_hf_weight(hf_sd["lm_head.weight"])

    # Move to target device
    model = model.to(device)
    model.cos_cache = model.cos_cache.to(device)
    model.sin_cache = model.sin_cache.to(device)

    del hf_model, hf_sd
    if device == "cuda":
        torch.cuda.empty_cache()

    param_count = sum(p.numel() for p in model.parameters())
    buf_count = sum(b.numel() for b in model.buffers())
    mem_gb = (param_count + buf_count) * 4 / (1024 ** 3)
    print(f"  ✓ Loaded {(param_count + buf_count) / 1e9:.1f}B parameters ({mem_gb:.1f} GB fp32)")

    return model
