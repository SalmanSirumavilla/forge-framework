"""
test_custom_ops.py
──────────────────
Tests for the custom ops that are baked INTO PyTorch itself.

After building & installing the custom PyTorch wheel, every op is
available under  torch.ops.custom_ops.<name>  — no extra import needed.

Works on BOTH:
  • CUDA builds  → runs GPU + CPU tests
  • CPU-only builds → runs CPU tests only

Usage:
    python test_custom_ops.py
"""

import torch
import torch.nn as nn
import math
import custom_ops_lib  # noqa: F401 — loads the .so, triggers TORCH_LIBRARY registration

HAS_CUDA = torch.cuda.is_available()


def _reference_attention(Q, K, V, scale):
    """Standard attention for comparison: softmax(Q @ K^T * scale) @ V"""
    # Q, K, V: (B, H, N, d)
    scores = torch.matmul(Q, K.transpose(-2, -1)) * scale   # (B, H, N, N)
    weights = torch.softmax(scores, dim=-1)
    return torch.matmul(weights, V)

# =====================================================================
#  Verify the ops are registered in the dispatcher
# =====================================================================
def check_registration():
    """Make sure torch.ops.custom_ops exists and has all expected ops."""
    ns = torch.ops.custom_ops
    expected = ["vector_add", "vector_mul", "relu_forward",
                "sigmoid_forward", "scalar_mul", "matmul",
                "flash_attention", "rms_norm", "rope",
                "silu", "swiglu", "fused_softmax",
                "kv_cache_update", "quantized_matmul",
                "moe_gate_topk", "moe_expert_aggregate"]
    for name in expected:
        assert hasattr(ns, name), f"Op 'custom_ops.{name}' NOT registered!"
    print(f"  ✓ All {len(expected)} ops registered in torch.ops.custom_ops")


# =====================================================================
#  Individual kernel tests  (CUDA)
# =====================================================================
def test_vector_add():
    a = torch.ones(1024, device="cuda")
    b = torch.ones(1024, device="cuda")
    c = torch.ops.custom_ops.vector_add(a, b)
    assert torch.allclose(c, torch.full_like(c, 2.0))
    print("  ✓ vector_add      – PASSED  (CUDA)")


def test_vector_mul():
    a = torch.full((1024,), 3.0, device="cuda")
    b = torch.full((1024,), 4.0, device="cuda")
    c = torch.ops.custom_ops.vector_mul(a, b)
    assert torch.allclose(c, torch.full_like(c, 12.0))
    print("  ✓ vector_mul      – PASSED  (CUDA)")


def test_relu():
    x = torch.tensor([-1.0, 0.0, 1.0, -0.5, 2.0], device="cuda")
    out = torch.ops.custom_ops.relu_forward(x)
    expected = torch.tensor([0.0, 0.0, 1.0, 0.0, 2.0], device="cuda")
    assert torch.allclose(out, expected)
    print("  ✓ relu_forward    – PASSED  (CUDA)")


def test_sigmoid():
    x = torch.zeros(1024, device="cuda")
    out = torch.ops.custom_ops.sigmoid_forward(x)
    assert torch.allclose(out, torch.full_like(out, 0.5), atol=1e-6)
    print("  ✓ sigmoid_forward – PASSED  (CUDA)")


def test_scalar_mul():
    x = torch.full((1024,), 4.0, device="cuda")
    out = torch.ops.custom_ops.scalar_mul(x, 0.25)
    assert torch.allclose(out, torch.ones_like(out))
    print("  ✓ scalar_mul      – PASSED  (CUDA)")


def test_matmul():
    M, K, N = 64, 128, 32
    A = torch.randn(M, K, device="cuda")
    B = torch.randn(K, N, device="cuda")
    C_custom = torch.ops.custom_ops.matmul(A, B)
    C_torch = torch.mm(A, B)
    assert torch.allclose(C_custom, C_torch, atol=1e-3)
    print("  ✓ matmul          – PASSED  (CUDA)")


def test_flash_attention():
    B, H, N, d = 2, 4, 64, 32
    Q = torch.randn(B, H, N, d, device="cuda")
    K = torch.randn(B, H, N, d, device="cuda")
    V = torch.randn(B, H, N, d, device="cuda")
    scale = 1.0 / math.sqrt(d)
    O_custom = torch.ops.custom_ops.flash_attention(Q, K, V, scale)
    O_ref    = _reference_attention(Q, K, V, scale)
    assert torch.allclose(O_custom, O_ref, atol=1e-3), \
        f"Max diff: {(O_custom - O_ref).abs().max().item()}"
    print("  ✓ flash_attention  – PASSED  (CUDA)")


def test_flash_attention_long_seq():
    """Test with a longer sequence to exercise multiple KV-tile iterations."""
    B, H, N, d = 1, 2, 256, 64
    Q = torch.randn(B, H, N, d, device="cuda")
    K = torch.randn(B, H, N, d, device="cuda")
    V = torch.randn(B, H, N, d, device="cuda")
    scale = 1.0 / math.sqrt(d)
    O_custom = torch.ops.custom_ops.flash_attention(Q, K, V, scale)
    O_ref    = _reference_attention(Q, K, V, scale)
    assert torch.allclose(O_custom, O_ref, atol=1e-2), \
        f"Max diff: {(O_custom - O_ref).abs().max().item()}"
    print("  ✓ flash_attention  – PASSED  (CUDA, N=256)")


# =====================================================================
#  C++ CPU kernel tests  (always available)
# =====================================================================
def test_cpu_vector_add():
    a = torch.ones(1024)
    b = torch.ones(1024)
    c = torch.ops.custom_ops.vector_add(a, b)
    assert torch.allclose(c, torch.full_like(c, 2.0))
    print("  ✓ vector_add      – PASSED  (CPU/C++)")


def test_cpu_vector_mul():
    a = torch.full((1024,), 3.0)
    b = torch.full((1024,), 4.0)
    c = torch.ops.custom_ops.vector_mul(a, b)
    assert torch.allclose(c, torch.full_like(c, 12.0))
    print("  ✓ vector_mul      – PASSED  (CPU/C++)")


def test_cpu_relu():
    x = torch.tensor([-1.0, 0.0, 1.0, -0.5, 2.0])
    out = torch.ops.custom_ops.relu_forward(x)
    expected = torch.tensor([0.0, 0.0, 1.0, 0.0, 2.0])
    assert torch.allclose(out, expected)
    print("  ✓ relu_forward    – PASSED  (CPU/C++)")


def test_cpu_sigmoid():
    x = torch.zeros(1024)
    out = torch.ops.custom_ops.sigmoid_forward(x)
    assert torch.allclose(out, torch.full_like(out, 0.5), atol=1e-6)
    print("  ✓ sigmoid_forward – PASSED  (CPU/C++)")


def test_cpu_scalar_mul():
    x = torch.full((1024,), 4.0)
    out = torch.ops.custom_ops.scalar_mul(x, 0.25)
    assert torch.allclose(out, torch.ones_like(out))
    print("  ✓ scalar_mul      – PASSED  (CPU/C++)")


def test_cpu_matmul():
    M, K, N = 64, 128, 32
    A = torch.randn(M, K)
    B = torch.randn(K, N)
    C_custom = torch.ops.custom_ops.matmul(A, B)
    C_torch  = torch.mm(A, B)
    assert torch.allclose(C_custom, C_torch, atol=1e-3)
    print("  ✓ matmul          – PASSED  (CPU/C++)")


def test_cpu_flash_attention():
    B, H, N, d = 2, 4, 64, 32
    Q = torch.randn(B, H, N, d)
    K = torch.randn(B, H, N, d)
    V = torch.randn(B, H, N, d)
    scale = 1.0 / math.sqrt(d)
    O_custom = torch.ops.custom_ops.flash_attention(Q, K, V, scale)
    O_ref    = _reference_attention(Q, K, V, scale)
    assert torch.allclose(O_custom, O_ref, atol=1e-3), \
        f"Max diff: {(O_custom - O_ref).abs().max().item()}"
    print("  ✓ flash_attention  – PASSED  (CPU/C++)")


def test_cpu_flash_attention_long_seq():
    B, H, N, d = 1, 2, 128, 64
    Q = torch.randn(B, H, N, d)
    K = torch.randn(B, H, N, d)
    V = torch.randn(B, H, N, d)
    scale = 1.0 / math.sqrt(d)
    O_custom = torch.ops.custom_ops.flash_attention(Q, K, V, scale)
    O_ref    = _reference_attention(Q, K, V, scale)
    assert torch.allclose(O_custom, O_ref, atol=1e-2), \
        f"Max diff: {(O_custom - O_ref).abs().max().item()}"
    print("  ✓ flash_attention  – PASSED  (CPU/C++, N=128)")


def test_cpu_flash_attention_decode():
    """Test autoregressive decode path: Nq=1, Nkv=32 (KV-cache scenario)."""
    B, H, Nq, Nkv, d = 1, 4, 1, 32, 64
    Q = torch.randn(B, H, Nq, d)
    K = torch.randn(B, H, Nkv, d)
    V = torch.randn(B, H, Nkv, d)
    scale = 1.0 / math.sqrt(d)
    O_custom = torch.ops.custom_ops.flash_attention(Q, K, V, scale)
    O_ref    = _reference_attention(Q, K, V, scale)
    assert O_custom.shape == (B, H, Nq, d), f"Output shape {O_custom.shape} != expected {(B, H, Nq, d)}"
    assert torch.allclose(O_custom, O_ref, atol=1e-2), \
        f"Max diff: {(O_custom - O_ref).abs().max().item()}"
    print("  ✓ flash_attention  – PASSED  (CPU/C++, decode Nq=1 Nkv=32)")


def _reference_rms_norm(x, weight, eps):
    """Reference RMSNorm: x * weight / sqrt(mean(x^2) + eps)"""
    rms = torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)
    return x / rms * weight


def test_rms_norm():
    B, N, D = 2, 128, 256
    x = torch.randn(B, N, D, device="cuda")
    weight = torch.ones(D, device="cuda")
    eps = 1e-6
    out = torch.ops.custom_ops.rms_norm(x, weight, eps)
    ref = _reference_rms_norm(x, weight, eps)
    assert torch.allclose(out, ref, atol=1e-5), \
        f"Max diff: {(out - ref).abs().max().item()}"
    print("  ✓ rms_norm        – PASSED  (CUDA)")


def test_rms_norm_with_weight():
    B, N, D = 1, 64, 128
    x = torch.randn(B, N, D, device="cuda")
    weight = torch.randn(D, device="cuda").abs() + 0.1
    eps = 1e-5
    out = torch.ops.custom_ops.rms_norm(x, weight, eps)
    ref = _reference_rms_norm(x, weight, eps)
    assert torch.allclose(out, ref, atol=1e-4), \
        f"Max diff: {(out - ref).abs().max().item()}"
    print("  ✓ rms_norm (γ≠1) – PASSED  (CUDA)")


def test_cpu_rms_norm():
    B, N, D = 2, 128, 256
    x = torch.randn(B, N, D)
    weight = torch.ones(D)
    eps = 1e-6
    out = torch.ops.custom_ops.rms_norm(x, weight, eps)
    ref = _reference_rms_norm(x, weight, eps)
    assert torch.allclose(out, ref, atol=1e-5), \
        f"Max diff: {(out - ref).abs().max().item()}"
    print("  ✓ rms_norm        – PASSED  (CPU/C++)")


def test_cpu_rms_norm_with_weight():
    B, N, D = 1, 64, 128
    x = torch.randn(B, N, D)
    weight = torch.randn(D).abs() + 0.1
    eps = 1e-5
    out = torch.ops.custom_ops.rms_norm(x, weight, eps)
    ref = _reference_rms_norm(x, weight, eps)
    assert torch.allclose(out, ref, atol=1e-4), \
        f"Max diff: {(out - ref).abs().max().item()}"
    print("  ✓ rms_norm (γ≠1) – PASSED  (CPU/C++)")


def _reference_rope(x, cos_cache, sin_cache):
    """Reference RoPE: rotate pairs of dims."""
    # x: (B, N, H, D),  cos/sin: (N, D/2)
    B, N, H, D = x.shape
    x0 = x[..., 0::2]   # (B, N, H, D/2)
    x1 = x[..., 1::2]   # (B, N, H, D/2)
    cos = cos_cache[:N, :].unsqueeze(0).unsqueeze(2)  # (1, N, 1, D/2)
    sin = sin_cache[:N, :].unsqueeze(0).unsqueeze(2)
    out = torch.empty_like(x)
    out[..., 0::2] = x0 * cos - x1 * sin
    out[..., 1::2] = x0 * sin + x1 * cos
    return out


def _make_rope_cache(max_seq, half_d, base=10000.0, device="cpu"):
    """Precompute cos/sin tables for RoPE."""
    theta = 1.0 / (base ** (torch.arange(0, half_d, dtype=torch.float32, device=device) / half_d))
    positions = torch.arange(max_seq, dtype=torch.float32, device=device)
    freqs = torch.outer(positions, theta)   # (max_seq, half_d)
    return freqs.cos(), freqs.sin()


def test_rope():
    B, N, H, D = 2, 64, 8, 64
    x = torch.randn(B, N, H, D, device="cuda")
    cos_c, sin_c = _make_rope_cache(N, D // 2, device="cuda")
    out = torch.ops.custom_ops.rope(x, cos_c, sin_c)
    ref = _reference_rope(x, cos_c, sin_c)
    assert torch.allclose(out, ref, atol=1e-5), \
        f"Max diff: {(out - ref).abs().max().item()}"
    print("  ✓ rope             – PASSED  (CUDA)")


def test_cpu_rope():
    B, N, H, D = 2, 64, 8, 64
    x = torch.randn(B, N, H, D)
    cos_c, sin_c = _make_rope_cache(N, D // 2)
    out = torch.ops.custom_ops.rope(x, cos_c, sin_c)
    ref = _reference_rope(x, cos_c, sin_c)
    assert torch.allclose(out, ref, atol=1e-5), \
        f"Max diff: {(out - ref).abs().max().item()}"
    print("  ✓ rope             – PASSED  (CPU/C++)")


def test_silu():
    x = torch.randn(2048, device="cuda")
    out = torch.ops.custom_ops.silu(x)
    ref = x * torch.sigmoid(x)
    assert torch.allclose(out, ref, atol=1e-5), \
        f"Max diff: {(out - ref).abs().max().item()}"
    print("  ✓ silu             – PASSED  (CUDA)")


def test_swiglu():
    gate = torch.randn(4, 512, device="cuda")
    up   = torch.randn(4, 512, device="cuda")
    out = torch.ops.custom_ops.swiglu(gate, up)
    ref = (gate * torch.sigmoid(gate)) * up
    assert torch.allclose(out, ref, atol=1e-5), \
        f"Max diff: {(out - ref).abs().max().item()}"
    print("  ✓ swiglu           – PASSED  (CUDA)")


def test_cpu_silu():
    x = torch.randn(2048)
    out = torch.ops.custom_ops.silu(x)
    ref = x * torch.sigmoid(x)
    assert torch.allclose(out, ref, atol=1e-5), \
        f"Max diff: {(out - ref).abs().max().item()}"
    print("  ✓ silu             – PASSED  (CPU/C++)")


def test_cpu_swiglu():
    gate = torch.randn(4, 512)
    up   = torch.randn(4, 512)
    out = torch.ops.custom_ops.swiglu(gate, up)
    ref = (gate * torch.sigmoid(gate)) * up
    assert torch.allclose(out, ref, atol=1e-5), \
        f"Max diff: {(out - ref).abs().max().item()}"
    print("  ✓ swiglu           – PASSED  (CPU/C++)")


def test_fused_softmax():
    x = torch.randn(8, 1024, device="cuda")
    out = torch.ops.custom_ops.fused_softmax(x)
    ref = torch.softmax(x, dim=-1)
    assert torch.allclose(out, ref, atol=1e-5), \
        f"Max diff: {(out - ref).abs().max().item()}"
    print("  ✓ fused_softmax    – PASSED  (CUDA)")


def test_fused_softmax_4d():
    x = torch.randn(2, 8, 64, 64, device="cuda")
    out = torch.ops.custom_ops.fused_softmax(x)
    ref = torch.softmax(x, dim=-1)
    assert torch.allclose(out, ref, atol=1e-5), \
        f"Max diff: {(out - ref).abs().max().item()}"
    print("  ✓ fused_softmax 4D – PASSED  (CUDA)")


def test_cpu_fused_softmax():
    x = torch.randn(8, 1024)
    out = torch.ops.custom_ops.fused_softmax(x)
    ref = torch.softmax(x, dim=-1)
    assert torch.allclose(out, ref, atol=1e-5), \
        f"Max diff: {(out - ref).abs().max().item()}"
    print("  ✓ fused_softmax    – PASSED  (CPU/C++)")


def test_kv_cache_update():
    B, H, max_seq, D = 2, 8, 512, 64
    cache = torch.zeros(B, H, max_seq, D, device="cuda")
    # Write 3 tokens at position 10
    new_kv = torch.randn(B, H, 3, D, device="cuda")
    out = torch.ops.custom_ops.kv_cache_update(cache, new_kv, 10)
    assert torch.allclose(out[:, :, 10:13, :], new_kv)
    assert torch.allclose(out[:, :, :10, :], torch.zeros(B, H, 10, D, device="cuda"))
    print("  ✓ kv_cache_update  – PASSED  (CUDA)")


def test_kv_cache_update_sequential():
    """Simulate autoregressive decoding: write one token at a time."""
    B, H, max_seq, D = 1, 4, 64, 32
    cache = torch.zeros(B, H, max_seq, D, device="cuda")
    for pos in range(5):
        new_tok = torch.randn(B, H, 1, D, device="cuda")
        cache = torch.ops.custom_ops.kv_cache_update(cache, new_tok, pos)
        assert torch.allclose(cache[:, :, pos:pos+1, :], new_tok)
    print("  ✓ kv_cache seq     – PASSED  (CUDA)")


def test_cpu_kv_cache_update():
    B, H, max_seq, D = 2, 8, 512, 64
    cache = torch.zeros(B, H, max_seq, D)
    new_kv = torch.randn(B, H, 3, D)
    out = torch.ops.custom_ops.kv_cache_update(cache, new_kv, 10)
    assert torch.allclose(out[:, :, 10:13, :], new_kv)
    assert torch.allclose(out[:, :, :10, :], torch.zeros(B, H, 10, D))
    print("  ✓ kv_cache_update  – PASSED  (CPU/C++)")


def test_quantized_matmul():
    M, K, N = 32, 128, 64
    x = torch.randn(M, K, device="cuda")
    # Simulate quantized weights: float → int8 with per-column scale
    w_float = torch.randn(K, N, device="cuda")
    scale = w_float.abs().max(dim=0).values / 127.0
    w_int8 = (w_float / scale.unsqueeze(0)).clamp(-128, 127).to(torch.int8)
    out = torch.ops.custom_ops.quantized_matmul(x, w_int8, scale)
    # Reference: dequantize then multiply
    w_deq = w_int8.float() * scale.unsqueeze(0)
    ref = torch.mm(x, w_deq)
    assert torch.allclose(out, ref, atol=1e-2), \
        f"Max diff: {(out - ref).abs().max().item()}"
    print("  ✓ quantized_matmul – PASSED  (CUDA)")


def test_cpu_quantized_matmul():
    M, K, N = 32, 128, 64
    x = torch.randn(M, K)
    w_float = torch.randn(K, N)
    scale = w_float.abs().max(dim=0).values / 127.0
    w_int8 = (w_float / scale.unsqueeze(0)).clamp(-128, 127).to(torch.int8)
    out = torch.ops.custom_ops.quantized_matmul(x, w_int8, scale)
    w_deq = w_int8.float() * scale.unsqueeze(0)
    ref = torch.mm(x, w_deq)
    assert torch.allclose(out, ref, atol=1e-2), \
        f"Max diff: {(out - ref).abs().max().item()}"
    print("  ✓ quantized_matmul – PASSED  (CPU/C++)")


def _reference_moe_gate(x, gate_weight, top_k):
    """Reference MoE gating: softmax(x @ gate_weight) → top-K."""
    logits = torch.mm(x, gate_weight)           # (T, E)
    probs = torch.softmax(logits, dim=-1)       # (T, E)
    top_vals, top_idx = torch.topk(probs, top_k, dim=-1)  # (T, K)
    # Renormalise
    top_vals = top_vals / top_vals.sum(dim=-1, keepdim=True)
    return top_idx.to(torch.int32), top_vals


def test_moe_gate_topk():
    T, H, E, K = 16, 128, 8, 2
    x = torch.randn(T, H, device="cuda")
    gate_w = torch.randn(H, E, device="cuda")
    idx, w = torch.ops.custom_ops.moe_gate_topk(x, gate_w, E, K)
    assert idx.shape == (T, K) and w.shape == (T, K)
    # Check that weights are normalised (sum to 1)
    w_sum = w.sum(dim=-1)
    assert torch.allclose(w_sum, torch.ones_like(w_sum), atol=1e-4), \
        f"Weights don't sum to 1: {w_sum}"
    # Check that selected indices are in range
    assert (idx >= 0).all() and (idx < E).all()
    # Compare with reference
    ref_idx, ref_w = _reference_moe_gate(x, gate_w, K)
    # Top-K indices should match (same experts selected)
    for t in range(T):
        custom_set = set(idx[t].tolist())
        ref_set = set(ref_idx[t].tolist())
        assert custom_set == ref_set, f"Token {t}: custom={custom_set} vs ref={ref_set}"
    print("  ✓ moe_gate_topk    – PASSED  (CUDA)")


def test_moe_expert_aggregate():
    T, E, D, K = 8, 4, 64, 2
    expert_outputs = torch.randn(T, E, D, device="cuda")
    # Create valid indices and weights
    expert_indices = torch.randint(0, E, (T, K), device="cuda", dtype=torch.int32)
    expert_weights = torch.rand(T, K, device="cuda")
    expert_weights = expert_weights / expert_weights.sum(dim=-1, keepdim=True)
    out = torch.ops.custom_ops.moe_expert_aggregate(
        expert_outputs, expert_weights, expert_indices)
    assert out.shape == (T, D)
    # Compare with manual reference
    ref = torch.zeros(T, D, device="cuda")
    for t in range(T):
        for k in range(K):
            eidx = expert_indices[t, k].item()
            ref[t] += expert_weights[t, k] * expert_outputs[t, eidx]
    assert torch.allclose(out, ref, atol=1e-4), \
        f"Max diff: {(out - ref).abs().max().item()}"
    print("  ✓ moe_expert_agg   – PASSED  (CUDA)")


def test_cpu_moe_gate_topk():
    T, H, E, K = 16, 128, 8, 2
    x = torch.randn(T, H)
    gate_w = torch.randn(H, E)
    idx, w = torch.ops.custom_ops.moe_gate_topk(x, gate_w, E, K)
    assert idx.shape == (T, K) and w.shape == (T, K)
    w_sum = w.sum(dim=-1)
    assert torch.allclose(w_sum, torch.ones_like(w_sum), atol=1e-4)
    ref_idx, ref_w = _reference_moe_gate(x, gate_w, K)
    for t in range(T):
        assert set(idx[t].tolist()) == set(ref_idx[t].tolist())
    print("  ✓ moe_gate_topk    – PASSED  (CPU/C++)")


def test_cpu_moe_expert_aggregate():
    T, E, D, K = 8, 4, 64, 2
    expert_outputs = torch.randn(T, E, D)
    expert_indices = torch.randint(0, E, (T, K), dtype=torch.int32)
    expert_weights = torch.rand(T, K)
    expert_weights = expert_weights / expert_weights.sum(dim=-1, keepdim=True)
    out = torch.ops.custom_ops.moe_expert_aggregate(
        expert_outputs, expert_weights, expert_indices)
    ref = torch.zeros(T, D)
    for t in range(T):
        for k in range(K):
            eidx = expert_indices[t, k].item()
            ref[t] += expert_weights[t, k] * expert_outputs[t, eidx]
    assert torch.allclose(out, ref, atol=1e-4)
    print("  ✓ moe_expert_agg   – PASSED  (CPU/C++)")


# =====================================================================
# =====================================================================
class CustomOpsModel(nn.Module):
    """
    Pipeline:
      1. z = vector_add(x, y)
      2. z = relu_forward(z)
      3. z = scalar_mul(z, 0.5)
      4. z = sigmoid_forward(z)
      5. z = vector_mul(z, y)
    """

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        z = torch.ops.custom_ops.vector_add(x, y)
        z = torch.ops.custom_ops.relu_forward(z)
        z = torch.ops.custom_ops.scalar_mul(z, 0.5)
        z = torch.ops.custom_ops.sigmoid_forward(z)
        z = torch.ops.custom_ops.vector_mul(z, y)
        return z


class CustomGemmModel(nn.Module):
    """
    Linear transform using the custom GEMM kernel.
    """

    def __init__(self, in_features: int, out_features: int, device: str = "cpu"):
        super().__init__()
        self.weight = nn.Parameter(
            torch.randn(in_features, out_features, device=device)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.ops.custom_ops.matmul(x, self.weight)


def test_model_pipeline_cpu():
    model = CustomOpsModel()
    x = torch.randn(2048)
    y = torch.ones(2048)
    out = model(x, y)
    assert out.shape == x.shape
    print("  ✓ CustomOpsModel  – PASSED  (CPU)")


def test_gemm_model_cpu():
    model = CustomGemmModel(128, 64, device="cpu")
    x = torch.randn(16, 128)
    out = model(x)
    assert out.shape == (16, 64), f"Expected (16,64), got {out.shape}"
    print("  ✓ CustomGemmModel – PASSED  (CPU)")


def test_model_pipeline_cuda():
    model = CustomOpsModel().cuda()
    x = torch.randn(2048, device="cuda")
    y = torch.ones(2048, device="cuda")
    out = model(x, y)
    assert out.shape == x.shape
    print("  ✓ CustomOpsModel  – PASSED  (CUDA)")


def test_gemm_model_cuda():
    model = CustomGemmModel(128, 64, device="cuda").cuda()
    x = torch.randn(16, 128, device="cuda")
    out = model(x)
    assert out.shape == (16, 64), f"Expected (16,64), got {out.shape}"
    print("  ✓ CustomGemmModel – PASSED  (CUDA)")


# =====================================================================
#  Main
# =====================================================================
if __name__ == "__main__":
    print("=" * 60)
    print("  Custom PyTorch Ops – Integrated Test Suite")
    print("  (ops live inside torch.ops.custom_ops.*)")
    print(f"  CUDA available: {HAS_CUDA}")
    print("=" * 60)

    check_registration()

    # ── C++ CPU kernel tests (always run) ──
    print()
    print("  --- C++ CPU Kernels ---")
    test_cpu_vector_add()
    test_cpu_vector_mul()
    test_cpu_relu()
    test_cpu_sigmoid()
    test_cpu_scalar_mul()
    test_cpu_matmul()
    test_cpu_flash_attention()
    test_cpu_flash_attention_long_seq()
    test_cpu_flash_attention_decode()
    test_cpu_rms_norm()
    test_cpu_rms_norm_with_weight()
    test_cpu_rope()
    test_cpu_silu()
    test_cpu_swiglu()
    test_cpu_fused_softmax()
    test_cpu_kv_cache_update()
    test_cpu_quantized_matmul()
    test_cpu_moe_gate_topk()
    test_cpu_moe_expert_aggregate()

    # ── CPU model tests (always run) ──
    print()
    print("  --- CPU Model Tests ---")
    test_model_pipeline_cpu()
    test_gemm_model_cpu()

    # ── CUDA kernel tests (only when GPU is available) ──
    if HAS_CUDA:
        print()
        print("  --- CUDA Kernels ---")
        test_vector_add()
        test_vector_mul()
        test_relu()
        test_sigmoid()
        test_scalar_mul()
        test_matmul()
        test_flash_attention()
        test_flash_attention_long_seq()
        test_rms_norm()
        test_rms_norm_with_weight()
        test_rope()
        test_silu()
        test_swiglu()
        test_fused_softmax()
        test_fused_softmax_4d()
        test_kv_cache_update()
        test_kv_cache_update_sequential()
        test_quantized_matmul()
        test_moe_gate_topk()
        test_moe_expert_aggregate()

        print()
        print("  --- CUDA Model Tests ---")
        test_model_pipeline_cuda()
        test_gemm_model_cuda()
    else:
        print()
        print("  ⚠ Skipping CUDA tests (no GPU detected)")

    print()
    print("=" * 60)
    print("  ALL TESTS PASSED ✅")
    print("=" * 60)
