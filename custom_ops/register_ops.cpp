/*
 * register_ops.cpp
 * ────────────────
 * Defines the operator schemas for all custom ops using TORCH_LIBRARY.
 *
 * This file is compiled INTO PyTorch itself.  After building, the ops
 * are first-class citizens of the dispatcher and accessible as:
 *
 *   torch.ops.custom_ops.vector_add(a, b)
 *   torch.ops.custom_ops.vector_mul(a, b)
 *   torch.ops.custom_ops.relu_forward(x)
 *   torch.ops.custom_ops.sigmoid_forward(x)
 *   torch.ops.custom_ops.scalar_mul(x, scalar)
 *   torch.ops.custom_ops.matmul(A, B)
 *   torch.ops.custom_ops.flash_attention(Q, K, V, scale)
 *
 * The actual kernel implementations (CUDA and CPU) are provided in
 * separate TORCH_LIBRARY_IMPL blocks (cuda_kernels.cu / cpu_ops.cpp).
 */

#include <torch/library.h>
#include <pybind11/pybind11.h>

// ── Minimal PyInit so `import custom_ops_lib` works in all PyTorch versions ──
// The real ops are registered via TORCH_LIBRARY below; the pybind11 module
// is intentionally empty — its only purpose is to satisfy Python's import
// mechanism so that loading the .so triggers TORCH_LIBRARY registration.
PYBIND11_MODULE(custom_ops_lib, m) {
    m.doc() = "Forge custom ops (19 ops registered via TORCH_LIBRARY)";
}

TORCH_LIBRARY(custom_ops, m) {
    // ── element-wise binary ops ──
    m.def("vector_add(Tensor a, Tensor b) -> Tensor");
    m.def("vector_mul(Tensor a, Tensor b) -> Tensor");

    // ── element-wise activations ──
    m.def("relu_forward(Tensor x) -> Tensor");
    m.def("sigmoid_forward(Tensor x) -> Tensor");

    // ── scalar ops ──
    m.def("scalar_mul(Tensor x, float scalar) -> Tensor");

    // ── linear algebra ──
    m.def("matmul(Tensor A, Tensor B) -> Tensor");

    // ── attention ──
    //   Flash Attention:  O = softmax(Q @ K^T / scale) @ V
    //   Q is (B, H, N, d),  K is (B, H, N, d),  V is (B, H, N, d)
    //   Returns O (B, H, N, d)
    //   Uses tiled online-softmax — never materialises the N×N attention matrix.
    m.def("flash_attention(Tensor Q, Tensor K, Tensor V, float scale) -> Tensor");

    // ── normalization ──
    //   RMSNorm(x, γ, ε) = x · γ / √( mean(x²) + ε )
    //   Used by LLaMA, Mistral, Gemma, Qwen, DeepSeek, …
    m.def("rms_norm(Tensor x, Tensor weight, float eps) -> Tensor");

    // ── positional encoding ──
    //   RoPE: rotates pairs of dims in Q/K by position-dependent angles.
    //   x is (B, N, H, D),  cos/sin are (N, D/2)
    m.def("rope(Tensor x, Tensor cos, Tensor sin) -> Tensor");

    // ── activations / gated FFN ──
    //   SiLU (Swish): x * sigmoid(x)
    m.def("silu(Tensor x) -> Tensor");
    //   Fused SwiGLU: silu(gate) * up  — the MLP gating in LLaMA/Mistral
    m.def("swiglu(Tensor gate, Tensor up) -> Tensor");

    // ── fused ops ──
    //   Numerically-stable softmax along last dim, single kernel launch.
    m.def("fused_softmax(Tensor x) -> Tensor");

    // ── KV cache ──
    //   Fused write of new K/V tokens into pre-allocated cache buffer.
    //   cache (B,H,max_seq,D),  new_kv (B,H,num_new,D),  seq_pos: int
    m.def("kv_cache_update(Tensor cache, Tensor new_kv, int seq_pos) -> Tensor");

    // ── quantization ──
    //   W8A16 quantized matmul: out = x @ dequant(w_int8, scale)
    //   x (M,K) float32,  w_int8 (K,N) int8,  scale (N,) float32
    m.def("quantized_matmul(Tensor x, Tensor w_int8, Tensor scale) -> Tensor");

    // ── Mixture of Experts (MoE) ──
    //   Router: softmax(x @ gate_weight) → top-K expert selection.
    //   x (T, H) float32,  gate_weight (H, E) float32
    //   Returns (expert_indices (T, top_k) int32, expert_weights (T, top_k) float32)
    m.def("moe_gate_topk(Tensor x, Tensor gate_weight, int num_experts, int top_k) -> (Tensor, Tensor)");

    //   Expert aggregation: weighted combination of selected expert outputs.
    //   expert_outputs (T, E, D),  expert_weights (T, top_k),  expert_indices (T, top_k)
    //   Returns combined output (T, D)
    m.def("moe_expert_aggregate(Tensor expert_outputs, Tensor expert_weights, Tensor expert_indices) -> Tensor");

    // ── Fused kernels (GPU Runtime Suite) ──
    //   Fused GEMM + ReLU: C = relu(A @ B)
    //   A (M,K), B (K,N) → C (M,N)
    m.def("fused_linear_relu(Tensor A, Tensor B) -> Tensor");

    //   Fused GEMM + GELU: C = gelu(A @ B)
    //   A (M,K), B (K,N) → C (M,N)
    m.def("fused_linear_gelu(Tensor A, Tensor B) -> Tensor");

    //   Fused residual add + RMSNorm: out = rms_norm(x + residual, weight, eps)
    //   Avoids materialising the intermediate (x + residual) tensor.
    //   x (rows, D), residual (rows, D), weight (D,) → out (rows, D)
    m.def("fused_residual_rms_norm(Tensor x, Tensor residual, Tensor weight, float eps) -> Tensor");
}
