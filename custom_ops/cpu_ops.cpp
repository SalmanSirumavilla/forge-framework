/*
 * cpu_ops.cpp
 * ───────────
 * CPU implementations for every custom op, backed by the hand-written
 * C++ kernels in cpp_kernels.cpp (OpenMP-parallelised loops on raw
 * float* buffers).
 *
 * These are registered under the CPU dispatch key so the same Python
 * code works transparently on both CPU and CUDA tensors:
 *
 *     torch.ops.custom_ops.vector_add(cpu_a, cpu_b)   →  this file  → cpp_kernels.cpp
 *     torch.ops.custom_ops.vector_add(cuda_a, cuda_b) →  cuda_kernels.cu
 *
 * On a CPU-only build (no nvcc), these are the ONLY implementations
 * that get compiled and the ops run entirely on the CPU.
 */

#include <torch/library.h>
#include <ATen/ATen.h>
#include "cpp_kernels.h"           // element-wise kernels
#include "gemm_cpu.h"              // custom_ops::cpu::matmul
#include "flash_attention_cpu.h"   // custom_ops::cpu::flash_attention
#include "rms_norm_cpu.h"          // custom_ops::cpu::rms_norm
#include "rope_cpu.h"              // custom_ops::cpu::rope
#include "swiglu_cpu.h"            // custom_ops::cpu::silu, swiglu
#include "fused_softmax_cpu.h"     // custom_ops::cpu::fused_softmax
#include "kv_cache_cpu.h"          // custom_ops::cpu::kv_cache_update
#include "quantized_matmul_cpu.h"  // custom_ops::cpu::quantized_matmul
#include "moe_cpu.h"               // custom_ops::cpu::moe_gate_topk, moe_expert_aggregate
#include "fused_ops_cpu.h"         // custom_ops::cpu::fused_linear_relu, fused_linear_gelu, fused_residual_rms_norm

// ── Helper macros ──────────────────────────────────────────────────
#define CHECK_CPU(x)        TORCH_CHECK(!(x).is_cuda(), #x " must be a CPU tensor")
#define CHECK_FLOAT(x)     TORCH_CHECK((x).dtype() == at::kFloat, #x " must be float32")
#define CHECK_CONTIGUOUS(x) TORCH_CHECK((x).is_contiguous(), #x " must be contiguous")
#define CHECK_INPUT(x)      CHECK_CPU(x); CHECK_FLOAT(x); CHECK_CONTIGUOUS(x)

// ── 1. vector_add ──────────────────────────────────────────────────
static at::Tensor vector_add_cpu(const at::Tensor& a, const at::Tensor& b) {
    CHECK_INPUT(a); CHECK_INPUT(b);
    TORCH_CHECK(a.numel() == b.numel(), "Tensors must have same number of elements");

    auto c = at::empty_like(a);
    custom_ops::cpu::vector_add(
        a.data_ptr<float>(), b.data_ptr<float>(), c.data_ptr<float>(), a.numel());
    return c;
}

// ── 2. vector_mul ──────────────────────────────────────────────────
static at::Tensor vector_mul_cpu(const at::Tensor& a, const at::Tensor& b) {
    CHECK_INPUT(a); CHECK_INPUT(b);
    TORCH_CHECK(a.numel() == b.numel(), "Tensors must have same number of elements");

    auto c = at::empty_like(a);
    custom_ops::cpu::vector_mul(
        a.data_ptr<float>(), b.data_ptr<float>(), c.data_ptr<float>(), a.numel());
    return c;
}

// ── 3. relu_forward ────────────────────────────────────────────────
static at::Tensor relu_forward_cpu(const at::Tensor& x) {
    CHECK_INPUT(x);

    auto out = at::empty_like(x);
    custom_ops::cpu::relu_forward(
        x.data_ptr<float>(), out.data_ptr<float>(), x.numel());
    return out;
}

// ── 4. sigmoid_forward ────────────────────────────────────────────
static at::Tensor sigmoid_forward_cpu(const at::Tensor& x) {
    CHECK_INPUT(x);

    auto out = at::empty_like(x);
    custom_ops::cpu::sigmoid_forward(
        x.data_ptr<float>(), out.data_ptr<float>(), x.numel());
    return out;
}

// ── 5. scalar_mul ──────────────────────────────────────────────────
static at::Tensor scalar_mul_cpu(const at::Tensor& x, double scalar) {
    CHECK_INPUT(x);

    auto out = at::empty_like(x);
    custom_ops::cpu::scalar_mul(
        x.data_ptr<float>(), out.data_ptr<float>(),
        static_cast<float>(scalar), x.numel());
    return out;
}

// ── 6. matmul ──────────────────────────────────────────────────────
static at::Tensor matmul_cpu(const at::Tensor& A, const at::Tensor& B) {
    CHECK_INPUT(A); CHECK_INPUT(B);
    TORCH_CHECK(A.dim() == 2 && B.dim() == 2, "Inputs must be 2-D matrices");
    TORCH_CHECK(A.size(1) == B.size(0), "Inner dimensions must match");

    int M = A.size(0), K = A.size(1), N = B.size(1);
    auto C = at::zeros({M, N}, A.options());
    custom_ops::cpu::matmul(
        A.data_ptr<float>(), B.data_ptr<float>(), C.data_ptr<float>(),
        M, N, K);
    return C;
}

// ── 7. flash_attention ─────────────────────────────────────────────
static at::Tensor flash_attention_cpu(
    const at::Tensor& Q, const at::Tensor& K, const at::Tensor& V,
    double scale
) {
    CHECK_INPUT(Q); CHECK_INPUT(K); CHECK_INPUT(V);
    TORCH_CHECK(Q.dim() == 4 && K.dim() == 4 && V.dim() == 4,
                "flash_attention: expected 4-D inputs (B, H, N, d)");
    // B, H, d must match; N (dim 2) may differ (autoregressive decoding)
    TORCH_CHECK(Q.size(0) == K.size(0) && Q.size(0) == V.size(0),
                "flash_attention: batch size mismatch");
    TORCH_CHECK(Q.size(1) == K.size(1) && Q.size(1) == V.size(1),
                "flash_attention: head count mismatch");
    TORCH_CHECK(Q.size(3) == K.size(3) && Q.size(3) == V.size(3),
                "flash_attention: head_dim mismatch");
    TORCH_CHECK(K.size(2) == V.size(2),
                "flash_attention: K and V must have the same sequence length");

    int B   = Q.size(0);
    int H   = Q.size(1);
    int Nq  = Q.size(2);
    int Nkv = K.size(2);
    int d   = Q.size(3);
    TORCH_CHECK(d <= 128, "flash_attention: head_dim ", d, " exceeds max supported 128");

    auto O = at::empty_like(Q);   // (B, H, Nq, d)
    custom_ops::cpu::flash_attention(
        Q.data_ptr<float>(), K.data_ptr<float>(), V.data_ptr<float>(),
        O.data_ptr<float>(), B, H, Nq, Nkv, d, static_cast<float>(scale));
    return O;
}

// ── 8. rms_norm ────────────────────────────────────────────────────
static at::Tensor rms_norm_cpu_wrapper(
    const at::Tensor& x, const at::Tensor& weight, double eps
) {
    CHECK_INPUT(x); CHECK_INPUT(weight);
    int D = x.size(-1);
    TORCH_CHECK(weight.numel() == D,
                "rms_norm: weight length must match last dim of x");

    auto out = at::empty_like(x);
    int64_t num_rows = x.numel() / D;
    custom_ops::cpu::rms_norm(
        x.data_ptr<float>(), weight.data_ptr<float>(), out.data_ptr<float>(),
        num_rows, D, static_cast<float>(eps));
    return out;
}

// ── 9. rope ───────────────────────────────────────────────────────
static at::Tensor rope_cpu_wrapper(
    const at::Tensor& x, const at::Tensor& cos_cache,
    const at::Tensor& sin_cache
) {
    CHECK_INPUT(x); CHECK_INPUT(cos_cache); CHECK_INPUT(sin_cache);
    TORCH_CHECK(x.dim() == 4, "rope: x must be 4-D (B, N, H, D)");
    int B = x.size(0), N = x.size(1), H = x.size(2), D = x.size(3);
    TORCH_CHECK(D % 2 == 0, "rope: D must be even");

    auto out = at::empty_like(x);
    custom_ops::cpu::rope(
        x.data_ptr<float>(), cos_cache.data_ptr<float>(),
        sin_cache.data_ptr<float>(), out.data_ptr<float>(),
        B, N, H, D);
    return out;
}

// ── 10. silu ──────────────────────────────────────────────────────
static at::Tensor silu_cpu_wrapper(const at::Tensor& x) {
    CHECK_INPUT(x);
    auto out = at::empty_like(x);
    custom_ops::cpu::silu(x.data_ptr<float>(), out.data_ptr<float>(), x.numel());
    return out;
}

// ── 11. swiglu ───────────────────────────────────────────────────
static at::Tensor swiglu_cpu_wrapper(
    const at::Tensor& gate, const at::Tensor& up
) {
    CHECK_INPUT(gate); CHECK_INPUT(up);
    TORCH_CHECK(gate.sizes() == up.sizes(),
                "swiglu: gate and up must have the same shape");
    auto out = at::empty_like(gate);
    custom_ops::cpu::swiglu(
        gate.data_ptr<float>(), up.data_ptr<float>(),
        out.data_ptr<float>(), gate.numel());
    return out;
}

// ── 12. fused_softmax ─────────────────────────────────────────────
static at::Tensor fused_softmax_cpu_wrapper(const at::Tensor& x) {
    CHECK_INPUT(x);
    int D = x.size(-1);
    int64_t num_rows = x.numel() / D;
    auto out = at::empty_like(x);
    custom_ops::cpu::fused_softmax(
        x.data_ptr<float>(), out.data_ptr<float>(), num_rows, D);
    return out;
}

// ── 13. kv_cache_update ──────────────────────────────────────────
static at::Tensor kv_cache_update_cpu_wrapper(
    const at::Tensor& cache, const at::Tensor& new_kv, int64_t seq_pos
) {
    CHECK_INPUT(cache); CHECK_INPUT(new_kv);
    TORCH_CHECK(cache.dim() == 4 && new_kv.dim() == 4,
                "kv_cache_update: expected 4-D (B, H, seq, D)");

    int B = cache.size(0), H = cache.size(1), max_seq = cache.size(2), D = cache.size(3);
    int num_new = new_kv.size(2);
    TORCH_CHECK(seq_pos >= 0 && seq_pos + num_new <= max_seq,
                "kv_cache_update: write would exceed cache");

    auto out = cache.clone();
    custom_ops::cpu::kv_cache_update(
        cache.data_ptr<float>(), new_kv.data_ptr<float>(), out.data_ptr<float>(),
        B, H, max_seq, D, num_new, static_cast<int>(seq_pos));
    return out;
}

// ── 14. quantized_matmul ───────────────────────────────────────
static at::Tensor quantized_matmul_cpu_wrapper(
    const at::Tensor& x, const at::Tensor& w_int8, const at::Tensor& scale
) {
    CHECK_CPU(x); CHECK_CPU(w_int8); CHECK_CPU(scale);
    TORCH_CHECK(x.is_contiguous() && w_int8.is_contiguous() && scale.is_contiguous(),
                "quantized_matmul: all inputs must be contiguous");
    TORCH_CHECK(x.dim() == 2 && w_int8.dim() == 2,
                "quantized_matmul: x (M,K) and w_int8 (K,N) must be 2-D");
    TORCH_CHECK(x.dtype() == at::kFloat, "quantized_matmul: x must be float32");
    TORCH_CHECK(w_int8.dtype() == at::kChar, "quantized_matmul: w must be int8");
    TORCH_CHECK(x.size(1) == w_int8.size(0), "quantized_matmul: inner dims must match");
    TORCH_CHECK(scale.numel() == w_int8.size(1), "quantized_matmul: scale length must equal N");

    int M = x.size(0), K = x.size(1), N = w_int8.size(1);
    auto out = at::zeros({M, N}, x.options());
    custom_ops::cpu::quantized_matmul(
        x.data_ptr<float>(), w_int8.data_ptr<int8_t>(), scale.data_ptr<float>(),
        out.data_ptr<float>(), M, N, K);
    return out;
}

// ── 15. moe_gate_topk ──────────────────────────────────────────
static std::tuple<at::Tensor, at::Tensor> moe_gate_topk_cpu_wrapper(
    const at::Tensor& x, const at::Tensor& gate_weight,
    int64_t num_experts, int64_t top_k
) {
    CHECK_INPUT(x); CHECK_INPUT(gate_weight);
    TORCH_CHECK(x.dim() == 2 && gate_weight.dim() == 2,
                "moe_gate_topk: x (T,H) and gate_weight (H,E) must be 2-D");
    TORCH_CHECK(x.size(1) == gate_weight.size(0),
                "moe_gate_topk: inner dim mismatch");
    TORCH_CHECK(gate_weight.size(1) == num_experts,
                "moe_gate_topk: gate_weight cols must equal num_experts");

    int T = x.size(0), H = x.size(1), E = num_experts, K = top_k;
    auto expert_idx = at::empty({T, K}, x.options().dtype(at::kInt));
    auto expert_w   = at::empty({T, K}, x.options());
    custom_ops::cpu::moe_gate_topk(
        x.data_ptr<float>(), gate_weight.data_ptr<float>(),
        expert_idx.data_ptr<int>(), expert_w.data_ptr<float>(),
        T, H, E, K);
    return std::make_tuple(expert_idx, expert_w);
}

// ── 16. moe_expert_aggregate ───────────────────────────────────
static at::Tensor moe_expert_aggregate_cpu_wrapper(
    const at::Tensor& expert_outputs,
    const at::Tensor& expert_weights,
    const at::Tensor& expert_indices
) {
    CHECK_INPUT(expert_outputs); CHECK_INPUT(expert_weights);
    CHECK_CPU(expert_indices);
    TORCH_CHECK(expert_outputs.dim() == 3, "moe_expert_aggregate: outputs must be 3-D");
    TORCH_CHECK(expert_weights.dim() == 2 && expert_indices.dim() == 2,
                "moe_expert_aggregate: weights/indices must be 2-D");

    int T = expert_outputs.size(0), E = expert_outputs.size(1);
    int D = expert_outputs.size(2), K = expert_weights.size(1);
    auto output = at::empty({T, D}, expert_outputs.options());
    custom_ops::cpu::moe_expert_aggregate(
        expert_outputs.data_ptr<float>(), expert_weights.data_ptr<float>(),
        expert_indices.data_ptr<int>(), output.data_ptr<float>(),
        T, E, D, K);
    return output;
}

// ── 17. fused_linear_relu ───────────────────────────────────────
static at::Tensor fused_linear_relu_cpu_wrapper(
    const at::Tensor& A, const at::Tensor& B
) {
    CHECK_INPUT(A); CHECK_INPUT(B);
    TORCH_CHECK(A.dim() == 2 && B.dim() == 2, "fused_linear_relu: inputs must be 2-D");
    TORCH_CHECK(A.size(1) == B.size(0), "fused_linear_relu: inner dims must match");

    int M = A.size(0), K = A.size(1), N = B.size(1);
    auto C = at::empty({M, N}, A.options());
    custom_ops::cpu::fused_linear_relu(
        A.data_ptr<float>(), B.data_ptr<float>(), C.data_ptr<float>(), M, N, K);
    return C;
}

// ── 18. fused_linear_gelu ──────────────────────────────────────
static at::Tensor fused_linear_gelu_cpu_wrapper(
    const at::Tensor& A, const at::Tensor& B
) {
    CHECK_INPUT(A); CHECK_INPUT(B);
    TORCH_CHECK(A.dim() == 2 && B.dim() == 2, "fused_linear_gelu: inputs must be 2-D");
    TORCH_CHECK(A.size(1) == B.size(0), "fused_linear_gelu: inner dims must match");

    int M = A.size(0), K = A.size(1), N = B.size(1);
    auto C = at::empty({M, N}, A.options());
    custom_ops::cpu::fused_linear_gelu(
        A.data_ptr<float>(), B.data_ptr<float>(), C.data_ptr<float>(), M, N, K);
    return C;
}

// ── 19. fused_residual_rms_norm ────────────────────────────────
static at::Tensor fused_residual_rms_norm_cpu_wrapper(
    const at::Tensor& x, const at::Tensor& residual,
    const at::Tensor& weight, double eps
) {
    CHECK_INPUT(x); CHECK_INPUT(residual); CHECK_INPUT(weight);
    TORCH_CHECK(x.sizes() == residual.sizes(),
                "fused_residual_rms_norm: x and residual must have same shape");
    int D = x.size(-1);
    TORCH_CHECK(weight.numel() == D,
                "fused_residual_rms_norm: weight length must match last dim");

    int64_t rows = x.numel() / D;
    auto out = at::empty_like(x);
    custom_ops::cpu::fused_residual_rms_norm(
        x.data_ptr<float>(), residual.data_ptr<float>(),
        weight.data_ptr<float>(), out.data_ptr<float>(),
        rows, D, static_cast<float>(eps));
    return out;
}

// =====================================================================
//  Register all CPU implementations with the dispatcher
// =====================================================================
TORCH_LIBRARY_IMPL(custom_ops, CPU, m) {
    m.impl("vector_add",      vector_add_cpu);
    m.impl("vector_mul",      vector_mul_cpu);
    m.impl("relu_forward",    relu_forward_cpu);
    m.impl("sigmoid_forward", sigmoid_forward_cpu);
    m.impl("scalar_mul",      scalar_mul_cpu);
    m.impl("matmul",          matmul_cpu);
    m.impl("flash_attention", flash_attention_cpu);
    m.impl("rms_norm",        rms_norm_cpu_wrapper);
    m.impl("rope",             rope_cpu_wrapper);
    m.impl("silu",             silu_cpu_wrapper);
    m.impl("swiglu",           swiglu_cpu_wrapper);
    m.impl("fused_softmax",    fused_softmax_cpu_wrapper);
    m.impl("kv_cache_update",   kv_cache_update_cpu_wrapper);
    m.impl("quantized_matmul",  quantized_matmul_cpu_wrapper);
    m.impl("moe_gate_topk",      moe_gate_topk_cpu_wrapper);
    m.impl("moe_expert_aggregate", moe_expert_aggregate_cpu_wrapper);
    m.impl("fused_linear_relu",         fused_linear_relu_cpu_wrapper);
    m.impl("fused_linear_gelu",         fused_linear_gelu_cpu_wrapper);
    m.impl("fused_residual_rms_norm",   fused_residual_rms_norm_cpu_wrapper);
}
