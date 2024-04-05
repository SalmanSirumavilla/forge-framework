/*
 * cuda_kernels.cu
 * ───────────────
 * CUDA implementations of the simple element-wise custom ops, plus
 * dispatcher registration for ALL custom ops (including complex
 * kernels defined in their own files).
 *
 * Element-wise kernels in THIS file:
 *   1. vector_add       – c[i] = a[i] + b[i]
 *   2. vector_mul       – c[i] = a[i] * b[i]
 *   3. relu_forward     – out[i] = max(0, x[i])
 *   4. sigmoid_forward  – out[i] = 1 / (1 + exp(-x[i]))
 *   5. scalar_mul       – out[i] = scalar * x[i]
 *
 * Complex kernels in SEPARATE files:
 *   6. matmul           – gemm_cuda.cu
 *   7. flash_attention  – flash_attention_cuda.cu
 */

#include <torch/library.h>
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>

// ── Forward declarations for complex kernels (defined in other .cu files) ──
at::Tensor matmul_cuda(const at::Tensor& A, const at::Tensor& B);
at::Tensor flash_attention_cuda(
    const at::Tensor& Q, const at::Tensor& K, const at::Tensor& V,
    double scale);
at::Tensor rms_norm_cuda(
    const at::Tensor& x, const at::Tensor& weight, double eps);
at::Tensor rope_cuda(
    const at::Tensor& x, const at::Tensor& cos_cache,
    const at::Tensor& sin_cache);
at::Tensor silu_cuda(const at::Tensor& x);
at::Tensor swiglu_cuda(const at::Tensor& gate, const at::Tensor& up);
at::Tensor fused_softmax_cuda(const at::Tensor& x);
at::Tensor kv_cache_update_cuda(
    const at::Tensor& cache, const at::Tensor& new_kv, int64_t seq_pos);
at::Tensor quantized_matmul_cuda(
    const at::Tensor& x, const at::Tensor& w_int8, const at::Tensor& scale);
std::tuple<at::Tensor, at::Tensor> moe_gate_topk_cuda(
    const at::Tensor& x, const at::Tensor& gate_weight,
    int64_t num_experts, int64_t top_k);
at::Tensor moe_expert_aggregate_cuda(
    const at::Tensor& expert_outputs, const at::Tensor& expert_weights,
    const at::Tensor& expert_indices);

// ── Forward declarations for fused kernels (fused_ops_cuda.cu) ──
at::Tensor fused_linear_relu_cuda(const at::Tensor& A, const at::Tensor& B);
at::Tensor fused_linear_gelu_cuda(const at::Tensor& A, const at::Tensor& B);
at::Tensor fused_residual_rms_norm_cuda(
    const at::Tensor& x, const at::Tensor& residual,
    const at::Tensor& weight, double eps);

// =====================================================================
//  1. Vector Add
// =====================================================================
__global__ void vector_add_kernel(const float* __restrict__ a,
                                  const float* __restrict__ b,
                                  float* __restrict__ c,
                                  int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) c[idx] = a[idx] + b[idx];
}

static at::Tensor vector_add_cuda(const at::Tensor& a, const at::Tensor& b) {
    TORCH_CHECK(a.is_cuda() && b.is_cuda(), "Inputs must be CUDA tensors");
    TORCH_CHECK(a.is_contiguous() && b.is_contiguous(), "Inputs must be contiguous");
    TORCH_CHECK(a.numel() == b.numel(), "Tensors must have same number of elements");

    at::cuda::CUDAGuard device_guard(a.device());
    auto c = at::empty_like(a);

    int n = a.numel();
    int threads = 256;
    int blocks  = (n + threads - 1) / threads;
    vector_add_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        a.data_ptr<float>(), b.data_ptr<float>(), c.data_ptr<float>(), n);

    return c;
}

// =====================================================================
//  2. Vector Mul (Hadamard)
// =====================================================================
__global__ void vector_mul_kernel(const float* __restrict__ a,
                                  const float* __restrict__ b,
                                  float* __restrict__ c,
                                  int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) c[idx] = a[idx] * b[idx];
}

static at::Tensor vector_mul_cuda(const at::Tensor& a, const at::Tensor& b) {
    TORCH_CHECK(a.is_cuda() && b.is_cuda(), "Inputs must be CUDA tensors");
    TORCH_CHECK(a.is_contiguous() && b.is_contiguous(), "Inputs must be contiguous");
    TORCH_CHECK(a.numel() == b.numel(), "Tensors must have same number of elements");

    at::cuda::CUDAGuard device_guard(a.device());
    auto c = at::empty_like(a);

    int n = a.numel();
    int threads = 256;
    int blocks  = (n + threads - 1) / threads;
    vector_mul_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        a.data_ptr<float>(), b.data_ptr<float>(), c.data_ptr<float>(), n);

    return c;
}

// =====================================================================
//  3. ReLU
// =====================================================================
__global__ void relu_forward_kernel(const float* __restrict__ input,
                                    float* __restrict__ output,
                                    int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) output[idx] = fmaxf(0.0f, input[idx]);
}

static at::Tensor relu_forward_cuda(const at::Tensor& x) {
    TORCH_CHECK(x.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(x.is_contiguous(), "Input must be contiguous");

    at::cuda::CUDAGuard device_guard(x.device());
    auto out = at::empty_like(x);

    int n = x.numel();
    int threads = 256;
    int blocks  = (n + threads - 1) / threads;
    relu_forward_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        x.data_ptr<float>(), out.data_ptr<float>(), n);

    return out;
}

// =====================================================================
//  4. Sigmoid
// =====================================================================
__global__ void sigmoid_forward_kernel(const float* __restrict__ input,
                                       float* __restrict__ output,
                                       int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) output[idx] = 1.0f / (1.0f + expf(-input[idx]));
}

static at::Tensor sigmoid_forward_cuda(const at::Tensor& x) {
    TORCH_CHECK(x.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(x.is_contiguous(), "Input must be contiguous");

    at::cuda::CUDAGuard device_guard(x.device());
    auto out = at::empty_like(x);

    int n = x.numel();
    int threads = 256;
    int blocks  = (n + threads - 1) / threads;
    sigmoid_forward_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        x.data_ptr<float>(), out.data_ptr<float>(), n);

    return out;
}

// =====================================================================
//  5. Scalar Mul
// =====================================================================
__global__ void scalar_mul_kernel(const float* __restrict__ input,
                                  float* __restrict__ output,
                                  float scalar,
                                  int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) output[idx] = scalar * input[idx];
}

static at::Tensor scalar_mul_cuda(const at::Tensor& x, double scalar) {
    TORCH_CHECK(x.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(x.is_contiguous(), "Input must be contiguous");

    at::cuda::CUDAGuard device_guard(x.device());
    auto out = at::empty_like(x);

    int n = x.numel();
    int threads = 256;
    int blocks  = (n + threads - 1) / threads;
    scalar_mul_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        x.data_ptr<float>(), out.data_ptr<float>(), static_cast<float>(scalar), n);

    return out;
}

// =====================================================================
//  Register all CUDA implementations with the dispatcher
//  (includes complex kernels from gemm_cuda.cu, flash_attention_cuda.cu)
// =====================================================================
TORCH_LIBRARY_IMPL(custom_ops, CUDA, m) {
    m.impl("vector_add",      vector_add_cuda);
    m.impl("vector_mul",      vector_mul_cuda);
    m.impl("relu_forward",    relu_forward_cuda);
    m.impl("sigmoid_forward", sigmoid_forward_cuda);
    m.impl("scalar_mul",      scalar_mul_cuda);
    m.impl("matmul",          matmul_cuda);
    m.impl("flash_attention", flash_attention_cuda);
    m.impl("rms_norm",        rms_norm_cuda);
    m.impl("rope",             rope_cuda);
    m.impl("silu",             silu_cuda);
    m.impl("swiglu",           swiglu_cuda);
    m.impl("fused_softmax",    fused_softmax_cuda);
    m.impl("kv_cache_update",   kv_cache_update_cuda);
    m.impl("quantized_matmul",  quantized_matmul_cuda);
    m.impl("moe_gate_topk",      moe_gate_topk_cuda);
    m.impl("moe_expert_aggregate", moe_expert_aggregate_cuda);
    m.impl("fused_linear_relu",         fused_linear_relu_cuda);
    m.impl("fused_linear_gelu",         fused_linear_gelu_cuda);
    m.impl("fused_residual_rms_norm",   fused_residual_rms_norm_cuda);
}
