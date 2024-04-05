/*
 * swiglu_cuda.cu
 * ──────────────
 * SiLU (Swish) activation + Fused SwiGLU — CUDA implementation.
 *
 * Used by: LLaMA, LLaMA-2/3, Mistral, Gemma, Qwen, DeepSeek, …
 *
 * SiLU:   silu(x) = x · σ(x) = x / (1 + exp(-x))
 * SwiGLU: swiglu(gate, up) = silu(gate) ⊙ up
 *
 * The fused SwiGLU kernel performs both the SiLU activation on the gate
 * and the element-wise multiply with the up-projection in a single
 * kernel launch, halving memory traffic vs. two separate ops.
 *
 * Reference: Shazeer, "GLU Variants Improve Transformer", 2020.
 */

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>

// ── SiLU kernel ──
__global__ void silu_kernel(
    const float* __restrict__ x,
    float* __restrict__ out,
    int n)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float v = x[idx];
        out[idx] = v / (1.0f + expf(-v));
    }
}

at::Tensor silu_cuda(const at::Tensor& x) {
    TORCH_CHECK(x.is_cuda(), "silu: x must be a CUDA tensor");
    TORCH_CHECK(x.is_contiguous(), "silu: x must be contiguous");

    at::cuda::CUDAGuard device_guard(x.device());
    auto out = at::empty_like(x);

    int n = x.numel();
    int threads = 256;
    int blocks  = (n + threads - 1) / threads;
    silu_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        x.data_ptr<float>(), out.data_ptr<float>(), n);
    return out;
}

// ── Fused SwiGLU kernel: out = silu(gate) * up ──
__global__ void swiglu_kernel(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ out,
    int n)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float g = gate[idx];
        float silu_g = g / (1.0f + expf(-g));
        out[idx] = silu_g * up[idx];
    }
}

at::Tensor swiglu_cuda(const at::Tensor& gate, const at::Tensor& up) {
    TORCH_CHECK(gate.is_cuda() && up.is_cuda(),
                "swiglu: both inputs must be CUDA tensors");
    TORCH_CHECK(gate.is_contiguous() && up.is_contiguous(),
                "swiglu: both inputs must be contiguous");
    TORCH_CHECK(gate.sizes() == up.sizes(),
                "swiglu: gate and up must have the same shape");

    at::cuda::CUDAGuard device_guard(gate.device());
    auto out = at::empty_like(gate);

    int n = gate.numel();
    int threads = 256;
    int blocks  = (n + threads - 1) / threads;
    swiglu_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        gate.data_ptr<float>(), up.data_ptr<float>(),
        out.data_ptr<float>(), n);
    return out;
}
