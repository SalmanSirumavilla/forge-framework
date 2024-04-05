/*
 * rope_cuda.cu
 * ────────────
 * Rotary Positional Embedding (RoPE) — CUDA implementation.
 *
 * Used by: LLaMA, LLaMA-2/3, Mistral, Gemma, Qwen, CodeLlama, …
 * Reference: Su et al., "RoFormer: Enhanced Transformer with Rotary
 *            Position Embedding", 2021.
 *
 * RoPE rotates pairs of dimensions in the query/key vectors:
 *   out[..., 2i]   = x[..., 2i]   * cos[pos, i] - x[..., 2i+1] * sin[pos, i]
 *   out[..., 2i+1] = x[..., 2i]   * sin[pos, i] + x[..., 2i+1] * cos[pos, i]
 *
 * Inputs:
 *   x:   (B, N, H, D)  — queries or keys,  D must be even
 *   cos: (N, D/2)       — precomputed cos(position * theta)
 *   sin: (N, D/2)       — precomputed sin(position * theta)
 * Output: same shape as x
 *
 * Kernel: one thread per pair of elements.
 */

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>

__global__ void rope_kernel(
    const float* __restrict__ x,
    const float* __restrict__ cos_cache,
    const float* __restrict__ sin_cache,
    float* __restrict__ out,
    int B, int N, int H, int half_D)
{
    // Total pairs: B * N * H * half_D
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_pairs = B * N * H * half_D;
    if (idx >= total_pairs) return;

    // Decode indices
    int D = half_D * 2;
    int pair = idx % half_D;                          // which pair within D
    int tmp  = idx / half_D;
    int h    = tmp % H;                               // head index
    tmp      = tmp / H;
    int n    = tmp % N;                               // sequence position
    int b    = tmp / N;                               // batch index

    // Flat offsets into x/out  — layout (B, N, H, D)
    int64_t base = ((int64_t)b * N * H * D) + ((int64_t)n * H * D) + ((int64_t)h * D);
    float x0 = x[base + 2 * pair];
    float x1 = x[base + 2 * pair + 1];

    // cos/sin are (N, D/2)
    int cs_idx = n * half_D + pair;
    float c = cos_cache[cs_idx];
    float s = sin_cache[cs_idx];

    out[base + 2 * pair]     = x0 * c - x1 * s;
    out[base + 2 * pair + 1] = x0 * s + x1 * c;
}

at::Tensor rope_cuda(
    const at::Tensor& x,
    const at::Tensor& cos_cache,
    const at::Tensor& sin_cache)
{
    TORCH_CHECK(x.is_cuda(), "rope: x must be a CUDA tensor");
    TORCH_CHECK(cos_cache.is_cuda() && sin_cache.is_cuda(),
                "rope: cos/sin must be CUDA tensors");
    TORCH_CHECK(x.is_contiguous() && cos_cache.is_contiguous() && sin_cache.is_contiguous(),
                "rope: all inputs must be contiguous");
    TORCH_CHECK(x.dim() == 4, "rope: x must be 4-D (B, N, H, D)");

    int B = x.size(0), N = x.size(1), H = x.size(2), D = x.size(3);
    TORCH_CHECK(D % 2 == 0, "rope: last dim D must be even, got ", D);
    int half_D = D / 2;

    TORCH_CHECK(cos_cache.size(0) >= N && cos_cache.size(1) == half_D,
                "rope: cos must be at least (N, D/2)");
    TORCH_CHECK(sin_cache.size(0) >= N && sin_cache.size(1) == half_D,
                "rope: sin must be at least (N, D/2)");

    at::cuda::CUDAGuard device_guard(x.device());
    auto out = at::empty_like(x);

    int total_pairs = B * N * H * half_D;
    int threads = 256;
    int blocks  = (total_pairs + threads - 1) / threads;

    rope_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        x.data_ptr<float>(), cos_cache.data_ptr<float>(),
        sin_cache.data_ptr<float>(), out.data_ptr<float>(),
        B, N, H, half_D);

    return out;
}
