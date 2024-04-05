/*
 * rms_norm_cuda.cu
 * ────────────────
 * Root Mean Square Layer Normalization — CUDA implementation.
 *
 * Used by: LLaMA, LLaMA-2/3, Mistral, Gemma, Qwen, Yi, DeepSeek, …
 *
 * Formula:
 *   RMSNorm(x, γ, ε) = x · γ / √( mean(x²) + ε )
 *
 * Input  x:      (..., D)   — any leading batch dims, last dim = hidden size
 * Weight γ:      (D,)       — learnable per-feature scale
 * eps:           float      — small constant for numerical stability (typ. 1e-6)
 * Output:        same shape as x
 *
 * Kernel design:
 *   • One thread-block per "row" (i.e. per set of D elements).
 *   • Shared-memory tree reduction computes  Σ x²  over D.
 *   • Each thread then normalises its slice of the row in-place.
 *   • Works for arbitrary D (threads loop if D > blockDim.x).
 */

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>

#define RMS_BLOCK 256

__global__ void rms_norm_kernel(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    float* __restrict__ out,
    int D,
    float eps)
{
    int row = blockIdx.x;
    const float* x_row  = x   + static_cast<int64_t>(row) * D;
    float*       o_row  = out + static_cast<int64_t>(row) * D;

    // ── 1. Partial sum of squares ──
    __shared__ float sdata[RMS_BLOCK];
    float local_sum = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float v = x_row[i];
        local_sum += v * v;
    }
    sdata[threadIdx.x] = local_sum;
    __syncthreads();

    // ── 2. Tree reduction ──
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride)
            sdata[threadIdx.x] += sdata[threadIdx.x + stride];
        __syncthreads();
    }

    // ── 3. Compute 1/rms ──
    float rms_inv = rsqrtf(sdata[0] / static_cast<float>(D) + eps);

    // ── 4. Normalise & scale ──
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        o_row[i] = x_row[i] * rms_inv * weight[i];
    }
}

/*
 * Torch wrapper — validates inputs, flattens to 2-D, launches kernel.
 */
at::Tensor rms_norm_cuda(
    const at::Tensor& x,
    const at::Tensor& weight,
    double eps)
{
    TORCH_CHECK(x.is_cuda(), "rms_norm: x must be a CUDA tensor");
    TORCH_CHECK(weight.is_cuda(), "rms_norm: weight must be a CUDA tensor");
    TORCH_CHECK(x.is_contiguous(), "rms_norm: x must be contiguous");
    TORCH_CHECK(weight.is_contiguous(), "rms_norm: weight must be contiguous");

    int D = x.size(-1);
    TORCH_CHECK(weight.numel() == D,
                "rms_norm: weight length (", weight.numel(), ") must match last dim of x (", D, ")");

    at::cuda::CUDAGuard device_guard(x.device());
    auto out = at::empty_like(x);

    int64_t num_rows = x.numel() / D;
    int threads = (D < RMS_BLOCK) ? D : RMS_BLOCK;

    rms_norm_kernel<<<num_rows, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        x.data_ptr<float>(), weight.data_ptr<float>(), out.data_ptr<float>(),
        D, static_cast<float>(eps));

    return out;
}
