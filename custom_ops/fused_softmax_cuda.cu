/*
 * fused_softmax_cuda.cu
 * ─────────────────────
 * Numerically-stable fused softmax along the last dimension — CUDA.
 *
 * softmax(x)_i = exp(x_i - max(x)) / sum(exp(x_j - max(x)))
 *
 * This kernel computes max, subtract, exp, sum, and divide in a single
 * kernel launch using shared-memory reductions, avoiding multiple
 * global-memory passes.
 *
 * Used for: attention logits, final LM-head logits, temperature scaling.
 *
 * Input:  x   (..., D) — any leading batch dims
 * Output: same shape as x, softmax applied over last dim
 *
 * Kernel: one block per row (D elements).
 */

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>

#define SOFTMAX_BLOCK 256

__global__ void fused_softmax_kernel(
    const float* __restrict__ x,
    float* __restrict__ out,
    int D)
{
    int row = blockIdx.x;
    const float* x_row = x   + static_cast<int64_t>(row) * D;
    float*       o_row = out + static_cast<int64_t>(row) * D;

    __shared__ float sdata[SOFTMAX_BLOCK];

    // ── Pass 1: find max ──
    float local_max = -1e20f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        local_max = fmaxf(local_max, x_row[i]);
    }
    sdata[threadIdx.x] = local_max;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride)
            sdata[threadIdx.x] = fmaxf(sdata[threadIdx.x], sdata[threadIdx.x + stride]);
        __syncthreads();
    }
    float row_max = sdata[0];
    __syncthreads();

    // ── Pass 2: compute exp(x - max) and sum ──
    float local_sum = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float e = expf(x_row[i] - row_max);
        o_row[i] = e;           // store intermediate exp values
        local_sum += e;
    }
    sdata[threadIdx.x] = local_sum;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride)
            sdata[threadIdx.x] += sdata[threadIdx.x + stride];
        __syncthreads();
    }
    float row_sum = sdata[0];

    // ── Pass 3: normalise ──
    float inv_sum = 1.0f / row_sum;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        o_row[i] *= inv_sum;
    }
}

at::Tensor fused_softmax_cuda(const at::Tensor& x) {
    TORCH_CHECK(x.is_cuda(), "fused_softmax: x must be a CUDA tensor");
    TORCH_CHECK(x.is_contiguous(), "fused_softmax: x must be contiguous");
    TORCH_CHECK(x.dim() >= 1, "fused_softmax: x must have at least 1 dimension");

    int D = x.size(-1);
    int64_t num_rows = x.numel() / D;

    at::cuda::CUDAGuard device_guard(x.device());
    auto out = at::empty_like(x);

    int threads = (D < SOFTMAX_BLOCK) ? D : SOFTMAX_BLOCK;

    fused_softmax_kernel<<<num_rows, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        x.data_ptr<float>(), out.data_ptr<float>(), D);

    return out;
}
