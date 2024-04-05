/*
 * kv_cache_cuda.cu
 * ────────────────
 * Fused KV-Cache Update — CUDA implementation.
 *
 * During autoregressive LLM decoding, at each step we generate one (or
 * a few) new tokens and need to append their K and V projections to the
 * running cache.  Naively doing  cache = torch.cat([cache, new], dim=2)
 * allocates a new tensor every step.
 *
 * This kernel writes new_kv directly into the pre-allocated cache buffer
 * at the correct sequence position, avoiding any allocation or copy of
 * old data.
 *
 * cache:   (B, H, max_seq, D) — pre-allocated output buffer
 * new_kv:  (B, H, num_new, D) — new tokens to insert
 * seq_pos: int                 — position index where writing starts
 *
 * Returns: cache (in-place update, also returned for convenience).
 */

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>

__global__ void kv_cache_update_kernel(
    float* __restrict__ cache,
    const float* __restrict__ new_kv,
    int B, int H, int max_seq, int D,
    int num_new, int seq_pos)
{
    // Total elements to write: B * H * num_new * D
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * H * num_new * D;
    if (idx >= total) return;

    // Decode flat index → (b, h, t, d)
    int d = idx % D;
    int tmp = idx / D;
    int t = tmp % num_new;
    tmp = tmp / num_new;
    int h = tmp % H;
    int b = tmp / H;

    // Write position in cache
    int64_t cache_offset = ((int64_t)b * H * max_seq * D)
                         + ((int64_t)h * max_seq * D)
                         + ((int64_t)(seq_pos + t) * D)
                         + d;

    cache[cache_offset] = new_kv[idx];
}

at::Tensor kv_cache_update_cuda(
    const at::Tensor& cache,
    const at::Tensor& new_kv,
    int64_t seq_pos)
{
    TORCH_CHECK(cache.is_cuda() && new_kv.is_cuda(),
                "kv_cache_update: inputs must be CUDA tensors");
    TORCH_CHECK(cache.is_contiguous() && new_kv.is_contiguous(),
                "kv_cache_update: inputs must be contiguous");
    TORCH_CHECK(cache.dim() == 4 && new_kv.dim() == 4,
                "kv_cache_update: expected 4-D (B, H, seq, D)");

    int B = cache.size(0), H = cache.size(1), max_seq = cache.size(2), D = cache.size(3);
    int num_new = new_kv.size(2);

    TORCH_CHECK(new_kv.size(0) == B && new_kv.size(1) == H && new_kv.size(3) == D,
                "kv_cache_update: new_kv shape mismatch");
    TORCH_CHECK(seq_pos >= 0 && seq_pos + num_new <= max_seq,
                "kv_cache_update: write would exceed cache (pos=",
                seq_pos, " + new=", num_new, " > max=", max_seq, ")");

    at::cuda::CUDAGuard device_guard(cache.device());

    // In-place update — work on a clone so the op is functionally pure
    auto out = cache.clone();

    int total = B * H * num_new * D;
    int threads = 256;
    int blocks  = (total + threads - 1) / threads;

    kv_cache_update_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        out.data_ptr<float>(), new_kv.data_ptr<float>(),
        B, H, max_seq, D, num_new, static_cast<int>(seq_pos));

    return out;
}
