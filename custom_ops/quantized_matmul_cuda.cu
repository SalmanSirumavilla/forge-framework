/*
 * quantized_matmul_cuda.cu
 * ────────────────────────
 * Weight-only INT8 quantized matrix multiplication — CUDA implementation.
 *
 * W8A16 quantization: weights stored as int8, activations remain float32.
 * During matmul, weights are dequantized on-the-fly:
 *
 *   out[m, n] = Σ_k  x[m, k] * (w_int8[k, n] * scale[n])
 *             = Σ_k  x[m, k] * w_int8[k, n]  *  scale[n]
 *
 * This halves weight memory (int8 vs float32) with minimal accuracy loss.
 *
 * Used by: GPTQ, AWQ, bitsandbytes, llama.cpp, HuggingFace quantization
 *
 * Inputs:
 *   x:        (M, K)  float32 activations
 *   w_int8:   (K, N)  int8 quantized weights
 *   scale:    (N,)    float32 per-column dequantization scale
 * Output:     (M, N)  float32
 *
 * Kernel: tiled approach, each thread-block computes a TILE x TILE
 * output sub-matrix.  Dequantization (int8→float * scale) is fused
 * into the accumulation loop.
 */

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>

#define QGEMM_TILE 16

__global__ void quantized_matmul_kernel(
    const float* __restrict__ x,        // (M, K)
    const int8_t* __restrict__ w_int8,  // (K, N)
    const float* __restrict__ scale,    // (N,)
    float* __restrict__ out,            // (M, N)
    int M, int N, int K)
{
    __shared__ float tileX[QGEMM_TILE][QGEMM_TILE];
    __shared__ float tileW[QGEMM_TILE][QGEMM_TILE];  // dequantized on load

    int row = blockIdx.y * QGEMM_TILE + threadIdx.y;
    int col = blockIdx.x * QGEMM_TILE + threadIdx.x;
    float sum = 0.0f;

    for (int t = 0; t < (K + QGEMM_TILE - 1) / QGEMM_TILE; ++t) {
        int x_col = t * QGEMM_TILE + threadIdx.x;
        int w_row = t * QGEMM_TILE + threadIdx.y;

        // Load tile of X (float)
        tileX[threadIdx.y][threadIdx.x] =
            (row < M && x_col < K) ? x[row * K + x_col] : 0.0f;

        // Load tile of W: dequantize int8 → float * scale[col]
        if (w_row < K && col < N) {
            tileW[threadIdx.y][threadIdx.x] =
                static_cast<float>(w_int8[w_row * N + col]) * scale[col];
        } else {
            tileW[threadIdx.y][threadIdx.x] = 0.0f;
        }

        __syncthreads();

        #pragma unroll
        for (int k = 0; k < QGEMM_TILE; ++k)
            sum += tileX[threadIdx.y][k] * tileW[k][threadIdx.x];

        __syncthreads();
    }

    if (row < M && col < N)
        out[row * N + col] = sum;
}

at::Tensor quantized_matmul_cuda(
    const at::Tensor& x,
    const at::Tensor& w_int8,
    const at::Tensor& scale)
{
    TORCH_CHECK(x.is_cuda() && w_int8.is_cuda() && scale.is_cuda(),
                "quantized_matmul: all inputs must be CUDA tensors");
    TORCH_CHECK(x.is_contiguous() && w_int8.is_contiguous() && scale.is_contiguous(),
                "quantized_matmul: all inputs must be contiguous");
    TORCH_CHECK(x.dim() == 2 && w_int8.dim() == 2,
                "quantized_matmul: x must be (M,K), w_int8 must be (K,N)");
    TORCH_CHECK(x.dtype() == at::kFloat, "quantized_matmul: x must be float32");
    TORCH_CHECK(w_int8.dtype() == at::kChar, "quantized_matmul: w must be int8");
    TORCH_CHECK(x.size(1) == w_int8.size(0),
                "quantized_matmul: inner dims must match");
    TORCH_CHECK(scale.numel() == w_int8.size(1),
                "quantized_matmul: scale length must equal N");

    int M = x.size(0), K = x.size(1), N = w_int8.size(1);

    at::cuda::CUDAGuard device_guard(x.device());
    auto out = at::zeros({M, N}, x.options());

    dim3 threads(QGEMM_TILE, QGEMM_TILE);
    dim3 blocks((N + QGEMM_TILE - 1) / QGEMM_TILE,
                (M + QGEMM_TILE - 1) / QGEMM_TILE);

    quantized_matmul_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        x.data_ptr<float>(), w_int8.data_ptr<int8_t>(),
        scale.data_ptr<float>(), out.data_ptr<float>(),
        M, N, K);

    return out;
}
