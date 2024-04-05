/*
 * fused_ops_cuda.cu
 * ─────────────────
 * Fused CUDA kernels targeted by the runtime's graph compiler fusion engine.
 *
 * These kernels eliminate intermediate memory traffic by combining
 * two or more operations into a single kernel launch:
 *
 *   1. fused_linear_relu  —  C = ReLU(A @ B)
 *   2. fused_linear_gelu  —  C = GELU(A @ B)
 *   3. fused_residual_rms_norm  —  out = RMSNorm(x + residual, γ, ε)
 *
 * Each fused kernel avoids writing the intermediate result to global
 * memory (HBM), saving one full read+write pass per fused pair.
 */

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <math.h>

// =====================================================================
//  Constants
// =====================================================================
#define FUSED_TILE 16
#define FUSED_RMS_BLOCK 256

// =====================================================================
//  1. Fused Linear + ReLU
//     C[m,n] = max(0,  Σ_k A[m,k] * B[k,n] )
//
//  Same tiled GEMM as gemm_cuda.cu but applies ReLU to each output
//  element before writing to global memory — saves one full N×M
//  read + write of the intermediate buffer.
// =====================================================================
__global__ void fused_linear_relu_kernel(
    const float* __restrict__ A,
    const float* __restrict__ B,
    float* __restrict__ C,
    int M, int N, int K)
{
    __shared__ float tileA[FUSED_TILE][FUSED_TILE];
    __shared__ float tileB[FUSED_TILE][FUSED_TILE];

    int row = blockIdx.y * FUSED_TILE + threadIdx.y;
    int col = blockIdx.x * FUSED_TILE + threadIdx.x;
    float sum = 0.0f;

    for (int t = 0; t < (K + FUSED_TILE - 1) / FUSED_TILE; ++t) {
        int a_col = t * FUSED_TILE + threadIdx.x;
        int b_row = t * FUSED_TILE + threadIdx.y;

        tileA[threadIdx.y][threadIdx.x] =
            (row < M && a_col < K) ? A[row * K + a_col] : 0.0f;
        tileB[threadIdx.y][threadIdx.x] =
            (b_row < K && col < N) ? B[b_row * N + col] : 0.0f;

        __syncthreads();

        #pragma unroll
        for (int k = 0; k < FUSED_TILE; ++k)
            sum += tileA[threadIdx.y][k] * tileB[k][threadIdx.x];

        __syncthreads();
    }

    if (row < M && col < N)
        C[row * N + col] = fmaxf(0.0f, sum);   // ← fused ReLU
}

at::Tensor fused_linear_relu_cuda(
    const at::Tensor& A, const at::Tensor& B)
{
    TORCH_CHECK(A.is_cuda() && B.is_cuda(), "Inputs must be CUDA tensors");
    TORCH_CHECK(A.is_contiguous() && B.is_contiguous(), "Inputs must be contiguous");
    TORCH_CHECK(A.dim() == 2 && B.dim() == 2, "Inputs must be 2-D");
    TORCH_CHECK(A.size(1) == B.size(0), "Inner dims must match");

    at::cuda::CUDAGuard guard(A.device());
    int M = A.size(0), K = A.size(1), N = B.size(1);
    auto C = at::zeros({M, N}, A.options());

    dim3 threads(FUSED_TILE, FUSED_TILE);
    dim3 blocks((N + FUSED_TILE - 1) / FUSED_TILE,
                (M + FUSED_TILE - 1) / FUSED_TILE);

    fused_linear_relu_kernel<<<blocks, threads, 0,
        at::cuda::getCurrentCUDAStream()>>>(
        A.data_ptr<float>(), B.data_ptr<float>(),
        C.data_ptr<float>(), M, N, K);

    return C;
}

// =====================================================================
//  2. Fused Linear + GELU
//     C[m,n] = GELU( Σ_k A[m,k] * B[k,n] )
//
//  Uses the tanh-approximation of GELU:
//     GELU(x) ≈ 0.5 * x * (1 + tanh(√(2/π) * (x + 0.044715 * x³)))
// =====================================================================
__device__ __forceinline__ float gelu_approx(float x)
{
    const float kSqrt2OverPi = 0.7978845608f;  // √(2/π)
    const float kCoeff       = 0.044715f;
    float x3 = x * x * x;
    float inner = kSqrt2OverPi * (x + kCoeff * x3);
    return 0.5f * x * (1.0f + tanhf(inner));
}

__global__ void fused_linear_gelu_kernel(
    const float* __restrict__ A,
    const float* __restrict__ B,
    float* __restrict__ C,
    int M, int N, int K)
{
    __shared__ float tileA[FUSED_TILE][FUSED_TILE];
    __shared__ float tileB[FUSED_TILE][FUSED_TILE];

    int row = blockIdx.y * FUSED_TILE + threadIdx.y;
    int col = blockIdx.x * FUSED_TILE + threadIdx.x;
    float sum = 0.0f;

    for (int t = 0; t < (K + FUSED_TILE - 1) / FUSED_TILE; ++t) {
        int a_col = t * FUSED_TILE + threadIdx.x;
        int b_row = t * FUSED_TILE + threadIdx.y;

        tileA[threadIdx.y][threadIdx.x] =
            (row < M && a_col < K) ? A[row * K + a_col] : 0.0f;
        tileB[threadIdx.y][threadIdx.x] =
            (b_row < K && col < N) ? B[b_row * N + col] : 0.0f;

        __syncthreads();

        #pragma unroll
        for (int k = 0; k < FUSED_TILE; ++k)
            sum += tileA[threadIdx.y][k] * tileB[k][threadIdx.x];

        __syncthreads();
    }

    if (row < M && col < N)
        C[row * N + col] = gelu_approx(sum);   // ← fused GELU
}

at::Tensor fused_linear_gelu_cuda(
    const at::Tensor& A, const at::Tensor& B)
{
    TORCH_CHECK(A.is_cuda() && B.is_cuda(), "Inputs must be CUDA tensors");
    TORCH_CHECK(A.is_contiguous() && B.is_contiguous(), "Inputs must be contiguous");
    TORCH_CHECK(A.dim() == 2 && B.dim() == 2, "Inputs must be 2-D");
    TORCH_CHECK(A.size(1) == B.size(0), "Inner dims must match");

    at::cuda::CUDAGuard guard(A.device());
    int M = A.size(0), K = A.size(1), N = B.size(1);
    auto C = at::zeros({M, N}, A.options());

    dim3 threads(FUSED_TILE, FUSED_TILE);
    dim3 blocks((N + FUSED_TILE - 1) / FUSED_TILE,
                (M + FUSED_TILE - 1) / FUSED_TILE);

    fused_linear_gelu_kernel<<<blocks, threads, 0,
        at::cuda::getCurrentCUDAStream()>>>(
        A.data_ptr<float>(), B.data_ptr<float>(),
        C.data_ptr<float>(), M, N, K);

    return C;
}

// =====================================================================
//  3. Fused Residual + RMSNorm
//     out[i] = ((x[i] + residual[i]) * γ[i]) / √(mean((x+res)²) + ε)
//
//  Avoids writing the intermediate (x + residual) to HBM.
//  One thread-block per row (same strategy as rms_norm_cuda.cu).
// =====================================================================
__global__ void fused_residual_rms_norm_kernel(
    const float* __restrict__ x,
    const float* __restrict__ residual,
    const float* __restrict__ weight,
    float* __restrict__ out,
    int D,
    float eps)
{
    int row = blockIdx.x;
    const float* x_row   = x        + static_cast<int64_t>(row) * D;
    const float* res_row  = residual + static_cast<int64_t>(row) * D;
    float*       o_row    = out      + static_cast<int64_t>(row) * D;

    // ── 1. Compute fused (x + residual) and partial sum of squares ──
    __shared__ float sdata[FUSED_RMS_BLOCK];
    float local_sum = 0.0f;

    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float v = x_row[i] + res_row[i];   // ← fused residual add
        // Store fused value in output (will be overwritten with normalised value)
        o_row[i] = v;
        local_sum += v * v;
    }
    sdata[threadIdx.x] = local_sum;
    __syncthreads();

    // ── 2. Tree reduction for sum of squares ──
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s)
            sdata[threadIdx.x] += sdata[threadIdx.x + s];
        __syncthreads();
    }

    // ── 3. Normalise: out[i] = fused[i] * weight[i] / rms ──
    float rms = sqrtf(sdata[0] / D + eps);
    float inv_rms = 1.0f / rms;

    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        o_row[i] = o_row[i] * inv_rms * weight[i];
    }
}

at::Tensor fused_residual_rms_norm_cuda(
    const at::Tensor& x,
    const at::Tensor& residual,
    const at::Tensor& weight,
    double eps)
{
    TORCH_CHECK(x.is_cuda() && residual.is_cuda() && weight.is_cuda(),
                "All inputs must be CUDA tensors");
    TORCH_CHECK(x.is_contiguous() && residual.is_contiguous(),
                "x and residual must be contiguous");
    TORCH_CHECK(x.sizes() == residual.sizes(),
                "x and residual must have the same shape");

    at::cuda::CUDAGuard guard(x.device());

    int D = x.size(-1);
    int rows = x.numel() / D;

    TORCH_CHECK(weight.numel() == D,
                "weight must have size equal to last dim of x");

    auto out = at::empty_like(x);

    int threads = FUSED_RMS_BLOCK;
    int blocks = rows;

    fused_residual_rms_norm_kernel<<<blocks, threads, 0,
        at::cuda::getCurrentCUDAStream()>>>(
        x.data_ptr<float>(),
        residual.data_ptr<float>(),
        weight.data_ptr<float>(),
        out.data_ptr<float>(),
        D, static_cast<float>(eps));

    return out;
}
