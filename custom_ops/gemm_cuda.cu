/*
 * gemm_cuda.cu
 * ────────────
 * CUDA implementation of tiled shared-memory GEMM (matrix multiply).
 *
 *   C = A @ B
 *   A is (M, K),  B is (K, N)  →  C is (M, N)
 *
 * The kernel tiles the computation into TILE_SIZE × TILE_SIZE blocks,
 * loading sub-matrices into __shared__ memory so that each element of
 * A and B is loaded from global memory only once per tile.
 *
 * Registered under the CUDA dispatch key via a forward-declared
 * registration helper called from cuda_kernels.cu.
 */

#include <torch/library.h>
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>

#define GEMM_TILE_SIZE 16

// ─────────────────────────────────────────────────────────────────
//  Tiled GEMM kernel
// ─────────────────────────────────────────────────────────────────
__global__ void gemm_kernel(const float* __restrict__ A,
                            const float* __restrict__ B,
                            float* __restrict__ C,
                            int M, int N, int K) {
    __shared__ float tileA[GEMM_TILE_SIZE][GEMM_TILE_SIZE];
    __shared__ float tileB[GEMM_TILE_SIZE][GEMM_TILE_SIZE];

    int row = blockIdx.y * GEMM_TILE_SIZE + threadIdx.y;
    int col = blockIdx.x * GEMM_TILE_SIZE + threadIdx.x;
    float sum = 0.0f;

    for (int t = 0; t < (K + GEMM_TILE_SIZE - 1) / GEMM_TILE_SIZE; ++t) {
        int a_col = t * GEMM_TILE_SIZE + threadIdx.x;
        int b_row = t * GEMM_TILE_SIZE + threadIdx.y;

        tileA[threadIdx.y][threadIdx.x] =
            (row < M && a_col < K) ? A[row * K + a_col] : 0.0f;
        tileB[threadIdx.y][threadIdx.x] =
            (b_row < K && col < N) ? B[b_row * N + col] : 0.0f;

        __syncthreads();

        #pragma unroll
        for (int k = 0; k < GEMM_TILE_SIZE; ++k)
            sum += tileA[threadIdx.y][k] * tileB[k][threadIdx.x];

        __syncthreads();
    }

    if (row < M && col < N)
        C[row * N + col] = sum;
}

// ─────────────────────────────────────────────────────────────────
//  Torch wrapper — validates inputs, launches the kernel.
// ─────────────────────────────────────────────────────────────────
at::Tensor matmul_cuda(const at::Tensor& A, const at::Tensor& B) {
    TORCH_CHECK(A.is_cuda() && B.is_cuda(), "Inputs must be CUDA tensors");
    TORCH_CHECK(A.is_contiguous() && B.is_contiguous(), "Inputs must be contiguous");
    TORCH_CHECK(A.dim() == 2 && B.dim() == 2, "Inputs must be 2-D matrices");
    TORCH_CHECK(A.size(1) == B.size(0), "Inner dimensions must match (A.cols == B.rows)");

    at::cuda::CUDAGuard device_guard(A.device());

    int M = A.size(0);
    int K = A.size(1);
    int N = B.size(1);

    auto C = at::zeros({M, N}, A.options());

    dim3 threads(GEMM_TILE_SIZE, GEMM_TILE_SIZE);
    dim3 blocks((N + GEMM_TILE_SIZE - 1) / GEMM_TILE_SIZE,
                (M + GEMM_TILE_SIZE - 1) / GEMM_TILE_SIZE);

    gemm_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        A.data_ptr<float>(), B.data_ptr<float>(), C.data_ptr<float>(),
        M, N, K);

    return C;
}
