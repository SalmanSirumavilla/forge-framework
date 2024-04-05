/*
 * gemm_cpu.cpp
 * ────────────
 * Hand-written C++ GEMM (matrix multiply) implementation.
 *
 *   C = A @ B
 *   A is (M, K),  B is (K, N),  C is (M, N)
 *
 * Uses cache-friendly tiling (TILE × TILE blocks) and OpenMP
 * parallelism over the row dimension.  This is a straightforward
 * implementation — for production use MKL/OpenBLAS, but this shows
 * the tiling concept clearly.
 */

#include "gemm_cpu.h"

#include <cstring>    // std::memset
#include <algorithm>  // std::min

#ifdef _OPENMP
#include <omp.h>
#endif

namespace custom_ops {
namespace cpu {

static constexpr int TILE = 32;   // tune for your L1/L2 cache

void matmul(const float* A, const float* B, float* C,
            int M, int N, int K) {
    // Zero the output
    std::memset(C, 0, static_cast<size_t>(M) * N * sizeof(float));

#ifdef _OPENMP
    #pragma omp parallel for schedule(static) collapse(2)
#endif
    for (int ii = 0; ii < M; ii += TILE) {
        for (int jj = 0; jj < N; jj += TILE) {
            // Accumulate one tile of C at a time
            for (int kk = 0; kk < K; kk += TILE) {
                int i_end = std::min(ii + TILE, M);
                int j_end = std::min(jj + TILE, N);
                int k_end = std::min(kk + TILE, K);

                for (int i = ii; i < i_end; ++i) {
                    for (int k = kk; k < k_end; ++k) {
                        float a_ik = A[i * K + k];
                        for (int j = jj; j < j_end; ++j) {
                            C[i * N + j] += a_ik * B[k * N + j];
                        }
                    }
                }
            }
        }
    }
}

}  // namespace cpu
}  // namespace custom_ops
