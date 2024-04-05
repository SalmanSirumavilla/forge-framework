/*
 * quantized_matmul_cpu.cpp
 * ────────────────────────
 * C++ (OpenMP) implementation of W8A16 quantized matrix multiply.
 *
 * Dequantizes int8 weights on-the-fly during the matmul:
 *   out[m, n] = sum_k  x[m, k] * (w_int8[k, n] * scale[n])
 *
 * Uses tiling for cache-friendliness, parallelised over rows with OpenMP.
 */

#include "quantized_matmul_cpu.h"
#include <cstring>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace custom_ops {
namespace cpu {

static constexpr int QTILE = 32;

void quantized_matmul(const float* x, const int8_t* w_int8, const float* scale,
                      float* out, int M, int N, int K)
{
    // Zero output
    std::memset(out, 0, static_cast<size_t>(M) * N * sizeof(float));

#ifdef _OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for (int m = 0; m < M; ++m) {
        for (int kk = 0; kk < K; kk += QTILE) {
            int k_end = (kk + QTILE < K) ? kk + QTILE : K;
            for (int k = kk; k < k_end; ++k) {
                float x_mk = x[m * K + k];
                for (int n = 0; n < N; ++n) {
                    // Dequantize and accumulate
                    out[m * N + n] += x_mk * static_cast<float>(w_int8[k * N + n]) * scale[n];
                }
            }
        }
    }
}

}  // namespace cpu
}  // namespace custom_ops
