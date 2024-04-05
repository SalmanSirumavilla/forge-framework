/*
 * rope_cpu.cpp
 * ────────────
 * C++ (OpenMP) implementation of Rotary Positional Embedding (RoPE).
 *
 * For each token at position n, rotates pairs of dimensions:
 *   out[..., 2i]   = x[..., 2i]   * cos[n, i] - x[..., 2i+1] * sin[n, i]
 *   out[..., 2i+1] = x[..., 2i]   * sin[n, i] + x[..., 2i+1] * cos[n, i]
 */

#include "rope_cpu.h"
#include <cmath>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace custom_ops {
namespace cpu {

void rope(const float* x, const float* cos_cache, const float* sin_cache,
          float* out, int B, int N, int H, int D)
{
    int half_D = D / 2;

#ifdef _OPENMP
    #pragma omp parallel for collapse(3) schedule(static)
#endif
    for (int b = 0; b < B; ++b) {
        for (int n = 0; n < N; ++n) {
            for (int h = 0; h < H; ++h) {
                int64_t base = ((int64_t)b * N * H * D) +
                               ((int64_t)n * H * D) +
                               ((int64_t)h * D);
                for (int i = 0; i < half_D; ++i) {
                    float x0 = x[base + 2 * i];
                    float x1 = x[base + 2 * i + 1];

                    int cs_idx = n * half_D + i;
                    float c = cos_cache[cs_idx];
                    float s = sin_cache[cs_idx];

                    out[base + 2 * i]     = x0 * c - x1 * s;
                    out[base + 2 * i + 1] = x0 * s + x1 * c;
                }
            }
        }
    }
}

}  // namespace cpu
}  // namespace custom_ops
