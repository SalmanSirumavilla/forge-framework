/*
 * rms_norm_cpu.cpp
 * ────────────────
 * C++ (OpenMP) implementation of RMSNorm.
 *
 * RMSNorm(x, γ, ε) = x · γ / √( mean(x²) + ε )
 *
 * Each row of D elements is normalised independently.
 * OpenMP parallelises over rows.
 */

#include "rms_norm_cpu.h"
#include <cmath>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace custom_ops {
namespace cpu {

void rms_norm(const float* x, const float* weight, float* out,
              int64_t num_rows, int D, float eps)
{
#ifdef _OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for (int64_t row = 0; row < num_rows; ++row) {
        const float* x_row = x   + row * D;
        float*       o_row = out + row * D;

        // Sum of squares
        float sum_sq = 0.0f;
        for (int i = 0; i < D; ++i) {
            sum_sq += x_row[i] * x_row[i];
        }

        float rms_inv = 1.0f / std::sqrt(sum_sq / static_cast<float>(D) + eps);

        for (int i = 0; i < D; ++i) {
            o_row[i] = x_row[i] * rms_inv * weight[i];
        }
    }
}

}  // namespace cpu
}  // namespace custom_ops
