/*
 * fused_softmax_cpu.cpp
 * ─────────────────────
 * C++ (OpenMP) implementation of fused numerically-stable softmax.
 *
 * For each row of D elements:
 *   1. Find max
 *   2. Compute exp(x_i - max) and sum
 *   3. Divide by sum
 */

#include "fused_softmax_cpu.h"
#include <cmath>
#include <algorithm>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace custom_ops {
namespace cpu {

void fused_softmax(const float* x, float* out, int64_t num_rows, int D) {
#ifdef _OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for (int64_t row = 0; row < num_rows; ++row) {
        const float* x_row = x   + row * D;
        float*       o_row = out + row * D;

        // Find max
        float row_max = x_row[0];
        for (int i = 1; i < D; ++i) {
            row_max = std::fmax(row_max, x_row[i]);
        }

        // exp(x - max) and sum
        float row_sum = 0.0f;
        for (int i = 0; i < D; ++i) {
            float e = std::exp(x_row[i] - row_max);
            o_row[i] = e;
            row_sum += e;
        }

        // Normalise
        float inv_sum = 1.0f / row_sum;
        for (int i = 0; i < D; ++i) {
            o_row[i] *= inv_sum;
        }
    }
}

}  // namespace cpu
}  // namespace custom_ops
