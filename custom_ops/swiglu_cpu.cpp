/*
 * swiglu_cpu.cpp
 * ──────────────
 * C++ (OpenMP) implementation of SiLU and fused SwiGLU.
 *
 * SiLU:   out[i] = x[i] / (1 + exp(-x[i]))
 * SwiGLU: out[i] = silu(gate[i]) * up[i]     (single fused pass)
 */

#include "swiglu_cpu.h"
#include <cmath>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace custom_ops {
namespace cpu {

void silu(const float* x, float* out, int n) {
#ifdef _OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for (int i = 0; i < n; ++i) {
        float v = x[i];
        out[i] = v / (1.0f + std::exp(-v));
    }
}

void swiglu(const float* gate, const float* up, float* out, int n) {
#ifdef _OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for (int i = 0; i < n; ++i) {
        float g = gate[i];
        float silu_g = g / (1.0f + std::exp(-g));
        out[i] = silu_g * up[i];
    }
}

}  // namespace cpu
}  // namespace custom_ops
