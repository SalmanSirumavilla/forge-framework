/*
 * cpp_kernels.cpp
 * ───────────────
 * Hand-written C++ implementations of the simple element-wise kernels.
 *
 * These use raw loops over float* buffers with OpenMP parallelism
 * (when available).  They are the CPU counterpart to cuda_kernels.cu
 * and are compiled on ALL platforms (CUDA or not).
 *
 * Complex kernels have their own files:
 *   • gemm_cpu.cpp            — matrix multiply
 *   • flash_attention_cpu.cpp — flash attention
 */

#include "cpp_kernels.h"

#include <cmath>    // std::exp, std::fmax

// If OpenMP is available, parallelize the loops
#ifdef _OPENMP
#include <omp.h>
#endif

namespace custom_ops {
namespace cpu {

// =====================================================================
//  1. Vector Add:  c[i] = a[i] + b[i]
// =====================================================================
void vector_add(const float* a, const float* b, float* c, int n) {
#ifdef _OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for (int i = 0; i < n; ++i) {
        c[i] = a[i] + b[i];
    }
}

// =====================================================================
//  2. Vector Mul (Hadamard):  c[i] = a[i] * b[i]
// =====================================================================
void vector_mul(const float* a, const float* b, float* c, int n) {
#ifdef _OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for (int i = 0; i < n; ++i) {
        c[i] = a[i] * b[i];
    }
}

// =====================================================================
//  3. ReLU:  out[i] = max(0, x[i])
// =====================================================================
void relu_forward(const float* input, float* output, int n) {
#ifdef _OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for (int i = 0; i < n; ++i) {
        output[i] = std::fmax(0.0f, input[i]);
    }
}

// =====================================================================
//  4. Sigmoid:  out[i] = 1 / (1 + exp(-x[i]))
// =====================================================================
void sigmoid_forward(const float* input, float* output, int n) {
#ifdef _OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for (int i = 0; i < n; ++i) {
        output[i] = 1.0f / (1.0f + std::exp(-input[i]));
    }
}

// =====================================================================
//  5. Scalar Mul:  out[i] = scalar * x[i]
// =====================================================================
void scalar_mul(const float* input, float* output, float scalar, int n) {
#ifdef _OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for (int i = 0; i < n; ++i) {
        output[i] = scalar * input[i];
    }
}

}  // namespace cpu
}  // namespace custom_ops
