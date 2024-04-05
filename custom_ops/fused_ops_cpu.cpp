/*
 * fused_ops_cpu.cpp
 * ─────────────────
 * CPU implementations of the fused kernels, with OpenMP parallelism.
 */

#include "fused_ops_cpu.h"
#include <cmath>
#include <cstring>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace custom_ops { namespace cpu {

// ── helper: GELU tanh approximation ─────────────────────────────
static inline float gelu_approx(float x) {
    const float kSqrt2OverPi = 0.7978845608f;
    const float kCoeff       = 0.044715f;
    float x3 = x * x * x;
    float inner = kSqrt2OverPi * (x + kCoeff * x3);
    return 0.5f * x * (1.0f + std::tanh(inner));
}

// ── 1. Fused Linear + ReLU ──────────────────────────────────────
void fused_linear_relu(
    const float* A, const float* B, float* C,
    int M, int N, int K)
{
    #pragma omp parallel for collapse(2) schedule(static)
    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            float sum = 0.0f;
            for (int k = 0; k < K; ++k)
                sum += A[m * K + k] * B[k * N + n];
            C[m * N + n] = sum > 0.0f ? sum : 0.0f;  // fused ReLU
        }
    }
}

// ── 2. Fused Linear + GELU ─────────────────────────────────────
void fused_linear_gelu(
    const float* A, const float* B, float* C,
    int M, int N, int K)
{
    #pragma omp parallel for collapse(2) schedule(static)
    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            float sum = 0.0f;
            for (int k = 0; k < K; ++k)
                sum += A[m * K + k] * B[k * N + n];
            C[m * N + n] = gelu_approx(sum);  // fused GELU
        }
    }
}

// ── 3. Fused Residual + RMSNorm ────────────────────────────────
void fused_residual_rms_norm(
    const float* x, const float* residual, const float* weight,
    float* out, int rows, int D, float eps)
{
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < rows; ++r) {
        const float* x_row   = x        + (long long)r * D;
        const float* res_row = residual  + (long long)r * D;
        float*       o_row   = out       + (long long)r * D;

        // Step 1: fused add + sum of squares
        float ss = 0.0f;
        for (int i = 0; i < D; ++i) {
            float v = x_row[i] + res_row[i];
            o_row[i] = v;  // store fused value temporarily
            ss += v * v;
        }

        // Step 2: normalise
        float rms = std::sqrt(ss / D + eps);
        float inv_rms = 1.0f / rms;
        for (int i = 0; i < D; ++i) {
            o_row[i] = o_row[i] * inv_rms * weight[i];
        }
    }
}

}} // namespace custom_ops::cpu
