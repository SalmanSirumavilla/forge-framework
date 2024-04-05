/*
 * fused_ops_cpu.h
 * ───────────────
 * CPU implementations of fused operations (OpenMP-parallelised).
 *
 * Used as CPU dispatch fallbacks for the fused kernels defined in
 * fused_ops_cuda.cu.
 */

#pragma once

namespace custom_ops { namespace cpu {

// ── 1. Fused Linear + ReLU ──────────────────────────────────────
//    C[m,n] = max(0, Σ_k A[m,k] * B[k,n])
void fused_linear_relu(
    const float* A, const float* B, float* C,
    int M, int N, int K);

// ── 2. Fused Linear + GELU ─────────────────────────────────────
//    C[m,n] = GELU( Σ_k A[m,k] * B[k,n] )
void fused_linear_gelu(
    const float* A, const float* B, float* C,
    int M, int N, int K);

// ── 3. Fused Residual + RMSNorm ────────────────────────────────
//    out[i] = ((x[i] + res[i]) * w[i]) / √(mean((x+res)²) + ε)
void fused_residual_rms_norm(
    const float* x, const float* residual, const float* weight,
    float* out, int rows, int D, float eps);

}} // namespace custom_ops::cpu
