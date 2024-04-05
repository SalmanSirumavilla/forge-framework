/*
 * cpp_kernels.h
 * ─────────────
 * Header for the simple element-wise C++ kernel implementations.
 *
 * These are pure C++ (no ATen, no CUDA) — just loops over raw float*
 * buffers, parallelised with OpenMP where available.
 *
 * Complex kernels have their own headers:
 *   • gemm_cpu.h            — matrix multiply
 *   • flash_attention_cpu.h — flash attention
 */

#pragma once

namespace custom_ops {
namespace cpu {

// ── element-wise binary ops ──
void vector_add(const float* a, const float* b, float* c, int n);
void vector_mul(const float* a, const float* b, float* c, int n);

// ── activations ──
void relu_forward(const float* input, float* output, int n);
void sigmoid_forward(const float* input, float* output, int n);

// ── scalar op ──
void scalar_mul(const float* input, float* output, float scalar, int n);

}  // namespace cpu
}  // namespace custom_ops
