/*
 * swiglu_cpu.h
 * ────────────
 * Header for the SiLU and fused SwiGLU C++ CPU kernels.
 */

#pragma once

namespace custom_ops {
namespace cpu {

/// SiLU (Swish): out[i] = x[i] * sigmoid(x[i])
void silu(const float* x, float* out, int n);

/// Fused SwiGLU: out[i] = silu(gate[i]) * up[i]
void swiglu(const float* gate, const float* up, float* out, int n);

}  // namespace cpu
}  // namespace custom_ops
