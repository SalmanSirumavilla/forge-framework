/*
 * rms_norm_cpu.h
 * ──────────────
 * Header for the RMSNorm C++ CPU kernel.
 *
 * RMSNorm(x, γ, ε) = x · γ / √( mean(x²) + ε )
 */

#pragma once
#include <cstdint>

namespace custom_ops {
namespace cpu {

/// RMSNorm over the last dimension.
/// @param x       input   — flat buffer representing (..., D)
/// @param weight  scale   — (D,) learnable weights
/// @param out     output  — same shape as x
/// @param num_rows  product of all dims except the last
/// @param D         last dimension (hidden size)
/// @param eps       numerical stability constant
void rms_norm(const float* x, const float* weight, float* out,
              int64_t num_rows, int D, float eps);

}  // namespace cpu
}  // namespace custom_ops
