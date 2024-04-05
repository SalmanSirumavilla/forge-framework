/*
 * fused_softmax_cpu.h
 * ───────────────────
 * Header for the fused softmax C++ CPU kernel.
 */

#pragma once
#include <cstdint>

namespace custom_ops {
namespace cpu {

/// Numerically-stable softmax over the last dimension.
/// x is flat, representing (..., D).  num_rows = product of leading dims.
void fused_softmax(const float* x, float* out, int64_t num_rows, int D);

}  // namespace cpu
}  // namespace custom_ops
