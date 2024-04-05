/*
 * quantized_matmul_cpu.h
 * ──────────────────────
 * Header for the W8A16 quantized matmul C++ CPU kernel.
 */

#pragma once
#include <cstdint>

namespace custom_ops {
namespace cpu {

/// W8A16 quantized matmul:  out = x @ (w_int8 * scale)
/// x:      (M, K) float32
/// w_int8: (K, N) int8
/// scale:  (N,)   float32 per-column
/// out:    (M, N) float32
void quantized_matmul(const float* x, const int8_t* w_int8, const float* scale,
                      float* out, int M, int N, int K);

}  // namespace cpu
}  // namespace custom_ops
