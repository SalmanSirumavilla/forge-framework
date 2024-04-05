/*
 * rope_cpu.h
 * ──────────
 * Header for the RoPE (Rotary Positional Embedding) C++ CPU kernel.
 */

#pragma once
#include <cstdint>

namespace custom_ops {
namespace cpu {

/// Apply RoPE to x (B, N, H, D).
/// cos/sin are (N, D/2) — precomputed rotation caches.
void rope(const float* x, const float* cos_cache, const float* sin_cache,
          float* out, int B, int N, int H, int D);

}  // namespace cpu
}  // namespace custom_ops
