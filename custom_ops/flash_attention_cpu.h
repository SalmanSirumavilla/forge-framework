/*
 * flash_attention_cpu.h
 * ─────────────────────
 * Header for the hand-written C++ Flash Attention kernel.
 *
 * Pure C++ (no ATen, no CUDA) — tiled online-softmax over raw float*
 * buffers, parallelised with OpenMP.  Memory is O(N) instead of O(N²).
 */

#pragma once

namespace custom_ops {
namespace cpu {

//   O = softmax(Q @ K^T / scale) @ V
//   Q is (B, H, Nq, d), K/V are (B, H, Nkv, d), O is (B, H, Nq, d).
//   Nq may differ from Nkv (e.g. autoregressive decoding: Nq=1, Nkv=seq_len).
//   Uses tiled online-softmax — O(N) memory instead of O(N²).
void flash_attention(const float* Q, const float* K, const float* V,
                     float* O, int B, int H, int Nq, int Nkv, int d,
                     float scale);

}  // namespace cpu
}  // namespace custom_ops
