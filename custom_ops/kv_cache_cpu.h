/*
 * kv_cache_cpu.h
 * ──────────────
 * Header for the KV-Cache update C++ CPU kernel.
 */

#pragma once
#include <cstdint>

namespace custom_ops {
namespace cpu {

/// Write new_kv tokens into cache at seq_pos.
/// cache:  (B, H, max_seq, D) — destination (will be modified via out pointer)
/// new_kv: (B, H, num_new, D) — source
void kv_cache_update(const float* cache, const float* new_kv, float* out,
                     int B, int H, int max_seq, int D,
                     int num_new, int seq_pos);

}  // namespace cpu
}  // namespace custom_ops
