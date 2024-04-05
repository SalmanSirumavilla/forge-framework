/*
 * kv_cache_cpu.cpp
 * ────────────────
 * C++ (OpenMP) implementation of fused KV-cache update.
 *
 * Copies cache → out, then overwrites the slice
 *   out[:, :, seq_pos : seq_pos + num_new, :]
 * with new_kv.
 */

#include "kv_cache_cpu.h"
#include <cstring>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace custom_ops {
namespace cpu {

void kv_cache_update(const float* cache, const float* new_kv, float* out,
                     int B, int H, int max_seq, int D,
                     int num_new, int seq_pos)
{
    int64_t total = static_cast<int64_t>(B) * H * max_seq * D;

    // Copy entire cache to output first (could be same pointer, safe with memcpy
    // only if they don't overlap; use memmove to be safe).
    if (cache != out) {
        std::memmove(out, cache, total * sizeof(float));
    }

    // Overwrite the new-token slice
#ifdef _OPENMP
    #pragma omp parallel for collapse(3) schedule(static)
#endif
    for (int b = 0; b < B; ++b) {
        for (int h = 0; h < H; ++h) {
            for (int t = 0; t < num_new; ++t) {
                int64_t cache_off = ((int64_t)b * H * max_seq * D)
                                  + ((int64_t)h * max_seq * D)
                                  + ((int64_t)(seq_pos + t) * D);
                int64_t new_off   = ((int64_t)b * H * num_new * D)
                                  + ((int64_t)h * num_new * D)
                                  + ((int64_t)t * D);
                std::memcpy(out + cache_off, new_kv + new_off, D * sizeof(float));
            }
        }
    }
}

}  // namespace cpu
}  // namespace custom_ops
