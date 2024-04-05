/*
 * flash_attention_cpu.cpp
 * ───────────────────────
 * Hand-written C++ Flash Attention (forward only).
 *
 *   O = softmax(Q @ K^T / scale) @ V
 *
 * Inputs:  Q        (B, H, Nq,  d)
 *          K, V     (B, H, Nkv, d)    Nq may differ from Nkv
 * Output:  O        (B, H, Nq,  d)
 *
 * Uses **online softmax** (Milakov & Gimelshein, 2018; Dao et al., 2022)
 * to avoid materialising the full N×N attention matrix.  Memory is O(N)
 * instead of O(N²).  The algorithm tiles over blocks of K/V and
 * maintains a running max (m) and running sum (l) per query row.
 *
 * Block size Bc controls the KV-tile width.  32 is a good balance
 * between cache utilisation and register pressure on modern x86.
 */

#include "flash_attention_cpu.h"

#include <cmath>      // std::exp, std::fmax
#include <algorithm>  // std::min

#ifdef _OPENMP
#include <omp.h>
#endif

namespace custom_ops {
namespace cpu {

static constexpr int FA_BC_CPU = 32;   // KV block size

void flash_attention(const float* Q, const float* K, const float* V,
                     float* O, int B, int H, int Nq, int Nkv, int d,
                     float scale)
{
    int q_slice  = Nq  * d;   // elements per (batch, head) slice of Q / O
    int kv_slice = Nkv * d;   // elements per (batch, head) slice of K / V

#ifdef _OPENMP
    #pragma omp parallel for collapse(3) schedule(static)
#endif
    for (int b = 0; b < B; ++b) {
        for (int h = 0; h < H; ++h) {
            for (int i = 0; i < Nq; ++i) {
                // Pointers into this (batch, head) slice
                int bh = b * H + h;
                const float* Q_bh = Q + bh * q_slice;
                const float* K_bh = K + bh * kv_slice;
                const float* V_bh = V + bh * kv_slice;
                float*       O_bh = O + bh * q_slice;

                const float* q_row = Q_bh + i * d;

                // Per-row accumulators for online softmax
                float m_i = -1e20f;    // running max
                float l_i = 0.0f;      // running sum of exp(s - m)

                // Temporary accumulator for output row (stack-allocated).
                // Typical head_dim (64-128) fits comfortably on stack.
                float o_acc[128];
                for (int j = 0; j < d; ++j) o_acc[j] = 0.0f;

                // Iterate over KV in blocks of FA_BC_CPU
                int num_kv_blocks = (Nkv + FA_BC_CPU - 1) / FA_BC_CPU;
                for (int kv_b = 0; kv_b < num_kv_blocks; ++kv_b) {
                    int kv_start = kv_b * FA_BC_CPU;
                    int kv_end   = std::min(kv_start + FA_BC_CPU, Nkv);

                    // ── Compute scores: s[c] = q_row · K[kv_start+c] * scale
                    float s[FA_BC_CPU];
                    float m_block = -1e20f;
                    for (int c = 0; c < kv_end - kv_start; ++c) {
                        float dot = 0.0f;
                        const float* k_row = K_bh + (kv_start + c) * d;
                        for (int j = 0; j < d; ++j)
                            dot += q_row[j] * k_row[j];
                        s[c] = dot * scale;
                        if (s[c] > m_block) m_block = s[c];
                    }

                    // ── Online softmax update ─────────────────────
                    float m_new = std::fmax(m_i, m_block);
                    float correction = std::exp(m_i - m_new);

                    l_i *= correction;
                    for (int j = 0; j < d; ++j)
                        o_acc[j] *= correction;

                    // P_block = exp(s - m_new);  accumulate into l_i
                    for (int c = 0; c < kv_end - kv_start; ++c) {
                        float p = std::exp(s[c] - m_new);
                        l_i += p;

                        // O_acc += p * V[kv_start + c]
                        const float* v_row = V_bh + (kv_start + c) * d;
                        for (int j = 0; j < d; ++j)
                            o_acc[j] += p * v_row[j];
                    }

                    m_i = m_new;
                }

                // ── Normalise: O_row = O_acc / l ─────────────────
                float inv_l = 1.0f / l_i;
                for (int j = 0; j < d; ++j)
                    O_bh[i * d + j] = o_acc[j] * inv_l;
            }
        }
    }
}

}  // namespace cpu
}  // namespace custom_ops
