/*
 * moe_cpu.cpp
 * ───────────
 * C++ (OpenMP) implementation of Mixture of Experts gating + aggregation.
 *
 * 1. moe_gate_topk:  router scoring + softmax + top-K selection
 * 2. moe_expert_aggregate:  weighted sum of selected expert outputs
 */

#include "moe_cpu.h"
#include <cmath>
#include <cstring>
#include <algorithm>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace custom_ops {
namespace cpu {

void moe_gate_topk(const float* x, const float* gate_weight,
                   int* expert_idx, float* expert_w,
                   int T, int H, int E, int top_k)
{
#ifdef _OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for (int t = 0; t < T; ++t) {
        const float* x_row = x + (int64_t)t * H;

        // ── 1. Compute gate logits: scores[e] = dot(x_row, gate_weight[:, e]) ──
        std::vector<float> scores(E, 0.0f);
        for (int e = 0; e < E; ++e) {
            float dot = 0.0f;
            for (int h = 0; h < H; ++h) {
                dot += x_row[h] * gate_weight[h * E + e];
            }
            scores[e] = dot;
        }

        // ── 2. Softmax over E scores ──
        float max_s = *std::max_element(scores.begin(), scores.end());
        float sum_exp = 0.0f;
        for (int e = 0; e < E; ++e) {
            scores[e] = std::exp(scores[e] - max_s);
            sum_exp += scores[e];
        }
        float inv_sum = 1.0f / sum_exp;
        for (int e = 0; e < E; ++e)
            scores[e] *= inv_sum;

        // ── 3. Top-K selection (partial sort) ──
        // Build (score, index) pairs
        std::vector<std::pair<float, int>> scored(E);
        for (int e = 0; e < E; ++e)
            scored[e] = {scores[e], e};

        // Partial sort: top_k largest at the front
        std::partial_sort(scored.begin(), scored.begin() + top_k, scored.end(),
                          [](const auto& a, const auto& b) { return a.first > b.first; });

        // ── 4. Renormalise top-K weights ──
        float wsum = 0.0f;
        for (int k = 0; k < top_k; ++k)
            wsum += scored[k].first;
        float inv_wsum = 1.0f / wsum;

        for (int k = 0; k < top_k; ++k) {
            expert_idx[t * top_k + k] = scored[k].second;
            expert_w[t * top_k + k]   = scored[k].first * inv_wsum;
        }
    }
}


void moe_expert_aggregate(const float* expert_outputs,
                          const float* expert_weights,
                          const int* expert_indices,
                          float* output,
                          int T, int E, int D, int top_k)
{
#ifdef _OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for (int t = 0; t < T; ++t) {
        float* out_row = output + (int64_t)t * D;
        std::memset(out_row, 0, D * sizeof(float));

        for (int k = 0; k < top_k; ++k) {
            int eidx = expert_indices[t * top_k + k];
            float w  = expert_weights[t * top_k + k];
            const float* eout = expert_outputs + ((int64_t)t * E + eidx) * D;
            for (int d = 0; d < D; ++d) {
                out_row[d] += w * eout[d];
            }
        }
    }
}

}  // namespace cpu
}  // namespace custom_ops
