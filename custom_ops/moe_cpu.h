/*
 * moe_cpu.h
 * ─────────
 * Header for the Mixture of Experts gating + aggregation C++ CPU kernels.
 */

#pragma once
#include <cstdint>

namespace custom_ops {
namespace cpu {

/// MoE gating: softmax(x @ gate_weight) → top-K selection.
/// x:            (T, H)  float32
/// gate_weight:  (H, E)  float32
/// expert_idx:   (T, K)  int32  OUTPUT
/// expert_w:     (T, K)  float32 OUTPUT
void moe_gate_topk(const float* x, const float* gate_weight,
                   int* expert_idx, float* expert_w,
                   int T, int H, int E, int top_k);

/// MoE expert aggregation: weighted sum of selected expert outputs.
/// expert_outputs:  (T, E, D) float32
/// expert_weights:  (T, K)    float32
/// expert_indices:  (T, K)    int32
/// output:          (T, D)    float32 OUTPUT
void moe_expert_aggregate(const float* expert_outputs,
                          const float* expert_weights,
                          const int* expert_indices,
                          float* output,
                          int T, int E, int D, int top_k);

}  // namespace cpu
}  // namespace custom_ops
