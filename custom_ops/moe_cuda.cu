/*
 * moe_cuda.cu
 * ───────────
 * Mixture of Experts (MoE) gating + dispatch — CUDA implementation.
 *
 * Used by: Mixtral-8x7B/8x22B, DeepSeek-V2/V3, Grok-1, Switch Transformer,
 *          DBRX, Qwen-MoE, Arctic, JetMoE, …
 *
 * The MoE layer replaces the dense MLP with a sparse routing mechanism:
 *
 *   1. Router scores:  scores = softmax(x @ W_gate)          (num_experts scores)
 *   2. Top-K selection: pick top_k experts per token
 *   3. Expert dispatch:  for each token, run ONLY the selected experts
 *   4. Combine:          output = Σ (weight_i × expert_i(x))
 *
 * This kernel implements a FUSED gated top-K expert dispatch:
 *
 *   moe_gate_topk(x, gate_weight, num_experts, top_k)
 *     → (expert_indices, expert_weights)
 *
 *   moe_expert_aggregate(expert_outputs[], expert_weights, expert_indices)
 *     → combined_output
 *
 * Reference: Shazeer et al., "Outrageously Large Neural Networks: The
 *            Sparsely-Gated Mixture-of-Experts Layer", ICLR 2017.
 *            Fedus et al., "Switch Transformers", JMLR 2022.
 *            Jiang et al., "Mixtral of Experts", 2024.
 */

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>

/* ── Softmax along last dim (row-wise) for small D (num_experts ≤ 256) ── */
#define MOE_MAX_EXPERTS 64
#define MOE_MAX_TOPK    8

// ─────────────────────────────────────────────────────────────────────
//  Kernel 1: Fused router — computes gate logits, softmax, top-K
//
//  x:            (T, H)          — input hidden states  (T=tokens, H=hidden)
//  gate_weight:  (H, E)          — router weight matrix (E=num_experts)
//  expert_idx:   (T, top_k)      — OUTPUT: selected expert indices
//  expert_w:     (T, top_k)      — OUTPUT: normalised expert weights
//
//  One block per token row.
//  Each block:
//    1. Compute logits = x[t] @ gate_weight → E scores (via dot products)
//    2. Softmax over E scores (shared-mem reduction)
//    3. Top-K selection (register-level insertion sort)
//    4. Renormalise selected weights to sum to 1
// ─────────────────────────────────────────────────────────────────────
__global__ void moe_gate_topk_kernel(
    const float* __restrict__ x,            // (T, H)
    const float* __restrict__ gate_weight,  // (H, E)
    int* __restrict__ expert_idx,           // (T, top_k)
    float* __restrict__ expert_w,           // (T, top_k)
    int T, int H, int E, int top_k)
{
    int t = blockIdx.x;       // one block per token
    if (t >= T) return;

    int tid = threadIdx.x;    // threads cooperate on dot products
    int blockSize = blockDim.x;

    // ── 1. Compute gate logits: scores[e] = dot(x[t], gate_weight[:, e]) ──
    // Shared memory for scores and reduction
    extern __shared__ float shared[];
    float* scores = shared;                      // [E] gate scores
    float* reduce_buf = shared + E;              // [blockSize] for reduction

    const float* x_row = x + (int64_t)t * H;

    // Each thread computes partial dot products for its assigned experts
    for (int e = tid; e < E; e += blockSize) {
        float dot = 0.0f;
        const float* gcol = gate_weight + e;     // column e, stride E
        for (int h = 0; h < H; ++h) {
            dot += x_row[h] * gcol[h * E];
        }
        scores[e] = dot;
    }
    __syncthreads();

    // ── 2. Softmax over E scores ──
    // 2a. Find max (tree reduction)
    float local_max = -1e20f;
    for (int e = tid; e < E; e += blockSize)
        local_max = fmaxf(local_max, scores[e]);
    reduce_buf[tid] = local_max;
    __syncthreads();

    for (int stride = blockSize / 2; stride > 0; stride >>= 1) {
        if (tid < stride)
            reduce_buf[tid] = fmaxf(reduce_buf[tid], reduce_buf[tid + stride]);
        __syncthreads();
    }
    float smax = reduce_buf[0];
    __syncthreads();

    // 2b. Exp and sum
    float local_sum = 0.0f;
    for (int e = tid; e < E; e += blockSize) {
        float v = expf(scores[e] - smax);
        scores[e] = v;
        local_sum += v;
    }
    reduce_buf[tid] = local_sum;
    __syncthreads();

    for (int stride = blockSize / 2; stride > 0; stride >>= 1) {
        if (tid < stride)
            reduce_buf[tid] += reduce_buf[tid + stride];
        __syncthreads();
    }
    float total = reduce_buf[0];
    __syncthreads();

    // 2c. Normalise
    float inv_total = 1.0f / total;
    for (int e = tid; e < E; e += blockSize)
        scores[e] *= inv_total;
    __syncthreads();

    // ── 3. Top-K selection (thread 0 only — E is small, typically 8) ──
    if (tid == 0) {
        // Insertion sort into register arrays
        float top_vals[MOE_MAX_TOPK];
        int   top_ids[MOE_MAX_TOPK];
        for (int k = 0; k < top_k; ++k) {
            top_vals[k] = -1.0f;
            top_ids[k]  = -1;
        }

        for (int e = 0; e < E; ++e) {
            float s = scores[e];
            // Find insertion position
            if (s > top_vals[top_k - 1]) {
                // Shift down
                int pos = top_k - 1;
                while (pos > 0 && s > top_vals[pos - 1]) {
                    top_vals[pos] = top_vals[pos - 1];
                    top_ids[pos]  = top_ids[pos - 1];
                    pos--;
                }
                top_vals[pos] = s;
                top_ids[pos]  = e;
            }
        }

        // ── 4. Renormalise top-K weights to sum to 1 ──
        float wsum = 0.0f;
        for (int k = 0; k < top_k; ++k)
            wsum += top_vals[k];
        float inv_wsum = 1.0f / wsum;

        for (int k = 0; k < top_k; ++k) {
            expert_idx[t * top_k + k] = top_ids[k];
            expert_w[t * top_k + k]   = top_vals[k] * inv_wsum;
        }
    }
}


// ─────────────────────────────────────────────────────────────────────
//  Kernel 2: Expert aggregation — weighted sum of selected expert outputs
//
//  expert_outputs:  (T, E, D)   — all expert outputs (but only top_k used)
//  expert_weights:  (T, top_k)  — normalised weights from gating
//  expert_indices:  (T, top_k)  — which experts were selected
//  output:          (T, D)      — combined output
//
//  One thread per (token, dim) pair.
// ─────────────────────────────────────────────────────────────────────
__global__ void moe_expert_aggregate_kernel(
    const float* __restrict__ expert_outputs,  // (T, E, D)
    const float* __restrict__ expert_weights,  // (T, top_k)
    const int*   __restrict__ expert_indices,  // (T, top_k)
    float* __restrict__ output,                // (T, D)
    int T, int E, int D, int top_k)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = T * D;
    if (idx >= total) return;

    int d = idx % D;
    int t = idx / D;

    float sum = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        int eidx = expert_indices[t * top_k + k];
        float w  = expert_weights[t * top_k + k];
        // expert_outputs layout: (T, E, D)
        sum += w * expert_outputs[((int64_t)t * E + eidx) * D + d];
    }
    output[(int64_t)t * D + d] = sum;
}


// ─────────────────────────────────────────────────────────────────────
//  Torch wrappers
// ─────────────────────────────────────────────────────────────────────

/*
 * moe_gate_topk_cuda
 *
 * Router: compute gate scores, softmax, and top-K selection.
 * Returns tuple of (expert_indices, expert_weights).
 */
std::tuple<at::Tensor, at::Tensor> moe_gate_topk_cuda(
    const at::Tensor& x,
    const at::Tensor& gate_weight,
    int64_t num_experts,
    int64_t top_k)
{
    TORCH_CHECK(x.is_cuda(), "moe_gate_topk: x must be CUDA");
    TORCH_CHECK(gate_weight.is_cuda(), "moe_gate_topk: gate_weight must be CUDA");
    TORCH_CHECK(x.is_contiguous() && gate_weight.is_contiguous(),
                "moe_gate_topk: inputs must be contiguous");
    TORCH_CHECK(x.dim() == 2, "moe_gate_topk: x must be 2-D (T, H)");
    TORCH_CHECK(gate_weight.dim() == 2, "moe_gate_topk: gate_weight must be 2-D (H, E)");
    TORCH_CHECK(x.size(1) == gate_weight.size(0),
                "moe_gate_topk: x.size(1) must match gate_weight.size(0)");
    TORCH_CHECK(gate_weight.size(1) == num_experts,
                "moe_gate_topk: gate_weight.size(1) must match num_experts");
    TORCH_CHECK(top_k >= 1 && top_k <= num_experts && top_k <= MOE_MAX_TOPK,
                "moe_gate_topk: top_k must be in [1, min(num_experts, ", MOE_MAX_TOPK, ")]");
    TORCH_CHECK(num_experts <= MOE_MAX_EXPERTS,
                "moe_gate_topk: num_experts must be <= ", MOE_MAX_EXPERTS);

    at::cuda::CUDAGuard device_guard(x.device());

    int T = x.size(0);
    int H = x.size(1);
    int E = num_experts;
    int K = top_k;

    auto expert_idx = at::empty({T, K}, x.options().dtype(at::kInt));
    auto expert_w   = at::empty({T, K}, x.options());

    int threads = 128;  // enough for cooperative dot products
    // Shared memory: scores[E] + reduce_buf[threads]
    int smem_bytes = (E + threads) * sizeof(float);

    moe_gate_topk_kernel<<<T, threads, smem_bytes,
                           at::cuda::getCurrentCUDAStream()>>>(
        x.data_ptr<float>(), gate_weight.data_ptr<float>(),
        expert_idx.data_ptr<int>(), expert_w.data_ptr<float>(),
        T, H, E, K);

    return std::make_tuple(expert_idx, expert_w);
}


/*
 * moe_expert_aggregate_cuda
 *
 * Weighted combination of selected expert outputs.
 */
at::Tensor moe_expert_aggregate_cuda(
    const at::Tensor& expert_outputs,
    const at::Tensor& expert_weights,
    const at::Tensor& expert_indices)
{
    TORCH_CHECK(expert_outputs.is_cuda() && expert_weights.is_cuda() && expert_indices.is_cuda(),
                "moe_expert_aggregate: all inputs must be CUDA tensors");
    TORCH_CHECK(expert_outputs.is_contiguous() && expert_weights.is_contiguous()
                && expert_indices.is_contiguous(),
                "moe_expert_aggregate: all inputs must be contiguous");
    TORCH_CHECK(expert_outputs.dim() == 3,
                "moe_expert_aggregate: expert_outputs must be 3-D (T, E, D)");
    TORCH_CHECK(expert_weights.dim() == 2 && expert_indices.dim() == 2,
                "moe_expert_aggregate: weights/indices must be 2-D (T, top_k)");

    int T = expert_outputs.size(0);
    int E = expert_outputs.size(1);
    int D = expert_outputs.size(2);
    int top_k = expert_weights.size(1);

    TORCH_CHECK(expert_weights.size(0) == T && expert_indices.size(0) == T,
                "moe_expert_aggregate: T dimension mismatch");
    TORCH_CHECK(expert_indices.size(1) == top_k,
                "moe_expert_aggregate: top_k dimension mismatch");

    at::cuda::CUDAGuard device_guard(expert_outputs.device());
    auto output = at::empty({T, D}, expert_outputs.options());

    int total = T * D;
    int threads = 256;
    int blocks = (total + threads - 1) / threads;

    moe_expert_aggregate_kernel<<<blocks, threads, 0,
                                  at::cuda::getCurrentCUDAStream()>>>(
        expert_outputs.data_ptr<float>(), expert_weights.data_ptr<float>(),
        expert_indices.data_ptr<int>(), output.data_ptr<float>(),
        T, E, D, top_k);

    return output;
}
