/*
 * flash_attention_cuda.cu
 * ───────────────────────
 * CUDA implementation of Flash Attention (forward only).
 *
 *   O = softmax( Q @ K^T / scale ) @ V
 *
 * Inputs:  Q        (B, H, Nq,  d)    B=batch, H=heads, Nq=query seq_len, d=head_dim
 *          K, V     (B, H, Nkv, d)    Nkv=key/value seq_len (may differ from Nq)
 * Output:  O        (B, H, Nq,  d)
 *
 * Algorithm (Dao et al., 2022):
 * ─────────────────────────────
 * Instead of materialising the full N×N attention matrix (O(N²) memory),
 * we tile over blocks of K/V in the OUTER loop and blocks of Q in the
 * INNER dimension handled by the thread-block.
 *
 * Each thread-block owns Br rows of Q and streams through Bc-sized
 * blocks of K and V, accumulating the output using an **online softmax**
 * (running max & running sum) so we never store more than O(Br × Bc) of
 * the attention scores at any point.
 *
 * Memory: O(N) instead of O(N²).
 * Key trick: online softmax correction lets us update O on-the-fly as
 * we see new K/V blocks, without needing a second pass.
 */

#include <torch/library.h>
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>

// Tile sizes — tuned for sm_80+ (A100 / H100).  Br = block rows of Q,
// Bc = block cols of K/V processed per outer iteration.
// MAX_D = maximum head dimension we support in shared memory.
#define FA_BR  32
#define FA_BC  32
#define FA_MAX_D 128

// ─────────────────────────────────────────────────────────────────
//  Flash Attention CUDA kernel
//
//  One thread-block handles FA_BR rows of the output for one
//  (batch, head).
//
//  Grid:  (ceil(N / FA_BR),  B * H)
//
//  For each KV-block j = 0 .. ceil(N/FA_BC)-1:
//    1. Load a FA_BC × d tile of K into shared memory
//    2. Compute S = Q_tile @ K_tile^T  (FA_BR × FA_BC scores)
//    3. Online-softmax: update running max (m), running sum (l),
//       partial O
//    4. Load a FA_BC × d tile of V into shared memory
//    5. O_tile += softmax_weights @ V_tile (with online correction)
//
//  After all KV-blocks, normalise:  O_row /= l_row
// ─────────────────────────────────────────────────────────────────
__global__ void flash_attention_kernel(
    const float* __restrict__ Q,    // (B, H, Nq,  d)
    const float* __restrict__ K,    // (B, H, Nkv, d)
    const float* __restrict__ V,    // (B, H, Nkv, d)
    float* __restrict__ O,          // (B, H, Nq,  d)
    int Nq,                         // query sequence length
    int Nkv,                        // key/value sequence length
    int d,                          // head dimension
    float scale                     // 1 / sqrt(d) typically
) {
    // Which (batch, head) does this block service?
    int bh      = blockIdx.y;              // flat (batch * H + head) index
    int q_start = blockIdx.x * FA_BR;     // first Q row for this block

    int tid = threadIdx.x;                // 0 .. FA_BR-1 (one thread per Q row)

    // Pointers into the correct (batch, head) slice
    const float* Q_bh = Q + bh * Nq  * d;
    const float* K_bh = K + bh * Nkv * d;
    const float* V_bh = V + bh * Nkv * d;
    float*       O_bh = O + bh * Nq  * d;

    // ── Shared memory ──────────────────────────────────────────────
    // K_tile and V_tile are loaded one Bc-block at a time.
    __shared__ float K_tile[FA_BC][FA_MAX_D];   // FA_BC × d
    __shared__ float V_tile[FA_BC][FA_MAX_D];   // FA_BC × d

    // ── Per-thread (per Q-row) accumulators ────────────────────────
    // Each thread owns ONE row of Q and accumulates into ONE row of O.
    float m_i = -1e20f;          // running max of scores for this Q row
    float l_i = 0.0f;           // running sum of exp(score - max)
    float o_acc[FA_MAX_D];       // accumulator for output row (in registers)
    for (int j = 0; j < d; ++j) o_acc[j] = 0.0f;

    int q_row = q_start + tid;   // global Q row index

    // Load my Q row into registers (only once).
    float q_reg[FA_MAX_D];
    if (q_row < Nq) {
        for (int j = 0; j < d; ++j)
            q_reg[j] = Q_bh[q_row * d + j];
    }

    // ── Outer loop: iterate over KV blocks ─────────────────────────
    int num_kv_blocks = (Nkv + FA_BC - 1) / FA_BC;

    for (int kv_b = 0; kv_b < num_kv_blocks; ++kv_b) {
        int kv_start = kv_b * FA_BC;

        // ── Load K_tile [FA_BC × d] cooperatively ──────────────────
        // Each of the FA_BR threads loads several rows of K_tile.
        for (int r = tid; r < FA_BC; r += FA_BR) {
            int k_row = kv_start + r;
            for (int j = 0; j < d; ++j) {
                K_tile[r][j] = (k_row < Nkv) ? K_bh[k_row * d + j] : 0.0f;
            }
        }
        __syncthreads();

        // ── Compute S = Q_row · K_tile^T (one score per KV row) ───
        float s[FA_BC];
        if (q_row < Nq) {
            for (int c = 0; c < FA_BC; ++c) {
                float dot = 0.0f;
                for (int j = 0; j < d; ++j)
                    dot += q_reg[j] * K_tile[c][j];
                s[c] = dot * scale;
                // mask out-of-bounds KV positions
                if (kv_start + c >= Nkv) s[c] = -1e20f;
            }
        }

        // ── Online softmax update ──────────────────────────────────
        // Find new block max and compute exp(s - new_max).
        float m_block = -1e20f;
        if (q_row < Nq) {
            for (int c = 0; c < FA_BC; ++c)
                m_block = fmaxf(m_block, s[c]);
        }

        float m_new = fmaxf(m_i, m_block);

        // Correction factor: rescale old accumulator
        float correction = (q_row < Nq) ? expf(m_i - m_new) : 0.0f;

        // Rescale running sum and O accumulator
        l_i = l_i * correction;
        for (int j = 0; j < d; ++j)
            o_acc[j] *= correction;

        // Compute P_block = exp(s - m_new) and accumulate into l_i
        float p[FA_BC];
        if (q_row < Nq) {
            for (int c = 0; c < FA_BC; ++c) {
                p[c] = expf(s[c] - m_new);
                l_i += p[c];
            }
        }

        m_i = m_new;

        // ── Load V_tile [FA_BC × d] cooperatively ──────────────────
        for (int r = tid; r < FA_BC; r += FA_BR) {
            int v_row = kv_start + r;
            for (int j = 0; j < d; ++j) {
                V_tile[r][j] = (v_row < Nkv) ? V_bh[v_row * d + j] : 0.0f;
            }
        }
        __syncthreads();

        // ── Accumulate: O_acc += P_block @ V_tile ──────────────────
        if (q_row < Nq) {
            for (int c = 0; c < FA_BC; ++c) {
                float p_val = p[c];
                for (int j = 0; j < d; ++j)
                    o_acc[j] += p_val * V_tile[c][j];
            }
        }

        __syncthreads();   // before loading next K/V tile
    }

    // ── Normalise: O = O_acc / l ───────────────────────────────────
    if (q_row < Nq) {
        float inv_l = 1.0f / l_i;
        for (int j = 0; j < d; ++j)
            O_bh[q_row * d + j] = o_acc[j] * inv_l;
    }
}

// ─────────────────────────────────────────────────────────────────
//  Torch wrapper — validates inputs, launches the kernel.
// ─────────────────────────────────────────────────────────────────
at::Tensor flash_attention_cuda(
    const at::Tensor& Q, const at::Tensor& K, const at::Tensor& V,
    double scale
) {
    TORCH_CHECK(Q.is_cuda() && K.is_cuda() && V.is_cuda(),
                "flash_attention: all inputs must be CUDA tensors");
    TORCH_CHECK(Q.is_contiguous() && K.is_contiguous() && V.is_contiguous(),
                "flash_attention: all inputs must be contiguous");
    TORCH_CHECK(Q.dim() == 4 && K.dim() == 4 && V.dim() == 4,
                "flash_attention: expected 4-D inputs (B, H, N, d)");
    // B, H, d must match; N (dim 2) may differ (autoregressive decoding)
    TORCH_CHECK(Q.size(0) == K.size(0) && Q.size(0) == V.size(0),
                "flash_attention: batch size mismatch");
    TORCH_CHECK(Q.size(1) == K.size(1) && Q.size(1) == V.size(1),
                "flash_attention: head count mismatch");
    TORCH_CHECK(Q.size(3) == K.size(3) && Q.size(3) == V.size(3),
                "flash_attention: head_dim mismatch");
    TORCH_CHECK(K.size(2) == V.size(2),
                "flash_attention: K and V must have the same sequence length");

    int B   = Q.size(0);
    int H   = Q.size(1);
    int Nq  = Q.size(2);
    int Nkv = K.size(2);
    int d   = Q.size(3);

    TORCH_CHECK(d <= FA_MAX_D,
                "flash_attention: head_dim ", d, " exceeds max supported ", FA_MAX_D);

    at::cuda::CUDAGuard device_guard(Q.device());
    auto O = at::empty_like(Q);   // (B, H, Nq, d)

    dim3 grid((Nq + FA_BR - 1) / FA_BR, B * H);
    dim3 block(FA_BR);

    flash_attention_kernel<<<grid, block, 0, at::cuda::getCurrentCUDAStream()>>>(
        Q.data_ptr<float>(), K.data_ptr<float>(), V.data_ptr<float>(),
        O.data_ptr<float>(), Nq, Nkv, d, static_cast<float>(scale));

    return O;
}
