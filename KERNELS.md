# KERNELS.md — Deep Dive into Every Custom CUDA Kernel

> **Project:** simpleEndEndKernels — Custom PyTorch C++/CUDA Ops  
> **Audience:** Engineers who want to understand the *math*, the *why*, and the *how* of each GPU kernel in this project.  
> **Convention:** All kernels are registered through PyTorch's dispatcher (`TORCH_LIBRARY` / `TORCH_LIBRARY_IMPL`), so calling `torch.ops.custom_ops.<name>(...)` dispatches to the CUDA implementation when inputs live on GPU.

---

## Table of Contents

| # | Kernel | File | Section |
|---|--------|------|---------|
| 1 | [Tiled GEMM (Matrix Multiply)](#1-tiled-gemm-matrix-multiply) | `gemm_cuda.cu` | §1 |
| 2 | [Flash Attention](#2-flash-attention) | `flash_attention_cuda.cu` | §2 |
| 3 | [RMSNorm](#3-rmsnorm-root-mean-square-normalization) | `rms_norm_cuda.cu` | §3 |
| 4 | [RoPE (Rotary Positional Embedding)](#4-rope-rotary-positional-embedding) | `rope_cuda.cu` | §4 |
| 5 | [SiLU & Fused SwiGLU](#5-silu--fused-swiglu) | `swiglu_cuda.cu` | §5 |
| 6 | [Fused Softmax](#6-fused-softmax) | `fused_softmax_cuda.cu` | §6 |
| 7 | [KV-Cache Update](#7-kv-cache-update) | `kv_cache_cuda.cu` | §7 |
| 8 | [INT8 Quantized MatMul (W8A16)](#8-int8-quantized-matmul-w8a16) | `quantized_matmul_cuda.cu` | §8 |
| 9 | [Mixture of Experts (MoE) Gating & Aggregation](#9-mixture-of-experts-moe-gating--aggregation) | `moe_cuda.cu` | §9 |

---

## Common Notation

| Symbol | Meaning |
|--------|---------|
| $B$ | Batch size |
| $H$ | Number of attention heads |
| $N$ | Sequence length (number of tokens) |
| $D$ or $d$ | Hidden dimension or head dimension |
| $M, K, N_{\text{col}}$ | Matrix dimensions: $A$ is $(M \times K)$, $B$ is $(K \times N_{\text{col}})$ |
| $\sigma(x)$ | Sigmoid function $= \frac{1}{1 + e^{-x}}$ |
| $\odot$ | Element-wise (Hadamard) product |
| $\gamma$ | Learnable scale (weight) vector |
| $\varepsilon$ | Small constant for numerical stability (e.g. $10^{-6}$) |
| $E$ | Number of experts in an MoE layer |
| $K$ or `top_k` | Number of experts selected per token |

---

## 1. Tiled GEMM (Matrix Multiply)

**File:** `custom_ops/gemm_cuda.cu` · **Op name:** `custom_ops::matmul`

### 1.1 What It Does

General matrix multiply (GEMM) is the workhorse of deep learning. Every linear layer, every projection, every logit computation boils down to:

$$C = A \times B$$

where $A$ is $(M \times K)$, $B$ is $(K \times N)$, producing $C$ of shape $(M \times N)$.

Each element of $C$ is a dot product:

$$C_{i,j} = \sum_{k=0}^{K-1} A_{i,k} \cdot B_{k,j}$$

### 1.2 Why It Matters

A naïve triple-nested loop on the CPU is $O(MNK)$ with terrible memory access patterns. On a GPU with thousands of cores, we can compute many $C_{i,j}$ entries in parallel — but **global memory bandwidth** is the bottleneck, not arithmetic. Reading $A$ and $B$ from device DRAM is ~100× slower than doing a multiply-add. The key optimization is **tiling**: load small sub-blocks into fast on-chip **shared memory** and reuse them many times.

### 1.3 The Tiling Algorithm

We choose a tile size $T$ (here $T = 16$). The idea:

1. **Divide** $C$ into $T \times T$ sub-blocks. Each CUDA thread-block is responsible for one sub-block of $C$.
2. **Iterate** over the $K$ dimension in chunks of $T$. In each chunk:
   - **Load** a $T \times T$ tile of $A$ and a $T \times T$ tile of $B$ from global memory into shared memory.
   - **Compute** the partial dot products: each thread accumulates $T$ multiply-adds.
   - **Synchronise** all threads before the next tile.
3. **Write** the final accumulated value back to global memory.

Visually:

```
     K dimension ──────────►
   ┌──────┬──────┬──────┬──────┐
   │ Tile │ Tile │ Tile │ ...  │  ← A (M × K)
   │  0   │  1   │  2   │      │
   ├──────┤      │      │      │
   │      │      │      │      │
   └──────┴──────┴──────┴──────┘

   For each tile t = 0, 1, 2, ...
     tileA[ty][tx] ← A[row, t*T + tx]   (cooperative load)
     tileB[ty][tx] ← B[t*T + ty, col]   (cooperative load)
     __syncthreads()
     for k = 0..T-1: sum += tileA[ty][k] * tileB[k][tx]
     __syncthreads()

   C[row][col] = sum
```

### 1.4 Why Shared Memory Helps

Without tiling, each element of $A$ is read from global memory $N$ times, and each element of $B$ is read $M$ times. With tiling:
- Each element of $A$ is read from global memory **once** and reused by $T$ threads within the tile.
- **Data reuse factor** = $T = 16$, cutting global memory traffic by $16\times$.

Shared memory has ~100× lower latency than global memory (registers are even faster, but limited in size).

### 1.5 CUDA Implementation Details

| Parameter | Value |
|-----------|-------|
| `GEMM_TILE_SIZE` | 16 |
| Threads per block | $16 \times 16 = 256$ |
| Grid dims | $\lceil N/16 \rceil \times \lceil M/16 \rceil$ |
| Shared memory | $2 \times 16 \times 16 \times 4$ bytes = 2 KB |
| Boundary handling | Zero-padding for tiles that extend beyond matrix edges |
| Loop unrolling | `#pragma unroll` on the inner $k$-loop |

### 1.6 Complexity

- **Arithmetic:** $O(MNK)$ — same as naïve, but much better utilised.
- **Memory loads from DRAM:** reduced by factor $T$ compared to naïve.
- **Shared memory:** $O(T^2)$ per block.

---

## 2. Flash Attention

**File:** `custom_ops/flash_attention_cuda.cu` · **Op name:** `custom_ops::flash_attention`

### 2.1 What It Does

Self-attention is the core mechanism of every Transformer. Given queries $Q$, keys $K$, and values $V$ — all of shape $(B, H, N, d)$ — the standard attention formula is:

$$\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{Q K^\top}{\sqrt{d}}\right) V$$

Breaking it down:

1. **Score matrix:** $S = \frac{Q K^\top}{\sqrt{d}}$ — shape $(N \times N)$. Entry $S_{i,j}$ measures how much token $i$ "attends to" token $j$.
2. **Softmax:** row-wise softmax converts scores to probabilities $P_{i,j} = \frac{e^{S_{i,j}}}{\sum_k e^{S_{i,k}}}$.
3. **Weighted sum:** $O = P V$ — each output row is a weighted mix of value vectors.

### 2.2 The Memory Problem

The score matrix $S$ is $(N \times N)$. For a 4096-token sequence, that's $4096^2 = 16.7$ million entries — **per head, per batch element**. This eats GPU memory and kills performance because:

- **Materialising** the full $N \times N$ matrix requires $O(N^2)$ memory.
- Writing it to DRAM and reading it back for softmax + matmul with $V$ is bandwidth-limited.

Flash Attention (Dao et al., 2022) solves this: compute attention in **tiles** and use the **online softmax** trick so we **never** materialise the full $N \times N$ matrix.

### 2.3 The Online Softmax Trick

Standard softmax requires two passes: (1) find $\max$ of all scores, (2) compute $\exp(x_i - \max) / \sum \exp(x_j - \max)$.

Online softmax lets us compute softmax **incrementally** as we see new blocks of scores. At any point, we maintain:
- $m_i$ — running maximum of all scores seen so far for query row $i$
- $l_i$ — running sum of $\exp(\text{score} - m_i)$
- $o_i$ — running unnormalised output (weighted sum of $V$ rows)

When we see a new block of scores, we update:

$$m_i^{\text{new}} = \max(m_i^{\text{old}}, \max(\text{block scores}))$$

$$\text{correction} = e^{m_i^{\text{old}} - m_i^{\text{new}}}$$

$$l_i^{\text{new}} = l_i^{\text{old}} \times \text{correction} + \sum_j e^{S_{i,j} - m_i^{\text{new}}}$$

$$o_i^{\text{new}} = o_i^{\text{old}} \times \text{correction} + \sum_j e^{S_{i,j} - m_i^{\text{new}}} \cdot V_j$$

After processing **all** KV blocks, we normalise: $O_i = o_i / l_i$.

The correction factor rescales the old accumulator to account for the fact that the maximum has changed — this is what makes the whole thing numerically stable and equivalent to full softmax.

### 2.4 Algorithm Step-by-Step

```
For each (batch, head):
  For each Q-block of Br rows:
    Initialise: m = -∞, l = 0, O_acc = 0

    For each KV-block of Bc columns:
      1. Load K_tile (Bc × d) into shared memory
      2. Compute S = Q_rows @ K_tile^T           → Br × Bc scores
      3. Scale: S *= 1/√d
      4. Find block_max of S
      5. m_new = max(m, block_max)
      6. correction = exp(m_old − m_new)
      7. Rescale: l *= correction, O_acc *= correction
      8. P = exp(S − m_new), l += sum(P)
      9. Load V_tile (Bc × d) into shared memory
     10. O_acc += P @ V_tile

    Normalise: O = O_acc / l
```

### 2.5 Memory Usage

- **Standard attention:** $O(N^2)$ — stores the full score matrix.
- **Flash Attention:** $O(N)$ — only stores the accumulators ($m$, $l$, $O$ per Q row) plus the shared-memory tiles ($B_r \times d + B_c \times d$).

For $N = 4096$, $d = 128$: Flash uses ~$4096 \times 128 \times 4$ bytes ≈ 2 MB per head vs. ~$4096^2 \times 4$ bytes ≈ 64 MB for standard. That's a **32× reduction**.

### 2.6 CUDA Implementation Details

| Parameter | Value |
|-----------|-------|
| `FA_BR` (Q block rows) | 32 |
| `FA_BC` (KV block cols) | 32 |
| `FA_MAX_D` (max head dim) | 128 |
| Threads per block | 32 (one thread per Q row) |
| Grid dims | $\lceil N/32 \rceil \times (B \times H)$ |
| Shared memory | `K_tile` + `V_tile` = $2 \times 32 \times 128 \times 4$ bytes = 32 KB |
| Per-thread registers | `q_reg[128]` + `o_acc[128]` + `s[32]` + `p[32]` + scalars |
| Cooperative loading | Each of 32 threads loads $32/32 = 1$ row of K/V tile |

### 2.7 Why Flash Attention Is Faster

1. **Fewer DRAM reads/writes** — tiles stay in shared memory + registers.
2. **No $O(N^2)$ intermediate** — the attention matrix is never written to global memory.
3. **Better arithmetic intensity** — more FLOPs per byte loaded.
4. **Scales linearly** in memory, enabling much longer sequences.

---

## 3. RMSNorm (Root Mean Square Normalization)

**File:** `custom_ops/rms_norm_cuda.cu` · **Op name:** `custom_ops::rms_norm`

### 3.1 What It Does

RMSNorm normalises each token's hidden state by its **root mean square**, then applies a learnable scale:

$$\text{RMSNorm}(x, \gamma, \varepsilon) = \frac{x}{\text{RMS}(x)} \cdot \gamma$$

where

$$\text{RMS}(x) = \sqrt{\frac{1}{D} \sum_{i=1}^{D} x_i^2 + \varepsilon}$$

Equivalently, each element is computed as:

$$\text{out}_i = \frac{x_i \cdot \gamma_i}{\sqrt{\frac{1}{D}\sum_{j=1}^{D} x_j^2 + \varepsilon}}$$

### 3.2 Why RMSNorm Instead of LayerNorm?

LayerNorm computes both **mean** and **variance**, then normalises:

$$\text{LayerNorm}(x) = \frac{x - \mu}{\sqrt{\sigma^2 + \varepsilon}} \cdot \gamma + \beta$$

RMSNorm drops the mean subtraction and the bias $\beta$, keeping only the scale $\gamma$. This:

1. **Reduces computation** — one fewer reduction (no mean).
2. **Reduces parameters** — no $\beta$ bias vector.
3. **Works just as well** — empirically, the mean subtraction contributes very little to training stability; the scaling is what matters.
4. **Adopted by LLaMA, Mistral, Gemma, Qwen, DeepSeek** and most modern LLMs.

### 3.3 Step-by-Step Computation

For a single hidden vector $x = [x_1, x_2, \dots, x_D]$ with learnable weights $\gamma = [\gamma_1, \gamma_2, \dots, \gamma_D]$:

1. **Sum of squares:** $\displaystyle \text{ss} = \sum_{i=1}^{D} x_i^2$
2. **Mean square:** $\displaystyle \text{ms} = \frac{\text{ss}}{D}$
3. **RMS:** $\displaystyle \text{rms} = \sqrt{\text{ms} + \varepsilon}$
4. **Inverse RMS:** $\displaystyle \text{rms\_inv} = \frac{1}{\text{rms}}$ (using fast `rsqrtf`)
5. **Output:** $\displaystyle \text{out}_i = x_i \times \text{rms\_inv} \times \gamma_i$

### 3.4 CUDA Kernel Design

The kernel uses a **tree reduction** in shared memory to efficiently compute $\sum x_i^2$ across all $D$ elements of a row.

```
1 block per row (per token's hidden vector)
═══════════════════════════════════════════

Phase 1 — Partial sums:
  Each thread loops over its slice of D elements:
    local_sum += x[i]²
  Store local_sum in shared memory sdata[threadIdx.x]

Phase 2 — Tree reduction:
  stride = blockDim.x / 2
  while stride > 0:
    if threadIdx.x < stride:
      sdata[threadIdx.x] += sdata[threadIdx.x + stride]
    __syncthreads()
    stride >>= 1
  Now sdata[0] = sum of all x²

Phase 3 — Compute inverse RMS:
  rms_inv = rsqrtf(sdata[0] / D + ε)

Phase 4 — Normalise & scale:
  Each thread loops over its slice:
    out[i] = x[i] * rms_inv * γ[i]
```

**Tree reduction illustrated** (8 threads for simplicity):

```
Step 0: [a₀] [a₁] [a₂] [a₃] [a₄] [a₅] [a₆] [a₇]
Step 1: [a₀+a₄] [a₁+a₅] [a₂+a₆] [a₃+a₇]
Step 2: [a₀+a₄+a₂+a₆] [a₁+a₅+a₃+a₇]
Step 3: [     total sum     ]

log₂(8) = 3 steps instead of 7 sequential additions → O(log D) depth
```

### 3.5 CUDA Implementation Details

| Parameter | Value |
|-----------|-------|
| `RMS_BLOCK` | 256 |
| Threads per block | $\min(D, 256)$ |
| Grid dims | `num_rows` (total elements / $D$) |
| Shared memory | $256 \times 4$ bytes = 1 KB |
| Reduction | Tree reduction in shared memory |
| Loop stride | Threads loop with stride `blockDim.x` if $D > 256$ |
| Fast math | `rsqrtf()` for inverse square root |

### 3.6 Numerical Example

Let $D = 4$, $x = [1, 2, 3, 4]$, $\gamma = [1, 1, 1, 1]$, $\varepsilon = 10^{-6}$:

$$\text{ss} = 1 + 4 + 9 + 16 = 30$$
$$\text{ms} = 30/4 = 7.5$$
$$\text{rms\_inv} = 1/\sqrt{7.5 + 10^{-6}} \approx 0.3651$$
$$\text{out} = [0.365, 0.730, 1.095, 1.461]$$

---

## 4. RoPE (Rotary Positional Embedding)

**File:** `custom_ops/rope_cuda.cu` · **Op name:** `custom_ops::rope`

### 4.1 What It Does

Transformers need to know the **order** of tokens (otherwise "the cat sat on the mat" and "mat the on sat cat the" would be identical). RoPE encodes position information by **rotating** pairs of dimensions in the query and key vectors.

The formula for each consecutive pair of dimensions $(2i, 2i+1)$ at position $n$ is:

$$\begin{bmatrix} \text{out}_{2i} \\ \text{out}_{2i+1} \end{bmatrix} = \begin{bmatrix} \cos\theta_{n,i} & -\sin\theta_{n,i} \\ \sin\theta_{n,i} & \cos\theta_{n,i} \end{bmatrix} \begin{bmatrix} x_{2i} \\ x_{2i+1} \end{bmatrix}$$

Or in scalar form:

$$\text{out}_{2i} = x_{2i} \cdot \cos(\theta_{n,i}) - x_{2i+1} \cdot \sin(\theta_{n,i})$$
$$\text{out}_{2i+1} = x_{2i} \cdot \sin(\theta_{n,i}) + x_{2i+1} \cdot \cos(\theta_{n,i})$$

where the angle $\theta_{n,i}$ encodes both the **position** $n$ and the **dimension** $i$:

$$\theta_{n,i} = n \cdot \frac{1}{10000^{2i/D}}$$

### 4.2 Why Rotation? The Geometric Intuition

Imagine each pair of dimensions as a 2D plane. RoPE **rotates** the vector in that plane by an angle proportional to the token's position.

The magic property: the **dot product** between two rotated vectors depends only on the **relative** position between them:

$$\langle \text{RoPE}(q, m), \text{RoPE}(k, n) \rangle = f(\mathbf{q}, \mathbf{k}, m - n)$$

This means:
- Token at position 5 attending to token at position 3 sees the **same** relative encoding as position 100 attending to position 98.
- The model learns patterns like "the token 2 positions ago" rather than "the token at absolute position 3."
- RoPE **naturally generalises** to longer sequences not seen during training.

### 4.3 The Frequency Schedule

Different dimension pairs rotate at different frequencies:

| Pair $i$ | Frequency $\omega_i = 10000^{-2i/D}$ | Wavelength |
|-----------|--------------------------------------|------------|
| 0 | $1.0$ | $2\pi \approx 6$ tokens |
| 1 | $10000^{-2/128} \approx 0.74$ | ~8.5 tokens |
| $D/4$ | $10000^{-0.5} = 0.01$ | ~628 tokens |
| $D/2 - 1$ | $10000^{-1} = 0.0001$ | ~62,832 tokens |

Low-index pairs oscillate rapidly (capturing fine-grained position), while high-index pairs oscillate slowly (capturing long-range position). This is analogous to how different frequency bands in a Fourier transform capture different scales of a signal.

### 4.4 Precomputed cos/sin Caches

The angles only depend on position and dimension index, not on the actual values of Q/K. So they are **precomputed once**:

```python
def build_rope_cache(seq_len, dim, base=10000.0):
    freqs = 1.0 / (base ** (torch.arange(0, dim, 2) / dim))   # (D/2,)
    positions = torch.arange(seq_len)                            # (N,)
    angles = positions[:, None] * freqs[None, :]                 # (N, D/2)
    return torch.cos(angles), torch.sin(angles)                  # each (N, D/2)
```

The kernel receives these precomputed `cos_cache` and `sin_cache` tensors of shape $(N, D/2)$.

### 4.5 CUDA Kernel Design

```
Input: x (B, N, H, D),  cos_cache (N, D/2),  sin_cache (N, D/2)
Total pairs = B × N × H × (D/2)
One thread per pair.

Thread idx → decode → (b, n, h, pair)
  x0 = x[b, n, h, 2*pair]
  x1 = x[b, n, h, 2*pair + 1]
  c  = cos_cache[n, pair]
  s  = sin_cache[n, pair]
  out[..., 2*pair]     = x0 * c  −  x1 * s
  out[..., 2*pair + 1] = x0 * s  +  x1 * c
```

This is a **pure element-wise** kernel (no shared memory, no reductions), making it extremely fast and bandwidth-bound.

### 4.6 CUDA Implementation Details

| Parameter | Value |
|-----------|-------|
| Threads per block | 256 |
| Grid dims | $\lceil \text{total\_pairs} / 256 \rceil$ |
| Shared memory | None (pure element-wise) |
| Input layout | $(B, N, H, D)$ — consecutive pairs in memory |
| Operations per thread | 4 multiplies + 1 add + 1 subtract |

### 4.7 Numerical Example

Position $n=3$, dimension pair $i=0$, $D=128$:

$$\theta = 3 \times 10000^{0/128} = 3 \times 1 = 3 \text{ radians}$$
$$\cos(3) \approx -0.99, \quad \sin(3) \approx 0.14$$

If $x_0 = 1.0$, $x_1 = 0.5$:
$$\text{out}_0 = 1.0 \times (-0.99) - 0.5 \times 0.14 = -1.06$$
$$\text{out}_1 = 1.0 \times 0.14 + 0.5 \times (-0.99) = -0.355$$

---

## 5. SiLU & Fused SwiGLU

**File:** `custom_ops/swiglu_cuda.cu` · **Op names:** `custom_ops::silu`, `custom_ops::swiglu`

### 5.1 SiLU (Sigmoid Linear Unit)

Also known as **Swish**, SiLU is a smooth, non-monotonic activation function:

$$\text{SiLU}(x) = x \cdot \sigma(x) = \frac{x}{1 + e^{-x}}$$

**Graph shape:**
- For large positive $x$: $\sigma(x) \approx 1$, so $\text{SiLU}(x) \approx x$ (like linear)
- For large negative $x$: $\sigma(x) \approx 0$, so $\text{SiLU}(x) \approx 0$ (like ReLU)
- At $x = 0$: $\text{SiLU}(0) = 0$
- Slightly negative dip: near $x \approx -1.28$, the function reaches a minimum of $\approx -0.278$

```
          ╱
  SiLU   ╱
        ╱
  ─────╱──── ← slight dip below zero
  ____╱
```

**Why SiLU over ReLU?**
- **Smooth** — no kink at zero; better gradient flow.
- **Non-monotonic** — the slight negative region helps with information flow.
- **Empirically stronger** in Transformers and large language models.

### 5.2 SwiGLU (Swish-Gated Linear Unit)

SwiGLU is the **gating mechanism** used in the MLP (feed-forward) block of LLaMA and most modern LLMs. It uses **two** parallel linear projections — a "gate" path and an "up" path:

$$\text{SwiGLU}(\text{gate}, \text{up}) = \text{SiLU}(\text{gate}) \odot \text{up}$$

In the context of a Transformer MLP:

$$\text{gate} = x W_{\text{gate}} \qquad \text{up} = x W_{\text{up}}$$
$$\text{hidden} = \text{SiLU}(\text{gate}) \odot \text{up}$$
$$\text{output} = \text{hidden} \cdot W_{\text{down}}$$

The "gate" path decides **how much** information flows, while the "up" path carries the actual information. The element-wise multiplication merges them.

### 5.3 Why Fuse?

Without fusion, you'd need:
1. **Kernel 1:** Compute $\text{SiLU}(\text{gate})$ — reads `gate` from DRAM, writes result to DRAM.
2. **Kernel 2:** Compute $\text{SiLU}(\text{gate}) \times \text{up}$ — reads intermediate + `up` from DRAM, writes to DRAM.

That's **4 DRAM reads + 2 writes** for 3 arrays.

With fusion into a single kernel:
- **2 reads** (`gate` + `up`) + **1 write** (`out`) — that's it.
- **50% less memory traffic**, and no intermediate tensor allocation.

### 5.4 CUDA Kernel Design

Both kernels are purely **element-wise** (no shared memory, no reductions):

**SiLU kernel:**
```
idx = blockIdx.x * blockDim.x + threadIdx.x
if idx < n:
    v = x[idx]
    out[idx] = v / (1.0 + exp(-v))
```

**Fused SwiGLU kernel:**
```
idx = blockIdx.x * blockDim.x + threadIdx.x
if idx < n:
    g = gate[idx]
    silu_g = g / (1.0 + exp(-g))     ← SiLU of gate
    out[idx] = silu_g * up[idx]       ← multiply with up
```

### 5.5 CUDA Implementation Details

| Parameter | Value |
|-----------|-------|
| Threads per block | 256 |
| Grid dims | $\lceil n / 256 \rceil$ |
| Shared memory | None (element-wise) |
| Operations per thread | 1 exp + 1 add + 1 div + 1 mul (SiLU); +1 extra mul (SwiGLU) |
| Memory access | Fully coalesced (contiguous threads access contiguous memory) |

### 5.6 Numerical Example

$\text{gate} = [2.0, -1.0, 0.0]$, $\text{up} = [1.0, 3.0, 2.0]$:

| $i$ | $g$ | $\sigma(g)$ | $\text{SiLU}(g)$ | $\text{up}$ | $\text{SwiGLU}$ |
|-----|-----|------------|------------------|------|----------|
| 0 | 2.0 | 0.881 | 1.762 | 1.0 | 1.762 |
| 1 | −1.0 | 0.269 | −0.269 | 3.0 | −0.806 |
| 2 | 0.0 | 0.500 | 0.000 | 2.0 | 0.000 |

---

## 6. Fused Softmax

**File:** `custom_ops/fused_softmax_cuda.cu` · **Op name:** `custom_ops::fused_softmax`

### 6.1 What It Does

Softmax converts a vector of arbitrary real numbers into a probability distribution:

$$\text{softmax}(x)_i = \frac{e^{x_i}}{\sum_{j=1}^{D} e^{x_j}}$$

Used for: attention scores, final logit-to-probability conversion, temperature-scaled sampling.

### 6.2 The Numerical Stability Problem

Naïvely computing $e^{x_i}$ can overflow if $x_i$ is large (e.g. $e^{100} \approx 10^{43}$). The standard fix is to subtract the max first:

$$\text{softmax}(x)_i = \frac{e^{x_i - \max(x)}}{\sum_{j} e^{x_j - \max(x)}}$$

This is mathematically identical (the $e^{-\max}$ cancels in numerator and denominator) but keeps all exponents $\leq 0$, preventing overflow.

### 6.3 Three-Pass Fused Kernel

A naïve implementation would launch **three separate kernels**: (1) find max, (2) compute exp and sum, (3) divide. Each kernel reads from and writes to global memory — that's 6 global memory passes for one softmax.

Our **fused** kernel does it all in a single launch with shared-memory reductions:

```
Pass 1 — Find max:
  Each thread scans its portion of the row → local_max
  Tree reduction in shared memory → row_max

Pass 2 — Compute exp and sum:
  Each thread: e = exp(x[i] − row_max), writes e to output, accumulates local_sum
  Tree reduction in shared memory → row_sum

Pass 3 — Normalise:
  Each thread: out[i] *= (1 / row_sum)
```

### 6.4 The Tree Reduction (in Detail)

We use the same tree reduction pattern as RMSNorm, but here we use it **twice** — once for max, once for sum.

For the max reduction:

```
Each thread produces local_max from scanning D/blockDim.x elements.
Shared memory: sdata[threadIdx.x] = local_max

Reduction rounds:
  stride = 128: threads 0-127 compare with threads 128-255
  stride = 64:  threads 0-63  compare with threads 64-127
  stride = 32:  threads 0-31  compare with threads 32-63
  stride = 16:  threads 0-15  compare with threads 16-31
  stride = 8:   threads 0-7   compare with threads 8-15
  stride = 4:   threads 0-3   compare with threads 4-7
  stride = 2:   threads 0-1   compare with threads 2-3
  stride = 1:   thread  0     compares with thread  1

Result: sdata[0] = global max
Rounds: log₂(256) = 8   ← O(log n) parallel reduction
```

### 6.5 Why Fusion Matters

| Approach | Global memory passes | Kernel launches |
|----------|---------------------|-----------------|
| 3 separate kernels | 6 (2 per kernel: read + write) | 3 |
| Fused kernel | 2 (1 read + 1 write) | 1 |

The fused kernel is up to **3× faster** because it's limited by memory bandwidth, not compute.

### 6.6 CUDA Implementation Details

| Parameter | Value |
|-----------|-------|
| `SOFTMAX_BLOCK` | 256 |
| Threads per block | $\min(D, 256)$ |
| Grid dims | `num_rows` (= product of all dims except last) |
| Shared memory | $256 \times 4$ bytes = 1 KB |
| Reductions | 2 tree reductions (max, then sum) |
| Intermediate storage | exp values written to output buffer (reused in-place) |

### 6.7 Numerical Example

$x = [2.0, 1.0, 0.1]$:

1. $\max(x) = 2.0$
2. $e^{2.0-2.0} = 1.0, \quad e^{1.0-2.0} = 0.368, \quad e^{0.1-2.0} = 0.150$
3. $\text{sum} = 1.0 + 0.368 + 0.150 = 1.518$
4. $\text{softmax} = [0.659, 0.242, 0.099]$ — sums to 1.0 ✓

---

## 7. KV-Cache Update

**File:** `custom_ops/kv_cache_cuda.cu` · **Op name:** `custom_ops::kv_cache_update`

### 7.1 What It Does

During autoregressive generation (when an LLM generates text one token at a time), the model computes keys $K$ and values $V$ for each new token and needs to keep a running history of all previous tokens' keys and values. This is the **KV-cache**.

Without a KV-cache, generating token $t$ would require recomputing attention over all $t$ tokens from scratch — that's $O(t^2)$ total work for generating $t$ tokens. With a KV-cache, we only compute the **new** token's K/V and look up the old ones — reducing total work to $O(t)$.

### 7.2 The Problem with `torch.cat`

A naïve approach:

```python
k_cache = torch.cat([k_cache, new_k], dim=2)  # sequence dimension
v_cache = torch.cat([v_cache, new_v], dim=2)
```

This **allocates a brand-new tensor** and copies all old data plus new data every step. For a cache of shape $(B, H, t, D)$:
- **Step 1:** allocate + copy 1 row
- **Step 2:** allocate + copy 2 rows
- ...
- **Step $t$:** allocate + copy $t$ rows

Total copies: $1 + 2 + \cdots + t = O(t^2)$. Plus all the tensor allocations hammer the CUDA memory allocator.

### 7.3 Our Solution: Scatter Write

We **pre-allocate** a cache of shape $(B, H, \text{max\_seq}, D)$ at the beginning of generation, and then simply **write** new tokens into the correct position:

```
cache[:, :, seq_pos : seq_pos + num_new, :] = new_kv
```

This is a single $O(\text{num\_new} \times D)$ write — no copies of old data, no allocations.

### 7.4 CUDA Kernel Design

The kernel is a simple **scatter write**:

```
Total elements to write: B × H × num_new × D
One thread per element.

Thread idx → decode → (b, h, t, d)
  cache_offset = b * (H * max_seq * D) + h * (max_seq * D) + (seq_pos + t) * D + d
  cache[cache_offset] = new_kv[idx]
```

The kernel only touches the `num_new` rows that need updating. The rest of the cache buffer is untouched.

### 7.5 Memory Layout

```
Cache tensor: (B, H, max_seq, D)

Before update (seq_pos = 3, generating 5th token):
┌──────────────────────────────────────────┐
│ K₀ │ K₁ │ K₂ │ K₃ │    │    │    │  ... │  ← old tokens
└──────────────────────────────────────────┘
                       ▲
                  seq_pos = 4

After update:
┌──────────────────────────────────────────┐
│ K₀ │ K₁ │ K₂ │ K₃ │ K₄ │    │    │  ... │  ← new token inserted
└──────────────────────────────────────────┘
```

### 7.6 CUDA Implementation Details

| Parameter | Value |
|-----------|-------|
| Threads per block | 256 |
| Grid dims | $\lceil (B \times H \times \text{num\_new} \times D) / 256 \rceil$ |
| Shared memory | None (pure scatter write) |
| In-place? | Cloned first for functional purity (PyTorch dispatcher requirement) |
| Bounds check | Verifies `seq_pos + num_new ≤ max_seq` before launch |

### 7.7 Performance Comparison

| Method | Work per step | Allocations | Total for $T$ steps |
|--------|--------------|-------------|---------------------|
| `torch.cat` | $O(t \cdot D)$ copy | 1 new tensor | $O(T^2 D)$ |
| Our scatter | $O(D)$ write | 0 | $O(TD)$ |

For generating 2048 tokens with $D = 128$: the `torch.cat` approach copies ~268 million elements total; our scatter writes ~262K elements. That's a **1000× reduction** in memory traffic.

---

## 8. INT8 Quantized MatMul (W8A16)

**File:** `custom_ops/quantized_matmul_cuda.cu` · **Op name:** `custom_ops::quantized_matmul`

### 8.1 What It Does

Large language models like LLaMA-70B have billions of weight parameters. Storing all of them as 32-bit floats requires enormous GPU memory. **Weight quantization** shrinks each weight from 32 bits to 8 bits — a **4× reduction** in memory.

This kernel performs matrix multiplication where:
- **Activations** ($x$) remain at full **float32** precision ("A16" = activations in 16+ bits)
- **Weights** ($W$) are stored as **int8** ("W8" = weights in 8 bits)
- A per-column **scale** factor enables dequantization on-the-fly

### 8.2 Quantization Math

**Quantizing** a float weight $w$ to int8:

$$w_{\text{int8}} = \text{round}\!\left(\frac{w}{s}\right), \qquad s = \frac{\max(|w_{\text{col}}|)}{127}$$

where $s$ is a per-column (or per-tensor) scale factor, and the result is clamped to $[-128, 127]$.

**Dequantizing** back:

$$\hat{w} = w_{\text{int8}} \times s$$

This is approximate: $\hat{w} \approx w$ with some quantization error. The error is bounded by $|w - \hat{w}| \leq s/2$.

### 8.3 The W8A16 MatMul

Given:
- $x$ : $(M \times K)$ float32 activations
- $W_{\text{int8}}$ : $(K \times N)$ int8 weights
- $\text{scale}$ : $(N,)$ float32 per-column scale

The computation is:

$$\text{out}_{m,n} = \sum_{k=0}^{K-1} x_{m,k} \cdot \underbrace{(W_{\text{int8},k,n} \times \text{scale}_n)}_{\text{dequantized weight}}$$

Since $\text{scale}_n$ is constant across the $k$-summation, we can factor it out:

$$\text{out}_{m,n} = \text{scale}_n \cdot \sum_{k=0}^{K-1} x_{m,k} \cdot W_{\text{int8},k,n}$$

But in our kernel, we fuse the dequantization into the tile-loading step (multiply by scale when loading from global memory into shared memory), so the inner loop is pure float32 multiply-add.

### 8.4 Tiled Algorithm

The algorithm is identical to the standard tiled GEMM (Section 1), but with one twist: when loading the weight tile, we **dequantize** int8→float32:

```
For each tile t along K:
  tileX[ty][tx] = x[row, t*T + tx]                          ← float32
  tileW[ty][tx] = (float)w_int8[t*T + ty, col] * scale[col] ← dequantize!
  __syncthreads()

  for k = 0..T-1:
    sum += tileX[ty][k] * tileW[k][tx]                      ← float32 FMA
  __syncthreads()
```

The key insight: **dequantization happens once per element when loading into shared memory**, and the element is then reused $T$ times during the inner loop. This amortises the int8→float conversion cost.

### 8.5 Memory Savings

| Component | FP32 Size | INT8 Size | Savings |
|-----------|-----------|-----------|---------|
| Weight matrix $(K \times N)$ | $4KN$ bytes | $KN + 4N$ bytes | ~4× |
| Example: 4096 × 4096 | 64 MB | 16.02 MB | 4.0× |
| LLaMA-7B total weights | ~26 GB | ~6.5 GB | 4.0× |
| LLaMA-70B total weights | ~260 GB | ~65 GB | 4.0× |

The $4N$ extra bytes are for the scale vector — negligible for large matrices.

### 8.6 Accuracy Trade-off

Quantizing weights introduces a small error at each weight:

$$\text{max error per weight} = \frac{s}{2} = \frac{\max(|w_{\text{col}}|)}{254}$$

In practice:
- **INT8 quantization** loses ~0.1–0.5% accuracy on LLM benchmarks (negligible).
- The per-column scale captures most of the dynamic range.
- Outlier-aware methods (like GPTQ, AWQ) can further reduce error.

### 8.7 CUDA Implementation Details

| Parameter | Value |
|-----------|-------|
| `QGEMM_TILE` | 16 |
| Threads per block | $16 \times 16 = 256$ |
| Grid dims | $\lceil N/16 \rceil \times \lceil M/16 \rceil$ |
| Shared memory | `tileX` + `tileW` = $2 \times 16 \times 16 \times 4$ bytes = 2 KB |
| Weight loading | `static_cast<float>(w_int8[...]) * scale[col]` — fused dequantize |
| Loop unrolling | `#pragma unroll` on inner $k$-loop |
| Output init | `at::zeros(...)` — safe for partial tiles |

### 8.8 Numerical Example

$x = \begin{bmatrix} 1.0 & 2.0 \end{bmatrix}$, $W_{\text{int8}} = \begin{bmatrix} 10 \\ 20 \end{bmatrix}$, $\text{scale} = [0.1]$:

$$\text{out} = 1.0 \times (10 \times 0.1) + 2.0 \times (20 \times 0.1) = 1.0 \times 1.0 + 2.0 \times 2.0 = 5.0$$

If the original float weights were $W = [1.0, 2.0]^T$, the exact answer would also be 5.0 — perfect reconstruction in this case.

---

## Summary Comparison

| Kernel | Type | Math Core | Shared Mem? | Key Optimisation |
|--------|------|-----------|-------------|-----------------|
| Tiled GEMM | Compute | $C = AB$ | ✅ 2 KB | Tile reuse ($16\times$ less DRAM) |
| Flash Attention | Compute | $\text{softmax}(QK^T/\sqrt{d}) V$ | ✅ 32 KB | Online softmax, $O(N)$ memory |
| RMSNorm | Reduction | $x \cdot \gamma / \text{RMS}(x)$ | ✅ 1 KB | Tree reduction for $\Sigma x^2$ |
| RoPE | Element-wise | 2D rotation per dim-pair | ❌ | One thread per pair, cos/sin precomputed |
| SiLU/SwiGLU | Element-wise | $x\sigma(x)$, $\text{SiLU}(g) \odot u$ | ❌ | Fused: halves memory traffic |
| Fused Softmax | Reduction | $e^{x_i - \max} / \Sigma$ | ✅ 1 KB | 3-pass fused, 2 tree reductions |
| KV-Cache | Scatter write | `cache[pos] = new` | ❌ | Pre-alloc + scatter vs. $O(t^2)$ cat |
| INT8 MatMul | Compute | $x \cdot (W_{\text{int8}} \times s)$ | ✅ 2 KB | Fused dequantize in tile load |
| MoE Gating | Router | $\text{softmax}(x W_g) \to \text{top-K}$ | ✅ dynamic | Fused dot + softmax + top-K |
| MoE Aggregate | Combine | $\sum w_k \cdot \text{expert}_k(x)$ | ❌ | 1 thread per (token, dim) |

---

## How They All Fit Together in a LLaMA Forward Pass

```
Input tokens
    │
    ▼
┌─────────────┐
│  Embedding   │  (table lookup — no custom kernel needed)
└─────┬───────┘
      │
      ▼ (repeat for each Transformer layer)
┌─────────────────────────────────────────────────┐
│  ┌─────────┐                                     │
│  │ RMSNorm │ ← Kernel 3: rms_norm_cuda          │
│  └────┬────┘                                     │
│       ▼                                          │
│  ┌──────────────────────┐                        │
│  │  Q, K, V Projections │ ← Kernel 1: gemm_cuda │
│  │  (3 × matmul)        │   or Kernel 8: quant  │
│  └────┬─────────────────┘                        │
│       ▼                                          │
│  ┌──────────┐                                    │
│  │  RoPE    │ ← Kernel 4: rope_cuda             │
│  │  (Q, K)  │                                    │
│  └────┬─────┘                                    │
│       ▼                                          │
│  ┌──────────────┐                                │
│  │ KV-Cache     │ ← Kernel 7: kv_cache_cuda     │
│  │ Update (K,V) │   (generation mode only)       │
│  └────┬─────────┘                                │
│       ▼                                          │
│  ┌────────────────┐                              │
│  │ Flash Attention │ ← Kernel 2: flash_attn      │
│  │ Q @ K^T → @ V  │                              │
│  └────┬───────────┘                              │
│       ▼                                          │
│  ┌──────────────┐                                │
│  │  O Projection │ ← Kernel 1 or 8              │
│  └────┬─────────┘                                │
│       ▼ (+ residual connection)                  │
│  ┌─────────┐                                     │
│  │ RMSNorm │ ← Kernel 3                         │
│  └────┬────┘                                     │
│       ▼                                          │
│  ┌──────────────────────────┐                    │
│  │  MLP (SwiGLU)            │                    │
│  │  gate = x @ W_gate       │ ← Kernel 1 or 8   │
│  │  up   = x @ W_up         │ ← Kernel 1 or 8   │
│  │  out  = SwiGLU(gate, up) │ ← Kernel 5        │
│  │  out  = out @ W_down     │ ← Kernel 1 or 8   │
│  └────┬─────────────────────┘                    │
│       ▼ (+ residual connection)                  │
└─────────────────────────────────────────────────┘
      │
      ▼
┌─────────────────┐
│  Final RMSNorm  │ ← Kernel 3
└────┬────────────┘
     ▼
┌─────────────────┐
│  LM Head MatMul │ ← Kernel 1 or 8
└────┬────────────┘
     ▼
┌─────────────────┐
│  Fused Softmax  │ ← Kernel 6 (for sampling)
└────┬────────────┘
     ▼
  Output token
```

Every single compute operation in a modern LLM forward pass maps to one of our 8 custom kernels. No default PyTorch/cuBLAS ops needed.

> **Mixtral Variant:** In a Mixtral-of-Experts model, the MLP block is replaced
> with a SparseMoE layer. The router (Kernel 9a: `moe_gate_topk`) selects top-K
> experts per token, each expert runs its own SwiGLU MLP (Kernels 1/5/8), and
> the outputs are combined (Kernel 9b: `moe_expert_aggregate`).

---

## 9. Mixture of Experts (MoE) Gating & Aggregation

**Files:** `custom_ops/moe_cuda.cu` · **Op names:** `custom_ops::moe_gate_topk`, `custom_ops::moe_expert_aggregate`

### 9.1 What Is Mixture of Experts?

Mixture of Experts (MoE) is a technique that allows a model to have a **very large** number of parameters while keeping the **per-token compute** small. Instead of one big dense MLP, we have $E$ separate "expert" MLPs, but each token only activates $K$ of them (where $K \ll E$).

**Why this matters:**
- Mixtral-8x7B has 8 experts × 7B parameters each ≈ 46.7B total parameters
- But each token only uses **top-2** experts ≈ 12.9B active parameters
- Same compute cost as a ~13B dense model, but with the **knowledge capacity** of a ~47B model
- This is why MoE models punch above their weight class in benchmarks

### 9.2 The MoE Forward Pass

Given input $x \in \mathbb{R}^{T \times H}$ (T tokens, H hidden dim) and E expert MLPs:

**Step 1 — Router scoring:**

$$\text{scores} = \text{softmax}(x \cdot W_g)$$

where $W_g \in \mathbb{R}^{H \times E}$ is the learned router weight matrix. This gives a probability distribution over experts for each token.

**Step 2 — Top-K selection:**

$$\text{indices}_t, \text{weights}_t = \text{top-K}(\text{scores}_t)$$

For each token $t$, select the $K$ experts with the highest scores. The weights are **renormalised** so they sum to 1:

$$\hat{w}_k = \frac{w_k}{\sum_{j=1}^{K} w_j}$$

**Step 3 — Expert execution:**

Only the selected experts are run. Each expert $e_k$ is a standard SwiGLU MLP:

$$\text{expert}_k(x_t) = W_{\text{down}}^{(k)} \cdot \text{SwiGLU}(W_{\text{gate}}^{(k)} x_t, \; W_{\text{up}}^{(k)} x_t)$$

**Step 4 — Weighted aggregation:**

$$\text{output}_t = \sum_{k=1}^{K} \hat{w}_k \cdot \text{expert}_k(x_t)$$

### 9.3 Kernel 1: Fused Router (`moe_gate_topk`)

This kernel fuses four operations into a single launch:
1. **Matrix-vector products:** compute gate logits $= x_t \cdot W_g$ for each token
2. **Softmax:** numerically stable softmax over $E$ expert scores
3. **Top-K selection:** find the $K$ largest scores
4. **Renormalisation:** normalise selected weights to sum to 1

#### Algorithm:

```
One CUDA block per token (T blocks total).
Threads cooperate on the dot product + softmax.

For token t:
  1. Cooperative dot product:
     Each thread computes scores for its assigned experts:
       scores[e] = Σ_h  x[t, h] × gate_weight[h, e]

  2. Shared-memory softmax:
     a. Tree reduction → find max(scores)
     b. scores[e] = exp(scores[e] − max)
     c. Tree reduction → find sum(scores)
     d. scores[e] /= sum

  3. Top-K (thread 0, insertion sort):
     Since E is small (8−64), a simple insertion sort
     into a register array of size K is optimal.
     Scan all E scores, maintain sorted top-K.

  4. Renormalise:
     w_sum = Σ top_k weights
     weights[k] /= w_sum

  Output: expert_indices[t, :K], expert_weights[t, :K]
```

#### Why Fuse?

Without fusion, you'd need:
1. A GEMM kernel for $x @ W_g$ (expensive launch overhead for small $E$)
2. A softmax kernel
3. A topk kernel
4. A renormalisation kernel

That's **4 kernel launches** and **4 global memory round-trips**. Our fused kernel does it in **1 launch** with all intermediate data in shared memory/registers.

#### CUDA Implementation Details:

| Parameter | Value |
|-----------|-------|
| Threads per block | 128 |
| Grid dims | $T$ (one block per token) |
| Shared memory | $(E + 128) \times 4$ bytes (scores + reduction buffer) |
| Top-K method | Insertion sort in registers (optimal for $K \leq 8$) |
| Max experts | 64 (`MOE_MAX_EXPERTS`) |
| Max top-K | 8 (`MOE_MAX_TOPK`) |

### 9.4 Kernel 2: Expert Aggregation (`moe_expert_aggregate`)

After all selected experts have been evaluated, this kernel computes the weighted sum:

$$\text{output}[t, d] = \sum_{k=0}^{K-1} w_k \cdot \text{expert\_outputs}[t, \text{idx}_k, d]$$

#### Algorithm:

```
One thread per (token, dimension) pair.
Total threads: T × D

For each (t, d):
  sum = 0
  for k in 0..top_k-1:
    eidx = expert_indices[t, k]
    sum += expert_weights[t, k] * expert_outputs[t, eidx, d]
  output[t, d] = sum
```

This is a simple **gather-and-reduce** operation. Each thread reads $K$ values from the expert output tensor (indexed by the selected expert indices) and computes a weighted sum.

#### CUDA Implementation Details:

| Parameter | Value |
|-----------|-------|
| Threads per block | 256 |
| Grid dims | $\lceil (T \times D) / 256 \rceil$ |
| Shared memory | None (pure gather + reduce) |
| Memory access | Indirect (gather via expert_indices) |
| Operations per thread | $K$ multiplies + $K$ adds |

### 9.5 The Full MoE Layer (Putting It Together)

In our Mixtral model (`custom_mixtral.py`), the MoE layer works as:

```
SparseMoELayer.forward(x):                    # x: (B, N, H)
  x_flat = x.reshape(T, H)                    # T = B × N

  # Router (CUDA kernel — fused)
  indices, weights = moe_gate_topk(x_flat, gate_weight, E, K)

  # Expert execution (sparse — only selected experts run)
  for each expert e:
    tokens_for_e = find tokens where e ∈ indices[t]
    if any tokens:
      expert_outputs[tokens_for_e, e] = expert_e(x_flat[tokens_for_e])

  # Aggregation (CUDA kernel)
  output = moe_expert_aggregate(expert_outputs, weights, indices)
  return output.reshape(B, N, H)
```

### 9.6 Sparsity: Why Only Top-K?

In Mixtral-8x7B with top-2 routing:

| Metric | Dense (all 8) | Sparse (top-2) | Savings |
|--------|--------------|----------------|----------|
| FLOPs per token | $8 \times \text{MLP}$ | $2 \times \text{MLP}$ | **4×** |
| Active parameters | 46.7B | 12.9B | **3.6×** |
| Memory (weights) | 46.7B | 46.7B | 1× (all stored) |
| Quality | Overkill | Same or better | — |

The router learns to specialise experts. Different experts handle different types of tokens (code, math, language, etc.), so routing to only the most relevant 2 experts per token is nearly as good as using all 8.

### 9.7 Load Balancing

A known problem: the router might learn to send most tokens to the same 1-2 experts, leaving others idle ("expert collapse"). Solutions:

1. **Auxiliary loss:** Add a penalty that encourages uniform expert utilisation during training
2. **Noise injection:** Add Gaussian noise to router logits during training
3. **Capacity factor:** Limit how many tokens each expert can handle

Our inference-focused implementation doesn't add the auxiliary loss (that's a training concern), but the routing mechanism naturally distributes load when using properly trained weights.

### 9.8 Numerical Example

$T = 2$ tokens, $E = 4$ experts, $K = 2$, $H = 4$:

Router logits after softmax:

| Token | Expert 0 | Expert 1 | Expert 2 | Expert 3 |
|-------|----------|----------|----------|----------|
| t=0 | 0.05 | **0.45** | 0.10 | **0.40** |
| t=1 | **0.50** | 0.05 | **0.35** | 0.10 |

Top-2 selection + renormalisation:

| Token | Selected | Raw Weights | Normalised |
|-------|----------|-------------|------------|
| t=0 | [1, 3] | [0.45, 0.40] | [0.529, 0.471] |
| t=1 | [0, 2] | [0.50, 0.35] | [0.588, 0.412] |

Final output:
$$\text{out}_0 = 0.529 \times \text{expert}_1(x_0) + 0.471 \times \text{expert}_3(x_0)$$
$$\text{out}_1 = 0.588 \times \text{expert}_0(x_1) + 0.412 \times \text{expert}_2(x_1)$$

---

## Further Reading

| Topic | Reference |
|-------|-----------|
| Tiled GEMM | NVIDIA CUDA Programming Guide, Ch. 5 "Shared Memory" |
| Flash Attention | Dao et al., "FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness", NeurIPS 2022 |
| RMSNorm | Zhang & Sennrich, "Root Mean Square Layer Normalization", NeurIPS 2019 |
| RoPE | Su et al., "RoFormer: Enhanced Transformer with Rotary Position Embedding", 2021 |
| SwiGLU | Shazeer, "GLU Variants Improve Transformer", 2020 |
| Online Softmax | Milakov & Gimelshein, "Online normalizer calculation for softmax", 2018 |
| Weight Quantization (W8A16) | Dettmers et al., "LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale", NeurIPS 2022 |
| KV-Cache | Pope et al., "Efficiently Scaling Transformer Inference", MLSys 2023 |
| Mixture of Experts | Shazeer et al., "Outrageously Large Neural Networks: The Sparsely-Gated MoE Layer", ICLR 2017 |
| Switch Transformer | Fedus et al., "Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity", JMLR 2022 |
| Mixtral | Jiang et al., "Mixtral of Experts", 2024 |
| Kernel Fusion | Ragan-Kelley et al., "Halide: A Language and Compiler for Optimizing Parallelism, Locality, and Recomputation", PLDI 2013 |

---

## 10. Fused Kernels (Forge Runtime Suite)

The fused kernels are **compound operations** that merge two separate kernel launches into one,
eliminating the intermediate global-memory round-trip. They are the targets of the
`runtime/fusion.py` pattern-matching engine.

### 10.1 Fused Linear + ReLU (`fused_linear_relu`)

**Operation:** $C = \text{relu}(A \times B)$

**Why fuse?** A standard `matmul → relu` sequence:
1. GEMM writes $C_{\text{raw}} = A B$ to HBM ($MN$ floats written)
2. ReLU reads $C_{\text{raw}}$ from HBM, writes $\max(0, C_{\text{raw}})$ back ($2MN$ memory ops)

The fused kernel applies ReLU *before writing* the final element to global memory:

$$C_{ij} = \max\!\Big(0,\; \sum_{k=0}^{K-1} A_{ik} \cdot B_{kj}\Big)$$

**Savings:** Eliminates $2MN$ bytes of intermediate memory traffic. For a (1024, 1024) matrix
with float32, that's **8 MB** saved per call.

**CUDA implementation:**
- Uses the same tiled GEMM (TILE=16) as our `gemm_cuda.cu`
- Each thread accumulates its dot product in registers
- Before writing to global memory: `C[row * N + col] = fmaxf(0.0f, sum)`
- One line difference from the un-fused GEMM — but 2× less memory traffic

```
┌─────────────────────────────────────────────┐
│  Shared Memory                              │
│  ┌───────────┐  ┌───────────┐               │
│  │ A_tile    │  │ B_tile    │               │
│  │ (16×16)   │  │ (16×16)   │               │
│  └───────────┘  └───────────┘               │
│         │              │                    │
│         └──────┬───────┘                    │
│                ▼                            │
│         sum += A_tile * B_tile              │
│                │                            │
│                ▼                            │
│         C[i,j] = max(0, sum)  ← fused ReLU │
│                │                            │
│                ▼                            │
│         Write to global memory (1× only)    │
└─────────────────────────────────────────────┘
```

**File:** `fused_ops_cuda.cu`, kernel `fused_linear_relu_kernel`
**CPU:** `fused_ops_cpu.cpp` with OpenMP collapse(2)

---

### 10.2 Fused Linear + GELU (`fused_linear_gelu`)

**Operation:** $C = \text{gelu}(A \times B)$

Uses the **tanh approximation** to GELU (same as GPT-2, BERT):

$$\text{gelu}(x) \approx \frac{x}{2}\left[1 + \tanh\!\left(\sqrt{\frac{2}{\pi}}\left(x + 0.044715\, x^3\right)\right)\right]$$

**CUDA implementation:**
- Identical tiled GEMM structure to fused_linear_relu
- After accumulation, applies `gelu_approx()` device function
- The `__device__` function computes the tanh approximation using CUDA's fast `tanhf()`

$$C_{ij} = \text{gelu}\!\Big(\sum_{k=0}^{K-1} A_{ik} \cdot B_{kj}\Big)$$

**Savings:** Same as linear+relu — eliminates $2MN$ bytes of intermediate memory traffic.

**File:** `fused_ops_cuda.cu`, kernel `fused_linear_gelu_kernel`

---

### 10.3 Fused Residual + RMSNorm (`fused_residual_rms_norm`)

**Operation:** $\text{out} = \text{RMSNorm}(x + \text{residual},\; \gamma,\; \varepsilon)$

This is the most common pattern in transformer architectures:
```python
hidden = attn(x) + x        # residual connection
hidden = rms_norm(hidden)    # normalisation
```

**Un-fused version** (2 kernels):
1. Element-wise add: `tmp[i] = x[i] + residual[i]` → writes $\text{rows} \times D$ floats
2. RMSNorm: reads `tmp`, computes $\text{RMS} = \sqrt{\frac{1}{D}\sum_i \text{tmp}_i^2 + \varepsilon}$,
   normalises → writes output

**Fused version** (1 kernel):
1. Each thread block handles one row
2. Load `x[i] + residual[i]` into shared memory (fused add)
3. Parallel tree reduction for $\sum_i v_i^2$
4. Compute $\text{RMS}^{-1} = 1 / \sqrt{S/D + \varepsilon}$
5. Normalise + scale: $\text{out}_i = v_i \times \text{RMS}^{-1} \times \gamma_i$

$$\text{out}_i = \frac{(x_i + \text{res}_i) \cdot \gamma_i}{\sqrt{\frac{1}{D}\sum_{j=0}^{D-1}(x_j + \text{res}_j)^2 + \varepsilon}}$$

**Savings:** Eliminates the entire intermediate `(x + residual)` tensor.
For a (batch × seq, 4096) hidden state in float32, that's **16 KB per row** saved.
In LLaMA-7B with 32 layers, each doing residual+norm twice → **64 avoided tensor writes** per forward pass.

**CUDA implementation:**
- Block size: `FUSED_RMS_BLOCK = 256`
- One block per row
- Shared memory: 256 floats for tree reduction
- Each thread handles $\lceil D / 256 \rceil$ elements, accumulates local sum-of-squares
- Tree reduction in shared memory to get row-level $S = \sum v_i^2$
- Second pass: normalise in-place and write to output

```
Block b (handles row b):
  ┌─────────────────────────────────────────────────┐
  │ Thread t:                                       │
  │   for each element i owned by t:                │
  │     v = x[b,i] + residual[b,i]    ← fused add  │
  │     local_ss += v * v                           │
  │   shared[t] = local_ss                          │
  │                                                 │
  │ Tree reduction:                                 │
  │   shared[t] += shared[t + stride]  (log₂ steps)│
  │   → shared[0] = total sum of squares           │
  │                                                 │
  │ rms_inv = rsqrt(shared[0] / D + eps)           │
  │                                                 │
  │ Thread t:                                       │
  │   for each element i owned by t:                │
  │     out[b,i] = v * rms_inv * weight[i]         │
  └─────────────────────────────────────────────────┘
```

**File:** `fused_ops_cuda.cu`, kernel `fused_residual_rms_norm_kernel`
**CPU:** `fused_ops_cpu.cpp` with OpenMP parallel for (one thread per row)

---

*Generated for the simpleEndEndKernels project. Each kernel described here is a working CUDA implementation registered in PyTorch's dispatcher and callable via `torch.ops.custom_ops.*`. The MoE kernels power the Mixtral model in `custom_mixtral.py`.*
