# Custom GPU Ops — Registered in PyTorch's Dispatcher (CUDA + C++ CPU)

A complete custom kernel ecosystem for LLM inference and training: **19 custom CUDA/C++ ops** registered directly into PyTorch's operator dispatcher using `TORCH_LIBRARY` / `TORCH_LIBRARY_IMPL`, a **full LLaMA-architecture model** and a **Mixtral-of-Experts model** built on those ops, a **transparent aten-override layer** that lets ANY stock HuggingFace model use the custom kernels with zero code changes, and a **Forge Runtime Suite** with lazy execution, graph compiler, op fusion, memory pool, profiler, distributed training, and mixed-precision support. **Works on both CUDA (NVIDIA GPUs) and CPU-only machines.**

---

## Table of Contents

1. [Overview](#overview)
2. [Project Structure](#project-structure)
3. [All 16 Registered Operators](#all-14-registered-operators)
4. [Two Ways to Use Custom Kernels](#two-ways-to-use-custom-kernels)
   - [Approach 1: Explicit — Custom LLaMA / Mixtral Model](#approach-1-explicit--custom-llama-model)
   - [Approach 2: Transparent — Stock HuggingFace Models](#approach-2-transparent--stock-huggingface-models)
5. [Build & Install](#build--install)
   - [Approach A: Standalone Extension (Quick)](#approach-a--standalone-extension-quick-iteration)
   - [Approach B: Full PyTorch Rebuild](#approach-b--build-pytorch-from-source-with-ops-baked-in)
6. [Scripts Reference](#scripts-reference)
   - [run_inference.py — Custom Model Inference & Fine-Tune](#run_inferencepy)
   - [run_hf_model.py — Stock HF Model with Custom Kernels](#run_hf_modelpy)
7. [INT8 Quantization](#int8-quantization)
8. [CUDA Kernel Design Notes](#cuda-kernel-design-notes)
9. [Architecture Diagrams](#architecture-diagrams)
10. [Tested Models](#tested-models)
11. [Run Tests](#run-tests)
12. [Next Steps](#next-steps)

---

<a id="overview"></a>
## 1. Overview

| What | Details |
|---|---|
| **19 custom ops** | Element-wise, GEMM, Flash Attention, RMSNorm, RoPE, SwiGLU, Fused Softmax, KV-Cache, INT8 MatMul, MoE Gating, MoE Aggregation, Fused Linear+ReLU, Fused Linear+GELU, Fused Residual+RMSNorm |
| **Dual backend** | CUDA (shared-memory tiling, tree reductions) + C++ CPU (OpenMP parallel) |
| **Auto-detection** | `setup.py` builds CUDA if `nvcc` found, otherwise CPU-only — same Python API |
| **Two usage modes** | (1) Explicit `torch.ops.custom_ops.*` calls, (2) Transparent aten-level override |
| **Forge Runtime** | Lazy execution, graph compiler, op fusion, memory pool, profiler, distributed, mixed-precision |
| **Models** | Full LLaMA architecture + Mixtral-of-Experts (GQA, RoPE, KV-cache, SwiGLU, MoE routing) |
| **HF integration** | Weight loading from any LLaMA/Mixtral-architecture HuggingFace model |
| **Quantization** | W8A16 INT8 — halves model weight memory |
| **Version** | 1.3.0 |

---

<a id="project-structure"></a>
## 2. Project Structure

```
simpleEndEndKernels/
│
├── custom_ops/                        # ─── Core C++/CUDA Source ───
│   ├── register_ops.cpp               # TORCH_LIBRARY: all 16 op schemas
│   │
│   ├── cpp_kernels.h / .cpp           # C++ element-wise kernels (OpenMP)
│   ├── cpu_ops.cpp                    # TORCH_LIBRARY_IMPL(CPU) for all 16 ops
│   ├── cuda_kernels.cu               # TORCH_LIBRARY_IMPL(CUDA) + element-wise CUDA kernels
│   │
│   ├── gemm_cuda.cu                   # Tiled shared-memory GEMM (TILE=16)
│   ├── gemm_cpu.h / .cpp             # CPU GEMM (TILE=32, OpenMP)
│   │
│   ├── flash_attention_cuda.cu        # Online-softmax Flash Attention (BR=32, BC=32, MAX_D=128)
│   ├── flash_attention_cpu.h / .cpp   # CPU Flash Attention
│   │
│   ├── rms_norm_cuda.cu              # Shared-memory tree reduction (BLOCK=256)
│   ├── rms_norm_cpu.h / .cpp         # CPU RMSNorm
│   │
│   ├── rope_cuda.cu                  # One thread per dimension pair
│   ├── rope_cpu.h / .cpp             # CPU RoPE
│   │
│   ├── swiglu_cuda.cu               # Fused silu(gate) * up
│   ├── swiglu_cpu.h / .cpp          # CPU SiLU + SwiGLU
│   │
│   ├── fused_softmax_cuda.cu         # 3-pass shared-memory softmax (BLOCK=256)
│   ├── fused_softmax_cpu.h / .cpp    # CPU fused softmax
│   │
│   ├── kv_cache_cuda.cu             # Scatter-write into pre-allocated buffer
│   ├── kv_cache_cpu.h / .cpp        # CPU KV-cache update
│   │
│   ├── quantized_matmul_cuda.cu      # W8A16 tiled GEMM (TILE=16)
│   ├── quantized_matmul_cpu.h / .cpp # CPU INT8 matmul
│   │
│   ├── moe_cuda.cu                   # MoE fused gating + expert aggregation
│   ├── moe_cpu.h / .cpp              # CPU MoE kernels
│   │
│   ├── fused_ops_cuda.cu             # Fused GEMM+ReLU, GEMM+GELU, Residual+RMSNorm
│   ├── fused_ops_cpu.h / .cpp        # CPU fused kernels (OpenMP)
│   │
│   └── CMakeLists.txt                # For PyTorch source-tree builds
│
├── runtime/                           # ─── Forge Runtime Suite ───
│   ├── __init__.py                    # Public API exports
│   ├── config.py                      # RuntimeConfig (all knobs + presets)
│   ├── graph_ir.py                    # Graph IR: DAG of Nodes and Values
│   ├── tracer.py                      # TorchDispatchMode op tracer
│   ├── fusion.py                      # Pattern-matching op fusion engine
│   ├── compiler.py                    # Graph compiler (fuse→sort→mem-plan→lower)
│   ├── executor.py                    # Lazy executor + LRU graph cache
│   ├── memory_pool.py                 # CUDA caching allocator (size classes)
│   ├── profiler.py                    # GPU timing + Chrome trace export
│   ├── distributed.py                 # NCCL wrappers, TP, PP, gradient sync
│   └── mixed_precision.py             # FP16/BF16 auto-casting, loss scaling
│
├── custom_llama.py                    # ─── LLaMA Model (all custom ops) ───
├── custom_mixtral.py                  # ─── Mixtral MoE Model (all custom ops) ───
├── custom_ops_aten.py                 # ─── Transparent aten Override Layer ───
├── forge.py                           # ─── Forge Runtime Bridge API ───
│
├── run_inference.py                   # Inference / fine-tune / benchmark (custom model)
├── run_hf_model.py                    # Stock HF model + custom kernels demo
│
├── test_custom_ops.py                 # Test suite (all 19 ops, CPU + CUDA)
├── test_runtime.py                    # Test suite (Forge Runtime Suite)
├── setup.py                           # Standalone extension build (v1.3.0)
├── build_custom_pytorch.sh            # Full PyTorch source-tree build
├── GUIDE.md                           # Comprehensive technical guide (27 sections)
├── KERNELS.md                         # Kernel math + implementation deep-dive
├── setup_env.sh                       # One-shot environment setup (venv + deps + build)
├── requirements.txt                   # Python dependencies
└── README.md                          # This file
```

---

<a id="all-14-registered-operators"></a>
## 3. All 19 Registered Operators

All ops live under `torch.ops.custom_ops.*` and are dispatched by the standard PyTorch dispatcher — the correct backend (CUDA or CPU) is chosen automatically based on tensor device.

### Element-Wise Operations

| Python Call | Description | CUDA Strategy |
|---|---|---|
| `torch.ops.custom_ops.vector_add(a, b)` | c[i] = a[i] + b[i] | 1 thread per element |
| `torch.ops.custom_ops.vector_mul(a, b)` | c[i] = a[i] × b[i] | 1 thread per element |
| `torch.ops.custom_ops.relu_forward(x)` | max(0, x[i]) | 1 thread per element |
| `torch.ops.custom_ops.sigmoid_forward(x)` | 1 / (1 + exp(-x[i])) | 1 thread per element |
| `torch.ops.custom_ops.scalar_mul(x, s)` | s × x[i] | 1 thread per element |

### Core LLM Operations

| Python Call | Description | CUDA Strategy |
|---|---|---|
| `torch.ops.custom_ops.matmul(A, B)` | Tiled GEMM: C = A @ B | Shared-memory tiles (16×16) |
| `torch.ops.custom_ops.flash_attention(Q, K, V, scale)` | Scaled dot-product attention (O(N) memory) | Online softmax, tiled (BR=32, BC=32) |
| `torch.ops.custom_ops.rms_norm(x, weight, eps)` | x · γ / √(mean(x²) + ε) | Shared-memory tree reduction (256 threads) |
| `torch.ops.custom_ops.rope(x, cos, sin)` | Rotary Positional Embedding | 1 thread per dimension pair |
| `torch.ops.custom_ops.silu(x)` | SiLU/Swish: x · σ(x) | 1 thread per element |
| `torch.ops.custom_ops.swiglu(gate, up)` | Fused: silu(gate) × up | 1 thread per element |
| `torch.ops.custom_ops.fused_softmax(x)` | Numerically-stable softmax (last dim) | 3-pass shared-memory (256 threads) |
| `torch.ops.custom_ops.kv_cache_update(cache, new_kv, pos)` | Scatter-write into pre-allocated cache | 1 thread per element |
| `torch.ops.custom_ops.quantized_matmul(x, w_int8, scale)` | W8A16 dequant-on-the-fly GEMM | Tiled (16×16), dequant in registers |
| `torch.ops.custom_ops.moe_gate_topk(x, gate_w, E, K)` | MoE router: softmax + top-K selection | Fused dot + softmax + topK (1 block/token) |
| `torch.ops.custom_ops.moe_expert_aggregate(outs, w, idx)` | MoE weighted expert combination | 1 thread per (token, dim) |

### Fused Kernels (Forge Runtime Suite)

| Python Call | Description | CUDA Strategy |
|---|---|---|
| `torch.ops.custom_ops.fused_linear_relu(A, B)` | C = relu(A @ B) | Tiled GEMM + fused ReLU at write (16×16) |
| `torch.ops.custom_ops.fused_linear_gelu(A, B)` | C = gelu(A @ B) | Tiled GEMM + fused GELU tanh-approx (16×16) |
| `torch.ops.custom_ops.fused_residual_rms_norm(x, res, w, eps)` | out = rms_norm(x + res, w, ε) | Fused add + shared-mem reduction (256 threads) |

---

<a id="two-ways-to-use-custom-kernels"></a>
## 4. Two Ways to Use Custom Kernels

### Approach 1: Explicit — Custom LLaMA Model

**File:** `custom_llama.py`

A complete LLaMA-architecture model where every computation explicitly calls `torch.ops.custom_ops.*`. You have full control over which op runs where.

```python
import torch
import custom_ops_lib  # load the extension

from custom_llama import CustomLlamaForCausalLM, LlamaConfig, load_hf_weights
from transformers import AutoConfig

# Build model with custom ops
hf_config = AutoConfig.from_pretrained("TinyLlama/TinyLlama-1.1B-Chat-v1.0")
config = LlamaConfig.from_hf(hf_config)
model = CustomLlamaForCausalLM(config)
model = load_hf_weights(model, "TinyLlama/TinyLlama-1.1B-Chat-v1.0")

# Generate text — ALL computation goes through custom kernels
output_ids = model.generate(input_ids, max_new_tokens=100)
```

**What this model uses per forward pass:**

| Component | Custom Op |
|---|---|
| Layer normalization (every layer, 2×) | `rms_norm` |
| Q/K rotation in attention | `rope` |
| Scaled dot-product attention | `flash_attention` |
| KV cache append (autoregressive) | `kv_cache_update` |
| MLP gating activation | `swiglu` |
| All linear projections (Q/K/V/O/gate/up/down/lm_head) | `matmul` or `quantized_matmul` |
| Token sampling | `fused_softmax` |

**Model components in `custom_llama.py`:**

| Class / Function | Purpose |
|---|---|
| `LlamaConfig` | Dataclass mirroring HuggingFace, with `from_hf()` class method |
| `CustomLinear` | Uses `matmul` / `quantized_matmul`, has `quantize()` and `load_hf_weight()` |
| `CustomRMSNorm` | Wraps `custom_ops.rms_norm` |
| `build_rope_cache()` | Precomputes cos/sin rotation tables |
| `CustomAttention` | GQA + RoPE + Flash Attention + KV-cache |
| `CustomMLP` | gate/up → SwiGLU → down |
| `CustomTransformerBlock` | Pre-norm attention + pre-norm MLP + residuals |
| `CustomLlamaForCausalLM` | Full model: `forward()`, `generate()`, `quantize_weights()`, `allocate_kv_caches()` |
| `load_hf_weights()` | Maps HuggingFace state_dict keys to custom model parameters |

#### Mixtral MoE Variant

**File:** `custom_mixtral.py`

A complete Mixtral-of-Experts model that extends the same infrastructure with sparse expert routing:

```python
from custom_mixtral import CustomMixtralForCausalLM, MixtralConfig, load_hf_mixtral_weights
from transformers import AutoConfig

hf_config = AutoConfig.from_pretrained("mistralai/Mixtral-8x7B-v0.1")
config = MixtralConfig.from_hf(hf_config)
model = CustomMixtralForCausalLM(config)
model = load_hf_mixtral_weights(model, "mistralai/Mixtral-8x7B-v0.1")
output_ids = model.generate(input_ids, max_new_tokens=100)
```

**Additional MoE components:**

| Class / Function | Purpose |
|---|---|
| `MixtralConfig` | Extends LlamaConfig with `num_experts`, `num_experts_per_tok`, `from_hf()`, `tiny()` |
| `ExpertMLP` | Single SwiGLU expert (gate/up → silu(gate)×up → down) |
| `SparseMoELayer` | Router (gate → top-K) + sparse expert execution + weighted aggregation |
| `MixtralTransformerBlock` | Pre-norm attention + MoE MLP + residuals |
| `CustomMixtralForCausalLM` | Full model: `forward()`, `generate()`, `quantize_weights()` |
| `load_hf_mixtral_weights()` | Maps HuggingFace Mixtral state_dict (incl. `block_sparse_moe`) |

**MoE-specific ops per forward pass:**

| Component | Custom Op |
|---|---|
| Router gating (per MoE layer) | `moe_gate_topk` |
| Expert output merging (per MoE layer) | `moe_expert_aggregate` |
| Each expert MLP | `matmul` / `quantized_matmul` + `swiglu` |

### Approach 2: Transparent — Stock HuggingFace Models

**File:** `custom_ops_aten.py`

Load ANY HuggingFace model (Qwen, LLaMA, Mistral, Phi, Gemma, …) and have it automatically use custom kernels — **zero model code changes**.

```python
import custom_ops_lib
from custom_ops_aten import enable_custom_kernels, patch_hf_model, get_override_stats

# 1. Load stock HF model (unmodified)
from transformers import AutoModelForCausalLM
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2-0.5B", torch_dtype=torch.float32)

# 2. Patch RMSNorm modules → custom_ops.rms_norm
patch_hf_model(model)

# 3. Enable aten-level dispatch interception
enable_custom_kernels()

# 4. Run normally — aten::mm, aten::silu, aten::_softmax are intercepted
output = model.generate(input_ids, max_new_tokens=100)

# 5. See what was intercepted
print(get_override_stats())
```

**How it works — three complementary mechanisms:**

| # | Mechanism | What Gets Intercepted | How |
|---|---|---|---|
| 1 | **TorchDispatchMode** | `aten::mm` → `custom_ops.matmul`<br>`aten::addmm` → `custom_ops.matmul` + bias<br>`aten::silu` → `custom_ops.silu`<br>`aten::_softmax` → `custom_ops.fused_softmax` | Python-level dispatch override; intercepts ALL calls to these aten ops in the process |
| 2 | **Module patching** | Any module with class name ending in `RMSNorm` → `custom_ops.rms_norm` | `patch_hf_model()` walks the module tree and swaps modules in-place |
| 3 | **INT8 quantization** | `nn.Linear` → `custom_ops.quantized_matmul` | `quantize_hf_model()` replaces `nn.Linear` with `_QuantizedLinear` |

**Safety:** Falls back to native PyTorch for non-float32, non-contiguous, or unsupported shapes. Every fallback is recorded in the statistics.

**Three ways to activate:**

```python
# Way 1: Global enable/disable
from custom_ops_aten import enable_custom_kernels, disable_custom_kernels
enable_custom_kernels()
# ... all aten::mm / silu / softmax now go through custom kernels ...
disable_custom_kernels()

# Way 2: Context manager (scoped)
from custom_ops_aten import custom_kernel_mode
with custom_kernel_mode():
    output = model(input_ids)

# Way 3: Environment variable (zero code changes at all)
#   CUSTOM_OPS_ATEN=1  python your_training_script.py
```

**FAQ: Do I need to install the custom wheel?**

**Yes.** You must run `pip install -e .` (or install the built `.whl` file) so that the C++/CUDA extension `custom_ops_lib` is available. Once the extension is loaded (via `import custom_ops_lib`), the `TORCH_LIBRARY` macros register the ops into PyTorch's dispatcher. The Python-level `custom_ops_aten.py` then routes standard aten ops to those registered custom ops.

---

<a id="build--install"></a>
## 5. Build & Install

### One-Line Setup (Recommended)

The `setup_env.sh` script handles everything — creates a virtual environment,
installs PyTorch (with CUDA if available), installs all dependencies, builds the
19 custom ops, and verifies the installation:

```bash
bash setup_env.sh          # full setup (venv + deps + build + verify)
bash setup_env.sh --clean  # nuke existing .venv and start fresh
bash setup_env.sh --no-venv  # skip venv, install into current environment
```

Then activate and go:

```bash
source .venv/bin/activate   # bash/zsh
source .venv/bin/activate.csh  # tcsh/csh
python test_custom_ops.py   # verify all 19 ops
```

### Manual Setup

#### Prerequisites

```bash
pip install torch transformers datasets accelerate
```

#### Approach A — Standalone Extension (Quick Iteration)

Builds the ops as a separate shared library. Takes ~2 minutes.

```bash
# Build & install (editable mode — changes to .py files take effect immediately)
pip install -e .

# Or build a distributable wheel
python setup.py bdist_wheel
pip install dist/custom_ops_lib-*.whl

# Install with HuggingFace dependencies
pip install -e ".[hf]"
```

The build auto-detects CUDA:

| Environment | What Gets Built |
|---|---|
| **CUDA available** (`nvcc` on PATH) | CUDA kernels + C++ CPU kernels |
| **CPU only** (no `nvcc`) | C++ CPU kernels only (OpenMP) |

After installation:

```python
import torch
import custom_ops_lib   # ← triggers TORCH_LIBRARY registration

a = torch.ones(1024, device='cuda')
b = torch.ones(1024, device='cuda')
print(torch.ops.custom_ops.vector_add(a, b))
```

The wheel also ships these Python modules:
- `custom_ops_aten` — the aten-override layer
- `custom_llama` — the custom LLaMA model

### Approach B — Build PyTorch from Source with Ops Baked In

Clones PyTorch, injects `custom_ops/` into the source tree, and produces a custom `torch` wheel. Takes 1-3 hours.

```bash
chmod +x build_custom_pytorch.sh
./build_custom_pytorch.sh            # or: ./build_custom_pytorch.sh v2.4.0
```

After installation, ops exist **inside `torch`** — no extra import needed:

```python
import torch
torch.ops.custom_ops.vector_add(a, b)  # works without importing custom_ops_lib
```

---

<a id="scripts-reference"></a>
## 6. Scripts Reference

### `run_inference.py`

End-to-end script for the **custom LLaMA model** (`custom_llama.py`). Three modes:

| Mode | Flag | What it Does |
|---|---|---|
| **Inference** | *(default)* | Download HF model → load weights → generate text with KV-cache |
| **Fine-tune** | `--finetune` | Train last 2 layers via HF Trainer → redeploy with custom kernels |
| **Benchmark** | `--benchmark` | Micro-benchmark each custom op |

```bash
# Inference (TinyLlama fits in 16GB RAM)
python run_inference.py \
    --model TinyLlama/TinyLlama-1.1B-Chat-v1.0 \
    --prompt "Explain transformers in 3 sentences:"

# With INT8 quantization (halves memory)
python run_inference.py \
    --model TinyLlama/TinyLlama-1.1B-Chat-v1.0 \
    --quantize \
    --prompt "What is CUDA?"

# Fine-tune then run inference with custom ops
python run_inference.py \
    --model TinyLlama/TinyLlama-1.1B-Chat-v1.0 \
    --finetune \
    --prompt "Hello world"

# Benchmark all custom ops
python run_inference.py --benchmark
```

**Fine-tuning workflow:**

1. Load the HF model with autograd (standard `AutoModelForCausalLM`)
2. Freeze all layers except last 2 + `lm_head` (~3% of parameters trainable)
3. Train on a small dataset using HuggingFace `Trainer`
4. Save fine-tuned weights
5. Load into `CustomLlamaForCausalLM` with custom kernels
6. Run inference with the fine-tuned + custom-kernel model

| Argument | Default | Description |
|---|---|---|
| `--model` | `TinyLlama/TinyLlama-1.1B-Chat-v1.0` | HuggingFace model name or local path |
| `--prompt` | `"Explain the transformer..."` | Text prompt |
| `--max-tokens` | 128 | Max new tokens to generate |
| `--temperature` | 0.7 | Sampling temperature |
| `--top-k` | 50 | Top-k sampling |
| `--quantize` | off | Enable W8A16 INT8 quantization |
| `--finetune` | off | Fine-tune before inference |
| `--benchmark` | off | Micro-benchmark custom ops |

### `run_hf_model.py`

Runs a **stock HuggingFace model** (zero modifications) with custom kernel overrides.

```bash
# Basic (TinyLlama with custom kernels)
python run_hf_model.py

# Qwen model with INT8 quantization
python run_hf_model.py \
    --model Qwen/Qwen2-0.5B \
    --quantize \
    --prompt "What is deep learning?"

# Verbose mode (log every intercepted aten op)
python run_hf_model.py --verbose

# Compare: with vs. without custom kernels
python run_hf_model.py --model Qwen/Qwen2-0.5B                    # custom
python run_hf_model.py --model Qwen/Qwen2-0.5B --no-custom-kernels # native
```

| Argument | Default | Description |
|---|---|---|
| `--model` | `TinyLlama/TinyLlama-1.1B-Chat-v1.0` | HuggingFace model |
| `--prompt` | `"Explain how GPUs..."` | Text prompt |
| `--max-tokens` | 100 | Max new tokens |
| `--patch-rmsnorm` / `--no-patch-rmsnorm` | on | Replace RMSNorm with custom kernel |
| `--quantize` | off | INT8 Linear quantization |
| `--verbose` | off | Log each intercepted op |
| `--no-custom-kernels` | off | Disable overrides (for comparison) |

The script prints interception statistics at the end:

```
─── Custom Kernel Override Statistics ───
  Intercepted (using custom kernels):
    ✓ aten::mm                           ×1248
    ✓ aten::silu                         ×66
    ✓ aten::_softmax                     ×100
    ✓ aten::addmm                        ×22
  Total: 1436/1436 ops routed to custom kernels (100.0%)
────────────────────────────────────────────
```

---

<a id="int8-quantization"></a>
## 7. INT8 Quantization

Both approaches support W8A16 (INT8 weights, float32 activations) quantization.

**How it works:**
1. **Per-output-channel symmetric quantization:**
   ```
   scale[n] = max(|W[n, :]|) / 127
   W_int8[k, n] = round(W[n, k] / scale[n])
   ```
2. Weights stored as `int8` (1 byte each), dequantized on-the-fly inside the GEMM kernel
3. Result: **~2× memory reduction**, **~2× bandwidth improvement**

**Custom model:**
```python
model = CustomLlamaForCausalLM(config)
model = load_hf_weights(model, "TinyLlama/TinyLlama-1.1B-Chat-v1.0")
model.quantize_weights()  # ~4.4 GB → ~2.2 GB
```

**Stock HF model:**
```python
from custom_ops_aten import quantize_hf_model
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2-0.5B")
quantize_hf_model(model, exclude=["lm_head"])  # keeps lm_head in float32
```

**Memory comparison (TinyLlama-1.1B):**

| Format | Memory | Notes |
|---|---|---|
| float32 | ~4.4 GB | Full precision |
| INT8 (W8A16) | ~2.2 GB | Uses `custom_ops.quantized_matmul` |

---

<a id="cuda-kernel-design-notes"></a>
## 8. CUDA Kernel Design Notes

| Kernel | Shared Memory | Tiling | Threads/Block | Key Technique |
|---|---|---|---|---|
| **GEMM** | 2 × TILE² floats | 16×16 tiles | 256 | Classic tiled matmul |
| **Flash Attention** | Q/K/V/O tiles | BR=32, BC=32 | 32×32 | Online softmax (never materialises N×N) |
| **RMSNorm** | 256 floats | row-at-a-time | 256 | Tree reduction for sum-of-squares |
| **RoPE** | none | per-element | 256 | Pairs (x[2i], x[2i+1]) rotated together |
| **SiLU / SwiGLU** | none | per-element | 256 | Fused: avoids intermediate write for SwiGLU |
| **Fused Softmax** | 256 floats | row-at-a-time | 256 | 3-pass: max → sum(exp) → normalize |
| **KV-Cache** | none | per-element | 256 | Scatter-write at position offset |
| **Quantized MatMul** | 2 × TILE² | 16×16 tiles | 256 | Dequantize int8→float32 in registers |

All CPU kernels use OpenMP `#pragma omp parallel for` with `collapse()` for multi-dimensional loops.

---

<a id="architecture-diagrams"></a>
## 9. Architecture Diagrams

### Approach 1: Explicit Custom Model

```
  Python: model.generate(input_ids)
    │
    ▼
  CustomLlamaForCausalLM
    │
    ├─ embed(input_ids)              →  nn.Embedding (PyTorch native)
    │
    ├─ for each layer:
    │   ├─ CustomRMSNorm             →  torch.ops.custom_ops.rms_norm
    │   ├─ CustomAttention
    │   │   ├─ CustomLinear (Q,K,V)  →  torch.ops.custom_ops.matmul
    │   │   ├─ RoPE                  →  torch.ops.custom_ops.rope
    │   │   ├─ KV-cache update       →  torch.ops.custom_ops.kv_cache_update
    │   │   ├─ Flash Attention       →  torch.ops.custom_ops.flash_attention
    │   │   └─ CustomLinear (O)      →  torch.ops.custom_ops.matmul
    │   ├─ CustomRMSNorm             →  torch.ops.custom_ops.rms_norm
    │   └─ CustomMLP
    │       ├─ gate_proj + up_proj   →  torch.ops.custom_ops.matmul
    │       ├─ SwiGLU                →  torch.ops.custom_ops.swiglu
    │       └─ down_proj             →  torch.ops.custom_ops.matmul
    │
    ├─ CustomRMSNorm (final)         →  torch.ops.custom_ops.rms_norm
    ├─ lm_head                       →  torch.ops.custom_ops.matmul
    └─ sample                        →  torch.ops.custom_ops.fused_softmax
```

### Approach 2: Transparent aten Override (Stock HF Model)

```
  Python: model.generate(input_ids)     ← stock HuggingFace model, NO changes
    │
    ▼
  HuggingFace LlamaForCausalLM / Qwen2ForCausalLM / MistralForCausalLM / ...
    │
    ├─ nn.Linear(x)
    │   │  internally calls F.linear → aten::addmm (with bias) or aten::mm (no bias)
    │   ▼
    │   CustomKernelMode (TorchDispatchMode) intercepts the aten op
    │   ▼
    │   → torch.ops.custom_ops.matmul ──── YOUR CUDA KERNEL
    │
    ├─ F.silu(x)
    │   ▼  aten::silu  →  intercepted  →  torch.ops.custom_ops.silu
    │
    ├─ F.softmax(x, dim=-1)
    │   ▼  aten::_softmax  →  intercepted  →  torch.ops.custom_ops.fused_softmax
    │
    ├─ LlamaRMSNorm(x) / Qwen2RMSNorm(x)
    │   ▼  module replaced by patch_hf_model()  →  torch.ops.custom_ops.rms_norm
    │
    └─ (everything else: passes through to native PyTorch)
```

### PyTorch Dispatcher Routing (under the hood)

```
  Python:  torch.ops.custom_ops.matmul(A, B)
             │
             ▼
  PyTorch Dispatcher  ──  looks up "custom_ops::matmul"
             │
      ┌──────┴──────┐
      │ CPU key     │ CUDA key
      ▼             ▼
  cpu_ops.cpp    cuda_kernels.cu
      │             │
      ▼             ▼
  gemm_cpu.cpp   gemm_cuda.cu
  (C++ loops     (__global__ kernel
   + OpenMP)      + shared memory)
```

---

<a id="tested-models"></a>
## 10. Tested Models

All these models fit in 16 GB RAM and work with both Approach 1 (custom model) and Approach 2 (aten overrides):

| Model | Size | float32 RAM | INT8 RAM | Notes |
|---|---|---|---|---|
| `TinyLlama/TinyLlama-1.1B-Chat-v1.0` | 1.1B | ~4.4 GB | ~2.2 GB | Default, fast iteration |
| `Qwen/Qwen2-0.5B` | 0.5B | ~2.0 GB | ~1.0 GB | Smallest, great for testing |
| `Qwen/Qwen2-1.5B` | 1.5B | ~6.0 GB | ~3.0 GB | Good quality/size trade-off |
| `microsoft/phi-2` | 2.7B | ~10.8 GB | ~5.4 GB | Strong reasoning |
| `openlm-research/open_llama_3b_v2` | 3B | ~12 GB | ~6 GB | Classic LLaMA arch |
| `meta-llama/Llama-2-7b-chat-hf` | 7B | ~28 GB | ~7 GB | Needs INT8 for 16GB |
| `mistralai/Mixtral-8x7B-v0.1` | 46.7B | ~187 GB | ~47 GB | MoE: 8 experts × 7B, 2 active/token |
| *MixtralConfig.tiny()* | ~1M | <50 MB | — | Tiny MoE config for unit testing |

---

<a id="run-tests"></a>
## 11. Run Tests

```bash
python test_custom_ops.py    # 19 kernel ops
python test_runtime.py       # Forge Runtime Suite
```

Tests all 19 ops on both CPU and CUDA (if available), plus model integration tests. The runtime test suite covers the graph IR, tracer, fusion engine, compiler, lazy executor, memory pool, profiler, and mixed-precision engine.

```
=======================================================
  Custom PyTorch Ops – Integrated Test Suite
  (ops live inside torch.ops.custom_ops.*)
=======================================================
  ✓ All 16 ops registered in torch.ops.custom_ops

  ✓ vector_add            – PASSED  (CUDA)
  ✓ vector_mul            – PASSED  (CUDA)
  ✓ relu_forward          – PASSED  (CUDA)
  ✓ sigmoid_forward       – PASSED  (CUDA)
  ✓ scalar_mul            – PASSED  (CUDA)
  ✓ matmul                – PASSED  (CUDA)
  ✓ flash_attention       – PASSED  (CUDA)
  ✓ rms_norm              – PASSED  (CUDA)
  ✓ rope                  – PASSED  (CUDA)
  ✓ silu                  – PASSED  (CUDA)
  ✓ swiglu                – PASSED  (CUDA)
  ✓ fused_softmax         – PASSED  (CUDA)
  ✓ kv_cache_update       – PASSED  (CUDA)
  ✓ quantized_matmul      – PASSED  (CUDA)
  ✓ moe_gate_topk         – PASSED  (CUDA)
  ✓ moe_expert_aggregate  – PASSED  (CUDA)

  ✓ CPU fallback          – PASSED

=======================================================
  ALL TESTS PASSED ✅
=======================================================
```

---

## 12. Forge Runtime Suite

A complete software stack built from scratch, auto-detecting hardware.
Uses NVIDIA GPUs when available, falls back gracefully to CPU-only:

| Component | Module | Description |
|---|---|---|
| **Lazy Execution** | `runtime/executor.py` | Ops are traced into a graph; `mark_step()` triggers compilation + execution |
| **Graph IR** | `runtime/graph_ir.py` | DAG of Nodes (ops) and Values (tensors) with topological sort, validation |
| **Op Tracer** | `runtime/tracer.py` | `TorchDispatchMode`-based capture of ~50 aten/custom ops into the graph |
| **Fusion Engine** | `runtime/fusion.py` | Pattern-matching: 8 built-in patterns (linear+relu, residual+rms_norm, etc.) |
| **Graph Compiler** | `runtime/compiler.py` | Fuse → topo-sort → memory plan (buffer reuse) → lower to kernel launches |
| **Memory Pool** | `runtime/memory_pool.py` | Caching allocator with size classes (256B – 512MB), works on CUDA + CPU |
| **Profiler** | `runtime/profiler.py` | Per-kernel timing (CUDA events / wall-clock), memory snapshots, Chrome trace |
| **Distributed** | `runtime/distributed.py` | NCCL/Gloo wrappers (auto-detect), tensor parallelism, pipeline parallelism |
| **Mixed Precision** | `runtime/mixed_precision.py` | FP16/BF16 auto-casting, dynamic loss scaling, master weights |
| **Bridge API** | `forge.py` | `ForgeEngine` — single entry-point: `prepare_model()`, `lazy_mode()`, `mark_step()` |

### Quick Example

```python
import torch, custom_ops_lib
from forge import forge

device = "cuda" if torch.cuda.is_available() else "cpu"
model = MyModel().to(device)
model = forge.prepare_model(model, mixed_precision="fp16")

with forge.lazy_mode() as executor:
    for batch in dataloader:
        out = model(batch.to(device))
        loss = criterion(out, labels)
        loss.backward()
        optimizer.step()
        forge.mark_step()   # compile + execute

forge.profiler.summary()
```

### Architecture

```
  User code
    │
    ▼
  forge.py  (ForgeEngine)
    │
    ├─ enable() / lazy_mode()  ──►  OpTracer (TorchDispatchMode)
    │                                   │  records ops
    │                                   ▼
    │                              Graph IR (DAG)
    │                                   │
    ├─ mark_step()             ──►  GraphCompiler
    │                                   ├─ FusionEngine (pattern matching)
    │                                   ├─ Topological sort
    │                                   ├─ Memory planning (buffer reuse)
    │                                   └─ Lower → KernelLaunch list
    │                                   │
    │                                   ▼
    │                              CompiledGraph.execute()
    │                                   │
    │                                   ├─ Fused CUDA kernels
    │                                   │   (fused_linear_relu, fused_linear_gelu,
    │                                   │    fused_residual_rms_norm)
    │                                   └─ Standard custom ops
    │
    ├─ CUDAMemoryPool          ──►  Caching allocator (size-class free lists)
    ├─ RuntimeProfiler         ──►  CUDA event timing + Chrome trace export
    ├─ NCCLCommunicator        ──►  Multi-GPU (TP, PP, gradient sync)
    └─ MixedPrecisionEngine    ──►  FP16/BF16 + dynamic loss scaling
```

---

<a id="next-steps"></a>
## 13. Next Steps

- **Autograd** — Wrap ops in `torch.autograd.Function` with `backward()` to enable training with custom kernels
- **FP16/BF16** — Add half-precision CUDA kernels for Tensor Core acceleration
- **CUTLASS integration** — Replace hand-written GEMM with CUTLASS templates for peak performance
- **torch.compile** — Add `FakeTensor` / `Meta` dispatch keys for graph compilation
- **More aten overrides** — Intercept `aten::layer_norm`, `aten::gelu`, `aten::scaled_dot_product_attention`
- **Triton kernels** — Prototype new ops in Triton before writing CUDA
- **MoE load balancing** — Add auxiliary loss + expert capacity for even expert utilization
- **Expert parallelism** — Distribute experts across GPUs for large MoE models

---

## How It Works (File Roles Summary)

| File | Role |
|---|---|
| `register_ops.cpp` | `TORCH_LIBRARY(custom_ops, m)` — defines all 19 op schemas (names + signatures) |
| `cuda_kernels.cu` | `TORCH_LIBRARY_IMPL(custom_ops, CUDA, m)` — CUDA dispatch registration + element-wise kernels |
| `cpu_ops.cpp` | `TORCH_LIBRARY_IMPL(custom_ops, CPU, m)` — CPU dispatch wrappers for all 19 ops |
| `cpp_kernels.h/.cpp` | Raw C++ element-wise kernel implementations (OpenMP) |
| `*_cuda.cu` | Complex CUDA kernels (GEMM, Flash Attention, RMSNorm, RoPE, MoE, etc.) |
| `*_cpu.h/.cpp` | Complex CPU kernels |
| `custom_llama.py` | Full LLaMA model using all custom ops explicitly |
| `custom_mixtral.py` | Full Mixtral MoE model using all custom ops including MoE routing |
| `forge.py` | Forge runtime bridge API (lazy mode, prepare_model, mark_step) |
| `runtime/` | Forge Runtime Suite: graph IR, tracer, fusion, compiler, executor, memory pool, profiler, distributed, mixed-precision |
| `custom_ops_aten.py` | TorchDispatchMode aten override + module patching + INT8 quantization |
| `run_inference.py` | Inference / fine-tune / benchmark with custom model |
| `run_hf_model.py` | Stock HF model + custom kernel demo with statistics |
| `setup.py` | Standalone extension build (auto-detects CUDA, v1.3.0) |
| `CMakeLists.txt` | For PyTorch source-tree builds |
| `build_custom_pytorch.sh` | Full PyTorch source build script |

---

*See [GUIDE.md](GUIDE.md) for a comprehensive technical deep-dive into PyTorch internals, custom kernels, the aten override system, and LLM inference architecture. See [KERNELS.md](KERNELS.md) for detailed math + implementation explanations of every CUDA kernel.*
