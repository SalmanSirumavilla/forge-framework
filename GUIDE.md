# Understanding PyTorch Internals & Custom Kernels
## A Complete Guide for AI Engineers and Data Scientists

> **Audience**: You build models in Python, call `model.train()` and `model(x)`, and want to
> understand what happens *beneath* that code — all the way down to the GPU silicon.

---

## Table of Contents

1. [The Big Picture — What Happens When You Run `model(x)`](#1-the-big-picture)
2. [What Is a "Kernel"?](#2-what-is-a-kernel)
3. [What Is an "Op" (Operator)?](#3-what-is-an-op)
4. [PyTorch's Backend — The Engine Under the Hood](#4-pytorchs-backend)
5. [ATen — PyTorch's C++ Tensor Library](#5-aten)
6. [The Dispatcher — PyTorch's Traffic Controller](#6-the-dispatcher)
7. [Autograd, Backward Pass & Derivative Functions (df/dx)](#7-autograd)
8. [Data Types (dtypes) — float32, float16, bfloat16, int8 & Beyond](#8-dtypes)
9. [native_functions.yaml, derivatives.yaml & the dt/df Op Categories](#9-native-functions)
10. [Quantization — Making Models Smaller and Faster](#10-quantization)
11. [How GPU / CUDA Kernels Are Written](#11-how-gpu-cuda-kernels-are-written)
12. [How This Project Registers Custom Ops Into PyTorch](#12-how-this-project-works)
13. [Writing Kernels for Custom Accelerators (Non-NVIDIA)](#13-custom-accelerator-kernels)
14. [`torch` vs `torch.compile` — What's the Difference?](#14-torch-vs-torchcompile)
15. [torch.fx, torch.export & ONNX — Graph Capture and Deployment](#15-torch-fx-export-onnx)
16. [Optimization Libraries: CUTLASS, Triton, cuDNN, and Friends](#16-optimization-libraries)
17. [Profiling — Finding Where Your Model Is Slow](#17-profiling)
18. [How All These Pieces Fit Together](#18-how-it-all-fits-together)
19. [Glossary](#19-glossary)
20. [SOTA LLM Kernels — The 11 Operations Every Modern LLM Needs](#20-sota-llm-kernels)
21. [Building a Full LLM Model on Custom Ops (`custom_llama.py`)](#21-custom-llama-model)
22. [Transparent aten Override — Making Stock HF Models Use Custom Kernels (`custom_ops_aten.py`)](#22-aten-overrides)
23. [TorchDispatchMode Deep Dive — How Python-Level Dispatch Interception Works](#23-torchdispatchmode)
24. [End-to-End Inference, Fine-Tuning & Benchmarking Scripts](#24-scripts)
25. [Quick Reference (Updated)](#25-quick-reference)
26. [Mixture of Experts — Sparse MoE Model on Custom Ops (`custom_mixtral.py`)](#26-moe-model)

---

<a id="1-the-big-picture"></a>
## 1. The Big Picture — What Happens When You Run `model(x)`

When you write this familiar Python code:

```python
import torch
import torch.nn as nn

class MyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(768, 512)
        self.relu = nn.ReLU()

    def forward(self, x):
        return self.relu(self.linear(x))

model = MyModel().cuda()
x = torch.randn(32, 768, device='cuda')
output = model(x)   # ← What happens here?
```

Behind that single `model(x)` call, an enormous amount of machinery kicks in:

```
 You write:   output = model(x)
                │
                ▼
 ┌──────────────────────────────┐
 │  Python layer (nn.Module)    │  ← Your model code
 │  Calls self.linear(x)       │
 │  Then self.relu(...)         │
 └──────────┬───────────────────┘
            │
            ▼
 ┌──────────────────────────────┐
 │  PyTorch "Ops" (Operators)   │  ← torch.mm, torch.relu, torch.add ...
 │  Python functions that       │
 │  represent math operations   │
 └──────────┬───────────────────┘
            │
            ▼
 ┌──────────────────────────────┐
 │  The Dispatcher              │  ← "Is this tensor on CPU or GPU?"
 │  Routes to the right backend │     "Are we tracing for compile?"
 └──────────┬───────────────────┘
            │
        ┌───┴────┐
        ▼        ▼
   ┌─────────┐ ┌─────────┐
   │  CPU    │ │  CUDA   │       ← Backend implementations
   │ (C++)   │ │ (CUDA)  │
   └────┬────┘ └────┬────┘
        │            │
        ▼            ▼
   ┌─────────┐ ┌─────────────┐
   │ CPU     │ │ GPU Kernel  │   ← The actual computation
   │ loops   │ │ (thousands  │
   │         │ │ of threads) │
   └─────────┘ └─────────────┘
```

**Key insight**: As a model builder, you work at the *top* of this stack. This guide
walks you through every layer below it.

---

<a id="2-what-is-a-kernel"></a>
## 2. What Is a "Kernel"?

### The Non-Technical Analogy

Imagine you need to add 1 million pairs of numbers. You have two options:

- **Option A (CPU)**: One very fast worker goes through the list one pair at a time.
  They're smart and quick, but they do it *sequentially*.

- **Option B (GPU)**: You hire 10,000 workers. Each one gets ~100 pairs to add.
  They all work *simultaneously*. Done in a fraction of the time.

**A "kernel" is the set of instructions you give to each of those 10,000 workers.**

### The Technical Definition

A **kernel** is a function that runs on a compute device (CPU or GPU). Specifically:

| Term | Meaning |
|---|---|
| **CPU kernel** | A C/C++ function that runs on your processor cores (2–128 threads) |
| **GPU/CUDA kernel** | A function that runs on the GPU's thousands of cores simultaneously |

When PyTorch does `torch.relu(x)`, it is actually calling a **kernel** — a pre-written
piece of optimised C++/CUDA code that performs ReLU on every element.

### Why Should You Care?

Every PyTorch operation you use — `torch.matmul`, `torch.softmax`, `nn.LayerNorm` —
is backed by a kernel. The performance of your training and inference is **directly
determined** by how fast those kernels are.

When people say "we wrote a custom kernel for Flash Attention", they mean they wrote
a new, faster GPU function that replaces PyTorch's default implementation of attention.

---

<a id="3-what-is-an-op"></a>
## 3. What Is an "Op" (Operator)?

### Op = The *Name* + *Contract* for a Computation

An **operator** (op) is a named mathematical operation with a defined interface:

```
Name:       "aten::relu"
Input:      one Tensor
Output:     one Tensor (same shape, negatives zeroed out)
```

The op is **not** the code that does the work — it's the **specification**. The actual
work is done by a **kernel** (see above).

### Think of it Like a Restaurant Menu

```
┌─────────────────────────────────────┐
│  MENU (Operators / Ops)             │
│                                     │
│  • relu(x)  →  Tensor              │
│  • matmul(A, B)  →  Tensor         │
│  • softmax(x, dim)  →  Tensor      │
│  • conv2d(input, weight)  →  Tensor │
└─────────────────────────────────────┘

The MENU tells you WHAT you can order.
The KITCHEN (kernels) is WHERE it gets cooked.
Different kitchens (CPU, CUDA, XPU) cook the same dish differently.
```

### PyTorch Has ~2,000 Built-In Ops

Every function in `torch.*` and `torch.nn.functional.*` maps to one or more ops.
You can see them with:

```python
# List all registered ops (there are thousands!)
print(len(dir(torch.ops.aten)))  # → ~2000+
```

### In This Project

We registered **6 new ops** under the `custom_ops` namespace:

```python
torch.ops.custom_ops.vector_add(a, b)
torch.ops.custom_ops.relu_forward(x)
# etc.
```

These sit alongside PyTorch's built-in `aten` ops as equals.

---

<a id="4-pytorchs-backend"></a>
## 4. PyTorch's Backend — The Engine Under the Hood

### What "Backend" Means

When people say "PyTorch backend", they mean the **C++ implementation layer** that
actually does all the heavy lifting. The Python code you write is essentially a
**thin wrapper** around a massive C++ engine.

```
YOUR PYTHON CODE
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
   model = MyModel()
   output = model(x)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
              │
              ▼
PYTORCH BACKEND (C++)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
 ┌───────────────────────────┐
 │  Autograd Engine           │  ← Tracks operations for .backward()
 ├───────────────────────────┤
 │  Dispatcher                │  ← Routes ops to the right device
 ├───────────────────────────┤
 │  ATen Tensor Library       │  ← Core tensor ops (add, mm, conv...)
 ├───────────────────────────┤
 │  c10 (Core Library)        │  ← Memory, devices, dtypes, streams
 ├───────────────────────────┤
 │  Device Backends           │  ← CPU, CUDA, MPS, XPU, etc.
 └───────────────────────────┘
```

### The Key Components

| Component | What It Does | Analogy |
|---|---|---|
| **c10** | Low-level primitives: memory allocation, tensor metadata, device types | The foundation of a building |
| **ATen** | Tensor operations library (~2000 ops) | The building's floors and rooms |
| **Dispatcher** | Routes each op call to the correct backend | The building's elevator system |
| **Autograd** | Records operations to compute gradients later | A security camera recording everything |
| **JIT / TorchScript** | Compiles Python models to optimised graphs | A blueprint optimizer |
| **torch.compile** | Modern graph-based compiler (inductor) | An AI architect that redesigns the building |

### Why Is the Backend in C++?

Python is ~100× slower than C++ for numerical computation. If `torch.matmul` were
implemented in Python, training a model would take weeks instead of hours.

By writing the backend in C++/CUDA, PyTorch gives you:
- **Python's ease of use** for model design
- **C++/CUDA's raw speed** for actual computation

---

<a id="5-aten"></a>
## 5. ATen — PyTorch's C++ Tensor Library

### What Is ATen?

**ATen** ("A Tensor Library") is the C++ library at the core of PyTorch that
implements all tensor operations. Every time you call a PyTorch function, you're
ultimately calling ATen code.

```
Python:   torch.relu(x)
              │
              ▼
C++:      at::relu(x)       ← This is ATen
              │
              ▼
          calls the actual kernel for CPU or CUDA
```

### Why the Name "ATen"?

It stands for **"A TENsor library"**. It was originally a standalone C++ library
that later became the foundation of PyTorch.

### What Does ATen Provide?

```cpp
#include <ATen/ATen.h>

// ATen gives you a C++ Tensor type that mirrors Python's torch.Tensor
at::Tensor x = at::randn({32, 768});     // same as torch.randn(32, 768)
at::Tensor y = at::relu(x);              // same as torch.relu(x)
at::Tensor z = at::mm(x, weight);        // same as torch.mm(x, weight)
```

### Where You See ATen in This Project

In our [cpu_ops.cpp](custom_ops/cpu_ops.cpp), we use ATen types to bridge Python
and our C++ kernels:

```cpp
static at::Tensor vector_add_cpu(const at::Tensor& a, const at::Tensor& b) {
    auto c = at::empty_like(a);                 // ← ATen: allocate output tensor
    custom_ops::cpu::vector_add(
        a.data_ptr<float>(),                    // ← ATen: get raw float* pointer
        b.data_ptr<float>(),
        c.data_ptr<float>(),
        a.numel()                               // ← ATen: get number of elements
    );
    return c;
}
```

**Think of ATen as the "glue" between PyTorch's Python interface and the raw
computation kernels.**

---

<a id="6-the-dispatcher"></a>
## 6. The Dispatcher — PyTorch's Traffic Controller

### The Problem It Solves

When you call `torch.relu(x)`, how does PyTorch know whether to run the CPU
version or the CUDA version? The tensor `x` could be on any device.

### The Answer: The Dispatcher

The **dispatcher** is a routing table that maps every `(op_name, device)` pair
to the correct kernel implementation.

```
torch.relu(x)    where x is on CUDA
    │
    ▼
Dispatcher looks up:  "aten::relu" + "CUDA"
    │
    ▼
Finds: relu_cuda_kernel  →  runs on GPU
```

```
torch.relu(x)    where x is on CPU
    │
    ▼
Dispatcher looks up:  "aten::relu" + "CPU"
    │
    ▼
Finds: relu_cpu_kernel  →  runs on CPU
```

### It's Like a Phone Switchboard

```
 Incoming call: "I need relu for a CUDA tensor"
         │
    ┌────┴─────────────────────────────┐
    │         DISPATCHER               │
    │                                  │
    │  relu + CPU   → cpu_kernel       │
    │  relu + CUDA  → cuda_kernel      │
    │  relu + MPS   → mps_kernel       │
    │  relu + XPU   → xpu_kernel       │
    │                                  │
    │  matmul + CPU  → cpu_gemm        │
    │  matmul + CUDA → cublas_gemm     │
    │  ...                             │
    └──────────────────────────────────┘
```

### Dispatch Keys (Advanced)

The dispatcher doesn't just route by device. It has multiple "layers" called
**dispatch keys** that handle different concerns:

| Dispatch Key | Purpose |
|---|---|
| `CPU` | Run the CPU kernel |
| `CUDA` | Run the CUDA kernel |
| `AutogradCPU` / `AutogradCUDA` | Record the op for backward pass |
| `FuncTorchBatched` | Handle `torch.vmap` batching |
| `Functionalize` | Handle in-place ops for compile |
| `ProxyTorchDispatchMode` | Trace the graph for `torch.compile` |

When you call `torch.relu(x)`, the call passes through **several** dispatch keys
in order:

```
torch.relu(x)
    │
    ├→ Autograd key:    record for backward
    ├→ Functionalize:   handle views/aliases
    └→ CUDA key:        actually run the kernel
```

### How We Use the Dispatcher in This Project

```cpp
// register_ops.cpp — define the "menu item"
TORCH_LIBRARY(custom_ops, m) {
    m.def("vector_add(Tensor a, Tensor b) -> Tensor");
}

// cuda_kernels.cu — provide the CUDA "recipe"
TORCH_LIBRARY_IMPL(custom_ops, CUDA, m) {
    m.impl("vector_add", vector_add_cuda);
}

// cpu_ops.cpp — provide the CPU "recipe"
TORCH_LIBRARY_IMPL(custom_ops, CPU, m) {
    m.impl("vector_add", vector_add_cpu);
}
```

Now `torch.ops.custom_ops.vector_add(a, b)` automatically routes to the right kernel!

---

<a id="7-autograd"></a>
## 7. Autograd, Backward Pass & Derivative Functions (df/dx)

### What Problem Does Autograd Solve?

When you train a model, you need **gradients** — the derivative of the loss with
respect to every parameter. For a model with 7 billion parameters, computing these
by hand is impossible. **Autograd does it automatically.**

```python
# You write:
loss = model(x).sum()
loss.backward()          # ← Autograd computes ALL gradients

# Now every parameter has a .grad attribute:
print(model.linear.weight.grad.shape)   # e.g., (512, 768)
```

### How It Works: The Computation Graph

Every time you do a forward pass, PyTorch secretly builds a **graph** of operations:

```
Forward pass (you see this):
  x  →  linear  →  relu  →  loss

What PyTorch records behind the scenes:
  x ─── MmBackward ─── ReluBackward ─── SumBackward
           │                │                │
           ▼                ▼                ▼
       "I know how       "I know how      "I know how
        to compute        to compute       to compute
        d(mm)/dx"         d(relu)/dx"      d(sum)/dx"
```

Each node in this graph knows its **derivative function** (df) — the math to
compute the gradient flowing backward through that operation.

### The Forward & Backward Pair

Every differentiable op in PyTorch has TWO parts:

| Part | What It Does | When It Runs |
|---|---|---|
| **Forward** | Computes the output (`y = relu(x)`) | During `model(x)` |
| **Backward** (derivative function) | Computes the gradient (`dy/dx`) | During `loss.backward()` |

```
FORWARD PASS (left to right):
  x ──→ [ W·x + b ] ──→ [ relu ] ──→ [ loss ]
                                          │
                                          ▼
BACKWARD PASS (right to left):           d(loss)
  d(loss)/dW ←── [ mm_backward ] ←── [ relu_backward ] ←── d(loss)/d(output)
     = grad                              │
                                  derivative function (df):
                                  "if input > 0: pass gradient through"
                                  "if input ≤ 0: gradient = 0"
```

### Derivative Functions — The Math Behind `.backward()`

For each op, the **derivative function** (df) defines how gradients flow:

| Forward Op | Derivative Function (df) | Intuition |
|---|---|---|
| `c = a + b` | `da = dc`, `db = dc` | Addition passes gradient through to both inputs |
| `c = a * b` | `da = dc * b`, `db = dc * a` | Multiplication swaps: gradient of a depends on b |
| `y = relu(x)` | `dx = dy * (x > 0)` | ReLU kills gradient where input was negative |
| `y = sigmoid(x)` | `dx = dy * y * (1 - y)` | Sigmoid's gradient depends on its own output |
| `C = A @ B` | `dA = dC @ B.T`, `dB = A.T @ dC` | Matrix multiply: transpose and multiply |
| `y = sum(x)` | `dx = ones_like(x) * dy` | Sum broadcasts the gradient back |
| `y = softmax(x)` | (Jacobian matrix) | Complex — involves the full output vector |

### Writing a Custom Autograd Function

If you write a custom op and want it to work with `.backward()`, you MUST define
the backward pass. Here's how:

```python
class CustomReLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        # ctx = "context" — a place to save things for backward
        ctx.save_for_backward(x)
        return torch.ops.custom_ops.relu_forward(x)

    @staticmethod
    def backward(ctx, grad_output):
        # grad_output = gradient flowing in from the layer above
        x, = ctx.saved_tensors
        # ReLU backward: pass gradient where input > 0, zero elsewhere
        grad_input = grad_output * (x > 0).float()
        return grad_input

# Use it in your model:
class MyModel(nn.Module):
    def forward(self, x):
        return CustomReLU.apply(x)   # .apply, not direct call
```

### The Autograd Dispatch Key

Remember the dispatcher from §6? Autograd is actually a **dispatch key** that
sits *above* the CPU/CUDA keys:

```
torch.relu(x)       # x requires grad
    │
    ├─→ AutogradCUDA dispatch key
    │   Records "ReluBackward" node in the graph
    │   Then falls through to:
    │
    └─→ CUDA dispatch key
        Runs the actual relu_forward kernel on GPU
```

This is why autograd is "automatic" — it's wired into the dispatcher itself.

### What `requires_grad` Really Does

```python
x = torch.randn(10, requires_grad=True)    # "I want gradients for this tensor"
y = torch.relu(x)                          # Autograd records this
z = y.sum()                                # Autograd records this too
z.backward()                               # Walk the recorded graph backward
print(x.grad)                              # The computed gradient
```

When `requires_grad=True`, the dispatcher activates the Autograd dispatch key,
which wraps every operation with gradient-tracking bookkeeping.

### `.detach()` and `torch.no_grad()`

```python
# .detach() — "stop tracking this tensor"
y = x.detach()   # y shares data with x but has no grad history

# torch.no_grad() — "don't track anything in this block"
with torch.no_grad():
    output = model(x)    # No autograd overhead → faster inference
```

---

<a id="8-dtypes"></a>
## 8. Data Types (dtypes) — float32, float16, bfloat16, int8 & Beyond

### Why dtypes Matter

Every number in your tensors uses a certain number of **bits**. Fewer bits means:
- ✅ Less memory → fit larger models / bigger batches
- ✅ Faster compute → GPU Tensor Cores love small types
- ⚠️ Less precision → potential accuracy loss

### The dtype Landscape

```
Bits    Type               Range              Use Case
────────────────────────────────────────────────────────────────
64      float64 (double)   ±1.8×10³⁰⁸         Scientific computing (rarely used in DL)
32      float32 (float)    ±3.4×10³⁸          Default training dtype
16      float16 (half)     ±65,504             Mixed-precision training & inference
16      bfloat16           ±3.4×10³⁸          Training-friendly half precision (same range as fp32!)
8       int8               -128 to 127         Post-training quantization (inference)
8       float8 (e4m3/e5m2) varies              Cutting-edge training (H100+)
4       int4 / nf4         -8 to 7 / normal    Extreme quantization (QLoRA, GPTQ)
1       binary             0 or 1              Research (binary neural networks)
```

### float32 vs float16 vs bfloat16 — What's the Difference?

```
float32 (32 bits):   [1 sign] [8 exponent] [23 mantissa]
                     Full precision. Default. Safe.

float16 (16 bits):   [1 sign] [5 exponent] [10 mantissa]
                     Half the memory, 2× faster on Tensor Cores.
                     BUT: small range (max 65,504) → can overflow during training!

bfloat16 (16 bits):  [1 sign] [8 exponent] [7 mantissa]
                     SAME range as float32 (no overflow!)
                     Less precision than float16, but much safer for training.
                     Invented by Google Brain. Now standard on all modern GPUs.
```

### Mixed Precision Training (AMP)

You don't have to choose one dtype for everything. **Automatic Mixed Precision**
uses float16/bfloat16 for most ops and float32 where it matters:

```python
# The easy way — just wrap your training loop
scaler = torch.amp.GradScaler()      # Prevents float16 underflow

for batch in dataloader:
    with torch.amp.autocast('cuda', dtype=torch.bfloat16):
        # Forward pass runs in bfloat16 (fast!)
        output = model(batch)
        loss = criterion(output, target)

    # Backward pass: scaler handles precision
    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()
```

**What happens under the hood:**

```
Operation              dtype Used        Why
─────────────────────────────────────────────────────
Linear (matmul)    →   bfloat16          Tensor Cores are 2× faster
Convolution        →   bfloat16          Tensor Cores
BatchNorm          →   float32           Needs precision for statistics
Softmax            →   float32           Numerical stability
Loss function      →   float32           Needs precision for small gradients
```

The dispatcher handles this automatically through the **Autocast** dispatch key.

### How dtypes Relate to Kernels

Each dtype may need a **different kernel**. Our project currently only supports
`float32`. A production kernel library would also have:

```cpp
// float32 kernel
__global__ void relu_f32(const float* in, float* out, int n) { ... }

// float16 kernel (uses half type)
__global__ void relu_f16(const half* in, half* out, int n) { ... }

// bfloat16 kernel (uses nv_bfloat16 type)
__global__ void relu_bf16(const nv_bfloat16* in, nv_bfloat16* out, int n) { ... }
```

PyTorch registers different kernels for different dtypes, or uses **dispatch
by dtype** inside a single kernel.

### Casting Between dtypes

```python
x = torch.randn(100, dtype=torch.float32)

x_half = x.half()             # → float16
x_bf16 = x.bfloat16()         # → bfloat16
x_int8 = x.to(torch.int8)     # → int8 (truncates!)
x_back = x_half.float()       # → back to float32
```

---

<a id="9-native-functions"></a>
## 9. How Ops Are Really Defined Inside PyTorch (native_functions.yaml & derivatives.yaml)

### The Two "Source of Truth" Files

Inside the PyTorch source code, there are two YAML files that define **every**
built-in operation:

#### `native_functions.yaml` — The Op Definitions

This file lists every op's name, signature, dispatch keys, and variants:

```yaml
# Example entry from native_functions.yaml:
- func: relu(Tensor self) -> Tensor
  variants: function, method
  dispatch:
    CPU: relu_cpu
    CUDA: relu_cuda
    MPS: relu_mps

- func: mm(Tensor self, Tensor mat2) -> Tensor
  variants: function, method
  dispatch:
    CPU: mm_cpu
    CUDA: mm_cuda
  
- func: add.Tensor(Tensor self, Tensor other, *, Scalar alpha=1) -> Tensor
  variants: function, method
  dispatch:
    CPU: add_cpu
    CUDA: add_cuda
    SparseCPU: add_sparse
    SparseCUDA: add_sparse_cuda
```

**Key fields:**
| Field | Meaning |
|---|---|
| `func` | The op schema — name, inputs, outputs |
| `variants` | `function` = `torch.relu()`, `method` = `x.relu()` |
| `dispatch` | Which C++ function to call for each backend |

When PyTorch is built, a **code generator** reads this YAML and auto-generates
thousands of lines of C++ dispatch code. That's why you don't see hand-written
switch statements for every op.

#### `derivatives.yaml` — The Gradient Definitions

This file defines the **backward formula** for every differentiable op:

```yaml
# Example entries from derivatives.yaml:
- name: relu(Tensor self) -> Tensor
  self: relu_backward(grad, result)
  # Translates to: d(loss)/d(self) = grad * (result > 0)

- name: mm(Tensor self, Tensor mat2) -> Tensor
  self: mm(grad, mat2.t())          # dA = dC @ B^T
  mat2: mm(self.t(), grad)          # dB = A^T @ dC

- name: add.Tensor(Tensor self, Tensor other, *, Scalar alpha=1) -> Tensor
  self: grad
  other: maybe_multiply(grad, alpha)

- name: sigmoid(Tensor self) -> Tensor
  self: sigmoid_backward(grad, result)
  # Translates to: d(loss)/d(self) = grad * result * (1 - result)
```

### The Code Generation Pipeline

```
native_functions.yaml  ──→  codegen  ──→  Generated C++ dispatch code
derivatives.yaml       ──→  codegen  ──→  Generated autograd functions
                                │
                                ▼
                         aten/src/ATen/generated/
                         (thousands of auto-generated .cpp files)
```

This is why editing PyTorch's ops is not a simple "change one file" task — the
code generator produces the actual C++ that gets compiled.

### Op Variants You Should Know

| Variant | Example | Meaning |
|---|---|---|
| **Functional** | `torch.relu(x)` | Returns a new tensor, input unchanged |
| **In-place** | `x.relu_()` | Modifies the tensor in place (note the `_` suffix) |
| **Out variant** | `torch.relu(x, out=y)` | Writes result into a pre-allocated tensor |
| **Method** | `x.relu()` | Called as a tensor method |

In `native_functions.yaml`, in-place ops have a trailing `_`:

```yaml
- func: relu_(Tensor(a!) self) -> Tensor(a!)
  # The (a!) annotation means "this tensor is mutated in place"
```

### Composite Ops vs Primitive Ops

Not every op has a dedicated kernel. Some are **composite** — built from other ops:

```yaml
# layer_norm is a COMPOSITE op — it's defined in terms of primitives
- func: layer_norm(Tensor input, int[] normalized_shape, Tensor? weight, Tensor? bias, ...) -> Tensor
  # Internally calls: mean, var, sub, mul, add — all of which HAVE kernels
```

```
Primitive ops:  add, mul, mm, relu, exp, ...     ← have CUDA/CPU kernels
Composite ops:  layer_norm, group_norm, ...       ← built from primitives
```

`torch.compile` is especially good at optimising composite ops because it can
see through them to the primitives and fuse everything.

### The Four Op Categories: default × dispatch (dt/df Combinations)

Every op in PyTorch has two boolean properties:

| Property | Meaning |
|---|---|
| **default** | Does this op have a **fallback / composite** implementation that works on ALL backends? |
| **dispatch** | Does this op have **per-backend kernel** implementations (CPU, CUDA, etc.)? |

This gives **four combinations** — and understanding them is key to knowing how
any op works inside PyTorch:

```
                          dispatch: false (df)          dispatch: true (dt)
                    ┌───────────────────────────┬───────────────────────────┐
                    │                           │                           │
  default: true     │      dt-df                │       dt-dt               │
  (dt)              │  "Pure Composite"         │  "Composite + Override"   │
                    │                           │                           │
                    │  ✅ Has default impl      │  ✅ Has default impl      │
                    │  ❌ No per-backend kernels│  ✅ Also has backend      │
                    │                           │     specific kernels      │
                    │  Example:                 │                           │
                    │  layer_norm, dropout,     │  Example:                 │
                    │  group_norm               │  softmax, batch_norm      │
                    │                           │  (composite fallback +    │
                    │                           │   optimised CUDA kernel)  │
                    ├───────────────────────────┼───────────────────────────┤
                    │                           │                           │
  default: false    │      df-df                │       df-dt               │
  (df)              │  "Abstract / Stub"        │  "Pure Dispatch"          │
                    │                           │                           │
                    │  ❌ No default impl       │  ❌ No default fallback   │
                    │  ❌ No per-backend kernels│  ✅ Has backend-specific  │
                    │                           │     kernels               │
                    │  (Would fail at runtime   │                           │
                    │   on any backend!)         │  Example:                 │
                    │                           │  mm, relu, conv2d, add    │
                    │  Rare — only for schemas  │  (each backend MUST       │
                    │  registered but not yet   │   provide its own kernel) │
                    │  implemented              │                           │
                    └───────────────────────────┴───────────────────────────┘
```

#### dt-df: "Pure Composite" (default=true, dispatch=false)

The most common type for high-level ops. **One implementation works everywhere**
because it's written using other (already-dispatched) ops.

```yaml
# In native_functions.yaml — NO dispatch section:
- func: layer_norm(Tensor input, int[] normalized_shape, ...) -> Tensor
  # No "dispatch:" section → CompositeImplicitAutograd
```

```cpp
// The implementation uses ATen ops that ARE dispatched:
Tensor layer_norm(const Tensor& input, ...) {
    auto mean = input.mean(-1, true);       // mean IS dispatched (has CPU/CUDA kernels)
    auto var  = input.var(-1, true);        // var IS dispatched
    auto out  = (input - mean) / (var + eps).sqrt();  // all dispatched ops
    return out * weight + bias;
}
```

**Key behavior:**
- Works on CPU, CUDA, MPS, XPU — any backend — automatically
- Autograd works automatically (through the constituent ops)
- The dispatcher maps to `CompositeImplicitAutograd` key
- **No dedicated kernel needed** — the "kernel" is the composite of other kernels

```
torch.layer_norm(x)    where x is on CUDA
    │
    ▼
Dispatcher: CompositeImplicitAutograd
    │
    ▼
Calls: mean(x)  →  dispatches to CUDA mean kernel
       var(x)   →  dispatches to CUDA var kernel
       sub(x,m) →  dispatches to CUDA sub kernel
       ...each sub-op dispatches to CUDA individually
```

#### df-dt: "Pure Dispatch" (default=false, dispatch=true)

The most common type for **low-level primitive** ops. Each backend MUST provide
its own kernel — there is no fallback.

```yaml
# In native_functions.yaml — HAS dispatch section:
- func: mm(Tensor self, Tensor mat2) -> Tensor
  dispatch:
    CPU: mm_cpu          # → calls MKL or OpenBLAS
    CUDA: mm_cuda        # → calls cuBLAS
    MPS: mm_mps          # → calls Metal Performance Shaders
    SparseCPU: mm_sparse_cpu
```

**Key behavior:**
- Each backend has a **hand-written, optimised kernel**
- If you call on a backend with no kernel registered → **runtime error**
- These are the workhorses — `add`, `mul`, `mm`, `relu`, `conv2d`, etc.

```
torch.mm(a, b)    where a, b are on CUDA
    │
    ▼
Dispatcher: CUDA dispatch key
    │
    ▼
Calls: mm_cuda()  →  internally calls cuBLAS sgemm (super-optimised)

torch.mm(a, b)    where a, b are on CPU
    │
    ▼
Dispatcher: CPU dispatch key
    │
    ▼
Calls: mm_cpu()   →  internally calls MKL/OpenBLAS dgemm
```

#### dt-dt: "Composite + Override" (default=true, dispatch=true)

Has **both** a composite fallback AND specialised per-backend kernels. The
backend-specific kernel overrides the default when available.

```yaml
# In native_functions.yaml:
- func: softmax(Tensor self, int dim, ScalarType? dtype=None) -> Tensor
  dispatch:
    CPU: softmax_cpu
    CUDA: softmax_cuda
    # Other backends will use the CompositeImplicitAutograd fallback
```

```cpp
// Default composite fallback (works on any backend):
Tensor softmax_composite(const Tensor& self, int dim, ...) {
    auto max_val = self.max(dim, true).values;
    auto exp_val = (self - max_val).exp();
    return exp_val / exp_val.sum(dim, true);
}

// But CUDA has an optimised kernel that's ~5× faster:
Tensor softmax_cuda(const Tensor& self, int dim, ...) {
    // Fused kernel: does max, subtract, exp, sum, divide in ONE kernel launch
    // Uses shared memory, warp shuffles, etc.
    ...
}
```

**Key behavior:**
- CPU/CUDA get their **optimised kernels** (fast path)
- MPS, XPU, or a new backend you add → automatically gets the **composite fallback** (works, but slower)
- Best of both worlds: correctness everywhere + performance where it matters

```
torch.softmax(x, dim=1)   where x is on CUDA
    │
    ├─→ Dispatcher checks: CUDA kernel registered? YES
    └─→ Calls: softmax_cuda()  (fast fused kernel)

torch.softmax(x, dim=1)   where x is on XPU (hypothetical new device)
    │
    ├─→ Dispatcher checks: XPU kernel registered? NO
    └─→ Falls back to: CompositeImplicitAutograd
         → calls exp(), sum(), div() individually on XPU
```

#### df-df: "Abstract Schema" (default=false, dispatch=false)

An op schema is defined but **no implementation exists anywhere** yet. Calling
it would fail at runtime. This is rare and usually temporary — it happens when:

- An op is being developed (schema first, kernels later)
- An op is declared for a custom backend that hasn't registered its kernel yet

```cpp
// Schema exists:
TORCH_LIBRARY(my_lib, m) {
    m.def("new_op(Tensor x) -> Tensor");
    // No .impl() anywhere yet → df-df
}

// Calling it:
torch.ops.my_lib.new_op(x)
// → ERROR: "Could not run 'my_lib::new_op' with arguments from the 'CPU' backend"
```

### How This Applies to Our Custom Ops

Our project registers ops as **df-dt** (pure dispatch):

```cpp
// register_ops.cpp — schema only, no default implementation
TORCH_LIBRARY(custom_ops, m) {
    m.def("vector_add(Tensor a, Tensor b) -> Tensor");  // no .impl() here
}

// cuda_kernels.cu — CUDA-specific kernel
TORCH_LIBRARY_IMPL(custom_ops, CUDA, m) {
    m.impl("vector_add", vector_add_cuda);
}

// cpu_ops.cpp — CPU-specific kernel
TORCH_LIBRARY_IMPL(custom_ops, CPU, m) {
    m.impl("vector_add", vector_add_cpu);
}
```

If someone called `torch.ops.custom_ops.vector_add(a, b)` where `a` is on MPS
(Apple GPU), it would fail because we only registered CPU and CUDA — no default
fallback.

To make it **dt-dt** (composite + override), we'd add a fallback:

```cpp
// Add a default that works on ANY backend using ATen ops:
TORCH_LIBRARY_IMPL(custom_ops, CompositeImplicitAutograd, m) {
    m.impl("vector_add", [](const Tensor& a, const Tensor& b) {
        return a + b;   // uses ATen add, which IS dispatched to all backends
    });
}
```

Now MPS, XPU, or any new backend gets the `a + b` fallback, while CPU/CUDA
still get our hand-optimised kernels.

### CompositeImplicitAutograd vs CompositeExplicitAutograd

PyTorch actually distinguishes **two** kinds of composite ops:

| Composite Type | Autograd | When to Use |
|---|---|---|
| **CompositeImplicitAutograd** | Automatic — gradients flow through constituent ops | When ALL sub-ops are differentiable and the chain rule "just works" |
| **CompositeExplicitAutograd** | Manual — you MUST register a backward formula | When you need a custom backward (e.g., for numerical stability or memory savings) |

```yaml
# CompositeImplicitAutograd (most composite ops):
- func: layer_norm(Tensor input, ...) -> Tensor
  # No dispatch section → autograd is implicit
  # Backward: chain rule through mean, var, sub, mul, add

# CompositeExplicitAutograd:
- func: _log_softmax(Tensor self, int dim, bool half_to_float) -> Tensor
  dispatch:
    CPU: log_softmax_cpu
    CUDA: log_softmax_cuda
    CompositeExplicitAutograd: log_softmax_composite
  # Backward: MUST be defined in derivatives.yaml
  # (because the numerically-stable backward is NOT just chain rule)
```

### Summary: Choosing the Right Category for Your Op

```
Do you need a hand-tuned kernel per backend?
    │
    YES → Do you also want a fallback for unsupported backends?
    │         │
    │         YES → dt-dt (Composite + Override)
    │         │      Register: CompositeImplicitAutograd + CPU/CUDA
    │         │
    │         NO  → df-dt (Pure Dispatch)
    │                Register: CPU, CUDA (our project does this)
    │
    NO  → Can your op be written entirely using existing ATen ops?
              │
              YES → dt-df (Pure Composite / CompositeImplicitAutograd)
              │      Register: one implementation, no dispatch section
              │
              NO  → Something is wrong — you need at least one implementation!
```

---

<a id="10-quantization"></a>
## 10. Quantization — Making Models Smaller and Faster

### What Is Quantization?

**Quantization** converts model weights and/or activations from high-precision types
(float32/float16) to low-precision types (int8/int4). Think of it as "compression
for numbers."

```
float32 weight: 0.123456789             ← 32 bits per number
int8 weight:    31  (with scale 0.004)  ← 8 bits per number (4× smaller!)
int4 weight:    2   (with scale 0.06)   ← 4 bits per number (8× smaller!)
```

### Why Quantize?

| Metric | float32 | int8 | int4 |
|---|---|---|---|
| **Model size** | 1× (baseline) | 0.25× | 0.125× |
| **Memory bandwidth** | 1× | 4× less | 8× less |
| **Inference speed** | 1× | 2-4× faster | 4-8× faster |
| **Accuracy** | Baseline | ~same | Slight decrease |

For a 7B-parameter LLM:
- float32: **28 GB** (won't fit on most GPUs)
- float16: **14 GB** (tight on RTX 4090)
- int8: **7 GB** (comfortable!)
- int4: **3.5 GB** (runs on consumer GPUs!)

### Types of Quantization

```
                    ┌─────────────────────────┐
                    │ Post-Training Quantization│
                    │ (PTQ)                     │
                    │                           │
                    │ Quantize AFTER training   │
                    │ No retraining needed      │
                    │ Fast and easy             │
                    │                           │
                    │ Methods:                  │
                    │ • torch.quantization      │
                    │ • GPTQ                    │
                    │ • AWQ                     │
                    │ • SmoothQuant             │
                    └─────────────────────────┘

                    ┌─────────────────────────┐
                    │ Quantization-Aware       │
                    │ Training (QAT)            │
                    │                           │
                    │ Simulate quantization     │
                    │ DURING training           │
                    │ Better accuracy than PTQ  │
                    │ But requires retraining   │
                    │                           │
                    │ Methods:                  │
                    │ • torch.ao.quantization   │
                    │ • QLoRA (LoRA + int4)     │
                    └─────────────────────────┘
```

### How Quantized Ops Differ from Normal Ops

A quantized matmul is fundamentally different at the kernel level:

```
Normal matmul (float16):
  C[i][j] = Σ  A[i][k] * B[k][j]           ← float16 × float16
             k

Quantized matmul (int8):
  C[i][j] = scale_a * scale_b * Σ  A_int8[i][k] * B_int8[k][j]
                                  k
             ↑           ↑         ↑              ↑
          float scalar  float   int8 × int8 = int32 (accumulated)
```

The kernel must:
1. Dequantize (or work in integer math)
2. Multiply in int8/int32
3. Rescale back to the output type

This needs **dedicated kernel implementations** — you can't just pass int8 tensors
to a float32 kernel.

### Quantization in Practice

```python
# Post-training dynamic quantization (easiest)
import torch.ao.quantization as quant

model_fp32 = MyModel()
model_int8 = quant.quantize_dynamic(
    model_fp32,
    {torch.nn.Linear},     # which layers to quantize
    dtype=torch.qint8       # target dtype
)
# model_int8 is now ~4× smaller and faster for inference

# Using bitsandbytes (popular for LLMs)
import bitsandbytes as bnb
linear_4bit = bnb.nn.Linear4bit(768, 512, ...)

# Using GPTQ (popular for LLM serving)
from auto_gptq import AutoGPTQForCausalLM
model = AutoGPTQForCausalLM.from_quantized("model-gptq")
```

### The Quantization Dispatch Key

PyTorch has dedicated dispatch keys for quantized tensors:

```
torch.ops.aten.mm(quantized_tensor_a, quantized_tensor_b)
    │
    ▼
Dispatcher: QuantizedCPU or QuantizedCUDA dispatch key
    │
    ▼
Calls specialised int8 GEMM kernel (not the float32 one!)
```

---

<a id="11-how-gpu-cuda-kernels-are-written"></a>
## 11. How GPU / CUDA Kernels Are Written

### Why GPUs Are Fast for Deep Learning

| Feature | CPU | GPU |
|---|---|---|
| Cores | 8–128 (big, smart) | 5,000–16,000+ (small, simple) |
| Best at | Complex, branching logic | Doing the SAME thing to LOTS of data |
| Memory | Large (64–512 GB) | Smaller but MUCH faster (24–80 GB HBM) |

Deep learning is mostly "do the same math to millions of numbers" — **perfect for GPUs**.

### CUDA: NVIDIA's GPU Programming Language

**CUDA** is NVIDIA's extension of C++ that lets you write code that runs on their GPUs.
The key addition is the `__global__` keyword, which marks a function as a **kernel**
that runs on the GPU.

### Anatomy of a CUDA Kernel

Let's walk through our `vector_add` kernel step by step:

```cpp
// This function runs on the GPU
// __global__ means: "launch this across thousands of GPU threads"
__global__ void vector_add_kernel(
    const float* a,    // input array A (lives in GPU memory)
    const float* b,    // input array B (lives in GPU memory)
    float* c,          // output array C (lives in GPU memory)
    int n              // how many elements
) {
    // Every GPU thread gets a unique index
    // Think of it as: "I am worker #347 out of 10,000"
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Only process if this thread's index is within bounds
    if (idx < n) {
        c[idx] = a[idx] + b[idx];   // Each thread adds ONE pair
    }
}
```

### The GPU Thread Hierarchy

GPUs organise threads into a hierarchy:

```
GRID (the whole job)
├── Block 0 ─────────────────────────
│   ├── Thread 0   (idx = 0)
│   ├── Thread 1   (idx = 1)
│   ├── ...
│   └── Thread 255 (idx = 255)
│
├── Block 1 ─────────────────────────
│   ├── Thread 0   (idx = 256)
│   ├── Thread 1   (idx = 257)
│   ├── ...
│   └── Thread 255 (idx = 511)
│
├── Block 2 ...
└── Block N ...
```

Each thread calculates its **global index** with:
```cpp
int idx = blockIdx.x * blockDim.x + threadIdx.x;
//        ─────────   ──────────   ────────────
//        "which       "threads     "which thread
//         block        per          am I within
//         am I in?"    block"       my block?"
```

### Launching a Kernel (The `<<<...>>>` Syntax)

```cpp
// Tell the GPU: "run this kernel with 4096 blocks of 256 threads each"
vector_add_kernel<<<4096, 256>>>(a, b, c, n);
//                 ^^^^  ^^^
//                 │     └── threads per block (usually 128 or 256)
//                 └── number of blocks
```

This launches `4096 × 256 = 1,048,576` threads — all running simultaneously!

### Shared Memory and Tiling (Our GEMM Kernel)

For matrix multiplication, naive parallelism is slow because each thread reads the
same data from slow **global memory** many times. The solution: **shared memory**.

```
GPU Memory Hierarchy
────────────────────
  Global Memory (HBM)     ← Large (24-80 GB), SLOW (1-2 TB/s)
       ▲
       │  copy tiles
       ▼
  Shared Memory (SRAM)    ← Small (48-228 KB per block), FAST (19+ TB/s)
       ▲
       │  compute
       ▼
  Registers                ← Tiny, FASTEST
```

Our GEMM kernel loads small **tiles** (16×16 blocks) from slow global memory into
fast shared memory, then does the multiplication from shared memory:

```cpp
__shared__ float tileA[16][16];   // Fast on-chip memory, shared by all threads in a block
__shared__ float tileB[16][16];

// 1. Each thread loads ONE element into shared memory
tileA[threadIdx.y][threadIdx.x] = A[row * K + col];

// 2. Wait for ALL threads to finish loading
__syncthreads();

// 3. Now compute from fast shared memory (not slow global memory)
for (int k = 0; k < 16; ++k)
    sum += tileA[threadIdx.y][k] * tileB[k][threadIdx.x];
```

This is the fundamental optimization behind every fast GPU matrix multiply,
including cuBLAS, CUTLASS, and even what PyTorch uses internally.

---

<a id="12-how-this-project-works"></a>
## 12. How This Project Registers Custom Ops Into PyTorch

### The Full Picture

Here's exactly how our code files connect:

```
┌─────────────────────────────────────────────────────────────┐
│  register_ops.cpp                                           │
│                                                             │
│  TORCH_LIBRARY(custom_ops, m) {                             │
│      m.def("vector_add(Tensor a, Tensor b) -> Tensor");     │
│      m.def("relu_forward(Tensor x) -> Tensor");             │
│      m.def("matmul(Tensor A, Tensor B) -> Tensor");         │
│      ...                                                    │
│  }                                                          │
│                                                             │
│  This is like filing a PATENT for your ops.                 │
│  It tells PyTorch: "these ops EXIST with these signatures." │
└───────────────────────┬─────────────────────────────────────┘
                        │
          ┌─────────────┴──────────────┐
          ▼                            ▼
┌──────────────────────┐   ┌────────────────────────┐
│  cpu_ops.cpp         │   │  cuda_kernels.cu       │
│                      │   │                        │
│  TORCH_LIBRARY_IMPL  │   │  TORCH_LIBRARY_IMPL    │
│  (custom_ops, CPU)   │   │  (custom_ops, CUDA)    │
│                      │   │                        │
│  "Here's how to do   │   │  "Here's how to do     │
│   vector_add on CPU" │   │   vector_add on GPU"   │
│         │            │   │         │              │
└─────────┼────────────┘   └─────────┼──────────────┘
          │                          │
          ▼                          ▼
┌──────────────────────┐   ┌────────────────────────┐
│  cpp_kernels.cpp     │   │  __global__ void       │
│                      │   │  vector_add_kernel()   │
│  Raw C++ loops with  │   │                        │
│  OpenMP parallelism  │   │  Thousands of GPU      │
│                      │   │  threads in parallel   │
│  for (i=0; i<n; i++) │   │                        │
│    c[i] = a[i]+b[i]; │   │  c[idx] = a[idx]+b[idx]│
└──────────────────────┘   └────────────────────────┘
```

### Step-by-Step: What Happens When You Call the Op

```python
import torch

a = torch.ones(1024, device='cuda')
b = torch.ones(1024, device='cuda')
c = torch.ops.custom_ops.vector_add(a, b)
```

1. **Python** calls `torch.ops.custom_ops.vector_add(a, b)`
2. PyTorch sees `a` and `b` are on CUDA
3. **Dispatcher** looks up `"custom_ops::vector_add"` + `CUDA` dispatch key
4. Finds `vector_add_cuda()` from `cuda_kernels.cu`
5. That function:
   - Allocates output tensor `c` on GPU
   - Calculates block/thread counts
   - Launches `vector_add_kernel<<<blocks, threads>>>(...)`
6. **GPU** runs 1,048,576 threads simultaneously
7. Result tensor `c` is returned to Python

If you used CPU tensors instead, step 3 would find `vector_add_cpu()` from
`cpu_ops.cpp`, which calls the C++ kernel in `cpp_kernels.cpp`.

---

<a id="13-custom-accelerator-kernels"></a>
## 13. Writing Kernels for Custom Accelerators (Non-NVIDIA)

### The Landscape

NVIDIA GPUs aren't the only game in town. Other accelerators include:

| Accelerator | Vendor | Programming Model |
|---|---|---|
| **CUDA GPU** | NVIDIA | CUDA C++ |
| **ROCm GPU** | AMD | HIP (very similar to CUDA) |
| **Intel GPU (XPU)** | Intel | SYCL / oneAPI |
| **Apple Silicon (MPS)** | Apple | Metal Performance Shaders |
| **Google TPU** | Google | XLA (graph-level, not kernel-level) |
| **AWS Trainium/Inferentia** | Amazon | Neuron SDK |
| **Gaudi** | Intel/Habana | SynapseAI |
| **Custom ASIC** | Various | Vendor-specific SDK |

### How to Add Support for a New Accelerator

The pattern is exactly what we did for CUDA vs CPU — register another dispatch key:

```cpp
// Hypothetical: Intel XPU backend
TORCH_LIBRARY_IMPL(custom_ops, XPU, m) {
    m.impl("vector_add", vector_add_xpu);   // SYCL implementation
}

// Hypothetical: AMD ROCm backend
TORCH_LIBRARY_IMPL(custom_ops, HIP, m) {
    m.impl("vector_add", vector_add_hip);   // HIP implementation
}
```

### AMD GPUs: HIP Is Almost Identical to CUDA

AMD's **HIP** language is designed to be a near-copy of CUDA. You can often convert
CUDA code automatically:

```bash
# AMD provides a tool to convert CUDA → HIP
hipify-perl cuda_kernels.cu > hip_kernels.cpp
```

The converted code looks almost identical:

```cpp
// CUDA                                    // HIP
__global__ void add_kernel(...)    →    __global__ void add_kernel(...)
kernel<<<blocks, threads>>>(...)   →    hipLaunchKernelGGL(kernel, blocks, threads, ...)
cudaMemcpy(...)                    →    hipMemcpy(...)
```

### Intel GPUs: SYCL

Intel uses **SYCL**, a higher-level C++ standard:

```cpp
// SYCL kernel (Intel GPUs)
queue.parallel_for(range<1>(n), [=](id<1> idx) {
    c[idx] = a[idx] + b[idx];    // Same logic, different syntax
});
```

### Key Takeaway

The **dispatcher pattern** we use in this project is exactly how PyTorch itself
supports multiple backends. The op schema stays the same — only the kernel changes.

---

<a id="14-torch-vs-torchcompile"></a>
## 14. `torch` vs `torch.compile` — What's the Difference?

### Standard PyTorch (Eager Mode)

When you run normal PyTorch, it works in **eager mode** — operations execute
one at a time, immediately:

```python
x = torch.randn(1024, device='cuda')

# Each line launches a SEPARATE GPU kernel
a = torch.relu(x)         # Kernel 1: read x from GPU memory, write a
b = a * 2                 # Kernel 2: read a from GPU memory, write b
c = b + 1                 # Kernel 3: read b from GPU memory, write c
```

**Problem**: Each kernel reads from and writes to GPU memory. For 3 operations,
that's 6 memory transfers. GPU memory is the bottleneck, not computation!

### `torch.compile` (Graph Mode)

`torch.compile` captures the entire sequence of operations as a **graph**,
then optimises it:

```python
@torch.compile
def my_function(x):
    a = torch.relu(x)
    b = a * 2
    c = b + 1
    return c

# torch.compile sees the WHOLE graph and can FUSE operations:
# Instead of 3 separate kernels, it generates ONE kernel:
#   c[i] = max(0, x[i]) * 2 + 1
# One read, one write. 3× less memory traffic!
```

### How `torch.compile` Works

```
Your Python code
     │
     ▼
┌─────────────────────┐
│  TorchDynamo        │  ← Captures Python code as a computation graph
│  (Graph Capture)    │     by intercepting Python bytecode execution
└────────┬────────────┘
         │
         ▼
┌─────────────────────┐
│  AOTAutograd         │  ← Generates backward graph automatically
│  (Autograd Trace)    │
└────────┬────────────┘
         │
         ▼
┌─────────────────────┐
│  TorchInductor       │  ← Generates optimised GPU code
│  (Code Generation)   │     Uses Triton for GPU, C++ for CPU
└────────┬────────────┘
         │
         ▼
┌─────────────────────┐
│  Triton / C++        │  ← The ACTUAL generated kernel code
│  (Compiled Kernel)   │
└─────────────────────┘
```

### Comparison Table

| Feature | Eager Mode (`torch`) | Compiled Mode (`torch.compile`) |
|---|---|---|
| **Execution** | One op at a time | Captures graph, then optimises |
| **Debugging** | Easy (pdb, print work) | Harder (graph captured) |
| **Speed** | Good | 1.5×–3× faster (typical) |
| **Memory** | More kernel launches | Fused kernels, less memory traffic |
| **Flexibility** | Fully dynamic | Some Python patterns not supported |
| **When to use** | Development, debugging | Production training/inference |

### Do Custom Ops Work with `torch.compile`?

**Yes**, but with a caveat. For `torch.compile` to fully optimise your custom ops,
you may need to register a **FakeTensor** (Meta) implementation:

```python
# Tell torch.compile what SHAPE the output will be, without running the kernel
@torch.library.register_fake("custom_ops::vector_add")
def vector_add_fake(a, b):
    return torch.empty_like(a)   # Same shape/dtype, no actual computation
```

Without this, `torch.compile` will still work but may not be able to fuse your
custom op with surrounding operations.

---

<a id="15-torch-fx-export-onnx"></a>
## 15. torch.fx, torch.export & ONNX — Graph Capture and Deployment

### Why Graph Capture Matters

Normal PyTorch runs in **eager mode** — one op at a time. But for deployment
(mobile, edge, server inference) and optimisation, you often want the entire
model as a **graph** you can analyse, transform, and export.

PyTorch provides three levels of graph capture:

```
                    Ease of Use    Strictness    Use Case
                    ──────────    ──────────    ─────────
torch.fx.symbolic_trace   Easy      Relaxed      Prototyping, analysis
torch.export              Medium    Strict       Production deployment
ONNX export               Medium    External     Cross-framework deployment
```

### torch.fx — Symbolic Tracing

`torch.fx` captures the model's forward pass as a **graph of operations**:

```python
import torch.fx

class MyModel(torch.nn.Module):
    def forward(self, x):
        x = torch.relu(x)
        x = x * 2
        return x + 1

model = MyModel()
# Symbolic trace: captures the graph WITHOUT running real data
graph_module = torch.fx.symbolic_trace(model)

# Print the captured graph:
print(graph_module.graph)
# Output:
#   %x : [num_users=1] = placeholder[target=x]
#   %relu : [num_users=1] = call_function[target=torch.relu](args = (%x,),)
#   %mul : [num_users=1] = call_function[target=operator.mul](args = (%relu, 2),)
#   %add : [num_users=1] = call_function[target=operator.add](args = (%mul, 1),)
#   return add
```

**What you can do with the graph:**
- 🔍 Analyse: count ops, find bottlenecks, check for unsupported ops
- ✂️ Transform: fuse ops, replace patterns, insert profiling hooks
- 📊 Visualise: export to graphviz or other tools

**Limitation:** `torch.fx.symbolic_trace` can't handle dynamic control flow
(`if x.sum() > 0`), data-dependent shapes, or complex Python features.

### torch.export — Production-Ready Graph Capture

`torch.export` (PyTorch 2.1+) is the **strict, production-ready** version:

```python
import torch

class MyModel(torch.nn.Module):
    def forward(self, x):
        return torch.relu(x) * 2 + 1

model = MyModel()
example_input = torch.randn(4, 8)

# export: captures the graph AND validates it thoroughly
exported = torch.export.export(model, (example_input,))

# The exported program contains:
#   - The graph
#   - Shape constraints
#   - Guard conditions
#   - Parameter/buffer values

# Save for later:
torch.export.save(exported, "model.pt2")

# Load and run:
loaded = torch.export.load("model.pt2")
output = loaded.module()(example_input)
```

**Key difference from torch.fx:** `torch.export` requires concrete example inputs,
validates the graph more rigorously, and produces something safe for deployment.

### ONNX Export — Cross-Framework Interoperability

**ONNX** (Open Neural Network Exchange) is a standard format for ML models.
Exporting to ONNX lets you run your PyTorch model in:
- TensorRT (NVIDIA inference server)
- ONNX Runtime (Microsoft, 2-10× faster inference)
- OpenVINO (Intel)
- CoreML (Apple)

```python
import torch

model = MyModel()
x = torch.randn(1, 3, 224, 224)

# Export to ONNX format:
torch.onnx.export(
    model,
    x,                          # example input
    "model.onnx",               # output file
    input_names=["input"],
    output_names=["output"],
    dynamic_axes={"input": {0: "batch"}}   # batch dim can vary
)

# Run with ONNX Runtime:
import onnxruntime as ort
session = ort.InferenceSession("model.onnx")
result = session.run(None, {"input": x.numpy()})
```

### How Custom Ops Interact with Export

If your model uses `torch.ops.custom_ops.vector_add(a, b)`, you need to tell
the export system how to handle it:

```python
# For torch.export: register a "fake" (meta) implementation
@torch.library.impl_abstract("custom_ops::vector_add")
def vector_add_meta(a, b):
    return torch.empty_like(a)   # just describe the output shape/dtype

# For ONNX: register a custom symbolic function
from torch.onnx import register_custom_op_symbolic

def vector_add_symbolic(g, a, b):
    return g.op("Add", a, b)    # map to ONNX Add op

register_custom_op_symbolic("custom_ops::vector_add", vector_add_symbolic, 9)
```

Without these registrations, `torch.export` and `torch.onnx.export` will fail
when they encounter your custom ops.

---

<a id="16-optimization-libraries"></a>
## 16. Optimization Libraries: CUTLASS, Triton, cuDNN, and Friends

### Why Do These Exist?

Writing a fast CUDA kernel is **extremely hard**. A naive matrix multiplication in
CUDA might get 1% of the GPU's theoretical performance. Getting to 90%+ requires
deep knowledge of:

- Memory coalescing
- Bank conflicts
- Warp scheduling
- Tensor Core usage
- Register pressure
- Instruction-level parallelism

These libraries encapsulate years of expert optimization so you don't have to.

### The Libraries Explained

#### cuBLAS — NVIDIA's "Gold Standard" for Linear Algebra

```
What:     NVIDIA's hand-tuned library for matrix operations (GEMM, etc.)
Speed:    Near-peak performance (95%+ of theoretical)
Used by:  PyTorch's default torch.mm() and nn.Linear
Language: Closed-source CUDA, called via C API
```

When you call `torch.matmul(A, B)`, PyTorch calls cuBLAS under the hood. It's
extremely fast because NVIDIA engineers hand-tune it for every GPU architecture.

```python
# This already uses cuBLAS internally — you get NVIDIA's best for free
output = torch.matmul(A, B)
```

#### cuDNN — NVIDIA's Deep Learning Primitives

```
What:     Optimised implementations of convolutions, RNNs, normalization, etc.
Speed:    Near-peak for DL-specific operations
Used by:  PyTorch's nn.Conv2d, nn.BatchNorm, nn.LSTM
Language: Closed-source CUDA, called via C API
```

```python
# These already use cuDNN internally
conv = nn.Conv2d(64, 128, 3)      # cuDNN convolution
bn = nn.BatchNorm2d(128)           # cuDNN batch norm
```

#### CUTLASS — NVIDIA's Open-Source Template Library

```
What:     C++ template library for writing CUSTOM high-performance GEMM/convolution kernels
Speed:    Can match cuBLAS with proper tuning
Used by:  Custom kernel developers who need non-standard operations
Language: Open-source C++ templates (CUDA)
```

**Why use CUTLASS instead of cuBLAS?**

cuBLAS only supports standard operations. If you need something non-standard — like
a fused GEMM + activation, or a GEMM with a custom accumulator — CUTLASS lets you
build it:

```python
# CUTLASS Python interface — generate a fused GEMM + ReLU kernel
import cutlass

plan = cutlass.op.Gemm(
    element_A=cutlass.DataType.f16,
    element_B=cutlass.DataType.f16,
    element_C=cutlass.DataType.f16,
    element_accumulator=cutlass.DataType.f32,
    element_epilogue=cutlass.DataType.f32,
)

# This generates optimized CUDA code that fuses GEMM + epilogue
plan.run(A, B, C, D, alpha=1.0, beta=0.0)
```

CUTLASS handles all the tiling, shared memory staging, and Tensor Core usage for you
through C++ templates.

#### Triton — OpenAI's GPU Programming Language

```
What:     A Python-like language for writing GPU kernels
Speed:    80-95% of hand-tuned CUDA (remarkable for its simplicity)
Used by:  torch.compile (TorchInductor backend), Flash Attention, many research projects
Language: Python-like DSL that compiles to GPU code
```

**Why Triton is revolutionary**: Writing a high-performance CUDA kernel takes weeks.
Writing the same kernel in Triton takes hours — in Python!

```python
import triton
import triton.language as tl

@triton.jit
def add_kernel(x_ptr, y_ptr, output_ptr, n,
               BLOCK_SIZE: tl.constexpr):
    # Each "program" (analogous to a CUDA block) processes BLOCK_SIZE elements
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n

    # Load from global memory
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)

    # Compute and store
    output = x + y
    tl.store(output_ptr + offsets, output, mask=mask)
```

**Triton is what `torch.compile` uses to generate fused GPU kernels.**

#### Flash Attention — A Custom Kernel Success Story

```
What:     A hand-optimised attention kernel that avoids materialising the N×N attention matrix
Speed:    2-4× faster than standard attention, uses O(N) memory instead of O(N²)
Used by:  Almost every modern LLM (GPT-4, Llama, etc.)
Language: Written in CUDA (original), also available in Triton
```

Flash Attention is the poster child for why custom kernels matter:

```python
# Standard attention — O(N²) memory, slow
scores = torch.matmul(Q, K.T) / math.sqrt(d)    # N×N matrix!
weights = torch.softmax(scores, dim=-1)          # N×N matrix!
output = torch.matmul(weights, V)                # Another GEMM

# Flash Attention — same result, O(N) memory, 2-4× faster
# It FUSES all three operations into ONE kernel that never
# materialises the N×N matrix. This is a custom CUDA kernel.
output = flash_attn_func(Q, K, V)
```

### Comparison: When to Use What

```
I need...                           Use...
─────────────────────────────────────────────────────────
Standard matmul / linear layers  →  cuBLAS (default in PyTorch)
Standard conv / batchnorm / RNN  →  cuDNN (default in PyTorch)
Fused operations (compile time)  →  torch.compile + Triton (automatic)
Custom fused GEMM variants       →  CUTLASS (C++ templates)
Custom kernels (research)        →  Triton (Python-like, fast to write)
Maximum performance (production) →  CUDA C++ (hardest, fastest)
Non-NVIDIA GPUs                  →  HIP (AMD), SYCL (Intel)
```

### Performance Hierarchy (Typical)

```
 Peak GPU Performance (100%)
 ────────────────────────────────────────
 █████████████████████████████████ cuBLAS/cuDNN hand-tuned  (~95%)
 ████████████████████████████████  CUTLASS tuned templates  (~90%)
 ██████████████████████████████    Triton well-written      (~85%)
 ████████████████████████          torch.compile auto-fused (~75%)
 ██████████████████                Naive CUDA kernel         (~50%)
 ██████████████                    PyTorch eager (no fusion)  (~40%)
 ███████                           Python loops               (~1%)
```

---

<a id="17-profiling"></a>
## 17. Profiling & Performance Analysis

### Why Profile?

You wrote a custom kernel — but is it actually fast? Profiling tells you:
- ⏱️ How long each operation takes
- 💾 How much memory is being used
- 🔥 Where the bottlenecks are
- 📊 GPU utilisation — are you actually using the GPU effectively?

### PyTorch Profiler (Built-in)

PyTorch has a built-in profiler that works with both CPU and CUDA:

```python
import torch
from torch.profiler import profile, record_function, ProfilerActivity

model = MyModel().cuda()
x = torch.randn(32, 768).cuda()

# Profile the forward pass
with profile(
    activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
    record_shapes=True,
    profile_memory=True,
    with_stack=True
) as prof:
    with record_function("model_forward"):
        output = model(x)
        loss = output.sum()
        loss.backward()

# Print a table of results
print(prof.key_averages().table(
    sort_by="cuda_time_total",
    row_limit=20
))

# Output looks like:
# ┌──────────────────────┬────────────┬────────────┬───────────┐
# │ Name                 │ CPU total  │ CUDA total │ # Calls   │
# ├──────────────────────┼────────────┼────────────┼───────────┤
# │ aten::mm             │ 1.2ms      │ 0.8ms      │ 4         │
# │ custom_ops::matmul   │ 0.5ms      │ 0.3ms      │ 2         │
# │ aten::relu           │ 0.1ms      │ 0.05ms     │ 4         │
# └──────────────────────┴────────────┴────────────┴───────────┘
```

### TensorBoard Integration

```python
# Export profiling data to TensorBoard for visual analysis
with profile(
    activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
    on_trace_ready=torch.profiler.tensorboard_trace_handler("./log/profiler"),
    record_shapes=True,
    profile_memory=True
) as prof:
    for step, batch in enumerate(dataloader):
        output = model(batch)
        loss = output.sum()
        loss.backward()
        prof.step()    # mark each iteration

# Then run: tensorboard --logdir=./log/profiler
```

### NVIDIA Nsight Systems & Nsight Compute

For deep GPU-level analysis:

```bash
# Nsight Systems — timeline view of CPU+GPU activity
nsys profile -o report python train.py
nsys stats report.nsys-rep     # text summary
# Open report.nsys-rep in Nsight Systems GUI for timeline

# Nsight Compute — detailed kernel-level analysis
ncu --set full python train.py
# Shows per-kernel: occupancy, memory throughput, warp efficiency, etc.
```

| Tool | What It Shows | When to Use |
|---|---|---|
| **PyTorch Profiler** | Op-level timing, memory | First pass — identify slow ops |
| **Nsight Systems** | CPU/GPU timeline, kernel launches | Check for CPU bottlenecks, idle GPU time |
| **Nsight Compute** | Kernel internals: occupancy, memory | Optimise a specific CUDA kernel |

### Memory Profiling

```python
# Check current GPU memory usage
print(torch.cuda.memory_allocated() / 1e9, "GB allocated")
print(torch.cuda.memory_reserved() / 1e9, "GB reserved")

# Memory snapshot for debugging OOM errors
torch.cuda.memory._record_memory_history()
# ... run your code ...
torch.cuda.memory._dump_snapshot("memory_snapshot.pickle")
# Visualise at: https://pytorch.org/memory_viz

# Track peak memory
torch.cuda.reset_peak_memory_stats()
output = model(x)
print(f"Peak memory: {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")
```

### Benchmarking Custom Kernels

```python
import torch.utils.benchmark as benchmark

a = torch.randn(1024, 1024, device='cuda')
b = torch.randn(1024, 1024, device='cuda')

# Benchmark your custom kernel vs PyTorch's built-in
t_custom = benchmark.Timer(
    stmt='torch.ops.custom_ops.matmul(a, b)',
    globals={'a': a, 'b': b}
)

t_builtin = benchmark.Timer(
    stmt='torch.mm(a, b)',
    globals={'a': a, 'b': b}
)

print("Custom: ", t_custom.timeit(100))
print("Built-in:", t_builtin.timeit(100))
# Compare median times to see how your kernel stacks up
```

### Key Metrics to Watch

| Metric | Good Value | Meaning |
|---|---|---|
| **GPU Utilisation** | >80% | GPU is actually computing (not idle) |
| **Memory Bandwidth** | >60% of peak | Data is flowing to/from memory efficiently |
| **Occupancy** | >50% | Enough warps active to hide latency |
| **SM Efficiency** | >80% | Streaming multiprocessors are busy |
| **Kernel Launch Overhead** | <10µs | CPU isn't bottlenecking GPU launches |

---

<a id="18-how-it-all-fits-together"></a>
## 18. How All These Pieces Fit Together

### The Full Stack for a Single `nn.Linear` Call

```python
output = self.linear(x)   # nn.Linear with input x
```

Here's what happens at each level:

```
Level 0: YOUR PYTHON CODE
━━━━━━━━━━━━━━━━━━━━━━━━━
  output = self.linear(x)
           │
           ▼
Level 1: nn.Module.forward()
━━━━━━━━━━━━━━━━━━━━━━━━━
  return F.linear(x, self.weight, self.bias)
         = torch.addmm(bias, x, weight.T)
           │
           ▼
Level 2: DISPATCHER
━━━━━━━━━━━━━━━━━━━━━━━━━
  Autograd records this op for backward
  Routes to CUDA backend (since x is on GPU)
           │
           ▼
Level 3: ATen CUDA Implementation
━━━━━━━━━━━━━━━━━━━━━━━━━
  at::cuda::addmm_out(...)
  Calls cuBLAS for the matrix multiply
           │
           ▼
Level 4: cuBLAS
━━━━━━━━━━━━━━━━━━━━━━━━━
  cublasGemmEx(handle, ...)
  Hand-tuned CUDA kernel for this GPU architecture
           │
           ▼
Level 5: GPU HARDWARE
━━━━━━━━━━━━━━━━━━━━━━━━━
  Tensor Cores execute matrix multiply
  Thousands of threads, shared memory tiling
  Result written to GPU HBM memory
           │
           ▼
Level 0: BACK IN PYTHON
━━━━━━━━━━━━━━━━━━━━━━━━━
  output is a torch.Tensor on CUDA
  You use it for the next layer
```

### With `torch.compile`, It's Different

```python
@torch.compile
def my_block(x, weight, bias):
    # torch.compile captures this as a GRAPH
    h = x @ weight.T + bias
    h = torch.relu(h)
    h = torch.dropout(h, 0.1)
    return h
```

```
Level 0: YOUR CODE
━━━━━━━━━━━━━━━━━━━━━━━━━
  output = my_block(x, weight, bias)
           │
           ▼
Level 1: TORCHDYNAMO (Graph Capture)
━━━━━━━━━━━━━━━━━━━━━━━━━
  Traces: addmm → relu → dropout
  Produces an FX Graph
           │
           ▼
Level 2: TORCHINDUCTOR (Code Gen)
━━━━━━━━━━━━━━━━━━━━━━━━━
  Fuses relu + dropout into one kernel
  Uses cuBLAS for the matmul (can't beat it)
  Generates Triton code for the fused part
           │
           ▼
Level 3: GENERATED CODE
━━━━━━━━━━━━━━━━━━━━━━━━━
  Triton kernel: fused_relu_dropout(...)
  cuBLAS call: cublasGemmEx(...)
           │
           ▼
Level 4: GPU
━━━━━━━━━━━━━━━━━━━━━━━━━
  Fewer kernel launches, less memory traffic
  1.5-2× faster than eager mode
```

### Where Custom Ops Fit In

Our custom ops plug into **Level 2 (Dispatcher)** of the standard flow:

```
torch.ops.custom_ops.vector_add(a, b)
         │
         ▼
    DISPATCHER
    ┌────────────────────┐
    │ CPU  → cpp_kernels │  ← Our hand-written C++ code
    │ CUDA → cuda_kernel │  ← Our hand-written CUDA code
    └────────────────────┘
```

They bypass cuBLAS/cuDNN/Triton because **we provide the kernel directly**.
This is useful when:

- You need an operation that doesn't exist in PyTorch
- You can write a faster version for your specific use case
- You want to fuse multiple operations into one kernel
- You're targeting a custom accelerator

---

<a id="19-glossary"></a>
## 19. Glossary

| Term | Plain-English Definition |
|---|---|
| **Kernel** | A function that runs on a compute device (CPU/GPU). The actual code that crunches numbers. |
| **Op (Operator)** | A named operation with a defined input/output contract. Like a function signature. |
| **ATen** | PyTorch's C++ tensor library. The engine that powers `torch.Tensor`. |
| **Dispatcher** | PyTorch's routing system that picks the right kernel based on tensor device, autograd, etc. |
| **Dispatch Key** | A tag (CPU, CUDA, Autograd, ...) that the dispatcher uses to find the right implementation. |
| **CUDA** | NVIDIA's language for programming their GPUs. Extension of C++. |
| **nvcc** | NVIDIA's CUDA compiler. Turns `.cu` files into GPU machine code. |
| **`__global__`** | CUDA keyword marking a function as a GPU kernel. |
| **`<<<blocks, threads>>>`** | CUDA syntax to launch a kernel with a specific number of GPU threads. |
| **Shared Memory** | Fast on-chip GPU memory (48-228 KB per block) used for tiling optimizations. |
| **HBM** | High Bandwidth Memory. The GPU's main memory (24-80 GB). Fast but not as fast as shared memory. |
| **cuBLAS** | NVIDIA's hand-tuned linear algebra library. Used by `torch.matmul` internally. |
| **cuDNN** | NVIDIA's hand-tuned deep learning primitives (conv, batchnorm, RNN). |
| **CUTLASS** | NVIDIA's open-source C++ template library for building custom GEMM/conv kernels. |
| **Triton** | OpenAI's Python-like language for writing GPU kernels. Used by `torch.compile`. |
| **Flash Attention** | A custom CUDA kernel that computes attention 2-4× faster using tiling. |
| **torch.compile** | PyTorch's compiler that captures your code as a graph and generates optimised kernels. |
| **TorchDynamo** | The component of `torch.compile` that captures Python code as a graph. |
| **TorchInductor** | The component of `torch.compile` that generates optimised GPU/CPU code. |
| **Eager Mode** | Normal PyTorch execution: ops run one at a time, immediately. Easy to debug. |
| **Graph Mode** | Compiled execution: ops are captured as a graph, then optimised and run. Faster. |
| **Autograd** | PyTorch's automatic differentiation engine. Records ops for `.backward()`. |
| **Backward Pass** | The reverse traversal of the computation graph, computing gradients via the chain rule. |
| **Gradient** | The derivative of the loss with respect to a parameter. Tells the optimizer which way to adjust. |
| **torch.autograd.Function** | Base class for writing custom forward + backward pairs for new differentiable ops. |
| **requires_grad** | Tensor flag that enables autograd tracking. Set `True` for parameters you want gradients for. |
| **dtype** | Data type of a tensor's elements (float32, float16, bfloat16, int8, etc.). |
| **Mixed Precision** | Training with a mix of float16/bfloat16 and float32 for speed without losing accuracy. |
| **AMP (Autocast)** | Automatic Mixed Precision — PyTorch feature that automatically picks the best dtype per op. |
| **Quantization** | Converting model weights/activations to lower-precision types (int8/int4) for smaller, faster models. |
| **PTQ** | Post-Training Quantization — quantize after training. No retraining needed. |
| **QAT** | Quantization-Aware Training — simulate quantization during training for better accuracy. |
| **native_functions.yaml** | PyTorch's master list of all built-in ops, their schemas, and backend dispatch mappings. |
| **derivatives.yaml** | PyTorch's file defining the backward (gradient) formula for every differentiable built-in op. |
| **dt-df (default:true, dispatch:false)** | "Pure Composite" op — one fallback implementation built from other ops, no per-backend kernels. |
| **df-dt (default:false, dispatch:true)** | "Pure Dispatch" op — each backend must provide its own kernel, no fallback. Most primitive ops. |
| **dt-dt (default:true, dispatch:true)** | "Composite + Override" op — has a fallback AND optimised per-backend kernels. Best of both worlds. |
| **df-df (default:false, dispatch:false)** | "Abstract Schema" — op defined but no implementations registered yet. Fails at runtime. |
| **CompositeImplicitAutograd** | PyTorch dispatch key for composite ops where autograd works automatically through constituent ops. |
| **CompositeExplicitAutograd** | PyTorch dispatch key for composite ops that need a manually-defined backward formula. |
| **torch.fx** | PyTorch's symbolic tracing tool that captures a model's forward pass as an analysable graph. |
| **torch.export** | Production-ready graph capture (PyTorch 2.1+). Stricter than torch.fx, safer for deployment. |
| **ONNX** | Open Neural Network Exchange — cross-framework model format for inference deployment. |
| **Profiling** | Measuring execution time, memory use, and GPU utilisation to find performance bottlenecks. |
| **Nsight Systems** | NVIDIA tool for CPU+GPU timeline profiling. Shows where time is spent across the stack. |
| **Nsight Compute** | NVIDIA tool for detailed per-kernel GPU analysis (occupancy, memory throughput, etc.). |
| **pybind11** | C++ library that makes C++ functions callable from Python. Used by PyTorch extensions. |
| **TORCH_LIBRARY** | Macro to register new op schemas in PyTorch's dispatcher. |
| **TORCH_LIBRARY_IMPL** | Macro to register a specific backend implementation for an op. |
| **HIP** | AMD's GPU programming language. Designed to be nearly identical to CUDA. |
| **SYCL** | Intel's GPU programming language. Higher-level than CUDA. |
| **XLA** | Google's compiler for TPUs. Works at graph level, not kernel level. |
| **OpenMP** | A standard for parallelising C++ code across CPU cores using `#pragma` annotations. |
| **Wheel (.whl)** | A Python package format. A `.whl` file is what `pip install` installs. |
| **Tensor Core** | Specialised hardware on NVIDIA GPUs that does 4×4 matrix multiply in one clock cycle. |
| **FP16 / BF16** | Half-precision floating point formats. 2× less memory, 2×+ faster on Tensor Cores. |
| **Kernel Fusion** | Combining multiple operations into one kernel to reduce memory transfers. The #1 optimization. |

---

## Quick Reference: "I Want To..."

| Goal | Recommended Approach |
|---|---|
| Speed up my model without writing C++ | `torch.compile(model)` |
| Use faster attention in my transformer | Install `flash-attn` package |
| Write a simple custom GPU kernel | Use **Triton** (Python-like) |
| Write a peak-performance GEMM variant | Use **CUTLASS** (C++ templates) |
| Add a new op to PyTorch's dispatcher | Use `TORCH_LIBRARY` + `TORCH_LIBRARY_IMPL` (this project!) |
| Support AMD GPUs | Convert CUDA to HIP with `hipify` |
| Understand why my model is slow | Use `torch.profiler` or NVIDIA Nsight |
| **Run any HF model with custom kernels** | **Use `custom_ops_aten.py` (see §22)** |
| **Build a full LLM on custom ops** | **Use `custom_llama.py` (see §21)** |

---

<a id="20-sota-llm-kernels"></a>
## 20. SOTA LLM Kernels — The 11 Operations Every Modern LLM Needs

Beyond the basic element-wise ops (add, mul, relu, sigmoid, scalar_mul), this project includes **11 CUDA kernels** that cover every computational hot-spot in a modern LLM transformer stack — including the Mixture-of-Experts (MoE) gating and aggregation kernels used by Mixtral-class models. Here's why each one matters and how it's implemented.

### 20.1 Tiled GEMM (`matmul`)

**Why it matters:** Every linear projection in a transformer (Q, K, V, O, gate, up, down, lm_head) is a matrix multiplication. A single forward pass of LLaMA-7B does ~48 GEMMs per token.

**Our implementation:**
- Classic shared-memory tiling with TILE=16
- Two tiles loaded cooperatively into `__shared__` memory per inner-loop step
- Avoids redundant global memory reads: O(N³/TILE) loads instead of O(N³)
- Both A and B tiles fit in shared memory simultaneously

```
For C[i,j] += A[i,k] * B[k,j]:

  Step 1: Load A-tile (TILE×TILE) and B-tile (TILE×TILE) into shared memory
  Step 2: Each thread computes its partial dot product from shared memory
  Step 3: Slide to next tile along K dimension, repeat
  Step 4: Write accumulated C[i,j] to global memory
```

**File:** `gemm_cuda.cu` (CUDA), `gemm_cpu.cpp` (CPU with TILE=32 + OpenMP)

### 20.2 Flash Attention (`flash_attention`)

**Why it matters:** Standard attention materialises an N×N score matrix (where N = sequence length). For N=4096, that's 64 MB per head just for scores. Flash Attention computes attention with **O(N) memory** by using a tiled online softmax algorithm — it never stores the full attention matrix.

**Our implementation:**
- Block sizes: BR=32 (row tiles), BC=32 (column tiles), MAX_D=128
- Online softmax: maintains running max and sum-of-exponentials
- Tiles Q, K, V through shared memory
- Single fused kernel: no intermediate writes to HBM

```
For each Q-block (BR rows):
  For each K-block (BC cols):
    1. Load K-tile, V-tile into shared memory
    2. Compute QK^T tile (BR × BC) from shared memory
    3. Update running softmax statistics (max, sum)
    4. Accumulate weighted V contributions
  Rescale output by final softmax denominator
```

**File:** `flash_attention_cuda.cu` (CUDA), `flash_attention_cpu.cpp` (CPU)

### 20.3 RMSNorm (`rms_norm`)

**Why it matters:** Used by LLaMA, Mistral, Gemma, Qwen, DeepSeek, and most modern LLMs (replacing LayerNorm). Applied **twice per layer** (pre-attention and pre-MLP). Simpler than LayerNorm — no mean subtraction, just root-mean-square normalisation.

**Formula:**
```
RMSNorm(x) = x × γ / √(mean(x²) + ε)
```

**Our implementation:**
- 256 threads per block
- Shared-memory tree reduction for computing sum-of-squares
- Each thread handles multiple elements (hidden_size / 256)
- Single kernel: reduce → normalize → scale by γ

**File:** `rms_norm_cuda.cu` (CUDA), `rms_norm_cpu.cpp` (CPU + OpenMP)

### 20.4 RoPE — Rotary Positional Embedding (`rope`)

**Why it matters:** Used by virtually all modern LLMs to encode token position. Unlike absolute positional embeddings, RoPE encodes *relative* position by rotating Q and K vectors. It's applied every attention layer, to both Q and K.

**How it works:**
- Q and K vectors are split into pairs: (x[0], x[1]), (x[2], x[3]), ...
- Each pair is rotated by a position-dependent angle θ_i
- `x_rotated[2i]   = x[2i]   × cos(pos × θ_i) − x[2i+1] × sin(pos × θ_i)`
- `x_rotated[2i+1] = x[2i]   × sin(pos × θ_i) + x[2i+1] × cos(pos × θ_i)`
- Frequencies θ_i = 1 / (10000^(2i/d)) are precomputed as cos/sin cache tables

**Our implementation:**
- Input: x (B, N, H, D), cos_cache (N, D/2), sin_cache (N, D/2)
- One thread per dimension pair
- Cos/sin values fetched from precomputed cache (no trig in the kernel)

**File:** `rope_cuda.cu` (CUDA), `rope_cpu.cpp` (CPU)

### 20.5 SiLU & SwiGLU (`silu`, `swiglu`)

**Why it matters:** SwiGLU is the MLP gating mechanism in LLaMA, Mistral, and most modern LLMs. It replaces the traditional ReLU/GELU with a gated activation:

```
SiLU(x)      = x × sigmoid(x)              # also called Swish
SwiGLU(g, u) = SiLU(g) × u                 # fused gated activation
```

The MLP in a transformer block is:
```
hidden = SwiGLU(gate_proj(x), up_proj(x))
output = down_proj(hidden)
```

**Our implementation:**
- `silu`: One thread per element, fused: `x * (1.0f / (1.0f + expf(-x)))`
- `swiglu`: One thread per element, fused: `gate * sigmoid(gate) * up` — avoids intermediate buffer for the SiLU output

**File:** `swiglu_cuda.cu` (CUDA), `swiglu_cpu.cpp` (CPU)

### 20.6 Fused Softmax (`fused_softmax`)

**Why it matters:** Used for logit→probability conversion during token sampling, and wherever `F.softmax` is called. A naive implementation requires 3 separate kernel launches (max, subtract+exp, sum+normalize). Our fused version does it in one launch.

**Our implementation:**
- 256 threads per block, one block per row
- Pass 1: Shared-memory reduction to find row max
- Pass 2: Compute exp(x - max), shared-memory reduction for sum
- Pass 3: Normalize by sum
- Numerically stable: subtract max before exp to avoid overflow

**File:** `fused_softmax_cuda.cu` (CUDA), `fused_softmax_cpu.cpp` (CPU)

### 20.7 KV-Cache Update (`kv_cache_update`)

**Why it matters:** During autoregressive generation, each new token needs to attend to all previous tokens. Instead of recomputing K and V for the entire sequence, we cache them. The `kv_cache_update` kernel efficiently writes new K/V vectors into the correct position of a pre-allocated cache buffer.

**Our implementation:**
- Cache shape: (Batch, Heads, MaxSeqLen, HeadDim)
- New KV shape: (Batch, Heads, NumNew, HeadDim)
- Scatter-write: copies `new_kv` into `cache[:, :, seq_pos:seq_pos+num_new, :]`
- One CUDA thread per element of new_kv
- Returns updated cache (clone on CPU, in-place-safe on CUDA)

**File:** `kv_cache_cuda.cu` (CUDA), `kv_cache_cpu.cpp` (CPU)

### 20.8 INT8 Quantized MatMul (`quantized_matmul`)

**Why it matters:** LLM weights are the dominant memory cost. A 7B-parameter model needs 28 GB in float32. INT8 quantization stores weights as 1-byte integers, reducing memory to 7 GB. Our kernel dequantizes on-the-fly during the GEMM — no separate dequantization pass needed.

**Quantization scheme (W8A16):**
- Weights: INT8 (1 byte per element)
- Activations: float32 (4 bytes per element)
- Per-column symmetric quantization: `scale[n] = max(|W[:, n]|) / 127`
- During GEMM: `result[m,n] = (Σ_k x[m,k] × w_int8[k,n]) × scale[n]`

**Our implementation:**
- Tiled GEMM (TILE=16) like the float32 version
- A-tile (float32) and B-tile (int8) loaded into shared memory
- Dequantization happens in registers: `(float)w_int8 * scale[n]`
- Scale vector applied once per output column

**File:** `quantized_matmul_cuda.cu` (CUDA), `quantized_matmul_cpu.cpp` (CPU)

### 20.9 MoE Gating — Fused Router (`moe_gate_topk`)

**Why it matters:** Mixture-of-Experts (MoE) models like Mixtral-8×7B have 8 expert MLPs per layer but only activate the top-K (typically 2) for each token. The router computes gating scores, selects the top-K experts, and normalises their weights — all in a single fused kernel.

**What the router does (per token):**
1. Compute gate logits: `g = x @ W_gate` (dot product with each expert's column)
2. Apply softmax to get probabilities over all experts
3. Select top-K experts by probability (insertion sort)
4. Renormalise selected weights to sum to 1

**Our implementation:**
- One thread block per token, 128 threads per block
- Cooperative dot product: threads collaboratively compute gate logits (shared-memory reduction)
- Shared-memory softmax: tree reduction for max and sum-of-exp
- Top-K selection: thread 0 runs insertion sort over E expert scores (E ≤ 64)
- Returns `(expert_indices [T, K], expert_weights [T, K])`
- Dynamic shared memory: `(E + blockSize) × sizeof(float)`

**File:** `moe_cuda.cu` (CUDA), `moe_cpu.cpp` (CPU with `std::partial_sort`)

### 20.10 MoE Expert Aggregation (`moe_expert_aggregate`)

**Why it matters:** After running the selected experts, we need to combine their outputs using the renormalised gating weights. This is a weighted sum over K expert outputs per token.

**Formula:**
```
y[t, d] = Σ_{k=0}^{K-1} w[t,k] × expert_outputs[t, selected_expert[t,k], d]
```

**Our implementation:**
- One thread per (token, dimension) pair
- Each thread gathers K expert outputs and accumulates their weighted sum
- Simple but memory-bound — the expert outputs are scattered in memory

**File:** `moe_cuda.cu` (CUDA), `moe_cpu.cpp` (CPU with OpenMP)

### 20.11 How They All Fit Together in a Transformer

Here's a single forward pass through one transformer layer, showing which custom kernel fires at each step:

**Dense model (LLaMA):**
```
Input hidden states x (B, N, hidden_size)
  │
  ├─ RMSNorm(x)                    ← custom_ops.rms_norm
  │
  ├─ Self-Attention:
  │   ├─ Q = x @ W_q               ← custom_ops.matmul (or quantized_matmul)
  │   ├─ K = x @ W_k               ← custom_ops.matmul
  │   ├─ V = x @ W_v               ← custom_ops.matmul
  │   ├─ Q = RoPE(Q, cos, sin)     ← custom_ops.rope
  │   ├─ K = RoPE(K, cos, sin)     ← custom_ops.rope
  │   ├─ cache = update(cache, K)  ← custom_ops.kv_cache_update
  │   ├─ cache = update(cache, V)  ← custom_ops.kv_cache_update
  │   ├─ O = FlashAttn(Q, K, V)   ← custom_ops.flash_attention
  │   └─ out = O @ W_o             ← custom_ops.matmul
  │
  ├─ x = x + out  (residual)
  │
  ├─ RMSNorm(x)                    ← custom_ops.rms_norm
  │
  ├─ MLP:
  │   ├─ gate = x @ W_gate         ← custom_ops.matmul
  │   ├─ up   = x @ W_up           ← custom_ops.matmul
  │   ├─ h = SwiGLU(gate, up)      ← custom_ops.swiglu
  │   └─ out = h @ W_down          ← custom_ops.matmul
  │
  └─ x = x + out  (residual)
```

**Sparse MoE model (Mixtral) — replaces the MLP block:**
```
  ├─ RMSNorm(x)                    ← custom_ops.rms_norm
  │
  ├─ Sparse MoE:
  │   ├─ (idx, w) = Route(x)       ← custom_ops.moe_gate_topk  (select 2 of 8 experts)
  │   ├─ For each selected expert e:
  │   │   ├─ gate = x_e @ W_gate_e ← custom_ops.matmul
  │   │   ├─ up   = x_e @ W_up_e   ← custom_ops.matmul
  │   │   ├─ h = SwiGLU(gate, up)   ← custom_ops.swiglu
  │   │   └─ out_e = h @ W_down_e   ← custom_ops.matmul
  │   └─ out = Aggregate(outs, w)  ← custom_ops.moe_expert_aggregate
  │
  └─ x = x + out  (residual)
```

That's **13 custom kernel invocations per dense layer**. For a Mixtral layer, the MoE block fires 2 + (K × 4) + 1 = **11 kernel calls** (with K=2 active experts).

---

<a id="21-custom-llama-model"></a>
## 21. Building a Full LLM Model on Custom Ops (`custom_llama.py`)

### 21.1 Why Build a Custom Model?

When you call `torch.ops.custom_ops.matmul(A, B)` **explicitly**, you guarantee that your CUDA kernel runs. There's no ambiguity — no fallback, no dispatch indirection. This is the approach used by `custom_llama.py`.

**Trade-offs vs. the aten-override approach:**

| Aspect | Explicit (`custom_llama.py`) | Transparent (`custom_ops_aten.py`) |
|---|---|---|
| Guarantee custom kernel runs | ✅ Always | ⚠️ Only for float32, contiguous, supported shapes |
| Works with any HF model | ❌ LLaMA-architecture only | ✅ Any model |
| Code changes needed | ✅ New model class | ❌ Zero changes to model code |
| Supports all custom ops | ✅ All 16 (including RoPE, KV-cache, flash_attention, MoE) | ⚠️ Subset (mm, silu, softmax, rms_norm) |
| Best for | Production deployment | Quick experimentation |

### 21.2 Model Architecture

The model mirrors HuggingFace's `LlamaForCausalLM` exactly, but replaces every computation:

```python
# HuggingFace:                             # Ours:
nn.Linear(in, out)                         CustomLinear(in, out)
  → F.linear(x, weight, bias)               → torch.ops.custom_ops.matmul(x, weight)
  → aten::addmm                             → direct custom kernel call

LlamaRMSNorm(hidden, eps)                  CustomRMSNorm(hidden, eps)
  → hand-written Python                     → torch.ops.custom_ops.rms_norm(x, w, eps)

LlamaAttention                             CustomAttention
  → F.scaled_dot_product_attention           → custom_ops.rope + custom_ops.flash_attention
  → no KV-cache fusion                      → custom_ops.kv_cache_update (fused)

LlamaMLP                                   CustomMLP
  → F.silu(gate) * up (2 ops)              → custom_ops.swiglu(gate, up) (1 fused op)
```

### 21.3 Configuration

`LlamaConfig` is a Python dataclass that mirrors the key fields from HuggingFace's `LlamaConfig`:

```python
@dataclass
class LlamaConfig:
    vocab_size:              int   = 32000
    hidden_size:             int   = 2048
    intermediate_size:       int   = 5632
    num_hidden_layers:       int   = 22
    num_attention_heads:     int   = 32
    num_key_value_heads:     int   = 4      # GQA
    max_position_embeddings: int   = 2048
    rms_norm_eps:            float = 1e-5
    rope_theta:              float = 10000.0
```

Create from a HuggingFace config:
```python
from transformers import AutoConfig
hf_config = AutoConfig.from_pretrained("TinyLlama/TinyLlama-1.1B-Chat-v1.0")
config = LlamaConfig.from_hf(hf_config)
```

### 21.4 Weight Loading

HuggingFace stores linear weights as (out_features, in_features). Our `CustomLinear` stores them as (in_features, out_features) for efficient matmul without transpose. The `load_hf_weight()` method handles this:

```python
def load_hf_weight(self, hf_weight: torch.Tensor):
    """Load from HF format (out, in) → our format (in, out)."""
    self.weight.data.copy_(hf_weight.t().contiguous())
```

The top-level `load_hf_weights()` function maps all HuggingFace state_dict keys:

```
model.embed_tokens.weight           → model.embed.weight
model.layers.{i}.self_attn.q_proj   → model.layers[i].attn.q_proj  (transposed)
model.layers.{i}.self_attn.k_proj   → model.layers[i].attn.k_proj  (transposed)
model.layers.{i}.self_attn.v_proj   → model.layers[i].attn.v_proj  (transposed)
model.layers.{i}.self_attn.o_proj   → model.layers[i].attn.o_proj  (transposed)
model.layers.{i}.mlp.gate_proj      → model.layers[i].mlp.gate_proj (transposed)
model.layers.{i}.mlp.up_proj        → model.layers[i].mlp.up_proj   (transposed)
model.layers.{i}.mlp.down_proj      → model.layers[i].mlp.down_proj (transposed)
model.layers.{i}.input_layernorm    → model.layers[i].attn_norm      (no transpose)
model.layers.{i}.post_attention_layernorm → model.layers[i].ffn_norm (no transpose)
model.norm.weight                   → model.final_norm.weight
lm_head.weight                      → model.lm_head  (transposed)
```

### 21.5 Grouped Query Attention (GQA)

Modern LLMs use fewer K/V heads than Q heads (e.g., TinyLlama: 32 Q heads, 4 KV heads). This saves memory without much quality loss.

Our `CustomAttention` handles GQA by expanding KV heads to match Q heads before calling Flash Attention:

```python
self.gqa_groups = self.num_heads // self.num_kv_heads  # e.g., 32/4 = 8

# Before flash_attention:
if self.gqa_groups > 1:
    k_full = k_full.repeat_interleave(self.gqa_groups, dim=1)  # (B,4,N,D) → (B,32,N,D)
    v_full = v_full.repeat_interleave(self.gqa_groups, dim=1)
```

### 21.6 Text Generation with KV-Cache

The `generate()` method implements autoregressive decoding:

```
1. PREFILL: Process entire prompt at once
   - Forward pass: input_ids (B, prompt_len) → logits (B, prompt_len, vocab)
   - KV-caches populated for all prompt positions

2. DECODE: One token at a time
   For each step:
   - Forward pass: just the new token (B, 1) → logits (B, 1, vocab)
   - kv_cache_update writes new K/V into cache at current position
   - Attention reads full cache up to current position
   - Sample next token: fused_softmax → top-k → multinomial
   - Stop if EOS token generated
```

---

<a id="22-aten-overrides"></a>
## 22. Transparent aten Override — Making Stock HF Models Use Custom Kernels (`custom_ops_aten.py`)

### 22.1 The Problem

Stock HuggingFace models call standard PyTorch ops:
- `nn.Linear` → `F.linear` → `aten::addmm` / `aten::mm`
- `nn.SiLU` → `F.silu` → `aten::silu`
- `F.softmax` → `aten::_softmax`

These go to PyTorch's built-in CUDA kernels (cuBLAS for matmul, generic element-wise for silu, etc.). Your custom kernels, registered under the `custom_ops` namespace, are never called.

### 22.2 The Solution: Three Complementary Mechanisms

#### Mechanism 1: TorchDispatchMode (aten-level interception)

`TorchDispatchMode` is a PyTorch 2.0+ feature that lets you intercept **every** aten op before it executes. Our `CustomKernelMode` class overrides `__torch_dispatch__` to redirect specific ops:

```python
class CustomKernelMode(TorchDispatchMode):
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func == torch.ops.aten.mm.default:
            # Redirect to our custom GEMM
            return torch.ops.custom_ops.matmul(args[0], args[1])
        if func == torch.ops.aten.silu.default:
            return torch.ops.custom_ops.silu(args[0])
        # ... etc
        return func(*args, **kwargs)  # everything else: native
```

**What gets intercepted:**

| aten op | Condition | Custom kernel |
|---|---|---|
| `aten::mm` | float32, 2-D inputs | `custom_ops.matmul` |
| `aten::addmm` | float32, 2-D, beta=1, alpha=1 | `custom_ops.matmul` + bias |
| `aten::silu` | float32 | `custom_ops.silu` |
| `aten::_softmax` | float32, last dim, not half_to_float | `custom_ops.fused_softmax` |

**When it falls back to native PyTorch:**
- Non-float32 tensors (float16, bfloat16, int64, …)
- Non-2D matrices for mm/addmm
- Non-standard alpha/beta in addmm
- Softmax on non-last dimension

Every interception and fallback is recorded in the statistics tracker.

#### Mechanism 2: Module Patching (RMSNorm replacement)

`aten::rms_norm` doesn't exist as a stable aten op (it was added in PyTorch 2.4+). So we can't intercept it via TorchDispatchMode. Instead, we walk the model's module tree and replace any module whose class name ends with `RMSNorm`:

```python
for name, module in model.named_modules():
    if module.__class__.__name__.endswith("RMSNorm"):
        replace_with(_CustomRMSNormWrapper(module))
```

This catches:
- `LlamaRMSNorm` (LLaMA, TinyLlama)
- `Qwen2RMSNorm` (Qwen)
- `MistralRMSNorm` (Mistral)
- `GemmaRMSNorm` (Gemma)
- Any future model that follows the naming convention

The wrapper shares the original `weight` parameter (no copy), and delegates to `custom_ops.rms_norm`.

#### Mechanism 3: INT8 Quantization (nn.Linear replacement)

`quantize_hf_model()` walks the module tree and replaces `nn.Linear` with `_QuantizedLinear`:

```python
class _QuantizedLinear(nn.Module):
    def __init__(self, linear: nn.Linear):
        w = linear.weight.data.float()              # (out, in)
        scale = w.abs().amax(dim=1) / 127.0          # per-output-channel
        w_q = (w / scale.unsqueeze(1)).round().clamp(-128, 127).to(torch.int8)
        self.w_int8 = w_q.t().contiguous()            # (in, out) for our kernel
        self.scale = scale
        self.bias = linear.bias

    def forward(self, x):
        return torch.ops.custom_ops.quantized_matmul(x_2d, self.w_int8, self.scale) + bias
```

This bypasses the TorchDispatchMode entirely — the module itself calls `custom_ops.quantized_matmul` directly.

### 22.3 Statistics & Debugging

Every time an aten op is intercepted or falls back, the `_OverrideStats` class records it:

```python
from custom_ops_aten import get_override_stats, reset_override_stats

enable_custom_kernels()
model.generate(input_ids)

print(get_override_stats())
# ─── Custom Kernel Override Statistics ───
#   Intercepted (using custom kernels):
#     ✓ aten::mm                           ×1248
#     ✓ aten::silu                         ×66
#     ✓ aten::_softmax                     ×100
#   Fell back to PyTorch native:
#     → mm (dtype=torch.float16)           ×4
#   Total: 1414/1418 ops routed to custom kernels (99.7%)
# ────────────────────────────────────────────
```

Use `--verbose` or `verbose=True` to log every individual interception to the Python logger.

### 22.4 Activation Methods

| Method | Scope | Code Changes |
|---|---|---|
| `enable_custom_kernels()` / `disable_custom_kernels()` | Global (entire process) | 1 line |
| `with custom_kernel_mode():` | Block-scoped | Context manager |
| `CUSTOM_OPS_ATEN=1` env var | Process-wide | Zero lines |

The environment variable approach is ideal for testing: run any existing script with custom kernels without modifying it at all.

---

<a id="23-torchdispatchmode"></a>
## 23. TorchDispatchMode Deep Dive — How Python-Level Dispatch Interception Works

### 23.1 The Dispatch Stack

When you call `torch.matmul(A, B)`, PyTorch's dispatcher processes it through a stack of "modes":

```
torch.matmul(A, B)
  │
  ▼
TorchDispatchMode stack (Python)     ← We intercept here
  │
  ▼
Autograd dispatch key (C++)
  │
  ▼
Backend dispatch key (CPU/CUDA)      ← Our TORCH_LIBRARY_IMPL lives here
  │
  ▼
Actual kernel execution
```

`TorchDispatchMode` operates **above** the C++ dispatcher. When active, every aten function call passes through our Python `__torch_dispatch__` method first. We can:
1. **Redirect** it to a different op (what we do for mm → custom_ops.matmul)
2. **Modify** inputs/outputs
3. **Pass through** to the original op (what we do for unsupported cases)

### 23.2 Why Not Just Override aten C++ Kernels?

You *can* register implementations for `aten` ops at the C++ level:

```cpp
TORCH_LIBRARY_IMPL(aten, CUDA, m) {
    m.impl("mm", &my_custom_mm);    // replaces PyTorch's built-in mm
}
```

This is more performant (no Python overhead) but **more dangerous**:
- If your kernel has a bug, *every* matmul in the process is broken
- Harder to enable/disable at runtime
- Can break autograd if not handled correctly
- May conflict with PyTorch version updates

Our Python-level approach (`TorchDispatchMode`) is safer:
- Easy to enable/disable (`enable/disable_custom_kernels()`)
- Falls back gracefully
- Records statistics
- Can be scoped to specific code blocks

### 23.3 Performance Considerations

The Python dispatch overhead per op is ~5-50 microseconds. For a typical LLM inference with:
- ~286 kernel calls per forward pass (22-layer model)
- Each kernel taking 0.1-10 ms

The overhead is **< 0.5%** of total execution time. The Python dispatch cost is negligible compared to the kernel execution time.

For extreme performance sensitivity, you can:
1. Use the module-patching approach (no per-call overhead)
2. Register aten implementations in C++ (see §22.2 note above)
3. Use `torch.compile` to fuse the dispatch overhead away

---

<a id="24-scripts"></a>
## 24. End-to-End Inference, Fine-Tuning & Benchmarking Scripts

### 24.1 `run_inference.py` — Custom Model Pipeline

This script works with the explicit custom model (`custom_llama.py`). Every op call goes directly to your custom kernels.

**Mode 1: Inference**
```bash
python run_inference.py \
    --model TinyLlama/TinyLlama-1.1B-Chat-v1.0 \
    --prompt "Explain CUDA in 3 sentences:" \
    --max-tokens 100 \
    --temperature 0.7 \
    --top-k 50
```

What happens:
1. Downloads the model from HuggingFace (cached after first run)
2. Creates `CustomLlamaForCausalLM` with matching config
3. Loads weights via `load_hf_weights()` (transposes linear weights)
4. Precomputes RoPE cos/sin cache
5. Allocates KV caches
6. Prefills prompt → Decodes one token at a time
7. Reports tokens/second and which custom ops were used

**Mode 2: Fine-Tune → Deploy**
```bash
python run_inference.py \
    --model TinyLlama/TinyLlama-1.1B-Chat-v1.0 \
    --finetune \
    --prompt "What is attention?"
```

What happens:
1. Loads the stock HF model (with autograd, for training)
2. Freezes all parameters except last 2 layers + lm_head
3. Trains on a tiny built-in dataset (10 examples, 3 epochs)
4. Saves the fine-tuned model
5. Loads fine-tuned weights into `CustomLlamaForCausalLM`
6. Runs inference with custom kernels
7. Cleans up temporary files

This demonstrates the realistic production workflow: **train with autograd → deploy with custom kernels**.

**Mode 3: Benchmark**
```bash
python run_inference.py --benchmark
```

Micro-benchmarks each custom op with configurable dimensions (B=1, N=128, H=32, D=64). Reports average milliseconds per call.

### 24.2 `run_hf_model.py` — Stock HF Model Pipeline

This script works with **any** HuggingFace model using the transparent aten-override layer.

```bash
# Run Qwen with custom kernels — the Qwen model code is 100% unmodified
python run_hf_model.py --model Qwen/Qwen2-0.5B --prompt "What is deep learning?"
```

What happens:
1. Loads the stock HF model via `AutoModelForCausalLM.from_pretrained()` — no modifications
2. Calls `patch_hf_model(model)` — replaces RMSNorm modules
3. (Optional) Calls `quantize_hf_model(model)` — converts Linear to INT8
4. Calls `enable_custom_kernels()` — activates TorchDispatchMode
5. Runs `model.generate()` — all aten::mm/silu/softmax calls are intercepted
6. Prints interception statistics and a diagram of what was overridden

**Comparison mode:**
```bash
# With custom kernels
python run_hf_model.py --model Qwen/Qwen2-0.5B

# Without (native PyTorch)
python run_hf_model.py --model Qwen/Qwen2-0.5B --no-custom-kernels
```

### 24.3 Environment Variable Activation

For the ultimate zero-code-change experience:

```bash
CUSTOM_OPS_ATEN=1 python your_existing_script.py
```

When `custom_ops_aten.py` is imported and sees `CUSTOM_OPS_ATEN=1`, it automatically calls `enable_custom_kernels()`. Combine with `CUSTOM_OPS_VERBOSE=1` for per-op logging.

This works because `custom_ops_aten.py` is shipped as part of the wheel (`py_modules` in `setup.py`).

---

<a id="25-quick-reference"></a>
## 25. Quick Reference (Updated)

### "I Want To..."

| Goal | Recommended Approach |
|---|---|
| Run any HF model with my custom kernels | `enable_custom_kernels()` + `patch_hf_model()` (§22) |
| Build a full LLM on custom ops | Use `custom_llama.py` (§21) |
| Quantize any model to INT8 | `quantize_hf_model(model)` or `model.quantize_weights()` |
| Fine-tune then deploy with custom kernels | `python run_inference.py --finetune` (§24) |
| Benchmark my custom ops | `python run_inference.py --benchmark` |
| See which aten ops are being intercepted | `print(get_override_stats())` |
| Enable custom kernels without code changes | `CUSTOM_OPS_ATEN=1 python script.py` |
| Speed up my model without writing C++ | `torch.compile(model)` |
| Write a simple custom GPU kernel | Use **Triton** (Python-like) |
| Write a peak-performance GEMM variant | Use **CUTLASS** (C++ templates) |
| Add a new op to PyTorch's dispatcher | Use `TORCH_LIBRARY` + `TORCH_LIBRARY_IMPL` (§12) |

### All Custom Ops at a Glance

| Op | Where Used | CUDA | CPU |
|---|---|---|---|
| `vector_add` | Testing / utility | ✅ | ✅ |
| `vector_mul` | Testing / utility | ✅ | ✅ |
| `relu_forward` | Generic activation | ✅ | ✅ |
| `sigmoid_forward` | Generic activation | ✅ | ✅ |
| `scalar_mul` | Testing / utility | ✅ | ✅ |
| `matmul` | All linear projections | ✅ Tiled SM | ✅ OpenMP |
| `flash_attention` | Self-attention | ✅ Online softmax | ✅ |
| `rms_norm` | Pre-attention & pre-MLP norm | ✅ Tree reduction | ✅ OpenMP |
| `rope` | Q/K position encoding | ✅ | ✅ |
| `silu` | Standalone SiLU activation | ✅ | ✅ |
| `swiglu` | Fused MLP gating | ✅ | ✅ |
| `fused_softmax` | Token sampling, scores | ✅ 3-pass SM | ✅ OpenMP |
| `kv_cache_update` | Autoregressive decode | ✅ | ✅ |
| `quantized_matmul` | INT8 linear layers | ✅ Tiled SM | ✅ OpenMP |
| `moe_gate_topk` | MoE router: top-K expert selection | ✅ Fused dot+softmax+topK | ✅ OpenMP |
| `moe_expert_aggregate` | MoE weighted expert combination | ✅ 1 thread/(token,dim) | ✅ OpenMP |

### All Python Files at a Glance

| File | Purpose |
|---|---|
| `custom_llama.py` | Full LLaMA model — explicit custom op calls |
| `custom_mixtral.py` | Full Mixtral MoE model — all custom ops including MoE routing |
| `custom_ops_aten.py` | Transparent aten override layer (TorchDispatchMode + patching + quantization) |
| `run_inference.py` | Inference / fine-tune / benchmark with custom model |
| `run_hf_model.py` | Stock HF model with custom kernel overrides |
| `test_custom_ops.py` | Test suite for all 16 ops |

---

<a id="26-moe-model"></a>
## 26. Mixture of Experts — Sparse MoE Model on Custom Ops (`custom_mixtral.py`)

### 26.1 What Is Mixture of Experts?

Mixture of Experts (MoE) is a sparsely-activated architecture that scales model capacity **without proportionally scaling compute**. Instead of one MLP per transformer layer, an MoE model has E expert MLPs (e.g., 8) but only routes each token through the top-K (e.g., 2) experts.

**Key insight:** A Mixtral-8×7B model has 46.7B total parameters, but each token only activates ~13B parameters (2 out of 8 experts). This gives the quality of a larger dense model at the inference cost of a smaller one.

**Architecture comparison:**

| Aspect | Dense (LLaMA) | Sparse MoE (Mixtral) |
|---|---|---|
| MLP per layer | 1 | E = 8 expert MLPs |
| Active MLPs per token | 1 | K = 2 (router-selected) |
| Total parameters | H | ~E × H (but shared attention) |
| Active parameters/token | H | ~K × H_expert + attention |
| Extra components | — | Router gate matrix (H × E) |

### 26.2 The MoE Forward Pass (Step by Step)

Given token hidden states `x` of shape `(T, H)`:

**Step 1 — Route:** Compute which experts handle each token.
```python
# Gate logits: (T, H) @ (H, E) → (T, E)
# Then softmax → top-K selection → renormalise
expert_indices, expert_weights = torch.ops.custom_ops.moe_gate_topk(
    x, gate_weight, num_experts, top_k
)
# expert_indices: (T, K) int32  — which experts were selected
# expert_weights: (T, K) float  — how much weight each gets (sums to 1)
```

**Step 2 — Gather:** Group tokens by selected expert.
```python
for e in range(num_experts):
    # Find which (token, slot) pairs selected expert e
    mask = (expert_indices == e)  # (T, K) boolean
    token_ids = mask.any(dim=1).nonzero().squeeze()  # which tokens
    if len(token_ids) == 0:
        continue  # skip unused experts entirely
    x_e = x[token_ids]  # gather tokens for this expert
```

**Step 3 — Compute:** Run each selected expert's MLP.
```python
    # Each ExpertMLP: gate_proj → up_proj → SwiGLU → down_proj
    out_e = expert_mlps[e](x_e)  # uses matmul + swiglu custom ops
    expert_outputs[token_ids, e, :] = out_e
```

**Step 4 — Aggregate:** Combine expert outputs with gating weights.
```python
y = torch.ops.custom_ops.moe_expert_aggregate(
    expert_outputs, expert_weights, expert_indices
)
# y[t, d] = Σ_k w[t,k] × expert_outputs[t, selected_expert[t,k], d]
```

### 26.3 Model Components in `custom_mixtral.py`

| Class | Purpose | Custom Ops Used |
|---|---|---|
| `MixtralConfig` | Dataclass extending LlamaConfig with `num_experts`, `num_experts_per_tok` | — |
| `ExpertMLP` | Single expert: gate_proj, up_proj, down_proj (all `CustomLinear`) | `matmul`/`quantized_matmul`, `swiglu` |
| `SparseMoELayer` | Router + E experts + sparse dispatch + aggregation | `moe_gate_topk`, `moe_expert_aggregate` |
| `MixtralTransformerBlock` | Attention (reused from LLaMA) + MoE MLP | All attention ops + MoE ops |
| `CustomMixtralForCausalLM` | Full model with embedding, layers, lm_head | All 16 custom ops |

### 26.4 Configuration

```python
@dataclass
class MixtralConfig:
    vocab_size:              int   = 32000
    hidden_size:             int   = 4096
    intermediate_size:       int   = 14336
    num_hidden_layers:       int   = 32
    num_attention_heads:     int   = 32
    num_key_value_heads:     int   = 8
    num_experts:             int   = 8       # ← MoE-specific
    num_experts_per_tok:     int   = 2       # ← MoE-specific
    max_position_embeddings: int   = 32768
    rms_norm_eps:            float = 1e-5
    rope_theta:              float = 1000000.0
```

Convenience constructors:
- `MixtralConfig.from_hf(hf_config)` — Create from HuggingFace `AutoConfig`
- `MixtralConfig.tiny()` — Tiny config for unit testing (~1M params)
- `config.to_llama_config()` — Convert to `LlamaConfig` (reuses attention components)

### 26.5 HuggingFace Weight Mapping

Mixtral's HuggingFace state_dict uses different keys from LLaMA for the MoE layers:

```
HuggingFace Key                                          → Custom Model
────────────────────────────────────────────────────────────────────────
model.layers.{i}.block_sparse_moe.gate.weight             → layers[i].moe.gate_weight.T
   (stored as (E, H) in HF, we store as (H, E) — needs transpose)

model.layers.{i}.block_sparse_moe.experts.{e}.w1.weight   → layers[i].moe.experts[e].gate_proj
   (gate projection — "w1" maps to gate_proj)

model.layers.{i}.block_sparse_moe.experts.{e}.w2.weight   → layers[i].moe.experts[e].down_proj
   (down projection — "w2" maps to down_proj)

model.layers.{i}.block_sparse_moe.experts.{e}.w3.weight   → layers[i].moe.experts[e].up_proj
   (up projection — "w3" maps to up_proj)

model.layers.{i}.self_attn.*                              → (same as LLaMA)
model.layers.{i}.input_layernorm.*                        → (same as LLaMA)
model.layers.{i}.post_attention_layernorm.*                → (same as LLaMA)
```

> **Gotcha:** HuggingFace's `w1`/`w2`/`w3` naming is non-obvious: `w1` = gate, `w2` = down, `w3` = up.

### 26.6 Sparsity Analysis

Why MoE is efficient — a comparison for Mixtral-8×7B:

| Metric | Dense equivalent | Mixtral-8×7B |
|---|---|---|
| Total params | 46.7B | 46.7B |
| Active params/token | 46.7B | ~12.9B |
| Memory (FP32) | 187 GB | 187 GB (same — all weights loaded) |
| FLOPs/token (MLP) | 100% | ~25% (2/8 experts) |
| FLOPs/token (attention) | 100% | 100% (attention is shared) |

The key trade-off: MoE models use the **same memory** as a dense model of equal total size (all expert weights must be in memory), but they use **less compute per token** because only K of E experts run.

### 26.7 Usage Example

```python
import torch
import custom_ops_lib  # load the extension

from custom_mixtral import (
    CustomMixtralForCausalLM, MixtralConfig, load_hf_mixtral_weights
)

# --- Option 1: Tiny model for testing ---
config = MixtralConfig.tiny()  # ~1M params, 4 experts, top-2
model = CustomMixtralForCausalLM(config)
model.print_model_summary()

# --- Option 2: Load from HuggingFace ---
from transformers import AutoConfig
hf_config = AutoConfig.from_pretrained("mistralai/Mixtral-8x7B-v0.1")
config = MixtralConfig.from_hf(hf_config)
model = CustomMixtralForCausalLM(config)
model = load_hf_mixtral_weights(model, "mistralai/Mixtral-8x7B-v0.1")

# Move to GPU and generate
model = model.cuda()
input_ids = torch.tensor([[1, 15043, 29892, 825]], device="cuda")  # "Hello, world"
model.allocate_kv_caches(batch_size=1, device="cuda")
output = model.generate(input_ids, max_new_tokens=50)

# INT8 quantization works too
model.quantize_weights()
```

---

*This documentation accompanies the `simpleEndEndKernels` project.
See [README.md](README.md) for build instructions and quick-start guide.
See [KERNELS.md](KERNELS.md) for detailed math + implementation explanations of every CUDA kernel.*

---

## 27. Forge Runtime Suite — A From-Scratch Software Stack

This section describes our from-scratch implementation of a complete accelerator software stack.
Auto-detects NVIDIA GPUs (CUDA) and falls back to CPU-only execution.

### 27.1 Motivation — Why Build a Runtime?

Modern AI accelerators ship with a *software suite* — not just kernels.
Forge provides every layer from scratch:

| Layer | Forge Component |
|---|---|
| **Lazy execution** | `runtime/executor.py` — ops deferred, graph built on `mark_step()` |
| **Graph compiler** | `runtime/compiler.py` — fuse → sort → memory-plan → lower |
| **Op fusion** | `runtime/fusion.py` — 8 pattern-based fusions |
| **Memory management** | `runtime/memory_pool.py` — size-class caching |
| **Profiler** | `runtime/profiler.py` — CUDA events / wall-clock + Chrome trace |
| **Collective comms** | `runtime/distributed.py` — NCCL/Gloo wrappers (auto-detect) |
| **Mixed precision** | `runtime/mixed_precision.py` — FP16/BF16 + loss scaling |

### 27.2 Architecture Overview

```
User Python code
      │
      ▼
┌─────────────────────────────────────────────┐
│  forge.py  (ForgeEngine)                    │
│  ┌─────────────────────────────────────┐    │
│  │ prepare_model() → cast + optimise   │    │
│  │ enable()        → start lazy mode   │    │
│  │ mark_step()     → compile + execute │    │
│  └─────────────────────────────────────┘    │
└─────────────┬───────────────────────────────┘
              │
              ▼
┌─────────────────────────────┐
│ OpTracer (TorchDispatchMode)│  ← intercepts every aten / custom op
│  records ops + shapes into  │
│  Graph IR (DAG of Nodes)    │
└──────────┬──────────────────┘
           │  mark_step()
           ▼
┌─────────────────────────────┐    ┌─────────────────┐
│ GraphCompiler               │───▶│ FusionEngine     │
│  1. Fuse matching patterns  │    │ 8 built-in       │
│  2. Topological sort        │    │ patterns          │
│  3. Memory plan (reuse)     │    └─────────────────┘
│  4. Lower → KernelLaunch[]  │
└──────────┬──────────────────┘
           │
           ▼
┌─────────────────────────────┐
│ CompiledGraph.execute()     │    ┌──────────────────┐
│  runs fused + standard      │───▶│ CUDAMemoryPool   │
│  kernels in order           │    │ (caching alloc)  │
└──────────┬──────────────────┘    └──────────────────┘
           │
           ▼
┌─────────────────────────────┐
│ LRU Graph Cache             │  ← keyed by shape signature
│ (skip recompilation if      │
│  same shapes seen before)   │
└─────────────────────────────┘
```

### 27.3 Graph IR (Intermediate Representation)

The graph is a **directed acyclic graph (DAG)** with two entity types:

- **Value** — a tensor edge. Has `TensorMeta` (shape, dtype, device, stride). Connected to a
  producer Node and zero or more consumer Nodes.
- **Node** — an operation vertex. Has an `op` name (e.g. `aten::relu`), an `OpCategory`
  (ELEMENTWISE, REDUCTION, GEMM, FUSED, …), input/output Values, and params.

Key methods on `Graph`:
- `topological_sort()` — Kahn's algorithm, respects data dependencies
- `get_shape_signature()` — unique tuple encoding the graph's topology + shapes
- `validate()` — checks every input Value has a producer (or is a graph input)

### 27.4 Op Tracing (Capture)

`OpTracer` extends `torch.utils._python_dispatch.TorchDispatchMode`.
When active, every dispatched op is:

1. **Executed eagerly** (so the user gets a real Tensor back immediately)
2. **Recorded** into the Graph IR — the op name, input Values, output Value(s)
3. **Categorised** via a ~50-entry lookup table (`aten::mm` → GEMM, `aten::relu` → ELEMENTWISE, etc.)

External tensors (not produced by a traced op) are automatically promoted to **graph inputs**.

### 27.5 Fusion Engine

The fusion engine applies **pattern matching** on the topologically-sorted graph:

```
matmul → relu        ⟹  fused_linear_relu       (1 kernel instead of 2)
matmul → gelu        ⟹  fused_linear_gelu       (1 kernel instead of 2)
add → rms_norm       ⟹  fused_residual_rms_norm (avoids intermediate tensor)
matmul → silu        ⟹  fused_linear_silu
```

**Constraint:** a pattern only matches if all intermediate values are **single-consumer** —
otherwise the intermediate tensor is still needed and cannot be eliminated.

### 27.6 Graph Compiler

The compiler pipeline:

1. **Fusion** — apply all matching patterns
2. **Topological sort** — schedule ops respecting data dependencies
3. **Memory planning** — greedy lifetime analysis: when a Value's last consumer is scheduled,
   its buffer is freed to a reuse pool. New Values reuse freed buffers of matching size.
4. **Lowering** — each Node is mapped to a Python `callable` from the kernel registry
   (e.g. `torch.ops.custom_ops.fused_linear_relu`), producing a `KernelLaunch` object.

The result is a `CompiledGraph` with a list of `KernelLaunch` objects and a `BufferPlan`.

### 27.7 Lazy Executor & Graph Cache

`LazyExecutor` manages the **lazy → compile → execute** cycle:

- `enable()` — starts `OpTracer`, entering lazy mode
- `mark_step()` — extracts the graph, compiles it, caches by shape signature, resets tracer
- `disable()` — exits lazy mode

The graph cache is an **LRU** with configurable capacity (default 256).
When the same shape signature is seen again, the cached `CompiledGraph` is reused —
no recompilation needed — the "warm cache" pattern.

### 27.8 CUDA Memory Pool

`CUDAMemoryPool` implements a **size-class caching allocator**:

- Size classes: powers of 2 from 256 bytes to 512 MB
- `allocate(size)` — rounds up to the nearest class, checks the free list, falls back to `torch.empty`
- `free(tensor)` — returns tensor to the appropriate free list
- `defragment()` — releases all cached blocks back to CUDA
- Tracks stats: allocated/cached/peak bytes, alloc/free/reuse/cudamalloc counts, hit rate

### 27.9 Profiler

`RuntimeProfiler` provides:

- `measure(op_name)` context manager — times GPU kernels via CUDA events (or wall-clock on CPU)
- Per-op statistics: count, total/min/max/avg time, bytes in/out
- Memory snapshots at each step
- `export_chrome_trace(path)` — writes JSON for Chrome `about:tracing` / Perfetto

### 27.10 Distributed Training

- `NCCLCommunicator` — wraps `torch.distributed` for `all_reduce`, `all_gather`, `reduce_scatter`, `broadcast`
- `TensorParallelLinear` — column-parallel (split output) or row-parallel (split input + all-reduce)
- `PipelineStage` — wraps a module for pipeline parallelism with `send_activation` / `recv_activation`
- `GradientSynchronizer` — bucketed gradient all-reduce for DDP

### 27.11 Mixed Precision

- `PrecisionPolicy` — classifies ops: GEMM/attention → reduced precision, norms/softmax → FP32
- `DynamicLossScaler` — exponential growth/backoff of loss scale factor
- `MixedPrecisionEngine` — `cast_model()`, `autocast()`, `backward_step()` (scale→backward→unscale→clip→step)

### 27.12 Bridge API (`forge.py`)

```python
from forge import forge

model = forge.prepare_model(model, mixed_precision="fp16")

with forge.lazy_mode():
    out = model(x)
    forge.mark_step()

forge.profiler.summary()
```

The `ForgeEngine` is the single entry-point for all GPU acceleration.

---

*This documentation accompanies the `simpleEndEndKernels` project.
See [README.md](README.md) for build instructions and quick-start guide.
See [KERNELS.md](KERNELS.md) for detailed math + implementation explanations of every CUDA kernel.*
