"""
setup.py  (standalone extension build — CUDA or CPU-only)
─────────────────────────────────────────────────────────
Detects whether a CUDA-capable toolchain (nvcc) is available.

  • CUDA found  →  builds with CUDAExtension (CUDA + CPU kernels)
  • CUDA absent →  builds with CppExtension  (CPU-only kernels)

After installation the ops are available as:

    import torch
    import custom_ops_lib          # ← triggers registration
    torch.ops.custom_ops.vector_add(a, b)

For the "baked into PyTorch wheel" approach, use  build_custom_pytorch.sh.
"""

import os
import subprocess
from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension, CppExtension

this_dir = os.path.dirname(os.path.abspath(__file__))
ops_dir = os.path.join(this_dir, "custom_ops")


def cuda_is_available() -> bool:
    """Return True if nvcc is on PATH and runnable."""
    try:
        subprocess.check_output(["nvcc", "--version"], stderr=subprocess.STDOUT)
        return True
    except (FileNotFoundError, subprocess.CalledProcessError):
        return False


def supports_openmp() -> bool:
    """Check if the current C++ compiler supports OpenMP flags."""
    import sys
    cmd = ["clang++", "-fopenmp", "-x", "c++", "-", "-o", "/dev/null"]
    try:
        proc = subprocess.run(cmd, input=b"int main() { return 0; }", check=True, text=False, capture_output=True)
        return True
    except Exception:
        return False


OPENMP_AVAILABLE = supports_openmp()

if OPENMP_AVAILABLE:
    print("[INFO] OpenMP support detected: building with OpenMP flags.")
else:
    print("[WARN] OpenMP is not available. Building without OpenMP flags.")

OPENMP_CXX_FLAGS = ["-fopenmp"] if OPENMP_AVAILABLE else []
OPENMP_LINK_FLAGS = ["-lgomp"] if OPENMP_AVAILABLE else []
if OPENMP_AVAILABLE and os.name == "posix" and "darwin" in os.sys.platform:
    OPENMP_LINK_FLAGS = ["-lomp"]


# ── Source files common to BOTH builds ────────────────────────────
cpu_sources = [
    os.path.join(ops_dir, "register_ops.cpp"),
    os.path.join(ops_dir, "cpp_kernels.cpp"),
    os.path.join(ops_dir, "gemm_cpu.cpp"),
    os.path.join(ops_dir, "flash_attention_cpu.cpp"),
    os.path.join(ops_dir, "rms_norm_cpu.cpp"),
    os.path.join(ops_dir, "rope_cpu.cpp"),
    os.path.join(ops_dir, "swiglu_cpu.cpp"),
    os.path.join(ops_dir, "fused_softmax_cpu.cpp"),
    os.path.join(ops_dir, "kv_cache_cpu.cpp"),
    os.path.join(ops_dir, "quantized_matmul_cpu.cpp"),
    os.path.join(ops_dir, "moe_cpu.cpp"),
    os.path.join(ops_dir, "fused_ops_cpu.cpp"),
    os.path.join(ops_dir, "cpu_ops.cpp"),
]

# ── Choose extension type based on CUDA availability ──────────────
HAS_CUDA = cuda_is_available()

if HAS_CUDA:
    print("=" * 55)
    print("  CUDA detected → building with CUDAExtension")
    print("  (both CUDA and C++ CPU kernels will be compiled)")
    print("=" * 55)
    ext = CUDAExtension(
        name="custom_ops_lib",
        sources=cpu_sources + [
            os.path.join(ops_dir, "cuda_kernels.cu"),
            os.path.join(ops_dir, "gemm_cuda.cu"),
            os.path.join(ops_dir, "flash_attention_cuda.cu"),
            os.path.join(ops_dir, "rms_norm_cuda.cu"),
            os.path.join(ops_dir, "rope_cuda.cu"),
            os.path.join(ops_dir, "swiglu_cuda.cu"),
            os.path.join(ops_dir, "fused_softmax_cuda.cu"),
            os.path.join(ops_dir, "kv_cache_cuda.cu"),
            os.path.join(ops_dir, "quantized_matmul_cuda.cu"),
            os.path.join(ops_dir, "moe_cuda.cu"),
            os.path.join(ops_dir, "fused_ops_cuda.cu"),
        ],
        extra_compile_args={
            "cxx": ["-O2", "-std=c++17"] + OPENMP_CXX_FLAGS,
            "nvcc": ["-O2", "--use_fast_math"],
        },
        extra_link_args=OPENMP_LINK_FLAGS,
    )
else:
    print("=" * 55)
    print("  CUDA NOT detected → building CPU-only with CppExtension")
    print("  (C++ kernels with OpenMP parallelism if available)")
    print("=" * 55)
    ext = CppExtension(
        name="custom_ops_lib",
        sources=cpu_sources,
        extra_compile_args=["-O2", "-std=c++17"] + OPENMP_CXX_FLAGS,
        extra_link_args=OPENMP_LINK_FLAGS,
    )

setup(
    name="custom_ops_lib",
    version="1.3.0",
    author="Custom Kernel Developer",
    description=(
        "Custom CUDA+C++ ops registered in PyTorch's dispatcher. "
        "Builds CUDA kernels when nvcc is available, otherwise C++-only. "
        "Includes transparent aten-override layer for stock HF models. "
        "GPU Runtime Suite: lazy execution, graph compiler, op fusion, "
        "memory pool, profiler, distributed, mixed-precision."
    ),

    ext_modules=[ext],

    # Pure-Python packages (directory with __init__.py)
    packages=["runtime"],

    # Include Python modules so they ship with the wheel
    py_modules=[
        "custom_ops_aten",   # aten override layer (TorchDispatchMode)
        "custom_llama",      # custom LLaMA model using all ops
        "custom_mixtral",    # custom Mixtral MoE model using all ops
        "forge",          # Forge GPU runtime bridge API
    ],

    cmdclass={"build_ext": BuildExtension},
    python_requires=">=3.8",
    install_requires=["torch"],
    extras_require={
        "hf": ["transformers", "datasets", "accelerate"],
    },
)
