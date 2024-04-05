#!/usr/bin/env bash
# ======================================================================
# build_custom_pytorch.sh
# ======================================================================
# Clones PyTorch from source, injects the custom_ops into the source
# tree, patches the build system, and produces a .whl file that has
# the custom ops baked into the torch library itself.
#
# After installing the resulting wheel you can call:
#
#   import torch
#   torch.ops.custom_ops.vector_add(a, b)
#   torch.ops.custom_ops.matmul(A, B)
#   ...
#
# Prerequisites:
#   - cmake >= 3.18, ninja-build, g++ (C++17)
#   - Python 3.8+ with pip, setuptools, wheel, pyyaml, typing_extensions
#   - OPTIONAL: NVIDIA GPU + CUDA Toolkit (nvcc on PATH)
#     If nvcc is found → builds CUDA + C++ kernels
#     If nvcc is absent → builds C++-only (CPU) kernels
#
# Usage:
#   chmod +x build_custom_pytorch.sh
#   ./build_custom_pytorch.sh [PYTORCH_TAG]
#
#   PYTORCH_TAG defaults to v2.3.0.  Pass any valid git tag/branch.
# ======================================================================

set -euo pipefail

# ── Configuration ────────────────────────────────────────────────────
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CUSTOM_OPS_SRC="${SCRIPT_DIR}/custom_ops"
PYTORCH_TAG="${1:-v2.3.0}"
BUILD_DIR="${SCRIPT_DIR}/pytorch_build"
PYTORCH_DIR="${BUILD_DIR}/pytorch"

echo "============================================================"
echo "  Custom PyTorch Build"
echo "  PyTorch tag : ${PYTORCH_TAG}"
echo "  Custom ops  : ${CUSTOM_OPS_SRC}"
echo "  Build dir   : ${BUILD_DIR}"
echo "============================================================"

# ── Step 0: Verify prerequisites ────────────────────────────────────
echo ""
echo "[0/7] Checking prerequisites ..."
command -v cmake  >/dev/null 2>&1 || { echo "ERROR: cmake not found."; exit 1; }
command -v g++    >/dev/null 2>&1 || { echo "ERROR: g++ not found."; exit 1; }
command -v python >/dev/null 2>&1 || { echo "ERROR: python not found."; exit 1; }

# Detect CUDA – optional
HAS_CUDA=0
if command -v nvcc >/dev/null 2>&1; then
    HAS_CUDA=1
    nvcc --version | head -1
    echo "  ✓ CUDA detected → will build CUDA + C++ kernels"
else
    echo "  ⚠ nvcc NOT found → will build C++-only (CPU) kernels"
fi

python --version
echo "  ✓ Core prerequisites found"

# ── Step 1: Clone PyTorch ────────────────────────────────────────────
echo ""
echo "[1/7] Cloning PyTorch (${PYTORCH_TAG}) ..."
mkdir -p "${BUILD_DIR}"

if [ ! -d "${PYTORCH_DIR}/.git" ]; then
    git clone --recurse-submodules --depth 1 --branch "${PYTORCH_TAG}" \
        https://github.com/pytorch/pytorch.git "${PYTORCH_DIR}"
else
    echo "  → PyTorch repo already exists, skipping clone."
fi

# ── Step 2: Install Python build dependencies ───────────────────────
echo ""
echo "[2/7] Installing Python build dependencies ..."
pip install --quiet cmake ninja pyyaml typing_extensions setuptools wheel

# ── Step 3: Copy custom ops into PyTorch source tree ─────────────────
echo ""
echo "[3/7] Injecting custom ops into PyTorch source tree ..."
DEST_DIR="${PYTORCH_DIR}/aten/src/ATen/native/custom_ops"
mkdir -p "${DEST_DIR}"

# Always copy CPU sources
cp -v "${CUSTOM_OPS_SRC}/register_ops.cpp"   "${DEST_DIR}/"
cp -v "${CUSTOM_OPS_SRC}/cpp_kernels.h"      "${DEST_DIR}/"
cp -v "${CUSTOM_OPS_SRC}/cpp_kernels.cpp"    "${DEST_DIR}/"
cp -v "${CUSTOM_OPS_SRC}/cpu_ops.cpp"         "${DEST_DIR}/"
cp -v "${CUSTOM_OPS_SRC}/CMakeLists.txt"      "${DEST_DIR}/"

# Conditionally copy CUDA sources
if [ "${HAS_CUDA}" -eq 1 ]; then
    cp -v "${CUSTOM_OPS_SRC}/cuda_kernels.cu"  "${DEST_DIR}/"
fi

echo "  ✓ Custom ops copied to ${DEST_DIR}"

# ── Step 4: Patch PyTorch's CMakeLists to include custom_ops ─────────
echo ""
echo "[4/7] Patching PyTorch CMake build ..."

# --- 4a. Patch aten/src/ATen/CMakeLists.txt to add_subdirectory ---
ATEN_CMAKE="${PYTORCH_DIR}/aten/src/ATen/CMakeLists.txt"

MARKER="# === CUSTOM_OPS INJECTION ==="
if ! grep -q "${MARKER}" "${ATEN_CMAKE}"; then
    # Find the right place to insert — after the native/ sources are collected.
    # We append at the end of the file before the final target definitions.
    cat >> "${ATEN_CMAKE}" <<'PATCH'

# === CUSTOM_OPS INJECTION ===
# Include custom operator sources (register_ops, cpu_ops, cuda_kernels)
add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/native/custom_ops)
PATCH
    echo "  ✓ Patched ${ATEN_CMAKE}"
else
    echo "  → Already patched, skipping."
fi

# --- 4b. Make sure the custom .cu / .cpp files are in the right globbed lists ---
# PyTorch's native/ CMake collects sources via file(GLOB ...).
# Our CMakeLists.txt appends to ATen_CPU_SRCS / ATen_CUDA_SRCS which
# may or may not propagate depending on the PyTorch version.
#
# As a belt-and-suspenders approach we also directly add them to the
# existing glob lists used in caffe2/CMakeLists.txt.
CAFFE2_CMAKE="${PYTORCH_DIR}/caffe2/CMakeLists.txt"
CAFFE2_MARKER="# === CUSTOM_OPS CAFFE2 INJECTION ==="
if ! grep -q "${CAFFE2_MARKER}" "${CAFFE2_CMAKE}"; then
    if [ "${HAS_CUDA}" -eq 1 ]; then
        cat >> "${CAFFE2_CMAKE}" <<'PATCH'

# === CUSTOM_OPS CAFFE2 INJECTION ===
# Directly add custom op sources so they are compiled into libtorch.
list(APPEND Caffe2_CPU_SRCS
    ${CMAKE_SOURCE_DIR}/aten/src/ATen/native/custom_ops/register_ops.cpp
    ${CMAKE_SOURCE_DIR}/aten/src/ATen/native/custom_ops/cpp_kernels.cpp
    ${CMAKE_SOURCE_DIR}/aten/src/ATen/native/custom_ops/cpu_ops.cpp
)
list(APPEND Caffe2_GPU_SRCS
    ${CMAKE_SOURCE_DIR}/aten/src/ATen/native/custom_ops/cuda_kernels.cu
)
PATCH
    else
        cat >> "${CAFFE2_CMAKE}" <<'PATCH'

# === CUSTOM_OPS CAFFE2 INJECTION ===
# CPU-only build: add custom op sources to libtorch_cpu.
list(APPEND Caffe2_CPU_SRCS
    ${CMAKE_SOURCE_DIR}/aten/src/ATen/native/custom_ops/register_ops.cpp
    ${CMAKE_SOURCE_DIR}/aten/src/ATen/native/custom_ops/cpp_kernels.cpp
    ${CMAKE_SOURCE_DIR}/aten/src/ATen/native/custom_ops/cpu_ops.cpp
)
PATCH
    fi
    echo "  ✓ Patched ${CAFFE2_CMAKE}"
else
    echo "  → Already patched, skipping."
fi

# ── Step 5: Build PyTorch ────────────────────────────────────────────
echo ""
echo "[5/7] Building PyTorch from source (this will take a while) ..."
cd "${PYTORCH_DIR}"

# Standard PyTorch build env vars
if [ "${HAS_CUDA}" -eq 1 ]; then
    export USE_CUDA=1
    export USE_CUDNN=1
    echo "  → CUDA build (USE_CUDA=1)"
else
    export USE_CUDA=0
    export USE_CUDNN=0
    echo "  → CPU-only build (USE_CUDA=0)"
fi
export USE_MKLDNN=1
export BUILD_TEST=0
export MAX_JOBS=$(( $(nproc) > 8 ? 8 : $(nproc) ))   # cap at 8 to avoid OOM

python setup.py bdist_wheel

echo "  ✓ Build complete."

# ── Step 6: Install the wheel ────────────────────────────────────────
echo ""
echo "[6/7] Installing the custom PyTorch wheel ..."
WHEEL_FILE=$(ls "${PYTORCH_DIR}/dist/"torch-*.whl | head -1)
pip install --force-reinstall "${WHEEL_FILE}"

# ── Step 7: Print summary ────────────────────────────────────────────
echo ""
if [ "${HAS_CUDA}" -eq 1 ]; then
    VERIFY_CMD='python -c "import torch; print(torch.ops.custom_ops.vector_add(torch.ones(4, device=\"cuda\"), torch.ones(4, device=\"cuda\")))"'
else
    VERIFY_CMD='python -c "import torch; print(torch.ops.custom_ops.vector_add(torch.ones(4), torch.ones(4)))"'
fi

echo "============================================================"
echo "  SUCCESS – Custom PyTorch installed!"
echo "  Wheel: ${WHEEL_FILE}"
if [ "${HAS_CUDA}" -eq 1 ]; then
    echo "  Backend: CUDA + C++ CPU kernels"
else
    echo "  Backend: C++ CPU kernels only"
fi
echo ""
echo "  Verify with:"
echo "    ${VERIFY_CMD}"
echo "============================================================"
