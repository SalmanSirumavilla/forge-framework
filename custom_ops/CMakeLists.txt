# ──────────────────────────────────────────────────────────────
# CMakeLists.txt for custom_ops
#
# This file is copied into the PyTorch source tree at:
#   pytorch/aten/src/ATen/native/custom_ops/CMakeLists.txt
#
# It is included by the parent CMakeLists.txt so that the
# custom operator sources are compiled directly into
# libtorch_cpu  and  (optionally) libtorch_cuda.
#
# Behaviour:
#   USE_CUDA=ON  →  CPU + CUDA sources compiled
#   USE_CUDA=OFF →  CPU-only sources compiled
# ──────────────────────────────────────────────────────────────

cmake_minimum_required(VERSION 3.18 FATAL_ERROR)

# ── CPU sources (always compiled) ──
set(CUSTOM_OPS_CPU_SRCS
    ${CMAKE_CURRENT_SOURCE_DIR}/register_ops.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/cpp_kernels.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/gemm_cpu.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/flash_attention_cpu.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/rms_norm_cpu.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/rope_cpu.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/swiglu_cpu.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/fused_softmax_cpu.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/kv_cache_cpu.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/quantized_matmul_cpu.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/cpu_ops.cpp
)

# Enable OpenMP for the C++ kernels if the compiler supports it
find_package(OpenMP QUIET)
if(OpenMP_CXX_FOUND)
    message(STATUS "[custom_ops] OpenMP found — C++ kernels will be parallelised")
endif()

# Append CPU sources to the parent-scope variable
set(ATen_CPU_SRCS ${ATen_CPU_SRCS} ${CUSTOM_OPS_CPU_SRCS} PARENT_SCOPE)

# ── CUDA sources (only when USE_CUDA is enabled) ──
if(USE_CUDA)
    set(CUSTOM_OPS_CUDA_SRCS
        ${CMAKE_CURRENT_SOURCE_DIR}/cuda_kernels.cu
        ${CMAKE_CURRENT_SOURCE_DIR}/gemm_cuda.cu
        ${CMAKE_CURRENT_SOURCE_DIR}/flash_attention_cuda.cu
        ${CMAKE_CURRENT_SOURCE_DIR}/rms_norm_cuda.cu
        ${CMAKE_CURRENT_SOURCE_DIR}/rope_cuda.cu
        ${CMAKE_CURRENT_SOURCE_DIR}/swiglu_cuda.cu
        ${CMAKE_CURRENT_SOURCE_DIR}/fused_softmax_cuda.cu
        ${CMAKE_CURRENT_SOURCE_DIR}/kv_cache_cuda.cu
        ${CMAKE_CURRENT_SOURCE_DIR}/quantized_matmul_cuda.cu
    )
    set(ATen_CUDA_SRCS ${ATen_CUDA_SRCS} ${CUSTOM_OPS_CUDA_SRCS} PARENT_SCOPE)
    message(STATUS "[custom_ops] CUDA enabled — building CUDA kernels")
else()
    message(STATUS "[custom_ops] CUDA disabled — building CPU-only kernels")
endif()
