/*
 * gemm_cpu.h
 * ──────────
 * Header for the hand-written C++ GEMM (matrix multiply) kernel.
 *
 * Pure C++ (no ATen, no CUDA) — cache-friendly tiled loops over raw
 * float* buffers, parallelised with OpenMP.
 */

#pragma once

namespace custom_ops {
namespace cpu {

//   C = A @ B,  A is (M×K), B is (K×N), C is (M×N)
void matmul(const float* A, const float* B, float* C, int M, int N, int K);

}  // namespace cpu
}  // namespace custom_ops
