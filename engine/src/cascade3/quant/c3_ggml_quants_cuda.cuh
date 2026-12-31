// engine/src/cascade3/quant/c3_ggml_quants_cuda.cuh - CUDA GEMV, batched decode GEMV, and
// BF16 prefill dequant kernels for GGML Q2_0 (type 42, QK=64, 18 B/block) and GGML IQ4_NL
// (type 20, QK=32, 18 B/block).
//
// Exact single-header CUDA shape matching c3_q4g32_cuda.cuh: define
// C3_GGML_QUANTS_CUDA_IMPLEMENTATION in exactly one .cu TU (c3_gpu_engine.cu).
#pragma once

#include "c3_ggml_quants.hpp"
#include "c3_q4g32_cuda.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace strata::cascade3::quant {

// ---- Host launcher declarations ----

cudaError_t c3_ggml_q2_0_cuda_gemv(const uint8_t* __restrict__ d_packed,
                                   const float* __restrict__ d_x, float* __restrict__ d_out,
                                   int cols, int n_rows, cudaStream_t stream);

cudaError_t c3_ggml_q2_0_cuda_gemv_batched(C3Q4BatchedPtrs ptrs,
                                           const float* __restrict__ d_x_base, size_t x_stride,
                                           float* __restrict__ d_out_base, size_t out_stride,
                                           int cols, int n_rows, int n_hits, bool apply_relu2,
                                           cudaStream_t stream);

cudaError_t c3_ggml_q2_0_cuda_dequant_bf16(const uint8_t* __restrict__ d_packed,
                                           __nv_bfloat16* __restrict__ d_out, int cols,
                                           int n_rows, cudaStream_t stream);

cudaError_t c3_ggml_iq4_nl_cuda_gemv(const uint8_t* __restrict__ d_packed,
                                     const float* __restrict__ d_x, float* __restrict__ d_out,
                                     int cols, int n_rows, cudaStream_t stream);

cudaError_t c3_ggml_iq4_nl_cuda_gemv_batched(C3Q4BatchedPtrs ptrs,
                                             const float* __restrict__ d_x_base, size_t x_stride,
                                             float* __restrict__ d_out_base, size_t out_stride,
                                             int cols, int n_rows, int n_hits, bool apply_relu2,
                                             cudaStream_t stream);

cudaError_t c3_ggml_iq4_nl_cuda_dequant_bf16(const uint8_t* __restrict__ d_packed,
                                             __nv_bfloat16* __restrict__ d_out, int cols,
                                             int n_rows, cudaStream_t stream);

cudaError_t c3_ggml_q8_0_cuda_gemv(const uint8_t* __restrict__ d_packed,
                                   const float* __restrict__ d_x, float* __restrict__ d_out,
                                   int cols, int n_rows, cudaStream_t stream);

// Batched small-B (1..8) Q8_0 GEMM: reads each 34B block ONCE across all B rows (7x-8x
// faster for DFlash2 spec_draft / spec_verify lm_head!).
cudaError_t c3_ggml_q8_0_cuda_gemm_small(const uint8_t* __restrict__ d_packed,
                                         const float* __restrict__ d_x, float* __restrict__ d_out,
                                         int cols, int n_rows, int B, cudaStream_t stream);

#ifdef C3_GGML_QUANTS_CUDA_IMPLEMENTATION

__device__ __constant__ int8_t kC3DevIq4nlValues[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113,
};

// ---- Q2_0 device dot (1 warp = 32 lanes per row, 2 weights per lane per 64-weight block) ----
// Each block is 18 bytes: [0..1] FP16 scale d, [2..17] 16 bytes of 4x 2-bit codes.
// Lane l (0..31) handles columns (64*b + 2*l) and (64*b + 2*l + 1), both inside byte qs[l >> 1].
__device__ __forceinline__ float c3_ggml_q2_0_dot_row_warp(const uint8_t* __restrict__ row_base,
                                                           const float* __restrict__ x,
                                                           int cols, int lane) {
    const int nb = cols / kC3GgmlQ2_0GroupSize;
    const int byte_idx = lane >> 1;          // 0..15
    const int base_shift = (lane & 1) * 4;   // even lane -> bits [3:0], odd lane -> bits [7:4]
    const bool aligned_f2 = (reinterpret_cast<uintptr_t>(x) & 7u) == 0;
    float acc = 0.0f;

#pragma unroll 4
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = row_base + static_cast<size_t>(b) * kC3GgmlQ2_0GroupBytes;
        const uint16_t bits = __ldg(reinterpret_cast<const uint16_t*>(blk));
        const float d = __half2float(__ushort_as_half(bits));

        const uint8_t packed = __ldg(blk + 2 + byte_idx);
        const int q0 = static_cast<int>((packed >> base_shift) & 0x03u) - 1;
        const int q1 = static_cast<int>((packed >> (base_shift + 2)) & 0x03u) - 1;

        const int col0 = b * kC3GgmlQ2_0GroupSize + (lane << 1);
        float x0, x1;
        if (aligned_f2) {
            const float2 xf = __ldg(reinterpret_cast<const float2*>(x + col0));
            x0 = xf.x;
            x1 = xf.y;
        } else {
            x0 = __ldg(x + col0);
            x1 = __ldg(x + col0 + 1);
        }

        acc = fmaf(static_cast<float>(q0) * d, x0, acc);
        acc = fmaf(static_cast<float>(q1) * d, x1, acc);
    }

    for (int offset = 16; offset > 0; offset >>= 1) {
        acc += __shfl_down_sync(0xFFFFFFFFu, acc, offset);
    }
    return acc;
}

// ---- IQ4_NL device dot (1 warp = 32 lanes per row, 1 weight per lane per 32-weight block) ----
// Uses 1-cycle warp-register __shfl_sync LUT instead of __constant__ indexed lookup (which
// serializes up to 16x per warp on diverse indices!).
__device__ __forceinline__ float c3_ggml_iq4_nl_dot_row_warp(const uint8_t* __restrict__ row_base,
                                                             const float* __restrict__ x,
                                                             int cols, int lane) {
    const int nb = cols / kC3GgmlIQ4NLGroupSize;
    const int byte_idx = lane & 15;
    const int shift = (lane >= 16) ? 4 : 0;
    const int lut_reg = (lane < 16) ? static_cast<int>(kC3DevIq4nlValues[lane]) : 0;
    float acc = 0.0f;

#pragma unroll 4
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = row_base + static_cast<size_t>(b) * kC3GgmlIQ4NLGroupBytes;
        const uint16_t bits = __ldg(reinterpret_cast<const uint16_t*>(blk));
        const float d = __half2float(__ushort_as_half(bits));

        const uint8_t packed = __ldg(blk + 2 + byte_idx);
        const int idx = static_cast<int>((packed >> shift) & 0x0Fu);
        const int q = __shfl_sync(0xFFFFFFFFu, lut_reg, idx);
        const float xv = __ldg(x + b * kC3GgmlIQ4NLGroupSize + lane);
        acc = fmaf(static_cast<float>(q) * d, xv, acc);
    }

    for (int offset = 16; offset > 0; offset >>= 1) {
        acc += __shfl_down_sync(0xFFFFFFFFu, acc, offset);
    }
    return acc;
}

__global__ void c3_ggml_q2_0_gemv_kernel(const uint8_t* __restrict__ packed,
                                         const float* __restrict__ x, float* __restrict__ out,
                                         int cols, int n_rows) {
    const int warp_in_block = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * (blockDim.x >> 5) + warp_in_block;
    if (row >= n_rows) return;
    const size_t rb = static_cast<size_t>(cols / kC3GgmlQ2_0GroupSize) * kC3GgmlQ2_0GroupBytes;
    const float sum = c3_ggml_q2_0_dot_row_warp(packed + static_cast<size_t>(row) * rb, x, cols, lane);
    if (lane == 0) out[row] = sum;
}

__global__ void c3_ggml_q2_0_batched_gemv_kernel(C3Q4BatchedPtrs ptrs,
                                                 const float* __restrict__ x_base, size_t x_stride,
                                                 float* __restrict__ out_base, size_t out_stride,
                                                 int cols, int n_rows, int n_hits,
                                                 bool apply_relu2) {
    const int hit = blockIdx.y;
    if (hit >= n_hits) return;
    const int warp_in_block = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * (blockDim.x >> 5) + warp_in_block;
    if (row >= n_rows) return;
    const size_t rb = static_cast<size_t>(cols / kC3GgmlQ2_0GroupSize) * kC3GgmlQ2_0GroupBytes;
    const float* x = x_base + static_cast<size_t>(hit) * x_stride;
    float sum = c3_ggml_q2_0_dot_row_warp(ptrs.ptr[hit] + static_cast<size_t>(row) * rb, x, cols, lane);
    if (lane == 0) {
        if (apply_relu2) sum = (sum > 0.0f) ? (sum * sum) : 0.0f;
        out_base[static_cast<size_t>(ptrs.row_idx[hit]) * out_stride + row] = sum;
    }
}

__global__ void c3_ggml_q2_0_dequant_bf16_kernel(const uint8_t* __restrict__ packed,
                                                 __nv_bfloat16* __restrict__ out,
                                                 int cols, int n_rows) {
    const int n_blocks_row = cols / kC3GgmlQ2_0GroupSize;
    const int total_blocks = n_rows * n_blocks_row;
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    // 1 thread per 4 elements (1 byte of qs) -> 16 threads per 64-element block
    const int total_bytes = total_blocks * 16;
    if (tid >= total_bytes) return;
    const int blk_idx = tid >> 4;
    const int byte_in_blk = tid & 15;
    const int row = blk_idx / n_blocks_row;
    const int b = blk_idx - row * n_blocks_row;
    const uint8_t* blk = packed + static_cast<size_t>(blk_idx) * kC3GgmlQ2_0GroupBytes;
    const uint16_t d_bits = static_cast<uint16_t>(__ldg(blk)) |
                            (static_cast<uint16_t>(__ldg(blk + 1)) << 8);
    const float d = __half2float(__ushort_as_half(d_bits));
    const uint8_t p = __ldg(blk + 2 + byte_in_blk);
    __nv_bfloat16* dst = out + static_cast<size_t>(row) * cols + b * kC3GgmlQ2_0GroupSize + (byte_in_blk << 2);
    dst[0] = __float2bfloat16(static_cast<float>(static_cast<int>((p >> 0) & 3u) - 1) * d);
    dst[1] = __float2bfloat16(static_cast<float>(static_cast<int>((p >> 2) & 3u) - 1) * d);
    dst[2] = __float2bfloat16(static_cast<float>(static_cast<int>((p >> 4) & 3u) - 1) * d);
    dst[3] = __float2bfloat16(static_cast<float>(static_cast<int>((p >> 6) & 3u) - 1) * d);
}

__global__ void c3_ggml_iq4_nl_gemv_kernel(const uint8_t* __restrict__ packed,
                                           const float* __restrict__ x, float* __restrict__ out,
                                           int cols, int n_rows) {
    const int warp_in_block = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * (blockDim.x >> 5) + warp_in_block;
    if (row >= n_rows) return;
    const size_t rb = static_cast<size_t>(cols / kC3GgmlIQ4NLGroupSize) * kC3GgmlIQ4NLGroupBytes;
    const float sum = c3_ggml_iq4_nl_dot_row_warp(packed + static_cast<size_t>(row) * rb, x, cols, lane);
    if (lane == 0) out[row] = sum;
}

__global__ void c3_ggml_iq4_nl_batched_gemv_kernel(C3Q4BatchedPtrs ptrs,
                                                   const float* __restrict__ x_base, size_t x_stride,
                                                   float* __restrict__ out_base, size_t out_stride,
                                                   int cols, int n_rows, int n_hits,
                                                   bool apply_relu2) {
    const int hit = blockIdx.y;
    if (hit >= n_hits) return;
    const int warp_in_block = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * (blockDim.x >> 5) + warp_in_block;
    if (row >= n_rows) return;
    const size_t rb = static_cast<size_t>(cols / kC3GgmlIQ4NLGroupSize) * kC3GgmlIQ4NLGroupBytes;
    const float* x = x_base + static_cast<size_t>(hit) * x_stride;
    float sum = c3_ggml_iq4_nl_dot_row_warp(ptrs.ptr[hit] + static_cast<size_t>(row) * rb, x, cols, lane);
    if (lane == 0) {
        if (apply_relu2) sum = (sum > 0.0f) ? (sum * sum) : 0.0f;
        out_base[static_cast<size_t>(ptrs.row_idx[hit]) * out_stride + row] = sum;
    }
}

__global__ void c3_ggml_iq4_nl_dequant_bf16_kernel(const uint8_t* __restrict__ packed,
                                                   __nv_bfloat16* __restrict__ out,
                                                   int cols, int n_rows) {
    const int n_blocks_row = cols / kC3GgmlIQ4NLGroupSize;
    const int total_bytes = n_rows * n_blocks_row * 16;
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= total_bytes) return;
    const int blk_idx = tid >> 4;
    const int j = tid & 15;
    const int row = blk_idx / n_blocks_row;
    const int b = blk_idx - row * n_blocks_row;
    const uint8_t* blk = packed + static_cast<size_t>(blk_idx) * kC3GgmlIQ4NLGroupBytes;
    const uint16_t d_bits = static_cast<uint16_t>(__ldg(blk)) |
                            (static_cast<uint16_t>(__ldg(blk + 1)) << 8);
    const float d = __half2float(__ushort_as_half(d_bits));
    const uint8_t p = __ldg(blk + 2 + j);
    const int lane = threadIdx.x & 31;
    const float lut_reg = (lane < 16) ? static_cast<float>(kC3DevIq4nlValues[lane]) : 0.0f;
    const float w0 = __shfl_sync(0xFFFFFFFFu, lut_reg, static_cast<int>(p & 0x0Fu)) * d;
    const float w1 = __shfl_sync(0xFFFFFFFFu, lut_reg, static_cast<int>(p >> 4)) * d;
    __nv_bfloat16* dst = out + static_cast<size_t>(row) * cols + b * kC3GgmlIQ4NLGroupSize;
    dst[j]      = __float2bfloat16(w0);
    dst[j + 16] = __float2bfloat16(w1);
}

// ---- Host launcher definitions ----

cudaError_t c3_ggml_q2_0_cuda_gemv(const uint8_t* __restrict__ d_packed,
                                   const float* __restrict__ d_x, float* __restrict__ d_out,
                                   int cols, int n_rows, cudaStream_t stream) {
    if (!d_packed || !d_x || !d_out || n_rows <= 0 || !c3_ggml_q2_0_cols_ok(cols))
        return cudaErrorInvalidValue;
    const int blocks = (n_rows + 3) / 4;
    c3_ggml_q2_0_gemv_kernel<<<blocks, 128, 0, stream>>>(d_packed, d_x, d_out, cols, n_rows);
    return cudaGetLastError();
}

cudaError_t c3_ggml_q2_0_cuda_gemv_batched(C3Q4BatchedPtrs ptrs,
                                           const float* __restrict__ d_x_base, size_t x_stride,
                                           float* __restrict__ d_out_base, size_t out_stride,
                                           int cols, int n_rows, int n_hits, bool apply_relu2,
                                           cudaStream_t stream) {
    if (!d_x_base || !d_out_base || n_rows <= 0 || n_hits <= 0 || n_hits > kC3Q4BatchMax ||
        !c3_ggml_q2_0_cols_ok(cols))
        return cudaErrorInvalidValue;
    for (int h = 0; h < n_hits; ++h)
        if (!ptrs.ptr[h]) return cudaErrorInvalidValue;
    const dim3 grid((n_rows + 3) / 4, n_hits, 1);
    c3_ggml_q2_0_batched_gemv_kernel<<<grid, 128, 0, stream>>>(
        ptrs, d_x_base, x_stride, d_out_base, out_stride, cols, n_rows, n_hits, apply_relu2);
    return cudaGetLastError();
}

cudaError_t c3_ggml_q2_0_cuda_dequant_bf16(const uint8_t* __restrict__ d_packed,
                                           __nv_bfloat16* __restrict__ d_out, int cols,
                                           int n_rows, cudaStream_t stream) {
    if (!d_packed || !d_out || n_rows <= 0 || !c3_ggml_q2_0_cols_ok(cols))
        return cudaErrorInvalidValue;
    const int total_bytes = n_rows * (cols / kC3GgmlQ2_0GroupSize) * 16;
    const int blocks = (total_bytes + 255) / 256;
    c3_ggml_q2_0_dequant_bf16_kernel<<<blocks, 256, 0, stream>>>(d_packed, d_out, cols, n_rows);
    return cudaGetLastError();
}

cudaError_t c3_ggml_iq4_nl_cuda_gemv(const uint8_t* __restrict__ d_packed,
                                     const float* __restrict__ d_x, float* __restrict__ d_out,
                                     int cols, int n_rows, cudaStream_t stream) {
    if (!d_packed || !d_x || !d_out || n_rows <= 0 || !c3_ggml_iq4_nl_cols_ok(cols))
        return cudaErrorInvalidValue;
    const int blocks = (n_rows + 3) / 4;
    c3_ggml_iq4_nl_gemv_kernel<<<blocks, 128, 0, stream>>>(d_packed, d_x, d_out, cols, n_rows);
    return cudaGetLastError();
}

cudaError_t c3_ggml_iq4_nl_cuda_gemv_batched(C3Q4BatchedPtrs ptrs,
                                             const float* __restrict__ d_x_base, size_t x_stride,
                                             float* __restrict__ d_out_base, size_t out_stride,
                                             int cols, int n_rows, int n_hits, bool apply_relu2,
                                             cudaStream_t stream) {
    if (!d_x_base || !d_out_base || n_rows <= 0 || n_hits <= 0 || n_hits > kC3Q4BatchMax ||
        !c3_ggml_iq4_nl_cols_ok(cols))
        return cudaErrorInvalidValue;
    for (int h = 0; h < n_hits; ++h)
        if (!ptrs.ptr[h]) return cudaErrorInvalidValue;
    const dim3 grid((n_rows + 3) / 4, n_hits, 1);
    c3_ggml_iq4_nl_batched_gemv_kernel<<<grid, 128, 0, stream>>>(
        ptrs, d_x_base, x_stride, d_out_base, out_stride, cols, n_rows, n_hits, apply_relu2);
    return cudaGetLastError();
}

cudaError_t c3_ggml_iq4_nl_cuda_dequant_bf16(const uint8_t* __restrict__ d_packed,
                                             __nv_bfloat16* __restrict__ d_out, int cols,
                                             int n_rows, cudaStream_t stream) {
    if (!d_packed || !d_out || n_rows <= 0 || !c3_ggml_iq4_nl_cols_ok(cols))
        return cudaErrorInvalidValue;
    const int total_bytes = n_rows * (cols / kC3GgmlIQ4NLGroupSize) * 16;
    const int blocks = (total_bytes + 255) / 256;
    c3_ggml_iq4_nl_dequant_bf16_kernel<<<blocks, 256, 0, stream>>>(d_packed, d_out, cols, n_rows);
    return cudaGetLastError();
}

// ---- Q8_0 device GEMV (1 warp = 32 lanes per row, 8 warps/block) ----
__global__ void c3_ggml_q8_0_gemv_kernel(const uint8_t* __restrict__ packed,
                                         const float* __restrict__ x, float* __restrict__ out,
                                         int cols, int n_rows) {
    const int warp_in_block = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * (blockDim.x >> 5) + warp_in_block;
    if (row >= n_rows) return;
    const int nb = cols / kC3GgmlQ8_0GroupSize;
    const size_t rb = static_cast<size_t>(nb) * kC3GgmlQ8_0GroupBytes;
    const uint8_t* row_base = packed + static_cast<size_t>(row) * rb;
    float acc = 0.0f;
#pragma unroll 4
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = row_base + static_cast<size_t>(b) * kC3GgmlQ8_0GroupBytes;
        const uint16_t bits = __ldg(reinterpret_cast<const uint16_t*>(blk));
        const float d = __half2float(__ushort_as_half(bits));
        const int8_t q = static_cast<int8_t>(__ldg(blk + 2 + lane));
        const float xv = __ldg(x + b * kC3GgmlQ8_0GroupSize + lane);
        acc = fmaf(static_cast<float>(q) * d, xv, acc);
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        acc += __shfl_down_sync(0xFFFFFFFFu, acc, offset);
    }
    if (lane == 0) out[row] = acc;
}

__global__ void c3_ggml_q8_0_gemm_small_kernel(const uint8_t* __restrict__ packed,
                                               const float* __restrict__ x,
                                               float* __restrict__ out,
                                               int cols, int n_rows, int B) {
    const int warp_in_block = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * (blockDim.x >> 5) + warp_in_block;
    if (row >= n_rows) return;
    const int nb = cols / kC3GgmlQ8_0GroupSize;
    const size_t rb = static_cast<size_t>(nb) * kC3GgmlQ8_0GroupBytes;
    const uint8_t* row_base = packed + static_cast<size_t>(row) * rb;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll 4
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = row_base + static_cast<size_t>(b) * kC3GgmlQ8_0GroupBytes;
        const uint16_t bits = __ldg(reinterpret_cast<const uint16_t*>(blk));
        const float w = static_cast<float>(static_cast<int8_t>(__ldg(blk + 2 + lane))) *
                        __half2float(__ushort_as_half(bits));
        const int col = b * kC3GgmlQ8_0GroupSize + lane;
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            if (t < B) acc[t] = fmaf(w, __ldg(x + static_cast<size_t>(t) * cols + col), acc[t]);
        }
    }
#pragma unroll
    for (int t = 0; t < 8; ++t) {
        if (t < B) {
            float v = acc[t];
            for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
            if (lane == 0) out[static_cast<size_t>(t) * n_rows + row] = v;
        }
    }
}

cudaError_t c3_ggml_q8_0_cuda_gemv(const uint8_t* __restrict__ d_packed,
                                   const float* __restrict__ d_x, float* __restrict__ d_out,
                                   int cols, int n_rows, cudaStream_t stream) {
    if (!d_packed || !d_x || !d_out || n_rows <= 0 || cols <= 0 || (cols % kC3GgmlQ8_0GroupSize) != 0)
        return cudaErrorInvalidValue;
    const int blocks = (n_rows + 7) / 8;
    c3_ggml_q8_0_gemv_kernel<<<blocks, 256, 0, stream>>>(d_packed, d_x, d_out, cols, n_rows);
    return cudaGetLastError();
}

cudaError_t c3_ggml_q8_0_cuda_gemm_small(const uint8_t* __restrict__ d_packed,
                                         const float* __restrict__ d_x, float* __restrict__ d_out,
                                         int cols, int n_rows, int B, cudaStream_t stream) {
    if (!d_packed || !d_x || !d_out || n_rows <= 0 || cols <= 0 ||
        (cols % kC3GgmlQ8_0GroupSize) != 0 || B < 1 || B > 8)
        return cudaErrorInvalidValue;
    const int blocks = (n_rows + 3) / 4;
    c3_ggml_q8_0_gemm_small_kernel<<<blocks, 128, 0, stream>>>(d_packed, d_x, d_out, cols, n_rows, B);
    return cudaGetLastError();
}

#endif  // C3_GGML_QUANTS_CUDA_IMPLEMENTATION

}  // namespace strata::cascade3::quant
