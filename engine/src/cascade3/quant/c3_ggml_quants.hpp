// engine/src/cascade3/quant/c3_ggml_quants.hpp - GGML Q2_0 (type 42, QK=64, 18 B/block),
// IQ4_NL (type 20, QK=32, 18 B/block), Q8_0 (type 8, QK=32, 34 B/block), Q4_0 (type 2),
// Q5_0 (type 6), and F16 (type 1) CPU math + AVX2+FMA+F16C row-tiled GEMV kernels.
//
// Header-only, std-only, zero GPU, zero external dependencies. Matches upstream ggml/llama.cpp
// bit-for-bit on dequantization so Plato-v1-Uncensored-16GB-Q2_0_M.gguf (up=Q2_0, down=IQ4_NL)
// and LayerFit-Q2_0.gguf (up=Q2_0, down=Q2_0) load and execute directly with zero conversion.
#pragma once

#include "c3_q4g32.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define C3_GGML_AVX2_X86_GNUC 1
#define C3_GGML_AVX2_FN __attribute__((target("avx2,fma,f16c")))
#else
#define C3_GGML_AVX2_X86_GNUC 0
#define C3_GGML_AVX2_FN
#endif

namespace strata::cascade3::quant {

// ---- GGML type IDs (upstream ggml.h) ----
inline constexpr uint32_t kGgmlTypeF32    = 0;
inline constexpr uint32_t kGgmlTypeF16    = 1;
inline constexpr uint32_t kGgmlTypeQ4_0   = 2;
inline constexpr uint32_t kGgmlTypeQ5_0   = 6;
inline constexpr uint32_t kGgmlTypeQ8_0   = 8;
inline constexpr uint32_t kGgmlTypeIQ4_NL = 20;
inline constexpr uint32_t kGgmlTypeBF16   = 30;
inline constexpr uint32_t kGgmlTypeQ2_0   = 42;

// ---- Format constants ----
inline constexpr int kC3GgmlQ2_0GroupSize   = 64;  // QK2_0 = 64 weights/block
inline constexpr int kC3GgmlQ2_0GroupBytes  = 18;  // 2B FP16 scale + 16B packed 2-bit codes
inline constexpr int kC3GgmlIQ4NLGroupSize  = 32;  // QK4_NL = 32 weights/block
inline constexpr int kC3GgmlIQ4NLGroupBytes = 18;  // 2B FP16 scale + 16B packed 4-bit indices
inline constexpr int kC3GgmlQ4_0GroupSize   = 32;
inline constexpr int kC3GgmlQ4_0GroupBytes  = 18;  // 2B FP16 scale + 16B nibbles (lo=0..15, hi=16..31)
inline constexpr int kC3GgmlQ5_0GroupSize   = 32;
inline constexpr int kC3GgmlQ5_0GroupBytes  = 22;  // 2B FP16 scale + 4B qh + 16B qs
inline constexpr int kC3GgmlQ8_0GroupSize   = 32;
inline constexpr int kC3GgmlQ8_0GroupBytes  = 34;  // 2B FP16 scale + 32B int8

// Upstream ggml kvalues_iq4nl[16] codebook (exact).
inline constexpr int8_t kC3Iq4nlValues[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113,
};

inline bool c3_ggml_q2_0_cols_ok(int cols) {
    return cols > 0 && (cols % kC3GgmlQ2_0GroupSize) == 0;
}
inline size_t c3_ggml_q2_0_row_bytes(int cols) {
    return c3_ggml_q2_0_cols_ok(cols)
               ? static_cast<size_t>(cols / kC3GgmlQ2_0GroupSize) * kC3GgmlQ2_0GroupBytes
               : 0;
}
inline size_t c3_ggml_q2_0_tensor_bytes(int rows, int cols) {
    return (rows > 0 && c3_ggml_q2_0_cols_ok(cols))
               ? static_cast<size_t>(rows) * c3_ggml_q2_0_row_bytes(cols)
               : 0;
}

inline bool c3_ggml_iq4_nl_cols_ok(int cols) {
    return cols > 0 && (cols % kC3GgmlIQ4NLGroupSize) == 0;
}
inline size_t c3_ggml_iq4_nl_row_bytes(int cols) {
    return c3_ggml_iq4_nl_cols_ok(cols)
               ? static_cast<size_t>(cols / kC3GgmlIQ4NLGroupSize) * kC3GgmlIQ4NLGroupBytes
               : 0;
}
inline size_t c3_ggml_iq4_nl_tensor_bytes(int rows, int cols) {
    return (rows > 0 && c3_ggml_iq4_nl_cols_ok(cols))
               ? static_cast<size_t>(rows) * c3_ggml_iq4_nl_row_bytes(cols)
               : 0;
}

inline size_t c3_ggml_type_row_bytes(uint32_t ggml_type, int cols) {
    if (cols <= 0) return 0;
    switch (ggml_type) {
    case kGgmlTypeF32:    return static_cast<size_t>(cols) * 4u;
    case kGgmlTypeF16:    return static_cast<size_t>(cols) * 2u;
    case kGgmlTypeBF16:   return static_cast<size_t>(cols) * 2u;
    case kGgmlTypeQ4_0:
        return (cols % kC3GgmlQ4_0GroupSize == 0)
                   ? static_cast<size_t>(cols / kC3GgmlQ4_0GroupSize) * kC3GgmlQ4_0GroupBytes
                   : 0;
    case kGgmlTypeQ5_0:
        return (cols % kC3GgmlQ5_0GroupSize == 0)
                   ? static_cast<size_t>(cols / kC3GgmlQ5_0GroupSize) * kC3GgmlQ5_0GroupBytes
                   : 0;
    case kGgmlTypeQ8_0:
        return (cols % kC3GgmlQ8_0GroupSize == 0)
                   ? static_cast<size_t>(cols / kC3GgmlQ8_0GroupSize) * kC3GgmlQ8_0GroupBytes
                   : 0;
    case kGgmlTypeIQ4_NL: return c3_ggml_iq4_nl_row_bytes(cols);
    case kGgmlTypeQ2_0:   return c3_ggml_q2_0_row_bytes(cols);
    default:              return 0;
    }
}

inline const char* c3_ggml_type_name(uint32_t ggml_type) {
    switch (ggml_type) {
    case kGgmlTypeF32:    return "F32";
    case kGgmlTypeF16:    return "F16";
    case kGgmlTypeQ4_0:   return "Q4_0";
    case kGgmlTypeQ5_0:   return "Q5_0";
    case kGgmlTypeQ8_0:   return "Q8_0";
    case kGgmlTypeIQ4_NL: return "IQ4_NL";
    case kGgmlTypeBF16:   return "BF16";
    case kGgmlTypeQ2_0:   return "Q2_0";
    default:              return "unsupported";
    }
}

// ---- Exact scalar dequantizers (match ggml-quants.c bit-for-bit) ----

inline void c3_ggml_q2_0_dequant_row(const uint8_t* src, int cols, float* out) {
    const int nb = cols / kC3GgmlQ2_0GroupSize;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = src + static_cast<size_t>(b) * kC3GgmlQ2_0GroupBytes;
        const uint16_t d_bits = static_cast<uint16_t>(blk[0]) | (static_cast<uint16_t>(blk[1]) << 8);
        const float d = c3_fp16_unpack(d_bits);
        const uint8_t* qs = blk + 2;
        float* y = out + static_cast<size_t>(b) * kC3GgmlQ2_0GroupSize;
        for (int j = 0; j < kC3GgmlQ2_0GroupSize; ++j) {
            const uint8_t q = (qs[j >> 2] >> ((j & 3) * 2)) & 0x03u;
            y[j] = static_cast<float>(static_cast<int>(q) - 1) * d;
        }
    }
}

inline void c3_ggml_iq4_nl_dequant_row(const uint8_t* src, int cols, float* out) {
    const int nb = cols / kC3GgmlIQ4NLGroupSize;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = src + static_cast<size_t>(b) * kC3GgmlIQ4NLGroupBytes;
        const uint16_t d_bits = static_cast<uint16_t>(blk[0]) | (static_cast<uint16_t>(blk[1]) << 8);
        const float d = c3_fp16_unpack(d_bits);
        const uint8_t* qs = blk + 2;
        float* y = out + static_cast<size_t>(b) * kC3GgmlIQ4NLGroupSize;
        for (int j = 0; j < 16; ++j) {
            y[j]      = d * static_cast<float>(kC3Iq4nlValues[qs[j] & 0x0Fu]);
            y[j + 16] = d * static_cast<float>(kC3Iq4nlValues[qs[j] >> 4]);
        }
    }
}

inline void c3_ggml_q4_0_dequant_row(const uint8_t* src, int cols, float* out) {
    const int nb = cols / kC3GgmlQ4_0GroupSize;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = src + static_cast<size_t>(b) * kC3GgmlQ4_0GroupBytes;
        const uint16_t d_bits = static_cast<uint16_t>(blk[0]) | (static_cast<uint16_t>(blk[1]) << 8);
        const float d = c3_fp16_unpack(d_bits);
        const uint8_t* qs = blk + 2;
        float* y = out + static_cast<size_t>(b) * kC3GgmlQ4_0GroupSize;
        for (int j = 0; j < 16; ++j) {
            y[j]      = static_cast<float>(static_cast<int>(qs[j] & 0x0Fu) - 8) * d;
            y[j + 16] = static_cast<float>(static_cast<int>(qs[j] >> 4) - 8) * d;
        }
    }
}

inline void c3_ggml_q5_0_dequant_row(const uint8_t* src, int cols, float* out) {
    const int nb = cols / kC3GgmlQ5_0GroupSize;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = src + static_cast<size_t>(b) * kC3GgmlQ5_0GroupBytes;
        const uint16_t d_bits = static_cast<uint16_t>(blk[0]) | (static_cast<uint16_t>(blk[1]) << 8);
        const float d = c3_fp16_unpack(d_bits);
        uint32_t qh = 0;
        std::memcpy(&qh, blk + 2, 4);
        const uint8_t* qs = blk + 6;
        float* y = out + static_cast<size_t>(b) * kC3GgmlQ5_0GroupSize;
        for (int j = 0; j < 16; ++j) {
            const uint8_t xh_0 = ((qh >> (j + 0)) << 4) & 0x10u;
            const uint8_t xh_1 = ((qh >> (j + 12))) & 0x10u;
            const int x0 = static_cast<int>((qs[j] & 0x0Fu) | xh_0) - 16;
            const int x1 = static_cast<int>((qs[j] >> 4) | xh_1) - 16;
            y[j]      = static_cast<float>(x0) * d;
            y[j + 16] = static_cast<float>(x1) * d;
        }
    }
}

inline void c3_ggml_q8_0_dequant_row(const uint8_t* src, int cols, float* out) {
    const int nb = cols / kC3GgmlQ8_0GroupSize;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = src + static_cast<size_t>(b) * kC3GgmlQ8_0GroupBytes;
        const uint16_t d_bits = static_cast<uint16_t>(blk[0]) | (static_cast<uint16_t>(blk[1]) << 8);
        const float d = c3_fp16_unpack(d_bits);
        const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2);
        float* y = out + static_cast<size_t>(b) * kC3GgmlQ8_0GroupSize;
        for (int j = 0; j < 32; ++j) {
            y[j] = static_cast<float>(qs[j]) * d;
        }
    }
}

inline void c3_ggml_f16_dequant_row(const uint8_t* src, int cols, float* out) {
    for (int j = 0; j < cols; ++j) {
        const uint16_t h = static_cast<uint16_t>(src[2 * j]) | (static_cast<uint16_t>(src[2 * j + 1]) << 8);
        out[j] = c3_fp16_unpack(h);
    }
}

inline void c3_ggml_bf16_dequant_row(const uint8_t* src, int cols, float* out) {
    for (int j = 0; j < cols; ++j) {
        const uint16_t b = static_cast<uint16_t>(src[2 * j]) | (static_cast<uint16_t>(src[2 * j + 1]) << 8);
        const uint32_t bits = static_cast<uint32_t>(b) << 16;
        std::memcpy(&out[j], &bits, sizeof(float));
    }
}

inline bool c3_ggml_dequant_row(uint32_t ggml_type, const uint8_t* src, int cols, float* out) {
    switch (ggml_type) {
    case kGgmlTypeF32:
        std::memcpy(out, src, static_cast<size_t>(cols) * sizeof(float));
        return true;
    case kGgmlTypeF16:    c3_ggml_f16_dequant_row(src, cols, out); return true;
    case kGgmlTypeBF16:   c3_ggml_bf16_dequant_row(src, cols, out); return true;
    case kGgmlTypeQ4_0:   c3_ggml_q4_0_dequant_row(src, cols, out); return true;
    case kGgmlTypeQ5_0:   c3_ggml_q5_0_dequant_row(src, cols, out); return true;
    case kGgmlTypeQ8_0:   c3_ggml_q8_0_dequant_row(src, cols, out); return true;
    case kGgmlTypeIQ4_NL: c3_ggml_iq4_nl_dequant_row(src, cols, out); return true;
    case kGgmlTypeQ2_0:   c3_ggml_q2_0_dequant_row(src, cols, out); return true;
    default:              return false;
    }
}

// ---- Scalar FP32 dot products ----

inline float c3_ggml_q2_0_dot_row_fp32(const uint8_t* packed, const float* x, int cols) {
    const int nb = cols / kC3GgmlQ2_0GroupSize;
    float acc = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = packed + static_cast<size_t>(b) * kC3GgmlQ2_0GroupBytes;
        const uint16_t d_bits = static_cast<uint16_t>(blk[0]) | (static_cast<uint16_t>(blk[1]) << 8);
        const float d = c3_fp16_unpack(d_bits);
        const uint8_t* qs = blk + 2;
        const float* xb = x + static_cast<size_t>(b) * kC3GgmlQ2_0GroupSize;
        float partial = 0.0f;
        for (int j = 0; j < kC3GgmlQ2_0GroupSize; ++j) {
            const int q = static_cast<int>((qs[j >> 2] >> ((j & 3) * 2)) & 0x03u) - 1;
            partial = std::fmaf(static_cast<float>(q), xb[j], partial);
        }
        acc = std::fmaf(partial, d, acc);
    }
    return acc;
}

inline float c3_ggml_iq4_nl_dot_row_fp32(const uint8_t* packed, const float* x, int cols) {
    const int nb = cols / kC3GgmlIQ4NLGroupSize;
    float acc = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = packed + static_cast<size_t>(b) * kC3GgmlIQ4NLGroupBytes;
        const uint16_t d_bits = static_cast<uint16_t>(blk[0]) | (static_cast<uint16_t>(blk[1]) << 8);
        const float d = c3_fp16_unpack(d_bits);
        const uint8_t* qs = blk + 2;
        const float* xb = x + static_cast<size_t>(b) * kC3GgmlIQ4NLGroupSize;
        float partial = 0.0f;
        for (int j = 0; j < 16; ++j) {
            partial = std::fmaf(static_cast<float>(kC3Iq4nlValues[qs[j] & 0x0Fu]), xb[j], partial);
            partial = std::fmaf(static_cast<float>(kC3Iq4nlValues[qs[j] >> 4]), xb[j + 16], partial);
        }
        acc = std::fmaf(partial, d, acc);
    }
    return acc;
}

inline float c3_ggml_squ_relu_or(float v, bool apply_squ_relu) {
    if (!apply_squ_relu) return v;
    return v > 0.0f ? v * v : 0.0f;
}

inline bool c3_ggml_cpu_has_avx2() {
#if C3_GGML_AVX2_X86_GNUC
    static const bool has = __builtin_cpu_supports("avx2") &&
                            __builtin_cpu_supports("fma") &&
                            __builtin_cpu_supports("f16c");
    return has;
#else
    return false;
#endif
}

// ---- Scalar GEMV rows ----

inline void c3_ggml_q2_0_gemv_rows_scalar(const uint8_t* packed, const float* x, int cols,
                                          int n_rows, float* out, bool apply_squ_relu) {
    if (!c3_ggml_q2_0_cols_ok(cols) || !packed || !x || !out || n_rows <= 0) return;
    const size_t rb = c3_ggml_q2_0_row_bytes(cols);
    for (int r = 0; r < n_rows; ++r) {
        out[r] = c3_ggml_squ_relu_or(
            c3_ggml_q2_0_dot_row_fp32(packed + static_cast<size_t>(r) * rb, x, cols),
            apply_squ_relu);
    }
}

inline void c3_ggml_iq4_nl_gemv_rows_scalar(const uint8_t* packed, const float* x, int cols,
                                            int n_rows, float* out, bool apply_squ_relu) {
    if (!c3_ggml_iq4_nl_cols_ok(cols) || !packed || !x || !out || n_rows <= 0) return;
    const size_t rb = c3_ggml_iq4_nl_row_bytes(cols);
    for (int r = 0; r < n_rows; ++r) {
        out[r] = c3_ggml_squ_relu_or(
            c3_ggml_iq4_nl_dot_row_fp32(packed + static_cast<size_t>(r) * rb, x, cols),
            apply_squ_relu);
    }
}

#if C3_GGML_AVX2_X86_GNUC

C3_GGML_AVX2_FN
inline float c3_ggml_hsum256_ps(__m256 v) {
    const __m128 hi = _mm256_extractf128_ps(v, 1);
    const __m128 lo = _mm256_castps256_ps128(v);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}

// AVX2 4-row-tiled Q2_0 GEMV (QK=64, 18 B/block).
// Deinterleaves each 16-byte qs payload into 64 natural-order signed int8 values in {-1,0,+1,+2}
// using pure AVX2 shifts/unpacks (zero scatter/gather), then 8x __m256 FMA per block.
C3_GGML_AVX2_FN
inline void c3_ggml_q2_0_gemv_rows_avx2(const uint8_t* packed, const float* x, int cols,
                                        int n_rows, float* out, bool apply_squ_relu) {
    const int nb = cols / kC3GgmlQ2_0GroupSize;
    const size_t rb = c3_ggml_q2_0_row_bytes(cols);
    const __m128i m3 = _mm_set1_epi8(0x03);
    const __m128i v1 = _mm_set1_epi8(1);

    for (int r0 = 0; r0 < n_rows; r0 += 4) {
        const int tile = (n_rows - r0 < 4) ? (n_rows - r0) : 4;
        const uint8_t* row[4];
        for (int i = 0; i < 4; ++i) {
            row[i] = packed + static_cast<size_t>(r0 + (i < tile ? i : 0)) * rb;
        }
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int b = 0; b < nb; ++b) {
            const float* xb = x + static_cast<size_t>(b) * kC3GgmlQ2_0GroupSize;
            const __m256 x0 = _mm256_loadu_ps(xb + 0);
            const __m256 x1 = _mm256_loadu_ps(xb + 8);
            const __m256 x2 = _mm256_loadu_ps(xb + 16);
            const __m256 x3 = _mm256_loadu_ps(xb + 24);
            const __m256 x4 = _mm256_loadu_ps(xb + 32);
            const __m256 x5 = _mm256_loadu_ps(xb + 40);
            const __m256 x6 = _mm256_loadu_ps(xb + 48);
            const __m256 x7 = _mm256_loadu_ps(xb + 56);

            for (int i = 0; i < tile; ++i) {
                const uint8_t* blk = row[i] + static_cast<size_t>(b) * kC3GgmlQ2_0GroupBytes;
                uint16_t d_bits = 0;
                std::memcpy(&d_bits, blk, 2);
                const float d = _cvtsh_ss(d_bits);
                const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 2));

                // Extract the 4 2-bit lanes per byte: q0=bits[1:0], q1=bits[3:2], q2=bits[5:4], q3=bits[7:6]
                const __m128i q0 = _mm_sub_epi8(_mm_and_si128(raw, m3), v1);
                const __m128i q1 = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(raw, 2), m3), v1);
                const __m128i q2 = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(raw, 4), m3), v1);
                const __m128i q3 = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(raw, 6), m3), v1);

                // Interleave (q0, q1) and (q2, q3) into natural byte order:
                // p01_lo holds [b0.0, b0.1, b1.0, b1.1, ..., b7.0, b7.1]
                // p23_lo holds [b0.2, b0.3, b1.2, b1.3, ..., b7.2, b7.3]
                // unpacklo/hi_epi16 combines pairs -> [b0.0, b0.1, b0.2, b0.3, b1.0, ...]
                const __m128i p01_lo = _mm_unpacklo_epi8(q0, q1);
                const __m128i p01_hi = _mm_unpackhi_epi8(q0, q1);
                const __m128i p23_lo = _mm_unpacklo_epi8(q2, q3);
                const __m128i p23_hi = _mm_unpackhi_epi8(q2, q3);

                const __m128i c0 = _mm_unpacklo_epi16(p01_lo, p23_lo);  // cols 0..15
                const __m128i c1 = _mm_unpackhi_epi16(p01_lo, p23_lo);  // cols 16..31
                const __m128i c2 = _mm_unpacklo_epi16(p01_hi, p23_hi);  // cols 32..47
                const __m128i c3 = _mm_unpackhi_epi16(p01_hi, p23_hi);  // cols 48..63

                __m256 sum = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(c0)), x0);
                sum = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(c0, 8))), x1, sum);
                sum = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(c1)), x2, sum);
                sum = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(c1, 8))), x3, sum);
                sum = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(c2)), x4, sum);
                sum = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(c2, 8))), x5, sum);
                sum = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(c3)), x6, sum);
                sum = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(c3, 8))), x7, sum);

                acc[i] = std::fmaf(c3_ggml_hsum256_ps(sum), d, acc[i]);
            }
        }
        for (int i = 0; i < tile; ++i) {
            out[r0 + i] = c3_ggml_squ_relu_or(acc[i], apply_squ_relu);
        }
    }
}

// AVX2 4-row-tiled IQ4_NL GEMV (QK=32, 18 B/block) using PSHUFB 16-byte codebook lookup!
C3_GGML_AVX2_FN
inline void c3_ggml_iq4_nl_gemv_rows_avx2(const uint8_t* packed, const float* x, int cols,
                                          int n_rows, float* out, bool apply_squ_relu) {
    const int nb = cols / kC3GgmlIQ4NLGroupSize;
    const size_t rb = c3_ggml_iq4_nl_row_bytes(cols);
    const __m128i lut = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kC3Iq4nlValues));
    const __m128i m0f = _mm_set1_epi8(0x0F);

    for (int r0 = 0; r0 < n_rows; r0 += 4) {
        const int tile = (n_rows - r0 < 4) ? (n_rows - r0) : 4;
        const uint8_t* row[4];
        for (int i = 0; i < 4; ++i) {
            row[i] = packed + static_cast<size_t>(r0 + (i < tile ? i : 0)) * rb;
        }
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int b = 0; b < nb; ++b) {
            const float* xb = x + static_cast<size_t>(b) * kC3GgmlIQ4NLGroupSize;
            const __m256 x0 = _mm256_loadu_ps(xb + 0);
            const __m256 x1 = _mm256_loadu_ps(xb + 8);
            const __m256 x2 = _mm256_loadu_ps(xb + 16);
            const __m256 x3 = _mm256_loadu_ps(xb + 24);

            for (int i = 0; i < tile; ++i) {
                const uint8_t* blk = row[i] + static_cast<size_t>(b) * kC3GgmlIQ4NLGroupBytes;
                uint16_t d_bits = 0;
                std::memcpy(&d_bits, blk, 2);
                const float d = _cvtsh_ss(d_bits);
                const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 2));

                // GGML IQ4_NL split layout: low nibbles = cols 0..15, high nibbles = cols 16..31
                const __m128i lo_idx = _mm_and_si128(raw, m0f);
                const __m128i hi_idx = _mm_and_si128(_mm_srli_epi16(raw, 4), m0f);
                const __m128i v_lo = _mm_shuffle_epi8(lut, lo_idx);  // cols 0..15
                const __m128i v_hi = _mm_shuffle_epi8(lut, hi_idx);  // cols 16..31

                __m256 sum = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v_lo)), x0);
                sum = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(v_lo, 8))), x1, sum);
                sum = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v_hi)), x2, sum);
                sum = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(v_hi, 8))), x3, sum);

                acc[i] = std::fmaf(c3_ggml_hsum256_ps(sum), d, acc[i]);
            }
        }
        for (int i = 0; i < tile; ++i) {
            out[r0 + i] = c3_ggml_squ_relu_or(acc[i], apply_squ_relu);
        }
    }
}

#endif  // C3_GGML_AVX2_X86_GNUC

// ---- Public runtime-dispatched GEMV entrypoints ----

inline void c3_ggml_q2_0_gemv_rows(const uint8_t* packed, const float* x, int cols,
                                   int n_rows, float* out, bool apply_squ_relu = false) {
    if (!c3_ggml_q2_0_cols_ok(cols) || !packed || !x || !out || n_rows <= 0) return;
#if C3_GGML_AVX2_X86_GNUC
    if (c3_ggml_cpu_has_avx2()) {
        c3_ggml_q2_0_gemv_rows_avx2(packed, x, cols, n_rows, out, apply_squ_relu);
        return;
    }
#endif
    c3_ggml_q2_0_gemv_rows_scalar(packed, x, cols, n_rows, out, apply_squ_relu);
}

inline void c3_ggml_iq4_nl_gemv_rows(const uint8_t* packed, const float* x, int cols,
                                     int n_rows, float* out, bool apply_squ_relu = false) {
    if (!c3_ggml_iq4_nl_cols_ok(cols) || !packed || !x || !out || n_rows <= 0) return;
#if C3_GGML_AVX2_X86_GNUC
    if (c3_ggml_cpu_has_avx2()) {
        c3_ggml_iq4_nl_gemv_rows_avx2(packed, x, cols, n_rows, out, apply_squ_relu);
        return;
    }
#endif
    c3_ggml_iq4_nl_gemv_rows_scalar(packed, x, cols, n_rows, out, apply_squ_relu);
}

}  // namespace strata::cascade3::quant
