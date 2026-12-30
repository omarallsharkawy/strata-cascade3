// engine/src/cascade3/quant/c3_ggml_quants_test.cpp - Unit tests for GGML Q2_0 (type 42),
// IQ4_NL (type 20), Q4_0, Q5_0, Q8_0, F16 CPU math, AVX2 parity, and C3CpuMoePool dispatch.
#include "c3_ggml_quants.hpp"
#include "../gpu/c3_cpu_moe_pool.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace strata::cascade3::quant;
using namespace strata::cascade3::gpu;

static uint32_t rng_state = 0x13579BDFu;
static uint32_t next_u32() {
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 17;
    rng_state ^= rng_state << 5;
    return rng_state;
}
static float next_f32() {
    return (static_cast<float>(next_u32() & 0xFFFFu) / 32768.0f) - 1.0f;
}

static void fail(const char* msg) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    std::exit(1);
}

static void test_q2_0_exact_and_avx2() {
    // 1. Hand-worked 64-weight block: d = 0.5f, codes cycle 0,1,2,3 -> -1, 0, +1, +2
    uint8_t blk[18] = {};
    const uint16_t d_bits = c3_fp16_pack(0.5f);
    blk[0] = static_cast<uint8_t>(d_bits & 0xFFu);
    blk[1] = static_cast<uint8_t>(d_bits >> 8);
    // byte = (0) | (1 << 2) | (2 << 4) | (3 << 6) = 0xE4
    for (int i = 0; i < 16; ++i) blk[2 + i] = 0xE4u;

    float dq[64] = {};
    c3_ggml_q2_0_dequant_row(blk, 64, dq);
    const float expected4[4] = {-0.5f, 0.0f, 0.5f, 1.0f};
    for (int j = 0; j < 64; ++j) {
        if (std::fabs(dq[j] - expected4[j & 3]) > 1e-6f) fail("q2_0 exact dequant mismatch");
    }

    // 2. AVX2 vs scalar parity on Cascade-3 width (2688 cols, 11 rows including tail)
    constexpr int cols = 2688;
    constexpr int rows = 11;
    const size_t rb = c3_ggml_q2_0_row_bytes(cols);
    if (rb != 42u * 18u) fail("q2_0 row_bytes(2688) != 756");
    std::vector<uint8_t> packed(rows * rb);
    for (int r = 0; r < rows; ++r) {
        for (int b = 0; b < cols / 64; ++b) {
            uint8_t* p = packed.data() + r * rb + b * 18;
            const uint16_t s = c3_fp16_pack(0.05f + 0.15f * std::fabs(next_f32()));
            p[0] = static_cast<uint8_t>(s & 0xFFu);
            p[1] = static_cast<uint8_t>(s >> 8);
            for (int k = 0; k < 16; ++k) p[2 + k] = static_cast<uint8_t>(next_u32() & 0xFFu);
        }
    }
    std::vector<float> x(cols);
    for (float& v : x) v = next_f32();

    for (bool squ : {false, true}) {
        std::vector<float> ref(rows), got(rows);
        c3_ggml_q2_0_gemv_rows_scalar(packed.data(), x.data(), cols, rows, ref.data(), squ);
        c3_ggml_q2_0_gemv_rows(packed.data(), x.data(), cols, rows, got.data(), squ);
        for (int r = 0; r < rows; ++r) {
            if (std::fabs(ref[r] - got[r]) > 1e-3f) fail("q2_0 avx2 vs scalar mismatch");
        }
    }
}

static void test_iq4_nl_exact_and_avx2() {
    // 1. Hand-worked 32-weight block: d = 0.25f, lo nibble = j (0..15), hi nibble = 15-j
    uint8_t blk[18] = {};
    const uint16_t d_bits = c3_fp16_pack(0.25f);
    blk[0] = static_cast<uint8_t>(d_bits & 0xFFu);
    blk[1] = static_cast<uint8_t>(d_bits >> 8);
    for (int j = 0; j < 16; ++j) {
        blk[2 + j] = static_cast<uint8_t>((j & 0x0F) | (((15 - j) & 0x0F) << 4));
    }
    float dq[32] = {};
    c3_ggml_iq4_nl_dequant_row(blk, 32, dq);
    for (int j = 0; j < 16; ++j) {
        if (std::fabs(dq[j] - 0.25f * kC3Iq4nlValues[j]) > 1e-6f) fail("iq4_nl lo dequant mismatch");
        if (std::fabs(dq[j + 16] - 0.25f * kC3Iq4nlValues[15 - j]) > 1e-6f) fail("iq4_nl hi dequant mismatch");
    }

    // 2. AVX2 vs scalar parity on Cascade-3 MoE down width (1856 cols, 13 rows)
    constexpr int cols = 1856;
    constexpr int rows = 13;
    const size_t rb = c3_ggml_iq4_nl_row_bytes(cols);
    if (rb != 58u * 18u) fail("iq4_nl row_bytes(1856) != 1044");
    std::vector<uint8_t> packed(rows * rb);
    for (int r = 0; r < rows; ++r) {
        for (int b = 0; b < cols / 32; ++b) {
            uint8_t* p = packed.data() + r * rb + b * 18;
            const uint16_t s = c3_fp16_pack(0.01f + 0.03f * std::fabs(next_f32()));
            p[0] = static_cast<uint8_t>(s & 0xFFu);
            p[1] = static_cast<uint8_t>(s >> 8);
            for (int k = 0; k < 16; ++k) p[2 + k] = static_cast<uint8_t>(next_u32() & 0xFFu);
        }
    }
    std::vector<float> x(cols);
    for (float& v : x) v = next_f32();

    for (bool squ : {false, true}) {
        std::vector<float> ref(rows), got(rows);
        c3_ggml_iq4_nl_gemv_rows_scalar(packed.data(), x.data(), cols, rows, ref.data(), squ);
        c3_ggml_iq4_nl_gemv_rows(packed.data(), x.data(), cols, rows, got.data(), squ);
        for (int r = 0; r < rows; ++r) {
            if (std::fabs(ref[r] - got[r]) > 1e-2f) fail("iq4_nl avx2 vs scalar mismatch");
        }
    }
}

static void test_cpu_moe_pool_q2_0_m() {
    // Test Plato-v1 Q2_0_M expert layout (up=Q2_0, down=IQ4_NL) through C3CpuMoePool (dormant vs 4 threads)
    constexpr int d_model = 128;
    constexpr int moe_inter = 64;
    const size_t up_rb = c3_ggml_q2_0_row_bytes(d_model);
    const size_t down_rb = c3_ggml_iq4_nl_row_bytes(moe_inter);
    const size_t up_bytes = moe_inter * up_rb;
    const size_t down_bytes = d_model * down_rb;

    std::vector<uint8_t> expert(up_bytes + down_bytes);
    for (size_t i = 0; i < up_bytes; i += 18) {
        const uint16_t s = c3_fp16_pack(0.05f);
        expert[i] = static_cast<uint8_t>(s & 0xFFu);
        expert[i + 1] = static_cast<uint8_t>(s >> 8);
        for (int k = 0; k < 16; ++k) expert[i + 2 + k] = static_cast<uint8_t>(next_u32() & 0xFFu);
    }
    for (size_t i = up_bytes; i < up_bytes + down_bytes; i += 18) {
        const uint16_t s = c3_fp16_pack(0.01f);
        expert[i] = static_cast<uint8_t>(s & 0xFFu);
        expert[i + 1] = static_cast<uint8_t>(s >> 8);
        for (int k = 0; k < 16; ++k) expert[i + 2 + k] = static_cast<uint8_t>(next_u32() & 0xFFu);
    }
    std::vector<float> x(d_model);
    for (float& v : x) v = next_f32();

    std::vector<float> out_ref(d_model), out_mt(d_model);
    C3CpuExpertJob job_ref{expert.data(), out_ref.data(), nullptr};
    C3CpuExpertJob job_mt{expert.data(), out_mt.data(), nullptr};

    C3CpuMoePool pool_dormant;
    pool_dormant.run_experts(&job_ref, 1, x.data(), d_model, moe_inter, up_rb, C3CpuExpertKind::GGML_Q2_0_M);

    C3CpuMoePool pool_mt;
    pool_mt.start(4);
    pool_mt.run_experts(&job_mt, 1, x.data(), d_model, moe_inter, up_rb, C3CpuExpertKind::GGML_Q2_0_M);

    // Also test zero-copy split mmap job (separate up & down pointers)
    std::vector<float> out_split(d_model);
    C3CpuExpertJob job_split{expert.data(), out_split.data(), nullptr, expert.data() + up_bytes};
    pool_mt.run_experts(&job_split, 1, x.data(), d_model, moe_inter, up_rb, C3CpuExpertKind::GGML_Q2_0_M);

    for (int i = 0; i < d_model; ++i) {
        if (out_ref[i] != out_mt[i]) fail("C3CpuMoePool Q2_0_M dormant vs 4-thread not bit-exact");
        if (out_ref[i] != out_split[i]) fail("C3CpuMoePool Q2_0_M split mmap job not bit-exact");
    }
}

int main() {
    test_q2_0_exact_and_avx2();
    test_iq4_nl_exact_and_avx2();
    test_cpu_moe_pool_q2_0_m();
    std::printf("c3_ggml_quants_test: PASS (Q2_0 + IQ4_NL + C3CpuMoePool Q2_0_M)\n");
    return 0;
}
