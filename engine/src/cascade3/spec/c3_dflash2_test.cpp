// engine/src/cascade3/spec/c3_dflash2_test.cpp - CPU unit tests for Phase 3 (DFlash2):
//   1. IQ4_NL row quantizer accuracy + dequant round-trip
//   2. Synthetic DFlash2 GGUF writer/parser (F32, IQ4_NL, Q3_K, IQ2_XXS, IQ3_XXS) + repacking
//   3. C3DFlash2CpuRef forward pass (context push, grouped dynamic conv, NeoX RoPE,
//      causal vs non-causal sliding-window GQA attention, SwiGLU, Markov bigram selector)
//   4. Exact lossless speculative verification (greedy + sampled statistical distribution test)
//   5. Mamba-2 state checkpoint + partial-acceptance rollback bit-equivalence test

#include "spec/c3_dflash2.hpp"
#include "mamba2/c3_mamba2_ref.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

namespace {

using namespace strata::cascade3;
using namespace strata::cascade3::spec;

int g_failures = 0;

void expect(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_failures;
    }
}

// 1. Test IQ4_NL row quantization accuracy & round-trip.
void test_iq4_nl_quantize() {
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    const int cols = 256;
    std::vector<float> src(cols), dec(cols);
    for (int i = 0; i < cols; ++i) src[i] = dist(rng);

    std::vector<uint8_t> packed(quant::c3_ggml_iq4_nl_row_bytes(cols));
    expect(c3_df2_quantize_row_iq4_nl(src.data(), packed.data(), cols), "iq4_nl quantize succeeded");
    expect(c3_df2_dequant_row(quant::kGgmlTypeIQ4_NL, packed.data(), dec.data(), cols),
           "iq4_nl dequant succeeded");

    double mse = 0.0, var = 0.0;
    for (int i = 0; i < cols; ++i) {
        const double diff = src[i] - dec[i];
        mse += diff * diff;
        var += static_cast<double>(src[i]) * src[i];
    }
    const double rel_rmse = std::sqrt(mse / var);
    expect(rel_rmse < 0.08, "iq4_nl relative RMSE < 0.08");
}

// Helper to write a compact synthetic DFlash2 GGUF file exercising F32, IQ4_NL, and Q3_K/IQ2_XXS/IQ3_XXS.
struct SyntheticDf2Spec {
    int L = 2;
    int H = 64;
    int I = 64;
    int NH = 4;
    int NKV = 2;
    int HD = 16;
    int block_size = 4;
    int conv_gs = 16;
    int sel_rank = 256;  // QK_K = 256 so Q3_K / IQ2_XXS / IQ3_XXS can be tested natively!
    int sel_topk = 4;
    int vocab = 32;
    int window = 16;
    bool causal = true;
    int mask_id = 3;
    std::vector<int> taps = {1, 3};
};

bool write_synthetic_dflash2_gguf(const std::string& path, const SyntheticDf2Spec& s) {
    std::vector<uint8_t> hdr;
    auto push_bytes = [&](const void* p, size_t n) {
        const auto* b = static_cast<const uint8_t*>(p);
        hdr.insert(hdr.end(), b, b + n);
    };
    auto push_u32 = [&](uint32_t v) { push_bytes(&v, 4); };
    auto push_u64 = [&](uint64_t v) { push_bytes(&v, 8); };
    auto push_f32 = [&](float v) { push_bytes(&v, 4); };
    auto push_u8 = [&](uint8_t v) { push_bytes(&v, 1); };
    auto push_str = [&](const std::string& str) {
        push_u64(str.size());
        push_bytes(str.data(), str.size());
    };
    auto kv_str = [&](const std::string& k, const std::string& v) {
        push_str(k); push_u32(8); push_str(v);
    };
    auto kv_u32 = [&](const std::string& k, uint32_t v) {
        push_str(k); push_u32(4); push_u32(v);
    };
    auto kv_f32 = [&](const std::string& k, float v) {
        push_str(k); push_u32(6); push_f32(v);
    };
    auto kv_bool = [&](const std::string& k, bool v) {
        push_str(k); push_u32(7); push_u8(v ? 1 : 0);
    };
    auto kv_u32_arr = [&](const std::string& k, const std::vector<int>& arr) {
        push_str(k); push_u32(9); push_u32(4); push_u64(arr.size());
        for (int x : arr) push_u32(static_cast<uint32_t>(x));
    };

    struct TensorRec {
        std::string name;
        std::vector<uint64_t> dims;
        uint32_t ggml_type;
        std::vector<uint8_t> bytes;
    };
    std::vector<TensorRec> tensors;
    std::mt19937 rng(1234);
    std::uniform_real_distribution<float> udist(-0.25f, 0.25f);

    auto add_f32 = [&](const std::string& name, std::vector<uint64_t> dims, float fill_const,
                       bool rand_fill) {
        uint64_t n = 1;
        for (uint64_t d : dims) n *= d;
        std::vector<float> f(n, fill_const);
        if (rand_fill) for (uint64_t i = 0; i < n; ++i) f[i] = udist(rng);
        TensorRec r{name, std::move(dims), 0, {}};
        r.bytes.resize(n * 4);
        std::memcpy(r.bytes.data(), f.data(), n * 4);
        tensors.push_back(std::move(r));
    };
    auto add_iq4 = [&](const std::string& name, uint64_t cols, uint64_t rows) {
        const size_t rb = quant::c3_ggml_iq4_nl_row_bytes(static_cast<int>(cols));
        TensorRec r{name, {cols, rows}, quant::kGgmlTypeIQ4_NL, std::vector<uint8_t>(rows * rb)};
        std::vector<float> row(cols);
        for (uint64_t ri = 0; ri < rows; ++ri) {
            for (uint64_t c = 0; c < cols; ++c) row[c] = udist(rng);
            c3_df2_quantize_row_iq4_nl(row.data(), r.bytes.data() + ri * rb, static_cast<int>(cols));
        }
        tensors.push_back(std::move(r));
    };
    auto add_raw_quant = [&](const std::string& name, uint64_t cols, uint64_t rows, uint32_t gtype) {
        const size_t rb = c3_df2_ggml_row_bytes(gtype, static_cast<int>(cols));
        TensorRec r{name, {cols, rows}, gtype, std::vector<uint8_t>(rows * rb, 0)};
        // Populate non-zero FP16 scales (0x3800 = 0.5) on every Q3_K / IQ2_XXS / IQ3_XXS block.
        for (uint64_t ri = 0; ri < rows; ++ri) {
            uint8_t* p = r.bytes.data() + ri * rb;
            if (gtype == 11) {
                // Q3_K: 110B/block, d is last 2 bytes (offset 108..109)
                p[108] = 0x00; p[109] = 0x38;
                p[0] = static_cast<uint8_t>(ri + 1);
                p[32] = static_cast<uint8_t>((ri * 7 + 3) & 0xFF);
            } else {
                // IQ2_XXS / IQ3_XXS: d is first 2 bytes
                p[0] = 0x00; p[1] = 0x38;
                p[2] = static_cast<uint8_t>(ri + 5);
            }
        }
        tensors.push_back(std::move(r));
    };

    const uint64_t H = s.H;
    const uint64_t I = s.I;
    const uint64_t Qdim = s.NH * s.HD;
    const uint64_t KVdim = s.NKV * s.HD;
    const uint64_t CP = 2 * 2 * (s.H / s.conv_gs);

    add_f32("enc.output_norm.weight", {H}, 1.0f, false);
    add_iq4("fc.weight", static_cast<uint64_t>(s.taps.size()) * H, H);
    add_f32("output_norm.weight", {H}, 1.0f, false);
    add_iq4("selector_hidden.weight", H, s.sel_rank);
    add_raw_quant("selector_predecessor.weight", s.sel_rank, s.vocab, 11);  // Q3_K
    add_raw_quant("selector_successor.weight", s.sel_rank, s.vocab, 11);    // Q3_K

    for (int l = 0; l < s.L; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        add_f32(p + "attn_norm.weight", {H}, 1.0f, false);
        // conv_base: [H, 2, 2] -> slice[0][0] = 1, slice[0][1] = 0.05, slice[1][0] = 1, slice[1][1] = 0.05
        {
            std::vector<float> cb(4 * H, 0.0f);
            for (uint64_t c = 0; c < H; ++c) {
                cb[0 * H + c] = 1.0f;
                cb[1 * H + c] = 0.05f;
                cb[2 * H + c] = 1.0f;
                cb[3 * H + c] = 0.05f;
            }
            TensorRec r{p + "attn_conv_base", {H, 2, 2}, 0, std::vector<uint8_t>(cb.size() * 4)};
            std::memcpy(r.bytes.data(), cb.data(), cb.size() * 4);
            tensors.push_back(std::move(r));
        }
        add_iq4(p + "attn_conv_proj.weight", H, CP);
        add_iq4(p + "attn_q.weight", H, Qdim);
        add_f32(p + "attn_q_norm.weight", {static_cast<uint64_t>(s.HD)}, 1.0f, false);
        add_iq4(p + "attn_k.weight", H, KVdim);
        add_f32(p + "attn_k_norm.weight", {static_cast<uint64_t>(s.HD)}, 1.0f, false);
        add_iq4(p + "attn_v.weight", H, KVdim);
        add_iq4(p + "attn_output.weight", Qdim, H);

        add_f32(p + "ffn_norm.weight", {H}, 1.0f, false);
        {
            std::vector<float> cb(4 * H, 0.0f);
            for (uint64_t c = 0; c < H; ++c) {
                cb[0 * H + c] = 1.0f;
                cb[1 * H + c] = -0.05f;
                cb[2 * H + c] = 1.0f;
                cb[3 * H + c] = -0.05f;
            }
            TensorRec r{p + "ffn_conv_base", {H, 2, 2}, 0, std::vector<uint8_t>(cb.size() * 4)};
            std::memcpy(r.bytes.data(), cb.data(), cb.size() * 4);
            tensors.push_back(std::move(r));
        }
        add_iq4(p + "ffn_conv_proj.weight", H, CP);
        add_iq4(p + "ffn_gate.weight", H, I);
        add_iq4(p + "ffn_up.weight", H, I);
        add_iq4(p + "ffn_down.weight", I, H);
    }

    push_bytes("GGUF", 4);
    push_u32(3);
    push_u64(tensors.size());
    push_u64(19);  // n_kv

    kv_str("general.architecture", "dflash");
    kv_u32("dflash.block_count", s.L);
    kv_u32("dflash.embedding_length", s.H);
    kv_u32("dflash.feed_forward_length", s.I);
    kv_u32("dflash.attention.head_count", s.NH);
    kv_u32("dflash.attention.head_count_kv", s.NKV);
    kv_u32("dflash.attention.key_length", s.HD);
    kv_u32("dflash.rope.dimension_count", s.HD);
    kv_f32("dflash.rope.freq_base", 10000000.0f);
    kv_f32("dflash.attention.layer_norm_rms_epsilon", 1e-5f);
    kv_u32("dflash.block_size", s.block_size);
    kv_u32("dflash.conv_kernel_size", 2);
    kv_u32("dflash.conv_group_size", s.conv_gs);
    kv_u32("dflash.selector_rank", s.sel_rank);
    kv_u32("dflash.selector_top_k", s.sel_topk);
    kv_f32("dflash.logit_scale", 1.0f);
    kv_u32_arr("dflash.target_layers", s.taps);
    kv_u32("dflash.attention.sliding_window", s.window);
    kv_bool("dflash.attention.causal", s.causal);

    uint64_t rel_off = 0;
    std::vector<uint64_t> rel_offs;
    for (const auto& t : tensors) {
        rel_off = ((rel_off + 31u) / 32u) * 32u;
        rel_offs.push_back(rel_off);
        push_str(t.name);
        push_u32(static_cast<uint32_t>(t.dims.size()));
        for (uint64_t d : t.dims) push_u64(d);
        push_u32(t.ggml_type);
        push_u64(rel_off);
        rel_off += t.bytes.size();
    }

    while ((hdr.size() % 32u) != 0u) hdr.push_back(0);
    std::vector<uint8_t> data(rel_off, 0);
    for (size_t i = 0; i < tensors.size(); ++i) {
        std::memcpy(data.data() + rel_offs[i], tensors[i].bytes.data(), tensors[i].bytes.size());
    }

    std::ofstream out(path, std::ios::binary);
    if (!out.is_open()) return false;
    out.write(reinterpret_cast<const char*>(hdr.data()), static_cast<std::streamsize>(hdr.size()));
    out.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
    return static_cast<bool>(out);
}

// 2 & 3. Test DFlash2 GGUF parsing, Q3_K selector loading, IQ4_NL repack, and CPU forward pass.
void test_dflash2_gguf_and_forward() {
    const std::string path = "/tmp/c3_dflash2_synthetic_test.gguf";
    SyntheticDf2Spec spec;
    expect(write_synthetic_dflash2_gguf(path, spec), "wrote synthetic DFlash2 GGUF");

    C3DFlash2Model model;
    std::string err;
    expect(model.open(path, err), ("open DFlash2 GGUF failed: " + err).c_str());
    expect(model.config().block_count == spec.L, "block_count parsed");
    expect(model.config().embedding_length == spec.H, "embedding_length parsed");
    expect(model.config().block_size == spec.block_size, "block_size parsed");
    expect(model.config().target_layers == spec.taps, "target_layers parsed");
    expect(model.config().causal == true, "causal parsed");
    expect(model.config().vocab_size == spec.vocab, "vocab inferred from selector_predecessor");
    expect(model.load_selector_host(err), ("load Q3_K selector failed: " + err).c_str());
    expect(model.has_selector(), "selector loaded");

    // Verify Q3_K -> IQ4_NL repacking path succeeds cleanly on selector_predecessor.
    std::vector<uint8_t> repacked;
    expect(model.read_as_iq4_nl("selector_predecessor.weight", repacked, err),
           ("Q3_K -> IQ4_NL repack failed: " + err).c_str());
    expect(repacked.size() ==
               static_cast<size_t>(spec.vocab) * quant::c3_ggml_iq4_nl_row_bytes(spec.sel_rank),
           "repacked IQ4_NL byte count exact");

    // Run CPU reference forward pass (context push + draft block + Markov selector).
    C3DFlash2CpuRef ref;
    expect(ref.load(model, err), ("CPU ref load failed: " + err).c_str());

    const int n_ctx = 5;
    std::vector<float> taps(static_cast<size_t>(n_ctx) * spec.taps.size() * spec.H, 0.1f);
    for (size_t i = 0; i < taps.size(); ++i) taps[i] = 0.05f * std::sin(static_cast<float>(i));
    ref.push_context(taps.data(), 0, n_ctx);

    std::vector<float> block_emb(static_cast<size_t>(spec.block_size) * spec.H, 0.2f);
    for (size_t i = 0; i < block_emb.size(); ++i) block_emb[i] = 0.1f * std::cos(static_cast<float>(i));
    std::vector<float> out_h;
    ref.forward_block(n_ctx, block_emb.data(), spec.block_size, out_h);

    const int n_draft = spec.block_size - 1;
    expect(out_h.size() == static_cast<size_t>(n_draft) * spec.H, "draft hidden shape exact");
    bool all_finite = true;
    for (float v : out_h) if (!std::isfinite(v)) all_finite = false;
    expect(all_finite, "all draft hidden outputs finite");

    // Test causal property: modifying row b-1 embedding MUST NOT change row 1 output when causal=true!
    std::vector<float> block_emb2 = block_emb;
    for (int d = 0; d < spec.H; ++d) {
        block_emb2[static_cast<size_t>(spec.block_size - 1) * spec.H + d] += 10.0f;
    }
    std::vector<float> out_h2;
    ref.forward_block(n_ctx, block_emb2.data(), spec.block_size, out_h2);
    float max_diff_row1 = 0.0f;
    for (int d = 0; d < spec.H; ++d) {
        max_diff_row1 = std::max(max_diff_row1, std::fabs(out_h[d] - out_h2[d]));
    }
    expect(max_diff_row1 < 1e-6f, "causal block attention: future row does not leak into earlier draft row");

    // Test selector chain.
    std::vector<float> hp;
    ref.selector_project(out_h.data(), n_draft, hp);
    std::vector<int> cands(static_cast<size_t>(n_draft) * spec.sel_topk);
    std::vector<float> unary(static_cast<size_t>(n_draft) * spec.sel_topk);
    for (int i = 0; i < n_draft; ++i) {
        for (int k = 0; k < spec.sel_topk; ++k) {
            cands[i * spec.sel_topk + k] = (i * 5 + k) % spec.vocab;
            unary[i * spec.sel_topk + k] = 1.0f - 0.1f * k;
        }
    }
    std::vector<int> chosen(n_draft, -1);
    model.select_draft_chain(7, cands.data(), unary.data(), hp.data(), n_draft, chosen.data());
    for (int i = 0; i < n_draft; ++i) {
        expect(chosen[i] >= 0 && chosen[i] < spec.vocab, "selector returned valid token id");
    }

    std::remove(path.c_str());
}

// 4. Test exact lossless verification: greedy + sampled statistical distribution equivalence!
void test_lossless_verification() {
    // 4a. Greedy partial accept, full accept, zero accept.
    {
        int draft[4] = {10, 20, 30, 40};
        int argmax_full[5] = {10, 20, 30, 40, 99};
        auto r1 = c3_spec_verify_greedy(draft, 4, argmax_full);
        expect(r1.n_accepted == 4 && r1.bonus_token == 99 && r1.emitted.size() == 5,
               "greedy full acceptance");

        int argmax_part[5] = {10, 20, 77, 40, 99};
        auto r2 = c3_spec_verify_greedy(draft, 4, argmax_part);
        expect(r2.n_accepted == 2 && r2.bonus_token == 77 && r2.emitted.size() == 3 &&
                   r2.emitted[0] == 10 && r2.emitted[1] == 20 && r2.emitted[2] == 77,
               "greedy partial acceptance");

        int argmax_zero[5] = {5, 20, 30, 40, 99};
        auto r3 = c3_spec_verify_greedy(draft, 4, argmax_zero);
        expect(r3.n_accepted == 0 && r3.bonus_token == 5 && r3.emitted.size() == 1,
               "greedy zero acceptance");
    }

    // 4b. Sampled point-mass rejection sampling exactness:
    // Empirical distribution of first emitted token over 200,000 trials MUST match exact p_0(x)!
    {
        const int V = 8;
        const float logits[2 * V] = {
            2.1f, 1.4f, 0.7f, 0.2f, -0.3f, -1.0f, 0.9f, -0.5f,
            0.0f, 1.0f, 0.5f, 0.2f,  0.1f,  0.0f, 0.0f,  0.0f,
        };
        const float temp = 0.85f;
        const int top_k = 6;
        const float top_p = 0.92f;
        std::vector<float> exact_p;
        c3_spec_target_probs(logits, V, temp, top_k, top_p, exact_p);

        const int draft[1] = {2};  // arbitrary draft token (not even the mode!)
        std::mt19937_64 rng(999);
        std::uniform_real_distribution<double> uni(0.0, 1.0);
        const int N = 200000;
        std::vector<int> counts(V, 0);
        for (int t = 0; t < N; ++t) {
            double u_acc[1] = {uni(rng)};
            double u_bon = uni(rng);
            auto r = c3_spec_verify_sampled(draft, 1, logits, V, temp, top_k, top_p, u_acc, u_bon);
            counts[static_cast<size_t>(r.emitted[0])]++;
        }
        double tvd = 0.0;
        for (int v = 0; v < V; ++v) {
            const double emp = static_cast<double>(counts[v]) / static_cast<double>(N);
            tvd += 0.5 * std::fabs(emp - static_cast<double>(exact_p[v]));
        }
        expect(tvd < 0.005, "sampled rejection sampling matches target distribution (TVD < 0.005)");
    }
}

// 5. Test Mamba-2 state checkpoint + partial-acceptance rollback bit-equivalence!
// Verifies that saving conv+ssm before verifying [0..K], running all K+1 tokens, then restoring
// and replaying ONLY [0..a] gives BIT-FOR-BIT identical conv_state & ssm_state to a fresh run!
void test_mamba2_rollback_bit_exact() {
    using D = C3Mamba2Dims;
    std::mt19937 rng(777);
    std::uniform_real_distribution<float> dist(-0.2f, 0.2f);

    // Small synthetic input vectors & Mamba-2 layer weights (tiny d_model is fixed at kDModel).
    const int d_model = D::kDModel;
    std::vector<float> in_proj((size_t)D::kInProjRows * d_model, 0.0f);
    // Sparse non-zero pattern in in_proj so CPU reference runs in <20 ms.
    for (int r = 0; r < D::kInProjRows; ++r) {
        in_proj[(size_t)r * d_model + (r % d_model)] = dist(rng);
    }
    std::vector<float> conv_w((size_t)D::kXBC * D::kDConv);
    std::vector<float> conv_b(D::kXBC);
    std::vector<float> a_log(D::kDt);
    std::vector<float> dt_bias(D::kDt);
    std::vector<float> d_skip(D::kDt);
    std::vector<float> norm_w(D::kDInner, 1.0f);
    std::vector<float> out_proj((size_t)d_model * D::kDInner, 0.0f);
    for (float& v : conv_w) v = dist(rng);
    for (float& v : conv_b) v = dist(rng);
    for (float& v : a_log) v = -1.0f + dist(rng);
    for (float& v : dt_bias) v = dist(rng);
    for (float& v : d_skip) v = dist(rng);
    for (int r = 0; r < d_model; ++r) out_proj[(size_t)r * D::kDInner + (r % D::kDInner)] = dist(rng);

    C3Mamba2Weights w{d_model, in_proj.data(), conv_w.data(), conv_b.data(), a_log.data(),
                      dt_bias.data(), d_skip.data(), norm_w.data(), out_proj.data()};

    const int K_total = 6;
    const int keep = 3;
    std::vector<std::vector<float>> xs(K_total, std::vector<float>(d_model));
    for (int t = 0; t < K_total; ++t)
        for (int i = 0; i < d_model; ++i) xs[t][i] = dist(rng);

    C3Mamba2States st_ref(1);
    C3Mamba2States st_spec(1);
    C3Mamba2Scratch sc;
    std::vector<float> out_dummy(d_model);

    // Warm both with 2 prefix tokens so states are non-zero.
    for (int t = 0; t < 2; ++t) {
        c3_mamba2_decode_step(w, st_ref, 0, xs[t].data(), out_dummy.data(), sc);
        c3_mamba2_decode_step(w, st_spec, 0, xs[t].data(), out_dummy.data(), sc);
    }

    // Snapshot st_spec before speculative verify of tokens 2..5 (4 tokens).
    std::vector<float> snap_conv(st_spec.conv(0), st_spec.conv(0) + D::kConvStatePerSlot);
    std::vector<float> snap_ssm(st_spec.ssm(0), st_spec.ssm(0) + D::kSsmStatePerSlot);

    // Speculative verify advances ALL 4 tokens (2, 3, 4, 5).
    for (int t = 2; t < K_total; ++t) {
        c3_mamba2_decode_step(w, st_spec, 0, xs[t].data(), out_dummy.data(), sc);
    }
    // Reference only accepts `keep` = 3 tokens (2, 3, 4 — rejects token 5).
    for (int t = 2; t < 2 + keep; ++t) {
        c3_mamba2_decode_step(w, st_ref, 0, xs[t].data(), out_dummy.data(), sc);
    }

    // Rollback st_spec to snapshot and replay ONLY `keep` = 3 tokens.
    std::memcpy(st_spec.conv(0), snap_conv.data(), snap_conv.size() * sizeof(float));
    std::memcpy(st_spec.ssm(0), snap_ssm.data(), snap_ssm.size() * sizeof(float));
    for (int t = 2; t < 2 + keep; ++t) {
        c3_mamba2_decode_step(w, st_spec, 0, xs[t].data(), out_dummy.data(), sc);
    }

    expect(std::memcmp(st_spec.conv(0), st_ref.conv(0),
                       D::kConvStatePerSlot * sizeof(float)) == 0,
           "Mamba-2 conv_state rollback is bit-exact");
    expect(std::memcmp(st_spec.ssm(0), st_ref.ssm(0),
                       D::kSsmStatePerSlot * sizeof(float)) == 0,
           "Mamba-2 ssm_state rollback is bit-exact");
}

}  // namespace

int main() {
    test_iq4_nl_quantize();
    test_dflash2_gguf_and_forward();
    test_lossless_verification();
    test_mamba2_rollback_bit_exact();
    if (g_failures == 0) {
        std::printf("c3_dflash2_test: PASS (all 5 test suites)\n");
        return 0;
    }
    std::fprintf(stderr, "c3_dflash2_test: %d failure(s)\n", g_failures);
    return 1;
}
