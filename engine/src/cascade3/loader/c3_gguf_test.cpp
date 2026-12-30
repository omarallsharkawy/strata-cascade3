// engine/src/cascade3/loader/c3_gguf_test.cpp - Synthetic GGUF v3 parser + nemotron_h_moe
// tensor mapping + 3D expert splitting unit test.
#include "c3_gguf.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

using namespace strata::cascade3::loader;
using namespace strata::cascade3::quant;

static void fail(const char* msg) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    std::exit(1);
}

static void push_u32(std::vector<uint8_t>& b, uint32_t v) {
    for (int i = 0; i < 4; ++i) b.push_back(static_cast<uint8_t>((v >> (i * 8)) & 0xFFu));
}
static void push_u64(std::vector<uint8_t>& b, uint64_t v) {
    for (int i = 0; i < 8; ++i) b.push_back(static_cast<uint8_t>((v >> (i * 8)) & 0xFFu));
}
static void push_str(std::vector<uint8_t>& b, const std::string& s) {
    push_u64(b, s.size());
    b.insert(b.end(), s.begin(), s.end());
}

int main() {
    // Build a minimal GGUF v3 buffer with:
    //  - KV: general.architecture = "nemotron_h_moe", general.alignment = 32
    //  - Tensors:
    //    1. token_embd.weight       [64, 4]      IQ4_NL  (4 * 36 = 144 B)
    //    2. blk.0.ssm_a             [1, 64]      F32     (256 B, negative values)
    //    3. blk.0.ssm_conv1d.weight [4, 64]      F32     (1024 B)
    //    4. blk.1.ffn_up_exps.weight   [64, 64, 3] Q2_0   (3 * 64 * 18 = 3456 B)
    //    5. blk.1.ffn_down_exps.weight [64, 64, 3] IQ4_NL (3 * 64 * 36 = 6912 B)
    std::vector<uint8_t> buf;
    buf.insert(buf.end(), {'G', 'G', 'U', 'F'});
    push_u32(buf, 3);  // version
    push_u64(buf, 5);  // n_tensors
    push_u64(buf, 2);  // n_kv

    push_str(buf, "general.architecture");
    push_u32(buf, 8);
    push_str(buf, "nemotron_h_moe");

    push_str(buf, "general.alignment");
    push_u32(buf, 4);
    push_u32(buf, 32);

    auto add_tensor = [&](const std::string& name, std::initializer_list<uint64_t> dims,
                          uint32_t gtype, uint64_t rel_off) {
        push_str(buf, name);
        push_u32(buf, static_cast<uint32_t>(dims.size()));
        for (uint64_t d : dims) push_u64(buf, d);
        push_u32(buf, gtype);
        push_u64(buf, rel_off);
    };

    uint64_t off = 0;
    const uint64_t off_embd = off; off += 160;   // 144 aligned up to 32
    const uint64_t off_ssma = off; off += 256;
    const uint64_t off_conv = off; off += 1024;
    const uint64_t off_up   = off; off += 3456;
    const uint64_t off_down = off; off += 6912;

    add_tensor("token_embd.weight", {64, 4}, kGgmlTypeIQ4_NL, off_embd);
    add_tensor("blk.0.ssm_a", {1, 64}, kGgmlTypeF32, off_ssma);
    add_tensor("blk.0.ssm_conv1d.weight", {4, 64}, kGgmlTypeF32, off_conv);
    add_tensor("blk.1.ffn_up_exps.weight", {64, 64, 3}, kGgmlTypeQ2_0, off_up);
    add_tensor("blk.1.ffn_down_exps.weight", {64, 64, 3}, kGgmlTypeIQ4_NL, off_down);

    const uint64_t data_start = (buf.size() + 31u) & ~31ull;
    buf.resize(static_cast<size_t>(data_start + off), 0);

    C3GgufFile gf;
    std::string err;
    auto reader = [&](uint64_t pos, void* dst, size_t n, std::string& e) {
        if (pos + n > buf.size()) { e = "oob"; return false; }
        std::memcpy(dst, buf.data() + pos, n);
        return true;
    };
    if (!c3_gguf_parse(buf.size(), reader, gf, err)) {
        std::fprintf(stderr, "parse failed: %s\n", err.c_str());
        return 1;
    }
    if (gf.architecture != "nemotron_h_moe") fail("wrong arch");
    if (gf.data_start != data_start) fail("wrong data_start");
    // 3 trunk + 3*2 experts = 9 mapped entries
    if (gf.tensors.size() != 9) fail("expected 9 mapped tensors");

    std::unordered_map<std::string, C3GgufTensor> by_name;
    for (const auto& t : gf.tensors) by_name[t.hf_name] = t;

    if (!by_name.count("backbone.embeddings.weight")) fail("missing embed");
    if (by_name["backbone.embeddings.weight"].rows != 4 || by_name["backbone.embeddings.weight"].cols != 64)
        fail("embed dims wrong");

    const auto& ssma = by_name.at("backbone.layers.0.mixer.A_log");
    if (!ssma.is_ssm_a_neg_exp || ssma.rows != 64 || ssma.cols != 1) fail("ssm_a mapping wrong");

    const auto& conv = by_name.at("backbone.layers.0.mixer.conv1d.weight");
    if (conv.rows != 256 || conv.cols != 1) fail("conv1d flat mapping wrong");

    const auto& u2 = by_name.at("backbone.layers.1.mixer.experts.2.up_proj.weight");
    if (u2.ggml_type != kGgmlTypeQ2_0 || u2.data_bytes != 64u * 18u ||
        u2.data_offset != data_start + off_up + 2u * 64u * 18u)
        fail("expert 2 up_proj offset/size wrong");

    const auto& d1 = by_name.at("backbone.layers.1.mixer.experts.1.down_proj.weight");
    if (d1.ggml_type != kGgmlTypeIQ4_NL || d1.data_bytes != 64u * 36u ||
        d1.data_offset != data_start + off_down + 1u * 64u * 36u)
        fail("expert 1 down_proj offset/size wrong");

    std::printf("c3_gguf_test: PASS (GGUF v3 + nemotron_h_moe + Q2_0_M expert split)\n");
    return 0;
}
