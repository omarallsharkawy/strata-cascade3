// engine/src/cascade3/spec/c3_dflash2.hpp - DFlash2 speculative drafter for Cascade-3:
//   - GGUF v2/v3 parser for `general.architecture = "dflash"` (e.g.
//     ARRANCORE/DFlash2-Cascade-3-30B-A3B-SWIM-VRAMfree-M-GGUF.gguf)
//   - Row-wise GGML dequantization via strata::quant::dequant_row (Q3_K, IQ2_XXS, IQ3_XXS,
//     IQ4_NL, Q4_0, Q4_K, Q6_K, Q8_0, F16, BF16, F32) + IQ4_NL row quantizer
//   - Host-side Markov bigram candidate selector (keeps the 28.8 MiB Q3_K predecessor/successor
//     codebooks in RAM — 0 MiB VRAM, <0.02 ms per round)
//   - CPU FP32 reference forward pass (grouped dynamic conv + NeoX RoPE + GQA sliding-window
//     attention + SwiGLU + selector) for unit testing and parity verification
//   - Exact lossless speculative verification (greedy + point-mass rejection sampling)
#pragma once

#include "../loader/c3_gguf.hpp"
#include "../quant/c3_ggml_quants.hpp"
#include "strata/quant/dequant.hpp"
#include "strata/quant/fp16.hpp"
#include "strata/quant/types.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <string>
#include <unordered_map>
#include <vector>

namespace strata::cascade3::spec {

inline constexpr int kC3Df2MaxLayers = 8;
inline constexpr int kC3Df2MaxTaps = 8;
inline constexpr int kC3Df2MaxBlock = 8;
inline constexpr int kC3Df2MaxTopK = 32;

struct C3DFlash2Config {
    int block_count = 5;
    int embedding_length = 2688;
    int feed_forward_length = 7168;
    int head_count = 32;
    int head_count_kv = 2;
    int head_dim = 128;
    int rope_dim = 128;
    float rope_freq_base = 10000000.0f;
    float rms_eps = 1e-5f;
    int block_size = 8;
    int conv_kernel_size = 2;
    int conv_group_size = 16;
    int selector_rank = 256;
    int selector_top_k = 16;
    float logit_scale = 1.0f;
    int sliding_window = 2048;
    bool causal = true;
    int mask_token_id = 18;
    int vocab_size = 131072;
    std::vector<int> target_layers;

    int conv_groups() const {
        return conv_group_size > 0 ? embedding_length / conv_group_size : 0;
    }
    int conv_proj_rows() const {
        return 2 * conv_kernel_size * conv_groups();
    }
    int q_dim() const { return head_count * head_dim; }
    int kv_dim() const { return head_count_kv * head_dim; }
    int max_draft() const { return block_size > 1 ? block_size - 1 : 0; }
};

struct C3DFlash2TensorEntry {
    std::string name;
    uint32_t ggml_type = 0;
    uint64_t rows = 0;
    uint64_t cols = 0;
    uint64_t data_offset = 0;  // absolute byte offset in file
    uint64_t data_bytes = 0;
};

// Byte size of one GGML row of `cols` elements for any type supported by strata::quant or
// dense FP32/FP16/BF16.
inline size_t c3_df2_ggml_row_bytes(uint32_t ggml_type, int cols) {
    if (cols <= 0) return 0;
    switch (ggml_type) {
    case 0: return static_cast<size_t>(cols) * 4u;   // F32
    case 1: return static_cast<size_t>(cols) * 2u;   // F16
    case 30: return static_cast<size_t>(cols) * 2u;  // BF16
    default: break;
    }
    return strata::quant::row_bytes(static_cast<int>(ggml_type), static_cast<int64_t>(cols));
}

// Dequantizes one row of `cols` elements from GGML storage into FP32.
inline bool c3_df2_dequant_row(uint32_t ggml_type, const uint8_t* src, float* dst, int cols) {
    if (src == nullptr || dst == nullptr || cols <= 0) return false;
    if (ggml_type == 0) {
        std::memcpy(dst, src, static_cast<size_t>(cols) * sizeof(float));
        return true;
    }
    if (ggml_type == 1) {
        for (int i = 0; i < cols; ++i) {
            uint16_t h = 0;
            std::memcpy(&h, src + static_cast<size_t>(i) * 2u, 2u);
            dst[i] = strata::quant::fp16_to_fp32(h);
        }
        return true;
    }
    if (ggml_type == 30) {
        for (int i = 0; i < cols; ++i) {
            uint16_t b = 0;
            std::memcpy(&b, src + static_cast<size_t>(i) * 2u, 2u);
            uint32_t u = static_cast<uint32_t>(b) << 16;
            float f = 0.0f;
            std::memcpy(&f, &u, sizeof(float));
            dst[i] = f;
        }
        return true;
    }
    const auto t = static_cast<strata::quant::Type>(ggml_type);
    if (!strata::quant::can_dequant(t)) return false;
    return strata::quant::dequant_row(t, src, dst, static_cast<int64_t>(cols));
}

// Encodes FP32 -> IEEE-754 FP16 (round-to-nearest-even) for IQ4_NL block scale packing.
inline uint16_t c3_df2_f32_to_fp16(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    const uint32_t sign = (u >> 16) & 0x8000u;
    const int32_t exp = static_cast<int32_t>((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = u & 0x007FFFFFu;
    if (((u >> 23) & 0xFFu) == 0xFFu) {
        return static_cast<uint16_t>(sign | 0x7C00u | (mant ? 0x0200u : 0u));
    }
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant = (mant | 0x00800000u) >> (1 - exp);
        return static_cast<uint16_t>(sign | ((mant + 0x00001000u) >> 13));
    }
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7BFFu);
    const uint32_t rounded = mant + 0x00000FFFu + ((mant >> 13) & 1u);
    if (rounded & 0x00800000u) {
        if (exp + 1 >= 31) return static_cast<uint16_t>(sign | 0x7BFFu);
        return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp + 1) << 10));
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (rounded >> 13));
}

// Quantizes one FP32 row (cols % 32 == 0) into GGML IQ4_NL (type 20, 18 B / 32 weights).
// Used at drafter load time to convert IQ2_XXS / IQ3_XXS / F16 / etc. matrices into IQ4_NL
// so all DFlash2 linear projections share the exact same fast CUDA IQ4_NL kernels.
inline bool c3_df2_quantize_row_iq4_nl(const float* src, uint8_t* dst, int cols) {
    if (src == nullptr || dst == nullptr || !quant::c3_ggml_iq4_nl_cols_ok(cols)) return false;
    const int nb = cols / quant::kC3GgmlIQ4NLGroupSize;
    for (int b = 0; b < nb; ++b) {
        const float* x = src + static_cast<size_t>(b) * quant::kC3GgmlIQ4NLGroupSize;
        uint8_t* blk = dst + static_cast<size_t>(b) * quant::kC3GgmlIQ4NLGroupBytes;
        float amax = 0.0f;
        float max_v = 0.0f;
        for (int i = 0; i < 32; ++i) {
            const float ax = std::fabs(x[i]);
            if (ax > amax) {
                amax = ax;
                max_v = x[i];
            }
        }
        const float d = (amax > 0.0f) ? (max_v / -127.0f) : 0.0f;
        const uint16_t d_h = c3_df2_f32_to_fp16(d);
        const float d_eff = strata::quant::fp16_to_fp32(d_h);
        const float inv_d = (std::fabs(d_eff) > 1e-30f) ? (1.0f / d_eff) : 0.0f;
        blk[0] = static_cast<uint8_t>(d_h & 0xFFu);
        blk[1] = static_cast<uint8_t>(d_h >> 8);
        auto best_idx = [&](float v) -> uint8_t {
            const float scaled = v * inv_d;
            uint8_t best = 0;
            float best_err = std::fabs(scaled - static_cast<float>(quant::kC3Iq4nlValues[0]));
            for (int k = 1; k < 16; ++k) {
                const float err = std::fabs(scaled - static_cast<float>(quant::kC3Iq4nlValues[k]));
                if (err < best_err) {
                    best_err = err;
                    best = static_cast<uint8_t>(k);
                }
            }
            return best;
        };
        for (int j = 0; j < 16; ++j) {
            const uint8_t lo = best_idx(x[j]);
            const uint8_t hi = best_idx(x[j + 16]);
            blk[2 + j] = static_cast<uint8_t>(lo | (hi << 4));
        }
    }
    return true;
}

// Host-side DFlash2 GGUF package reader + RAM-resident Markov bigram selector codebooks.
class C3DFlash2Model {
public:
    bool open(const std::string& path, std::string& err) {
        std::ifstream f(path, std::ios::binary | std::ios::ate);
        if (!f.is_open()) {
            err = "dflash2: failed to open '" + path + "'";
            return false;
        }
        const auto fsz = f.tellg();
        if (fsz < 24) {
            err = "dflash2: GGUF file too small";
            return false;
        }
        file_size_ = static_cast<uint64_t>(fsz);
        f.seekg(0, std::ios::beg);

        auto rd_raw = [&](void* dst, size_t n) -> bool {
            return static_cast<bool>(f.read(reinterpret_cast<char*>(dst), static_cast<std::streamsize>(n)));
        };
        auto rd_u8 = [&](uint8_t& v) { return rd_raw(&v, 1); };
        auto rd_u32 = [&](uint32_t& v) { return rd_raw(&v, 4); };
        auto rd_i32 = [&](int32_t& v) { return rd_raw(&v, 4); };
        auto rd_f32 = [&](float& v) { return rd_raw(&v, 4); };
        auto rd_u64 = [&](uint64_t& v) { return rd_raw(&v, 8); };
        auto rd_str = [&](std::string& s) -> bool {
            uint64_t len = 0;
            if (!rd_u64(len) || len > (1u << 26)) return false;
            s.resize(static_cast<size_t>(len));
            return len == 0 || rd_raw(s.data(), static_cast<size_t>(len));
        };
        auto skip_val = [&](uint32_t vtype, auto& self) -> bool {
            switch (vtype) {
            case 0: case 1: case 7: { uint8_t d; return rd_u8(d); }
            case 2: case 3: { uint16_t d; return rd_raw(&d, 2); }
            case 4: case 5: case 6: { uint32_t d; return rd_u32(d); }
            case 10: case 11: case 12: { uint64_t d; return rd_u64(d); }
            case 8: {
                uint64_t len = 0;
                if (!rd_u64(len)) return false;
                f.seekg(static_cast<std::streamoff>(len), std::ios::cur);
                return static_cast<bool>(f);
            }
            case 9: {
                uint32_t et = 0;
                uint64_t cnt = 0;
                if (!rd_u32(et) || !rd_u64(cnt)) return false;
                size_t esz = 0;
                if (et == 0 || et == 1 || et == 7) esz = 1;
                else if (et == 2 || et == 3) esz = 2;
                else if (et == 4 || et == 5 || et == 6) esz = 4;
                else if (et == 10 || et == 11 || et == 12) esz = 8;
                if (esz > 0) {
                    f.seekg(static_cast<std::streamoff>(cnt * esz), std::ios::cur);
                    return static_cast<bool>(f);
                }
                for (uint64_t i = 0; i < cnt; ++i)
                    if (!self(et, self)) return false;
                return true;
            }
            default: return false;
            }
        };

        char magic[4] = {};
        uint32_t ver = 0;
        uint64_t n_tensors = 0;
        uint64_t n_kv = 0;
        if (!rd_raw(magic, 4) || std::memcmp(magic, "GGUF", 4) != 0 ||
            !rd_u32(ver) || (ver != 2 && ver != 3) || !rd_u64(n_tensors) || !rd_u64(n_kv)) {
            err = "dflash2: invalid GGUF header";
            return false;
        }

        cfg_ = C3DFlash2Config{};
        std::string arch;
        uint64_t alignment = 32;
        for (uint64_t i = 0; i < n_kv; ++i) {
            std::string key;
            uint32_t vt = 0;
            if (!rd_str(key) || !rd_u32(vt)) {
                err = "dflash2: truncated GGUF KV metadata";
                return false;
            }
            auto read_int = [&](int& out) -> bool {
                if (vt == 4) { uint32_t v; if (!rd_u32(v)) return false; out = static_cast<int>(v); return true; }
                if (vt == 5) { int32_t v; if (!rd_i32(v)) return false; out = static_cast<int>(v); return true; }
                if (vt == 10 || vt == 11) { uint64_t v; if (!rd_u64(v)) return false; out = static_cast<int>(v); return true; }
                return false;
            };
            if (key == "general.architecture" && vt == 8) {
                if (!rd_str(arch)) return false;
            } else if (key == "general.alignment") {
                int a = 32;
                if (!read_int(a)) return false;
                if (a > 0) alignment = static_cast<uint64_t>(a);
            } else if (key == "dflash.block_count") {
                if (!read_int(cfg_.block_count)) return false;
            } else if (key == "dflash.embedding_length") {
                if (!read_int(cfg_.embedding_length)) return false;
            } else if (key == "dflash.feed_forward_length") {
                if (!read_int(cfg_.feed_forward_length)) return false;
            } else if (key == "dflash.attention.head_count") {
                if (!read_int(cfg_.head_count)) return false;
            } else if (key == "dflash.attention.head_count_kv") {
                if (!read_int(cfg_.head_count_kv)) return false;
            } else if (key == "dflash.attention.key_length") {
                if (!read_int(cfg_.head_dim)) return false;
            } else if (key == "dflash.rope.dimension_count") {
                if (!read_int(cfg_.rope_dim)) return false;
            } else if (key == "dflash.rope.freq_base" && vt == 6) {
                if (!rd_f32(cfg_.rope_freq_base)) return false;
            } else if (key == "dflash.attention.layer_norm_rms_epsilon" && vt == 6) {
                if (!rd_f32(cfg_.rms_eps)) return false;
            } else if (key == "dflash.block_size") {
                if (!read_int(cfg_.block_size)) return false;
            } else if (key == "dflash.conv_kernel_size") {
                if (!read_int(cfg_.conv_kernel_size)) return false;
            } else if (key == "dflash.conv_group_size") {
                if (!read_int(cfg_.conv_group_size)) return false;
            } else if (key == "dflash.selector_rank") {
                if (!read_int(cfg_.selector_rank)) return false;
            } else if (key == "dflash.selector_top_k") {
                if (!read_int(cfg_.selector_top_k)) return false;
            } else if (key == "dflash.logit_scale" && vt == 6) {
                if (!rd_f32(cfg_.logit_scale)) return false;
            } else if (key == "dflash.attention.sliding_window") {
                if (!read_int(cfg_.sliding_window)) return false;
            } else if (key == "dflash.attention.causal" && vt == 7) {
                uint8_t b = 0;
                if (!rd_u8(b)) return false;
                cfg_.causal = (b != 0);
            } else if (key == "tokenizer.ggml.mask_token_id") {
                if (!read_int(cfg_.mask_token_id)) return false;
            } else if (key == "dflash.target_layers" && vt == 9) {
                uint32_t et = 0;
                uint64_t cnt = 0;
                if (!rd_u32(et) || !rd_u64(cnt) || cnt > kC3Df2MaxTaps) {
                    err = "dflash2: invalid dflash.target_layers";
                    return false;
                }
                cfg_.target_layers.clear();
                for (uint64_t j = 0; j < cnt; ++j) {
                    if (et == 4) { uint32_t v; if (!rd_u32(v)) return false; cfg_.target_layers.push_back(static_cast<int>(v)); }
                    else if (et == 5) { int32_t v; if (!rd_i32(v)) return false; cfg_.target_layers.push_back(static_cast<int>(v)); }
                    else { err = "dflash2: unsupported target_layers element type"; return false; }
                }
            } else {
                if (!skip_val(vt, skip_val)) {
                    err = "dflash2: failed skipping KV '" + key + "'";
                    return false;
                }
            }
        }

        if (arch != "dflash") {
            err = "dflash2: expected general.architecture='dflash', got '" + arch + "'";
            return false;
        }
        if (cfg_.block_count < 1 || cfg_.block_count > kC3Df2MaxLayers ||
            cfg_.target_layers.empty() || cfg_.target_layers.size() > kC3Df2MaxTaps ||
            cfg_.block_size < 2 || cfg_.block_size > kC3Df2MaxBlock ||
            cfg_.conv_kernel_size != 2 || cfg_.conv_group_size <= 0 ||
            (cfg_.embedding_length % cfg_.conv_group_size) != 0 ||
            cfg_.head_count <= 0 || cfg_.head_count_kv <= 0 ||
            (cfg_.head_count % cfg_.head_count_kv) != 0 ||
            cfg_.selector_top_k < 1 || cfg_.selector_top_k > kC3Df2MaxTopK) {
            err = "dflash2: unsupported model geometry in GGUF";
            return false;
        }

        struct RawInfo {
            std::string name;
            uint32_t n_dims;
            uint64_t dims[4];
            uint32_t ggml_type;
            uint64_t rel_off;
        };
        std::vector<RawInfo> raw;
        raw.reserve(static_cast<size_t>(n_tensors));
        for (uint64_t i = 0; i < n_tensors; ++i) {
            RawInfo t{};
            if (!rd_str(t.name) || !rd_u32(t.n_dims) || t.n_dims < 1 || t.n_dims > 4) {
                err = "dflash2: malformed tensor table";
                return false;
            }
            for (uint32_t d = 0; d < 4; ++d) t.dims[d] = 1;
            for (uint32_t d = 0; d < t.n_dims; ++d) {
                if (!rd_u64(t.dims[d])) return false;
            }
            if (!rd_u32(t.ggml_type) || !rd_u64(t.rel_off)) return false;
            raw.push_back(std::move(t));
        }

        const uint64_t cur_pos = static_cast<uint64_t>(f.tellg());
        const uint64_t data_base = ((cur_pos + alignment - 1u) / alignment) * alignment;

        entries_.clear();
        by_name_.clear();
        for (const auto& t : raw) {
            C3DFlash2TensorEntry e{};
            e.name = t.name;
            e.ggml_type = t.ggml_type;
            if (t.n_dims == 1) {
                e.rows = t.dims[0];
                e.cols = 1;
                e.data_bytes = c3_df2_ggml_row_bytes(t.ggml_type, static_cast<int>(t.dims[0]));
            } else if (t.n_dims == 2) {
                e.cols = t.dims[0];
                e.rows = t.dims[1];
                const size_t rb = c3_df2_ggml_row_bytes(t.ggml_type, static_cast<int>(e.cols));
                e.data_bytes = static_cast<uint64_t>(rb) * e.rows;
            } else {
                // 3D/4D conv_base [H, ks, 2, 1]: cols=H, rows=ks*2
                e.cols = t.dims[0];
                e.rows = t.dims[1] * t.dims[2] * t.dims[3];
                const size_t rb = c3_df2_ggml_row_bytes(t.ggml_type, static_cast<int>(e.cols));
                e.data_bytes = static_cast<uint64_t>(rb) * e.rows;
            }
            e.data_offset = data_base + t.rel_off;
            if (e.data_bytes == 0 || e.data_offset + e.data_bytes > file_size_) {
                err = "dflash2: tensor '" + e.name + "' out of bounds or unsupported type " +
                      std::to_string(e.ggml_type);
                return false;
            }
            by_name_[e.name] = entries_.size();
            entries_.push_back(std::move(e));
        }

        // Infer vocab size from selector codebooks if present.
        if (const auto* sp = find("selector_predecessor.weight")) {
            cfg_.vocab_size = static_cast<int>(sp->rows);
        }

        path_ = path;
        return validate_required_tensors_(err);
    }

    const C3DFlash2Config& config() const { return cfg_; }
    const std::string& path() const { return path_; }
    size_t n_tensors() const { return entries_.size(); }

    const C3DFlash2TensorEntry* find(const std::string& name) const {
        const auto it = by_name_.find(name);
        return it == by_name_.end() ? nullptr : &entries_[it->second];
    }

    bool read_raw(const std::string& name, std::vector<uint8_t>& out, std::string& err) const {
        const C3DFlash2TensorEntry* e = find(name);
        if (!e) {
            err = "dflash2: missing tensor '" + name + "'";
            return false;
        }
        std::ifstream f(path_, std::ios::binary);
        if (!f.is_open()) {
            err = "dflash2: cannot reopen '" + path_ + "'";
            return false;
        }
        out.resize(static_cast<size_t>(e->data_bytes));
        f.seekg(static_cast<std::streamoff>(e->data_offset), std::ios::beg);
        if (!f.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(e->data_bytes))) {
            err = "dflash2: short read on '" + name + "'";
            return false;
        }
        return true;
    }

    bool read_f32(const std::string& name, std::vector<float>& out, std::string& err) const {
        const C3DFlash2TensorEntry* e = find(name);
        if (!e) {
            err = "dflash2: missing tensor '" + name + "'";
            return false;
        }
        std::vector<uint8_t> raw;
        if (!read_raw(name, raw, err)) return false;
        if (e->cols == 1) {
            out.resize(static_cast<size_t>(e->rows));
            if (!c3_df2_dequant_row(e->ggml_type, raw.data(), out.data(), static_cast<int>(e->rows))) {
                err = "dflash2: failed dequantizing 1D tensor '" + name + "'";
                return false;
            }
            return true;
        }
        const int rows = static_cast<int>(e->rows);
        const int cols = static_cast<int>(e->cols);
        const size_t rb = c3_df2_ggml_row_bytes(e->ggml_type, cols);
        out.resize(static_cast<size_t>(rows) * static_cast<size_t>(cols));
        for (int r = 0; r < rows; ++r) {
            if (!c3_df2_dequant_row(e->ggml_type, raw.data() + static_cast<size_t>(r) * rb,
                                    out.data() + static_cast<size_t>(r) * cols, cols)) {
                err = "dflash2: failed dequantizing row of '" + name + "'";
                return false;
            }
        }
        return true;
    }

    // Reads a 2D weight matrix as GGML IQ4_NL bytes (native zero-conversion if already IQ4_NL,
    // otherwise dequantizes each row via strata::quant::dequant_row and repacks into IQ4_NL).
    bool read_as_iq4_nl(const std::string& name, std::vector<uint8_t>& out, std::string& err) const {
        const C3DFlash2TensorEntry* e = find(name);
        if (!e) {
            err = "dflash2: missing tensor '" + name + "'";
            return false;
        }
        if (e->ggml_type == quant::kGgmlTypeIQ4_NL) {
            return read_raw(name, out, err);
        }
        std::vector<uint8_t> raw;
        if (!read_raw(name, raw, err)) return false;
        const int rows = static_cast<int>(e->rows);
        const int cols = static_cast<int>(e->cols);
        const size_t src_rb = c3_df2_ggml_row_bytes(e->ggml_type, cols);
        const size_t dst_rb = quant::c3_ggml_iq4_nl_row_bytes(cols);
        if (src_rb == 0 || dst_rb == 0) {
            err = "dflash2: matrix '" + name + "' cols=" + std::to_string(cols) +
                  " incompatible with IQ4_NL";
            return false;
        }
        out.resize(static_cast<size_t>(rows) * dst_rb);
        std::vector<float> row_f32(static_cast<size_t>(cols));
        for (int r = 0; r < rows; ++r) {
            if (!c3_df2_dequant_row(e->ggml_type, raw.data() + static_cast<size_t>(r) * src_rb,
                                    row_f32.data(), cols) ||
                !c3_df2_quantize_row_iq4_nl(row_f32.data(),
                                            out.data() + static_cast<size_t>(r) * dst_rb, cols)) {
                err = "dflash2: failed repacking '" + name + "' to IQ4_NL";
                return false;
            }
        }
        return true;
    }

    // Loads selector predecessor & successor codebooks into host RAM (~28.8 MiB for Q3_K).
    bool load_selector_host(std::string& err) {
        const auto* sp = find("selector_predecessor.weight");
        const auto* ss = find("selector_successor.weight");
        if (!sp || !ss) {
            has_selector_ = false;
            return true;
        }
        pred_type_ = sp->ggml_type;
        succ_type_ = ss->ggml_type;
        pred_row_bytes_ = c3_df2_ggml_row_bytes(pred_type_, cfg_.selector_rank);
        succ_row_bytes_ = c3_df2_ggml_row_bytes(succ_type_, cfg_.selector_rank);
        if (pred_row_bytes_ == 0 || succ_row_bytes_ == 0) {
            err = "dflash2: unsupported selector codebook quant type";
            return false;
        }
        if (!read_raw("selector_predecessor.weight", pred_raw_, err) ||
            !read_raw("selector_successor.weight", succ_raw_, err))
            return false;
        has_selector_ = true;
        return true;
    }

    bool has_selector() const { return has_selector_; }

    // Runs the Markov bigram candidate selector on host RAM (<0.02 ms per round).
    // cand_ids: [n_draft * top_k], unary: [n_draft * top_k], hp: [n_draft * rank].
    // Writes n_draft chosen token IDs into out_draft.
    void select_draft_chain(int anchor, const int* cand_ids, const float* unary,
                            const float* hp, int n_draft, int* out_draft) const {
        const int top_k = cfg_.selector_top_k;
        const int rank = cfg_.selector_rank;
        if (!has_selector_ || hp == nullptr) {
            for (int i = 0; i < n_draft; ++i) {
                int best_j = 0;
                float best_u = unary[i * top_k];
                for (int k = 1; k < top_k; ++k) {
                    if (unary[i * top_k + k] > best_u) {
                        best_u = unary[i * top_k + k];
                        best_j = k;
                    }
                }
                out_draft[i] = cand_ids[i * top_k + best_j];
            }
            return;
        }

        std::vector<float> row_a(static_cast<size_t>(rank));
        std::vector<float> row_b(static_cast<size_t>(rank));
        std::vector<float> ahp(static_cast<size_t>(rank));
        int pred = anchor;
        for (int i = 0; i < n_draft; ++i) {
            const float* hp_i = hp + static_cast<size_t>(i) * rank;
            const bool pred_ok = (pred >= 0 && pred < cfg_.vocab_size);
            if (pred_ok) {
                c3_df2_dequant_row(pred_type_,
                                   pred_raw_.data() + static_cast<size_t>(pred) * pred_row_bytes_,
                                   row_a.data(), rank);
                for (int d = 0; d < rank; ++d) ahp[d] = row_a[d] * hp_i[d];
            }
            int best_j = 0;
            float best_sc = -std::numeric_limits<float>::infinity();
            for (int k = 0; k < top_k; ++k) {
                const int cid = cand_ids[i * top_k + k];
                float sc = unary[i * top_k + k];
                if (pred_ok && cid >= 0 && cid < cfg_.vocab_size) {
                    c3_df2_dequant_row(succ_type_,
                                       succ_raw_.data() + static_cast<size_t>(cid) * succ_row_bytes_,
                                       row_b.data(), rank);
                    float dot = 0.0f;
                    for (int d = 0; d < rank; ++d) dot += row_b[d] * ahp[d];
                    sc += dot;
                }
                if (sc > best_sc) {
                    best_sc = sc;
                    best_j = k;
                }
            }
            pred = cand_ids[i * top_k + best_j];
            out_draft[i] = pred;
        }
    }

private:
    bool validate_required_tensors_(std::string& err) const {
        const auto req = [&](const std::string& n) -> bool {
            if (!find(n)) {
                err = "dflash2: missing required tensor '" + n + "'";
                return false;
            }
            return true;
        };
        if (!req("enc.output_norm.weight") || !req("fc.weight") || !req("output_norm.weight"))
            return false;
        for (int l = 0; l < cfg_.block_count; ++l) {
            const std::string p = "blk." + std::to_string(l) + ".";
            const char* suffixes[] = {
                "attn_norm.weight", "attn_conv_base", "attn_conv_proj.weight",
                "attn_q.weight", "attn_q_norm.weight", "attn_k.weight", "attn_k_norm.weight",
                "attn_v.weight", "attn_output.weight",
                "ffn_norm.weight", "ffn_conv_base", "ffn_conv_proj.weight",
                "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight",
            };
            for (const char* s : suffixes) {
                if (!req(p + s)) return false;
            }
        }
        return true;
    }

    std::string path_;
    uint64_t file_size_ = 0;
    C3DFlash2Config cfg_;
    std::vector<C3DFlash2TensorEntry> entries_;
    std::unordered_map<std::string, size_t> by_name_;

    bool has_selector_ = false;
    uint32_t pred_type_ = 0;
    uint32_t succ_type_ = 0;
    size_t pred_row_bytes_ = 0;
    size_t succ_row_bytes_ = 0;
    std::vector<uint8_t> pred_raw_;
    std::vector<uint8_t> succ_raw_;
};

// ---- Exact Lossless Speculative Verification ----

struct C3SpecVerifyResult {
    int n_accepted = 0;         // 0..n_draft draft tokens accepted
    int bonus_token = 0;        // guaranteed exact target token at position n_accepted
    std::vector<int> emitted;   // [draft[0..n_accepted-1], bonus_token] (size = n_accepted + 1)
};

// Exact greedy verification: accepts draft[i] iff draft[i] == target_argmax[i].
inline C3SpecVerifyResult c3_spec_verify_greedy(const int* draft, int n_draft,
                                                const int* target_argmax) {
    C3SpecVerifyResult res;
    res.emitted.reserve(static_cast<size_t>(n_draft) + 1u);
    int a = 0;
    for (; a < n_draft; ++a) {
        if (draft[a] != target_argmax[a]) break;
        res.emitted.push_back(draft[a]);
    }
    res.n_accepted = a;
    res.bonus_token = target_argmax[a];
    res.emitted.push_back(res.bonus_token);
    return res;
}

// Computes exact normalized probability distribution from logits after temperature, top_k, top_p.
inline void c3_spec_target_probs(const float* logits, int vocab, float temperature,
                                 int top_k, float top_p, std::vector<float>& probs) {
    probs.assign(static_cast<size_t>(vocab), 0.0f);
    if (vocab <= 0) return;
    if (temperature <= 0.0f) {
        int best = 0;
        for (int i = 1; i < vocab; ++i)
            if (logits[i] > logits[best]) best = i;
        probs[static_cast<size_t>(best)] = 1.0f;
        return;
    }
    const float inv_t = 1.0f / temperature;
    float max_z = -std::numeric_limits<float>::infinity();
    for (int i = 0; i < vocab; ++i) {
        const float z = logits[i] * inv_t;
        if (z > max_z) max_z = z;
    }
    double sum = 0.0;
    for (int i = 0; i < vocab; ++i) {
        const float e = std::exp(logits[i] * inv_t - max_z);
        probs[static_cast<size_t>(i)] = e;
        sum += e;
    }
    const float inv_s = (sum > 0.0) ? static_cast<float>(1.0 / sum) : 0.0f;
    for (int i = 0; i < vocab; ++i) probs[static_cast<size_t>(i)] *= inv_s;

    const bool do_topk = (top_k > 0 && top_k < vocab);
    const bool do_topp = (top_p > 0.0f && top_p < 1.0f);
    if (!do_topk && !do_topp) return;

    std::vector<int> idx(static_cast<size_t>(vocab));
    for (int i = 0; i < vocab; ++i) idx[static_cast<size_t>(i)] = i;
    const int k_keep = do_topk ? top_k : vocab;
    if (do_topk) {
        std::nth_element(idx.begin(), idx.begin() + k_keep, idx.end(),
                         [&](int a, int b) { return probs[a] > probs[b]; });
        idx.resize(static_cast<size_t>(k_keep));
    }
    if (do_topp) {
        std::sort(idx.begin(), idx.end(), [&](int a, int b) { return probs[a] > probs[b]; });
        double cum = 0.0;
        size_t cut = 0;
        for (; cut < idx.size(); ++cut) {
            cum += probs[idx[cut]];
            if (cum >= static_cast<double>(top_p)) {
                ++cut;
                break;
            }
        }
        if (cut < 1) cut = 1;
        idx.resize(cut);
    }
    std::vector<float> filtered(static_cast<size_t>(vocab), 0.0f);
    double fsum = 0.0;
    for (int id : idx) {
        filtered[static_cast<size_t>(id)] = probs[static_cast<size_t>(id)];
        fsum += probs[static_cast<size_t>(id)];
    }
    const float inv_fs = (fsum > 0.0) ? static_cast<float>(1.0 / fsum) : 0.0f;
    for (int id : idx) filtered[static_cast<size_t>(id)] *= inv_fs;
    probs.swap(filtered);
}

// Exact lossless sampled verification (Leviathan et al. with deterministic draft point-mass q(d)=1):
//   - For i = 0..n_draft-1: accept draft[i] with probability p_i(draft[i]).
//   - On first rejection at i: sample bonus from residual distribution p_i'(x) = p_i(x)/(1-p_i(d))
//     for x != d, 0 for x == d.
//   - If all n_draft accepted: sample bonus from p_{n_draft}(x).
// Theorem: P(emit x) = p_i(x) for every x in vocab — 100% lossless!
// u_accept[0..n_draft-1] and u_bonus in [0, 1) are uniform random draws.
inline C3SpecVerifyResult c3_spec_verify_sampled(const int* draft, int n_draft,
                                                 const float* logits_rows, int vocab,
                                                 float temperature, int top_k, float top_p,
                                                 const double* u_accept, double u_bonus) {
    C3SpecVerifyResult res;
    res.emitted.reserve(static_cast<size_t>(n_draft) + 1u);
    std::vector<float> p;

    auto sample_from = [&](const std::vector<float>& dist, int exclude_id, double u) -> int {
        double total = 0.0;
        for (int v = 0; v < vocab; ++v)
            if (v != exclude_id) total += dist[static_cast<size_t>(v)];
        if (total <= 0.0) {
            return (exclude_id >= 0 && exclude_id < vocab) ? exclude_id : 0;
        }
        const double target = u * total;
        double cum = 0.0;
        int last_nz = 0;
        for (int v = 0; v < vocab; ++v) {
            if (v == exclude_id) continue;
            const double pv = dist[static_cast<size_t>(v)];
            if (pv > 0.0) {
                last_nz = v;
                cum += pv;
                if (cum > target) return v;
            }
        }
        return last_nz;
    };

    for (int i = 0; i < n_draft; ++i) {
        c3_spec_target_probs(logits_rows + static_cast<size_t>(i) * vocab, vocab, temperature,
                             top_k, top_p, p);
        const int d = draft[i];
        const double pd = (d >= 0 && d < vocab) ? static_cast<double>(p[static_cast<size_t>(d)]) : 0.0;
        if (u_accept[i] < pd) {
            res.emitted.push_back(d);
            ++res.n_accepted;
        } else {
            res.bonus_token = sample_from(p, d, u_bonus);
            res.emitted.push_back(res.bonus_token);
            return res;
        }
    }

    c3_spec_target_probs(logits_rows + static_cast<size_t>(n_draft) * vocab, vocab, temperature,
                         top_k, top_p, p);
    res.bonus_token = sample_from(p, -1, u_bonus);
    res.emitted.push_back(res.bonus_token);
    return res;
}

// ---- CPU FP32 Reference Forward Pass (unit tests & math oracle) ----

class C3DFlash2CpuRef {
public:
    struct LayerWeights {
        std::vector<float> attn_norm, attn_conv_base, attn_conv_proj;
        std::vector<float> attn_q, attn_q_norm, attn_k, attn_k_norm, attn_v, attn_o;
        std::vector<float> ffn_norm, ffn_conv_base, ffn_conv_proj;
        std::vector<float> ffn_gate, ffn_up, ffn_down;
    };

    bool load(const C3DFlash2Model& model, std::string& err) {
        cfg_ = model.config();
        model_ = &model;
        if (!model.read_f32("enc.output_norm.weight", enc_norm_, err) ||
            !model.read_f32("fc.weight", fc_, err) ||
            !model.read_f32("output_norm.weight", out_norm_, err))
            return false;
        if (model.find("selector_hidden.weight")) {
            if (!model.read_f32("selector_hidden.weight", sel_hidden_, err)) return false;
        }
        layers_.resize(static_cast<size_t>(cfg_.block_count));
        for (int l = 0; l < cfg_.block_count; ++l) {
            const std::string p = "blk." + std::to_string(l) + ".";
            auto& lw = layers_[static_cast<size_t>(l)];
            if (!model.read_f32(p + "attn_norm.weight", lw.attn_norm, err) ||
                !model.read_f32(p + "attn_conv_base", lw.attn_conv_base, err) ||
                !model.read_f32(p + "attn_conv_proj.weight", lw.attn_conv_proj, err) ||
                !model.read_f32(p + "attn_q.weight", lw.attn_q, err) ||
                !model.read_f32(p + "attn_q_norm.weight", lw.attn_q_norm, err) ||
                !model.read_f32(p + "attn_k.weight", lw.attn_k, err) ||
                !model.read_f32(p + "attn_k_norm.weight", lw.attn_k_norm, err) ||
                !model.read_f32(p + "attn_v.weight", lw.attn_v, err) ||
                !model.read_f32(p + "attn_output.weight", lw.attn_o, err) ||
                !model.read_f32(p + "ffn_norm.weight", lw.ffn_norm, err) ||
                !model.read_f32(p + "ffn_conv_base", lw.ffn_conv_base, err) ||
                !model.read_f32(p + "ffn_conv_proj.weight", lw.ffn_conv_proj, err) ||
                !model.read_f32(p + "ffn_gate.weight", lw.ffn_gate, err) ||
                !model.read_f32(p + "ffn_up.weight", lw.ffn_up, err) ||
                !model.read_f32(p + "ffn_down.weight", lw.ffn_down, err))
                return false;
        }
        reset_context();
        return true;
    }

    void reset_context() {
        const size_t ring_elems =
            static_cast<size_t>(cfg_.sliding_window) * static_cast<size_t>(cfg_.kv_dim());
        k_ring_.assign(static_cast<size_t>(cfg_.block_count), std::vector<float>(ring_elems, 0.0f));
        v_ring_.assign(static_cast<size_t>(cfg_.block_count), std::vector<float>(ring_elems, 0.0f));
        ctx_len_ = 0;
    }

    // taps: [n, n_taps * H] FP32.
    void push_context(const float* taps, int pos0, int n) {
        const int H = cfg_.embedding_length;
        const int in_dim = static_cast<int>(cfg_.target_layers.size()) * H;
        const int kv_dim = cfg_.kv_dim();
        const int nkv = cfg_.head_count_kv;
        const int hd = cfg_.head_dim;
        std::vector<float> h(static_cast<size_t>(n) * H);
        matvec_batch_(fc_.data(), taps, h.data(), H, in_dim, n);
        for (int t = 0; t < n; ++t) rmsnorm_(h.data() + t * H, enc_norm_.data(), H, cfg_.rms_eps);

        std::vector<float> k(static_cast<size_t>(n) * kv_dim);
        std::vector<float> v(static_cast<size_t>(n) * kv_dim);
        for (int l = 0; l < cfg_.block_count; ++l) {
            const auto& lw = layers_[static_cast<size_t>(l)];
            matvec_batch_(lw.attn_k.data(), h.data(), k.data(), kv_dim, H, n);
            matvec_batch_(lw.attn_v.data(), h.data(), v.data(), kv_dim, H, n);
            for (int t = 0; t < n; ++t) {
                const int p = pos0 + t;
                const int slot = p % cfg_.sliding_window;
                float* kr = k_ring_[static_cast<size_t>(l)].data() + static_cast<size_t>(slot) * kv_dim;
                float* vr = v_ring_[static_cast<size_t>(l)].data() + static_cast<size_t>(slot) * kv_dim;
                for (int kh = 0; kh < nkv; ++kh) {
                    float* kh_ptr = k.data() + (static_cast<size_t>(t) * nkv + kh) * hd;
                    rmsnorm_(kh_ptr, lw.attn_k_norm.data(), hd, cfg_.rms_eps);
                    rope_neox_(kh_ptr, hd, p, cfg_.rope_freq_base);
                }
                std::memcpy(kr, k.data() + static_cast<size_t>(t) * kv_dim,
                            static_cast<size_t>(kv_dim) * sizeof(float));
                std::memcpy(vr, v.data() + static_cast<size_t>(t) * kv_dim,
                            static_cast<size_t>(kv_dim) * sizeof(float));
            }
        }
        if (pos0 + n > ctx_len_) ctx_len_ = pos0 + n;
    }

    // Runs DFlash2 body on b = block_size embeddings [b, H] at positions [s..s+b-1].
    // Outputs normalized final hidden states for draft rows 1..b-1 into out_hidden [(b-1)*H].
    void forward_block(int s, const float* block_embeds, int b, std::vector<float>& out_hidden) const {
        const int H = cfg_.embedding_length;
        const int I = cfg_.feed_forward_length;
        const int NH = cfg_.head_count;
        const int NKV = cfg_.head_count_kv;
        const int HD = cfg_.head_dim;
        const int Qdim = cfg_.q_dim();
        const int KVdim = cfg_.kv_dim();
        const int cp_rows = cfg_.conv_proj_rows();
        const int groups = cfg_.conv_groups();
        const int gs = cfg_.conv_group_size;

        std::vector<float> h(block_embeds, block_embeds + static_cast<size_t>(b) * H);
        std::vector<float> x(static_cast<size_t>(b) * H);
        std::vector<float> xc(static_cast<size_t>(b) * H);
        std::vector<float> dyn(static_cast<size_t>(b) * cp_rows);
        std::vector<float> q(static_cast<size_t>(b) * Qdim);
        std::vector<float> kn(static_cast<size_t>(b) * KVdim);
        std::vector<float> vn(static_cast<size_t>(b) * KVdim);
        std::vector<float> att_o(static_cast<size_t>(b) * Qdim);
        std::vector<float> o(static_cast<size_t>(b) * H);
        std::vector<float> gate(static_cast<size_t>(b) * I);
        std::vector<float> up(static_cast<size_t>(b) * I);

        const int lo = std::max(0, s - cfg_.sliding_window + 1);
        const int c = std::max(0, std::min(s, ctx_len_) - lo);
        const float inv_sqrt_hd = 1.0f / std::sqrt(static_cast<float>(HD));
        const int gqa_rep = NH / NKV;

        for (int l = 0; l < cfg_.block_count; ++l) {
            const auto& lw = layers_[static_cast<size_t>(l)];

            // Attention sub-block
            std::memcpy(x.data(), h.data(), h.size() * sizeof(float));
            for (int r = 0; r < b; ++r) rmsnorm_(x.data() + r * H, lw.attn_norm.data(), H, cfg_.rms_eps);
            matvec_batch_(lw.attn_conv_proj.data(), x.data(), dyn.data(), cp_rows, H, b);
            grouped_conv_(x.data(), dyn.data(), cp_rows, 0, lw.attn_conv_base.data(), xc.data(), b, H, groups, gs);

            matvec_batch_(lw.attn_q.data(), xc.data(), q.data(), Qdim, H, b);
            matvec_batch_(lw.attn_k.data(), xc.data(), kn.data(), KVdim, H, b);
            matvec_batch_(lw.attn_v.data(), xc.data(), vn.data(), KVdim, H, b);
            for (int r = 0; r < b; ++r) {
                for (int qh = 0; qh < NH; ++qh) {
                    float* ptr = q.data() + (static_cast<size_t>(r) * NH + qh) * HD;
                    rmsnorm_(ptr, lw.attn_q_norm.data(), HD, cfg_.rms_eps);
                    rope_neox_(ptr, HD, s + r, cfg_.rope_freq_base);
                }
                for (int kh = 0; kh < NKV; ++kh) {
                    float* ptr = kn.data() + (static_cast<size_t>(r) * NKV + kh) * HD;
                    rmsnorm_(ptr, lw.attn_k_norm.data(), HD, cfg_.rms_eps);
                    rope_neox_(ptr, HD, s + r, cfg_.rope_freq_base);
                }
            }

            // Sliding-window GQA attention over [ctx lo..lo+c-1, block 0..b-1]
            const int tot_k = c + b;
            std::vector<float> scores(static_cast<size_t>(tot_k));
            for (int r = 0; r < b; ++r) {
                const int qpos = s + r;
                for (int qh = 0; qh < NH; ++qh) {
                    const int kh = qh / gqa_rep;
                    const float* qv = q.data() + (static_cast<size_t>(r) * NH + qh) * HD;
                    float max_sc = -std::numeric_limits<float>::infinity();
                    for (int ki = 0; ki < tot_k; ++ki) {
                        bool vis = false;
                        const float* kv = nullptr;
                        if (ki < c) {
                            const int kpos = lo + ki;
                            vis = (qpos - kpos < cfg_.sliding_window);
                            const int slot = kpos % cfg_.sliding_window;
                            kv = k_ring_[static_cast<size_t>(l)].data() +
                                 (static_cast<size_t>(slot) * NKV + kh) * HD;
                        } else {
                            const int bk = ki - c;
                            vis = (!cfg_.causal || bk <= r);
                            kv = kn.data() + (static_cast<size_t>(bk) * NKV + kh) * HD;
                        }
                        if (!vis) {
                            scores[static_cast<size_t>(ki)] = -std::numeric_limits<float>::infinity();
                        } else {
                            float dot = 0.0f;
                            for (int d = 0; d < HD; ++d) dot += qv[d] * kv[d];
                            const float sc = dot * inv_sqrt_hd;
                            scores[static_cast<size_t>(ki)] = sc;
                            if (sc > max_sc) max_sc = sc;
                        }
                    }
                    double sum_e = 0.0;
                    for (int ki = 0; ki < tot_k; ++ki) {
                        const float sc = scores[static_cast<size_t>(ki)];
                        const float e = std::isfinite(sc) ? std::exp(sc - max_sc) : 0.0f;
                        scores[static_cast<size_t>(ki)] = e;
                        sum_e += e;
                    }
                    const float inv_e = (sum_e > 0.0) ? static_cast<float>(1.0 / sum_e) : 0.0f;
                    float* dst = att_o.data() + (static_cast<size_t>(r) * NH + qh) * HD;
                    std::fill(dst, dst + HD, 0.0f);
                    for (int ki = 0; ki < tot_k; ++ki) {
                        const float w = scores[static_cast<size_t>(ki)] * inv_e;
                        if (w == 0.0f) continue;
                        const float* vv = nullptr;
                        if (ki < c) {
                            const int slot = (lo + ki) % cfg_.sliding_window;
                            vv = v_ring_[static_cast<size_t>(l)].data() +
                                 (static_cast<size_t>(slot) * NKV + kh) * HD;
                        } else {
                            vv = vn.data() + (static_cast<size_t>(ki - c) * NKV + kh) * HD;
                        }
                        for (int d = 0; d < HD; ++d) dst[d] += w * vv[d];
                    }
                }
            }
            matvec_batch_(lw.attn_o.data(), att_o.data(), o.data(), H, Qdim, b);
            grouped_conv_(o.data(), dyn.data(), cp_rows, 1,
                          lw.attn_conv_base.data() + static_cast<size_t>(2) * H, xc.data(), b, H,
                          groups, gs);
            for (size_t i = 0; i < h.size(); ++i) h[i] += xc[i];

            // FFN sub-block (SwiGLU + dynamic conv)
            std::memcpy(x.data(), h.data(), h.size() * sizeof(float));
            for (int r = 0; r < b; ++r) rmsnorm_(x.data() + r * H, lw.ffn_norm.data(), H, cfg_.rms_eps);
            matvec_batch_(lw.ffn_conv_proj.data(), x.data(), dyn.data(), cp_rows, H, b);
            grouped_conv_(x.data(), dyn.data(), cp_rows, 0, lw.ffn_conv_base.data(), xc.data(), b, H, groups, gs);
            matvec_batch_(lw.ffn_gate.data(), xc.data(), gate.data(), I, H, b);
            matvec_batch_(lw.ffn_up.data(), xc.data(), up.data(), I, H, b);
            for (size_t i = 0; i < gate.size(); ++i) {
                const float g = gate[i];
                gate[i] = (g / (1.0f + std::exp(-g))) * up[i];
            }
            matvec_batch_(lw.ffn_down.data(), gate.data(), o.data(), H, I, b);
            grouped_conv_(o.data(), dyn.data(), cp_rows, 1,
                          lw.ffn_conv_base.data() + static_cast<size_t>(2) * H, xc.data(), b, H,
                          groups, gs);
            for (size_t i = 0; i < h.size(); ++i) h[i] += xc[i];
        }

        out_hidden.resize(static_cast<size_t>(b - 1) * H);
        for (int r = 1; r < b; ++r) {
            float* dst = out_hidden.data() + static_cast<size_t>(r - 1) * H;
            std::memcpy(dst, h.data() + static_cast<size_t>(r) * H, static_cast<size_t>(H) * sizeof(float));
            rmsnorm_(dst, out_norm_.data(), H, cfg_.rms_eps);
        }
    }

    // Projects out_hidden [(b-1), H] through selector_hidden.weight [rank, H].
    void selector_project(const float* out_hidden, int n_draft, std::vector<float>& hp) const {
        hp.resize(static_cast<size_t>(n_draft) * cfg_.selector_rank);
        if (sel_hidden_.empty()) {
            std::fill(hp.begin(), hp.end(), 0.0f);
            return;
        }
        matvec_batch_(sel_hidden_.data(), out_hidden, hp.data(), cfg_.selector_rank,
                      cfg_.embedding_length, n_draft);
    }

private:
    static void rmsnorm_(float* x, const float* w, int n, float eps) {
        double ss = 0.0;
        for (int i = 0; i < n; ++i) ss += static_cast<double>(x[i]) * x[i];
        const float inv = 1.0f / std::sqrt(static_cast<float>(ss / n) + eps);
        for (int i = 0; i < n; ++i) x[i] = x[i] * inv * w[i];
    }

    static void rope_neox_(float* x, int hd, int pos, float theta) {
        const int half = hd / 2;
        for (int i = 0; i < half; ++i) {
            const float freq = 1.0f / std::pow(theta, static_cast<float>(2 * i) / static_cast<float>(hd));
            const float ang = static_cast<float>(pos) * freq;
            const float c = std::cos(ang);
            const float s = std::sin(ang);
            const float x0 = x[i];
            const float x1 = x[i + half];
            x[i] = x0 * c - x1 * s;
            x[i + half] = x1 * c + x0 * s;
        }
    }

    static void matvec_batch_(const float* W, const float* X, float* Y, int rows, int cols, int B) {
        for (int b = 0; b < B; ++b) {
            const float* xb = X + static_cast<size_t>(b) * cols;
            float* yb = Y + static_cast<size_t>(b) * rows;
            for (int r = 0; r < rows; ++r) {
                const float* wr = W + static_cast<size_t>(r) * cols;
                float acc = 0.0f;
                for (int c = 0; c < cols; ++c) acc += wr[c] * xb[c];
                yb[r] = acc;
            }
        }
    }

    // Grouped dynamic convolution (ks = 2, causal across block rows 0..b-1).
    static void grouped_conv_(const float* x, const float* dyn, int dyn_stride, int half,
                              const float* base, float* out, int b, int H, int groups, int gs) {
        const int half_off = half * 2 * groups;
        for (int r = 0; r < b; ++r) {
            const float* xr = x + static_cast<size_t>(r) * H;
            const float* xp = (r > 0) ? (x + static_cast<size_t>(r - 1) * H) : nullptr;
            const float* d0 = dyn + static_cast<size_t>(r) * dyn_stride + half_off;
            const float* d1 = d0 + groups;
            float* orow = out + static_cast<size_t>(r) * H;
            for (int g = 0; g < groups; ++g) {
                const float g0 = d0[g];
                const float g1 = d1[g];
                for (int j = 0; j < gs; ++j) {
                    const int col = g * gs + j;
                    float v = (base[col] + g0) * xr[col];
                    if (xp != nullptr) v += (base[H + col] + g1) * xp[col];
                    orow[col] = v;
                }
            }
        }
    }

    C3DFlash2Config cfg_;
    const C3DFlash2Model* model_ = nullptr;
    std::vector<float> enc_norm_, fc_, out_norm_, sel_hidden_;
    std::vector<LayerWeights> layers_;
    std::vector<std::vector<float>> k_ring_, v_ring_;
    int ctx_len_ = 0;
};

}  // namespace strata::cascade3::spec
