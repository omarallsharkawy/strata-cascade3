// engine/src/cascade3/loader/c3_gguf.hpp - Self-contained GGUF v2/v3 parser and
// nemotron_h_moe tensor mapper for strata-cascade3.
//
// Header-only, std-only, zero third-party deps. Parses a GGUF file's metadata + tensor table
// from a streaming reader callback (pread / ifstream) without reading tensor payloads, then
// maps GGUF nemotron_h_moe tensor names to Cascade-3's canonical HF tensor names so PackSource
// can serve Plato-v1-Uncensored-16GB-Q2_0_M.gguf and LayerFit-Q2_0.gguf directly!
#pragma once

#include "../quant/c3_ggml_quants.hpp"

#include <cstdint>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

namespace strata::cascade3::loader {

struct C3GgufTensor {
    std::string gguf_name;
    std::string hf_name;           // canonical HF name (empty if unmapped / ignored)
    uint32_t ggml_type = 0;        // quant::kGgmlType*
    uint32_t rows = 0;             // outer dim (1 for 1D)
    uint32_t cols = 0;             // inner dim (gguf ne[0])
    uint64_t data_offset = 0;      // absolute file offset
    uint64_t data_bytes = 0;       // exact byte footprint
    bool is_ssm_a_neg_exp = false; // blk.N.ssm_a stores A=-exp(A_log); loader recovers A_log=log(-A)
};

struct C3GgufFile {
    uint32_t version = 0;
    uint32_t alignment = 32;
    uint64_t data_start = 0;
    std::string architecture;
    std::vector<C3GgufTensor> tensors;
};

namespace detail {

class C3GgufStream {
public:
    using ReadFn = std::function<bool(uint64_t off, void* dst, size_t n, std::string& err)>;

    C3GgufStream(uint64_t file_size, ReadFn read_fn)
        : file_size_(file_size), read_fn_(std::move(read_fn)) {}

    uint64_t pos() const { return pos_; }

    bool read_bytes(void* dst, size_t n, std::string& err) {
        if (n == 0) return true;
        if (pos_ > file_size_ || n > file_size_ - pos_) {
            err = "GGUF header truncated at offset " + std::to_string(pos_);
            return false;
        }
        uint8_t* out = static_cast<uint8_t*>(dst);
        size_t rem = n;
        while (rem > 0) {
            if (buf_pos_ == buf_end_) {
                if (!refill(err)) return false;
            }
            const size_t avail = buf_end_ - buf_pos_;
            const size_t take = rem < avail ? rem : avail;
            std::memcpy(out, buf_.data() + buf_pos_, take);
            buf_pos_ += take;
            pos_ += take;
            out += take;
            rem -= take;
        }
        return true;
    }

    bool skip(uint64_t n, std::string& err) {
        if (pos_ > file_size_ || n > file_size_ - pos_) {
            err = "GGUF skip past EOF at offset " + std::to_string(pos_);
            return false;
        }
        const uint64_t avail = buf_end_ - buf_pos_;
        if (n <= avail) {
            buf_pos_ += static_cast<size_t>(n);
            pos_ += n;
            return true;
        }
        pos_ += n;
        buf_pos_ = buf_end_ = 0;
        return true;
    }

    template <typename T>
    bool read_le(T& v, std::string& err) {
        return read_bytes(&v, sizeof(T), err);
    }

    bool read_str(std::string& out, std::string& err) {
        uint64_t len = 0;
        if (!read_le(len, err)) return false;
        if (len > (64u << 20)) {
            err = "GGUF string too large (" + std::to_string(len) + " bytes)";
            return false;
        }
        out.resize(static_cast<size_t>(len));
        return read_bytes(out.data(), static_cast<size_t>(len), err);
    }

    bool skip_value(uint32_t vtype, std::string& err) {
        switch (vtype) {
        case 0: case 1: case 7: return skip(1, err);
        case 2: case 3:         return skip(2, err);
        case 4: case 5: case 6: return skip(4, err);
        case 10: case 11: case 12: return skip(8, err);
        case 8: {
            uint64_t len = 0;
            if (!read_le(len, err)) return false;
            return skip(len, err);
        }
        case 9: {
            uint32_t elem_type = 0;
            uint64_t count = 0;
            if (!read_le(elem_type, err) || !read_le(count, err)) return false;
            size_t fixed = 0;
            switch (elem_type) {
            case 0: case 1: case 7: fixed = 1; break;
            case 2: case 3:         fixed = 2; break;
            case 4: case 5: case 6: fixed = 4; break;
            case 10: case 11: case 12: fixed = 8; break;
            default: break;
            }
            if (fixed > 0) {
                if (count > (file_size_ / fixed) + 1) {
                    err = "GGUF array count exceeds file size";
                    return false;
                }
                return skip(count * fixed, err);
            }
            for (uint64_t i = 0; i < count; ++i) {
                if (!skip_value(elem_type, err)) return false;
            }
            return true;
        }
        default:
            err = "unsupported GGUF metadata value type " + std::to_string(vtype);
            return false;
        }
    }

private:
    bool refill(std::string& err) {
        constexpr size_t kChunk = 256u * 1024u;
        const uint64_t rem = file_size_ - pos_;
        const size_t take = rem < kChunk ? static_cast<size_t>(rem) : kChunk;
        buf_.resize(take);
        if (!read_fn_(pos_, buf_.data(), take, err)) return false;
        buf_pos_ = 0;
        buf_end_ = take;
        return true;
    }

    uint64_t file_size_ = 0;
    ReadFn read_fn_;
    uint64_t pos_ = 0;
    std::vector<uint8_t> buf_;
    size_t buf_pos_ = 0;
    size_t buf_end_ = 0;
};

// Maps a single GGUF tensor name to Cascade-3 HF name (non-expert tensors).
// Returns empty string for unrecognized names; sets is_ssm_a for blk.N.ssm_a.
inline std::string map_gguf_trunk_name(const std::string& g, bool& is_ssm_a) {
    is_ssm_a = false;
    if (g == "token_embd.weight")  return "backbone.embeddings.weight";
    if (g == "output_norm.weight") return "backbone.norm_f.weight";
    if (g == "output.weight")      return "lm_head.weight";
    if (g.rfind("blk.", 0) != 0)   return {};
    const size_t dot = g.find('.', 4);
    if (dot == std::string::npos)  return {};
    const std::string bid = g.substr(4, dot - 4);
    const std::string suf = g.substr(dot + 1);
    const std::string pfx = "backbone.layers." + bid + ".";

    if (suf == "attn_norm.weight")     return pfx + "norm.weight";
    // Mamba-2
    if (suf == "ssm_in.weight")        return pfx + "mixer.in_proj.weight";
    if (suf == "ssm_conv1d.weight")    return pfx + "mixer.conv1d.weight";
    if (suf == "ssm_conv1d.bias")      return pfx + "mixer.conv1d.bias";
    if (suf == "ssm_dt.bias")          return pfx + "mixer.dt_bias";
    if (suf == "ssm_a") { is_ssm_a = true; return pfx + "mixer.A_log"; }
    if (suf == "ssm_d")                return pfx + "mixer.D";
    if (suf == "ssm_norm.weight")      return pfx + "mixer.norm.weight";
    if (suf == "ssm_out.weight")       return pfx + "mixer.out_proj.weight";
    // Attention
    if (suf == "attn_q.weight")        return pfx + "mixer.q_proj.weight";
    if (suf == "attn_k.weight")        return pfx + "mixer.k_proj.weight";
    if (suf == "attn_v.weight")        return pfx + "mixer.v_proj.weight";
    if (suf == "attn_output.weight")   return pfx + "mixer.o_proj.weight";
    // MoE non-routed
    if (suf == "ffn_gate_inp.weight")  return pfx + "mixer.gate.weight";
    if (suf == "exp_probs_b.bias")     return pfx + "mixer.gate.e_score_correction_bias";
    if (suf == "ffn_up_shexp.weight")  return pfx + "mixer.shared_experts.up_proj.weight";
    if (suf == "ffn_down_shexp.weight") return pfx + "mixer.shared_experts.down_proj.weight";
    return {};
}

// Parses blk.<bid>.ffn_(up|down)_exps.weight -> returns true + block id + is_up.
inline bool parse_gguf_exps_name(const std::string& g, std::string& bid, bool& is_up) {
    if (g.rfind("blk.", 0) != 0) return false;
    const size_t dot = g.find('.', 4);
    if (dot == std::string::npos) return false;
    bid = g.substr(4, dot - 4);
    const std::string suf = g.substr(dot + 1);
    if (suf == "ffn_up_exps.weight")   { is_up = true;  return true; }
    if (suf == "ffn_down_exps.weight") { is_up = false; return true; }
    return false;
}

}  // namespace detail

inline bool c3_gguf_is_magic(const uint8_t* head, size_t n) {
    return n >= 4 && head[0] == 'G' && head[1] == 'G' && head[2] == 'U' && head[3] == 'F';
}

// Parses a GGUF v2/v3 file and populates `out.tensors` with mapped HF names.
// 3D routed expert tensors (blk.N.ffn_up_exps / ffn_down_exps) are expanded into
// N_experts contiguous 2D entries with exact absolute offsets inside the GGUF file.
inline bool c3_gguf_parse(uint64_t file_size,
                          const detail::C3GgufStream::ReadFn& read_fn,
                          C3GgufFile& out, std::string& err) {
    out = C3GgufFile{};
    detail::C3GgufStream s(file_size, read_fn);
    uint8_t magic[4] = {};
    if (!s.read_bytes(magic, 4, err)) return false;
    if (!c3_gguf_is_magic(magic, 4)) {
        err = "not a GGUF file";
        return false;
    }
    uint64_t n_tensors = 0, n_kv = 0;
    if (!s.read_le(out.version, err) || !s.read_le(n_tensors, err) || !s.read_le(n_kv, err))
        return false;
    if (out.version < 2 || out.version > 3) {
        err = "unsupported GGUF version " + std::to_string(out.version);
        return false;
    }
    if (n_tensors > 1000000u || n_kv > 1000000u) {
        err = "unreasonable GGUF header counts";
        return false;
    }

    // Parse KV metadata: extract general.architecture and general.alignment.
    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string key;
        uint32_t vtype = 0;
        if (!s.read_str(key, err) || !s.read_le(vtype, err)) return false;
        if (key == "general.architecture" && vtype == 8) {
            if (!s.read_str(out.architecture, err)) return false;
        } else if (key == "general.alignment" && vtype == 4) {
            uint32_t a = 0;
            if (!s.read_le(a, err)) return false;
            if (a > 0 && (a & (a - 1)) == 0) out.alignment = a;
        } else {
            if (!s.skip_value(vtype, err)) return false;
        }
    }

    struct RawTensor {
        std::string name;
        std::vector<uint64_t> dims;
        uint32_t ggml_type = 0;
        uint64_t rel_offset = 0;
    };
    std::vector<RawTensor> raw;
    raw.reserve(static_cast<size_t>(n_tensors));
    for (uint64_t i = 0; i < n_tensors; ++i) {
        RawTensor rt;
        uint32_t nd = 0;
        if (!s.read_str(rt.name, err) || !s.read_le(nd, err)) return false;
        if (nd == 0 || nd > 4) {
            err = "GGUF tensor '" + rt.name + "' has invalid n_dims=" + std::to_string(nd);
            return false;
        }
        rt.dims.resize(nd);
        for (uint32_t d = 0; d < nd; ++d) {
            if (!s.read_le(rt.dims[d], err)) return false;
        }
        if (!s.read_le(rt.ggml_type, err) || !s.read_le(rt.rel_offset, err)) return false;
        raw.push_back(std::move(rt));
    }

    const uint64_t align = out.alignment;
    out.data_start = (s.pos() + align - 1) & ~(align - 1);

    out.tensors.reserve(raw.size() + 23u * 128u * 2u);
    for (const RawTensor& rt : raw) {
        const uint64_t abs_off = out.data_start + rt.rel_offset;
        std::string bid;
        bool is_up = false;
        if (detail::parse_gguf_exps_name(rt.name, bid, is_up)) {
            // 3D stacked experts: dims = {cols, rows, n_experts} (plus optional trailing 1)
            if (rt.dims.size() < 3) {
                err = "GGUF expert tensor '" + rt.name + "' has fewer than 3 dims";
                return false;
            }
            const uint32_t cols = static_cast<uint32_t>(rt.dims[0]);
            const uint32_t rows = static_cast<uint32_t>(rt.dims[1]);
            const uint32_t n_exp = static_cast<uint32_t>(rt.dims[2]);
            const size_t rb = quant::c3_ggml_type_row_bytes(rt.ggml_type, static_cast<int>(cols));
            if (rb == 0) {
                err = "GGUF expert tensor '" + rt.name + "' has unsupported type " +
                      std::to_string(rt.ggml_type) + " (" + quant::c3_ggml_type_name(rt.ggml_type) + ")";
                return false;
            }
            const uint64_t exp_bytes = static_cast<uint64_t>(rows) * static_cast<uint64_t>(rb);
            const uint64_t total_bytes = exp_bytes * static_cast<uint64_t>(n_exp);
            if (abs_off > file_size || total_bytes > file_size - abs_off) {
                err = "GGUF expert tensor '" + rt.name + "' exceeds file size";
                return false;
            }
            const std::string pfx = "backbone.layers." + bid + ".mixer.experts.";
            const std::string suf = is_up ? ".up_proj.weight" : ".down_proj.weight";
            for (uint32_t e = 0; e < n_exp; ++e) {
                C3GgufTensor t;
                t.gguf_name = rt.name;
                t.hf_name = pfx + std::to_string(e) + suf;
                t.ggml_type = rt.ggml_type;
                t.rows = rows;
                t.cols = cols;
                t.data_offset = abs_off + static_cast<uint64_t>(e) * exp_bytes;
                t.data_bytes = exp_bytes;
                out.tensors.push_back(std::move(t));
            }
            continue;
        }

        bool is_ssm_a = false;
        std::string hf = detail::map_gguf_trunk_name(rt.name, is_ssm_a);
        if (hf.empty()) continue;  // ignore unknown/auxiliary tensors safely

        // Map GGUF dims (minor-first) -> Cascade-3 (rows, cols):
        // 1D vectors (norms, biases, ssm_a, ssm_d, ssm_norm) and conv1d (F32 [6144, 1, 4])
        // flatten to rows=total_elems, cols=1 (matching PackSource's exact-tensor convention).
        // All 2D weight matrices have dims {cols, rows}.
        uint64_t total_elems = 1;
        for (uint64_t d : rt.dims) total_elems *= d;
        uint32_t cols = static_cast<uint32_t>(rt.dims[0]);
        uint32_t rows = (rt.dims.size() >= 2) ? static_cast<uint32_t>(rt.dims[1]) : 1u;

        const bool is_flat_f32 =
            rt.ggml_type == quant::kGgmlTypeF32 &&
            (rt.dims.size() == 1 || (rt.dims.size() >= 2 && rt.dims[1] == 1) ||
             is_ssm_a || hf.find(".mixer.D") != std::string::npos ||
             hf.find(".mixer.norm.weight") != std::string::npos ||
             hf.find(".mixer.conv1d.weight") != std::string::npos);

        uint64_t bytes = 0;
        if (is_flat_f32) {
            rows = static_cast<uint32_t>(total_elems);
            cols = 1u;
            bytes = total_elems * 4u;
        } else {
            const size_t rb = quant::c3_ggml_type_row_bytes(rt.ggml_type, static_cast<int>(cols));
            if (rb == 0) {
                err = "GGUF tensor '" + rt.name + "' has unsupported type " +
                      std::to_string(rt.ggml_type) + " (" + quant::c3_ggml_type_name(rt.ggml_type) +
                      ") for cols=" + std::to_string(cols);
                return false;
            }
            bytes = static_cast<uint64_t>(rows) * static_cast<uint64_t>(rb);
        }
        if (abs_off > file_size || bytes > file_size - abs_off) {
            err = "GGUF tensor '" + rt.name + "' exceeds file size";
            return false;
        }

        C3GgufTensor t;
        t.gguf_name = rt.name;
        t.hf_name = std::move(hf);
        t.ggml_type = rt.ggml_type;
        t.rows = rows;
        t.cols = cols;
        t.data_offset = abs_off;
        t.data_bytes = bytes;
        t.is_ssm_a_neg_exp = is_ssm_a;
        out.tensors.push_back(std::move(t));
    }

    return true;
}

}  // namespace strata::cascade3::loader
