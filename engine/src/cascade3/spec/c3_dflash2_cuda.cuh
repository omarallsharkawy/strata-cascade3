// engine/src/cascade3/spec/c3_dflash2_cuda.cuh - CUDA DFlash2 speculative drafter engine.
// Included inside gpu/c3_gpu_engine.cu (single-TU CUDA pattern matching c3_ggml_quants_cuda.cuh).
//
// Design for 8 GB VRAM (RTX 4060 sm_89):
//   - All 5 DFlash2 layers + fc + selector_hidden stay compact in native GGML IQ4_NL (~248 MiB).
//   - A fused tile-8 IQ4_NL GEMM kernel reads each weight block ONCE for all b=8 draft rows
//     (0 MiB dequant scratch, ~1 ms total for all 5 layers at 256 GB/s).
//   - Sliding-window KV ring (2048 x 5 layers x 2 KV heads x 128 x 2 BF16) = 10.0 MiB VRAM.
//   - Selector predecessor/successor Q3_K codebooks (28.8 MiB) stay in host RAM (<0.02 ms/round).
//   - Top-K candidate selection runs on GPU (<1 KiB D2H per round).
#pragma once

#include "c3_dflash2.hpp"
#include "../quant/c3_ggml_quants_cuda.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace strata::cascade3::spec {

// ---- Fused tile-B (1..8) IQ4_NL GEMM: Y[b, row] = sum_c W[row, c] * X[b, c] ----
// 1 warp (32 lanes) per output row, 4 warps (128 threads) per block.
// Reads each 18-byte IQ4_NL weight block once and reuses it across all B input rows in registers.
__global__ void c3_df2_iq4_nl_gemm_kernel(const uint8_t* __restrict__ packed,
                                          const float* __restrict__ x,
                                          float* __restrict__ out,
                                          int cols, int n_rows, int B) {
    const int warp_in_block = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * (blockDim.x >> 5) + warp_in_block;
    if (row >= n_rows) return;

    const int nb = cols / quant::kC3GgmlIQ4NLGroupSize;
    const size_t rb = static_cast<size_t>(nb) * quant::kC3GgmlIQ4NLGroupBytes;
    const uint8_t* row_base = packed + static_cast<size_t>(row) * rb;
    const int byte_idx = lane & 15;
    const int shift = (lane >= 16) ? 4 : 0;

    float acc[kC3Df2MaxBlock];
#pragma unroll
    for (int t = 0; t < kC3Df2MaxBlock; ++t) acc[t] = 0.0f;

    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = row_base + static_cast<size_t>(b) * quant::kC3GgmlIQ4NLGroupBytes;
        float d = 0.0f;
        if (lane == 0) {
            const uint16_t bits = static_cast<uint16_t>(__ldg(blk)) |
                                  (static_cast<uint16_t>(__ldg(blk + 1)) << 8);
            d = __half2float(__ushort_as_half(bits));
        }
        d = __shfl_sync(0xFFFFFFFFu, d, 0);

        const uint8_t packed_byte = __ldg(blk + 2 + byte_idx);
        const uint8_t idx = (packed_byte >> shift) & 0x0Fu;
        const float w = static_cast<float>(quant::kC3DevIq4nlValues[idx]) * d;
        const int col = b * quant::kC3GgmlIQ4NLGroupSize + lane;

#pragma unroll
        for (int t = 0; t < kC3Df2MaxBlock; ++t) {
            if (t < B) {
                acc[t] = fmaf(w, __ldg(x + static_cast<size_t>(t) * cols + col), acc[t]);
            }
        }
    }

#pragma unroll
    for (int t = 0; t < kC3Df2MaxBlock; ++t) {
        if (t < B) {
            float v = acc[t];
            for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
            if (lane == 0) out[static_cast<size_t>(t) * n_rows + row] = v;
        }
    }
}

inline cudaError_t c3_df2_launch_iq4_nl_gemm(const uint8_t* d_w, const float* d_x, float* d_out,
                                             int n_rows, int cols, int B, cudaStream_t stream) {
    if (!d_w || !d_x || !d_out || n_rows <= 0 || cols <= 0 || (cols % 32) != 0 || B <= 0)
        return cudaErrorInvalidValue;
    const int blocks = (n_rows + 3) / 4;
    for (int off = 0; off < B; off += kC3Df2MaxBlock) {
        const int tile = (B - off < kC3Df2MaxBlock) ? (B - off) : kC3Df2MaxBlock;
        c3_df2_iq4_nl_gemm_kernel<<<blocks, 128, 0, stream>>>(
            d_w, d_x + static_cast<size_t>(off) * cols,
            d_out + static_cast<size_t>(off) * n_rows, cols, n_rows, tile);
        cudaError_t rc = cudaGetLastError();
        if (rc != cudaSuccess) return rc;
    }
    return cudaSuccess;
}

// ---- Batched RMSNorm: out[r, i] = x[r, i] * rsqrt(mean(x^2) + eps) * w[i] ----
__global__ void c3_df2_rmsnorm_kernel(const float* x, const float* __restrict__ w,
                                      float* out, int N, float eps) {
    const int row = blockIdx.x;
    const float* xr = x + static_cast<size_t>(row) * N;
    float* orow = out + static_cast<size_t>(row) * N;

    float ss = 0.0f;
    for (int i = threadIdx.x; i < N; i += blockDim.x) {
        const float v = xr[i];
        ss += v * v;
    }
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xFFFFFFFFu, ss, off);
    __shared__ float smem[32];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) smem[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
        if (lane == 0) smem[0] = rsqrtf(v / static_cast<float>(N) + eps);
    }
    __syncthreads();
    const float inv = smem[0];
    for (int i = threadIdx.x; i < N; i += blockDim.x) {
        orow[i] = xr[i] * inv * w[i];
    }
}

// ---- Grouped Dynamic Convolution (ks = 2, causal across block rows 0..B-1) ----
// When resid != nullptr: out[r, c] = resid[r, c] + conv(x)[r, c] (fused post-conv + residual).
__global__ void c3_df2_grouped_conv_kernel(const float* __restrict__ x,
                                           const float* __restrict__ dyn,
                                           int dyn_stride, int half,
                                           const float* __restrict__ base,
                                           const float* resid,
                                           float* out,
                                           int B, int H, int groups, int gs) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = B * H;
    if (idx >= total) return;
    const int r = idx / H;
    const int c = idx - r * H;
    const int g = c / gs;
    const int half_off = half * 2 * groups;
    const float* dr = dyn + static_cast<size_t>(r) * dyn_stride + half_off;
    const float g0 = dr[g];
    const float g1 = dr[groups + g];
    float v = (base[c] + g0) * x[idx];
    if (r > 0) {
        v += (base[H + c] + g1) * x[idx - H];
    }
    if (resid != nullptr) v += resid[idx];
    out[idx] = v;
}

// ---- Per-head RMSNorm + NeoX RoPE (grid: (B, heads), block: HD=128) ----
__global__ void c3_df2_head_norm_rope_kernel(float* __restrict__ qk,
                                             const float* __restrict__ w,
                                             int heads, int HD, int pos0,
                                             float theta, float eps) {
    const int r = blockIdx.x;
    const int h = blockIdx.y;
    const int d = threadIdx.x;
    if (d >= HD) return;
    float* ptr = qk + (static_cast<size_t>(r) * heads + h) * HD;

    const float v = ptr[d];
    float ss = v * v;
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xFFFFFFFFu, ss, off);
    __shared__ float smem[8];
    __shared__ float normed[128];
    const int lane = d & 31;
    const int warp = d >> 5;
    if (lane == 0) smem[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float s = (lane < (HD >> 5)) ? smem[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) s += __shfl_down_sync(0xFFFFFFFFu, s, off);
        if (lane == 0) smem[0] = rsqrtf(s / static_cast<float>(HD) + eps);
    }
    __syncthreads();
    normed[d] = v * smem[0] * w[d];
    __syncthreads();

    const int half = HD >> 1;
    const int pair = (d < half) ? d : (d - half);
    const float freq = powf(theta, -static_cast<float>(2 * pair) / static_cast<float>(HD));
    const float ang = static_cast<float>(pos0 + r) * freq;
    float s_ang = 0.0f, c_ang = 0.0f;
    __sincosf(ang, &s_ang, &c_ang);
    const float x0 = normed[pair];
    const float x1 = normed[pair + half];
    ptr[d] = (d < half) ? (x0 * c_ang - x1 * s_ang) : (x1 * c_ang + x0 * s_ang);
}

// ---- Write context K, V rows into BF16 sliding-window ring ----
__global__ void c3_df2_kv_ring_write_kernel(const float* __restrict__ k_in,
                                            const float* __restrict__ v_in,
                                            __nv_bfloat16* __restrict__ k_ring,
                                            __nv_bfloat16* __restrict__ v_ring,
                                            int n_tokens, int kv_dim, int pos0, int window) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = n_tokens * kv_dim;
    if (idx >= total) return;
    const int t = idx / kv_dim;
    const int d = idx - t * kv_dim;
    const int slot = (pos0 + t) % window;
    const size_t dst = static_cast<size_t>(slot) * kv_dim + d;
    k_ring[dst] = __float2bfloat16(k_in[idx]);
    v_ring[dst] = __float2bfloat16(v_in[idx]);
}

// ---- Sliding-window GQA Attention over [BF16 ctx ring, FP32 draft block] ----
// grid: (B, NH), block: 128 (one thread per head_dim element, HD <= 128).
__global__ void c3_df2_gqa_attn_kernel(const float* __restrict__ q,
                                       const __nv_bfloat16* __restrict__ k_ring,
                                       const __nv_bfloat16* __restrict__ v_ring,
                                       const float* __restrict__ k_blk,
                                       const float* __restrict__ v_blk,
                                       float* __restrict__ out,
                                       int B, int NH, int NKV, int HD,
                                       int s, int lo, int ctx_c, int window,
                                       int causal, float scale) {
    const int r = blockIdx.x;
    const int qh = blockIdx.y;
    const int d = threadIdx.x;
    if (d >= HD) return;
    const int gqa_rep = NH / NKV;
    const int kh = qh / gqa_rep;
    const int kv_dim = NKV * HD;
    const int qpos = s + r;

    const float qv = q[(static_cast<size_t>(r) * NH + qh) * HD + d];

    __shared__ float s_reduce[4];
    float m = -FLT_MAX;
    float l = 0.0f;
    float acc = 0.0f;

    const int tot_k = ctx_c + B;
    for (int ki = 0; ki < tot_k; ++ki) {
        bool vis = false;
        float kv = 0.0f;
        float vv = 0.0f;
        if (ki < ctx_c) {
            const int kpos = lo + ki;
            vis = (qpos - kpos < window);
            if (vis) {
                const int slot = kpos % window;
                const size_t off = static_cast<size_t>(slot) * kv_dim + static_cast<size_t>(kh) * HD + d;
                kv = __bfloat162float(__ldg(k_ring + off));
                vv = __bfloat162float(__ldg(v_ring + off));
            }
        } else {
            const int bk = ki - ctx_c;
            vis = (!causal || bk <= r);
            if (vis) {
                const size_t off = (static_cast<size_t>(bk) * NKV + kh) * HD + d;
                kv = k_blk[off];
                vv = v_blk[off];
            }
        }
        if (!vis) continue;

        float prod = qv * kv;
        for (int off = 16; off > 0; off >>= 1) prod += __shfl_down_sync(0xFFFFFFFFu, prod, off);
        const int lane = d & 31;
        const int warp = d >> 5;
        if (lane == 0) s_reduce[warp] = prod;
        __syncthreads();
        if (warp == 0) {
            float sum = (lane < (HD >> 5)) ? s_reduce[lane] : 0.0f;
            for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xFFFFFFFFu, sum, off);
            if (lane == 0) s_reduce[0] = sum * scale;
        }
        __syncthreads();

        const float sc = s_reduce[0];
        if (l == 0.0f) {
            m = sc;
            l = 1.0f;
            acc = vv;
        } else {
            const float m_new = fmaxf(m, sc);
            const float corr = expf(m - m_new);
            const float p = expf(sc - m_new);
            l = l * corr + p;
            acc = acc * corr + p * vv;
            m = m_new;
        }
    }

    out[(static_cast<size_t>(r) * NH + qh) * HD + d] = (l > 0.0f) ? (acc / l) : 0.0f;
}

// ---- SwiGLU: gate[i] = silu(gate[i]) * up[i] ----
__global__ void c3_df2_swiglu_kernel(float* __restrict__ gate, const float* __restrict__ up, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float g = gate[i];
    gate[i] = (g / (1.0f + expf(-g))) * up[i];
}

// ---- GPU Top-K selection on a 1D logits vector (2-pass, zero large D2H) ----
// Pass 1: 128 blocks x 256 threads, each block finds its top-K pairs into partials[128 * K].
// Pass 2: 1 block x 256 threads merges the 128 * K partials into the final top-K pairs.
struct C3Df2TopKPair {
    float val;
    int id;
};

__device__ __forceinline__ bool c3_df2_better(float va, int ia, float vb, int ib) {
    return (va > vb) || (va == vb && ia < ib);
}

__global__ void c3_df2_topk_pass1_kernel(const float* __restrict__ logits, int vocab,
                                         float logit_scale, int K,
                                         C3Df2TopKPair* __restrict__ partials) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int stride = gridDim.x * blockDim.x;
    __shared__ float s_val[256];
    __shared__ int s_id[256];

    // Keep track of up to K best found by this block via iterative block-argmax (K <= 32,
    // 128 blocks => ~4 elements/thread/iter, tiny cost <0.02 ms!).
    int picked[kC3Df2MaxTopK];
    for (int k = 0; k < K; ++k) {
        float best_v = -FLT_MAX;
        int best_i = vocab;
        for (int idx = bid * blockDim.x + tid; idx < vocab; idx += stride) {
            bool skip = false;
            for (int p = 0; p < k; ++p) {
                if (picked[p] == idx) { skip = true; break; }
            }
            if (skip) continue;
            const float v = logits[idx] * logit_scale;
            if (isfinite(v) && c3_df2_better(v, idx, best_v, best_i)) {
                best_v = v;
                best_i = idx;
            }
        }
        s_val[tid] = best_v;
        s_id[tid] = best_i;
        __syncthreads();
        for (int off = 128; off > 0; off >>= 1) {
            if (tid < off) {
                if (c3_df2_better(s_val[tid + off], s_id[tid + off], s_val[tid], s_id[tid])) {
                    s_val[tid] = s_val[tid + off];
                    s_id[tid] = s_id[tid + off];
                }
            }
            __syncthreads();
        }
        picked[k] = s_id[0];
        if (tid == 0) {
            partials[bid * K + k] = {s_val[0], s_id[0]};
        }
        __syncthreads();
    }
}

__global__ void c3_df2_topk_pass2_kernel(const C3Df2TopKPair* __restrict__ partials,
                                         int n_partials, int K,
                                         int* __restrict__ out_ids, float* __restrict__ out_vals) {
    const int tid = threadIdx.x;
    __shared__ float s_val[256];
    __shared__ int s_id[256];
    __shared__ int s_src[256];

    int picked_src[kC3Df2MaxTopK];
    for (int k = 0; k < K; ++k) {
        float best_v = -FLT_MAX;
        int best_i = 0x7FFFFFFF;
        int best_s = -1;
        for (int idx = tid; idx < n_partials; idx += blockDim.x) {
            bool skip = false;
            for (int p = 0; p < k; ++p) {
                if (picked_src[p] == idx) { skip = true; break; }
            }
            if (skip) continue;
            const C3Df2TopKPair pr = partials[idx];
            if (c3_df2_better(pr.val, pr.id, best_v, best_i)) {
                best_v = pr.val;
                best_i = pr.id;
                best_s = idx;
            }
        }
        s_val[tid] = best_v;
        s_id[tid] = best_i;
        s_src[tid] = best_s;
        __syncthreads();
        for (int off = 128; off > 0; off >>= 1) {
            if (tid < off) {
                if (c3_df2_better(s_val[tid + off], s_id[tid + off], s_val[tid], s_id[tid])) {
                    s_val[tid] = s_val[tid + off];
                    s_id[tid] = s_id[tid + off];
                    s_src[tid] = s_src[tid + off];
                }
            }
            __syncthreads();
        }
        picked_src[k] = s_src[0];
        if (tid == 0) {
            out_ids[k] = s_id[0];
            out_vals[k] = s_val[0];
        }
        __syncthreads();
    }
}

// ---- GPU DFlash2 Drafter Runtime ----
class C3DFlash2Gpu {
public:
    ~C3DFlash2Gpu() { destroy(); }

    bool ready() const { return ready_; }
    const C3DFlash2Config& config() const { return model_.config(); }
    size_t vram_bytes() const { return vram_bytes_; }

    bool init(const std::string& gguf_path, int causal_override, std::string& err) {
        destroy();
        if (!model_.open(gguf_path, err)) return false;
        if (!model_.load_selector_host(err)) return false;
        cfg_ = model_.config();
        if (causal_override == 0) cfg_.causal = false;
        else if (causal_override == 1) cfg_.causal = true;

        auto upload_f32 = [&](const std::string& name, float** dst) -> bool {
            std::vector<float> buf;
            if (!model_.read_f32(name, buf, err)) return false;
            const size_t bytes = buf.size() * sizeof(float);
            if (!alloc_dev_(reinterpret_cast<void**>(dst), bytes, err)) return false;
            if (cudaMemcpy(*dst, buf.data(), bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
                err = "dflash2: cudaMemcpy failed on '" + name + "'";
                return false;
            }
            return true;
        };
        auto upload_iq4 = [&](const std::string& name, uint8_t** dst) -> bool {
            std::vector<uint8_t> buf;
            if (!model_.read_as_iq4_nl(name, buf, err)) return false;
            const size_t bytes = buf.size();
            if (!alloc_dev_(reinterpret_cast<void**>(dst), bytes, err)) return false;
            if (cudaMemcpy(*dst, buf.data(), bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
                err = "dflash2: cudaMemcpy failed on '" + name + "'";
                return false;
            }
            return true;
        };

        if (!upload_f32("enc.output_norm.weight", &d_enc_norm_) ||
            !upload_iq4("fc.weight", &d_fc_) ||
            !upload_f32("output_norm.weight", &d_out_norm_)) {
            destroy();
            return false;
        }
        if (model_.find("selector_hidden.weight")) {
            if (!upload_iq4("selector_hidden.weight", &d_sel_hidden_)) {
                destroy();
                return false;
            }
        }

        layers_.resize(static_cast<size_t>(cfg_.block_count));
        for (int l = 0; l < cfg_.block_count; ++l) {
            const std::string p = "blk." + std::to_string(l) + ".";
            auto& lw = layers_[static_cast<size_t>(l)];
            if (!upload_f32(p + "attn_norm.weight", &lw.attn_norm) ||
                !upload_f32(p + "attn_conv_base", &lw.attn_conv_base) ||
                !upload_iq4(p + "attn_conv_proj.weight", &lw.attn_conv_proj) ||
                !upload_iq4(p + "attn_q.weight", &lw.attn_q) ||
                !upload_f32(p + "attn_q_norm.weight", &lw.attn_q_norm) ||
                !upload_iq4(p + "attn_k.weight", &lw.attn_k) ||
                !upload_f32(p + "attn_k_norm.weight", &lw.attn_k_norm) ||
                !upload_iq4(p + "attn_v.weight", &lw.attn_v) ||
                !upload_iq4(p + "attn_output.weight", &lw.attn_o) ||
                !upload_f32(p + "ffn_norm.weight", &lw.ffn_norm) ||
                !upload_f32(p + "ffn_conv_base", &lw.ffn_conv_base) ||
                !upload_iq4(p + "ffn_conv_proj.weight", &lw.ffn_conv_proj) ||
                !upload_iq4(p + "ffn_gate.weight", &lw.ffn_gate) ||
                !upload_iq4(p + "ffn_up.weight", &lw.ffn_up) ||
                !upload_iq4(p + "ffn_down.weight", &lw.ffn_down)) {
                destroy();
                return false;
            }
        }

        // Sliding-window BF16 KV ring: [L][window * kv_dim]
        const size_t ring_layer_bytes =
            static_cast<size_t>(cfg_.sliding_window) * static_cast<size_t>(cfg_.kv_dim()) *
            sizeof(__nv_bfloat16);
        if (!alloc_dev_(reinterpret_cast<void**>(&d_k_ring_),
                        ring_layer_bytes * static_cast<size_t>(cfg_.block_count), err) ||
            !alloc_dev_(reinterpret_cast<void**>(&d_v_ring_),
                        ring_layer_bytes * static_cast<size_t>(cfg_.block_count), err)) {
            destroy();
            return false;
        }

        // Small activation scratch for b <= 8 (or ctx tiles of 8): < 4 MiB total!
        const int B = kC3Df2MaxBlock;
        const int H = cfg_.embedding_length;
        const int I = cfg_.feed_forward_length;
        const int Qdim = cfg_.q_dim();
        const int KVdim = cfg_.kv_dim();
        const int CP = cfg_.conv_proj_rows();
        const int K = cfg_.selector_top_k;
        const int R = cfg_.selector_rank;
        if (!alloc_dev_(reinterpret_cast<void**>(&d_h_), sizeof(float) * B * H, err) ||
            !alloc_dev_(reinterpret_cast<void**>(&d_x_), sizeof(float) * B * H, err) ||
            !alloc_dev_(reinterpret_cast<void**>(&d_xc_), sizeof(float) * B * H, err) ||
            !alloc_dev_(reinterpret_cast<void**>(&d_dyn_), sizeof(float) * B * CP, err) ||
            !alloc_dev_(reinterpret_cast<void**>(&d_q_), sizeof(float) * B * Qdim, err) ||
            !alloc_dev_(reinterpret_cast<void**>(&d_k_), sizeof(float) * B * KVdim, err) ||
            !alloc_dev_(reinterpret_cast<void**>(&d_v_), sizeof(float) * B * KVdim, err) ||
            !alloc_dev_(reinterpret_cast<void**>(&d_att_o_), sizeof(float) * B * Qdim, err) ||
            !alloc_dev_(reinterpret_cast<void**>(&d_o_), sizeof(float) * B * H, err) ||
            !alloc_dev_(reinterpret_cast<void**>(&d_gate_), sizeof(float) * B * I, err) ||
            !alloc_dev_(reinterpret_cast<void**>(&d_up_), sizeof(float) * B * I, err) ||
            !alloc_dev_(reinterpret_cast<void**>(&d_hp_), sizeof(float) * B * R, err) ||
            !alloc_dev_(reinterpret_cast<void**>(&d_topk_partials_),
                        sizeof(C3Df2TopKPair) * 128 * K, err) ||
            !alloc_dev_(reinterpret_cast<void**>(&d_topk_ids_), sizeof(int) * B * K, err) ||
            !alloc_dev_(reinterpret_cast<void**>(&d_topk_vals_), sizeof(float) * B * K, err)) {
            destroy();
            return false;
        }

        h_topk_ids_.resize(static_cast<size_t>(B) * K);
        h_topk_vals_.resize(static_cast<size_t>(B) * K);
        h_hp_.resize(static_cast<size_t>(B) * R);
        ctx_len_ = 0;
        ready_ = true;
        return true;
    }

    void destroy() {
        for (void* p : allocs_) {
            if (p) cudaFree(p);
        }
        allocs_.clear();
        layers_.clear();
        d_enc_norm_ = nullptr;
        d_fc_ = nullptr;
        d_out_norm_ = nullptr;
        d_sel_hidden_ = nullptr;
        d_k_ring_ = nullptr;
        d_v_ring_ = nullptr;
        d_h_ = d_x_ = d_xc_ = d_dyn_ = d_q_ = d_k_ = d_v_ = nullptr;
        d_att_o_ = d_o_ = d_gate_ = d_up_ = d_hp_ = nullptr;
        d_topk_partials_ = nullptr;
        d_topk_ids_ = nullptr;
        d_topk_vals_ = nullptr;
        vram_bytes_ = 0;
        ctx_len_ = 0;
        ready_ = false;
    }

    void reset_context() { ctx_len_ = 0; }

    // Ingests `n_tokens` rows of target hidden-state taps `[n_tokens, n_taps * H]` on device
    // at positions `pos0 .. pos0 + n_tokens - 1` into DFlash2's sliding-window KV ring.
    cudaError_t push_context_dev(const float* d_taps, int pos0, int n_tokens, cudaStream_t stream) {
        if (!ready_ || n_tokens <= 0) return cudaSuccess;
        const int H = cfg_.embedding_length;
        const int in_dim = static_cast<int>(cfg_.target_layers.size()) * H;
        const int KVdim = cfg_.kv_dim();
        const int NKV = cfg_.head_count_kv;
        const int HD = cfg_.head_dim;
        const size_t ring_layer_stride =
            static_cast<size_t>(cfg_.sliding_window) * static_cast<size_t>(KVdim);

        for (int off = 0; off < n_tokens; off += kC3Df2MaxBlock) {
            const int tile = std::min(kC3Df2MaxBlock, n_tokens - off);
            const float* t_in = d_taps + static_cast<size_t>(off) * static_cast<size_t>(in_dim);
            cudaError_t rc = c3_df2_launch_iq4_nl_gemm(d_fc_, t_in, d_h_, H, in_dim, tile, stream);
            if (rc != cudaSuccess) return rc;
            c3_df2_rmsnorm_kernel<<<tile, 256, 0, stream>>>(d_h_, d_enc_norm_, d_h_, H, cfg_.rms_eps);
            rc = cudaGetLastError();
            if (rc != cudaSuccess) return rc;

            for (int l = 0; l < cfg_.block_count; ++l) {
                const auto& lw = layers_[static_cast<size_t>(l)];
                rc = c3_df2_launch_iq4_nl_gemm(lw.attn_k, d_h_, d_k_, KVdim, H, tile, stream);
                if (rc != cudaSuccess) return rc;
                rc = c3_df2_launch_iq4_nl_gemm(lw.attn_v, d_h_, d_v_, KVdim, H, tile, stream);
                if (rc != cudaSuccess) return rc;
                c3_df2_head_norm_rope_kernel<<<dim3(tile, NKV), HD, 0, stream>>>(
                    d_k_, lw.attn_k_norm, NKV, HD, pos0 + off, cfg_.rope_freq_base, cfg_.rms_eps);
                rc = cudaGetLastError();
                if (rc != cudaSuccess) return rc;

                const int tot = tile * KVdim;
                c3_df2_kv_ring_write_kernel<<<(tot + 255) / 256, 256, 0, stream>>>(
                    d_k_, d_v_,
                    d_k_ring_ + static_cast<size_t>(l) * ring_layer_stride,
                    d_v_ring_ + static_cast<size_t>(l) * ring_layer_stride,
                    tile, KVdim, pos0 + off, cfg_.sliding_window);
                rc = cudaGetLastError();
                if (rc != cudaSuccess) return rc;
            }
        }
        if (pos0 + n_tokens > ctx_len_) ctx_len_ = pos0 + n_tokens;
        return cudaSuccess;
    }

    // Runs DFlash2 body on `b` pre-embedded rows in `d_h_` (`[anchor, mask, ..., mask]`)
    // at positions `s .. s + b - 1`. Leaves normalized final hidden states for draft rows
    // `1 .. b - 1` in `d_o_[0 .. (b-1)*H - 1]` and selector projections in `d_hp_`.
    cudaError_t forward_block_dev(int s, int b, cudaStream_t stream) {
        if (!ready_ || b < 2 || b > kC3Df2MaxBlock) return cudaErrorInvalidValue;
        const int H = cfg_.embedding_length;
        const int I = cfg_.feed_forward_length;
        const int NH = cfg_.head_count;
        const int NKV = cfg_.head_count_kv;
        const int HD = cfg_.head_dim;
        const int Qdim = cfg_.q_dim();
        const int KVdim = cfg_.kv_dim();
        const int CP = cfg_.conv_proj_rows();
        const int groups = cfg_.conv_groups();
        const int gs = cfg_.conv_group_size;
        const int lo = std::max(0, s - cfg_.sliding_window + 1);
        const int ctx_c = std::max(0, std::min(s, ctx_len_) - lo);
        const float scale = 1.0f / std::sqrt(static_cast<float>(HD));
        const size_t ring_layer_stride =
            static_cast<size_t>(cfg_.sliding_window) * static_cast<size_t>(KVdim);
        const int conv_blocks = (b * H + 255) / 256;

        for (int l = 0; l < cfg_.block_count; ++l) {
            const auto& lw = layers_[static_cast<size_t>(l)];
            cudaError_t rc = cudaSuccess;

            // Attention sub-block
            c3_df2_rmsnorm_kernel<<<b, 256, 0, stream>>>(d_h_, lw.attn_norm, d_x_, H, cfg_.rms_eps);
            rc = cudaGetLastError(); if (rc != cudaSuccess) return rc;
            rc = c3_df2_launch_iq4_nl_gemm(lw.attn_conv_proj, d_x_, d_dyn_, CP, H, b, stream);
            if (rc != cudaSuccess) return rc;
            c3_df2_grouped_conv_kernel<<<conv_blocks, 256, 0, stream>>>(
                d_x_, d_dyn_, CP, 0, lw.attn_conv_base, nullptr, d_xc_, b, H, groups, gs);
            rc = cudaGetLastError(); if (rc != cudaSuccess) return rc;

            rc = c3_df2_launch_iq4_nl_gemm(lw.attn_q, d_xc_, d_q_, Qdim, H, b, stream);
            if (rc != cudaSuccess) return rc;
            rc = c3_df2_launch_iq4_nl_gemm(lw.attn_k, d_xc_, d_k_, KVdim, H, b, stream);
            if (rc != cudaSuccess) return rc;
            rc = c3_df2_launch_iq4_nl_gemm(lw.attn_v, d_xc_, d_v_, KVdim, H, b, stream);
            if (rc != cudaSuccess) return rc;

            c3_df2_head_norm_rope_kernel<<<dim3(b, NH), HD, 0, stream>>>(
                d_q_, lw.attn_q_norm, NH, HD, s, cfg_.rope_freq_base, cfg_.rms_eps);
            rc = cudaGetLastError(); if (rc != cudaSuccess) return rc;
            c3_df2_head_norm_rope_kernel<<<dim3(b, NKV), HD, 0, stream>>>(
                d_k_, lw.attn_k_norm, NKV, HD, s, cfg_.rope_freq_base, cfg_.rms_eps);
            rc = cudaGetLastError(); if (rc != cudaSuccess) return rc;

            c3_df2_gqa_attn_kernel<<<dim3(b, NH), HD, 0, stream>>>(
                d_q_,
                d_k_ring_ + static_cast<size_t>(l) * ring_layer_stride,
                d_v_ring_ + static_cast<size_t>(l) * ring_layer_stride,
                d_k_, d_v_, d_att_o_,
                b, NH, NKV, HD, s, lo, ctx_c, cfg_.sliding_window,
                cfg_.causal ? 1 : 0, scale);
            rc = cudaGetLastError(); if (rc != cudaSuccess) return rc;

            rc = c3_df2_launch_iq4_nl_gemm(lw.attn_o, d_att_o_, d_o_, H, Qdim, b, stream);
            if (rc != cudaSuccess) return rc;
            c3_df2_grouped_conv_kernel<<<conv_blocks, 256, 0, stream>>>(
                d_o_, d_dyn_, CP, 1, lw.attn_conv_base + static_cast<size_t>(2) * H,
                d_h_, d_h_, b, H, groups, gs);
            rc = cudaGetLastError(); if (rc != cudaSuccess) return rc;

            // FFN sub-block (SwiGLU + grouped dynamic conv)
            c3_df2_rmsnorm_kernel<<<b, 256, 0, stream>>>(d_h_, lw.ffn_norm, d_x_, H, cfg_.rms_eps);
            rc = cudaGetLastError(); if (rc != cudaSuccess) return rc;
            rc = c3_df2_launch_iq4_nl_gemm(lw.ffn_conv_proj, d_x_, d_dyn_, CP, H, b, stream);
            if (rc != cudaSuccess) return rc;
            c3_df2_grouped_conv_kernel<<<conv_blocks, 256, 0, stream>>>(
                d_x_, d_dyn_, CP, 0, lw.ffn_conv_base, nullptr, d_xc_, b, H, groups, gs);
            rc = cudaGetLastError(); if (rc != cudaSuccess) return rc;

            rc = c3_df2_launch_iq4_nl_gemm(lw.ffn_gate, d_xc_, d_gate_, I, H, b, stream);
            if (rc != cudaSuccess) return rc;
            rc = c3_df2_launch_iq4_nl_gemm(lw.ffn_up, d_xc_, d_up_, I, H, b, stream);
            if (rc != cudaSuccess) return rc;
            c3_df2_swiglu_kernel<<<(b * I + 255) / 256, 256, 0, stream>>>(d_gate_, d_up_, b * I);
            rc = cudaGetLastError(); if (rc != cudaSuccess) return rc;

            rc = c3_df2_launch_iq4_nl_gemm(lw.ffn_down, d_gate_, d_o_, H, I, b, stream);
            if (rc != cudaSuccess) return rc;
            c3_df2_grouped_conv_kernel<<<conv_blocks, 256, 0, stream>>>(
                d_o_, d_dyn_, CP, 1, lw.ffn_conv_base + static_cast<size_t>(2) * H,
                d_h_, d_h_, b, H, groups, gs);
            rc = cudaGetLastError(); if (rc != cudaSuccess) return rc;
        }

        const int n_draft = b - 1;
        c3_df2_rmsnorm_kernel<<<n_draft, 256, 0, stream>>>(
            d_h_ + static_cast<size_t>(H), d_out_norm_, d_o_, H, cfg_.rms_eps);
        cudaError_t rc = cudaGetLastError();
        if (rc != cudaSuccess) return rc;

        if (d_sel_hidden_ != nullptr) {
            rc = c3_df2_launch_iq4_nl_gemm(d_sel_hidden_, d_o_, d_hp_, cfg_.selector_rank, H,
                                           n_draft, stream);
            if (rc != cudaSuccess) return rc;
        }
        return cudaSuccess;
    }

    // Runs GPU top-K on target's `d_logits` for draft slot `row_i` (`0 .. n_draft - 1`).
    cudaError_t select_topk_row_dev(int row_i, const float* d_logits, int vocab,
                                    cudaStream_t stream) {
        const int K = cfg_.selector_top_k;
        c3_df2_topk_pass1_kernel<<<128, 256, 0, stream>>>(
            d_logits, vocab, cfg_.logit_scale, K, d_topk_partials_);
        cudaError_t rc = cudaGetLastError();
        if (rc != cudaSuccess) return rc;
        c3_df2_topk_pass2_kernel<<<1, 256, 0, stream>>>(
            d_topk_partials_, 128 * K, K,
            d_topk_ids_ + static_cast<size_t>(row_i) * K,
            d_topk_vals_ + static_cast<size_t>(row_i) * K);
        return cudaGetLastError();
    }

    // Syncs top-K candidates + selector hidden projections D2H (<10 KiB total!) and runs
    // the Markov bigram chain selector on host RAM (<0.02 ms).
    cudaError_t finish_select_host(int anchor, int n_draft, int* out_draft, cudaStream_t stream) {
        const int K = cfg_.selector_top_k;
        const int R = cfg_.selector_rank;
        cudaError_t rc = cudaMemcpyAsync(h_topk_ids_.data(), d_topk_ids_,
                                         sizeof(int) * static_cast<size_t>(n_draft) * K,
                                         cudaMemcpyDeviceToHost, stream);
        if (rc != cudaSuccess) return rc;
        rc = cudaMemcpyAsync(h_topk_vals_.data(), d_topk_vals_,
                             sizeof(float) * static_cast<size_t>(n_draft) * K,
                             cudaMemcpyDeviceToHost, stream);
        if (rc != cudaSuccess) return rc;
        if (d_sel_hidden_ != nullptr) {
            rc = cudaMemcpyAsync(h_hp_.data(), d_hp_,
                                 sizeof(float) * static_cast<size_t>(n_draft) * R,
                                 cudaMemcpyDeviceToHost, stream);
            if (rc != cudaSuccess) return rc;
        }
        rc = cudaStreamSynchronize(stream);
        if (rc != cudaSuccess) return rc;

        model_.select_draft_chain(anchor, h_topk_ids_.data(), h_topk_vals_.data(),
                                  d_sel_hidden_ != nullptr ? h_hp_.data() : nullptr,
                                  n_draft, out_draft);
        return cudaSuccess;
    }

    float* dev_embed_buf() { return d_h_; }
    const float* dev_draft_hidden() const { return d_o_; }

private:
    struct DevLayer {
        float* attn_norm = nullptr;
        float* attn_conv_base = nullptr;
        uint8_t* attn_conv_proj = nullptr;
        uint8_t* attn_q = nullptr;
        float* attn_q_norm = nullptr;
        uint8_t* attn_k = nullptr;
        float* attn_k_norm = nullptr;
        uint8_t* attn_v = nullptr;
        uint8_t* attn_o = nullptr;
        float* ffn_norm = nullptr;
        float* ffn_conv_base = nullptr;
        uint8_t* ffn_conv_proj = nullptr;
        uint8_t* ffn_gate = nullptr;
        uint8_t* ffn_up = nullptr;
        uint8_t* ffn_down = nullptr;
    };

    bool alloc_dev_(void** dst, size_t bytes, std::string& err) {
        if (bytes == 0) {
            *dst = nullptr;
            return true;
        }
        cudaError_t rc = cudaMalloc(dst, bytes);
        if (rc != cudaSuccess) {
            err = std::string("dflash2: cudaMalloc(") + std::to_string(bytes) +
                  ") failed: " + cudaGetErrorString(rc);
            return false;
        }
        allocs_.push_back(*dst);
        vram_bytes_ += bytes;
        return true;
    }

    C3DFlash2Model model_;
    C3DFlash2Config cfg_;
    bool ready_ = false;
    size_t vram_bytes_ = 0;
    int ctx_len_ = 0;

    std::vector<void*> allocs_;
    std::vector<DevLayer> layers_;
    float* d_enc_norm_ = nullptr;
    uint8_t* d_fc_ = nullptr;
    float* d_out_norm_ = nullptr;
    uint8_t* d_sel_hidden_ = nullptr;
    __nv_bfloat16* d_k_ring_ = nullptr;
    __nv_bfloat16* d_v_ring_ = nullptr;

    float* d_h_ = nullptr;
    float* d_x_ = nullptr;
    float* d_xc_ = nullptr;
    float* d_dyn_ = nullptr;
    float* d_q_ = nullptr;
    float* d_k_ = nullptr;
    float* d_v_ = nullptr;
    float* d_att_o_ = nullptr;
    float* d_o_ = nullptr;
    float* d_gate_ = nullptr;
    float* d_up_ = nullptr;
    float* d_hp_ = nullptr;
    C3Df2TopKPair* d_topk_partials_ = nullptr;
    int* d_topk_ids_ = nullptr;
    float* d_topk_vals_ = nullptr;

    std::vector<int> h_topk_ids_;
    std::vector<float> h_topk_vals_;
    std::vector<float> h_hp_;
};

}  // namespace strata::cascade3::spec
