// src/ling/ling_mla_pf.hpp - the fused (flash) MLA prefill attention's option and its arithmetic on the host.
// Host code only: tests/ling_unit_test.cpp runs the emulation against a double reference.
//
//   LING_MLA_PF=2 (or LING_MLA_PF=flash)   Model::mla_prefill's unabsorbed tiled path computes each expanded K/V tile
//                                          with one fused kernel (ling::k::mla_pf_flash) instead of the per (head,
//                                          256-query, 1024-key) cuBLAS score GEMMs + softmax kernel + P.V GEMM: the
//                                          scores S and probabilities P stay in registers / shared memory instead of
//                                          going through global memory (FP32 S and FP16 P, ~384 B per query-key pair
//                                          and layer).  Unset / anything else: the cuBLAS path as before.
//
// The arithmetic is the cuBLAS path's: FP16 query / key / value operands, FP32 accumulation of the scores (scaled in
// FP32), exp in FP32 against the running row maximum, P rounded to FP16 for the P.V product, FP32 accumulation of O,
// FP32 row sums of the unrounded p.  Only the order of the sums differs: the running maximum and the rescale of O step
// every kKS = 32 keys instead of every 1024, and the two score GEMMs (nope, rope) are one 192-wide dot product.  So the
// context differs from the cuBLAS path by rounding only (as FlashAttention from unfused attention).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstring>

namespace ling::mla_pf {

constexpr int kBQ = 64;    // query rows per block (4 warps x 16)
constexpr int kKS = 32;    // keys per inner step (the online softmax's granularity)
constexpr int kQN = 128;   // nope part of the query / key head
constexpr int kR = 64;     // rope part
constexpr int kQK = kQN + kR;
constexpr int kVH = 128;   // value head

// 2: fused kernel; 1: cuBLAS path (default)
inline int parse_mode(const char* e) {
    if (e == nullptr) return 1;
    if (std::strcmp(e, "2") == 0 || std::strcmp(e, "flash") == 0) return 2;
    return 1;
}

// The kernel is built for these head sizes only; others keep the cuBLAS path
inline bool shapes_ok(int qk_nope, int n_rot, int v_head) {
    return qk_nope == kQN && n_rot == kR && v_head == kVH;
}

// One expanded K/V tile's update of the online-softmax state, in the kernel's order: for each query row t of the
// chunk (absolute position pos0 + t) and each step of ks keys of the tile (keys k0 + j, j < BK, causal: k0 + j <=
// pos0 + t): scores s = scale * (q . k) (float), step maximum, m_new = max(m, step max), p = exp(s - m_new),
// O = O * alpha + round16(p) . v, l = l * alpha + sum(p).  ks = BK is the cuBLAS path's order (one step per tile).
//   q [H][T][kQK], k [H][BK][kQK], v [H][BK][kVH] (values already FP16-exact); m, l [H][T]; o [H][T][kVH].
template <class Round16>
inline void emulate_tile(const float* q, const float* k, const float* v, int H, int T, int k0, int BK, int pos0,
                         float scale, int ks, float* m, float* l, float* o, Round16 r16) {
    float sc[1024];
    for (int h = 0; h < H; ++h)
        for (int t = 0; t < T; ++t) {
            const int valid = std::min(BK, std::max(0, pos0 + t - k0 + 1));
            const float* qr = q + ((size_t) h * T + t) * kQK;
            float* orow = o + ((size_t) h * T + t) * kVH;
            float& mr = m[(size_t) h * T + t];
            float& lr = l[(size_t) h * T + t];
            for (int j0 = 0; j0 < valid; j0 += ks) {
                const int n = std::min(ks, valid - j0);
                float mx = -INFINITY;
                for (int j = 0; j < n; ++j) {
                    const float* kr = k + ((size_t) h * BK + j0 + j) * kQK;
                    float a = 0.0f;
                    for (int c = 0; c < kQK; ++c) a += qr[c] * kr[c];
                    sc[j] = a * scale;
                    mx = std::max(mx, sc[j]);
                }
                const float m_new = std::max(mr, mx);
                const float alpha = mr == -INFINITY ? 0.0f : std::exp(mr - m_new);
                float sum = 0.0f;
                for (int d = 0; d < kVH; ++d) orow[d] *= alpha;
                for (int j = 0; j < n; ++j) {
                    const float p = std::exp(sc[j] - m_new);
                    sum += p;
                    const float p16 = r16(p);
                    const float* vr = v + ((size_t) h * BK + j0 + j) * kVH;
                    for (int d = 0; d < kVH; ++d) orow[d] += p16 * vr[d];
                }
                lr = lr * alpha + sum;
                mr = m_new;
            }
        }
}

}  // namespace ling::mla_pf
