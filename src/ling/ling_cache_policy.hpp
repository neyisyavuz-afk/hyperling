// ling_cache_policy.hpp - the VRAM expert cache's placement rules (part L), host code without CUDA or model types.
//
// Only *where* an expert is computed depends on these rules (a VRAM slot or the CPU lane), never what is computed.
// Every default reproduces the engine as it was before the options existed, bit for bit in its decisions:
//   --warm-min-tokens 0    every prefill call re-ranks the cache from its prompt counts (the warm)
//   --warm-blend 1         the warm ranks by the prompt counts alone (stable sort, residents first on ties)
//   --promo-hyst 1         a CPU-lane expert replaces a resident when score(best) > hyst * score(victim) + margin
//   --promo-margin 0
//   --promo-decay 0.98     the routing score's decay per position (lane scores and the GPU-fetch path's scores)
//   --promo-budget 32      promotions a token over all layers
// The offline simulator tools/ling_cache_sim.py implements the same rules in Python and picks the settings.
//
// The additive margin follows Strata's --adapt-min-gain (engine/src/program/generate.cpp, adapt_min_gain: "an expert
// is swapped into the VRAM tier only when its decayed routing count beats the one it replaces by more than this").
// Strata: MIT License, Copyright (c) 2026 Niko1221 and the Strata contributors.  Only the rule is taken, no code.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <vector>

namespace ling::cpol {

struct Opts {
    int warm_min_tokens = 0;      // a prefill call shorter than this leaves the placement (its counts carry over)
    float warm_blend = 1.0f;      // 1: the prompt counts alone; a < 1: a * prompt share + (1 - a) * score share
    float promo_hyst = 1.0f;      // promotion: best > hyst * victim + margin
    float promo_margin = 0.0f;
    float promo_decay = 0.98f;    // per position
    int promo_budget = 32;        // per token (all layers)

    bool is_default() const {
        return warm_min_tokens == 0 && warm_blend >= 1.0f && promo_hyst == 1.0f && promo_margin == 0.0f &&
               promo_decay == 0.98f && promo_budget == 32;
    }
};

// Whether a prefill call of `call_tokens` re-ranks the cache.
inline bool warm_due(int call_tokens, const Opts& o) { return call_tokens >= o.warm_min_tokens; }

// The warm's rank of all NE experts into `order` (best first).
//   blend >= 1: by pf count, descending; equal counts: residents (h_slot >= 0) first; then expert id (stable sort) -
//               exactly the engine's former comparator.
//   blend <  1: by key = blend * pf / sum(pf) + (1 - blend) * score / sum(score), same tie rules.  score: the
//               layer's current routing scores (the decode's learned placement).
inline void warm_order(const uint32_t* pf, const int* h_slot, const float* score, int NE, float blend,
                       std::vector<int>& order) {
    order.resize((size_t) NE);
    std::iota(order.begin(), order.end(), 0);
    if (blend >= 1.0f || score == nullptr) {
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
            if (pf[a] != pf[b]) return pf[a] > pf[b];
            return (h_slot[a] >= 0) > (h_slot[b] >= 0);
        });
        return;
    }
    double ps = 0.0, ss = 0.0;
    for (int e = 0; e < NE; ++e) {
        ps += (double) pf[e];
        ss += (double) std::max(0.0f, score[e]);
    }
    const double a = std::max(0.0f, blend);
    std::vector<double> key((size_t) NE);
    for (int e = 0; e < NE; ++e)
        key[(size_t) e] = a * (ps > 0.0 ? (double) pf[e] / ps : 0.0) +
                          (1.0 - a) * (ss > 0.0 ? (double) std::max(0.0f, score[e]) / ss : 0.0);
    std::stable_sort(order.begin(), order.end(), [&](int x, int y) {
        if (key[(size_t) x] != key[(size_t) y]) return key[(size_t) x] > key[(size_t) y];
        return (h_slot[x] >= 0) > (h_slot[y] >= 0);
    });
}

// The scores the inline warm leaves (ffn_moe_prefill_macro): min(8, 1.5 * pf / pf of the n_res-th ranked), so the
// new residents start at >= 1.5.  blend < 1 mixes them with the old scores (the decode keeps part of what it learnt).
inline void warm_scores_inline(const uint32_t* pf, const std::vector<int>& order, int n_res, int NE, float blend,
                               std::vector<float>& score) {
    score.resize((size_t) NE);
    const float ref_c = std::max(1.0f, (float) pf[order[(size_t) (n_res - 1)]]);
    for (int e = 0; e < NE; ++e) {
        const float w = std::min(8.0f, 1.5f * (float) pf[e] / ref_c);
        score[(size_t) e] = blend >= 1.0f ? w : blend * w + (1.0f - blend) * score[(size_t) e];
    }
}

// The scores the borrowed layers' restore leaves: 4 * pf / max(pf); blend as above.
inline void warm_scores_norm(const uint32_t* pf, uint32_t max_c, int NE, float blend, std::vector<float>& score) {
    score.resize((size_t) NE, 0.0f);
    const float norm = 4.0f / (float) std::max<uint32_t>(1u, max_c);
    for (int e = 0; e < NE; ++e) {
        const float w = (float) pf[e] * norm;
        score[(size_t) e] = blend >= 1.0f ? w : blend * w + (1.0f - blend) * score[(size_t) e];
    }
}

// A promotion's test.  With the defaults this is `best > worst` (1.0f * v + 0.0f == v for every finite v >= 0).
inline bool promo_beats(float best, float victim, const Opts& o) {
    return best > o.promo_hyst * victim + o.promo_margin;
}

// The decay over a window of W positions (W == 1: the factor itself, like the engine's single-token path).
inline float decay_pow(const Opts& o, int W) { return W == 1 ? o.promo_decay : powf(o.promo_decay, (float) W); }

}  // namespace ling::cpol
