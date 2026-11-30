// src/ling/ling_sample.hpp - maya-ling's sampler: a request's sampling settings, the next token's distribution from a
// whole row of logits (ling_main.cu's serve loop, on the host) or from a row's candidates (ling_kernels.cu's
// sample_rows, on the card - the selection and the distribution below are the same code on the CPU), and a draw from
// one.  Header-only, so tests/ling_sample_test.cpp checks the card's path against the host's without a GPU.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <random>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define LING_SAMPLE_HD __host__ __device__ __forceinline__
#else
#define LING_SAMPLE_HD inline
#endif

namespace ling::sample {

// A request's sampling as the engine takes it (the serve loop's GEN line: temperature, top_k, top_p, min_p and the
// repetition penalties over the history's last pen_n tokens; pen_n = 0: no penalties).
struct Params {
    float temperature = 1.0f;
    float top_p = 1.0f;
    float min_p = 0.0f;
    int top_k = 0;
    int pen_n = 0;
    float pen_repeat = 1.0f;
    float pen_freq = 0.0f;
    float pen_present = 0.0f;
};

inline bool penalised(const Params& p) {
    return p.pen_n != 0 && (std::fabs(p.pen_repeat - 1.0f) > 1e-6f || std::fabs(p.pen_freq) > 1e-6f ||
                            std::fabs(p.pen_present) > 1e-6f);
}

// A row's candidates as the card leaves them for the host: the ids and their share of the distribution, the most
// likely first (ties: the lower id), summing to 1.  kCandMax is also the room sample_rows has (a row with more tied
// candidates than that is the host's).
constexpr int kCandMax = 64;
struct Row {
    int n;
    int id[kCandMax];
    double p[kCandMax];
};

// A float's order as an unsigned key: larger value, larger key; -0.0 as +0.0 (the comparisons below see the two as
// equal, so the keys must too).
LING_SAMPLE_HD uint32_t key_of(float v) {
    uint32_t u;
    memcpy(&u, &v, sizeof u);
    u = (u == 0x80000000u) ? 0u : u;
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// The distribution over a row's candidates (ids and logits, the most likely first by logit desc then id asc, as
// row_cands and sample_rows leave them): temperature, softmax, min_p, top_p, renormalised - dist_row's arithmetic
// without the row, and sample_rows_kernel's last step.  n: the entries written (0: nothing to sample - the caller
// keeps the whole row).
LING_SAMPLE_HD int dist_from_cands(const int* ids, const float* vals, int n, const Params& p, Row* out) {
    if (n <= 0 || n > kCandMax) return 0;
    const float inv_t = 1.0f / p.temperature;
    const float m = vals[0];
    double sum = 0.0;
    for (int i = 0; i < n; ++i) {
        const double q = exp((double) (vals[i] - m) * (double) inv_t);
        out->p[i] = q;
        sum += q;
    }
    if (!(sum > 0.0)) return 0;
    for (int i = 0; i < n; ++i) out->p[i] /= sum;
    int keep = n;
    if (p.min_p > 0.0f && n > 1) {
        const double thr = (double) p.min_p * out->p[0];
        keep = 1;
        while (keep < n && out->p[keep] >= thr) ++keep;
    }
    if (p.top_p > 0.0f && p.top_p < 1.0f && keep > 1) {
        double cum = 0.0;
        int k = 0;
        for (int i = 0; i < keep; ++i) {
            cum += out->p[i];
            k = i + 1;
            if (cum >= (double) p.top_p) break;
        }
        keep = k;
    }
    if (keep < 1) keep = 1;
    double norm = 0.0;
    for (int i = 0; i < keep; ++i) norm += out->p[i];
    if (norm > 0.0) {
        for (int i = 0; i < keep; ++i) out->p[i] /= norm;
    }
    for (int i = 0; i < keep; ++i) out->id[i] = ids[i];
    out->n = keep;
    return keep;
}

// The k largest of a row within the serve loop's cut (its largest minus 40 * temperature), by logit desc then id asc:
// what sample_rows (ling_kernels.cu) leaves on the card, here on the CPU.  cap: the room the caller has (kCandMax).
// 0: the card cannot take this row - no top_k or a larger one than the room, a temperature of 0, or a value that is
// not finite (its keys cannot order it: the host's dist_row keeps such a row).
inline int row_cands(const float* lg, int V, const Params& p, int cap, int* ids, float* vals) {
    if (V <= 0 || cap <= 0 || !(p.top_k > 0) || p.top_k > cap || !(p.temperature > 0.0f)) return 0;
    float best = lg[0];
    for (int i = 0; i < V; ++i) {
        if (!std::isfinite(lg[i])) return 0;
        if (lg[i] > best) best = lg[i];
    }
    const float cut = best - 40.0f * p.temperature;
    int cnt = 0;
    for (int i = 0; i < V; ++i)
        if (lg[i] >= cut) ++cnt;
    const int k = p.top_k < cnt ? p.top_k : cnt;
    if (k <= 0 || k > cap) return 0;
    std::vector<std::pair<uint32_t, int>> c;   // (key, id)
    c.reserve((size_t) cnt);
    for (int i = 0; i < V; ++i)
        if (lg[i] >= cut) c.push_back({key_of(lg[i]), i});
    const auto better = [](const std::pair<uint32_t, int>& a, const std::pair<uint32_t, int>& b) {
        return a.first > b.first || (a.first == b.first && a.second < b.second);
    };
    std::nth_element(c.begin(), c.begin() + (k - 1), c.end(), better);
    std::sort(c.begin(), c.begin() + k, better);
    for (int i = 0; i < k; ++i) {
        ids[i] = c[(size_t) i].second;
        vals[i] = lg[ids[i]];
    }
    return k;
}

// The next token's distribution from a whole row (ling_main.cu's build_target_dist): the penalties over the history's
// last pen_n tokens, then greedy (temperature <= 0: the argmax alone, ties to the lower id) or the row's candidates
// within 40 * temperature of its largest with top_k, temperature, min_p and top_p - (token, probability) pairs, the
// most likely first (ties: the lower id first), summing to 1.
inline std::vector<std::pair<int, double>> dist_row(const float* logits, int V, const Params& p,
                                                    const std::vector<int>& hist) {
    std::vector<float> pen_buf;
    const float* lg = logits;
    if (penalised(p) && !hist.empty()) {
        pen_buf.assign(logits, logits + V);
        std::unordered_map<int, int> cnt;
        const size_t n_h = hist.size();
        const size_t start = (p.pen_n > 0 && (size_t) p.pen_n < n_h) ? (n_h - (size_t) p.pen_n) : 0;
        for (size_t i = start; i < n_h; ++i) {
            const int id = hist[i];
            if (id >= 0 && id < V) cnt[id]++;
        }
        for (const auto& kv : cnt) {
            float& v = pen_buf[(size_t) kv.first];
            if (std::fabs(p.pen_repeat - 1.0f) > 1e-6f) v = v > 0.0f ? (v / p.pen_repeat) : (v * p.pen_repeat);
            v -= (float) kv.second * p.pen_freq + p.pen_present;
        }
        lg = pen_buf.data();
    }

    int best_id = 0;
    float best_v = lg[0];
    for (int i = 1; i < V; ++i) {
        if (lg[i] > best_v) {
            best_v = lg[i];
            best_id = i;
        }
    }
    if (p.temperature <= 0.0f) return {{best_id, 1.0}};

    const float inv_t = 1.0f / p.temperature;
    const float cut = best_v - 40.0f * p.temperature;
    std::vector<std::pair<int, float>> cands;
    cands.reserve(256);
    for (int i = 0; i < V; ++i) {
        if (lg[i] >= cut) cands.push_back({i, lg[i]});
    }
    if (cands.empty()) return {{best_id, 1.0}};

    auto cmp_desc = [](const std::pair<int, float>& a, const std::pair<int, float>& b) {
        return a.second > b.second || (a.second == b.second && a.first < b.first);
    };
    if (p.top_k > 0 && (int) cands.size() > p.top_k) {
        std::nth_element(cands.begin(), cands.begin() + p.top_k, cands.end(), cmp_desc);
        cands.resize((size_t) p.top_k);
    }
    std::sort(cands.begin(), cands.end(), cmp_desc);

    std::vector<std::pair<int, double>> dist;
    dist.reserve(cands.size());
    double sum = 0.0;
    const float m = cands[0].second;
    for (const auto& kv : cands) {
        const double q = std::exp((double) (kv.second - m) * (double) inv_t);
        dist.push_back({kv.first, q});
        sum += q;
    }
    if (sum <= 0.0) return {{best_id, 1.0}};
    for (auto& kv : dist) kv.second /= sum;

    if (p.min_p > 0.0f && dist.size() > 1) {
        const double thr = (double) p.min_p * dist[0].second;
        size_t keep = 1;
        while (keep < dist.size() && dist[keep].second >= thr) ++keep;
        dist.resize(keep);
    }
    if (p.top_p > 0.0f && p.top_p < 1.0f && dist.size() > 1) {
        double cum = 0.0;
        size_t keep = 0;
        for (size_t i = 0; i < dist.size(); ++i) {
            cum += dist[i].second;
            keep = i + 1;
            if (cum >= (double) p.top_p) break;
        }
        dist.resize(std::max<size_t>(1, keep));
    }
    double norm = 0.0;
    for (const auto& kv : dist) norm += kv.second;
    if (norm > 0.0) {
        for (auto& kv : dist) kv.second /= norm;
    }
    return dist;
}

// A draw from d, without `skip` (renormalised; -1: none)
inline int draw_from_dist(const std::vector<std::pair<int, double>>& d, std::mt19937_64& rng, int skip = -1) {
    if (d.empty()) return 0;
    double total = 0.0;
    for (const auto& kv : d)
        if (kv.first != skip) total += kv.second;
    if (total <= 0.0) return d[0].first;
    std::uniform_real_distribution<double> u(0.0, total);
    double r = u(rng);
    for (const auto& kv : d) {
        if (kv.first == skip) continue;
        r -= kv.second;
        if (r <= 0.0) return kv.first;
    }
    for (auto it = d.rbegin(); it != d.rend(); ++it)
        if (it->first != skip) return it->first;
    return d[0].first;
}

}  // namespace ling::sample
