// tests/ling_sample_test.cpp - maya-ling's sampler (src/ling/ling_sample.hpp) on the CPU, no GPU:
//   1. dist_row() is the serve loop's own distribution as v1.1.84 built it (dist_frozen below, the code it replaced,
//      bit for bit): temperature, top_k, top_p, min_p, the 40 * temperature cut, ties, -0.0, penalties;
//   2. the card's path (row_cands + dist_from_cands - the code k::sample_rows runs) gives the host's distribution
//      exactly: the same ids in the same order, the same probabilities, bit for bit;
//   3. its draws follow that distribution: chi-square on the candidates and Kolmogorov's two-sample distance against
//      the host's own draws;
//   4. the rows the card leaves to the host (a value that is not finite, no top_k, more than kCandMax).
//     g++ -O2 -std=c++17 -Isrc/ling tests/ling_sample_test.cpp -o build/ling_sample_test
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <unordered_map>
#include <utility>
#include <vector>

#include "ling_sample.hpp"

using namespace ling::sample;

// v1.1.84's build_target_dist (src/ling/ling_main.cu, before it moved to ling_sample.hpp): the reference the extractions
// above are measured against, kept here as it was - penalties, the argmax at temperature <= 0, then the 40 * temperature
// cut, top_k, softmax, min_p, top_p.  (ServeReq's fields became Params, the body is unchanged.)
static std::vector<std::pair<int, double>> dist_frozen(const float* logits, int V, const Params& r,
                                                       const std::vector<int>& hist) {
    std::vector<float> pen_buf;
    const float* lg = logits;
    const bool has_pen = (r.pen_n != 0) && (std::fabs(r.pen_repeat - 1.0f) > 1e-6f || std::fabs(r.pen_freq) > 1e-6f ||
                                            std::fabs(r.pen_present) > 1e-6f);
    if (has_pen && !hist.empty()) {
        pen_buf.assign(logits, logits + V);
        std::unordered_map<int, int> cnt;
        const size_t n_h = hist.size();
        const size_t start = (r.pen_n > 0 && (size_t) r.pen_n < n_h) ? (n_h - (size_t) r.pen_n) : 0;
        for (size_t i = start; i < n_h; ++i) {
            const int id = hist[i];
            if (id >= 0 && id < V) cnt[id]++;
        }
        for (const auto& kv : cnt) {
            float& v = pen_buf[(size_t) kv.first];
            if (std::fabs(r.pen_repeat - 1.0f) > 1e-6f) v = v > 0.0f ? (v / r.pen_repeat) : (v * r.pen_repeat);
            v -= (float) kv.second * r.pen_freq + r.pen_present;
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
    if (r.temperature <= 0.0f) return {{best_id, 1.0}};

    const float inv_t = 1.0f / r.temperature;
    const float cut = best_v - 40.0f * r.temperature;
    std::vector<std::pair<int, float>> cands;
    cands.reserve(256);
    for (int i = 0; i < V; ++i) {
        if (lg[i] >= cut) cands.push_back({i, lg[i]});
    }
    if (cands.empty()) return {{best_id, 1.0}};

    auto cmp_desc = [](const std::pair<int, float>& a, const std::pair<int, float>& b) {
        return a.second > b.second || (a.second == b.second && a.first < b.first);
    };
    if (r.top_k > 0 && (int) cands.size() > r.top_k) {
        std::nth_element(cands.begin(), cands.begin() + r.top_k, cands.end(), cmp_desc);
        cands.resize((size_t) r.top_k);
    }
    std::sort(cands.begin(), cands.end(), cmp_desc);

    std::vector<std::pair<int, double>> dist;
    dist.reserve(cands.size());
    double sum = 0.0;
    const float m = cands[0].second;
    for (const auto& kv : cands) {
        const double p = std::exp((double) (kv.second - m) * (double) inv_t);
        dist.push_back({kv.first, p});
        sum += p;
    }
    if (sum <= 0.0) return {{best_id, 1.0}};
    for (auto& kv : dist) kv.second /= sum;

    if (r.min_p > 0.0f && dist.size() > 1) {
        const double thr = (double) r.min_p * dist[0].second;
        size_t keep = 1;
        while (keep < dist.size() && dist[keep].second >= thr) ++keep;
        dist.resize(keep);
    }
    if (r.top_p > 0.0f && r.top_p < 1.0f && dist.size() > 1) {
        double cum = 0.0;
        size_t keep = 0;
        for (size_t i = 0; i < dist.size(); ++i) {
            cum += dist[i].second;
            keep = i + 1;
            if (cum >= (double) r.top_p) break;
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

// the card's path on the CPU: row_cands into (ids, logits), then the distribution over them
static int card_dist(const float* row, int V, const Params& p, std::vector<std::pair<int, double>>& out) {
    int ids[kCandMax];
    float vals[kCandMax];
    const int n = row_cands(row, V, p, kCandMax, ids, vals);
    if (n <= 0) return 0;
    Row r;
    r.n = 0;
    const int m = dist_from_cands(ids, vals, n, p, &r);
    out.resize((size_t) m);
    for (int i = 0; i < m; ++i) out[(size_t) i] = {r.id[i], r.p[i]};
    return m;
}

int main() {
    std::mt19937_64 rng(11);
    std::normal_distribution<float> nd(0.0f, 3.0f);
    int bad = 0, bad_frozen = 0, cases = 0, frozen_cases = 0, pen_cases = 0;
    double worst_row_dp = 0.0, worst_frozen_dp = 0.0;

    // 1 + 2: a row's distribution, the host's and the card's
    const int V = 4000;
    for (int it = 0; it < 6000; ++it) {
        std::vector<float> row((size_t) V);
        for (float& x : row) x = nd(rng);
        for (int i = 0; i < 30; ++i) row[(size_t) (rng() % V)] = row[(size_t) (rng() % V)];   // (ties)
        if (it % 5 == 0) {
            row[(size_t) (rng() % V)] = 0.0f;
            row[(size_t) (rng() % V)] = -0.0f;
        }
        if (it % 7 == 0) {   // (many ties at the top)
            const float top = *std::max_element(row.begin(), row.end());
            for (int i = 0; i < 25; ++i) row[(size_t) (rng() % V)] = top;
        }
        Params p;
        const float temps[] = {0.6f, 0.8f, 1.0f, 1.3f};
        const int ks[] = {1, 5, 20, 64};
        const float ps[] = {1.0f, 0.95f, 0.8f};
        p.temperature = temps[rng() % 4];
        p.top_k = ks[rng() % 4];
        p.top_p = ps[rng() % 3];
        p.min_p = rng() % 3 == 0 ? 0.05f : 0.0f;
        std::vector<int> hist;
        if (rng() % 2) {
            p.pen_n = rng() % 2 ? 8 : 64;
            const float rep[] = {1.0f, 1.1f, 0.9f}, fr[] = {0.0f, 0.2f}, pr[] = {0.0f, 0.4f, -0.3f};
            p.pen_repeat = rep[rng() % 3];
            p.pen_freq = fr[rng() % 2];
            p.pen_present = pr[rng() % 3];
            for (int i = 0; i < 300; ++i) hist.push_back((int) (rng() % (unsigned) V));
        }
        const auto want = dist_row(row.data(), V, p, hist);
        // (a) the host's own, against v1.1.84's code - penalties and all
        const auto frozen = dist_frozen(row.data(), V, p, hist);
        ++frozen_cases;
        bool same = want.size() == frozen.size();
        for (size_t i = 0; same && i < want.size(); ++i) {
            same = want[i].first == frozen[i].first;
            worst_frozen_dp = std::max(worst_frozen_dp, std::fabs(want[i].second - frozen[i].second));
        }
        if (!same) {
            if (++bad_frozen <= 5)
                std::printf("MISMATCH (frozen) case %d: %zu vs %zu entries\n", it, want.size(), frozen.size());
        }
        // (b) the card's, against the host's - where the card takes the row at all
        if (penalised(p)) {
            ++pen_cases;
            continue;
        }
        std::vector<std::pair<int, double>> card;
        const int n = card_dist(row.data(), V, p, card);
        ++cases;
        if (n <= 0) {
            if (++bad <= 5) std::printf("MISMATCH case %d: the card left the row (top_k %d, T %.2f)\n", it, p.top_k,
                                        p.temperature);
            continue;
        }
        same = card.size() == want.size();
        for (size_t i = 0; same && i < card.size(); ++i) {
            same = card[i].first == want[i].first;
            worst_row_dp = std::max(worst_row_dp, std::fabs(card[i].second - want[i].second));
        }
        if (!same && ++bad <= 5) {
            std::printf("MISMATCH case %d: T %.2f top_k %d top_p %.2f min_p %.2f: %zu vs %zu entries, %d / %d first\n",
                        it, p.temperature, p.top_k, p.top_p, p.min_p, card.size(), want.size(),
                        card.empty() ? -1 : card[0].first, want.empty() ? -1 : want[0].first);
        }
    }
    std::printf("the card's distribution against the host's: %d of %d differ (largest |dp| %.1e)\n", bad, cases,
                worst_row_dp);
    std::printf("the host's against v1.1.84's code: %d of %d differ (largest |dp| %.1e; %d penalised)\n", bad_frozen,
                frozen_cases, worst_frozen_dp, pen_cases);

    // 3: draws from the card's distribution follow it - chi-square (k - 1 degrees of freedom) and Kolmogorov's
    // two-sample distance against the host's draws
    int draws_bad = 0;
    for (int trial = 0; trial < 4; ++trial) {
        const int Vd = 600;
        std::normal_distribution<float> tight(0.0f, 1.2f);   // (a row whose top_k candidates are close: 10 to 20 of them)
        std::vector<float> row((size_t) Vd);
        for (float& x : row) x = tight(rng);
        row[(size_t) (rng() % Vd)] = *std::max_element(row.begin(), row.end());   // (a tie at the top)
        Params p;
        p.temperature = trial % 2 ? 1.0f : 0.8f;
        p.top_k = 20;
        p.top_p = trial < 2 ? 0.95f : 1.0f;
        const auto want = dist_row(row.data(), Vd, p, {});
        std::vector<std::pair<int, double>> card;
        if (card_dist(row.data(), Vd, p, card) <= 0) {
            std::printf("FAIL trial %d: the card left the row\n", trial);
            ++draws_bad;
            continue;
        }
        const long N = 400000;
        std::mt19937_64 r1(1000 + (unsigned) trial), r2(2000 + (unsigned) trial);
        std::unordered_map<int, long> c1, c2;
        for (long i = 0; i < N; ++i) {
            ++c1[draw_from_dist(card, r1)];
            ++c2[draw_from_dist(want, r2)];
        }
        double chi2 = 0.0, dmax = 0.0, cum1 = 0.0, cum2 = 0.0;
        for (const auto& [t, q] : want) {
            const double e = (double) N * q;
            const double o = (double) c1[t];
            chi2 += (o - e) * (o - e) / e;
            cum1 += o / (double) N;
            cum2 += (double) c2[t] / (double) N;
            dmax = std::max(dmax, std::fabs(cum1 - cum2));
        }
        const double dof = (double) want.size() - 1.0;
        const double chi_lim = dof + 6.0 * std::sqrt(2.0 * dof);   // (~4 sigma: p < 1e-4)
        const double ks_lim = 1.95 / std::sqrt((double) N);        // (two samples, p = 0.001)
        const bool ok = chi2 > 0.0 && chi2 < chi_lim && dmax < ks_lim;
        if (!ok) ++draws_bad;
        std::printf("draws trial %d: %zu candidates, chi-square %.1f (limit %.1f on %.0f dof), KS %.4f (limit %.4f) %s\n",
                    trial, want.size(), chi2, chi_lim, dof, dmax, ks_lim, ok ? "" : "FAILED");
    }

    // 4: the rows the card leaves to the host
    {
        std::vector<float> row((size_t) 64, 1.0f);
        Params p;
        p.top_k = 20;
        int ids[kCandMax];
        float vals[kCandMax];
        int bad4 = 0;
        const auto leaves = [&](const char* what, const Params& pp, std::vector<float> rr) {
            const int n = row_cands(rr.data(), (int) rr.size(), pp, kCandMax, ids, vals);
            if (n != 0) {
                std::printf("FAIL: %s was taken by the card (%d candidates)\n", what, n);
                ++bad4;
            }
        };
        std::vector<float> nan_row = row;
        nan_row[7] = std::nanf("");
        leaves("a NaN", p, nan_row);
        std::vector<float> inf_row = row;
        inf_row[9] = INFINITY;
        leaves("an infinity", p, inf_row);
        Params no_k = p;
        no_k.top_k = 0;
        leaves("no top_k", no_k, row);
        Params big_k = p;
        big_k.top_k = kCandMax + 1;
        leaves("a top_k beyond kCandMax", big_k, row);
        Params cold = p;
        cold.temperature = 0.0f;
        leaves("a temperature of 0", cold, row);
        // ... and takes an ordinary row
        if (row_cands(row.data(), (int) row.size(), p, kCandMax, ids, vals) != 20) {
            std::printf("FAIL: an ordinary row was not taken by the card\n");
            ++bad4;
        }
        draws_bad += bad4;
    }

    const bool ok = bad == 0 && bad_frozen == 0 && draws_bad == 0 && worst_frozen_dp == 0.0;
    std::printf("%s\n", ok ? "OK" : "FAILED");
    return ok ? 0 : 1;
}
