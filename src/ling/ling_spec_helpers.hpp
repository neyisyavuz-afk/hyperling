#pragma once
#include <algorithm>
#include <cstddef>
#include <vector>

namespace ling { namespace spec {
inline int window_start(int pos, int window) {
    return window > 0 && pos >= window ? pos - window + 1 : 0;
}

// History consists of committed tokens followed by the current token, without copying it.
inline void suffix_draft(const std::vector<int>& hist, int current, int max_k, int min_gram,
                         std::vector<int>& out) {
    out.clear();
    const size_t n = hist.size() + 1;
    if (max_k <= 0 || n < 4) return;
    auto at = [&](size_t i) { return i == hist.size() ? current : hist[i]; };
    const size_t lo = n > 16384 ? n - 16384 : 0;
    // the longest suffix first: up to 8 tokens, or up to min_gram where that is longer (--lookup-min-gram 9..16)
    for (size_t g = std::min<size_t>(std::max<size_t>(8, (size_t) min_gram), n - 1); g >= (size_t) min_gram; --g) {
        if (n < g + 2) continue;
        for (size_t pos = n - g - 1;; --pos) {
            bool eq = true;
            for (size_t j = 0; j < g; ++j) if (at(pos + j) != at(n - g + j)) { eq = false; break; }
            if (eq) {
                const size_t take = std::min<size_t>((size_t) max_k, n - (pos + g));
                for (size_t k = 0; k < take; ++k) out.push_back(at(pos + g + k));
                return;
            }
            if (pos <= lo) break;
        }
    }
}
// Probe periodically after a pause so the gate can recover when the workload changes.
struct LookupGate {
    double ema = 0.65;
    int pause = 0;
    bool allow(bool enabled) { if (!enabled) return true; if (pause > 0) { --pause; return false; } return true; }
    void observe(int accepted, int offered) {
        ema = 0.85 * ema + 0.15 * (double) accepted / offered;
        if (ema < 0.25) { pause = 16; ema = 0.55; }
    }
};
}}
