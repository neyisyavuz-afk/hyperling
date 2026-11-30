#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <unordered_map>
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
// --lookup-window / --lookup-maxk (H5-B): the prompt lookup over an index of the history's g-grams (g = min_gram)
// instead of the scan above, so the window can be the whole context.  Each indexed gram ends at a position e and
// chains to the previous position with the same key; a lookup walks the chain of the last g tokens (history plus the
// current token) from the most recent end, extends every candidate backwards and keeps the longest extension
// (at most `cap`; the most recent one on a tie).  With window 16384 and cap max(8, min_gram) it drafts exactly what
// suffix_draft drafts (the test checks it on random and real sequences).
class SuffixIndex {
public:
    void configure(int gram) {
        if (gram == g_) return;
        g_ = gram;
        reset();
    }
    void reset() {
        tok_.clear();
        prev_.clear();
        head_.clear();
    }
    int gram() const { return g_; }
    size_t size() const { return tok_.size(); }

    // Brings the index to hist: the common prefix is compared (once per request), the rest dropped and hist's tail
    // added.
    void sync_full(const std::vector<int>& hist) {
        size_t m = std::min(tok_.size(), hist.size());
        for (size_t i = 0; i < m; ++i)
            if (tok_[i] != hist[i]) {
                m = i;
                break;
            }
        truncate(m);
        append_from(hist);
    }
    // The decode loop's form: hist only grew since the last sync (a changed last token falls back to sync_full).
    void sync_append(const std::vector<int>& hist) {
        if (hist.size() < tok_.size() || (!tok_.empty() && hist[tok_.size() - 1] != tok_.back())) {
            sync_full(hist);
            return;
        }
        append_from(hist);
    }

    // Drafts up to max_k tokens after the best match of the suffix (hist, then current) - empty when no candidate
    // extends to min_gram tokens.  window: the history's last positions a match may start in (0: all of it);
    // cap: the longest extension looked for (the walk stops at a candidate that reaches it); max_chain: candidates
    // looked at, at most (0: no limit).  Returns the match length (0: none).  Needs sync_* with the same hist first.
    int draft(const std::vector<int>& hist, int current, int max_k, int window, int cap, int max_chain,
              std::vector<int>& out) const {
        out.clear();
        const size_t n = hist.size() + 1;
        const size_t g = (size_t) g_;
        if (max_k <= 0 || g < 1 || n < 4 || n < g + 2 || tok_.size() != hist.size()) return 0;
        auto at = [&](size_t i) { return i == hist.size() ? current : hist[i]; };
        uint64_t key = kSeed;
        for (size_t j = n - g; j < n; ++j) key = mix(key, at(j));
        const auto it = head_.find(key);
        if (it == head_.end()) return 0;
        const size_t lo = (window > 0 && n > (size_t) window) ? n - (size_t) window : 0;
        const size_t cap_n = std::min<size_t>((size_t) std::max(cap, g_), n - 2);
        size_t best = 0;
        int64_t best_e = -1;
        int walked = 0;
        for (int64_t e = it->second; e >= 0; e = prev_[(size_t) e]) {
            if ((size_t) e + 1 < lo + g) break;   // the gram starts before the window: so do the older ones
            const size_t reach = std::min(cap_n, (size_t) e + 1 - lo);   // (a match starts at lo or later)
            if (best >= reach) break;   // (older candidates reach less still)
            size_t ext = 0;
            while (ext < reach && at((size_t) e - ext) == at(n - 1 - ext)) ++ext;
            if (ext >= g && ext > best) {
                best = ext;
                best_e = e;
                if (best >= cap_n) break;
            }
            if (max_chain > 0 && ++walked >= max_chain) break;
        }
        if (best_e < 0) return 0;
        const size_t from = (size_t) best_e + 1;
        const size_t take = std::min<size_t>((size_t) max_k, n - from);
        for (size_t k = 0; k < take; ++k) out.push_back(at(from + k));
        return (int) best;
    }

private:
    static constexpr uint64_t kSeed = 0x9E3779B97F4A7C15ull;
    static uint64_t mix(uint64_t h, int t) {
        h ^= (uint64_t) (uint32_t) t + 0x9E3779B97F4A7C15ull + (h << 6) + (h >> 2);
        h *= 0xff51afd7ed558ccdull;
        return h ^ (h >> 33);
    }
    uint64_t key_at(size_t e) const {   // the gram ending at e
        uint64_t h = kSeed;
        for (size_t j = e + 1 - (size_t) g_; j <= e; ++j) h = mix(h, tok_[j]);
        return h;
    }
    void append_from(const std::vector<int>& hist) {
        if (g_ < 1) return;
        if (tok_.capacity() < hist.size()) {   // (geometric: the decode loop adds a window's tokens at a time)
            tok_.reserve(std::max(hist.size(), 2 * tok_.capacity()));
            prev_.reserve(tok_.capacity());
        }
        for (size_t e = tok_.size(); e < hist.size(); ++e) {
            tok_.push_back(hist[e]);
            int32_t p = -1;
            if (e + 1 >= (size_t) g_) {
                auto r = head_.emplace(key_at(e), (int32_t) e);
                if (!r.second) {
                    p = r.first->second;
                    r.first->second = (int32_t) e;
                }
            }
            prev_.push_back(p);
        }
    }
    void truncate(size_t m) {   // drops the entries at m and after, newest first (each restores its key's head)
        while (tok_.size() > m) {
            const size_t e = tok_.size() - 1;
            if (e + 1 >= (size_t) g_) {
                const uint64_t k = key_at(e);
                const int32_t p = prev_[e];
                if (p < 0) head_.erase(k);
                else head_[k] = p;
            }
            tok_.pop_back();
            prev_.pop_back();
        }
    }
    int g_ = 0;
    std::vector<int> tok_;
    std::vector<int32_t> prev_;
    std::unordered_map<uint64_t, int32_t> head_;
};

// --lookup-maxk N above 3 (H5-B): drafts by the match length L - K = clamp(L / 4, 3, N).
inline int adaptive_k(int match_len, int max_k) {
    return std::max(1, std::min(max_k, std::max(3, match_len / 4)));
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
