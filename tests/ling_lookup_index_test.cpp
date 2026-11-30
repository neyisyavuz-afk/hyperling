// The prompt lookup's index (ling_spec_helpers.hpp SuffixIndex, --lookup-window / --lookup-maxk) against the scan it
// replaces (suffix_draft): the same draft at every position with window 16384 and the scan's extension cap, on random
// sequences (small alphabets: many repeats), with the history cut and regrown between requests.  Pure host code.
//
// LING_LOOKUP_TOKS=a.tok[:b.tok...] (int32 count, int32 tokens, uint8 kind per token: 0 context, 1 reasoning,
// 2 tool-call arguments, 3 content - hebel5's lsim.build() sequences) adds the same check at every generated position
// of real sequences, the index's time per window at the largest context, and the draft simulation of the modes
// (lsim.py's cost model: window 8.57 + 10.95 u(W) / u(3) ms, an MTP round 2.2 tokens).
#include "ling_spec_helpers.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

static int g_fail = 0;
#define EXPECT(c, msg)                                                                     \
    do {                                                                                   \
        if (!(c)) {                                                                        \
            std::fprintf(stderr, "FAIL %s:%d %s\n", __FILE__, __LINE__, (msg));            \
            ++g_fail;                                                                      \
        }                                                                                  \
    } while (0)

using ling::spec::SuffixIndex;

static int scan_cap(int mg) { return std::max(8, mg); }

// the scan's draft vs the index's at hist (hist then cur), window 16384
static bool same_as_scan(SuffixIndex& ix, const std::vector<int>& hist, int cur, int max_k, int mg, int* mismatch_len) {
    std::vector<int> a, b;
    ling::spec::suffix_draft(hist, cur, max_k, mg, a);
    ix.draft(hist, cur, max_k, 16384, scan_cap(mg), 0, b);
    if (a != b && mismatch_len != nullptr) *mismatch_len = (int) hist.size();
    return a == b;
}

static void test_small_cases() {
    SuffixIndex ix;
    std::vector<int> d;
    // the unit test's cases (ling_unit_test test_spec_helpers)
    std::vector<int> h{1, 2, 3, 9, 1, 2};
    ix.configure(2);
    ix.sync_full(h);
    EXPECT(ix.draft(h, 3, 2, 16384, 8, 0, d) == 3 && d == std::vector<int>({9, 1}), "longest suffix and continuation");
    ix.configure(4);
    ix.sync_full(h);
    ix.draft(h, 3, 2, 16384, 8, 0, d);
    EXPECT(d.empty(), "minimum gram");
    std::vector<int> h2;
    for (int i = 0; i < 12; ++i) h2.push_back(100 + i);
    h2.push_back(7);
    for (int i = 0; i < 11; ++i) h2.push_back(100 + i);
    for (int mg : {8, 10, 12, 13}) {
        ix.configure(mg);
        ix.sync_full(h2);
        std::vector<int> ref;
        ling::spec::suffix_draft(h2, 111, 2, mg, ref);
        const int L = ix.draft(h2, 111, 2, 16384, scan_cap(mg), 0, d);
        EXPECT(d == ref, "min gram 8..13 as the scan");
        if (mg <= 12) EXPECT(L == std::min(12, scan_cap(mg)), "match length");
    }
    // the longest extension wins over a more recent shorter one (cap 64), the most recent one on a tie
    {
        std::vector<int> s;
        for (int i = 0; i < 20; ++i) s.push_back(500 + i);   // a 20-token run, then 77
        s.push_back(77);
        s.push_back(1);
        for (int i = 10; i < 20; ++i) s.push_back(500 + i);   // a 10-token copy of its tail, then 88
        s.push_back(88);
        s.push_back(2);
        for (int i = 0; i < 19; ++i) s.push_back(500 + i);   // current 519: the 20-token match is the older one
        ix.configure(8);
        ix.sync_full(s);
        const int L = ix.draft(s, 519, 3, 0, 64, 0, d);
        EXPECT(L == 20 && d == std::vector<int>({77, 1, 510}), "cap 64: the longer, older match");
        ix.draft(s, 519, 3, 0, 8, 0, d);
        EXPECT(d == std::vector<int>({88, 2, 500}), "cap 8: the most recent 8-gram match (the scan's rule)");
        // the window: the 20-token match starts at 0 - a window from 5 shortens it to 15 (still the longer one), a
        // window from 12 to 8 (the copy's 10 win)
        const int n = (int) s.size() + 1;
        int L2 = ix.draft(s, 519, 3, n - 5, 64, 0, d);
        EXPECT(L2 == 15 && d == std::vector<int>({77, 1, 510}), "window from 5: the old match, shortened");
        L2 = ix.draft(s, 519, 3, n - 12, 64, 0, d);
        EXPECT(L2 == 10 && d == std::vector<int>({88, 2, 500}), "window from 12: the copy's match");
    }
    // truncation and regrowth: the index after sync_full equals one built from scratch
    {
        std::mt19937 rng(7);
        std::vector<int> a;
        for (int i = 0; i < 3000; ++i) a.push_back((int) (rng() % 4));
        SuffixIndex x1, x2;
        x1.configure(3);
        x1.sync_full(a);
        std::vector<int> b(a.begin(), a.begin() + 1700);
        for (int i = 0; i < 900; ++i) b.push_back((int) (rng() % 4));
        x1.sync_full(b);   // cut at 1700, regrown
        x2.configure(3);
        x2.sync_full(b);
        bool same = true;
        for (int cur = 0; cur < 4; ++cur) {
            std::vector<int> d1, d2;
            const int l1 = x1.draft(b, cur, 7, 0, 64, 0, d1);
            const int l2 = x2.draft(b, cur, 7, 0, 64, 0, d2);
            same = same && l1 == l2 && d1 == d2;
        }
        EXPECT(same, "cut and regrown index = fresh index");
        // sync_append after a changed last token falls back to the full sync
        std::vector<int> c = b;
        c[c.size() - 1] ^= 1;
        x1.sync_append(c);
        x2.sync_full(c);
        std::vector<int> d1, d2;
        x1.draft(c, 1, 3, 0, 64, 0, d1);
        x2.draft(c, 1, 3, 0, 64, 0, d2);
        EXPECT(d1 == d2 && x1.size() == c.size(), "changed last token: full sync");
    }
    EXPECT(ling::spec::adaptive_k(8, 7) == 3 && ling::spec::adaptive_k(20, 7) == 5 && ling::spec::adaptive_k(64, 7) == 7,
           "adaptive K = clamp(L / 4, 3, N)");
    EXPECT(ling::spec::adaptive_k(64, 3) == 3 && ling::spec::adaptive_k(8, 2) == 2, "N <= 3: N");
    std::printf("PASS small cases\n");
}

static void test_random_vs_scan() {
    std::mt19937_64 rng(12345);
    long checks = 0, bad = 0;
    for (int round = 0; round < 60; ++round) {
        const int alpha = (int) std::vector<int>({2, 3, 5, 50, 1000})[(size_t) (round % 5)];
        const int mg = std::vector<int>({2, 3, 4, 8, 9, 12, 16})[(size_t) (round % 7)];
        const int len = round < 50 ? 3000 : 40000;   // the last ones beyond the scan's 16384 window
        // a sequence with copied stretches (as text repeats itself), the rest random
        std::vector<int> seq;
        while ((int) seq.size() < len) {
            if (seq.size() > 64 && rng() % 3 == 0) {
                const size_t from = rng() % (seq.size() - 32);
                const size_t n = 4 + rng() % 40;
                for (size_t i = 0; i < n && from + i < seq.size(); ++i) seq.push_back(seq[from + i]);
            } else {
                seq.push_back((int) (rng() % (uint64_t) alpha));
            }
        }
        SuffixIndex ix;
        ix.configure(mg);
        std::vector<int> hist;
        const int stride = len > 10000 ? 7 : 1;
        for (int i = 0; i + 1 < len; ++i) {
            hist.push_back(seq[(size_t) i]);
            if (i % stride != 0 && i < len - 2) continue;
            ix.sync_append(hist);
            const int cur = seq[(size_t) i + 1];
            for (int k = 1; k <= 3; ++k) {
                ++checks;
                int at = -1;
                if (!same_as_scan(ix, hist, cur, k, mg, &at)) {
                    if (bad < 5) std::fprintf(stderr, "mismatch alpha %d mg %d k %d at %d\n", alpha, mg, k, at);
                    ++bad;
                }
            }
            // a new request now and then: the history cut back and regrown
            if (i > 500 && rng() % 997 == 0) {
                const size_t keep = rng() % hist.size();
                hist.resize(keep);
                i = (int) keep - 1;
                ix.sync_full(hist);
            }
        }
    }
    std::printf("random vs scan: %ld checks, %ld mismatches\n", checks, bad);
    EXPECT(bad == 0, "index = scan on random sequences");
    std::printf("PASS random vs scan\n");
}

struct Seq {
    std::string name;
    std::vector<int> tok;
    std::vector<uint8_t> kind;
};

static bool load(const std::string& path, Seq& s) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) return false;
    uint32_t n = 0;
    bool ok = std::fread(&n, 4, 1, f) == 1;
    s.tok.resize(n);
    s.kind.resize(n);
    ok = ok && std::fread(s.tok.data(), 4, n, f) == n && std::fread(s.kind.data(), 1, n, f) == n;
    std::fclose(f);
    s.name = path.substr(path.find_last_of('/') + 1);
    return ok;
}

static void real_vs_scan(const Seq& s) {
    for (int mg : {8, 2}) {
        SuffixIndex ix;
        ix.configure(mg);
        std::vector<int> hist;
        long checks = 0, bad = 0;
        for (size_t i = 0; i + 1 < s.tok.size(); ++i) {
            hist.push_back(s.tok[i]);
            if (s.kind[i + 1] == 0) continue;   // (the prompt's tokens are not drafted)
            ix.sync_append(hist);
            ++checks;
            if (!same_as_scan(ix, hist, s.tok[i + 1], 3, mg, nullptr)) ++bad;
        }
        std::printf("%s min_gram %d: %ld generated positions, %ld mismatches\n", s.name.c_str(), mg, checks, bad);
        EXPECT(bad == 0, "index = scan on a real sequence");
    }
}

// the index's time per window at a large context: a sync_append of the window's tokens plus a draft (cap 64, all)
static void real_timing(const Seq& s) {
    const size_t N = std::min<size_t>(s.tok.size(), 262144);
    SuffixIndex ix;
    ix.configure(8);
    std::vector<int> hist(s.tok.begin(), s.tok.begin() + (long) (N - 4096));
    const auto t0 = std::chrono::steady_clock::now();
    ix.sync_full(hist);
    const double build_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::vector<int> d;
    double tot_us = 0.0, max_us = 0.0, scan_us = 0.0;
    int n = 0;
    for (size_t i = N - 4096; i + 1 < N; i += 3) {   // windows of about 3 tokens
        for (size_t j = hist.size(); j <= i; ++j) hist.push_back(s.tok[j]);
        const auto a = std::chrono::steady_clock::now();
        ix.sync_append(hist);
        ix.draft(hist, s.tok[i + 1], 7, 0, 64, 256, d);
        const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - a).count();
        tot_us += us;
        max_us = std::max(max_us, us);
        const auto b = std::chrono::steady_clock::now();
        ling::spec::suffix_draft(hist, s.tok[i + 1], 3, 8, d);
        scan_us += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - b).count();
        ++n;
    }
    std::printf("%s timing at %zu tokens: build %.1f ms once, index %.2f us/window mean, %.1f us max; "
                "scan (16k window) %.2f us/window mean\n",
                s.name.c_str(), N, build_ms, tot_us / n, max_us, scan_us / n);
    EXPECT(tot_us / n <= 20.0, "index <= 20 us per window");
}

// lsim.py's accounting with the engine's drafting rules: a lookup round verifies its draft (accepted: the tokens that
// equal the sequence's next ones), any other round is an MTP round (2.2 tokens at the cost of a 3-window)
struct Mode {
    const char* name;
    bool index;
    int window, cap, maxk;   // maxk > 3: adaptive K
};
static double u(int W) { return 1.0 - std::pow(1.0 - 8.0 / 512.0, W); }
static double twin(int W) { return 8.57 + 73.0 * 0.15 * u(W) / u(3); }

static void real_sim(const Seq& s, const Mode& m) {
    const int mg = 8;
    SuffixIndex ix;
    ix.configure(mg);
    std::vector<int> hist, d;
    double ms[4] = {0, 0, 0, 0};
    long tok[4] = {0, 0, 0, 0}, lk[4] = {0, 0, 0, 0}, rounds[4] = {0, 0, 0, 0}, offered[4] = {0, 0, 0, 0},
         acc[4] = {0, 0, 0, 0};
    const double mtp_ms = twin(3), mtp_tok = 2.2;
    size_t i = 0;
    while (i < s.tok.size()) {
        const int kd = s.kind[i];
        if (kd == 0) {
            hist.push_back(s.tok[i]);
            ++i;
            continue;
        }
        // hist = tokens before i; the current token is s.tok[i] (just sampled), drafts are for i + 1 ..
        const int cur = s.tok[i];
        d.clear();
        if (m.index) {
            ix.sync_append(hist);
            const int lim = m.maxk > 3 ? m.maxk : 3;
            const int L = ix.draft(hist, cur, lim, m.window, m.cap, m.maxk > 3 ? 256 : 0, d);
            if (m.maxk > 3 && L > 0) d.resize((size_t) std::min<int>((int) d.size(), ling::spec::adaptive_k(L, m.maxk)));
        } else {
            ling::spec::suffix_draft(hist, cur, 3, mg, d);
        }
        ++rounds[kd];
        if (!d.empty()) {
            int kept = 0;
            while (kept < (int) d.size() && i + 1 + (size_t) kept < s.tok.size() && s.tok[i + 1 + (size_t) kept] == d[(size_t) kept])
                ++kept;
            ++lk[kd];
            offered[kd] += (long) d.size();
            acc[kd] += kept;
            ms[kd] += twin((int) d.size() + 1);
            tok[kd] += 1 + kept;
            for (int t = 0; t <= kept; ++t) hist.push_back(s.tok[i + (size_t) t]);
            i += 1 + (size_t) kept;
        } else {
            ms[kd] += mtp_ms / mtp_tok;   // (one token of an MTP round)
            tok[kd] += 1;
            hist.push_back(cur);
            ++i;
        }
    }
    double tms = 0;
    long ttok = 0;
    for (int k = 1; k < 4; ++k) {
        tms += ms[k];
        ttok += tok[k];
    }
    std::printf("  %-34s ms/tok %.3f | args %.3f (lk %.0f%% acc %.0f%% tok/lk %.2f) | R %.3f | C %.3f\n", m.name,
                tms / (double) ttok, ms[2] / (double) std::max(1L, tok[2]), 100.0 * lk[2] / std::max(1L, rounds[2]),
                100.0 * acc[2] / std::max(1L, offered[2]), (double) (lk[2] + acc[2]) / std::max(1L, lk[2]),
                ms[1] / (double) std::max(1L, tok[1]), ms[3] / (double) std::max(1L, tok[3]));
}

int main() {
    test_small_cases();
    test_random_vs_scan();
    const char* env = std::getenv("LING_LOOKUP_TOKS");
    if (env != nullptr && *env != '\0') {
        std::string all(env);
        size_t p = 0;
        while (p <= all.size()) {
            const size_t q = all.find(':', p);
            const std::string path = all.substr(p, q == std::string::npos ? std::string::npos : q - p);
            p = q == std::string::npos ? all.size() + 1 : q + 1;
            if (path.empty()) continue;
            Seq s;
            if (!load(path, s)) {
                std::fprintf(stderr, "FAIL cannot read %s\n", path.c_str());
                ++g_fail;
                continue;
            }
            real_vs_scan(s);
            real_timing(s);
            std::printf("%s simulation (min_gram 8, MTP-only %.3f ms/tok):\n", s.name.c_str(), twin(3) / 2.2);
            const Mode modes[] = {
                {"scan 16k, K 3 (today, lk8)", false, 16384, 8, 3},
                {"index 16k, K 3 (= scan)", true, 16384, 8, 3},
                {"index all, K 3", true, 0, 8, 3},
                {"index all, cap 64, K 3", true, 0, 64, 3},
                {"index 16k, cap 64, K adaptive <= 7", true, 16384, 64, 7},
                {"index all, cap 64, K adaptive <= 7", true, 0, 64, 7},
            };
            for (const Mode& m : modes) real_sim(s, m);
        }
    }
    if (g_fail != 0) {
        std::fprintf(stderr, "%d failures\n", g_fail);
        return 1;
    }
    std::printf("ALL PASS\n");
    return 0;
}
