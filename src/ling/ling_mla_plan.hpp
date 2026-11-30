// src/ling/ling_mla_plan.hpp - the MLA decode attention's launch plan (ling_kernels.cu, mla_dec_wmma): which kernel,
// how many splits of the cache, which tile.  Host code only: tests/ling_unit_test.cpp runs it.
//
//   LING_MLA_DEC=1|2           1 (default): the head-group WMMA kernel; 2: the one-pass kernel (each cache tile read
//                              once per block and used by all 32 heads of its row, S/P never leave the SM)
//   LING_MLA_DEC_SPLITS=auto|N splits of the cache per row: unset = SMs/4 for kernel 1 (as before), auto for kernel 2;
//                              auto = as many that the blocks fill whole waves of the GPU (SMs x blocks per SM)
//   LING_MLA_DEC_TILE=16|32    kernel 1's tile (unset: 32 where the shared memory is there, else 16); 16 halves the
//                              shared memory, so two blocks share an SM
//
// The splits and the tile change only where the partial sums are cut (an exact online softmax and LSE combine either
// way), so the context differs from the default in rounding only.
#pragma once

#include <algorithm>
#include <cstdlib>
#include <cstring>

namespace ling::mla {

// Partial-sum slots of the default part buffer (mla_dec_wmma_part_bytes): one row may take 128 splits, a window of
// T rows 64 each (the combine kernel reads at most 128)
constexpr int kMaxSplits1 = 128;
constexpr int kMaxSplitsM = 64;

// The splits a row of n cache entries really gets (the kernels' mla_num_splits): never more than half its tiles
inline int num_splits(int n, int tile, int s_max) {
    if (n <= 0 || tile <= 0) return 0;
    const int n_tiles = (n + tile - 1) / tile;
    return std::min(s_max, std::max(1, (n_tiles + 1) >> 1));
}

inline int split_cap(int T) { return T <= 1 ? kMaxSplits1 : kMaxSplitsM; }

// Splits s (1..cap) for T rows whose blocks are s * T * groups, on `slots` = SMs x resident blocks per SM: the
// smallest s that fills (at least 95 % of) one wave, where cap allows, and whose waves are filled within 2 % of the
// best such s (fewer splits: less combine work and fewer per-block query loads for the same GPU time).
inline int auto_splits(int T, int groups, int slots, int cap) {
    if (T < 1) T = 1;
    if (groups < 1) groups = 1;
    if (slots < 1) slots = 1;
    if (cap < 1) cap = 1;
    auto eff = [&](int s) {
        const long b = (long) s * T * groups;
        const long waves = (b + slots - 1) / slots;
        return (double) b / (double) (waves * slots);
    };
    const long full = std::min<long>((long) slots, (long) cap * T * groups);
    auto fills = [&](int s) { return (double) ((long) s * T * groups) >= 0.95 * (double) full; };
    double best = 0.0;
    for (int s = 1; s <= cap; ++s)
        if (fills(s)) best = std::max(best, eff(s));
    for (int s = 1; s <= cap; ++s)
        if (fills(s) && eff(s) >= best - 0.02) return s;
    return cap;
}

struct Opts {
    int kernel = 1;   // 1 or 2
    int splits = 0;   // 0: the kernel's default (kernel 1: SMs/4, kernel 2: auto), -1: auto, N > 0: N (capped)
    int tile = 0;     // kernel 1: 0 = as available, 16 or 32
};

inline Opts parse_opts(const char* kernel, const char* splits, const char* tile) {
    Opts o;
    if (kernel != nullptr && std::strcmp(kernel, "2") == 0) o.kernel = 2;
    if (splits != nullptr && splits[0] != '\0') {
        if (std::strcmp(splits, "auto") == 0) {
            o.splits = -1;
        } else {
            char* end = nullptr;
            const long v = std::strtol(splits, &end, 10);
            if (end != splits && *end == '\0' && v > 0) o.splits = (int) std::min<long>(v, kMaxSplits1);
        }
    }
    if (tile != nullptr && (std::strcmp(tile, "16") == 0 || std::strcmp(tile, "32") == 0)) o.tile = std::atoi(tile);
    return o;
}

// s_max for one launch: T rows, `groups` blocks per row and split, `slots` resident blocks on the GPU, `sms` SMs.
// def_auto: the kernel's default is auto (kernel 2), else SMs/4 (kernel 1 as before).
inline int plan_splits(const Opts& o, int T, int groups, int slots, int sms, bool def_auto) {
    const int cap = split_cap(T);
    if (o.splits > 0) return std::min(cap, o.splits);
    if (o.splits < 0 || def_auto) return auto_splits(T, groups, slots, cap);
    return std::min(kMaxSplitsM, std::max(1, sms / 4));
}

}  // namespace ling::mla
