// src/ling/ling_prefill_mem.hpp - the prefill / serve path's host memory: which per-token bytes it carries and how
// they are bounded.
//
// A prompt's KV cache lives on the GPU, so what a long prompt adds on the host is bookkeeping, and three terms of it
// used to grow with the prompt.  This header holds the two that a prefill can bound on its own (the third, the serve
// loop's 16K restore points, is a budget question in ling_main.cu and ling_restore.hpp):
//
//   1. The drafter's prompt catch-up (blk.42's latent cache over the prompt) kept the trunk's final hidden states of
//      a whole prompt segment on the host: n * n_embd * 4 bytes - 10 KiB a token at n_embd 2560, 2.6 GiB for a 258K
//      prompt.  pair_span() replaces that mirror: a macro block hands its own pairs straight from the device buffer
//      the hidden states are computed in, so the host no longer sees them at all and the device scratch is one tile
//      of P tokens (stage_bytes).
//   2. The SSD tier's read stage (Model::run_cpu_entries) is one buffer per calling thread, reused from call to
//      call.  A layer whose misses are wide must not leave its expert bytes to the process for the rest of the run
//      (ssd_stage_release).
//
// Host code only, no CUDA: tests/ling_unit_test.cpp runs it.

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace ling::pfmem {

// The token pairs a macro block stores in the drafter's latent cache: (hidden at p - 1, token at p) for absolute
// positions p in [block_start + 1, min(block_start + block_tokens, pos0 + n - 1)].  A prompt's last position has no
// next token, so a prompt of n tokens stores n - 1 pairs in all - exactly the set one whole-prompt pass stored,
// block by block, with no gap and no overlap between two segments of a serve request.
struct PairSpan {
    int p0 = 0;    // first position (absolute)
    int p1 = -1;   // last position; p1 < p0 when the block stores none
    int count() const { return p1 >= p0 ? p1 - p0 + 1 : 0; }
};

inline PairSpan pair_span(int block_start, int block_tokens, int pos0, int n) {
    PairSpan sp;
    if (block_tokens <= 0 || n <= 1) return sp;
    sp.p0 = block_start + 1;
    sp.p1 = std::min(block_start + block_tokens, pos0 + n - 1);
    if (sp.p1 < sp.p0) sp.p1 = sp.p0 - 1;
    return sp;
}

// The host bytes a whole segment's hidden-state mirror took (the term a prefill no longer allocates).
inline std::size_t host_mirror_bytes(int tokens, int n_embd) {
    if (tokens <= 0 || n_embd <= 0) return 0;
    return (std::size_t) tokens * (std::size_t) n_embd * sizeof(float);
}

// Device scratch the catch-up needs for one tile of P tokens: out_norm(x) (hn), the next token's embedding (emb),
// the two normalised halves [enorm(emb) | hnorm(hn)] (eh) and their FP16 copy (eh16), eh_proj's output (x2),
// attn_norm's output (n1) and its FP16 copy (n16), wkva's output (kv).
inline std::size_t stage_bytes(int P, int n_embd, int kv_lora, int n_rot) {
    if (P <= 0 || n_embd <= 0) return 0;
    const std::size_t p = (std::size_t) P, e = (std::size_t) n_embd;
    const std::size_t f32 = sizeof(float), f16 = sizeof(std::uint16_t);
    return p * e * f32 * 4                                                         // hn, emb, x2, n1
           + p * e * f32 * 2                                                       // eh (both halves)
           + p * e * f16 * 3                                                       // eh16 (both halves), n16
           + p * ((std::size_t) kv_lora + (std::size_t) n_rot) * f32;              // kv
}

// Whether the SSD tier's read stage (cap bytes kept) goes back to this call's need.  It shrinks only on a clear drop,
// to a quarter, so the alternating layers of a decode do not allocate their stage on every token; a layer that needed
// a whole tier's worth once (up to n_expert * blob) does not hold it while later layers need a fraction of it.
inline bool ssd_stage_release(std::size_t cap, std::size_t need, std::size_t keep = (std::size_t) 64 << 20) {
    return cap > keep && cap > 4u * need;
}

}  // namespace ling::pfmem
