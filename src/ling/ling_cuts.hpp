// ling_cuts.hpp - restore-point cuts inside ONE prefill pass (--onepass-cuts), host only, model-free.
//
// The serve loop saves restore points at the shared start (system+tools), the last user turn (tail), explicit marks
// and every 16K tokens. Without --onepass-cuts every cut is its own Model::prefill call: each call streams the
// offloaded experts again, warms the cache again and starts a new macro block. With --onepass-cuts the new tokens are
// read in one call; the plan below gives that call
//   - the attention chunks of the multi-call way exactly (each segment between two cuts split into chunks of at most
//     P tokens from the segment's start), so KDA and MLA see the same chunk boundaries as before (same numbers), and
//     every cut is a chunk end, where each KDA layer's state is copied out after the chunk that ends there;
//   - macro blocks packed from whole chunks, at most B_max tokens each (next-fit in order, which is the fewest blocks
//     an ordered packing can have); without cuts the blocks and chunks are those of a plain prefill call.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace ling::cuts {

struct Chunk {
    int off = 0;   // relative to the prefill call's first token
    int len = 0;   // 1..P
    bool operator==(const Chunk& o) const { return off == o.off && len == o.len; }
};

struct Block {
    int off = 0;   // relative to the prefill call's first token
    int len = 0;   // 1..B_max
    int c0 = 0;    // chunks [c0, c1) of Plan::chunks
    int c1 = 0;
};

struct Plan {
    bool ok = false;
    std::vector<Chunk> chunks;
    std::vector<Block> blocks;
    std::vector<int> cuts;        // the cuts kept (relative, sorted, unique, inside (0, n))
    std::vector<int> cut_chunk;   // per kept cut: index of the chunk that ends exactly at it
};

// Relative cuts kept: inside (0, n), sorted, without duplicates
inline std::vector<int> normalize(std::vector<int> cuts, int n) {
    cuts.erase(std::remove_if(cuts.begin(), cuts.end(), [n](int c) { return c <= 0 || c >= n; }), cuts.end());
    std::sort(cuts.begin(), cuts.end());
    cuts.erase(std::unique(cuts.begin(), cuts.end()), cuts.end());
    return cuts;
}

// The chunks the multi-call way reads: one prefill call per segment, each split into P-token chunks from its start
inline std::vector<Chunk> multi_call_chunks(int n, const std::vector<int>& cuts_in, int P) {
    std::vector<Chunk> out;
    if (n <= 0 || P <= 0) return out;
    std::vector<int> ends = normalize(cuts_in, n);
    ends.push_back(n);
    int s0 = 0;
    for (int e : ends) {
        for (int t = s0; t < e; t += P) out.push_back({t, std::min(P, e - t)});
        s0 = e;
    }
    return out;
}

// A plain prefill call's layout (no cuts): blocks of B_max from 0, chunks of P from each block's start
inline Plan plain(int n, int P, int B_max) {
    Plan p;
    if (n <= 0 || P <= 0 || B_max <= 0) return p;
    for (int off = 0; off < n; off += B_max) {
        Block b;
        b.off = off;
        b.len = std::min(B_max, n - off);
        b.c0 = (int) p.chunks.size();
        for (int t = 0; t < b.len; t += P) p.chunks.push_back({off + t, std::min(P, b.len - t)});
        b.c1 = (int) p.chunks.size();
        p.blocks.push_back(b);
    }
    p.ok = true;
    return p;
}

// The one-pass layout. B_max < P is read as P (a chunk never spans two blocks).
inline Plan plan(int n, const std::vector<int>& cuts_in, int P, int B_max) {
    const std::vector<int> cuts = normalize(cuts_in, n);
    if (cuts.empty()) return plain(n, P, B_max);
    Plan p;
    if (n <= 0 || P <= 0 || B_max <= 0) return p;
    const int cap = std::max(P, B_max);
    p.cuts = cuts;
    p.chunks = multi_call_chunks(n, cuts, P);
    for (int ci = 0; ci < (int) p.chunks.size(); ++ci) {
        const Chunk& ch = p.chunks[(size_t) ci];
        if (p.blocks.empty() || p.blocks.back().len + ch.len > cap) {
            Block b;
            b.off = ch.off;
            b.c0 = ci;
            p.blocks.push_back(b);
        }
        Block& b = p.blocks.back();
        b.len += ch.len;
        b.c1 = ci + 1;
    }
    size_t k = 0;
    for (int ci = 0; ci < (int) p.chunks.size() && k < cuts.size(); ++ci) {
        const Chunk& ch = p.chunks[(size_t) ci];
        if (ch.off + ch.len == cuts[k]) {
            p.cut_chunk.push_back(ci);
            ++k;
        }
    }
    p.ok = (k == cuts.size());
    return p;
}

// The serve loop's cut positions (absolute) within the unread part [reused, total): shared start, tail, marks, every
// `every` tokens; sorted, unique (the same rule the multi-call way always used)
inline std::vector<size_t> serve_cuts(size_t reused, size_t total, size_t shared_mark, size_t tail_mark,
                                      const std::vector<size_t>& marks, size_t every = 16384) {
    std::vector<size_t> cuts;
    auto add = [&](size_t c) {
        if (c > reused && c < total) cuts.push_back(c);
    };
    if (shared_mark > 0) add(shared_mark);
    if (tail_mark > 0) add(tail_mark);
    for (size_t m : marks) add(m);
    if (every > 0)
        for (size_t c = every; c < total; c += every) add(c);
    std::sort(cuts.begin(), cuts.end());
    cuts.erase(std::unique(cuts.begin(), cuts.end()), cuts.end());
    return cuts;
}

// Whether a cut's KDA state is worth copying out during the pass: only if the restore point it becomes can be kept
// (in the RAM ring: a budget and an estimate within it; or on disk). Copying a refused point would only cost RAM.
inline bool want_capture(bool estimate_ok, uint64_t point_bytes, uint64_t ram_budget, bool to_disk) {
    if (to_disk) return true;
    return ram_budget > 0 && estimate_ok && point_bytes <= ram_budget;
}

// Host RAM the copied KDA states hold until the pass ends and they become restore points
inline uint64_t capture_bytes(size_t n_captured, size_t n_kda_layers, uint64_t state_elems, uint64_t conv_elems) {
    return (uint64_t) n_captured * (uint64_t) n_kda_layers * (state_elems + conv_elems) * (uint64_t) sizeof(float);
}

}  // namespace ling::cuts
