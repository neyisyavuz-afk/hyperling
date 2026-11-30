// src/ling/ling_snapring.hpp - The in-memory restore points' RAM budget: a hard byte cap, the oldest points dropped
// first, the main conversation's point spared.
//
// A restore point is a cache: a conversation's prompt at one length (the KDA state always, the MLA rows when the ring
// carries them).  Its RAM grows with the tokens it covers - at 150k tokens about 0.7 GiB with MLA, against 75 MiB of
// KDA alone - so a ring of them is bounded by BYTES and not by a count, and the total is a hard cap that no push
// exceeds.  What a push spares is the main conversation's point, the longest one lying on the live prompt's shared
// prefix: a scout, a compaction or a picture request in between must not cost the conversation its restore point.
//
// --restore-dedup weighs the points by what they are worth instead (ling_snapblocks.hpp holds the rows as shared,
// content-keyed blocks): the budget counts UNIQUE bytes, the ring spares the longest live prefix and the newest shared
// point of every distinct system+tool prefix (the cheapest and most valuable point: every request of the conversation
// and its rebuild pass it), and the intermediate marks a longer point of the same prefix covers go first, then the
// oldest as before.
// (Pure header: the policy is unit-tested as it is, without CUDA or a model.)
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "ling_snapblocks.hpp"

namespace ling::snap {

/// What a restore point is, for --restore-dedup's order: the prompt's end, the shared start (system+tools), the last
/// user turn, an explicit mark, the 16k grid.
enum class Kind : uint8_t { kFinal = 0, kShared, kTail, kMark, kPeriodic };

inline const char* kind_name(Kind k) {
    switch (k) {
        case Kind::kShared: return "shared";
        case Kind::kTail: return "tail";
        case Kind::kMark: return "mark";
        case Kind::kPeriodic: return "periodic";
        case Kind::kFinal: break;
    }
    return "final";
}

/// One restore point as the budget sees it.
struct Point {
    uint64_t bytes = 0;        // the RAM it holds now (its own: without the blocks it references)
    uint64_t tokens = 0;       // the prompt length it covers
    bool live_prefix = false;  // its tokens are a prefix of the live prompt (it can be restored for that conversation)
    Kind kind = Kind::kFinal;  // (--restore-dedup: what the point is, for the order)
    uint64_t shared_key = 0;   // (a shared point: the identity of the system+tool prefix it holds; else 0)
    std::vector<BlockRef> blocks;              // (--restore-dedup: the MLA blocks it references)
    const std::vector<int>* toks = nullptr;    // (its token ids, for "is p a prefix of q"; null: unknown)
};

/// The ring's bounds: the RAM all its points together may hold (0: the ring is off) and how many points it may keep
/// (0: no count bound).
struct Limits {
    uint64_t budget_bytes = 0;
    size_t max_points = 0;
};

/// What a push does to the ring: the points to drop (indexes into the ring, oldest first) and whether the new point is
/// refused outright (no budget at all, or it alone is over it: it could never be held).
struct Plan {
    std::vector<size_t> drop;
    bool refuse_incoming = false;
};

namespace detail {

/// Which ring points to keep: `protect` (ring.size(): none) is spared while anything else is left, the others go
/// oldest first until the totals fit - by bytes, and by count where `lim.max_points` says so.  `extra_bytes` and
/// `extra_count` are the point about to be added (it is not part of the ring, and it is not a candidate).
inline std::vector<bool> fit(const std::vector<Point>& ring, size_t protect, const Limits& lim, uint64_t extra_bytes = 0,
                             size_t extra_count = 0) {
    std::vector<bool> kept(ring.size(), true);
    uint64_t total = extra_bytes;
    for (const Point& p : ring) total += p.bytes;
    size_t count = ring.size() + extra_count;
    auto over = [&]() { return total > lim.budget_bytes || (lim.max_points != 0 && count > lim.max_points); };
    for (size_t i = 0; i < ring.size() && over(); ++i) {
        if (i == protect) continue;
        kept[i] = false;
        total -= ring[i].bytes;
        --count;
    }
    // (the cap is hard: with nothing else left, even the protected point makes way - the point just added still fits)
    if (over() && protect < ring.size()) kept[protect] = false;
    return kept;
}

/// The indexes of the points not kept, oldest first (the order a caller erases them in, from the back).
inline std::vector<size_t> dropped(const std::vector<bool>& kept) {
    std::vector<size_t> out;
    for (size_t i = 0; i < kept.size(); ++i)
        if (!kept[i]) out.push_back(i);
    return out;
}

/// The ring's point the conversation keeps: its longest live prefix (ring.size(): none of them lies on the live prompt).
inline size_t main_point(const std::vector<Point>& ring) {
    size_t main = ring.size();
    for (size_t i = 0; i < ring.size(); ++i) {
        if (!ring[i].live_prefix) continue;
        if (main == ring.size() || ring[i].tokens > ring[main].tokens) main = i;
    }
    return main;
}

}  // namespace detail

/// The ring fitted under `lim` before any push (the points a --restore-dir loaded): the oldest go first, the longest
/// point stays - before a prompt is seen it is the one a conversation is likeliest to reach again.
inline Plan plan_fit(const std::vector<Point>& ring, const Limits& lim) {
    Plan plan;
    size_t main = ring.size();
    for (size_t i = 0; i < ring.size(); ++i)
        if (main == ring.size() || ring[i].tokens > ring[main].tokens) main = i;
    plan.drop = detail::dropped(detail::fit(ring, main, lim));
    return plan;
}

/// The RAM the ring may hold: `cap_bytes` (--restore-ram-mib), never more than what the process has free above
/// `headroom` - and with nothing known about the RAM (`known` false), the cap alone.  0: the ring is off.
inline uint64_t ring_budget(uint64_t cap_bytes, uint64_t available, bool known, uint64_t headroom) {
    if (cap_bytes == 0) return 0;
    if (!known) return cap_bytes;
    return std::min<uint64_t>(cap_bytes, available > headroom ? available - headroom : 0);
}

/// The ring after `incoming` (the newest point: the live prompt itself, just prefilled) is added under `lim`.  The new
/// point stays, the ring's longest live prefix stays, and of the rest the oldest go first.
inline Plan plan_push(const std::vector<Point>& ring, const Point& incoming, const Limits& lim) {
    Plan plan;
    if (lim.budget_bytes == 0 || incoming.bytes > lim.budget_bytes) {
        plan.refuse_incoming = true;
        return plan;
    }
    plan.drop = detail::dropped(detail::fit(ring, detail::main_point(ring), lim, incoming.bytes, 1));
    return plan;
}

// ------------------------------ --restore-dedup: unique bytes, eviction by worth ------------------------------

namespace detail {

/// Whether `p`'s tokens are a prefix of `q`'s (the two points lie on one chain of the same conversation).
inline bool on_one_chain(const Point& p, const Point& q) {
    if (p.toks == nullptr || q.toks == nullptr) return false;
    return p.toks->size() <= q.toks->size() && std::equal(p.toks->begin(), p.toks->end(), q.toks->begin());
}

}  // namespace detail

/// What a point alone would hold: its own bytes and every block once (the ring's bytes when this point is the only one
/// left - the figure that decides whether it can be held at all).
inline uint64_t own_bytes(const Point& p) {
    uint64_t total = p.bytes;
    std::vector<uint64_t> seen;
    for (const BlockRef& b : p.blocks) {
        if (std::find(seen.begin(), seen.end(), b.key) != seen.end()) continue;
        seen.push_back(b.key);
        total += b.bytes;
    }
    return total;
}

/// The ring's bytes with every block counted once (`kept`: the points still in the ring; `extra`: a point about to be
/// added, weighed like the others - its own bytes and its blocks).
inline uint64_t unique_bytes(const std::vector<Point>& ring, const Point* extra = nullptr,
                             const std::vector<bool>* kept = nullptr) {
    uint64_t total = 0;
    std::vector<uint64_t> seen;
    auto account = [&](uint64_t own, const std::vector<BlockRef>& blocks) {
        total += own;
        for (const BlockRef& b : blocks) {
            if (std::find(seen.begin(), seen.end(), b.key) != seen.end()) continue;
            seen.push_back(b.key);
            total += b.bytes;
        }
    };
    for (size_t i = 0; i < ring.size(); ++i) {
        if (kept != nullptr && !(*kept)[i]) continue;
        account(ring[i].bytes, ring[i].blocks);
    }
    if (extra != nullptr) account(extra->bytes, extra->blocks);
    return total;
}

/// The same points' bytes with every point's blocks counted (what the ring would hold without sharing them).
inline uint64_t logical_bytes(const std::vector<Point>& ring, const std::vector<BlockRef>* extra = nullptr) {
    uint64_t total = 0;
    for (const Point& p : ring) {
        total += p.bytes;
        for (const BlockRef& b : p.blocks) total += b.bytes;
    }
    if (extra != nullptr)
        for (const BlockRef& b : *extra) total += b.bytes;
    return total;
}

/// The points --restore-dedup spares: the longest live prefix, and the newest shared point of every distinct
/// system+tool prefix (points append, so of one key the last one is the newest).
inline std::vector<bool> spared_set(const std::vector<Point>& ring) {
    std::vector<bool> spared(ring.size(), false);
    const size_t main = detail::main_point(ring);
    if (main < ring.size()) spared[main] = true;
    for (size_t i = 0; i < ring.size(); ++i) {
        if (ring[i].kind != Kind::kShared || ring[i].shared_key == 0) continue;
        size_t newest = i;
        for (size_t j = i + 1; j < ring.size(); ++j)
            if (ring[j].kind == Kind::kShared && ring[j].shared_key == ring[i].shared_key) newest = j;
        spared[newest] = true;
    }
    return spared;
}

/// Whether a longer point on the same chain covers `p`: `p` is an intermediate mark that the longer point serves
/// (every request that could use `p` can use the longer one, and more).  `extra` (the point about to be added) counts
/// as well: a request that extends the conversation covers its marks by arriving.
inline bool covered_by_longer(const std::vector<Point>& ring, size_t p, const Point* extra = nullptr) {
    for (size_t q = 0; q < ring.size(); ++q) {
        if (q == p || ring[q].tokens <= ring[p].tokens) continue;
        if (detail::on_one_chain(ring[p], ring[q])) return true;
    }
    return extra != nullptr && extra->tokens > ring[p].tokens && detail::on_one_chain(ring[p], *extra);
}

/// The order --restore-dedup makes way in: the marks a longer point of their chain covers (oldest first), then the rest
/// (oldest first), and the spared points only if the cap cannot be met without them.
inline std::vector<size_t> drop_order(const std::vector<Point>& ring, const Point* incoming = nullptr) {
    const std::vector<bool> spared = spared_set(ring);
    std::vector<size_t> covered, rest, last;
    for (size_t i = 0; i < ring.size(); ++i) {
        if (spared[i]) last.push_back(i);
        else if (covered_by_longer(ring, i, incoming)) covered.push_back(i);
        else rest.push_back(i);
    }
    covered.insert(covered.end(), rest.begin(), rest.end());
    covered.insert(covered.end(), last.begin(), last.end());
    return covered;
}

/// The ring after `incoming` is added under `lim`, its budget counting UNIQUE bytes (the blocks a point shares with
/// another count once).  What goes is drop_order's: covered marks, then oldest first, the spared points last; the cap
/// stays hard, but the point just added always fits and stays.
inline Plan plan_push_dedup(const std::vector<Point>& ring, const Point& incoming, const Limits& lim) {
    Plan plan;
    // (the point alone must fit - the plan can always make that much room, its cap stays hard)
    if (lim.budget_bytes == 0 || own_bytes(incoming) > lim.budget_bytes) {
        plan.refuse_incoming = true;
        return plan;
    }
    std::vector<bool> kept(ring.size(), true);
    const std::vector<size_t> order = drop_order(ring, &incoming);
    auto over = [&]() {
        size_t count = 1;
        for (size_t i = 0; i < ring.size(); ++i) count += kept[i] ? 1 : 0;
        if (lim.max_points != 0 && count > lim.max_points) return true;
        return unique_bytes(ring, &incoming, &kept) > lim.budget_bytes;
    };
    for (size_t idx : order) {
        if (!over()) break;
        kept[idx] = false;
        plan.drop.push_back(idx);
    }
    std::sort(plan.drop.begin(), plan.drop.end());   // (the order a caller erases them in, from the back)
    return plan;
}

}  // namespace ling::snap
