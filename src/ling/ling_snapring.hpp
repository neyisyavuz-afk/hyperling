// src/ling/ling_snapring.hpp - The in-memory restore points' RAM budget: a hard byte cap, the oldest points dropped
// first, the main conversation's point spared.
//
// A restore point is a cache: a conversation's prompt at one length (the KDA state always, the MLA rows when the ring
// carries them).  Its RAM grows with the tokens it covers - at 150k tokens about 0.7 GiB with MLA, against 75 MiB of
// KDA alone - so a ring of them is bounded by BYTES and not by a count, and the total is a hard cap that no push
// exceeds.  What a push spares is the main conversation's point, the longest one lying on the live prompt's shared
// prefix: a scout, a compaction or a picture request in between must not cost the conversation its restore point.
// (Pure header: the policy is unit-tested as it is, without CUDA or a model.)
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace ling::snap {

/// One restore point as the budget sees it.
struct Point {
    uint64_t bytes = 0;        // the RAM it holds now
    uint64_t tokens = 0;       // the prompt length it covers
    bool live_prefix = false;  // its tokens are a prefix of the live prompt (it can be restored for that conversation)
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

}  // namespace ling::snap
