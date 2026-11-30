// src/ling/ling_sparse_fetch.hpp - --sparse-fetch off|gpu|mix[:k]: the misses of a --host-sparse layer computed by the
// GPU from its host slots (PCIe fetch out of the pinned arena), alone or split with the CPU lane.  GPU-free, unit
// tested (ling_unit_test: planner, selection rule, slot protocol with host threads in place of the copy engine).
//
// A host-sparse layer keeps in RAM only the experts that are not in VRAM (plus one spare slot), so the slot of an
// expert in RAM moves: an evicted VRAM expert is copied VRAM -> RAM into a free host slot, a promoted expert's host
// slot is given back.  The card reads a miss through the layer's device table fl.hptr (expert -> the mapped device
// address of its host slot).  Before this part only the lane read the host slots, and the card's own cache admission
// (fetch_resolve_fast's `cache`) would have overwritten a VRAM expert that has no RAM copy - hence offload=cpu.
//
// With --sparse-fetch on:
//  * the card never admits on such a layer (no `cache`); the host promotes, as on the lane path;
//  * a promotion is the three-phase protocol below, every table change on the compute stream at a window boundary:
//      issue   (at the layer or after the window):  a spare host slot b reserved; on the promotion stream, after all
//              the compute stream holds at that moment (the last read of b's previous holder - a finished promotion's
//              or a prompt's swap), the victim's VRAM bytes are copied VRAM -> host[b].  The
//              victim stays resident and is still computed from VRAM; nothing addresses b yet.
//      publish (window boundary, ev_saved done):     on the compute stream hptr[v] = host[b], slot[v] = -1 (the victim
//              is a miss from here, read from its finished RAM copy); then, on the promotion stream behind that,
//              host[a] -> vram[sl] for the promoted expert e (a = its host slot).  No expert owns sl meanwhile; e is
//              still a miss, read from host[a].
//      finish  (window boundary, ev_loaded done):    on the compute stream slot[e] = sl, owner[sl] = e; host slot a
//              is free again - the next issue's copy into it waits for the compute stream (as above).
//    So no fetch ever reads a host slot whose VRAM -> RAM copy is still running, no kernel reads a VRAM slot that is
//    being overwritten, and the device tables only change between windows (a captured graph reads them from device
//    memory; nothing of them is baked into the graph).
//  * gpu:   every miss of the layer is fetched (staging slots, the rest read in place), no CPU lane - the decode graph
//           is allowed (the promotion decisions read the window's routing ids from a pinned copy after the window).
//  * mix:k: per layer and window the k missing experts with the most window rows are fetched (all their rows), the
//           others go to the lane; k fixed, or (mix without :k) from the measured ms per expert of both paths and
//           the DRAM limit (plan_table).
// Numerics: a fetched expert is computed by the same kernels from the same bytes as a resident one; a lane expert by
// the lane as before.  Only which of the two computes a miss changes (as with every promotion), so off vs gpu/mix is
// not bit-identical - the measure is the parity of part N (top-1 / KLD, error against FP64).  off is today's engine.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <vector>

namespace ling::sfetch {

enum class Mode { kOff = 0, kGpu = 1, kMix = 2 };

struct Opt {
    Mode mode = Mode::kOff;
    int k = -1;   // mix: experts fetched per layer and window (>= 0 fixed); -1: planned from the measured rates
};

inline const char* mode_name(Mode m) { return m == Mode::kGpu ? "gpu" : (m == Mode::kMix ? "mix" : "off"); }

/// "off" | "gpu" | "mix" | "mix:<k>" (k >= 0)
inline bool parse(const std::string& s, Opt& o, std::string& err) {
    Opt r;
    if (s == "off") r.mode = Mode::kOff;
    else if (s == "gpu") r.mode = Mode::kGpu;
    else if (s == "mix") r.mode = Mode::kMix;
    else if (s.rfind("mix:", 0) == 0 && s.size() > 4) {
        const std::string n = s.substr(4);
        if (n.find_first_not_of("0123456789") != std::string::npos || n.size() > 3) {
            err = "--sparse-fetch mix:<k>: k must be a number 0..999";
            return false;
        }
        r.mode = Mode::kMix;
        r.k = std::atoi(n.c_str());
    } else {
        err = "--sparse-fetch expects off, gpu, mix or mix:<k>";
        return false;
    }
    o = r;
    return true;
}

// ---- the split planner ----

constexpr int kMaxMiss = 64;   // a window's picks of one layer: kMaxWin (4) x 16

/// k[m]: of m missing experts in a layer's window, how many the GPU fetches (the ones with the most rows)
struct KTable {
    uint8_t k[kMaxMiss + 1] = {};
};

struct Rates {
    double gpu_ms = 0.0;       // the PCIe fetch of one expert, alone (calibration gpu_ms)
    double cpu_ms = 0.0;       // the lane's one expert, alone (calibration cpu_ms)
    double blob_bytes = 0.0;   // one expert's bytes
    double dram_gbs = 0.0;     // what both together can draw from DRAM (0: no limit)
    double fetch_fix_ms = 0.0; // a fixed cost of a fetch at all (0: the copy kernel is launched anyway)
    double lane_fix_ms = 0.0;  // a fixed cost of a lane call at all
};

/// The modelled time of one layer's window with m misses, k of them fetched while the lane computes the others.
/// Both read DRAM: while both run their rates are scaled down to the DRAM limit together (proportionally).
inline double split_ms(const Rates& r, int m, int k) {
    if (m <= 0) return 0.0;
    k = std::max(0, std::min(k, m));
    double f = 1.0;
    if (k > 0 && k < m && r.dram_gbs > 0.0 && r.blob_bytes > 0.0 && r.gpu_ms > 0.0 && r.cpu_ms > 0.0) {
        const double rg = r.blob_bytes / (r.gpu_ms * 1e6);   // GB/s
        const double rc = r.blob_bytes / (r.cpu_ms * 1e6);
        if (rg + rc > r.dram_gbs) f = r.dram_gbs / (rg + rc);
    }
    const double tg = k > 0 ? (double) k * r.gpu_ms / f + r.fetch_fix_ms : 0.0;
    const double tc = (m - k) > 0 ? (double) (m - k) * r.cpu_ms / f + r.lane_fix_ms : 0.0;
    return std::max(tg, tc);
}

/// The k of least modelled time (the smaller k on a tie: less PCIe traffic for the same time)
inline int best_k(const Rates& r, int m) {
    if (m <= 0) return 0;
    if (!(r.gpu_ms > 0.0) || !(r.cpu_ms > 0.0)) return (m + 1) / 2;   // (nothing measured: half and half)
    int best = 0;
    double bt = split_ms(r, m, 0);
    for (int k = 1; k <= m; ++k) {
        const double t = split_ms(r, m, k);
        if (t < bt - 1e-12) {
            bt = t;
            best = k;
        }
    }
    return best;
}

inline KTable plan_table(const Opt& o, const Rates& r) {
    KTable t;
    for (int m = 0; m <= kMaxMiss; ++m) {
        int k = 0;
        if (o.mode == Mode::kGpu) k = m;
        else if (o.mode == Mode::kMix) k = o.k >= 0 ? std::min(o.k, m) : best_k(r, m);
        t.k[m] = (uint8_t) std::max(0, std::min(k, m));
    }
    return t;
}

/// The kernel's rule (k::fetch_resolve_rows), on the host: the window's distinct non-resident experts ranked by their
/// rows (more first, the lower id on a tie); the first t.k[m] of them are the GPU's with all their rows, the others
/// the lane's.  who[i] = 1: entry i is the lane's.  gpu / lane: the two expert lists in rank order.
inline void select_rows(const int* ids, int n_ent, const int* slot, int n_exp, const KTable& t, std::vector<int>& gpu,
                        std::vector<int>& lane, std::vector<uint8_t>& who) {
    gpu.clear();
    lane.clear();
    who.assign((size_t) std::max(0, n_ent), 0);
    std::vector<int> cnt((size_t) n_exp, 0);
    for (int i = 0; i < n_ent; ++i)
        if (ids[i] >= 0 && ids[i] < n_exp) ++cnt[(size_t) ids[i]];
    std::vector<int> miss;
    for (int e = 0; e < n_exp; ++e)
        if (cnt[(size_t) e] > 0 && slot[e] < 0) miss.push_back(e);
    std::stable_sort(miss.begin(), miss.end(),
                     [&](int a, int b) { return cnt[(size_t) a] > cnt[(size_t) b]; });   // (ids ascending already)
    const int m = std::min((int) miss.size(), kMaxMiss);
    const int k = t.k[m];
    std::vector<uint8_t> mine((size_t) n_exp, 0);
    for (int i = 0; i < (int) miss.size(); ++i) {
        if (i < k) {
            gpu.push_back(miss[(size_t) i]);
            mine[(size_t) miss[(size_t) i]] = 1;
        } else {
            lane.push_back(miss[(size_t) i]);
        }
    }
    for (int i = 0; i < n_ent; ++i) {
        const int e = ids[i];
        const bool res = e >= 0 && e < n_exp && slot[e] >= 0;
        who[(size_t) i] = (res || (e >= 0 && e < n_exp && mine[(size_t) e])) ? 0 : 1;
    }
}

// ---- the slot protocol ----

enum class Phase { kIdle = 0, kSaving = 1, kLoading = 2 };

/// One promotion in flight a layer: expert e (host slot a) into VRAM slot sl, its victim v saved into host slot b
struct Pending {
    int e = -1, v = -1, sl = -1, a = -1, b = -1;
    Phase ph = Phase::kIdle;
    bool active() const { return ph != Phase::kIdle; }
};

/// A layer's host tables: slot[e] (VRAM slot, -1: none), owner[sl], hslot[e] (host slot, -1: none), hfree
struct Tables {
    std::vector<int>& slot;
    std::vector<int>& owner;
    std::vector<int>& hslot;
    std::vector<int>& hfree;
};

/// Start a promotion: the victim's spare host slot reserved.  The caller then copies vram[sl] -> host[b] on the
/// promotion stream (after an event of the compute stream recorded now) and records ev_saved.  false: nothing changed (not a valid move, or no spare slot).
inline bool issue(Tables t, Pending& p, int e, int v, int sl) {
    const int ne = (int) t.slot.size();
    if (p.active() || e < 0 || v < 0 || e >= ne || v >= ne || e == v || sl < 0 || sl >= (int) t.owner.size())
        return false;
    if (t.slot[(size_t) v] != sl || t.owner[(size_t) sl] != v || t.slot[(size_t) e] >= 0) return false;
    if (t.hslot[(size_t) e] < 0 || t.hslot[(size_t) v] >= 0 || t.hfree.empty()) return false;
    const int b = t.hfree.back();
    t.hfree.pop_back();
    p = Pending{e, v, sl, t.hslot[(size_t) e], b, Phase::kSaving};
    return true;
}

/// The victim's copy is done (ev_saved): it becomes a miss read from host[b].  The caller writes hptr[v] and slot[v]
/// on the compute stream, records ev_go, and copies host[a] -> vram[sl] behind it on the promotion stream (ev_loaded).
/// false: the tables moved meanwhile (not on any path of the engine, which flushes first) - the promotion is dropped,
/// b given back, nothing in VRAM touched.
inline bool publish(Tables t, Pending& p) {
    if (p.ph != Phase::kSaving) return false;
    const bool ok = t.slot[(size_t) p.v] == p.sl && t.owner[(size_t) p.sl] == p.v && t.slot[(size_t) p.e] < 0 &&
                    t.hslot[(size_t) p.e] == p.a && t.hslot[(size_t) p.v] < 0;
    if (!ok) {
        t.hfree.push_back(p.b);
        p = Pending{};
        return false;
    }
    t.slot[(size_t) p.v] = -1;
    t.owner[(size_t) p.sl] = -1;
    t.hslot[(size_t) p.v] = p.b;
    p.ph = Phase::kLoading;
    return true;
}

/// The promoted expert's copy is done (ev_loaded): it is resident, its host slot free.  The caller writes slot[e] and
/// owner[sl] on the compute stream (the next copy into host slot a is ordered after them by issue's event).
inline bool finish(Tables t, Pending& p) {
    if (p.ph != Phase::kLoading) return false;
    t.slot[(size_t) p.e] = p.sl;
    t.owner[(size_t) p.sl] = p.e;
    t.hslot[(size_t) p.e] = -1;
    t.hfree.push_back(p.a);
    p = Pending{};
    return true;
}

/// The tables' invariant: each expert resident (slot, owner agree; no host slot) or a miss with exactly one host slot,
/// the host slots distinct, the free list disjoint from them, and with the reserved slot of a pending promotion all
/// host_cap slots accounted for.  During kLoading the slot sl has no owner.
inline bool consistent(const std::vector<int>& slot, const std::vector<int>& owner, const std::vector<int>& hslot,
                       const std::vector<int>& hfree, int host_cap, const Pending& p, std::string* why = nullptr) {
    auto bad = [&](const std::string& w) {
        if (why) *why = w;
        return false;
    };
    const int ne = (int) slot.size(), nr = (int) owner.size();
    if ((int) hslot.size() != ne) return bad("hslot size");
    std::vector<int> used((size_t) std::max(0, host_cap), 0);
    for (int e = 0; e < ne; ++e) {
        const int s = slot[(size_t) e], h = hslot[(size_t) e];
        if (s >= 0) {
            if (s >= nr || owner[(size_t) s] != e) return bad("slot/owner disagree for expert " + std::to_string(e));
            if (h >= 0) return bad("resident expert " + std::to_string(e) + " has a host slot");
        } else {
            if (h < 0 || h >= host_cap) return bad("miss " + std::to_string(e) + " without a host slot");
            if (used[(size_t) h]++) return bad("host slot " + std::to_string(h) + " held twice");
        }
    }
    for (int sl = 0; sl < nr; ++sl) {
        const int o = owner[(size_t) sl];
        if (o < 0) {
            if (!(p.ph == Phase::kLoading && p.sl == sl)) return bad("VRAM slot " + std::to_string(sl) + " has no owner");
        } else if (o >= ne || slot[(size_t) o] != sl) {
            return bad("owner of VRAM slot " + std::to_string(sl) + " disagrees");
        }
    }
    for (int h : hfree) {
        if (h < 0 || h >= host_cap) return bad("free slot out of range");
        if (used[(size_t) h]++) return bad("free host slot " + std::to_string(h) + " also held");
    }
    if (p.ph == Phase::kSaving) {
        if (p.b < 0 || p.b >= host_cap || used[(size_t) p.b]++) return bad("reserved host slot also held or free");
    }
    for (int h = 0; h < host_cap; ++h)
        if (used[(size_t) h] != 1) return bad("host slot " + std::to_string(h) + " lost");
    return true;
}

/// The device table fl.hptr's host copy as the protocol keeps it: every miss addresses its own host slot
inline bool hptr_consistent(const std::vector<unsigned long long>& hptr, const std::vector<int>& slot,
                            const std::vector<int>& hslot, unsigned long long base, size_t blob) {
    for (size_t e = 0; e < slot.size(); ++e)
        if (slot[e] < 0 && hptr[e] != base + (unsigned long long) hslot[e] * blob) return false;
    return true;
}

}  // namespace ling::sfetch
