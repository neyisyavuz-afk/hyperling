// src/ling/ling_pf_stream.hpp - the prompt's expert stream across layers (--pf-prestream) and the CPU lane's share of
// a small block's misses (--pf-hybrid).
//
// A prompt block's MoE layer stages the experts it misses only after its own router: their copies over PCIe start
// once the routing is read back, so the copy engine idles while the layer's attention and the router run.
//
// --pf-prestream: at the end of layer L's MoE, the experts of the next MoE layer that are not resident (most picked in
// the earlier blocks first) are copied into a VRAM pool behind L's own staging copies, on the same copy stream: they
// move while L's last sets, the next layer's attention and its router run.  When the next layer stages its sets, an
// expert the pool holds is copied VRAM -> VRAM into its place in the stage buffer instead of over PCIe.  The sets,
// their order, their slots and the kernels are those without the pool: only where the bytes come from changes, so
// the output is bit-identical.  The copy stream is a FIFO: the pool is refilled for the layer after only behind the
// copies that read it for this one (Pool::stage_copies / fill_pool, run by tests/ling_unit_test.cpp).
//
// --pf-hybrid: a block of 49..N tokens hands the misses with the fewest rows to the CPU lane (the decode's lane, its
// numerics) while the GPU streams and runs the others.  Both read the same DDR: the planner (plan_split) takes the k
// misses with the fewest rows for the k whose modelled makespan max(PCIe, lane, DDR) is lowest, and only when it beats
// the GPU alone by min_gain; the lane's model is scaled by its measured times (LaneCal).
//
// Host code only, no CUDA.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <vector>

namespace ling::pfstream {

// ---- --pf-prestream ----

// The experts of a layer to stream ahead: those not resident (slot[e] < 0; slot == nullptr: none is - a borrowed
// layer), the most picked first (counts: the prompt's recency-weighted picks of that layer), ties by id; at most cap.
// hslot (a host-sparse layer; nullptr: every expert has its host blob): an expert without a host slot (hslot[e] < 0)
// has no bytes on the host to stream from and is never picked.
inline std::vector<int> prestream_pick(const uint32_t* counts, const int* slot, int n_expert, int cap,
                                       const int* hslot = nullptr) {
    std::vector<int> out;
    if (n_expert <= 0 || cap <= 0) return out;
    for (int e = 0; e < n_expert; ++e)
        if ((slot == nullptr || slot[e] < 0) && (hslot == nullptr || hslot[e] >= 0)) out.push_back(e);
    std::stable_sort(out.begin(), out.end(), [&](int a, int b) {
        const uint32_t ca = counts != nullptr ? counts[a] : 0u, cb = counts != nullptr ? counts[b] : 0u;
        return ca != cb ? ca > cb : a < b;
    });
    if ((int) out.size() > cap) out.resize((size_t) cap);
    return out;
}

// The pool's slots on a GPU: from VRAM still free once the K/V tile store (ling_kv_reuse.hpp) has taken its share -
// at long prompts those tiles save more than the pool (each is read by every later chunk), at short ones the store
// takes nothing and the pool gets its want.  free_b: free VRAM after the store; keep_b: the plan reserve and the
// prompt's own allocations; total_b / 32 stays free for the driver / BLAS as in the store's plan.
inline int pool_slots(size_t free_b, size_t keep_b, size_t total_b, size_t want_b, size_t blob) {
    if (blob == 0) return 0;
    const size_t keep = keep_b + total_b / 32u;
    if (free_b <= keep) return 0;
    return (int) (std::min(want_b, free_b - keep) / blob);
}

// One copy on a GPU's copy stream: host -> pool slot, pool slot -> stage slot b, or host -> stage slot b
struct Copy {
    enum Kind : uint8_t { kHostToPool, kPoolToStage, kHostToStage };
    Kind kind = kHostToStage;
    int e = -1;           // the expert (its host blob)
    int pool_slot = -1;   // kHostToPool / kPoolToStage
    int stage_b = -1;     // kPoolToStage / kHostToStage: its slot in the stage buffer (its index in the set)
};

// The pool's contents as the host sees them when it issues copies (the copies themselves run later, in issue order)
struct Pool {
    int cap = 0;                // slots (bytes / the largest expert blob)
    int layer = -1;             // the layer whose experts it holds (-1: none)
    std::vector<int> slot_of;   // expert -> pool slot (-1: not in the pool)

    void reset(int n_expert, int slots) {
        cap = std::max(0, slots);
        layer = -1;
        slot_of.assign((size_t) std::max(0, n_expert), -1);
    }
    bool holds(int l, int e) const {
        return layer == l && l >= 0 && e >= 0 && e < (int) slot_of.size() && slot_of[(size_t) e] >= 0;
    }
    // Refill for layer l with picks (pool slot i = picks[i], at most cap): issued after every copy that reads the
    // pool for the layer before, so the stream's order keeps those reads ahead of these writes.
    std::vector<Copy> fill(int l, const std::vector<int>& picks) {
        std::vector<Copy> out;
        std::fill(slot_of.begin(), slot_of.end(), -1);
        layer = -1;
        if (l < 0 || cap <= 0) return out;
        layer = l;
        const int n = std::min(cap, (int) picks.size());
        for (int i = 0; i < n; ++i) {
            const int e = picks[(size_t) i];
            if (e < 0 || e >= (int) slot_of.size() || slot_of[(size_t) e] >= 0) continue;
            slot_of[(size_t) e] = i;
            Copy c;
            c.kind = Copy::kHostToPool;
            c.e = e;
            c.pool_slot = i;
            out.push_back(c);
        }
        return out;
    }
    // The copies that stage set blist of layer l: stage slot b gets expert blist[b] - out of the pool where it holds
    // that expert of this layer, else from the host (the slots and their order are the set's, pool or not)
    std::vector<Copy> stage_copies(int l, const std::vector<int>& blist) const {
        std::vector<Copy> out;
        out.reserve(blist.size());
        for (size_t b = 0; b < blist.size(); ++b) {
            Copy c;
            c.e = blist[b];
            c.stage_b = (int) b;
            if (holds(l, c.e)) {
                c.kind = Copy::kPoolToStage;
                c.pool_slot = slot_of[(size_t) c.e];
            } else {
                c.kind = Copy::kHostToStage;
            }
            out.push_back(c);
        }
        return out;
    }
};

// ---- --pf-hybrid ----

struct Rates {
    double pcie_bps = 24e9;     // pinned host RAM -> VRAM, one direction
    double ram_bps = 40e9;      // DDR: the copy engine's and the lane's reads together
    double lane_bps = 38e9;     // the CPU lane's expert-weight reads alone
    double lane_row_s = 4e-6;   // the lane per row (a token of an expert: its gate / up / down dot products)
    double lane_call_s = 3e-4;  // the lane per call (activations quantized, the dispatch, the weighted sums)
    double cpu_scale = 1.0;     // measured / modelled lane time (LaneCal)
};

struct Miss {
    int e = -1;
    int rows = 0;         // the block's tokens that picked it
    bool staged = false;  // already in VRAM (the --pf-prestream pool): no PCIe bytes, stays on the GPU
};

struct Split {
    std::vector<int> cpu;   // ascending expert ids
    std::vector<int> gpu;   // the misses' order as given
    long long cpu_rows = 0;
    double t_gpu_only = 0.0;   // modelled: every miss on the GPU
    double t_split = 0.0;      // modelled: this split (= t_gpu_only when cpu is empty)
};

// the lane's modelled time for k experts of `blob` bytes with `rows` rows, before cpu_scale
inline double lane_model_s(int k, long long rows, size_t blob, const Rates& r) {
    if (k <= 0) return 0.0;
    return (double) k * (double) blob / r.lane_bps + (double) rows * r.lane_row_s + r.lane_call_s;
}

// The modelled time with the k fewest-row unstaged misses on the lane (io_bytes: the block's activations to the host
// and the lane's sums back, over PCIe, when k > 0)
inline double makespan(int n_unstaged, int k, long long rows_k, size_t blob, size_t io_bytes, const Rates& r) {
    const double bg = (double) (n_unstaged - k) * (double) blob;
    const double t_g = bg / r.pcie_bps;
    if (k <= 0) return t_g;
    const double bc = (double) k * (double) blob;
    const double t_c = (double) io_bytes / r.pcie_bps + r.cpu_scale * lane_model_s(k, rows_k, blob, r);
    const double t_m = (bg + bc) / r.ram_bps;
    return std::max(t_g, std::max(t_c, t_m));
}

// Which misses the lane takes: for a k, the k unstaged ones with the fewest rows (ties: lower id) are the cheapest
// on the lane while the GPU's and the DDR's share do not depend on which; the k with the lowest makespan wins
// (ties: the smaller k), if it is at least min_gain below the GPU alone.
inline Split plan_split(const std::vector<Miss>& misses, size_t blob, size_t io_bytes, const Rates& r,
                        double min_gain, int max_cpu = -1) {
    Split s;
    std::vector<int> cand;
    for (int i = 0; i < (int) misses.size(); ++i)
        if (!misses[(size_t) i].staged) cand.push_back(i);
    const int nu = (int) cand.size();
    s.t_gpu_only = makespan(nu, 0, 0, blob, io_bytes, r);
    s.t_split = s.t_gpu_only;
    std::stable_sort(cand.begin(), cand.end(), [&](int a, int b) {
        const Miss& ma = misses[(size_t) a];
        const Miss& mb = misses[(size_t) b];
        return ma.rows != mb.rows ? ma.rows < mb.rows : ma.e < mb.e;
    });
    const int kmax = max_cpu < 0 ? nu : std::min(nu, max_cpu);
    int best_k = 0;
    double best_t = s.t_gpu_only;
    long long rows = 0, best_rows = 0;
    for (int k = 1; k <= kmax; ++k) {
        rows += misses[(size_t) cand[(size_t) (k - 1)]].rows;
        const double t = makespan(nu, k, rows, blob, io_bytes, r);
        if (t < best_t) {
            best_t = t;
            best_k = k;
            best_rows = rows;
        }
    }
    if (best_k > 0 && best_t > (1.0 - min_gain) * s.t_gpu_only) best_k = 0;
    std::vector<char> on_cpu(misses.size(), 0);
    for (int k = 0; k < best_k; ++k) on_cpu[(size_t) cand[(size_t) k]] = 1;
    for (size_t i = 0; i < misses.size(); ++i) {
        if (on_cpu[i]) s.cpu.push_back(misses[i].e);
        else s.gpu.push_back(misses[i].e);
    }
    std::sort(s.cpu.begin(), s.cpu.end());
    if (best_k > 0) {
        s.cpu_rows = best_rows;
        s.t_split = best_t;
    }
    return s;
}

// The lane's measured times against its model: cpu_scale follows measured / modelled (clamped, smoothed)
struct LaneCal {
    double scale = 1.0;
    int n = 0;
    void observe(double modelled_s, double measured_s, double alpha = 0.25) {
        if (!(modelled_s > 0.0) || !(measured_s > 0.0)) return;
        const double q = std::min(5.0, std::max(0.2, measured_s / modelled_s));
        scale = n == 0 ? q : (1.0 - alpha) * scale + alpha * q;
        ++n;
    }
};

}  // namespace ling::pfstream
